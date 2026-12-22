# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors
"""MegaMoE v2 fused dispatch, GEMM1, GEMM2, and combine implementation."""

import mori.shmem as ms
import torch

from aiter import logger
from aiter.aot.flydsl.call_warm_up import note_instance_state, replayed_instance
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.moev2 import paths as moev2_paths

from ..flydsl_dispatch_combine_intranode_op import (
    FlyDSLDispatchCombineConfig,
    FlyDSLDispatchCombineIntraNodeOp,
    GroupMajorPayloadArena,
)
from ..tensor_shim import torch_stream
from .dispatch import gemm1_output_nbytes
from .mega_moe_config import (
    M31_A4_CAPACITY,
    M31_EP8_FUSED_LAYOUT,
    ROUTE_LARGE_M,
    ROUTE_SMALL_M,
    instance_bundle_plan,
)
from .weights import (
    check_bindable,
    contiguous_weights,
    m31_ep8_expert_order,
    weight_spec,
)

__all__ = ["MegaMoEV2"]


# The first launch that misses inside an instance builds every kernel an
# instance of its constructor signature may launch
# (aiter/aot/flydsl/call_warm_up.py).
@replayed_instance(
    "mega_moe_v2",
    normalize=(("rank", 0), ("device", None)),
    archs=("gfx950",),
    context="aiter.aot.flydsl.call_replay:mega_moe_context",
    load="aiter.aot.flydsl.call_replay:load_mega_moe",
)
class MegaMoEV2:
    """Fused dispatch, GEMM1, GEMM2, and combine with one in-flight launch per instance.

    An instance builds the fused routes of its layout: the small-input kernel at its small-input capacities (none on
    a part with fewer CUs than a whole gfx950) and the large-input kernel for the calls past them, at the instance
    capacity, or at the layout's first LARGE_M_MTPRS capacity when the kernel is not built at the instance's
    (mega_moe_config.instance_bundle_plan). Every call passes ``max_tokens`` (the rows of its largest EP rank), which
    picks the route, the same on every rank.
    """

    # fmt: off
    def __init__(self, *, rank: int, world_size: int, model_dim: int, inter_dim: int, experts: int, topk: int,
        quant: str, w1: torch.Tensor, w1_scale: torch.Tensor, w2: torch.Tensor, w2_scale: torch.Tensor,
        max_tok_per_rank: int, swiglu_limit: float = 0.0, act: str = "silu", situ_beta: float = 1.0,
        situ_linear_beta: float = 1.0, large_m_state_slots: int = 1, small_m_mtprs: tuple[int, ...] | None = None,
        combine_wire: str = "auto", device: int | None = None, post_gemm2_rmsnorm: bool = False,
        post_gemm2_rms_zero_centered: bool = False, w1_gate_up: str = "interleaved",
        m31_full_a4w4: bool = False, m31_rank_xor: tuple[int, ...] = (),
        post_gemm2_rms_per_expert: bool = False):
    # fmt: on
        """``post_gemm2_rmsnorm``: forward() returns ``sum_k w_k * rms_norm(weight * y_k)``, each expert
        output ``y_k`` scaled by the bf16 ``post_gemm2_rms_weight`` the call passes (by ``1 + weight`` with
        ``post_gemm2_rms_zero_centered``) and RMS-normalized before the router-weighted sum, as the gfx1250
        MegaMoE's post-GEMM2 RMSNorm. No small-input route is built with it: the large-input kernel takes every
        call.

        ``w1_gate_up``: the order of each expert's W1 stripes. "interleaved" (g0, u0, g1, u1, ...) or
        "separated" (all gate stripes then all up stripes, AITER's 16x16 ``shuffle_weight`` of the
        ``[gate; up]`` rows). The small-input route reads "interleaved" only: with "separated" the large-input kernel
        takes every call. ``w1_scale`` is always
        ``shuffle_scale_a16w4(..., gate_up=True)``; see ``_check_w1_tags``.

        ``m31_full_a4w4`` opts M3.1 EP8 into MXFP4 for both routed GEMMs,
        including the intermediate activation. The shared expert stays MXFP8.
        ``m31_rank_xor`` optionally sets a fixed placement: load both routed
        matrices and scales in ``weights.m31_ep8_expert_order`` order, but
        keep the router IDs logical. The default placement is identity.

        ``act="relu2"``: the gate-only ReLU² expert MLP, ``down(relu(gate(x))^2)``. ``w1`` is ``[E, inter_dim,
        K]``, passed as w1_gate_up="separated" (its two row halves stand in for gate and up), and ``w1_scale``
        the same gate_up=True scale shuffle of its ``[E, inter_dim, K // 32]`` scales.

        ``post_gemm2_rms_per_expert`` (with ``post_gemm2_rmsnorm``): ``sum_k w_k * bf16(rms_norm(y_k) *
        weight[e_k])``, ``weight`` fp32 ``[experts, model_dim]`` indexed by global expert and applied after the
        norm (Ergo's expert output norm)."""
        if quant not in ("a4w4", "a8w4"):
            raise ValueError("MegaMoEV2 quant must be 'a4w4' or 'a8w4'")
        self._m31_full_a4w4 = bool(m31_full_a4w4)
        if self._m31_full_a4w4:
            if not (quant == "a4w4" and combine_wire in ("auto", "bf16")
                    and (world_size, model_dim, inter_dim, experts, topk) == M31_EP8_FUSED_LAYOUT
                    and not post_gemm2_rmsnorm and w1_gate_up == "interleaved"):
                raise ValueError("m31_full_a4w4 requires M3.1 EP8 A4W4 with interleaved W1 and BF16 returns")
            combine_wire = "bf16"
            m31_rank_xor = tuple(m31_rank_xor) or (0, 0)
            m31_ep8_expert_order(m31_rank_xor)
        elif m31_rank_xor:
            raise ValueError("m31_rank_xor requires m31_full_a4w4")
        # combine_wire="bf16": every route this instance builds sends its combine rows as BF16. "auto": each
        # route's tuned configs choose. "fp8": as "auto", and the large-input route of a layout whose routes return
        # BF16 rows by default keeps its tune's FP8 combine rows (LARGE_M_FP8_OPT_IN: the EP8 DSpark draft, A4W4).
        if combine_wire not in ("auto", "bf16", "fp8"):
            raise ValueError(f"combine_wire must be 'auto', 'bf16' or 'fp8', got {combine_wire!r}")
        self.combine_wire = combine_wire
        if w1_gate_up not in ("interleaved", "separated"):
            raise ValueError(f"MegaMoEV2 w1_gate_up must be 'interleaved' or 'separated', got {w1_gate_up!r}")
        if act == "relu2" and w1_gate_up != "separated":
            raise ValueError("act='relu2' reads its gate-only W1 as w1_gate_up='separated'")
        self.w1_gate_up_separated = w1_gate_up == "separated"
        self._check_w1_tags(w1, w1_scale)
        if experts % world_size != 0:
            raise ValueError(f"experts={experts} must be divisible by world_size={world_size}")
        if max_tok_per_rank <= 0 or max_tok_per_rank & (max_tok_per_rank - 1):
            raise ValueError(f"max_tok_per_rank={max_tok_per_rank} must be a power of two")
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.model_dim = int(model_dim)
        self.inter_dim = int(inter_dim)
        self.experts = int(experts)
        self.epr = int(experts // world_size)
        self.topk = int(topk)
        if not 0 < self.topk <= 16:
            raise ValueError(f"MegaMoEV2 topk must be in [1, 16], got {self.topk}")
        self.mtpr = int(max_tok_per_rank)
        self._a_dtype = "fp4" if quant == "a4w4" else "fp8"
        self.large_m_state_slots = int(large_m_state_slots)
        if self.large_m_state_slots <= 0:
            raise ValueError("large_m_state_slots must be positive")
        self.swiglu_limit = float(swiglu_limit)
        self.act = act
        self.situ_beta = float(situ_beta)
        self.situ_linear_beta = float(situ_linear_beta)
        if self.act not in ("silu", "situv2", "swigluoai", "relu2"):
            raise ValueError(f"MegaMoEV2 act must be 'silu', 'situv2', 'swigluoai' or 'relu2', got {self.act!r}")
        if self.act == "situv2" and (self.situ_beta <= 0.0 or self.situ_linear_beta <= 0.0):
            raise ValueError("situv2 requires positive situ_beta / situ_linear_beta")
        if self.swiglu_limit < 0:
            raise ValueError("swiglu_limit must be non-negative")
        if self.act == "swigluoai" and self.swiglu_limit <= 0:
            raise ValueError("swigluoai requires a positive swiglu_limit")
        if self.act == "relu2" and self.swiglu_limit:
            raise ValueError("act='relu2' takes no swiglu_limit")
        # device: the CUDA device index of the launches and buffers; None: rank (one process per GPU, in rank
        # order). Construct the instance with it current: the symmetric buffers go to the current device.
        self.dev = torch.device("cuda", rank if device is None else device)
        self.post_gemm2_rmsnorm = bool(post_gemm2_rmsnorm)
        self.post_gemm2_rms_zero_centered = bool(post_gemm2_rms_zero_centered)
        self.post_gemm2_rms_per_expert = bool(post_gemm2_rms_per_expert)
        if self.post_gemm2_rms_per_expert and (not self.post_gemm2_rmsnorm or self.post_gemm2_rms_zero_centered):
            raise ValueError("post_gemm2_rms_per_expert needs post_gemm2_rmsnorm, not zero-centered")
        if self.post_gemm2_rmsnorm:
            if small_m_mtprs:
                raise ValueError("post_gemm2_rmsnorm: the small-input route has no post-GEMM2 RMSNorm")
            small_m_mtprs = ()
        if self.w1_gate_up_separated:
            if small_m_mtprs:
                raise ValueError("w1_gate_up='separated': the small-input route reads interleaved W1")
            small_m_mtprs = ()
        # small_m_mtprs pins the small-input capacities (default: the layout's, mega_moe_config.default_small_m_mtprs).
        num_cu = torch.cuda.get_device_properties(self.dev).multi_processor_count
        self._bundle_plan = instance_bundle_plan(
            self.mtpr,
            arch=get_gfx_runtime(),
            num_cu=num_cu,
            world_size=self.world_size,
            model_dim=self.model_dim,
            inter_dim=self.inter_dim,
            experts=self.experts,
            topk=self.topk,
            quant=quant,
            swiglu_limit=self.swiglu_limit,
            act=self.act,
            small_m_mtprs=small_m_mtprs,
        )
        plan_small = self._bundle_plan.small_m_mtprs
        if self._m31_full_a4w4 and not (num_cu == 256 and plan_small and set(plan_small) <= {256, 512}):
            raise ValueError("full M3.1 A4W4 requires gfx950, 256 CUs and 256/512-token runtimes")
        self._build_route_arenas()
        # Contiguous copies of strided weights live as long as the instance: a graph captured with
        # them keeps their pointers even after another bind_weights() call.
        self._construction_weights = contiguous_weights((w1, w1_scale, w2, w2_scale))
        w1, w1_scale, w2, w2_scale = self._construction_weights
        self._weight_spec = weight_spec(self._construction_weights)
        self.w1 = w1.view(torch.uint8)
        self.w1_scale = w1_scale.view(torch.uint8)
        self.w2 = w2
        self.w2_scale = w2_scale
        bf16_wire = combine_wire == "bf16"
        act_kw = {"act": self.act, "situ_beta": self.situ_beta, "situ_linear_beta": self.situ_linear_beta}
        self._large_m = None
        if self._bundle_plan.large_m:
            from .mega_moe_large_m import LargeMRuntime

            self._large_m = LargeMRuntime(
                rank=self.rank,
                world_size=self.world_size,
                model_dim=self.model_dim,
                inter_dim=self.inter_dim,
                experts=self.experts,
                topk=self.topk,
                quant=quant,
                w1=w1,
                w1_scale=w1_scale,
                w2=self.w2,
                w2_scale=self.w2_scale,
                max_tok_per_rank=self._bundle_plan.large_m_mtpr,
                swiglu_limit=self.swiglu_limit,
                combine_wire=combine_wire,
                state_slots=self.large_m_state_slots,
                payload_arena=self._payload_arena if self._large_m_shares_payload else None,
                g1_output_arena=self._g1_output_arena,
                combine_input=self._combine_input,
                device=self.dev.index,
                post_gemm2_rmsnorm=self.post_gemm2_rmsnorm,
                post_gemm2_rms_zero_centered=self.post_gemm2_rms_zero_centered,
                post_gemm2_rms_per_expert=self.post_gemm2_rms_per_expert,
                w1_gate_up_separated=self.w1_gate_up_separated,
                **act_kw,
            )
        self._small_m_runtimes = []
        if self._bundle_plan.small_m_mtprs:
            from .mega_moe_small_m import SmallMRuntime

            # Own protocol state and combine output; GEMM1-output storage, and the payload and
            # combine input of a runtime in _small_m_shared, come from the shared arenas;
            # weights are shared by pointer.
            self._small_m_runtimes = [
                SmallMRuntime(
                    rank=self.rank,
                    world_size=self.world_size,
                    model_dim=self.model_dim,
                    inter_dim=self.inter_dim,
                    experts=self.experts,
                    topk=self.topk,
                    quant=quant,
                    w1=w1,
                    w1_scale=w1_scale,
                    w2=self.w2,
                    w2_scale=self.w2_scale,
                    max_tok_per_rank=m,
                    swiglu_limit=self.swiglu_limit,
                    payload_arena=self._payload_arena if m in self._small_m_shared else None,
                    g1_output_arena=self._g1_output_arena,
                    combine_input=self._combine_input if m in self._small_m_shared else None,
                    bf16_wire=bf16_wire,
                    device=self.dev.index,
                    m31_full_a4w4=self._m31_full_a4w4,
                    m31_rank_xor=m31_rank_xor,
                    **act_kw,
                )
                for m in self._bundle_plan.small_m_mtprs
            ]
        if self.rank == 0:
            plan = self._bundle_plan
            logger.info(
                "MegaMoEV2 mtpr=%d experts=%d topk=%d: small-input capacities %s%s",
                self.mtpr, self.experts, self.topk, plan.small_m_mtprs,
                f", large-input capacity {plan.large_m_mtpr}" if plan.large_m else "",
            )

    @property
    def small_m_mtpr(self) -> int:
        """Largest max_tokens the small-input route serves (0 when not built)."""
        return self._bundle_plan.small_m_mtprs[-1] if self._small_m_runtimes else 0

    @property
    def large_m_available(self) -> bool:
        """Whether this instance built the large-input route."""
        return self._large_m is not None

    def _route(self, run_tokens, max_tokens):
        """(route, capacity) of this call; see MegaMoEBundlePlan.route_for.

        ``max_tokens`` is the call's row count on its largest EP rank (counting
        graph padding), identical on every rank.
        """
        max_tokens = int(max_tokens)
        if not run_tokens <= max_tokens <= self.mtpr:
            raise ValueError(
                f"max_tokens={max_tokens} must be in [{run_tokens} (this rank's rows), {self.mtpr}]"
            )
        return self._bundle_plan.route_for(max_tokens)

    def _small_m_runtime(self, capacity):
        return self._small_m_runtimes[self._bundle_plan.small_m_mtprs.index(capacity)]

    def m_tile(self, max_tokens: int, run_tokens: int | None = None) -> int:
        """Rows of one expert m-tile (the GEMM1 sort_block_m) of the config forward(max_tokens=max_tokens)
        launches on a rank with ``run_tokens`` rows (default: ``max_tokens``, the call's largest rank).

        The route and its config are selected as forward() selects them: the large-input route's by
        ``max_tokens`` (the same on every rank), the small-input route's by this rank's rows.
        """
        max_tokens = int(max_tokens)
        run_tokens = max_tokens if run_tokens is None else int(run_tokens)
        route, capacity = self._route(run_tokens, max_tokens)
        if route == ROUTE_LARGE_M:
            config = self._large_m.launch_config(max_tokens)
        else:
            config = self._small_m_runtime(capacity).launch_config(run_tokens)
        return config.gemm1.sort_block_m

    def _fused_runtimes(self):
        # Weights are first bound while __init__ is still building the routes.
        large_m = getattr(self, "_large_m", None)
        if large_m is not None:
            yield large_m
        yield from getattr(self, "_small_m_runtimes", ())

    # Weight attributes: assigning one rebinds it on every route. Callers may set
    # these directly between calls (ATOM does, per layer); bind_weights() checks
    # the binding first.
    @property
    def w1(self):
        return self._bound_w1

    @w1.setter
    def w1(self, value):
        self._bound_w1 = value
        for runtime in self._fused_runtimes():
            runtime.w1 = value

    @property
    def w1_scale(self):
        return self._bound_w1_scale

    @w1_scale.setter
    def w1_scale(self, value):
        self._bound_w1_scale = value
        for runtime in self._fused_runtimes():
            runtime.w1_scale = value

    @property
    def w2(self):
        return self._bound_w2

    @w2.setter
    def w2(self, value):
        self._bound_w2 = value
        for runtime in self._fused_runtimes():
            runtime.w2 = value

    @property
    def w2_scale(self):
        return self._bound_w2_scale

    @w2_scale.setter
    def w2_scale(self, value):
        self._bound_w2_scale = value
        for runtime in self._fused_runtimes():
            runtime.w2_scale = value
        # Build the small-input W2 dispatch table now, outside a graph capture, so
        # a capture that follows a direct assignment finds it.
        if not torch.cuda.is_current_stream_capturing():
            for runtime in getattr(self, "_small_m_runtimes", ()):
                runtime.w2_dispatch_table(self.w2, value)

    def select_layer_state(self, layer_slot: int) -> None:
        """Select the large-input protocol state for a shared operator layer."""
        if self._large_m is not None:
            self._large_m.select_layer_state(layer_slot)

    def _check_w1_tags(self, w1, w1_scale) -> None:
        """Refuse a W1 or scale whose AITER shuffle tags contradict ``w1_gate_up``.

        A plain 16x16 ``shuffle_weight`` (``aiter_shuffle_is_guinterleave`` False) is separated. Tensors
        without tags (``Parameter.data`` drops them) are taken as declared."""
        interleaved = not self.w1_gate_up_separated
        w1_tag = getattr(w1, "gate_up_interleave", None)
        if w1_tag is None and getattr(w1, "aiter_shuffle_is_guinterleave", None) is False:
            w1_tag = False
        if w1_tag is not None and w1_tag != interleaved:
            raise ValueError(
                f"w1 is {'interleaved' if w1_tag else 'separated'} (AITER shuffle tags), but "
                f"w1_gate_up={'interleaved' if interleaved else 'separated'!r}"
            )
        if getattr(w1_scale, "gate_up_interleave", None) is False:
            raise ValueError(
                "w1_scale must be the gate/up-interleaved scale shuffle "
                "(shuffle_scale_a16w4(..., gate_up=True)) with either w1_gate_up; it is tagged False"
            )

    def bind_weights(self, w1, w1_scale, w2, w2_scale) -> None:
        """Bind weights for the small- and large-input runtimes."""
        weights = (w1, w1_scale, w2, w2_scale)
        # Everything that can refuse runs before any binding changes, so a refusal leaves the
        # small- and large-input routes on the previous weights together.
        self._check_w1_tags(w1, w1_scale)
        check_bindable(weights, self._weight_spec)
        for runtime in self._small_m_runtimes:
            runtime.w2_dispatch_table(w2, w2_scale)
        # The setters rebind every route.
        self.w1 = w1.view(torch.uint8)
        self.w1_scale = w1_scale.view(torch.uint8)
        self.w2 = w2
        self.w2_scale = w2_scale

    def bind_layer(self, layer_slot: int, w1, w1_scale, w2, w2_scale) -> None:
        """Bind a stable layer slot and its weights without resetting state; a refused
        slot or weight binding changes neither."""
        if self._large_m is not None and not 0 <= int(layer_slot) < self._large_m.state_slots:
            raise ValueError(f"layer_slot={layer_slot} outside [0, {self._large_m.state_slots})")
        self.bind_weights(w1, w1_scale, w2, w2_scale)
        self.select_layer_state(layer_slot)


    def shared_in_violation(self, max_tokens: int | None = None) -> str | None:
        """The in-kernel shared expert's limit (weights.shared_in_limit_violation) the route of a call with
        ``max_tokens`` breaks (None: the first one a route of this instance breaks), as a message naming it; None
        when that route computes ``shared_in``. A caller attaches ``shared_in`` to the calls this allows only: e.g.
        the SwiGLU-OAI shared expert runs on the small-input route, not the large-input one."""
        if max_tokens is None:
            runtimes = list(self._fused_runtimes())
        else:
            kind, capacity = self._route(0, max_tokens)
            runtimes = [self._large_m if kind == ROUTE_LARGE_M else self._small_m_runtime(capacity)]
        return next((v for v in (r.shared_in_violation() for r in runtimes) if v is not None), None)

    def prepare_shared_in(self) -> None:
        """Make every route that computes ``shared_in`` (shared_in_violation) serve forward(shared_in=): allocate
        its shared-expert workspace (rank-local, so ranks need not call it together) and have preload_aot_bundles()
        load its shared_in kernels too. An instance never called with shared_in holds neither. The first forward
        with shared_in calls it; that forward must not be inside a graph capture (RuntimeError), else call this
        before the capture. ValueError when no route computes it; a call with shared_in on a route that does not
        raises ValueError. The AOT warm-up then replays the instance prepared too, so its first cache miss builds
        the shared_in kernels with the others (call_warm_up.note_instance_state).
        """
        runtimes = [r for r in self._fused_runtimes() if r.shared_in_violation() is None]
        if not runtimes:
            raise ValueError(f"shared_in: {self.shared_in_violation()}")
        for runtime in runtimes:
            runtime.prepare_shared_in()
        note_instance_state(self, shared_in=True)

    def preload_aot_bundles(self):
        """Load the small- and large-input kernels this instance built (after prepare_shared_in(): with their
        shared_in kernels).

        Building an instance never preloads; without this call each kernel loads
        at its first launch."""
        for runtime in self._small_m_runtimes:
            runtime.preload_aot_bundle()
        if self._large_m is not None:
            self._large_m.preload_aot_bundle()

    def _combine_config(self, max_tok_per_rank):
        """The combine geometry of a route of capacity ``max_tok_per_rank`` (BF16 rows, top-k slots a token)."""
        return FlyDSLDispatchCombineConfig(
            rank=self.rank,
            world_size=self.world_size,
            hidden_dim=self.model_dim,
            max_num_inp_token_per_rank=max_tok_per_rank,
            num_experts_per_rank=self.epr,
            num_experts_per_token=self.topk,
            combine_dtype=torch.bfloat16,
            device=self.dev.index,
        )

    def _build_route_arenas(self):
        """One payload arena, one GEMM1-output arena and one combine input for the routes of the plan.

        An instance has one call in flight, and every route rewrites or masks
        this data before it reads it and finishes reading it before the closing
        all-rank barrier of its call, so routes reuse one copy; each keeps its
        own counters, epochs and flags. Sized for the largest route.

        A fused runtime whose launch can end before its peers finished reading
        their payload (EP4 V4.1-Flash: comb_tok_wait, tok_done) keeps its own
        payload: a rank that left it early may already dispatch its next call,
        of any route, into its peers. The small-input runtimes also keep their
        own combine input, whose rows their combine leaves poisoned
        (bf16_head_tokens). The GEMM1 output is rank-local, so it stays shared, sized for each route's output
        dtype (FP8; full M3.1 A4W4 packed FP4).
        """
        plan = self._bundle_plan
        fused = {
            "world_size": self.world_size,
            "model_dim": self.model_dim,
            "inter_dim": self.inter_dim,
            "experts": self.experts,
            "topk": self.topk,
            "a_dtype": self._a_dtype,
        }
        # capacities: the routes sharing the payload arena; route_outputs: the GEMM1 output (rows, dtype) of every
        # route.
        capacities, route_outputs = [], []
        self._large_m_shares_payload = False
        if plan.large_m:
            from .mega_moe_large_m import LargeMRuntime

            capacity = LargeMRuntime.payload_capacity(max_tok_per_rank=plan.large_m_mtpr, **fused)
            route_outputs.append((capacity[0], "fp8"))
            self._large_m_shares_payload = LargeMRuntime.ends_all_ranks(max_tok_per_rank=plan.large_m_mtpr, **fused)
            if self._large_m_shares_payload:
                capacities.append(capacity)
        self._small_m_shared = ()
        if plan.small_m_mtprs:
            from .mega_moe_small_m import SmallMRuntime

            self._small_m_shared = tuple(
                m for m in plan.small_m_mtprs
                if self._m31_full_a4w4 or SmallMRuntime.ends_all_ranks(max_tok_per_rank=m, **fused)
            )
            for m in plan.small_m_mtprs:
                capacity = SmallMRuntime.payload_capacity(max_tok_per_rank=m, **fused)
                route_outputs.append((capacity[0], "fp4" if self._m31_full_a4w4 else "fp8"))
                if m in self._small_m_shared:
                    capacities.append(capacity)
        self._payload_arena = GroupMajorPayloadArena(capacities) if capacities else None
        out_bytes, osd_bytes = (
            max(sizes) for sizes in zip(
                *(gemm1_output_nbytes(rows, self.inter_dim, dtype) for rows, dtype in route_outputs)
            )
        )
        self._g1_output_arena = (
            torch.zeros(out_bytes, dtype=torch.uint8, device=self.dev),
            torch.zeros(osd_bytes, dtype=torch.uint8, device=self.dev),
        )
        # Every route writes a peer's combine input only after that peer has
        # entered the same call and reads its own before the call ends, so one
        # copy sized for the route of largest capacity serves all of them.
        combine_mtprs = ((plan.large_m_mtpr,) if plan.large_m else ()) + self._small_m_shared
        self._combine_input = (
            FlyDSLDispatchCombineIntraNodeOp.allocate_combine_input(
                [self._combine_config(m) for m in combine_mtprs]
            )
            if combine_mtprs
            else None
        )
        torch.cuda.synchronize()
        ms.shmem_barrier_all()

    def forward(self, x_bf16, wts, topk_ids, *, max_tokens, stream=None, slice_output=True, shared_in=None,
        post_gemm2_rms_weight=None, post_gemm2_rms_eps=1e-6):
        """``topk_ids`` may contain -1: the slot is skipped, contributing zero.

        ``max_tokens``: rows of this call on its largest EP rank, counting graph
        padding, passed identically on every rank; it selects the fused route
        (MegaMoEBundlePlan.route_for).

        The output is a view of the route's combine buffer, valid until the next
        call. ``slice_output=False`` returns the whole buffer: as many rows as
        the route's capacity (the plan's large-input capacity, or the small-input
        capacity the route took), of which rows past this rank's own are undefined.

        ``shared_in`` (a weights.SharedExpertInput, an MXFP8 shared expert): the
        output is ``routed + shared``, the shared expert computed in the route's
        kernel (a large-input tune may run its dense launches ahead of the
        kernel instead) and added to the routed sum by the combine; on the
        large-input route the output is a new tensor of the same rows. Bit for
        bit ``routed + dense shared expert`` on BF16 tensors where the dense
        tuned gate_up kernel's K split is one the tiles reproduce and the dense
        down kernel is unsplit (shared_expert.dense_gate_up_ksplit), else within
        its rounding. A shared expert past the kernels' limits raises ValueError
        (weights.shared_in_limit_violation; the call's route: shared_in_violation). The first call with
        ``shared_in`` prepares the routes for it (prepare_shared_in).

        The SwiGLU-OAI shared expert (act "swigluoai", e.g. MiniMax-M3.1 EP4 / EP8 A8W4) takes 1x32 weight scales in
        ``weights.block_major_shared_scales`` order and runs on the small-input route only, in unsplit tiles: its
        rounding is the kernel's own (within the dense chain's). Ranks without rows skip the shared expert.

        Full M3.1 A4W4 (``m31_full_a4w4``) requires the MXFP8 shared input and equal rows on all ranks (64, 128,
        192, 256, 320, 384 or 512), that count as ``max_tokens``. Optionally set ``shared_in.routed_fp4``
        (``weights.pack_m31_routed_fp4``); otherwise dispatch quantizes the BF16 rows. The source weights the BF16
        returns in FP32 and adds the shared expert before rounding.

        ``post_gemm2_rms_weight`` / ``post_gemm2_rms_eps``: this layer's post-GEMM2 RMSNorm weight
        (bf16 ``[model_dim]``, required with ``post_gemm2_rmsnorm``) and epsilon. ``shared_in``'s rows
        add to the normalized sum.
        """
        post_norm = self._post_norm(post_gemm2_rms_weight, post_gemm2_rms_eps)
        if shared_in is not None:
            self.prepare_shared_in()
        if self._m31_full_a4w4:
            # Its routed weights are physically placed and its rows MXFP4 end to end: no other path reads them.
            rows = int(x_bf16.shape[0])
            if rows not in M31_A4_CAPACITY or max_tokens != rows:
                raise ValueError("full M3.1 A4W4 requires equal supported rows per rank and max_tokens")
            route = self._route(rows, max_tokens)
            if route != (ROUTE_SMALL_M, M31_A4_CAPACITY[rows]):
                raise ValueError(f"full M3.1 A4W4 cannot use route {route} for {rows} rows")
            if shared_in is None:
                raise ValueError("full M3.1 A4W4 requires a fused MXFP8 shared expert")
            return self._forward_route(
                route, x_bf16, wts, topk_ids, stream=stream, slice_output=slice_output, max_tokens=max_tokens,
                shared_in=shared_in,
            )
        out = self._moev2(x_bf16, wts, topk_ids, stream, slice_output, max_tokens, shared_in)
        if out is not None:
            return out
        route = self._route(int(x_bf16.shape[0]), max_tokens)
        return self._forward_route(
            route, x_bf16, wts, topk_ids, stream=stream, slice_output=slice_output, max_tokens=max_tokens,
            shared_in=shared_in, post_norm=post_norm,
        )

    def _forward_route(self, route, x_bf16, wts, topk_ids, *, stream=None, slice_output=True, max_tokens,
        shared_in=None, post_norm=None):
        """forward() on a given (route, capacity); tests pin a route through this,
        identically on every rank. ``max_tokens`` selects the large-input route's
        launch config. ``post_norm``: _post_norm()'s (weight, eps). Every launch
        runs on the caller's stream."""
        kind, capacity = route
        with torch.cuda.stream(torch_stream(stream)):
            if kind == ROUTE_LARGE_M:
                return self._large_m.forward(
                    x_bf16, wts, topk_ids, slice_output=slice_output, max_tokens=max_tokens, shared_in=shared_in,
                    **self._large_m_norm(post_norm),
                )
            return self._small_m_runtime(capacity).forward(
                x_bf16, wts, topk_ids, slice_output=slice_output, shared_in=shared_in
            )

    def _moev2(self, x, wts, topk_ids, stream, slice_output, max_tokens, shared_in):
        """The output of the moev2 path that claims this call, or None to run here."""
        # The moev2 path has no post-GEMM2 RMSNorm.
        if self.post_gemm2_rmsnorm or not moev2_paths.any_active("mega_v2"):
            return None
        call = {
            "mega": self,
            "x": x,
            "wts": wts,
            "topk_ids": topk_ids,
            "stream": stream,
            "slice_output": slice_output,
            "max_tokens": max_tokens,
            "shared_in": shared_in,
        }
        v2_path = moev2_paths.route_to_v2(call, "mega_v2")
        if v2_path is None:
            return None
        out = v2_path.run(call)
        return None if out is moev2_paths.DECLINED else out

    forward_bf16 = forward
    __call__ = forward

    def _post_norm(self, weight, eps):
        """A call's post-GEMM2 RMSNorm (weight, eps), None without the norm, checked before any launch:
        a rank that raises after its dispatch would leave its peers waiting."""
        if not self.post_gemm2_rmsnorm:
            if weight is not None:
                raise ValueError("post_gemm2_rms_weight needs post_gemm2_rmsnorm=True")
            return None
        if weight is None:
            raise ValueError("post_gemm2_rms_weight is required: post_gemm2_rmsnorm=True")
        if self.post_gemm2_rms_per_expert:
            shape = (self.experts, self.model_dim)
            if not isinstance(weight, torch.Tensor) or weight.dtype != torch.float32 or not weight.is_contiguous():
                raise ValueError("per-expert post_gemm2_rms_weight must be a contiguous float32 tensor")
            if tuple(weight.shape) != shape or weight.device != self.dev:
                raise ValueError(f"per-expert post_gemm2_rms_weight must have shape {shape} on {self.dev}")
        elif not isinstance(weight, torch.Tensor) or weight.dtype != torch.bfloat16 or not weight.is_contiguous():
            raise ValueError("post_gemm2_rms_weight must be a contiguous bfloat16 tensor")
        elif tuple(weight.shape) != (self.model_dim,) or weight.device != self.dev:
            raise ValueError(f"post_gemm2_rms_weight must have shape ({self.model_dim},) on {self.dev}")
        eps = float(eps)
        if not eps > 0:
            raise ValueError("post_gemm2_rms_eps must be positive")
        return weight, eps

    @staticmethod
    def _large_m_norm(post_norm):
        """The large-input route's ``post_norm`` keyword: none without the norm, the call the moev2
        mega_moe_v2 path makes (tests/moe_dispatch/mega_moe_v2_differential.py compares the two)."""
        return {} if post_norm is None else {"post_norm": post_norm}
