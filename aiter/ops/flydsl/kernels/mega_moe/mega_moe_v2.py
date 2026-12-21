# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors
"""MegaMoE v2 fused dispatch, GEMM1, GEMM2, and combine implementation."""

from dataclasses import replace

import flydsl.expr as fx
import mori.shmem as ms
import torch

from aiter import logger
from aiter.aot.flydsl.call_warm_up import replayed_instance
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.moev2 import paths as moev2_paths
from aiter.utility import dtypes

from ..flydsl_dispatch_combine_intranode_op import (
    FlyDSLDispatchCombineConfig,
    FlyDSLDispatchCombineIntraNodeOp,
    GroupMajorPayloadArena,
    _zeroed_sym,
    group_major_capacity,
)
from ..tensor_shim import torch_stream
from .dispatch import DISPATCH_TABLE_SIZE, DispatchSlot
from .mega_moe_config import (
    INDEXED_PAYLOAD_MIN_MTPR,
    LARGE_M_ONLY_LAYOUTS,
    M31_A4_CAPACITY,
    M31_EP8_FUSED_LAYOUT,
    ROUTE_LARGE_M,
    ROUTE_SMALL_M,
    ROUTE_STAGED,
    MegaMoEConfig,
    Stage1Config,
    build_mega_moe_bundle_plan,
    fixed_stage1_epoch_slot_count,
    fused_layout_supported,
    instance_small_m_mtprs,
    large_m_buckets,
    large_m_layout_mtpr,
    post_norm_supported,
    select_fused_config,
    small_m_cu_supported,
)
from .mega_moe_stage1 import stage1_output_buffers, stage1_output_nbytes
from .mega_moe_stage2_aligned_pair import ALIGNED_PAIR_SCATTER_VEC
from .quant import per_1x32_mx_quant
from .v41_shared_expert import v41_shared_enabled
from .weights import (
    check_bindable,
    check_forward_inputs,
    contiguous_weights,
    m31_ep8_expert_order,
    resolve_post_combine_norm,
    shared_read_tensors,
    validate_post_combine_flags,
    weight_read_tensors,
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
    """Fused dispatch, GEMM1, GEMM2, and combine with one in-flight launch per instance."""

    # forward(mask_invalid_slots=...) is accepted: combine can skip -1 top-k slots.
    supports_combine_mask = True
    post_combine_rmsnorm = False
    post_combine_rms_zero_centered = False
    post_combine_add_residual = False
    post_combine_quant_fp8 = False

    # fmt: off
    def __init__(self, *, rank: int, world_size: int, model_dim: int, inter_dim: int, experts: int, topk: int,
        quant: str, w1: torch.Tensor, w1_scale: torch.Tensor, w2: torch.Tensor, w2_scale: torch.Tensor,
        max_tok_per_rank: int, mega_scheme: str = "fixedslot", stage2_p2p_quant: str = "auto",
        swiglu_limit: float = 0.0, fanout_masks: tuple[int, ...] = (),
        act: str = "silu", situ_beta: float = 1.0, situ_linear_beta: float = 1.0,
        large_m_state_slots: int = 1, small_m_mtprs: tuple[int, ...] | None = None, routed: bool = False,
        combine_wire: str = "auto", device: int | None = None, post_gemm2_rmsnorm: bool = False,
        post_gemm2_rms_zero_centered: bool = False, w1_gate_up: str = "interleaved",
        m31_full_a4w4: bool = False, m31_rank_xor: tuple[int, ...] = (),
        post_combine_rmsnorm: bool = False, post_combine_rms_zero_centered: bool = False,
        post_combine_add_residual: bool = False, post_combine_quant_fp8: bool = False):
    # fmt: on
        """``post_gemm2_rmsnorm``: forward() returns ``sum_k w_k * rms_norm(weight * y_k)``, each expert
        output ``y_k`` scaled by the bf16 ``post_gemm2_rms_weight`` the call passes (by ``1 + weight`` with
        ``post_gemm2_rms_zero_centered``) and RMS-normalized before the router-weighted sum, as the gfx1250
        MegaMoE's post-GEMM2 RMSNorm. No small-input route is built with it.

        ``w1_gate_up``: the order of each expert's W1 stripes. "interleaved" (g0, u0, g1, u1, ...) or
        "separated" (all gate stripes then all up stripes, AITER's 16x16 ``shuffle_weight`` of the
        ``[gate; up]`` rows, as the staged MoE kernels hold them). The small-input route reads
        "interleaved" only. ``w1_scale`` is always ``shuffle_scale_a16w4(..., gate_up=True)``; see
        ``_check_w1_tags``.

        ``m31_full_a4w4`` opts M3.1 EP8 into MXFP4 for both routed GEMMs,
        including the intermediate activation. The shared expert stays MXFP8.
        ``m31_rank_xor`` optionally sets a fixed placement: load both routed
        matrices and scales in ``weights.m31_ep8_expert_order`` order, but
        keep the router IDs logical. The default placement is identity."""
        if quant not in ("a4w4", "a8w4"):
            raise ValueError("MegaMoEV2 quant must be 'a4w4' or 'a8w4'")
        self._m31_full_a4w4 = bool(m31_full_a4w4)
        if self._m31_full_a4w4:
            if post_combine_rmsnorm:
                raise ValueError("post_combine_rmsnorm cannot be combined with m31_full_a4w4")
            if not (quant == "a4w4" and routed and combine_wire in ("auto", "bf16")
                    and (world_size, model_dim, inter_dim, experts, topk) == M31_EP8_FUSED_LAYOUT
                    and not post_gemm2_rmsnorm and w1_gate_up == "interleaved"):
                raise ValueError("m31_full_a4w4 requires routed M3.1 EP8 A4W4 with interleaved W1 and BF16 returns")
            combine_wire = "bf16"
            m31_rank_xor = tuple(m31_rank_xor) or (0, 0)
            m31_ep8_expert_order(m31_rank_xor)
        elif m31_rank_xor:
            raise ValueError("m31_rank_xor requires m31_full_a4w4")
        # combine_wire="bf16": every route this instance builds sends its combine rows as BF16; a route that
        # cannot is not built. "auto": each route's own choice (stage2_p2p_quant, the tuned configs). "fp8": as
        # "auto", and the caller accepts FP8 combine rows where only the large-input kernel (FP8 combine only) can
        # take a call: a layout whose routes return BF16 rows by default builds it too (the EP8 DSpark draft with
        # A4W4 above a 1024 capacity, LARGE_M_FP8_OPT_IN_LAYOUTS); its staged and small-input routes are unchanged.
        if combine_wire not in ("auto", "bf16", "fp8"):
            raise ValueError(f"combine_wire must be 'auto', 'bf16' or 'fp8', got {combine_wire!r}")
        self.combine_wire = combine_wire
        if combine_wire == "bf16":
            if stage2_p2p_quant not in ("auto", "none"):
                raise ValueError(f"combine_wire='bf16' conflicts with stage2_p2p_quant={stage2_p2p_quant!r}")
            stage2_p2p_quant = "none"
        if w1_gate_up not in ("interleaved", "separated"):
            raise ValueError(f"MegaMoEV2 w1_gate_up must be 'interleaved' or 'separated', got {w1_gate_up!r}")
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
        self._a_torch_dtype = (
            torch.float4_e2m1fn_x2
            if self._a_dtype == "fp4"
            else torch.float8_e4m3fn
        )
        self._a_view_dim = self.model_dim // 2 if self._a_dtype == "fp4" else self.model_dim
        self.large_m_state_slots = int(large_m_state_slots)
        if self.large_m_state_slots <= 0:
            raise ValueError("large_m_state_slots must be positive")
        self.swiglu_limit = float(swiglu_limit)
        self.act = act
        self.situ_beta = float(situ_beta)
        self.situ_linear_beta = float(situ_linear_beta)
        if self.act not in ("silu", "situv2", "swigluoai"):
            raise ValueError(f"MegaMoEV2 act must be 'silu', 'situv2' or 'swigluoai', got {self.act!r}")
        if self.act == "situv2" and (self.situ_beta <= 0.0 or self.situ_linear_beta <= 0.0):
            raise ValueError("situv2 requires positive situ_beta / situ_linear_beta")
        self._initial_fanout_masks = tuple(int(mask) for mask in fanout_masks)
        if self._initial_fanout_masks and len(self._initial_fanout_masks) != self.world_size:
            raise ValueError("fanout_masks must contain one mask per destination")
        if self.swiglu_limit < 0:
            raise ValueError("swiglu_limit must be non-negative")
        if self.act == "swigluoai" and self.swiglu_limit <= 0:
            raise ValueError("swigluoai requires a positive swiglu_limit")
        # device: the CUDA device index of the launches and buffers; None: rank (one process per GPU, in rank
        # order). Construct the instance with it current: the symmetric buffers go to the current device.
        self.dev = torch.device("cuda", rank if device is None else device)
        # routed=True: the caller passes forward(max_tokens=...), so the fused routes this layout supports are
        # built and the plan picks one route per call (see MegaMoEBundlePlan.route_for). Without it the instance
        # holds the staged route only, the memory of a caller that never routes. small_m_mtprs pins the
        # small-input capacities either way. On FUSED_ONLY_LAYOUTS (EP8 Kimi-K3) an instance with fused routes
        # takes no staged route (MegaMoEBundlePlan.fused_only).
        self.post_gemm2_rmsnorm = bool(post_gemm2_rmsnorm)
        self.post_gemm2_rms_zero_centered = bool(post_gemm2_rms_zero_centered)
        (self.post_combine_rmsnorm, self.post_combine_rms_zero_centered, self.post_combine_add_residual,
         self.post_combine_quant_fp8) = validate_post_combine_flags(
            post_combine_rmsnorm, post_combine_rms_zero_centered, post_combine_add_residual,
            post_combine_quant_fp8, model_dim=self.model_dim, post_gemm2_rmsnorm=self.post_gemm2_rmsnorm,
        )
        if self.post_gemm2_rmsnorm:
            if small_m_mtprs:
                raise ValueError("post_gemm2_rmsnorm: the small-input route has no post-GEMM2 RMSNorm")
            small_m_mtprs = ()
            self._unit_wts = torch.ones(
                self.mtpr, self.topk, dtype=torch.float32, device=self.dev
            )
        if self.w1_gate_up_separated:
            if small_m_mtprs:
                raise ValueError("w1_gate_up='separated': the small-input route reads interleaved W1")
            small_m_mtprs = ()
        small_m_mtprs = instance_small_m_mtprs(
            small_m_mtprs, routed, self.world_size, self.epr, self.model_dim, self.inter_dim
        )
        fused = fused_layout_supported(
            arch=get_gfx_runtime(),
            world_size=self.world_size,
            model_dim=self.model_dim,
            inter_dim=self.inter_dim,
            experts=self.experts,
            topk=self.topk,
            quant=quant,
            swiglu_limit=self.swiglu_limit,
            act=self.act,
            fanout_masks=self._initial_fanout_masks,
        )
        num_cu = torch.cuda.get_device_properties(self.dev).multi_processor_count
        if self._m31_full_a4w4 and not (
            fused and num_cu == 256 and small_m_mtprs and set(small_m_mtprs) <= {256, 512}
        ):
            raise ValueError("full M3.1 A4W4 requires gfx950, 256 CUs and 256/512-token runtimes")
        large_m = (
            fused
            and routed
            and large_m_layout_mtpr(
                self.mtpr,
                world_size=self.world_size,
                experts_per_rank=self.epr,
                model_dim=self.model_dim,
                inter_dim=self.inter_dim,
                quant=quant,
                combine_wire=combine_wire,
            )
        )
        # The large-input kernel sends FP8 combine rows only: under "bf16" the calls it would take go staged
        # (FUSED_ONLY_LAYOUTS raise in build_mega_moe_bundle_plan instead).
        self.large_m_dropped = large_m and combine_wire == "bf16"
        if self.post_gemm2_rmsnorm and large_m and not self.large_m_dropped:
            # Refuse here: a bucket's config with comb_split / ret_merge fails only at its first call.
            for bucket in large_m_buckets(self.mtpr):
                config = select_fused_config(
                    bucket, self.mtpr, world_size=self.world_size, experts_per_rank=self.epr,
                    model_dim=self.model_dim, inter_dim=self.inter_dim, quant=quant,
                    combine_wire=self.combine_wire,
                )
                if not post_norm_supported(config):
                    k2 = config.fused_stage2
                    raise ValueError(
                        f"post_gemm2_rmsnorm: the large-input config of the {bucket}-token bucket has "
                        f"comb_split={k2.comb_split}, ret_merge={k2.ret_merge}, which "
                        "the post-GEMM2 RMSNorm excludes (it needs each route's whole unweighted row)"
                    )
        self._bundle_plan = build_mega_moe_bundle_plan(
            self.mtpr,
            a_dtype=self._a_dtype,
            p2p_quant=stage2_p2p_quant,
            experts_per_rank=self.epr,
            model_dim=self.model_dim,
            inter_dim=self.inter_dim,
            world_size=self.world_size,
            small_m_mtprs=(
                tuple(small_m_mtprs)
                if fused
                and small_m_cu_supported(num_cu)
                and (self.world_size, self.epr, self.model_dim, self.inter_dim)
                not in LARGE_M_ONLY_LAYOUTS
                else ()
            ),
            large_m=large_m and not self.large_m_dropped,
        )
        if self.post_combine_rmsnorm and not (self._bundle_plan.small_m_mtprs or self._bundle_plan.large_m):
            raise ValueError(
                "post_combine_rmsnorm is fused-only and requires at least one small_m or large_m "
                "fused route (pass routed=True or small_m_mtprs=...)"
            )
        # Staged route is unreachable under post_combine_rmsnorm; treat as fused-only for storage and AOT.
        self._skip_staged = self._bundle_plan.fused_only or self.post_combine_rmsnorm
        self._post_combine_buffers = None
        if self.post_combine_quant_fp8:
            pc_cap = max((self.mtpr, *self._bundle_plan.small_m_mtprs))
            self._post_combine_buffers = (
                torch.empty((pc_cap, self.model_dim), dtype=torch.float8_e4m3fn, device=self.dev),
                torch.empty((pc_cap, self.model_dim // 32), dtype=torch.uint8, device=self.dev),
            )
        self._active_bundle_entry = None
        self.max_recv = self.world_size * self.mtpr
        compact = not self._bundle_plan.fixed_slot_dispatch
        # Compact Stage1 always uses the deterministic runtime fanout protocol.
        # Keeping this wire format identical for every MAX-MTPR bucket is what
        # makes uneven-rank dynamic prefill safe.
        capacity_tile_m = 128 if compact else 32
        self._s1_fixed_slot = not compact
        self._s1_scale_dim = self.model_dim // 32
        # fmt: off
        self.comb_cfg = FlyDSLDispatchCombineConfig(rank=self.rank, world_size=self.world_size,
            hidden_dim=self.model_dim, max_num_inp_token_per_rank=self.mtpr, num_experts_per_rank=self.epr,
            num_experts_per_token=self.topk, combine_dtype=torch.bfloat16,
            dispatch_dtype=self._a_torch_dtype, scale_dim=self._s1_scale_dim, scale_type_size=1,
            enable_std_moe=False, enable_group_major=True, gm_unit_size=capacity_tile_m,
            gm_scheme=mega_scheme, gm_compact=compact,
            gm_indexed_payload=compact and self.mtpr >= INDEXED_PAYLOAD_MIN_MTPR,
            max_total_recv_tokens=self.world_size, device=self.dev.index)
        # fmt: on
        if self.post_gemm2_rmsnorm:
            # The norm's extra read of every route row is latency-bound; one block per CU hides it.
            self.comb_cfg.combine_block_num = torch.cuda.get_device_properties(
                self.dev
            ).multi_processor_count
            self.comb_cfg.combine_warp_num_per_block = 8
        self._build_route_arenas()
        # A fused_only / post_combine_rmsnorm plan skips staged operator construction.
        self.comb_op = None if self._skip_staged else self._staged_comb_op()
        torch.cuda.synchronize()
        ms.shmem_barrier_all()
        # Contiguous copies of strided weights live as long as the instance: a graph captured with
        # them keeps their pointers even after another bind_weights() call.
        self._construction_weights = contiguous_weights((w1, w1_scale, w2, w2_scale))
        w1, w1_scale, w2, w2_scale = self._construction_weights
        self._weight_spec = weight_spec(self._construction_weights)
        self.w2 = w2
        self.w2_scale = w2_scale
        self._build_fused_stage1(w1, w1_scale)
        self._build_fused_stage2()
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
                max_tok_per_rank=self.mtpr,
                mega_scheme=mega_scheme,
                swiglu_limit=self.swiglu_limit,
                state_slots=self.large_m_state_slots,
                payload_arena=self._payload_arena if self._large_m_shares_payload else None,
                s1_output_arena=self._s1_output_arena,
                combine_input=self._combine_input,
                # The large-input route quantizes its bf16 input into the staged quant buffers.
                quant_buffers=(self._s1_quant_x, self._s1_quant_scale),
                device=self.dev.index,
                post_gemm2_rmsnorm=self.post_gemm2_rmsnorm,
                post_gemm2_rms_zero_centered=self.post_gemm2_rms_zero_centered,
                w1_gate_up_separated=self.w1_gate_up_separated,
                act=self.act,
                situ_beta=self.situ_beta,
                situ_linear_beta=self.situ_linear_beta,
                post_combine_rmsnorm=self.post_combine_rmsnorm,
                post_combine_rms_zero_centered=self.post_combine_rms_zero_centered,
                post_combine_add_residual=self.post_combine_add_residual,
                post_combine_quant_fp8=self.post_combine_quant_fp8,
                post_combine_buffers=self._pc_bufs(self.mtpr),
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
                    act=self.act,
                    situ_beta=self.situ_beta,
                    situ_linear_beta=self.situ_linear_beta,
                    payload_arena=self._payload_arena if m in self._small_m_shared else None,
                    s1_output_arena=self._s1_output_arena,
                    combine_input=self._combine_input if m in self._small_m_shared else None,
                    bf16_wire=combine_wire == "bf16",
                    device=self.dev.index,
                    m31_full_a4w4=self._m31_full_a4w4,
                    m31_rank_xor=m31_rank_xor,
                    post_combine_rmsnorm=self.post_combine_rmsnorm,
                    post_combine_rms_zero_centered=self.post_combine_rms_zero_centered,
                    post_combine_add_residual=self.post_combine_add_residual,
                    post_combine_quant_fp8=self.post_combine_quant_fp8,
                    post_combine_buffers=self._pc_bufs(m),
                )
                for m in self._bundle_plan.small_m_mtprs
            ]
        if self.rank == 0:
            plan = self._bundle_plan
            logger.info(
                "MegaMoEV2 mtpr=%d experts=%d topk=%d: %s%s%s",
                self.mtpr, self.experts, self.topk,
                "fused routes only (no staged route)" if self._skip_staged
                else f"staged route ({'fixed-slot' if self._s1_fixed_slot else 'compact'})",
                f", small-input capacities {plan.small_m_mtprs}" if plan.small_m_mtprs else "",
                ", large-input route" if plan.large_m else "",
            )
            if self.large_m_dropped:
                logger.warning("MegaMoEV2 combine_wire='bf16': large-input route not built (FP8 combine only)")

    @property
    def small_m_mtpr(self) -> int:
        """Largest max_tokens the small-input route serves (0 when not built)."""
        return self._bundle_plan.small_m_mtprs[-1] if self._small_m_runtimes else 0

    def forward_small_m(self, x_bf16, wts, topk_ids, *, max_tokens, stream=None, slice_output=True,
        post_combine_rms_weight=None, post_combine_rms_eps=1e-6, residual=None, residual_out=None,
        out_fp8=None, out_scale=None):
        """forward() for a call the small-input route must serve; kept for existing callers.

        ``topk_ids`` may contain -1 (skipped, contributing zero).
        """
        if not self._small_m_runtimes:
            raise RuntimeError("this instance has no small-input route")
        if int(max_tokens) > self.small_m_mtpr:
            raise ValueError(f"{max_tokens} tokens exceed the largest small-input mtpr {self.small_m_mtpr}")
        return self.forward(
            x_bf16, wts, topk_ids, stream=stream, slice_output=slice_output,
            mask_invalid_slots=True, max_tokens=max_tokens,
            post_combine_rms_weight=post_combine_rms_weight, post_combine_rms_eps=post_combine_rms_eps,
            residual=residual, residual_out=residual_out, out_fp8=out_fp8, out_scale=out_scale,
        )

    @property
    def large_m_available(self) -> bool:
        """Whether this instance built the large-input route."""
        return self._large_m is not None

    def _route(self, run_tokens, max_tokens, *, small_m=True):
        """(route, capacity) of this call; see MegaMoEBundlePlan.route_for.

        ``max_tokens`` is the call's row count on its largest EP rank (counting
        graph padding), identical on every rank. Without it the route depends on
        the instance capacity alone, never on this rank's own row count.
        """
        if max_tokens is not None:
            max_tokens = int(max_tokens)
            if not run_tokens <= max_tokens <= self.mtpr:
                raise ValueError(
                    f"max_tokens={max_tokens} must be in [{run_tokens} (this rank's rows), {self.mtpr}]"
                )
        # Without max_tokens: the staged route (fixed-slot or compact), or on a fused_only plan the instance capacity.
        return self._bundle_plan.route_for_call(max_tokens, small_m=small_m)

    def _small_m_runtime(self, capacity):
        return self._small_m_runtimes[self._bundle_plan.small_m_mtprs.index(capacity)]

    def m_tile(self, max_tokens: int | None = None, run_tokens: int | None = None) -> int:
        """Rows of one expert m-tile (the Stage1 sort_block_m) of the config forward(max_tokens=max_tokens)
        launches on a rank with ``run_tokens`` rows (default: ``max_tokens``, the call's largest rank, or the
        instance capacity when both are None).

        The route and its config are selected as forward() selects them: the large-input route by
        ``max_tokens`` (the same on every rank), the small-input and staged routes by this rank's rows;
        ``max_tokens=None`` keeps forward()'s staged route (on a fused_only plan, a call of the instance
        capacity). Describes forward() only, not forward_prequant().
        """
        max_tokens = None if max_tokens is None else int(max_tokens)
        if run_tokens is None:
            run_tokens = self.mtpr if max_tokens is None else max_tokens
        run_tokens = int(run_tokens)
        route, capacity = self._route(run_tokens, max_tokens)
        if route == ROUTE_LARGE_M:
            config = self._large_m.launch_config(max_tokens)
        elif route == ROUTE_SMALL_M:
            config = self._small_m_runtime(capacity).launch_config(run_tokens)
        else:
            config = self._staged_entry(run_tokens).config
        return config.stage1.sort_block_m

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
    def _s1_w1(self):
        return self._bound_w1

    @_s1_w1.setter
    def _s1_w1(self, value):
        self._bound_w1 = value
        for runtime in self._fused_runtimes():
            runtime._s1_w1 = value

    @property
    def _s1_w1_scale(self):
        return self._bound_w1_scale

    @_s1_w1_scale.setter
    def _s1_w1_scale(self, value):
        self._bound_w1_scale = value
        for runtime in self._fused_runtimes():
            runtime._s1_w1_scale = value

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
        """Bind weights for the main path and the optional small- and large-input runtimes."""
        weights = (w1, w1_scale, w2, w2_scale)
        # Everything that can refuse runs before any binding changes, so a refusal leaves the main,
        # small- and large-input paths on the previous weights together.
        self._check_w1_tags(w1, w1_scale)
        check_bindable(weights, self._weight_spec)
        for runtime in self._small_m_runtimes:
            runtime.w2_dispatch_table(w2, w2_scale)
        # The setters bind the small- and large-input routes too.
        self._s1_w1 = w1.view(torch.uint8)
        self._s1_w1_scale = w1_scale.view(torch.uint8)
        self.w2 = w2
        self.w2_scale = w2_scale

    def bind_layer(self, layer_slot: int, w1, w1_scale, w2, w2_scale) -> None:
        """Bind a stable layer slot and its weights without resetting state; a refused
        slot or weight binding changes neither."""
        if self._large_m is not None and not 0 <= int(layer_slot) < self._large_m.state_slots:
            raise ValueError(f"layer_slot={layer_slot} outside [0, {self._large_m.state_slots})")
        self.bind_weights(w1, w1_scale, w2, w2_scale)
        self.select_layer_state(layer_slot)

    def preload_aot_bundles(self):
        """Load the paired Stage1 and Stage2 production bundles, and the small- and
        large-input kernels when this instance built them.

        Building an instance never preloads; without this call each kernel loads
        at its first launch. A fused_only instance (no staged route) and a full
        M3.1 A4W4 instance load their fused routes' kernels only."""
        if not (self._m31_full_a4w4 or self._skip_staged):
            self.preload_stage1_bundle()
            self.preload_stage2_bundle()
        for runtime in self._small_m_runtimes:
            runtime.preload_aot_bundle()
        if self._large_m is not None:
            self._large_m.preload_aot_bundle()

    def _build_route_arenas(self):
        """One payload arena and one GEMM1-output arena for every route of the plan.

        An instance has one call in flight, and every route rewrites or masks
        this data before it reads it and finishes reading it before the closing
        all-rank barrier of its call, so routes reuse one copy; each keeps its
        own counters, epochs and flags. Sized for the largest route.

        A fused runtime whose launch can end before its peers finished reading
        their payload (EP4 V4.1-Flash: comb_tok_wait, tok_done) keeps its own
        payload: a rank that left it early may already dispatch its next call,
        of any route, into its peers. The small-input runtimes also keep their
        own combine input, whose rows their combine leaves poisoned
        (bf16_head_tokens). The GEMM1 output is rank-local, so it stays shared,
        sized for each route's output dtype. Full M3.1 A4W4 writes packed
        FP4 like the staged A4W4 route; other fused routes write FP8.

        A fused_only plan (no staged route) leaves the staged route out of both
        arenas: its operator, dispatch workspace and GEMM1 output are built only
        at a pinned staged call, with storage of their own (_staged_route). The
        combine input stays sized for the instance capacity, which the
        large-input route shares.
        """
        self._payload_arena = None
        self._s1_output_arena = None
        self._combine_input = None
        self._large_m_shares_payload = False
        self._small_m_shared = ()
        plan = self._bundle_plan
        if not plan.small_m_mtprs and not plan.large_m:
            return
        cfg = self.comb_cfg
        capacities = [
            group_major_capacity(
                world_size=self.world_size,
                hidden_dim=self.model_dim,
                max_tok_per_rank=self.mtpr,
                experts_per_rank=self.epr,
                topk=self.topk,
                data_type=cfg.dispatch_dtype,
                unit_size=cfg.gm_unit_size,
                scale_dim=cfg.scale_dim,
                scale_type_size=cfg.scale_type_size,
                compact=cfg.gm_compact,
                indexed_payload=cfg.gm_indexed_payload,
            )
        ]
        fused = {
            "world_size": self.world_size,
            "model_dim": self.model_dim,
            "inter_dim": self.inter_dim,
            "experts": self.experts,
            "topk": self.topk,
            "a_dtype": self._a_dtype,
        }
        # capacities: the routes sharing the payload arena; route_outputs: (GEMM1 output rows, dtype) of every route.
        route_outputs = [(capacities[0][0], self._a_dtype)]
        if self._skip_staged:
            capacities, route_outputs = [], []
        if plan.large_m:
            from .mega_moe_large_m import LargeMRuntime

            capacity = LargeMRuntime.payload_capacity(max_tok_per_rank=self.mtpr, **fused)
            route_outputs.append((capacity[0], "fp8"))
            self._large_m_shares_payload = LargeMRuntime.ends_all_ranks(
                max_tok_per_rank=self.mtpr, **fused
            )
            if self._large_m_shares_payload:
                capacities.append(capacity)
        if plan.small_m_mtprs:
            from .mega_moe_small_m import SmallMRuntime

            self._small_m_shared = tuple(
                m
                for m in plan.small_m_mtprs
                if self._m31_full_a4w4 or SmallMRuntime.ends_all_ranks(max_tok_per_rank=m, **fused)
            )
            for m in plan.small_m_mtprs:
                capacity = SmallMRuntime.payload_capacity(max_tok_per_rank=m, **fused)
                route_outputs.append((capacity[0], "fp4" if self._m31_full_a4w4 else "fp8"))
                if m in self._small_m_shared:
                    capacities.append(capacity)
        self._payload_arena = GroupMajorPayloadArena(capacities) if capacities else None
        out_bytes, osd_bytes = (
            max(sizes)
            for sizes in zip(
                *(stage1_output_nbytes(nvm, self.inter_dim, dt) for nvm, dt in route_outputs)
            )
        )
        self._s1_output_arena = (
            torch.zeros(out_bytes, dtype=torch.uint8, device=self.dev),
            torch.zeros(osd_bytes, dtype=torch.uint8, device=self.dev),
        )
        # Every route writes a peer's combine input only after that peer has
        # entered the same call and reads its own before the call ends, so one
        # copy sized for the route of largest capacity serves all of them.
        comb_mtprs = ((self.mtpr,) if (not self._skip_staged or plan.large_m) else ()) + self._small_m_shared
        self._combine_input = (
            FlyDSLDispatchCombineIntraNodeOp.allocate_combine_input(
                [replace(cfg, max_num_inp_token_per_rank=m) for m in comb_mtprs]
            )
            if comb_mtprs
            else None
        )

    def _build_fused_stage1(self, w1, w1_scale):
        self.sort_block_m = 32
        self._s1_w1 = w1.contiguous().view(torch.uint8)
        self._s1_w1_scale = w1_scale.contiguous().view(torch.uint8)
        if self._a_dtype == "fp4":
            self._s1_quant_x = torch.empty(
                self.mtpr,
                self.model_dim // 2,
                dtype=torch.uint8,
                device=self.dev,
            ).view(torch.float4_e2m1fn_x2)
        else:
            self._s1_quant_x = torch.empty(
                self.mtpr,
                self.model_dim,
                dtype=torch.float8_e4m3fn,
                device=self.dev,
            )
        self._s1_quant_scale = torch.empty(
            self.mtpr,
            self._s1_scale_dim,
            dtype=torch.uint8,
            device=self.dev,
        )
        self._s1_op = None
        if not self._skip_staged:
            self._staged_route()

    def _staged_comb_op(self):
        """The staged route's dispatch/combine operator. A fused_only plan's payload arena leaves the staged
        route out, so its operator (built at a pinned staged call) keeps its own payload."""
        return FlyDSLDispatchCombineIntraNodeOp(
            self.comb_cfg,
            gm_payload_arena=None if self._bundle_plan.fused_only else self._payload_arena,
            combine_input=self._combine_input,
        )

    def _staged_route(self):
        """Build the staged route's operator, dispatch workspace and GEMM1 output once: with the instance, or on
        a fused_only plan at the first pinned staged call (tests only; every rank, outside a CUDA graph capture,
        with storage of their own)."""
        if self._s1_op is not None:
            return
        arena = self._s1_output_arena
        if self._bundle_plan.fused_only:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("the first staged call of a fused_only instance cannot be captured")
            arena = None
            self.comb_op = self._staged_comb_op()
            torch.cuda.synchronize()
            ms.shmem_barrier_all()
        from .mega_moe_prepare import (
            preload_mega_moe_prepare,
            run_mega_moe_prepare,
        )
        from .mega_moe_stage1 import (
            preload_mega_moe_stage1_bundle,
            run_mega_moe_stage1,
            run_mega_moe_stage1_bundle,
        )

        op = self.comb_op._gm
        assert op is not None, "combine op was built without enable_group_major"
        expected_indexed_payload = (
            not self._s1_fixed_slot and self.mtpr >= INDEXED_PAYLOAD_MIN_MTPR
        )
        if op.indexed_payload != expected_indexed_payload:
            raise ValueError("group-major payload layout disagrees with Stage1")
        self._s1_op = op
        # Payload capacity follows the largest SBM; metadata covers the smallest tile.
        metadata_blocks = (op.num_valid_max + self.sort_block_m - 1) // self.sort_block_m
        if metadata_blocks > op.max_blocks:
            op.max_blocks = metadata_blocks
            op.sorted_expert_ids = torch.zeros(metadata_blocks, dtype=torch.int32, device=self.dev)
            op.tile_row_base = torch.zeros(metadata_blocks, dtype=torch.int32, device=self.dev)
        self._s1_tile_input_base = torch.zeros(
            metadata_blocks, dtype=torch.int32, device=self.dev
        )
        self._s1_nvm = op.num_valid_max
        self._s1_cap = op.ll_cap
        self._s1_tile_state_stride = metadata_blocks
        self._s1_epoch_parity = torch.zeros(1, dtype=torch.int32, device=self.dev)
        self._s1_epoch_expected = torch.zeros(2, dtype=torch.int32, device=self.dev)
        self._s1_num_cu = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
        self._s1_prepare_cu_capacity = max(
            entry.config.stage1.num_dispatch_cu for entry in self._bundle_plan.entries
        )
        # Quant is shorter than compact prepare.  Limiting its resident CTA
        # population keeps it under prepare's critical path without letting
        # quant saturate all CUs and stretch the histogram/P2P allgather.
        # Keep one artifact/workspace capacity for every token bucket while the
        # config selects the useful quant CTA count.  Large prefill batches need
        # more than 64 CTAs; small batches continue to launch only their useful
        # subset and do not pay for the capacity.
        self._s1_quant_cu_capacity = self._s1_num_cu
        self._allocate_dispatch_workspace(op, metadata_blocks)
        self._s1_mega = run_mega_moe_stage1
        self._s1_mega_bundle = run_mega_moe_stage1_bundle
        self._s1_preload_bundle = preload_mega_moe_stage1_bundle
        self._s1_prepare = run_mega_moe_prepare
        self._s1_preload_prepare = preload_mega_moe_prepare

        v = op._ll_views()
        self._s1_rx = v["rx_em"]
        self._s1_scale_i32 = v["scale_em_i32"]
        self._s1_rx_kernel = (
            self._s1_rx.view(torch.uint8)
            if self._a_dtype == "fp4"
            else self._s1_rx
        )
        self._s1_scale_kernel = (
            self._s1_scale_i32.view(torch.uint8)
            if self._a_dtype == "fp4"
            else self._s1_scale_i32
        )

        self._s1_out, self._s1_osd = stage1_output_buffers(
            self._s1_nvm, self.inter_dim, self.dev, self._a_dtype, arena
        )
        self._s1_out_kernel = (
            self._s1_out.view(torch.uint8) if self._a_dtype == "fp4" else self._s1_out
        )
        self._build_v2_disp_table()

    def _allocate_dispatch_workspace(self, op, metadata_blocks):
        total_experts = self.world_size * self.epr
        total_segments = total_experts + self.world_size
        tile_state_blocks = 2 * metadata_blocks
        workspace = {
            "local_hist": torch.zeros(total_segments, dtype=torch.int32, device=self.dev),
            "block_hist": torch.empty(
                self._s1_num_cu * total_segments,
                dtype=torch.int32,
                device=self.dev,
            ),
            "pair_order": torch.empty(self.mtpr * self.topk, dtype=torch.int32, device=self.dev),
            "route_segment": torch.empty(
                self.mtpr * self.topk, dtype=torch.int32, device=self.dev
            ),
            "pair_base": torch.empty(total_segments, dtype=torch.int32, device=self.dev),
            "pair_ready": torch.zeros(2, dtype=torch.int32, device=self.dev),
            # Fixed Stage1 launch size depends on both grid_mult and dispatch CUs.
            # Keep independent epochs for every role geometry so dynamic shapes
            # cannot split one physical launch across two generations.
            "entry_count": torch.zeros(
                fixed_stage1_epoch_slot_count(self._s1_num_cu),
                dtype=torch.int64,
                device=self.dev,
            ),
            "epoch_gate": torch.zeros(
                fixed_stage1_epoch_slot_count(self._s1_num_cu),
                dtype=torch.int32,
                device=self.dev,
            ),
            # Fused prepare is keyed by (route workers, quant workers).  Each
            # key has a fixed launch grid, so its generation counter remains
            # valid when dynamic token shapes alternate under CUDA Graphs.
            "prep_entry_count": torch.zeros(
                (self._s1_prepare_cu_capacity + 1)
                * (self._s1_quant_cu_capacity + 1),
                dtype=torch.int64,
                device=self.dev,
            ),
            "prep_epoch_gate": torch.zeros(
                (self._s1_prepare_cu_capacity + 1)
                * (self._s1_quant_cu_capacity + 1),
                dtype=torch.int32,
                device=self.dev,
            ),
            "pair_order_ready": torch.zeros(2, dtype=torch.int32, device=self.dev),
            "work_head": torch.zeros(8 * 16, dtype=torch.int32, device=self.dev),
            "work_tail": torch.zeros(1, dtype=torch.int32, device=self.dev),
            "expert_tile_end": torch.empty(self.epr, dtype=torch.int32, device=self.dev),
            "max_expert_tiles": torch.zeros(1, dtype=torch.int32, device=self.dev),
            "payload_chunk_done": torch.zeros(total_segments, dtype=torch.int32, device=self.dev),
            "payload_blocks_per_destination": torch.zeros(self.world_size, dtype=torch.int32, device=self.dev),
            "payload_chunks_per_destination": torch.zeros(self.world_size, dtype=torch.int32, device=self.dev),
            # Count/fill phase counters are keyed by the same (prepare, quant)
            # shape as PREP_ENTRY_COUNT.  Different dynamic quant grids may
            # share route-worker count P, but must never share a phase counter.
            "group_done": torch.zeros(
                (self._s1_prepare_cu_capacity + 1)
                * (self._s1_quant_cu_capacity + 1),
                dtype=torch.int32,
                device=self.dev,
            ),
        }
        initial_pairs = []
        for destination in range(self.world_size):
            mask = (
                int(self._initial_fanout_masks[destination])
                if destination < len(self._initial_fanout_masks)
                else 0
            )
            if mask:
                if mask.bit_count() != 2:
                    raise ValueError("runtime fanout currently requires expert pairs")
                pair_a = (mask & -mask).bit_length() - 1
                pair_b = (mask ^ (1 << pair_a)).bit_length() - 1
                initial_pairs.append(pair_a | (pair_b << 8) | (1 << 16))
            else:
                initial_pairs.append(0)
        workspace["fanout_pair_config"] = torch.tensor(
            initial_pairs * 2, dtype=torch.int32, device=self.dev
        )
        # The full source histogram is small (392 int32 values for V4-Pro) and
        # lets every rank derive every destination offset without a base
        # push-back round trip.  The legacy compact matrix uses only the prefix.
        workspace["bigcnt"] = _zeroed_sym(
            (self.world_size * total_segments,), torch.int32
        )
        workspace["count_done"] = _zeroed_sym((2 * self.world_size,), torch.int32)
        workspace["my_base"] = _zeroed_sym((total_experts,), torch.int32)
        workspace["group_base"] = _zeroed_sym((total_experts,), torch.int32)
        workspace["plan_ready"] = _zeroed_sym((2 * self.world_size,), torch.int32)
        workspace["launch_ready"] = _zeroed_sym((self.world_size,), torch.int32)
        workspace["tile_ready"] = _zeroed_sym((tile_state_blocks,), torch.int32)
        workspace["tile_expected"] = _zeroed_sym((tile_state_blocks,), torch.int32)
        workspace["ready_tile_queue"] = _zeroed_sym((tile_state_blocks,), torch.int32)
        workspace["ready_tile_epoch"] = _zeroed_sym((tile_state_blocks,), torch.int32)
        workspace["ready_tile_tail"] = _zeroed_sym((2,), torch.int32)
        workspace["payload_ready_rows"] = _zeroed_sym((1,), torch.int32)
        ms.shmem_barrier_all()
        for name in (
            "bigcnt",
            "count_done",
            "plan_ready",
            "launch_ready",
            "tile_ready",
            "tile_expected",
            "ready_tile_queue",
            "ready_tile_epoch",
            "ready_tile_tail",
            "payload_ready_rows",
        ):
            workspace[f"p2p_{name}"] = op._p2p_table(workspace[name])
        self._s1_dispatch_workspace = workspace

    def _build_v2_disp_table(self):
        op = self._s1_op
        workspace = self._s1_dispatch_workspace
        table = [0] * DISPATCH_TABLE_SIZE
        op_slots = {
            DispatchSlot.P2P_TOKEN: "p2p_rx_em",
            DispatchSlot.P2P_SCALE: "p2p_scale_em",
            DispatchSlot.P2P_WEIGHT: "p2p_wts_em",
            DispatchSlot.P2P_SRCMAP: "p2p_srcmap_em",
            DispatchSlot.SORTED_EXPERT: "sorted_expert_ids",
            DispatchSlot.TILE_ROW_BASE: "tile_row_base",
            DispatchSlot.NUM_VALID: "num_valid",
            DispatchSlot.SRCMAP: "srcmap_em",
            DispatchSlot.RUNNING: "running",
            DispatchSlot.P2P_RUNNING: "p2p_running",
        }
        workspace_slots = {
            DispatchSlot.PAIR_BASE: "pair_base",
            DispatchSlot.LOCAL_HIST: "local_hist",
            DispatchSlot.BLOCK_HIST: "block_hist",
            DispatchSlot.COUNT_MATRIX: "bigcnt",
            DispatchSlot.P2P_COUNT_MATRIX: "p2p_bigcnt",
            DispatchSlot.COUNT_DONE: "count_done",
            DispatchSlot.P2P_COUNT_DONE: "p2p_count_done",
            DispatchSlot.TASK_ROW_BASE: "my_base",
            DispatchSlot.GROUP_TASK_BASE: "group_base",
            DispatchSlot.PAIR_ORDER: "pair_order",
            DispatchSlot.ROUTE_SEGMENT: "route_segment",
            DispatchSlot.P2P_PLAN_READY: "p2p_plan_ready",
            DispatchSlot.PLAN_READY: "plan_ready",
            DispatchSlot.PAIR_READY: "pair_ready",
            DispatchSlot.ENTRY_COUNT: "entry_count",
            DispatchSlot.EPOCH_GATE: "epoch_gate",
            DispatchSlot.PREP_ENTRY_COUNT: "prep_entry_count",
            DispatchSlot.PREP_EPOCH_GATE: "prep_epoch_gate",
            DispatchSlot.PAIR_ORDER_READY: "pair_order_ready",
            DispatchSlot.WORK_HEAD: "work_head",
            DispatchSlot.WORK_TAIL: "work_tail",
            DispatchSlot.EXPERT_TILE_END: "expert_tile_end",
            DispatchSlot.GROUP_DONE: "group_done",
            DispatchSlot.LAUNCH_READY: "launch_ready",
            DispatchSlot.P2P_LAUNCH_READY: "p2p_launch_ready",
            DispatchSlot.MAX_EXPERT_TILES: "max_expert_tiles",
            DispatchSlot.PAYLOAD_CHUNK_DONE: "payload_chunk_done",
            DispatchSlot.TILE_READY: "tile_ready",
            DispatchSlot.P2P_TILE_READY: "p2p_tile_ready",
            DispatchSlot.TILE_EXPECTED: "tile_expected",
            DispatchSlot.P2P_TILE_EXPECTED: "p2p_tile_expected",
            DispatchSlot.FANOUT_PAIR_CONFIG: "fanout_pair_config",
            DispatchSlot.READY_TILE_QUEUE: "ready_tile_queue",
            DispatchSlot.P2P_READY_TILE_QUEUE: "p2p_ready_tile_queue",
            DispatchSlot.READY_TILE_EPOCH: "ready_tile_epoch",
            DispatchSlot.P2P_READY_TILE_EPOCH: "p2p_ready_tile_epoch",
            DispatchSlot.READY_TILE_TAIL: "ready_tile_tail",
            DispatchSlot.P2P_READY_TILE_TAIL: "p2p_ready_tile_tail",
            DispatchSlot.PAYLOAD_READY_ROWS: "payload_ready_rows",
            DispatchSlot.P2P_PAYLOAD_READY_ROWS: "p2p_payload_ready_rows",
            DispatchSlot.PAYLOAD_BLOCKS_PER_DESTINATION: "payload_blocks_per_destination",
            DispatchSlot.PAYLOAD_CHUNKS_PER_DESTINATION: "payload_chunks_per_destination",
        }
        for slot, name in op_slots.items():
            table[slot] = getattr(op, name).data_ptr()
        for slot, name in workspace_slots.items():
            table[slot] = workspace[name].data_ptr()
        table[DispatchSlot.TILE_INPUT_BASE] = self._s1_tile_input_base.data_ptr()
        if any(pointer == 0 for pointer in table):
            raise RuntimeError("incomplete MegaMoE dispatch table")
        self._s1_disp = torch.tensor(table, dtype=torch.int64, device=self.dev)

    def preload_stage1_bundle(self):
        """Load every production Stage1/prepare variant without GPU dispatch."""
        self._staged_route()
        stream = fx.Stream(torch.cuda.current_stream().cuda_stream)
        for entry in self._bundle_plan.entries:
            config = entry.config.stage1
            bucket = entry.token_bucket
            if self._s1_fixed_slot:
                continue
            prepare_blocks = max(
                1, min(config.num_dispatch_cu, (bucket + 63) // 64)
            )
            quant_groups = bucket * self._s1_scale_dim
            quant_blocks = min(
                self._s1_quant_cu_capacity,
                config.prepare_quant_cu,
                (quant_groups + 511) // 512,
            )
            for preload_quant_blocks in sorted({0, quant_blocks}):
                self._s1_preload_prepare(
                    fx.Int64(self._s1_disp.data_ptr()),
                    fx.Int32(bucket),
                    fx.Int64(0),
                    fx.Int64(self._s1_epoch_parity.data_ptr()),
                    fx.Int64(self._s1_epoch_expected.data_ptr()),
                    fx.Int64(0),
                    fx.Int64(0),
                    fx.Int64(0),
                    stream,
                    rank=self.rank,
                    experts_per_rank=self.epr,
                    fuse_npes=self.world_size,
                    fuse_topk=self.topk,
                    fuse_mtpr=self.mtpr,
                    sort_block_m=config.sort_block_m,
                    num_dispatch_cu=config.num_dispatch_cu,
                    num_prepare_cu=prepare_blocks,
                    num_quant_cu=preload_quant_blocks,
                    quant_cu_capacity=self._s1_quant_cu_capacity,
                    quant_mode=self._a_dtype,
                    model_dim=self.model_dim,
                    payload_chunk_rows=config.payload_chunk_rows,
                    tile_state_stride=self._s1_tile_state_stride,
                )

        op = self._s1_op
        self._s1_preload_bundle(
            self._s1_out_kernel,
            self._s1_rx_kernel,
            self._s1_w1,
            self._s1_scale_kernel,
            self._s1_w1_scale,
            op.tile_row_base,
            op.sorted_expert_ids,
            op.num_valid,
            self._s1_osd,
            fx.Int32(self._s1_nvm),
            fx.Int64(self._s1_disp.data_ptr()),
            fx.Int32(1),
            fx.Int64(0),
            fx.Int64(0),
            fx.Int64(0),
            fx.Int64(0),
            fx.Int64(self._s1_epoch_parity.data_ptr()),
            fx.Int64(self._s1_epoch_expected.data_ptr()),
            0,
            stream,
            model_dim=self.model_dim,
            inter_dim=self.inter_dim,
            rank=self.rank,
            experts_per_rank=self.epr,
            fuse_npes=self.world_size,
            fuse_topk=self.topk,
            fuse_cap=self._s1_cap,
            fuse_mtpr=self.mtpr,
            fuse_scale_dim=self._s1_scale_dim,
            fixed_slot_dispatch=self._s1_fixed_slot,
            num_cu=self._s1_num_cu,
            tile_state_stride=self._s1_tile_state_stride,
            variants=self._bundle_plan.stage1_variants,
            swiglu_limit=self.swiglu_limit,
            act=self.act, situ_beta=self.situ_beta, situ_linear_beta=self.situ_linear_beta,
            a_dtype=self._a_dtype,
            out_dtype=self._a_dtype,
            w1_gate_up_separated=self.w1_gate_up_separated,
        )

    def _staged_entry(self, run_tokens: int):
        """The staged route's bundle entry for a call with ``run_tokens`` rows on
        this rank: what `_select_config` launches and `m_tile` reads."""
        return self._bundle_plan.entry_for_tokens(run_tokens)

    def _select_config(self, tokens: int) -> MegaMoEConfig:
        entry = self._staged_entry(tokens)
        config = entry.config
        self._active_bundle_entry = entry
        self._active_config = config
        return config

    def _run_compact_prepare(
        self, topk_ids, cur_tok, config, stream, *, quant_input=None
    ):
        if self._s1_fixed_slot:
            return
        self._staged_route()
        if topk_ids.dtype != torch.int32 or not topk_ids.is_contiguous():
            raise ValueError("topk_ids must be contiguous int32")
        if tuple(topk_ids.shape) != (cur_tok, self.topk):
            raise ValueError(f"topk_ids must have shape ({cur_tok}, {self.topk})")
        entry = self._active_bundle_entry
        compile_tokens = (
            entry.token_bucket
            if entry is not None and entry.config.stage1 == config
            else cur_tok
        )
        prepare_blocks = (compile_tokens + 63) // 64
        prepare_blocks = max(1, min(config.num_dispatch_cu, prepare_blocks))
        quant_blocks = 0
        quant_input_ptr = 0
        quant_output_ptr = 0
        quant_scale_ptr = 0
        if quant_input is not None:
            if quant_input.dtype != torch.bfloat16 or not quant_input.is_contiguous():
                raise ValueError("quant_input must be contiguous bfloat16")
            if tuple(quant_input.shape) != (cur_tok, self.model_dim):
                raise ValueError(
                    f"quant_input must have shape ({cur_tok}, {self.model_dim})"
                )
            quant_groups = compile_tokens * self._s1_scale_dim
            quant_blocks = min(
                self._s1_quant_cu_capacity,
                config.prepare_quant_cu,
                (quant_groups + 511) // 512,
            )
            quant_input_ptr = quant_input.data_ptr()
            quant_output_ptr = self._s1_quant_x.data_ptr()
            quant_scale_ptr = self._s1_quant_scale.data_ptr()
        self._s1_prepare(
            fx.Int64(self._s1_disp.data_ptr()),
            fx.Int32(cur_tok),
            fx.Int64(topk_ids.data_ptr()),
            fx.Int64(self._s1_epoch_parity.data_ptr()),
            fx.Int64(self._s1_epoch_expected.data_ptr()),
            fx.Int64(quant_input_ptr),
            fx.Int64(quant_output_ptr),
            fx.Int64(quant_scale_ptr),
            stream,
            rank=self.rank,
            experts_per_rank=self.epr,
            fuse_npes=self.world_size,
            fuse_topk=self.topk,
            fuse_mtpr=self.mtpr,
            sort_block_m=config.sort_block_m,
            num_dispatch_cu=config.num_dispatch_cu,
            num_prepare_cu=prepare_blocks,
            num_quant_cu=quant_blocks,
            quant_cu_capacity=self._s1_quant_cu_capacity,
            quant_mode=self._a_dtype,
            model_dim=self.model_dim,
            payload_chunk_rows=config.payload_chunk_rows,
            tile_state_stride=self._s1_tile_state_stride,
        )
    def _run_fused_stage1(
        self,
        x,
        wts,
        scales,
        topk_ids,
        stream=None,
        config: Stage1Config | None = None,
        *,
        prepared: bool = False,
    ):
        if stream is None:
            stream = fx.Stream(torch.cuda.current_stream().cuda_stream)
        elif hasattr(stream, "cuda_stream"):
            stream = fx.Stream(stream.cuda_stream)
        cur_tok = int(x.shape[0])
        if cur_tok > self.mtpr:
            raise ValueError(f"run_tokens={cur_tok} > max_tok_per_rank={self.mtpr}")
        if x.dtype != self._a_torch_dtype or not x.is_contiguous():
            raise ValueError(f"x must be contiguous {self._a_torch_dtype}")
        if tuple(x.shape) != (cur_tok, self._a_view_dim):
            raise ValueError(f"x must have shape ({cur_tok}, {self._a_view_dim})")
        if wts.dtype != torch.float32 or not wts.is_contiguous():
            raise ValueError("wts must be contiguous float32")
        if tuple(wts.shape) != (cur_tok, self.topk):
            raise ValueError(f"wts must have shape ({cur_tok}, {self.topk})")
        if topk_ids.dtype != torch.int32 or not topk_ids.is_contiguous():
            raise ValueError("topk_ids must be contiguous int32")
        if tuple(topk_ids.shape) != (cur_tok, self.topk):
            raise ValueError(f"topk_ids must have shape ({cur_tok}, {self.topk})")
        # Other 1-byte dtypes would be read as E8M0 exponents without error.
        if scales.dtype not in (torch.uint8, dtypes.fp8_e8m0):
            raise ValueError(f"scales must be E8M0 (uint8 or {dtypes.fp8_e8m0}), got {scales.dtype}")
        if not scales.is_contiguous() or scales.device != self.dev:
            raise ValueError(f"scales must be contiguous on {self.dev}")
        if any(t.device != self.dev for t in (x, wts, topk_ids)):
            raise ValueError(f"x, wts and topk_ids must be on {self.dev}")
        if tuple(scales.shape) != (cur_tok, self._s1_scale_dim):
            # The kernel reads a full row of scales per token.
            raise ValueError(f"scales must have shape ({cur_tok}, {self._s1_scale_dim})")
        if config is None:
            config = self._select_config(cur_tok).stage1
        # Every rank at the indexed-capable MTPR class uses the indexed payload
        # (see mega_moe_stage1), so the route-major capacity guard below never
        # fires there; it stays as a defensive check for a future route-major
        # variant at this class.
        self._staged_route()
        indexed_variant = self.mtpr >= INDEXED_PAYLOAD_MIN_MTPR
        if self._s1_op.indexed_payload and not indexed_variant:
            route_rows = (
                self.world_size * cur_tok * self.topk
                + self.epr * config.sort_block_m
            )
            if route_rows > self._s1_op.payload_rows_max:
                raise ValueError(
                    "route-major Stage1 variant exceeds the compact payload buffer; "
                    "select an indexed SBM configuration"
                )
        if prepared and self._s1_fixed_slot:
            raise ValueError("fixed-slot Stage1 cannot consume compact prepare")
        if not prepared:
            self._run_compact_prepare(topk_ids, cur_tok, config, stream)
        op = self._s1_op
        common_args = (
            self._s1_out_kernel, self._s1_rx_kernel, self._s1_w1, self._s1_scale_kernel, self._s1_w1_scale,
            op.tile_row_base, op.sorted_expert_ids, op.num_valid, self._s1_osd, fx.Int32(self._s1_nvm),
            fx.Int64(self._s1_disp.data_ptr()), fx.Int32(cur_tok), fx.Int64(x.data_ptr()),
            fx.Int64(topk_ids.data_ptr()), fx.Int64(wts.data_ptr()), fx.Int64(scales.data_ptr()),
            fx.Int64(self._s1_epoch_parity.data_ptr()), fx.Int64(self._s1_epoch_expected.data_ptr()),
        )
        common_compile = {
            "model_dim": self.model_dim,
            "inter_dim": self.inter_dim,
            "rank": self.rank,
            "experts_per_rank": self.epr,
            "fuse_npes": self.world_size,
            "fuse_topk": self.topk,
            "fuse_cap": self._s1_cap,
            "fuse_mtpr": self.mtpr,
            "fuse_scale_dim": self._s1_scale_dim,
            "fixed_slot_dispatch": self._s1_fixed_slot,
            "num_cu": self._s1_num_cu,
            "swiglu_limit": self.swiglu_limit,
            "act": self.act,
            "situ_beta": self.situ_beta,
            "situ_linear_beta": self.situ_linear_beta,
            "a_dtype": self._a_dtype,
            "out_dtype": self._a_dtype,
            "w1_gate_up_separated": self.w1_gate_up_separated,
        }
        entry = self._active_bundle_entry
        use_bundle = (
            entry is not None
            and entry.config.stage1 == config
        )
        if use_bundle:
            self._s1_mega_bundle(
                *common_args,
                entry.stage1_variant_id,
                stream,
                **common_compile,
                tile_state_stride=self._s1_tile_state_stride,
                variants=self._bundle_plan.stage1_variants,
            )
        else:
            self._s1_mega(
                *common_args,
                stream,
                **common_compile,
                sort_block_m=config.sort_block_m,
                tile_n=config.tile_n,
                tile_k=config.tile_k,
                num_waves=config.num_waves,
                grid_mult=config.grid_mult,
                pipe_weights=config.pipe_weights,
                mfma_amajor=config.mfma_amajor,
                swizzle_a=config.swizzle_a,
                async_a_copy=config.async_a_copy,
                num_dispatch_cu=config.num_dispatch_cu,
                use_tile_resource=config.use_tile_resource,
                waves_per_eu_hint=config.waves_per_eu_hint,
                b_nt=config.b_nt,
                work_shards=config.work_shards,
                payload_chunk_rows=config.payload_chunk_rows,
                tile_state_stride=self._s1_tile_state_stride,
            )
        self._s1_active_tile_m = config.sort_block_m
        return self._s1_active_tile_m

    def quantize(self, x_bf16):
        if x_bf16.shape[0] == 0:
            # A zero-token rank still participates in the downstream
            # collectives, but HIP rejects a zero-grid quant kernel launch.
            if self._a_dtype == "fp4":
                return (
                    torch.empty(
                        (0, self._a_view_dim),
                        dtype=self._a_torch_dtype,
                        device=self.dev,
                    ),
                    torch.empty(
                        (0, self._s1_scale_dim),
                        dtype=torch.uint8,
                        device=self.dev,
                    ),
                )
            return self._s1_quant_x[:0], self._s1_quant_scale[:0]
        return per_1x32_mx_quant(x_bf16, quant_mode=self._a_dtype)

    def _run_joint(
        self,
        x,
        scales,
        wts,
        topk_ids,
        run_tokens,
        stream,
        slice_output,
        *,
        config=None,
        prepared=False,
        mask_invalid_slots=None,
        post_norm=None,
    ):
        if config is None:
            config = self._select_config(run_tokens)
        # Combine skips top-k slots with id -1 (never dispatched, so their partial
        # is stale). The check costs prefill time, so it runs only when the
        # caller says ids may be -1 (None or False: off).
        self._run_fused_stage1(
            x,
            wts,
            scales,
            topk_ids,
            stream=stream,
            config=config.stage1,
            prepared=prepared,
        )
        combine_ids = topk_ids if mask_invalid_slots else None
        return self._run_stage2(
            run_tokens, stream, slice_output, config, combine_ids, post_norm
        )

    def _run_stage2(
        self, run_tokens, stream, slice_output, config: MegaMoEConfig, combine_ids=None,
        post_norm=None,
    ):
        """``combine_ids``: the top-k ids, when combine must skip their -1 slots.
        ``post_norm``: combine_no_stage1's (weight, eps, topk_weights)."""
        if config.stage2.aligned_pair:
            return self._run_aligned_pair_stage2(
                run_tokens, config, stream, slice_output, combine_ids, post_norm
            )
        ret = self._run_fused_stage2(
            run_tokens, config, stream, combine_ids=combine_ids, post_norm=post_norm,
        )
        return self._stage2_output(ret, run_tokens, slice_output)

    def _stage2_output(self, result, run_tokens, slice_output):
        """Normalize combine output and optionally expose only active rows."""
        ret = result
        out_tok = ret[0] if isinstance(ret, (tuple, list)) else ret
        if out_tok is None:
            out_tok = self.comb_op.combine_output(self.mtpr)
        return out_tok[:run_tokens] if slice_output else out_tok

    def forward(
        self, x_bf16, wts, topk_ids, *, stream=None, slice_output=True, mask_invalid_slots=None,
        max_tokens=None, shared_in=None, post_gemm2_rms_weight=None, post_gemm2_rms_eps=1e-6,
        post_combine_rms_weight=None, post_combine_rms_eps=1e-6, residual=None, residual_out=None,
        out_fp8=None, out_scale=None,
    ):
        """``mask_invalid_slots``: ids may contain -1 (skipped, contributing zero).
        None or False leaves the check off (it costs prefill time); the small-
        and large-input routes always skip -1 slots.

        ``max_tokens``: rows of this call on its largest EP rank, counting graph
        padding, passed identically on every rank; it selects the route among
        those built (routed=True builds them). None takes the staged route
        (fixed-slot or compact); on a FUSED_ONLY_LAYOUTS instance with fused
        routes (EP8 Kimi-K3), which takes no staged route, None is the instance
        capacity.

        The output is a view of the route's combine buffer, valid until the next
        call. ``slice_output=False`` returns the whole buffer: as many rows as
        the route's capacity (the instance MTPR, or the small-input capacity the
        route took), of which rows past this rank's own are undefined. When
        ``post_combine_quant_fp8=True``, returns ``(y, out_fp8, out_scale)``,
        with ``out_scale`` in unswizzled row-major ``[rows, model_dim // 32]``
        E8M0 layout (matching ``per_1x32_mx_quant``, not ``e8m0_shuffle``).

        ``shared_in`` (a weights.SharedExpertInput, V4.1-Flash's FP8 shared
        expert): the output is ``routed + shared``, bit for bit
        ``routed + shared_in.dense()`` on BF16 tensors. On the V4.1-Flash
        main-model layouts the small-input kernel computes the shared expert
        itself, and the large-input route without ``post_gemm2_rmsnorm`` runs
        its dense launches into the call's output (a new tensor of this rank's
        rows), to which its combine adds the routed sum; any other call runs
        ``shared_in.dense()`` and adds it to the combine buffer
        (``shared_in.used_dense``). AITER_MEGA_SHARED_IN=0 takes the dense path
        everywhere.

        For MiniMax-M3.1 EP4/EP8 A8W4, pass ``w_scale_1x32=True`` and pack
        both weight scales with ``weights.block_major_shared_scales``. The
        small-input kernel uses unsplit SwiGLU-OAI tiles, so rounding can
        differ from the dense fallback. Ranks without rows skip the shared expert.

        Full M3.1 A4W4 requires the same MXFP8 shared input and equal rows
        on all ranks (64, 128, 192, 256, 320, 384 or 512). Pass that count as
        ``max_tokens``. Optionally set ``shared_in.routed_fp4`` using
        ``weights.pack_m31_routed_fp4``; otherwise dispatch quantizes the BF16
        rows. The source weights BF16 returns in FP32 and adds shared before rounding.

        ``post_gemm2_rms_weight`` / ``post_gemm2_rms_eps``: this layer's post-GEMM2 RMSNorm weight
        (bf16 ``[model_dim]``, required with ``post_gemm2_rmsnorm``) and epsilon.

        ``post_combine_rms_weight`` / ``post_combine_rms_eps`` / ``residual`` / ``residual_out`` /
        ``out_fp8`` / ``out_scale``: fused post-combine RMSNorm / Add+RMSNorm inputs and optional
        outputs when ``post_combine_rmsnorm=True``.
        """
        post_norm = self._post_norm(post_gemm2_rms_weight, post_gemm2_rms_eps)
        rows = int(x_bf16.shape[0])
        self._reject_unused_pc(
            post_combine_rms_weight, post_combine_rms_eps, residual, residual_out,
            out_fp8, out_scale, rows, slice_output, x_bf16,
        )
        if self._m31_full_a4w4:
            # A staged or dense fallback would change precision and could
            # silently read physically placed weights as logical experts.
            if rows not in M31_A4_CAPACITY or max_tokens != rows:
                raise ValueError("full M3.1 A4W4 requires equal supported rows per rank and max_tokens")
            route = self._route(rows, max_tokens)
            if route != (ROUTE_SMALL_M, M31_A4_CAPACITY[rows]):
                raise ValueError(f"full M3.1 A4W4 cannot use route {route} for {rows} rows")
            if shared_in is None or not v41_shared_enabled():
                raise ValueError("full M3.1 A4W4 requires a fused MXFP8 shared expert")
            with torch.cuda.stream(torch_stream(stream)):
                return self._small_m_runtime(route[1]).forward(
                    x_bf16, wts, topk_ids, slice_output=slice_output, shared_in=shared_in
                )
        out = self._moev2(
            False, x_bf16, None, wts, topk_ids, stream, slice_output,
            mask_invalid_slots, max_tokens, shared_in,
        )
        if out is not None:
            return out
        route = self._route(rows, max_tokens)
        if self.post_combine_rmsnorm and route[0] == ROUTE_STAGED:
            raise ValueError(
                "post_combine_rmsnorm is fused-only and requires a small_m or large_m route (pass max_tokens=...)"
            )
        pc_kw = self._post_combine_kw(
            self._post_combine_norm(
                post_combine_rms_weight, post_combine_rms_eps, residual, residual_out,
                out_fp8, out_scale, rows, route[1], slice_output, x_bf16,
                read_tensors=(
                    ("wts", wts), ("topk_ids", topk_ids), *weight_read_tensors(self),
                    *shared_read_tensors(shared_in),
                ),
                out_bf16=self._route_out_bf16(route, rows, shared_in=shared_in, slice_output=slice_output),
            )
            if self.post_combine_rmsnorm
            else None
        )
        if shared_in is not None:
            return self._forward_shared(
                route, x_bf16, wts, topk_ids, shared_in, stream=stream, slice_output=slice_output,
                mask_invalid_slots=mask_invalid_slots, max_tokens=max_tokens, post_norm=post_norm, **pc_kw,
            )
        return self._forward_route(
            route, x_bf16, wts, topk_ids, stream=stream, slice_output=slice_output,
            mask_invalid_slots=mask_invalid_slots, max_tokens=max_tokens, post_norm=post_norm, **pc_kw,
        )

    def _forward_shared(
        self, route, x_bf16, wts, topk_ids, shared_in, *, stream, slice_output, mask_invalid_slots, max_tokens,
        post_norm=None, post_combine_norm=None,
    ):
        """forward(shared_in=): the routed call with the shared expert in a kernel where one takes it, else
        ``shared_in.dense()`` added to the routed rows. Every launch runs on the caller's stream."""
        rows = int(x_bf16.shape[0])
        kind, capacity = route
        launch_stream = torch_stream(stream)
        # AITER_MEGA_SHARED_IN=0: dense everywhere. Read here only: it selects kernels, never changes one.
        fused = v41_shared_enabled()
        pc_kw = MegaMoEV2._post_combine_kw(post_combine_norm)
        with torch.cuda.stream(launch_stream):
            if fused and kind == ROUTE_SMALL_M:
                runtime = self._small_m_runtimes[self._bundle_plan.small_m_mtprs.index(capacity)]
                if runtime.shared_in_ready(rows, shared_in):
                    return runtime.forward(
                        x_bf16, wts, topk_ids, slice_output=slice_output, shared_in=shared_in, **pc_kw
                    )
            elif fused and kind == ROUTE_LARGE_M and slice_output and self._large_m.shared_in_ready(rows, shared_in):
                return self._large_m.forward(
                    x_bf16, wts, topk_ids, slice_output=True, max_tokens=max_tokens, shared_in=shared_in, **pc_kw
                )
            if rows == 0:
                # An empty rank joins the collective route without running dense shared work.
                return self._forward_route(
                    route, x_bf16, wts, topk_ids, stream=None, slice_output=slice_output,
                    mask_invalid_slots=mask_invalid_slots, max_tokens=max_tokens, post_norm=post_norm,
                    **pc_kw,
                )
            shared = shared_in.dense()
            if getattr(self, "post_combine_rmsnorm", False):
                # Pre-run dense shared output into the combine buffer so uneven shards (tok_done,
                # unsupported dense_gate_up_ksplit, slice_output=False, or AITER_MEGA_SHARED_IN=0)
                # never raise locally while peers enter the SHMEM collective.
                if kind == ROUTE_SMALL_M:
                    runtime = self._small_m_runtimes[self._bundle_plan.small_m_mtprs.index(capacity)]
                    return runtime.forward(
                        x_bf16, wts, topk_ids, slice_output=slice_output, shared_dense=shared, **pc_kw
                    )
                if kind == ROUTE_LARGE_M:
                    return self._large_m.forward(
                        x_bf16, wts, topk_ids, slice_output=slice_output, max_tokens=max_tokens,
                        shared_dense=shared, **pc_kw,
                    )
            out = self._forward_route(
                route, x_bf16, wts, topk_ids, stream=None, slice_output=slice_output,
                mask_invalid_slots=mask_invalid_slots, max_tokens=max_tokens, post_norm=post_norm,
            )
            # In place into the routed rows: the same rounding as ``out + shared``, and the combine buffer's
            # view as without shared_in.
            out[:rows].add_(shared)
            return out

    def _forward_route(
        self, route, x_bf16, wts, topk_ids, *, stream=None, slice_output=True, mask_invalid_slots=None,
        max_tokens=None, post_norm=None, post_combine_norm=None,
    ):
        """forward() on a given (route, capacity); tests pin a route through this,
        identically on every rank. ``max_tokens`` selects the large-input route's
        launch config (None: its capacity's). ``post_norm``: _post_norm()'s (weight, eps)."""
        # Every launch of the call -- quantization, prepare, Stage1, Stage2 and
        # combine -- runs on the caller's stream, resolved once here.
        if stream is None:
            return self._launch_route(
                route, x_bf16, wts, topk_ids, slice_output, mask_invalid_slots,
                torch.cuda.current_stream(), max_tokens, post_norm,
                **self._post_combine_kw(post_combine_norm),
            )
        launch_stream = torch_stream(stream)
        with torch.cuda.stream(launch_stream):
            return self._launch_route(
                route, x_bf16, wts, topk_ids, slice_output, mask_invalid_slots, launch_stream, max_tokens,
                post_norm, **self._post_combine_kw(post_combine_norm),
            )

    def _launch_route(
        self, route, x_bf16, wts, topk_ids, slice_output, mask_invalid_slots, stream, max_tokens=None,
        post_norm=None, post_combine_norm=None,
    ):
        """``stream``: the current torch stream. The fused routes take stream None
        (the current stream) and check their inputs themselves."""
        route, capacity = route
        if route == ROUTE_LARGE_M:
            return self._large_m.forward(
                x_bf16, wts, topk_ids, slice_output=slice_output, max_tokens=max_tokens,
                **self._large_m_norm(post_norm), **self._post_combine_kw(post_combine_norm),
            )
        if route == ROUTE_SMALL_M:
            return self._small_m_runtime(capacity).forward(
                x_bf16, wts, topk_ids, slice_output=slice_output,
                **self._post_combine_kw(post_combine_norm),
            )
        if self.post_combine_rmsnorm:
            raise ValueError(
                "post_combine_rmsnorm is fused-only and requires a small_m or large_m route (pass max_tokens=...)"
            )
        run_tokens = check_forward_inputs(
            x_bf16, wts, topk_ids, max_rows=self.mtpr, model_dim=self.model_dim,
            topk=self.topk, device=self.dev,
        )
        wts, norm = self._staged_post_norm(wts, run_tokens, post_norm)
        if self._s1_fixed_slot:
            # Into the instance's own buffers (compact prepare quantizes in place):
            # a forward allocates nothing.
            x_q = self._s1_quant_x[:run_tokens]
            scales = self._s1_quant_scale[:run_tokens]
            if run_tokens:
                per_1x32_mx_quant(
                    x_bf16,
                    quant_mode=self._a_dtype,
                    out=(
                        x_q.view(torch.uint8) if self._a_dtype == "fp4" else x_q,
                        scales,
                    ),
                )
            return self._run_joint(
                x_q, scales, wts, topk_ids, run_tokens, stream, slice_output,
                mask_invalid_slots=mask_invalid_slots, post_norm=norm,
            )

        config = self._select_config(run_tokens)
        self._run_compact_prepare(
            topk_ids,
            run_tokens,
            config.stage1,
            fx.Stream(stream.cuda_stream),
            quant_input=x_bf16,
        )
        x_q = self._s1_quant_x[:run_tokens]
        scales = self._s1_quant_scale[:run_tokens]
        return self._run_joint(
            x_q,
            scales,
            wts,
            topk_ids,
            run_tokens,
            stream,
            slice_output,
            config=config,
            prepared=True,
            mask_invalid_slots=mask_invalid_slots,
            post_norm=norm,
        )

    def forward_prequant(
        self, x_q, scales, wts, topk_ids, *, stream=None, slice_output=True, mask_invalid_slots=None,
        max_tokens=None, post_gemm2_rms_weight=None, post_gemm2_rms_eps=1e-6,
        post_combine_rms_weight=None, post_combine_rms_eps=1e-6, residual=None, residual_out=None,
        out_fp8=None, out_scale=None,
    ):
        """forward() on input quantized by quantize().

        The small-input route takes bf16 input only, so this entry plans among the
        staged and large-input routes: for a max_tokens the small-input route would
        serve, forward() and forward_prequant() take different routes (and every
        rank must use the same entry for a call). On a FUSED_ONLY_LAYOUTS instance
        (no staged route) every call takes the large-input route; without it (a
        capacity of at most the layout's small-input one) it raises.
        """
        if self._m31_full_a4w4:
            raise ValueError("full M3.1 A4W4 uses forward(shared_in=...), not staged forward_prequant")
        post_norm = self._post_norm(post_gemm2_rms_weight, post_gemm2_rms_eps)
        run_tokens = int(x_q.shape[0])
        self._reject_unused_pc(
            post_combine_rms_weight, post_combine_rms_eps, residual, residual_out,
            out_fp8, out_scale, run_tokens, slice_output, x_q,
        )
        out = self._moev2(
            True, x_q, scales, wts, topk_ids, stream, slice_output,
            mask_invalid_slots, max_tokens, None,
        )
        if out is not None:
            return out
        if run_tokens > self.mtpr:
            raise ValueError(f"run_tokens={run_tokens} > max_tok_per_rank={self.mtpr}")
        route, capacity = self._route(run_tokens, max_tokens, small_m=False)
        if route == ROUTE_LARGE_M:
            pc_kw = self._post_combine_kw(
                self._post_combine_norm(
                    post_combine_rms_weight, post_combine_rms_eps, residual, residual_out,
                    out_fp8, out_scale, run_tokens, capacity, slice_output, x_q,
                    read_tensors=(("scales", scales), ("wts", wts), ("topk_ids", topk_ids), *weight_read_tensors(self)),
                    out_bf16=self._route_out_bf16((route, capacity), run_tokens),
                )
                if self.post_combine_rmsnorm
                else None
            )
            return self._large_m.forward_prequant(
                x_q, scales, wts, topk_ids, stream=stream, slice_output=slice_output, max_tokens=max_tokens,
                **self._large_m_norm(post_norm), **pc_kw,
            )
        if self.post_combine_rmsnorm:
            raise ValueError(
                "post_combine_rmsnorm is fused-only and requires a large_m route for forward_prequant"
            )
        wts, norm = self._staged_post_norm(wts, run_tokens, post_norm)
        launch_stream = torch_stream(stream)
        if stream is None:
            return self._run_joint(
                x_q, scales, wts, topk_ids, run_tokens, launch_stream, slice_output,
                mask_invalid_slots=mask_invalid_slots, post_norm=norm,
            )
        with torch.cuda.stream(launch_stream):
            return self._run_joint(
                x_q, scales, wts, topk_ids, run_tokens, launch_stream, slice_output,
                mask_invalid_slots=mask_invalid_slots, post_norm=norm,
            )

    def _moev2(
        self, prequant, x, scales, wts, topk_ids, stream, slice_output, mask_invalid_slots, max_tokens, shared_in,
    ):
        """The output of the moev2 path that claims this call, or None to run here."""
        # The moev2 path has no post-GEMM2 or post-combine RMSNorm.
        if self.post_gemm2_rmsnorm or self.post_combine_rmsnorm or not moev2_paths.any_active("mega_v2"):
            return None
        call = {
            "mega": self,
            "prequant": prequant,
            "x": x,
            "scales": scales,
            "wts": wts,
            "topk_ids": topk_ids,
            "stream": stream,
            "slice_output": slice_output,
            "mask_invalid_slots": mask_invalid_slots,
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
        if not isinstance(weight, torch.Tensor) or weight.dtype != torch.bfloat16 or not weight.is_contiguous():
            raise ValueError("post_gemm2_rms_weight must be a contiguous bfloat16 tensor")
        if tuple(weight.shape) != (self.model_dim,) or weight.device != self.dev:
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

    def _pc_bufs(self, rows: int):
        b = getattr(self, "_post_combine_buffers", None)
        return (b[0][:rows], b[1][:rows]) if b is not None else None

    def _reject_unused_pc(self, w, eps, res, res_out, out_fp8, out_scale, rows, slice_output, inp):
        if not self.post_combine_rmsnorm and any(v is not None for v in (w, res, res_out, out_fp8, out_scale)):
            self._post_combine_norm(w, eps, res, res_out, out_fp8, out_scale, rows, self.mtpr, slice_output, inp)

    def _route_out_bf16(self, route, run_tokens: int, *, shared_in=None, slice_output: bool = True):
        kind, cap = route
        if kind == ROUTE_SMALL_M and getattr(self, "_small_m_runtimes", None):
            rt = self._small_m_runtime(cap)
        elif kind == ROUTE_LARGE_M:
            rt = getattr(self, "_large_m", None)
            if (
                shared_in is not None
                and slice_output
                and v41_shared_enabled()
                and rt is not None
                and rt.shared_in_ready(run_tokens, shared_in)
            ):
                # Ready large_m shared_in allocates a fresh output buffer instead of writing combine_output.
                return None
        else:
            rt = None
        comb = getattr(rt, "comb_op", None)
        return comb.combine_output(cap if kind == ROUTE_SMALL_M else self.mtpr)[:run_tokens] if comb is not None else None

    def _post_combine_norm(
        self, weight, eps, residual, residual_out, out_fp8, out_scale,
        run_tokens: int, capacity: int, slice_output: bool, inp, *, read_tensors=(), out_bf16=None,
    ):
        return resolve_post_combine_norm(
            (self.post_combine_rmsnorm, self.post_combine_add_residual, self.post_combine_quant_fp8),
            weight=weight, eps=eps, residual=residual, residual_out=residual_out,
            out_fp8=out_fp8, out_scale=out_scale, default_buffers=getattr(self, "_post_combine_buffers", None),
            run_tokens=run_tokens, capacity=capacity, model_dim=self.model_dim, device=self.dev,
            slice_output=slice_output, inp=inp, out_bf16=out_bf16, read_tensors=read_tensors,
        )

    @staticmethod
    def _post_combine_kw(post_combine_norm):
        return {} if post_combine_norm is None else {"post_combine_norm": post_combine_norm}

    def _staged_post_norm(self, wts, run_tokens, post_norm):
        """(dispatch weights, combine post_norm) of a staged call: under the norm the routes go out
        with unit weights and combine weighs them with the router's ``wts``."""
        if post_norm is None:
            return wts, None
        if wts.dtype != torch.float32 or not wts.is_contiguous():
            raise ValueError("post_gemm2_rmsnorm needs contiguous float32 router weights")
        if tuple(wts.shape) != (run_tokens, self.topk) or wts.device != self.dev:
            raise ValueError(f"wts must have shape ({run_tokens}, {self.topk}) on {self.dev}")
        weight, eps = post_norm
        return self._unit_wts[:run_tokens], (weight, eps, wts)

    def _build_fused_stage2(self):
        from .mega_moe_stage2 import (
            preload_mega_moe_stage2,
            run_mega_moe_stage2,
            stage2_p2p_row_nbytes,
        )
        from .mega_moe_stage2_aligned_pair import (
            preload_mega_moe_stage2_aligned_pair,
            run_mega_moe_stage2_aligned_pair,
        )

        FlyDSLDispatchCombineIntraNodeOp._ENABLE_COMBINE_NO_STAGE1 = True
        comb_cfg = self.comb_cfg
        dev = self.dev
        k = comb_cfg.num_experts_per_token
        cu_num = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
        self._g2v2_inter = int(self.inter_dim)
        self._g2v2_hidden = int(comb_cfg.hidden_dim)
        self._g2_run = run_mega_moe_stage2
        self._g2_preload = preload_mega_moe_stage2
        self._g2_pair_run = run_mega_moe_stage2_aligned_pair
        self._g2_pair_preload = preload_mega_moe_stage2_aligned_pair
        self._g2_residual_stream = torch.cuda.Stream(device=dev, priority=0)
        self._g2_residual_start = torch.cuda.Event()
        self._g2_residual_done = torch.cuda.Event()
        self._g2_invariants_by_quant = {}
        for p2p_quant in ("none", "fp8_blockwise_1x32"):
            p2p_row_nbytes = stage2_p2p_row_nbytes(comb_cfg.hidden_dim, p2p_quant)
            self._g2_invariants_by_quant[p2p_quant] = {
                "model_dim": int(comb_cfg.hidden_dim), "inter_dim": int(self.inter_dim),
                "experts": int(comb_cfg.num_experts_per_rank), "topk": int(k), "rank": int(comb_cfg.rank),
                "npes": int(comb_cfg.world_size), "max_tok": int(comb_cfg.max_num_inp_token_per_rank),
                "recv_cap": int(self.max_recv),
                "comb_inp_nbytes": int(comb_cfg.max_num_inp_token_per_rank) * int(k) * p2p_row_nbytes,
                "HIDDEN_MAX": int(comb_cfg.hidden_dim), "INTER_MAX": int(self.inter_dim), "cu_num": int(cu_num),
                "p2p_quant_type": p2p_quant, "fixed_slot_dispatch": bool(self._s1_fixed_slot),
                "a_dtype": self._a_dtype,
            }
        self._g2_combine_placeholder = torch.empty(
            1, comb_cfg.hidden_dim, dtype=comb_cfg.combine_dtype, device=dev
        )

    def _fused_stage2_call(self, launcher, config, stream, *, runtime_pair_skip, scatter_vec):
        """Invoke one normal Stage2 variant through its shared ABI."""
        op = self._s1_op
        workspace = self._s1_dispatch_workspace
        stage2 = config.stage2
        launcher(
            fx.Int64(self._s1_out.view(-1).data_ptr()),
            fx.Int64(self._s1_osd.data_ptr()),
            fx.Int64(self.w2.data_ptr()),
            fx.Int64(self.w2_scale.data_ptr()),
            fx.Int64(op.sorted_expert_ids.data_ptr()),
            fx.Int64(op.num_valid.data_ptr()),
            fx.Int64(workspace["max_expert_tiles"].data_ptr()),
            fx.Int64(op.srcmap_em.data_ptr()),
            fx.Int64(op.wts_em.data_ptr()),
            fx.Int64(op.tile_row_base.data_ptr()),
            fx.Int64(workspace["expert_tile_end"].data_ptr()),
            fx.Int64(workspace["bigcnt"].data_ptr()),
            fx.Int64(workspace["fanout_pair_config"].data_ptr()),
            fx.Int64(self._s1_epoch_parity.data_ptr()),
            self.comb_op._fx_p2p_comb_inp,
            self._s1_nvm,
            self._g2v2_inter,
            self._g2v2_hidden,
            stream,
            BM=stage2.block_m,
            SBM=config.stage1.sort_block_m,
            BN=stage2.block_n,
            BK=stage2.block_k,
            use_nt=stage2.use_nt,
            g2_bhoist=stage2.b_hoist,
            g2_b2stage=stage2.b2stage,
            g2_ascale_pf=stage2.ascale_prefetch,
            g2_spart=stage2.spatial_partition,
            g2_deep_a_pipeline=stage2.deep_a_pipeline,
            persist=stage2.persist,
            persist_cu=stage2.persist_cu,
            persist_strided=stage2.persist_strided,
            skew_cu=stage2.skew_cu,
            g2_bf16_lds=stage2.bf16_lds,
            runtime_pair_skip=runtime_pair_skip,
            scatter_vec=scatter_vec,
            **self._g2_invariants_by_quant[config.p2p_quant],
        )

    def _preload_fused_stage2(
        self,
        config: MegaMoEConfig,
        stream,
        *,
        runtime_pair_skip: bool = False,
        scatter_vec: int = 8,
    ):
        self._fused_stage2_call(
            self._g2_preload,
            config,
            stream,
            runtime_pair_skip=runtime_pair_skip,
            scatter_vec=scatter_vec,
        )

    def _aligned_pair_stage2_call(self, launcher, config: MegaMoEConfig, stream):
        """Invoke the aligned-pair Stage2 kernel through its shared ABI."""
        stage2 = config.stage2
        invariants = self._g2_invariants_by_quant[config.p2p_quant]
        workspace = self._s1_dispatch_workspace
        op = self._s1_op
        launcher(
            fx.Int64(self._s1_out.view(-1).data_ptr()),
            fx.Int64(self._s1_osd.data_ptr()),
            fx.Int64(self.w2.data_ptr()),
            fx.Int64(self.w2_scale.data_ptr()),
            fx.Int64(op.srcmap_em.data_ptr()),
            fx.Int64(op.wts_em.data_ptr()),
            fx.Int64(workspace["expert_tile_end"].data_ptr()),
            fx.Int64(workspace["bigcnt"].data_ptr()),
            fx.Int64(workspace["fanout_pair_config"].data_ptr()),
            fx.Int64(self._s1_epoch_parity.data_ptr()),
            self.comb_op._fx_p2p_comb_inp,
            self._s1_nvm,
            self._g2v2_inter,
            self._g2v2_hidden,
            stream,
            model_dim=int(invariants["model_dim"]),
            inter_dim=int(invariants["inter_dim"]),
            experts=int(invariants["experts"]),
            topk=int(invariants["topk"]),
            rank=int(invariants["rank"]),
            npes=int(invariants["npes"]),
            max_tok=int(invariants["max_tok"]),
            recv_cap=int(invariants["recv_cap"]),
            comb_inp_nbytes=int(invariants["comb_inp_nbytes"]),
            BM=stage2.pair_block_m,
            SBM=config.stage1.sort_block_m,
            BN=stage2.pair_block_n,
            BK=stage2.block_k,
            INTER_MAX=int(invariants["INTER_MAX"]),
            use_nt=stage2.use_nt,
            cu_num=stage2.pair_cu,
            g2_bhoist=stage2.b_hoist,
            g2_b2stage=stage2.b2stage,
            g2_ascale_pf=stage2.ascale_prefetch,
            g2_deep_a_pipeline=stage2.deep_a_pipeline,
            a_dtype=str(invariants["a_dtype"]),
        )

    def _preload_aligned_pair_stage2(self, config: MegaMoEConfig, stream):
        self._aligned_pair_stage2_call(self._g2_pair_preload, config, stream)

    def preload_stage2_bundle(self):
        """Load every production Stage2 variant without GPU dispatch."""
        self._staged_route()
        stream = fx.Stream(torch.cuda.current_stream().cuda_stream)
        seen = set()
        for entry in self._bundle_plan.entries:
            config = entry.config
            if entry.stage2_variant_id in seen:
                continue
            seen.add(entry.stage2_variant_id)
            if not config.stage2.aligned_pair:
                self._preload_fused_stage2(config, stream)
                continue
            residual_stage2 = replace(
                config.stage2,
                skew_cu=config.stage2.persist_cu,
            )
            residual_config = replace(config, stage2=residual_stage2)
            self._preload_fused_stage2(
                residual_config,
                stream,
                runtime_pair_skip=True,
                scatter_vec=ALIGNED_PAIR_SCATTER_VEC,
            )
            self._preload_aligned_pair_stage2(config, stream)
        for entry in self._bundle_plan.entries:
            for mask_topk_ids in (False, True):
                self.comb_op.preload_combine_no_stage1(
                    self._g2_combine_placeholder,
                    cur_tok=entry.token_bucket,
                    enable_weights=False,
                    stage2_p2p_quant=entry.config.p2p_quant,
                    mask_topk_ids=mask_topk_ids,
                    post_norm=self.post_gemm2_rmsnorm,
                    post_norm_zero_centered=self.post_gemm2_rms_zero_centered,
                )

    def _run_fused_stage2(
        self,
        run_tokens,
        config: MegaMoEConfig,
        stream=None,
        *,
        runtime_pair_skip: bool = False,
        combine: bool = True,
        scatter_vec: int = 8,
        combine_ids=None,
        post_norm=None,
    ):
        comb_op = self.comb_op
        if stream is None:
            stream = torch.cuda.current_stream()
        s_fx = fx.Stream(stream.cuda_stream)
        stage2 = config.stage2
        p2p_quant = config.p2p_quant
        self._fused_stage2_call(
            self._g2_run,
            config,
            s_fx,
            runtime_pair_skip=bool(runtime_pair_skip),
            scatter_vec=int(scatter_vec),
        )
        self._g2_active_block_m = stage2.block_m
        if not combine:
            return None
        return comb_op.combine_no_stage1(
            self._g2_combine_placeholder, None, combine_ids, cur_tok=run_tokens,
            enable_weights=False, stage2_p2p_quant=p2p_quant,
            post_norm=post_norm, post_norm_zero_centered=self.post_gemm2_rms_zero_centered,
        )

    def _launch_aligned_pair_stage2(self, config: MegaMoEConfig, stream):
        """Launch the production common-pair kernel on ``stream``."""
        if config.p2p_quant != "fp8_blockwise_1x32":
            raise ValueError("aligned-pair Stage2 requires FP8 P2P output")
        self._aligned_pair_stage2_call(
            self._g2_pair_run,
            config,
            fx.Stream(stream.cuda_stream),
        )

    def _run_aligned_pair_stage2(
        self,
        run_tokens: int,
        config: MegaMoEConfig,
        stream,
        slice_output: bool,
        combine_ids=None,
        post_norm=None,
    ):
        """Overlap the common-pair kernel with the residual Stage2 kernel."""
        main_stream = torch.cuda.current_stream() if stream is None else stream
        residual_stage2 = replace(
            config.stage2,
            skew_cu=config.stage2.persist_cu,
        )
        residual_config = replace(config, stage2=residual_stage2)

        self._g2_residual_start.record(main_stream)
        self._g2_residual_stream.wait_event(self._g2_residual_start)
        self._launch_aligned_pair_stage2(config, main_stream)
        self._run_fused_stage2(
            run_tokens,
            residual_config,
            self._g2_residual_stream,
            runtime_pair_skip=True,
            combine=False,
            scatter_vec=ALIGNED_PAIR_SCATTER_VEC,
        )
        self._g2_residual_done.record(self._g2_residual_stream)
        main_stream.wait_event(self._g2_residual_done)

        result = self.comb_op.combine_no_stage1(
            self._g2_combine_placeholder,
            None,
            combine_ids,
            cur_tok=run_tokens,
            enable_weights=False,
            stage2_p2p_quant=config.p2p_quant,
            post_norm=post_norm,
            post_norm_zero_centered=self.post_gemm2_rms_zero_centered,
        )
        return self._stage2_output(result, run_tokens, slice_output)
