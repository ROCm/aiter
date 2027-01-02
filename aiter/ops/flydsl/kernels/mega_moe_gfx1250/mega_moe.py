# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx1250 MegaMoE: dispatch, the grouped expert GEMM, and combine, built from a
recipe by ``MegaMoEGfx1250.from_recipe``.

The rest of the package: ``recipe`` (what runs, at what shape), ``transport``
(the dispatch and combine ``stages`` over one ``arena``) and ``mori_caps``.
"""

import dataclasses
import os
import warnings
from functools import cached_property, partial

import torch

from aiter import ActivationType, QuantType, dtypes
from aiter.fused_moe import fused_moe
from aiter.jit.utils.build_targets import is_gfx1250_family
from aiter.jit.utils.chip_info import get_gfx
from aiter.moev2 import paths as moev2_paths
from aiter.ops.flydsl.moe_common import (
    DEFAULT_SITUV2_BETA,
    DEFAULT_SITUV2_LINEAR_BETA,
    GateMode,
)
from aiter.ops.flydsl.shared_expert import SharedExperts

from .arena import (
    _CCO_VMM_GRANULARITY,
    SymmetricArena,
    _ArenaLayout,
    _cco_alloc_bytes,
)
from .config import read_megakernel
from .mori_caps import _mori_capabilities
from .recipe import (
    _COMBINE_QUANT_BITS,
    _COMBINE_QUANT_MODES,
    _COMBINE_WIRE_QUANT,
    _DISPATCH_WIRES,
    CombineKind,
    DispatchKind,
    ExpertComputeConfig,
    MegaMoEConfig,
    MegaMoEGeometry,
    MegaMoERecipe,
    _stage_classes,
    read_dispatch_wire_env,
)
from .s1f_ctl import read_s1f_mode
from .stages.base import Routing, _ComputeTarget, _DispatchBatch
from .stages.dispatch_compact import _MAX_COMPACT_TILE_M, _CompactDispatch
from .transport import _arena_layout, _capabilities_for, _EpDispatcher

__all__ = [
    "CombineKind",
    "DispatchKind",
    "ExpertComputeConfig",
    "MegaMoEGeometry",
    "MegaMoEGfx1250",
    "MegaMoERecipe",
    "Routing",
    "SharedExperts",
    "read_dispatch_wire_env",
]


def _require_gfx1250():
    gfx = get_gfx()
    # gfx1250-strict (MI450 A0) shares the gfx1250 MegaMoE kernel family. Accept
    # the family here; exact identity is enforced for build/cache/.co elsewhere.
    if not is_gfx1250_family(gfx):
        raise RuntimeError(f"MegaMoEGfx1250 requires the gfx1250 family, got {gfx}")


def _alias(owner: str, name: str) -> property:
    """A read-only attribute that is ``self.<owner>.<name>``."""
    return property(lambda self: getattr(getattr(self, owner), name))


def _legacy_mega_regions(config):
    """The keyword API omits inter_dim and activation. Cover the generic
    tiles and the tuned shapes, including both SiLU and non-SiLU schedules."""
    if (
        config.dispatch_wire != "fp4"
        or not config.stage1_fused
        or not read_megakernel()
    ):
        return
    from .megakernel.config import (
        SLOTS_RECV_PLACED,
        SLOTS_TILE_STEPS,
        compact_regions,
        slots_regions,
    )

    shapes = SLOTS_RECV_PLACED.keys() | SLOTS_TILE_STEPS.keys()
    widths = {256} | {s[1] for s in shapes if s and s[0] == config.hidden_dim}
    for width in widths:
        geometry = dataclasses.replace(config.geometry, inter_dim=width)
        for activation in (ActivationType.Silu, ActivationType.Swiglu):
            compute = ExpertComputeConfig(activation=activation)
            recipe = dataclasses.replace(config.recipe, compute=compute)
            candidate = MegaMoEConfig(recipe, geometry)
            yield slots_regions(candidate)
            yield compact_regions(candidate)


class MegaMoEGfx1250:
    """A8W4 EP MoE: dispatch, the grouped expert GEMM, combine.

    Built by ``from_recipe`` from a ``MegaMoERecipe`` (what runs) and a
    ``MegaMoEGeometry`` (the shape it runs at); forward() takes the rest. A
    model's MoE layers share their geometry, recipe and communication arena and
    differ only in their weights, so one instance serves every layer (weights
    are forward() arguments) and the model keeps a single cco symmetric arena
    instead of one per layer.

    The keyword constructor, which takes the older stage1_fused / stage2_fused
    flags, is deprecated. ``_config``, ``_arena``, ``_dispatch()``,
    ``_combine()`` and ``_recv_dispatch_scales()`` are kept for ATOM's Triton
    experts, which drive the dispatch and the combine themselves.
    """

    model_dim = _alias("geometry", "model_dim")
    inter_dim = _alias("geometry", "inter_dim")
    experts = _alias("geometry", "experts")
    experts_per_rank = _alias("geometry", "experts_per_rank")
    topk = _alias("geometry", "topk")
    max_tokens_per_rank = _alias("geometry", "max_tokens_per_rank")
    activation = _alias("compute", "activation")
    gate_mode = _alias("compute", "gate_mode")
    quant_type = _alias("compute", "quant_type")
    hidden_pad = _alias("compute", "hidden_pad")
    intermediate_pad = _alias("compute", "intermediate_pad")
    swiglu_limit = _alias("compute", "swiglu_limit")

    def __init__(
        self,
        *,
        communicator,
        rank: int,
        world_size: int,
        model_dim: int,
        inter_dim: int,
        experts: int,
        topk: int,
        max_tokens_per_rank: int,
        activation: ActivationType = ActivationType.Silu,
        gate_mode: int = GateMode.INTERLEAVE.value,
        quant_type: QuantType = QuantType.per_1x32,
        hidden_pad: int = 0,
        intermediate_pad: int = 0,
        swiglu_limit: float = 0.0,
        situ_beta: torch.Tensor | None = None,
        situ_linear_beta: torch.Tensor | None = None,
        dispatch_wire: str | None = None,
        stage1_fused: bool = False,
        stage2_fused: bool = True,
        combine_quant: str | None = None,
        dispatch_backend: str | None = None,
        post_gemm2_rmsnorm: bool = False,
        post_gemm2_rms_zero_centered: bool = False,
    ):
        """Deprecated: build a ``MegaMoERecipe`` and a ``MegaMoEGeometry`` and use
        ``from_recipe``. This turns the flags into a recipe the same way
        (``MegaMoERecipe.from_legacy``)."""
        warnings.warn(
            "MegaMoEGfx1250(**kwargs) is deprecated; use MegaMoEGfx1250.from_recipe "
            "with a MegaMoERecipe and a MegaMoEGeometry",
            DeprecationWarning,
            stacklevel=2,
        )
        _require_gfx1250()
        geometry = MegaMoEGeometry(
            rank=rank,
            world_size=world_size,
            model_dim=model_dim,
            inter_dim=inter_dim,
            experts=experts,
            topk=topk,
            max_tokens_per_rank=max_tokens_per_rank,
        )
        recipe = MegaMoERecipe.from_legacy(
            stage1_fused=stage1_fused,
            stage2_fused=stage2_fused,
            dispatch_backend=dispatch_backend,
            dispatch_wire=dispatch_wire,
            combine_quant=combine_quant,
            activation=activation,
            gate_mode=gate_mode,
            quant_type=quant_type,
            hidden_pad=hidden_pad,
            intermediate_pad=intermediate_pad,
            swiglu_limit=swiglu_limit,
            post_gemm2_rmsnorm=post_gemm2_rmsnorm,
            post_gemm2_rms_zero_centered=post_gemm2_rms_zero_centered,
        )
        self._build(recipe, geometry, communicator, situ_beta, situ_linear_beta)

    @classmethod
    def from_recipe(
        cls,
        recipe: MegaMoERecipe,
        geometry: MegaMoEGeometry,
        *,
        communicator,
        situ_beta: torch.Tensor | None = None,
        situ_linear_beta: torch.Tensor | None = None,
    ) -> "MegaMoEGfx1250":
        """Build the MegaMoE ``recipe`` describes at ``geometry``.

        ``situ_beta`` / ``situ_linear_beta`` are the Situv2 activation's tensors,
        model-wide and needed only for that activation.
        """
        _require_gfx1250()
        self = cls.__new__(cls)
        self._build(recipe, geometry, communicator, situ_beta, situ_linear_beta)
        return self

    @classmethod
    def required_vmm_bytes(
        cls,
        recipe: MegaMoERecipe | None = None,
        geometry: MegaMoEGeometry | None = None,
        *,
        granularity: int = _CCO_VMM_GRANULARITY,
        **legacy,
    ) -> int:
        """The per-rank cco VMM (``per_rank_vmm``) this MegaMoE takes.

        Its arena -- the one cco allocation it makes -- rounded up the way
        ccoMemAlloc rounds it. The constructor allocates this same layout, so the
        allocation never exceeds it. It needs no communicator, so it can size the
        one about to be created; but it is MegaMoE's share only, and a
        communicator that also carries other cco allocations -- mori's own EP
        ops, or a DevComm's resource window (one granule each) -- needs theirs
        added on top. ``granularity`` is the communicator's VMM granularity, when
        known.

        The keyword form ``required_vmm_bytes(world_size=, hidden_dim=,
        max_tokens_per_rank=, experts=, topk=, stage1_fused=)`` names neither the
        wires nor the combine nor inter_dim, so it returns the largest any recipe
        with that dispatch could take.
        """
        if recipe is None:
            return cls._legacy_vmm_bound(granularity, **legacy)
        config = MegaMoEConfig(recipe=recipe, geometry=geometry)
        layout = _arena_layout(config, _capabilities_for(recipe))
        return _cco_alloc_bytes(layout.total_bytes, granularity)

    @classmethod
    def _legacy_vmm_bound(
        cls,
        granularity,
        *,
        world_size,
        hidden_dim,
        max_tokens_per_rank,
        experts,
        topk,
        stage1_fused=False,
    ):
        """The largest arena any recipe with this dispatch takes. inter_dim is
        not named, so the compact rows are sized for the widest GEMM tile a
        CSV row names."""
        geometry = MegaMoEGeometry(
            rank=0,
            world_size=world_size,
            model_dim=hidden_dim,
            inter_dim=1,
            experts=experts,
            topk=topk,
            max_tokens_per_rank=max_tokens_per_rank,
        )
        if stage1_fused:
            candidates = [
                MegaMoERecipe(dispatch=DispatchKind.COMPACT, dispatch_wire=wire)
                for wire in ("fp8", "fp4")
            ]
        else:
            candidates = [
                MegaMoERecipe(dispatch_wire=wire, combine=combine, combine_wires=wires)
                for wire in _DISPATCH_WIRES
                for combine, wires in (
                    (CombineKind.FUSED_SCATTER, ("bf16",)),
                    (CombineKind.MORI, ("bf16", "fp4")),
                )
            ]
        caps = None if stage1_fused else _mori_capabilities()
        sizes, refused = [], []
        for recipe in candidates:
            try:
                config = MegaMoEConfig(recipe=recipe, geometry=geometry)
            except ValueError as error:
                refused.append(error)  # e.g. mori's fp4 combine at this hidden
                continue
            dispatch, combine = _stage_classes(recipe)
            dispatch_regions = (
                _CompactDispatch.regions_for_tile(
                    config, _MAX_COMPACT_TILE_M, s1f=read_s1f_mode()
                )
                if stage1_fused
                else dispatch.regions(config, caps)
            )
            layout = _ArenaLayout.merge(
                dispatch_regions,
                combine.regions(config, caps),
                *_legacy_mega_regions(config),
            )
            sizes.append(layout.total_bytes)
        if not sizes:
            raise ValueError(
                f"no recipe with stage1_fused={bool(stage1_fused)} runs at "
                f"world_size={world_size}, hidden_dim={hidden_dim}, "
                f"max_tokens_per_rank={max_tokens_per_rank}, experts={experts}, "
                f"topk={topk}: {refused[-1]}"
            )
        return _cco_alloc_bytes(max(sizes), granularity)

    @cached_property
    def _situ_floats(self):
        """Read device betas once before graph capture, only for the megakernel."""
        if self.compute.activation != ActivationType.Situv2:
            return 1.0, 1.0
        return (
            DEFAULT_SITUV2_BETA if self.situ_beta is None else float(self.situ_beta),
            (
                DEFAULT_SITUV2_LINEAR_BETA
                if self.situ_linear_beta is None
                else float(self.situ_linear_beta)
            ),
        )

    def _build(self, recipe, geometry, communicator, situ_beta, situ_linear_beta):
        config = MegaMoEConfig(recipe=recipe, geometry=geometry)
        self.recipe = recipe
        self.geometry = geometry
        self.situ_beta = situ_beta
        self.situ_linear_beta = situ_linear_beta

        device = torch.device("cuda", torch.cuda.current_device())
        self.expert_mask = torch.zeros(
            geometry.experts, dtype=torch.int32, device=device
        )
        first_expert = geometry.rank * geometry.experts_per_rank
        self.expert_mask[first_expert : first_expert + geometry.experts_per_rank] = 1
        self._config = config
        self._ep = _EpDispatcher(config, communicator)
        # The arena and wire modes are now fixed: compile what a forward
        # launches in this process (see ``warmup.warm_up``).
        from .warmup import warm_up

        warm_up(self)

    @property
    def compute(self) -> ExpertComputeConfig:
        return self.recipe.compute

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor | None,
        topk_ids: torch.Tensor | None,
        *,
        w1: torch.Tensor,
        w2: torch.Tensor,
        w1_scale: torch.Tensor,
        w2_scale: torch.Tensor,
        bias1: torch.Tensor | None = None,
        bias2: torch.Tensor | None = None,
        a1_scale: torch.Tensor | None = None,
        a2_scale: torch.Tensor | None = None,
        recv_token_bound: int | None = None,
        next_topk_ids: torch.Tensor | None = None,
        next_recv_token_bound: int | None = None,
        combine_quant: str | None = None,
        combine_wire: str | None = None,
        recv_counter_is_zero: bool = False,
        shared_add: torch.Tensor | None = None,
        shared_ready: torch.cuda.Event | None = None,
        shared_experts: SharedExperts | None = None,
        routed_scale: float = 1.0,
        post_gemm2_rms_weight: torch.Tensor | None = None,
        post_gemm2_rms_eps: float = 1e-6,
        router: tuple | None = None,
        next_norm: tuple | None = None,
        residual: torch.Tensor | tuple | None = None,
    ) -> torch.Tensor:
        """Run one MoE layer: dispatch, its expert GEMM, then combine.

        ``recv_token_bound`` caps how many recv slots the GEMM is shown. Dispatch
        always fills a world_size*max_tokens_per_rank arena, so a caller that
        knows a tighter static bound (e.g. the global input token count before
        top-k expansion) can shrink the GEMM's grid with it. It must be a Python int
        so the shape stays static under graph capture, and must not cut below the
        received count -- the kernels skip the tail past the device-side count on
        their own. Every rank must pass the same bound: on the compact dispatch
        it picks the row alignment all senders lay their rows out with.
        For unequal local token counts, use their global sum, not this rank's
        count times world_size. Omitting the bound uses the common arena capacity.

        ``next_topk_ids`` (and optional ``next_recv_token_bound``) issue the next
        layer's compact plan right after this dispatch, on the same stream (the
        plan never runs on a side stream). The two plans use independent
        hist/done slots and local tok_map/psum buffers. The next forward has to
        pass the same bound the plan was started with.

        ``combine_wire`` picks this step's combine wire out of the recipe's
        ``combine_wires``, so a caller can quantize the steps with enough tokens
        on the wire to pay for it and leave the rest on bf16. Omitting it means
        bf16 -- building a format only makes it available, each step still has to
        ask for it. ``combine_quant`` is the same choice in the older spelling
        (none / mxfp8 / mxfp4).

        ``recv_counter_is_zero`` is accepted and ignored: the dispatch
        overwrites the received count, so there is no reset to skip.

        ``shared_add`` (bf16 ``[tokens, hidden]``, e.g. the shared expert's
        output) is added to the result by the combine itself, so the caller
        needs no separate add. ``shared_ready``, when given, is waited on by
        the current stream just before the staged combine. The persistent
        kernel needs the whole device, so it waits before dispatch instead
        and adds the ready rows in its own reduce.

        ``shared_experts`` runs prepared local MXFP8 SiLU gate/up in S1F and
        down alongside GEMM2, then adds each shared output in combine.
        It requires fused scatter; pass neither shared_add nor
        shared_ready. Its input/scales describe the local hidden_states in
        original token order and bypass dispatch. Fused shared down uses the
        non-persistent, k_waves=1 GEMM2 path. Shared experts use the same S1F
        eligibility as routed-only execution, without a separate token limit.
        Shared tiles follow the routed configuration selected by that common
        receive bound; local shared input M only determines the local work size.
        A step the megakernel serves runs gate/up, down and the add inside
        its one launch instead (megakernel.shared).
        ``routed_scale`` scales the routed experts' sum before the shared
        outputs are added (a model's routed scaling factor; MiniMax-M3.1: 2).
        The megakernel and the fused combine's bf16-wire reduce multiply the
        fp32 routed sum by it (a compile-time constant of the kernel, no extra
        launch). A step on another combine (quantized wire, post-GEMM2 norm,
        MORI) gets it through the top-k weights instead.
        If S1F is unavailable, MoE runs standalone A8W8 gate/up and down
        before combine, using the same prepared inputs and output buffers.
        A positive swiglu_limit is applied by the fused shared gate/up
        epilogue too (gate upper-clamped, up symmetrically clamped, then SiLU),
        matching the standalone path. With ``ActivationType.Swiglu`` (MiniMax-M3.1)
        the shared gate/up is SwiGLU-OAI like the routed experts, limit 7.0
        unless the recipe names one.
        ``post_gemm2_rms_weight`` is this layer's post-GEMM2 RMSNorm weight.
        It is required when the recipe enables ``post_expert_norm``.
        ``router``: MiniMax-M3.1's ``(weight, bias or None[, renorm=True[,
        num_valid_rows=None]])`` instead of finished routes; rows from the int32
        num_valid_rows on are padding and run no expert. topk_weights / topk_ids, when given, are then outputs.
        The persistent decode kernel routes inside its launch; any other step
        launches flydsl_moe_router_topk first. Both give the same bits.
        ``next_norm``: the next layer's RMSNorm, ``(weight, epsilon[, gemma=True[,
        mxfp8=False]])``, over this layer's output plus ``residual`` (bf16
        ``[tokens, hidden]``, or a pair of them: in and out). forward then
        returns the normalized rows and leaves the sum in ``residual`` (the
        pair's second). With mxfp8 the rows are ``(E4M3 values, row-major E8M0
        bytes per 32 columns)``, new tensors, quantized from the bf16 row. The
        persistent decode kernel runs all of it in its reduce; any other step
        launches rmsnorm2d_fwd_with_add, and the quantization, behind the MoE.
        Both give the same bits.
        """
        if next_norm is not None:
            next_norm = self._check_next_norm(hidden_states, next_norm, residual)
        elif residual is not None:
            raise ValueError("residual is next_norm's")
        if router is not None:
            router, topk_weights, topk_ids = self._check_router(
                hidden_states, router, topk_weights, topk_ids
            )
        res = self._moev2(dict(locals()))
        if res is not None:
            return res
        if combine_wire is not None:
            if combine_quant is not None:
                raise ValueError("pass combine_wire or combine_quant, not both")
            if combine_wire not in _COMBINE_WIRE_QUANT:
                raise ValueError(
                    f"combine_wire must be one of {tuple(_COMBINE_WIRE_QUANT)}, "
                    f"got {combine_wire!r}"
                )
            combine_quant = _COMBINE_WIRE_QUANT[combine_wire]
        quant_bits = self._resolve_combine_quant(combine_quant)
        self._check_inputs(
            hidden_states, topk_weights, topk_ids, w1, w2, w1_scale, w2_scale, a1_scale
        )
        self._check_post_norm(hidden_states, post_gemm2_rms_weight, post_gemm2_rms_eps)
        routed_scale = float(routed_scale)
        ep = self._ep
        if shared_experts is not None:
            if shared_add is not None or shared_ready is not None:
                raise ValueError(
                    "shared_experts cannot be combined with shared_add/ready"
                )
            if (
                shared_experts.x.shape != hidden_states.shape
                or shared_experts.x.device != hidden_states.device
            ):
                raise ValueError(
                    "shared expert input must match local hidden_states shape/device"
                )
        mk = self._megakernel_for(recv_token_bound)
        if router is not None and not (
            mk is not None
            and mk.serves_router(hidden_states.shape[0], recv_token_bound)
        ):
            self._route(hidden_states, router, topk_weights, topk_ids)
            router = None
        if (
            mk is not None
            and not quant_bits
            and bias1 is None
            and bias2 is None
            # The external add is one already-reduced BF16 plane. Multiple
            # external planes retain the staged combine's rounding loop.
            and (shared_add is None or shared_add.dim() == 2)
            and (
                shared_experts is None
                or mk.serves_shared(shared_experts, hidden_states.shape[0])
            )
        ):
            # Every rank passes the same bound, so the ranks agree on the path.
            # A plan an earlier staged layer started for this step is dropped.
            if shared_ready is not None:
                torch.cuda.current_stream().wait_event(shared_ready)
            ep.drop_pending_plan()
            fused_norm = next_norm is not None and mk.serves_norm(
                shared_experts is not None, hidden_states.shape[0]
            )
            out = mk.forward(
                hidden_states,
                topk_weights,
                topk_ids,
                w1=w1,
                w2=w2,
                # Raw scale pointers carry no strides. Match the grouped
                # GEMM's logical order; placed scales are already contiguous.
                w1_scale=w1_scale.contiguous(),
                w2_scale=w2_scale.contiguous(),
                recv_token_bound=recv_token_bound,
                situ=self._situ_floats,
                shared_experts=shared_experts,
                shared_add=shared_add,
                routed_scale=routed_scale,
                **({} if router is None else {"router": router}),
                **({"next_norm": next_norm} if fused_norm else {}),
            )
            return out if fused_norm else self._run_next_norm(out, next_norm)
        if router is not None:
            self._route(hidden_states, router, topk_weights, topk_ids)
        topk_weights, routed_scale = self._staged_routed_scale(
            topk_weights, routed_scale, quant_bits, post_gemm2_rms_weight
        )
        step_kw = {}
        s1f = False
        hook = None
        disp = ep._dispatch
        if isinstance(disp, _CompactDispatch):
            # The tile is fixed before the stage-1 verdict, which is per tile.
            disp.prepare_step(recv_token_bound)
            s1f = disp.fusion.eligible(bias1, bias2)
            if s1f:
                # No in-forward plan prefetch under S1F: without the dispatch
                # tail, the next layer's plan must come after this rank's
                # reduce. The next forward launches its plan in stream order.
                next_topk_ids = None
                hook = disp.fusion.gemm1
            step_kw = {"begin_step": False, "s1f": s1f}
        if shared_experts is not None:
            if not getattr(ep._combine, "adds_shared", False):
                raise ValueError("shared_experts requires fused scatter")
            if s1f:
                hook = partial(hook, shared_experts=shared_experts)
            shared_add = shared_experts.output
        batch = ep.dispatch(
            hidden_states,
            topk_weights,
            topk_ids,
            recv_token_bound=recv_token_bound,
            next_topk_ids=next_topk_ids,
            next_recv_token_bound=next_recv_token_bound,
            **step_kw,
        )
        target = ep.prepare(batch, quant_bits)
        if hook is not None and target.scatter is not None:
            # The grouped GEMM reads the hook off dispatch_context (the same
            # scatter object on the compact path), so swap both: replacing
            # target.scatter alone leaves the probe / stage-1 hook unreachable.
            hooked = dataclasses.replace(
                target.scatter, stage1_gemm1=hook, shared_experts=shared_experts
            )
            if target.dispatch_context is target.scatter:
                target.dispatch_context = hooked
            target.scatter = hooked
        expert_out = self._compute(
            batch,
            target,
            w1=w1,
            w2=w2,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            bias1=bias1,
            bias2=bias2,
            a1_scale=a1_scale,
            a2_scale=a2_scale,
            post_gemm2_rms_weight=post_gemm2_rms_weight,
            post_gemm2_rms_eps=post_gemm2_rms_eps,
        )
        if isinstance(disp, _CompactDispatch):
            disp.fusion.finish(s1f)
        if shared_experts is not None and not s1f:
            shared_experts.forward(*self.compute.shared_gate_up())
        if shared_ready is not None:
            torch.cuda.current_stream().wait_event(shared_ready)
        post_norm = (
            None
            if post_gemm2_rms_weight is None
            else (post_gemm2_rms_weight, post_gemm2_rms_eps, topk_weights)
        )
        out = ep.combine(
            batch.routing,
            quant_bits,
            expert_out,
            shared_add=shared_add,
            post_norm=post_norm,
            **({"routed_scale": routed_scale} if routed_scale != 1.0 else {}),
        )
        return self._run_next_norm(out, next_norm)

    __call__ = forward

    def _check_router(self, x, router, weights, ids):
        """``router`` as (weight, bias, renorm, row count), and its two outputs."""
        weight, bias, renorm, count = (*router, *(True, None)[len(router) - 2 :])
        tokens = int(x.shape[0])
        n, k = weight.shape
        if tokens and not self._router_split(x, weight):
            raise ValueError(
                f"router: no single-launch router for {tokens} x {n} x {k}"
            )
        for name, t, dtype, shape in (
            ("weight", weight, torch.bfloat16, (n, x.shape[1])),
            ("bias", bias, torch.float32, (n,)),
            ("num_valid_rows", count, torch.int32, None),
        ):
            if t is not None and (
                t.dtype != dtype
                or (t.numel() != 1 if shape is None else tuple(t.shape) != shape)
                or not t.is_contiguous()
                or t.device != x.device
                or t.data_ptr() % 4
            ):
                raise ValueError(f"router {name} must be contiguous {dtype} {shape}")
        if weights is None:
            weights = torch.empty((tokens, self.topk), device=x.device)
        if ids is None:
            ids = torch.empty((tokens, self.topk), dtype=torch.int32, device=x.device)
        return (weight, bias, bool(renorm), count), weights, ids

    @staticmethod
    def _router_split(x, weight):
        """The single-launch router's split for x, or None. A step under its 8
        rows (an idle rank's placeholder) takes it too: refusing one there would
        leave the other ranks waiting in their launch."""
        from aiter.ops.flydsl.moe_front_gfx1250 import router_split_k

        return router_split_k(max(x.shape[0], 8), *weight.shape, x.dtype, x.dtype)

    def _route(self, x, router, weights, ids):
        from aiter.ops.flydsl.moe_front_gfx1250 import flydsl_moe_router_topk

        if x.shape[0]:
            weight, bias, renorm, count = router
            flydsl_moe_router_topk(
                x,
                weight,
                bias,
                self.topk,
                self._router_split(x, weight),
                need_renorm=renorm,
                num_valid_rows=count,
                topk_weights=weights,
                topk_ids=ids,
            )

    def _check_next_norm(self, x, next_norm, residual):
        """``next_norm`` as (weight, epsilon, gemma, mxfp8, residual in, out)."""
        weight, eps, gemma, mxfp8 = (*next_norm, *(True, False)[len(next_norm) - 2 :])
        pair = residual if isinstance(residual, tuple) else (residual, residual)
        if len(pair) != 2:
            raise ValueError("residual must be a tensor or (in, out)")
        for name, t, shape in (
            ("weight", weight, (x.shape[1],)),
            ("residual", pair[0], tuple(x.shape)),
            ("residual", pair[1], tuple(x.shape)),
        ):
            if (
                t is None
                or t.dtype != torch.bfloat16
                or tuple(t.shape) != shape
                or not t.is_contiguous()
                or t.device != x.device
                or t.data_ptr() % 16
            ):
                raise ValueError(
                    f"next_norm {name} must be contiguous, 16-byte aligned bf16 {shape}"
                )
        return weight, float(eps), bool(gemma), bool(mxfp8), *pair

    def _run_next_norm(self, x, next_norm):
        """``next_norm`` in a launch of its own, where the MoE's did not run it."""
        if next_norm is None:
            return x
        from aiter.ops.quant import dynamic_per_group_scaled_quant
        from aiter.ops.rmsnorm import rmsnorm2d_fwd_with_add

        from .megakernel.host import mxfp8_rows

        weight, eps, gemma, mxfp8, residual, residual_out = next_norm
        if not x.shape[0]:
            return mxfp8_rows(x) if mxfp8 else x
        out = torch.empty_like(x)
        rmsnorm2d_fwd_with_add(
            out, x, residual, residual_out, weight, eps, gemma_norm=gemma
        )
        if mxfp8:
            values, scales = mxfp8_rows(x)
            dynamic_per_group_scaled_quant(values, out, scales, 32, shuffle_scale=False)
            return values, scales
        return out

    def _megakernel_for(self, bound):
        """Staged-only dispatchers need not implement megakernel selection."""
        select = getattr(self._ep, "megakernel_for", None)
        return select(bound) if select is not None else None

    def _staged_routed_scale(self, weights, scale, quant_bits, post_norm_weight):
        """Apply the scale exactly once on the staged path."""
        if scale != 1.0 and not (
            getattr(self._ep._combine, "scales_routed", False)
            and not quant_bits
            and post_norm_weight is None
        ):
            return weights * scale, 1.0
        return weights, scale

    def _moev2(self, args):
        """The output of the moev2 path that claims this forward (`args`: its
        arguments by name), or None to run here."""
        if not moev2_paths.any_active("mega_gfx1250"):
            return None
        # The moev2 adapter handles a precomputed shared_add, but cannot
        # execute a shared FFN or scale the routed sum before that add.
        if (
            args.get("shared_experts") is not None
            or args.get("routed_scale", 1.0) != 1.0
            or args.get("router") is not None
            or args.get("next_norm") is not None
        ):
            return None
        call = {"mega": self, **{k: v for k, v in args.items() if k != "self"}}
        v2_path = moev2_paths.route_to_v2(call, "mega_gfx1250")
        if v2_path is None:
            return None
        res = v2_path.run(call)
        return None if res is moev2_paths.DECLINED else res

    def _check_inputs(
        self,
        hidden_states,
        topk_weights,
        topk_ids,
        w1,
        w2,
        w1_scale,
        w2_scale,
        a1_scale,
    ) -> None:
        if hidden_states.dtype != torch.bfloat16 or not hidden_states.is_contiguous():
            raise ValueError("hidden_states must be contiguous bfloat16")
        if topk_weights.dtype != torch.float32 or not topk_weights.is_contiguous():
            raise ValueError("topk_weights must be contiguous float32")
        if topk_ids.dtype != torch.int32 or not topk_ids.is_contiguous():
            raise ValueError("topk_ids must be contiguous int32")
        if os.environ.get("AITER_DISABLE_GROUPED_A8W4", "0") == "1":
            raise RuntimeError(
                "MegaMoE fused stage2 scatter requires the grouped A8W4 kernel; "
                "AITER_DISABLE_GROUPED_A8W4=1 is not supported"
            )
        if w1_scale is None or w2_scale is None:
            raise ValueError(
                "MegaMoE fused stage2 scatter requires both w1_scale and w2_scale"
            )
        supported_weight_dtypes = (torch.uint8, dtypes.fp4x2)
        if (
            w1.dtype not in supported_weight_dtypes
            or w2.dtype not in supported_weight_dtypes
        ):
            raise ValueError(
                "MegaMoE fused stage2 scatter requires MXFP4 w1/w2 weights "
                f"(uint8 or fp4x2), got {w1.dtype} and {w2.dtype}"
            )
        expected_w1_shape = (
            self.experts_per_rank,
            2 * self.inter_dim,
            self.model_dim // 2,
        )
        expected_w2_shape = (
            self.experts_per_rank,
            self.model_dim,
            self.inter_dim // 2,
        )
        if tuple(w1.shape) != expected_w1_shape:
            raise ValueError(
                "MegaMoE fused stage2 scatter requires interleaved G1U1 w1 with "
                f"shape {expected_w1_shape}, got {tuple(w1.shape)}"
            )
        if tuple(w2.shape) != expected_w2_shape:
            raise ValueError(
                f"MegaMoE fused stage2 scatter requires w2 shape "
                f"{expected_w2_shape}, got {tuple(w2.shape)}"
            )
        token_count = int(hidden_states.shape[0])
        if token_count > self.max_tokens_per_rank:
            raise ValueError(
                f"tokens={token_count} exceeds max_tokens_per_rank="
                f"{self.max_tokens_per_rank}"
            )
        expected_shape = (token_count, self.topk)
        if tuple(topk_weights.shape) != expected_shape:
            raise ValueError(
                f"topk_weights must have shape {expected_shape}, "
                f"got {tuple(topk_weights.shape)}"
            )
        if tuple(topk_ids.shape) != expected_shape:
            raise ValueError(
                f"topk_ids must have shape {expected_shape}, "
                f"got {tuple(topk_ids.shape)}"
            )
        if self._config.is_quant_dispatch_wire and a1_scale is not None:
            raise ValueError(
                "a1_scale is produced by the quantizing dispatch wire itself; a "
                "caller-supplied one would be silently discarded"
            )

    def _check_post_norm(self, hidden_states, weight, eps) -> None:
        if not self.recipe.post_expert_norm:
            if weight is not None:
                raise ValueError(
                    "post_gemm2_rms_weight needs a recipe with post_expert_norm"
                )
            return
        if weight is None:
            raise ValueError(
                "post_gemm2_rms_weight is required: the recipe enables "
                "post_expert_norm"
            )
        if weight.ndim != 1 or weight.numel() != self.model_dim:
            raise ValueError(
                f"post_gemm2_rms_weight must have shape ({self.model_dim},), "
                f"got {tuple(weight.shape)}"
            )
        if weight.dtype != torch.bfloat16 or not weight.is_contiguous():
            raise ValueError("post_gemm2_rms_weight must be contiguous bfloat16")
        if weight.device != hidden_states.device:
            raise ValueError("post_gemm2_rms_weight must be on the input device")
        if eps <= 0:
            raise ValueError("post_gemm2_rms_eps must be positive")

    def _compute(
        self,
        batch: _DispatchBatch,
        target: _ComputeTarget,
        *,
        w1,
        w2,
        w1_scale,
        w2_scale,
        bias1,
        bias2,
        a1_scale,
        a2_scale,
        post_gemm2_rms_weight=None,
        post_gemm2_rms_eps=1e-6,
    ) -> torch.Tensor:
        """The expert GEMM over one dispatched batch, leaving its rows where
        ``target`` says. Knows nothing of the transport beyond those two."""
        from aiter.ops.flydsl.grouped_moe_gfx1250 import (
            set_flydsl_dispatch_context,
        )

        compute = self.recipe.compute
        keys = self._gemm_keys()
        extra = {}
        if keys["quant_dtype_a"] is not None:
            extra["quant_dtype_a"] = keys["quant_dtype_a"]
        if compute.activation == ActivationType.Situv2:
            extra["beta"] = self.situ_beta
            extra["linear_beta"] = self.situ_linear_beta
        # The grouped GEMM finds an expert-grouped batch's grouping here, not in
        # its arguments.
        set_flydsl_dispatch_context(target.dispatch_context)
        try:
            return fused_moe(
                batch.x,
                w1,
                w2,
                batch.topk_weights,
                batch.topk_ids,
                expert_mask=self.expert_mask,
                activation=keys["activation"],
                gate_mode=keys["gate_mode"],
                quant_type=keys["quant_type"],
                w1_scale=w1_scale,
                w2_scale=w2_scale,
                a1_scale=a1_scale if batch.scales is None else batch.scales,
                a2_scale=a2_scale,
                bias1=bias1,
                bias2=bias2,
                hidden_pad=compute.hidden_pad,
                intermediate_pad=compute.intermediate_pad,
                dtype=keys["dtype"],
                num_local_tokens=batch.num_local_tokens,
                swiglu_limit=compute.swiglu_limit,
                stage2_scatter=target.scatter,
                output=target.output,
                post_gemm2_rms_weight=post_gemm2_rms_weight,
                post_gemm2_rms_eps=post_gemm2_rms_eps,
                **extra,
            )
        finally:
            set_flydsl_dispatch_context(None)

    def _resolve_combine_quant(self, combine_quant: str | None) -> int:
        """This step's combine payload width, checked against what was built.

        Unnamed means bf16. The constructor's ``combine_quant`` says which
        formats exist, not which one runs: a quantized wire only pays off once
        there are enough tokens on it to outweigh the per-token quant/dequant
        pair, and that is a property of the step, so a step has to ask.
        """
        if combine_quant is None:
            return 0
        if combine_quant not in _COMBINE_QUANT_MODES:
            raise ValueError(
                f"combine_quant must be one of {_COMBINE_QUANT_MODES}, "
                f"got {combine_quant!r}"
            )
        bits = _COMBINE_QUANT_BITS[combine_quant]
        built = self._config.combine_quant_bit_modes
        if bits not in built:
            raise ValueError(
                f"combine_quant={combine_quant!r} was not built: this MegaMoE "
                f"was constructed with combine_quant="
                f"{self._config.combine_quant!r}, which builds a combine for "
                f"{sorted(built)} bit widths only. Name the format at "
                "construction to make it available per step."
            )
        return bits

    def warmup_compact_plan(
        self,
        recv_token_bound: int | None = None,
        token_count: int | None = None,
        *,
        weights: (
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None
        ) = None,
        shared_experts: SharedExperts | None = None,
        shared_add: bool = False,
        routed_scale: float = 1.0,
        router: tuple | None = None,
        next_norm: tuple | None = None,
    ) -> None:
        """Compile the compact plan this bound needs, before any graph capture.
        ``token_count`` sizes the plan grid; the bound picks the tile.

        The plan is compiled per tile alignment and the alignment follows the
        bound's token bucket, so a captured batch whose bucket never ran eagerly
        would reach the JIT inside the capture -- which the plan refuses. A
        caller that captures a ladder of batch sizes warms every rung through
        here first. A no-op off the compact path. Bounds a megakernel serves
        are warmed too: a step with a quantized combine wire or biases still
        runs the staged path. A megakernel that serves the bound is compiled
        and lined up across the ranks here as well, so its first launch need
        not do either inside a capture; every rank warms the same bounds.

        For IOD placement, pass the layer's ``weights=(w1, w2, w1_scale, w2_scale)``.
        For fused FP8 shared experts pass the step's ``shared_experts`` as in
        forward, and the step's ``routed_scale`` (compiled into the megakernel).
        For an external BF16 shared output pass ``shared_add=True`` instead.
        A step that passes ``router`` or ``next_norm`` to forward passes it here
        too.
        Warm each distinct combination before capture; without any of them
        this compiles the unplaced, routed-only variant.
        """
        self._ep.warmup(recv_token_bound, token_count)
        mk = self._megakernel_for(recv_token_bound)
        if mk is None:
            return
        _ = self._situ_floats
        mk.warmup(
            recv_token_bound,
            weights=weights,
            shared_experts=shared_experts,
            shared_add=shared_add,
            routed_scale=float(routed_scale),
            **self._router_variant(mk, router, recv_token_bound),
            **self._norm_variant(mk, next_norm, shared_experts is not None),
        )

    @staticmethod
    def _router_variant(mk, router, bound) -> dict:
        """The warmup's name for a forward with ``router``."""
        if router is None or not mk.serves_router(0, bound):
            return {}
        _, bias, renorm, count = (*router, *(True, None)[len(router) - 2 :])
        return {"route": (bool(renorm), bias is not None, count is not None)}

    @staticmethod
    def _norm_variant(mk, next_norm, in_kernel_shared) -> dict:
        """The warmup's name for a forward with ``next_norm``."""
        if next_norm is None or not mk.serves_norm(in_kernel_shared, 0):
            return {}
        _, eps, gemma, mxfp8 = (*next_norm, *(True, False)[len(next_norm) - 2 :])
        return {"norm": (float(eps), bool(gemma), bool(mxfp8))}

    def prefetch_compact_plan(
        self,
        topk_ids: torch.Tensor,
        recv_token_bound: int | None = None,
    ) -> None:
        """Launch ``tdm_compact_plan`` into the current slot, in stream order.

        The plan only needs ``topk_ids``, so the caller may issue it before the
        first layer's RMSNorm. A no-op off the compact path, and for a bound a
        megakernel serves (a side-stream plan must not hold CUs while it runs;
        a step that falls back to the staged path plans in its own forward).
        """
        if self._megakernel_for(recv_token_bound) is not None:
            return
        self._ep.prefetch(topk_ids, recv_token_bound)

    def _gemm_keys(self) -> dict:
        """What `_compute` hands `fused_moe` to select the expert GEMM, and what
        `m_tile` resolves that GEMM's tiles with."""
        compute = self.recipe.compute
        return {
            "activation": compute.activation,
            "gate_mode": compute.gate_mode,
            "quant_type": compute.quant_type,
            "dtype": dtypes.bf16,
            # A quantizing wire fixes the GEMM's A operand; bf16 leaves it to
            # fused_moe.
            "quant_dtype_a": self._config.dispatch_wire_spec.quant_dtype,
        }

    def m_tile(self, recv_token_bound: int | None = None) -> int:
        """Rows each local expert's routed rows are padded to by
        ``forward(recv_token_bound=recv_token_bound)``: an expert's tile count is
        ``ceil(rows / m_tile())``. Pure: resolves the same config forward() would
        launch without touching dispatch state or the GPU.

        On the compact dispatch this is the plan's row alignment
        (``_CompactDispatch.align_m_for``). On mori's, the GEMM
        (``grouped_gemm_gfx1250_a8w4``) aligns the bound's rows itself, and
        ``resolve_grouped_tiles`` is that decision, given the keys `_compute`
        hands ``fused_moe`` (`_gemm_keys`); on the bf16 wire ``fused_moe``'s
        ``resolve_activation_dtype`` picks ``q_dtype_a`` first.
        """
        disp = self._ep._dispatch
        if isinstance(disp, _CompactDispatch):
            return disp.align_m_for(recv_token_bound)
        # The live GPU, as fused_moe and grouped_gemm_gfx1250_a8w4 read it (this
        # module's get_gfx is the build-time one).
        from aiter.jit.utils.chip_info import get_gfx_runtime
        from aiter.moev2.policy import resolve_activation_dtype
        from aiter.ops.flydsl.grouped_moe_gfx1250 import resolve_grouped_tiles

        config, keys = self._config, self._gemm_keys()
        bound = config.max_recv if recv_token_bound is None else int(recv_token_bound)
        gfx = get_gfx_runtime()
        q_dtype_a = keys["quant_dtype_a"]
        if q_dtype_a is None:
            q_dtype_a = resolve_activation_dtype(
                keys["quant_type"],
                dtypes.fp4x2,
                activation=keys["activation"],
                gate_mode=keys["gate_mode"],
                M=bound,
                hidden_dtype=torch.bfloat16,
                gfx=gfx,
            )
        return resolve_grouped_tiles(
            q_dtype_a=q_dtype_a,
            is_grouped_a4w4=q_dtype_a == dtypes.fp4x2,
            gfx=gfx,
            # The fp4/fp8 wires hand the GEMM their own scales with quantized
            # rows; the bf16 wire hands it bf16 rows.
            a1_scale_given=config.is_quant_dispatch_wire,
            csv_token_count=bound,
            split_m=None,
            model_dim=config.hidden_dim,
            inter_dim=config.geometry.inter_dim,
            experts=config.experts_per_rank,
            topk=-1,
            activation=keys["activation"],
            dtype=keys["dtype"],
            q_dtype_w=dtypes.fp4x2,
            quant_type=keys["quant_type"],
            ep_fused=self.recipe.combine == CombineKind.FUSED_SCATTER,
        ).align_m

    # -- for callers that drive the transport themselves (ATOM's Triton experts)
    @property
    def _arena(self) -> SymmetricArena:
        return self._ep.arena

    def _dispatch(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        recv_counter_is_zero: bool = False,
    ):
        """Dispatch alone: (recv_x, recv_weights, recv_indices, total_recv,
        routing), each over the arena's full recv rows."""
        ep = self._ep
        batch = ep.dispatch(hidden_states, topk_weights, topk_ids, begin_step=False)
        return (*ep.recv_views(), ep.total_recv, batch.routing)

    def _recv_dispatch_scales(self) -> torch.Tensor | None:
        """The forwarded e8m0 rows, or None on the bf16 wire."""
        return self._ep.recv_scales

    def _combine(
        self,
        routing: Routing,
        combine_quant_bits: int = 0,
        expert_out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Combine alone, on the ``combine_quant_bits`` wire (bf16 by default).
        On the fused path the results are already in the peers' slots; on
        mori's, ``expert_out`` is fused_moe's output in its staging rows."""
        return self._ep.combine(routing, combine_quant_bits, expert_out)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self._ep.close()
