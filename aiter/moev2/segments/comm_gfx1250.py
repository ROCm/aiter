# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Segments `comm.dispatch_gfx1250` and `comm.combine_gfx1250`: the communication of
`MegaMoEGfx1250` (gfx1250, EP), around `grouped_gfx1250` (`GROUPED_P2P`).

The pipeline stays in `aiter.ops.flydsl.kernels.mega_moe_gfx1250`: one `MegaMoEGfx1250`
instance (its recipe's dispatch and combine stages over one cco symmetric arena), owned
by the dispatch segment, which adopts it or creates it at `prepare`. The plan works in
that arena: the dispatch writes the received rows there (boundary A, `tokens`), the
grouped GEMM leaves its rows where the combine's compute target says (boundary B:
scattered into the peers' slots, `p2p_scatter`, or in this rank's staging rows,
`routed_out`), and the combine sums them into this rank's tokens. The combine segment
has no state of its own.

The methods are `MegaMoEGfx1250.forward` statement for statement, called in its order by
path `mega_moe_gfx1250` (`migration.mega_moe_gfx1250.forward`): `CommCombineGfx1250.bits`,
`CommDispatchGfx1250.check`, `begin`, `dispatch`, `CommCombineGfx1250.target`, the
grouped launch, `CommDispatchGfx1250.finish`, `CommCombineGfx1250.combine`.
"""

import dataclasses
from dataclasses import dataclass

import torch

from aiter import dtypes

from ..dispatch.buf import CALL_INPUT, Buf
from ..dispatch.ops import Op
from ..problem import FrozenMap, ScaleSpec
from .base import Cap, MemoryNeed, Params, Segment
from .grouped_gfx1250 import GFX1250, STAGED
from .mxfp4 import mxfp4, mxfp8

# The dispatch wire's formats, by `dispatch_wire`.
WIRE_FORMATS = {"bf16": ScaleSpec(dtypes.bf16), "fp8": mxfp8(), "fp4": mxfp4()}


def _mega():
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250 import mega_moe

    return mega_moe


def _compact_dispatch():
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250.stages.dispatch_compact import (
        _CompactDispatch,
    )

    return _CompactDispatch


def compact_geometry(spec, recv_token_bound) -> dict | None:
    """What the compact dispatch of `spec` (a `MegaSpec`) resolves in each process for
    a step with `recv_token_bound`, and every peer's must match: the arena's row
    geometry and the step's (from the grouped-GEMM tuning rows and the `AITER_TDM_*`
    overrides), which peers' row offsets follow, and the inputs that decide whether the
    step runs the stage-1 kernel, which peers run together or not at all. Nothing is
    allocated. None off the compact dispatch."""
    from aiter.jit.utils.chip_info import get_cu_num
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250.recipe import MegaMoEConfig
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250.s1f_ctl import (
        allocates_flags,
        gemm1_requant_disabled,
        s1f_max_recv,
    )

    dispatch, _ = stage_classes(spec.recipe)
    if not issubclass(dispatch, _compact_dispatch()):
        return None
    config = MegaMoEConfig(recipe=spec.recipe, geometry=spec.geometry())
    stage = dispatch(config)
    stage1 = None
    if allocates_flags(config):
        stage1 = {
            "cu": int(get_cu_num()),
            "max_recv": s1f_max_recv(config.world_size, config.topk),
            "requant_disabled": gemm1_requant_disabled(),
        }
    return {
        "capacity": dataclasses.asdict(stage.compact),
        "step": dataclasses.asdict(stage.step_geometry(recv_token_bound)),
        "stage1": stage1,
    }


def stage_classes(recipe) -> tuple:
    """The `(dispatch, combine)` stage classes `recipe` names."""
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250.recipe import _stage_classes

    return _stage_classes(recipe)


@dataclass(frozen=True)
class MegaSpec:
    """A `MegaMoEGfx1250` pipeline: its recipe, the geometry besides the group's rank
    (`world_size` is checked against the engine's group), the cco communicator its arena
    is allocated on, and the SiTUv2 betas (`from_recipe`'s arguments)."""

    recipe: object  # MegaMoERecipe
    communicator: object
    world_size: int
    model_dim: int
    inter_dim: int
    experts: int
    topk: int
    max_tokens_per_rank: int
    situ_beta: float | None = None
    situ_linear_beta: float | None = None

    def geometry(self, rank: int = 0):
        return _mega().MegaMoEGeometry(
            rank=rank,
            world_size=self.world_size,
            model_dim=self.model_dim,
            inter_dim=self.inter_dim,
            experts=self.experts,
            topk=self.topk,
            max_tokens_per_rank=self.max_tokens_per_rank,
        )


@dataclass
class Step:
    """What `begin` fixes before the dispatch: the dispatch's step arguments, whether
    the stage-1 fusion (S1F) runs, its GEMM1 hook, and the next layer's ids (dropped
    under S1F)."""

    kwargs: dict
    s1f: bool = False
    hook: object = None
    next_topk_ids: torch.Tensor | None = None


class CommDispatchGfx1250(Segment):
    """The dispatch of a `MegaMoEGfx1250` pipeline, which this segment owns:
    `adopt(mega)` wraps an instance (nothing to prepare), `for_spec(spec)` creates one at
    `prepare(ctx)` on the engine's group. Structure: `dispatch` (mori, or the FlyDSL
    compact plan), `dispatch_wire` (A's format; fp8 and fp4 are lossy) and `layout` (A's
    rows: one per received token, or grouped per expert). Hint: `next_topk_ids`, which
    starts the next layer's compact plan after this dispatch. Legacy has no health or
    reset, so neither has the segment; `release()` closes the pipeline."""

    name = "comm.dispatch_gfx1250"
    covers = (Op.COMM_IN, Op.COMM_IN)
    capabilities = (
        Cap(
            arch=frozenset(GFX1250),
            w1=frozenset({mxfp4()}),
            w2=frozenset({mxfp4()}),
            gate_mode=frozenset({"interleave"}),
            g1u1=frozenset({True}),
            parallel=True,
        ),
    )
    structure_params = frozenset({"dispatch", "dispatch_wire", "layout"})
    stateful = True
    hints = frozenset({"next_topk_ids"})
    lossy_values = FrozenMap({"dispatch_wire": frozenset({"fp8", "fp4"})})

    def __init__(self, mega=None, spec: MegaSpec | None = None):
        self.mega = mega
        self.spec = spec
        self.rank = self.device = None

    @classmethod
    def adopt(cls, mega) -> "CommDispatchGfx1250":
        return cls(mega=mega)

    @classmethod
    def for_spec(cls, spec: MegaSpec) -> "CommDispatchGfx1250":
        return cls(spec=spec)

    @property
    def recipe(self):
        return self.mega.recipe if self.mega is not None else self.spec.recipe

    def params(self):
        """The structure the pipeline was (or will be) built with."""
        recipe = self.recipe
        dispatch, _ = stage_classes(recipe)
        return Params(
            dispatch=recipe.dispatch.value,
            dispatch_wire=recipe.dispatch_wire,
            layout=dispatch.output_layout.value,
        )

    def reads(self, p):
        return (CALL_INPUT,)

    def produces(self, p, params):
        rows = "received" if params.layout == "token_major" else params.layout
        return Buf("tokens", WIRE_FORMATS[params.dispatch_wire], rows=rows)

    def build(self, p, params):
        return self.dispatch

    def workspace_bytes(self) -> MemoryNeed:
        """The arena (`required_vmm_bytes`, the one cco allocation); the stages' device
        buffers are not counted."""
        if self.mega is not None:
            recipe, geometry = self.mega.recipe, self.mega.geometry
        else:
            recipe, geometry = self.spec.recipe, self.spec.geometry()
        return MemoryNeed(
            symmetric=_mega().MegaMoEGfx1250.required_vmm_bytes(recipe, geometry)
        )

    def check_context(self, ctx) -> None:
        spec = self.spec
        if spec is None:
            return
        if ctx.world_size != spec.world_size:
            raise ValueError(
                f"the pipeline is for {spec.world_size} ranks; the group has "
                f"{ctx.world_size}"
            )
        if self.mega is not None:
            # Built for an earlier engine of the same template.
            device = torch.cuda.current_device()
            if (ctx.rank, device) != (self.rank, self.device):
                raise ValueError(
                    f"the pipeline is rank {self.rank}'s on cuda:{self.device}; this "
                    f"rank is {ctx.rank} in the group, on cuda:{device}"
                )

    def prepare(self, ctx) -> None:
        spec = self.spec
        if spec is None or self.mega is not None:
            return
        # The pipeline builds on the current device (the engine's).
        device = torch.cuda.current_device()
        self.mega = _mega().MegaMoEGfx1250.from_recipe(
            spec.recipe,
            spec.geometry(ctx.rank),
            communicator=spec.communicator,
            situ_beta=spec.situ_beta,
            situ_linear_beta=spec.situ_linear_beta,
        )
        self.rank, self.device = ctx.rank, device

    def release(self) -> None:
        if self.mega is not None:
            self.mega.close()
            if self.spec is not None:
                self.mega = None

    def abort(self) -> None:
        # The pipeline's close may be collective: drop a built one unclosed, so that
        # a prepare after a peer's failure builds it again on every rank.
        if self.spec is not None:
            self.mega = None

    # `MegaMoEGfx1250.forward`, in its order.

    def check(self, call) -> None:
        """`forward`'s input checks (after the combine wire's)."""
        mega = self.mega
        mega._check_inputs(
            call["hidden_states"],
            call["topk_weights"],
            call["topk_ids"],
            call["w1"],
            call["w2"],
            call["w1_scale"],
            call["w2_scale"],
            call["a1_scale"],
        )
        mega._check_post_norm(
            call["hidden_states"],
            call["post_gemm2_rms_weight"],
            call["post_gemm2_rms_eps"],
        )

    def compact(self) -> bool:
        return isinstance(self.mega._ep._dispatch, _compact_dispatch())

    def begin(self, call) -> Step:
        """The compact plan's step: its tile, fixed before the stage-1 verdict (which is
        per tile), and that verdict."""
        step = Step({}, next_topk_ids=call["next_topk_ids"])
        if not self.compact():
            return step
        disp = self.mega._ep._dispatch
        disp.prepare_step(call["recv_token_bound"])
        step.s1f = disp.fusion.eligible(call["bias1"], call["bias2"])
        if step.s1f:
            # No in-forward plan prefetch under S1F: without the dispatch tail, the
            # next layer's plan must come after this rank's reduce.
            step.next_topk_ids = None
            step.hook = disp.fusion.gemm1
        step.kwargs = {"begin_step": False, "s1f": step.s1f}
        return step

    def dispatch(self, call, step: Step):
        """The dispatch (collective): the `_DispatchBatch` the GEMM reads (boundary A)."""
        return self.mega._ep.dispatch(
            call["hidden_states"],
            call["topk_weights"],
            call["topk_ids"],
            recv_token_bound=call["recv_token_bound"],
            next_topk_ids=step.next_topk_ids,
            next_recv_token_bound=call["next_recv_token_bound"],
            **step.kwargs,
        )

    def finish(self, step: Step) -> None:
        """The stage-1 fusion's end of step (compact only)."""
        if self.compact():
            self.mega._ep._dispatch.fusion.finish(step.s1f)

    def preview(self, recv_token_bound) -> tuple:
        """`(x, topk_weights, topk_ids, scales, num_local_tokens)` of the batch the
        dispatch will hand the GEMM, before it runs: the stage's recv views (the values
        are not read)."""
        ep = self.mega._ep
        if self.compact():
            disp = ep._dispatch
            return disp.recv_x, disp._dummy_wts, disp._dummy_ids, disp.recv_scales, None
        x, weights, ids = ep.recv_views()
        scales = ep.recv_scales
        if recv_token_bound is not None and 0 < int(recv_token_bound) <= x.shape[0]:
            bound = int(recv_token_bound)
            x, weights, ids = x[:bound], weights[:bound], ids[:bound]
            scales = None if scales is None else scales[:bound]
        return x, weights, ids, scales, ep.total_recv


def weight_shapes(mega) -> tuple:
    """The `(w1, w2)` shapes the pipeline takes: interleaved g1u1 MXFP4, local experts."""
    return (
        (mega.experts_per_rank, 2 * mega.inter_dim, mega.model_dim // 2),
        (mega.experts_per_rank, mega.model_dim, mega.inter_dim // 2),
    )


class CommCombineGfx1250(Segment):
    """The combine of the pipeline `dispatch` owns. Structure: `combine` (the fused
    scatter, which reduces the slots GEMM2 scattered into, or mori's, which moves the
    staging rows) and `combine_wire`, B's format (fp8 and fp4 are lossy), one the recipe
    built. The result is a view of the pipeline's output buffer, overwritten by its next
    forward."""

    name = "comm.combine_gfx1250"
    covers = (Op.REDUCE, Op.COMM_OUT)
    capabilities = (
        Cap(
            arch=frozenset(GFX1250),
            out_dtype=frozenset({dtypes.bf16}),
            features=frozenset({"scatter"}),
            parallel=True,
        ),
    )
    structure_params = frozenset({"combine", "combine_wire"})
    output_lifetime = "until_next_forward"
    lossy_values = FrozenMap({"combine_wire": frozenset({"fp8", "fp4"})})

    def __init__(self, dispatch: CommDispatchGfx1250):
        self.dispatch = dispatch

    def reads(self, p):
        if self.dispatch.recipe.combine.value == "mori":
            return (Buf("routed_out", ScaleSpec(dtypes.bf16), rows=STAGED),)
        return (Buf("p2p_scatter", None),)

    def produces(self, p, params):
        return Buf("out", ScaleSpec(dtypes.bf16))

    def build(self, p, params):
        return self.combine

    # `MegaMoEGfx1250.forward`, in its order.

    def bits(self, combine_quant, combine_wire) -> int:
        """This step's combine payload width (`combine_wire` or `combine_quant`; neither:
        bf16), checked against what the pipeline built."""
        if combine_wire is not None:
            if combine_quant is not None:
                raise ValueError("pass combine_wire or combine_quant, not both")
            wires = _mega()._COMBINE_WIRE_QUANT
            if combine_wire not in wires:
                raise ValueError(
                    f"combine_wire must be one of {tuple(wires)}, got {combine_wire!r}"
                )
            combine_quant = wires[combine_wire]
        return self.dispatch.mega._resolve_combine_quant(combine_quant)

    def target(self, batch, bits: int, hook):
        """Boundary B: the `_ComputeTarget` the GEMM leaves its rows by; under S1F its
        scatter (and the dispatch context, the same object on the compact path) carries
        the stage-1 hook."""
        target = self.dispatch.mega._ep.prepare(batch, bits)
        if hook is not None and target.scatter is not None:
            hooked = dataclasses.replace(target.scatter, stage1_gemm1=hook)
            if target.dispatch_context is target.scatter:
                target.dispatch_context = hooked
            target.scatter = hooked
        return target

    def combine(
        self, routing, bits: int, expert_out, shared_add, post_norm, *, routed_scale=1.0
    ):
        """The combine (collective)."""
        return self.dispatch.mega._ep.combine(
            routing,
            bits,
            expert_out,
            shared_add=shared_add,
            post_norm=post_norm,
            routed_scale=routed_scale,
        )
