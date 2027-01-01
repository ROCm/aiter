# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Run a resolved plan on one call.

`prologue` is the validation and derived values of the legacy `_fused_moe_impl` up to
its dispatch. `run` walks the plan as legacy runs the rest of `_fused_moe_impl` and
`fused_moe_2stages`: the contiguous input, each segment's `check_call`, each segment's
`execute` in plan order, then the output contract.

NOTE: aiter.moev2 is under active development (MoE v2 migration, not graduated).
Please do not modify this code without coordinating with the moev2 owners (@qli88). See
aiter/moev2/README.md.
"""

from collections.abc import Callable
from dataclasses import dataclass, field, replace

import torch

from aiter import ActivationType, QuantType, dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.moe_common import GateMode
from aiter.ops.moe_limits import kernel_swiglu_limit
from aiter.presorted_moe import presorted_moe_ignored

from ..archs import GFX942, GFX950
from ..dispatch import call_cache
from ..dispatch.plan import MoePlan
from ..problem import CallFacts
from ..segments.flydsl import (
    _a16w4_flydsl_route,
    _a16w4_route_takes_bias,
    _a16w4_w1_layout_unsupported,
)
from ..segments.mxmoe import _is_mxfp4_inline_sort
from ..shapes import _is_row_major_2d, get_inter_dim
from .metadata import MOEMetadata
from .output import (
    _return_output,
    _validate_output_buffer_metadata,
    _validate_output_buffer_no_overlap,
)


@dataclass
class Call:
    """A `fused_moe_` call after the legacy prologue (enums decoded, shapes derived);
    `derived`: the part its `call_cache.signature` determines."""

    args: dict
    activation: ActivationType
    quant_type: QuantType
    gate_mode: GateMode
    block_size_M: int | None
    M: int
    topk: int
    E: int
    model_dim: int
    inter_dim: int
    isG1U1: bool
    global_E: int
    dtype: torch.dtype
    derived: "Derived | None" = None

    def __getitem__(self, name):
        return self.args[name]


@dataclass(frozen=True)
class Derived:
    """The part of `prologue` that reads only what `call_cache.signature` keys, so the
    calls of one signature share it. `swiglu_limit`: the limit the call runs with,
    `moe_limits.kernel_swiglu_limit` of the caller's (a Swiglu one of None or 0 is 7.0,
    a SiLU one of 0 or inf is None, any other activation's is None; a g1u0 call does
    not clamp)."""

    activation: ActivationType
    swiglu_limit: float | None
    quant_type: QuantType
    gate_mode: GateMode
    block_size_M: int | None
    topk: int
    E: int
    model_dim: int
    inter_dim: int
    isG1U1: bool
    dtype: torch.dtype


def derive(call, quant_remap) -> Derived:
    """The validation and derived values of `prologue` that read only keyed parts."""
    activation = ActivationType(call["activation"])
    quant_type = QuantType(call["quant_type"])
    gate_mode = GateMode(call["gate_mode"])
    block_size_M = call["block_size_M"]
    # 0 means unset too: some callers (`CommFusedMoeRuntime.run`) come here directly.
    if not block_size_M or block_size_M == -1:
        block_size_M = None
    w1, w2 = call["w1"], call["w2"]
    _, topk = call["topk_ids"].shape
    E, model_dim, inter_dim = get_inter_dim(w1.shape, w2.shape)
    assert w1.shape[1] in [
        inter_dim,
        inter_dim * 2,
    ], f"Invalid MoE weight: {w1.shape=} {w2.shape=}"
    isG1U1 = inter_dim != w1.shape[1]
    swiglu_limit = kernel_swiglu_limit(activation, call["swiglu_limit"], isG1U1)
    dtype = call["hidden_states"].dtype if call["dtype"] is None else call["dtype"]
    assert dtype in [
        dtypes.fp16,
        dtypes.bf16,
    ], f"Fused_moe unsupported out dtype: {dtype}"
    return Derived(
        activation,
        swiglu_limit,
        quant_remap.get(quant_type, quant_type),
        gate_mode,
        block_size_M,
        topk,
        E,
        model_dim,
        inter_dim,
        isG1U1,
        dtype,
    )


def prologue(call, quant_remap, *, prepare=True, derived=None) -> Call:
    """The validation and derived values of `_fused_moe_impl`, up to dispatch.

    ``prepare=False`` builds a side-effect-free dispatch preview. A path that accepts the
    preview calls the full prologue before execution; a declined call reaches legacy
    without materializing a strided activation or validating its output buffer twice.
    `derived`: the `derive` of a call with the same `call_cache.signature`, used in
    place of deriving it again.
    """
    if derived is None:
        derived = derive(call, quant_remap)
    call = {**call, "swiglu_limit": derived.swiglu_limit}
    hidden_states = call["hidden_states"]
    M = call["topk_ids"].shape[0]
    if (
        prepare
        and not hidden_states.is_contiguous()
        and not _is_row_major_2d(hidden_states)
    ):
        hidden_states = hidden_states.contiguous()
        call = {**call, "hidden_states": hidden_states}
    global_E = derived.E
    if call["expert_mask"] is not None:
        global_E = call["expert_mask"].numel()
    if prepare:
        output = call["output"]
        _validate_output_buffer_metadata(
            output, (M, derived.model_dim), derived.dtype, hidden_states.device
        )
        _validate_output_buffer_no_overlap(output, hidden_states)
    return Call(
        call,
        derived.activation,
        derived.quant_type,
        derived.gate_mode,
        derived.block_size_M,
        M,
        derived.topk,
        derived.E,
        derived.model_dim,
        derived.inter_dim,
        derived.isG1U1,
        global_E,
        derived.dtype,
        derived,
    )


@dataclass
class Run:
    """One call's walk through its plan: what the segments' `execute` read and write.

    `values`: the boundary values by `Buf` kind, each replaced by the segment that
    produces that kind, as its primary or a side output: "sorted"
    (`segments.sort.Sorted`), "tokens" and "inter" (the tensor and its scale, None
    unquantized), "out" (the result). `facts`: the
    `MoeProblem.call` the plan was made for. `after_sort`: what runs right after the
    sort (`LocalDispatch.relookup`), or None. `held`: launches kept until the run
    returns, so the buffers they bind live as long as in legacy, where they are locals
    of `fused_moe_2stages`: the allocator then places later buffers as legacy does.
    `block_size_M`: the caller's, else the plan's. `stage2_args`: what stage 1 took
    for stage 2 (`segments.stage`). `done`: set by a segment that has the answer early
    (a zero-token call, after the sort); the walk stops there. Before the first
    segment, `c` may be replaced (a contiguous input). `presorted`: the presort the
    call consumed (`register_presorted_moe`), which the segment that sorts a plan with
    an auxiliary sort matches (`segments.sort.presorted_routing`)."""

    c: Call
    metadata: MOEMetadata
    plan: MoePlan
    q_dtype_a: torch.dtype
    facts: CallFacts = field(default_factory=CallFacts)
    after_sort: Callable | None = None
    presorted: dict | None = None
    values: dict = field(default_factory=dict)
    held: list = field(default_factory=list)
    block_size_M: int | None = None
    stage2_args: dict = field(default_factory=dict)
    done: bool = False

    @property
    def token_num(self) -> int:
        return self.c["hidden_states"].shape[0]

    @property
    def dtype(self) -> torch.dtype:
        return self.c.dtype

    @property
    def device(self) -> torch.device:
        return self.c["hidden_states"].device

    @property
    def is_shuffled(self) -> bool:
        return getattr(self.c["w1"], "is_shuffled", False) or getattr(
            self.c["w2"], "is_shuffled", False
        )

    @property
    def stage1_func(self):
        return getattr(self.metadata.stage1, "func", self.metadata.stage1)

    @property
    def stage2_func(self):
        return getattr(self.metadata.stage2, "func", self.metadata.stage2)


def run(
    c: Call, metadata, plan, q_dtype_a, facts=None, after_sort=None, presorted=None
):
    """Run `plan` on `c`: the contiguous input, each segment's `check_call`, then each
    segment's `execute`, in plan order; returns the output. `presorted`: the presort
    the call consumed (`register_presorted_moe`): a pipeline with an auxiliary sort
    takes it in place of that sort where it matches (`Run.presorted`); one without
    ignores it with legacy's warning; a plan legacy returns before that warning
    (`Segment.skips_presort_warning`), without it."""
    facts = CallFacts() if facts is None else facts
    state = Run(c, metadata, plan, q_dtype_a, facts, after_sort, presorted)
    hidden_states = c["hidden_states"]
    if not hidden_states.is_contiguous() and not _is_mxfp4_inline_sort(metadata):
        state.c = replace(
            c, args={**c.args, "hidden_states": hidden_states.contiguous()}
        )
    # metadata.block_m from the CSV may be a float.
    block_size_M = metadata.block_m if c.block_size_M is None else c.block_size_M
    state.block_size_M = None if block_size_M is None else int(block_size_M)
    for choice in plan.segments:
        choice.segment.check_call(state)
    if (
        presorted
        and not metadata.output_aux
        and not any(choice.segment.skips_presort_warning for choice in plan.segments)
    ):
        presorted_moe_ignored("the selected MoE pipeline takes no BM=16 aux sort")
    check = call_cache.mode() == call_cache.CHECK
    for i, choice in enumerate(plan.segments):
        before = dict(state.values) if check else None
        choice.segment.execute(state, choice.params)
        if check:
            _check_written(plan, i, before, state.values, state.done)
        if state.done:
            break
    return _return_output(state.values["out"], state.c["output"])


def _check_written(plan, i, before, after, done=False):
    """Raise unless segment `i` of `plan` wrote exactly the `Buf` kinds the plan says
    it hands on (`MoePlan.handed_on`; the last segment, the output), or, where it
    ended the run (`done`), the output among them. Plans without boundaries, built by
    hand, are not checked."""
    if len(plan.boundaries) != len(plan.segments) - 1:
        return
    last = i == len(plan.segments) - 1
    declared = {"out"} if last else {b.kind for b in plan.handed_on(i)}
    written = {k for k, v in after.items() if k not in before or before[k] is not v}
    if done and "out" in written:
        return
    if written != declared:
        raise AssertionError(
            f"{plan.segments[i].segment.name} wrote {sorted(written)}; "
            f"its plan hands on {sorted(declared)}"
        )


def a16w4_unsupported(c: Call, q_dtype_a) -> str | None:
    """Why legacy `_fused_moe_impl` raises NotImplementedError for an a16w4 call (bf16
    activations into MXFP4 weights: a FlyDSL route of `_a16w4_flydsl_route`) before the
    dispatch, or None."""
    w1, w2 = c["w1"], c["w2"]
    route = _a16w4_flydsl_route(
        model_dim=c.model_dim,
        inter_dim=c.inter_dim,
        dtype=c.dtype,
        q_dtype_a=q_dtype_a,
        q_dtype_w=w1.dtype,
        q_type=c.quant_type,
        activation=c.activation,
        is_shuffled=getattr(w1, "is_shuffled", False)
        and getattr(w2, "is_shuffled", False),
        use_g1u1=c.isG1U1,
        doweight_stage1=c["doweight_stage1"],
        gate_mode=c.gate_mode,
        gate_up_interleave=getattr(w1, "gate_up_interleave", None),
        is_ep=c["expert_mask"] is not None,
    )
    if route is None:
        return None
    arch = get_gfx_runtime()
    is_shuffled = getattr(w1, "is_shuffled", False) or getattr(w2, "is_shuffled", False)
    layout_why = (
        _a16w4_w1_layout_unsupported(
            c.activation,
            c.gate_mode,
            getattr(w1, "gate_up_interleave", None),
            getattr(c["w1_scale"], "gate_up_interleave", None),
        )
        if route == "SiTUv2"
        else None
    )
    for bad, why in (
        (
            arch not in (GFX942, GFX950),
            f"requires the FlyDSL kernel on CDNA gfx942/gfx950 (gfx={arch!r})",
        ),
        (
            (c["bias1"] is not None or c["bias2"] is not None)
            and not _a16w4_route_takes_bias(route, arch, c.gate_mode),
            "per-expert bias",
        ),
        (c["expert_mask"] is not None, "expert-parallel masking"),
        (
            not (is_shuffled and c.isG1U1 and not c["doweight_stage1"]),
            "non-preshuffled / non-g1u1 weights or doweight_stage1=True",
        ),
        (layout_why is not None, layout_why),
    ):
        if bad:
            return why
    return None
