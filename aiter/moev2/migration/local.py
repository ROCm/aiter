# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Dispatch and execution shared by the local paths (one GPU, the `fused_moe_` entry;
FHMoE's `fhmoe_` adds its shared expert to the key with `fhmoe=True`).

A local path supplies its segments and `takes(problem)`, the problems it runs (its
segments may accept more: a CK segment serves several quant formats, each in its own
path). `LocalDispatch` resolves each legacy dispatch key once, as the cached legacy
`get_2stage_cfgs` does, and runs the plan with `executor.run`, with the lookup after
sorting in between, except for a 1-stage plan, which has no second lookup.

A local path module (`a8w4.py`, ...) defines `NAME`, `ARCHS`, `SEGMENTS`, `takes`,
`why_not` (this module's `why_not`, given what the path allows beyond the defaults:
`ACTIVATIONS`, `GATE_MODES`, ...) and `LOCAL` (its `LocalDispatch`), and registers
its `PATH`.

NOTE: aiter.moev2 is under active development (MoE v2 migration, not graduated).
Please do not modify this code without coordinating with the moev2 owners (@qli88). See
aiter/moev2/README.md.
"""

import functools
import os
from dataclasses import dataclass, field, replace

from aiter import ActivationType, QuantType, dtypes, logger, presorted_moe
from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime
from aiter.ops.flydsl.moe_common import GateMode
from aiter.ops.moe_limits import activation_clamp

from .. import api, paths
from ..dispatch import call_cache, overrides, resolver, tuned
from ..dispatch.ops import Op
from ..execute import executor
from ..policy import quant_remap, resolve_activation_dtype
from ..problem import CallFacts, FrozenMap
from ..segments.flydsl import _flydsl_stage2_fp8_enabled, _mxfp4_intermediate_enabled
from ..segments.flydsl_fhmoe import _validate_fhmoe_metadata_consistency
from ..segments.mxmoe import (
    _is_mxfp4_inline_sort,
    _is_mxmoe_opus_metadata,
    _mxfp4_a4w4_stage1_fw,
    _mxfp4_inline_sort_unsupported,
    _mxmoe_opus_call_unsupported,
)
from ..segments.opus import _opus_stage2_fp8_enabled
from ..segments.small_m import small_m_inputs
from ..segments.sort import (
    FUSED_DECODE_FP8_QUANT_TYPES,
    fused_decode_fp8_inputs,
    fused_decode_fp8_route,
    fused_decode_inputs,
    unsorted_routes_inputs,
)
from ..shapes import get_inter_dim, get_padded_M

# After sorting, fused_moe_2stages looks the key up again without these, on the
# hidden_states rows. _fused_moe_impl's _metadata_transform then replaces the result
# with the first lookup's, so the second lookup only logs, or raises.
_RELOOKUP_DROPS = frozenset({"act_scales", "num_local_tokens", "scatter"})
_RELOOKUP_DROPS_EXTRAS = frozenset({"disable_inline_sort", "exclude_mxmoe"})
# `LocalDispatch._dispatch` with `emit` False, for a key whose resolution raises.
_UNRESOLVED = object()
# The `call_cache.SIGNATURE` of a call `route_to_v2` did not key.
_UNCACHED = (call_cache.OFF, None, None)

# `fused_moe_` arguments no local path supports yet.
_UNSUPPORTED_ARGS = (
    "ep_source_token_map",
    "w1_global_scale",
    "w2_global_scale",
    "post_gemm2_rms_weight",
)
_BIAS_ARGS = ("bias1", "bias2")
_ACT_PARAM_ARGS = ("beta", "linear_beta")
# Of the activations the CK codegen maps (`ACT_OP_MAP`), all but Relu2.
CK_ACTIVATIONS = (
    ActivationType.Silu,
    ActivationType.Gelu,
    ActivationType.Swiglu,
    ActivationType.GeluTanh,
)
CK_ACTIVATION_KINDS = tuple(a.name.lower() for a in CK_ACTIVATIONS)
SEPARATED = (GateMode.SEPARATED,)


def activation_dtype(call):
    """`q_dtype_a` as `_fused_moe_impl` picks it for the call: `quant_dtype_a`, else the
    `policy.py` choice."""
    if call["quant_dtype_a"] is not None:
        return call["quant_dtype_a"]
    quant_type = QuantType(call["quant_type"])
    w1 = call["w1"]
    return resolve_activation_dtype(
        quant_remap.get(quant_type, quant_type),
        w1.dtype,
        activation=ActivationType(call["activation"]),
        gate_mode=GateMode(call["gate_mode"]),
        M=call["topk_ids"].shape[0],
        hidden_dtype=call["hidden_states"].dtype,
        has_a1_scale=call["a1_scale"] is not None,
        gfx=get_gfx_runtime(),
        gate_up_interleave=getattr(w1, "gate_up_interleave", None),
    )


_call_facts = functools.lru_cache(maxsize=None)(CallFacts)


def call_facts(call) -> CallFacts:
    """`MoeProblem.call` of a call (the `fused_moe_` arguments, or those of `fused_moe`
    or `fhmoe_`, which have the same names)."""
    hidden_states, topk_ids = call["hidden_states"], call["topk_ids"]
    _, model_dim, _ = get_inter_dim(call["w1"].shape, call["w2"].shape)
    expert_mask = call["expert_mask"]
    global_experts = call["w1"].shape[0] if expert_mask is None else expert_mask.numel()
    return _call_facts(
        # `requires_flydsl_stage2_reduce` for 2-byte values, which legacy imports with
        # FlyDSL only once a FlyDSL stage 2 runs.
        topk_ids.shape[0] * model_dim * 2 > 0xFFFFFFFF,
        *call_cache.environment().stage2,
        fused_decode_inputs(hidden_states, topk_ids, call["topk_weight"]),
        unsorted_routes_inputs(topk_ids, call["topk_weight"], global_experts),
        # read for the calls legacy runs as per_1x128 (the quant type it remaps them
        # to), on the kernel's route and arch only, before any tensor is read
        call["quant_type"] in FUSED_DECODE_FP8_QUANT_TYPES
        and fused_decode_fp8_route(
            global_experts,
            topk_ids.shape[1] if topk_ids.ndim == 2 else 0,
            model_dim,
            tokens=topk_ids.shape[0],
        )
        and fused_decode_fp8_inputs(
            hidden_states,
            topk_ids,
            call["topk_weight"],
            call["num_local_tokens"],
            call["moe_sorting_dispatch_policy"],
            expert_mask,
        ),
        small_m_inputs(call),
    )


def stage2_environment() -> tuple:
    """The `CallFacts` fields read from the environment, in order (read once, through
    `call_cache.environment()`)."""
    return (
        os.environ.get("AITER_FLYDSL_FORCE_REDUCE", "0") == "1",
        _flydsl_stage2_fp8_enabled(),
        _mxfp4_intermediate_enabled(),
        _opus_stage2_fp8_enabled(),
    )


def presort_registered() -> bool:
    """The legacy code consumes a registered presort on every call; the paths do not."""
    return getattr(presorted_moe._PRESORTED_MOE, "aux", None) is not None


def gfx942_a8w4_layout(call) -> bool:
    """`w1` or `w1_scale` is relaid for the gfx942 MXFP8 x MXFP4 kernels, the 1-stage
    ASM kernel and the `_g942` FlyDSL stage 1 (tagged `a8w4_gfx942_layout`). Legacy
    raises unless one of them runs; only path a8w4 runs them, on gfx942."""
    return any(
        getattr(call[name], "a8w4_gfx942_layout", False) for name in ("w1", "w1_scale")
    )


def why_not(
    call,
    quant_types,
    archs,
    weight_dtypes,
    *,
    act_dtypes=None,
    act_dtype_arg=False,
    activations=CK_ACTIVATIONS,
    gate_modes=SEPARATED,
    bias=False,
    act_params=False,
    pads=False,
    g1u0=False,
    gfx942_relaid=False,
):
    """Why a local path does not claim the `fused_moe_` call, or None if it does.

    Cheap checks on the arguments; `run` may still decline a claimed call. Claimed: a
    quant type in `quant_types` (and the same `quant_type_a`, if given), an activation
    in `activations` and a gate mode in `gate_modes`, no global scales, scatter, HERD
    routing, deterministic mode or registered presort, on
    `archs`, with 3D `w1`/`w2` of one of `weight_dtypes`, not relaid for the gfx942
    a8w4 kernels (unless `gfx942_relaid`, on gfx942), and, unless `g1u0`, `w1`
    holding gate and up (g1u1); int8 weights only without doweight_stage1; per_1x32
    activation scales only where a kernel reads them (`per_1x32_scale_ignored`). A
    caller-chosen `quant_dtype_a`, bias tensors,
    `beta`/`linear_beta` and padding only where allowed; any valid `swiglu_limit`
    (`moe_limits.activation_clamp`; the segments decline a clamp they do not apply),
    not a negative or NaN one. With `act_dtypes`, the
    activation format of the call (`activation_dtype`) must be one of them (paths that
    share a weight format split it by activation format). A `quant_dtype_a2` is taken
    everywhere and, as in legacy, read only by the segments that honor it.
    """
    if call["herd_topk"]:
        return "HERD routing (herd_topk)"
    if call["deterministic"]:
        return "deterministic=True"
    if presort_registered():
        return "a registered presort"
    quant_type = QuantType(call["quant_type"])
    if quant_type not in quant_types:
        return f"quant_type {quant_type}"
    quant_type_a = call["quant_type_a"]
    if quant_type_a is not None and QuantType(quant_type_a) != quant_type:
        return f"quant_type_a {QuantType(quant_type_a)}"
    unsupported = _UNSUPPORTED_ARGS
    if not act_dtype_arg:
        unsupported += ("quant_dtype_a",)
    if not bias:
        unsupported += _BIAS_ARGS
    if not act_params:
        unsupported += _ACT_PARAM_ARGS
    for name in unsupported:
        if call[name] is not None:
            return f"{name} is set"
    limit, activation = call["swiglu_limit"], ActivationType(call["activation"])
    try:
        activation_clamp(activation, limit)
    except (TypeError, ValueError):
        return f"swiglu_limit={limit!r}"
    if not pads and (call["hidden_pad"] or call["intermediate_pad"]):
        return "hidden_pad / intermediate_pad"
    gate_mode = GateMode(call["gate_mode"])
    if gate_mode not in gate_modes:
        return f"gate_mode {gate_mode.value}"
    activation = ActivationType(call["activation"])
    if activation not in activations:
        return f"activation {activation}"
    arch = get_gfx_runtime()
    if arch not in archs:
        return f"arch {arch}"
    w1, w2 = call["w1"], call["w2"]
    if w1.dtype not in weight_dtypes:
        expected = " or ".join(map(str, weight_dtypes))
        return f"weights {w1.dtype} / {w2.dtype}, not {expected}"
    if w2.dtype != w1.dtype:
        return f"w2 dtype {w2.dtype} differs from w1 dtype {w1.dtype}"
    if w1.dim() != 3 or w2.dim() != 3:
        return f"weights of {w1.dim()} / {w2.dim()} dimensions"
    if gfx942_a8w4_layout(call) and not (gfx942_relaid and arch == "gfx942"):
        return "w1 / w1_scale relaid for the gfx942 a8w4 1-stage ASM kernel"
    # No ASM int8 stage 1 applies the routing weights; legacy raises in its kernel lookup.
    if w1.dtype == dtypes.i8 and call["doweight_stage1"]:
        return "int8 weights with doweight_stage1"
    if quant_type == QuantType.per_1x32:
        ignored = per_1x32_scale_ignored(
            call["a1_scale"] is not None,
            call["a2_scale"] is not None,
            call["hidden_states"].dtype,
            activation_dtype(call),
        )
        if ignored is not None:
            return f"{ignored}, which no per_1x32 kernel reads"
    _, _, inter_dim = get_inter_dim(w1.shape, w2.shape)
    if w1.shape[1] not in (inter_dim, 2 * inter_dim):
        return f"w1 {tuple(w1.shape)} does not match w2 {tuple(w2.shape)}"
    # g1u0 stays on legacy unless the path runs it: CK and ASM stage 1 always read w1
    # as gate and up, so only the 1-stage ASM `fmoe` keys have a plan.
    if not g1u0 and w1.shape[1] == inter_dim:
        return f"w1 {tuple(w1.shape)} is g1u0 (no separate up projection)"
    hidden_states = call["hidden_states"]
    dtype = hidden_states.dtype if call["dtype"] is None else call["dtype"]
    if dtype not in (dtypes.bf16, dtypes.fp16):
        return f"dtype {dtype}"
    if call["topk_ids"].dim() != 2:
        return f"topk_ids of {call['topk_ids'].dim()} dimensions"
    if act_dtypes is not None:
        q_dtype_a = activation_dtype(call)
        if q_dtype_a not in act_dtypes:
            expected = " or ".join(map(str, act_dtypes))
            return f"activations {q_dtype_a}, not {expected}"
    return None


def legacy_grouped_gfx1250(call) -> bool:
    """`grouped_gemm_gfx1250_a8w4` runs the call instead of returning None (its checks
    before the launch, for a per_1x32 g1u1 call of fp8 activations into MXFP4 weights
    with Silu, Swiglu or SiTUv2, or a call legacy rejects before that branch)."""
    if GateMode(call["gate_mode"]) != GateMode.INTERLEAVE:
        return False
    enabled, arch_named = call_cache.grouped_gfx1250()
    return (
        enabled
        and call["w1_scale"] is not None
        and call["w2_scale"] is not None
        and not (
            call["expert_mask"] is not None
            and call["doweight_stage1"]
            and call["topk_ids"].shape[0]
        )
        and arch_named
    )


def per_1x32_scale_ignored(has_a1_scale, has_a2_scale, hidden_dtype, q_dtype_a):
    """The caller activation scale a per_1x32 call passes that no kernel reads, or None:
    an `a2_scale` (the intermediate is quantized dynamically or stays bf16), or an
    `a1_scale` with activations not already fp8 or fp4 in the GEMM1 format (they are
    quantized dynamically or cast to bf16). Legacy runs such calls ignoring the scale
    (todo 5.103): harmless for an `a2_scale` and for bf16/fp16 activations, a legacy bug
    for fp8 ones, which it casts to bf16 or MX-quantizes without their scale."""
    if has_a2_scale:
        return "a2_scale"
    if has_a1_scale and not (
        q_dtype_a in (dtypes.fp8, dtypes.fp4x2) and hidden_dtype == q_dtype_a
    ):
        return f"a1_scale with {hidden_dtype} activations into {q_dtype_a}"
    return None


def per_1x32_scales_ignored(problem) -> bool:
    """`per_1x32_scale_ignored` for a key, which tells an `a2_scale` only alone (the
    feature `act_scales` without `a1_scale`): with an `a1_scale`, `why_not` checks it.
    """
    if problem.quant_type != QuantType.per_1x32:
        return False
    has_a1_scale = "a1_scale" in problem.features
    ignored = per_1x32_scale_ignored(
        has_a1_scale,
        "act_scales" in problem.features and not has_a1_scale,
        problem.in_dtype,
        problem.act_in.dtype,
    )
    return ignored is not None


def key_args_supported(
    problem,
    archs,
    *,
    activations=CK_ACTIVATION_KINDS,
    gate_modes=SEPARATED,
    act_params=False,
    bias=False,
    pads=False,
    g1u0=False,
    shared=None,
    tuned_table=False,
) -> bool:
    """False for keys with arguments or a layout the path does not support (see
    `why_not`, whose `archs`, `bias`, `pads` and scatter rules it checks too; which
    bias, padding and activation clamp run is left to the segments' `Cap`s). `shared`:
    the placement of the shared expert the path runs (None: no shared expert).
    `tuned_table`: it also runs keys with a dedicated tuned table without the shared
    expert (`get_2stage_cfgs(config_file=...)`, whose rows it has segments for)."""
    activation = problem.activation
    placement = None if problem.shared is None else problem.shared.placement
    return (
        problem.arch in archs
        and placement == shared
        and (
            shared is not None
            or tuned_table
            or problem.extras.get("tuned_table") is None
        )
        and "scatter" not in problem.features
        and (bias or not problem.features & {"bias1", "bias2"})
        and (pads or not (problem.layout.hidden_pad or problem.layout.intermediate_pad))
        and (g1u0 or problem.layout.g1u1)
        and activation.kind in activations
        and problem.gate_mode in gate_modes
        and (
            act_params
            or (activation.situ_beta, activation.situ_linear_beta) == (1.0, 1.0)
        )
        and not (
            problem.w1.dtype == dtypes.i8 and "doweight_stage1" in problem.features
        )
        and not per_1x32_scales_ignored(problem)
    )


@dataclass(frozen=True)
class _Decision:
    """`where`: the `dispatch` key; `dispatched`: its result; `fallbacks`: the
    `mxfp4_fallbacks`; `facts`: the call's `MoeProblem.call`; `derived`: its
    `executor.derive`; `cells`: the items of a legacy comm_fused row's cells, which
    resolve in place of the key's tuned row; `ahead`: the call runs a plan legacy
    runs before its dispatch, resolved without the key's lookup (`_ahead_dispatch`);
    `plan`: what the call runs where it takes no fallback, the plan and its metadata
    (`call_plan`), set at the first run."""

    where: tuple
    q_dtype_a: object
    dispatched: tuple
    fallbacks: tuple
    facts: CallFacts
    derived: object = None
    cells: tuple = None
    ahead: bool = False
    plan: object = field(default=None, compare=False)


def _relookup_problem(problem, token, block_m):
    """`block_m`: the first lookup's block size, which fused_moe_2stages passes as the
    block size unless the caller pinned one."""
    shape = replace(problem.shape, m=token)
    problem = problem.with_features(remove=_RELOOKUP_DROPS)
    extras = {
        k: v for k, v in problem.extras.items() if k not in _RELOOKUP_DROPS_EXTRAS
    }
    if "block_size_M" not in extras and block_m is not None:
        extras["block_size_M"] = int(block_m)
    return replace(problem, inter=None, shape=shape, extras=FrozenMap(extras))


def with_stage2(plan, choice):
    """`plan` with `choice` (a `SegmentChoice` covering GEMM2..REDUCE) as its stage 2,
    the plan's own stage 2 as its parameter `wraps`. Not checked with `plan_mismatch`:
    the comm-fused stage 2 declares no `reads`."""
    if choice.segment.covers != (Op.GEMM2, Op.REDUCE):
        raise ValueError(f"{choice.segment!r} does not cover GEMM2..REDUCE")
    stage2 = next((s for s in plan.segments if s.segment.covers[0] == Op.GEMM2), None)
    if stage2 is None:
        raise ValueError(f"plan has no stage 2: {plan.describe()}")
    choice = replace(choice, params=choice.params.replace(wraps=stage2))
    return replace(
        plan,
        segments=tuple(choice if s is stage2 else s for s in plan.segments),
    )


def _items(cells):
    return None if cells is None else tuple(sorted(cells.items()))


def _mxmoe_block_overridden(metadata, block_size_M):
    """Why the caller's `block_size_M` discards an MXMOE row of `metadata` (legacy's
    first MXFP4 fallback), or None."""
    if (
        getattr(metadata.stage1, "func", metadata.stage1) is _mxfp4_a4w4_stage1_fw
        and not _is_mxfp4_inline_sort(metadata)
        and block_size_M is not None
        and int(block_size_M) != int(metadata.block_m)
    ):
        return (
            f"block_size_M={block_size_M} differs from configured BM={metadata.block_m}"
        )
    return None


def _mxmoe_opus_unsupported(metadata, c, block_size_M) -> str:
    """Why the MXMOE stage 1 with an Opus stage 2 of `metadata` cannot run the
    prepared call `c` (legacy's first MXFP4 fallback for these rows), or ""; raises
    where legacy does."""
    return _mxmoe_opus_call_unsupported(
        metadata,
        c["hidden_states"],
        c["w1"],
        c["w2"],
        c["w1_scale"],
        c["w2_scale"],
        c["a1_scale"],
        c["topk_ids"],
        block_size_M=block_size_M,
    )


def _inline_sort_unsupported(metadata, c, block_size_M) -> str:
    """Why the inline-sort row of `metadata` cannot run the prepared call `c`
    (legacy's second MXFP4 fallback), or ""."""
    return _mxfp4_inline_sort_unsupported(
        metadata,
        c["hidden_states"],
        c["w1"],
        c["w2"],
        c["w1_scale"],
        c["w2_scale"],
        c["topk_ids"],
        gate_mode=c.gate_mode,
        expert_mask=c["expert_mask"],
        bias1=c["bias1"],
        bias2=c["bias2"],
        a1_scale=c["a1_scale"],
        a2_scale=c["a2_scale"],
        stage2_scatter=None,
        block_size_M=block_size_M,
        hidden_pad=c["hidden_pad"],
        intermediate_pad=c["intermediate_pad"],
    )


def _cells(items):
    return None if items is None else dict(items)


class LocalDispatch:
    """`fhmoe`: the calls come from `fhmoe_` (the shared expert in the problem, the
    selected block size enforced)."""

    def __init__(self, segments, takes, fhmoe=False):
        self.segments = tuple(segments)
        self.takes = takes
        self.fhmoe = fhmoe
        # The call facts some segment's capabilities name: the only ones a call's plan
        # is resolved with, so calls that differ in no other share a resolution.
        self.fact_fields = frozenset(
            fact for s in self.segments for cap in s.capabilities for fact in cap.facts
        )
        self.ahead = any(s.ahead_of_dispatch for s in self.segments)
        self.peek = tuned.cached(maxsize=2048)(self._peek)
        self.resolve = tuned.cached(maxsize=2048)(self._resolve)
        self.relookup = tuned.cached(maxsize=2048)(self._relookup)
        self.dispatch = tuned.cached(maxsize=2048)(self._dispatch)
        self.mxfp4_fallbacks = tuned.cached(maxsize=2048)(self._mxfp4_fallbacks)
        self.call_plan = tuned.cached(maxsize=2048)(self._call_plan)

    def _peek(self, problem, cells):
        """The resolution, with nothing emitted; None where resolving raises. `cells`
        (items, or None): resolved in place of the key's tuned row. Required here and in
        the other cached methods, so that every caller keys their caches alike."""
        try:
            return resolver.resolve(
                problem, self.segments, emit_on_raise=False, cells=_cells(cells)
            )
        except Exception:  # noqa: BLE001 - callers decline, or resolve again to raise
            return None

    def _resolve(self, problem, relookup, cells):
        resolution = self.peek(problem, cells)
        if resolution is None:
            # Raises, after emitting the lines legacy logs before raising.
            resolution = resolver.resolve(problem, self.segments, cells=_cells(cells))
        resolution.emit()
        return resolution

    def _call_plan(self, problem, cells):
        """`(plan, metadata)` a call of `problem` runs: the resolution of `problem` with
        the call facts `fact_fields` names, as `resolver.for_call` makes it for the
        call. Legacy's lines come from the resolution without facts (`resolve`), which
        names the same tuned row."""
        facts = CallFacts(**{f: getattr(problem.call, f) for f in self.fact_fields})
        with_facts = replace(problem, call=facts)
        resolution = self.peek(with_facts, cells)
        if resolution is None:
            # Raises.
            resolver.resolve(
                with_facts, self.segments, emit_on_raise=False, cells=_cells(cells)
            )
        if resolution.plan is None:
            raise RuntimeError(
                f"the call facts {facts} leave no plan: {resolution.declined}"
            )
        return resolver.for_call(problem, resolution), resolution.metadata

    def _relookup(self, problem, token, cells):
        """The second lookup, keyed on the `hidden_states` rows rather than `topk_ids`;
        `cells`: the first lookup's (the second reads the tuned table)."""
        metadata = getattr(self.peek(problem, cells), "metadata", None)
        block_m = None if metadata is None else metadata.block_m
        return self.resolve(_relookup_problem(problem, token, block_m), True, None)

    def relookup_decline(self, problem, token, cells=None):
        """Why the second lookup sends the call back to legacy, or None.

        Legacy raises there after the sort; v2 cannot emit the lines of a lookup it
        declines.
        """
        first = self.peek(problem, cells)
        if (
            first is None
            or first.plan is None
            or first.metadata.full_impl is not None
            or first.metadata.run_1stage
        ):
            return None
        second = self.peek(
            _relookup_problem(problem, token, first.metadata.block_m), None
        )
        if second is None:
            return "the lookup after the sort raises"
        if second.plan is None:
            return f"the lookup after the sort declines ({second.declined})"
        return None

    def _dispatch(
        self, args, kwargs_items, arch, cu_num, token=None, emit=True, cells=None
    ):
        """`(resolution, problem)` for a key, or None when not taken or declined.

        `token` is the bucketed `hidden_states` row count; None for a lookup that no
        call follows (the FHMoE capability checks). `problem` is None for whole-graph
        plans, which no second lookup follows (1-stage plans return it unused). With `emit` False nothing is logged, and a
        key whose resolution raises gives `_UNRESOLVED`. `cells` (items): a legacy
        comm_fused row's, resolved in place of the key's tuned row.
        """
        problem = api.problem_from_key(
            args, dict(kwargs_items), arch, cu_num, self.fhmoe
        )
        if not self.takes(problem):
            return None
        reason = None if token is None else self.relookup_decline(problem, token, cells)
        if reason is not None:
            if emit and overrides.explain():
                line = f"declined: {reason}; the legacy code runs this call"
                resolver.Resolution(None, declined=reason, explain=(line,)).emit()
            return None
        if emit:
            primary = self.resolve(problem, False, cells)
        else:
            primary = self.peek(problem, cells)
        if primary is None:
            return _UNRESOLVED
        if primary.plan is None:
            return None
        if primary.metadata.full_impl is not None:
            return primary, None
        return primary, problem

    def run(self, call, q_dtype_a=None, config_file=None, stage2=None, cells=None):
        """`q_dtype_a`, `config_file`: as `api.dispatch_key` takes them. `stage2`: a
        `SegmentChoice` that replaces the plan's stage 2 (`comm_fused.stage2_rs`).
        `cells`: a legacy comm_fused row's, run in place of the key's tuned row.

        `_decide` is cached per call signature (`call_cache`, left in `call` by
        `route_to_v2`); `_execute` runs on every call."""
        forced = (q_dtype_a, config_file)
        cells = _items(cells)
        mode, key, cached = call.get(call_cache.SIGNATURE, _UNCACHED)
        decisions = {} if cached is None else cached.decisions
        slot = (self, forced, cells)
        decision = decisions.get(slot, call_cache.MISS)
        first = decision is call_cache.MISS
        if first:
            decision = self._decide(call, forced, cells)
        elif mode == call_cache.CHECK:
            fresh = self._decide(call, forced, cells)
            call_cache.check((key, forced), "dispatch", decision, fresh)
        if decision is not paths.DECLINED:
            return self._execute(call, decision, decisions, slot, first, stage2)
        if first:
            decisions[slot] = decision
        return paths.DECLINED

    def _decide(self, call, forced, cells=None):
        """DECLINED, or the `_Decision` for the call; nothing is logged but a decline's
        lines. Reads only what `call_cache.signature` keys."""
        # A declined call goes back to legacy before the prologue copies anything.
        preview = executor.prologue(call, quant_remap, prepare=False)
        args, kwargs, q_dtype_a = api.dispatch_key(preview, *forced)
        if executor.a16w4_unsupported(preview, q_dtype_a) is not None:
            # Legacy raises NotImplementedError before its dispatch.
            return paths.DECLINED
        token = get_padded_M(preview["hidden_states"].shape[0])
        where = (args, tuple(kwargs.items()), get_gfx_runtime(), get_cu_num(), token)
        ahead = self._ahead_dispatch(preview, where, cells)
        if ahead is not None:
            dispatched, facts = ahead
            return _Decision(
                where, q_dtype_a, dispatched, (), facts, preview.derived, cells, True
            )
        dispatched = self.dispatch(*where, emit=False, cells=cells)
        if dispatched is None:
            self.dispatch(*where, emit=True, cells=cells)
            return paths.DECLINED
        fallbacks = ()
        if preview.quant_type == QuantType.per_1x32:
            fallbacks = self.mxfp4_fallbacks(*where, preview.block_size_M, cells)
            if fallbacks is None:
                return paths.DECLINED
        facts = call_facts(preview)
        return _Decision(
            where, q_dtype_a, dispatched, fallbacks, facts, preview.derived, cells
        )

    def _execute(self, call, decision, decisions, slot, first, stage2=None):
        """The per-call steps of `run`. `first`: the decision is new, so the first
        lookup logs now, as legacy's does on the call that resolves the key; it goes
        into `decisions[slot]` once its checks pass."""
        c = executor.prologue(call, quant_remap, derived=decision.derived)
        token = decision.where[-1]
        q_dtype_a = decision.q_dtype_a
        dispatched = decision.dispatched
        if first and not decision.ahead:
            dispatched = self.dispatch(*decision.where, emit=True, cells=decision.cells)
            if dispatched is None:
                return paths.DECLINED
        self._check_fhmoe(dispatched[0])
        if first:
            decision = replace(decision, dispatched=dispatched)
            decisions[slot] = decision
        primary = dispatched
        dispatched = self._apply_fallbacks(c, decision, dispatched, warn=True)
        resolution, problem = dispatched
        if (
            self.fhmoe
            and c.block_size_M is not None
            and int(c.block_size_M) != int(resolution.metadata.block_m)
        ):
            raise ValueError(
                f"FHMoE block_size_M={c.block_size_M} does not match the selected "
                f"kernel block size {resolution.metadata.block_m}"
            )
        stage1 = getattr(resolution.metadata.stage1, "keywords", {}).get("kernelName")
        if (
            str(stage1 or "").startswith("flydsl_moe1_abf16_wbf16_")
            and c.block_size_M is not None
            and int(c.block_size_M) != int(resolution.metadata.block_m)
        ):
            # Its tile sizes the sort and both GEMMs; the name has no sort block.
            raise ValueError(
                f"a16w16 block_size_M={c.block_size_M} does not match kernel tile "
                f"{resolution.metadata.block_m}; moe_sorting and both gemm tiles "
                "share this size"
            )
        if (
            str(stage1 or "").startswith("flydsl_moe1_afp8_wfp4_")
            and c.block_size_M is not None
            and c["hidden_states"].shape[0] > 0
            and int(c.block_size_M) != int(resolution.metadata.block_m)
        ):
            # The a8w4 FlyDSL stage 1 reads the sort in blocks of its tile, block_m;
            # a call without tokens runs no stage 1.
            raise ValueError(
                f"a8w4 block_size_M={c.block_size_M} does not match the stage-1 kernel "
                f"tile {resolution.metadata.block_m}; the FlyDSL stage 1 reads the sort "
                "in blocks of its tile"
            )
        plan, metadata = resolution.plan, resolution.metadata
        if problem is not None:
            if dispatched is primary and decision.plan is not None:
                plan, metadata = decision.plan
            else:
                plan, metadata = self.call_plan(
                    replace(problem, call=decision.facts), decision.cells
                )
                if dispatched is primary:
                    decisions[slot] = replace(decision, plan=(plan, metadata))
        if stage2 is not None:
            if resolution.metadata.run_1stage:
                raise RuntimeError("_stage2_override requires a two-stage MoE config")
            if c.quant_type != QuantType.per_1x32:
                raise NotImplementedError("a replaced stage 2 needs per_1x32")
            plan = with_stage2(plan, stage2)
        after_sort = None
        # A 1-stage plan has no second lookup.
        if problem is not None and not resolution.metadata.run_1stage:
            after_sort = functools.partial(
                self.relookup, problem, token, decision.cells
            )
        return executor.run(
            c,
            metadata,
            plan,
            q_dtype_a,
            facts=decision.facts,
            after_sort=after_sort,
        )

    def _ahead_dispatch(self, preview, where, cells):
        """`((resolution, problem), facts)` for a call that runs a plan legacy runs
        before its dispatch (`Segment.ahead_of_dispatch`): resolved with its call facts
        `facts`, before and without its key's lookup, which legacy does not reach, so
        that it neither tunes nor logs nor declines; None for the other calls."""
        if not self.ahead:
            return None
        args, kwargs_items, arch, cu_num, _ = where
        problem = api.problem_from_key(
            args, dict(kwargs_items), arch, cu_num, self.fhmoe
        )
        facts = call_facts(preview)
        fields = {f: getattr(facts, f) for f in self.fact_fields}
        with_facts = replace(problem, call=CallFacts(**fields))
        if not self.takes(with_facts):
            return None
        plans, _ = resolver.feasible_plans(with_facts, self.segments)
        if not any(len(s) == 1 and s[0].ahead_of_dispatch for s in plans):
            return None
        resolution = self.peek(with_facts, cells)
        if resolution is None or resolution.plan is None:
            return None
        if not any(c.segment.ahead_of_dispatch for c in resolution.plan.segments):
            return None
        return (resolution, problem), facts

    def resolve_call(self, call, q_dtype_a=None, config_file=None, cells=None):
        """The resolution `run(call)` runs, MXFP4 fallbacks included, without running
        it, or None where `run` declines; raises where `run` raises before running.
        The lookups log here or at the first `run` of the key, whichever comes first;
        a fallback's warning only at `run`. The lookup after sorting, which only
        checks, is left to `run`. `cells`: as `run` takes them."""
        decision = self._decide(call, (q_dtype_a, config_file), _items(cells))
        if decision is paths.DECLINED:
            return None
        dispatched = decision.dispatched
        if not decision.ahead:
            dispatched = self.dispatch(*decision.where, emit=True, cells=decision.cells)
            if dispatched is None:
                return None
        self._check_fhmoe(dispatched[0])
        c = executor.prologue(call, quant_remap, derived=decision.derived)
        return self._apply_fallbacks(c, decision, dispatched, warn=False)[0]

    def call_declines(self, call, resolution):
        """Why `call` cannot run `resolution`, a plan of its key built elsewhere (a
        comm_fused tuner row's), or None; nothing is logged. As `run`, it declines a
        call legacy refuses or a key this path does not take; where `run` would discard
        the key's row for another (the MXFP4 fallbacks), a built plan has no other row,
        so it declines too. The checks read the call prepared, as `run` reads it."""
        c = executor.prologue(call, quant_remap)
        args, kwargs, q_dtype_a = api.dispatch_key(c, None, None)
        reason = executor.a16w4_unsupported(c, q_dtype_a)
        if reason is not None:
            return reason
        problem = api.problem_from_key(
            args, kwargs, get_gfx_runtime(), get_cu_num(), self.fhmoe
        )
        if not self.takes(problem):
            return "the path does not take the call's key"
        if resolution.plan is None:
            return f"the plan does not build ({resolution.declined})"
        self._check_fhmoe(resolution)
        if c.quant_type != QuantType.per_1x32:
            return None
        metadata, block_size_M = resolution.metadata, c.block_size_M
        if _is_mxmoe_opus_metadata(metadata):
            reason = _mxmoe_opus_unsupported(metadata, c, block_size_M) or None
        else:
            reason = _mxmoe_block_overridden(metadata, block_size_M)
        if reason is None and _is_mxfp4_inline_sort(metadata):
            reason = _inline_sort_unsupported(metadata, c, block_size_M) or None
        return reason

    def _apply_fallbacks(self, c, decision, dispatched, warn):
        """`dispatched` after the `decision.fallbacks` the prepared call `c` takes;
        `warn`: log their warnings."""
        args, _, arch, cu_num, token = decision.where
        for fallback_kwargs, warning in decision.fallbacks:
            message = warning(c)
            if not message:
                continue
            if warn:
                logger.warning(message)
            dispatched = self.dispatch(
                args,
                tuple(fallback_kwargs.items()),
                arch,
                cu_num,
                token,
                cells=decision.cells,
            )
            self._check_fhmoe(dispatched[0])
            if not fallback_kwargs["_exclude_mxmoe"]:
                continue
            block_m = dispatched[0].metadata.block_m
            if c.block_size_M is not None and int(block_m) != int(c.block_size_M):
                raise NotImplementedError(
                    f"No fallback backend supports block_size_M={c.block_size_M}; "
                    f"resolved backend requires block_m={block_m}"
                )
        return dispatched

    def _check_fhmoe(self, resolution):
        """`_use_fhmoe_wrappers`, which legacy applies to each `_resolve_metadata`
        lookup (the first and the MXFP4 fallbacks; it discards the lookup after the sort
        unchecked): the stage 1 `tile_m` and stage 2 sorting block equal `block_m`, else
        NotImplementedError."""
        if self.fhmoe and resolution.plan is not None:
            _validate_fhmoe_metadata_consistency(resolution.metadata)

    def _mxfp4_fallbacks(
        self, args, kwargs_items, arch, cu_num, token, block_size_M, cells=None
    ):
        """`_fused_moe_impl`'s second resolutions, in its order, as `(kwargs, warning)`
        pairs: an MXMOE row with an Opus stage 2 this call cannot run, or else one
        whose block size the caller (`block_size_M`) overrides, then a tuned
        inline-sort row this call cannot run, are discarded and the key resolved again.
        `warning(c)` gives the line to log for the prepared call, or ""
        where the row runs after all; `run` calls it after the first lookup has logged,
        as legacy checks then.

        None where v2 declines a key resolved again; decided before anything is logged.
        `run` reads it through the `mxfp4_fallbacks` cache, so it must depend on its
        arguments alone.
        """
        kwargs = dict(kwargs_items)
        fallbacks = []
        first = self._peek_key(args, kwargs, arch, cu_num, token, cells)
        if first is None or first is paths.DECLINED:
            return ()
        metadata = first.metadata
        if _is_mxmoe_opus_metadata(metadata):
            fallback_kwargs = {**kwargs, "_exclude_mxmoe": True}
            if (
                self._peek_key(args, fallback_kwargs, arch, cu_num, token, cells)
                is paths.DECLINED
            ):
                return None

            def mxmoe_opus_warning(c):
                reason = _mxmoe_opus_unsupported(metadata, c, block_size_M)
                if not reason:
                    return ""
                return (
                    f"[fused_moe] MXMOE pair is unsupported ({reason}); "
                    "using default heuristics"
                )

            # The fallback cannot be an inline-sort row: those are MXMOE rows too.
            return ((fallback_kwargs, mxmoe_opus_warning),)
        reason = _mxmoe_block_overridden(metadata, block_size_M)
        if reason is not None:
            fallback_kwargs = {**kwargs, "_exclude_mxmoe": True}
            first = self._peek_key(args, fallback_kwargs, arch, cu_num, token, cells)
            if first is paths.DECLINED:
                return None
            message = (
                f"[fused_moe] MXMOE pair is unsupported ({reason}); "
                "using default heuristics"
            )
            fallbacks.append((fallback_kwargs, lambda c: message))
            # `run` raises where resolving raises or the block size still differs.
            if first is None or int(block_size_M) != int(first.metadata.block_m):
                return tuple(fallbacks)
            metadata = first.metadata
        if not _is_mxfp4_inline_sort(metadata):
            return tuple(fallbacks)
        fallback_kwargs = {**kwargs, "_disable_inline_sort": True}
        # Declined even if the row could run: the check probes a JIT module, which
        # legacy loads only after the first lookup has logged.
        if (
            self._peek_key(args, fallback_kwargs, arch, cu_num, token, cells)
            is paths.DECLINED
        ):
            return None

        def inline_sort_warning(c):
            reason = _inline_sort_unsupported(metadata, c, block_size_M)
            if not reason:
                return ""
            return (
                f"[fused_moe] inline-sort config is unsupported ({reason}); "
                "using default heuristics"
            )

        fallbacks.append((fallback_kwargs, inline_sort_warning))
        return tuple(fallbacks)

    def _peek_key(self, args, kwargs, arch, cu_num, token, cells=None):
        """A key's first resolution, with nothing emitted: DECLINED where `dispatch`
        declines the key, None where it raises."""
        problem = api.problem_from_key(args, kwargs, arch, cu_num, self.fhmoe)
        if not self.takes(problem) or self.relookup_decline(problem, token, cells):
            return paths.DECLINED
        first = self.peek(problem, cells)
        if first is not None and first.plan is None:
            return paths.DECLINED
        return first

    def dispatch_record(self, args, kwargs):
        """The v2 `MOEMetadata` for a legacy key (logs emitted), or None if not taken.

        Declines a key whose second lookup after the sort would raise or be declined,
        as `run` does.
        """
        problem = api.problem_from_key(args, kwargs, fhmoe=self.fhmoe)
        if not self.takes(problem):
            return None
        if self.relookup_decline(problem, problem.shape.m) is not None:
            return None
        resolution = resolver.resolve(problem, self.segments)
        resolution.emit()
        return None if resolution.plan is None else resolution.metadata
