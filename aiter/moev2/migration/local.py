# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Dispatch and execution shared by the local paths (one GPU, the `fused_moe_` entry;
FHMoE's `fhmoe_` adds its shared expert to the key with `fhmoe=True`).

A local path supplies its segments and `takes(problem)`, the problems it runs (its
segments may accept more: a CK segment serves several quant formats, each in its own
path). `LocalDispatch` resolves each legacy dispatch key once, as the cached legacy
`get_2stage_cfgs` does, and runs the plan with `executor.run_two_stage` (`run_mxfp4` for
`per_1x32`, `run_one_stage` for a 1-stage plan, which has no second lookup).

NOTE: aiter.moev2 is under active development (MoE v2 migration, not graduated).
Please do not modify this code without coordinating with the moev2 owners (@qli88). See
aiter/moev2/README.md.
"""

import functools
import math
from dataclasses import dataclass, replace

from aiter import ActivationType, QuantType, dtypes, logger, presorted_moe
from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime
from aiter.ops.flydsl.moe_common import GateMode
from aiter.ops.moe_limits import normalize_swiglu_limit

from .. import api, paths
from ..dispatch import call_cache, overrides, resolver, tuned
from ..dispatch.ops import Op
from ..execute import executor
from ..policy import quant_remap, resolve_activation_dtype
from ..problem import FrozenMap
from ..segments import gluon_small_m, grouped_gfx1250
from ..segments.flydsl_fhmoe import _validate_fhmoe_metadata_consistency
from ..segments.mxmoe import (
    _is_mxfp4_inline_sort,
    _mxfp4_a4w4_stage1_fw,
    _mxfp4_inline_sort_unsupported,
)
from ..shapes import get_inter_dim, get_padded_M

# After sorting, fused_moe_2stages looks the key up again without these, on the
# hidden_states rows. _fused_moe_impl's _metadata_transform then replaces the result
# with the first lookup's, so the second lookup only logs, or raises.
_RELOOKUP_DROPS = frozenset({"act_scales", "num_local_tokens", "scatter"})
_RELOOKUP_DROPS_EXTRAS = frozenset({"disable_inline_sort", "exclude_mxmoe"})
_UNRESOLVED = object()
_UNCACHED = (call_cache.OFF, None, None)

# `fused_moe_` arguments no local path supports yet.
_UNSUPPORTED_ARGS = (
    "quant_dtype_a2",
    "ep_source_token_map",
    "w1_global_scale",
    "w2_global_scale",
    "post_gemm2_rms_weight",
)
_BIAS_ARGS = ("bias1", "bias2")
_ACT_PARAM_ARGS = ("beta", "linear_beta")
SILU_GELU = (ActivationType.Silu, ActivationType.Gelu)
SEPARATED = (GateMode.SEPARATED,)


def clamps(swiglu_limit) -> bool:
    """None, 0 (vLLM's spelling) and inf are no clamp, as `fused_moe_` reads them for
    Silu. Legacy ignores a finite limit with Gelu; paths without `act_params` decline
    such a call.
    """
    return swiglu_limit is not None and swiglu_limit != 0 and swiglu_limit != math.inf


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


def presort_registered() -> bool:
    """The legacy code consumes a registered presort on every call; the paths do not."""
    return getattr(presorted_moe._PRESORTED_MOE, "aux", None) is not None


def gfx942_a8w4_layout(call) -> bool:
    """`w1` or `w1_scale` is relaid for the gfx942 MXFP8 x MXFP4 kernels, the 1-stage
    ASM kernel and the `_g942` FlyDSL stage 1 (tagged `a8w4_gfx942_layout`). Legacy
    raises unless one of them runs, and no v2 segment runs them."""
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
    activations=SILU_GELU,
    gate_modes=SEPARATED,
    bias=False,
    act_params=False,
    pads=False,
    g1u0=False,
):
    """Why a local path does not claim the `fused_moe_` call, or None if it does.

    Cheap checks on the arguments; `run` may still decline a claimed call. Claimed: a
    quant type in `quant_types` (and the same `quant_type_a`, if given), an activation
    in `activations` and a gate mode in `gate_modes`, no `quant_dtype_a2`, global
    scales, scatter, HERD routing, deterministic mode or registered presort, outside
    AITER_ONLINE_TUNE, on `archs`, with 3D `w1`/`w2` of one of `weight_dtypes`, not
    relaid for the gfx942 a8w4 kernel, and, unless `g1u0`, `w1` holding gate and up
    (g1u1); int8 weights only without doweight_stage1. A caller-chosen `quant_dtype_a`,
    bias tensors, a clamping `swiglu_limit`, `beta`/`linear_beta` and padding only
    where allowed. With
    `act_dtypes`, the activation format of the call (`activation_dtype`) must be one of
    them (paths that share a weight format split it by activation format).
    """
    if overrides.online_tune():
        return "AITER_ONLINE_TUNE=1"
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
    if not act_params and clamps(call["swiglu_limit"]):
        return f"swiglu_limit={call['swiglu_limit']} clamps"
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
    if gfx942_a8w4_layout(call):
        return "w1 / w1_scale relaid for the gfx942 a8w4 1-stage ASM kernel"
    # No ASM int8 stage 1 applies the routing weights; legacy raises in its kernel lookup.
    if w1.dtype == dtypes.i8 and call["doweight_stage1"]:
        return "int8 weights with doweight_stage1"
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
    return (
        GateMode(call["gate_mode"]) == GateMode.INTERLEAVE
        and grouped_gfx1250.enabled()
        and call["w1_scale"] is not None
        and call["w2_scale"] is not None
        and not (
            call["expert_mask"] is not None
            and call["doweight_stage1"]
            and call["topk_ids"].shape[0]
        )
        and grouped_gfx1250.arch_named()
    )


def legacy_mxfp4_a8w4_small_m(call) -> bool:
    """`_fused_moe_impl` runs the call on its 1- and 2-token Gluon kernels: the check
    legacy uses (`segments.gluon_small_m`), given the values `_fused_moe_impl` derives
    from the call's arguments. Legacy's test hook and its `kernel_bench_callable` are not
    read: with either set, v2 still leaves these calls to legacy."""
    # An `fhmoe_` call (shared expert): legacy runs it through FHMoE, whose
    # `_fused_moe_impl` call passes overrides the check declines.
    if "shared_expert_id" in call:
        return False
    M, topk = call["topk_ids"].shape
    if not 1 <= M <= gluon_small_m._MXFP4_A8W4_SMALL_M_DIRECT_MAX_M:
        return False
    # Reject on the weights' dtype and shape before the costlier derivations below:
    # every 1- and 2-token v2 call evaluates this check (call_cache.STATE).
    w1, w2, hidden_states = call["w1"], call["w2"], call["hidden_states"]
    if w1.dtype != dtypes.fp4x2:
        return False
    E, model_dim, inter_dim = get_inter_dim(w1.shape, w2.shape)
    shape = (E, model_dim, inter_dim, topk)
    if shape != gluon_small_m._MXFP4_A8W4_SMALL_M_DIRECT_SHAPE:
        return False
    activation = ActivationType(call["activation"])
    quant_type = QuantType(call["quant_type"])
    quant_type = quant_remap.get(quant_type, quant_type)
    swiglu_limit = call["swiglu_limit"]
    if activation == ActivationType.Silu and clamps(swiglu_limit):
        swiglu_limit = normalize_swiglu_limit(swiglu_limit)
    block_size_M = call["block_size_M"]
    return gluon_small_m._mxfp4_a8w4_small_m_direct_supported(
        hidden_states=hidden_states,
        w1=w1,
        w2=w2,
        topk_weight=call["topk_weight"],
        topk_ids=call["topk_ids"],
        shape=shape,
        use_g1u1=inter_dim != w1.shape[1],
        activation=activation,
        quant_type=quant_type,
        q_dtype_a=activation_dtype(call),
        quant_dtype_a2=call["quant_dtype_a2"],
        dtype=hidden_states.dtype if call["dtype"] is None else call["dtype"],
        doweight_stage1=call["doweight_stage1"],
        w1_scale=call["w1_scale"],
        w2_scale=call["w2_scale"],
        swiglu_limit=swiglu_limit,
        gate_mode=GateMode(call["gate_mode"]),
        block_size_M=None if block_size_M in (0, -1, None) else block_size_M,
        moe_sorting_dispatch_policy=call["moe_sorting_dispatch_policy"],
        hidden_pad=call["hidden_pad"],
        intermediate_pad=call["intermediate_pad"],
        splitk=call["splitk"],
        must_be_unset=(
            call["expert_mask"],
            call["a1_scale"],
            call["a2_scale"],
            call["num_local_tokens"],
            call["bias1"],
            call["bias2"],
            call["beta"],
            call["linear_beta"],
            call["ep_source_token_map"],
            getattr(presorted_moe._PRESORTED_MOE, "aux", None),
            call["herd_topk"] or None,
            call["deterministic"] or None,
            call["w1_global_scale"],
            call["w2_global_scale"],
            call["post_gemm2_rms_weight"],
        ),
    )


def key_args_supported(
    problem,
    archs,
    *,
    activations=("silu", "gelu"),
    gate_modes=SEPARATED,
    act_params=False,
    bias=False,
    pads=False,
    g1u0=False,
    shared=None,
) -> bool:
    """False for keys with arguments or a layout the path does not support (see
    `why_not`, whose `archs`, `bias`, `pads` and scatter rule it checks too; which bias
    and padding run is left to the segments' `Cap`s). `shared`: the placement of the
    shared expert the path runs (None: no shared expert)."""
    activation = problem.activation
    placement = None if problem.shared is None else problem.shared.placement
    return (
        problem.arch in archs
        and placement == shared
        # A dedicated tuned table comes only with `fhmoe_`.
        and (shared is not None or problem.extras.get("tuned_table") is None)
        # Legacy excludes MXMOE only after an MXMOE stage 1 (per_1x32).
        and (
            problem.quant_type == QuantType.per_1x32
            or problem.extras.get("exclude_mxmoe") is None
        )
        and "scatter" not in problem.features
        and (bias or not problem.features & {"bias1", "bias2"})
        and (pads or not (problem.layout.hidden_pad or problem.layout.intermediate_pad))
        and (g1u0 or problem.layout.g1u1)
        and activation.kind in activations
        and problem.gate_mode in gate_modes
        and problem.inter is None
        and (
            act_params
            or (
                not clamps(activation.swiglu_limit)
                and (activation.situ_beta, activation.situ_linear_beta) == (1.0, 1.0)
            )
        )
        and not (
            problem.w1.dtype == dtypes.i8 and "doweight_stage1" in problem.features
        )
    )


@dataclass(frozen=True)
class _Decision:
    """`where`: the `dispatch` key; `dispatched`: its result; `fallbacks`: the
    `mxfp4_fallbacks`."""

    where: tuple
    q_dtype_a: object
    dispatched: tuple
    fallbacks: tuple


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
    """`plan` with `choice` (a `SegmentChoice` covering GEMM2..REDUCE) as its stage 2."""
    if choice.segment.covers != (Op.GEMM2, Op.REDUCE):
        raise ValueError(f"{choice.segment!r} does not cover GEMM2..REDUCE")
    segments = tuple(
        choice if s.segment.covers[0] == Op.GEMM2 else s for s in plan.segments
    )
    if choice not in segments:
        raise ValueError(f"plan has no stage 2: {plan.describe()}")
    return replace(plan, segments=segments)


class LocalDispatch:
    """`fhmoe`: the calls come from `fhmoe_` (the shared expert in the problem, the
    selected block size enforced)."""

    def __init__(self, segments, takes, fhmoe=False):
        self.segments = tuple(segments)
        self.takes = takes
        self.fhmoe = fhmoe
        self.peek = tuned.cached(maxsize=2048)(self._peek)
        self.resolve = tuned.cached(maxsize=2048)(self._resolve)
        self.relookup = tuned.cached(maxsize=2048)(self._relookup)
        self.dispatch = tuned.cached(maxsize=2048)(self._dispatch)
        self.mxfp4_fallbacks = tuned.cached(maxsize=2048)(self._mxfp4_fallbacks)

    def _peek(self, problem):
        """The resolution, with nothing emitted; None where resolving raises."""
        try:
            return resolver.resolve(problem, self.segments, emit_on_raise=False)
        except Exception:  # noqa: BLE001 - callers decline, or resolve again to raise
            return None

    def _resolve(self, problem, relookup):
        resolution = self.peek(problem)
        if resolution is None:
            # Raises, after emitting the lines legacy logs before raising.
            resolution = resolver.resolve(problem, self.segments)
        resolution.emit()
        return resolution

    def _relookup(self, problem, token):
        """The second lookup, keyed on the `hidden_states` rows rather than `topk_ids`."""
        metadata = getattr(self.peek(problem), "metadata", None)
        block_m = None if metadata is None else metadata.block_m
        return self.resolve(_relookup_problem(problem, token, block_m), True)

    def relookup_decline(self, problem, token):
        """Why the second lookup sends the call back to legacy, or None.

        Legacy raises there after the sort; v2 cannot emit the lines of a lookup it
        declines.
        """
        first = self.peek(problem)
        if (
            first is None
            or first.plan is None
            or first.metadata.full_impl is not None
            or first.metadata.run_1stage
        ):
            return None
        second = self.peek(_relookup_problem(problem, token, first.metadata.block_m))
        if second is None:
            return "the lookup after the sort raises"
        if second.plan is None:
            return f"the lookup after the sort declines ({second.declined})"
        return None

    def _dispatch(self, args, kwargs_items, arch, cu_num, token=None, emit=True):
        """`(resolution, problem)` for a key, or None when not taken or declined.

        `token` is the bucketed `hidden_states` row count; None for a lookup that no
        call follows (the FHMoE capability checks). `problem` is None for whole-graph
        plans, which no second lookup follows (1-stage plans return it unused). With `emit` False nothing is logged, and a
        key whose resolution raises gives `_UNRESOLVED`.
        """
        problem = api.problem_from_key(
            args, dict(kwargs_items), arch, cu_num, self.fhmoe
        )
        if not self.takes(problem):
            return None
        reason = None if token is None else self.relookup_decline(problem, token)
        if reason is not None:
            if emit and overrides.explain():
                line = f"declined: {reason}; the legacy code runs this call"
                resolver.Resolution(None, declined=reason, explain=(line,)).emit()
            return None
        primary = self.resolve(problem, False) if emit else self.peek(problem)
        if primary is None:
            return _UNRESOLVED
        if primary.plan is None:
            return None
        if primary.metadata.full_impl is not None:
            return primary, None
        return primary, problem

    def run(self, call, q_dtype_a=None, config_file=None, stage2=None):
        """`q_dtype_a`, `config_file`: as `api.dispatch_key` takes them. `stage2`: a
        `SegmentChoice` that replaces the plan's stage 2 (`comm_fused.stage2_rs`).

        `_decide` is cached per call signature (`call_cache`, left in `call` by
        `route_to_v2`); `_execute` runs on every call."""
        forced = (q_dtype_a, config_file)
        mode, key, cached = call.get(call_cache.SIGNATURE, _UNCACHED)
        decisions = {} if cached is None else cached.decisions
        slot = (self, forced)
        decision = decisions.get(slot, call_cache.MISS)
        first = decision is call_cache.MISS
        if first:
            decision = self._decide(call, forced)
        elif mode == call_cache.CHECK:
            fresh = self._decide(call, forced)
            call_cache.check((key, forced), "dispatch", decision, fresh)
        if decision is not paths.DECLINED:
            return self._execute(call, decision, decisions, slot, first, stage2)
        if first:
            decisions[slot] = decision
        return paths.DECLINED

    def _decide(self, call, forced):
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
        dispatched = self.dispatch(*where, emit=False)
        if dispatched is None:
            self.dispatch(*where, emit=True)
            return paths.DECLINED
        fallbacks = ()
        if preview.quant_type == QuantType.per_1x32:
            fallbacks = self.mxfp4_fallbacks(*where, preview.block_size_M)
            if fallbacks is None:
                return paths.DECLINED
        return _Decision(where, q_dtype_a, dispatched, fallbacks)

    def _execute(self, call, decision, decisions, slot, first, stage2=None):
        """The per-call steps of `run`. `first`: the decision is new, so the first
        lookup logs now, as legacy's does on the call that resolves the key; it goes
        into `decisions[slot]` once its checks pass."""
        c = executor.prologue(call, quant_remap)
        token = decision.where[-1]
        q_dtype_a = decision.q_dtype_a
        dispatched = decision.dispatched
        if first:
            dispatched = self.dispatch(*decision.where, emit=True)
            if dispatched is None:
                return paths.DECLINED
        self._check_fhmoe(dispatched[0])
        if first:
            decisions[slot] = replace(decision, dispatched=dispatched)
        dispatched = self._apply_fallbacks(c, decision, dispatched, warn=True)
        resolution, problem = dispatched
        if stage2 is not None:
            if resolution.metadata.run_1stage:
                raise RuntimeError("_stage2_override requires a two-stage MoE config")
            if c.quant_type != QuantType.per_1x32:
                raise NotImplementedError("a replaced stage 2 needs per_1x32")
            resolution = replace(resolution, plan=with_stage2(resolution.plan, stage2))
        if (
            self.fhmoe
            and c.block_size_M is not None
            and int(c.block_size_M) != int(resolution.metadata.block_m)
        ):
            raise ValueError(
                f"FHMoE block_size_M={c.block_size_M} does not match the selected "
                f"kernel block size {resolution.metadata.block_m}"
            )
        if resolution.metadata.run_1stage:
            return executor.run_one_stage(
                c, resolution.metadata, resolution.plan, q_dtype_a
            )
        after_sort = None
        if problem is not None:
            after_sort = functools.partial(self.relookup, problem, token)
        run = (
            executor.run_mxfp4
            if c.quant_type == QuantType.per_1x32
            else executor.run_two_stage
        )
        return run(
            c, resolution.metadata, resolution.plan, q_dtype_a, after_sort=after_sort
        )

    def resolve_call(self, call, q_dtype_a=None, config_file=None):
        """The resolution `run(call)` runs, MXFP4 fallbacks included, without running
        it, or None where `run` declines; raises where `run` raises before running.
        The lookups log here or at the first `run` of the key, whichever comes first;
        a fallback's warning only at `run`. The lookup after sorting, which only
        checks, is left to `run`."""
        decision = self._decide(call, (q_dtype_a, config_file))
        if decision is paths.DECLINED:
            return None
        dispatched = self.dispatch(*decision.where, emit=True)
        if dispatched is None:
            return None
        self._check_fhmoe(dispatched[0])
        c = executor.prologue(call, quant_remap)
        return self._apply_fallbacks(c, decision, dispatched, warn=False)[0]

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
                args, tuple(fallback_kwargs.items()), arch, cu_num, token
            )
            self._check_fhmoe(dispatched[0])
            if not fallback_kwargs["_exclude_mxmoe"]:
                continue
            block_m = dispatched[0].metadata.block_m
            if int(block_m) != int(c.block_size_M):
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

    def _mxfp4_fallbacks(self, args, kwargs_items, arch, cu_num, token, block_size_M):
        """`_fused_moe_impl`'s second resolutions, in its order, as `(kwargs, warning)`
        pairs: an MXMOE row whose block size the caller (`block_size_M`) overrides,
        then a tuned inline-sort row this call cannot run, are discarded and the key
        resolved again. `warning(c)` gives the line to log for the prepared call, or ""
        where the row runs after all; `run` calls it after the first lookup has logged,
        as legacy checks then.

        None where v2 declines a key resolved again; decided before anything is logged.
        `run` reads it through the `mxfp4_fallbacks` cache, so it must depend on its
        arguments alone.
        """
        kwargs = dict(kwargs_items)
        fallbacks = []
        first = self._peek_key(args, kwargs, arch, cu_num, token)
        if first is None or first is paths.DECLINED:
            return ()
        metadata = first.metadata
        if (
            getattr(metadata.stage1, "func", metadata.stage1) is _mxfp4_a4w4_stage1_fw
            and not _is_mxfp4_inline_sort(metadata)
            and block_size_M is not None
            and int(block_size_M) != int(metadata.block_m)
        ):
            reason = (
                f"block_size_M={block_size_M} differs from configured "
                f"BM={metadata.block_m}"
            )
            fallback_kwargs = {**kwargs, "_exclude_mxmoe": True}
            first = self._peek_key(args, fallback_kwargs, arch, cu_num, token)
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
        if self._peek_key(args, fallback_kwargs, arch, cu_num, token) is paths.DECLINED:
            return None

        def inline_sort_warning(c):
            reason = _mxfp4_inline_sort_unsupported(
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
            if not reason:
                return ""
            return (
                f"[fused_moe] inline-sort config is unsupported ({reason}); "
                "using default heuristics"
            )

        fallbacks.append((fallback_kwargs, inline_sort_warning))
        return tuple(fallbacks)

    def _peek_key(self, args, kwargs, arch, cu_num, token):
        """A key's first resolution, with nothing emitted: DECLINED where `dispatch`
        declines the key, None where it raises."""
        problem = api.problem_from_key(args, kwargs, arch, cu_num, self.fhmoe)
        if not self.takes(problem) or self.relookup_decline(problem, token):
            return paths.DECLINED
        first = self.peek(problem)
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
