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
from aiter.ops.flydsl.iod_locality import is_placed
from aiter.ops.flydsl.moe_common import GateMode
from aiter.ops.moe_limits import activation_clamp

from .. import api, paths
from ..archs import GFX942, GFX1250_FAMILY
from ..dispatch import call_cache, overrides, resolver, tuned
from ..dispatch.ops import Op
from ..dispatch.plan import SegmentChoice
from ..execute import executor
from ..policy import quant_remap, resolve_activation_dtype
from ..problem import CallFacts, FrozenMap
from ..segments import flydsl_gfx942_blockscale
from ..segments.base import Params
from ..segments.ck import gfx1250_act_specs
from ..segments.deterministic import STAGED_STRUCTURES, STRUCTURES, call_pipeline
from ..segments.deterministic import act_dtype as deterministic_act_dtype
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
from ..segments.staged import (
    CONFIG_SHAPE,
    NO_STAGE2,
    STAGE2,
    MoeStage2Inputs,
    is_staged,
)
from ..shapes import get_inter_dim, get_padded_M

# After sorting, fused_moe_2stages looks the key up again without these, on the
# hidden_states rows. _fused_moe_impl's _metadata_transform then replaces the result
# with the first lookup's, so the second lookup only logs, or raises.
_RELOOKUP_DROPS = frozenset({"act_scales", "num_local_tokens", "scatter"})
_RELOOKUP_DROPS_EXTRAS = frozenset(
    {"disable_inline_sort", "exclude_mxmoe", "exclude_flydsl_blockscale", "staged"}
)
# `LocalDispatch._dispatch` with `emit` False, for a key whose resolution raises.
_UNRESOLVED = object()
# The `call_cache.SIGNATURE` of a call `route_to_v2` did not key.
_UNCACHED = (call_cache.OFF, None, None)

# NVFP4's per-expert global weight scales (path nvfp4).
_GLOBAL_SCALE_ARGS = ("w1_global_scale", "w2_global_scale")
# `fused_moe_` arguments no local path supports yet.
_UNSUPPORTED_ARGS = (
    "ep_source_token_map",
    *_GLOBAL_SCALE_ARGS,
    "post_gemm2_rms_weight",
)
_BIAS_ARGS = ("bias1", "bias2")
# SiTUv2's parameters (`_normalize_mxfp4_activation_params`). Only the kernels of paths
# with `act_params` (Opus, grouped gfx1250) read them for other activations too.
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
# On gfx1250 legacy raises for g1u1 weights whose gate and up are not interleaved
# (`_fused_moe_impl`) and runs its 2-stage dispatch on the rest, g1u0 included: the
# paths that list the arch take those, whatever their own gate modes and g1u0 rule.
GFX1250_GATE_MODES = (GateMode.SEPARATED, GateMode.INTERLEAVE)


def activation_dtype(call):
    """`q_dtype_a` as `_fused_moe_impl` picks it for the call: `quant_dtype_a`, else the
    `policy.py` choice."""
    if call["quant_dtype_a"] is not None:
        return call["quant_dtype_a"]
    return policy_activation_dtype(call)


def policy_activation_dtype(call):
    """The `policy.py` choice of `q_dtype_a` for the call, whatever its
    `quant_dtype_a`: at a `fused_moe_prepare_stage2` call's `config_shape` token count
    where it has one, as `_fused_moe_impl` picks it."""
    quant_type = QuantType(call["quant_type"])
    w1 = call["w1"]
    config = config_shape(call)
    return resolve_activation_dtype(
        quant_remap.get(quant_type, quant_type),
        w1.dtype,
        activation=ActivationType(call["activation"]),
        gate_mode=GateMode(call["gate_mode"]),
        M=call["topk_ids"].shape[0] if config is None else config[0],
        hidden_dtype=call["hidden_states"].dtype,
        has_a1_scale=call["a1_scale"] is not None,
        gfx=get_gfx_runtime(),
        gate_up_interleave=getattr(w1, "gate_up_interleave", None),
    )


def config_shape(call):
    """The `config_shape` of a `fused_moe_prepare_stage2` call (`staged.staged_call`),
    or None (none given, or another call)."""
    return call[CONFIG_SHAPE] if is_staged(call) else None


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
        call_pipeline(call),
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


def gfx942_a8w4_layout(call) -> bool:
    """`w1` or `w1_scale` is relaid for the gfx942 MXFP8 x MXFP4 kernels, the 1-stage
    ASM kernel and the `_g942` FlyDSL stage 1 (tagged `a8w4_gfx942_layout`). Legacy
    raises unless one of them runs; only path a8w4 runs them, on gfx942."""
    return any(
        getattr(call[name], "a8w4_gfx942_layout", False) for name in ("w1", "w1_scale")
    )


def iod_placed(call) -> bool:
    """`w1` or `w2` is placed for the gfx1250 grouped kernels (`moe_shuffle_weight_scale`
    on gfx1250, `iod_locality.is_placed`), which alone read that layout: legacy raises
    for such weights past its grouped branch."""
    return is_placed(call["w1"]) or is_placed(call["w2"])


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
    deterministic=(),
    global_scales=False,
):
    """Why a local path does not claim the `fused_moe_` call, or None if it does.

    Cheap checks on the arguments; `run` may still decline a claimed call. Claimed: a
    quant type in `quant_types` (and the same `quant_type_a`, if given), an activation
    in `activations` and a gate mode in `gate_modes`, no global scales, scatter, HERD
    routing, deterministic mode only where legacy runs the call on one of the pipelines
    `deterministic` lists (`CallFacts.deterministic`; its `quant_dtype_a` then too), on
    `archs`, with 3D `w1`/`w2` of one of `weight_dtypes`, not relaid for the gfx942
    a8w4 kernels (unless `gfx942_relaid`, on gfx942) nor placed for the gfx1250
    grouped ones (`iod_placed`), gate and up interleaved on gfx1250 (legacy raises for
    the others there), and, unless `g1u0` or on gfx1250 (whose g1u0 calls the paths
    that list it take, with either gate mode), `w1` holding gate and up (g1u1); int8
    weights only without doweight_stage1; per_1x32
    activation scales but an `a1_scale` legacy drops (`per_1x32_scale_dropped`). A
    `quant_dtype_a` other than the policy's (`policy_activation_dtype`), bias tensors,
    `beta`/`linear_beta` with SiTUv2 (any other activation ignores them, as in legacy)
    and padding only where allowed; any valid `swiglu_limit`
    (`moe_limits.activation_clamp`; the segments decline a clamp they do not apply),
    not a negative or NaN one. With `act_dtypes`, the
    activation format of the call (`activation_dtype`) must be one of them (paths that
    share a weight format split it by activation format). A `quant_dtype_a2` is taken
    everywhere and, as in legacy, read only by the segments that honor it.
    With `global_scales`, global scales are taken (path nvfp4).
    """
    if call["herd_topk"]:
        return "HERD routing (herd_topk)"
    pipeline = call_pipeline(call)[:1]
    if call["deterministic"] and not pipeline:
        return "deterministic=True, which legacy refuses for this call"
    if pipeline and pipeline[0] not in deterministic:
        return f"deterministic=True on the {pipeline[0]} pipeline"
    quant_type = QuantType(call["quant_type"])
    if quant_type not in quant_types:
        return f"quant_type {quant_type}"
    quant_type_a = call["quant_type_a"]
    if quant_type_a is not None and QuantType(quant_type_a) != quant_type:
        return f"quant_type_a {QuantType(quant_type_a)}"
    q_dtype_a = call["quant_dtype_a"]
    if (
        not act_dtype_arg
        and not pipeline
        and q_dtype_a not in (None, policy_activation_dtype(call))
    ):
        return f"quant_dtype_a {q_dtype_a}, not the policy's activation dtype"
    unsupported = _UNSUPPORTED_ARGS
    if global_scales:
        unsupported = tuple(n for n in unsupported if n not in _GLOBAL_SCALE_ARGS)
    if not bias:
        unsupported += _BIAS_ARGS
    if not act_params and ActivationType(call["activation"]) == ActivationType.Situv2:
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
    arch = get_gfx_runtime()
    if arch in archs and arch in GFX1250_FAMILY:
        gate_modes = GFX1250_GATE_MODES
    if gate_mode not in gate_modes:
        return f"gate_mode {gate_mode.value}"
    activation = ActivationType(call["activation"])
    if activation not in activations:
        return f"activation {activation}"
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
    if gfx942_a8w4_layout(call) and not (gfx942_relaid and arch == GFX942):
        return "w1 / w1_scale relaid for the gfx942 a8w4 1-stage ASM kernel"
    # No ASM int8 stage 1 applies the routing weights; legacy raises in its kernel lookup.
    if w1.dtype == dtypes.i8 and call["doweight_stage1"]:
        return "int8 weights with doweight_stage1"
    if quant_type == QuantType.per_1x32:
        dropped = per_1x32_scale_dropped(
            call["a1_scale"] is not None,
            call["hidden_states"].dtype,
            activation_dtype(call),
        )
        if dropped is not None:
            return f"{dropped}, which no per_1x32 kernel reads"
    _, _, inter_dim = get_inter_dim(w1.shape, w2.shape)
    if w1.shape[1] not in (inter_dim, 2 * inter_dim):
        return f"w1 {tuple(w1.shape)} does not match w2 {tuple(w2.shape)}"
    # Legacy raises for these on gfx1250, whose weights interleave gate and up.
    if (
        arch in GFX1250_FAMILY
        and w1.shape[1] == 2 * inter_dim
        and gate_mode != GateMode.INTERLEAVE
    ):
        return f"gate_mode {gate_mode.value} with gate and up on {arch}"
    if iod_placed(call):
        return "w1 / w2 placed for the gfx1250 grouped kernels"
    # g1u0 stays on legacy unless the path runs it: CK and ASM stage 1 always read w1
    # as gate and up, so only the 1-stage ASM `fmoe` keys have a plan, but on gfx1250,
    # where the paths run legacy's 2-stage dispatch as it is.
    if not (g1u0 or arch in GFX1250_FAMILY) and w1.shape[1] == inter_dim:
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


def act_in_taken(problem, spec) -> bool:
    """`problem`'s activations are `spec`, the format the path quantizes them to, or on
    gfx1250 the ones legacy keys there in its place (`ck.gfx1250_act_specs`)."""
    if problem.arch in GFX1250_FAMILY:
        return problem.act_in in gfx1250_act_specs(spec)
    return problem.act_in == spec


def per_1x32_scale_dropped(has_a1_scale, hidden_dtype, q_dtype_a):
    """The caller's `a1_scale` of a per_1x32 call that legacy drops although its
    activations need it, or None: activations already low precision (fp8) but not in
    the GEMM1 format, which legacy casts to bf16 or MX-quantizes without their scale (a
    legacy bug, todo 5.103).

    The scales no kernel reads where that is harmless are taken and ignored, as legacy
    ignores them: an `a2_scale` (the intermediate is quantized dynamically or stays
    bf16), and the `a1_scale` of bf16/fp16 activations, which are quantized dynamically
    or stay bf16 (aiter's MX quant takes no static scale: the non-FLAT 1-stage kernels,
    which would pass it, raise, as in legacy)."""
    if (
        has_a1_scale
        and hidden_dtype not in (dtypes.bf16, dtypes.fp16)
        and not (q_dtype_a in (dtypes.fp8, dtypes.fp4x2) and hidden_dtype == q_dtype_a)
    ):
        return f"a1_scale with {hidden_dtype} activations into {q_dtype_a}"
    return None


def per_1x32_scales_dropped(problem) -> bool:
    """`per_1x32_scale_dropped` for a key whose `hidden_states` dtype is known."""
    return (
        problem.quant_type == QuantType.per_1x32
        and problem.in_dtype is not None
        and per_1x32_scale_dropped(
            "a1_scale" in problem.features, problem.in_dtype, problem.act_in.dtype
        )
        is not None
    )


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
    global_scale=False,
) -> bool:
    """False for keys with arguments or a layout the path does not support (see
    `why_not`, whose `archs`, `bias`, `pads` and scatter rules it checks too; which
    bias, padding and activation clamp run is left to the segments' `Cap`s). `shared`:
    the placement of the shared expert the path runs (None: no shared expert).
    `tuned_table`: it also runs keys with a dedicated tuned table without the shared
    expert (`get_2stage_cfgs(config_file=...)`, whose rows it has segments for).
    `global_scale`: it runs keys with NVFP4 global scales (`why_not`'s
    `global_scales`)."""
    activation = problem.activation
    placement = None if problem.shared is None else problem.shared.placement
    gfx1250 = problem.arch in archs and problem.arch in GFX1250_FAMILY
    if gfx1250:
        gate_modes = GFX1250_GATE_MODES
    return (
        problem.arch in archs
        and placement == shared
        and (
            shared is not None
            or tuned_table
            or problem.extras.get("tuned_table") is None
        )
        and "scatter" not in problem.features
        and (global_scale or "global_scale" not in problem.features)
        and (bias or not problem.features & {"bias1", "bias2"})
        and (pads or not (problem.layout.hidden_pad or problem.layout.intermediate_pad))
        and (g1u0 or gfx1250 or problem.layout.g1u1)
        and activation.kind in activations
        and problem.gate_mode in gate_modes
        and not (
            gfx1250 and problem.layout.g1u1 and problem.gate_mode != GateMode.INTERLEAVE
        )
        and (
            act_params
            or (activation.situ_beta, activation.situ_linear_beta) == (1.0, 1.0)
        )
        and not (
            problem.w1.dtype == dtypes.i8 and "doweight_stage1" in problem.features
        )
        and not per_1x32_scales_dropped(problem)
    )


@dataclass(frozen=True)
class _Decision:
    """`where`: the `dispatch` key; `dispatched`: its result; `fallbacks`: the
    `mxfp4_fallbacks`; `facts`: the call's `MoeProblem.call`; `derived`: its
    `executor.derive`; `cells`: the items of a legacy comm_fused row's cells, which
    resolve in place of the key's tuned row; `ahead`: the call runs a plan legacy
    runs before its dispatch, resolved without the key's lookup (`_ahead_dispatch`);
    `plan`: what the call runs where it takes no fallback, the plan and its metadata
    (`call_plan`), set at the first run; `staged`: `_dispatch`'s, for a call of
    `fused_moe_prepare_stage2`."""

    where: tuple
    q_dtype_a: object
    dispatched: tuple
    fallbacks: tuple
    facts: CallFacts
    derived: object = None
    cells: tuple = None
    ahead: bool = False
    plan: object = field(default=None, compare=False)
    staged: int | None = None


def _relookup_problem(problem, token, block_m, topk=None):
    """`block_m`: the first lookup's block size, which fused_moe_2stages passes as the
    block size unless the caller pinned one. `topk`: the call's, where its first lookup
    keyed on another (a `fused_moe_prepare_stage2` call's `config_shape`)."""
    shape = replace(
        problem.shape, m=token, topk=problem.shape.topk if topk is None else topk
    )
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
        self.blockscale_fallbacks = tuned.cached(maxsize=2048)(
            self._blockscale_fallbacks
        )
        self.call_plan = tuned.cached(maxsize=2048)(self._call_plan)
        self.deterministic = tuned.cached(maxsize=2048)(self._deterministic)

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

    def _call_plan(self, problem, cells, topk=None):
        """`(plan, metadata)` a call of `problem` runs: the resolution of `problem` with
        the call facts `fact_fields` names, as `resolver.for_call` makes it for the
        call. Legacy's lines come from the resolution without facts (`resolve`), which
        names the same tuned row. `topk`: the call's, where its key's is another (a
        `fused_moe_prepare_stage2` call's `config_shape`), which legacy's decisions on
        every call read."""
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
        if topk is not None:
            problem = replace(problem, shape=replace(problem.shape, topk=topk))
        return resolver.for_call(problem, resolution), resolution.metadata

    def _relookup(self, problem, token, cells, block_m=None, topk=None):
        """The second lookup, keyed on the `hidden_states` rows rather than `topk_ids`;
        `cells`: the first lookup's (the second reads the tuned table). `block_m`: the
        block size of the plan the call runs where no first lookup chose it (a plan
        legacy runs ahead of its dispatch). `topk`: as `_relookup_problem` takes it."""
        if block_m is None:
            metadata = getattr(self.peek(problem, cells), "metadata", None)
            block_m = None if metadata is None else metadata.block_m
        return self.resolve(
            _relookup_problem(problem, token, block_m, topk), True, None
        )

    def relookup_decline(self, problem, token, cells=None, topk=None):
        """Why the second lookup sends the call back to legacy, or None.

        Legacy raises there after the sort; v2 cannot emit the lines of a lookup it
        declines.
        """
        first = self.peek(problem, cells)
        if (
            first is None
            or first.plan is None
            or resolver.legacy_whole_graph(first.plan, first.metadata)
            or first.metadata.run_1stage
        ):
            return None
        second = self.peek(
            _relookup_problem(problem, token, first.metadata.block_m, topk), None
        )
        if second is None:
            return "the lookup after the sort raises"
        if second.plan is None:
            return f"the lookup after the sort declines ({second.declined})"
        return None

    def _dispatch(
        self,
        args,
        kwargs_items,
        arch,
        cu_num,
        token=None,
        emit=True,
        cells=None,
        staged=None,
    ):
        """`(resolution, problem)` for a key, or None when not taken or declined.

        `token` is the bucketed `hidden_states` row count; None for a lookup that no
        call follows (the FHMoE capability checks). `problem` is None for whole-graph
        plans, which no second lookup follows (1-stage plans return it unused). With `emit` False nothing is logged, and a
        key whose resolution raises gives `_UNRESOLVED`. `cells` (items): a legacy
        comm_fused row's, resolved in place of the key's tuned row. `staged`: for a
        call of `fused_moe_prepare_stage2`, its topk, which the second lookup keys on
        (the key's may be its `config_shape`'s); a whole-graph plan of the key is
        then resolved again as for such a call (`_staged_dispatch`).
        """
        problem = api.problem_from_key(
            args, dict(kwargs_items), arch, cu_num, self.fhmoe
        )
        if not self.takes(problem):
            return None
        reason = (
            None
            if token is None
            else self.relookup_decline(problem, token, cells, staged)
        )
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
        if resolver.legacy_whole_graph(primary.plan, primary.metadata):
            if staged is not None:
                return self._staged_dispatch(problem, token, emit, cells, staged)
            return primary, None
        return primary, problem

    def _staged_dispatch(self, problem, token, emit, cells, topk):
        """`_dispatch` of a `fused_moe_prepare_stage2` call (`topk`: its own) whose key
        resolves to a whole-graph plan, which has no stage 2 to hand back: the key
        resolved again with `staged` (legacy's `_staged_2stage_cfgs`), which falls
        back from a gfx942 block-scale FlyDSL row to its CK pair; a whole-graph plan
        still, for the others."""
        staged = replace(problem, extras=FrozenMap({**problem.extras, "staged": True}))
        reason = (
            None if token is None else self.relookup_decline(staged, token, cells, topk)
        )
        if reason is not None:
            if emit and overrides.explain():
                line = f"declined: {reason}; the legacy code runs this call"
                resolver.Resolution(None, declined=reason, explain=(line,)).emit()
            return None
        if emit:
            resolution = self.resolve(staged, False, cells)
        else:
            resolution = self.peek(staged, cells)
        if resolution is None:
            return _UNRESOLVED
        if resolution.plan is None:
            return None
        if resolver.legacy_whole_graph(resolution.plan, resolution.metadata):
            return resolution, None
        return resolution, staged

    def run(self, call, q_dtype_a=None, config_file=None, stage2=None, cells=None):
        """`q_dtype_a`, `config_file`: as `api.dispatch_key` takes them. `stage2`: a
        `SegmentChoice` that replaces the plan's stage 2 (`comm_fused.stage2_rs`,
        `staged.stage2`); a 1-stage or whole-graph plan raises legacy's error for
        `_stage2_override`, and one without a stage 2, which legacy runs ahead of its
        dispatch, runs as it is. `cells`: a legacy comm_fused row's, run in place of
        the key's tuned row.

        `_decide` is cached per call signature (`call_cache`, left in `call` by
        `route_to_v2`); `_execute` runs on every call.

        A registered presort is consumed as legacy's `_fused_moe_impl` consumes it, also
        where the call raises; a declined call leaves it registered for the legacy code
        that runs the call."""
        presorted = presorted_moe.pop_presorted_moe()
        out = self._run(call, (q_dtype_a, config_file), stage2, cells, presorted)
        if out is paths.DECLINED and presorted is not None:
            presorted_moe.register_presorted_moe(presorted)
        return out

    def run_staged(self, call, capture=True):
        """`paths.Path.staged`: a `fused_moe_prepare_stage2` call
        (`staged.staged_call`) run as `run` runs it, with `staged.stage2` as its plan's
        stage 2, which hands back the `MoeStage2Inputs` of that stage's launch; with
        `capture` False (a warm-up's replay) the plan's own stage 2 runs, and the
        output is returned. DECLINED where `run` declines. Raises as legacy does:
        `_stage2_override requires a two-stage MoE config` for a 1-stage or
        whole-graph plan, before anything runs, and `NO_STAGE2` where the call ran
        without a stage 2 (a plan legacy runs ahead of its dispatch, a call without
        tokens)."""
        out = self.run(call, stage2=SegmentChoice(STAGE2, Params(capture=capture)))
        if out is paths.DECLINED or not capture or isinstance(out, MoeStage2Inputs):
            return out
        raise RuntimeError(NO_STAGE2)

    def _run(self, call, forced, stage2, cells, presorted):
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
            return self._execute(
                call, decision, decisions, slot, first, stage2, presorted
            )
        if first:
            decisions[slot] = decision
        return paths.DECLINED

    def _decide(self, call, forced, cells=None):
        """DECLINED, or the `_Decision` for the call; nothing is logged but a decline's
        lines. Reads only what `call_cache.signature` keys."""
        # A declined call goes back to legacy before the prologue copies anything.
        preview = executor.prologue(call, quant_remap, prepare=False)
        if call_pipeline(preview):
            return self._deterministic_decision(preview, call_facts(preview), cells)
        config = config_shape(preview)
        args, kwargs, q_dtype_a = api.dispatch_key(
            preview, *forced, config_shape=config
        )
        if executor.a16w4_unsupported(preview, q_dtype_a) is not None:
            # Legacy raises NotImplementedError before its dispatch.
            return paths.DECLINED
        token = get_padded_M(preview["hidden_states"].shape[0])
        where = (args, tuple(kwargs.items()), get_gfx_runtime(), get_cu_num(), token)
        staged = preview.topk if is_staged(preview) else None
        own = where
        if config is not None and self.ahead:
            # Legacy decides what it runs ahead of its dispatch on the call's shape.
            own_args, own_kwargs, _ = api.dispatch_key(preview, *forced)
            own = (own_args, tuple(own_kwargs.items()), *where[2:])
        ahead = self._ahead_dispatch(preview, own, cells)
        if ahead is not None:
            dispatched, facts = ahead
            return _Decision(
                own, q_dtype_a, dispatched, (), facts, preview.derived, cells, True
            )
        dispatched = self.dispatch(*where, emit=False, cells=cells, staged=staged)
        if dispatched is None:
            self.dispatch(*where, emit=True, cells=cells, staged=staged)
            return paths.DECLINED
        fallbacks = ()
        if preview.quant_type == QuantType.per_1x32:
            fallbacks = self.mxfp4_fallbacks(
                *where, preview.block_size_M, cells, staged=staged
            )
        elif preview.quant_type == QuantType.per_1x128 and staged is None:
            # A staged call runs the CK pair in place of such a row
            # (`flydsl_gfx942_blockscale.staged_fallback`), which legacy does not
            # check per call.
            fallbacks = self.blockscale_fallbacks(*where, cells)
        if fallbacks is None:
            return paths.DECLINED
        facts = call_facts(preview)
        return _Decision(
            where,
            q_dtype_a,
            dispatched,
            fallbacks,
            facts,
            preview.derived,
            cells,
            staged=staged,
        )

    def _execute(
        self, call, decision, decisions, slot, first, stage2=None, presorted=None
    ):
        """The per-call steps of `run`. `first`: the decision is new, so the first
        lookup logs now, as legacy's does on the call that resolves the key; it goes
        into `decisions[slot]` once its checks pass. `presorted`: the presort the call
        consumed."""
        c = executor.prologue(call, quant_remap, derived=decision.derived)
        token = decision.where[-1]
        q_dtype_a = decision.q_dtype_a
        dispatched = decision.dispatched
        if first and not decision.ahead:
            dispatched = self.dispatch(
                *decision.where,
                emit=True,
                cells=decision.cells,
                staged=decision.staged,
            )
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
        plan, metadata = resolution.plan, resolution.metadata
        if problem is not None:
            if dispatched is primary and decision.plan is not None:
                plan, metadata = decision.plan
            else:
                plan, metadata = self.call_plan(
                    replace(problem, call=decision.facts),
                    decision.cells,
                    decision.staged,
                )
                if dispatched is primary:
                    decisions[slot] = replace(decision, plan=(plan, metadata))
        if stage2 is not None:
            if metadata.run_1stage or resolver.legacy_whole_graph(plan, metadata):
                raise RuntimeError("_stage2_override requires a two-stage MoE config")
            if plan.starting(Op.GEMM2) is not None:
                plan = with_stage2(plan, stage2)
        after_sort = None
        # A 1-stage plan has no second lookup.
        if problem is not None and not resolution.metadata.run_1stage:
            after_sort = functools.partial(
                self.relookup,
                problem,
                token,
                decision.cells,
                metadata.block_m if decision.ahead else None,
                decision.staged,
            )
        return executor.run(
            c,
            metadata,
            plan,
            q_dtype_a,
            facts=decision.facts,
            after_sort=after_sort,
            presorted=presorted,
        )

    def _deterministic_decision(self, preview, facts, cells):
        """The `_Decision` of a call legacy runs in deterministic mode
        (`CallFacts.deterministic`): its pipeline's structure, resolved at the
        pipeline's activation dtype and without the key's lookup, which legacy does not
        make; DECLINED where this path does not take the key or the pipeline does not
        resolve."""
        pipeline, _ = facts.deterministic
        q_dtype_a = deterministic_act_dtype(pipeline, preview["quant_dtype_a"])
        args, kwargs, q_dtype_a = api.dispatch_key(preview, q_dtype_a)
        token = get_padded_M(preview["hidden_states"].shape[0])
        where = (args, tuple(kwargs.items()), get_gfx_runtime(), get_cu_num(), token)
        problem = api.problem_from_key(args, kwargs, where[2], where[3], self.fhmoe)
        if not self.takes(problem):
            return paths.DECLINED
        resolved = self.deterministic(problem, facts, token, is_staged(preview))
        if resolved is None:
            return paths.DECLINED
        resolution, plan = resolved
        return _Decision(
            where,
            q_dtype_a,
            (resolution, problem),
            (),
            facts,
            preview.derived,
            cells,
            True,
            (plan, resolution.metadata),
        )

    def _deterministic(self, problem, facts, token, staged=False):
        """`(resolution, plan)` of the deterministic pipeline of call `facts` for the
        key `problem`: its structure (`segments.deterministic.STRUCTURES`; for a
        `fused_moe_prepare_stage2` call, `staged`, `STAGED_STRUCTURES`) at its
        segments' default params, and the plan as the call runs it (`resolver.
        for_call`); None where it does not resolve, or where the lookup legacy makes
        after the sort of its 2-stage plan sends the call back (`relookup_decline`).
        """
        with_facts = replace(problem, call=facts)
        structure = (STAGED_STRUCTURES if staged else STRUCTURES)[
            facts.deterministic[0]
        ]
        resolution = resolver.default_plan(with_facts, self.segments, structure)
        if resolution.plan is None:
            return None
        if resolver.legacy_whole_graph(resolution.plan, resolution.metadata):
            return resolution, resolution.plan
        relookup = self.peek(
            _relookup_problem(problem, token, resolution.metadata.block_m), None
        )
        if relookup is None or relookup.plan is None:
            return None
        return resolution, resolver.for_call(with_facts, resolution)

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
            dispatched = self.dispatch(
                *decision.where,
                emit=True,
                cells=decision.cells,
                staged=decision.staged,
            )
            if dispatched is None:
                return None
        self._check_fhmoe(dispatched[0])
        c = executor.prologue(call, quant_remap, derived=decision.derived)
        return self._apply_fallbacks(c, decision, dispatched, warn=False)[0]

    def peek_call(self, call, q_dtype_a=None, config_file=None, cells=None):
        """The first resolution of the call's key, as `run` decides it, with nothing
        logged (but a decline's explain lines), or None where `run` declines; raises,
        after logging, where resolving the key raises, as `run` does. The MXFP4
        fallbacks are not applied. `cells`: as `run` takes them."""
        decision = self._decide(call, (q_dtype_a, config_file), _items(cells))
        if decision is paths.DECLINED:
            return None
        dispatched = decision.dispatched
        if dispatched is _UNRESOLVED:
            dispatched = self.dispatch(
                *decision.where,
                emit=True,
                cells=decision.cells,
                staged=decision.staged,
            )
        return dispatched[0]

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
            if warn and fallback_kwargs.get("_exclude_flydsl_blockscale"):
                flydsl_gfx942_blockscale.warn_call_fallback(message)
            elif warn:
                logger.warning(message)
            dispatched = self.dispatch(
                args,
                tuple(fallback_kwargs.items()),
                arch,
                cu_num,
                token,
                cells=decision.cells,
                staged=decision.staged,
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
        self,
        args,
        kwargs_items,
        arch,
        cu_num,
        token,
        block_size_M,
        cells=None,
        staged=None,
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
        arguments alone. `staged`: as `_dispatch` takes it.
        """
        kwargs = dict(kwargs_items)
        fallbacks = []
        first = self._peek_key(args, kwargs, arch, cu_num, token, cells, topk=staged)
        if first is None or first is paths.DECLINED:
            return ()
        metadata = first.metadata
        if _is_mxmoe_opus_metadata(metadata):
            fallback_kwargs = {**kwargs, "_exclude_mxmoe": True}
            if (
                self._peek_key(
                    args, fallback_kwargs, arch, cu_num, token, cells, topk=staged
                )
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
            first = self._peek_key(
                args, fallback_kwargs, arch, cu_num, token, cells, topk=staged
            )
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
            self._peek_key(
                args, fallback_kwargs, arch, cu_num, token, cells, topk=staged
            )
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

    def _blockscale_fallbacks(
        self, args, kwargs_items, arch, cu_num, token, cells=None
    ):
        """`_fused_moe_impl`'s second resolution for a row of the gfx942 FlyDSL FP8
        block-scale pipeline (`flydsl_gfx942_blockscale`), as `_mxfp4_fallbacks` gives
        them: where the key's first resolution runs that pipeline, the key resolved
        again without the row (`_exclude_flydsl_blockscale`), taken where the prepared
        call cannot run the row (`flydsl_gfx942_blockscale.call_fallback`, whose warning
        legacy logs once per process).

        None where v2 declines that resolution; decided before anything is logged, from
        the arguments alone (the `blockscale_fallbacks` cache)."""
        kwargs = dict(kwargs_items)
        first = self._peek_key(args, kwargs, arch, cu_num, token, cells)
        if (
            first is None
            or first is paths.DECLINED
            or not flydsl_gfx942_blockscale.runs_backend(first.plan)
        ):
            return ()
        fallback_kwargs = {**kwargs, "_exclude_flydsl_blockscale": True}
        if (
            self._peek_key(args, fallback_kwargs, arch, cu_num, token, cells)
            is paths.DECLINED
        ):
            return None
        return ((fallback_kwargs, flydsl_gfx942_blockscale.call_fallback),)

    def _peek_key(self, args, kwargs, arch, cu_num, token, cells=None, topk=None):
        """A key's first resolution, with nothing emitted: DECLINED where `dispatch`
        declines the key, None where it raises. `topk`: as `relookup_decline` takes
        it."""
        problem = api.problem_from_key(args, kwargs, arch, cu_num, self.fhmoe)
        if not self.takes(problem) or self.relookup_decline(
            problem, token, cells, topk
        ):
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
