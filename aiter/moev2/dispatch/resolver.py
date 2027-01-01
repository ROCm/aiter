# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Resolve a `MoeProblem` to a plan.

`resolve` builds the segment tuples that cover the problem's op chain from the given
segments' capabilities (`feasible_plans`), then picks one in the order and with every
message of the legacy `get_2stage_cfgs` for the kernel families those segments cover:

- a segment legacy runs ahead of its dispatch (`Segment.ahead_of_dispatch`) takes the
  problem at its default params, and no tuned row is read;
- else the key's tuned row (`tuned_table`, or a legacy comm_fused row's cells), with its
  fallbacks and the checks that discard a row (logged as today), runs on the plan whose
  segments own its kernels (`match_row`);
- without a row that runs, the default ranking (`ranking`) picks the structure, which
  runs at its segments' default params.

A tuned row naming a family no given segment owns, a ranking entry naming a legacy
route not ported, and a problem the ranking does not serve are not resolved here: the
result is a decline, with nothing logged, and the caller hands the call back to the
legacy code. `for_call` adapts a plan to what legacy's `_fused_moe_impl` decides on
each call; `build` and `default_plan` resolve one tuned row or one default structure
for the tuner and the refit report.

Log lines are collected, not emitted; the caller emits them (`Resolution.emit`) once per
problem, where the legacy cache would have logged. A declined resolution holds only the
warnings for the tuned plans it did not use.

NOTE: aiter.moev2 is under active development (MoE v2 migration, not graduated).
Please do not modify this code without coordinating with the moev2 owners (@qli88). See
aiter/moev2/README.md.
"""

import logging
import math
from dataclasses import dataclass, replace

from aiter import ActivationType, QuantType, dtypes, logger
from aiter.ops.flydsl.moe_common import (
    DEFAULT_SITUV2_BETA,
    DEFAULT_SITUV2_LINEAR_BETA,
    GateMode,
    _flydsl_stage2_fp8_enabled,
    _mxfp4_intermediate_enabled,
)
from aiter.ops.moe_limits import SWIGLU_DEFAULT_LIMIT
from aiter.ops.opus import moe_stage2_a8w4 as _opus_a8w4

from ..execute.metadata import AsmMoeMode, MOEMetadata
from ..problem import GROUP_1X32
from ..segments.asm import _retarget_asm_activation, stage2_block_m
from ..segments.base import NO_OPTIONS, Params, UntunedFallback
from ..segments.ck import _require_shuffled_gfx950_fp8, ck_moe_stage1
from ..segments.ck_tile import cktile_moe_stage1
from ..segments.defaults import (
    BLOCK_SIZE_M,
    default_block_m,
    default_ksplit,
    use_nt,
)
from ..segments.flydsl import (
    _flydsl_stage1_wrapper,
    _needs_swiglu_bias_support,
    _stage2_runtime_uses_route_reduce,
)
from ..segments.flydsl_gfx942 import gfx942_blockscale, staged_blockscale
from ..segments.flydsl_gfx942_blockscale import staged_fallback
from ..segments.mxfp4 import mx_token
from ..segments.sort import (
    AUX_SORT_OPUS,
    SORT_QUANT_A1,
    SORT_QUANT_A1_FP8,
    fused_decode_config,
    fused_decode_fp8_config,
    fused_decode_fp8_route,
)
from . import kernel_names, online, overrides, ranking, tuned_table
from .buf import CALL_INPUT
from .ops import Op, chain
from .plan import MoePlan, SegmentChoice
from .tuned_plans import STRUCTURE_SEPARATOR

INFO = logging.INFO
WARNING = logging.WARNING
EXPLAIN_PREFIX = "[aiter.moe] "


@dataclass(frozen=True)
class Resolution:
    """What the resolver decides for a problem: `plan` and its `metadata`, or
    `declined`, why v2 leaves the call to the legacy code. `logs`: what the legacy
    code logs for the same call; `explain`: the AITER_MOE_EXPLAIN lines (none
    unless it is set)."""

    plan: MoePlan | None  # None when declined
    metadata: MOEMetadata | None = (
        None  # the plan lowered to the legacy stage callables
    )
    logs: tuple = ()  # (level, message), in legacy order
    declined: str | None = None
    explain: tuple = ()

    def emit(self):
        for line in self.explain:
            logger.info(EXPLAIN_PREFIX + line)
        for level, message in self.logs:
            if isinstance(message, UntunedFallback):
                message.emit(logger)
            elif level == WARNING:
                logger.warning(message)
            else:
                logger.info(message)


def feasible_plans(problem, segments):
    """`(plans, rejected)`: segment tuples covering the op chain, and `{name: reason}`.

    In a plan, every `Buf` a segment reads matches the newest one of that kind handed
    on before it, a primary or a side output. No kernel is chosen yet: a format the
    kernel fixes is None (any) here, and `plan_mismatch` checks it once the kernels are
    chosen. A segment that fits the chain but in no plan, because of its boundaries, is
    in `rejected` with the first mismatch found. A segment whose `Cap`s require call
    facts is feasible only for a problem whose `call` has them. Raises if a usable
    segment hands on a `Buf` that is not `Buf.concrete`.
    """
    ops = chain(problem)
    rejected = {}
    usable = []
    for segment in segments:
        reason = segment.reject_reason(problem)
        if reason is None:
            usable.append(segment)
        else:
            rejected[segment.name] = reason
    reads = {s.name: s.reads(problem) for s in usable}
    produced = {
        s.name: (s.produces(problem, Params()), *s.side_outputs(problem, Params()))
        for s in usable
    }
    for name, outs in produced.items():
        for out in outs:
            if not out.concrete:
                raise ValueError(f"{name} produces {out}: one value per field")
    mismatches = {}
    placed = set()

    def walk(i, last):
        if i == len(ops):
            yield ()
            return
        for segment in usable:
            start, end = segment.covers
            if start != ops[i] or end not in ops:
                continue
            reason = next(
                filter(
                    None, (b.mismatch(last.get(b.kind)) for b in reads[segment.name])
                ),
                None,
            )
            if reason is not None:
                mismatches.setdefault(segment.name, reason)
                continue
            handed_on = {b.kind: b for b in produced[segment.name]}
            for rest in walk(ops.index(end) + 1, {**last, **handed_on}):
                placed.add(segment.name)
                yield (segment,) + rest

    plans = list(walk(0, {CALL_INPUT.kind: CALL_INPUT}))
    for name, reason in mismatches.items():
        if name not in placed:
            rejected[name] = reason
    return plans, rejected


def _plan_name(structure):
    return STRUCTURE_SEPARATOR.join(_names(structure))


def _names(structure) -> tuple:
    return tuple(s.name for s in structure)


def _structure_value(name, value):
    # A tuned table's block_m may be a numpy or float scalar (legacy int()s it).
    return int(value) if name == "block_m" and value is not None else value


def _boundary_params(shared, choice):
    """The params a chosen segment's boundaries depend on: its own, plus the shared
    value of each structure parameter it declares and does not set."""
    filled = {
        k: shared[k]
        for k in choice.segment.structure_params
        if k in shared and k not in choice.params
    }
    return choice.params.replace(**filled)


def _handed_on(problem, choices, params):
    """`(boundaries, side_outputs)` of a plan of `choices` with plan parameters
    `params` (`MoePlan`), each with its segment's boundary params."""
    shared = {k: _structure_value(k, v) for k, v in params.items()}
    filled = [(c.segment, _boundary_params(shared, c)) for c in choices[:-1]]
    boundaries = tuple(segment.produces(problem, f) for segment, f in filled)
    sides = tuple(segment.side_outputs(problem, f) for segment, f in filled)
    return boundaries, sides if any(sides) else ()


def _plan(problem, choices, source, params):
    return MoePlan(choices, source, params, *_handed_on(problem, choices, params))


def plan_mismatch(problem, plan) -> str | None:
    """Why the chosen kernels of `plan` disagree, or None: a structure parameter a
    segment sets to another value than the plan (or, when the plan has none, the first
    segment setting it), or a `Buf` it reads with its kernel (`reads_with`) that the
    newest one of that kind handed on before it (`produces` or `side_outputs` with the
    chosen params) does not match. Only the plan's `block_m` is checked: a caller's `block_size_M` overrides
    it at run time, as in legacy."""
    shared = {k: _structure_value(k, v) for k, v in plan.params.items()}
    owners = dict.fromkeys(shared, "the plan")
    for c in plan.segments:
        for k in sorted(c.segment.structure_params & c.params.keys()):
            value = _structure_value(k, c.params[k])
            if k not in shared:
                shared[k], owners[k] = value, c.segment.name
            elif value != shared[k]:
                return f"{c.segment.name} has {k}={value!r}, {owners[k]} {shared[k]!r}"
    last = {CALL_INPUT.kind: CALL_INPUT}
    for c in plan.segments:
        params = _boundary_params(shared, c)
        for buf in c.segment.reads_with(problem, params):
            reason = buf.mismatch(last.get(buf.kind))
            if reason is not None:
                return f"{c.segment.name} {reason}"
        for out in (
            c.segment.produces(problem, params),
            *c.segment.side_outputs(problem, params),
        ):
            last[out.kind] = out
    return None


def boundary_flags(plan) -> dict:
    """The legacy `MOEMetadata` flags that keep a 2-stage plan's stages consistent,
    from the `Buf`s it hands on: `output_aux` the sort's auxiliary outputs (rows
    `aux_sorted`, or `route_blocks` from a stage 1 that sorts), `fuse_quant` the per-1x32 dtype ("fp4", "fp8") of an intermediate
    stage 1 writes quantized itself, `skip_inter_quant` GEMM2 reading the v2 layout."""
    flags = {}
    for i, choice in enumerate(plan.segments[: len(plan.boundaries)]):
        for buf in plan.handed_on(i):
            if buf.kind == "sorted" and buf.rows in ("aux_sorted", "route_blocks"):
                flags["output_aux"] = AUX_SORT_OPUS
            if buf.kind != "inter":
                continue
            flags["skip_inter_quant"] = buf.scales == "v2"
            first, last = choice.segment.covers
            if (
                first <= Op.GEMM1
                and last == Op.QUANT_INTER
                and buf.fmt is not None
                and buf.fmt.group == GROUP_1X32
            ):
                flags["fuse_quant"] = mx_token(buf.fmt.dtype)
    return flags


def _owned_kernel(raw):
    """The parsed kernel name of a tuned cell, or a decline reason (str)."""
    if not isinstance(raw, str):
        return f"kernel name {raw!r} is not a string"
    if raw != raw.strip():
        return f"kernel name {raw!r} has surrounding blanks"
    kernel = kernel_names.try_parse(raw)
    if raw and kernel is None:
        return f"unknown kernel name {raw!r}"
    return kernel


def _no_stage2(raw) -> bool:
    """A 1-stage row's kernelName2: empty, the literal "Null", or a blank cell (NaN)."""
    return raw in ("", "Null") or (isinstance(raw, float) and math.isnan(raw))


def select_row(problem, logs, found=None):
    """The row legacy `get_2stage_cfgs` checks: `_lookup_cfg`, then the stage2 FP8 row
    (AITER_FLYDSL_STAGE2_FP8=1 or AITER_MXFP4_INTERMEDIATE=1), then, for a padded MXFP4
    call without one, the FLAT/EMSORT 1-stage row tuned at the logical width. Appends
    the lines legacy logs. `found`: the key's `tuned_table.lookup`, if already looked
    up.
    """
    return _selected(problem, logs, found).cells


def _selected(problem, logs, found=None):
    """`select_row`'s row as the `tuned_table.Found` of the table it comes from."""
    if found is None:
        found = tuned_table.lookup(problem)
    if problem.extras.get("tuned_table") is not None:
        return found
    selected = found
    keys = problem.log_keys()
    activation = problem.activation.activation
    limit_tag = tuned_table.limit_tag(problem)
    if limit_tag:
        limited = tuned_table.limit_lookup(problem)
        if limited.cells is not None:
            selected = limited
        else:
            line = (
                f"[fused_moe] no row for {keys} with {limit_tag}; using default config"
            )
            logs.append((INFO, line))
    # FP8 wins when both are set, as in _flydsl_v2_stage2_wrapper.
    route_rows_switch = None
    if _flydsl_stage2_fp8_enabled():
        route_rows_switch = "AITER_FLYDSL_STAGE2_FP8=1"
    elif _mxfp4_intermediate_enabled():
        route_rows_switch = "AITER_MXFP4_INTERMEDIATE=1"
    if not limit_tag and route_rows_switch:
        fp8_cfg, fp8_tier = tuned_table.stage2_fp8(problem)
        # A row of a smaller token tier does not replace a row of this tier.
        if fp8_cfg is not None and (
            selected.cells is None or fp8_tier >= selected.tier
        ):
            line = (
                f"[fused_moe] {route_rows_switch}: using the stage2 FP8 row for "
                f"{keys}"
            )
            logs.append((INFO, line))
            selected = tuned_table.Found(cells=fp8_cfg, tier=fp8_tier, exact=True)
    if selected.cells is None and overrides.online_tune():
        online.tune(problem)
        selected = tuned_table.lookup(problem)
        if selected.cells is None:
            logs.append((WARNING, f"Fmoe tuning not support for {keys}"))
    pad = problem.layout.intermediate_pad
    if (
        selected.cells is None
        and pad
        and problem.quant_type == QuantType.per_1x32
        and problem.w1.dtype == dtypes.fp4x2
        and activation in (ActivationType.Silu, ActivationType.Gelu)
    ):
        logical = keys[4] - pad
        logical_cfg = tuned_table.exact_cells(problem, inter_dim=logical)
        if (
            logical_cfg is not None
            and logical_cfg.get("run_1stage") == 1
            and AsmMoeMode(int(logical_cfg.get("flat", 0)))
            in (AsmMoeMode.NO_SORT, AsmMoeMode.EMSORT)
        ):
            selected = tuned_table.Found(
                cells=logical_cfg, tier=problem.shape.m, exact=True
            )
            line = (
                f"[fused_moe] using the FLAT/EMSORT row tuned at inter_dim={logical} "
                f"for {keys} with intermediate_pad={pad}"
            )
            logs.append((INFO, line))
    return selected


# The gfx942 MXFP8 x MXFP4 SiTUv2 1-stage ASM kernel, which reads preshuffled weights.
_GFX942_MXFP8_ASM = "pertokenMXfp4Fp8_g1u1_novs_situv2"


def _gfx942_mxfp8_asm_unsupported(problem, row) -> str:
    """Why legacy `get_2stage_cfgs` discards a 1-stage row of the gfx942 MXFP8 x MXFP4
    ASM kernel (SiTUv2 only, no bias or stage-2 scatter input), or ""."""
    if not row.get("run_1stage", False) or _GFX942_MXFP8_ASM not in str(
        row.get("kernelName1", "")
    ):
        return ""
    activation = problem.activation.activation
    if activation != ActivationType.Situv2:
        return f"activation {activation}"
    if "bias1" in problem.features or "bias2" in problem.features:
        return "per-expert bias"
    if "scatter" in problem.features:
        return "stage2_scatter"
    return ""


def _situv2_asm_row(problem, row) -> bool:
    """`row` is a 1-stage SiTUv2 ASM row on MXFP4 weights, which legacy
    `get_2stage_cfgs` discards on preshuffled weights unless it names the gfx942 MXFP8
    kernel. Legacy raises for such a row on a mixed shuffle, a gate/up layout other
    than separated, or runtime betas where it keeps the row."""
    return bool(
        row.get("run_1stage", False)
        and str(row.get("kernelName1", "") or "").strip().startswith("_ZN5aiter")
        and problem.activation.activation == ActivationType.Situv2
        and problem.quant_type == QuantType.per_1x32
        and problem.w1.dtype == dtypes.fp4x2
    )


# The activations of the 1-stage ASM kernels; legacy discards other 1-stage rows.
_ASM_1STAGE_ACTIVATIONS = (
    ActivationType.Silu,
    ActivationType.Gelu,
    ActivationType.Situv2,
    ActivationType.Swiglu,
)


def _plain_asm_1stage_row(row) -> bool:
    """`row` names only an ASM 1-stage kernel (or none). Legacy checks any other
    1-stage row (Opus, FlyDSL, CK-Tile or whole-graph names) before its 1-stage
    activation, SwiGLU OAI and gfx942 MXFP8 discards, so those discards apply to plain
    rows only."""

    def family(cell):
        name = cell.strip() if isinstance(cell, str) else ""
        if not name:
            return None
        parsed = kernel_names.try_parse(name)
        return "unknown" if parsed is None else parsed.family

    return family(row.get("kernelName1", "")) in (None, kernel_names.ASM) and family(
        row.get("kernelName2", "")
    ) in (None, kernel_names.NULL)


def _swiglu_asm_row_unsupported(problem, row) -> str:
    """Why legacy `get_2stage_cfgs` discards 1-stage Swiglu `row` (the SwiGLU OAI FLAT
    ASM kernels: an explicit name, flat=1, no bias, separated GGUU weights),
    or ""."""
    if not row.get("run_1stage", False) or problem.activation.activation != (
        ActivationType.Swiglu
    ):
        return ""
    kernel1 = row.get("kernelName1", "")
    if not isinstance(kernel1, str):  # a blank cell reads as NaN
        kernel1 = ""
    try:
        flat = int(row.get("flat", AsmMoeMode.SORTED))
    except (TypeError, ValueError):
        flat = AsmMoeMode.SORTED
    if not kernel1.strip():
        return "empty kernelName1 (FLAT kernels need an explicit name)"
    if flat != AsmMoeMode.NO_SORT:
        return f"flat={row.get('flat')} (FLAT kernels need flat=1)"
    if "bias1" in problem.features or "bias2" in problem.features:
        return "per-expert bias"
    if problem.gate_mode != GateMode.SEPARATED:
        return f"gate mode {problem.gate_mode.value!r}"
    if problem.layout.gate_up_interleave:
        return "gate/up-interleaved (GUGU) weights"
    return ""


def _discards_post_reduction(problem, row) -> bool:
    """Legacy `get_2stage_cfgs` discards post-reduction `row` for this layout (not
    separated gate/up on fully shuffled weights). False for rows an earlier legacy
    check may discard or raise on instead (Opus or FlyDSL names)."""
    if row.get("flat", AsmMoeMode.SORTED) != AsmMoeMode.POST_REDUCE:
        return False
    names = (str(row.get(k, "") or "").strip() for k in ("kernelName1", "kernelName2"))
    if any(n.startswith(("opus_", "flydsl_")) for n in names):
        return False
    return (
        problem.gate_mode != GateMode.SEPARATED
        or problem.layout.gate_up_interleave is True
        or not problem.fully_shuffled
    )


def _runs_at_another_clamp(problem, segments, row) -> bool:
    """Tuned `row` names kernels that run `problem` with another clamp of its SiLU or
    Swiglu (none, or Swiglu's built-in 7.0), not with its own."""
    act = problem.activation
    if act.activation not in (ActivationType.Silu, ActivationType.Swiglu):
        return False
    for clamp in {None, SWIGLU_DEFAULT_LIMIT} - {act.swiglu_limit}:
        other = replace(problem, activation=replace(act, swiglu_limit=clamp))
        if not isinstance(
            match_row(other, feasible_plans(other, segments)[0], row), str
        ):
            return True
    return False


# `match_row`'s reasons for a 1-stage or 2-stage row whose kernels no segment runs.
_UNOWNED_ROW = ("no segment runs 1-stage ", "no segments run kernelName1=")


def _unowned_row_checker(segments, matched):
    """The segment of `segments` that checks a tuned row whose kernels none of them
    runs (`Segment.check_unowned_row`), where `matched` (`match_row`'s) is such a row;
    else None."""
    if not isinstance(matched, str) or not matched.startswith(_UNOWNED_ROW):
        return None
    return next((s for s in segments if s.checks_unowned_rows), None)


def match_row(problem, plans, row):
    """The plan structure that runs tuned `row` for `problem`, or a decline reason
    (str). Where several 2-stage structures run it, the one with the fewest segments:
    a row naming a fused kernel asks for the fused path, and its unfused fallback runs
    the row where the call cannot run the fused one. A 1-stage row runs on the sort
    of its `flat` mode: `sort.flat` without a host sort, `sort.post_reduce` for the
    post-reduction kernels, else `sort`."""
    k1 = _owned_kernel(row.get("kernelName1", ""))
    if isinstance(k1, str):
        return k1
    if row.get("run_1stage", False):
        if k1 is None or not _plain_asm_1stage_row(row):
            return (
                f"1-stage row with kernelName1={k1}, "
                f"kernelName2={row.get('kernelName2', '')!r}"
            )
        try:
            mode = AsmMoeMode(int(row.get("flat", AsmMoeMode.SORTED)))
        except (TypeError, ValueError):  # legacy raises on the cell
            return f"1-stage row with flat={row.get('flat')!r}"
        try:
            int(row.get("xbf16", 0))
        except (TypeError, ValueError):  # legacy raises on the cell
            return f"1-stage row with xbf16={row.get('xbf16')!r}"
        flat = not mode.requires_host_sort
        post_reduce = mode is AsmMoeMode.POST_REDUCE
        for structure in plans:
            one_stage = _one_stage(structure)
            if (
                one_stage is not None
                and one_stage.owns(k1)
                and getattr(structure[0], "flat", False) == flat
                and getattr(structure[0], "post_reduce", False) == post_reduce
            ):
                return structure
        sort = " (FLAT)" if flat else " (post-reduction)" if post_reduce else ""
        return f"no segment runs 1-stage {k1}{sort}"
    k2 = _owned_kernel(row.get("kernelName2", ""))
    if isinstance(k2, str):
        return k2
    runs = []
    for structure in plans:
        gemm1 = [s for s in structure if _stage1(s)]
        gemm2 = [s for s in structure if s.covers[0] == Op.GEMM2]
        if (
            gemm1
            and gemm2
            and gemm1[0].owns(k1)
            and gemm2[0].owns(k2)
            and all(s.fits_row(problem, row) for s in structure)
        ):
            runs.append(structure)
    if runs:
        return min(runs, key=len)
    return f"no segments run kernelName1={k1}, kernelName2={k2}"


def _row_values(row, kernel_name1=None):
    """`(nt, run_1stage, xbf16, flat)` of tuned `row`, read as legacy reads them;
    `kernel_name1`: the 1-stage kernel run in place of the row's (retargeted)."""
    nt = False
    if "nt" in row:
        try:
            nt = bool(int(float(row["nt"])))
        except (TypeError, ValueError):
            pass  # blank or malformed column: keep the pre-column behaviour
    run_1stage = row.get("run_1stage", False)
    if kernel_name1 is None:
        kernel_name1 = row["kernelName1"]
    if "xbf16" in row:
        xbf16 = run_1stage and bool(int(row["xbf16"]))
    else:
        xbf16 = run_1stage and "blockscaleBf16" in str(kernel_name1)
    if "flat" in row and run_1stage:
        flat = AsmMoeMode(int(row["flat"]))
    else:
        flat = AsmMoeMode.SORTED
    return nt, run_1stage, xbf16, flat


def _stage1(segment):
    """Whether `segment` is a stage 1: it covers GEMM1 but not GEMM2."""
    first, last = segment.covers
    return first <= Op.GEMM1 <= last < Op.GEMM2


def _whole_graph_stage(structure):
    """The stage 1 of a 2-stage `structure` legacy runs as one whole graph
    (`Segment.legacy_whole_graph`), or None."""
    return next(
        (s for s in structure if s.legacy_whole_graph and _stage1(s)),
        None,
    )


def legacy_whole_graph(plan, metadata) -> bool:
    """Legacy runs `plan` (lowered to `metadata`) as one whole-graph implementation,
    which no lookup after the sort, fused decode sort or staged stage 2 follows: a
    whole-graph segment's (`MOEMetadata.full_impl`), or one of segments that say so
    (`Segment.legacy_whole_graph`)."""
    return metadata.full_impl is not None or any(
        c.segment.legacy_whole_graph for c in plan.segments
    )


def _one_stage(structure):
    """The segment of `structure` that runs both GEMMs in one launch, or None."""
    if len(structure) == 1:
        return None
    return next(
        (s for s in structure if s.covers[0] <= Op.GEMM1 and s.covers[1] >= Op.GEMM2),
        None,
    )


def _one_stage_plan(
    problem,
    structure,
    source,
    kernelName1,
    block_m,
    ksplit,
    xbf16,
    run_1stage=True,
    flat=AsmMoeMode.SORTED,
):
    """The plan and the legacy `fused_moe_1stage` metadata of a 1-stage structure,
    or the reason (str) its chosen kernels disagree (`plan_mismatch`).
    `run_1stage`: the tuned row's value as legacy passes it on."""
    one_stage = _one_stage(structure)
    params = Params(kernel=kernelName1, xbf16=xbf16, flat=flat)
    choices = tuple(
        SegmentChoice(segment, params if segment is one_stage else Params())
        for segment in structure
    )
    plan = _plan(problem, choices, source, Params(block_m=block_m, ksplit=ksplit))
    reason = plan_mismatch(problem, plan)
    if reason is not None:
        return reason
    metadata = MOEMetadata(
        one_stage.build(problem, params),
        None,
        block_m,
        ksplit,
        run_1stage,
        flat=flat,
    )
    return plan, metadata


def _two_stage_plan(
    problem,
    structure,
    source,
    kernelName1,
    kernelName2,
    block_m,
    ksplit,
    nt,
    run_1stage,
    options,
    row,
):
    """The plan and its metadata, or the reason (str) its chosen kernels disagree
    (`plan_mismatch`). `row`: the tuned row the plan runs, None for a default."""
    gemm1 = next(s for s in structure if _stage1(s))
    is_asm = kernel_names.ASM in gemm1.prefixes
    if is_asm:
        block_m = stage2_block_m(block_m)
    choices = []
    for segment in structure:
        if segment is gemm1:
            params = Params(
                options, kernel=kernelName1, kernel2=kernelName2, ksplit=ksplit, nt=nt
            )
        elif segment.covers[0] == Op.GEMM2:
            params = Params(kernel=kernelName2, kernel1=kernelName1, nt=nt)
        else:
            params = Params()
        if row is not None:
            params = params.replace(**segment.row_params(problem, row))
        choices.append(SegmentChoice(segment, params))
    fields = {}
    for choice in choices:
        fields.update(choice.segment.metadata_fields(problem, choice.params))
    block_m = fields.pop("block_m", block_m)
    ksplit = fields.pop("ksplit", ksplit)
    plan = _plan(
        problem, tuple(choices), source, Params(block_m=block_m, ksplit=ksplit)
    )
    reason = plan_mismatch(problem, plan)
    if reason is not None:
        return reason
    derived = fields.keys() & {"fuse_quant", "skip_inter_quant", "output_aux"}
    assert not derived, f"metadata_fields sets {sorted(derived)}, which boundaries set"
    fields.update(boundary_flags(plan))
    stage1 = plan.covering(Op.GEMM1)
    stage2 = plan.starting(Op.GEMM2)
    metadata = MOEMetadata(
        stage1.segment.build(problem, stage1.params),
        stage2.segment.build(problem, stage2.params),
        block_m,
        ksplit if is_asm else int(ksplit),
        run_1stage,
        **fields,
    )
    return plan, metadata


def _bypassed_row_route(cfg, structure) -> dict:
    """The route bucket fields legacy adds to a plan it builds without tuned row `cfg`
    (AITER_BYPASS_TUNE_CONFIG keeps the row past its checks) when the row names an Opus
    a8w4 stage 2: to its 1-stage, CK and ASM plans, not to the others (CK-Tile, the
    FlyDSL heuristic)."""
    if not _opus_a8w4.is_opus_a8w4_stage2_kernel(cfg.get("kernelName2", "")):
        return {}
    gemm1 = next((s for s in structure if _stage1(s)), None)
    if _one_stage(structure) is None and not (
        gemm1 is not None
        and {kernel_names.CK2STAGES, kernel_names.ASM} & set(gemm1.prefixes)
    ):
        return {}
    return _opus_a8w4.route_bucket_metadata(cfg)


def _require_shuffled_ck_fp8(problem, logs, explain, emit):
    """Raise as the legacy code does, after the lines it has logged by then."""
    try:
        _require_shuffled_gfx950_fp8(
            problem.arch, problem.w1.dtype, problem.quant_type, problem.fully_shuffled
        )
    except RuntimeError:
        if emit:
            Resolution(None, logs=tuple(logs), explain=tuple(explain or ())).emit()
        raise


# The keys of a stage 1's default params the resolver places itself; the rest are the
# stage 1's options.
_PLAN_DEFAULTS = frozenset({"kernel", "block_m", "ksplit", "nt"})


def _default_params(problem, structure) -> dict:
    """`{segment: default_params}` of a ranked structure; raises where one has none."""
    defaults = {segment: segment.default_params(problem) for segment in structure}
    missing = [segment.name for segment, params in defaults.items() if params is None]
    if missing:
        raise ValueError(f"{', '.join(missing)}: no default params for {problem}")
    return defaults


def resolve(
    problem, segments, emit_on_raise=True, *, row=None, cells=None
) -> Resolution:
    """The plan for `problem`, with the legacy log lines to emit.

    Where legacy raises, this emits the lines legacy logged before raising (unless
    `emit_on_raise` is False) and raises the same error. `row`: the tuned row to read
    in place of the tuned tables, with no env override of tuned rows applied. `cells`:
    a legacy comm_fused row's cells, read as the key's tuned row.
    """
    return _resolve(problem, segments, emit_on_raise, row, cells, None)


def default_plan(problem, segments, structure) -> Resolution:
    """What `resolve` runs for `problem` without a tuned row if the default ranking
    picked `structure` (segment names, one of `feasible_plans`): its default params.
    Declined where `resolve` declines without a tuned row whatever the ranking (a
    dedicated table, FHMoE: no default ranking), where it is not feasible, or where a
    segment has no default params."""
    return _resolve(problem, segments, True, None, None, tuple(structure))


def _resolve(
    problem, segments, emit_on_raise, row, cells, default_structure
) -> Resolution:
    explain = [] if overrides.explain() else None

    def note(line):
        if explain is not None:
            explain.append(line)

    note(f"problem: {problem}")
    plans, rejected = feasible_plans(problem, segments)
    note(f"feasible structures ({len(plans)}):")
    for i, structure in enumerate(plans, 1):
        note(f"   S{i} {_plan_name(structure)}")
    if rejected:
        note("rejected: " + "; ".join(f"{k} ({v})" for k, v in rejected.items()))

    file_logs = []

    def declined(reason):
        note(f"declined: {reason}; the legacy code runs this call")
        return Resolution(
            None, logs=tuple(file_logs), declined=reason, explain=tuple(explain or ())
        )

    if not plans:
        return declined("no feasible plan")
    keys = problem.log_keys()
    # Legacy runs these before its dispatch, so it reads no tuned row for the call
    # and ranks nothing.
    ahead = next(
        (_names(s) for s in plans if len(s) == 1 and s[0].ahead_of_dispatch), None
    )
    requested = default_structure is not None
    if not requested:
        default_structure = ahead
    if row is not None or default_structure is not None:
        found = None
    elif cells is None:
        found = tuned_table.lookup(problem)
    else:
        found = tuned_table.Found(cells=dict(cells), tier=problem.shape.m, exact=True)
    # The tuner tunes no clamped call: its rows of the key are for the unclamped one.
    chosen = (
        ()
        if found is None or overrides.bypass_tuned() or tuned_table.limit_tag(problem)
        else found.tuner
    )
    for names, candidates in chosen:
        structure = next((s for s in plans if _names(s) == names), None)
        built = (
            build(problem, structure, candidates)
            if structure is not None
            else Resolution(None, declined="the structure is not feasible here")
        )
        if built.plan is not None:
            note(f"tuned plan: selected {built.plan.describe()}")
            message = f"[fused_moe] moev2 tuned plan {_plan_name(structure)} for {keys}"
            return Resolution(
                built.plan,
                built.metadata,
                (*file_logs, (INFO, message)),
                explain=tuple(explain or ()),
            )
        name = STRUCTURE_SEPARATOR.join(names)
        message = f"[fused_moe] moev2 tuned plan {name} for {keys} not used"
        file_logs.append((WARNING, f"{message}: {built.declined}"))
    for _, message in file_logs:
        note(message)
    logs = list(file_logs)
    if default_structure is not None:
        cfg = selected = None
    elif row is None:
        selected = _selected(problem, logs, found)
        cfg = selected.cells
    else:
        # A tuner's row is keyed on the call's activation.
        cfg = dict(row)
        selected = tuned_table.Found(cells=cfg, tier=problem.shape.m, exact=True)
    if selected is not None and selected.pad:
        keys += (selected.pad,)
    if cfg is None:
        note(f"tuned lookup: miss (tier {problem.shape.m})")
        matched = None
    else:
        note(
            f"tuned lookup: kernelName1={cfg.get('kernelName1')!r} "
            f"kernelName2={cfg.get('kernelName2')!r}"
        )
        situv2_asm = _situv2_asm_row(problem, cfg)
        if (
            situv2_asm
            and problem.any_shuffled
            and (
                not problem.fully_shuffled
                or problem.gate_mode != GateMode.SEPARATED
                or problem.layout.gate_up_interleave is True
            )
        ):
            return declined("1-stage SiTUv2 ASM row legacy raises on")
        if (
            situv2_asm
            and problem.any_shuffled
            and _GFX942_MXFP8_ASM not in str(cfg.get("kernelName1", "") or "")
        ):
            if problem.extras.get("tuned_table") is not None:
                # Legacy raises for a dedicated table without a usable row.
                return declined(
                    "1-stage SiTUv2 ASM row discarded for a dedicated table"
                )
            warning = (
                "[fused_moe] discarding 1-stage SiTUv2 ASM config for preshuffled "
                "MXFP4 weights; using the two-stage layout-compatible path"
            )
            logs.append((WARNING, warning))
            note(f"tuned row discarded: {warning}")
            cfg = None
        elif situv2_asm and (
            problem.activation.situ_beta != DEFAULT_SITUV2_BETA
            or problem.activation.situ_linear_beta != DEFAULT_SITUV2_LINEAR_BETA
        ):
            return declined("1-stage SiTUv2 ASM row with runtime betas (legacy raises)")
        elif _discards_post_reduction(problem, cfg):
            if problem.extras.get("tuned_table") is not None:
                # Legacy raises for a dedicated table.
                return declined("post-reduction row for an incompatible layout")
            warning = (
                "[fused_moe] discarding post-reduction config for incompatible "
                "weight layout; using default heuristics"
            )
            logs.append((WARNING, warning))
            note(f"tuned row discarded: {warning}")
            cfg = None
        activation = problem.activation.activation
        plain_1stage = (
            cfg is not None
            and cfg.get("run_1stage", False)
            and _plain_asm_1stage_row(cfg)
        )
        # A dedicated table (FHMoE) declines where legacy discards these rows too and
        # runs the default heuristics; the shipped FHMoE table has no 1-stage rows.
        if plain_1stage and activation not in _ASM_1STAGE_ACTIVATIONS:
            if problem.extras.get("tuned_table") is not None:
                return declined("1-stage row discarded for a dedicated table")
            warning = (
                f"[fused_moe] discarding 1-stage tuned config for unsupported "
                f"activation {activation}; using default heuristics"
            )
            logs.append((WARNING, warning))
            note(f"tuned row discarded: {warning}")
            cfg = None
        swiglu_unsupported = (
            plain_1stage
            and cfg is not None
            and _swiglu_asm_row_unsupported(problem, cfg)
        )
        if swiglu_unsupported:
            if problem.extras.get("tuned_table") is not None:
                return declined("1-stage row discarded for a dedicated table")
            warning = (
                f"[fused_moe] discarding SwiGLU OAI 1-stage asm config for {keys}: "
                f"unsupported {swiglu_unsupported}; using default heuristics"
            )
            logs.append((WARNING, warning))
            note(f"tuned row discarded: {warning}")
            cfg = None
        mxfp8_unsupported = (
            plain_1stage
            and cfg is not None
            and _gfx942_mxfp8_asm_unsupported(problem, cfg)
        )
        if mxfp8_unsupported:
            if problem.extras.get("tuned_table") is not None:
                return declined("1-stage row discarded for a dedicated table")
            warning = (
                f"[fused_moe] discarding gfx942 MXFP8 x MXFP4 1-stage asm config "
                f"for {keys}: unsupported {mxfp8_unsupported}; using default heuristics"
            )
            logs.append((WARNING, warning))
            note(f"tuned row discarded: {warning}")
            cfg = None
        matched = None
        if cfg is not None:
            matched = match_row(problem, plans, cfg)
            checker = _unowned_row_checker(segments, matched)
            if checker is not None:
                rejection = checker.check_unowned_row(problem, cfg)
                if isinstance(rejection, str):
                    return declined(rejection)
                if rejection is not None:
                    logs.append((WARNING, rejection.warning))
                    note(f"tuned row discarded: {rejection.warning}")
                    cfg = None
                elif row is not None or not overrides.bypass_tuned():
                    return declined(matched)
                else:
                    note(f"tuned row bypassed: {matched}")
                matched = None
            elif isinstance(matched, str):
                if not _runs_at_another_clamp(problem, segments, cfg):
                    return declined(matched)
                clamp = problem.activation.swiglu_limit
                warning = (
                    f"[fused_moe] discarding tuned config {cfg.get('kernelName1')!r} "
                    f"for {keys}: its kernels cannot run {problem.activation.kind} "
                    f"{'unclamped' if clamp is None else f'clamped at {clamp:g}'}; "
                    "using default heuristics"
                )
                logs.append((WARNING, warning))
                note(f"tuned row discarded: {warning}")
                cfg = matched = None
    bypass_tuned_config = row is None and overrides.bypass_tuned()
    blockscale_pair = None
    # Legacy runs a CK block-scale pair it falls back to as a tuned row, past the
    # row checks.
    fallback = False
    if cfg is not None and not bypass_tuned_config:
        chosen, blockscale_pair = gfx942_blockscale(problem, cfg, logs, selected)
        if chosen is None:
            note(f"tuned row discarded: {logs[-1][1]}")
            matched = None
        elif chosen is not cfg:
            matched = match_row(problem, plans, chosen)
            if isinstance(matched, str):
                return declined(matched)
            fallback = _whole_graph_stage(matched) is None
            if fallback:
                note(f"tuned row discarded: {logs[-1][1]}")
        cfg = chosen
        staged = (
            None if cfg is None else staged_blockscale(problem, cfg, blockscale_pair)
        )
        if staged is not None:
            # Legacy runs the pair through the row checks that follow.
            rejection, cfg = staged
            logs.append((WARNING, rejection.warning))
            note(f"tuned row discarded: {rejection.warning}")
            blockscale_pair = None
            matched = None if cfg is None else match_row(problem, plans, cfg)
            if isinstance(matched, str):
                return declined(matched)
    whole = None if matched is None else _whole_graph_stage(matched)
    if whole is not None and not bypass_tuned_config:
        rejection = whole.check_row(
            problem,
            cfg,
            fallback=blockscale_pair,
            exact=selected.exact,
            keys=keys,
        )
        if rejection is None:
            staged = staged_fallback(problem, cfg, selected, keys)
            if staged is not None:
                rejection, blockscale_pair = staged
        if rejection is not None:
            if rejection.warning is not None:
                logs.append((WARNING, rejection.warning))
            note(f"tuned row discarded: {rejection.warning or 'expert_mask'}")
            cfg, matched, whole, fallback = blockscale_pair, None, None, True
            if cfg is not None:
                matched = match_row(problem, plans, cfg)
                if isinstance(matched, str):
                    return declined(matched)
    if matched is not None and len(matched) > 1 and whole is None:
        reason = next(
            filter(None, (s.declines_row(problem, cfg) for s in matched)), None
        )
        if reason is not None:
            return declined(reason)
        rejection = (
            None
            if fallback
            else next(filter(None, (s.check_row(problem, cfg) for s in matched)), None)
        )
        if rejection is not None:
            logs.append((WARNING, rejection.warning))
            note(f"tuned row discarded: {rejection.warning}")
            cfg = None
            matched = None
    if problem.extras.get("tuned_table") is not None and (
        cfg is None or bypass_tuned_config
    ):
        # Legacy raises: a dedicated table (FHMoE) runs its exact rows only.
        return declined("no exact row in the dedicated table")
    s = problem.shape
    q_type = problem.quant_type
    if cfg is None or bypass_tuned_config:
        if default_structure is not None:
            region = "requested" if requested else "ahead of the dispatch"
            structure = next((s for s in plans if _names(s) == default_structure), None)
            if structure is None:
                return declined("the structure is not feasible here")
            try:
                defaults = _default_params(problem, structure)
            except ValueError as error:
                return declined(str(error))
        else:
            best = ranking.best(
                problem, ranking.rankable(plans), tuned_row=cfg is not None
            )
            if best is None:
                return declined("no default ranking entry applies")
            region, structure, legacy = best
            if legacy is not None:
                return declined(f"ranking {region}: {legacy} is not ported")
            if structure is None:
                return declined(f"ranking {region}: no listed structure is feasible")
            try:
                defaults = _default_params(problem, structure)
            except ValueError as error:
                return declined(f"ranking {region}: {error}")
        if len(structure) == 1:
            # Legacy returns its default whole graph before the "run_1stage" line, and
            # logs nothing for the one it runs ahead of its lookup.
            whole = defaults[structure[0]]
            if not structure[0].ahead_of_dispatch:
                logs.append((INFO, f"[fused_moe] using {whole.kernel!r} for {keys}"))
            note(f"ranking: {_plan_name(structure)} ({region})")
            plan = MoePlan(
                (SegmentChoice(structure[0], whole),),
                "override" if cfg is not None else "default",
                Params(block_m=whole.block_m, ksplit=whole.ksplit),
            )
            note(f"selected {plan.describe()}")
            metadata = MOEMetadata(
                None, None, whole.block_m, whole.ksplit, full_impl=whole.impl
            )
            return Resolution(plan, metadata, tuple(logs), explain=tuple(explain or ()))
        kernelName2 = ""
        one_stage = _one_stage(structure)
        run_1stage = one_stage is not None
        if run_1stage:
            first = defaults[one_stage]
            kernelName1, block_m, ksplit = first.kernel, first.block_m, first.ksplit
            run_1stage_xbf16, flat = first.xbf16, first.flat
        else:
            # Legacy logs its generic 2-stage heuristic whatever branch runs; the
            # stages' `default_params` replace it below.
            kernelName1 = ""
            run_1stage_xbf16, flat = False, AsmMoeMode.SORTED
            dims = (q_type, s.m, s.topk, s.experts, s.inter_dim, s.model_dim)
            block_m, ksplit = default_block_m(*dims), default_ksplit(*dims)
        use_non_temporal_load = use_nt(s.m, s.topk, s.experts)
        if _whole_graph_stage(structure) is None:
            # Legacy returns a whole graph before this line.
            line = (
                f"run_1stage = {run_1stage}, xbf16 = {run_1stage_xbf16}, "
                f"ksplit = {ksplit} q_type = {q_type} block_m = {block_m} "
                f"use_nt = {use_non_temporal_load}, "
                f"estimated_m_per_expert = {s.m * s.topk // s.experts}"
            )
            logs.append((INFO, line))
        source = "override" if cfg is not None else "default"
        note(f"ranking: {_plan_name(structure)} ({region})")
    else:
        structure = matched
        tuned_names = (
            str(cfg.get("kernelName1", "") or ""),
            str(cfg.get("kernelName2", "") or ""),
        )
        if not cfg.get("run_1stage", False) and any(
            "moe_ck2stages" in name for name in tuned_names
        ):
            _require_shuffled_ck_fp8(problem, logs, explain, emit_on_raise)
        block_m = cfg["block_m"]
        nt_override = overrides.nt_override() if row is None else -1
        ksplit = 0 if row is None and overrides.ksplit_disabled() else cfg["ksplit"]
        kernelName1 = cfg["kernelName1"]
        kernelName2 = cfg["kernelName2"]
        run_1stage = cfg.get("run_1stage", False)
        if run_1stage:
            activation = problem.activation.activation
            retargeted = _retarget_asm_activation(kernelName1, activation)
            if retargeted != kernelName1:
                message = (
                    f"[fused_moe] 1-stage kernel {kernelName1!r} is for a "
                    f"different activation; using {retargeted!r} for {activation}"
                )
                logs.append((INFO, message))
                kernelName1 = retargeted
        row_nt, _, run_1stage_xbf16, flat = _row_values(cfg, kernelName1)
        use_non_temporal_load = bool(nt_override) if nt_override != -1 else row_nt
        if not problem.any_shuffled and not run_1stage:
            message = (
                f"[fused_moe] tuned config found for {keys} but is_shuffled=False. "
                "Tuned kernels are optimized for preshuffled weights (preshuffle_on). "
                "Running with preshuffle_off may produce incorrect results."
            )
            logs.append((WARNING, message))
        source = "tuned"
    if run_1stage:
        tag = f"({kernelName1=}, {kernelName2=})"
        xbf16 = " xbf16" if run_1stage_xbf16 else ""
        logs.append(
            (
                INFO,
                f"[fused_moe] using 1stage{xbf16} {'default' if cfg is None else tag} for {keys} ",
            )
        )
        built = _one_stage_plan(
            problem,
            structure,
            source,
            kernelName1,
            block_m,
            ksplit,
            run_1stage_xbf16,
            run_1stage,
            flat,
        )
        if isinstance(built, str):
            return declined(f"the chosen kernels disagree: {built}")
        plan, metadata = built
        if source == "override":
            metadata = replace(metadata, **_bypassed_row_route(cfg, structure))
        note(f"selected {plan.describe()}")
        return Resolution(plan, metadata, tuple(logs), explain=tuple(explain or ()))
    gemm1 = next(s for s in structure if _stage1(s))
    gemm2 = next(s for s in structure if s.covers[0] == Op.GEMM2)
    whole = _whole_graph_stage(structure)
    kernelName2 = gemm2.stage2_kernel(problem, kernelName1, kernelName2)
    if whole is None:
        tag = f"({kernelName1=}, {kernelName2=})"
        using = "default" if cfg is None else tag
        logs.append((INFO, f"[fused_moe] using 2stage {using} for {keys} "))
    names = [s.name for s in structure]
    if "ck.gemm1" in names and "ck.gemm2" in names:
        _require_shuffled_ck_fp8(problem, logs, explain, emit_on_raise)
    options = NO_OPTIONS
    if source != "tuned":
        first, second = defaults[gemm1], defaults[gemm2]
        kernelName1, kernelName2 = first.kernel, second.kernel
        block_m, ksplit, use_non_temporal_load = first.block_m, first.ksplit, first.nt
        options = Params({k: v for k, v in first.items() if k not in _PLAN_DEFAULTS})
        warning = gemm1.default_warning(problem)
        if warning is not None:
            logs.append((WARNING, warning))
    if whole is not None:
        label = whole.legacy_label(kernelName1, kernelName2)
        logs.append((INFO, f"[fused_moe] using {label!r} for {keys}"))
    built = _two_stage_plan(
        problem,
        structure,
        source,
        kernelName1,
        kernelName2,
        block_m,
        ksplit,
        use_non_temporal_load,
        run_1stage,
        options,
        cfg if source == "tuned" else None,
    )
    if isinstance(built, str):
        return declined(f"the chosen kernels disagree: {built}")
    plan, metadata = built
    if source == "override":
        metadata = replace(metadata, **_bypassed_row_route(cfg, structure))
    note(f"selected {plan.describe()}")
    return Resolution(plan, metadata, tuple(logs), explain=tuple(explain or ()))


def _with_fused_decode_fp8(problem, plan, metadata):
    """`plan` with `sort.quant_a1_fp8` in place of `sort` and `quant.a1`, as legacy's
    `fused_decode_fp8_route` and `_is_fused_decode_sort_quant_fp8_enabled` decide for a
    `per_1x128` call (its one caller, `for_call`, tests the quant type); `plan`
    unchanged where that gate fails."""
    if (
        plan is None
        or metadata.run_1stage
        or legacy_whole_graph(plan, metadata)
        or metadata.output_aux
        or not problem.call.decode_inputs_fp8
    ):
        return plan
    block_m = problem.extras.get("block_size_M", metadata.block_m)
    if block_m is None or not fused_decode_fp8_route(
        problem.shape.experts,
        problem.shape.topk,
        problem.shape.model_dim,
        int(block_m),
        problem.arch,
    ):
        return plan
    if not fused_decode_fp8_config(
        q_dtype_a=problem.act_in.dtype,
        q_dtype_w=problem.w1.dtype,
        has_a1_scale="a1_scale" in problem.features,
        is_ep=problem.is_ep,
        run_1stage=metadata.run_1stage,
        stage1_is_ck=getattr(metadata.stage1, "func", metadata.stage1) is ck_moe_stage1,
        hidden_pad=problem.layout.hidden_pad,
        ksplit=metadata.ksplit,
        arch=problem.arch,
    ):
        return plan
    return _fuse_sort_and_quant(problem, plan, SORT_QUANT_A1_FP8)


def _fuse_sort_and_quant(problem, plan, segment):
    """`plan` with the fused decode sort `segment` in place of its leading `sort` and
    `quant.a1`."""
    names = tuple(c.segment.name for c in plan.segments[:2])
    if names != ("sort", "quant.a1"):
        raise AssertionError(f"{segment.name} replaces {names}")
    segments = (SegmentChoice(segment, Params()), *plan.segments[2:])
    boundaries, sides = _handed_on(problem, segments, plan.params)
    return replace(plan, segments=segments, boundaries=boundaries, side_outputs=sides)


def for_call(problem, resolution):
    """The plan of `resolution` (of `problem` with the call facts its segments'
    capabilities name, `LocalDispatch.call_plan`) as a 2-stage call of `problem` runs
    it: what legacy's `_fused_moe_impl` decides on every call, from `problem.call` and
    the plan. For a `per_1x32` call:

    - Plan parameter `route_reduce`: stage 2 writes a row per route and reduces them
      (its kernel's mode, AITER_FLYDSL_FORCE_REDUCE, AITER_FLYDSL_STAGE2_FP8, or an
      output over 4 GiB), so the sort hands it no zeroed output to accumulate into.
    - Plan parameter `local_topk_ids`: the sort also writes the topk ids local to the
      rank, which a split-K stage 1 with bias reads under expert parallelism.
    - `sort.quant_a1` (the MXFP4 fused decode sort) in place of `sort` and `quant.a1`
      where its gate passes.

    For a `per_1x128` call, `sort.quant_a1_fp8` (the fp8 per-1x128 fused decode sort)
    in place of `sort` and `quant.a1` where its gate passes (`_with_fused_decode_fp8`).

    Other plans are returned unchanged."""
    plan, metadata = resolution.plan, resolution.metadata
    if problem.quant_type == QuantType.per_1x128:
        return _with_fused_decode_fp8(problem, plan, metadata)
    if (
        problem.quant_type != QuantType.per_1x32
        or metadata.run_1stage
        or legacy_whole_graph(plan, metadata)
    ):
        return plan
    facts = problem.call
    stage1 = getattr(metadata.stage1, "func", metadata.stage1)
    route_reduce = _stage2_runtime_uses_route_reduce(
        metadata.stage2,
        None,
        None,
        force_reduce=facts.force_reduce,
        stage2_fp8=facts.stage2_fp8,
        requires_reduce=facts.out_over_4gib,
    )
    local_topk_ids = (
        _needs_swiglu_bias_support(problem.out_dtype, problem.quant_type)
        and metadata.has_bias
        and metadata.ksplit > 1
        and stage1 in (_flydsl_stage1_wrapper, cktile_moe_stage1)
        and problem.is_ep
    )
    plan = replace(
        plan,
        params=plan.params.replace(
            route_reduce=route_reduce, local_topk_ids=local_topk_ids
        ),
    )
    block_m = problem.extras.get("block_size_M", metadata.block_m)
    if not (
        facts.decode_inputs
        and not metadata.output_aux
        and fused_decode_config(
            global_experts=problem.shape.experts,
            topk=problem.shape.topk,
            block_m=None if block_m is None else int(block_m),
            quant_type=problem.quant_type,
            q_dtype_a=problem.act_in.dtype,
            q_dtype_w=problem.w1.dtype,
            activation=problem.activation.kind,
            is_g1u1=problem.is_g1u1,
            is_ep=problem.is_ep,
            need_local_topk_ids=local_topk_ids,
            run_1stage=metadata.run_1stage,
            stage1_is_flydsl=stage1 is _flydsl_stage1_wrapper,
            hidden_pad=problem.layout.hidden_pad,
            ksplit=metadata.ksplit,
        )
    ):
        return plan
    return _fuse_sort_and_quant(problem, plan, SORT_QUANT_A1)


# The `param_space` fields a candidate may set; each is a tuned-row column.
_CANDIDATE_FIELDS = frozenset({"kernel", "block_m", "ksplit", "nt", "xbf16", "flat"})


def tunable(segment) -> bool:
    """Whether `segment` runs a named kernel, chosen from its `param_space`."""
    return bool(segment.prefixes)


def candidate_row(structure, candidates) -> dict:
    """The tuned row naming `candidates`, `{segment name: Params}` with one
    `param_space` entry per tunable segment of `structure`: the columns dispatch reads.
    Raises where the candidates disagree on a shared column or set a field no column
    holds."""
    chosen = {s.name: candidates.get(s.name) for s in structure if tunable(s)}
    missing = sorted(name for name, c in chosen.items() if c is None)
    extra = sorted(candidates.keys() - chosen.keys())
    if missing or extra:
        raise ValueError(f"candidates missing for {missing}, not tunable: {extra}")
    unknown = sorted({f for c in chosen.values() for f in c} - _CANDIDATE_FIELDS)
    if unknown:
        raise ValueError(f"candidate fields with no tuned-row column: {unknown}")

    def shared(field, default):
        values = {c[field] for c in chosen.values() if field in c}
        if len(values) > 1:
            raise ValueError(f"the candidates disagree on {field}: {sorted(values)}")
        return next(iter(values), default)

    one_stage = len(structure) == 1 or _one_stage(structure) is not None
    if one_stage:
        (only,) = chosen.values()
        kernel1, kernel2 = only.kernel, ""
    else:
        kernel1 = chosen[next(s for s in structure if _stage1(s)).name].kernel
        gemm2 = next(s for s in structure if s.covers[0] == Op.GEMM2)
        kernel2 = chosen[gemm2.name].kernel
    return {
        "kernelName1": kernel1,
        "kernelName2": kernel2,
        "block_m": int(shared("block_m", BLOCK_SIZE_M)),
        "ksplit": int(shared("ksplit", 0)),
        "nt": int(bool(shared("nt", False))),
        "run_1stage": int(_one_stage(structure) is not None),
        "xbf16": int(bool(shared("xbf16", False))),
        "flat": int(shared("flat", 0)),
    }


def build(problem, structure, candidates) -> Resolution:
    """What dispatch runs for the tuned row naming `candidates` (`candidate_row`) on
    `structure`, one of `feasible_plans(problem, ...)`: `resolve` reading that row,
    with no env override of tuned rows applied, on `structure`'s segments only.
    Declined with the reason where dispatch would not run the row as tuned there: it
    declines, discards or raises on the row, no segment of `structure` runs a named
    kernel (a 1-stage kernel on the sort of the other `flat`), or its tunable segments
    do not run their candidate."""
    row = candidate_row(structure, candidates)

    def declined(reason):
        return Resolution(None, declined=reason)

    try:
        res = resolve(problem, structure, emit_on_raise=False, row=row)
    except RuntimeError as error:
        return declined(f"legacy raises: {error}")
    except ValueError as error:
        return declined(f"dispatch raises: {error}")
    if res.plan is None:
        return declined(res.declined)
    if res.plan.source != "tuned":
        warnings = [line for level, line in res.logs if level == WARNING]
        return declined(f"discarded: {warnings[0] if warnings else res.plan.source}")
    for choice in res.plan.segments:
        if not tunable(choice.segment):
            continue
        params = Params(res.plan.params, **choice.params)
        reason = choice.segment.params_reason(problem, params)
        if reason is not None:
            return declined(f"{choice.segment.name} runs no candidate: {reason}")
    return Resolution(res.plan, res.metadata)
