# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Coverage of the v2 dispatch: what the paths take against what their segments run.

Over a set of problems (in CI, the snapshot key grid on every arch:
tests/moe_dispatch/coverage_checks.py):

- `classify`: how the resolver serves a problem a path takes: a plan, a gap (no plan
  from the path's segments), a ranking region that hands it to a named legacy branch,
  a decline caused by its tuned row or by the plan it resolves to (a ranked structure
  without default params, such as one whose kernels do not apply the call's clamp), or
  a raise (where legacy raises).
- `row_status`: what the resolver does with the problem's exact tuned row: used, or
  why not (legacy's discard warning, or the decline).
- `param_reasons`: for a plan a tuned row gives, whether each kernel segment's params
  are a tuner candidate (`Segment.params_reason`; in CI over the shipped rows:
  tests/moe_dispatch/row_params_checks.py).
- `segment_errors`: segments whose `reach` does not hold: "ranked" in no ranking entry,
  "tuned", "hibernating" or "deterministic" in one, "tuned" run by no shipped tuned
  row, "hibernating" or "deterministic" run by one, "hibernating" without a GPU test,
  "ahead" in one or not `ahead_of_dispatch` (and only it).
- `boundary_errors`: segments whose boundaries break the op chain's dependencies
  (`ops.span_errors`).
- `fact_variants`: the call facts under which a problem may resolve otherwise, for
  the tuned rows that only some calls run.

NOTE: aiter.moev2 is under active development (MoE v2 migration, not graduated).
Please do not modify this code without coordinating with the moev2 owners (@qli88). See
aiter/moev2/README.md.
"""

from dataclasses import replace

from ..problem import CallFacts
from ..segments.base import REACHES, Params
from .ops import chain, span_errors
from .ranking import _default_table, best
from .resolver import WARNING, resolve, select_row

KINDS = ("plan", "gap", "legacy", "row", "raises")


def ranked_segments(table=None) -> frozenset:
    """The names of the segments in some structure of `table`."""
    table = _default_table() if table is None else table
    return frozenset(
        name
        for entry in table
        for _, structures, _ in entry.lists()
        for structure in structures
        for name in structure
    )


def classify(problem, segments):
    """`(kind, resolution)` of `problem` resolved with `segments`, `kind` in `KINDS`.

    Without a feasible plan the resolver declines before the ranking; a problem without
    a tuned row whose region names a legacy branch is "legacy" all the same. "raises":
    the resolver raises (as legacy does; the differential compares the errors), with no
    resolution.
    """
    try:
        resolution = resolve(problem, segments, emit_on_raise=False)
    except (RuntimeError, ValueError):
        return "raises", None
    reason = resolution.declined
    if reason is None:
        return "plan", resolution
    if reason.startswith("ranking ") and reason.endswith(" is not ported"):
        return "legacy", resolution
    if reason == "no feasible plan" and select_row(problem, []) is None:
        hit = best(problem, [])
        if hit is not None and hit[2] is not None:
            return "legacy", resolution
    if reason in ("no feasible plan", "no default ranking entry applies") or (
        reason.startswith("ranking ")
        and reason.endswith(": no listed structure is feasible")
    ):
        return "gap", resolution
    return "row", resolution


def row_status(problem, resolution) -> str | None:
    """None without a tuned row (`select_row`) or a resolution; "used"; else why the
    row does not run."""
    if resolution is None or select_row(problem, []) is None:
        return None
    if resolution.declined is not None:
        return f"declined: {resolution.declined}"
    if resolution.plan.source == "tuned":
        return "used"
    if resolution.plan.source == "override":
        return "bypassed (AITER_BYPASS_TUNE_CONFIG)"
    warning = next((m for level, m in resolution.logs if level == WARNING), None)
    return f"discarded: {warning}" if warning else "discarded"


def param_reasons(problem, plan) -> list:
    """`(segment, reason)` for each segment of `plan` that runs a named kernel: its
    `params_reason` for its params over the plan's (None: a tuner candidate)."""
    return [
        (c.segment, c.segment.params_reason(problem, Params(plan.params, **c.params)))
        for c in plan.segments
        if c.segment.prefixes and "kernel" in c.params
    ]


def segment_errors(paths, table=None, used=None, tested=frozenset()) -> list:
    """Errors in the `reach` of the paths' segments.

    `used`: the names of the segments in the plan of some shipped tuned row that runs,
    over every arch; None skips the checks that need it. `tested`: the hibernating
    segments with a GPU test.
    """
    table = _default_table() if table is None else table
    ranked = ranked_segments(table)
    segments = {s.name: s for path in paths for s in path.segments}
    errors = []
    for name, s in sorted(segments.items()):
        if s.reach not in REACHES:
            errors.append(f"{name}: unknown reach {s.reach!r}; known: {REACHES}")
        elif getattr(s, "ahead_of_dispatch", False) != (s.reach == "ahead"):
            errors.append(
                f'{name}: reach "{s.reach}", but `ahead_of_dispatch` is '
                f"{getattr(s, 'ahead_of_dispatch', False)}; reach \"ahead\" is for the "
                "segments legacy runs before its dispatch"
            )
        elif s.reach == "ranked":
            if name not in ranked:
                errors.append(
                    f"{name}: in no ranking entry; rank it, or set reach to "
                    '"tuned" (only tuned rows run it) or "hibernating" (nothing does)'
                )
        elif name in ranked:
            errors.append(f'{name}: reach "{s.reach}", but in a ranking entry')
        elif s.reach == "ahead":
            pass
        elif s.reach == "tuned":
            if used is not None and name not in used:
                errors.append(
                    f'{name}: reach "tuned", but no shipped tuned row runs it; '
                    'set reach to "hibernating" or remove it'
                )
        elif s.reach == "deterministic":
            if used is not None and name in used:
                errors.append(
                    f'{name}: reach "deterministic", but a shipped tuned row runs it'
                )
        else:
            if used is not None and name in used:
                errors.append(
                    f'{name}: reach "hibernating", but a shipped tuned row runs it; '
                    'set reach to "tuned"'
                )
            if name not in tested:
                errors.append(
                    f'{name}: reach "hibernating" without a GPU test; list one in '
                    "tests/moe_dispatch/hibernating.py"
                )
    return errors


def fact_variants(segments) -> tuple:
    """The `CallFacts` some capability of `segments` requires, each with the other
    fields at their defaults."""
    return tuple(
        dict.fromkeys(
            CallFacts(**cap.facts)
            for s in segments
            for cap in s.capabilities
            if cap.facts
        )
    )


def boundary_errors(problem, segment) -> list | None:
    """How `segment`'s boundaries for `problem` break the op chain's dependencies, or
    None where no capability covers `problem` (given the call facts it requires)."""
    if not any(
        cap.reject_reason(
            replace(problem, call=replace(problem.call, **cap.facts)),
            segment.applies_activation,
        )
        is None
        for cap in segment.capabilities
    ):
        return None
    params = Params()
    return [
        f"{segment.name}: {error}"
        for error in span_errors(
            chain(problem),
            segment.covers,
            [b.kind for b in segment.reads(problem)],
            segment.produces(problem, params).kind,
            [b.kind for b in segment.side_outputs(problem, params)],
        )
    ]
