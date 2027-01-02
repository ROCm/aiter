# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Coverage of the v2 paths over the snapshot key grid (`aiter.moev2.dispatch.coverage`).

On every simulated arch, for every snapshot key and for the key as `fhmoe_` dispatches
it, for each path that takes it:

- prints the capability matrix: per path, the keys with a plan, handed to a named legacy
  branch by the ranking, declined because of their tuned row, and the gaps (no plan from
  the path's segments), each split by whether legacy runs the key or raises;
- fails on a raise, or on a gap `known_declines.py` does not list, where legacy runs
  the key;
- fails on a key legacy runs that no path takes, unless `known_unclaimed.py` lists it,
  and prints the count and triage per entry (legacy is deleted only once every entry
  left is a legacy bug); when every arch runs, also on an entry no key matches;
- reports the tuned rows that do not run (discarded or declined, by reason), one key per
  row (the `tuned` and `fhmoe` keys of the `base` variant);
- fails on a segment whose `reach` does not hold (`coverage.segment_errors`); whether a
  shipped tuned row runs it is checked only when every arch runs, a row counting where
  some call runs it (`coverage.fact_variants`);
- fails on a segment whose boundaries break the op chain's dependencies
  (`coverage.boundary_errors`), checked once per segment and chain;
- prints the calls no path takes for a reason outside the grid (`known_call_gaps.py`,
  checked by `tests/test_moev2_coverage.py`) with their triage.

    python tests/moe_dispatch/coverage_checks.py --check [--arch gfx950] [-v]

NOTE: part of the aiter.moev2 migration (under active development, not graduated).
Please coordinate changes with the moev2 owners (@qli88). See aiter/moev2/README.md.

Golden snapshots: after an intended change to legacy MoE dispatch, run
`python tests/moe_dispatch/snapshot.py --update` and paste the changes it prints into
the PR.
"""

import argparse
import pathlib
import sys
from collections import Counter, defaultdict

_HERE = pathlib.Path(__file__).resolve().parent

# The tuned rows: the key of each row (its own shape and combination, `base` variant).
_ROW_SECTIONS = {"tuned": False, "fhmoe": True, "limit": False}


def _legacy_runs(golden, key, fhmoe):
    from moe_dispatch import snapshot
    from moe_dispatch.differential import legacy_fhmoe

    if fhmoe:
        expected, _ = legacy_fhmoe(key)
    else:
        expected = snapshot.resolve_same_as_base(golden, key.label())
    return "error" not in expected


def check_arch(arch, served, verbose=False):
    """`(errors, report lines, used, unclaimed)` for one simulated arch; `used`: the
    names of the segments in the plan of some tuned row that some call runs;
    `unclaimed`: the keys no path takes per `known_unclaimed` entry name."""
    from dataclasses import replace

    from aiter.moev2 import api
    from aiter.moev2.dispatch import coverage, tuned_table
    from aiter.moev2.dispatch.ops import chain
    from moe_dispatch import arch_sim, known_declines, known_unclaimed, snapshot
    from moe_dispatch.differential import captured_logs

    golden = snapshot.read(arch)
    errors, lines, used = [], [], set()
    matrix = defaultdict(Counter)
    known, unclaimed = Counter(), Counter()
    rows, bad_rows = Counter(), Counter()
    seen = set()
    checked = set()
    variants = {path.name: coverage.fact_variants(path.segments) for path in served}
    with arch_sim.simulated_arch(arch) as (gfx, cu_num), captured_logs():
        for key in snapshot.dispatch_keys(gfx, cu_num):
            if key.label() in seen:  # a row repeated in the tuned table
                continue
            seen.add(key.label())
            try:
                base = api.problem_from_key(key.args, key.call_kwargs())
            except Exception:  # noqa: BLE001, S112 - key_checks.py reports these
                continue
            for fhmoe, problem in ((False, base), (True, api.fhmoe_problem(base))):
                label = f"{arch} {key.label()}" + ("|fhmoe" if fhmoe else "")
                is_row = (
                    key.variant == "base" and _ROW_SECTIONS.get(key.section) is fhmoe
                )
                taken = False
                for path in served:
                    if not path.takes(problem):
                        continue
                    taken = True
                    ops = chain(problem)
                    for s in path.segments:
                        if (s.name, ops) not in checked:
                            found = coverage.boundary_errors(problem, s)
                            if found is not None:
                                checked.add((s.name, ops))
                                errors += [f"{label}: {e}" for e in found]
                    kind, resolution = coverage.classify(problem, path.segments)
                    runs = kind == "plan" or _legacy_runs(golden, key, fhmoe)
                    matrix[path.name][kind, runs] += 1
                    if is_row:
                        for facts in variants[path.name]:
                            used |= _tuned_segments(
                                coverage.classify(
                                    replace(problem, call=facts), path.segments
                                )[1]
                            )
                    used |= _tuned_segments(resolution)
                    status = coverage.row_status(problem, resolution)
                    if is_row and status is not None:
                        rows[status != "used"] += 1
                        if status != "used":
                            bad_rows[f"{path.name}: {status}"] += 1
                            if verbose:
                                lines.append(f"  row {label} [{path.name}]: {status}")
                    if kind == "raises" and runs:
                        errors.append(f"{label} [{path.name}]: raises; legacy runs it")
                    if kind != "gap" or not runs:
                        continue
                    entry = known_declines.find(path.name, problem, resolution.declined)
                    if entry is not None:
                        known[entry.name] += 1
                        continue
                    errors.append(
                        f"{label} [{path.name}]: gap where legacy runs the key "
                        f"({resolution.declined})"
                    )
                if taken:
                    continue
                if is_row and tuned_table.lookup(problem).cells is not None:
                    rows["no path"] += 1
                if not _legacy_runs(golden, key, fhmoe):
                    continue
                entry = known_unclaimed.find(problem)
                if entry is None:
                    errors.append(f"{label}: legacy runs the key and no path takes it")
                else:
                    unclaimed[entry.name] += 1
    for name in sorted(matrix):
        counts = matrix[name]
        parts = []
        for kind in coverage.KINDS:
            runs, raises = counts[kind, True], counts[kind, False]
            if runs or raises:
                parts.append(
                    f"{kind} {runs + raises}"
                    + (
                        f" ({runs} legacy runs, {raises} raises)"
                        if kind != "plan"
                        else ""
                    )
                )
        lines.append(f"  {name}: " + ", ".join(parts))
    lines.append(
        f"  tuned rows: {rows[False]} run, {rows[True]} do not, "
        f"{rows['no path']} on keys no path takes"
    )
    for reason, n in bad_rows.most_common():
        lines.append(f"    {n:5d} {reason}")
    declines = {k.name: k.triage for k in known_declines.KNOWN}
    for name, n in sorted(known.items()):
        lines.append(f"  known gaps: {name}: {n} [{declines[name]}]")
    lines.append(f"  unclaimed where legacy runs: {sum(unclaimed.values())}")
    triage = {u.name: u.triage for u in known_unclaimed.KNOWN}
    for name, n in unclaimed.most_common():
        lines.append(f"    {n:6d} {name} [{triage[name]}]")
    return errors, lines, used, unclaimed


def _tuned_segments(resolution) -> set:
    """The names of the segments of `resolution`'s plan if a tuned row made it."""
    if resolution is None or resolution.plan is None:
        return set()
    if resolution.plan.source != "tuned":
        return set()
    return {c.segment.name for c in resolution.plan.segments}


def _hibernating_tests():
    """`(segment names, errors)`: the entries of `hibernating.TESTS` whose test exists."""
    from moe_dispatch import hibernating

    tested, errors = set(), []
    for name, node in hibernating.TESTS.items():
        file, _, function = node.partition("::")
        path = _HERE.parents[1] / file
        if path.is_file() and f"def {function}(" in path.read_text():
            tested.add(name)
        else:
            errors.append(f"{name}: hibernating test {node} not found")
    return tested, errors


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", required=True)
    parser.add_argument("--arch", action="append", help="simulated arch (default: all)")
    parser.add_argument("-v", "--verbose", action="store_true", help="list the rows")
    args = parser.parse_args(argv)

    sys.path.insert(0, str(_HERE.parent))
    from moe_dispatch import snapshot

    snapshot._setup()
    from aiter.moev2.dispatch import coverage
    from moe_dispatch import arch_sim, known_call_gaps, known_unclaimed
    from moe_dispatch.ranking_checks import ranked_paths

    served = ranked_paths()
    errors, used, unclaimed = [], set(), set()
    for arch in args.arch or list(arch_sim.ARCHS):
        arch_errors, lines, arch_used, arch_unclaimed = check_arch(
            arch, served, args.verbose
        )
        print(f"{arch}: {len(arch_errors)} problems")
        for line in lines:
            print(line)
        errors += arch_errors
        used |= arch_used
        unclaimed |= set(arch_unclaimed)
    if not args.arch:
        errors += [
            f"known_unclaimed: no key matches {u.name!r}; remove it"
            for u in known_unclaimed.KNOWN
            if u.name not in unclaimed
        ]
    print(f"call-level gaps (known_call_gaps.py): {len(known_call_gaps.GAPS)}")
    for gap in known_call_gaps.GAPS:
        print(f"  {gap.name} [{gap.triage}]")
    tested, test_errors = _hibernating_tests()
    segment_errors = test_errors + coverage.segment_errors(
        served, used=None if args.arch else used, tested=tested
    )
    by_reach = defaultdict(set)
    for path in served:
        for s in path.segments:
            by_reach[s.reach].add(s.name)
    print(
        f"segments: {len(segment_errors)} problems; "
        f"tuned: {', '.join(sorted(by_reach['tuned']))}; "
        f"hibernating: {', '.join(sorted(by_reach['hibernating'])) or 'none'}"
    )
    errors += segment_errors
    for line in errors[:60]:
        print("  " + line)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
