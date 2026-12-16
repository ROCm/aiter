# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Checks of the default ranking table (`aiter/moev2/dispatch/ranking.py`, plan §3.6).

Static: entries and regions are disjoint, no region contradicts itself, every structure
names known, adjacent segments, and the last structure of every list is always feasible.
Over the dispatch snapshot key grid, on every simulated arch: every key some registered
path takes and can rank lands in exactly one entry and one region whose last structure
is feasible (or that hands it to the legacy code), and every region is reached by some
key; without a tuned row, `resolver.default_plan` of the structure the ranking picks
runs what `resolve` runs, or raises what it raises.

    python tests/moe_dispatch/ranking_checks.py --check [--arch gfx950]

NOTE: part of the aiter.moev2 migration (under active development, not graduated).
Please coordinate changes with the moev2 owners (@qli88). See aiter/moev2/README.md.

Golden snapshots: after an intended change to legacy MoE dispatch, run
`python tests/moe_dispatch/snapshot.py --update` and paste the changes it prints into
the PR.
"""

import argparse
import pathlib
import sys
from collections import Counter

_HERE = pathlib.Path(__file__).resolve().parent


def ranked_paths():
    """The registered paths the ranking serves: those with `segments` and `takes`."""
    from aiter.moev2 import paths

    return [
        p for p in paths.registered().values() if p.segments and p.takes is not None
    ]


def grid_problems(arch):
    """`(label, MoeProblem)` for every snapshot key of `arch`, and for the key as `fhmoe_`
    dispatches it (the shared expert added, label ending in `|fhmoe`); call in its
    simulation."""
    from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime
    from aiter.moev2 import api
    from moe_dispatch import snapshot

    gfx, cu_num = get_gfx_runtime(), get_cu_num()
    for key in snapshot.dispatch_keys(gfx, cu_num):
        try:
            problem = api.problem_from_key(key.args, key.call_kwargs())
        except Exception:  # noqa: BLE001, S112 - key_checks.py reports these
            continue
        yield f"{arch} {key.label()}", problem
        yield f"{arch} {key.label()}|fhmoe", api.fhmoe_problem(problem)


def default_plan_problems(problems, paths):
    """`(checked, errors)`: without a tuned row, `resolver.default_plan` of the
    structure the ranking picks runs what `resolve` runs, or raises what it raises
    (legacy raises), for every problem a path takes and ranks."""
    from unittest import mock

    from aiter.moev2.dispatch import ranking, resolver, tuned_table
    from aiter.moev2.tuning.search import _runs

    checked, errors = 0, []
    no_row = mock.patch.object(tuned_table, "lookup", lambda p: tuned_table.Found())
    no_limit_row = mock.patch.object(
        tuned_table, "limit_lookup", lambda p: tuned_table.Found()
    )
    with no_row, no_limit_row:
        for label, p in problems:
            for path in paths:
                if not path.takes(p):
                    continue
                try:
                    resolved, raised = resolver.resolve(p, path.segments), None
                except RuntimeError as error:
                    resolved, raised = None, str(error)
                if resolved is not None and resolved.plan is None:
                    continue
                if resolved is not None and resolved.metadata.full_impl is not None:
                    # The FlyDSL whole graph of a clamped SiLU: picked before the
                    # ranking, which has no entry for it.
                    continue
                plans = ranking.rankable(resolver.feasible_plans(p, path.segments)[0])
                _, structure, _ = ranking.best(p, plans)
                if structure is None:
                    # Only where `resolve` raises before the ranking (legacy's raise
                    # for a clamped SiLU its kernels cannot clamp).
                    if raised is None:
                        errors.append(f"{label} {path.name}: no ranked structure")
                    continue
                names = tuple(s.name for s in structure)
                checked += 1
                try:
                    default = resolver.default_plan(p, path.segments, names)
                except RuntimeError as error:
                    if str(error) != raised:
                        errors.append(f"{label} {path.name}: raises {error}")
                    continue
                if raised is not None:
                    errors.append(f"{label} {path.name}: runs where resolve raises")
                elif default.plan is None:
                    errors.append(f"{label} {path.name}: declined {default.declined}")
                elif _runs(p, default) != _runs(p, resolved):
                    errors.append(f"{label} {path.name}: runs another plan")
    return checked, errors


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", required=True)
    parser.add_argument("--arch", action="append", help="simulated arch (default: all)")
    args = parser.parse_args(argv)

    # `tests` so `moe_dispatch` imports, and the repository root so `aiter` is
    # this checkout rather than an installed copy, even one earlier on the path.
    front = [str(_HERE.parent), str(_HERE.parents[1])]
    sys.path[:] = front + [p for p in sys.path if p not in front]
    from moe_dispatch import snapshot

    snapshot._setup()
    from aiter.moev2.dispatch import ranking, ranking_table
    from moe_dispatch import arch_sim
    from moe_dispatch.differential import captured_logs

    served = ranked_paths()
    segments = [s for p in served for s in p.segments]
    errors = ranking.check_table(ranking_table.RANKING, segments)
    print(f"static: {len(ranking_table.RANKING)} entries, {len(errors)} problems")
    hits = Counter()
    for arch in args.arch or list(arch_sim.ARCHS):
        with arch_sim.simulated_arch(arch), captured_logs():
            grid_errors, arch_hits = ranking.check_problems(grid_problems(arch), served)
            checked, default_errors = default_plan_problems(grid_problems(arch), served)
        print(
            f"{arch}: {sum(arch_hits.values())} ranked keys, {len(grid_errors)} problems"
        )
        print(
            f"{arch}: default_plan of the pick: {checked} keys, "
            f"{len(default_errors)} problems"
        )
        errors += grid_errors + default_errors
        hits += arch_hits
    errors += ranking.dead_lists(hits)
    for label, n in sorted(hits.items()):
        print(f"  {label}: {n} keys")
    for line in errors[:40]:
        print("  " + line)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
