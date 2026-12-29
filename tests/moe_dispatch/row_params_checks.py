# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""The shipped tuned rows against the tuner's candidates (`coverage.param_reasons`).

On every simulated arch, for each shipped tuned row v2 runs (the `tuned` and `fhmoe` keys
of the `base` variant whose plan comes from the row), each segment running a named kernel
is checked against its `param_space`, comparing what runs (`Segment.effective_kernel`)
and the candidate's other fields. The choices outside it are counted per path, segment
and reason (a row counts once per such segment). `--check` fails on a group `KNOWN` does
not list for the arch, and prints the listed ones no row is in any more.

The groups (todos in docs/fused_moe_revamp_todos.md): rows no legacy tuner produces
(a16w4 FlyDSL kernels and a16w16 CK `nt` values the legacy tuner does not list, MXMOE
rows outside the MXMOE tuner's candidates, e.g. the a8w4 block_m 16 `_unsorted` ones,
gfx942 per-1x128 whole-graph rows `e2e_tune` does not write: doweight, options outside
`get_tune_space`, a block_m other than the config's).

    python tests/moe_dispatch/row_params_checks.py --check [--arch gfx950] [-v]
"""

import argparse
import pathlib
import sys
from collections import Counter

_HERE = pathlib.Path(__file__).resolve().parent

# The "path | segment | reason" groups of shipped rows outside `param_space`, per arch.
_GFX942 = {
    "a16w4 | flydsl.gemm2 | not a candidate",
    "a8w8_blockscale | impl.whole_graph | no candidates",
    "a8w8_blockscale | impl.whole_graph | not a candidate",
}
KNOWN = {
    "gfx942": _GFX942,
    "gfx942_cu80": _GFX942 | {"a8w8_blockscale | impl.whole_graph | differs: block_m"},
    "gfx950": {
        "a16w16 | ck.gemm1 | differs: nt",
        "a16w16 | ck.gemm2 | differs: nt",
        "a16w4 | flydsl.gemm1 | not a candidate",
        "a16w4 | flydsl.gemm2 | not a candidate",
        "a4w4 | mxmoe.gemm1 | not a candidate",
        "a4w4 | mxmoe.gemm1_raw | not a candidate",
        "a8w4 | mxmoe.gemm1_raw | no candidates",
        "a8w4 | mxmoe.gemm2 | not a candidate",
    },
}


def check_arch(arch, served, verbose=False):
    """`(counts, ok, lines)` for one simulated arch: `counts` of the choices outside
    `param_space` by "path | segment | reason", `ok` the number inside."""
    from aiter.moev2 import api
    from aiter.moev2.dispatch import coverage
    from aiter.moev2.dispatch.resolver import resolve
    from moe_dispatch import arch_sim, snapshot
    from moe_dispatch.coverage_checks import _ROW_SECTIONS
    from moe_dispatch.differential import captured_logs

    counts, ok, lines, seen = Counter(), 0, [], set()
    with arch_sim.simulated_arch(arch) as (gfx, cu_num), captured_logs():
        for key in snapshot.dispatch_keys(gfx, cu_num):
            fhmoe = _ROW_SECTIONS.get(key.section)
            if key.variant != "base" or fhmoe is None or key.label() in seen:
                continue
            seen.add(key.label())
            try:
                problem = api.problem_from_key(key.args, key.call_kwargs())
            except Exception:  # noqa: BLE001, S112 - key_checks.py reports these
                continue
            if fhmoe:
                problem = api.fhmoe_problem(problem)
            for path in served:
                if not path.takes(problem):
                    continue
                plan = resolve(problem, path.segments).plan
                if plan is None or plan.source != "tuned":
                    continue
                for segment, reason in coverage.param_reasons(problem, plan):
                    if reason is None:
                        ok += 1
                        continue
                    counts[f"{path.name} | {segment.name} | {reason}"] += 1
                    if verbose:
                        lines.append(f"  {key.label()} [{segment.name}]: {reason}")
    return counts, ok, lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", required=True)
    parser.add_argument("--arch", action="append", help="simulated arch (default: all)")
    parser.add_argument("-v", "--verbose", action="store_true", help="list the rows")
    args = parser.parse_args(argv)

    sys.path.insert(0, str(_HERE.parent))
    from moe_dispatch import snapshot

    snapshot._setup()
    from moe_dispatch import arch_sim
    from moe_dispatch.ranking_checks import ranked_paths

    served = ranked_paths()
    problems = 0
    for arch in args.arch or list(arch_sim.ARCHS):
        counts, ok, lines = check_arch(arch, served, args.verbose)
        known = KNOWN.get(arch, set())
        unknown = sorted(counts.keys() - known)
        print(
            f"{arch}: {ok} choices are candidates, {sum(counts.values())} are not; "
            f"{len(unknown)} problems"
        )
        for group, n in sorted(counts.items()):
            print(f"  {n:5d} {group}")
        for line in lines:
            print(line)
        problems += len(unknown)
        for group in unknown:
            print(f"  not in KNOWN: {group}")
        for group in sorted(known - counts.keys()):
            print(f"  in KNOWN, but no row is in it any more: {group}")
    if problems:
        print(
            "a shipped row runs a choice its segment's param_space does not list: add "
            "the choice there, or the group to KNOWN in this file (-v lists the rows)"
        )
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
