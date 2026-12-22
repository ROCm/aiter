# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Per-key checks of the v2 dispatch inputs against the legacy code.

For every `get_2stage_cfgs` key of the snapshot, on every simulated arch:

- `MoeProblem`: the key builds a problem; `legacy_key()` maps it back to a key that
  builds an equal problem with the same hash and that legacy dispatches identically,
  unless `intended_differences` covers the key;
- v2's tuned table (`tuned_table.lookup`, the frozen inputs' conversion) gives the cells
  (`convert.cells`) of the row the legacy lookup returns from the frozen inputs, or no
  row where legacy has none, for every key a path takes (fallbacks included).

    python tests/moe_dispatch/key_checks.py --check [--arch gfx950]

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


_HITS = []


class _Recording(dict):
    """A tuned-table dict that appends what `get` returns to `_HITS`."""

    def get(self, key, default=None):
        value = dict.get(self, key, default)
        _HITS.append(value)
        return value


def _legacy_record(fm, record, args, kwargs):
    try:
        return record.normalize(fm.get_2stage_cfgs.__wrapped__(*args, **kwargs))
    except Exception as exc:  # noqa: BLE001
        return record.error_record(exc)


def check_arch(arch):
    import aiter.fused_moe as fm
    from aiter.moev2 import api
    from aiter.moev2.dispatch import convert, tuned_table
    from aiter.moev2.problem import MoeProblem
    from moe_dispatch import arch_sim, intended_differences, record, snapshot
    from moe_dispatch.differential import captured_logs

    problems = []
    counts = {"keys": 0, "rows": 0, "untaken": 0, "intended": Counter()}
    with arch_sim.simulated_arch(arch) as (gfx, cu_num), captured_logs():
        keys = snapshot.dispatch_keys(gfx, cu_num)
        if keys:
            _legacy_record(fm, record, keys[0].args, keys[0].call_kwargs())
        default_tables = fm.cfg_2stages
        fm.cfg_2stages = tuple(_Recording(t) for t in default_tables)
        try:
            for key in keys:
                label, args, kwargs = key.label(), key.args, key.call_kwargs()
                counts["keys"] += 1
                try:
                    problem = api.problem_from_key(args, kwargs)
                except Exception as exc:  # noqa: BLE001
                    problems.append(f"{label}: no problem: {exc!r}")
                    continue
                again = api.problem_from_key(args, kwargs)
                if again != problem or hash(again) != hash(problem):
                    problems.append(f"{label}: equal keys give unequal problems")
                back_args, back_kwargs = problem.legacy_key()
                back = MoeProblem.from_legacy_key(
                    *back_args, **back_kwargs, arch=gfx, cu_num=cu_num
                )
                if back != problem:
                    problems.append(
                        f"{label}: legacy_key() round trip\n  {problem!r}\n  {back!r}"
                    )
                if _legacy_record(fm, record, back_args, back_kwargs) != _legacy_record(
                    fm, record, args, kwargs
                ):
                    intended = intended_differences.find(
                        problem, kwargs.get("swiglu_limit")
                    )
                    if intended is not None:
                        counts["intended"][intended.name] += 1
                    else:
                        problems.append(
                            f"{label}: legacy dispatches legacy_key() differently"
                        )

                config_file = kwargs.get("config_file")
                if config_file is not None:
                    fm.cfg_2stages_by_file[config_file] = tuple(
                        _Recording(t) for t in fm.cfg_2stages_by_file[config_file]
                    )
                _HITS.clear()
                _legacy_record(fm, record, args, kwargs)
                if not _HITS:
                    continue  # legacy rejected the key before looking it up
                if not convert.paths_taking(problem):
                    counts["untaken"] += 1
                    continue
                legacy_row = _HITS[-1]
                want = None if legacy_row is None else convert.cells(legacy_row)
                cells = tuned_table.lookup(problem).cells
                if cells is not None:
                    cells = convert.cells(cells)
                if cells != want:
                    problems.append(
                        f"{label}: tuned row differs\n  legacy: {want}\n  v2:     {cells}"
                    )
                counts["rows"] += cells is not None
        finally:
            fm.cfg_2stages = default_tables
    return counts, problems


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
    from moe_dispatch import arch_sim

    failed = False
    for arch in args.arch or list(arch_sim.ARCHS):
        counts, problems = check_arch(arch)
        print(
            f"{arch}: {counts['keys']} keys, {counts['rows']} tuned rows, "
            f"{counts['untaken']} keys no path takes, {len(problems)} problems"
        )
        for name, n in sorted(counts["intended"].items()):
            print(f"  intended: {name}: {n}")
        for line in problems[:40]:
            print("  " + line)
        failed |= bool(problems)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
