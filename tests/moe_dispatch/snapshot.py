# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Legacy MoE dispatch, computed live: the reference of the moev2 CPU checks.

No results are committed. As the op tests compute their torch reference, the checks
(differential.py, coverage_checks.py, ...) call the legacy code of this checkout for
each key and compare with what it returns (`legacy_record`), on the tuned tables the
checkout ships.

To see what a change does to legacy dispatch itself, compare two checkouts:

    python tests/moe_dispatch/snapshot.py --out /tmp/base     # on the base commit
    python tests/moe_dispatch/snapshot.py --check /tmp/base   # with the change

`--check` prints every changed, new and missing key with both records and fails if
there is one; a PR that changes legacy dispatch pastes the output into its description.
Runs on CPU: GPUs are hidden and dispatch-affecting environment variables are dropped
(arch_sim.prepare_process).

NOTE: part of the aiter.moev2 migration (under active development, not graduated).
Please coordinate changes with the moev2 owners (@qli88). See aiter/moev2/README.md.
"""

import argparse
import json
import pathlib
import sys

_HERE = pathlib.Path(__file__).resolve().parent


def _setup(env=()):
    # `tests` so `moe_dispatch` imports, and the repository root so `aiter` is
    # this checkout rather than an installed copy, even one earlier on the path.
    front = [str(_HERE.parent), str(_HERE.parents[1])]
    sys.path[:] = front + [p for p in sys.path if p not in front]
    from moe_dispatch import arch_sim

    arch_sim.prepare_process(env)


def dispatch_keys(gfx, cu_num):
    """`get_2stage_cfgs` keys for one arch; call inside `arch_sim.simulated_arch`."""
    from aiter.utility import dtypes
    from moe_dispatch import keys

    table = keys.tuned_table()
    base = (
        keys.tuned_keys(gfx, cu_num, dtypes.fp8, table)
        + keys.fhmoe_keys(gfx, cu_num, dtypes.fp8)
        + keys.grid_keys(dtypes.fp8, table)
    )
    return base + keys.feature_keys(base, dtypes.fp8)


def legacy_record(key):
    """What legacy `get_2stage_cfgs` returns for `key`, as a record; call inside
    `arch_sim.simulated_arch`. An error is a dispatch result too: recorded, not raised.
    """
    import aiter.fused_moe as fm
    from moe_dispatch import record

    try:
        metadata = fm.get_2stage_cfgs.__wrapped__(*key.args, **key.call_kwargs())
        return record.normalize(metadata)
    except Exception as exc:  # noqa: BLE001
        return record.error_record(exc)


def generate(arch):
    """`{label: record}` of every key for one simulated arch."""
    import aiter.fused_moe as fm
    from moe_dispatch import arch_sim, keys, record

    out = {}
    with arch_sim.simulated_arch(arch) as (gfx, cu_num):
        from aiter.utility import dtypes

        arch_fp8 = dtypes.fp8
        for key in dispatch_keys(gfx, cu_num):
            label = key.label()
            if label not in out:  # a row repeated in the tuned table
                out[label] = legacy_record(key)
        for kw in keys.activation_dtype_keys(arch_fp8):
            label = "act_dtype|" + "|".join(
                f"{k}={keys._short(v)}" for k, v in kw.items()
            )
            try:
                out[label] = record.normalize(fm.resolve_activation_dtype(**kw))
            except Exception as exc:  # noqa: BLE001
                out[label] = record.error_record(exc)
    return out


def diff(expected, actual):
    """Human-readable differences, every key; empty list when identical."""
    lines = []
    counts = {"changed": 0, "new": 0, "missing": 0}
    for label in sorted(set(expected) | set(actual)):
        if label not in actual:
            counts["missing"] += 1
            lines.append(f"- missing: {label}")
            lines.append(f"    before: {json.dumps(expected[label], sort_keys=True)}")
        elif label not in expected:
            counts["new"] += 1
            lines.append(
                f"+ new:     {label}  {json.dumps(actual[label], sort_keys=True)}"
            )
        elif expected[label] != actual[label]:
            counts["changed"] += 1
            lines.append(f"~ changed: {label}")
            lines.append(f"    before: {json.dumps(expected[label], sort_keys=True)}")
            lines.append(f"    now:    {json.dumps(actual[label], sort_keys=True)}")
    if lines:
        lines.insert(0, ", ".join(f"{n} {kind}" for kind, n in counts.items()))
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arch", action="append", help="simulated arch (default: all)")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", metavar="DIR", help="write the records to DIR")
    mode.add_argument("--check", metavar="DIR", help="compare with an --out DIR")
    args = parser.parse_args(argv)

    _setup()
    from moe_dispatch import arch_sim

    directory = pathlib.Path(args.out or args.check).resolve()
    failed = False
    for arch in args.arch or list(arch_sim.ARCHS):
        path = directory / f"{arch}.json"
        # As JSON gives it back, so that it compares with what is read.
        records = json.loads(json.dumps(generate(arch)))
        if args.out:
            directory.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(records, sort_keys=True) + "\n")
            print(f"{arch}: {len(records)} keys -> {path}")
            continue
        lines = diff(json.loads(path.read_text()), records)
        status = f"DIFFERENT: {lines[0]}" if lines else "identical"
        print(f"{arch}: {len(records)} keys, {status}")
        for line in lines[1:]:
            print("  " + line)
        failed |= bool(lines)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
