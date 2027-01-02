# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""The converted shipped tuned tables (`aiter/configs/moev2/`) against the legacy ones.

Converts the legacy tables (`convert.shipped_sources`: the default table's files, read
as their merge by `convert.merged_tables`, with the rows FlyDSL rows replaced, and the
FHMoE table; `convert.stage2_fp8_sources`, the AITER_FLYDSL_STAGE2_FP8=1 table's files,
read as their merge; `convert.swiglu_limit_sources`, the swiglu_limit table's files,
read as their merge one limit at a time; and each model's overlay of those tables,
`model_configs/models/<key>/`, read as that table's files, which legacy lays over its
tables once `AITER_CONFIGS.set_model_key` names the model) on every simulated arch
(`arch_sim.ARCHS` and `arch_sim.TABLE_ONLY_ARCHS`)
into v2 plan-file rows (`convert.convert_table`): one file per legacy file at the same
path under `aiter/configs/moev2/`, each arch's rows in table order, the archs in the
order the file first has them. `sources.csv` there records each legacy file's sha256.
A row of a gfx and CU count no simulated arch has is an error. `--check` fails when a
converted file or `sources.csv` differs from the committed one, a committed file is not
produced, or the rows given no plan differ from `golden/convert_skipped.json` (counts
per legacy file and reason; "(cells kept)": held as their cells), or the snapshot's
frozen converted inputs
(`snapshot.FROZEN_CONVERTED`, what v2 dispatch reads in the CPU harness) differ from a
conversion of its frozen legacy inputs; `--update` rewrites them all.

    python tests/moe_dispatch/convert_tables.py --check [-v]
    python tests/moe_dispatch/convert_tables.py --update
"""

import argparse
import csv
import hashlib
import io
import json
import pathlib
import sys
import tempfile
from collections import Counter

_HERE = pathlib.Path(__file__).resolve().parent
SKIPPED = _HERE / "golden" / "convert_skipped.json"


def _csv(columns, rows) -> str:
    out = io.StringIO()
    writer = csv.DictWriter(out, columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def _limit_tags(files) -> list:
    """The limits the swiglu_limit tables `files` have rows of (their rows' `_tag`s,
    without `;flydsl_fallback`), sorted."""
    import pandas as pd

    from aiter.moev2.dispatch import tuned_table

    tags = set()
    for name in files:
        frame = pd.read_csv(name, dtype=str, keep_default_na=False)
        tags.update(map(tuned_table.base_tag, frame.get("_tag", [])))
    return sorted(tags)


def convert(main, fhmoe, base, fp8=(), limit=(), models=()):
    """`(files, skipped)`: `{path under base: text}` of the converted tables of the
    legacy files `main` (read as their merge, with the rows FlyDSL rows replaced as
    `tuned_plans.REPLACED_MODE` rows), `fhmoe`, `fp8` (the AITER_FLYDSL_STAGE2_FP8=1
    files, read as their merge) and `limit` (the swiglu_limit files, read as their merge
    one limit tag at a time, each with its replaced rows; paths under `base`), and of
    each model's overlay files in `models` (`tuned_table.model_sources`: its main,
    FHMoE, stage-2 FP8 and swiglu_limit files, each read as those tables' files, the
    FHMoE files one at a time), and `{legacy file: [(key, reason)]}`."""
    from aiter.moev2.dispatch import convert, tuned, tuned_plans
    from moe_dispatch import arch_sim

    # source -> [(primary table, its replaced rows' table or None, FHMoE table)]
    tables = {}

    def add(merged, replaced=None, dedicated=None):
        for name, table in merged.items():
            held = None if replaced is None else replaced[name]
            tables.setdefault(pathlib.Path(name), []).append((table, held, dedicated))

    fallback = tuned.FLYDSL_FALLBACK_TAG

    def add_tables(main, fhmoe, fp8, limit):
        if main:
            add(convert.merged_tables(main), convert.merged_tables(main, fallback))
        for name in fhmoe:
            rows = tuned.read_table(str(name), tuned.index_columns(True), True)
            add({str(name): rows}, dedicated=name)
        if fp8:
            add(convert.merged_tables(fp8))
        for tag in _limit_tags(limit) if limit else ():
            add(
                convert.merged_tables(limit, tag, by_tag=True),
                convert.merged_tables(limit, f"{tag};{fallback}", by_tag=True),
            )

    add_tables(main, [fhmoe], fp8, limit)
    for overlay in models:
        add_tables(*overlay)
    simulated = {**arch_sim.ARCHS, **arch_sim.TABLE_ONLY_ARCHS}
    archs = {v: k for k, v in simulated.items()}
    order = {}
    for source, parts in tables.items():
        held = [
            k
            for table, replaced, _ in parts
            for k in (*table[0], *(replaced or ({}, {}))[0])
        ]
        combos = dict.fromkeys((k[0], int(k[1])) for k in held)
        unknown = [c for c in combos if c not in archs]
        if unknown:
            raise ValueError(f"{source}: rows of {unknown}, which no arch simulates")
        order[source] = list(combos)
    converted, skipped = {}, {s: [] for s in tables}
    for arch in simulated:
        with arch_sim.simulated_arch(arch) as (gfx, cu_num):
            tuned.clear_cache()
            for source, parts in tables.items():
                if (gfx, cu_num) not in order[source]:
                    continue
                rows = []
                for table, replaced, dedicated in parts:
                    fhmoe_table = None if dedicated is None else str(dedicated)
                    more, missed = convert.convert_table(
                        table, gfx, cu_num, fhmoe_table
                    )
                    rows += more
                    skipped[source] += missed
                    if replaced is not None:
                        more, also = convert.convert_table(
                            replaced,
                            gfx,
                            cu_num,
                            mode=tuned_plans.REPLACED_MODE,
                        )
                        rows += more
                        skipped[source] += [
                            (k, f"{r} (a replaced row)") for k, r in also
                        ]
                converted[(source, (gfx, cu_num))] = rows
    columns = convert.CONVERTED_COLUMNS
    files = {}
    for source in tables:
        name = source.relative_to(base).as_posix()
        rows = [r for combo in order[source] for r in converted[(source, combo)]]
        files[name] = _csv(columns, rows)
    named = {s.relative_to(base).as_posix(): v for s, v in skipped.items()}
    return files, named


def convert_all():
    """`(files, skipped)` of the shipped tables (`convert`), every model's overlay
    tables among them, with `sources.csv`."""
    from aiter.moev2.dispatch import convert as v2_convert
    from aiter.moev2.dispatch import tuned_table

    main, fhmoe = v2_convert.shipped_sources()
    fp8 = v2_convert.stage2_fp8_sources()
    limit = v2_convert.swiglu_limit_sources()
    models = [tuned_table.model_sources(key) for key in tuned_table.model_keys()]
    files, skipped = convert(main, fhmoe, v2_convert.CONFIGS, fp8, limit, models)
    overlays = [p for overlay in models for files_of in overlay for p in files_of]
    sources = [
        {"source": name, "sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
        for name, source in (
            (p.relative_to(v2_convert.CONFIGS).as_posix(), p)
            for p in (*main, fhmoe, *fp8, *limit, *overlays)
        )
    ]
    files[v2_convert.SOURCES] = _csv(("source", "sha256"), sources)
    return files, skipped


def convert_frozen(inputs) -> dict:
    """`{name: text}`: the converted copies (`snapshot.FROZEN_CONVERTED` names) of the
    snapshot's frozen legacy tables, which are in the directory `inputs`."""
    from aiter.moev2.dispatch import convert as v2_convert
    from moe_dispatch import snapshot

    main = inputs / snapshot.FROZEN_TABLES["fmoe"]
    fhmoe = inputs / snapshot.FROZEN_TABLES["fhmoe"]
    limit = inputs / snapshot.FROZEN_TABLES["swiglu_limit"]
    files, _ = convert([main], fhmoe, inputs, limit=[limit])
    # A table without rows converts to no file.
    empty = _csv(v2_convert.CONVERTED_COLUMNS, [])
    return {
        snapshot.FROZEN_CONVERTED[k]: files.get(snapshot.FROZEN_TABLES[k], empty)
        for k in snapshot.FROZEN_TABLES
    }


def _frozen_problems(update) -> list:
    """Converts the snapshot's frozen inputs; rewrites their converted copies with
    `update`, else the problems with them."""
    from moe_dispatch import snapshot

    with tempfile.TemporaryDirectory() as scratch:
        inputs = pathlib.Path(scratch)
        for name in snapshot.FROZEN_TABLES.values():
            (inputs / name).write_bytes(snapshot.read_input(name))
        texts = convert_frozen(inputs)
    if update:
        for name, text in texts.items():
            snapshot.write_input(name, text.encode())
        return []
    problems = []
    for name, text in texts.items():
        try:
            frozen = snapshot.read_input(name).decode()
        except FileNotFoundError:
            frozen = None
        if frozen != text:
            problems.append(f"differs from the frozen inputs' conversion: {name}")
    return problems


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--update", action="store_true")
    parser.add_argument("-v", "--verbose", action="store_true", help="list the rows")
    args = parser.parse_args(argv)

    sys.path.insert(0, str(_HERE.parent))
    from moe_dispatch import arch_sim

    arch_sim.prepare_process(None)
    from aiter.moev2.dispatch import convert

    if not convert.CONFIGS.is_relative_to(_HERE.parents[1]):
        print(f"aiter is imported from {convert.CONFIGS.parent}, not this checkout")
        return 1
    files, skipped = convert_all()
    counts = {
        s: dict(sorted(Counter(r for _, r in rows).items()))
        for s, rows in sorted(skipped.items())
        if rows
    }
    rows = sum(t.count("\n") - 1 for n, t in files.items() if n != convert.SOURCES)
    print(f"{len(files) - 1} converted files, {rows} rows")
    for source, by_reason in counts.items():
        for reason, n in by_reason.items():
            print(f"  no plan: {n:5d} {source}: {reason}")
        if args.verbose:
            for key, reason in skipped[source]:
                print(f"    {key}: {reason}")
    if args.update:
        for name in convert.CONVERTED.rglob("*.csv"):
            name.unlink()
        for name, text in files.items():
            path = convert.CONVERTED / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        SKIPPED.write_text(json.dumps(counts, indent=1) + "\n")
        _frozen_problems(update=True)
        print(f"wrote {convert.CONVERTED}, {SKIPPED} and the frozen converted inputs")
        return 0
    committed = {
        p.relative_to(convert.CONVERTED).as_posix(): p.read_text()
        for p in convert.CONVERTED.rglob("*.csv")
    }
    problems = [f"not committed: {n}" for n in sorted(files.keys() - committed.keys())]
    problems += [f"not produced: {n}" for n in sorted(committed.keys() - files.keys())]
    problems += [
        f"differs: {n}"
        for n in sorted(files.keys() & committed.keys())
        if files[n] != committed[n]
    ]
    expected = json.loads(SKIPPED.read_text()) if SKIPPED.exists() else {}
    if counts != expected:
        problems.append(f"the rows given no plan differ from {SKIPPED.name}")
    problems += _frozen_problems(update=False)
    for problem in problems:
        print(problem)
    print(f"{len(problems)} problems")
    if problems:
        print(_HOW_TO_FIX)
    return 1 if problems else 0


_HOW_TO_FIX = """
Why this fails: aiter.moev2 does not read the legacy tuned CSVs under aiter/configs/;
it reads the copy converted from them under aiter/configs/moev2/, and that copy no
longer equals a fresh conversion. Either a legacy tuned table was changed, added or
removed (at runtime v2 would then hand the calls it takes back to the legacy code, with
a warning, so the changed rows would never reach v2 users), or the conversion itself
changed (aiter/moev2 code), so v2 would read rows other than the ones it converts.

To fix it, from the aiter checkout (CPU only, about 20 seconds):

    python tests/moe_dispatch/convert_tables.py --update

then commit what it rewrites along with the legacy table change:

    git add aiter/configs/moev2/ tests/moe_dispatch/golden/

Each "no plan" line above counts legacy rows v2 gives no plan, by reason: v2 never
reads the row (its key is never looked up, or no v2 path takes it, so legacy keeps
serving it), or "(cells kept)", the row held as the cells legacy reads. If the update
adds a line or raises a count, say why in the PR (-v lists the rows).
"""


if __name__ == "__main__":
    sys.exit(main())
