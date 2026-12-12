# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""The AITER_SELECT=power tables, converted for v2.

A power tune (the MoE tuner with `--select power`) writes legacy tables under `POWER`,
which legacy lays over its own tables while AITER_SELECT=power
(`power_configs.apply_power_overlay`: each shape a power row has loses its shipped
rows). `convert`, which the tuner calls after a power tune (by hand:
`python -m aiter.moev2.dispatch.power`), converts them for v2 under `CONVERTED`: for
each table (`NAMES`), one plan file of the rows legacy lays over it
(`power_configs.power_rows`), for this machine's arch, and `SOURCES`, which records each
legacy file read with its sha256, and the shape key columns a power row replaces the
rows of. `tuned_table` lays them over the shipped tables as legacy does.
"""

import csv
import hashlib
import io
import pathlib
import sys
import tempfile

from aiter.utility.tune_result import POWER_CONFIG_DIRNAME, power_selection_enabled

POWER = pathlib.Path(__file__).resolve().parents[2] / "configs" / POWER_CONFIG_DIRNAME
CONVERTED = POWER / "moev2"
# Columns name (one of `NAMES`), source (relative to `POWER`), sha256, shape (the shape
# key columns, space separated; empty when the files hold no power row).
SOURCES = "sources.csv"
# The legacy tables a power table lays over: the main, FHMoE,
# AITER_FLYDSL_STAGE2_FP8=1 and swiglu_limit tables, by the name legacy globs for.
FHMOE = "tuned_fhmoe"
SWIGLU_LIMIT = "tuned_swiglu_limit_fmoe"
NAMES = ("tuned_fmoe", FHMOE, "tuned_stage2_fp8_fmoe", SWIGLU_LIMIT)
COMMAND = "python -m aiter.moev2.dispatch.power"
_FALLBACK = "flydsl_fallback"


def enabled() -> bool:
    return power_selection_enabled()


def legacy_files(name) -> list:
    """The legacy power tables legacy lays over table `name`, in its order."""
    return sorted(
        p
        for p in POWER.glob(f"*{name}*.csv")
        if p.is_file() and "untuned" not in p.name
    )


def _sha256(path) -> str:
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def listed() -> dict:
    """`{name: ([(source, sha256)], shape columns)}` as `SOURCES` records them."""
    path = CONVERTED / SOURCES
    if not path.is_file():
        return {}
    found = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            sources, _ = found.setdefault(
                row["name"], ([], tuple(row["shape"].split()))
            )
            sources.append((row["source"], row["sha256"]))
    return found


def stale(name) -> list:
    """Each legacy power table of `name` without a current converted copy, with why."""
    files = [p.relative_to(POWER).as_posix() for p in legacy_files(name)]
    if not files:
        return []
    where = f"{POWER_CONFIG_DIRNAME}/"
    sources, _ = listed().get(name, (None, ()))
    if sources is None or not (CONVERTED / f"{name}.csv").is_file():
        return [f"{where}{f} (no v2 copy)" for f in files]
    recorded = dict(sources)
    found = [f"{where}{f} (no v2 copy)" for f in files if f not in recorded]
    found += [f"{where}{s} (gone)" for s in recorded if s not in files]
    found += [
        f"{where}{f} (changed)"
        for f in files
        if f in recorded and _sha256(POWER / f) != recorded[f]
    ]
    return found


def _latency_columns(name) -> list:
    """The columns of the legacy table `name` power rows are laid over: the union of
    its files' headers, as the model_configs/ merge has them."""
    from . import tuned_table

    if name == FHMOE:
        files = [tuned_table.shipped_sources()[1]]
    elif name == "tuned_fmoe":
        files = tuned_table.shipped_sources()[0]
    elif name == SWIGLU_LIMIT:
        files = tuned_table.swiglu_limit_sources()
    else:
        files = tuned_table.stage2_fp8_sources()
    columns = {}
    for path in files:
        with open(path, newline="") as f:
            columns.update(dict.fromkeys(next(csv.reader(f), [])))
    return list(columns)


def _convert_name(name, files, arch, cu_num) -> tuple:
    """`(text, shape, skipped)` of the converted power rows of `files` (`convert`)."""
    import pandas as pd

    from aiter.jit.core import AITER_CONFIGS
    from aiter.utility import power_configs
    from aiter.utility.tune_result import row_tag

    from . import convert, tuned, tuned_plans, tuned_table

    out = io.StringIO()
    writer = csv.DictWriter(out, convert.CONVERTED_COLUMNS, lineterminator="\n")
    writer.writeheader()
    found = power_configs.power_rows(AITER_CONFIGS, files, name, None)
    if found is None:
        return out.getvalue(), (), []
    frame, keys, _ = found
    columns = _latency_columns(name)
    frame = power_configs.aligned(
        frame, columns + [c for c in frame.columns if c not in columns]
    )
    if "_tag" in frame.columns:
        frame["_tag"] = frame["_tag"].map(row_tag)
    dedicated = name == FHMOE
    index = tuned.index_columns(dedicated)
    tags = frame["_tag"] if "_tag" in frame.columns else pd.Series("", frame.index)
    # The swiglu_limit table's reader reads one limit's rows at a time.
    by_limit = name == SWIGLU_LIMIT
    kind = frame.assign(
        _kind=tags.map(tuned_table.base_tag) if by_limit else tags.eq(_FALLBACK)
    )
    if by_limit:
        kind["_kind"] += tags.str.endswith(_FALLBACK).map({True: "*", False: ""})
    subset = [c for c in index if c in frame.columns] + ["_kind"]
    twice = frame[kind.duplicated(subset=subset, keep=False)]
    if len(twice):
        raise ValueError(
            f"{name}: power rows of one key with different _tag, of which legacy's "
            f"reader keeps the first:\n{twice.to_string(index=False)}"
        )
    limits = sorted({tuned_table.base_tag(t) for t in tags}) if by_limit else [None]
    read = []
    with tempfile.TemporaryDirectory() as scratch:
        merged = pathlib.Path(scratch) / f"{name}.csv"
        frame.to_csv(merged, index=False)
        for limit in limits:
            primary = tuned.read_table(str(merged), index, dedicated, limit)
            fallback = f"{limit};{_FALLBACK}" if limit else _FALLBACK
            replaced = (
                ({}, {})
                if dedicated
                else tuned.read_table(str(merged), index, False, fallback)
            )
            read.append((primary, replaced))
    combos = {
        (k[0], int(k[1]))
        for primary, replaced in read
        for k in (*primary[0], *replaced[0])
    }
    other = sorted(c for c in combos if c != (arch, cu_num))
    if other:
        raise ValueError(
            f"{name}: power rows of {other}, not this machine's ({arch}, {cu_num}): "
            f"convert them with {COMMAND} on a machine of that arch"
        )
    fhmoe_table = tuned_table.FHMOE_TABLE if dedicated else None
    rows, skipped = [], []
    for primary, replaced in read:
        more, missed = convert.convert_table(primary, arch, cu_num, fhmoe_table)
        rows += more
        skipped += missed
        if not dedicated:
            more, also = convert.convert_table(
                replaced, arch, cu_num, mode=tuned_plans.REPLACED_MODE
            )
            rows += more
            skipped += [(k, f"{r} (a replaced row)") for k, r in also]
    writer.writerows(rows)
    return out.getvalue(), tuple(keys), skipped


def convert(arch=None, cu_num=None) -> dict:
    """Convert every legacy power table for v2 (`CONVERTED`, `SOURCES`) for `arch` and
    `cu_num` (default: this machine's); `{name: [(key, reason)]}` of the rows v2 gives
    no plan (`convert.convert_table`). Raises for a row of another arch."""
    from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime

    from . import tuned

    arch = get_gfx_runtime() if arch is None else arch
    cu_num = get_cu_num() if cu_num is None else cu_num
    tuned.clear_cache()
    texts, sources, skipped = {}, [], {}
    for name in NAMES:
        files = legacy_files(name)
        if not files:
            continue
        text, shape, skipped[name] = _convert_name(name, files, arch, cu_num)
        texts[name] = text
        # After `power_rows`, which may rewrite the files as the legacy merge does.
        sources += [
            {
                "name": name,
                "source": p.relative_to(POWER).as_posix(),
                "sha256": _sha256(p),
                "shape": " ".join(shape),
            }
            for p in files
        ]
    CONVERTED.mkdir(parents=True, exist_ok=True)
    for name in NAMES:
        path = CONVERTED / f"{name}.csv"
        if name in texts:
            path.write_text(texts[name])
        elif path.exists():
            path.unlink()
    out = io.StringIO()
    writer = csv.DictWriter(
        out, ("name", "source", "sha256", "shape"), lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(sources)
    (CONVERTED / SOURCES).write_text(out.getvalue())
    tuned.clear_cache()
    return skipped


def main() -> int:
    skipped = convert()
    for name, rows in skipped.items():
        print(f"{name}: {len(rows)} power rows given no plan")
        for key, reason in rows:
            print(f"  {key}: {reason}")
    print(f"wrote {CONVERTED}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
