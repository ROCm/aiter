# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""The AITER_SELECT=power tables, converted for v2.

A power tune (the MoE tuner with `--select power`) writes legacy tables under `POWER`,
which legacy lays over its own tables while AITER_SELECT=power
(`power_configs.apply_power_overlay`: each shape a power row has loses its shipped
rows). `convert`, which the tuner calls after a power tune (by hand:
`python -m aiter.moev2.dispatch.power`), converts them for v2 under `CONVERTED`, in
a directory per machine (`converted`): for each table (`NAMES`), one plan file of the
rows legacy lays over it (`power_configs.power_rows`) of this machine's arch and CU
count, and `SOURCES`, which records each legacy file read with its sha256, and the
shape key columns a power row replaces the rows of. Legacy keys its rows on both, so the
rows of another machine never reach this machine's lookups: each machine converts its
own. `tuned_table` lays them over the shipped tables as legacy does.
"""

import contextlib
import csv
import hashlib
import io
import os
import pathlib
import sys
import tempfile

from aiter.utility.tune_result import POWER_CONFIG_DIRNAME, power_selection_enabled

from .table_sources import SWIGLU_LIMIT_TABLE

POWER = pathlib.Path(__file__).resolve().parents[2] / "configs" / POWER_CONFIG_DIRNAME
CONVERTED = POWER / "moev2"
# Columns name (one of `NAMES`), source (relative to `POWER`), sha256, shape (the shape
# key columns, space separated; empty when the files hold no power row).
SOURCES = "sources.csv"
# Held by the conversion into the directory (`convert`).
LOCK = ".convert.lock"
# The legacy tables a power table lays over: the main, FHMoE, stage-2 FP8 and
# swiglu_limit tables, by the name legacy globs for.
FHMOE = "tuned_fhmoe"
SWIGLU_LIMIT = SWIGLU_LIMIT_TABLE
NAMES = ("tuned_fmoe", FHMOE, "tuned_stage2_fp8_fmoe", SWIGLU_LIMIT)
COMMAND = "python -m aiter.moev2.dispatch.power"
_FALLBACK = "flydsl_fallback"


def enabled() -> bool:
    return power_selection_enabled()


def converted(arch=None, cu_num=None) -> pathlib.Path:
    """The directory of the converted copies for `arch` and `cu_num` (default: this
    machine's)."""
    from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime

    arch = get_gfx_runtime() if arch is None else arch
    cu_num = get_cu_num() if cu_num is None else cu_num
    return CONVERTED / f"{arch}_cu{cu_num}"


def legacy_files(name) -> list:
    """The legacy power tables legacy lays over table `name`, in its order."""
    return sorted(
        p
        for p in POWER.glob(f"*{name}*.csv")
        if p.is_file() and "untuned" not in p.name
    )


def _sha256(path) -> str:
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


# Conversions of a table tried while its files change under them (another tune).
_ATTEMPTS = 3


def _snapshot(name) -> list:
    """`[(path, sha256)]` of the legacy power tables of `name` as they are now."""
    found = []
    for path in legacy_files(name):
        try:
            found.append((path, _sha256(path)))
        except FileNotFoundError:
            pass
    return found


def _stage(path, text) -> pathlib.Path:
    """A temporary file beside `path` holding `text`, on disk, for `os.replace` onto
    `path`: on one filesystem, a reader sees the old file or the new one."""
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    staged = pathlib.Path(name)
    try:
        with os.fdopen(fd, "w", newline="") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(staged, path.stat().st_mode & 0o777 if path.exists() else 0o644)
    except BaseException:
        staged.unlink(missing_ok=True)
        raise
    return staged


def listed() -> dict:
    """`{name: ([(source, sha256)], shape columns)}` as this machine's `SOURCES`
    records them."""
    path = converted() / SOURCES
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
    """Each legacy power table of `name` without a current converted copy for this
    machine, with why."""
    files = [p.relative_to(POWER).as_posix() for p in legacy_files(name)]
    if not files:
        return []
    where = f"{POWER_CONFIG_DIRNAME}/"
    sources, _ = listed().get(name, (None, ()))
    if sources is None or not (converted() / f"{name}.csv").is_file():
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
    """`(text, shape, skipped)` of the converted power rows of `files` of `arch` and
    `cu_num` (`convert`)."""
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
    """Convert every legacy power table for v2 (`converted(arch, cu_num)`, `SOURCES`)
    for `arch` and `cu_num` (default: this machine's), leaving the rows of other
    machines out; `{name: [(key, reason)]}` of the rows v2 gives no plan
    (`convert.convert_table`)."""
    from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime

    arch = get_gfx_runtime() if arch is None else arch
    cu_num = get_cu_num() if cu_num is None else cu_num
    target = converted(arch, cu_num)
    with _converting(target):
        return _convert(target, arch, cu_num)


@contextlib.contextmanager
def _converting(target):
    """Hold the conversion lock of `target` (across processes, released by the system
    if its holder dies): the copies and SOURCES of one conversion are of the same
    legacy files only if no other conversion publishes in between."""
    import fcntl

    target.mkdir(parents=True, exist_ok=True)
    with open(target / LOCK, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def _convert(target, arch, cu_num) -> dict:
    """`convert` into `target`, its lock held."""
    from . import tuned

    tuned.clear_cache()
    texts, sources, skipped = {}, [], {}
    for name in NAMES:
        files = _snapshot(name)
        for _ in range(_ATTEMPTS):
            if not files:
                break
            conversion = _convert_name(name, [p for p, _ in files], arch, cu_num)
            # Unchanged through `power_rows` (which may rewrite them, as the legacy
            # merge does) and any other tune: the copy is of the files hashed.
            files, read = _snapshot(name), files
            if files == read:
                break
        else:
            raise RuntimeError(
                f"{name}: its legacy power tables changed during each of {_ATTEMPTS} "
                "conversions (another power tune?); convert again"
            )
        if not files:
            continue
        texts[name], shape, skipped[name] = conversion
        sources += [
            {
                "name": name,
                "source": p.relative_to(POWER).as_posix(),
                "sha256": sha256,
                "shape": " ".join(shape),
            }
            for p, sha256 in files
        ]
    out = io.StringIO()
    writer = csv.DictWriter(
        out, ("name", "source", "sha256", "shape"), lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(sources)
    writes = [(target / f"{name}.csv", text) for name, text in texts.items()]
    writes.append((target / SOURCES, out.getvalue()))
    staged = []
    try:
        for path, text in writes:
            staged.append((_stage(path, text), path))
        # SOURCES last: until it is replaced, the old one names the files the old
        # copies came from, so a copy whose files have since changed reads as stale.
        *copies, manifest = staged
        for done, path in copies:
            os.replace(done, path)
        for name in NAMES:
            if name not in texts:
                (target / f"{name}.csv").unlink(missing_ok=True)
        os.replace(*manifest)
    finally:
        for done, _ in staged:
            done.unlink(missing_ok=True)
    tuned.clear_cache()
    return skipped


def main() -> int:
    skipped = convert()
    for name, rows in skipped.items():
        print(f"{name}: {len(rows)} power rows given no plan")
        for key, reason in rows:
            print(f"  {key}: {reason}")
    print(f"wrote {converted()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
