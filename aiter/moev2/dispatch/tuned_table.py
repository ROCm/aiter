# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""The tuned table v2 dispatch reads: the shipped tables and the user's.

The shipped tables are the converted legacy tables (`convert`): one plan file under
`CONVERTED` per legacy file, read in the order `SOURCES` lists them. That file records
each legacy file's sha256; a converted table that no longer matches its legacy file, or
a legacy file added, changed or removed, is stale (`stale`): the legacy entry points
then take back the calls v2 would serve (`paths.route_to_v2`), and reading it raises
(the conversion is rerun with `python tests/moe_dispatch/convert_tables.py --update`).
The main tables, the FHMoE table (read by the calls that name it, `_dedicated`) and the
stage-2 FP8 tables (`stage2_fp8_sources`, read under AITER_FLYDSL_STAGE2_FP8=1 or
AITER_MXFP4_INTERMEDIATE=1, apart by `stage2_fp8`, whatever the user's tables) are
checked apart, each where v2 reads it.

While `AITER_CONFIGS.set_model_key` names a model (`model_key`), legacy lays that
model's overlay tables (`model_configs/models/<key>/`) over each of its tables, and so
does v2 with their converted copies (under `CONVERTED` at the same path, listed in
`SOURCES`), checked apart per model and table (`_model_group`; a stale copy counts
while its model is set): the overlay's rows first, the shipped rows of a shape it has
none of after them (`_model_layer`), then the power tables under AITER_SELECT=power
(`_power_layer`), as legacy lays them. Legacy reads no overlay of a table its
`AITER_CONFIG_*` variable names, nor does v2 (it reads none of those files). A key
change clears every v2 dispatch cache (`tuned.clear_cache`, an `AITER_CONFIGS` cache
clearer).

The user's tables are the files `AITER_MOEV2_TUNED_TABLE` names (`envs.tuned_table`),
each a v2 plan file (a header with `structure` and `candidates`) or a legacy tuned
CSV, read on its own (a legacy table with the FHMoE columns as a dedicated table), in
the listed order; a key in two of them raises. A legacy row holding Opus route columns,
a kernel name that is not text, a `block_m` or `ksplit` that is not a whole number, or
a 1-stage kernelName2 (other than empty or "Null") raises.
`AITER_MOEV2_TUNED_TABLE_MODE` combines them with the shipped tables: `replace` reads
the user's alone, `override` both as one table in which the user's row of a key wins
(`lookup`: the legacy order over both, the user's first at each step, so a shipped exact
row still beats a user's activation-agnostic or smaller-tier row), `extend` both as one
table (a key in both raises; the activation-agnostic fallback takes the shipped rows
first).

A table holds, per key, the legacy row's cells (`resolver.candidate_row`'s form, from a
plan-file row of mode "legacy" or a legacy table's row; a converted row no structure
runs holds them as the legacy reader gives them, `tuned_plans.CELLS`), which
`resolver.resolve` runs as the legacy row with its fallbacks (`lookup`: exact key, then
the activation-agnostic row, then smaller token tiers; a dedicated table exact only),
and the tuner's rows (any other mode), by exact key, which `resolver.resolve` builds
first. A comm_fused row (`comm_lookup`, by exact key with the collective's columns) is
the tuner's, or a legacy row's runner with the cells of the a8w4 plan it runs with
(`CommCells`: a plan-file row of mode "legacy", or a legacy table's
`comm_fused_configs` entry, checked as legacy's winner table checks it). It also holds
the CK rows its FlyDSL rows replaced (`tuned_plans.REPLACED_MODE`, a legacy table's
`flydsl_fallback` rows), which `Found.replaced` gives from the table the call's row
comes from.

v2 does not read legacy's `AITER_CONFIG_FMOE`, `AITER_CONFIG_FHMOE` or
`AITER_CONFIG_FMOE_STAGE2_FP8`: while one the legacy code reads for a call is set
(`envs.legacy_tuned_tables`: for a call that names the FHMoE table only the FHMoE one;
the stage-2 FP8 one while AITER_FLYDSL_STAGE2_FP8=1 or AITER_MXFP4_INTERMEDIATE=1), or
under AITER_SELECT=power a power table has no current v2 copy (`stale_power`), or a
converted shipped copy it would read is stale, the legacy entry points raise for a call
v2 takes (`paths.route_to_v2`). A caller that runs v2 without them (`MoeEngine`,
`aiter.moev2.api`) raises when it reads such a group of tables (`_check_readable`).
"""

import csv
import functools
import hashlib
import io
import json
import math
import pathlib
from dataclasses import dataclass, field

from aiter.jit.core import AITER_CONFIGS
from aiter.ops.flydsl.moe_common import (
    _flydsl_stage2_fp8_enabled,
    _mxfp4_intermediate_enabled,
)
from aiter.ops.flydsl.mxfp4_kname import _is_mxfp4_kname

from .. import envs
from ..shapes import _PADDED_M_TIERS
from . import power, table_sources, tuned, tuned_plans
from .tuned import _ACT_TYPE_DISABLED_KEY, cached

CONFIGS = pathlib.Path(__file__).resolve().parents[2] / "configs"
# The converted shipped tables, one per legacy file at the same path under it, and
# `SOURCES` (columns source, sha256: each legacy file, relative to `CONFIGS`, and its
# sha256).
CONVERTED = CONFIGS / "moev2"
SOURCES = table_sources.SOURCE_MANIFEST
# The dedicated table a call of the FHMoE path names (`MoeProblem.extras`); which rows
# it has is this module's.
FHMOE_TABLE = str(CONFIGS / "tuned_fhmoe.csv")
# Read by Opus stage 2 into the launch metadata (`route_bucket_metadata`).
ROUTE_COLUMNS = (
    "route_bucket",
    "route_bucket_name",
    "expected_sorted_blocks",
    "expected_route_blocks",
    "min_sorted_blocks",
    "min_route_blocks",
    "max_sorted_blocks",
    "max_route_blocks",
)
_LOCAL = len(tuned_plans.LOCAL_KEY_COLUMNS)
_MAIN = len(tuned.INDEX_COLUMNS)
_ACT = tuned.INDEX_COLUMNS.index("act_type")
_TOKEN = tuned.INDEX_COLUMNS.index("token")
_PAD = tuned_plans.LOCAL_KEY_COLUMNS.index("intermediate_pad")
_WHOLE_COLUMNS = frozenset(
    {
        "cu_num",
        "token",
        "model_dim",
        "inter_dim",
        "expert",
        "topk",
        "shared_expert_id",
        "hidden_pad",
        "intermediate_pad",
    }
)
_BOOL_COLUMNS = frozenset({"use_g1u1", "doweight_stage1"})
# The groups of converted tables, each stale-checked and read where v2 reads it: the
# main tables, the FHMoE table (a call reads one of the two, `_dedicated`), the
# stage-2 FP8 tables (`stage2_fp8_read`) and the swiglu_limit tables.
MAIN, FHMOE, STAGE2_FP8, SWIGLU_LIMIT = "main", "fhmoe", "stage2_fp8", "swiglu_limit"


def shipped_sources():
    """`(main, fhmoe)`: the legacy files the default table merges and the FHMoE
    table."""
    return table_sources.shipped_sources(CONFIGS)


def stage2_fp8_sources():
    """The legacy files the stage-2 FP8 table merges."""
    return table_sources.stage2_fp8_sources(CONFIGS)


def stage2_fp8_read() -> bool:
    """Whether the legacy code reads the stage-2 FP8 table (`get_2stage_cfgs`): while
    AITER_FLYDSL_STAGE2_FP8=1 or AITER_MXFP4_INTERMEDIATE=1."""
    return _flydsl_stage2_fp8_enabled() or _mxfp4_intermediate_enabled()


def swiglu_limit_sources():
    """The legacy files the swiglu_limit table merges: the rows
    `gemm_moe_tune.py --swiglu_limit` tuned, each tagged with its limit
    (`limit_tag`)."""
    return table_sources.swiglu_limit_sources(CONFIGS)


def _model_fhmoe_tables() -> list:
    """The `model_configs/` FHMoE tables legacy merges into the FHMoE table."""
    return table_sources.model_fhmoe_tables(CONFIGS)


def model_key() -> str | None:
    """The model legacy scopes its tuned tables to (`AITER_CONFIGS.set_model_key`), or
    None: v2 reads that model's overlay of each table it reads (`_model_layer`)."""
    return AITER_CONFIGS.model_key


def model_keys() -> list:
    """The models with overlay tables (`model_configs/models/<key>/`)."""
    return table_sources.model_keys(CONFIGS)


def model_sources(key) -> tuple:
    """`(main, fhmoe, stage-2 FP8, swiglu_limit)`: the legacy files of model `key`'s
    overlay of each table, as legacy lays them over it."""
    return tuple(_model_files(g, key) for g in (MAIN, FHMOE, STAGE2_FP8, SWIGLU_LIMIT))


def _model_files(group, key) -> list:
    return table_sources.model_overlay_sources(CONFIGS, key, _power_names(group)[0])


@dataclass
class Table:
    # local key (`tuned_plans.LOCAL_KEY_COLUMNS` values) -> the legacy row's cells
    cells: dict = field(default_factory=dict)
    # main key with `act_type` disabled -> cells, the first row of each
    fallback: dict = field(default_factory=dict)
    # key (`tuned_plans.KEY_COLUMNS` values) -> {path: (structure names, candidates)}
    tuner: dict = field(default_factory=dict)
    # local key -> the cells of the CK row a FlyDSL row replaced (`flydsl_fallback`)
    replaced: dict = field(default_factory=dict)
    # key with the collective's columns -> the legacy comm_fused row's `CommCells`
    comm: dict = field(default_factory=dict)
    # (local key, whether a replaced row) -> the converted row's `_tag`, where it has
    # one (`tuned_plans.TAG`)
    tags: dict = field(default_factory=dict)

    def all_keys(self) -> set:
        blank = ("",) * (len(tuned_plans.KEY_COLUMNS) - _LOCAL)
        return {k + blank for k in self.cells} | set(self.tuner) | set(self.comm)


@dataclass(frozen=True)
class CommCells:
    """A legacy comm_fused row: its runner (`Params`: the family and the config's
    params, flat) and the cells of the a8w4 plan it runs with."""

    runner: object
    cells: dict


@dataclass(frozen=True)
class Found:
    """A key's rows in the table: the tuner's (structure names, candidates) per path
    tuned, and the legacy row's cells (None: no row), with the token tier they were
    found at, whether at the call's activation (not the activation-agnostic row),
    `(cells, tier)` of the CK row a FlyDSL row replaced in the same table, and the
    intermediate_pad the row is keyed on (0: none, it matches any pad)."""

    tuner: tuple = ()
    cells: dict | None = None
    tier: int | None = None
    exact: bool = False
    replaced: tuple = (None, None)
    pad: int = 0


def _blank(value) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def _disabled(key) -> tuple:
    return key[:_ACT] + (_ACT_TYPE_DISABLED_KEY,) + key[_ACT + 1 :]


def _at_token(key, token) -> tuple:
    return key[:_TOKEN] + (str(token),) + key[_TOKEN + 1 :]


def _with_pad(key, pad) -> tuple:
    return key[:_PAD] + (_key_text("intermediate_pad", pad),) + key[_PAD + 1 :]


def _falls_back(cells) -> bool:
    """Whether the legacy reader puts a row with `cells` in the activation-agnostic
    table (a blank kernel name, as pandas reads it, is none of these)."""
    name1 = cells["kernelName1"]
    return not (
        "moe_ck2stages" in ("" if _blank(name1) else str(name1))
        or _is_mxfp4_kname(name1)
        or _is_mxfp4_kname(cells["kernelName2"])
    )


def _fhmoe(key) -> bool:
    """Whether local `key` is an FHMoE key; a main-table row keyed on an
    intermediate_pad (`legacy_key`) sets only that column."""
    return any(key[_MAIN:_PAD] + key[_PAD + 1 : _LOCAL])


def _fallback(cells) -> dict:
    fallback = {}
    for key, row_cells in cells.items():
        if not _fhmoe(key) and _falls_back(row_cells):
            fallback.setdefault(_disabled(key), row_cells)
    return fallback


def _key_text(column, value) -> str:
    """A legacy table's key value as the key column holds it for the calls it equals
    (a value no call's equals gets one starting with "?")."""
    if column not in _WHOLE_COLUMNS | _BOOL_COLUMNS:
        return str(value)
    if isinstance(value, str):
        return f"?{value}"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return f"?{value!r}"
    if not number.is_integer():
        return f"?{value!r}"
    if column in _WHOLE_COLUMNS:
        return str(int(number))
    return str(bool(number)) if number in (0, 1) else f"?{value!r}"


def legacy_key(columns, key) -> tuple:
    """The local key of a legacy table's row keyed `key` on `columns`. A default-table
    row keyed on a nonzero intermediate_pad (`key` ends with it, `tuned.read_table`)
    holds the pad in its column."""
    text = tuple(_key_text(c, v) for c, v in zip(columns, key))
    text += ("",) * (_LOCAL - len(text))
    if len(key) == len(columns) + 1:
        text = _with_pad(text, key[-1])
    return text


def legacy_cells(row, where) -> dict:
    """The cells of a user's legacy tuned `row` (`where`: the file and key, for the
    error); raises for a row v2 cannot hold as cells."""
    from .convert import cells
    from .resolver import _no_stage2

    route = sorted(c for c in ROUTE_COLUMNS if not _blank(row.get(c)))
    if route:
        raise ValueError(f"{where}: Opus route columns v2 does not read: {route}")
    for column in ("kernelName1", "kernelName2"):
        value = row.get(column)
        if not _blank(value) and not isinstance(value, str):
            raise ValueError(f"{where}: {column} {value!r} is not a kernel name")
    for column in ("block_m", "ksplit"):
        value = row.get(column)
        if column in row and not (
            not isinstance(value, (str, bool))
            and not _blank(value)
            and float(value).is_integer()
        ):
            raise ValueError(f"{where}: {column} {value!r} is not a whole number")
    try:
        row_cells = cells(row)
    except (TypeError, ValueError, KeyError) as error:
        raise ValueError(f"{where}: {error!r}") from error
    if row_cells["run_1stage"] and not _no_stage2(row.get("kernelName2", "")):
        raise ValueError(
            f"{where}: a 1-stage row with kernelName2 {row['kernelName2']!r}, which "
            "v2 does not hold"
        )
    return row_cells


_COMM_MODES = ("ar", "rs")
_COMM_ENTRY_FIELDS = frozenset(
    {"family", "params", "tp", "add_shared", "gpu_model", "us"}
)


def _whole(value, what) -> int:
    if isinstance(value, bool) or not float(value).is_integer():
        raise ValueError(f"{what} {value!r} is not a whole number")
    return int(float(value))


def has_comm_configs(row) -> bool:
    """Whether legacy `row` has a `comm_fused_configs` value (`_comm_configs`)."""
    raw = row.get("comm_fused_configs")
    return not _blank(raw) and str(raw).strip() not in ("", "nan", "0")


def _check_runner(row, comm, tp, add_shared, entry) -> None:
    """Raise where legacy's winner table raises for the runner `entry` (`family`,
    `params`) of mode `comm` on legacy `row` (its key columns and `block_m`)."""
    from aiter.ops.flydsl.comm_fused_moe_host import ShapeKey, _config

    shape = ShapeKey(
        str(row["gfx"]),
        _whole(row["model_dim"], "model_dim"),
        _whole(row["inter_dim"], "inter_dim"),
        _whole(row["expert"], "expert"),
        _whole(row["topk"], "topk"),
        tp,
        add_shared=add_shared,
        comm=comm,
    )
    token = _whole(row["token"], "token")
    config = _config(entry, shape.kernel_shape(), token, comm)
    block_m = _whole(row["block_m"], "block_m")
    if config.sort_block_m != block_m:
        raise ValueError(
            f"comm_fused sort_block_m={config.sort_block_m} does not match "
            f"CSV block_m={block_m}"
        )


def legacy_comm_entries(row, where) -> list:
    """`[(tp, comm, add_shared, gpu_model, runner Params, us)]` of the
    `comm_fused_configs` of legacy tuned `row` (its key columns included; `where`: the
    file and key, for the error), checked as legacy's winner table checks them
    (`_winner_table`); raises where it raises."""
    from ..segments.base import Params

    if not has_comm_configs(row):
        return []
    try:
        configs = json.loads(row["comm_fused_configs"])
        if not isinstance(configs, dict):
            raise TypeError("comm_fused_configs must be a JSON object")
        unknown = sorted(set(configs) - set(_COMM_MODES))
        if unknown:
            raise ValueError(f"unsupported comm_fused modes: {unknown}")
        entries = []
        for comm, entry in configs.items():
            if not isinstance(entry, dict):
                raise TypeError(f"comm_fused_configs[{comm!r}] must be a JSON object")
            unknown = sorted(set(entry) - _COMM_ENTRY_FIELDS)
            if unknown:
                raise ValueError(
                    f"unsupported comm_fused_configs[{comm!r}] fields: {unknown}"
                )
            tp = _whole(entry["tp"], f"comm_fused_configs.{comm}.tp")
            add_shared = entry.get("add_shared")
            if not isinstance(add_shared, bool):
                raise TypeError(
                    f"comm_fused_configs[{comm!r}].add_shared must be boolean"
                )
            gpu_model = entry.get("gpu_model")
            if not isinstance(gpu_model, str) or not gpu_model.strip():
                raise ValueError(
                    f"comm_fused_configs[{comm!r}].gpu_model must be a non-empty string"
                )
            _check_runner(row, comm, tp, add_shared, entry)
            runner = Params(family=entry["family"], **entry["params"])
            entries.append(
                (
                    tp,
                    comm,
                    add_shared,
                    gpu_model.strip().lower(),
                    runner,
                    entry.get("us"),
                )
            )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{where}: {error}") from error
    return entries


def comm_row_text(row) -> str:
    """A comm_fused row (`comm_lookup`'s) as text, equal for equal rows."""
    if isinstance(row, CommCells):
        return json.dumps(
            {"runner": dict(row.runner), "cells": row.cells}, sort_keys=True
        )
    names, candidates = row
    return json.dumps(
        {
            "structure": list(names),
            "candidates": tuned_plans.encode_candidates(candidates),
        }
    )


@cached
def _segments(path) -> dict:
    from .. import paths

    registered = paths.registered()
    if path not in registered:
        raise ValueError(f"path {path!r} is not registered")
    return {s.name: s for s in registered[path].segments}


def _plan_cells(path, structure, candidates) -> dict:
    from .resolver import candidate_row

    segments = _segments(path)
    names = tuned_plans.structure_names(structure)
    unknown = [n for n in names if n not in segments]
    if unknown:
        raise ValueError(f"segments {unknown} are not on path {path}")
    row_cells = candidate_row([segments[n] for n in names], candidates)
    # Legacy's merged table reads `flat` as a float (its blank cells), and logs it.
    row_cells["flat"] = float(row_cells["flat"])
    return row_cells


def _row_cells(row) -> dict:
    """The cells of a legacy-mode plan row: those it holds (`tuned_plans.CELLS`), or
    its structure's candidate row."""
    if row.get(tuned_plans.CELLS):
        if row["structure"] or row["candidates"]:
            raise ValueError("cells with a structure or candidates")
        return tuned_plans.decode_cells(row[tuned_plans.CELLS])
    candidates = tuned_plans.decode_candidates(row["candidates"])
    return _plan_cells(row["path"], row["structure"], candidates)


def _check_plan_runner(key, runner, cells) -> None:
    """Raise for a legacy comm_fused plan row (22-column `key`) whose collective
    columns or `runner` legacy's winner table would reject."""
    named = dict(zip(tuned_plans.KEY_COLUMNS, key))
    if named["add_shared"] not in ("True", "False"):
        raise TypeError(f"add_shared {named['add_shared']!r} is not True or False")
    if (
        not named["gpu_model"].strip()
        or named["gpu_model"] != named["gpu_model"].lower()
    ):
        raise ValueError(f"gpu_model {named['gpu_model']!r} is not a lowercase name")
    params = dict(runner)
    entry = {"family": params.pop("family", None), "params": params}
    tp = _whole(named["tp"], "tp")
    add_shared = named["add_shared"] == "True"
    _check_runner({**named, **cells}, named["comm"], tp, add_shared, entry)


def _plan_table(text, name) -> Table:
    return _rows_table(tuned_plans.read_rows(text, name), name)


def base_tag(tag) -> str:
    """The tag of the row a replaced row's tag (`<tag>;flydsl_fallback`) pairs with."""
    return tag.removesuffix(f";{tuned.FLYDSL_FALLBACK_TAG}")


def _tagged_tables(text, name) -> dict:
    """`{tag: Table}` of a plan file whose rows of one key differ by tag (the
    swiglu_limit table): each tag's rows, its replaced rows (`<tag>;flydsl_fallback`)
    among them."""
    by_tag = {}
    for row in tuned_plans.read_rows(text, name):
        tag = base_tag(row.get(tuned_plans.TAG) or "")
        by_tag.setdefault(tag, []).append(row)
    return {tag: _rows_table(rows, name) for tag, rows in by_tag.items()}


def _rows_table(rows, name) -> Table:
    table, seen = Table(), set()
    for row in rows:
        key = tuple(row[c] for c in tuned_plans.KEY_COLUMNS)
        replaced = row.get("mode") == tuned_plans.REPLACED_MODE
        if (key, row["path"], replaced) in seen:
            raise ValueError(f"{name}: two rows for {key} on {row['path']}")
        seen.add((key, row["path"], replaced))
        tag = row.get(tuned_plans.TAG) or ""
        legacy_row = row.get("mode") in (
            tuned_plans.LEGACY_MODE,
            tuned_plans.REPLACED_MODE,
        )
        if tag and not legacy_row:
            raise ValueError(f"{name}: a tag on the tuner's row of {key}")
        if tag and not any(key[_LOCAL:]):
            table.tags[key[:_LOCAL], replaced] = tag
        try:
            if replaced:
                row_cells = _row_cells(row)
                held = table.replaced.setdefault(key[:_LOCAL], row_cells)
                if held != row_cells:
                    raise ValueError(f"replaced rows of different cells: {held}")
                continue
            if row.get("mode") != tuned_plans.LEGACY_MODE:
                table.tuner.setdefault(key, {})[row["path"]] = (
                    tuned_plans.structure_names(row["structure"]),
                    (
                        tuned_plans.decode_candidates(row["candidates"])
                        if row["candidates"]
                        else {}
                    ),
                )
                continue
            comm_fused = row["path"] == tuned_plans.COMM_FUSED_PATH
            if any(key[_LOCAL:]) and not all(key[_LOCAL:]):
                raise ValueError("a legacy row with some collective columns blank")
            if comm_fused != any(key[_LOCAL:]):
                raise ValueError(
                    "a legacy comm_fused row without collective columns"
                    if comm_fused
                    else "a legacy row with collective columns"
                )
            if comm_fused:
                candidates = tuned_plans.decode_candidates(row["candidates"])
                runner = candidates.pop(tuned_plans.RUNNER, None)
                if runner is None:
                    raise ValueError("a legacy comm_fused row without a runner")
                cells = _plan_cells(
                    tuned_plans.COMM_FUSED_LOCAL_PATH, row["structure"], candidates
                )
                _check_plan_runner(key, runner, cells)
                table.comm[key] = CommCells(runner, cells)
                continue
            row_cells = _row_cells(row)
        except (TypeError, ValueError, KeyError) as error:
            raise ValueError(f"{name}: the row of {key} on {row['path']}: {error}")
        held = table.cells.setdefault(key[:_LOCAL], row_cells)
        if held != row_cells:
            raise ValueError(
                f"{name}: the rows of {key[:_LOCAL]} hold different cells: "
                f"{held} and {row_cells} (on {row['path']})"
            )
    table.fallback = _fallback(table.cells)
    return table


def _rows_with_comm_configs(name) -> int:
    with open(name, newline="") as f:
        return sum(has_comm_configs(row) for row in csv.DictReader(f))


def _legacy_table(name, header, tag=None) -> Table:
    """The rows of legacy table `name` (columns `header`) the legacy reader reads, of
    swiglu_limit `tag` if given (their replaced rows: `<tag>;flydsl_fallback`)."""
    missing = [c for c in tuned.DEDICATED_INDEX_COLUMNS if c not in header]
    # A main table may hold intermediate_pad alone, for its rows keyed on a pad.
    pad_only = set(tuned.DEDICATED_INDEX_COLUMNS) - set(missing) == {"intermediate_pad"}
    if 0 < len(missing) < len(tuned.DEDICATED_INDEX_COLUMNS) and not pad_only:
        raise ValueError(
            f"{name} has some of the FHMoE key columns but not {', '.join(missing)}, "
            "which legacy's FHMoE reader requires"
        )
    dedicated = not missing
    columns = tuned.index_columns(dedicated)
    primary, fallback = tuned.read_table(name, columns, dedicated, tag)
    table, held = Table(), 0
    for key, row in primary.items():
        text = legacy_key(columns, key)
        where = f"{name}: the row of {key}"
        table.cells[text] = legacy_cells(row, where)
        if dedicated and has_comm_configs(row):
            raise ValueError(
                f"{where}: comm_fused_configs in an FHMoE table, which legacy does not "
                "read"
            )
        held += has_comm_configs(row)
        entries = legacy_comm_entries({**dict(zip(columns, key)), **row}, where)
        for tp, comm, add_shared, gpu_model, runner, _ in entries:
            collective = (str(tp), comm, str(add_shared), gpu_model)
            table.comm[text + collective] = CommCells(runner, table.cells[text])
    if tag is None and held != _rows_with_comm_configs(name):
        raise ValueError(
            f"{name}: comm_fused_configs on rows the reader drops (a flydsl_fallback "
            "row, or the second of two rows of a key), which legacy's winner table reads"
        )
    for key, row in fallback.items():
        text = legacy_key(columns, key)
        table.fallback[text] = legacy_cells(row, f"{name}: the row of {key}")
    if not dedicated:
        replaced_tag = tuned.FLYDSL_FALLBACK_TAG
        replaced, _ = tuned.read_table(
            name, columns, False, tag=f"{tag};{replaced_tag}" if tag else replaced_tag
        )
        for key, row in replaced.items():
            text = legacy_key(columns, key)
            table.replaced[text] = legacy_cells(row, f"{name}: the row of {key}")
    return table


def _combine(tables, names) -> Table:
    """One table of `tables` (named `names`, for the error); a key in two raises, as
    does a replaced row without its table's row of the key (so that it pairs with that
    row only); the fallback takes the tables' in order."""
    combined, owner = Table(), {}
    for table, name in zip(tables, names):
        alone = sorted(k for k in table.replaced if k not in table.cells)
        if alone:
            raise ValueError(
                f"{name}: flydsl_fallback rows without the row of their key "
                f"({len(alone)}), e.g. {dict(zip(tuned_plans.KEY_COLUMNS, alone[0]))}"
            )
        both = sorted(k for k in table.all_keys() if k in owner)
        if both:
            raise ValueError(
                f"keys in both {owner[both[0]]} and {name} ({len(both)}), e.g. "
                f"{dict(zip(tuned_plans.KEY_COLUMNS, both[0]))}"
            )
        owner.update(dict.fromkeys(table.all_keys(), name))
        combined.cells.update(table.cells)
        combined.replaced.update(table.replaced)
        for key, by_path in table.tuner.items():
            combined.tuner[key] = dict(by_path)
        combined.comm.update(table.comm)
        combined.tags.update(table.tags)
        for key, row_cells in table.fallback.items():
            combined.fallback.setdefault(key, row_cells)
    return combined


def _sha256(path) -> str:
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def _group_files(group) -> list:
    if group == STAGE2_FP8:
        return stage2_fp8_sources()
    if group == SWIGLU_LIMIT:
        return swiglu_limit_sources()
    main, fhmoe = shipped_sources()
    return [fhmoe] if group == FHMOE else main


def _model_of(source) -> str | None:
    """The model whose overlay legacy file `source` (relative to `CONFIGS`) is, or
    None."""
    path = pathlib.PurePosixPath(source)
    if path.parent.parent == pathlib.PurePosixPath(table_sources.MODEL_OVERLAYS):
        return path.parent.name
    return None


def _merges(source, name) -> bool:
    """Whether the table `name` merges legacy file `source` (relative to `CONFIGS`), or
    lays it over (a model's overlay), by the legacy table's source glob, whether or not
    the file is there."""
    path = pathlib.PurePosixPath(source)
    if path.parent == pathlib.PurePosixPath("model_configs") or _model_of(source):
        return name in path.name and "untuned" not in path.name
    return source == f"{name}.csv"


def _group_of(source) -> str:
    """The group of a `SOURCES` row's legacy file, by its name: a removed file stays
    stale in its own group."""
    overlay = _model_of(source) is not None
    if source == "tuned_fhmoe.csv" or (overlay and _merges(source, power.FHMOE)):
        return FHMOE
    for group, name in (
        (STAGE2_FP8, "tuned_stage2_fp8_fmoe"),
        (SWIGLU_LIMIT, power.SWIGLU_LIMIT),
    ):
        if _merges(source, name):
            return group
    return MAIN


def _manifest(group, key=None) -> list:
    """The `SOURCES` rows `(source, sha256)` of a group of tables, or of model `key`'s
    overlay of it."""
    with open(CONVERTED / SOURCES, newline="") as f:
        rows = [(r["source"], r["sha256"]) for r in csv.DictReader(f)]
    return [
        (s, sha) for s, sha in rows if _model_of(s) == key and _group_of(s) == group
    ]


def _stale_copies(listed, files) -> list:
    """Each legacy file of `files` (paths) or of the `SOURCES` rows `listed` whose
    converted copy is stale, with why."""
    legacy = [p.relative_to(CONFIGS).as_posix() for p in files]
    names = {s for s, _ in listed}
    stale = [f"{s} (not converted)" for s in legacy if s not in names]
    for source, sha in listed:
        path = CONFIGS / source
        if source not in legacy or not path.is_file():
            stale.append(f"{source} (gone)")
        elif _sha256(path) != sha:
            stale.append(f"{source} (changed)")
    return stale


@functools.cache
def _group(group) -> tuple:
    """`(listed, stale)` of a group of tables (`MAIN`, `FHMOE`, `STAGE2_FP8`,
    `SWIGLU_LIMIT`):
    their `SOURCES` rows `(source, sha256)`, and each of their legacy files whose
    converted copy is stale, with why."""
    listed = _manifest(group)
    stale = []
    if group == FHMOE:
        stale += [
            f"{p.relative_to(CONFIGS).as_posix()} (legacy merges it into its FHMoE "
            f"table; v2 converts no model_configs FHMoE table: name it in "
            f"{envs.AITER_MOEV2_TUNED_TABLE})"
            for p in _model_fhmoe_tables()
        ]
    stale += _stale_copies(listed, _group_files(group))
    return tuple(listed), tuple(stale)


@functools.cache
def _model_group(group, key) -> tuple:
    """`(listed, stale)` of model `key`'s overlay of a group of tables, as `_group`
    gives them for the group."""
    listed = _manifest(group, key)
    return tuple(listed), tuple(_stale_copies(listed, _model_files(group, key)))


def _model_stale(group) -> tuple:
    """`_model_group`'s stale files for the model `model_key` names (empty: none)."""
    key = model_key()
    return _model_group(group, key)[1] if key else ()


def stale_message(stale) -> str:
    power_copies = any(s.startswith(f"{power.POWER_CONFIG_DIRNAME}/") for s in stale)
    return (
        f"the converted tuned tables v2 reads do not match the legacy tables they come "
        f"from: {', '.join(stale)}; regenerate them in an aiter checkout with python "
        "tests/moe_dispatch/convert_tables.py --update"
        + (
            " (power tables: python -m aiter.moev2.dispatch.power)"
            if power_copies
            else ""
        )
    )


def _listed(group) -> tuple:
    """One group's `SOURCES` rows (`_group`); raises when it is stale."""
    listed, stale = _group(group)
    if stale:
        raise ValueError(stale_message(stale))
    return listed


def _read_groups(swiglu_limit, fhmoe) -> list:
    """The groups of tables v2 reads for a call (`stale`)."""
    files, mode = envs.tuned_table()
    groups = [] if files and mode == "replace" else [FHMOE if fhmoe else MAIN]
    if not fhmoe and stage2_fp8_read():
        groups.append(STAGE2_FP8)
    if swiglu_limit:
        groups.append(SWIGLU_LIMIT)
    return groups


def stale(swiglu_limit=False, fhmoe=False) -> tuple:
    """Each legacy file whose converted copy v2 would read is stale, with why (empty:
    none): the main tables, or for a call that names the FHMoE table (`fhmoe`) that
    table, the set model's overlay of them (`model_key`) and their power tables while
    AITER_SELECT=power (`power`), unless `AITER_MOEV2_TUNED_TABLE_MODE` is replace;
    except for such a call, the stage-2 FP8 tables and theirs while legacy reads them
    (`stage2_fp8_read`); the swiglu_limit tables and theirs for a call that reads them
    (`swiglu_limit`: a `limit_tag`)."""
    return tuple(
        why
        for group in _read_groups(swiglu_limit, fhmoe)
        for why in _group(group)[1] + _model_stale(group) + _power(group)[1]
    )


def stale_power(swiglu_limit=False, fhmoe=False) -> tuple:
    """The power tables of `stale`: each legacy power table v2 would read under
    AITER_SELECT=power without a current v2 copy, with why."""
    return tuple(
        why for group in _read_groups(swiglu_limit, fhmoe) for why in _power(group)[1]
    )


def power_stale_message(stale) -> str:
    """Why v2 cannot read the power tables `stale` (`stale_power`)."""
    return (
        f"the power tables {', '.join(stale)} have no current v2 copy; convert "
        f"them with {power.COMMAND} (the MoE tuner does after a power tune)"
    )


# The legacy variables naming each group's files.
_GROUP_VARIABLES = {
    MAIN: ("AITER_CONFIG_FMOE",),
    FHMOE: ("AITER_CONFIG_FHMOE",),
    STAGE2_FP8: ("AITER_CONFIG_FMOE_STAGE2_FP8",),
    SWIGLU_LIMIT: (envs.LEGACY_SWIGLU_LIMIT_TABLE,),
}


def _unreadable(group) -> tuple:
    """Why v2 cannot read a group of tables (empty: it can): a legacy variable naming
    them is set (`envs.legacy_variable_set`), or a converted copy (the set model's
    overlay's too), or a power copy under AITER_SELECT=power, is stale.
    `paths.route_to_v2` raises for the calls it routes; callers that run v2 without it
    (`MoeEngine`, `aiter.moev2.api`) raise when they read the group
    (`_check_readable`)."""
    named = tuple(
        f"{n} set" for n in _GROUP_VARIABLES[group] if envs.legacy_variable_set(n)
    )
    return named + _group(group)[1] + _model_stale(group) + _power(group)[1]


def _check_readable(group):
    """Raises, as `paths.route_to_v2` does, where v2 cannot read a group of tables
    (`_unreadable`): it reads neither the legacy code's files nor a stale copy."""
    named = [n for n in _GROUP_VARIABLES[group] if envs.legacy_variable_set(n)]
    if named:
        names = ", ".join(named)
        remedy = f"unset {names}"
        if group in (MAIN, FHMOE):
            remedy = (
                f"name the same files in {envs.AITER_MOEV2_TUNED_TABLE} with "
                f"{envs.AITER_MOEV2_TUNED_TABLE_MODE}=replace, which both then read, "
                f"or {remedy}"
            )
        raise ValueError(
            f"{names} set: aiter.moev2 reads only its converted copy of that table; "
            f"{remedy}"
        )
    stale = _group(group)[1] + _model_stale(group)
    if stale:
        raise ValueError(stale_message(stale))
    stale = _power(group)[1]
    if stale:
        raise ValueError(power_stale_message(stale))


def _header(name) -> list:
    with open(name, newline="") as f:
        return next(csv.reader(f), [])


def _power_names(group) -> tuple:
    return {
        MAIN: ("tuned_fmoe",),
        FHMOE: (power.FHMOE,),
        STAGE2_FP8: ("tuned_stage2_fp8_fmoe",),
        SWIGLU_LIMIT: (power.SWIGLU_LIMIT,),
    }[group]


@cached
def _power(group) -> tuple:
    """`({name: (tables, shape columns)}, stale, sha256)` of a group's converted power
    tables while AITER_SELECT=power (tables: a `Table`, or for the swiglu_limit table
    `{tag: Table}`, `_tagged_tables`), and each legacy power table without a current
    copy, with why."""
    if not power.enabled():
        return {}, (), ""
    listed, digest = power.listed(), hashlib.sha256()
    tables, stale = {}, []
    for name in _power_names(group):
        why = power.stale(name)
        stale += why
        if why or not power.legacy_files(name):
            continue
        path = power.converted() / f"{name}.csv"
        data = path.read_bytes()
        digest.update(data)
        read = _tagged_tables if group == SWIGLU_LIMIT else _plan_table
        tables[name] = read(data.decode(), str(path)), listed[name][1]
    return tables, tuple(stale), digest.hexdigest()


def _power_tables(group) -> dict:
    """`_power`'s tables; raises when one is stale."""
    tables, stale, _ = _power(group)
    if stale:
        raise ValueError(power_stale_message(stale))
    return tables


@dataclass(frozen=True)
class _Row:
    """A table's row as the tables are laid over each other (`_laid`): its local key,
    whether a replaced row, its cells and `_tag`, and its comm_fused rows `(key,
    CommCells)`."""

    key: tuple
    replaced: bool
    cells: dict
    tag: str = ""
    comm: tuple = ()


def _rows(table) -> list:
    """`table`'s rows in its order, the replaced rows after the others."""
    comm = {}
    for key, row in table.comm.items():
        comm.setdefault(key[:_LOCAL], []).append((key, row))
    return [
        *(
            _Row(k, False, v, table.tags.get((k, False), ""), tuple(comm.get(k, ())))
            for k, v in table.cells.items()
        ),
        *(
            _Row(k, True, v, table.tags.get((k, True), ""))
            for k, v in table.replaced.items()
        ),
    ]


def _table(rows, tuner, dedicated=False) -> Table:
    """The table legacy's reader reads from `rows` in their order: the first row of
    each key, and of each key among the replaced rows, with its tag and comm_fused
    rows; the activation-agnostic row of a key the first that falls back of every row,
    one a later row of its key hides included. Two rows of a key raise in a dedicated
    table (the FHMoE table: `dedicated`), as its reader raises."""
    out = Table(tuner=dict(tuner))
    for row in rows:
        held = out.replaced if row.replaced else out.cells
        if row.key not in held:
            held[row.key] = row.cells
            if row.tag:
                out.tags[row.key, row.replaced] = row.tag
            out.comm.update(row.comm)
        elif dedicated and not row.replaced:
            key = dict(zip(tuned_plans.LOCAL_KEY_COLUMNS, row.key))
            raise ValueError(f"two rows of the dedicated FHMoE key {key}")
        if not row.replaced and not _fhmoe(row.key) and _falls_back(row.cells):
            out.fallback.setdefault(_disabled(row.key), row.cells)
    return out


def _row_shape(shape):
    """`of(row)`: a row's shape, its values of the columns `shape` (`_tag` among them
    where it is one)."""
    tagged = "_tag" in shape
    at = [tuned_plans.LOCAL_KEY_COLUMNS.index(c) for c in shape if c != "_tag"]
    return lambda row: tuple(row.key[i] for i in at) + ((row.tag,) if tagged else ())


def _model_layer(rows, laid, shape, covered=None) -> list:
    """`rows` under a model's overlay rows `laid` as legacy lays them
    (`AITER_CONFIG._apply_model_overlay`): `laid` first, then the rows of each shape
    (the columns `shape`, `_model_shape`; None: legacy compares none) no overlay row
    has (`covered`, by default `laid`'s shapes)."""
    if shape is None:
        return [*laid, *rows]
    of = _row_shape(shape)
    if covered is None:
        covered = {of(r) for r in laid}
    return [*laid, *(r for r in rows if of(r) not in covered)]


def _power_layer(rows, laid, shape, dedicated, covered=None) -> list:
    """`rows` under the power rows `laid` as legacy's AITER_SELECT=power overlay lays
    them over its table (the main table, or the FHMoE table: `dedicated`;
    `power_configs._overlay_power_tables`): without that table's rows of each shape
    (the columns `shape`, `_tag` among them when the power table has the column) a
    power row has (`covered`, by default `laid`'s), `laid` after them."""
    of = _row_shape(shape)
    if covered is None:
        covered = {of(r) for r in laid}
    return [
        *(r for r in rows if _fhmoe(r.key) != dedicated or of(r) not in covered),
        *laid,
    ]


@functools.cache
def _model_shape(group, key) -> tuple | None:
    """The columns legacy compares rows by when it lays model `key`'s overlay over a
    group of tables (`_shape_dedup_keys`): the untuned table's, cu_num, and gfx,
    `_tag` and intermediate_pad where a file of the merge has the column; None without
    an untuned table, where it compares none."""
    stem = _power_names(group)[0]
    untuned = CONFIGS / f"{'untuned'.join(stem.rsplit('tuned', 1))}.csv"
    if not untuned.is_file():
        return None
    files = [
        p for p in (*_group_files(group), *_model_files(group, key)) if p.is_file()
    ]
    merged = set().union(*(_header(p) for p in files))
    shape = _header(untuned)
    shape += [
        c for c in ("cu_num", "gfx", "_tag", "intermediate_pad") if c not in shape
    ]
    return tuple(c for c in shape if c in merged)


def _model_overlay(group) -> tuple:
    """`(laid, shape)`: the set model's converted overlay of a group of tables (a
    `Table`, or `{limit tag: Table}` for the swiglu_limit tables; None: no model is
    set, or it has none) and the columns its rows replace shipped rows by
    (`_model_shape`)."""
    key = model_key()
    if not key:
        return None, None
    laid = _model_shipped(group, key)[0]
    return laid, None if laid is None else _model_shape(group, key)


def _laid(table, group, dedicated=False) -> Table:
    """`table`, the shipped tables of a group, as legacy reads its own: under the set
    model's overlay (`_model_layer`), then under the power tables while
    AITER_SELECT=power (`_power_layer`)."""
    laid, shape = _model_overlay(group)
    powers = list(_power_tables(group).values())
    if laid is None and not powers:
        return table
    rows = _rows(table)
    if laid is not None:
        rows = _model_layer(rows, _rows(laid), shape)
    for power_table, power_shape in powers:
        rows = _power_layer(rows, _rows(power_table), power_shape, dedicated)
    return _table(rows, table.tuner, dedicated)


@cached
def _default(fhmoe=False) -> Table:
    """The shipped main tables, or the FHMoE table (`fhmoe`: for a call that names it),
    under the set model's overlay and the power table while AITER_SELECT=power
    (`_laid`); raises where v2 cannot read them (`_check_readable`)."""
    group = FHMOE if fhmoe else MAIN
    _check_readable(group)
    return _laid(_shipped(group)[0], group, fhmoe)


@cached
def _default_fp8() -> Table:
    """The shipped stage-2 FP8 tables, under the set model's overlay and theirs while
    AITER_SELECT=power (`_laid`); raises where v2 cannot read them
    (`_check_readable`)."""
    _check_readable(STAGE2_FP8)
    return _laid(_shipped_fp8()[0], STAGE2_FP8)


@cached
def _default_limit() -> dict:
    """`{limit tag: Table}` of the shipped swiglu_limit tables, under the set model's
    overlay and theirs while AITER_SELECT=power: legacy lays each over the merged
    table, rows of every tag together, then reads one tag's rows. Raises where v2
    cannot read them (`_check_readable`)."""
    _check_readable(SWIGLU_LIMIT)
    tables = dict(_shipped_limit()[0])
    laid, shape = _model_overlay(SWIGLU_LIMIT)
    powers = []
    for power_tables, power_shape in _power_tables(SWIGLU_LIMIT).values():
        by_tag = {tag: _rows(t) for tag, t in power_tables.items()}
        powers.append((by_tag, power_shape, _shapes(by_tag, power_shape)))
    if laid is None and not powers:
        return tables
    overlay = {} if laid is None else {tag: _rows(t) for tag, t in laid.items()}
    covered = None if shape is None else _shapes(overlay, shape)
    out = {}
    for tag in {*tables, *overlay, *(t for by_tag, _, _ in powers for t in by_tag)}:
        base = tables.get(tag, Table())
        rows = _rows(base)
        if laid is not None:
            rows = _model_layer(rows, overlay.get(tag, []), shape, covered)
        for by_tag, power_shape, power_covered in powers:
            laid_rows = by_tag.get(tag, [])
            rows = _power_layer(rows, laid_rows, power_shape, False, power_covered)
        out[tag] = _table(rows, base.tuner)
    return out


def _shapes(by_tag, shape) -> set:
    """The shapes (the columns `shape`) of the rows of every tag of `{tag: rows}`: a
    layer laid over the swiglu_limit tables covers each tag's rows by them."""
    of = _row_shape(shape)
    return {of(r) for rows in by_tag.values() for r in rows}


def _read_converted(sources) -> tuple:
    digest, tables = hashlib.sha256(), []
    for source in sources:
        data = (CONVERTED / source).read_bytes()
        digest.update(data)
        tables.append(_plan_table(data.decode(), str(CONVERTED / source)))
    return _combine(tables, list(sources)), digest.hexdigest()


def _read_tagged(sources) -> tuple:
    """`({limit tag: Table}, sha256)` of the converted swiglu_limit tables `sources`."""
    digest, by_tag = hashlib.sha256(), {}
    for source in sources:
        data = (CONVERTED / source).read_bytes()
        digest.update(data)
        for tag, table in _tagged_tables(
            data.decode(), str(CONVERTED / source)
        ).items():
            by_tag.setdefault(tag, []).append((table, source))
    tables = {
        tag: _combine([t for t, _ in held], [n for _, n in held])
        for tag, held in by_tag.items()
    }
    return tables, digest.hexdigest()


@functools.cache
def _shipped(group=MAIN) -> tuple:
    """`(Table, sha256 of the converted files)` of the shipped main tables, or of the
    FHMoE table (`group` `FHMOE`); raises when they are stale."""
    return _read_converted([s for s, _ in _listed(group)])


@functools.cache
def _shipped_fp8() -> tuple:
    """`(Table, sha256 of the converted files)` of the shipped stage-2 FP8 tables;
    raises when they are stale."""
    return _read_converted([s for s, _ in _listed(STAGE2_FP8)])


@functools.cache
def _shipped_limit() -> tuple:
    """`({limit tag: Table}, sha256 of the converted files)` of the shipped swiglu_limit
    tables; raises when they are stale."""
    return _read_tagged([s for s, _ in _listed(SWIGLU_LIMIT)])


@functools.cache
def _model_shipped(group, key) -> tuple:
    """`(tables, sha256 of the converted files)` of model `key`'s converted overlay of
    a group of tables, as `_shipped`, `_shipped_fp8` and `_shipped_limit` give the
    group's (None, "": the model has none); raises when it is stale."""
    listed, stale = _model_group(group, key)
    if stale:
        raise ValueError(stale_message(stale))
    sources = [s for s, _ in listed]
    if not sources:
        return None, ""
    if group == SWIGLU_LIMIT:
        return _read_tagged(sources)
    return _read_converted(sources)


@cached
def _user_file(name) -> tuple:
    """`(Table, sha256)` of a file `AITER_MOEV2_TUNED_TABLE` names, as read once."""
    data = pathlib.Path(name).read_bytes()
    text = data.decode()
    header = next(csv.reader(io.StringIO(text, newline="")), [])
    if tuned_plans.is_plan_file(header):
        table = _plan_table(text, name)
    elif "kernelName1" in header:
        table = _legacy_table(name, header)
    else:
        raise ValueError(
            f"{name} is neither a v2 plan file (columns structure, candidates) nor a "
            "legacy tuned table (column kernelName1)"
        )
    return table, hashlib.sha256(data).hexdigest()


def _check_variables(fhmoe=False):
    """Raises while a legacy tuned-table variable the legacy code reads for the call
    (`envs.legacy_tuned_tables`; `fhmoe`: a call that names the FHMoE table) is set with
    `AITER_MOEV2_TUNED_TABLE`, whatever its mode: the legacy entry points take such
    calls back (`paths.route_to_v2`), and the legacy code does not read the latter."""
    legacy = envs.legacy_tuned_tables(fhmoe)
    if legacy and envs.tuned_table_files():
        raise ValueError(
            f"{', '.join(legacy)} and {envs.AITER_MOEV2_TUNED_TABLE} are both set; "
            f"v2 reads only {envs.AITER_MOEV2_TUNED_TABLE}: unset {', '.join(legacy)}"
        )


@cached
def _active(fhmoe=False) -> tuple:
    """The tables a key of a call is looked up in, in order (`fhmoe`: a call that names
    the FHMoE table)."""
    _check_variables(fhmoe)
    files, mode = envs.tuned_table()
    if not files:
        return (_default(fhmoe),)
    user = _combine([_user_file(f)[0] for f in files], files)
    if mode == "replace":
        return (user,)
    if mode == "override":
        return (user, _default(fhmoe))
    return (_combine([_default(fhmoe), user], ["the shipped tables", "the user's"]),)


def _cells(cells, fallback, problem, key) -> tuple:
    """`(cells, tier, exact)`: the legacy `_lookup_cfg` over `cells` and its
    activation-agnostic `fallback` with the local key `key` of `problem`, the token tier
    it ends at and whether the row is the call's activation's (None, the tier, False:
    no row)."""
    found = cells.get(key)
    token = problem.shape.m
    if _dedicated(problem):
        return found, token, found is not None
    if found is not None:
        return found, token, True
    found = fallback.get(_disabled(key))
    tier = token
    if found is None and token > _PADDED_M_TIERS[0]:
        index = _PADDED_M_TIERS.index(token) if token in _PADDED_M_TIERS else -1
        for tier in reversed(_PADDED_M_TIERS[:index]):
            at = _at_token(key, tier)
            if at in cells:
                return cells[at], tier, True
            found = fallback.get(_disabled(at))
            if found is not None:
                break
    return found, tier, False


def _merged_cells(tables, problem, key) -> tuple:
    """`(table, cells, tier, exact)`: `_cells` over `tables` as one table in which the
    earlier table's row of a key wins, with the table the row comes from, or None."""
    token = problem.shape.m

    def exact(at):
        return next(((t, t.cells[at]) for t in tables if at in t.cells), None)

    def agnostic(at):
        at = _disabled(at)
        return next(((t, t.fallback[at]) for t in tables if at in t.fallback), None)

    # Override mode (the user's tables, then the shipped ones) is one merged table in
    # which the user's row wins key by key, not "the first table with any hit": each
    # step of the legacy order (exact key, activation-agnostic row, then each smaller
    # token tier, exact before agnostic) asks every table, the user's first, before the
    # next step. So a shipped exact row beats a user's activation-agnostic or
    # smaller-tier row, and a user's row beats the shipped row at the same step.
    hit = exact(key)
    if hit is not None:
        return (*hit, token, True)
    if _dedicated(problem):
        return None
    hit = agnostic(key)
    if hit is not None:
        return (*hit, token, False)
    if token > _PADDED_M_TIERS[0]:
        index = _PADDED_M_TIERS.index(token) if token in _PADDED_M_TIERS else -1
        for tier in reversed(_PADDED_M_TIERS[:index]):
            at = _at_token(key, tier)
            hit = exact(at)
            if hit is not None:
                return (*hit, tier, True)
            hit = agnostic(at)
            if hit is not None:
                return (*hit, tier, False)
    return None


def _padded_cells(tables, problem, key) -> tuple | None:
    """`(table, cells, tier, exact)` of the main-table row keyed on the call's nonzero
    intermediate_pad (the legacy `_lookup_padded_cfg`: the call's activation, then the
    activation-agnostic row, at the call's token count only), or None."""
    pad = problem.layout.intermediate_pad
    if not pad or _dedicated(problem):
        return None
    at = _with_pad(key, pad)
    hit = next(((t, t.cells[at]) for t in tables if at in t.cells), None)
    if hit is not None:
        return (*hit, problem.shape.m, True)
    at = _disabled(at)
    hit = next(((t, t.fallback[at]) for t in tables if at in t.fallback), None)
    if hit is not None:
        return (*hit, problem.shape.m, False)
    return None


def _dedicated(problem) -> bool:
    """Whether `problem` names the dedicated FHMoE table (an FHMoE call may read the main
    table instead)."""
    return problem.extras.get("tuned_table") is not None


@cached
def _online() -> dict:
    """`{"table": Table}`: the rows `read_online` last read after an online tune, else
    empty; a new one after `tuned.clear_cache()`."""
    return {}


def read_online(path, keys) -> None:
    """Read the legacy table `path` an online tune wrote into (`online.tune`), all of it,
    or with `keys` (local keys: those tuned in this process) only their rows: `lookup`
    looks a problem without a dedicated table up in them after the other tables, as
    legacy, which reads it again after a tune, finds the rows the tunes added. Its other
    rows are legacy's merge of the shipped tables and the rows other processes tuned,
    which `AITER_MOEV2_TUNED_TABLE_MODE=replace` leaves out."""
    table = _legacy_table(path, _header(path))
    if keys is None:
        _online()["table"] = table
        return
    cells = {k: v for k, v in table.cells.items() if k in keys}
    _online()["table"] = Table(
        cells=cells,
        fallback=_fallback(cells),
        tuner={k: v for k, v in table.tuner.items() if k[:_LOCAL] in keys},
        replaced={k: v for k, v in table.replaced.items() if k in keys},
        tags={k: v for k, v in table.tags.items() if k[0] in keys},
    )


def lookup(problem) -> Found:
    """`problem`'s rows in the tables as one table (`_merged_cells`; the user's row of a
    key wins in override mode; the rows online tunes added, `read_online`),
    with the tuner's rows of the first table that has any for the exact key. The tuner's
    rows are not looked up for a problem with a collective or a tail (the tuner tunes
    neither) and leave out comm_fused rows. Raises when a table cannot be read."""
    key = tuned_plans.key_values(problem)
    tables = _active(_dedicated(problem))
    online = _online().get("table")
    if online is not None and not _dedicated(problem):
        tables += (online,)
    tuner = ()
    if problem.parallel is None and problem.tail is None:
        for table in tables:
            by_path = table.tuner.get(key, {})
            tuner = tuple(
                v for p, v in by_path.items() if p != tuned_plans.COMM_FUSED_PATH
            )
            if tuner:
                break
    hit = _padded_cells(tables, problem, key[:_LOCAL])
    pad = 0 if hit is None else problem.layout.intermediate_pad
    if hit is None:
        hit = _merged_cells(tables, problem, key[:_LOCAL])
    if hit is None:
        return Found(tuner)
    table, cells, tier, exact = hit
    replaced = (None, None)
    # The CK row a FlyDSL row replaced pairs with that row: from the table it comes from.
    row, at, _ = _cells(
        table.replaced, _fallback(table.replaced), problem, key[:_LOCAL]
    )
    if row is not None:
        replaced = (dict(row), at)
    return Found(tuner, dict(cells), tier, exact, replaced, pad)


def stage2_fp8(problem) -> tuple:
    """`(cells, tier)` of `problem`'s stage-2 FP8 row (`stage2_fp8_read`; exact
    activation only: through the activation-agnostic row, a Silu row would replace the
    main row of another activation) and the tier it was found at, or `(None, None)`."""
    _check_variables()
    key = tuned_plans.key_values(problem)[:_LOCAL]
    cells, tier, _ = _cells(_default_fp8().cells, {}, problem, key)
    return (None, None) if cells is None else (dict(cells), tier)


def limit_tag(problem) -> str:
    """The `_tag` of the swiglu_limit table rows a call reads (legacy's
    `swiglu_limit_tag`), or "": a SiLU call of a quant type whose CK stage 1 clamps at a
    runtime limit (`RUNTIME_SILU_LIMIT_QUANT_TYPES`) with a clamping limit, outside a
    dedicated table."""
    return limit_tag_of(
        problem.quant_type,
        problem.activation.activation,
        problem.activation.swiglu_limit,
        problem.extras.get("tuned_table"),
    )


def limit_tag_of(quant_type, activation, swiglu_limit, dedicated=None) -> str:
    """`limit_tag` of a call's (remapped) quant type, activation, swiglu_limit and
    dedicated table."""
    from aiter import ActivationType
    from aiter.ops.moe_limits import (
        RUNTIME_SILU_LIMIT_QUANT_TYPES,
        normalize_swiglu_limit,
    )

    if (
        dedicated is not None
        or quant_type not in RUNTIME_SILU_LIMIT_QUANT_TYPES
        or activation != ActivationType.Silu
    ):
        return ""
    limit = normalize_swiglu_limit(swiglu_limit)
    return f"swiglu_limit={float(limit):g}" if limit else ""


def limit_lookup(problem) -> Found | None:
    """`problem`'s row in the swiglu_limit table of its `limit_tag` (the legacy
    `_lookup_cfg`, with the CK row a FlyDSL row of that table replaced), or None for a
    call without one. Whatever `AITER_MOEV2_TUNED_TABLE` names: legacy reads this table
    apart, from `AITER_CONFIG_FMOE_SWIGLU_LIMIT`, which v2 does not read
    (`_check_readable`)."""
    tag = limit_tag(problem)
    if not tag:
        return None
    table = _default_limit().get(tag, Table())
    key = tuned_plans.key_values(problem)[:_LOCAL]
    cells, tier, exact = _cells(table.cells, table.fallback, problem, key)
    if cells is None:
        return Found()
    row, at, _ = _cells(table.replaced, _fallback(table.replaced), problem, key)
    replaced = (None, None) if row is None else (dict(row), at)
    return Found((), dict(cells), tier, exact, replaced)


def exact_cells(problem, **values):
    """The cells of the exact row of `problem`'s key with the key columns `values`
    changed (by name, as the key columns hold them) in the first table that has one,
    or None."""
    key = list(tuned_plans.key_values(problem)[:_LOCAL])
    for column, value in values.items():
        key[tuned_plans.LOCAL_KEY_COLUMNS.index(column)] = str(value)
    for table in _active(_dedicated(problem)):
        cells = table.cells.get(tuple(key))
        if cells is not None:
            return dict(cells)
    return None


def comm_lookup(local, tp, comm, add_shared, gpu_model):
    """The TP call's comm_fused row in the first table that has one, or None: a tuner
    row's `(structure names, {segment name: Params})` (its runner under
    `tuned_plans.RUNNER`; none: the ordinary call won), or a legacy row's
    `CommCells`."""
    key = tuned_plans.comm_key_values(local, tp, comm, add_shared, gpu_model)
    for table in _active():
        row = table.tuner.get(key, {}).get(tuned_plans.COMM_FUSED_PATH)
        if row is None:
            row = table.comm.get(key)
        if row is not None:
            return row
    return None


def comm_tokens(local, tp, comm, add_shared, gpu_model) -> tuple:
    """The token counts of the comm_fused rows of `local`'s key at any token count and
    activation dtype (which follows the count; the rest of the key as `comm_lookup`'s)
    in any table, ascending: each still to be looked up at its count."""
    token = tuned_plans.KEY_COLUMNS.index("token")
    target = tuned_plans.any_token(
        tuned_plans.comm_key_values(local, tp, comm, add_shared, gpu_model)
    )
    return tuple(
        sorted(
            {
                int(k[token])
                for table in _active()
                for k in [
                    *(
                        k
                        for k, p in table.tuner.items()
                        if tuned_plans.COMM_FUSED_PATH in p
                    ),
                    *table.comm,
                ]
                if tuned_plans.any_token(k) == target
            }
        )
    )


@cached
def fhmoe_keys() -> tuple:
    """The FHMoE keys (dicts over `tuned_plans.LOCAL_KEY_COLUMNS`) of the tables."""
    keys = {
        k[:_LOCAL]: None
        for table in _active(fhmoe=True)
        for k in [*table.cells, *table.tuner]
        if _fhmoe(k)
    }
    return tuple(dict(zip(tuned_plans.LOCAL_KEY_COLUMNS, k)) for k in keys)


def _group_digest(group) -> str:
    """The sha256 of a group's tables as v2 reads them, its converted copies, the set
    model's overlay of them and their power copies; why it cannot read them where it
    cannot (`_unreadable`: reading them raises)."""
    unreadable = _unreadable(group)
    if unreadable:
        return f"unreadable: {'; '.join(unreadable)}"
    if group == STAGE2_FP8:
        shipped = _shipped_fp8()
    elif group == SWIGLU_LIMIT:
        shipped = _shipped_limit()
    else:
        shipped = _shipped(group)
    key = model_key()
    overlay = _model_shipped(group, key)[1] if key else ""
    return shipped[1] + overlay + _power(group)[2]


@cached
def digest() -> str:
    """The sha256 of the mode and the tables' contents as this process read them."""
    _check_variables()
    files, mode = envs.tuned_table()
    h = hashlib.sha256(f"{mode}\n".encode())
    if mode != "replace":
        h.update(_group_digest(MAIN).encode())
        h.update(_group_digest(FHMOE).encode())
    if stage2_fp8_read():
        h.update(_group_digest(STAGE2_FP8).encode())
    h.update(_group_digest(SWIGLU_LIMIT).encode())
    for name in files:
        h.update(f"{_user_file(name)[1]}\n".encode())
    return h.hexdigest()
