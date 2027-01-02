# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Environment variables read by aiter.moev2, one accessor each.

Values are read once and cached, because they are consulted on every MoE call (including
during graph capture). Tests that change them call `reload()`.

NOTE: aiter.moev2 is under active development (MoE v2 migration, not graduated).
Please do not modify this code without coordinating with the moev2 owners (@qli88). See
aiter/moev2/README.md.
"""

import functools
import os

AITER_MOEV2 = "AITER_MOEV2"

_OFF = frozenset({"off", "0", "false", "none"})
_ON = frozenset({"on", "1", "true", "all"})


@functools.cache
def moev2_selection():
    """`AITER_MOEV2`: which migration paths run on aiter.moev2.

    Unset or empty: the graduated paths (the default).
    `off`: none; every call runs the legacy code.
    `on`: every registered path, graduated or not.
    `a4w4,fhmoe`: exactly the listed paths.

    Returns "default", "off", "on", or a frozenset of path names.
    """
    raw = os.environ.get(AITER_MOEV2, "").strip().lower()
    if not raw:
        return "default"
    if raw in _OFF:
        return "off"
    if raw in _ON:
        return "on"
    names = frozenset(n.strip() for n in raw.split(",") if n.strip())
    return names or "default"


AITER_MOEV2_TUNED_TABLE = "AITER_MOEV2_TUNED_TABLE"
AITER_MOEV2_TUNED_TABLE_MODE = "AITER_MOEV2_TUNED_TABLE_MODE"
TUNED_TABLE_MODES = ("replace", "override", "extend")
# Legacy's own tuned-table variables; v2 does not read them (`legacy_tuned_tables`).
LEGACY_TUNED_TABLES = (
    "AITER_CONFIG_FMOE",
    "AITER_CONFIG_FHMOE",
    "AITER_CONFIG_FMOE_STAGE2_FP8",
)
# Legacy's swiglu_limit table, which only the calls with a `tuned_table.limit_tag` read.
LEGACY_SWIGLU_LIMIT_TABLE = "AITER_CONFIG_FMOE_SWIGLU_LIMIT"


@functools.cache
def tuned_table() -> tuple:
    """`(files, mode)`: `AITER_MOEV2_TUNED_TABLE`, the user's tuned tables v2 dispatch
    reads (`dispatch.tuned_table`; `os.pathsep`-separated, each a v2 plan file or a legacy
    tuned CSV), and `AITER_MOEV2_TUNED_TABLE_MODE`, how they combine with the shipped
    tables: `replace` (the shipped tables are not read), `override` (one table in which
    the user's row of a key wins: each step of the legacy lookup, exact key, then the
    activation-agnostic row, then smaller token tiers, asks the user's tables first)
    or `extend` (one table; a key in both raises). `((), None)` with no file named.
    Raises for a mode not one of these, for files without a mode and for a mode
    without files."""
    files = tuned_table_files()
    mode = os.environ.get(AITER_MOEV2_TUNED_TABLE_MODE, "").strip().lower()
    if not files:
        if mode:
            raise ValueError(
                f"{AITER_MOEV2_TUNED_TABLE_MODE}={mode} is set without "
                f"{AITER_MOEV2_TUNED_TABLE}"
            )
        return (), None
    if mode not in TUNED_TABLE_MODES:
        raise ValueError(
            f"{AITER_MOEV2_TUNED_TABLE} is set; {AITER_MOEV2_TUNED_TABLE_MODE} must be "
            f"one of {', '.join(TUNED_TABLE_MODES)}, not {mode!r}"
        )
    return files, mode


@functools.cache
def tuned_table_files() -> tuple:
    """The files `AITER_MOEV2_TUNED_TABLE` names, its mode unchecked (`tuned_table`)."""
    raw = os.environ.get(AITER_MOEV2_TUNED_TABLE, "")
    return tuple(f.strip() for f in raw.split(os.pathsep) if f.strip())


def _files(raw) -> tuple:
    return tuple(
        os.path.realpath(f.strip()) for f in raw.split(os.pathsep) if f.strip()
    )


def legacy_variable_set(name) -> bool:
    """Whether the legacy tuned-table variable `name` is set (non-empty) to other files
    than v2 reads: `AITER_CONFIG_FMOE` or `AITER_CONFIG_FHMOE` naming exactly the files
    `AITER_MOEV2_TUNED_TABLE` names, in the same order (the first file's
    activation-agnostic row of a key wins), with `AITER_MOEV2_TUNED_TABLE_MODE=replace`
    is not, as the legacy code and v2 then read the same rows."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return False
    if name not in ("AITER_CONFIG_FMOE", "AITER_CONFIG_FHMOE"):
        return True
    mode = os.environ.get(AITER_MOEV2_TUNED_TABLE_MODE, "").strip().lower()
    return mode != "replace" or _files(raw) != _files(
        os.environ.get(AITER_MOEV2_TUNED_TABLE, "")
    )


@functools.cache
def _legacy_tuned_tables_set() -> tuple:
    return tuple(n for n in LEGACY_TUNED_TABLES if legacy_variable_set(n))


def legacy_tuned_tables(fhmoe=False) -> tuple:
    """The names in `LEGACY_TUNED_TABLES` that are set (`legacy_variable_set`) and that
    the legacy code reads for a call: `AITER_CONFIG_FMOE`, and
    `AITER_CONFIG_FMOE_STAGE2_FP8` while AITER_FLYDSL_STAGE2_FP8=1 or
    AITER_MXFP4_INTERMEDIATE=1; for a call that names the dedicated FHMoE table
    (`fhmoe`) `AITER_CONFIG_FHMOE` only (legacy reads that table alone). An FHMoE call
    without one reads the main table, as a `fused_moe` call does.
    """
    reads = {
        "AITER_CONFIG_FMOE": not fhmoe,
        "AITER_CONFIG_FHMOE": fhmoe,
        "AITER_CONFIG_FMOE_STAGE2_FP8": not fhmoe
        and "1"
        in (
            os.environ.get("AITER_FLYDSL_STAGE2_FP8", "0"),
            os.environ.get("AITER_MXFP4_INTERMEDIATE", "0"),
        ),
    }
    return tuple(n for n in _legacy_tuned_tables_set() if reads[n])


def reload():
    """Forget cached values so the next accessor call re-reads the environment."""
    moev2_selection.cache_clear()
    tuned_table.cache_clear()
    tuned_table_files.cache_clear()
    _legacy_tuned_tables_set.cache_clear()
    from . import paths

    paths.reload()
