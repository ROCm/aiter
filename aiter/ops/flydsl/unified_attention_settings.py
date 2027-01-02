# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Selection settings of FlyDSL unified attention on gfx950 and the lookup of
their ordered rows. Standard library only.

``aot_warm_up`` names the file too: a warm-up stamp depends on its contents.
"""

from __future__ import annotations

import functools
import json
import sys
from pathlib import Path

SETTINGS_PATH = (
    Path(__file__).resolve().parent
    / "configs"
    / "unified_attention"
    / "gfx950"
    / "unified_attention.json"
)

# What a row may bound, inclusive, and the bound of a row that does not.
_BOUNDS = {
    "max_grid": sys.maxsize,
    "max_tiles": sys.maxsize,
    "max_seqs": sys.maxsize,
    "min_query_len": 0,
}


@functools.cache
def load_settings() -> dict:
    """The parsed settings file. Shared by all callers: do not modify."""
    return json.loads(SETTINGS_PATH.read_text())


def prepare_rows(rows) -> dict:
    """``rows`` for :func:`first_match`: per mode, in order, the ``_BOUNDS`` of
    each row and its ``segments``. Every call looks rows up, so their fields are
    checked and resolved once, here."""
    prepared: dict = {}
    for row in rows:
        for field in row:
            if field not in ("mode", "segments", *_BOUNDS):
                raise ValueError(f"unknown field {field!r} in settings row {row}")
        bounds = [row.get(field, unset) for field, unset in _BOUNDS.items()]
        prepared.setdefault(row["mode"], []).append((*bounds, row["segments"]))
    return prepared


def first_match(rows: dict, mode: str, grid, tiles, seqs, query_len) -> int:
    """``segments`` of the first of the prepared ``rows`` of ``mode`` whose bounds
    the values meet."""
    for max_grid, max_tiles, max_seqs, min_query_len, segments in rows.get(mode, ()):
        if (
            grid <= max_grid
            and tiles <= max_tiles
            and seqs <= max_seqs
            and query_len >= min_query_len
        ):
            return segments
    raise ValueError(
        f"no settings row matches mode={mode!r} grid={grid} tiles={tiles} "
        f"seqs={seqs} query_len={query_len}"
    )
