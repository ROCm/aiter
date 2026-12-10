# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""How a replay reads a cell of a tuned table.

A table reaches a replay as text, as its file has it. A cell may have been
through a tool on the way (a frame written back writes a flag as ``1.0``
and an unset cell as ``nan``): the replays of every table read a cell the
same way, here, rather than each by a rule of its own.
"""

from __future__ import annotations

_ON = frozenset({"1", "1.0", "true", "yes"})
_UNSET = frozenset({"", "nan", "none"})


def text(value) -> str:
    return str(value if value is not None else "").strip()


def as_flag(value) -> bool:
    """Whether a flag cell is set: ``1`` (``1.0``), ``true``, ``yes``."""
    return text(value).lower() in _ON


def is_unset(value) -> bool:
    """Whether a table leaves the cell unset: blank, ``nan`` or ``none``."""
    return text(value).lower() in _UNSET


def as_int(value, default: int = 0) -> int:
    """An integer cell (``64`` or ``64.0``); an unset one is ``default``."""
    return default if is_unset(value) else int(float(text(value)))
