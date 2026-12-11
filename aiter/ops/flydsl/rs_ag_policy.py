# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Every tuned decision of the FlyDSL reduce-scatter and all-gather behind the
communicators: which payloads ``FlyQuickRsAg`` serves.

**Kernels**

``FlyQuickRsAg`` (``aiter.ops.flydsl.quick_rs_ag``) is one Lamport lap of the
mesh all-reduce run on its own, over row blocks:

* **rs** -- the reduce-scatter. Rank ``r`` gets rows ``[r*T/W, (r+1)*T/W)``
  of the bf16 sum, at the level's wire format.
* **ag** -- the all-gather of bf16 row blocks, at the level's wire format.
* **raw** -- the all-gather of any other dtype. It moves the bytes unchanged,
  whatever the level.

Levels: ``FP`` is exact (bf16 on the wire, an fp32 sum in rank order).
``INT8``, ``INT6`` and ``INT4`` quantize every value once per call, in groups
of 16 with an E5M2 scale.

**Which payloads**

``RS_AG_POLICIES`` has one ``RsAgPolicy`` per ``(arch, link, world_size,
level)``. A policy has one ``Window`` of payload sizes per op (``RsAgOp``):
``min`` inclusive, ``max`` exclusive, ``max=None`` for no upper limit. The
payload is the full tensor: the reduce-scatter's input, the all-gather's
output. A missing or empty window disables the op, and a payload in no window
goes to the custom all-reduce's reduce-scatter and all-gather, or to RCCL.

``resolve_rs_ag_policy`` gives the policy of a rank: the table row for the
host's arch and link and the level, with the
``AITER_FLY_{RS,AG}_{MIN,MAX}_BYTES`` overrides applied. The ``AG`` variables
move the ``raw`` window too.

The level comes from ``AITER_FLY_RS_AG`` (``level_from_env``), which is also
the opt-in: unset, the communicators build nothing.

A caller that names its level and its largest call itself
(``FlyDSLQuickRsAg(level=..., max_bytes=...)``) takes ``direct_policy``
instead: no table row and no environment variable.

**Which configuration**

``RS_AG_LADDERS`` has one ladder of ``RsAgRung`` per ``(arch, link,
world_size, level, op)``, ``op`` ``"rs"`` or ``"ag"`` and ``level`` one of
``LEVELS`` or ``"RAW"`` (the byte gather). A payload runs on the last rung
whose ``min_bytes`` is at most its size (``select_rung``). A rung names the
workgroup size (``block``: one inbox per distinct block), the launched grid
and the kernel knobs; none of them changes a result bit. ``rs_ag_ladder``
gives the ladder of a call, the untuned ``DEFAULT_RUNG`` where the table has
none or ``AITER_FLY_RS_AG_LADDERS=0``.
"""

from __future__ import annotations

import dataclasses
import enum
import logging
import os
from dataclasses import dataclass

from .allreduce_policy import DEFAULT_MESH_KNOBS, MeshKnobs, select_rung
from .collectives_shared_policy import (
    SUPPORTED_WORLDS,
    KiB,
    MiB,
    NoPolicyError,
    Window,
    detect_arch,
    env_bound,
    override_window,
    resolve_link,
)

logger = logging.getLogger(__name__)

# Limits
# ======

# What the FlyDSL reduce-scatter and all-gather kernels and their host support.
SUPPORTED_ARCHS = ("gfx950",)
# The kernels poll an uncached inbox, which needs xGMI.
SUPPORTED_LINKS = ("xgmi",)
# The levels ``AITER_FLY_RS_AG`` takes.
LEVELS = ("FP", "INT8", "INT6", "INT4")


# Dispatch policy records
# =======================


class RsAgOp(enum.Enum):
    """The ops a policy gives a window."""

    ReduceScatter = "rs"
    AllGather = "ag"
    # The all-gather of any dtype but bf16, its bytes unchanged.
    RawGather = "raw"


@dataclass(frozen=True)
class RsAgPolicy:
    """Which payload sizes each op serves, on one platform at one level."""

    arch: str
    link: str
    world_size: int
    level: str
    rs: Window | None
    ag: Window | None
    raw: Window | None = None

    def __post_init__(self):
        if self.arch not in SUPPORTED_ARCHS:
            raise ValueError(
                f"arch must be one of {SUPPORTED_ARCHS}, got {self.arch!r}"
            )
        if self.link not in SUPPORTED_LINKS:
            raise ValueError(
                f"link must be one of {SUPPORTED_LINKS}, got {self.link!r}"
            )
        if self.world_size not in SUPPORTED_WORLDS:
            raise ValueError(
                f"world_size must be one of {SUPPORTED_WORLDS}, got {self.world_size}"
            )
        if self.level not in LEVELS:
            raise ValueError(f"level must be one of {LEVELS}, got {self.level!r}")

    def window(self, op: RsAgOp) -> Window | None:
        """The window of *op*, or None if it is disabled."""
        w = getattr(self, op.value)
        return None if w is None or w.is_empty else w

    def windows(self) -> dict[RsAgOp, Window]:
        """The enabled windows."""
        return {op: w for op in RsAgOp if (w := self.window(op)) is not None}

    def describe(self) -> str:
        """The enabled windows, for logs."""
        parts = [f"{op.value} {w}" for op, w in self.windows().items()]
        return ", ".join(parts) or "no FlyDSL op"


# Payload windows
# ===============


def _quantized(
    world_size: int, level: str, lo: int, ag_lo: int | None = None
) -> RsAgPolicy:
    """Both ops serve from *lo*, the all-gather from *ag_lo* if it differs."""
    ag_lo = lo if ag_lo is None else ag_lo
    return RsAgPolicy(
        arch="gfx950",
        link="xgmi",
        world_size=world_size,
        level=level,
        rs=Window(lo, None),
        ag=Window(ag_lo, None),
    )


def _exact(world_size: int) -> RsAgPolicy:
    return RsAgPolicy(
        arch="gfx950", link="xgmi", world_size=world_size, level="FP", rs=None, ag=None
    )


RS_AG_POLICIES: tuple[RsAgPolicy, ...] = (
    # --- gfx950 (MI355X) / xGMI ----------------------------------------------
    _exact(2),
    _quantized(2, "INT8", 1 * MiB),
    _quantized(2, "INT6", 1 * MiB),
    _quantized(2, "INT4", 1 * MiB),
    _exact(4),
    _quantized(4, "INT8", 2 * MiB),
    _quantized(4, "INT6", 2 * MiB),
    _quantized(4, "INT4", 2 * MiB),
    _exact(8),
    _quantized(8, "INT8", 4 * MiB, ag_lo=1 * MiB),
    _quantized(8, "INT6", 4 * MiB, ag_lo=1 * MiB),
    _quantized(8, "INT4", 4 * MiB, ag_lo=1 * MiB),
)


def _index(rows):
    index = {}
    for row in rows:
        key = (row.arch, row.link, row.world_size, row.level)
        if key in index:
            raise ValueError(f"duplicate table entry for {key}")
        index[key] = row
    return index


_POLICY_BY_KEY = _index(RS_AG_POLICIES)


# Configuration ladders
# =====================

# Ops and levels a ladder is keyed by. ``RAW`` is the byte gather.
LADDER_OPS = ("rs", "ag")
LADDER_LEVELS = LEVELS + ("RAW",)
# Workgroup sizes a rung may name (``quick_rs_ag_mesh.check_block``).
RUNG_BLOCKS = (128, 256, 512)


@dataclass(frozen=True)
class RsAgRung:
    """The configuration of payloads of at least ``min_bytes``.

    ``block`` is the workgroup size: it sets the tile, so each distinct block
    of an engine's ladders has its own inbox. ``grid`` is the most workgroups
    a call launches, 0 for the inbox's whole grid (a larger value is clamped
    to it). ``knobs`` are the kernels' ``MeshKnobs``
    (``quick_rs_ag_mesh.RS_AG_KNOBS``).
    """

    min_bytes: int
    block: int = 256
    grid: int = 0
    knobs: MeshKnobs = DEFAULT_MESH_KNOBS

    def __post_init__(self):
        if self.block not in RUNG_BLOCKS:
            raise ValueError(f"block must be one of {RUNG_BLOCKS}, got {self.block}")
        if self.grid < 0 or self.min_bytes < 0:
            raise ValueError("min_bytes and grid must not be negative")


# The untuned configuration: what every call ran before the ladders.
DEFAULT_RUNG = RsAgRung(0)


def _rung(min_bytes: int, block: int, grid: int, knobs: str = "") -> RsAgRung:
    return RsAgRung(min_bytes, block, grid, MeshKnobs.parse(knobs))


# Ladders: MI355X (gfx950, xGMI), searched and fitted by
# ``tune_rs_ag.py`` / ``fit_ladders.py`` (op_tests/dump_data/docs/
# quick_rs_ag_tuning_plan.md, Parts 6-7): a search over block, launched grid
# and knobs at 7 sizes, a dense sweep of the winners at 19 shapes (0.56-144
# MiB, hidden 4608 and 2560), and a DP fit with a 3% charge per rung and no
# shape more than 1% slower than ``DEFAULT_RUNG``. Geomean gain over it 1-5%
# per (op, level), up to 12% at a shape. TP2 has none.
RS_AG_LADDERS: dict[tuple[str, str, int, str, str], tuple[RsAgRung, ...]] = {
    # --- gfx950 (MI355X) / xGMI, TP4 ---
    ("gfx950", "xgmi", 4, "FP", "rs"): (_rung(0, 128, 192, "fanout=peer;prio=2"),),
    ("gfx950", "xgmi", 4, "FP", "ag"): (_rung(0, 128, 192, "fanout=peer;prio=1"),),
    ("gfx950", "xgmi", 4, "RAW", "ag"): (
        _rung(0, 128, 384, "stripe=full;fanout=sector;prio=1"),
        _rung(13696 * KiB, 128, 128, "stripe=full;fanout=peer"),
    ),
    ("gfx950", "xgmi", 4, "INT8", "rs"): (
        _rung(0, 128, 512, "stripe=full;fanout=sector;prio=2"),
        _rung(6464 * KiB, 256, 384, "fanout=peer;poll_sleep=1;prio=1"),
    ),
    ("gfx950", "xgmi", 4, "INT8", "ag"): (
        _rung(0, 128, 384, "stripe=full;prio=1"),
        _rung(6464 * KiB, 128, 384, "fanout=peer"),
        _rung(47552 * KiB, 256, 384, "fanout=peer;poll_sleep=2"),
    ),
    ("gfx950", "xgmi", 4, "INT6", "rs"): (_rung(0, 256, 384, "fanout=peer;prio=1"),),
    ("gfx950", "xgmi", 4, "INT6", "ag"): (
        _rung(0, 128, 384, "prio=1"),
        _rung(31872 * KiB, 256, 384, "fanout=peer;poll_sleep=1"),
    ),
    ("gfx950", "xgmi", 4, "INT4", "rs"): (
        _rung(0, 128, 512, "stripe=full;fanout=peer"),
        _rung(6464 * KiB, 256, 512, "fanout=peer;poll_sleep=1;prio=2"),
    ),
    ("gfx950", "xgmi", 4, "INT4", "ag"): (
        _rung(0, 128, 512, "stripe=full;fanout=peer"),
        _rung(6464 * KiB, 256, 512, "stripe=full;prio=1"),
        _rung(8640 * KiB, 128, 384, "stripe=full;fanout=peer"),
        _rung(47552 * KiB, 256, 256, "stripe=full;fanout=peer;poll_sleep=1"),
    ),
    # --- gfx950 (MI355X) / xGMI, TP8 ---
    ("gfx950", "xgmi", 8, "FP", "rs"): (
        _rung(0, 128, 256, "stripe=full;fanout=peer;prio=1"),
        _rung(1600 * KiB, 256, 0),
        _rung(2368 * KiB, 128, 384, "fanout=peer;prio=2"),
    ),
    ("gfx950", "xgmi", 8, "FP", "ag"): (
        _rung(0, 128, 192, "fanout=peer;prio=1"),
        _rung(1600 * KiB, 256, 192, "fanout=peer;poll_sleep=1;prio=1"),
        _rung(9664 * KiB, 128, 384, "stripe=full;fanout=peer;poll_sleep=2;prio=2"),
    ),
    ("gfx950", "xgmi", 8, "RAW", "ag"): (
        _rung(0, 128, 384, "stripe=full;fanout=sector;prio=1"),
        _rung(768 * KiB, 256, 0),
        _rung(2368 * KiB, 128, 384, "stripe=full;fanout=peer;poll_sleep=1"),
    ),
    ("gfx950", "xgmi", 8, "INT8", "rs"): (
        _rung(0, 128, 512, "stripe=full;fanout=peer;prio=1"),
        _rung(6464 * KiB, 256, 384, "fanout=peer;prio=2"),
    ),
    ("gfx950", "xgmi", 8, "INT8", "ag"): (
        _rung(0, 128, 512, "fanout=peer"),
        _rung(1600 * KiB, 256, 384, "fanout=peer"),
    ),
    ("gfx950", "xgmi", 8, "INT6", "rs"): (
        _rung(0, 128, 512, "fanout=peer;prio=1"),
        _rung(6464 * KiB, 256, 384, "fanout=peer;prio=1"),
        _rung(23744 * KiB, 256, 512, "fanout=peer;prio=2"),
        _rung(47552 * KiB, 256, 384, "fanout=peer"),
    ),
    ("gfx950", "xgmi", 8, "INT6", "ag"): (
        _rung(0, 128, 384, "stripe=full;fanout=peer"),
        _rung(13696 * KiB, 256, 384, "fanout=peer"),
    ),
    ("gfx950", "xgmi", 8, "INT4", "rs"): (
        _rung(0, 128, 384, "fanout=peer;prio=1"),
        _rung(6464 * KiB, 256, 384, "fanout=peer;prio=2"),
        _rung(23744 * KiB, 256, 512, "fanout=peer;prio=2"),
        _rung(31872 * KiB, 256, 384, "stripe=full;fanout=sector;poll_sleep=1;prio=2"),
        _rung(77696 * KiB, 256, 256, "fanout=peer"),
    ),
    ("gfx950", "xgmi", 8, "INT4", "ag"): (
        _rung(0, 128, 512, "fanout=peer;prio=2"),
        _rung(3392 * KiB, 256, 384, "fanout=peer"),
    ),
}


def _check_ladders(table):
    for key, ladder in table.items():
        _arch, _link, world, level, op = key
        if world not in SUPPORTED_WORLDS or level not in LADDER_LEVELS:
            raise ValueError(f"bad ladder key {key}")
        if op not in LADDER_OPS or (level == "RAW" and op != "ag"):
            raise ValueError(f"bad ladder key {key}")
        mins = [r.min_bytes for r in ladder]
        if not ladder or mins[0] != 0 or mins != sorted(set(mins)):
            raise ValueError(f"ladder {key}: min_bytes must start at 0 and rise")


_check_ladders(RS_AG_LADDERS)


# Host and environment
# ====================

# The opt-in, and the level of bf16 calls.
LEVEL_ENV = "AITER_FLY_RS_AG"
# ``0`` runs every call on ``DEFAULT_RUNG`` instead of the ladders.
LADDERS_ENV = "AITER_FLY_RS_AG_LADDERS"

# The environment variables that override each window, as their infix. The
# all-gather's also move the RAW gather's window.
_WINDOW_ENV = {
    RsAgOp.ReduceScatter: "RS",
    RsAgOp.AllGather: "AG",
    RsAgOp.RawGather: "AG",
}


def level_from_env() -> str | None:
    """The level ``AITER_FLY_RS_AG`` asks for, or None when it is unset,
    empty, ``0`` or ``NONE``. A value that is not a level warns and is None."""
    raw = os.environ.get(LEVEL_ENV, "").strip().upper()
    if raw in ("", "0", "NONE"):
        return None
    if raw not in LEVELS:
        logger.warning(
            "FlyDSL quick RS/AG disabled: %s=%r is not one of %s.",
            LEVEL_ENV,
            raw,
            LEVELS,
        )
        return None
    return raw


def apply_env_overrides(policy: RsAgPolicy) -> RsAgPolicy:
    """*policy* with the ``AITER_FLY_{RS,AG}_{MIN,MAX}_BYTES`` overrides.

    An override can move a window and enable an op: the kernels serve every
    op at every level on a supported platform.
    """
    windows = {
        op.value: override_window(
            getattr(policy, op.value),
            env_bound(f"AITER_FLY_{infix}_MIN_BYTES", is_max=False),
            env_bound(f"AITER_FLY_{infix}_MAX_BYTES", is_max=True),
        )
        for op, infix in _WINDOW_ENV.items()
    }
    return dataclasses.replace(policy, **windows)


# Resolution
# ==========


def _check_platform(arch: str, link: str, world_size: int, level: str) -> None:
    if world_size not in SUPPORTED_WORLDS:
        raise ValueError(
            f"world_size must be one of {SUPPORTED_WORLDS}, got {world_size}"
        )
    if level not in LEVELS:
        raise ValueError(f"level must be one of {LEVELS}, got {level!r}")
    if arch not in SUPPORTED_ARCHS or link not in SUPPORTED_LINKS:
        raise NoPolicyError(
            f"no FlyDSL reduce-scatter / all-gather for {arch}/{link}: they "
            f"run on {'/'.join(SUPPORTED_ARCHS)} over {'/'.join(SUPPORTED_LINKS)}"
        )


def rs_ag_policy(*, arch: str, link: str, world_size: int, level: str) -> RsAgPolicy:
    """The table row for *(arch, link, world_size, level)*, without
    overrides."""
    _check_platform(arch, link, int(world_size), level)
    row = _POLICY_BY_KEY.get((arch, link, int(world_size), level))
    if row is None:
        raise NoPolicyError(
            f"no FlyDSL reduce-scatter / all-gather policy for "
            f"{arch}/{link}/TP{world_size}/{level}"
        )
    return row


def resolve_rs_ag_policy(
    *,
    world_size: int,
    level: str,
    arch: str | None = None,
    link: str | None = None,
) -> RsAgPolicy:
    """The policy of this rank, with the environment overrides applied."""
    row = rs_ag_policy(
        arch=detect_arch() if arch is None else arch,
        link=resolve_link(link),
        world_size=world_size,
        level=level,
    )
    return apply_env_overrides(row)


def direct_policy(
    *,
    world_size: int,
    level: str,
    max_bytes: int,
    arch: str | None = None,
    link: str | None = None,
) -> RsAgPolicy:
    """The policy of a caller that names its level and its largest call
    itself: every op serves every payload up to *max_bytes*. No table row and
    no environment variable applies. Raises where the kernels do not run."""
    world_size = int(world_size)
    arch = detect_arch() if arch is None else arch
    link = resolve_link(link)
    _check_platform(arch, link, world_size, level)
    window = Window(0, int(max_bytes) + 1)
    return RsAgPolicy(
        arch=arch,
        link=link,
        world_size=world_size,
        level=level,
        rs=window,
        ag=window,
        raw=window,
    )


def ladders_enabled() -> bool:
    """Whether ``AITER_FLY_RS_AG_LADDERS`` leaves the ladders on (the
    default)."""
    return os.environ.get(LADDERS_ENV, "1").strip() not in ("0", "false", "False")


def rs_ag_ladder(
    *, arch: str, link: str, world_size: int, level: str, op: str
) -> tuple[RsAgRung, ...]:
    """The ladder of *op* (``"rs"`` / ``"ag"``) at *level* (``LEVELS`` or
    ``"RAW"``): the table's, else ``(DEFAULT_RUNG,)``."""
    if op not in LADDER_OPS or level not in LADDER_LEVELS:
        raise ValueError(f"no ladder for op={op!r} level={level!r}")
    if not ladders_enabled():
        return (DEFAULT_RUNG,)
    return RS_AG_LADDERS.get((arch, link, int(world_size), level, op), (DEFAULT_RUNG,))


def ladder_rung(ladder, nbytes: int) -> RsAgRung:
    """The rung of *ladder* that runs a payload of *nbytes*."""
    return select_rung(ladder, nbytes)
