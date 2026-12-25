# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Dispatch policy of the FlyDSL reduce-scatter and all-gather behind the
communicators: which payloads ``FlyQuickRsAg`` serves.

**Ops**

``FlyQuickRsAg`` (``aiter.ops.flydsl.quick_rs_ag``) runs one Lamport lap of the
mesh all-reduce over row blocks:

* **rs**: reduce-scatter. Rank ``r`` gets rows ``[r*T/W, (r+1)*T/W)`` of the
  bf16 sum, in the level's wire format.
* **ag**: all-gather of bf16 row blocks, in the level's wire format.
* **raw**: all-gather of any other dtype. Moves the bytes unchanged at every
  level.

Levels: ``FP`` is exact (bf16 on the wire, fp32 sum in rank order). ``INT8``,
``INT6`` and ``INT4`` quantize each value once per call, in groups of 16 with
an E5M2 scale.

**Payload windows**

``RS_AG_POLICIES`` has one ``RsAgPolicy`` per ``(arch, link, world_size,
level)``. A policy has one ``Window`` of payload sizes per op (``RsAgOp``):
``min`` inclusive, ``max`` exclusive, ``max=None`` for no limit. The payload is
the full tensor (reduce-scatter input, all-gather output). A missing or empty
window disables the op. A payload outside every window goes to the custom
all-reduce's reduce-scatter and all-gather, or to RCCL.

``resolve_rs_ag_policy`` returns the table row for the host's arch, link and
level, with the ``AITER_FLY_{RS,AG}_{MIN,MAX}_BYTES`` overrides applied. The
``AG`` variables also move the ``raw`` window.

``AITER_FLY_RS_AG`` (``level_from_env``) sets the level and is the opt-in:
when unset, the communicators build nothing.

``direct_policy`` is for callers that set the level and the largest call
themselves (``FlyDSLQuickRsAg(level=..., max_bytes=...)``): no table row, no
environment variables.
"""

from __future__ import annotations

import dataclasses
import enum
import logging
import os
from dataclasses import dataclass

from .collectives_shared_policy import (
    SUPPORTED_WORLDS,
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

# Platforms the kernels and host code support.
SUPPORTED_ARCHS = ("gfx950",)
# The kernels poll an uncached inbox, which requires xGMI.
SUPPORTED_LINKS = ("xgmi",)
# Levels accepted by ``AITER_FLY_RS_AG``.
LEVELS = ("FP", "INT8", "INT6", "INT4")


# Dispatch policy records
# =======================


class RsAgOp(enum.Enum):
    """Ops that have a window in a policy."""

    ReduceScatter = "rs"
    AllGather = "ag"
    # All-gather of any non-bf16 dtype; bytes unchanged.
    RawGather = "raw"


@dataclass(frozen=True)
class RsAgPolicy:
    """Payload sizes each op serves on one platform at one level."""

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
        """Window of *op*, or None if disabled."""
        w = getattr(self, op.value)
        return None if w is None or w.is_empty else w

    def windows(self) -> dict[RsAgOp, Window]:
        """Enabled windows."""
        return {op: w for op in RsAgOp if (w := self.window(op)) is not None}

    def describe(self) -> str:
        """Enabled windows, for logs."""
        parts = [f"{op.value} {w}" for op, w in self.windows().items()]
        return ", ".join(parts) or "no FlyDSL op"


# Payload windows
# ===============


def _quantized(
    world_size: int, level: str, lo: int, ag_lo: int | None = None
) -> RsAgPolicy:
    """Both ops serve from *lo*; the all-gather from *ag_lo* if given."""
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


# Host and environment
# ====================

# Opt-in and level of bf16 calls.
LEVEL_ENV = "AITER_FLY_RS_AG"

# Infix of the environment variables that override each window. The all-gather
# variables also move the RAW window.
_WINDOW_ENV = {
    RsAgOp.ReduceScatter: "RS",
    RsAgOp.AllGather: "AG",
    RsAgOp.RawGather: "AG",
}


def level_from_env() -> str | None:
    """Level requested by ``AITER_FLY_RS_AG``. None if unset, empty, ``0`` or
    ``NONE``. An invalid value logs a warning and gives None."""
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

    An override can move a window or enable an op: the kernels serve every op
    at every level on a supported platform.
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
    """Table row for *(arch, link, world_size, level)*, without overrides."""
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
    """Policy of this rank with the environment overrides applied."""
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
    """Policy of a caller that sets its level and largest call: every op
    serves every payload up to *max_bytes*. No table row or environment
    variable applies. Raises where the kernels do not run."""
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
