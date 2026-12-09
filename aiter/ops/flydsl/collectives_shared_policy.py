# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the dispatch policies of the FlyDSL collectives share: the all-reduce
(``allreduce_policy``) and the reduce-scatter and all-gather
(``rs_ag_policy``).

* **Limits** -- the archs, world sizes and fabrics the hosts and the
  transport support, the payload alignment and the largest payload a buffer
  descriptor addresses. A collective may support fewer: ``rs_ag_policy``
  runs on gfx950 over xGMI only.
* **Inbox** -- the memory types of the IPC inbox, and the one ``"auto"``
  picks.
* **Windows** -- ``Window``, a range of payload sizes in bytes, the unit every
  policy table is made of, and ``NoPolicyError`` for a platform a table has no
  row for.
* **Overrides** -- ``env_bound`` reads a window bound from an environment
  variable, and ``override_window`` applies a pair of them to a window.
* **Host** -- ``detect_arch`` and ``detect_link``. The link comes from the KFD
  topology, or from ``AITER_FLY_AR_LINK`` when that is unreadable; it is one
  value per host, whatever the collective.
"""

from __future__ import annotations

import functools
import logging
import os
from dataclasses import dataclass

logger = logging.getLogger("aiter")

# Limits
# ======

# The archs the hosts, the transport and its residency tables support.
SUPPORTED_ARCHS = ("gfx942", "gfx950")
SUPPORTED_WORLDS = (2, 4, 8)
# Fabric between GPUs.
LINKS = ("pcie", "xgmi")
# Payload and buffer address alignment, in bytes: one 16 B store per lane.
PAYLOAD_ALIGN_BYTES = 16
# Largest payload, in bytes: the window of a buffer descriptor.
MAX_PAYLOAD_BYTES = 0xFFFFFFFF

KiB = 1 << 10
MiB = 1 << 20


# Inbox
# =====

# How the IPC inbox is allocated. ``"auto"`` resolves to one of the others. The
# wire protocol is identical in every mode; only the memory type changes.
INBOX_MEMORY_MODES = ("auto", "uncached", "finegrained")


def default_inbox_memory(world_size: int, link: str) -> str:
    """The memory type that ``inbox_memory="auto"`` resolves to.

    ``uncached`` on xGMI and ``finegrained`` on PCIe, except at TP2, where it
    is ``uncached`` on PCIe too.
    """
    if int(world_size) == 2 or link == "xgmi":
        return "uncached"
    return "finegrained"


# Windows
# =======


@dataclass(frozen=True)
class Window:
    """A range of payload sizes in bytes: ``min`` inclusive, ``max`` exclusive.

    ``max=None`` means no upper limit. ``min == max`` is an empty window, which
    disables the algorithm it belongs to.
    """

    min: int
    max: int | None = None

    def __post_init__(self):
        if self.min < 0:
            raise ValueError(f"window min ({self.min}) must be non-negative")
        if self.max is not None and self.max < self.min:
            raise ValueError(f"window max ({self.max}) must be >= min ({self.min})")

    @property
    def is_empty(self) -> bool:
        return self.max is not None and self.max <= self.min

    def contains(self, nbytes: int) -> bool:
        return self.min <= nbytes and (self.max is None or nbytes < self.max)

    def inclusive_range(self) -> tuple[int, int]:
        """``(first, last)`` payload sizes, both inclusive, for the callers
        that need finite bounds. An unbounded window ends at
        ``MAX_PAYLOAD_BYTES``."""
        return self.min, MAX_PAYLOAD_BYTES if self.max is None else self.max - 1

    def __str__(self) -> str:
        return f"[{fmt_bytes(self.min)}, {fmt_bytes(self.max)})"


def fmt_bytes(nbytes: int | None) -> str:
    if nbytes is None:
        return "inf"
    for unit, shift in (("MiB", 20), ("KiB", 10)):
        if nbytes >= 1 << shift and nbytes % (1 << shift) == 0:
            return f"{nbytes >> shift} {unit}"
    return f"{nbytes} B"


class NoPolicyError(ValueError):
    """There is no FlyDSL collective policy for the platform."""


# Overrides
# =========


UNSET = object()


def env_bound(name: str, *, is_max: bool):
    """The window bound that the variable *name* sets, or ``UNSET``.

    Unset, empty or ``-1``: ``UNSET``. ``none`` or ``inf``: None, no upper
    limit, for a maximum only. Anything else that is not a non-negative
    integer: a warning, and ``UNSET``.
    """
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return UNSET
    text = raw.strip().lower()
    if text in ("none", "inf"):
        if is_max:
            return None
        logger.warning(
            "FlyDSL collectives: ignoring %s=%r, a minimum is a number", name, raw
        )
        return UNSET
    try:
        val = int(text)
    except ValueError:
        val = -2
    if val == -1:
        return UNSET
    if val < 0:
        logger.warning(
            "FlyDSL collectives: ignoring %s=%r, expected bytes, -1, none or inf",
            name,
            raw,
        )
        return UNSET
    return val


def override_window(window: Window | None, lo, hi) -> Window | None:
    """*window* with the bounds *lo* and *hi* from ``env_bound``. A maximum
    of 0 empties it; a bound on a missing window opens one."""
    if lo is UNSET and hi is UNSET:
        return window
    if hi == 0:
        # A maximum of 0 disables the algorithm, whatever its minimum.
        return Window(0, 0)
    base = Window(0, None) if window is None else window
    return Window(base.min if lo is UNSET else lo, base.max if hi is UNSET else hi)


# Host
# ====


@functools.lru_cache(maxsize=1)
def detect_arch() -> str | None:
    """This host's ``gfx`` arch, or None if it cannot be read."""
    from aiter.jit.utils.chip_info import get_gfx_runtime

    try:
        return get_gfx_runtime()
    except (KeyError, RuntimeError):
        return None


# The environment variable that sets the interconnect type.
LINK_ENV = "AITER_FLY_AR_LINK"


def resolve_link(link: str | None) -> str:
    """*link*, or this host's when it is None. Raises on an unknown link."""
    if link is None:
        link = detect_link()
    if link not in LINKS:
        raise ValueError(f"link must be one of {LINKS}, got {link!r}")
    return link


@functools.lru_cache(maxsize=1)
def _probe_link() -> str | None:
    from .comm_collectives_host_shared import probe_xgmi_peer_links

    peer_link_type = probe_xgmi_peer_links()
    return None if peer_link_type is None else "xgmi" if peer_link_type else "pcie"


def detect_link() -> str:
    """``"xgmi"`` or ``"pcie"`` for this host.

    Try first reading from the KFD topology, once per process
    (``probe_xgmi_peer_links``). Only when that is unreadable, fall back to the
    env variable ``AITER_FLY_AR_LINK``.

    Host-wide, not per group; see ``probe_xgmi_peer_links`` for the
    uniform-node assumption that makes that safe.
    """
    link = _probe_link()

    if link is None:
        raw = os.environ.get(LINK_ENV, "").strip().lower()
        if raw:
            if raw not in LINKS:
                raise ValueError(f"{LINK_ENV} must be one of {LINKS}, got {raw!r}")
            return raw

    if link is None:
        raise ValueError(
            f"cannot tell if this host has xGMI or PCIe links: the KFD topology "
            f"is not readable. Set {LINK_ENV} to one of {LINKS}."
        )
    return link
