# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The environment variables of the FlyDSL AOT warm-up, and how one is read.

Every switch and number of the warm-up is read through this module, so that
a spelling means the same wherever it is read, and :data:`WARM_UP_ENV` is
the one list of them (``docs/flydsl_aot_cache.md`` lists the same names;
``tests/test_flydsl_call_warm_up.py`` holds the two together).

This module imports nothing of aiter, torch or FlyDSL: a build
(``aiter/aot/flydsl/common.py``) and the runtime both read it.
"""

from __future__ import annotations

import os

_TRUE = frozenset({"1", "true", "yes", "on"})
_FALSE = frozenset({"0", "false", "no", "off"})


def env_flag(name: str, default: bool) -> bool:
    """A switch: ``1``/``true``/``yes``/``on`` and ``0``/``false``/``no``/
    ``off`` (any case, blanks around it ignored); unset, empty or anything
    else is ``default``."""
    value = os.environ.get(name, "").strip().lower()
    if value in _TRUE:
        return True
    if value in _FALSE:
        return False
    return default


def env_number(name: str, default: float, minimum: float | None = None) -> float:
    """A number; unset, or not a number, or below ``minimum``: ``default``."""
    try:
        value = float(os.environ[name])
    except (KeyError, ValueError):
        return default
    if value != value or (minimum is not None and value < minimum):  # nan
        return default
    return value


def env_int(name: str, default: int, minimum: int | None = None) -> int:
    """A whole number (as :func:`env_number`)."""
    try:
        value = int(os.environ[name])
    except (KeyError, ValueError):
        return default
    if minimum is not None and value < minimum:
        return default
    return value


# The warm-up's own switches.
WARM_UP = "AITER_FLYDSL_AOT_WARM_UP"
WARM_UP_SHAPES = "AITER_FLYDSL_AOT_WARM_UP_SHAPES"
WARM_UP_MAX_M = "AITER_FLYDSL_AOT_WARM_UP_MAX_M"
WARM_UP_TIMEOUT = "AITER_FLYDSL_AOT_WARM_UP_TIMEOUT"
WARM_UP_RETRY = "AITER_FLYDSL_AOT_WARM_UP_RETRY"
WARM_UP_JOBS = "AITER_FLYDSL_AOT_WARM_UP_JOBS"
STRICT = "AITER_FLYDSL_AOT_STRICT"
RUNTIME_BUILD = "AITER_FLYDSL_AOT_RUNTIME_BUILD"
PREBUILD_GEMM = "AITER_FLYDSL_AOT_PREBUILD_GEMM"
PREBUILD_MOE = "AITER_FLYDSL_AOT_PREBUILD_MOE"
PREBUILD_MEGA_MOE = "AITER_FLYDSL_AOT_PREBUILD_MEGA_MOE"
# Set by a replay for itself (``common.replay_env``, a replay's
# ``--entries-only``): no user sets them.
REPLAY = "AITER_AOT_REPLAY"
ENTRIES_ONLY = "AITER_FLYDSL_AOT_ENTRIES_ONLY"
TRACEBACK = "AITER_FLYDSL_AOT_TRACEBACK"

# Switches under which an entry records or tunes the shapes it is called
# with (``tuned_gemm.save_shapes``, ``fused_moe``'s online tuner). A replay
# calls the entries at every token count: it does not inherit them
# (``common.replay_env``), so no stamp is made under them either.
TUNING_SWITCHES = ("AITER_TUNE_GEMM", "AITER_ONLINE_TUNE")

# name -> (default, what it does): every variable the warm-up reads.
WARM_UP_ENV = {
    WARM_UP: ("1", "0: no warm-up at all (modules, calls, instances)"),
    WARM_UP_SHAPES: (
        "1",
        "0: no warm-up of GEMM and fused-MoE calls (modules and MegaMoE stay on)",
    ),
    WARM_UP_MAX_M: (
        "8 x get_padded_M's last tier",
        "the largest token count a call is replayed at",
    ),
    WARM_UP_TIMEOUT: ("1800", "seconds a replay may take, and a wait for one"),
    WARM_UP_RETRY: ("3600", "seconds after which a failed replay is run again"),
    WARM_UP_JOBS: ("32", "worker processes of one replay (a module's: a build's)"),
    STRICT: ("0", "1: raise on a build, trace or compile inside a warmed-up call"),
    RUNTIME_BUILD: ("1", "0: a launch builds nothing (and nothing warms up)"),
    PREBUILD_GEMM: ("0", "1: a build prebuilds the tuned GEMM tables"),
    PREBUILD_MOE: ("0", "1: a build prebuilds the tuned MoE tables"),
    PREBUILD_MEGA_MOE: ("0", "1: a build prebuilds the MegaMoE profiles"),
    TRACEBACK: ("0", "1: a replay prints the traceback of what a call raised"),
}
# Those a replay sets for itself.
REPLAY_ENV = (REPLAY, ENTRIES_ONLY)


def replaying() -> bool:
    """Whether this process is a replay (it never warms up)."""
    return os.environ.get(REPLAY) == "1"
