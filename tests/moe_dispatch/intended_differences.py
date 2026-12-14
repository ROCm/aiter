# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Keys whose v2 dispatch differs from the legacy record by design, with reasons.

The CPU differential (`differential.compare`) compares every claimed key's plan and log
lines with the legacy record's, and `key_checks` the legacy dispatch of a key with that
of its problem's `legacy_key()`; a key that differs passes only where an entry here
holds, and the reports print the count per entry. Legacy is not the oracle for these
keys: the GPU differential checks them against the torch reference instead (its cases
with "reference", `tests/moe_dispatch/gpu_differential.py`).

NOTE: part of the aiter.moev2 migration (under active development, not graduated).
Please coordinate changes with the moev2 owners (@qli88). See aiter/moev2/README.md.
"""

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class Intended:
    name: str
    holds: Callable  # (problem, the caller's swiglu_limit) -> bool
    why: str


def _silu_clamp(problem, limit):
    return (
        problem.activation.kind == "silu"
        and problem.activation.swiglu_limit is not None
    )


def _swiglu_limit_set(problem, limit):
    return problem.activation.kind == "swiglu" and limit is not None


def _ignored_limit(problem, limit):
    gated = problem.activation.kind in ("silu", "swiglu") and problem.layout.g1u1
    return bool(limit) and not gated


KNOWN = (
    Intended(
        "a SiLU clamp (5.157)",
        _silu_clamp,
        "the segments' caps decide which kernels clamp it (`Cap.clamps`: CK stage 1 "
        "without split-K, FlyDSL, MXMOE, Opus, the per-token and 1x128 gfx942 whole "
        "graphs), and a tuned row whose kernels cannot is discarded; legacy's own steps "
        "(the 1-stage block_m on CK, its row discard and raise wording, the a16wmix "
        "reroute's log lines) are not ported",
    ),
    Intended(
        "a Swiglu limit the caller sets (5.157)",
        _swiglu_limit_set,
        "None and 0 are its 7.0 and inf is no clamp (`moe_limits.activation_clamp`), "
        "so 0 and 7.0 run as None does; legacy reads the value: a finite one reroutes "
        "bf16 to FlyDSL (7.0 too), 0 discards a FLAT ASM row, inf runs the kernels' 7.0",
    ),
    Intended(
        "a limit on another activation or a g1u0 call (5.157)",
        _ignored_limit,
        "the problem has no clamp there (`moe_limits.activation_clamp`), so it runs as "
        "without the limit; legacy reads the value (it declines MXMOE for a SiTUv2 "
        "limit, and passes a g1u0 SiLU one to its kernels)",
    ),
)


def find(problem, limit):
    """The entry covering a difference on `problem`, whose caller set `limit` (the
    key's swiglu_limit), or None."""
    return next((entry for entry in KNOWN if entry.holds(problem, limit)), None)
