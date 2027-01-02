# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
import logging
import os

from .chip_info import _hip_visible_gpus, get_asic_revision, get_gfx_runtime

logger = logging.getLogger("aiter")

_A0_ALLOWLIST: frozenset[str] = frozenset()


def _probe_gfx1250_arch() -> str | None:
    # Arch undeterminable -> don't block; the C++ gate is authoritative for A0.
    try:
        # Any visible device decides, not only device 0, whose arch
        # get_gfx_runtime() names: the answer holds for every device of the
        # process. is_gfx1250_asm_supported() in csrc/include/aiter_hip_common.h
        # scans them all as well.
        archs = [gfx for gfx, _ in _hip_visible_gpus()] or [get_gfx_runtime()]
        return next((a for a in ("gfx1250-strict", "gfx1250") if a in archs), None)
    except Exception:  # noqa: BLE001
        return None


def _probe_stepping_ok() -> bool:
    arch = _probe_gfx1250_arch()
    if arch is None:
        return True
    # gfx1250-strict is the compiler/runtime identity for MI450 A0.  Never let
    # it reach shipped gfx1250 ASM, even if stepping discovery is unavailable.
    if arch == "gfx1250-strict":
        return False
    try:
        return get_asic_revision(arch) >= 1
    except Exception as e:  # noqa: BLE001
        # Arch is gfx1250 here, so an unknown stepping may be A0: fail closed.
        # Mirrors require_gfx1250_asm_or_throw() in csrc/include/aiter_hip_common.h,
        # which likewise only lets an undeterminable ARCH through.
        logger.warning(
            "gfx1250 stepping: could not read ASIC revision (%s); "
            "taking the device for an A0 (fail-closed).",
            e,
        )
        return False


# Probed once at import, not per call: the gate sits at the top of hot ops, and
# a module-level constant keeps it free under torch.compile (a custom op here
# costs ~2.4us/call and turns the answer into an opaque graph node). The stepping
# of a plain gfx1250 takes a rocminfo run, under AITER_GFX1250_A0_ALLOW_ASM=1 as
# well: is_gfx1250_a0() answers there too.
_IS_A0 = not _probe_stepping_ok()
# AITER_GFX1250_A0_ALLOW_ASM=1 lets the shipped gfx1250 asm load on A0 anyway;
# only the kernels a deployment has validated on A0 should run this way.
_ASM_SUPPORTED = os.environ.get("AITER_GFX1250_A0_ALLOW_ASM") == "1" or not _IS_A0


def is_gfx1250_a0() -> bool:
    """True on gfx1250-strict/A0, with or without AITER_GFX1250_A0_ALLOW_ASM.

    For what an A0 has not run for another reason than the asm. One A0 is enough on
    a node with several GPUs: a visible gfx1250-strict or, where a gfx1250 is visible,
    a gfx1250 A0 anywhere on the node, hidden or not. An unreadable gfx1250 stepping
    counts as A0.
    """
    return _IS_A0


def is_gfx1250_asm_supported() -> bool:
    """False if is_gfx1250_a0() (shipped asm is B0+ only), else True.

    Frameworks can call this at startup to select a backend before the hard gate.
    AITER_GFX1250_A0_ALLOW_ASM=1 makes it True on an A0 as well.
    """
    return _ASM_SUPPORTED


def require_gfx1250_asm(op_name: str) -> None:
    """Raise unless is_gfx1250_asm_supported(); no-op with B0+ or other targets only."""
    if _ASM_SUPPORTED or op_name in _A0_ALLOWLIST:
        return
    raise RuntimeError(
        f"{op_name} asm is only supported on gfx1250 B0+ "
        "(a GPU of this node is an MI450 A0: gfx1250-strict, or gfx1250 asicRevision 0)."
    )
