# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
#
# Pure-Python arch constants and env-driven build target resolution.
# No torch dependency — safe to import in build scripts, gen_instances, and tests
# that run without a GPU or a full PyTorch install.
import functools
import os
import re

GFX_MAP = {
    0: "native",
    1: "gfx90a",
    2: "gfx908",
    3: "gfx940",
    4: "gfx941",
    5: "gfx942",
    6: "gfx945",
    7: "gfx1100",
    8: "gfx950",
    9: "gfx1101",
    10: "gfx1102",
    11: "gfx1103",
    12: "gfx1150",
    13: "gfx1151",
    14: "gfx1152",
    15: "gfx1153",
    16: "gfx1200",
    17: "gfx1201",
    18: "gfx1250",
    19: "gfx1250-strict",
    20: "gfx1170",
    21: "gfx1171",
}

# CU counts an explicit GPU_ARCHS build targets for each supported gfx arch, full
# GPU first. One arch ships with several CU counts (e.g. MI308X is gfx942 but has
# fewer CUs than MI300X), so a build keeps the tuned rows for every listed count
# unless CU_NUM replaces them with one count for all arches. Tuned rows for
# unlisted counts are not compiled. Extend this table when adding support for new
# GPU targets or counts.
GFX_CU_NUMS_MAP = {
    "gfx942": (304, 228, 80),  # MI300X/MI325X, MI300A, MI308X
    "gfx950": (256, 128),  # MI350X/MI355X, MI350P
    "gfx1100": (96,),  # Radeon RX 7900 XTX
    "gfx1101": (60,),  # Radeon RX 7800 XT
    "gfx1102": (32,),  # Radeon RX 7600
    "gfx1103": (12,),  # Radeon 780M
    "gfx1150": (16, 12),  # Radeon 890M, Radeon 880M
    "gfx1151": (40,),  # Strix Halo / Radeon 8060S
    "gfx1170": (4,),  # gfx1170 iGPU
    "gfx1171": (4,),  # gfx1171 iGPU
    "gfx1200": (32, 28),  # Radeon RX 9060 XT, Radeon RX 9060
    "gfx1201": (64,),  # Radeon RX 9070 XT / Radeon AI PRO R9700
    "gfx1250": (256, 192, 96),
    "gfx1250-strict": (256,),  # MI450 A0; binary-incompatible with gfx1250 (B0)
}


def target_num_xcds(gfx: str, cu_num: int) -> int:
    # XCD counts for SKUs that differ from the eight-XCD default.
    non_standard_xcds = {
        ("gfx950", 128): 4,  # MI350P
        ("gfx942", 80): 4,  # MI308X
        ("gfx942", 228): 6,  # MI300A
    }
    target = (gfx, int(cu_num))
    if target not in non_standard_xcds:
        return 8
    return non_standard_xcds[target]


@functools.cache
def build_num_xcds(gfx: str) -> int:
    """Resolve and cache the target's XCD count for code generation."""
    # Deferred: chip_info imports this module at load time.
    try:
        from chip_info import get_build_targets
    except ImportError:
        from aiter.jit.utils.chip_info import get_build_targets
    for target_gfx, target_cu in get_build_targets():
        if target_gfx == gfx:
            return target_num_xcds(gfx, target_cu)
    return 8


# gfx1250-strict (MI450 A0) and gfx1250 (B0) are distinct build/code-object
# identities (strict ELF mach 0xeb vs 0x149) and MUST stay separate for build
# targets, caches, tuned configs, prebuilt .co/.hsaco, and JIT rebuild checks.
# The map below is ONLY for sharing source / kernel families at explicitly
# validated dispatch sites. It is NOT a statement of binary compatibility.
GFX_BASE_ARCH = {
    "gfx1250-strict": "gfx1250",
}


def base_gfx_arch(gfx: str) -> str:
    """Kernel-family base arch for ``gfx`` (gfx1250-strict -> gfx1250; identity otherwise).

    Use only to select shared source / kernel definitions at validated dispatch
    sites. NEVER for build targets, cache keys, tuned-config keys, or prebuilt
    binary paths -- those stay keyed by the exact gfx identity.
    """
    return GFX_BASE_ARCH.get(gfx, gfx)


def is_gfx1250_family(gfx: str) -> bool:
    """True for gfx1250 and its variants (gfx1250-strict).

    A kernel-family predicate, not a binary-compatibility claim.
    """
    return base_gfx_arch(gfx) == "gfx1250"


def torch_processor_count_to_cu(gfx: str, processor_count: int) -> int:
    """Return physical CUs from HIP's mode-dependent processor count."""
    gfx = gfx.split(":", 1)[0].lower()
    rdna = gfx.startswith("gfx11") or gfx in ("gfx1200", "gfx1201")
    if rdna:
        wgp_mode = os.getenv("GPU_ENABLE_WGP_MODE", "1")
        numeric_mode = re.match(r"\s*([+-]?[0-9]+)", wgp_mode)
        wgp_enabled = wgp_mode == "true" or (
            numeric_mode is not None and int(numeric_mode.group(1)) != 0
        )
        if wgp_enabled:
            return processor_count * 2
    return processor_count


def _parse_gpu_archs_env(gfx_env: str) -> list[str]:
    """Split a GPU_ARCHS string into a list of non-empty architecture names.

    Raises RuntimeError if no valid architecture names remain after splitting
    on ';' and stripping whitespace — e.g. GPU_ARCHS=" ; " would otherwise
    silently produce an empty target list and fall back to heuristic kernels.
    """
    archs = [g.strip() for g in gfx_env.split(";") if g.strip()]
    if not archs:
        raise RuntimeError(
            f"GPU_ARCHS={gfx_env!r} contains no valid architecture names after splitting on ';'. "
            f"Known targets: {list(GFX_CU_NUMS_MAP)}"
        )
    return archs


def get_build_targets_env() -> list[tuple[str, int]]:
    """Resolve build targets from GPU_ARCHS env var only.  No live GPU detection.

    Each arch expands to every CU count GFX_CU_NUMS_MAP lists for it, or to CU_NUM
    alone when set to a non-zero count; 0 means unset, as for get_cu_num().
    Raises RuntimeError if GPU_ARCHS is not set or names an unknown arch.
    Intended for CI nodes, build scripts, and tests that run without a GPU.
    Use chip_info.get_build_targets() when live GPU fallback is also desired.
    """
    gfx_env = os.getenv("GPU_ARCHS")
    if not gfx_env:
        raise RuntimeError(
            "GPU_ARCHS is not set. "
            "Set GPU_ARCHS=gfx942 (or similar) to resolve build targets without a GPU."
        )

    cu_num_env = os.getenv("CU_NUM")
    cu_num = int(cu_num_env) if cu_num_env else 0
    targets = []
    for gfx in _parse_gpu_archs_env(gfx_env):
        if gfx not in GFX_CU_NUMS_MAP:
            raise RuntimeError(
                f"Unknown gfx '{gfx}' in GPU_ARCHS — add it to "
                f"GFX_CU_NUMS_MAP in build_targets.py. Known targets: "
                f"{list(GFX_CU_NUMS_MAP)}"
            )
        if cu_num:
            targets.append((gfx, cu_num))
        else:
            targets.extend((gfx, listed) for listed in GFX_CU_NUMS_MAP[gfx])
    return targets


def filter_tune_df(tune_df, targets: list):
    """Return the subset of tune_df whose (gfx, cu_num) matches any entry in targets.

    Args:
        tune_df:  pandas DataFrame loaded from a tuning CSV (must have 'gfx' and
                  'cu_num' columns).
        targets:  list of (gfx, cu_num) tuples, as returned by get_build_targets()
                  or get_build_targets_env().

    Returns:
        Filtered DataFrame (original index preserved, no reset).

    Raises RuntimeError if any row names a gpu_model: the generated lookup is
    keyed on (gfx, cu_num, shape) only, so rows tuned on two products that share
    them (MI300X and MI325X) would silently collapse into one kernel. Drop the
    check once codegen and the C++ lookup key on the model as well.
    """
    import pandas as pd

    if "gpu_model" in tune_df.columns:
        models = tune_df["gpu_model"].fillna("").astype(str).str.strip()
        tagged = tune_df[models != ""]
        if len(tagged):
            raise RuntimeError(
                f"{len(tagged)} tuned row(s) name a gpu_model, e.g. "
                f"{tagged.iloc[0].to_dict()}. Kernels compiled from this table "
                "are looked up by (gfx, cu_num, shape) only; per-model rows are "
                "supported only in tables dispatched at runtime, such as "
                "tuned_mha_fwd.csv. Leave gpu_model blank here."
            )

    mask = pd.Series([False] * len(tune_df), index=tune_df.index)
    for gfx, cu_num in targets:
        mask |= (tune_df["gfx"] == gfx) & (tune_df["cu_num"] == cu_num)
    return tune_df[mask]
