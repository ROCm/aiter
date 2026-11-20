# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors
"""Every environment variable MegaMoEV2 reads, in one place.

Read through this module (``envs.AITER_MEGA_...``) rather than ``os.environ``.
A value is read when it is accessed, so the caller decides when it takes effect:
at import, when a kernel is compiled, or when an instance is built.
"""

import os
from collections.abc import Callable
from typing import Any


def _flag(value: str) -> bool:
    return value == "1"


# name -> (parser, default)
environment_variables: dict[str, tuple[Callable[[str], Any], str]] = {
    # Largest MTPR still dispatched fixed-slot (direct expert slots, no count
    # exchange). 511 / 1023 / 2047 admit the 256 / 512 / 1024-token capacities,
    # validated on the EP8 v4_pro layout. Read once, at import.
    "AITER_MEGA_FIXED_SLOT_MAX_MTPR": (int, "255"),
    # Default of forward(mask_invalid_slots=...): combine skips top-k slots with
    # id -1. Off because the id check costs prefill time; callers that pad with
    # -1 ask for it per call.
    "AITER_MEGA_COMBINE_MASK": (_flag, "0"),
    # Load the AOT Stage1/Stage2 bundles when an instance is built.
    "AITER_MEGA_MOE_PRELOAD": (_flag, "0"),
    # Fallbacks for optimizations that are on by default (read per Stage1 compile):
    # GEMM1 quant epilogue columns per lane, 8 or 2.
    "AITER_MEGA_S1_EPI_EVEC": (int, "8"),
    # Paired K loop for fixed-slot GEMM1 tiles with LDS-DMA A copies.
    "AITER_MEGA_S1_FIXED_KPAIR": (_flag, "1"),
    # Compact dispatch producers keep two rows in flight.
    "AITER_MEGA_DISPATCH_FAST_COPY": (_flag, "1"),
    # Small- and large-input paths for the EP8 a8w4 DeepSeek-V4-Pro and Kimi-K3 layouts (gfx950), read when an
    # instance is built. Small: single-kernel runtimes next to the main path (forward_small_m).
    "AITER_MEGA_SMALL_M": (_flag, "0"),
    # Small-input kernel protocol options (mega_moe_small_m.SmallMProtocol), read when a runtime is built.
    # Roles by block index with per-CTA launch counters; every rank must use the same value.
    "AITER_MEGA_SMALL_M_BLOCK_TICKET": (_flag, "1"),
    # The plan is built by one wave per 64-expert chunk.
    "AITER_MEGA_SMALL_M_SPLIT_PLAN": (_flag, "0"),
    # The owner writes the plan to every XCD's slot and each CTA acquires it itself.
    "AITER_MEGA_SMALL_M_DIRECT_PLAN": (_flag, "0"),
    # > 0: plans with at least this many m-tiles run GEMM1 at tile_n 384 (0: off).
    "AITER_MEGA_SMALL_M_WIDE_TILE_MIN_TILES": (int, "0"),
    # Token buckets whose config asks for a 1-CTA-per-CU grid (Kimi-K3: buckets 1 and 4, 127 / 31 consumer
    # CTAs) launch on the 2-CTA-per-CU grid instead, as their fused shared expert calls already do. Read when a
    # runtime is built; the output bytes do not change.
    "AITER_MEGA_SMALL_M_SMALL_BUCKET_GM2": (_flag, "0"),
    # Small-input bucket configs measured on Kimi-K3 (gfx950, real routing): bucket 1 streams W1 with
    # non-temporal loads and a 1-wave-per-EU hint, bucket 16 runs GEMM1 at tile_n 256. Read when a runtime is
    # built; the output bytes do not change.
    "AITER_MEGA_SMALL_M_SMALL_BUCKET_TUNE": (_flag, "1"),
    # Run a replicated shared expert inside the small-input kernel for calls of at most 32 rows (runtimes built
    # with shared_dims; the caller passes forward(shared=True)). Read when a runtime is built.
    "AITER_MEGA_SMALL_M_FUSE_SHARED": (_flag, "0"),
    # Measurement only: the fused shared expert takes MXFP8 input the caller wrote into the runtime's
    # shared_in / shared_in_scale instead of quantizing its BF16 input rows in the kernel.
    "AITER_MEGA_SMALL_M_SHARED_PREQUANT": (_flag, "0"),
    # The shared expert's GEMM1 quantizes its BF16 input rows while loading them (1), or 8 CTAs quantize them
    # into the runtime's buffer first (0).
    "AITER_MEGA_SMALL_M_SHARED_INLINE_QUANT": (_flag, "0"),
    # Fused shared expert tuning: B steps in flight per GEMM1 and GEMM2 unit ("la1,la2"), and GEMM2 units
    # pulling their weight slice into L2 while GEMM1 runs.
    "AITER_MEGA_SMALL_M_SHARED_LA": (str, "2,2"),
    "AITER_MEGA_SMALL_M_SHARED_G2_PREFETCH": (_flag, "0"),
    # The shared expert's GEMM2 runs on the CTAs the combine leaves free (1) or right after its GEMM1 (0).
    "AITER_MEGA_SMALL_M_SHARED_TAIL_G2": (_flag, "1"),
    # ... and its GEMM1 too (1), instead of on the consumers before the epoch gate (0).
    "AITER_MEGA_SMALL_M_SHARED_TAIL_G1": (_flag, "0"),
    # The GEMM1 units start once the plan is out (1), so they do not slow the dispatch, or right away (0).
    "AITER_MEGA_SMALL_M_SHARED_AFTER_PLAN": (_flag, "0"),
    # Measurement only: per-CTA s_memrealtime stamps of the fused kernel (SmallMRuntime._sh_stamps).
    "AITER_MEGA_SMALL_M_SHARED_STAMPS": (_flag, "0"),
    # Measurement only: fused builds skip the shared work (wrong shared output; the routed timeline alone).
    "AITER_MEGA_SMALL_M_SHARED_SKIP": (_flag, "0"),
    # Large: quantization plus one persistent kernel for large per-rank inputs.
    "AITER_MEGA_LARGE_M": (_flag, "0"),
    # Large-input dispatch: "1" sends each token once per destination rank (GEMM1 gathers A rows by
    # index), "0" sends one row per (token, expert); empty follows the large config. Read when an
    # instance is built; every rank must use the same value.
    "AITER_MEGA_LARGE_M_DEST_PAYLOAD": (str, ""),
    # Large-input path with MXFP4 activations (a4w4): FP4 dispatch payload, FP4 x FP4 GEMM1 and GEMM2.
    # Default for MegaMoEV2(large_m_quant=None). Read when an instance is built; every rank must agree.
    "AITER_MEGA_LARGE_M_A4W4": (_flag, "0"),
}


def __getattr__(name: str) -> Any:
    if name in environment_variables:
        parse, default = environment_variables[name]
        return parse(os.environ.get(name, default))
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return list(environment_variables)
