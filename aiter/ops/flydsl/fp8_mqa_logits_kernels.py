# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""High-level FlyDSL FP8 MQA logits (DeepSeek lightning indexer) API.

Wraps the gfx942/gfx950 kernel builders in
``aiter.ops.flydsl.kernels.mqa_logits.fp8_mqa_logits`` with:
  - The kernel-variant registry and shape-adaptive auto-selection
    (``_auto_variant`` / ``KERNEL_VARIANTS`` / ``DEFAULT_VARIANT``).
  - A build cache keyed by shape/variant/dtype-conversion flags
    (``compile_fp8_mqa_logits``).
  - Output-column alignment, and the KV-column split (``grid.y``) heuristic
    that fills the device for small-M shapes. Query rows are not padded.
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass
from functools import lru_cache

import flydsl.compiler as flyc
import torch

from aiter.jit.utils.chip_info import get_gfx

from .kernels.mqa_logits.fp8_mqa_logits import (
    _MFMA16,
    _MFMA16_K128,
    _MFMA32_K64,
    _build_kernel_mfma_lds_pipe,
    _build_kernel_mfma_r_w,
)
from .kernels.mqa_logits.fp8_mqa_logits_gfx942_lds import (
    _build_kernel_mfma_lds_gfx942,
)
from .kernels.tensor_shim import _run_compiled

__all__ = [
    "DEFAULT_VARIANT",
    "KERNEL_VARIANTS",
    "compile_fp8_mqa_logits",
    "flydsl_fp8_mqa_logits",
]

# Default KV tile width (columns processed per inner-loop iteration).
_BLOCK_KV = 128

_DEFAULT_COMPILE_HINTS = {
    "waves_per_eu": 2,
    "fast_fp_math": True,
}

# Resolved once at import so the variant registry below can be built statically.
# The guard keeps the module importable on a host with no GPU (CI collecting
# tests, doc builds), where ``get_gfx()`` raises.
#
# The sentinel is deliberately not a real arch.
# Here the arch selects the kernel registry, so naming a real arch
# would register variants that cannot run and defer the failure to a compile or
# launch error. Returning ``"unknown"`` instead leaves ``_VARIANT_BUILDERS`` empty and lets
# ``_auto_variant`` raise NotImplementedError naming the arch. Hence, the import succeeds,
# and the first actual use fails with a clear message. ``_split_policy`` already
# treats an unrecognised arch as gfx942, so it needs no separate handling.
try:
    _ARCH = get_gfx()
except Exception:  # noqa: BLE001
    _ARCH = "unknown"


@dataclass(frozen=True)
class _SplitPolicy:
    """Per-arch tuning for the ``grid.y`` KV-column split (``_auto_num_splits``).

    Fields
    ------
    min_seq_len_kv : int
        Never split below this ``seq_len_kv``. 0 means "no gate" -- let
        ``min_tiles_per_split`` do the limiting, which it does automatically
        once the window holds fewer than that many tiles.
    min_tiles_per_split : int
        Caps ``num_splits`` at ``(seq_len_kv // block_kv) // min_tiles_per_split``.
        Below about this many tiles per split the per-block fixed cost (Q/weight
        preload, plus the LDS builder's pipeline prologue) stops being amortized.
        Note this is denominated in *tiles*, so its column-equivalent scales with
        the variant's ``block_kv``.
    cu_oversub : int
        Target total blocks as a multiple of the device CU count.
    fallback_cu : int
        Nominal CU count to assume when the device query fails.
    block_overhead_tiles : int | None
        Per-block fixed cost, in BKV tiles, of the occupancy-aware cost model
        (``_splits_by_wave_cost``). None keeps the ``cu_oversub`` target.
    """

    min_seq_len_kv: int
    min_tiles_per_split: int
    cu_oversub: int
    fallback_cu: int
    block_overhead_tiles: int | None = None


_SPLIT_POLICIES = {
    # Tuned on MI300X (304 CU) against the direct-load builder at BKV=128,
    # where min_tiles_per_split=8 is 1024 KV columns.
    "gfx942": _SplitPolicy(
        min_seq_len_kv=4096,
        min_tiles_per_split=8,
        cu_oversub=4,
        fallback_cu=304,
        block_overhead_tiles=8,  # fitted on MI325X
    ),
    # Tuned on MI355X (256 CU) against the LDS-pipelined builder.
    "gfx950": _SplitPolicy(
        min_seq_len_kv=0, min_tiles_per_split=2, cu_oversub=4, fallback_cu=256
    ),
}

# gfx942 LDS-staged variants (BKV=64), tuned on MI300X.
_BKV942 = 64
_LDS942_SPLIT_POLICY = _SplitPolicy(
    min_seq_len_kv=0, min_tiles_per_split=2, cu_oversub=4, fallback_cu=304
)

# Long cached-prefix windows (seq_len_kv > seq_len, at least this many columns)
# run hundreds of tiles per block, so a grid of only a few rounds of resident
# blocks leaves the last round alone on the GPU. Split the KV range until the
# grid holds _LDS942_PREFIX_ROUNDS rounds.
_LDS942_PREFIX_ROUNDS = 6
_LDS942_PREFIX_MIN_KV = 16384


def _lds942_num_splits(seq_len, seq_len_kv, rows_per_block, blocks_per_cu, device):
    """grid.y splits for the gfx942 LDS variants."""
    pol = _LDS942_SPLIT_POLICY
    num_splits = _auto_num_splits(
        seq_len, seq_len_kv, rows_per_block, _BKV942, device, pol=pol
    )
    if seq_len_kv > seq_len and seq_len_kv >= _LDS942_PREFIX_MIN_KV:
        grid_x = -(-seq_len // rows_per_block)
        slots = _device_cu_count(device) * blocks_per_cu
        max_splits = max(1, (seq_len_kv // _BKV942) // pol.min_tiles_per_split)
        want = math.ceil(_LDS942_PREFIX_ROUNDS * slots / grid_x)
        num_splits = max(num_splits, min(want, max_splits, _MAX_SPLITS))
    # The kernel sizes its descending slices in i32 from
    # tiles * num_splits * (num_splits + 1), plus num_splits * (num_splits + 1).
    tiles = -(-seq_len_kv // _BKV942)
    while num_splits > 1 and (tiles + 1) * num_splits * (num_splits + 1) >= 2**31:
        num_splits -= 1
    return num_splits


def _split_policy() -> _SplitPolicy:
    """Split-policy constants for the current arch (gfx942's, conservatively,
    for anything unrecognized)."""
    return _SPLIT_POLICIES.get(_ARCH, _SPLIT_POLICIES["gfx942"])


@lru_cache(maxsize=8)
def _device_cu_count(device_index: int) -> int:
    """Compute-unit count for a CUDA/HIP device (cached); the arch's nominal
    count if the query fails."""
    try:
        return torch.cuda.get_device_properties(device_index).multi_processor_count
    except Exception:  # noqa: BLE001
        return _split_policy().fallback_cu


# Upper bound on the grid.y splits the cost model searches.
_MAX_SPLITS = 64


@lru_cache(maxsize=256)
def _splits_by_wave_cost(grid_x, effective_cus, window_tiles, max_splits, overhead):
    """``num_splits`` in [1, min(max_splits, _MAX_SPLITS)] minimizing the
    wave-quantized cost
    ``ceil(grid_x * s / effective_cus) * (ceil(window_tiles / s) + overhead)``."""
    return min(
        range(1, min(max_splits, _MAX_SPLITS) + 1),
        key=lambda s: -(-(grid_x * s) // effective_cus)
        * (-(-window_tiles // s) + overhead),
    )


def _max_blocks_per_cu(launcher, args):
    """Max resident blocks per CU of *launcher*'s kernel, cached on the launcher.
    None on a first call during graph capture, where HIP cannot load a module."""
    if not hasattr(launcher, "_max_blocks_per_cu"):
        if torch.cuda.is_current_stream_capturing():
            return None
        # Meta tensors make flyc.compile compile only, without launching.
        args = [a.to("meta") if isinstance(a, torch.Tensor) else a for a in args]
        launcher._max_blocks_per_cu = flyc.compile(launcher, *args).max_blocks_per_cu()
    return launcher._max_blocks_per_cu


def _auto_num_splits(
    seq_len: int,
    seq_len_kv: int,
    rows_per_block: int,
    block_kv: int,
    device_index: int,
    blocks_per_cu: int | None = None,
    pol: _SplitPolicy | None = None,
) -> int:
    """KV-column splits (grid.y) to fill the device when the row grid is small.

    For small-M / large-N shapes the ``ceil(seq_len/RPB)`` row grid leaves the
    device block-starved; splitting each row's window across ``grid.y`` recovers
    occupancy at no correctness cost (logits[m,n] are independent across n).
    Returns 1 once the row grid alone oversubscribes the device. The tuning
    constants are per-arch (``_SPLIT_POLICIES``) unless ``pol`` is given.

    With ``blocks_per_cu`` known, minimizes ``_splits_by_wave_cost`` over
    ``cu_count * blocks_per_cu`` instead, since resident blocks per CU depend on
    the compiled kernel (its register and LDS use), not only on the device.
    """
    pol = pol or _split_policy()
    grid_x = (seq_len + rows_per_block - 1) // rows_per_block
    if grid_x == 0 or seq_len_kv < pol.min_seq_len_kv:
        return 1
    max_splits = max(1, (seq_len_kv // block_kv) // pol.min_tiles_per_split)
    if blocks_per_cu is not None:
        # The window bounds live on the device; the full KV extent stands in.
        return _splits_by_wave_cost(
            grid_x,
            _device_cu_count(device_index) * blocks_per_cu,
            seq_len_kv // block_kv,
            max_splits,
            pol.block_overhead_tiles,
        )
    target_blocks = pol.cu_oversub * _device_cu_count(device_index)
    if grid_x >= target_blocks:
        return 1
    return max(1, min(math.ceil(target_blocks / grid_x), max_splits))


# Kernel-variant registry (arch-dependent).
#
# gfx942 keeps its original ``"mfma_r<RPB>_w<WPB>"`` tags unchanged: RPB query
# rows per block, WPB waves per block, block_kv fixed at _BLOCK_KV.
#
# gfx950 variants carry the MFMA shape and block_kv in the tag, because there
# the atom and tile width both vary:
#     "mfma<MxNxK>_bkv<B>_r<RPB>_w<WPB>[_lds<NUM_BUFFERS>]"
# The ``_lds`` suffix selects the LDS-pipelined builder, in which all WPB waves
# share one staged KV tile and partition rows, so a block owns RPB*WPB rows.
#
# Each entry hardcodes its own block_kv, overriding whatever the caller passed
# to ``compile_fp8_mqa_logits``.


def _mk_builder(
    rpb, wpb, *, mfma=_MFMA16, bkv=None, lds=None, swizzle=True, prefetch_depth=2
):
    """Registry entry factory.

    ``lds`` is None for the direct-load builder, else the LDS slot count.
    ``prefetch_depth`` controls the software-pipeline depth for LDS variants:
    tiles 0..PD-1 are prefetched into flight before the steady-state loop, and
    each iteration issues one new DMA while waiting for the oldest in-flight tile.
    Defaults to 2. Variants with PD != 2 append ``_pd{PD}``
    to their tag so the cache and registry can hold both simultaneously.
    Constraint: ``(PD-1) * NUM_ASYNC_LOADS ≤ 63`` (gfx9 vmcnt encoding limit).

    Also records ``mfma.MFMA_M`` in ``_VARIANT_MFMA_M`` so ``_resolve_variant``
    can reject a ``num_heads`` the chosen variant's atom cannot tile (the
    kernel builders only assert this deep inside, e.g. H=16 against an
    MFMA_M=32 atom) with a clear, host-side error instead.
    """
    extra = {} if bkv is None else {"block_kv": bkv}
    if lds is None:
        builder = lambda **kw: _build_kernel_mfma_r_w(
            **{**kw, **extra}, rows_per_block=rpb, waves_per_block=wpb, mfma=mfma
        )
    else:
        builder = lambda **kw: _build_kernel_mfma_lds_pipe(
            **{**kw, **extra},
            rows_per_block=rpb,
            waves_per_block=wpb,
            mfma=mfma,
            swizzle=swizzle,
            num_buffers=lds,
            prefetch_depth=prefetch_depth,
        )
    return builder, mfma.MFMA_M


_VARIANT_BUILDERS = {}
_VARIANT_MFMA_M = {}


def _register_variants(entries):
    for tag, (builder, mfma_m) in entries.items():
        _VARIANT_BUILDERS[tag] = builder
        _VARIANT_MFMA_M[tag] = mfma_m


# gfx942 auto-selection keeps the direct-load kernel below 16 rows (decode /
# spec-verify sized calls) and below 2048 KV columns (short-KV calls where the
# LDS staging overhead regresses on both 304-CU MI325X and 80-CU MI308X).
_LDS942_MIN_SEQ_LEN = 16
_LDS942_MIN_SEQ_LEN_KV = 2048

# Maximum head size (D) for LDS variants. With BKV=64 and 2 double-buffered
# slots, total LDS = 2*(BKV*D + 256). D=256 uses 33280 bytes (fits 64kB);
# D=512 needs 66048 bytes (exceeds the 64kB hardware limit on gfx942).
_LDS942_MAX_HEAD_SIZE = 256


def _mk_lds942_builder(rpw, wpb, bkv):
    """gfx942 LDS-staged builder: ``rpw`` rows per wave, ``wpb`` waves share one
    KV tile of ``bkv`` columns (see ``_build_kernel_mfma_lds_gfx942``)."""

    def builder(**kw):
        return _build_kernel_mfma_lds_gfx942(
            **{**kw, "block_kv": bkv},
            rows_per_wave=rpw,
            waves_per_block=wpb,
        )

    return builder, _MFMA16.MFMA_M


# Per-variant compile-hint overrides. The gfx942 LDS variants keep only their
# own rows' Q and weights in registers, so they fit 3 waves/SIMD (2 for 128
# heads with an FN operand, see compile_fp8_mqa_logits).
_VARIANT_COMPILE_HINTS = {}

# The gfx942 LDS variants; the launcher gives them _LDS942_SPLIT_POLICY.
_LDS942_VARIANTS = set()

if _ARCH == "gfx942":
    _register_variants(
        {f"mfma_r{r}_w{w}": _mk_builder(r, w) for r in (1, 2, 4) for w in (1, 2, 4)}
    )
    _LDS942_VARIANTS.update(f"mfma_bkv64_r{r}_w4_lds2" for r in (1, 2, 4))
    _register_variants(
        {
            f"mfma_bkv64_r{r}_w4_lds2": _mk_lds942_builder(r, 4, _BKV942)
            for r in (1, 2, 4)
        }
    )
    # SLP off: the ReLU x weight epilogue stays scalar v_fmac, which issues under
    # the MFMAs; SLP's v_pk_fma_f32 pairs (plus v_mov) wait for them.
    _VARIANT_COMPILE_HINTS.update(
        {
            t: {"waves_per_eu": 3, "llvm_options": {"slp-threshold": 100000}}
            for t in _LDS942_VARIANTS
        }
    )

# gfx942 rows-per-wave cap for the auto-selected LDS variant, by num_heads: the
# largest RPW whose Q and weights fit the VGPR budget for 3 waves/SIMD at D=128.
_GFX942_LDS_BY_H = {16: 4, 32: 4, 64: 2, 128: 1}


def _gfx942_lds_rpw(seq_len, seq_len_kv, num_heads):
    """Rows per wave for the auto-selected gfx942 LDS variant.

    More rows per wave reuse each staged KV tile more, but only pay off when
    those rows can see the tile. Start from the VGPR cap and lower it where a
    block's rows see little of its KV range. The boundaries were swept on
    MI300X; each one is where the faster choice flips.
    """
    cap = _GFX942_LDS_BY_H[num_heads]
    if seq_len < 64:
        # Under 64 rows (4 blocks at RPW=4) the rows usually come from
        # different sequences, so a wide block shares almost nothing.
        return 1
    if seq_len_kv <= seq_len:
        # No cached prefix: windows are causal triangles no longer than the
        # chunk. Below 4096 rows RPW=1 wins; from 4096, RPW=2 keeps some reuse.
        return 1 if seq_len < 4096 else min(cap, 2)
    if seq_len <= 256 and seq_len_kv > 64 * seq_len:
        # A few hundred rows against a much longer KV: grid.y carries the
        # parallelism and RPW=2 is fastest. From ~512 rows the cap wins again.
        return min(cap, 2)
    return cap


if _ARCH == "gfx950":
    # CDNA4 scaled MFMA atoms (K=128/64): gfx950-only, since those instructions
    # require native FN operands and do not exist on gfx942.
    _K64 = _MFMA32_K64
    _K128 = _MFMA16_K128
    _register_variants(
        {
            # -- direct load: every wave fetches its own KV tile, no LDS --
            "mfma16x16x128_bkv128_r1_w1": _mk_builder(1, 1, mfma=_K128, bkv=128),
            "mfma16x16x128_bkv128_r2_w1": _mk_builder(2, 1, mfma=_K128, bkv=128),
            "mfma16x16x128_bkv128_r1_w2": _mk_builder(1, 2, mfma=_K128, bkv=128),
            "mfma16x16x128_bkv128_r2_w2": _mk_builder(2, 2, mfma=_K128, bkv=128),
            "mfma32x32x64_bkv128_r1_w1": _mk_builder(1, 1, mfma=_K64, bkv=128),
            "mfma32x32x64_bkv128_r2_w1": _mk_builder(2, 1, mfma=_K64, bkv=128),
            "mfma32x32x64_bkv128_r1_w2": _mk_builder(1, 2, mfma=_K64, bkv=128),
            "mfma32x32x64_bkv128_r2_w2": _mk_builder(2, 2, mfma=_K64, bkv=128),
            # -- LDS double-buffered: WPB waves share one staged KV tile --
            "mfma32x32x64_bkv64_r1_w2_lds2": _mk_builder(
                1, 2, mfma=_K64, bkv=64, lds=2
            ),
            "mfma32x32x64_bkv64_r2_w2_lds2": _mk_builder(
                2, 2, mfma=_K64, bkv=64, lds=2
            ),
            "mfma32x32x64_bkv64_r2_w4_lds2": _mk_builder(
                2, 4, mfma=_K64, bkv=64, lds=2
            ),
            "mfma32x32x64_bkv128_r1_w2_lds2": _mk_builder(
                1, 2, mfma=_K64, bkv=128, lds=2
            ),
            "mfma32x32x64_bkv128_r2_w2_lds2": _mk_builder(
                2, 2, mfma=_K64, bkv=128, lds=2
            ),
            "mfma32x32x64_bkv128_r2_w4_lds2": _mk_builder(
                2, 4, mfma=_K64, bkv=128, lds=2
            ),
            "mfma32x32x64_bkv256_r1_w2_lds2": _mk_builder(
                1, 2, mfma=_K64, bkv=256, lds=2
            ),
            "mfma32x32x64_bkv256_r2_w2_lds2": _mk_builder(
                2, 2, mfma=_K64, bkv=256, lds=2
            ),
            "mfma16x16x128_bkv64_r2_w2_lds2": _mk_builder(
                2, 2, mfma=_K128, bkv=64, lds=2
            ),
            "mfma16x16x128_bkv128_r1_w2_lds2": _mk_builder(
                1, 2, mfma=_K128, bkv=128, lds=2
            ),
            "mfma16x16x128_bkv128_r2_w2_lds2": _mk_builder(
                2, 2, mfma=_K128, bkv=128, lds=2
            ),
            "mfma16x16x128_bkv128_r2_w4_lds2": _mk_builder(
                2, 4, mfma=_K128, bkv=128, lds=2
            ),
            "mfma16x16x128_bkv256_r2_w2_lds2": _mk_builder(
                2, 2, mfma=_K128, bkv=256, lds=2
            ),
            # -- LDS triple-buffered: same in-flight depth as _lds2 but the
            #    reader/writer barrier is elided (num_buffers > prefetch_depth) --
            "mfma32x32x64_bkv64_r1_w2_lds3": _mk_builder(
                1, 2, mfma=_K64, bkv=64, lds=3
            ),
            "mfma32x32x64_bkv64_r2_w2_lds3": _mk_builder(
                2, 2, mfma=_K64, bkv=64, lds=3
            ),
            "mfma32x32x64_bkv64_r2_w4_lds3": _mk_builder(
                2, 4, mfma=_K64, bkv=64, lds=3
            ),
            "mfma32x32x64_bkv128_r1_w2_lds3": _mk_builder(
                1, 2, mfma=_K64, bkv=128, lds=3
            ),
            "mfma32x32x64_bkv128_r2_w4_lds3": _mk_builder(
                2, 4, mfma=_K64, bkv=128, lds=3
            ),
            # -- K128/bkv64 triple-buffered (complement the _lds2 entry above).
            #
            # At H=32, mfma16x16x128 gives M_TILES=2 and N_TILES=4 per BKV-64
            # tile (8 MFMAs/wave), vs mfma32x32x64's M_TILES=1 N_TILES=2
            # (4 MFMAs/wave).  Despite the 2x MFMA advantage, K128 measured
            # slower for H=32 square shapes: MFMA_N=16 (vs 32) doubles the
            # scatter-write count per BKV tile and adds an extra shuffle in the
            # head-reduce butterfly, erasing the MFMA gain.  K64 + WPB=4 is
            # the preferred auto-selection for H<=32; these variants are kept
            # as exploration coverage and may perform better for higher H. --
            "mfma16x16x128_bkv64_r1_w2_lds3": _mk_builder(
                1, 2, mfma=_K128, bkv=64, lds=3
            ),
            "mfma16x16x128_bkv64_r2_w2_lds3": _mk_builder(
                2, 2, mfma=_K128, bkv=64, lds=3
            ),
            "mfma16x16x128_bkv128_r4_w4_lds3": _mk_builder(
                4, 4, mfma=_K128, bkv=128, lds=3
            ),
            "mfma16x16x128_bkv128_r2_w2_lds3": _mk_builder(
                2, 2, mfma=_K128, bkv=128, lds=3
            ),
        }
    )

KERNEL_VARIANTS = tuple(_VARIANT_BUILDERS.keys())
# None on an unsupported/undetected arch: there is no variant to name when
# _VARIANT_BUILDERS is empty, and compile_fp8_mqa_logits' membership check then
# rejects it with the available-variants list rather than a confusing KeyError.
DEFAULT_VARIANT = (
    "mfma_r2_w4"
    if _ARCH == "gfx942"
    else ("mfma32x32x64_bkv64_r1_w2_lds3" if _ARCH == "gfx950" else None)
)

# Parses both tag schemes; group 1 is the shape (None for the gfx942 tags),
# then block_kv (None -> _BLOCK_KV), RPB, WPB, and the LDS buffer count.
_TAG_RE = re.compile(
    r"^mfma(?P<shape>\d+x\d+x\d+)?(?:_bkv(?P<bkv>\d+))?"
    r"_r(?P<rpb>\d+)_w(?P<wpb>\d+)(?:_lds(?P<lds>\d+))?$"
)


def _parse_variant(tag):
    """(block_kv, rows_per_block_effective) for the row grid and KV splits.

    For ``_lds`` variants the WPB waves partition rows within one shared KV
    tile, so a block owns RPB*WPB rows. A short tail is masked in the kernel.
    """
    m = _TAG_RE.match(tag)
    if m is None:
        return _BLOCK_KV, 1
    bkv = int(m.group("bkv")) if m.group("bkv") else _BLOCK_KV
    rpb, wpb = int(m.group("rpb")), int(m.group("wpb"))
    return bkv, (rpb * wpb if m.group("lds") else rpb)


def _auto_variant(seq_len, seq_len_kv, num_heads):
    """Pick a variant from the problem shape.

    gfx942: RPB from ``seq_len * seq_len_kv`` thresholds; in the middle band an
        odd ``seq_len`` stays at RPB 1. WPB=2 packs more column
        tiles per wave when M and N are both large, else WPB=4 for more
        wavefronts on small-M / short-window shapes.

    gfx950 H>=128: mfma32x32x64 at r=1 always -- ample compute, more blocks.

    gfx950 H<=32: mfma32x32x64 r=2 with WPB=4 everywhere except streaming
        shapes, which keep WPB=2.
        K64 gives M_TILES=1 at H=32 -- half the compute of H=64 -- so the
        smaller tile grid benefits from extra wavefronts per block (WPB=4)
        rather than more blocks (WPB=2), which keeps the SIMD units busier
        when the row grid alone under-saturates the device.

    gfx950 H in (32, 128): mfma32x32x64 with r=2 for streaming / large-square
        shapes (KV pressure high), r=1 otherwise.
    """
    if _ARCH == "gfx942":
        rpb2_min_elems = 2**19
        rpb4_min_elems = 2**21
        elems = seq_len * seq_len_kv
        if elems < rpb2_min_elems:
            rpb = 1
        elif elems < rpb4_min_elems:
            rpb = 2 if seq_len % 2 == 0 else 1
        else:
            rpb = 4
        wpb = 2 if (seq_len >= 2048 and seq_len_kv >= 8192) else 4
        return f"mfma_r{rpb}_w{wpb}"
    if _ARCH == "gfx950":
        if num_heads >= 128:
            return "mfma32x32x64_bkv64_r1_w2_lds3"
        streaming = seq_len_kv > 2 * seq_len
        large_square = seq_len >= 8192 and seq_len_kv >= seq_len
        if num_heads <= 32:
            if streaming:
                return "mfma32x32x64_bkv64_r2_w2_lds3"
            return "mfma32x32x64_bkv64_r2_w4_lds3"
        r = 2 if streaming or large_square else 1
        return f"mfma32x32x64_bkv64_r{r}_w2_lds3"
    raise NotImplementedError(
        f"fp8_mqa_logits has no FlyDSL variants for arch {_ARCH!r}; "
        "supported: gfx942, gfx950"
    )


def _resolve_variant(variant, seq_len, seq_len_kv, num_heads, head_size=128):
    """Effective variant: explicit ``variant=`` > env var > shape-adaptive."""
    tag = variant or os.environ.get("FLYDSL_FP8_MQA_LOGITS_VARIANT")
    if not tag:
        tag = _auto_variant(seq_len, seq_len_kv, num_heads)
        if (
            _ARCH == "gfx942"
            and num_heads in _GFX942_LDS_BY_H
            and head_size <= _LDS942_MAX_HEAD_SIZE
            and seq_len >= _LDS942_MIN_SEQ_LEN
            and seq_len_kv >= _LDS942_MIN_SEQ_LEN_KV
        ):
            rpw = _gfx942_lds_rpw(seq_len, seq_len_kv, num_heads)
            tag = f"mfma_bkv64_r{rpw}_w4_lds2"
    if tag not in _VARIANT_BUILDERS:
        raise ValueError(
            f"unknown fp8_mqa_logits variant {tag!r} for arch {_ARCH}; "
            f"available: {list(KERNEL_VARIANTS)}"
        )
    # The public API only checks num_heads is a power of two; a variant's atom
    # additionally requires num_heads % MFMA_M == 0 (e.g. gfx950's H<=32 tags
    # all use an MFMA_M=32 atom, so H=16 has no compatible variant at all).
    # Catch that here with a clear message instead of the builder's internal
    # `assert H % MFMA_M == 0` surfacing deep inside kernel construction.
    mfma_m = _VARIANT_MFMA_M[tag]
    if num_heads % mfma_m != 0:
        raise NotImplementedError(
            f"fp8_mqa_logits: num_heads={num_heads} is not a multiple of "
            f"MFMA_M={mfma_m} required by variant {tag!r} on arch {_ARCH}; "
            f"no compatible variant is registered for this num_heads on {_ARCH}"
        )
    return tag


@lru_cache(maxsize=32)
def compile_fp8_mqa_logits(
    *,
    num_heads: int,
    head_size: int,
    block_kv: int = _BLOCK_KV,
    paged: bool = False,
    # None only on an unsupported/undetected arch, where DEFAULT_VARIANT is None
    # and no variant exists; the membership check below rejects it.
    variant: str | None = DEFAULT_VARIANT,
    convert_q_fn: bool = False,
    convert_kv_fn: bool = False,
    clean_logits: bool = True,
):
    """Return a cached, compiled FlyDSL launcher for the given shape config.

    ``num_heads``/``head_size`` are compile-time constants (powers of two, D in
    {64, 128}); ``variant`` is an ``mfma_r<RPB>_w<WPB>`` tag (see
    ``KERNEL_VARIANTS``); ``convert_q_fn``/``convert_kv_fn`` mark an FP8 FN
    operand whose -0 (0x80) byte the kernel patches to FNUZ +0.
    ``clean_logits`` selects whether the kernel also writes -inf to the
    out-of-window positions; like the convert flags it is a compile-time
    specialization, so the False kernel carries none of that code. ``paged`` is
    reserved for a future variant and must be False.
    """
    if paged:
        raise NotImplementedError(
            "Paged FlyDSL fp8_mqa_logits is Phase 2 and not implemented yet."
        )
    if variant not in _VARIANT_BUILDERS:
        raise ValueError(
            f"unknown fp8_mqa_logits variant {variant!r}; "
            f"available: {list(KERNEL_VARIANTS)}"
        )
    if variant in _LDS942_VARIANTS and head_size > _LDS942_MAX_HEAD_SIZE:
        raise ValueError(
            f"fp8_mqa_logits variant {variant!r} requires "
            f"head_size <= {_LDS942_MAX_HEAD_SIZE} (64 KB LDS limit on gfx942), "
            f"got head_size={head_size}"
        )
    launcher = _VARIANT_BUILDERS[variant](
        num_heads=num_heads,
        head_size=head_size,
        block_kv=block_kv,
        convert_q_fn=convert_q_fn,
        convert_kv_fn=convert_kv_fn,
        clean_logits=clean_logits,
    )
    hints = {**_DEFAULT_COMPILE_HINTS, **_VARIANT_COMPILE_HINTS.get(variant, {})}
    if variant in _LDS942_VARIANTS and (
        head_size > 128 or (num_heads >= 128 and (convert_q_fn or convert_kv_fn))
    ):
        # D>128 exceeds the 3-wave/SIMD LDS/VGPR budget; 128 heads with an FN
        # operand spills at 3 waves/SIMD's 168 VGPRs.
        hints["waves_per_eu"] = 1 if head_size > 128 else 2
    launcher.compile_hints = hints
    return launcher


def flydsl_fp8_mqa_logits(
    Q,
    KV,
    kv_scales,
    weights,
    cu_starts,
    cu_ends,
    clean_logits=True,
    stream=None,
    variant=None,
):
    """FlyDSL gfx942/gfx950 FP8 MQA logits -- drop-in replacement for the Triton ``fp8_mqa_logits``.

    Q:            [seq_len, NUM_HEADS, HEAD_SIZE], dtype float8
    KV:           [seq_len_kv, HEAD_SIZE], dtype float8
    kv_scales:    [seq_len_kv], dtype float32
    weights:      [seq_len, NUM_HEADS], dtype float32
    cu_starts:    [seq_len], dtype int32, per-row window start (inclusive)
    cu_ends:      [seq_len], dtype int32, per-row window end (exclusive)
    clean_logits: bool. If True, positions outside [cu_starts[i], cu_ends[i])
                  in row i are written as -inf -- by the kernel itself, as part
                  of the same launch; the output is never pre-filled. If False,
                  the kernel skips those positions and the caller owns whatever
                  is left there.
    stream:       optional HIP stream; defaults to the current stream.
    variant:      optional kernel-variant tag (see ``KERNEL_VARIANTS``). If None,
                  taken from ``FLYDSL_FP8_MQA_LOGITS_VARIANT`` or, failing that,
                  chosen adaptively from the problem shape (``_auto_variant``).

    Returns
    -------
    logits: [seq_len, seq_len_kv], dtype float32.
    """
    seq_len, num_heads, head_size = Q.shape
    seq_len_kv = KV.shape[0]
    assert num_heads & (num_heads - 1) == 0, "num q. heads should be power of 2."
    assert head_size & (head_size - 1) == 0, "head size should be power of 2."

    # The gfx950 launcher assumes flat, contiguous row-major Q/KV: it derives
    # per-row/per-column byte offsets from the logical shape alone, with no
    # stride operand forwarded to the kernel. For the contiguous case, this is a no-op.
    Q = Q.contiguous()
    KV = KV.contiguous()

    # FlyDSL's DLPack tensor adaptor rejects 0-dim tensors, but the per-token
    # ``kv_scales`` collapses to a scalar when seq_len_kv == 1 (and ``weights``
    # could too). Reshape the 1-D / 2-D inputs back to their logical rank so the
    # kernel always sees indexable tensors (matches the Triton pointer path).
    kv_scales = kv_scales.reshape(seq_len_kv)
    weights = weights.reshape(seq_len, num_heads)
    cu_starts = cu_starts.reshape(seq_len)
    cu_ends = cu_ends.reshape(seq_len)

    # The gfx942 fp8 MFMA reads operands as e4m3 FNUZ (bias 8). For an e4m3 FN
    # operand (OCP, bias 7) the same byte encodes exactly 2x the FNUZ value (the
    # only data byte that differs is FN -0 = 0x80, which is FNUZ NaN), so we pass
    # the raw bytes through, let the kernel patch 0x80 -> +0, and undo the 2x per
    # FN operand by scaling kv_scales -- ReLU is positive-homogeneous, so
    # logits = sum_h ReLU(QK*scale)*w is preserved.
    _fnuz = torch.float8_e4m3fnuz
    _fn = torch.float8_e4m3fn
    _arch = get_gfx()
    if _arch == "gfx950":
        # gfx950's scaled MFMA atoms (_MFMA16_K128 / _MFMA32_K64) require
        # native FN operands and reject FNUZ outright.
        assert (
            Q.dtype == _fn and KV.dtype == _fn
        ), f"gfx950 fp8_mqa_logits requires native e4m3fn Q/KV; got {Q.dtype}, {KV.dtype}"
    else:
        assert Q.dtype in (_fnuz, _fn) and KV.dtype in (
            _fnuz,
            _fn,
        ), f"Q/KV must be e4m3 fp8 (fnuz or fn); got {Q.dtype}, {KV.dtype}"
    # Only gfx942 needs that conversion; other fp8 archs read operands in their
    # native dtype, so the FN->FNUZ recast there would corrupt them.
    convert_q_fn = _arch == "gfx942" and Q.dtype != _fnuz
    convert_kv_fn = _arch == "gfx942" and KV.dtype != _fnuz
    scale_mul = (2.0 if convert_q_fn else 1.0) * (2.0 if convert_kv_fn else 1.0)
    if scale_mul != 1.0:
        kv_scales = kv_scales.to(torch.float32) * scale_mul

    variant = _resolve_variant(variant, seq_len, seq_len_kv, num_heads, head_size)

    _BKV, _ROWS_PER_BLOCK = _parse_variant(variant)

    launcher = compile_fp8_mqa_logits(
        num_heads=num_heads,
        head_size=head_size,
        block_kv=_BKV,
        paged=False,
        variant=variant,
        convert_q_fn=convert_q_fn,
        convert_kv_fn=convert_kv_fn,
        clean_logits=bool(clean_logits),
    )

    # No torch.full even when clean_logits: the kernel writes -inf itself.
    aligned_size = 256
    seq_len_kv_aligned = (seq_len_kv + aligned_size - 1) // aligned_size * aligned_size
    logits = torch.empty(
        (seq_len, seq_len_kv_aligned),
        dtype=torch.float32,
        device=Q.device,
    )[:, :seq_len_kv]

    if stream is None:
        stream = torch.cuda.current_stream()

    tensors = (Q, KV, kv_scales, weights, cu_starts, cu_ends, logits)
    scalars = (int(seq_len), int(seq_len_kv), int(logits.stride(0)))

    with torch.cuda.device(Q.device.index):
        if variant in _LDS942_VARIANTS:
            # The gfx942 LDS variants (registered only on gfx942) use their own
            # split policy; every other variant keeps the per-arch one. A block
            # puts one wave on each SIMD, so waves/SIMD is blocks/CU.
            blocks_per_cu = launcher.compile_hints["waves_per_eu"]
            num_splits = _lds942_num_splits(
                seq_len, seq_len_kv, _ROWS_PER_BLOCK, blocks_per_cu, Q.device.index
            )
        else:
            blocks_per_cu = None
            if _split_policy().block_overhead_tiles is not None:
                blocks_per_cu = _max_blocks_per_cu(
                    launcher, (*tensors, *scalars, 1, stream)
                )
            num_splits = _auto_num_splits(
                seq_len,
                seq_len_kv,
                _ROWS_PER_BLOCK,
                _BKV,
                Q.device.index,
                blocks_per_cu,
            )
        _run_compiled(launcher, *tensors, *scalars, int(num_splits), stream)

    return logits[:seq_len, :]
