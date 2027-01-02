# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Tune catalog for the FlyDSL MXFP4/MXFP6/MXFP8 preshuffle GEMM (gfx950 MFMA).

Mirrors the aiter a8w8-bpreshuffle tune catalog style (kernelInstance + name +
build_kernels_list), but the mxscale_preshuffle kernel exposes only tile_m/n/k +
waves_per_eu as perf knobs (no async/lds/cshuffle/xcd/scheduler/split-K), so the
candidate schema and kernelName grammar are correspondingly small.

kernelName grammar (distinct `mxpsh` prefix, never collides with flydsl_bpreshuffle_*):
    flydsl_mxpsh_{tm}x{tn}x{tk}_{A}_{B}_{OUT}_w{wpe}_x{xcd}
e.g. flydsl_mxpsh_64x128x128_F8_F8_B16_w0_x0   (a8w8)
     flydsl_mxpsh_64x128x256_F4_F4_B16_w2_x4   (a4w4)
     flydsl_mxpsh_32x128x256_F8_F4_B16_w0_x0   (a8w4)
     flydsl_mxpsh_32x128x256_F4_F8_B16_w0_x0   (a4w8)
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

_DTYPE_SHORT = {"fp8": "F8", "fp6": "F6", "fp4": "F4", "bf16": "B16", "fp16": "F16"}
_SHORT_DTYPE = {v: k for k, v in _DTYPE_SHORT.items()}

# a/b operand combos the kernel supports (a4w4 / a6w4 / a8w8).
_COMBOS = [("fp4", "fp4"), ("fp6", "fp4"), ("fp8", "fp8")]
# Combos added later (a8w4, then a4w8), enumerated after the whole base catalog
# so the existing kernel ids keep their numbers; a new combo goes at the end.
_APPENDED_COMBOS = [("fp8", "fp4"), ("fp4", "fp8")]
# Keep 16 last so adding the M=1-specialized blockscale tile does not renumber
# existing kernel IDs recorded in tuned CSVs.
_TILE_M = (32, 64, 96, 128, 256, 16)
# tile_n=16/32 use fewer N-waves (block 64/128) so wide-N small-M shapes launch more
# workgroups (WG=N/tile_n) and fill the CUs; tile_n>=64 keeps 4 waves / block 256.
_TILE_N = (16, 32, 64, 128, 256, 512)
_TILE_K = (128, 256)
# tile_k=512 (fp8/fp8, row-layout scales only): half the K-loop trips and twice
# the bytes in flight per trip, for the latency-bound small-M tiles. Appended
# after the rest of the catalog so the existing kernel ids keep their numbers.
_TILE_K_512_TILE_M = (16, 32, 64)
_ODD_TILE_M = (48,)
_ODD_TILE_N = (192,)
_EXTRA_TILE_M = (192,)
# The fp8/fp8/bf16 split-K tiles again with fused_split_k (_fsk), appended last
# with their ids offset past the 8-wave range (dispatch is by kernelName).
KERNEL_ID_BASE_FSK = 2_000_000
KERNEL_ID_BASE_PF = 4_000_000
KERNEL_ID_BASE_PF_NT = 5_000_000
_PF_TILE_M_MAX = 192
_PF_MAX_DEPTH = 8
_PF_MID_TILE_M = 96
_PF_MULTI_M_TILE_M = 48
_PF_MID_MAX_DEPTH = 3
# A 192-row tile's ring is twice a 96-row one's: P = 2 beat 3 by 4-6% on
# 160-192 x 25600 x 6144 (192x128x128).
_PF_BIG_TILE_M = 192
_PF_BIG_MAX_DEPTH = 2
# Occupancy hints, following the (0, 2, 4) selection
# flydsl/kernels/small_m_hgemm.py already uses: 0 (no hint) is a distinct mode,
# and the odd values in between duplicate their neighbours rather than adding
# reach. Measured over 197500 tuned candidates / 80 shapes, all five values won
# about equally often (18/13/15/16/18) -- they supply extra draws, not extra
# coverage -- and dropping 1 and 3 costs a median 0.01% / worst 1.55%, well
# inside the +-7-10% run-to-run spread a re-tune of the same space shows.
_WAVES_PER_EU = (0, 2, 4)
_XCD_SWIZZLE = (0, 4)  # L2-rasterization XCD swizzle group size (0=off)
MAX_SPLIT_K = 32
_SPLIT_K = tuple(range(1, MAX_SPLIT_K + 1))
_SPLITK_MAX_TMP_BYTES = 1 << 32
_GFX950_CU_NUM = 256
_WAVES_PER_WG = 4  # max N-waves the kernel splits a tile into
_MFMA_N = 16  # the scaled-MFMA emits 16 N-cols
_MFMA_M = 16
_VGPR_PER_SIMD = 512  # gfx950 architected VGPRs per SIMD


def _estimate_max_wpe(
    tile_m: int, tile_n: int, total_vgpr: int = _VGPR_PER_SIMD
) -> int:
    """Max waves_per_eu the register file can sustain for this tile.

    Mirrors ``_estimate_max_wpe`` in flydsl_gemm_a8w8_bpreshuffle_common, except
    the thread count follows THIS kernel's N-wave split (``min(4, tile_n//16)``)
    rather than a fixed 4 waves/WG. Each thread holds
    ``padded_m*padded_n/threads`` accumulator VGPRs; the x1.5 covers the A/B
    pipeline. A wpe hint above this asks for an occupancy the register file
    cannot reach, so the instance is dropped instead of tuned -- ~20% of the
    catalog, with no measured loss (see instance_valid).
    """
    n_waves = min(_WAVES_PER_WG, tile_n // _MFMA_N)
    padded_m = math.ceil(tile_m / _MFMA_M) * _MFMA_M
    padded_n = math.ceil(tile_n / _MFMA_N) * _MFMA_N
    c_per_thread = padded_m * padded_n // max(n_waves * 64, 1)
    return int(total_vgpr / max(c_per_thread * 1.5, 1))


def _a_row_bytes(a_dtype: str, tile_k: int) -> int:
    """A bytes per row in a K-tile: fp4 packs 2 codes/byte, fp6/fp8 = 1 byte/code."""
    return tile_k // 2 if a_dtype == "fp4" else tile_k


def make_kernel_name(
    tile_m: int,
    tile_n: int,
    tile_k: int,
    a_dtype: str,
    b_dtype: str,
    out_dtype: str,
    waves_per_eu: int,
    xcd_swizzle: int = 0,
    split_k: int = 1,
    blockscale: str = "none",
    fused_split_k: bool = False,
    prefetch: bool = False,
    b_nt: bool = False,
    scale_prefetch: bool = False,
    kernarg_preload: bool = True,
) -> str:
    """The one place the mxpsh kernelName is spelled.

    Shared by the tune catalog (`kernelInstance.name` -> the tuned CSV) and by the
    kernel itself (`@flyc.kernel(name=...)` -> the GPU symbol), so a profile line
    can be matched back to its CSV row. `blockscale != "none"` is a distinct
    Constexpr -> distinct binary, so the GPU symbol gets a suffix to keep profiles
    apart. The suffix is deliberately NOT part of the CSV grammar
    (`parse_kernel_name` returns None for it) and never reaches `kernelInstance.name`:
    the CSV keeps one spelling per launch config, so CSVs tuned before the suffix
    existed keep working unchanged. `_fsk` marks a split-K reduced in-kernel by
    each tile's last-arriving block (fused_split_k, 1x32 row scales) instead of
    by a separate reduce launch; it is part of the CSV grammar. So are `_pf`, the
    prefetch pipeline (its depth derived by `prefetch_depth`, not named),
    `_nt` after it, B streamed non-temporal, and `_sp` after that, the prefetch
    pipeline reading each K-tile's row scales one step early (kept out of the
    tune catalog: set per row where A/B shows it faster, since it can raise
    VGPR use; configs whose scale ring is too shallow run without it). A
    trailing `_npl` compiles the GEMM without kernarg preload (per row, where
    a same-process A/B measured preload slower; also kept out of the catalog).
    """
    a, b, o = _DTYPE_SHORT[a_dtype], _DTYPE_SHORT[b_dtype], _DTYPE_SHORT[out_dtype]
    name = (
        f"flydsl_mxpsh_{tile_m}x{tile_n}x{tile_k}"
        f"_{a}_{b}_{o}_w{waves_per_eu}_x{xcd_swizzle}_sk{split_k}"
        f"{'_fsk' if fused_split_k else ''}"
        f"{'_pf' if prefetch else ''}{'_nt' if b_nt else ''}"
        f"{'_sp' if scale_prefetch else ''}"
        f"{'' if kernarg_preload else '_npl'}"
    )
    return name if blockscale == "none" else f"{name}_bs{blockscale}"


@dataclass
class kernelInstance:
    tile_m: int
    tile_n: int
    tile_k: int
    a_dtype: str  # "fp4" | "fp6" | "fp8"
    b_dtype: str  # "fp4" | "fp8"
    out_dtype: str  # "bf16" | "fp16"
    waves_per_eu: int  # 0=no hint, 1-4=occupancy limit
    # 0=off, 1=an (N tile, split)'s M tiles on one XCD, >1=XCD L2-rasterization group
    # size; the catalog holds 0 / 4, the tuner times 1 / 2 / 8 off the table's rows
    xcd_swizzle: int = 0
    split_k: int = 1  # 1=no split-K, >1=K-batch (partials reduced in fp32)
    fused_split_k: bool = False  # split-K reduced in-kernel (1x32 row scales)
    prefetch: bool = False  # prefetch pipeline (a8w8 row scales), _pf
    b_nt: bool = False  # B streamed non-temporal (prefetch only), _nt
    scale_prefetch: bool = False  # row scales read a step early (prefetch only), _sp
    kernarg_preload: bool = True  # False: compiled without kernarg preload, _npl

    @property
    def name(self) -> str:
        return make_kernel_name(
            self.tile_m,
            self.tile_n,
            self.tile_k,
            self.a_dtype,
            self.b_dtype,
            self.out_dtype,
            self.waves_per_eu,
            self.xcd_swizzle,
            self.split_k,
            fused_split_k=self.fused_split_k,
            prefetch=self.prefetch,
            b_nt=self.b_nt,
            scale_prefetch=self.scale_prefetch,
            kernarg_preload=self.kernarg_preload,
        )


_NAME_RE = re.compile(
    r"^flydsl_mxpsh_(\d+)x(\d+)x(\d+)_([A-Z0-9]+)_([A-Z0-9]+)_([A-Z0-9]+)_w(\d+)"
    r"(?:_x(\d+))?(?:_sk(\d+))?(_fsk)?(_pf)?(_nt)?(_sp)?(_npl)?$"
)


def parse_kernel_name(name: str):
    """kernelName string -> dict of launch params (None if it isn't an mxpsh name).

    The _x{xcd} and _sk{split_k} suffixes are optional (older names without them
    default to xcd_swizzle=0 / split_k=1); a trailing _fsk sets fused_split_k,
    then _pf prefetch, _nt b_nt, _sp scale_prefetch and _npl (kernarg_preload
    off).
    """
    m = _NAME_RE.match(name.strip())
    if not m:
        return None
    tm, tn, tk, a, b, o, wpe, xcd, sk, fsk, pf, nt, sp, npl = m.groups()
    return {
        "tile_m": int(tm),
        "tile_n": int(tn),
        "tile_k": int(tk),
        "a_dtype": _SHORT_DTYPE[a],
        "b_dtype": _SHORT_DTYPE[b],
        "out_dtype": _SHORT_DTYPE[o],
        "waves_per_eu": int(wpe),
        "xcd_swizzle": int(xcd) if xcd is not None else 0,
        "split_k": int(sk) if sk is not None else 1,
        "fused_split_k": fsk is not None,
        "prefetch": pf is not None,
        "b_nt": nt is not None,
        "scale_prefetch": sp is not None,
        "kernarg_preload": npl is None,
    }


SCALE_BLOCKS_A = ("1x32", "1x128")
SCALE_BLOCKS_B = ("1x32", "128x128", "32x32")
SCALE_LAYOUTS = ("mfma_tile", "row")

# "row" layout: K-tiles per LDS scale-panel row.
ROW_SCALE_CHUNK = 4


def row_scale_panel(rows: int, tile_k: int, num_threads: int) -> tuple[int, int, int]:
    """(rows per slice, DMA passes per slice, bytes) of one row-layout LDS panel.

    A panel row holds ROW_SCALE_CHUNK K-tiles of one scale row; slice j of the
    next chunk is DMA'd a dword per lane in iteration j, and a slice's spare
    lanes run on past it, so the panel is padded to cover the last slice's tail.
    """
    crow = ROW_SCALE_CHUNK * tile_k // 32
    rs = -(-rows // ROW_SCALE_CHUNK)
    passes = -(-(rs * crow // 4) // num_threads)
    size = max(
        rows * crow, (ROW_SCALE_CHUNK - 1) * rs * crow + passes * num_threads * 4
    )
    return rs, passes, (size + 15) // 16 * 16


def col_scale_panel(tile_m: int, tile_k: int, num_threads: int) -> int:
    """Bytes of one 1x128 column-major A-scale LDS panel: a K-tile's scales a
    byte per lane in dword slots of their own, word-major (E slots per pair word
    and 16-row lane), padded to whole passes."""
    k_halves = tile_k // 128
    slots = max(1, tile_m // 32) * max(1, k_halves // 2) * 16 * 2 * min(2, k_halves)
    return -(-slots // num_threads) * num_threads * 4


def _prefetch_loads(tile_m: int, tile_n: int, tile_k: int) -> tuple[int, int]:
    """(VMEM loads one steady iteration of the prefetch pipeline issues per
    thread, bytes of one buffer of the two row scale panels) of an a8w8 tile --
    the kernel's PF_LOADS and SC_LDS_B."""
    n_waves = min(_WAVES_PER_WG, tile_n // _MFMA_N)
    threads = n_waves * 64
    _, pass_a, panel_a = row_scale_panel(tile_m, tile_k, threads)
    _, pass_b, panel_b = row_scale_panel(tile_n, tile_k, threads)
    b_loads = (tile_n // n_waves // _MFMA_N) * (tile_k // 128) * 2  # lo, hi
    a_loads = tile_m * tile_k // (threads * 16)
    return pass_a + pass_b + b_loads + a_loads, panel_a + panel_b


def prefetch_depth(
    tile_m: int,
    tile_n: int,
    tile_k: int,
    N: int,
    K: int,
    split_k: int = 1,
    b_nt: bool = False,
) -> int:
    k_tiles = K // tile_k // max(split_k, 1)
    loads, panels = _prefetch_loads(tile_m, tile_n, tile_k)
    lds_cap = _max_lds_bytes()
    want = min(_PF_MAX_DEPTH, -(-(N // tile_n * max(split_k, 1)) // _GFX950_CU_NUM))
    mid = tile_m >= _PF_MID_TILE_M or (tile_m >= _PF_MULTI_M_TILE_M and not b_nt)
    max_depth = _PF_MID_MAX_DEPTH if mid else _PF_MAX_DEPTH
    if tile_m >= _PF_BIG_TILE_M:
        max_depth = _PF_BIG_MAX_DEPTH
    best = 0
    for p in range(2, min(max_depth, k_tiles) + 1):
        lds = tile_m * tile_k * (p + 1) + (2 + -(-(p - 1) // ROW_SCALE_CHUNK)) * panels
        if (p - 1) * loads <= 63 and lds <= lds_cap and lds_cap // lds >= want:
            best = p
    return best


def estimated_lds_bytes(
    ki: kernelInstance,
    a_scale_layout: str = "mfma_tile",
    b_scale_layout: str = "mfma_tile",
    a_scale_block: str = "1x32",
    b_scale_block: str = "1x32",
) -> int:
    """Double-buffered A tile in LDS (SharedA.a0/a1), row-major [tile_m][a_row_bytes],
    plus the double-buffered scale panel of each row-layout operand: a 1x32-row
    panel, a 1x128 A's column panel, none for a 128x128 B (read from global)."""
    lds = 2 * ki.tile_m * _a_row_bytes(ki.a_dtype, ki.tile_k)
    threads = min(_WAVES_PER_WG, ki.tile_n // _MFMA_N) * 64
    if a_scale_layout == "row":
        if a_scale_block == "1x128":
            lds += 2 * col_scale_panel(ki.tile_m, ki.tile_k, threads)
        else:
            lds += 2 * row_scale_panel(ki.tile_m, ki.tile_k, threads)[2]
    if b_scale_layout == "row" and b_scale_block != "128x128":
        lds += 2 * row_scale_panel(ki.tile_n, ki.tile_k, threads)[2]
    return lds


def _max_lds_bytes() -> int:
    try:
        from aiter.jit.utils.chip_info import get_lds_capacity_bytes

        return int(get_lds_capacity_bytes("gfx950"))
    except Exception:  # noqa: BLE001
        return 160 * 1024  # gfx950 LDS


def instance_valid(ki: kernelInstance) -> bool:
    """Shape-independent legality against the mxscale_preshuffle kernel constraints."""
    if ki.tile_k not in (128, 256) and not (
        ki.tile_k == 512 and (ki.a_dtype, ki.b_dtype) == ("fp8", "fp8")
    ):
        return False
    if ki.tile_m % 32 != 0 and not (
        ki.tile_m in (16, 48) and (ki.a_dtype, ki.b_dtype) == ("fp8", "fp8")
    ):
        # A pre-shuffled per-1x32 A scale packs M chunks in pairs. a8w8 may run
        # one 16-row chunk: its raw (row) scales pack a lone chunk's word with
        # itself, and a mfma_tile 1x128 scale broadcasts. Three (tile_m 48)
        # need the row-layout scales, which fits_shape checks.
        return False
    if ki.tile_n % 16 != 0:  # MFMA emits 16 N-cols; tile_n must be a multiple of 16
        return False
    _nw = min(4, ki.tile_n // 16)  # N-waves; each handles tile_n//_nw cols
    if (ki.tile_n // _nw) % 16 != 0:  # per-wave N span must be a whole 16-col count
        return False
    if ki.waves_per_eu > 0 and ki.waves_per_eu > _estimate_max_wpe(
        ki.tile_m, ki.tile_n
    ):
        return False  # unschedulable occupancy hint -- see _estimate_max_wpe
    if ki.b_nt and not ki.prefetch:
        return False  # B is streamed non-temporal by the prefetch pipeline only
    if ki.prefetch and (
        (ki.a_dtype, ki.b_dtype) != ("fp8", "fp8") or ki.tile_m > _PF_TILE_M_MAX
    ):
        return False
    arb = _a_row_bytes(ki.a_dtype, ki.tile_k)
    if (
        ki.tile_m * arb
    ) % 4096 != 0:  # A coop load: n_coop = tile_m*arb//4096 must be integral
        return False
    # The kernel splits the A tile over its threads, min(4, tile_n // 16) waves of
    # 64, 16 bytes each: three waves (tile_n 48) need a multiple of 3072 bytes.
    if (ki.tile_m * arb) % (_nw * 64 * 16) != 0:
        return False
    return not estimated_lds_bytes(ki) > _max_lds_bytes()


# gfx9's hipDeviceProp_t::maxGridSize: workgroups along x, and along y and z.
_GRID_X_LIMIT = (1 << 31) - 1
_GRID_YZ_LIMIT = 1 << 16
_C_TILE_BYTES_LIMIT = 1 << 31


def fits_shape(
    ki: kernelInstance,
    M: int,
    N: int,
    K: int,
    *,
    a_scale_block: str,
    b_scale_block: str,
    a_scale_layout: str,
    b_scale_layout: str,
) -> bool:
    """M is ragged (grid ceil + OOB clip). K must be a multiple of 128: each e8m0
    microscale half is 128-K, and tile_k=128 pairs two halves into one 256-K scale
    word (shuffle_scale rounds K up to a whole 256-K chunk). K%tile_k excludes
    tile_k=256 when K%256!=0, so a K=384 shape only matches tile_k=128 kernels.

    split-K legality (split_k>1): the per-split K length (K/split_k) must stay a
    whole number of tile_k K-tiles AND a whole number of 256-K e8m0 scale chunks,
    so the split boundary never straddles a tile or a microscale word.

    The scale blocks / layouts are the kernel's (see SCALE_LAYOUTS), always named
    by the caller. A row-layout operand's scale panel must fit LDS next to A."""
    if K % 128 != 0 or K <= 0 or N <= 0:
        return False
    # The launch grid (ceil(M / tile_m), N / tile_n, split_k) must fit the device's
    # workgroup counts, past which the launch fails with hipErrorInvalidValue.
    if (
        -(-M // ki.tile_m) > _GRID_X_LIMIT
        or N // ki.tile_n > _GRID_YZ_LIMIT
        or ki.split_k > _GRID_YZ_LIMIT
    ):
        return False
    # A workgroup's C rows (tile_m x N; fp32 split-K partials, else 2-byte) sit
    # behind one buffer descriptor whose store offsets are 32-bit and relative to
    # the row tile: keep a full row tile below 2 GiB (a ragged last one is smaller).
    if ki.tile_m * N * (4 if ki.split_k > 1 else 2) >= _C_TILE_BYTES_LIMIT:
        return False
    # Row-layout and coarse scales are a8w8-only (the kernel's row panels and
    # the wrapper's coarse check): every other combo reads mfma_tile 1x32.
    if (ki.a_dtype, ki.b_dtype) != ("fp8", "fp8") and (
        a_scale_layout,
        b_scale_layout,
        a_scale_block,
        b_scale_block,
    ) != ("mfma_tile", "mfma_tile", "1x32", "1x32"):
        return False
    row_row = (a_scale_layout, b_scale_layout) == ("row", "row")
    # An odd chunk count over one (tile_m 48: three 16-row chunks; tile_n 192:
    # three 16-col chunks a wave) half-fills its last scale word, which only
    # the row-layout 1x32 / 32x32 scale panels read.
    m_chunks = ki.tile_m // 16
    n_chunks = ki.tile_n // min(4, ki.tile_n // 16) // 16
    row_a = (a_scale_layout, a_scale_block) == ("row", "1x32")
    row_b = b_scale_layout == "row" and b_scale_block in ("1x32", "32x32")
    if m_chunks > 1 and m_chunks % 2 and not row_a:
        return False
    if n_chunks > 1 and n_chunks % 2 and not row_b:
        return False
    if ki.tile_k == 512 and not row_row:
        return False  # a mfma_tile scale word spans 256 K: tile_k <= 256
    if ki.fused_split_k and not row_row:
        return False  # the in-kernel reduce reads row-layout scales' fp32 partials
    if ki.prefetch:
        if not (
            row_row
            and a_scale_block == "1x32"
            and b_scale_block in ("1x32", "32x32")
            and prefetch_depth(
                ki.tile_m, ki.tile_n, ki.tile_k, N, K, ki.split_k, ki.b_nt
            )
            >= 2
        ):
            return False
        # B is read once when the shape is a single M tile: stream it (_nt)
        # then, and only then -- several M tiles reuse it through L2.
        if ki.b_nt != (M <= ki.tile_m):
            return False
    if (
        "row" in (a_scale_layout, b_scale_layout)
        and estimated_lds_bytes(
            ki, a_scale_layout, b_scale_layout, a_scale_block, b_scale_block
        )
        > _max_lds_bytes()
    ):
        return False
    if ki.tile_m == 16 and M > 16:
        return False
    if b_scale_block == "32x32" and (b_scale_layout != "row" or N % 32 != 0):
        return False  # read row-major, one scale row per whole 32-N block
    # A 128x128 b_scale is a8w8-only and needs whole 128-N blocks: (N//128, K//128)
    # scales, one per 128-N block. fp4/fp6 combos run the per-1x32 MX path and
    # are exempt.
    if (
        (ki.a_dtype, ki.b_dtype) == ("fp8", "fp8")
        and b_scale_block == "128x128"
        and N % 128 != 0
    ):
        return False
    if (N % ki.tile_n != 0) or (K % ki.tile_k != 0):
        return False
    if ki.split_k > 1:
        k_per_split = K // ki.split_k
        if (
            K % ki.split_k != 0
            or k_per_split % ki.tile_k != 0
            or k_per_split % 256 != 0
        ):
            return False
        # fp32 scratch tmp[split_k, M, N] must fit the 32-bit num_records field.
        if M * N * ki.split_k * 4 >= _SPLITK_MAX_TMP_BYTES:
            return False
        # occupancy guard: skip split_k>1 when the base grid already fills the CUs.
        base_wg = ((M + ki.tile_m - 1) // ki.tile_m) * (N // ki.tile_n)
        if base_wg >= _GFX950_CU_NUM:
            return False
    return True


def _combo_instances(combos):
    """The valid base-grid instances of each (a_dtype, b_dtype), in id order."""
    for a_dtype, b_dtype in combos:
        for tm in _TILE_M:
            for tn in _TILE_N:
                for tk in _TILE_K:
                    for wpe in _WAVES_PER_EU:
                        for xcd in _XCD_SWIZZLE:
                            for sk in _SPLIT_K:
                                ki = kernelInstance(
                                    tm, tn, tk, a_dtype, b_dtype, "bf16", wpe, xcd, sk
                                )
                                if instance_valid(ki):
                                    yield ki


def _build_kernels_list():
    out = {}
    idx = 0
    for ki in _combo_instances(_COMBOS):
        out[idx] = ki
        idx += 1
    for tm in _TILE_K_512_TILE_M:
        for tn in _TILE_N:
            for wpe in _WAVES_PER_EU:
                for xcd in _XCD_SWIZZLE:
                    for sk in _SPLIT_K:
                        ki = kernelInstance(
                            tm, tn, 512, "fp8", "fp8", "bf16", wpe, xcd, sk
                        )
                        if instance_valid(ki):
                            out[idx] = ki
                            idx += 1
    odd = [(tm, tn) for tm in _ODD_TILE_M for tn in _TILE_N + _ODD_TILE_N]
    odd += [(tm, tn) for tm in _TILE_M for tn in _ODD_TILE_N]
    odd += [(tm, tn) for tm in _EXTRA_TILE_M for tn in _TILE_N + _ODD_TILE_N]
    for tm, tn in odd:
        for tk in _TILE_K + ((512,) if tm <= 64 else ()):
            for wpe in _WAVES_PER_EU:
                for xcd in _XCD_SWIZZLE:
                    for sk in _SPLIT_K:
                        ki = kernelInstance(
                            tm, tn, tk, "fp8", "fp8", "bf16", wpe, xcd, sk
                        )
                        if instance_valid(ki):
                            out[idx] = ki
                            idx += 1
    for ki in _combo_instances(_APPENDED_COMBOS):
        out[idx] = ki
        idx += 1
    for i, ki in list(out.items()):
        if ki.split_k > 1 and (ki.a_dtype, ki.b_dtype) == ("fp8", "fp8"):
            out[KERNEL_ID_BASE_FSK + i] = replace(ki, fused_split_k=True)
    for i, ki in list(out.items()):
        pf = replace(ki, prefetch=True)
        if instance_valid(pf):
            j = i - KERNEL_ID_BASE_FSK if i >= KERNEL_ID_BASE_FSK else i
            fsk_off = 500_000 if ki.fused_split_k else 0  # below each base + 500k
            out[KERNEL_ID_BASE_PF + fsk_off + j] = pf
            out[KERNEL_ID_BASE_PF_NT + fsk_off + j] = replace(pf, b_nt=True)
    return out


kernels_list = _build_kernels_list()


def candidates_for(a_dtype: str, b_dtype: str, M: int, N: int, K: int, **scales):
    """(kernel_id, kernelInstance) that match the dtypes and fit the shape.
    ``scales`` are fits_shape's a_/b_scale_block and a_/b_scale_layout."""
    return [
        (i, ki)
        for i, ki in kernels_list.items()
        if ki.a_dtype == a_dtype
        and ki.b_dtype == b_dtype
        and fits_shape(ki, M, N, K, **scales)
    ]


# ===========================================================================
# 8-wave mxfp8 (gemm_a8w8_mxfp8_8wave): a second a8w8 1x32 pipeline, row scales
# ===========================================================================

from aiter.ops.flydsl.gemm_a8w8_mxfp8_8wave import (
    K_ALIGN as K_ALIGN_8WAVE,
)
from aiter.ops.flydsl.gemm_a8w8_mxfp8_8wave import (
    make_mxfp8_8wave_kernel_name,
    tail_split_n1,
)

# 8-wave ids share the ``flydsl`` libtype with mxpsh in the same table, so they
# are offset out of mxpsh's dense 0-based range. Dispatch is by kernelName
# prefix, not by id range -- the offset only keeps CSV rows unambiguous.
KERNEL_ID_BASE_8WAVE = 1_000_000
# The kernel always emits rocdl.waves_per_eu, so 0 ("no hint") is not
# expressible; its only tile is 256x256.
_WAVES_PER_EU_8WAVE = (1, 2, 3, 4)
_XCD_SWIZZLE_8WAVE = (0, 4, 8)
# K-splits of the last wave's tiles (_ns): timed only for shapes whose 256x256
# tiles overrun the CUs by a partial wave that the split still fits in.
_N_SPLIT_8WAVE = (2, 3, 4)


@dataclass
class EightWaveKernelInstance:
    waves_per_eu: int
    xcd_swizzle: int
    split_k: int = 1
    n_split: int = (
        1  # K-split of the last wave's tiles (_ns), see gemm_a8w8_mxfp8_8wave
    )

    @property
    def name(self) -> str:
        return make_mxfp8_8wave_kernel_name(
            self.waves_per_eu, self.xcd_swizzle, self.n_split
        )


def _fits_tail_split(
    ki: EightWaveKernelInstance, M: int, N: int, K: int, w_scale_block: str
) -> bool:
    """An _ns candidate fits a shape whose last wave it splits, with the split
    tail still one wave of workgroups."""
    if ki.n_split == 1:
        return True
    from aiter.jit.utils.chip_info import get_cu_num

    n1 = tail_split_n1(M, N, K, ki.n_split, False, w_scale_block)
    if n1 is None:
        return False
    tail_tiles = -(-M // 256) * ((N - n1) // 256)
    return tail_tiles * ki.n_split <= get_cu_num()


def fits_shape_8wave(
    ki: EightWaveKernelInstance, M: int, N: int, K: int, w_scale_block: str = "1x32"
) -> bool:
    """M and N may be ragged; every descriptor is rebased to one 256x256 tile."""
    if M <= 0 or N % 16 != 0 or K <= 0 or K % K_ALIGN_8WAVE != 0:
        return False
    return _fits_tail_split(ki, M, N, K, w_scale_block)


# The unsplit ids first (stable kernelIds), then the _ns variants.
kernels_list_8wave = {
    KERNEL_ID_BASE_8WAVE + i: EightWaveKernelInstance(wpe, xcd, n_split=ns)
    for i, (ns, wpe, xcd) in enumerate(
        (ns, w, x)
        for ns in (1, *_N_SPLIT_8WAVE)
        for w in _WAVES_PER_EU_8WAVE
        for x in _XCD_SWIZZLE_8WAVE
    )
}


# ===========================================================================
# 4-wave mxfp8 (gemm_a8w8_mxfp8_4wave): persistent 256x256 tile, 1x32 / 32x32 w scales
# ===========================================================================

from aiter.ops.flydsl.gemm_a8w8_mxfp8_4wave import (
    fits_shape as fits_shape_4wave_raw,
)
from aiter.ops.flydsl.gemm_a8w8_mxfp8_4wave import (
    make_mxfp8_4wave_kernel_name,
)

# Ids past the 8-wave ones; dispatch is by kernelName prefix, the base only keeps the
# CSV rows unambiguous. Disjoint from the other pipelines' ranges (1M 8-wave, 2M
# ``_fsk``, 3M bmm, 4M / 5M ``_pf`` / ``_pf_nt``): the tuner names a result by the first
# pipeline that holds its id.
KERNEL_ID_BASE_4WAVE = 6_000_000


@dataclass
class FourWaveKernelInstance:
    xcd_remap: bool
    store_nt: bool
    split_k: int = 1

    @property
    def name(self) -> str:
        return make_mxfp8_4wave_kernel_name(self.xcd_remap, self.store_nt)


def fits_shape_4wave(
    ki: FourWaveKernelInstance, M: int, N: int, K: int, w_scale_block: str = "1x32"
) -> bool:
    return w_scale_block in ("1x32", "32x32") and fits_shape_4wave_raw(M, N, K)


def _fits_4wave_w32x32(ki: FourWaveKernelInstance, M: int, N: int, K: int) -> bool:
    # The kernel reads a 32x32 w_scale as is.
    return fits_shape_4wave(ki, M, N, K, "32x32")


kernels_list_4wave = {
    KERNEL_ID_BASE_4WAVE + i: FourWaveKernelInstance(xcd, nt)
    for i, (xcd, nt) in enumerate((x, n) for x in (True, False) for n in (False, True))
}


# ===========================================================================
# decode mxfp8 (gemm_a8w8_mxfp8_decode), one tuning backend of two kernels: K-wave (K split
# over a workgroup's waves) and decsk (K split over workgroups, MFMA + loader waves)
# ===========================================================================

from aiter.ops.flydsl.gemm_a8w8_mxfp8_decode import (
    fits_shape as fits_shape_kwave_raw,
)
from aiter.ops.flydsl.gemm_a8w8_mxfp8_decode import (
    fits_shape_decsk as fits_shape_decsk_raw,
)
from aiter.ops.flydsl.gemm_a8w8_mxfp8_decode import (
    make_mxfp8_decsk_kernel_name,
    make_mxfp8_kwave_kernel_name,
)

# Past the 4-wave ids and past 7M, which the mxfp8 tuner's --mxscale_table mode gives
# its xcd-reordered mxpsh candidates (KERNEL_ID_BASE_MXPSH_XCD): the ranges stay disjoint.
KERNEL_ID_BASE_KWAVE = 8_000_000


@dataclass
class KWaveKernelInstance:
    block_m: int
    block_n: int
    k_waves: int
    depth: int
    split_k: int = 1

    @property
    def name(self) -> str:
        return make_mxfp8_kwave_kernel_name(
            self.block_m, self.block_n, self.k_waves, self.depth
        )

    @property
    def cfg(self) -> dict:
        return {
            "block_m": self.block_m,
            "block_n": self.block_n,
            "k_waves": self.k_waves,
            "depth": self.depth,
        }


def fits_shape_kwave(
    ki: KWaveKernelInstance, M: int, N: int, K: int, w_scale_block: str = "1x32"
) -> bool:
    """A candidate for this shape: it runs (``fits_shape``), at the deepest A ring the LDS
    takes, and it can pay off -- one round of 96 to cu_num workgroups (more do not fit a CU
    next to each other's LDS), no tile taller than M needs, 4 to 40 128-K steps a K-wave
    (the K loop is unrolled)."""
    from aiter.jit.utils.chip_info import get_cu_num
    from aiter.ops.flydsl.kernels.mxfp8_gemm_decode import config_ok

    if w_scale_block not in ("1x32", "32x32"):
        return False
    if not fits_shape_kwave_raw(M, N, K, ki.cfg):
        return False
    rt, ni = ki.block_m // 16, ki.block_n // 16
    if ki.depth != next(
        (d for d in (3, 2, 1) if config_ok(K, rt, ni, ki.k_waves, d)), None
    ):
        return False
    if ki.block_m > -(-M // 16) * 16 or not 4 <= K // 128 // ki.k_waves <= 40:
        return False
    grid = -(-M // ki.block_m) * (N // ki.block_n)
    return 96 <= grid <= get_cu_num()


kernels_list_kwave = {
    KERNEL_ID_BASE_KWAVE + i: KWaveKernelInstance(bm, bn, kw, d)
    for i, (bm, bn, kw, d) in enumerate(
        (16 * rt, bn, kw, d)
        for rt in range(1, 9)
        for bn in (16, 32, 48, 64, 80, 96, 112, 128)
        for kw in (1, 2, 3, 4)
        for d in (1, 2, 3)
    )
}

# decsk ids: past the K-wave ones (8M + 768), disjoint from every other range.
KERNEL_ID_BASE_DECSK = 9_000_000
# MFMA waves of a decsk workgroup (the rest of its 8 load A): every tuned dsv41 row is w1x4.
DECSK_TUNE_MFMA_WAVES = 4
# Below this K decsk never won a measured shape (5120x2304, K=1280, 5120x1024 / 2048):
# too few 128-K steps per split to hide the A staging and the cross-workgroup sum.
DECSK_TUNE_K_MIN = 2560


@dataclass
class DecskKernelInstance:
    block_m: int
    block_n: int
    split_k_wg: int  # K splits over workgroups, summed inside the one launch
    lookahead: int
    mfma_waves: int = DECSK_TUNE_MFMA_WAVES
    # the table's splitK column: no separate reduce launch
    split_k: int = 1

    @property
    def name(self) -> str:
        return make_mxfp8_decsk_kernel_name(
            self.block_m, self.block_n, self.split_k_wg, self.mfma_waves, self.lookahead
        )

    @property
    def cfg(self) -> dict:
        return {
            "block_m": self.block_m,
            "block_n": self.block_n,
            "split_k": self.split_k_wg,
            "mfma_waves": self.mfma_waves,
            "lookahead": self.lookahead,
        }


def fits_shape_decsk(
    ki: DecskKernelInstance, M: int, N: int, K: int, w_scale_block: str = "1x32"
) -> bool:
    """A decsk candidate for this shape: it runs (``fits_shape_decsk``: static constraints,
    a grid within the CU count, for speed), K >= ``DECSK_TUNE_K_MIN`` and no tile taller
    than M needs.
    """
    if w_scale_block not in ("1x32", "32x32") or K < DECSK_TUNE_K_MIN:
        return False
    if ki.block_m > -(-M // 16) * 16:
        return False
    return fits_shape_decsk_raw(M, N, K, ki.cfg)


kernels_list_decsk = {
    KERNEL_ID_BASE_DECSK + i: DecskKernelInstance(bm, bn, ks, lw)
    for i, (bm, bn, ks, lw) in enumerate(
        (16 * rt, 16 * DECSK_TUNE_MFMA_WAVES * niw, ks, lw)
        for rt in range(1, 18)
        for niw in (1, 2, 3)
        for ks in (2, 3, 4, 5, 6, 8)
        for lw in (1, 2)
    )
}


def fits_shape_decode(ki, M: int, N: int, K: int, w_scale_block: str = "1x32") -> bool:
    """The decode backend's candidates: a K-wave or a decsk instance."""
    if isinstance(ki, DecskKernelInstance):
        return fits_shape_decsk(ki, M, N, K, w_scale_block)
    return fits_shape_kwave(ki, M, N, K, w_scale_block)


def _fits_decode_w32x32(ki, M: int, N: int, K: int) -> bool:
    # Both kernels read a 32x32 w_scale as is.
    return fits_shape_decode(ki, M, N, K, "32x32")


kernels_list_decode = {**kernels_list_kwave, **kernels_list_decsk}


# ===========================================================================
# gemm_a8w8_mxfp8_bpreshuffle (gfx950): the pipelines its tuner iterates
# ===========================================================================

# Its scales: unshuffled row-major 1x32 on both operands, as sorted (name,
# value) pairs (hashable, see mxscale_preshuffle_kernels._heuristic_tile).
MXFP8_ROW_SCALES = (
    ("a_scale_block", "1x32"),
    ("a_scale_layout", "row"),
    ("b_scale_block", "1x32"),
    ("b_scale_layout", "row"),
)

MXFP8_ROW_SCALES_W32X32 = (
    ("a_scale_block", "1x32"),
    ("a_scale_layout", "row"),
    ("b_scale_block", "32x32"),
    ("b_scale_layout", "row"),
)

MXFP8_ROW_SCALES_W128X128 = (
    ("a_scale_block", "1x128"),
    ("a_scale_layout", "row"),
    ("b_scale_block", "128x128"),
    ("b_scale_layout", "row"),
)
# gemm_a8w4_mxfp8's / gemm_a4w8_mxfp8's gfx950 scales: shuffle_scale'd
# ("mfma_tile") 1x32 on both operands, the only scales a non-a8w8 combo reads.
A8W4_MFMA_TILE_SCALES = (
    ("a_scale_block", "1x32"),
    ("a_scale_layout", "mfma_tile"),
    ("b_scale_block", "1x32"),
    ("b_scale_layout", "mfma_tile"),
)
# gemm_a8w8_mxfp8_bpreshuffle's w_scale block -> its kernels' scales (the
# x_scale block goes with it: 1x128 for 128x128, else 1x32).
MXFP8_ROW_SCALES_BY_W_SCALE_BLOCK = {
    "1x32": MXFP8_ROW_SCALES,
    "32x32": MXFP8_ROW_SCALES_W32X32,
    "128x128": MXFP8_ROW_SCALES_W128X128,
}


@dataclass(frozen=True)
class Pipeline:
    """One tunable backend of gemm_a8w8_mxfp8_bpreshuffle on gfx950, as the
    a8w8 bpreshuffle tuner's ``Pipeline``: its candidates and whether one fits
    a shape. Dispatch is by kernelName prefix, so the tuner needs nothing else.
    """

    name: str
    kernels_list: dict[int, Any]
    fits: Callable[[Any, int, int, int], bool]


def _fits_mxpsh_row(ki: kernelInstance, M: int, N: int, K: int) -> bool:
    return (ki.a_dtype, ki.b_dtype) == ("fp8", "fp8") and fits_shape(
        ki, M, N, K, **dict(MXFP8_ROW_SCALES)
    )


def _fits_mxpsh_row_w32x32(ki: kernelInstance, M: int, N: int, K: int) -> bool:
    return (ki.a_dtype, ki.b_dtype) == ("fp8", "fp8") and fits_shape(
        ki, M, N, K, **dict(MXFP8_ROW_SCALES_W32X32)
    )


def _fits_8wave_w32x32(ki: EightWaveKernelInstance, M: int, N: int, K: int) -> bool:
    return N % 32 == 0 and fits_shape_8wave(ki, M, N, K, "32x32")


def _fits_mxpsh_row_w128x128(ki: kernelInstance, M: int, N: int, K: int) -> bool:
    return (ki.a_dtype, ki.b_dtype) == ("fp8", "fp8") and fits_shape(
        ki, M, N, K, **dict(MXFP8_ROW_SCALES_W128X128)
    )


def _fits_8wave_w128x128(ki: EightWaveKernelInstance, M: int, N: int, K: int) -> bool:
    # A chunk stages a dword of each 128x128 scale row: K // 128 >= 4.
    return (
        ki.n_split == 1
        and N % 128 == 0
        and K >= 512
        and fits_shape_8wave(ki, M, N, K, "128x128")
    )


# Order is the order candidates are emitted per shape. mxpsh's _fsk variants
# are kernels_list entries (fused_split_k), not a pipeline of their own.
MXFP8_ROW_PIPELINES: tuple[Pipeline, ...] = (
    Pipeline("mxpsh", kernels_list, _fits_mxpsh_row),
    Pipeline("8wave", kernels_list_8wave, fits_shape_8wave),
    Pipeline("4wave", kernels_list_4wave, fits_shape_4wave),
    Pipeline("decode", kernels_list_decode, fits_shape_decode),
)
# The same kernels (and kernelNames) on a 32x32 w_scale, and on the blockscale
# pair (1x128 column-major x_scale, 128x128 w_scale).
MXFP8_ROW_W32X32_PIPELINES: tuple[Pipeline, ...] = (
    Pipeline("mxpsh", kernels_list, _fits_mxpsh_row_w32x32),
    Pipeline("8wave", kernels_list_8wave, _fits_8wave_w32x32),
    Pipeline("4wave", kernels_list_4wave, _fits_4wave_w32x32),
    Pipeline("decode", kernels_list_decode, _fits_decode_w32x32),
)
MXFP8_ROW_W128X128_PIPELINES: tuple[Pipeline, ...] = (
    Pipeline("mxpsh", kernels_list, _fits_mxpsh_row_w128x128),
    Pipeline("8wave", kernels_list_8wave, _fits_8wave_w128x128),
)
