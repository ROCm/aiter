# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Occupancy-2 (2 CTAs x 4 waves/CU) BM64 MXFP GEMM1 + windowed GEMM2 compute engine
for MegaMoE TP big-M on gfx950.

Key design properties:
- Layout-general across any ``model_dim % 256 == 0`` (``>= 512``),
  ``inter_dim % 128 == 0`` (``>= 128``), and arbitrary 256-aligned ``D``-windows.
- Wide GEMM1 N-slices (``BN = 256`` main passes + ``128`` remainder pass) with
  double-buffered ``BK = 256`` swizzled activation LDS panels, reversed-order
  ``gate -> up`` register reuse of the second K-half, and coalesced resident LDS
  A-scales loaded once per tile.
- 3-slot K-half weight ring in GEMM1 and 2-slot K-sliced weight ring in GEMM2
  with explicit MFMA/VMEM group scheduling so the entire kernel fits
  ``<= 256`` combined VGPR+AGPR (``waves_per_eu=2``), ``<= 80 KiB`` LDS, and
  zero hot K-loop scratch spills.
- LDS-fused ``GEMM1 -> GEMM2(win 0)`` (resident LDS ``H`` for MXFP4 up to 80 KiB,
  per-slice MALL stream for MXFP8) plus MFMA-native global ``H`` staging,
  per-tile agent-scope release/acquire ``HRDY`` flags, and coalesced windowed
  MXFP8 (``P8 + S8``) route partial stores.
- Contiguous expert-major per-XCD work cursors keyed on hardware ``HW_REG_XCC_ID``
  with stateful ring-order cross-XCD stealing.
"""

from __future__ import annotations

import functools
import hashlib
import math
import os
import struct
from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import T

from ..kernels_common import LOG2E, ceildiv
from ..mxfp4_gemm_common import _e8m0_from_amax
from .common import (
    AUX_SC1,
    MONO,
    V2I,
    V4I,
    alive,
    amax,
    bld,
    bst,
    cat8,
    dma16,
    fp4_pack,
    fp8x4_pack,
    g_add_agent,
    g_or_agent,
    gptr,
    i32,
    lds_ld,
    lds_ld_i32,
    lds_st,
    mfma,
    now,
    pack_bf16x2,
    rsrc,
    swap16,
    swap32,
    uni,
    uni64,
    wait_lgkm0,
    wait_vm,
)

__all__ = [
    "DEFAULT_GRID_OCC2",
    "G2_TURN_N",
    "MAX_LDS_OCC2",
    "NUM_WAVES",
    "STEP_K",
    "THREADS_PER_CTA",
    "TILE_M",
    "XCD_COUNT",
    "BigMV2CtrlLayout",
    "BigMV2LdsLayout",
    "compile_bigm_v2_compute",
    "default_d_windows",
    "g1_col_slices",
    "hq_tile_bytes",
    "hss_tile_bytes",
    "s8_row_stride",
]

TILE_M = 64
N_M_GROUPS = TILE_M // 16  # 4 groups of 16 rows
NUM_WAVES = 4
WAVE_LANES = 64
THREADS_PER_CTA = NUM_WAVES * WAVE_LANES  # 256
STEP_K = 256
STEP_W1_BYTES = 16 * (STEP_K // 2)  # 2,048 B per 16-row MXFP4 tile per 256-K step
G2_TURN_N = 256
XCD_COUNT = 8
DEFAULT_GRID_OCC2 = 512
MAX_LDS_OCC2 = 81920  # 80 KiB per 4-wave CTA (2 CTAs/CU = 160 KiB)
MX_SCALE_GROUP = 32

# CDNA4 cache-policy bits (aux): SC0=1, NT=2, SC1=16
AUX_NONE = 0
AUX_SC1_NT = 2 | AUX_SC1  # 18: coherent non-temporal (device scope)
DROP_OFF = 0x7F000000  # OOB drop voffset safe against +d_win soffset

CTRL_CUR_STRIDE = 32  # 128 B sector separation between per-XCD atomic cursors
ERR_HRDY_TIMEOUT = 1
ERR_GRID_SYNC_TIMEOUT = 2

VALID_DTYPES = ("fp4", "fp8")
VALID_ACTS = ("silu", "swiglu", "situv2")


def default_d_windows(model_dim: int, *, early_first: bool = False) -> tuple[int, ...]:
    """Asymmetric D-window split aligned to 256 cols (512-aligned when ``D % 512 == 0``).

    - ``D <= 1024``: 1 window ``(D,)``
    - ``1024 < D <= 2048``: 2 windows ``(w0, D - w0)``
    - ``D > 2048``: 3 asymmetric windows ``(~50% / 30% / 20%)`` so final tail <= 20%.
      With ``early_first=True`` (2-hop AR), swaps the first two windows to
      ``(~30% / 50% / 20%)`` so ``RS(0)`` launches earlier and ``RS(0)+AR(0)``
      completes inside the large middle ``G2(1)`` compute window.
    """
    d = int(model_dim)
    if d % 256 != 0 or d < 512:
        raise ValueError(f"model_dim must be a multiple of 256 (>= 512), got {d}")
    if d <= 1024:
        return (d,)
    if d <= 2048:
        gran = 512 if (d % 512 == 0) else 256
        w0 = min(d - gran, ceildiv(d // 2, gran) * gran)
        return (w0, d - w0)
    w0 = min(d - 512, ceildiv(d // 2, 512) * 512)
    rem = d - w0
    w2 = max(256, min(1024, ((rem // 2) // 512) * 512))
    w1 = rem - w2
    if early_first and w0 > w1:
        return (w1, w0, w2)
    return (w0, w1, w2)


def g1_col_slices(inter_dim: int) -> tuple[tuple[int, int], ...]:
    """Wide GEMM1 slices ``(col_base, n_j)``: ``BN = 256`` (``n_j=4``) + ``128`` remainder."""
    inter = int(inter_dim)
    if inter <= 0 or inter % 128 != 0:
        raise ValueError(f"inter_dim must be a positive multiple of 128, got {inter}")
    out: list[tuple[int, int]] = []
    col = 0
    while col < inter:
        n_j = 4 if (inter - col) >= 256 else 2
        out.append((col, n_j))
        col += 64 * n_j
    return tuple(out)


def h_sn8_d(inter_dim: int) -> int:
    """Number of packed 256-K (8 x 32) E8M0 scale blocks along ``inter_dim``."""
    return ceildiv(int(inter_dim) // MX_SCALE_GROUP, 8)


def hq_tile_bytes(inter_dim: int, h_dtype: str = "fp4") -> int:
    """Global MFMA-native ``h_q`` byte size per 64-row sorted tile."""
    if h_dtype == "fp4":
        return TILE_M * (int(inter_dim) // 2)
    if h_dtype == "fp8":
        return TILE_M * int(inter_dim)
    raise ValueError(f"unsupported h_dtype={h_dtype!r}")


def hss_tile_bytes(inter_dim: int) -> int:
    """Global packed ``h_ss`` E8M0 byte size per 64-row sorted tile: [2, sn8_d, 64] u32."""
    return 2 * h_sn8_d(inter_dim) * 256


def s8_row_stride(d_win: int) -> int:
    """16-byte-aligned byte stride of one ``S8`` row in a window of width ``d_win``."""
    raw = int(d_win) // MX_SCALE_GROUP
    return ceildiv(raw, 16) * 16


@dataclass(frozen=True)
class BigMV2LdsLayout:
    """Per-CTA LDS byte map fitting strictly inside ``MAX_LDS_OCC2 = 80 KiB``.

    - ``[0 .. 34,816)`` is time-multiplexed between G1's double-buffered ``BK=256``
      swizzled activation panel (``<= 32,768 B``) and G2's double-buffered
      ``64 x 272`` P8 cross-wave relay (``34,816 B``).
    - ``off_h`` holds either the full tile's MXFP4 ``H`` (resident across G1 -> G2
      win 0) or a single 256-col slice buffer (``16,384 B``) flushed per slice for
      MXFP8 or very large ``inter_dim``.
    - ``off_hss`` holds the full tile's packed E8M0 ``H`` scales.
    - ``off_xs_s8`` is time-multiplexed between G1's resident packed ``X_scale``
      (``2 * model_dim`` B) and G2's tile-batched ``S8`` staging (``64 * (s8_stride+4)`` B).
    """

    model_dim: int
    inter_dim: int
    max_d_win: int
    a_dtype: str = "fp8"
    h_dtype: str = "fp4"

    @property
    def off_x(self) -> int:
        return 0

    @property
    def x_step_bytes(self) -> int:
        return STEP_K if self.a_dtype == "fp8" else (STEP_K // 2)

    @property
    def x_panel_bytes(self) -> int:
        return TILE_M * self.x_step_bytes

    @property
    def off_relay(self) -> int:
        return 0

    @property
    def _direct_resident_fits(self) -> bool:
        full_h = hq_tile_bytes(self.inter_dim, self.h_dtype)
        off_h_pad = 2 * TILE_M * (G2_TURN_N + 16)
        needed = (
            off_h_pad
            + full_h
            + self.hss_bytes
            + max(self.xs_bytes, self.max_s8_bytes)
            + 352
        )
        return ceildiv(needed, 256) * 256 <= MAX_LDS_OCC2

    @property
    def h_xs_overlay(self) -> bool:
        """True when full H8 fits <= 80 KiB by overlaying XS on the last H8 kb-block
        (written only after the final G1 K-loop finishes reading XS) and using a
        256 B XOR-swizzled relay pitch (32 KiB vs 34 KiB)."""
        if self.h_dtype != "fp8" or self._direct_resident_fits:
            return False
        off_h_swz = 2 * TILE_M * G2_TURN_N  # 32,768 B
        if 2 * self.x_panel_bytes > off_h_swz:
            return False
        full_h = hq_tile_bytes(self.inter_dim, "fp8")
        off_xs = off_h_swz + full_h - TILE_M * 128
        off_s8 = off_h_swz + full_h
        off_hss = (
            ceildiv(max(off_xs + self.xs_bytes, off_s8 + self.max_s8_bytes), 16) * 16
        )
        off_claim = ceildiv(off_hss + self.hss_bytes, 16) * 16
        total = ceildiv(off_claim + 32 + 320, 256) * 256
        return total <= MAX_LDS_OCC2

    @property
    def relay_swizzle(self) -> bool:
        return self.h_xs_overlay

    @property
    def relay_pitch(self) -> int:
        return G2_TURN_N if self.relay_swizzle else (G2_TURN_N + 16)

    @property
    def relay_slot_bytes(self) -> int:
        return TILE_M * self.relay_pitch

    @property
    def off_h(self) -> int:
        return 2 * self.relay_slot_bytes

    @property
    def xs_bytes(self) -> int:
        return 2 * self.model_dim  # [n_steps][64][2] u32

    def s8_lds_pitch(self, d_win: int) -> int:
        return s8_row_stride(d_win) + 4

    @property
    def max_s8_bytes(self) -> int:
        return TILE_M * self.s8_lds_pitch(self.max_d_win)

    @property
    def hss_bytes(self) -> int:
        return hss_tile_bytes(self.inter_dim)

    @property
    def h_resident_lds(self) -> bool:
        return self._direct_resident_fits or self.h_xs_overlay

    @property
    def h_bytes(self) -> int:
        if self.h_resident_lds:
            return hq_tile_bytes(self.inter_dim, self.h_dtype)
        # 1 wide slice (up to 2 kb = 256 cols): 16,384 B (fp8) or 8,192 B (fp4)
        n_kb_slice = min(self.inter_dim // 128, 2)
        return n_kb_slice * TILE_M * (128 if self.h_dtype == "fp8" else 64)

    @property
    def off_hss(self) -> int:
        if self.h_xs_overlay:
            return (
                ceildiv(
                    max(self.off_xs + self.xs_bytes, self.off_s8 + self.max_s8_bytes),
                    16,
                )
                * 16
            )
        return self.off_h + self.h_bytes

    @property
    def off_xs(self) -> int:
        if self.h_xs_overlay:
            return self.off_h + self.h_bytes - TILE_M * 128
        return ceildiv(self.off_hss + self.hss_bytes, 16) * 16

    @property
    def off_s8(self) -> int:
        if self.h_xs_overlay:
            return self.off_h + self.h_bytes
        return self.off_xs

    @property
    def off_claim(self) -> int:
        if self.h_xs_overlay:
            raw = self.off_hss + self.hss_bytes
        else:
            raw = self.off_xs + max(self.xs_bytes, self.max_s8_bytes)
        return ceildiv(raw, 16) * 16

    @property
    def off_args(self) -> int:
        return self.off_claim + 32

    @property
    def total_bytes(self) -> int:
        total = ceildiv(self.off_args + 320, 256) * 256
        if total > MAX_LDS_OCC2:
            raise ValueError(
                f"BigMV2LdsLayout exceeds occ=2 cap: {total} B > {MAX_LDS_OCC2} B "
                f"(D={self.model_dim}, I={self.inter_dim}, max_d_win={self.max_d_win}, "
                f"a={self.a_dtype}, h={self.h_dtype})"
            )
        return total


@dataclass(frozen=True)
class BigMV2CtrlLayout:
    """Control-buffer word layout (int32) with 128 B sector-isolated XCD cursors."""

    num_windows: int
    max_tiles: int

    @property
    def p1_wgs_done(self) -> int:
        return 0

    @property
    def err(self) -> int:
        return 1

    @property
    def win_ready_base(self) -> int:
        return 32  # [32 + w] for w in 0..num_windows-1

    @property
    def p1_cur_base(self) -> int:
        return 64  # [64 + 32 * xcd] for xcd in 0..7

    def g2_cur_base(self, win: int) -> int:
        assert win >= 1
        return (
            self.p1_cur_base
            + XCD_COUNT * CTRL_CUR_STRIDE
            + (win - 1) * XCD_COUNT * CTRL_CUR_STRIDE
        )

    @property
    def hrdy_base(self) -> int:
        raw = self.p1_cur_base + self.num_windows * XCD_COUNT * CTRL_CUR_STRIDE
        return ceildiv(raw, CTRL_CUR_STRIDE) * CTRL_CUR_STRIDE

    @property
    def total_words(self) -> int:
        return ceildiv(self.hrdy_base + self.max_tiles, 64) * 64


# ---- Low-level ISA / coherency / scheduling helpers ----


def hw_xcc_id() -> fx.Int32:
    """Read physical XCD ID [0..7] via ``HW_REG_XCC_ID`` (``hwreg(20, 0, 4)``)."""
    return fx.Int32(
        _llvm.InlineAsmOp(
            T.i32,
            [],
            "s_getreg_b32 $0, hwreg(20, 0, 4)",
            "=s",
            has_side_effects=True,
        ).result
    )


def opaque_i32(val: fx.Int32) -> fx.Int32:
    """Break cross-phase LLVM CSE/hoisting of VGPR values without LDS storage."""
    return fx.Int32(
        _llvm.inline_asm(
            T.i32,
            [i32(val).ir_value()],
            "",
            "=v,0",
            has_side_effects=True,
        )
    )


def opaque_tid() -> fx.Int32:
    """Fresh phase-local thread ID preventing live-range extension across phases."""
    return opaque_i32(i32(gpu.thread_id("x")))


def g_st_agent_rel(addr: fx.Int64, val: fx.Int32) -> None:
    """Device-coherent store (``sc0=1, sc1=1``) after explicit ``wait_vm(0)`` (no ``buffer_wbl2``)."""
    fx.generic_store(gptr(addr), i32(val), memory_order=MONO, syncscope="one-as")


def g_ld_agent_acq(addr: fx.Int64) -> fx.Int32:
    """Device-coherent volatile load (``sc0=1, sc1=1``) for per-tile ``HRDY`` polling."""
    return i32(
        fx.generic_load(
            gptr(addr),
            dtype=fx.Int32,
            memory_order=MONO,
            syncscope="one-as",
            volatile=True,
        )
    )


def g_ld_agent_mono(addr: fx.Int64) -> fx.Int32:
    """Device-coherent load for cursor peek before remote atomic steal."""
    return i32(
        fx.generic_load(
            gptr(addr),
            dtype=fx.Int32,
            memory_order=MONO,
            syncscope="one-as",
            volatile=True,
        )
    )


def _lds_st_i64(L: fx.Int32, off: int, val: fx.Int64) -> None:
    v = fx.Int64(val)
    lo = i32(v & fx.Int64(0xFFFFFFFF))
    hi = i32(v >> fx.Int64(32))
    lds_st(L, off, fx.Vector.from_elements([lo, hi], fx.Int32), align=8)


def _lds_ld_i64(L: fx.Int32, off: int) -> fx.Int64:
    pair = fx.Vector(lds_ld(L, off, V2I, 8))
    lo = i32(pair[0])
    hi = i32(pair[1])
    return uni64((fx.Int64(hi) << fx.Int64(32)) | (fx.Int64(lo) & fx.Int64(0xFFFFFFFF)))


def _safe_e8m0_from_amax(amax_f32: fx.Float32, max_norm: float):
    """RoundUp E8M0 + f32 scale clamped to [1, 254] so all-zero groups never divide 0/0 -> NaN."""
    e8, _ = _e8m0_from_amax(amax_f32, max_norm=max_norm)
    e8 = fx.max(i32(e8), i32(1))
    qscale = (e8 << i32(23)).bitcast(fx.Float32)
    return e8, qscale


def _group32_amax_4(am: list[fx.Float32]) -> list[fx.Float32]:
    """Batched 4-group ``kgrp`` absmax butterfly via ``permlane32_swap`` + ``permlane16_swap``."""
    out = list(am)
    sw32 = [swap32(a.bitcast(fx.Int32), a.bitcast(fx.Int32)) for a in out]
    out = [
        a.maximumf(p[0].bitcast(fx.Float32)).maximumf(p[1].bitcast(fx.Float32))
        for a, p in zip(out, sw32)
    ]
    sw16 = [swap16(a.bitcast(fx.Int32), a.bitcast(fx.Int32)) for a in out]
    out = [
        a.maximumf(p[0].bitcast(fx.Float32)).maximumf(p[1].bitcast(fx.Float32))
        for a, p in zip(out, sw16)
    ]
    return out


def _act_batch_fast(
    gs: list[fx.Float32],
    us: list[fx.Float32],
    *,
    act: str,
    swiglu_limit: float | None,
    situ_beta: float,
    situ_linear_beta: float,
) -> list[fx.Float32]:
    """Pipelined gate*up activation with batched SFU ``exp2``/``rcp`` and zero branches."""
    n = len(gs)
    eff_lim = swiglu_limit
    if act == "swiglu" and eff_lim is None:
        eff_lim = 7.0
    if (
        act in ("silu", "swiglu")
        and eff_lim is not None
        and math.isfinite(float(eff_lim))
    ):
        lim = fx.Float32(float(eff_lim))
        nlim = fx.Float32(-float(eff_lim))
        gs = [fx.min(g, lim) for g in gs]
        us = [fx.max(fx.min(u, lim), nlim) for u in us]

    if act == "situv2":
        b1 = float(situ_beta)
        b2 = float(situ_linear_beta)
        kg = fx.Float32(-2.0 * LOG2E / b1)
        ku = fx.Float32(-2.0 * LOG2E / b2)
        nl2e = fx.Float32(-LOG2E)
        b1b2 = fx.Float32(b1 * b2)
        one = fx.Float32(1.0)
        abs_mask = i32(0x7FFFFFFF)
        sgn_mask = i32(-2147483648)

        egs = [fx.exp2(fmath.absf(g) * kg, fastmath="afn") for g in gs]
        eus = [fx.exp2(fmath.absf(u) * ku, fastmath="afn") for u in us]
        sgs = [fx.exp2(g * nl2e, fastmath="afn") for g in gs]

        # Single combined reciprocal: (1 + eg) * (1 + eu) * (1 + sg) -> 1 rcp/elem
        dens = []
        for i in range_constexpr(n):
            d0 = one + egs[i]
            d1 = fmath.fma(d0, eus[i], d0)
            d2 = fmath.fma(d1, sgs[i], d1)
            dens.append(fx.Float32(rocdl.rcp(T.f32, d2.ir_value())))

        out = []
        for i in range_constexpr(n):
            mag = (one - egs[i]) * (one - eus[i]) * b1b2 * dens[i]
            sgn = (gs[i].bitcast(fx.Int32) ^ us[i].bitcast(fx.Int32)) & sgn_mask
            val = ((mag.bitcast(fx.Int32) & abs_mask) | sgn).bitcast(fx.Float32)
            out.append(val)
        return out

    # silu or swiglu
    alpha = 1.702 if act == "swiglu" else 1.0
    ksig = fx.Float32(-alpha * LOG2E)
    one = fx.Float32(1.0)
    es = [fx.exp2(g * ksig, fastmath="afn") for g in gs]
    sigs = [fx.Float32(rocdl.rcp(T.f32, (one + e).ir_value())) for e in es]
    if act == "swiglu":
        return [gs[i] * sigs[i] * (us[i] + one) for i in range(n)]
    return [gs[i] * sigs[i] * us[i] for i in range(n)]


def _xcd_slice(xcd: fx.Int32, n_tiles: fx.Int32) -> tuple[fx.Int32, fx.Int32]:
    """Contiguous expert-major slice ``(start, length)`` of ``n_tiles`` owned by ``xcd``."""
    q = n_tiles.shrui(i32(3))
    rem = n_tiles & i32(7)
    lt = fx.Uint32(xcd) < fx.Uint32(rem)
    length = q + lt.select(i32(1), i32(0))
    start = xcd * q + lt.select(xcd, rem)
    return start, length


def _src_digest() -> str:
    h = hashlib.sha1(usedforsecurity=False)
    for fname in ("bigm_v2_gemm.py", "common.py"):
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)), fname)
        with open(p, "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:8]


def _fb(v: float) -> str:
    return f"{struct.unpack('<I', struct.pack('<f', float(v)))[0]:x}"


# ---- Composable device producer builder ----


def build_bigm_v2_producers(
    *,
    model_dim: int,
    inter_dim: int,
    topk: int,
    windows: tuple[int, ...],
    a_dtype: str = "fp8",
    h_dtype: str = "fp4",
    p_dtype: str = "fp8",
    act: str = "silu",
    swiglu_limit: float | None = None,
    situ_beta: float = 1.0,
    situ_linear_beta: float = 1.0,
    ctrl_layout: BigMV2CtrlLayout,
    lds_layout: BigMV2LdsLayout,
    p8_last_win_nt: bool = False,
    sh8: bool = False,
):
    """Return composable ``@flyc.jit`` device functions for Phase-1 G1 and windowed G2."""
    if model_dim % STEP_K != 0 or model_dim < 2 * STEP_K:
        raise ValueError(
            f"model_dim={model_dim} must be a multiple of {STEP_K} (>= {2 * STEP_K})"
        )
    if inter_dim % 128 != 0 or inter_dim < 128:
        raise ValueError(f"inter_dim={inter_dim} must be a positive multiple of 128")
    if a_dtype not in VALID_DTYPES:
        raise ValueError(f"a_dtype={a_dtype!r} not in {VALID_DTYPES}")
    if h_dtype not in VALID_DTYPES:
        raise ValueError(f"h_dtype={h_dtype!r} not in {VALID_DTYPES}")
    if p_dtype not in ("fp8", "bf16"):
        raise ValueError(f"p_dtype={p_dtype!r} must be fp8 or bf16")
    if act not in VALID_ACTS:
        raise ValueError(f"act={act!r} not in {VALID_ACTS}")
    if sum(windows) != model_dim or any(w <= 0 or w % G2_TURN_N != 0 for w in windows):
        raise ValueError(
            f"windows={windows} must be positive multiples of {G2_TURN_N} "
            f"summing to model_dim={model_dim}"
        )

    is_fp8_a = a_dtype == "fp8"
    is_p8 = p_dtype == "fp8"
    is_fp8_h = h_dtype == "fp8"
    n_steps = model_dim // STEP_K
    ch1 = model_dim // STEP_K
    sn8_d = h_sn8_d(inter_dim)
    n_kb = inter_dim // 128
    slices = g1_col_slices(inter_dim)

    step_x_bytes = STEP_K if is_fp8_a else (STEP_K // 2)
    x_row_bytes = model_dim if is_fp8_a else (model_dim // 2)
    panel_b = lds_layout.x_panel_bytes
    n_x_dma = 4 if is_fp8_a else 2
    scale_row_bytes = model_dim // MX_SCALE_GROUP
    xs_chunk_bytes = 16 if (model_dim % 512 == 0) else 8
    xs_steps_per_chunk = xs_chunk_bytes // 8
    xs_chunks_per_row = scale_row_bytes // xs_chunk_bytes

    w1s_expert_bytes = (2 * inter_dim // MX_SCALE_GROUP) * ch1 * 256

    w2_expert_bytes = model_dim * (inter_dim // 2)
    w2s_expert_bytes = (model_dim // MX_SCALE_GROUP) * sn8_d * 256

    hq_tbytes = hq_tile_bytes(inter_dim, h_dtype)
    hss_tbytes = hss_tile_bytes(inter_dim)
    h_res_lds = lds_layout.h_resident_lds
    h_xs_overlay = lds_layout.h_xs_overlay
    relay_swizzle = lds_layout.relay_swizzle
    # Pin all FP4 H fragments in VGPRs across turns when n_kb <= 5 (<= 80 VGPRs -> <= 224 total)
    pin_h_regs = (not is_fp8_h) and (n_kb <= 5)

    OFF_X = lds_layout.off_x
    OFF_RELAY = lds_layout.off_relay
    RELAY_PITCH = lds_layout.relay_pitch
    RELAY_SLOT = lds_layout.relay_slot_bytes
    OFF_H = lds_layout.off_h
    OFF_HSS = lds_layout.off_hss
    OFF_XS = lds_layout.off_xs
    OFF_S8 = lds_layout.off_s8
    OFF_CLAIM = lds_layout.off_claim

    # ---- Per-XCD contiguous work cursor with ring-order cross-XCD stealing ----

    @flyc.jit
    def claim_xcd_tile(
        L,
        tid,
        ctrl_ptr,
        cur_base_word: int,
        n_tiles,
        cur_xcd,
        xcd_left,
    ):
        """Claim next tile via per-XCD atomic cursor with ring stealing across 8 XCDs.

        Returns ``(tile, next_cur_xcd, next_xcd_left)`` where ``tile == -1`` means
        all 8 XCDs are exhausted.
        """
        rocdl.sched_barrier(0)
        gpu.barrier()
        rocdl.sched_barrier(0)
        if uni(tid.shrui(i32(6))) == i32(0):
            if (tid & i32(63)) == i32(0):
                got = i32(-1)
                cx = cur_xcd
                xl = xcd_left
                searching = xl > i32(0)
                while searching:
                    x_start, x_len = _xcd_slice(cx, n_tiles)
                    if x_len > i32(0):
                        c_addr = ctrl_ptr + fx.Int64(
                            (i32(cur_base_word) + cx * i32(CTRL_CUR_STRIDE)) * i32(4)
                        )
                        do_atom = i32(1)
                        if xl < i32(XCD_COUNT):
                            # Coherent peek before remote steal avoids unnecessary remote atomics
                            peek = g_ld_agent_mono(c_addr)
                            if fx.Uint32(peek) >= fx.Uint32(x_len):
                                do_atom = i32(0)
                        if do_atom != i32(0):
                            idx = g_add_agent(c_addr, i32(1))
                            if fx.Uint32(idx) < fx.Uint32(x_len):
                                got = x_start + idx
                                searching = fx.Boolean(False)
                    if searching:
                        cx = (cx + i32(1)) & i32(7)
                        xl = xl - i32(1)
                        searching = xl > i32(0)
                lds_st(L, OFF_CLAIM, got)
                lds_st(L, OFF_CLAIM + 4, cx)
                lds_st(L, OFF_CLAIM + 8, xl)
            wait_lgkm0()
        rocdl.sched_barrier(0)
        gpu.barrier()
        rocdl.sched_barrier(0)
        t_out = uni(lds_ld_i32(L, OFF_CLAIM))
        cx_out = uni(lds_ld_i32(L, OFF_CLAIM + 4))
        xl_out = uni(lds_ld_i32(L, OFF_CLAIM + 8))
        return t_out, cx_out, xl_out

    @flyc.jit
    def wait_tile_hrdy(tid, ctrl_ptr, tile):
        """Wait for Phase-1 producer's device-coherent publish of ``HRDY[tile]``."""
        if uni(tid.shrui(i32(6))) == i32(0):  # noqa: SIM102
            if (tid & i32(63)) == i32(0):
                h_addr = ctrl_ptr + fx.Int64(
                    (i32(ctrl_layout.hrdy_base) + tile) * i32(4)
                )
                cur = g_ld_agent_acq(h_addr)
                if cur == i32(0):
                    t0 = now()
                    while (cur == i32(0)) & alive(t0):
                        rocdl.s_sleep(1)
                        cur = g_ld_agent_acq(h_addr)
                    if cur == i32(0):
                        g_or_agent(
                            ctrl_ptr + fx.Int64(ctrl_layout.err * 4),
                            i32(ERR_HRDY_TIMEOUT),
                        )
        rocdl.sched_barrier(0)
        gpu.barrier()
        rocdl.sched_barrier(0)

    @flyc.jit
    def init_s8_pad(L, tid, d_win: int):
        """Zero/identity-fill ``OFF_S8`` to ``0x7F7F7F7F`` if ``s8_stride > d_win // 32``."""
        if const_expr(s8_row_stride(d_win) > d_win // MX_SCALE_GROUP):
            pitch = lds_layout.s8_lds_pitch(d_win)
            total_dw = ceildiv(TILE_M * pitch, 4)
            for r_i in range_constexpr(0, total_dw, THREADS_PER_CTA):
                idx = tid + i32(r_i)
                if idx < i32(total_dw):
                    lds_st(L, i32(OFF_S8) + idx * i32(4), i32(0x7F7F7F7F))
            wait_lgkm0()
            gpu.barrier()

    # ---- GEMM1 + Activation + 1x32 MX Requant + MALL H Flush ----

    def make_g1_tile(w8: bool = False):
        g1_slices = tuple((c, 2) for c in range(0, inter_dim, 128)) if w8 else slices
        w1_k_row_b = model_dim if w8 else (model_dim // 2)
        w1_step_b = 16 * (STEP_K if w8 else (STEP_K // 2))
        w1_exp_b = 2 * inter_dim * w1_k_row_b
        w1_mm_b = 2048 if w8 else 1024
        vm_per_w = 2 if w8 else 1

        @flyc.jit
        def g1_tile(
            L,
            tile,
            expert,
            tokens,
            x_ptr,
            xs_ptr,
            w1_ptr,
            w1s_ptr,
            ids_ptr,
            hq_ptr,
            hss_ptr,
            ctrl_ptr,
            publish_hrdy: bool = True,
        ):
            """Run all wide GEMM1 slices for one 64-row sorted tile."""
            tid = opaque_tid()
            lane = tid & i32(63)
            w = uni(tid.shrui(i32(6)))
            l16 = lane & i32(15)
            kgrp = lane.shrui(i32(4))
            v_l16b = lane * i32(16)
            v_l4b = lane * i32(4)

            rx = rsrc(x_ptr, fx.Int64(tokens) * fx.Int64(x_row_bytes))
            rxs = rsrc(xs_ptr, fx.Int64(tokens) * fx.Int64(scale_row_bytes))
            rids = rsrc(ids_ptr)
            if const_expr(w8):
                rw1 = rsrc(fx.Int64(w1_ptr), w1_exp_b)
                rws1 = rsrc(fx.Int64(w1s_ptr), w1s_expert_bytes)
            else:
                rw1 = rsrc(
                    fx.Int64(w1_ptr) + fx.Int64(expert) * fx.Int64(w1_exp_b),
                    w1_exp_b,
                )
                rws1 = rsrc(
                    fx.Int64(w1s_ptr) + fx.Int64(expert) * fx.Int64(w1s_expert_bytes),
                    w1s_expert_bytes,
                )
            rhq_tile = rsrc(
                fx.Int64(hq_ptr) + fx.Int64(tile) * fx.Int64(hq_tbytes),
                hq_tbytes,
            )
            rhss_tile = rsrc(
                fx.Int64(hss_ptr) + fx.Int64(tile) * fx.Int64(hss_tbytes),
                hss_tbytes,
            )

            # ---- Tile prologue: sorted_ids -> X DMA voffsets & resident packed X_scale ----
            tile_id_base = tile * i32(TILE_M * 4)
            v_x_dma = []
            if const_expr(is_fp8_a):
                c_base = l16 ^ kgrp
                for b_idx in range_constexpr(4):
                    row_b = w * i32(16) + i32(b_idx * 4) + kgrp
                    sid = i32(bld(rids, tile_id_base + row_b * i32(4), 0, T.i32))
                    tok = sid & i32(0xFFFFFF)
                    ok = fx.Uint32(tok) < fx.Uint32(tokens)
                    c_log = c_base ^ i32(4 * b_idx)
                    v_x_dma.append(
                        ok.select(
                            tok * i32(x_row_bytes) + c_log * i32(16), i32(DROP_OFF)
                        )
                    )
            else:
                row_in_b = lane.shrui(i32(3))
                c_log = (lane & i32(7)) ^ row_in_b
                for b_idx in range_constexpr(2):
                    row_b = w * i32(16) + i32(b_idx * 8) + row_in_b
                    sid = i32(bld(rids, tile_id_base + row_b * i32(4), 0, T.i32))
                    tok = sid & i32(0xFFFFFF)
                    ok = fx.Uint32(tok) < fx.Uint32(tokens)
                    v_x_dma.append(
                        ok.select(
                            tok * i32(x_row_bytes) + c_log * i32(16), i32(DROP_OFF)
                        )
                    )

            # Stage resident packed X_scale [n_steps][64 lanes][2 rg] u32 into OFF_XS
            n_xs_pairs = 32 * xs_chunks_per_row
            xs_loads = []
            xs_ty = V4I if const_expr(xs_chunk_bytes == 16) else V2I
            for c0 in range_constexpr(0, n_xs_pairs, THREADS_PER_CTA):
                lin = tid + i32(c0)
                lin_c = (lin < i32(n_xs_pairs)).select(lin, i32(n_xs_pairs - 1))
                q_pair = lin_c // i32(xs_chunks_per_row)
                ch = lin_c - q_pair * i32(xs_chunks_per_row)
                rg = q_pair.shrui(i32(4))
                r16 = q_pair & i32(15)
                row0 = rg * i32(32) + r16
                row1 = row0 + i32(16)
                sid0 = i32(bld(rids, tile_id_base + row0 * i32(4), 0, T.i32))
                sid1 = i32(bld(rids, tile_id_base + row1 * i32(4), 0, T.i32))
                tok0 = sid0 & i32(0xFFFFFF)
                tok1 = sid1 & i32(0xFFFFFF)
                ok0 = fx.Uint32(tok0) < fx.Uint32(tokens)
                ok1 = fx.Uint32(tok1) < fx.Uint32(tokens)
                off0 = ok0.select(
                    tok0 * i32(scale_row_bytes) + ch * i32(xs_chunk_bytes),
                    i32(DROP_OFF),
                )
                off1 = ok1.select(
                    tok1 * i32(scale_row_bytes) + ch * i32(xs_chunk_bytes),
                    i32(DROP_OFF),
                )
                v0 = fx.Vector(bld(rxs, off0, 0, xs_ty))
                v1 = fx.Vector(bld(rxs, off1, 0, xs_ty))
                xs_loads.append((lin, ch, rg, r16, v0, v1))

            # Ensure prior tile's G2 relay/S8 LDS reads completed before writing OFF_X / OFF_XS
            gpu.barrier()

            def issue_x_dma(step_i32, slot_i32):
                soff_x = uni(step_i32) * i32(step_x_bytes)
                slot_base = (
                    L
                    + i32(OFF_X)
                    + uni(slot_i32) * i32(panel_b)
                    + w * i32(n_x_dma * 1024)
                )
                for b_idx in range_constexpr(n_x_dma):
                    dma16(slot_base + i32(b_idx * 1024), rx, v_x_dma[b_idx], soff_x)

            w_up_delta = i32(inter_dim * w1_k_row_b)
            ws_up_delta = i32((inter_dim // 32) * ch1 * 256)

            def _slice_bases(col_base: int, n_j: int):
                n_p = n_j // 2
                wcb = [
                    uni(
                        (
                            i32(col_base)
                            + w * i32(32)
                            + i32((8 * (j // 2) + (j % 2)) * 16)
                        )
                        * i32(w1_k_row_b)
                    )
                    for j in range(n_j)
                ]
                wsb = [
                    uni((i32(col_base // 32) + w + i32(p * 4)) * i32(ch1 * 256))
                    for p in range(n_p)
                ]
                return wcb, wsb

            def _ld_w1_frag(soff):
                if const_expr(w8):
                    lo = bld(rw1, v_l16b, soff, V4I, AUX_NONE)
                    hi = bld(rw1, v_l16b, uni(soff + i32(1024)), V4I, AUX_NONE)
                    return cat8(lo, hi)
                return fx.Vector(bld(rw1, v_l16b, soff, V4I, AUX_NONE))

            def _preload_slice_step0(col_base: int, n_j: int):
                n_p = n_j // 2
                wcb, wsb = _slice_bases(col_base, n_j)
                issue_x_dma(i32(0), i32(0))
                rocdl.sched_barrier(0)
                wg0 = [_ld_w1_frag(wcb[j]) for j in range(n_j)]
                wsg0 = [
                    i32(bld(rws1, v_l4b, wsb[p], T.i32, AUX_NONE)) for p in range(n_p)
                ]
                rocdl.sched_barrier(0)
                wg1 = [_ld_w1_frag(uni(wcb[j] + i32(w1_mm_b))) for j in range(n_j)]
                wsu0 = [
                    i32(bld(rws1, v_l4b, uni(wsb[p] + ws_up_delta), T.i32, AUX_NONE))
                    for p in range(n_p)
                ]
                return wcb, wsb, wg0, wsg0, wg1, wsu0

            # Launch Slice-0 Step-0 X DMA + W1 prologue BEFORE packing X_scale so all 3 fly in parallel!
            cur_wcb, cur_wsb, cur_wg0, cur_wsg0, cur_wg1, cur_wsu0 = (
                _preload_slice_step0(g1_slices[0][0], g1_slices[0][1])
            )

            # Pack loaded X_scale vectors into OFF_XS while Slice-0 X DMA + W1 prologue fly
            for xs_i in range_constexpr(len(xs_loads)):
                lin, ch, rg, r16, v0, v1 = xs_loads[xs_i]
                if lin < i32(n_xs_pairs):
                    for h in range_constexpr(xs_steps_per_chunk):
                        a_lo = i32(v0[2 * h])
                        a_hi = i32(v0[2 * h + 1])
                        b_lo = i32(v1[2 * h])
                        b_hi = i32(v1[2 * h + 1])
                        s_idx = ch * i32(xs_steps_per_chunk) + i32(h)
                        for k in range_constexpr(4):
                            sel_k = i32(((4 + k) << 8) | k)
                            p0 = i32(rocdl.perm_b32(b_lo, a_lo, sel_k))
                            p1 = i32(rocdl.perm_b32(b_hi, a_hi, sel_k))
                            word = i32(rocdl.perm_b32(p1, p0, i32(0x05040100)))
                            lds_off = (
                                i32(OFF_XS)
                                + s_idx * i32(512)
                                + (i32(k * 16) + r16) * i32(8)
                                + rg * i32(4)
                            )
                            lds_st(L, lds_off, word)

            # Initialize OFF_HSS to 0x7F7F7F7F for odd n_kb so unused upper scale bytes are deterministic
            if const_expr(n_kb % 2 == 1):
                hss_dw = hss_tbytes // 4
                for r_i in range_constexpr(0, hss_dw, THREADS_PER_CTA):
                    idx = tid + i32(r_i)
                    if idx < i32(hss_dw):
                        lds_st(L, i32(OFF_HSS) + idx * i32(4), i32(0x7F7F7F7F))

            # Precompute bank-conflict-free swizzled LDS X-read base offsets
            if const_expr(is_fp8_a):
                x_lrd = [
                    L
                    + i32(OFF_X)
                    + l16 * i32(256)
                    + ((i32(8 * mm + 4 * part) ^ (kgrp ^ l16)) * i32(16))
                    for mm in range(2)
                    for part in range(2)
                ]
            else:
                l16_m7 = l16 & i32(7)
                x_lrd = [
                    L
                    + i32(OFF_X)
                    + l16 * i32(128)
                    + (((i32(4 * mm) + kgrp) ^ l16_m7) * i32(16))
                    for mm in range(2)
                ]

            def rd_x_frag(slot_byte_off, gi, mm):
                if const_expr(is_fp8_a):
                    off = slot_byte_off + i32(gi * 4096)
                    lo = lds_ld(x_lrd[2 * mm], off, V4I, 16)
                    hi = lds_ld(x_lrd[2 * mm + 1], off, V4I, 16)
                    return cat8(lo, hi)
                off = slot_byte_off + i32(gi * 2048)
                return lds_ld(x_lrd[mm], off, V4I, 16)

            # ---- Wide G1 slice loop (BN=256 main passes + 128 remainder pass) ----
            zero = fx.full(4, 0.0, fx.Float32)

            for sl_idx in range_constexpr(len(g1_slices)):
                col_base, n_j = g1_slices[sl_idx]
                n_p = n_j // 2
                kb_base = col_base // 128
                n_acc = n_j * N_M_GROUPS

                w_col_bases = cur_wcb
                ws_rb_bases = cur_wsb
                w0_g0, ws0_g, w0_g1, ws0_u = cur_wg0, cur_wsg0, cur_wg1, cur_wsu0

                def ld_w1_part(j, up_flag, step_i32, mm, part, _wcb=w_col_bases):
                    base = _wcb[j] + (w_up_delta if up_flag else i32(0))
                    soff = uni(
                        base
                        + step_i32 * i32(w1_step_b)
                        + i32(mm * w1_mm_b + part * 1024)
                    )
                    return fx.Vector(bld(rw1, v_l16b, soff, V4I, AUX_NONE))

                def ld_ws1_one(p, up_flag, step_i32, _wsb=ws_rb_bases):
                    base = _wsb[p] + (ws_up_delta if up_flag else i32(0))
                    soff = uni(base + step_i32 * i32(256))
                    return i32(bld(rws1, v_l4b, soff, T.i32, AUX_NONE))

                def _append_w_thunks(
                    th_list, up_flag, step_i32, mm, _ldp=ld_w1_part, _nj=n_j
                ):
                    for j in range_constexpr(_nj):
                        if const_expr(w8):
                            th_list.append(
                                lambda j_=j, u_=up_flag, s_=step_i32, m_=mm: _ldp(
                                    j_, u_, s_, m_, 0
                                )
                            )
                            th_list.append(
                                lambda j_=j, u_=up_flag, s_=step_i32, m_=mm: _ldp(
                                    j_, u_, s_, m_, 1
                                )
                            )
                        else:
                            th_list.append(
                                lambda j_=j, u_=up_flag, s_=step_i32, m_=mm: _ldp(
                                    j_, u_, s_, m_, 0
                                )
                            )

                def _pack_w_out(out_slice, _nj=n_j):
                    if const_expr(w8):
                        return [
                            cat8(out_slice[2 * j], out_slice[2 * j + 1])
                            for j in range(_nj)
                        ]
                    return list(out_slice)

                # Wait for Step-0 X DMA + W_g(0,0) + ws_g(0), leaving W_g(0,1) + ws_u(0) in flight!
                rocdl.sched_barrier(0)
                wait_vm(
                    vm_per_w * n_j
                    + n_p
                    + (
                        0
                        if (h_res_lds or sl_idx == 0)
                        else ((2 if is_fp8_h else 1) * (g1_slices[sl_idx - 1][1] // 2))
                    )
                )
                wait_lgkm0()
                gpu.barrier()
                rocdl.sched_barrier(0)

                def run_k_step(
                    step_i32,
                    ag,
                    au,
                    wr0,
                    wr1,
                    wsg,
                    wsu,
                    has_next: bool,
                    _nj=n_j,
                    _np=n_p,
                    _app_w=_append_w_thunks,
                    _pck_w=_pack_w_out,
                    _ld_ws=ld_ws1_one,
                ):
                    """Execute one BK=256 step (G0 -> G1 -> U1 -> U0) with paced VMEM."""
                    parity = uni(step_i32 & i32(1))
                    slot_off = parity * i32(panel_b)
                    nxt_step = step_i32 + i32(1)
                    nxt_parity = i32(1) - parity

                    xs_pair = fx.Vector(
                        lds_ld(
                            L, i32(OFF_XS) + step_i32 * i32(512) + lane * i32(8), V2I, 8
                        )
                    )
                    xs = (i32(xs_pair[0]), i32(xs_pair[1]))

                    def _run_phase(
                        cur_acc,
                        cur_w,
                        cur_ws,
                        mm,
                        reuse_xh,
                        xh_in,
                        vmem_thunks,
                        keep_xh,
                    ):
                        n_v = len(vmem_thunks)
                        total_m = N_M_GROUPS * _nj
                        out_v = [None] * n_v
                        xh_out = list(xh_in) if keep_xh else [None] * N_M_GROUPS

                        if const_expr(keep_xh and not reuse_xh):
                            for g_i in range_constexpr(N_M_GROUPS):
                                xh_out[g_i] = rd_x_frag(slot_off, g_i, mm)
                        elif const_expr(not reuse_xh):
                            x_nxt = rd_x_frag(slot_off, 0, mm)

                        m_idx = 0
                        for g_i in range_constexpr(N_M_GROUPS):
                            if const_expr(reuse_xh):
                                x_cur = xh_in[g_i]
                            elif const_expr(keep_xh):
                                x_cur = xh_out[g_i]
                            else:
                                x_cur = x_nxt
                                if const_expr(g_i + 1 < N_M_GROUPS):
                                    x_nxt = rd_x_frag(slot_off, g_i + 1, mm)
                                    rocdl.sched_dsrd(2 if is_fp8_a else 1)

                            osb = 2 * mm + (g_i & 1)
                            xs_g = xs[g_i // 2]
                            for j in range_constexpr(_nj):
                                idx = j * N_M_GROUPS + g_i
                                osa = 2 * mm + (j & 1)
                                cur_acc[idx] = mfma(
                                    cur_w[j],
                                    x_cur,
                                    cur_acc[idx],
                                    cur_ws[j // 2],
                                    xs_g,
                                    b8=is_fp8_a,
                                    opa=osa,
                                    opb=osb,
                                    a8=w8,
                                )
                                s_lo = (m_idx * n_v) // total_m
                                s_hi = ((m_idx + 1) * n_v) // total_m
                                if const_expr(n_v > 0):
                                    rocdl.sched_mfma(1)
                                    if const_expr(s_hi > s_lo):
                                        for s_i in range_constexpr(s_lo, s_hi):
                                            out_v[s_i] = vmem_thunks[s_i]()
                                            rocdl.sched_vmem(1)
                                m_idx += 1
                        return cur_acc, xh_out, out_v

                    # --- Phase 0: G0 (mm=0) -> issues X_dma(s+1) + W_u(s, 1) ---
                    th_p0 = []
                    if const_expr(has_next):
                        soff_xn = nxt_step * i32(step_x_bytes)
                        sbase_xn = (
                            L
                            + i32(OFF_X)
                            + nxt_parity * i32(panel_b)
                            + w * i32(n_x_dma * 1024)
                        )
                        for b_idx in range_constexpr(n_x_dma):
                            th_p0.append(
                                lambda b=b_idx, sb=sbase_xn, sx=soff_xn: dma16(
                                    sb + i32(b * 1024), rx, v_x_dma[b], sx
                                )
                            )
                    _app_w(th_p0, 1, step_i32, 1)
                    ag, _, out_p0 = _run_phase(
                        ag, wr0, wsg, 0, False, [None] * N_M_GROUPS, th_p0, False
                    )
                    wr2 = _pck_w(out_p0[n_x_dma if has_next else 0 :])
                    rocdl.sched_barrier(0)
                    wait_vm(len(th_p0))

                    # --- Phase 1: G1 (mm=1) -> issues W_u(s, 0) + ws_g(s+1) ---
                    reuse_mm1 = not is_fp8_a
                    th_p1 = []
                    _app_w(th_p1, 1, step_i32, 0)
                    if const_expr(has_next):
                        for p_i in range_constexpr(_np):
                            th_p1.append(lambda p_=p_i: _ld_ws(p_, 0, nxt_step))
                    ag, xh_saved, out_p1 = _run_phase(
                        ag, wr1, wsg, 1, False, [None] * N_M_GROUPS, th_p1, reuse_mm1
                    )
                    nw_v = vm_per_w * _nj
                    wr0_new = _pck_w(out_p1[:nw_v])
                    wsg_next = out_p1[nw_v:] if has_next else wsg
                    rocdl.sched_barrier(0)
                    wait_vm(len(th_p1))

                    # --- Phase 2: U1 (mm=1) -> issues W_g(s+1, 0) ---
                    th_p2 = []
                    if const_expr(has_next):
                        _app_w(th_p2, 0, nxt_step, 0)
                    au, _, out_p2 = _run_phase(
                        au, wr2, wsu, 1, reuse_mm1, xh_saved, th_p2, False
                    )
                    wr1_new = _pck_w(out_p2) if has_next else wr1
                    rocdl.sched_barrier(0)
                    wait_vm(len(th_p2))

                    # --- Phase 3: U0 (mm=0) -> issues W_g(s+1, 1) + ws_u(s+1) ---
                    th_p3 = []
                    if const_expr(has_next):
                        _app_w(th_p3, 0, nxt_step, 1)
                        for p_i in range_constexpr(_np):
                            th_p3.append(lambda p_=p_i: _ld_ws(p_, 1, nxt_step))
                    au, _, out_p3 = _run_phase(
                        au, wr0_new, wsu, 0, False, [None] * N_M_GROUPS, th_p3, False
                    )
                    wr2_new = _pck_w(out_p3[:nw_v]) if has_next else wr2
                    wsu_next = out_p3[nw_v:] if has_next else wsu
                    rocdl.sched_barrier(0)
                    if const_expr(has_next):
                        wait_vm(len(th_p3))
                        wait_lgkm0()
                        gpu.barrier()
                        rocdl.sched_barrier(0)
                    return ag, au, wr1_new, wr2_new, wsg_next, wsu_next

                # Rolled K-loop for steps 0 .. n_steps - 2 (all have has_next=True)
                init_st = [zero] * (2 * n_acc) + w0_g0 + w0_g1 + ws0_g + ws0_u
                for step_, st in range(i32(0), i32(n_steps - 1), i32(1), init=init_st):
                    step = i32(step_)
                    ag = list(st[0:n_acc])
                    au = list(st[n_acc : 2 * n_acc])
                    o0 = 2 * n_acc
                    wr0 = list(st[o0 : o0 + n_j])
                    wr1 = list(st[o0 + n_j : o0 + 2 * n_j])
                    wsg = list(st[o0 + 2 * n_j : o0 + 2 * n_j + n_p])
                    wsu = list(st[o0 + 2 * n_j + n_p : o0 + 2 * n_j + 2 * n_p])
                    ag, au, wr0, wr1, wsg, wsu = run_k_step(
                        step, ag, au, wr0, wr1, wsg, wsu, True
                    )
                    res_k = yield (ag + au + wr0 + wr1 + wsg + wsu)

                # Peeled final step (n_steps - 1, has_next=False -> 0 wasted prefetches)
                o0 = 2 * n_acc
                ag = list(res_k[0:n_acc])
                au = list(res_k[n_acc : 2 * n_acc])
                wr0 = list(res_k[o0 : o0 + n_j])
                wr1 = list(res_k[o0 + n_j : o0 + 2 * n_j])
                wsg = list(res_k[o0 + 2 * n_j : o0 + 2 * n_j + n_p])
                wsu = list(res_k[o0 + 2 * n_j + n_p : o0 + 2 * n_j + 2 * n_p])
                ag, au, _, _, _, _ = run_k_step(
                    i32(n_steps - 1), ag, au, wr0, wr1, wsg, wsu, False
                )

                # Prefetch NEXT slice's Step-0 X DMA + W1 prologue BEFORE epilogue
                if const_expr(sl_idx + 1 < len(g1_slices)):
                    wait_lgkm0()
                    gpu.barrier()
                    cur_wcb, cur_wsb, cur_wg0, cur_wsg0, cur_wg1, cur_wsu0 = (
                        _preload_slice_step0(
                            g1_slices[sl_idx + 1][0], g1_slices[sl_idx + 1][1]
                        )
                    )
                elif const_expr(h_xs_overlay):
                    # Ensure all 4 waves finished reading OFF_XS before final slice
                    # overlays its H8 block onto dead XS LDS.
                    wait_lgkm0()
                    gpu.barrier()

                # ---- Slice epilogue: activation + 1x32 MXFP4/MXFP8 requant -> OFF_H & OFF_HSS ----
                hss_wr_lane = (w * i32(16) + l16) * i32(4)
                if const_expr(is_fp8_h):
                    l16_m7 = l16 & i32(7)
                    hq_wr_base = [
                        l16 * i32(128)
                        + (((w * i32(2) + i32(jj)) ^ l16_m7) * i32(16))
                        + kgrp * i32(4)
                        for jj in range(2)
                    ]
                else:
                    hq_wr_base = (
                        l16 * i32(64)
                        + ((w ^ (l16.shrui(i32(1)) & i32(3))) * i32(16))
                        + kgrp * i32(2)
                    )

                for p in range_constexpr(n_p):
                    kb = kb_base + p
                    act_vals = []
                    ams = []
                    for g_i in range_constexpr(N_M_GROUPS):
                        g0_v = fx.Vector(ag[(2 * p) * N_M_GROUPS + g_i])
                        g1_v = fx.Vector(ag[(2 * p + 1) * N_M_GROUPS + g_i])
                        u0_v = fx.Vector(au[(2 * p) * N_M_GROUPS + g_i])
                        u1_v = fx.Vector(au[(2 * p + 1) * N_M_GROUPS + g_i])
                        gs_8 = [fx.Float32(g0_v[i_]) for i_ in range(4)] + [
                            fx.Float32(g1_v[i_]) for i_ in range(4)
                        ]
                        us_8 = [fx.Float32(u0_v[i_]) for i_ in range(4)] + [
                            fx.Float32(u1_v[i_]) for i_ in range(4)
                        ]
                        hv = _act_batch_fast(
                            gs_8,
                            us_8,
                            act=act,
                            swiglu_limit=swiglu_limit,
                            situ_beta=situ_beta,
                            situ_linear_beta=situ_linear_beta,
                        )
                        if const_expr(not is_fp8_h):
                            # Match two-stage bf16 intermediate rounding (critical for
                            # clamped SwiGLU values sitting at 55.9996 vs 56.0 = 3.5*16).
                            hv = [
                                fx.Float32(v).to(fx.BFloat16).to(fx.Float32) for v in hv
                            ]
                        act_vals.append(hv)
                        ams.append(amax(hv))

                    ams = _group32_amax_4(ams)

                    for g_i in range_constexpr(N_M_GROUPS):
                        e8, qscale = _safe_e8m0_from_amax(
                            ams[g_i], max_norm=448.0 if is_fp8_h else 6.0
                        )
                        if kgrp == i32(0):
                            hss_off = (
                                OFF_HSS
                                + ((g_i // 2) * sn8_d + (kb // 2)) * 256
                                + 2 * (kb % 2)
                                + (g_i % 2)
                            )
                            lds_st(L, i32(hss_off) + hss_wr_lane, fx.Int8(e8), align=1)

                        hv = act_vals[g_i]
                        if const_expr(is_fp8_h):
                            h_kb_off = (kb if h_res_lds else p) * 8192
                            for jj in range_constexpr(2):
                                pk32 = fp8x4_pack(hv[4 * jj : 4 * jj + 4], qscale)
                                lds_st(
                                    L,
                                    i32(OFF_H + h_kb_off + g_i * 2048) + hq_wr_base[jj],
                                    pk32,
                                    align=4,
                                )
                        else:
                            h_kb_off = (kb if h_res_lds else p) * 4096
                            for jj in range_constexpr(2):
                                pk16 = fx.Int16(
                                    fp4_pack(hv[4 * jj : 4 * jj + 4], qscale)
                                    & i32(0xFFFF)
                                )
                                lds_st(
                                    L,
                                    i32(OFF_H + h_kb_off + g_i * 1024 + jj * 8)
                                    + hq_wr_base,
                                    pk16,
                                    align=2,
                                )

                # Flush per-slice OFF_H when H is not resident across all slices
                if const_expr(not h_res_lds):
                    wait_lgkm0()
                    gpu.barrier()
                    if const_expr(is_fp8_h):
                        l16_m7 = l16 & i32(7)
                        rd_lo = (
                            w * i32(2048) + l16 * i32(128) + ((kgrp ^ l16_m7) * i32(16))
                        )
                        rd_hi = (
                            w * i32(2048)
                            + l16 * i32(128)
                            + (((i32(4) + kgrp) ^ l16_m7) * i32(16))
                        )
                        for p in range_constexpr(n_p):
                            kb = kb_base + p
                            v_lo = lds_ld(L, i32(OFF_H + p * 8192) + rd_lo, V4I, 16)
                            v_hi = lds_ld(L, i32(OFF_H + p * 8192) + rd_hi, V4I, 16)
                            soff_hq = uni(i32(kb * 8192) + w * i32(2048))
                            bst(v_lo, rhq_tile, v_l16b, soff_hq, AUX_SC1)
                            bst(v_hi, rhq_tile, v_l16b, soff_hq + i32(1024), AUX_SC1)
                    else:
                        rd_fp4 = (
                            w * i32(1024)
                            + l16 * i32(64)
                            + ((kgrp ^ (l16.shrui(i32(1)) & i32(3))) * i32(16))
                        )
                        for p in range_constexpr(n_p):
                            kb = kb_base + p
                            v_f4 = lds_ld(L, i32(OFF_H + p * 4096) + rd_fp4, V4I, 16)
                            soff_hq = uni(i32(kb * 4096) + w * i32(1024))
                            bst(v_f4, rhq_tile, v_l16b, soff_hq, AUX_SC1)

            # Publish OFF_H and OFF_HSS across all 4 waves, then flush global H / H_ss
            wait_lgkm0()
            gpu.barrier()

            if const_expr(h_res_lds):
                if const_expr(is_fp8_h):
                    l16_m7 = l16 & i32(7)
                    rd_lo = w * i32(2048) + l16 * i32(128) + ((kgrp ^ l16_m7) * i32(16))
                    rd_hi = (
                        w * i32(2048)
                        + l16 * i32(128)
                        + (((i32(4) + kgrp) ^ l16_m7) * i32(16))
                    )
                    for kb in range_constexpr(n_kb):
                        v_lo = lds_ld(L, i32(OFF_H + kb * 8192) + rd_lo, V4I, 16)
                        v_hi = lds_ld(L, i32(OFF_H + kb * 8192) + rd_hi, V4I, 16)
                        soff_hq = uni(i32(kb * 8192) + w * i32(2048))
                        bst(v_lo, rhq_tile, v_l16b, soff_hq, AUX_SC1)
                        bst(v_hi, rhq_tile, v_l16b, soff_hq + i32(1024), AUX_SC1)
                else:
                    rd_fp4 = (
                        w * i32(1024)
                        + l16 * i32(64)
                        + ((kgrp ^ (l16.shrui(i32(1)) & i32(3))) * i32(16))
                    )
                    for kb in range_constexpr(n_kb):
                        v_f4 = lds_ld(L, i32(OFF_H + kb * 4096) + rd_fp4, V4I, 16)
                        soff_hq = uni(i32(kb * 4096) + w * i32(1024))
                        bst(v_f4, rhq_tile, v_l16b, soff_hq, AUX_SC1)

            hss_v4_cnt = hss_tbytes // 16
            for r_i in range_constexpr(0, hss_v4_cnt, THREADS_PER_CTA):
                idx = tid + i32(r_i)
                if idx < i32(hss_v4_cnt):
                    vhss = lds_ld(L, i32(OFF_HSS) + idx * i32(16), V4I, 16)
                    bst(vhss, rhss_tile, idx * i32(16), 0, AUX_SC1)

            if const_expr(not h_res_lds):
                wait_vm(0)
                gpu.barrier()
                if const_expr(publish_hrdy):  # noqa: SIM102
                    if uni(tid.shrui(i32(6))) == i32(0):  # noqa: SIM102
                        if (tid & i32(63)) == i32(0):
                            g_st_agent_rel(
                                ctrl_ptr
                                + fx.Int64(
                                    (i32(ctrl_layout.hrdy_base) + tile) * i32(4)
                                ),
                                i32(1),
                            )

        return g1_tile

    g1_tile = make_g1_tile(w8=False)
    g1_tile_w8 = make_g1_tile(w8=True) if sh8 else None

    # ---- GEMM2 Window (BN=256/turn) + Coalesced P8 Relay + Tile-Batched 128-bit S8 ----

    def make_g2_tile_win(
        win_idx: int,
        col_off: int,
        d_win: int,
        h_from_lds: bool,
        publish_hrdy_deferred: bool = False,
        w8: bool = False,
    ):
        n_turns = d_win // G2_TURN_N
        n_t = 4  # 64 cols / wave
        n_q = 2  # 2 x 32-col scale groups / wave
        is_last_win = (col_off + d_win) >= model_dim
        p8_aux = AUX_SC1 if (is_last_win and not p8_last_win_nt) else AUX_SC1_NT
        h_ld_aux = AUX_SC1_NT if (not h_from_lds and is_last_win) else AUX_SC1
        s8_str = s8_row_stride(d_win)
        s8_pitch = lds_layout.s8_lds_pitch(d_win)
        use_lds_h = h_res_lds and (h_from_lds or is_fp8_h)
        stage_h8_lds = is_fp8_h and h_res_lds and (not h_from_lds)
        # Full-turn double-buffered W2 for n_kb <= 3 FP4 (768-cy prefetch shadow across 48 MFMAs)
        full_turn_w2 = (not w8) and (not is_fp8_h) and (n_kb <= 3)
        w2_k_row_b = inter_dim if w8 else (inter_dim // 2)
        w2_row16_b = 16 * w2_k_row_b
        w2_kb_b = 2048 if w8 else 1024
        w2_col_off_bytes = col_off * w2_k_row_b
        w2s_col_off_bytes = (col_off // MX_SCALE_GROUP) * sn8_d * 256
        w2_win_bytes = d_win * w2_k_row_b
        w2s_win_bytes = (d_win // MX_SCALE_GROUP) * sn8_d * 256
        w2_turn_bytes = G2_TURN_N * w2_k_row_b
        w2s_turn_bytes = (G2_TURN_N // MX_SCALE_GROUP) * sn8_d * 256

        @flyc.jit
        def g2_tile(
            L,
            tile,
            expert,
            tokens,
            w2_ptr,
            w2s_ptr,
            ids_ptr,
            rw_ptr,
            hq_ptr,
            hss_ptr,
            p8_ptr,
            s8_ptr,
            ctrl_ptr,
        ):
            tid = opaque_tid()
            lane = tid & i32(63)
            w = uni(tid.shrui(i32(6)))
            l16 = lane & i32(15)
            kgrp = lane.shrui(i32(4))
            v_l16b = lane * i32(16)
            v_l4b = lane * i32(4)

            if const_expr(not h_from_lds):
                gpu.barrier()

            # Initialize S8 padding if s8_str > d_win // 32 (only odd multiples of 256)
            if const_expr(is_p8):
                init_s8_pad(L, tid, d_win)

            rids = rsrc(ids_ptr)
            rrw = rsrc(rw_ptr)
            if const_expr(w8):
                rw2 = rsrc(
                    fx.Int64(w2_ptr) + fx.Int64(w2_col_off_bytes),
                    w2_win_bytes,
                )
                rws2 = rsrc(
                    fx.Int64(w2s_ptr) + fx.Int64(w2s_col_off_bytes),
                    w2s_win_bytes,
                )
            else:
                rw2 = rsrc(
                    fx.Int64(w2_ptr)
                    + fx.Int64(expert) * fx.Int64(w2_expert_bytes)
                    + fx.Int64(w2_col_off_bytes),
                    w2_win_bytes,
                )
                rws2 = rsrc(
                    fx.Int64(w2s_ptr)
                    + fx.Int64(expert) * fx.Int64(w2s_expert_bytes)
                    + fx.Int64(w2s_col_off_bytes),
                    w2s_win_bytes,
                )
            rhq_tile = rsrc(
                fx.Int64(hq_ptr) + fx.Int64(tile) * fx.Int64(hq_tbytes),
                hq_tbytes,
            )
            rhss_tile = rsrc(
                fx.Int64(hss_ptr) + fx.Int64(tile) * fx.Int64(hss_tbytes),
                hss_tbytes,
            )
            p_elem_bytes = 1 if is_p8 else 2
            rp8 = rsrc(p8_ptr, fx.Int64(tokens * topk) * fx.Int64(d_win * p_elem_bytes))
            if const_expr(is_p8):
                rs8 = rsrc(s8_ptr, fx.Int64(tokens * topk) * fx.Int64(s8_str))

            # ---- Load tile metadata: sorted_ids -> P8 voffsets, routing weights, H scales ----
            tile_id_base = tile * i32(TILE_M * 4)
            if const_expr(is_p8):
                merge_sid = i32(
                    bld(rids, tile_id_base + (w * i32(16) + l16) * i32(4), 0, T.i32)
                )
            else:
                # Each half-wave drains one route row at a time.
                rows_per_store = THREADS_PER_CTA // 32
                row0 = tid.shrui(i32(5))
                store_rows = []
                for rr in range_constexpr(TILE_M // rows_per_store):
                    row = row0 + i32(rr * rows_per_store)
                    sid = i32(bld(rids, tile_id_base + row * i32(4), 0, T.i32))
                    tok = sid & i32(0xFFFFFF)
                    route = tok * i32(topk) + sid.shrui(i32(24))
                    store_rows.append(
                        (tok < tokens).select(route * i32(d_win * 2), i32(DROP_OFF))
                    )

            # H scales: direct from LDS OFF_HSS when h_from_lds, else global h_ss
            hs_regs = []
            for rg in range_constexpr(2):
                row_hs = []
                for c in range_constexpr(sn8_d):
                    off_c = (rg * sn8_d + c) * 256
                    if const_expr(h_from_lds):
                        row_hs.append(lds_ld_i32(L, i32(OFF_HSS + off_c) + v_l4b))
                    else:
                        row_hs.append(
                            i32(bld(rhss_tile, v_l4b, i32(off_c), T.i32, h_ld_aux))
                        )
                hs_regs.append(row_hs)

            # H fragments (pinned in registers for FP4 n_kb <= 5; direct LDS for resident FP8/FP4)
            h_swz_off = l16 * i32(64) + (
                (kgrp ^ (l16.shrui(i32(1)) & i32(3))) * i32(16)
            )
            l16_m7 = l16 & i32(7)
            h8_swz_lo = l16 * i32(128) + ((kgrp ^ l16_m7) * i32(16))
            h8_swz_hi = l16 * i32(128) + (((i32(4) + kgrp) ^ l16_m7) * i32(16))

            # Stage full H8 from global h_q into OFF_H ONCE per tile in w1/w2 so all
            # turns read H8 from LDS instead of reloading 24-40 KiB/turn from global!
            if const_expr(stage_h8_lds):
                st_lo = w * i32(2048) + h8_swz_lo
                st_hi = w * i32(2048) + h8_swz_hi
                h8_lds_loads = []
                for kb_s in range_constexpr(n_kb):
                    soff_hq = uni(i32(kb_s * 8192) + w * i32(2048))
                    h8_lds_loads.append(
                        (
                            bld(rhq_tile, v_l16b, soff_hq, V4I, h_ld_aux),
                            bld(rhq_tile, v_l16b, soff_hq + i32(1024), V4I, h_ld_aux),
                        )
                    )
                for kb_s in range_constexpr(n_kb):
                    lds_st(
                        L,
                        i32(OFF_H + kb_s * 8192) + st_lo,
                        h8_lds_loads[kb_s][0],
                        align=16,
                    )
                    lds_st(
                        L,
                        i32(OFF_H + kb_s * 8192) + st_hi,
                        h8_lds_loads[kb_s][1],
                        align=16,
                    )
                wait_lgkm0()
                gpu.barrier()

            def ld_h_kb(kb_idx):
                if const_expr(is_fp8_h):
                    if const_expr(use_lds_h):
                        out = []
                        for gi in range_constexpr(N_M_GROUPS):
                            base = i32(OFF_H + kb_idx * 8192 + gi * 2048)
                            lo = lds_ld(L, base + h8_swz_lo, V4I, 16)
                            hi = lds_ld(L, base + h8_swz_hi, V4I, 16)
                            out.append(cat8(lo, hi))
                        return out
                    out = []
                    for gi in range_constexpr(N_M_GROUPS):
                        soff = i32(kb_idx * 8192 + gi * 2048)
                        lo = bld(rhq_tile, v_l16b, soff, V4I, h_ld_aux)
                        hi = bld(rhq_tile, v_l16b, soff + i32(1024), V4I, h_ld_aux)
                        out.append(cat8(lo, hi))
                    return out
                if const_expr(use_lds_h):
                    return [
                        lds_ld(
                            L,
                            i32(OFF_H + kb_idx * 4096 + gi * 1024) + h_swz_off,
                            V4I,
                            16,
                        )
                        for gi in range(N_M_GROUPS)
                    ]
                return [
                    fx.Vector(
                        bld(
                            rhq_tile,
                            v_l16b,
                            i32(kb_idx * 4096 + gi * 1024),
                            V4I,
                            h_ld_aux,
                        )
                    )
                    for gi in range(N_M_GROUPS)
                ]

            h_pinned = (
                [ld_h_kb(kb) for kb in range(n_kb)] if const_expr(pin_h_regs) else None
            )

            # W2 / W2_scale wave base offsets
            w2_wave_base = uni(w * i32(n_t * w2_row16_b))
            w2s_wave_base = uni(w * i32(n_q * sn8_d * 256))

            def ld_w2_part(turn_i32, kb_idx, tt, part=0):
                soff = uni(
                    w2_wave_base
                    + turn_i32 * i32(w2_turn_bytes)
                    + i32(tt * w2_row16_b + kb_idx * w2_kb_b + part * 1024)
                )
                return fx.Vector(bld(rw2, v_l16b, soff, V4I, AUX_NONE))

            def ld_w2_one(turn_i32, kb_idx, tt):
                if const_expr(w8):
                    return cat8(
                        ld_w2_part(turn_i32, kb_idx, tt, 0),
                        ld_w2_part(turn_i32, kb_idx, tt, 1),
                    )
                return ld_w2_part(turn_i32, kb_idx, tt, 0)

            def ld_ws2_one(turn_i32, c_idx, q_idx):
                soff = uni(
                    w2s_wave_base
                    + turn_i32 * i32(w2s_turn_bytes)
                    + i32((q_idx * sn8_d + c_idx) * 256)
                )
                return i32(bld(rws2, v_l4b, soff, T.i32, AUX_NONE))

            # Issue rw + Turn-0 W2/ws2 BEFORE draining deferred H/H_ss MALL stores so
            # Turn-0 weight prefetch + OFF_H LDS reads hide inside the MALL store drain!
            rocdl.sched_barrier(0)
            rw_vals = [
                fx.Float32(
                    bld(
                        rrw,
                        tile_id_base + (i32(gi * 16) + l16) * i32(4),
                        0,
                        T.f32,
                    )
                )
                for gi in range(N_M_GROUPS)
            ]
            if const_expr(full_turn_w2):
                w2_cur = [
                    ld_w2_one(i32(0), kb_i, tt)
                    for kb_i in range(n_kb)
                    for tt in range(n_t)
                ]
                ws2_cur = [
                    ld_ws2_one(i32(0), c_i, q_i)
                    for c_i in range(sn8_d)
                    for q_i in range(n_q)
                ]
                n_w2_pro = n_kb * n_t + sn8_d * n_q
            else:
                w2_cur = [ld_w2_one(i32(0), 0, tt) for tt in range(n_t)]
                ws2_cur = [ld_ws2_one(i32(0), 0, q_i) for q_i in range(n_q)]
                n_w2_pro = (2 if w8 else 1) * n_t + n_q
            h_cur = None if const_expr(pin_h_regs) else ld_h_kb(0)

            if const_expr(publish_hrdy_deferred):
                rocdl.sched_barrier(0)
                wait_vm(N_M_GROUPS + n_w2_pro)
                gpu.barrier()
                if uni(tid.shrui(i32(6))) == i32(0):  # noqa: SIM102
                    if (tid & i32(63)) == i32(0):
                        g_st_agent_rel(
                            ctrl_ptr
                            + fx.Int64((i32(ctrl_layout.hrdy_base) + tile) * i32(4)),
                            i32(1),
                        )

            # P8 global voffsets for the 4 merged row quads of this wave (via ds_bpermute)
            if const_expr(is_p8):
                m_tok = merge_sid & i32(0xFFFFFF)
                m_slot = merge_sid.shrui(i32(24))
                m_ok = fx.Uint32(m_tok) < fx.Uint32(tokens)
                m_row_off = m_ok.select(
                    (m_tok * i32(topk) + m_slot) * i32(d_win), i32(DROP_OFF)
                )
                v_p8_voff = []
                for m in range_constexpr(4):
                    src_lane_b = (i32(m * 4) + kgrp) * i32(4)
                    r_off = i32(rocdl.ds_bpermute(T.i32, src_lane_b, m_row_off))
                    v_p8_voff.append(r_off + l16 * i32(16))

            # Relay read/write & S8 write lane offsets
            if const_expr(relay_swizzle):
                rel_rd_swz = [
                    (w * i32(16) + i32(m * 4) + kgrp) * i32(RELAY_PITCH)
                    + ((l16 ^ (i32(m * 4) + kgrp)) * i32(16))
                    for m in range(4)
                ]
                rel_wr_swz = [
                    l16 * i32(RELAY_PITCH)
                    + (((w * i32(4) + i32(c_w)) ^ l16) * i32(16))
                    + kgrp * i32(4)
                    for c_w in range(4)
                ]
            else:
                rel_rd_off = (w * i32(16) + kgrp) * i32(RELAY_PITCH) + l16 * i32(16)
                rel_wr_off = l16 * i32(RELAY_PITCH) + w * i32(64) + kgrp * i32(4)

            def rel_rd_lds(m_idx: int, slot_off):
                if const_expr(relay_swizzle):
                    return i32(OFF_RELAY) + slot_off + rel_rd_swz[m_idx]
                return i32(OFF_RELAY + m_idx * 4 * RELAY_PITCH) + slot_off + rel_rd_off

            def rel_wr_lds(gi_idx: int, q_idx: int, jj_idx: int, slot_off):
                if const_expr(relay_swizzle):
                    return (
                        i32(OFF_RELAY + gi_idx * 16 * RELAY_PITCH)
                        + slot_off
                        + rel_wr_swz[2 * q_idx + jj_idx]
                    )
                return (
                    i32(
                        OFF_RELAY + gi_idx * 16 * RELAY_PITCH + 32 * q_idx + 16 * jj_idx
                    )
                    + slot_off
                    + rel_wr_off
                )

            s8_wr_base = i32(OFF_S8) + l16 * i32(s8_pitch) + w * i32(2)

            zero = fx.full(4, 0.0, fx.Float32)

            def run_turn(t_i32, w2_in, ws2_in, h_in, has_prev: bool, has_next: bool):
                rel_par = uni(t_i32 & i32(1))
                prev_rel_off = (i32(1) - rel_par) * i32(RELAY_SLOT)
                cur_rel_off = rel_par * i32(RELAY_SLOT)
                p8_prev_soff = uni((t_i32 - i32(1)) * i32(G2_TURN_N))

                y_acc = [zero] * (n_t * N_M_GROUPS)
                w2_c = list(w2_in)
                ws2_c = list(ws2_in)
                h_c = h_in

                if const_expr(full_turn_w2):
                    # Full-turn double-buffered W2 (n_kb <= 3 FP4): ONE wait_vm per whole
                    # turn (~768 cy prefetch shadow); pace next turn's W2+ws2 across gi=0..1,
                    # then merge-store previous turn's 4 P8 quads in gi=2..3 (2 at a time!).
                    rocdl.sched_barrier(0)
                    wait_vm(4 if has_prev and is_p8 else 0)
                    th_ft = []
                    if const_expr(has_next):
                        nxt_t = t_i32 + i32(1)
                        for c_i in range_constexpr(sn8_d):
                            for q_i in range_constexpr(n_q):
                                th_ft.append(
                                    lambda c_=c_i, q_=q_i, nt=nxt_t: ld_ws2_one(
                                        nt, c_, q_
                                    )
                                )
                        for kb_i in range_constexpr(n_kb):
                            for tt in range_constexpr(n_t):
                                th_ft.append(
                                    lambda kb_=kb_i, tt_=tt, nt=nxt_t: ld_w2_one(
                                        nt, kb_, tt_
                                    )
                                )
                    n_ft = len(th_ft)
                    out_ft = [None] * n_ft
                    pace_ft = (
                        2 * n_kb * n_t
                    )  # gi=0..1 -> 24 MFMAs for 16 loads (0.67/MFMA)
                    m_idx = 0
                    for gi in range_constexpr(N_M_GROUPS):
                        st_pair = None
                        if const_expr(has_prev and is_p8 and gi >= 2):
                            m_lo = (gi - 2) * 2
                            st_pair = [
                                lds_ld(
                                    L,
                                    rel_rd_lds(m_lo + dm, prev_rel_off),
                                    V4I,
                                    16,
                                )
                                for dm in range(2)
                            ]
                        for kb in range_constexpr(n_kb):
                            osb = (kb % 2) * 2 + (gi % 2)
                            hs_g = hs_regs[gi // 2][kb // 2]
                            h_gi = h_pinned[kb][gi]
                            for tt in range_constexpr(n_t):
                                osa = (kb % 2) * 2 + (tt % 2)
                                idx = tt * N_M_GROUPS + gi
                                y_acc[idx] = mfma(
                                    w2_c[kb * n_t + tt],
                                    h_gi,
                                    y_acc[idx],
                                    ws2_c[(kb // 2) * n_q + (tt // 2)],
                                    hs_g,
                                    b8=False,
                                    opa=osa,
                                    opb=osb,
                                )
                                if const_expr(n_ft > 0 and gi < 2):
                                    rocdl.sched_mfma(1)
                                    s_lo = (m_idx * n_ft) // pace_ft
                                    s_hi = ((m_idx + 1) * n_ft) // pace_ft
                                    if const_expr(s_hi > s_lo):
                                        for s_i in range_constexpr(s_lo, s_hi):
                                            out_ft[s_i] = th_ft[s_i]()
                                            rocdl.sched_vmem(1)
                                m_idx += 1
                        if const_expr(has_prev and is_p8 and gi >= 2):
                            m_lo = (gi - 2) * 2
                            wait_lgkm0()
                            for dm in range_constexpr(2):
                                bst(
                                    st_pair[dm],
                                    rp8,
                                    v_p8_voff[m_lo + dm],
                                    p8_prev_soff,
                                    p8_aux,
                                )
                    if const_expr(has_next):
                        n_ws_ft = sn8_d * n_q
                        ws2_c = out_ft[0:n_ws_ft]
                        w2_c = out_ft[n_ws_ft : n_ws_ft + n_kb * n_t]
                else:
                    for kb in range_constexpr(n_kb):
                        # Wait for current kb's W2/H (leaving previous turn's 4 P8 stores in flight on kb==1)
                        rocdl.sched_barrier(0)
                        wait_vm(4 if (kb == 1 and has_prev and is_p8) else 0)

                        # Build next kb (or next turn's kb=0) load thunks
                        has_nxt_kb = (kb + 1 < n_kb) or has_next
                        if const_expr(kb + 1 < n_kb):
                            nxt_t = t_i32
                            nxt_kb = kb + 1
                            nxt_loads_ws = ((kb + 1) % 2) == 0
                        elif const_expr(has_next):
                            nxt_t = t_i32 + i32(1)
                            nxt_kb = 0
                            nxt_loads_ws = True
                        else:
                            nxt_t = t_i32
                            nxt_kb = 0
                            nxt_loads_ws = False

                        th_v = []
                        if const_expr(has_nxt_kb):
                            if const_expr(nxt_loads_ws):
                                for q_i in range_constexpr(n_q):
                                    th_v.append(
                                        lambda q_=q_i, nt=nxt_t, c_=nxt_kb // 2: ld_ws2_one(
                                            nt, c_, q_
                                        )
                                    )
                            for tt in range_constexpr(n_t):
                                if const_expr(w8):
                                    th_v.append(
                                        lambda tt_=tt, nt=nxt_t, nkb=nxt_kb: ld_w2_part(
                                            nt, nkb, tt_, 0
                                        )
                                    )
                                    th_v.append(
                                        lambda tt_=tt, nt=nxt_t, nkb=nxt_kb: ld_w2_part(
                                            nt, nkb, tt_, 1
                                        )
                                    )
                                else:
                                    th_v.append(
                                        lambda tt_=tt, nt=nxt_t, nkb=nxt_kb: ld_w2_part(
                                            nt, nkb, tt_, 0
                                        )
                                    )
                            if const_expr(not pin_h_regs and not use_lds_h):
                                if const_expr(is_fp8_h):
                                    for gi in range_constexpr(N_M_GROUPS):
                                        for part in range_constexpr(2):
                                            th_v.append(
                                                lambda gi_=gi, p_=part, nkb=nxt_kb: bld(
                                                    rhq_tile,
                                                    v_l16b,
                                                    i32(
                                                        nkb * 8192
                                                        + gi_ * 2048
                                                        + p_ * 1024
                                                    ),
                                                    V4I,
                                                    h_ld_aux,
                                                )
                                            )
                                else:
                                    for gi in range_constexpr(N_M_GROUPS):
                                        th_v.append(
                                            lambda gi_=gi, nkb=nxt_kb: fx.Vector(
                                                bld(
                                                    rhq_tile,
                                                    v_l16b,
                                                    i32(nkb * 4096 + gi_ * 1024),
                                                    V4I,
                                                    h_ld_aux,
                                                )
                                            )
                                        )

                        n_v = len(th_v)
                        out_v = [None] * n_v
                        pace_span = N_M_GROUPS * n_t
                        m_idx = 0
                        st_frags = None
                        h_use = h_pinned[kb] if const_expr(pin_h_regs) else h_c

                        for gi in range_constexpr(N_M_GROUPS):
                            if const_expr(kb == 0 and has_prev and is_p8 and gi == 3):
                                st_frags = [
                                    lds_ld(
                                        L,
                                        rel_rd_lds(m, prev_rel_off),
                                        V4I,
                                        16,
                                    )
                                    for m in range(4)
                                ]
                            osb = (kb % 2) * 2 + (gi % 2)
                            hs_g = hs_regs[gi // 2][kb // 2]
                            for tt in range_constexpr(n_t):
                                osa = (kb % 2) * 2 + (tt % 2)
                                idx = tt * N_M_GROUPS + gi
                                y_acc[idx] = mfma(
                                    w2_c[tt],
                                    h_use[gi],
                                    y_acc[idx],
                                    ws2_c[tt // 2],
                                    hs_g,
                                    b8=is_fp8_h,
                                    opa=osa,
                                    opb=osb,
                                    a8=w8,
                                )
                                if const_expr(n_v > 0):
                                    rocdl.sched_mfma(1)
                                    s_lo = (m_idx * n_v) // pace_span
                                    s_hi = ((m_idx + 1) * n_v) // pace_span
                                    if const_expr(s_hi > s_lo):
                                        for s_i in range_constexpr(s_lo, s_hi):
                                            out_v[s_i] = th_v[s_i]()
                                            rocdl.sched_vmem(1)
                                m_idx += 1

                            if const_expr(kb == 0 and has_prev and is_p8 and gi == 3):
                                wait_lgkm0()
                                for m in range_constexpr(4):
                                    bst(
                                        st_frags[m],
                                        rp8,
                                        v_p8_voff[m],
                                        p8_prev_soff,
                                        p8_aux,
                                    )

                        if const_expr(has_nxt_kb):
                            o_v = 0
                            if const_expr(nxt_loads_ws):
                                ws2_c = out_v[0:n_q]
                                o_v = n_q
                            if const_expr(w8):
                                w2_c = [
                                    cat8(out_v[o_v + 2 * tt], out_v[o_v + 2 * tt + 1])
                                    for tt in range(n_t)
                                ]
                                o_v += 2 * n_t
                            else:
                                w2_c = out_v[o_v : o_v + n_t]
                                o_v += n_t
                            if const_expr(not pin_h_regs):
                                if const_expr(use_lds_h):
                                    h_c = ld_h_kb(nxt_kb)
                                elif const_expr(is_fp8_h):
                                    h_c = [
                                        cat8(
                                            out_v[o_v + 2 * gi],
                                            out_v[o_v + 2 * gi + 1],
                                        )
                                        for gi in range(N_M_GROUPS)
                                    ]
                                else:
                                    h_c = out_v[o_v : o_v + N_M_GROUPS]

                if const_expr(is_p8):
                    # ---- Turn epilogue: routing-weight multiply + 1x32 MXFP8 quant -> Relay & S8 ----
                    s8_t_off = s8_wr_base + t_i32 * i32(8)
                    for q_i in range_constexpr(n_q):
                        scaled_q = []
                        ams = []
                        for gi in range_constexpr(N_M_GROUPS):
                            rw_g = rw_vals[gi]
                            v0 = fx.Vector(y_acc[(2 * q_i) * N_M_GROUPS + gi])
                            v1 = fx.Vector(y_acc[(2 * q_i + 1) * N_M_GROUPS + gi])
                            f8 = [fx.Float32(v0[i_]) * rw_g for i_ in range(4)] + [
                                fx.Float32(v1[i_]) * rw_g for i_ in range(4)
                            ]
                            scaled_q.append(f8)
                            ams.append(amax(f8))

                        ams = _group32_amax_4(ams)

                        for gi in range_constexpr(N_M_GROUPS):
                            e8, qscale = _safe_e8m0_from_amax(ams[gi], max_norm=448.0)
                            if kgrp == i32(0):
                                lds_st(
                                    L,
                                    s8_t_off + i32(gi * 16 * s8_pitch + q_i),
                                    fx.Int8(e8),
                                    align=1,
                                )
                            f8 = scaled_q[gi]
                            for jj in range_constexpr(2):
                                pk32 = fp8x4_pack(f8[4 * jj : 4 * jj + 4], qscale)
                                lds_st(
                                    L,
                                    rel_wr_lds(gi, q_i, jj, cur_rel_off),
                                    pk32,
                                    align=4,
                                )

                    wait_lgkm0()
                    gpu.barrier()
                else:
                    # Coalesce BF16 stores by using both MXFP8 relay slots for a
                    # single 64x256 BF16 turn. XOR 16-byte column groups by row.
                    relay_row_bytes = G2_TURN_N * 2
                    for gi in range_constexpr(N_M_GROUPS):
                        row = i32(gi * 16) + l16
                        rw = rw_vals[gi]
                        for tt in range_constexpr(n_t):
                            a = fx.Vector(y_acc[tt * N_M_GROUPS + gi])
                            values = [fx.Float32(a[j]) * rw for j in range(4)]
                            packed = fx.Vector.from_elements(
                                [
                                    pack_bf16x2(values[0], values[1]),
                                    pack_bf16x2(values[2], values[3]),
                                ],
                                fx.Int32,
                            )
                            group = w * i32(8) + i32(tt * 2) + kgrp.shrui(i32(1))
                            swizzled = group ^ l16
                            addr = (
                                i32(OFF_RELAY)
                                + row * i32(relay_row_bytes)
                                + swizzled * i32(16)
                                + (kgrp & i32(1)) * i32(8)
                            )
                            lds_st(L, addr, packed, align=8)
                    wait_lgkm0()
                    gpu.barrier()

                    col_vec = tid & i32(31)
                    row0 = tid.shrui(i32(5))
                    col_bytes = t_i32 * i32(relay_row_bytes) + col_vec * i32(16)
                    for rr in range_constexpr(TILE_M // rows_per_store):
                        row = row0 + i32(rr * rows_per_store)
                        addr = (
                            i32(OFF_RELAY)
                            + row * i32(relay_row_bytes)
                            + (col_vec ^ (row & i32(15))) * i32(16)
                        )
                        packed = lds_ld(L, addr, V4I, 16)
                        bst(packed, rp8, store_rows[rr] + col_bytes, 0, p8_aux)
                    wait_lgkm0()
                    gpu.barrier()
                return w2_c, ws2_c, h_c

            # Turn 0 (has_prev=False)
            if const_expr(n_turns == 1):
                run_turn(i32(0), w2_cur, ws2_cur, h_cur, False, False)
            else:
                w2_cur, ws2_cur, h_cur = run_turn(
                    i32(0), w2_cur, ws2_cur, h_cur, False, True
                )
                if const_expr(n_turns > 2):
                    n_w2_s = len(w2_cur)
                    n_ws2_s = len(ws2_cur)
                    init_t = (
                        list(w2_cur)
                        + list(ws2_cur)
                        + ([] if const_expr(pin_h_regs) else list(h_cur))
                    )
                    for t_, st_t in range(
                        i32(1), i32(n_turns - 1), i32(1), init=init_t
                    ):
                        t_i = i32(t_)
                        w2_s = list(st_t[0:n_w2_s])
                        ws2_s = list(st_t[n_w2_s : n_w2_s + n_ws2_s])
                        h_s = (
                            None
                            if const_expr(pin_h_regs)
                            else list(
                                st_t[n_w2_s + n_ws2_s : n_w2_s + n_ws2_s + N_M_GROUPS]
                            )
                        )
                        w2_s, ws2_s, h_s = run_turn(t_i, w2_s, ws2_s, h_s, True, True)
                        res_t = yield (
                            list(w2_s)
                            + list(ws2_s)
                            + ([] if const_expr(pin_h_regs) else list(h_s))
                        )
                    w2_cur = list(res_t[0:n_w2_s])
                    ws2_cur = list(res_t[n_w2_s : n_w2_s + n_ws2_s])
                    h_cur = (
                        None
                        if const_expr(pin_h_regs)
                        else list(
                            res_t[n_w2_s + n_ws2_s : n_w2_s + n_ws2_s + N_M_GROUPS]
                        )
                    )
                # Final turn (n_turns - 1, has_next=False)
                run_turn(i32(n_turns - 1), w2_cur, ws2_cur, h_cur, True, False)

            # ---- Final turn P8 merge stores + tile-batched 128-bit S8 stores ----
            wait_vm(0)
            if const_expr(is_p8):
                fin_rel_off = i32(((n_turns - 1) & 1) * RELAY_SLOT)
                fin_p8_soff = i32((n_turns - 1) * G2_TURN_N)
                fin_st = [
                    lds_ld(
                        L,
                        rel_rd_lds(m, fin_rel_off),
                        V4I,
                        16,
                    )
                    for m in range(4)
                ]

                lanes_per_row = s8_str // 16
                rows_per_iter = min(TILE_M, THREADS_PER_CTA // lanes_per_row)
                n_s8_iters = ceildiv(TILE_M, rows_per_iter)
                s8_r0 = tid // i32(lanes_per_row)
                s8_c16 = tid - s8_r0 * i32(lanes_per_row)

                # Prefetch S8 sorted_ids & OFF_S8 128-bit vectors before issuing final P8 stores
                s8_sids = []
                s8_vecs = []
                for it_s in range_constexpr(n_s8_iters):
                    r_raw = s8_r0 + i32(it_s * rows_per_iter)
                    r_cl = fx.min(r_raw, i32(TILE_M - 1))
                    s8_sids.append(
                        i32(bld(rids, tile_id_base + r_cl * i32(4), 0, T.i32))
                    )
                    s8_vecs.append(
                        lds_ld(
                            L,
                            i32(OFF_S8) + r_cl * i32(s8_pitch) + s8_c16 * i32(16),
                            V4I,
                            4,  # The S8 LDS row pitch adds a dword to the aligned row size.
                        )
                    )

                wait_lgkm0()
                for m in range_constexpr(4):
                    bst(fin_st[m], rp8, v_p8_voff[m], fin_p8_soff, p8_aux)

                # Wait only for sorted_ids loads while leaving final 4 P8 stores in flight
                wait_vm(4)
                for it_s in range_constexpr(n_s8_iters):
                    rem_rows = min(rows_per_iter, TILE_M - it_s * rows_per_iter)
                    iter_active = rem_rows * lanes_per_row
                    sid_s = s8_sids[it_s]
                    tok_s = sid_s & i32(0xFFFFFF)
                    slot_s = sid_s.shrui(i32(24))
                    ok_s = (fx.Uint32(tok_s) < fx.Uint32(tokens)) & (
                        tid < i32(iter_active)
                    )
                    voff_s = ok_s.select(
                        (tok_s * i32(topk) + slot_s) * i32(s8_str) + s8_c16 * i32(16),
                        i32(DROP_OFF),
                    )
                    bst(s8_vecs[it_s], rs8, voff_s, 0, p8_aux)

            gpu.barrier()

        return g2_tile

    # Build one specialized G2 window emitter per window (win 0 consumes LDS H when resident)
    g2_wins = []
    g2_wins_w8 = [] if sh8 else None
    col_cursor = 0
    for w_idx, w_width in enumerate(windows):
        g2_wins.append(
            make_g2_tile_win(
                w_idx,
                col_cursor,
                w_width,
                h_from_lds=(w_idx == 0),
                publish_hrdy_deferred=(w_idx == 0 and h_res_lds and len(windows) > 1),
                w8=False,
            )
        )
        if sh8:
            g2_wins_w8.append(
                make_g2_tile_win(
                    w_idx,
                    col_cursor,
                    w_width,
                    h_from_lds=(w_idx == 0),
                    publish_hrdy_deferred=(
                        w_idx == 0 and h_res_lds and len(windows) > 1
                    ),
                    w8=True,
                )
            )
        col_cursor += w_width

    return {
        "claim_xcd_tile": claim_xcd_tile,
        "wait_tile_hrdy": wait_tile_hrdy,
        "g1_tile": g1_tile,
        "g2_wins": tuple(g2_wins),
        "g1_tile_w8": g1_tile_w8,
        "g2_wins_w8": tuple(g2_wins_w8) if sh8 else None,
    }


# ---- Standalone 1-GPU / single-rank persistent occ=2 compute kernel ----


@functools.cache
def compile_bigm_v2_compute(
    *,
    model_dim: int,
    inter_dim: int,
    topk: int,
    windows: tuple[int, ...] | None = None,
    a_dtype: str = "fp8",
    h_dtype: str = "fp4",
    p_dtype: str = "fp8",
    act: str = "silu",
    swiglu_limit: float | None = None,
    situ_beta: float = 1.0,
    situ_linear_beta: float = 1.0,
    max_tiles: int = 32768,
    grid: int = DEFAULT_GRID_OCC2,
    grid_sync_p1: bool = False,
    p8_last_win_nt: bool = False,
    dev: int = 0,
):
    """Compile the standalone persistent ``2 CTAs x 4w/CU`` (``512 x 256``) G1 + windowed G2 kernel.

    Runs:
    - Phase 1 (all CTAs, per-XCD contiguous cursor + ring stealing):
      ``G1 -> MFMA-native H/H_ss MALL flush -> HRDY release -> G2(win 0)``.
    - Optional 512-CTA grid barrier (``grid_sync_p1=True`` hardware-proves simultaneous
      ``occ=2`` residency across all 256 CUs).
    - Phase 2 (all CTAs, per-XCD cursor + ring stealing + per-tile ``HRDY`` acquire):
      ``G2(win 1) -> ... -> G2(win W-1)``.
    """
    del dev  # cache-keyed per device index for device-bound FlyDSL modules
    wins = (
        default_d_windows(model_dim)
        if windows is None
        else tuple(int(w) for w in windows)
    )
    lds_layout = BigMV2LdsLayout(
        model_dim=model_dim,
        inter_dim=inter_dim,
        max_d_win=max(wins),
        a_dtype=a_dtype,
        h_dtype=h_dtype,
    )
    ctrl_layout = BigMV2CtrlLayout(num_windows=len(wins), max_tiles=max_tiles)
    prods = build_bigm_v2_producers(
        model_dim=model_dim,
        inter_dim=inter_dim,
        topk=topk,
        windows=wins,
        a_dtype=a_dtype,
        h_dtype=h_dtype,
        act=act,
        p_dtype=p_dtype,
        swiglu_limit=swiglu_limit,
        situ_beta=situ_beta,
        situ_linear_beta=situ_linear_beta,
        ctrl_layout=ctrl_layout,
        lds_layout=lds_layout,
        p8_last_win_nt=p8_last_win_nt,
    )
    claim_xcd_tile = prods["claim_xcd_tile"]
    wait_tile_hrdy = prods["wait_tile_hrdy"]
    g1_tile = prods["g1_tile"]
    g2_wins = prods["g2_wins"]
    n_wins = len(wins)

    Shared = fx.struct(
        type(
            "Shared",
            (),
            {
                "__annotations__": {
                    "raw": fx.Array[fx.Uint8, lds_layout.total_bytes, 16]
                }
            },
        )
    )

    win_s = "x".join(str(w) for w in wins)
    lim_s = "inf" if swiglu_limit is None else _fb(swiglu_limit)
    situ_s = f"_b{_fb(situ_beta)}_{_fb(situ_linear_beta)}" if act == "situv2" else ""
    kname = (
        f"bigm_v2_compute_d{model_dim}_i{inter_dim}_k{topk}_w{win_s}"
        f"_{a_dtype}_{h_dtype}_{p_dtype}_{act}_{lim_s}{situ_s}"
        f"_g{grid}{'_gs' if grid_sync_p1 else ''}_{_src_digest()}"
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS_PER_CTA, 1, 1])
    def kernel(
        x_q: fx.Int64,
        x_scale: fx.Int64,
        w1: fx.Int64,
        w1_scale: fx.Int64,
        w2: fx.Int64,
        w2_scale: fx.Int64,
        sorted_ids: fx.Int64,
        sorted_weights: fx.Int64,
        sorted_expert_ids: fx.Int64,
        num_valid_ids: fx.Int64,
        h_q: fx.Int64,
        h_ss: fx.Int64,
        p8_ptrs: fx.Int64,
        s8_ptrs: fx.Int64,
        ctrl: fx.Int64,
        tokens: fx.Int32,
    ):
        st = fx.SharedAllocator().allocate(Shared).peek()
        L = fx.Int32(fx.ptrtoint(st.raw.ptr))
        tid0 = i32(gpu.thread_id("x"))

        # Park pointer arguments in LDS once at kernel entry so SGPRs stay dead across phases
        OFF_ARGS = lds_layout.off_args
        if tid0 == i32(0):
            _lds_st_i64(L, OFF_ARGS + 0 * 8, x_q)
            _lds_st_i64(L, OFF_ARGS + 1 * 8, x_scale)
            _lds_st_i64(L, OFF_ARGS + 2 * 8, w1)
            _lds_st_i64(L, OFF_ARGS + 3 * 8, w1_scale)
            _lds_st_i64(L, OFF_ARGS + 4 * 8, w2)
            _lds_st_i64(L, OFF_ARGS + 5 * 8, w2_scale)
            _lds_st_i64(L, OFF_ARGS + 6 * 8, sorted_ids)
            _lds_st_i64(L, OFF_ARGS + 7 * 8, sorted_weights)
            _lds_st_i64(L, OFF_ARGS + 8 * 8, sorted_expert_ids)
            _lds_st_i64(L, OFF_ARGS + 9 * 8, h_q)
            _lds_st_i64(L, OFF_ARGS + 10 * 8, h_ss)
            _lds_st_i64(L, OFF_ARGS + 11 * 8, p8_ptrs)
            _lds_st_i64(L, OFF_ARGS + 12 * 8, s8_ptrs)
            _lds_st_i64(L, OFF_ARGS + 13 * 8, ctrl)
            lds_st(L, OFF_ARGS + 14 * 8, tokens)
            lds_st(
                L,
                OFF_ARGS + 14 * 8 + 4,
                (i32(bld(rsrc(num_valid_ids), 0, 0, T.i32)) + i32(TILE_M - 1)).shrui(
                    i32(6)
                ),
            )
            lds_st(L, OFF_ARGS + 15 * 8, hw_xcc_id() & i32(7))
        wait_lgkm0()
        gpu.barrier()

        def arg_p64(idx: int) -> fx.Int64:
            return _lds_ld_i64(L, OFF_ARGS + idx * 8)

        def arg_tokens() -> fx.Int32:
            return uni(lds_ld_i32(L, OFF_ARGS + 14 * 8))

        def arg_ntiles() -> fx.Int32:
            return uni(lds_ld_i32(L, OFF_ARGS + 14 * 8 + 4))

        def arg_xcd() -> fx.Int32:
            return uni(lds_ld_i32(L, OFF_ARGS + 15 * 8))

        def load_win_ptr(tbl_idx: int, win_idx: int) -> fx.Int64:
            tbl = rsrc(arg_p64(tbl_idx), n_wins * 8)
            lo = i32(bld(tbl, i32(win_idx * 8), 0, T.i32))
            hi = i32(bld(tbl, i32(win_idx * 8 + 4), 0, T.i32))
            return uni64(
                (fx.Int64(hi) << fx.Int64(32)) | (fx.Int64(lo) & fx.Int64(0xFFFFFFFF))
            )

        def cache_win_ptrs(win_idx: int) -> None:
            t_c = opaque_tid()
            if uni(t_c.shrui(i32(6))) == i32(0):
                if (t_c & i32(63)) == i32(0):
                    _lds_st_i64(L, OFF_ARGS + 16 * 8, load_win_ptr(11, win_idx))
                    _lds_st_i64(L, OFF_ARGS + 17 * 8, load_win_ptr(12, win_idx))
                wait_lgkm0()
            gpu.barrier()

        # ---- Phase 1: G1 + G2(win 0) ----
        cache_win_ptrs(0)
        cur_xcd = arg_xcd()
        xcd_left = i32(XCD_COUNT)
        p1_done = i32(0)
        p1_active = i32(1)
        while p1_active != i32(0):
            tile, cur_xcd, xcd_left = claim_xcd_tile(
                L,
                opaque_tid(),
                arg_p64(13),
                ctrl_layout.p1_cur_base,
                arg_ntiles(),
                cur_xcd,
                xcd_left,
            )
            if tile < i32(0):
                p1_active = i32(0)
            else:
                expert = uni(i32(bld(rsrc(arg_p64(8)), tile * i32(4), 0, T.i32)))
                g1_tile(
                    L,
                    tile,
                    expert,
                    arg_tokens(),
                    arg_p64(0),
                    arg_p64(1),
                    arg_p64(2),
                    arg_p64(3),
                    arg_p64(6),
                    arg_p64(9),
                    arg_p64(10),
                    arg_p64(13),
                    n_wins > 1,
                )
                g2_wins[0](
                    L,
                    tile,
                    expert,
                    arg_tokens(),
                    arg_p64(4),
                    arg_p64(5),
                    arg_p64(6),
                    arg_p64(7),
                    arg_p64(9),
                    arg_p64(10),
                    arg_p64(16),
                    arg_p64(17),
                    arg_p64(13),
                )
                p1_done = p1_done + i32(1)

        wait_vm(0)
        gpu.barrier()
        tid_p1e = opaque_tid()
        if uni(tid_p1e.shrui(i32(6))) == i32(0):  # noqa: SIM102
            if (tid_p1e & i32(63)) == i32(0):
                c_p = arg_p64(13)
                if p1_done > i32(0):
                    g_add_agent(c_p + fx.Int64(ctrl_layout.win_ready_base * 4), p1_done)
                g_add_agent(c_p + fx.Int64(ctrl_layout.p1_wgs_done * 4), i32(1))

        # Optional 512-CTA full-grid sync (hardware-proves occ=2 simultaneous residency)
        if const_expr(grid_sync_p1):
            if uni(tid_p1e.shrui(i32(6))) == i32(0):  # noqa: SIM102
                if (tid_p1e & i32(63)) == i32(0):
                    c_p = arg_p64(13)
                    done_addr = c_p + fx.Int64(ctrl_layout.p1_wgs_done * 4)
                    cur_wgs = g_ld_agent_acq(done_addr)
                    t0 = now()
                    while (cur_wgs < i32(grid)) & alive(t0):
                        rocdl.s_sleep(1)
                        cur_wgs = g_ld_agent_acq(done_addr)
                    if cur_wgs < i32(grid):
                        g_or_agent(
                            c_p + fx.Int64(ctrl_layout.err * 4),
                            i32(ERR_GRID_SYNC_TIMEOUT),
                        )
            gpu.barrier()

        # ---- Phase 2: G2(win 1 .. W-1) ----
        for w_idx in range_constexpr(1, n_wins):
            cache_win_ptrs(w_idx)
            cur_xcd = arg_xcd()
            xcd_left = i32(XCD_COUNT)
            w_done = i32(0)
            w_active = i32(1)
            while w_active != i32(0):
                tile, cur_xcd, xcd_left = claim_xcd_tile(
                    L,
                    opaque_tid(),
                    arg_p64(13),
                    ctrl_layout.g2_cur_base(w_idx),
                    arg_ntiles(),
                    cur_xcd,
                    xcd_left,
                )
                if tile < i32(0):
                    w_active = i32(0)
                else:
                    if const_expr(not grid_sync_p1):
                        wait_tile_hrdy(opaque_tid(), arg_p64(13), tile)
                    expert = uni(i32(bld(rsrc(arg_p64(8)), tile * i32(4), 0, T.i32)))
                    g2_wins[w_idx](
                        L,
                        tile,
                        expert,
                        arg_tokens(),
                        arg_p64(4),
                        arg_p64(5),
                        arg_p64(6),
                        arg_p64(7),
                        arg_p64(9),
                        arg_p64(10),
                        arg_p64(16),
                        arg_p64(17),
                        arg_p64(13),
                    )
                    w_done = w_done + i32(1)
            wait_vm(0)
            gpu.barrier()
            tid_we = opaque_tid()
            if uni(tid_we.shrui(i32(6))) == i32(0):  # noqa: SIM102
                if (tid_we & i32(63)) == i32(0):  # noqa: SIM102
                    if w_done > i32(0):
                        g_add_agent(
                            arg_p64(13)
                            + fx.Int64((ctrl_layout.win_ready_base + w_idx) * 4),
                            w_done,
                        )

    @flyc.jit
    def launch(
        x_q: fx.Int64,
        x_scale: fx.Int64,
        w1: fx.Int64,
        w1_scale: fx.Int64,
        w2: fx.Int64,
        w2_scale: fx.Int64,
        sorted_ids: fx.Int64,
        sorted_weights: fx.Int64,
        sorted_expert_ids: fx.Int64,
        num_valid_ids: fx.Int64,
        h_q: fx.Int64,
        h_ss: fx.Int64,
        p8_ptrs: fx.Int64,
        s8_ptrs: fx.Int64,
        ctrl: fx.Int64,
        tokens: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            x_q,
            x_scale,
            w1,
            w1_scale,
            w2,
            w2_scale,
            sorted_ids,
            sorted_weights,
            sorted_expert_ids,
            num_valid_ids,
            h_q,
            h_ss,
            p8_ptrs,
            s8_ptrs,
            ctrl,
            tokens,
        ).launch(grid=(grid, 1, 1), block=(THREADS_PER_CTA, 1, 1), stream=stream)

    launch.compile_hints["waves_per_eu"] = 2
    return launch, lds_layout, ctrl_layout
