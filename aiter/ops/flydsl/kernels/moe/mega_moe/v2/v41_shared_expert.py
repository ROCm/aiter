# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""DeepSeek-V4.1-Flash and MiniMax-M3.1 shared expert on the ring GEMM cores (``shared_in``).

The shared expert keeps the checkpoint's MXFP8 weights (E4M3 in the (16, 16) preshuffle,
32x32-block E8M0 scales) and is computed apart from the MXFP4 routed experts. For V4.1-Flash its
tiles here give the bits of the dense launches the model runs otherwise:

  GEMM1  x [rows, model_dim] MXFP8 (row-major 1x32 E8M0) x ``[gate | up]`` [2 inter, model_dim]
         -> gate / up rounded to BF16 -> clamped SiLU-mul (BF16) -> group-32 MXFP8, written in the
         fragment order the GEMM2 ring copies.
  GEMM2  that activation x down [model_dim, inter] -> BF16 rows.

Both run ``gemm_ring._Ring`` (``kt`` 128-K steps, the weights as the scaled MFMA's operand A,
zero-initialized accumulators, K ascending: the order of the dense group-32 MXFP8 kernels). A
split-K N dense GEMM (N in SHARED_KSPLITS) is reproduced as ``((0 + p0) + p1) + ...`` over its N
K-contiguous slices. The activation arithmetic is that of
``silu_mul_mxfp8`` (gate / up rounded to BF16, the clamp, ``1 / (1 + exp(-x))`` as the device
library expands it, group amax floored at 1e-10, E8M0 = ceil_pow2(amax / 448)), which the dense
``silu_and_mul`` + group-32 quant give bit for bit; it runs with FP32 denormals flushed, as that
kernel does. The arithmetic helpers and the epilogue order follow ROCm/aiter#8491 (zhiding512).

The V4.1-Flash layouts (``v41_shared_in_layout``) and the SwiGLU-OAI ones (``swigluoai_shared_in_layout``,
MiniMax-M3.1) use this module; an m-tile is 32, 64 or 128 rows (``v41_shared_tile``,
FusedStage1Knobs.shared_tile).

The SwiGLU-OAI shared expert (``act="swigluoai"``, MiniMax-M3.1 on the small-input kernel) runs the same tiles with
two differences: its weights carry 1x32 E8M0 scales (``[N, K / 32]``, one scale a weight row and 32-K group, in
weights.block_major_shared_scales' order: a 16-row block's 128-K step is one 64-byte line, where the row-major
order spreads it over 16 lines) instead of 32x32 blocks, and its activation is SwiGLU-OAI (gate clamped above and
up to +-limit, ``g * sigmoid(1.702 g) * (u + 1)``, rounded to BF16) in the kernel's float mode, ahead of the same
group-32 MXFP8 quant. Its GEMMs always run unsplit (K split 1): the result is the kernel's own (an FP32 reference
and the dense shared chain agree with it to rounding, not bit for bit).
"""

import logging
import os
import re

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm as llvm_ops
from flydsl._mlir.dialects import rocdl as rocdl_ops
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import Int16, T
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.typing import as_ir_value as _raw

from ....tensor_shim import buf_base_i64, buf_copy_store, ptr_buf_tensor
from .gemm_ring import (
    _SLOT,
    _STEP_K,
    _dma,
    _dma_view,
    _lane_ids,
    _lds_i32,
    _load_w,
    _Ring,
    _rounds,
    load_all,
)
from .mega_moe_config import (
    FUSED_TOKEN_BUCKETS,
    M31_EP4_LAYOUT,
    M31_EP8_LAYOUT,
    nearest_token_bucket,
    v41_flash_base_layout,
)

__all__ = [
    "SHARED_KSPLITS",
    "SHARED_ROWS",
    "SHARED_TILES",
    "V41_SHARED_ENV",
    "dense_gate_up_ksplit",
    "kernel_name_ksplit",
    "make_v41_shared_gemm1",
    "make_v41_shared_gemm2",
    "swigluoai_shared_in_layout",
    "v41_shared_enabled",
    "v41_shared_in_layout",
    "v41_shared_lds_bytes",
    "v41_shared_plan_enabled",
    "v41_shared_tile",
    "v41_shared_units",
    "v41_shared_variants",
]

# Rows of a shared-expert m-tile (of the call's own rows): one of SHARED_TILE_ROWS (128: the large-input kernel's
# 8-wave units and the SwiGLU-OAI tiles of FusedStage1Knobs.shared_tile); SHARED_ROWS is the default bm.
SHARED_ROWS = 32
SHARED_TILE_ROWS = (32, 64, 128)
# Default activation columns of a GEMM1 unit (its gate and up rows interleaved per wave) and hidden columns of a
# GEMM2 unit: (128, 256), or for more and shorter units (64, 128) (v41_shared_tile picks them per call).
_G1_COLS = 128
_G2_COLS = 256
_NW = 4
# The one switch: "0" runs every shared_in call's shared expert dense (routed + shared_in.dense()). Only
# MegaMoEV2's dispatch reads it: it selects kernels and never changes one (sources.py ENV_NOT_CODE), so it is not
# part of any AOT entry's key.
V41_SHARED_ENV = "AITER_MEGA_SHARED_IN"
# Ring stages of the shared GEMMs: weights pf 128-K steps ahead, nbuf LDS stages.
_PF1, _NB1 = 2, 4
_PF2, _NB2 = 2, 4

# FP32 denormal field of the MODE register (hwreg(HW_REG_MODE, 4, 2)); 3 keeps them (a FlyDSL kernel's mode).
_HWREG_MODE_FP32_DENORM = 1 | (4 << 6) | ((2 - 1) << 11)
_FP32_DENORM_KEPT = 3
_NEG_LOG2E_HI = 0xBFB8AA3B  # -log2(e), rounded
_NEG_LOG2E_LO = 0xB2A5705F  # -(log2(e) - its rounding)
_EXP_UNDERFLOW = 0x42CE8ED0  # exp(-x) is 0 past this x
_AMAX_FLOOR = 1e-10
_INV_448 = 0x3B124925  # 1 / 448
_LOG2E = 0x3FB8AA3B  # log2(e), rounded
# SwiGLU-OAI's sigmoid slope and up offset (swiglu_alpha / swiglu_beta).
_OAI_ALPHA = 1.702
_OAI_BETA = 1.0
_DPP_SWAP_1 = 0xB1  # quad_perm [1, 0, 3, 2]
_DPP_SWAP_2 = 0x4E  # quad_perm [2, 3, 0, 1]
# An 8-byte store index past every buffer bound (1 GiB; its byte offset still fits 32 bits).
_OOB_UNIT8 = 1 << 27


def v41_shared_enabled() -> bool:
    """AITER_MEGA_SHARED_IN (default 1); read per call by MegaMoEV2.forward(shared_in=)."""
    return os.environ.get("AITER_MEGA_SHARED_IN", "1") != "0"


def v41_shared_plan_enabled() -> bool:
    """AITER_MEGA_SHARED_PLAN (default 1); 0: the large-input route runs the shared expert's dense launches into the
    output (its combine adds the routed sum) where a config has a shared_fused plan. Selects kernels, changes none.
    """
    return os.environ.get("AITER_MEGA_SHARED_PLAN", "1") != "0"


def v41_shared_in_layout(world_size, experts_per_rank, model_dim, inter_dim) -> bool:
    """The V4.1-Flash main-model layouts (EP2 / EP4 / EP8, 384 + R experts): the only ones that compute
    ``shared_in`` in the MegaMoE kernels. DSpark draft layouts and every other model run it dense.
    """
    layout = (int(world_size), int(experts_per_rank), int(model_dim), int(inter_dim))
    return v41_flash_base_layout(*layout) is not None


def swigluoai_shared_in_layout(
    world_size, experts_per_rank, model_dim, inter_dim
) -> bool:
    """The layouts whose small-input kernel computes ``shared_in`` with the SwiGLU-OAI tiles (1x32 weight scales,
    the v41_shared_tile tile by rows): MiniMax-M3.1 EP4 / EP8."""
    layout = (int(world_size), int(experts_per_rank), int(model_dim), int(inter_dim))
    return layout in (M31_EP4_LAYOUT, M31_EP8_LAYOUT)


def v41_shared_units(model_dim, inter_dim, g1_cols=_G1_COLS, g2_cols=_G2_COLS):
    """(GEMM1 units, GEMM2 units) of one m-tile."""
    return inter_dim // g1_cols, model_dim // g2_cols


# The shared expert's tile (m-tile rows, activation columns of a GEMM1 unit, hidden columns of a GEMM2 unit) by
# this rank's rows: below _TILE_LARGE_FROM rows short units (more of them in flight, the m-tiles few), from it
# 64-row m-tiles (fewer reads of the weights).
_TILE_SMALL = (32, 64, 128)
_TILE_LARGE = (64, 128, 256)
_TILE_LARGE_FROM = 128
SHARED_TILES = (_TILE_SMALL, _TILE_LARGE)
# GEMM1 K splits the tiles run (a split-K N dense gate_up GEMM: ((0 + p0) + p1) + ... over its N K-contiguous
# slices): the splits of V4.1-Flash's 40 128-K steps the dense kernels take (decsk: 2, 4 or 5).
SHARED_KSPLITS = (1, 2, 4, 5)


def v41_shared_tile(rows):
    """The shared expert's tile for a ``rows``-row call (see _TILE_SMALL / _TILE_LARGE)."""
    return _TILE_LARGE if rows >= _TILE_LARGE_FROM else _TILE_SMALL


def v41_shared_variants(bucket, mtpr, model_dim=5120, inter_dim=2304):
    """(GEMM1 K split, tile) of the shared_in kernels a small-input token bucket may launch, for the AOT preload:
    for each of its rows (those nearest_token_bucket maps to it, at most ``mtpr``) its tile with the split
    dense_gate_up_ksplit reads off the dense tuned table for that row count (none where it is 0: those rows run
    dense); each tile with every SHARED_KSPLITS split where the table cannot be read (no chip to look it up for).
    """
    rows = [
        r
        for r in range(1, mtpr + 1)
        if nearest_token_bucket(r, FUSED_TOKEN_BUCKETS) == bucket
    ]
    try:
        pairs = {
            (dense_gate_up_ksplit(r, model_dim, inter_dim), v41_shared_tile(r))
            for r in rows
        }
    except (
        RuntimeError
    ):  # the chip info (gfx, CU count) the table is keyed by cannot be read
        tiles = {v41_shared_tile(r) for r in rows}
        return sorted((split, tile) for split in SHARED_KSPLITS for tile in tiles)
    return sorted(pair for pair in pairs if pair[0])


# Dense group-32 MXFP8 kernel families whose split-K <N> kernels add N partial sums of K-contiguous slices, each
# accumulated from zero over its 128-K steps in ascending K with the 16x16x128 scaled MFMA (unsplit: N = 1): the
# order the tiles reproduce. op_tests/test_mega_moe_v41_shared.py checks the tiles bit for bit against the dense
# launches over the V4.1-Flash tuned rows. Another family or split syntax is not assumed to match (0).
_SPLIT_K_NAME = re.compile(
    r"^flydsl_(?:mxpsh|bmm_mxfp8_mfma|mxfp8_decsk)_.*?_sk(\d+)(?:_|$)"
)
_REPORTED_NAMES = set()


def kernel_name_ksplit(name):
    """The K split of the dense kernel ``name`` (a tuned row's kernelName) when the tiles reproduce it, else 0.

    flydsl_mxpsh_* / flydsl_bmm_mxfp8_mfma_* / flydsl_mxfp8_decsk_*: their ``_sk<N>`` (decsk sums its splits'
    FP32 partials in split order, rounding once to BF16). flydsl_mxfp8_8w_*: 1 without ``_ns<N>``; with it
    (N > 1) the tail columns' K is split through an FP32 workspace and a reduce, another order: 0.
    flydsl_mxfp8_4w_*: 1 (the kernel has no K split).
    """
    name = str(name)
    if name.startswith("flydsl_mxfp8_4w_"):
        from aiter.ops.flydsl.gemm_a8w8_mxfp8_4wave import (
            parse_mxfp8_4wave_kernel_name,
        )

        return 1 if parse_mxfp8_4wave_kernel_name(name) is not None else 0
    if name.startswith("flydsl_mxfp8_8w_"):
        from aiter.ops.flydsl.gemm_a8w8_mxfp8_8wave import (
            parse_mxfp8_8wave_kernel_name,
        )

        cfg = parse_mxfp8_8wave_kernel_name(name)
        return 1 if cfg is not None and cfg["n_split"] == 1 else 0
    m = _SPLIT_K_NAME.match(name)
    return int(m.group(1)) if m else 0


def dense_kernel_ksplit(rows, n, k):
    """The K split of the kernel AITER's dense group-32 MXFP8 GEMM on (16, 16)-preshuffled weights runs for
    ``rows x k -> n`` (32x32 weight scales): ``kernel_name_ksplit`` of the tuned row the dense launch takes
    (aiter.ops.gemm_op_a8w8.get_mxscale_bpreshuffle_config). 0: no tuned row (a heuristic kernel) or a kernel the
    tiles are not known to reproduce (logged once a name). None: no AITER GEMM in this process.
    """
    try:
        from aiter.ops.gemm_op_a8w8 import get_mxscale_bpreshuffle_config
    except ImportError:
        return None
    row = get_mxscale_bpreshuffle_config(int(rows), int(n), int(k), "32x32")
    if row is None:
        return 0
    name = str(row.get("kernelName", ""))
    split = kernel_name_ksplit(name)
    if split == 0 and name not in _REPORTED_NAMES:
        _REPORTED_NAMES.add(name)
        logging.getLogger("aiter").info(
            "[MegaMoE shared_in] rows=%d n=%d k=%d: dense kernel %r is not one the shared tiles reproduce; "
            "those calls run the shared expert dense",
            rows,
            n,
            k,
            name,
        )
    return split


def dense_gate_up_ksplit(rows, model_dim=5120, inter_dim=2304):
    """The K split (one of SHARED_KSPLITS) GEMM1 runs with so that ``rows`` rows get the dense launches' bits, or 0
    when the tiles cannot reproduce them (the dense gate_up kernel's split not one of SHARED_KSPLITS, or the dense
    down kernel split). Read from AITER's live tuned table: a re-tuned row moves the split or
    turns the fused path off for those rows instead of changing the output."""
    rows = int(rows)
    if rows <= 0:
        return 0
    gate_up = dense_kernel_ksplit(rows, 2 * inter_dim, model_dim)
    down = dense_kernel_ksplit(rows, model_dim, inter_dim)
    if gate_up is None or down is None:
        return 0
    return gate_up if gate_up in SHARED_KSPLITS and down == 1 else 0


def v41_shared_lds_bytes(
    *, model_dim, inter_dim, bm=SHARED_ROWS, g1_cols=_G1_COLS, nw=_NW, ring=None
):
    """LDS bytes the ``bm``-row shared GEMM1 / GEMM2 tiles of ``nw`` waves use from the start of the pool."""
    _pf1, nb1, _pf2, nb2 = ring or (_PF1, _NB1, _PF2, _NB2)
    stage = bm // 16 * 2 * _SLOT
    g1 = nb1 * stage + _rounds(bm * model_dim // 32, nw) * nw * _SLOT
    g2 = nb2 * stage + _rounds(bm * inter_dim // 32, nw) * nw * _SLOT
    staging = bm * g1_cols * 4
    return max(g1, g2, staging)


# --- The activation arithmetic of silu_mul_mxfp8 (ROCm/aiter#8491's transcription). ---


def _f32(bits):
    return fx.Int32(bits).bitcast(fx.Float32)


def _set_fp32_denormals(mode):
    # Raw s_setreg: FlyDSL has no float-mode API; the dense activation kernel runs with FP32 denormals flushed.
    llvm_ops.call_intrinsic(
        None,
        "llvm.amdgcn.s.setreg",
        [fx.Int32(_HWREG_MODE_FP32_DENORM).ir_value(), fx.Int32(mode).ir_value()],
        [],
        [],
    )


def _pinned(words):
    """``words`` (i32 x2) through an empty side-effecting inline asm: the same value, issued before what
    reads it, so the activation's arithmetic stays behind the float-mode switch."""
    ty = ir.VectorType.get([2], ir.IntegerType.get_signless(32))
    return Vec(
        llvm_ops.inline_asm(ty, [_raw(words)], "", "=v,0", has_side_effects=True)
    )


def _opaque_i32(value):
    """``value`` (i32) through an empty inline asm: one register the compiler does not fold constants into."""
    return fx.Int32(
        llvm_ops.inline_asm(
            ir.IntegerType.get_signless(32),
            [_raw(value)],
            "",
            "=v,0",
            has_side_effects=True,
        )
    )


def _exp_neg(x):
    """exp(-x), the device library's expansion with the negation folded into its constants."""
    c_hi = _f32(_NEG_LOG2E_HI)
    p = x * c_hi
    err = fmath.fma(x, c_hi, -p)
    n = fmath.roundeven(p)
    err = fmath.fma(_f32(_NEG_LOG2E_LO), x, err)
    frac = fmath.fma(x, c_hi, -n)
    # Raw exp2 / ldexp: the dense kernel's exact instruction sequence (fx's exp2 adds range handling).
    power = fx.Float32(rocdl_ops.exp2(T.f32, _raw(frac + err)))
    scaled = fx.Float32(
        llvm_ops.intr_ldexp(T.f32, _raw(power), _raw(fx.Int32(n.to(fx.Int32))))
    )
    return (x > _f32(_EXP_UNDERFLOW)).select(fx.Float32(0.0), scaled)


def _silu_mul_bf16(gate_words, up_words, limit):
    """Clamped SiLU-mul of BF16 pairs (i32 words), each result rounded to BF16 (i32 words)."""
    lim = fx.Float32(float(limit))
    neg = fx.Float32(-float(limit))
    out = []
    for w in range_constexpr(len(gate_words)):
        g = (
            Vec.from_elements([gate_words[w]], fx.Int32)
            .bitcast(fx.BFloat16)
            .to(fx.Float32)
        )
        u = (
            Vec.from_elements([up_words[w]], fx.Int32)
            .bitcast(fx.BFloat16)
            .to(fx.Float32)
        )
        # The clamped gate is rounded to BF16 before the SiLU reads it.
        x = Vec.from_elements(
            [fx.minnumf(lim, g[0]), fx.minnumf(lim, g[1])], fx.Float32
        )
        x = x.to(fx.BFloat16).to(fx.Float32)
        # Raw med3 / rcp: the dense kernel's clamp and reciprocal instructions.
        y = [
            fx.Float32(rocdl_ops.fmed3(T.f32, _raw(neg), _raw(u[e]), _raw(lim)))
            for e in range_constexpr(2)
        ]
        act = [
            fx.Float32(rocdl_ops.rcp(T.f32, _raw(fx.Float32(1.0) + _exp_neg(x[e]))))
            * x[e]
            for e in range_constexpr(2)
        ]
        prod = Vec.from_elements(act, fx.Float32) * Vec.from_elements(y, fx.Float32)
        out.append(prod.to(fx.BFloat16).bitcast(fx.Int32)[0])
    return out


def _swiglu_oai_bf16(gate_words, up_words, limit):
    """SwiGLU-OAI of BF16 pairs (i32 words), each result rounded to BF16 (i32 words):
    ``(g * (1 / (1 + exp2(-(alpha g) log2 e)))) * (u + beta)`` with g = min(gate, limit) and
    u = clamp(up, -limit, limit), in FP32.
    """
    lim = fx.Float32(float(limit))
    neg = fx.Float32(-float(limit))
    out = []
    for w in range_constexpr(len(gate_words)):
        g = (
            Vec.from_elements([gate_words[w]], fx.Int32)
            .bitcast(fx.BFloat16)
            .to(fx.Float32)
        )
        u = (
            Vec.from_elements([up_words[w]], fx.Int32)
            .bitcast(fx.BFloat16)
            .to(fx.Float32)
        )
        act = []
        for e in range_constexpr(2):
            x = fx.minnumf(g[e], lim)
            y = fx.Float32(rocdl_ops.fmed3(T.f32, _raw(neg), _raw(u[e]), _raw(lim)))
            t = -(x * fx.Float32(_OAI_ALPHA))
            emu = fx.Float32(
                llvm_ops.call_intrinsic(
                    T.f32, "llvm.exp2.f32", [_raw(t * _f32(_LOG2E))], [], []
                )
            )
            sig = fx.Float32(1.0) / (fx.Float32(1.0) + emu)
            act.append((x * sig) * (y + fx.Float32(_OAI_BETA)))
        prod = Vec.from_elements(act, fx.Float32)
        out.append(prod.to(fx.BFloat16).bitcast(fx.Int32)[0])
    return out


def _group_code(act_words):
    """The E8M0 exponent of the 32-value group a lane quad holds (eight BF16 values a lane)."""
    amax = fx.Float32(_AMAX_FLOOR)
    for w in range_constexpr(4):
        amax = fx.maxnumf(amax, ((act_words[w] & 0x7FFF) << 16).bitcast(fx.Float32))
        amax = fx.maxnumf(amax, (act_words[w] & 0x7FFF0000).bitcast(fx.Float32))
    for ctrl in (_DPP_SWAP_1, _DPP_SWAP_2):
        bits = amax.bitcast(fx.Int32)
        # Raw DPP quad permute: the dense kernel's in-quad exchange.
        peer = fx.Int32(
            rocdl_ops.update_dpp(T.i32, _raw(bits), _raw(bits), ctrl, 0xF, 0xF, False)
        )
        amax = fx.maxnumf(amax, peer.bitcast(fx.Float32))
    bits = (amax * _f32(_INV_448)).bitcast(fx.Int32)
    return fx.min(fx.max((bits + 0x7FFFFF).shrui(fx.Int32(23)), 1), 254)


def _quant_words(act_words, code):
    """A lane's eight E4M3 bytes (two i32) at the group exponent ``code``."""
    scale = (fx.Int32(code) << 23).bitcast(fx.Float32)
    pair_ty = T.vec(2, T.i16)
    words = []
    for h in range_constexpr(2):
        pair = fx.full(2, 0, Int16).ir_value()
        for sel in range_constexpr(2):
            src = Vec.from_elements([act_words[2 * h + sel]], fx.Int32).bitcast(
                fx.BFloat16
            )
            # Raw scaled convert: the dense kernel's BF16 -> E4M3 instruction.
            pair = rocdl_ops.cvt_scalef32_pk_fp8_bf16(
                pair_ty, pair, _raw(src), _raw(scale), sel == 1
            )
        words.append(fx.Vector(pair).bitcast(fx.Int32)[0])
    return words


# --- The tiles. ---


def _f8_atom():
    return fx.make_mma_atom(
        fx.rocdl.cdna4.MFMA_Scale(
            16, 16, 128, fx.Float8E4M3FN, fx.Float8E4M3FN, opsel_a=0, opsel_b=0
        )
    )


def _mfma8(atom, acc, w, a, sw, sa):
    wf = fx.make_rmem_tensor(8, fx.Int32)
    af = fx.make_rmem_tensor(8, fx.Int32)
    cf = fx.make_rmem_tensor(4, fx.Float32)
    wf.store(w)
    af.store(a)
    cf.store(acc)
    fx.gemm(atom, cf, wf, af, cf, scale_a=sw, scale_b=sa)
    return cf.load()


def _w_loader(*, wbuf, swbuf, blocks, scale_rows, k_dim, w_cm, k0, block_major=False):
    """The per-step FP8 weight loads of one wave: ``blocks`` 16-row blocks (two 16-byte loads each: K
    halves 0 and 1 of the step, the (16, 16) preshuffle) and the scale dword of each of ``scale_rows``
    (four K-group bytes a step: a 32-row block's with 32x32 scales, the lane's weight row's with 1x32).
    ``block_major`` (1x32, block_major_shared_scales): ``scale_rows`` are the dword of step 0 and a step is 16 dwords on.
    ``load_w(k)`` returns its loads as thunks and a
    ``finish`` returning (weights, scale words)."""
    sc_dwords = k_dim // _STEP_K

    def load_w(k):
        kg = k0 + k
        wbox = [None] * len(blocks)
        sbox = [None] * len(scale_rows)
        pieces = []
        for i, unit in enumerate(blocks):

            def piece(i=i, unit=unit):
                lo = _load_w(wbuf, unit, (2 * kg) * 256, w_cm)
                hi = _load_w(wbuf, unit, (2 * kg + 1) * 256, w_cm)
                wbox[i] = Vec.from_elements(
                    [lo[j] for j in range(4)] + [hi[j] for j in range(4)], fx.Int32
                )

            pieces.append(piece)
        for i, row in enumerate(scale_rows):

            def scales(i=i, row=row):
                sbox[i] = (
                    _load_w(swbuf, row, kg * 16, 0, 1)
                    if block_major
                    else _load_w(swbuf, row * fx.Int32(sc_dwords), kg, 0, 1)
                )

            pieces.append(scales)
        return pieces, lambda: (wbox, sbox)

    return load_w


def _scale_byte(word, q16):
    return (word >> (q16 * 8)) & fx.Int32(255)


def make_v41_shared_gemm1(
    *,
    model_dim,
    inter_dim,
    ksplit,
    swiglu_limit,
    bm=SHARED_ROWS,
    g1_cols=_G1_COLS,
    w_cm=0,
    out_cm=0,
    nw=_NW,
    pf=_PF1,
    nbuf=_NB1,
    act="silu",
):
    """GEMM1 + SiLU-mul + MXFP8 of one unit (``bm`` rows x ``g1_cols`` activation columns, ``nw`` waves), traced by
    ``tile``. ``act`` "swigluoai": 1x32 weight scales and SwiGLU-OAI (see the module docstring).

    Writes the m-tile's activation in the order ``make_v41_shared_gemm2`` copies it: per 16-row block
    and 128-K step two 1 KiB slots (``q``), and one scale dword per row and step (``qs``).
    """
    assert (
        ksplit in SHARED_KSPLITS
        and swiglu_limit > 0
        and model_dim % (_STEP_K * ksplit) == 0
    )
    assert act in ("silu", "swigluoai")
    oai = act == "swigluoai"
    assert bm in SHARED_TILE_ROWS and nw in (4, 8) and g1_cols in (16 * nw, 32 * nw)
    assert bm * g1_cols <= 64 * 32 * nw, "accumulators of a wave"
    nj = g1_cols // 16 // nw
    kt = model_dim // _STEP_K
    kh = kt // ksplit
    kt2 = inter_dim // _STEP_K
    ring = _Ring(
        kt=kh,
        mr=bm // 16,
        a_bytes=_STEP_K,
        n_mma=2 * nj,
        nw=nw,
        pf=pf,
        nbuf=nbuf,
    )
    sc_row = model_dim // 32
    sc_chunks = sc_row // 16
    sc_rounds = _rounds(bm * sc_row, nw)
    sc_base = nbuf * ring.pitch
    act_cols = g1_cols

    def tile(*, lds_base, lds_i8, lds_f32, x, xs, w, sw, q, qs, m_tile, n_tile, rows):
        """``x`` / ``xs``: the call's MXFP8 rows and their row-major scales (``rows`` of them); ``w`` /
        ``sw``: the ``[gate | up]`` weight and its scales; ``q`` / ``qs``: the activation buffers.
        """
        atom = _f8_atom()
        unit_zero = (m_tile < fx.Int32(0)).select(m_tile, fx.Int32(0))
        lane, l16, q16, wave = _lane_ids(unit_zero)
        row0 = m_tile * fx.Int32(bm)
        x_bytes = rows * fx.Int32(model_dim)
        xs_bytes = rows * fx.Int32(sc_row)
        x_view = _dma_view(x, x_bytes)
        xs_view = _dma_view(xs, xs_bytes)
        wbuf = ptr_buf_tensor(w, fx.Int32, unit_elems=4)
        swbuf = ptr_buf_tensor(sw, fx.Int32)
        # The wave's 16 nj activation columns: gate blocks cb .. cb + nj - 1, the up blocks inter / 16 later.
        cb = n_tile * fx.Int32(act_cols // 16) + wave * fx.Int32(nj)
        blocks = []
        for j in range(nj):
            for gu in range(2):
                blk = cb + fx.Int32(j + gu * (inter_dim // 16))
                blocks.append(blk * fx.Int32(model_dim) + q16 * 16 + l16)
        if oai:
            # 1x32 (block-major): each block's own scale line, the lane's weight row (block index c = 2 j + gu).
            scale_rows = [
                (cb + fx.Int32(j + gu * (inter_dim // 16))) * fx.Int32(16 * kt) + l16
                for j in range(nj)
                for gu in range(2)
            ]
        else:
            g32 = cb >> fx.Int32(1)
            scale_rows = [g32, g32 + fx.Int32(inter_dim // 32)]

        a_src = []
        for d in ring.slot_ids(wave, nw):
            r = (d >> fx.Int32(1)) * 16 + l16
            off = (row0 + r) * fx.Int32(model_dim) + (d & fx.Int32(1)) * 64 + q16 * 16
            a_src.append((d, (row0 + r < rows).select(off, x_bytes)))
        sc_src = []
        for qr in range(sc_rounds):
            chunk = (wave + fx.Int32(nw * qr)) * 64 + lane
            r = chunk // fx.Int32(sc_chunks)
            ok = (r < fx.Int32(bm)) & (row0 + r < rows)
            off = (
                (row0 + r) * fx.Int32(sc_chunks) + chunk - r * fx.Int32(sc_chunks)
            ) * 16
            sc_src.append((fx.Int32(nw * qr) + wave, ok.select(off, xs_bytes)))

        # A scale tile past the 16-bit LDS offset: its reads go through one base register (per-read addresses
        # otherwise each take a register for the whole unit).
        sc_far = sc_base + bm * sc_row > 0xFFFF
        if sc_far:
            sc_reg = _opaque_i32(l16 * sc_row + fx.Int32(sc_base))

        def run_half(k0):
            load_w = _w_loader(
                wbuf=wbuf,
                swbuf=swbuf,
                blocks=blocks,
                scale_rows=scale_rows,
                k_dim=model_dim,
                w_cm=w_cm,
                k0=k0,
                block_major=oai,
            )
            w_ring = [load_all(load_w(k)) for k in range(pf)]

            def issue(t):
                if t >= ring.kt:
                    return
                for d, src in a_src:
                    _dma(
                        ring.atom,
                        x_view,
                        src,
                        lds_i8,
                        fx.Int32((t % nbuf) * ring.pitch) + d * _SLOT,
                        (k0 + t) * _STEP_K,
                    )
                if t == 0 and k0 == 0:
                    for c, src in sc_src:
                        _dma(
                            ring.atom,
                            xs_view,
                            src,
                            lds_i8,
                            fx.Int32(sc_base) + c * _SLOT,
                            0,
                        )
                rocdl.asyncmark()

            def read_sa(k):
                if sc_far:
                    return [
                        _scale_byte(
                            _lds_i32(
                                lds_base,
                                sc_reg + fx.Int32(mi * 16 * sc_row + (k0 + k) * 4),
                                1,
                            ),
                            q16,
                        )
                        for mi in range(ring.mr)
                    ]
                return [
                    _scale_byte(
                        _lds_i32(
                            lds_base,
                            fx.Int32(sc_base + mi * 16 * sc_row + (k0 + k) * 4)
                            + l16 * sc_row,
                            1,
                        ),
                        q16,
                    )
                    for mi in range(ring.mr)
                ]

            def mma(k, mi, c, acc, wk, a, sa):
                wv, sv = wk
                sw_c = sv[c] if oai else sv[c % 2]
                return _mfma8(atom, acc, wv[c], a, _scale_byte(sw_c, q16), sa[mi])

            return ring.run(
                issue=issue,
                load_w=load_w,
                read_a=lambda k, mi: ring.fragment(lds_base, lane, k, mi),
                read_sa=read_sa,
                mma=mma,
                w_ring=w_ring,
            )

        if ksplit == 1:
            acc = run_half(0)
        else:
            # ((0 + p0) + p1) + ...: the dense split-K kernels' sum of their K slices' partials, in slice order.
            acc = [
                [Vec.filled(4, 0.0, fx.Float32) for _c in range(2 * nj)]
                for _mi in range(ring.mr)
            ]
            for part in range(ksplit):
                if part:
                    # The next slice reissues the ring once every wave has read the previous slice's last stage.
                    fx.gpu.barrier()
                p = run_half(part * kh)
                acc = [
                    [Vec(acc[mi][c]) + Vec(p[mi][c]) for c in range(2 * nj)]
                    for mi in range(ring.mr)
                ]
        # The ring's LDS becomes the activation staging tile: every wave is past its last read.
        fx.gpu.barrier()

        # Accumulator c = 2 j + gu of row block mi: lane (l16, q16) holds gate (gu 0) / up (gu 1) of
        # activation columns 16 j + 4 q16 .. + 4 of the wave's 16 nj, tile row 16 mi + l16. Gate / up are
        # rounded to BF16 in the kernel's float mode; the SiLU-mul runs with FP32 denormals flushed, SwiGLU-OAI in
        # the kernel's float mode.
        def bf16_words(v):
            words = Vec(v).to(fx.BFloat16).bitcast(fx.Int32)
            return words if oai else _pinned(words)

        rounded = [
            [bf16_words(acc[mi][c]) for c in range(2 * nj)] for mi in range(ring.mr)
        ]
        if not oai:
            _set_fp32_denormals(0)
            rounded = [[_pinned(v) for v in per_mi] for per_mi in rounded]
        for mi in range(ring.mr):
            gate = [rounded[mi][2 * j][h] for j in range(nj) for h in range(2)]
            up = [rounded[mi][2 * j + 1][h] for j in range(nj) for h in range(2)]
            if oai:
                act_words = _swiglu_oai_bf16(gate, up, swiglu_limit)
            else:
                act_words = _silu_mul_bf16(gate, up, swiglu_limit)
            row = fx.Int32(mi * 16) + l16
            for j in range(nj):
                vals = (
                    Vec.from_elements(
                        [act_words[2 * j], act_words[2 * j + 1]], fx.Int32
                    )
                    .bitcast(fx.BFloat16)
                    .to(fx.Float32)
                )
                col = wave * fx.Int32(16 * nj) + fx.Int32(16 * j) + q16 * 4
                ptr = fx.add_offset(
                    lds_f32, fx.make_int_tuple(row * fx.Int32(act_cols) + col)
                )
                fx.ptr_store(vals, ptr)
        fx.gpu.barrier()

        # Row pass: a lane owns 8 consecutive activation columns of a row, a lane quad one 32-column group.
        tx = fx.thread_idx.x + unit_zero
        lanes_per_row = act_cols // 8
        rows_per_pass = nw * 64 // lanes_per_row
        col0 = (tx % fx.Int32(lanes_per_row)) * fx.Int32(8)
        q_tile = ptr_buf_tensor(
            buf_base_i64(q) + fx.Int64(m_tile) * fx.Int64(bm * inter_dim),
            fx.Int32,
            unit_elems=2,
            num_records_bytes=bm * inter_dim,
        )
        qs_tile = ptr_buf_tensor(
            buf_base_i64(qs) + fx.Int64(m_tile) * fx.Int64(bm * inter_dim // 32),
            fx.Int8,
            num_records_bytes=bm * inter_dim // 32,
        )
        # The GEMM2 128-K step, its 64-K half and 16-K lane block of the lane's columns.
        gcol = n_tile * fx.Int32(act_cols) + col0
        gk = gcol >> fx.Int32(7)
        half = (gcol >> fx.Int32(6)) & fx.Int32(1)
        kb = (gcol >> fx.Int32(4)) & fx.Int32(3)
        for p in range_constexpr(bm // rows_per_pass):
            r = fx.Int32(p * rows_per_pass) + tx // fx.Int32(lanes_per_row)
            f32_iter = fx.add_offset(
                lds_f32, fx.make_int_tuple(r * fx.Int32(act_cols) + col0)
            )
            frag = fx.make_view(f32_iter, fx.make_layout(8, 1)).load()
            words = [
                Vec.from_elements([frag[2 * i], frag[2 * i + 1]], fx.Float32)
                .to(fx.BFloat16)
                .bitcast(fx.Int32)[0]
                for i in range_constexpr(4)
            ]
            code = _group_code(words)
            quant = _quant_words(words, code)
            rb = r >> fx.Int32(4)
            rl = r & fx.Int32(15)
            off = (
                ((rb * fx.Int32(kt2) + gk) * 2 + half) * _SLOT
                + (kb * 16 + rl) * 16
                + (gcol & fx.Int32(15))
            )
            buf_copy_store(
                q_tile,
                off >> fx.Int32(3),
                Vec.from_elements(quant, fx.Int32),
                fx.Int32,
                unit_elems=2,
                cache_modifier=out_cm,
            )
            s_off = (
                (rb * fx.Int32(kt2) + gk) * 64
                + rl * 4
                + ((gcol >> fx.Int32(5)) & fx.Int32(3))
            )
            writer = (tx & fx.Int32(3)) == fx.Int32(0)
            buf_copy_store(
                qs_tile,
                writer.select(s_off, fx.Int32(bm * inter_dim // 32)),
                fx.Int8(code),
                fx.Int8,
                cache_modifier=out_cm,
            )
        rocdl.s_waitcnt(lgkmcnt=0)
        fx.gpu.barrier()
        if not oai:
            _set_fp32_denormals(_FP32_DENORM_KEPT)

    return tile


def make_v41_shared_gemm2(
    *,
    model_dim,
    inter_dim,
    bm=SHARED_ROWS,
    g2_cols=_G2_COLS,
    w_cm=0,
    nw=_NW,
    pf=_PF2,
    nbuf=_NB2,
    act="silu",
):
    """GEMM2 of one unit (``bm`` rows x ``g2_cols`` hidden columns, ``nw`` waves) from GEMM1's activation, traced by
    ``tile``; BF16 rows to ``out`` (row stride ``model_dim``). ``act`` "swigluoai": 1x32 weight scales.
    """
    assert act in ("silu", "swigluoai")
    oai = act == "swigluoai"
    kt = inter_dim // _STEP_K
    ni = g2_cols // 16 // nw
    assert nw in (4, 8) and g2_cols in (32 * nw, 64 * nw)
    assert bm * g2_cols <= 64 * 64 * nw, "accumulators of a wave"
    assert bm in SHARED_TILE_ROWS
    ring = _Ring(
        kt=kt,
        mr=bm // 16,
        a_bytes=_STEP_K,
        n_mma=ni,
        nw=nw,
        pf=pf,
        nbuf=nbuf,
    )
    sc_bytes = bm * inter_dim // 32
    sc_rounds = _rounds(sc_bytes, nw)
    sc_base = nbuf * ring.pitch

    def tile(*, lds_base, lds_i8, q, qs, w, sw, out, m_tile, n_tile, rows, out_cm=0):
        atom = _f8_atom()
        unit_zero = (m_tile < fx.Int32(0)).select(m_tile, fx.Int32(0))
        lane, l16, q16, wave = _lane_ids(unit_zero)
        a_view = _dma_view(
            buf_base_i64(q) + fx.Int64(m_tile) * fx.Int64(bm * inter_dim),
            bm * inter_dim,
        )
        s_view = _dma_view(
            buf_base_i64(qs) + fx.Int64(m_tile) * fx.Int64(sc_bytes), sc_bytes
        )
        wbuf = ptr_buf_tensor(w, fx.Int32, unit_elems=4)
        swbuf = ptr_buf_tensor(sw, fx.Int32)
        blk0 = n_tile * fx.Int32(g2_cols // 16) + wave * fx.Int32(ni)
        blocks = [
            (blk0 + fx.Int32(c)) * fx.Int32(inter_dim) + q16 * 16 + l16
            for c in range(ni)
        ]
        if oai:
            scale_rows = [
                (blk0 + fx.Int32(c)) * fx.Int32(16 * kt) + l16 for c in range(ni)
            ]
        else:
            scale_rows = [(blk0 >> fx.Int32(1)) + fx.Int32(p) for p in range(ni // 2)]
        load_w = _w_loader(
            wbuf=wbuf,
            swbuf=swbuf,
            blocks=blocks,
            scale_rows=scale_rows,
            k_dim=inter_dim,
            w_cm=w_cm,
            k0=0,
            block_major=oai,
        )
        w_ring = [load_all(load_w(k)) for k in range(pf)]
        a_src = [
            (
                d,
                (d >> fx.Int32(1)) * (kt * 2 * _SLOT)
                + (d & fx.Int32(1)) * _SLOT
                + lane * 16,
            )
            for d in ring.slot_ids(wave, nw)
        ]

        def issue(t):
            if t >= kt:
                return
            for d, src in a_src:
                _dma(
                    ring.atom,
                    a_view,
                    src,
                    lds_i8,
                    fx.Int32((t % nbuf) * ring.pitch) + d * _SLOT,
                    t * 2 * _SLOT,
                )
            if t == 0:
                for qr in range(sc_rounds):
                    c = wave + fx.Int32(nw * qr)
                    _dma(
                        ring.atom,
                        s_view,
                        c * _SLOT + lane * 16,
                        lds_i8,
                        fx.Int32(sc_base) + c * _SLOT,
                        0,
                    )
            rocdl.asyncmark()

        sc_far = sc_base + ring.mr * kt * 64 > 0xFFFF
        if sc_far:
            sc_reg = _opaque_i32(l16 * 4 + fx.Int32(sc_base))

        def read_sa(k):
            if sc_far:
                return [
                    _scale_byte(
                        _lds_i32(lds_base, sc_reg + fx.Int32((mi * kt + k) * 64), 1),
                        q16,
                    )
                    for mi in range(ring.mr)
                ]
            return [
                _scale_byte(
                    _lds_i32(
                        lds_base, fx.Int32(sc_base + (mi * kt + k) * 64) + l16 * 4, 1
                    ),
                    q16,
                )
                for mi in range(ring.mr)
            ]

        def mma(k, mi, c, acc, wk, a, sa):
            wv, sv = wk
            sw_c = sv[c] if oai else sv[c // 2]
            return _mfma8(atom, acc, wv[c], a, _scale_byte(sw_c, q16), sa[mi])

        acc = ring.run(
            issue=issue,
            load_w=load_w,
            read_a=lambda k, mi: ring.fragment(lds_base, lane, k, mi),
            read_sa=read_sa,
            mma=mma,
            w_ring=w_ring,
        )
        # Lane (l16, q16) of accumulator (mi, c): hidden columns 16 c + 4 q16 .. + 4 of the wave's g2_cols / nw, row
        # 16 mi + l16 -- four BF16 values, one 8-byte store.
        out_rows = ptr_buf_tensor(
            out,
            fx.Int32,
            unit_elems=2,
            num_records_bytes=rows * fx.Int32(model_dim * 2),
        )
        col_base = n_tile * fx.Int32(g2_cols) + wave * fx.Int32(g2_cols // nw) + q16 * 4
        for mi in range(ring.mr):
            r = m_tile * fx.Int32(bm) + fx.Int32(mi * 16) + l16
            for c in range(ni):
                words = Vec(acc[mi][c]).to(fx.BFloat16).bitcast(fx.Int32)
                idx = (
                    r * fx.Int32(model_dim) + col_base + fx.Int32(16 * c)
                ) >> fx.Int32(2)
                buf_copy_store(
                    out_rows,
                    (r < rows).select(idx, fx.Int32(_OOB_UNIT8)),
                    words,
                    fx.Int32,
                    unit_elems=2,
                    cache_modifier=out_cm,
                )

    return tile


def compile_v41_shared_test(
    *,
    which,
    model_dim,
    inter_dim,
    ksplit=1,
    swiglu_limit=10.0,
    bm=SHARED_ROWS,
    g1_cols=_G1_COLS,
    g2_cols=_G2_COLS,
    nw=_NW,
    ring=None,
    act="silu",
):
    """A standalone kernel of one shared GEMM (op_tests/test_mega_moe_v41_shared.py): one workgroup a unit.

    ``which`` 1: (x, xs, w, sw, q, qs, -, rows) -> GEMM1; 2: (q, qs, w, sw, out, -, -, rows) -> GEMM2.
    """
    n1, n2 = v41_shared_units(model_dim, inter_dim, g1_cols, g2_cols)
    n_units = n1 if which == 1 else n2
    pool_bytes = v41_shared_lds_bytes(
        model_dim=model_dim,
        inter_dim=inter_dim,
        bm=bm,
        g1_cols=g1_cols,
        nw=nw,
        ring=ring,
    )
    pf1, nb1, pf2, nb2 = ring or (_PF1, _NB1, _PF2, _NB2)
    body = (
        make_v41_shared_gemm1(
            model_dim=model_dim,
            inter_dim=inter_dim,
            ksplit=ksplit,
            swiglu_limit=swiglu_limit,
            bm=bm,
            g1_cols=g1_cols,
            nw=nw,
            pf=pf1,
            nbuf=nb1,
            act=act,
        )
        if which == 1
        else make_v41_shared_gemm2(
            model_dim=model_dim,
            inter_dim=inter_dim,
            bm=bm,
            g2_cols=g2_cols,
            nw=nw,
            pf=pf2,
            nbuf=nb2,
            act=act,
        )
    )

    @fx.struct
    class Storage:
        pool: fx.Array[fx.Int8, pool_bytes, 16]

    @flyc.kernel(
        name=f"v41_shared_test_g{which}_sk{ksplit}_m{bm}_n{g1_cols}x{g2_cols}"
        f"{'' if nw == _NW else f'_w{nw}'}"
        f"{'' if ring is None else '_r' + 'x'.join(str(v) for v in ring)}"
        f"{'' if act == 'silu' else '_' + act}",
        known_block_size=[nw * 64, 1, 1],
    )
    def kernel(
        a0: fx.Int64,
        a1: fx.Int64,
        a2: fx.Int64,
        a3: fx.Int64,
        a4: fx.Int64,
        a5: fx.Int64,
        rows: fx.Int32,
    ):
        lds = fx.SharedAllocator().allocate(Storage).peek()
        lds_base = fx.Int32(fx.ptrtoint(lds.pool.ptr))
        lds_i8 = fx.recast_iter(fx.Int8, lds.pool.ptr)
        lds_f32 = fx.recast_iter(fx.Float32, lds.pool.ptr)
        unit = fx.Int32(fx.block_idx.x)
        m_tile = fx.Int32(rocdl.readfirstlane(T.i32, unit // fx.Int32(n_units)))
        n_tile = fx.Int32(rocdl.readfirstlane(T.i32, unit)) - m_tile * fx.Int32(n_units)
        if const_expr(which == 1):
            body(
                lds_base=lds_base,
                lds_i8=lds_i8,
                lds_f32=lds_f32,
                x=a0,
                xs=a1,
                w=a2,
                sw=a3,
                q=a4,
                qs=a5,
                m_tile=m_tile,
                n_tile=n_tile,
                rows=rows,
            )
        else:
            body(
                lds_base=lds_base,
                lds_i8=lds_i8,
                q=a0,
                qs=a1,
                w=a2,
                sw=a3,
                out=a4,
                m_tile=m_tile,
                n_tile=n_tile,
                rows=rows,
            )

    @flyc.jit
    def launch(
        a0: fx.Int64,
        a1: fx.Int64,
        a2: fx.Int64,
        a3: fx.Int64,
        a4: fx.Int64,
        a5: fx.Int64,
        rows: fx.Int32,
        grid: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            a0,
            a1,
            a2,
            a3,
            a4,
            a5,
            rows,
            value_attrs={
                "rocdl.waves_per_eu": 2,
                "rocdl.flat_work_group_size": f"{nw * 64},{nw * 64}",
                "llvm.passthrough": [["amdgpu-agpr-alloc", "0"]],
            },
        ).launch(grid=(fx.Int64(grid), 1, 1), block=(nw * 64, 1, 1), stream=stream)

    return launch, n_units
