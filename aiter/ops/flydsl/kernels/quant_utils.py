# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Shared MX-format quantization IR helpers for FlyDSL kernels.

These functions emit MLIR/LLVM IR for the per-block E8M0 scale calculation
and f32 -> fp4 (e2m1) / fp6 (e2m3) conversions. They are *IR builders* -- you must
call them inside an active ``InsertionPoint`` (i.e. while the FlyDSL DSL
is mid-build of a kernel function), and they emit the same arith / LLVM
ops the kernels would otherwise emit inline.

The four E8M0 scale-rounding modes mirror PyTorch torchao's
``ScaleCalculationMode`` (``torchao/prototype/mx_formats/config.py``) 1:1
and are dtype-agnostic -- only the ``target_max_pow2`` / ``max_pos`` /
``mbits`` constants differ between dtypes. ``_DTYPE_CFG`` defines them for
fp4 (e2m1) and fp8 (e4m3 / e4m3fnuz) only; another MX dtype needs its own
entry there before :func:`emit_mx_e8m0_scale` accepts it. This matches both
PyTorch torchao's and the HIP-side ``MxScaleRoundMode`` design (see
``csrc/include/mx_quant_utils.h`` and ``aiter.ops.quant.MxScaleRoundMode``).

See ``aiter/utility/fp4_utils.py`` for cross-stack naming (PyTorch torchao /
NV Triton / DSv4 / FlashInfer / AMD Quark) and CPU torch reference
implementations.

This module imports only the *bare-int* mirrors
(:class:`MxScaleRoundModeInt` / :class:`MxDtypeInt`) from
:mod:`aiter.utility.mx_types`; the pybind11 :class:`MxScaleRoundMode` /
:class:`MxDtype` from the same module are loaded lazily and would
trigger a ``module_aiter_core`` JIT build on attribute access, which is
incompatible with wheel ``PREBUILD_KERNELS`` (FlyDSL AOT runs before the
HIP modules are built; see ``setup.py``). Callers may still pass either
view to :func:`emit_mx_e8m0_scale` -- both round-trip through
``int(...)``.
"""

from __future__ import annotations

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from aiter.ops.flydsl.kernels.tensor_shim import _to_raw as _raw
from aiter.utility.mx_types import (
    MX_DEFAULT_ROUND_MODE as _DEFAULT_MODE,
)

# Bare-int mirrors of MxScaleRoundMode / MxDtype (mx_quant_utils.h). Same
# numeric values as the pybind11 enum classes, but importing them is
# JIT-free, which is required at FlyDSL AOT time.
from aiter.utility.mx_types import (
    MxDtypeInt as _D,
)
from aiter.utility.mx_types import (
    MxScaleRoundModeInt as _M,
)

# Per-MX-dtype constants. Tuple form: (target_max_pow2, max_pos_inv_f32_bits, mbits)
# - target_max_pow2        = log2(largest pow2 <= max_normal(dtype))
# - max_pos_inv_f32_bits   = bit pattern of fp32(1.0 / max_normal(dtype)),
#                            used by RoundUp's ceil_pow2(amax / max_pos)
# - mbits                  = mantissa bits of the target dtype (EVEN only)
# Dict keyed by ``int(MxDtype.X)`` so callers may pass either bare int or
# pybind enum interchangeably.
_DTYPE_CFG = {
    _D.FP4_E2M1: (2, 0x3E2AAAAB, 1),  # max_pos=6.0,    1/6.0    ~= 0.16666667
    _D.FP8_E4M3: (
        8,
        0x3B124925,
        3,
    ),  # max_pos=448.0,  1/448.0  ~= 0.00223214 (OCP / H100 / gfx950+)
    _D.FP8_E4M3_FNUZ: (
        7,
        0x3B888889,
        3,
    ),  # max_pos=240.0,  1/240.0  ~= 0.00416667 (AMD gfx942)
}


def emit_mx_e8m0_scale(
    local_max,
    *,
    mode: int = _DEFAULT_MODE,
    dtype: int = _D.FP4_E2M1,
):
    """Emit IR computing the E8M0 block scale for an MX format.

    FlyDSL IR-builder analogue of PyTorch torchao ``to_mx(scaling_mode,
    elem_dtype)`` and the CPU torch ref
    :func:`aiter.utility.fp4_utils.f32_to_mx_e8m0_scale`. The four
    rounding formulas (FLOOR / RCEIL / CEIL / EVEN) are dtype-agnostic;
    ``dtype`` only selects ``target_max_pow2`` / ``max_pos`` / ``mbits``
    constants from :data:`_DTYPE_CFG`.

    See ``csrc/include/mx_quant_utils.h`` (``MxScaleRoundMode`` /
    ``MxDtype``) and :mod:`aiter.utility.mx_types` for the four formulas
    and cross-stack mapping (PyTorch torchao / NV / DSv4 / FlashInfer /
    AMD Quark naming).

    Args:
        local_max: f32 IR value, the (warp-reduced) ``max(|x|)`` of one
            block. Caller is responsible for the per-block reduction.
        mode: ``MxScaleRoundMode`` value -- accepts either the bare-int
            mirror :class:`aiter.utility.mx_types.MxScaleRoundModeInt`
            (recommended for FlyDSL kernel definitions) or the pybind11
            enum :class:`aiter.utility.mx_types.MxScaleRoundMode` (from
            user-facing code paths). Default ``RoundUp`` (industry
            consensus for MXFP4 and MXFP8).
        dtype: ``MxDtype`` value -- bare-int mirror or pybind11 enum.
            Default ``FP4_E2M1``.

    Returns:
        e8m0_biased: i32 IR value in the range ``[0, 0xFF]``. The caller
        derives ``quant_scale = (254 - e8m0_biased) << 23`` (bitcast to
        f32) for the multiplicative quant scale, and stores
        ``e8m0_biased`` as a ``uint8`` in the per-block scale tensor.
    """
    # Normalise int / pybind enum into a plain int -- pybind11 enum classes
    # don't auto-compare equal to ``int`` (unlike ``IntEnum``).
    local_max = fx.Float32(local_max)
    mode_int = int(mode)
    dtype_int = int(dtype)
    if dtype_int not in _DTYPE_CFG:
        raise ValueError(
            f"emit_mx_e8m0_scale: unsupported dtype {dtype!r}; "
            f"supported: {list(_DTYPE_CFG)}"
        )
    target_max_pow2, max_pos_inv_bits, mbits = _DTYPE_CFG[dtype_int]

    def _clamp_u8(x):
        # Defensive clamp into the E8M0 storage range [0, 0xFF]. Pathological
        # inputs (denormals, fp32 inf, mantissa bump from 0xFF -> 0x100) can
        # otherwise corrupt the stored uint8.
        return fx.min(fx.max(x, 0), 0xFF).ir_value()

    if mode_int == _M.RoundUp:
        # ceil_pow2(amax / max_pos): multiply by reciprocal of max_pos to get
        # the working value, then bump the exponent if any mantissa bit is
        # set. Bit-equivalent to HIP ``aiter::fp_f32_to_e8m0_scale<RoundUp,
        # FP4_E2M1>`` and to PyTorch torchao ``_to_mx_rceil`` (modulo
        # the GPU-vs-CPU fp32 ULP boundary effects documented in the PR).
        inv_max_pos_f32 = fx.Int32(max_pos_inv_bits).bitcast(fx.Float32)
        working = local_max * inv_max_pos_f32
        working_i32 = working.bitcast(fx.Int32)
        mantissa = working_i32 & 0x7FFFFF
        biased_exp = (working_i32 >> 23) & 0xFF
        mant_nonzero = mantissa != 0
        exp_field = mant_nonzero.select(biased_exp + 1, biased_exp)
        return _clamp_u8(exp_field)

    if mode_int == _M.RoundDown:
        # floor_pow2(amax) / 2^target_max_pow2: drop the f32 mantissa, then
        # subtract target_max_pow2 from the biased exponent.
        amax_i32 = local_max.bitcast(fx.Int32)
        biased_exp = (amax_i32 >> 23) & 0xFF
        return _clamp_u8(biased_exp - target_max_pow2)

    if mode_int == _M.Ceil:
        # ceil_pow2(amax) / 2^target_max_pow2: same as RoundDown but bump
        # the exponent if any mantissa bit is set.
        amax_i32 = local_max.bitcast(fx.Int32)
        mantissa = amax_i32 & 0x7FFFFF
        biased_exp = (amax_i32 >> 23) & 0xFF
        mant_nonzero = mantissa != 0
        biased_exp_bumped = mant_nonzero.select(biased_exp + 1, biased_exp)
        return _clamp_u8(biased_exp_bumped - target_max_pow2)

    if mode_int == _M.Even:
        # round_pow2_special(amax) / 2^target_max_pow2: add a half-step at
        # the "(mbits+1)-th-from-top" mantissa bit, then drop all mantissa
        # bits. ``val_to_add = 1 << (23 - mbits - 1)`` so that the carry
        # propagates exactly when amax >= 1.5 * 2^k (mbits=1, FP4) or
        # 1.0625 * 2^k (mbits=3, FP8 e4m3) etc. -- mantissa-precision-
        # aware ties-to-even on the power-of-2 lattice.
        val_to_add = 1 << (23 - mbits - 1)
        amax_i32 = local_max.bitcast(fx.Int32)
        amax_rounded = (amax_i32 + val_to_add) & 0xFF800000
        biased_exp = (amax_rounded >> 23) & 0xFF
        return _clamp_u8(biased_exp - target_max_pow2)

    raise ValueError(
        f"emit_mx_e8m0_scale: unknown mode int {mode_int} for {mode!r} "
        f"(expected one of MxScaleRoundModeInt: "
        f"RoundDown={_M.RoundDown}, RoundUp={_M.RoundUp}, "
        f"Even={_M.Even}, Ceil={_M.Ceil})"
    )


def emit_mxfp8_group32_scale(amax):
    """E8M0 scale of one 32-value MXFP8 (e4m3) group, as ATOM ``quantize_fp8``
    computes it: amax floored at 1e-10, then RoundUp (ceil_pow2(amax / 448)).

    Returns ``(e8m0, scale_f32)``: the biased exponent (i32 IR value, stored
    as one byte) and the f32 ``2^(e8m0 - 127)`` the scaled fp8 conversion
    divides by.
    """
    amax = fx.maxnumf(amax, fx.Float32(1e-10))
    e8 = emit_mx_e8m0_scale(amax, mode=_M.RoundUp, dtype=_D.FP8_E4M3)
    return e8, (fx.Int32(e8) << 23).bitcast(fx.Float32)


@flyc.jit
def emit_mxfp8_acc_pair_to_lds(
    acc0,
    acc1,
    out_cls,
    lds8,
    row_rel,
    gcol,
    kgrp,
    *,
    c8_row,
    s8_off,
    gn,
    wave,
    interleaved=False,
):
    """Group-32 MXFP8 quant of one 32-column group held in two adjacent 16x16
    WMMA accumulator tiles, written to LDS for the tile's e4m3 TDM store.

    By default a lane holds 8 consecutive columns of one row per 16x16 tile (``kgrp * 8``),
    so a 32-column group is ``acc0`` and ``acc1`` across lanes l and l^16 and
    its amax is one ``shuffle_xor(16)``. The values are first rounded to
    ``out_cls``, as the bf16 store does, so the codes match ``quantize_fp8``
    of that output. The e4m3 bytes go to ``row_rel * c8_row + gcol + kgrp * 8``
    (``acc1`` 16 bytes on) in the int8 LDS view ``lds8``; lanes with
    ``kgrp == 0`` write the e8m0 byte to ``s8_off + row_rel * gn + gcol // 32``.
    ``gcol`` is the group's first column in the tile (i64), ``gn`` the groups
    per tile row and ``wave`` the wave size.
    """
    v2i32_ty = T.vec(2, T.i32)
    h0 = acc0.to(out_cls).to(fx.Float32)
    h1 = acc1.to(out_cls).to(fx.Float32)
    amax = abs(h0[0])
    for t in range_constexpr(1, 8):
        amax = fx.maxnumf(amax, abs(h0[t]))
    for t in range_constexpr(8):
        amax = fx.maxnumf(amax, abs(h1[t]))
    amax = fx.maxnumf(amax, fx.Float32(amax).shuffle_xor(16, wave))
    e8, scale_f32 = emit_mxfp8_group32_scale(amax)
    p0 = emit_cvt_scalef32_pk8_fp8_f32(
        h0.ir_value(), scale_f32, v2i32_ty=v2i32_ty, rocdl=rocdl
    )
    p1 = emit_cvt_scalef32_pk8_fp8_f32(
        h1.ir_value(), scale_f32, v2i32_ty=v2i32_ty, rocdl=rocdl
    )
    base = fx.Int64(row_rel) * c8_row + gcol
    if const_expr(interleaved):
        # Each lane owns four GUGU pairs per WMMA. Its partner fills the
        # other four bytes of each eight-column output span.
        dst = fx.add_offset(lds8, base + fx.Int64(kgrp * 4))
        for i in range_constexpr(2):
            lo = Vec.from_elements([fx.Vector(p0)[i]], fx.Int32)
            hi = Vec.from_elements([fx.Vector(p1)[i]], fx.Int32)
            fx.ptr_store(lo.bitcast(fx.Int8), dst + 8 * i)
            fx.ptr_store(hi.bitcast(fx.Int8), dst + 16 + 8 * i)
    else:
        l_off = base + fx.Int64(kgrp * 8)
        fx.ptr_store(fx.Vector(p0).bitcast(fx.Int8), fx.add_offset(lds8, l_off))
        fx.ptr_store(fx.Vector(p1).bitcast(fx.Int8), fx.add_offset(lds8, l_off + 16))
    if kgrp == 0:
        fx.ptr_store(
            Vec.from_elements([fx.Uint8(e8)], fx.Int8),
            fx.add_offset(lds8, fx.Int64(s8_off + row_rel * gn) + gcol // 32),
        )


@flyc.jit
def emit_mxfp8_scale_rows_store(
    lds8, s8, tid, mn_oob, row0, srow, sbase, *, s8_off, gn, tile_m, block
):
    """Copy a tile's e8m0 scale rows from LDS (``gn`` bytes per row at
    ``s8_off``, as :func:`emit_mxfp8_acc_pair_to_lds` writes them) to the
    row-major scale ``s8``. Each thread copies whole scale rows (rows ``tid``,
    ``tid + block``, ...); a row's ``gn`` bytes are contiguous in the
    row-major scale, so each row is one small store at
    ``(row0 + row) * srow + sbase``. Rows at or past ``mn_oob`` (the rows this
    workgroup stores: its valid M rows, or 0 when it stores none) are skipped.
    Call after the barrier that follows the LDS writes."""
    for rr in range_constexpr((tile_m + block - 1) // block):
        srow_rel = fx.Int32(tid) + rr * block
        if (srow_rel < tile_m) and (srow_rel < mn_oob):
            sv = fx.ptr_load(
                fx.add_offset(lds8, fx.Int64(s8_off + srow_rel * gn)),
                result_type=T.vec(gn, T.i8),
            )
            fx.ptr_store(
                fx.Vector(sv),
                fx.add_offset(s8, (row0 + fx.Int64(srow_rel)) * srow + sbase),
            )


def emit_f32_to_e2m1(qx_f32):
    """Convert a scaled f32 value to FP4 (E2M1) as a 4-bit unsigned nibble.

    Matches:
    - CPU Python ref ``aiter.utility.fp4_utils.f32_to_mxfp4`` (round-to-
      nearest-even normal/denormal/saturate paths)
    - HIP gfx950 HW builtin ``v_cvt_pk_fp4_*`` (exact RNE)
    - HIP gfx942 SW fallback ``even_round_e2m1`` (algorithmically equivalent
      RHA; can differ from the CPU ref by <=1 ULP at FP4 round thresholds
      due to GPU vs CPU fp32 computation order)

    Args:
        qx_f32: f32 IR value, the already-scaled value ``act * quant_scale``.

    Returns:
        e2m1: i32 IR value with the 4-bit nibble in the low bits (sign at
        bit 3, magnitude at bits 0-2). Pack two nibbles into a byte for
        FP4x2 storage.
    """
    denorm_bias = fx.Int32(0x4A800000)

    qx = fx.Float32(qx_f32).bitcast(fx.Int32)
    s = qx & 0x80000000
    qx_abs = qx & 0x7FFFFFFF
    qx_abs_u = fx.Uint32(qx_abs)
    denormal_mask = qx_abs_u < 0x3F800000
    normal_mask = (qx_abs_u < 0x40C00000) & (qx_abs_u >= 0x3F800000)

    denorm_f32 = qx_abs.bitcast(fx.Float32) + denorm_bias.bitcast(fx.Float32)
    denormal_x = denorm_f32.bitcast(fx.Int32) - denorm_bias

    mant_odd = fx.Int32((qx_abs_u >> 22) & 1)
    normal_x = qx_abs + 0xC11FFFFF + mant_odd
    normal_x = fx.Uint32(normal_x) >> 22

    e2m1 = normal_mask.select(normal_x, 7)
    e2m1 = denormal_mask.select(denormal_x, e2m1)
    return ((fx.Uint32(s) >> 28) | fx.Uint32(e2m1)).ir_value()


def _emit_f32_to_fp6(qx_f32, *, mbits, bias, max_bits):
    shift = 23 - mbits
    cmin = fx.Uint32((128 - bias) << 23)
    cmax = fx.Uint32(max_bits)
    # Adding this power of two rounds subnormals directly onto their RNE grid.
    cden = fx.Uint32((151 - bias - mbits) << 23)
    cnorm = fx.Uint32((((bias - 127) << 23) + (1 << (shift - 1)) - 1) & 0xFFFFFFFF)
    bits = fx.Float32(qx_f32).bitcast(fx.Uint32)
    sign = (bits & fx.Uint32(0x80000000)) >> 26
    magnitude = bits & fx.Uint32(0x7FFFFFFF)
    denormal = magnitude < cmin
    normal = magnitude < cmax
    denorm_f32 = magnitude.bitcast(fx.Float32) + cden.bitcast(fx.Float32)
    denorm_code = denorm_f32.bitcast(fx.Uint32) - cden
    odd = (magnitude >> shift) & fx.Uint32(1)
    normal_code = (magnitude + cnorm + odd) >> shift
    code = normal.select(normal_code, fx.Uint32(31))
    return sign | denormal.select(denorm_code, code)


def emit_f32_to_e2m3(qx_f32):
    """Convert scaled f32 to OCP FP6 E2M3, RNE with finite saturation.

    Returns an i32 six-bit code (sign in bit 5), including signed zero.
    """
    return _emit_f32_to_fp6(qx_f32, mbits=3, bias=1, max_bits=0x40F00000)


# Typed FP8 encode/decode remain unlowered in FlyDSL 0.3.4.1.
def emit_f32_to_fp8(first, second):
    """Pack two f32 values into the low two bytes of an FP8 dword."""
    return fx.Int32(
        fx.rocdl.cvt_pk_fp8_f32(T.i32, _raw(first), _raw(second), _raw(fx.Int32(0)), 0)
    )


def emit_fp8_to_f32(word, high=False):
    """Decode the selected two FP8 bytes from a packed dword."""
    return fx.Vector(fx.rocdl.cvt_pk_f32_fp8(T.f32x2, _raw(word), high))


def emit_f32_to_e2m3_native(first, second, scale):
    """Convert two 16-value f32 vectors to six packed FP6 dwords on gfx950."""
    from flydsl._mlir.dialects import rocdl as rocdl_dialect

    return fx.Vector(
        rocdl_dialect.cvt_scalef32_2xpk16_fp6_f32(
            T.vec(6, T.i32), _raw(first), _raw(second), _raw(scale)
        )
    )


def emit_amax_e8m0_native_scale(
    all_vals, *, wave_size, dtype=_D.FP8_E4M3, amax_gain=None
):
    """Reduce ``all_vals`` to the block amax (a max tree, then one
    ``shuffle_xor(16)`` with the peer lane), derive the E8M0 scale with
    :func:`emit_mx_e8m0_scale` and return the *forward* scale
    ``2^(e8m0-127)`` needed by native gfx1250 ``v_cvt_scalef32_pk8_*``
    instructions (HW divides by the scale internally).

    ``amax_gain`` is an optional f32 the block amax is multiplied by before the
    scale is derived. It exists so a caller whose block is a uniform multiple of
    what it holds in registers -- an MoE tile row scaled by one route weight, say
    -- can pay a single multiply here instead of one per element, and fold the
    reciprocal into the ``v_cvt_scalef32`` scale operand. Applied AFTER the peer
    reduction: every lane in a block shares the gain, so the order is
    equivalent, and keeping it off the shuffle's input shortens that dependency
    chain. Must be non-negative; pass ``abs()`` of a signed factor. A gain above
    one can in principle push the amax past FLT_MAX; the e8m0 exponent clamp in
    :func:`emit_mx_e8m0_scale` absorbs that rather than this function paying a
    second clamp per block.

    Returns:
        ``(scale_f32, e8m0_byte)`` — f32 forward scale and i8 E8M0 byte.
    """
    if not all_vals:
        raise ValueError("emit_amax_e8m0_native_scale needs at least one value")
    c_flt_max = fx.Float32(3.4028234663852886e38)

    # A tree, not a linear accumulate: a chain of N maxes is N deep and every
    # step stalls on the last (one s_delay_alu each), while a tree is log-deep
    # with independent maxes per level for the scheduler to interleave.
    #
    # Ternary groups rather than pairs: the AMDGPU backend contracts
    # max(max(a, b), c) into one v_max3_f32, so a group of three costs the same
    # single instruction a pair does. That is 8 instructions for 16 values
    # instead of 15, and three levels instead of four. If the contraction ever
    # stops firing this degrades to the pairwise count, never worse.
    #
    # No 0.0 seed: abs() already floors the inputs at zero, so it only bought an
    # extra level.
    level = [abs(fx.Float32(v)) for v in all_vals]
    while len(level) > 1:
        nxt = []
        for i in range(0, len(level), 3):
            grp = level[i : i + 3]
            acc = grp[0]
            for v in grp[1:]:
                acc = fx.maxnumf(acc, v)
            nxt.append(acc)
        level = nxt
    block_amax = fx.minnumf(level[0], c_flt_max)
    peer = block_amax.shuffle_xor(16, wave_size)
    block_amax = fx.maxnumf(block_amax, peer)
    if amax_gain is not None:
        block_amax = block_amax * fx.Float32(amax_gain)

    e8m0 = emit_mx_e8m0_scale(block_amax, dtype=dtype)
    scale_f32 = (fx.Int32(e8m0) << 23).bitcast(fx.Float32).ir_value()
    e8m0_byte = fx.Uint8(e8m0).ir_value()
    return scale_f32, e8m0_byte


def emit_cvt_scalef32_pk8_fp8_f32(src_v8f32, scale_f32, *, v2i32_ty, rocdl):
    """Native gfx1250 ``v_cvt_scalef32_pk8_fp8_f32``: 8 f32 -> 8 fp8 e4m3.

    ``src_v8f32`` is a ``vector<8, f32>`` ir.Value, ``scale_f32`` an f32 whose
    exponent is the e8m0 block scale (2^(e8m0-127)); the HW divides each input
    by it and RNE-packs 8 fp8 e4m3 bytes into a ``vector<2, i32>``.
    No bf16 round-trip — full f32 precision into the scaled conversion.
    """
    return rocdl.cvt_scalef32_pk8_fp8_f32(
        v2i32_ty,
        _raw(src_v8f32),
        _raw(scale_f32),
    )


def emit_cvt_scalef32_pk8_fp4_f32(src_v8f32, scale_f32, *, i32_ty, rocdl):
    """Native gfx1250 ``v_cvt_scalef32_pk8_fp4_f32``: 8 f32 -> 8 fp4 e2m1.

    Same contract as the fp8 form, except the eight 4-bit values pack into one
    i32 instead of two. Also no bf16 round-trip, which the ``_bf16`` variant
    below would cost -- and fp4 has too little mantissa to spend on that.
    """
    return rocdl.cvt_scalef32_pk8_fp4_f32(
        i32_ty,
        _raw(src_v8f32),
        _raw(scale_f32),
    )


def emit_cvt_scalef32_pk8_fp4_bf16(src_v8bf16, scale_f32, *, i32_ty):
    """Native gfx1250 scaled conversion of eight bf16 values to packed FP4."""
    return rocdl.cvt_scalef32_pk8_fp4_bf16(
        i32_ty,
        _raw(src_v8bf16),
        _raw(scale_f32),
    )


def emit_mxfp8_quant_bf16_words(words, reduce_amax=None):
    """Group-32 MXFP8 (e4m3, RoundUp) quant of bf16 values two to an i32 dword: the fused
    output-quant epilogue of the gfx950 4-wave and bmm GEMMs, bit-identical to
    ``per_1x32_mx_quant_hip`` of the bf16 output.

    ``words``: this lane's share of one 32-value group, an even count of ``fx.Int32``;
    ``reduce_amax(amax)`` folds in the other lanes' amax when the group spans several.
    Returns ``(codes, e8)``: the e4m3 bytes four to an ``fx.Int32`` (one per two words, in
    order) and the group's e8m0 byte as ``fx.Int32``. The scale is capped at 2^127 (0xFE)
    as ``mxfp8_cap_scale`` (csrc/include/mx_quant_utils.h) does, so a group holding an Inf
    (bf16 overflow) still matches the standalone quant byte for byte."""
    assert len(words) % 2 == 0, len(words)
    amax = fx.Float32(0.0)
    for w in words:
        # a bf16's f32 value: low half << 16, high half masked in place (exact)
        lo = (w << fx.Int32(16)).bitcast(fx.Float32)
        hi = (w & fx.Int32(-65536)).bitcast(fx.Float32)
        amax = fx.maxnumf(amax, abs(lo))
        amax = fx.maxnumf(amax, abs(hi))
    if reduce_amax is not None:
        amax = reduce_amax(amax)
    amax = fx.maxnumf(amax, fx.Float32(1e-10))
    e8 = emit_mx_e8m0_scale(amax, mode=_M.RoundUp, dtype=_D.FP8_E4M3)
    e8 = fx.min(fx.Int32(e8), fx.Int32(254))
    scale = (e8 << fx.Int32(23)).bitcast(fx.Float32)
    codes = []
    for d in range(len(words) // 2):
        pk = fx.full(2, 0, fx.Int16).ir_value()
        for half in range(2):
            pair = Vec.from_elements([words[2 * d + half]], fx.Int32).bitcast(
                fx.BFloat16
            )
            # raw rocdl: FlyDSL has no typed scaled bf16 -> fp8 convert; gfx950's
            # v_cvt_scalef32_pk_fp8_bf16 divides the pair by the power-of-two scale and
            # RNE-packs two e4m3 bytes into one half of the dword
            pk = rocdl.cvt_scalef32_pk_fp8_bf16(
                T.vec(2, T.i16), pk, pair.ir_value(), scale.ir_value(), half
            )
        codes.append(Vec(pk).bitcast(fx.Int32)[0])
    return codes, e8
