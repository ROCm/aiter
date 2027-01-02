# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import triton
import triton.language as tl
from triton.language.target_info import is_hip_cdna4

from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

_static_per_tensor_quant_fp8_i8_repr = make_kernel_repr(
    "_static_per_tensor_quant_fp8_i8_kernel",
    [
        "BLOCK_M",
        "BLOCK_N",
    ],
)


@triton.jit(repr=_static_per_tensor_quant_fp8_i8_repr)
def _static_per_tensor_quant_fp8_i8_kernel(
    qx_ptr,
    x_in_ptr,
    scale_in_ptr,
    rows: int,
    cols: int,
    stride_x_m,
    stride_x_n,
    stride_q_m,
    stride_q_n,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # Fold the block origin into the base pointers in int64 so only the in-tile
    # offsets, which always fit, stay 32-bit.
    start_m = tl.program_id(axis=0).to(tl.int64) * BLOCK_M
    start_n = tl.program_id(axis=1).to(tl.int64) * BLOCK_N
    x_in_ptr += start_m * stride_x_m + start_n * stride_x_n
    qx_ptr += start_m * stride_q_m + start_n * stride_q_n

    offs_m = tl.arange(0, BLOCK_M)[:, None]
    offs_n = tl.arange(0, BLOCK_N)[None, :]
    mask = (start_m + offs_m < rows) & (start_n + offs_n < cols)

    x = tl.load(
        x_in_ptr + offs_m * stride_x_m + offs_n * stride_x_n,
        mask=mask,
        cache_modifier=".cg",
    )

    scale = tl.load(scale_in_ptr)
    # This only applies NR on 1/scale which is much faster than NR on qx result,
    # while not hurting accuracy substantially
    qx = x * (1 / scale)

    tl.store(
        qx_ptr + offs_m * stride_q_m + offs_n * stride_q_n,
        qx.to(qx_ptr.dtype.element_ty),
        mask=mask,
    )


_dynamic_per_tensor_quant_fp8_i8_repr = make_kernel_repr(
    "_dynamic_per_tensor_quant_fp8_i8_kernel",
    [
        "NUM_COL_POW2",
    ],
)


@triton.jit(repr=_dynamic_per_tensor_quant_fp8_i8_repr)
def _dynamic_per_tensor_quant_fp8_i8_kernel(
    x_in_ptr,
    scale_out_ptr,
    cols: int,
    x_in_stride_r: int,
    NUM_COL_POW2: tl.constexpr,
    DTYPE_MAX: tl.constexpr,
):
    # int64: a row offset can reach 2**31 elements.
    pid = tl.program_id(axis=0).to(tl.int64)
    tl.assume(pid > 0)
    tl.assume(x_in_stride_r > 0)

    offs = pid * x_in_stride_r + tl.arange(0, NUM_COL_POW2)
    mask = tl.arange(0, NUM_COL_POW2) < cols
    x = tl.load(x_in_ptr + offs, mask=mask, cache_modifier=".cg")

    m = tl.max(tl.abs(x))
    tl.atomic_max(scale_out_ptr, m / DTYPE_MAX, sem="relaxed")


_dynamic_per_token_quant_fp8_i8_repr = make_kernel_repr(
    "_dynamic_per_token_quant_fp8_i8_kernel",
    [
        "NUM_COL_POW2",
        "SAME_ROW_STRIDE",
    ],
)


@triton.jit(repr=_dynamic_per_token_quant_fp8_i8_repr)
def _dynamic_per_token_quant_fp8_i8_kernel(
    qx_ptr,
    scale_out_ptr,
    x_in_ptr,
    cols: int,
    x_in_stride_r: int,
    qx_stride_r: int,
    NUM_COL_POW2: tl.constexpr,
    DTYPE_MAX: tl.constexpr,
    SAME_ROW_STRIDE: tl.constexpr,
):
    # int64: a row offset can reach 2**31 elements.
    pid = tl.program_id(axis=0).to(tl.int64)
    tl.assume(pid > 0)
    tl.assume(x_in_stride_r > 0)

    offs = tl.arange(0, NUM_COL_POW2)
    mask = offs < cols
    x_row_offs = pid * x_in_stride_r
    x = tl.load(x_in_ptr + x_row_offs + offs, mask=mask, cache_modifier=".cg")

    m = tl.max(tl.abs(x), axis=-1)
    scale_out = m.to(tl.float32) / DTYPE_MAX
    scale_recip = 1 / scale_out

    qx = x * scale_recip
    qx = qx.to(qx_ptr.dtype.element_ty)

    scale_offs = pid
    tl.store(scale_out_ptr + scale_offs, scale_out)

    # Equal row strides share one row offset. A second offset was slower on gfx1151
    # for FP8 output of shape (1024, 4096).
    if SAME_ROW_STRIDE:
        qx_row_offs = x_row_offs
    else:
        qx_row_offs = pid * qx_stride_r
    tl.store(qx_ptr + qx_row_offs + offs, qx, mask=mask, cache_modifier=".cs")


@triton.jit
def mxfp4_apply_quant_scale(x, scale_e8m0, quant_scale):
    """Scale values without flushing the raw E8M0 254 endpoint."""
    safe_scale = tl.where(scale_e8m0 == 254, tl.exp2(-126.0), quant_scale)
    scaled = x * safe_scale
    return tl.where(scale_e8m0 == 254, scaled * 0.5, scaled)


@triton.jit
def normalized_hadamard16(x, rows: tl.constexpr):
    """Apply normalized Hadamard-16 to the final dimension."""
    x = x * 0.25
    x_reshaped = tl.reshape(x, (rows, 8, 2, 1))
    x_permuted = tl.permute(x_reshaped, (0, 1, 3, 2))
    upper, lower = tl.split(x_permuted)
    x = tl.reshape(
        tl.permute(tl.join(upper + lower, upper - lower), (0, 1, 3, 2)),
        (rows, 16),
    )

    x_reshaped = tl.reshape(x, (rows, 4, 2, 2))
    x_permuted = tl.permute(x_reshaped, (0, 1, 3, 2))
    upper, lower = tl.split(x_permuted)
    x = tl.reshape(
        tl.permute(tl.join(upper + lower, upper - lower), (0, 1, 3, 2)),
        (rows, 16),
    )

    x_reshaped = tl.reshape(x, (rows, 2, 2, 4))
    x_permuted = tl.permute(x_reshaped, (0, 1, 3, 2))
    upper, lower = tl.split(x_permuted)
    x = tl.reshape(
        tl.permute(tl.join(upper + lower, upper - lower), (0, 1, 3, 2)),
        (rows, 16),
    )

    x_reshaped = tl.reshape(x, (rows, 1, 2, 8))
    x_permuted = tl.permute(x_reshaped, (0, 1, 3, 2))
    upper, lower = tl.split(x_permuted)
    return tl.reshape(
        tl.permute(tl.join(upper + lower, upper - lower), (0, 1, 3, 2)),
        (rows, 16),
    )


@triton.jit
def mxfp4_shuffled_data_offsets(
    rows,
    byte_cols,
    num_byte_cols,
    tile_rows: tl.constexpr,
    unit_bytes: tl.constexpr,
):
    """Return flat offsets for AITER's gfx950 shuffled B layout."""
    units_per_group: tl.constexpr = 4
    tile = rows // tile_rows
    row = rows % tile_rows
    unit = byte_cols // unit_bytes
    within_unit = byte_cols % unit_bytes
    group = unit // units_per_group
    rest = unit % units_per_group
    pair = rest // 2
    half = rest % 2
    groups = num_byte_cols // (unit_bytes * units_per_group)
    dst_unit = ((tile * groups + group) * 2 + pair) * (tile_rows * 2) + row * 2 + half
    return dst_unit * unit_bytes + within_unit


@triton.jit
def mxfp4_swizzled_scale_offsets(
    rows,
    cols,
    num_cols,
    stripe: tl.constexpr,
    kchunk: tl.constexpr,
):
    """Return flat offsets for AITER's gfx950 MX scale layout."""
    stripe_group = rows // stripe
    row_half = (rows % stripe) // (stripe // 2)
    row = rows % (stripe // 2)
    chunk = cols // kchunk
    col_half = (cols % kchunk) // (kchunk // 2)
    col = cols % (kchunk // 2)
    within = (
        (chunk * (kchunk // 2) + col) * (stripe * 2) + row * 4 + col_half * 2 + row_half
    )
    return stripe_group * (num_cols * stripe) + within


@triton.jit
def _mxfp4_scale_from_amax(amax):
    """Convert an FP32 absolute maximum to E8M0 and its reciprocal."""
    amax = amax.to(tl.int32, bitcast=True)
    amax = (amax + 0x200000).to(tl.uint32, bitcast=True) & 0xFF800000
    amax = amax.to(tl.float32, bitcast=True)
    scale_e8m0_unbiased = tl.log2(amax).floor() - 2
    # A biased value of 255 is E8M0 NaN, so 254 is the largest finite scale.
    scale_e8m0_unbiased = tl.clamp(scale_e8m0_unbiased, min=-127, max=127)

    bs_e8m0 = (scale_e8m0_unbiased + 127).to(tl.uint8)
    quant_scale = tl.exp2(-scale_e8m0_unbiased)
    return bs_e8m0, quant_scale


@triton.jit
def _mxfp4_ceil_scale_from_amax(
    amax,
    MAX_SCALE_E8M0: tl.constexpr = 254,
    AMAX_FLOOR: tl.constexpr = 6.0 * (2**-126),
):
    """E8M0 2^ceil(log2(max(amax, AMAX_FLOOR) / 6)), capped at MAX_SCALE_E8M0,
    and its reciprocal, exact from the exponent bits."""
    ratio = (tl.maximum(amax, AMAX_FLOOR) * (1.0 / 6.0)).to(tl.uint32, bitcast=True)
    bs_e8m0 = (ratio >> 23) & 0xFF
    # Round up if the mantissa is nonzero, unless the ratio is Inf or NaN.
    bs_e8m0 = tl.where(
        (bs_e8m0 < 0xFF) & ((ratio & 0x7FFFFF) != 0), bs_e8m0 + 1, bs_e8m0
    )
    # No finite amax goes past 253, so 254 leaves the scale (and the NaN 255 of
    # an inf / NaN amax) as is.
    if MAX_SCALE_E8M0 < 254:
        bs_e8m0 = tl.minimum(bs_e8m0, MAX_SCALE_E8M0)
    quant_scale = ((254 - bs_e8m0) << 23).to(tl.float32, bitcast=True)
    return bs_e8m0.to(tl.uint8), quant_scale


@triton.jit
def _mxfp4_quant_op(
    x,
    BLOCK_SIZE_N,
    BLOCK_SIZE_M,
    MXFP4_QUANT_BLOCK_SIZE,
    SCALING_MODE: tl.constexpr = 0,
    USE_ASM: tl.constexpr = False,
    ROUNDING_MODE: tl.constexpr = 0,
    MAX_SCALE_E8M0: tl.constexpr = 254,
):
    """
    Converts given x (in fp32) to mxfp4 format.
    x: [BLOCK_SIZE_M, BLOCK_SIZE_N], fp32
    SCALING_MODE: 0 is "even" (_mxfp4_scale_from_amax), 1 is "ceil"
    (_mxfp4_ceil_scale_from_amax), 2 is "roundup" (the same with the 1e-10
    amax floor of the HIP quant).
    USE_ASM: see _mxfp4_pack_op.
    ROUNDING_MODE: E2M1 ties go to nearest even (0) or away from zero (1).
    MAX_SCALE_E8M0: cap on the "ceil" and "roundup" scales, see
    _mxfp4_ceil_scale_from_amax.

    """
    NUM_QUANT_BLOCKS: tl.constexpr = BLOCK_SIZE_N // MXFP4_QUANT_BLOCK_SIZE
    x = x.reshape(BLOCK_SIZE_M, NUM_QUANT_BLOCKS, MXFP4_QUANT_BLOCK_SIZE)
    # Calculate scale
    amax = tl.max(tl.abs(x), axis=-1, keep_dims=True)
    if SCALING_MODE == 0:
        tl.static_assert(
            MAX_SCALE_E8M0 == 254, "MAX_SCALE_E8M0 needs SCALING_MODE 1 or 2"
        )
        bs_e8m0, quant_scale = _mxfp4_scale_from_amax(amax)
    elif SCALING_MODE == 1:
        bs_e8m0, quant_scale = _mxfp4_ceil_scale_from_amax(amax, MAX_SCALE_E8M0)
    else:
        tl.static_assert(SCALING_MODE == 2)
        bs_e8m0, quant_scale = _mxfp4_ceil_scale_from_amax(
            amax, MAX_SCALE_E8M0, AMAX_FLOOR=1e-10
        )

    # Compute quantized x
    qx = x * quant_scale
    x_fp4 = _mxfp4_pack_op(
        qx,
        BLOCK_SIZE_N,
        BLOCK_SIZE_M,
        MXFP4_QUANT_BLOCK_SIZE,
        USE_ASM,
        ROUNDING_MODE,
    )

    return x_fp4, bs_e8m0.reshape(BLOCK_SIZE_M, NUM_QUANT_BLOCKS)


@triton.jit
def _mxfp4_pack_op(
    qx,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    MXFP4_QUANT_BLOCK_SIZE: tl.constexpr,
    USE_ASM: tl.constexpr = False,
    ROUNDING_MODE: tl.constexpr = 0,
):
    """Round normalized FP32 values to E2M1 and pack adjacent columns.
    USE_ASM opts in to the gfx950 instruction where there is one; the default
    is the bit arithmetic. ROUNDING_MODE: see _mxfp4_pack_bits."""
    tl.static_assert(
        not USE_ASM or ROUNDING_MODE == 0,
        "USE_ASM only rounds ties to nearest even (ROUNDING_MODE=0)",
    )
    if USE_ASM and is_hip_cdna4():
        x_fp4 = _mxfp4_pack_cvt(qx, BLOCK_SIZE_N, BLOCK_SIZE_M)
    else:
        x_fp4 = _mxfp4_pack_bits(
            qx, BLOCK_SIZE_N, BLOCK_SIZE_M, MXFP4_QUANT_BLOCK_SIZE, ROUNDING_MODE
        )
    return x_fp4


@triton.jit
def _mxfp4_pack_cvt(
    qx,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
):
    """_mxfp4_pack_bits in one gfx950 instruction per pair: the same byte for
    every non-NaN input."""
    lo, hi = tl.split(qx.reshape(BLOCK_SIZE_M, BLOCK_SIZE_N // 2, 2))
    return tl.inline_asm_elementwise(
        "v_cvt_scalef32_pk_fp4_f32 $0, $1, $2, $3",
        "=v,v,v,v",
        args=[lo, hi, 1.0],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    ).to(tl.uint8)


@triton.jit
def _mxfp4_pack_bits(
    qx,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    MXFP4_QUANT_BLOCK_SIZE: tl.constexpr,
    ROUNDING_MODE: tl.constexpr = 0,
):
    """Round normalized FP32 values to E2M1 and pack adjacent columns.
    ROUNDING_MODE: ties go to nearest even (0, as v_cvt_scalef32_pk_fp4_f32)
    or away from zero (1)."""
    EXP_BIAS_FP32: tl.constexpr = 127
    EXP_BIAS_FP4: tl.constexpr = 1
    EBITS_F32: tl.constexpr = 8
    EBITS_FP4: tl.constexpr = 2
    MBITS_F32: tl.constexpr = 23
    MBITS_FP4: tl.constexpr = 1

    max_normal: tl.constexpr = 6
    min_normal: tl.constexpr = 1
    NUM_QUANT_BLOCKS: tl.constexpr = BLOCK_SIZE_N // MXFP4_QUANT_BLOCK_SIZE

    # MXFP4 E2M1 values are encoded as sign, two exponent bits and one
    # mantissa bit. Adjacent logical columns share one output byte.
    qx = qx.to(tl.uint32, bitcast=True)

    # Extract sign
    s = qx & 0x80000000
    # Set everything to positive, will add sign back at the end
    qx = qx ^ s

    qx_fp32 = qx.to(tl.float32, bitcast=True)
    saturate_mask = qx_fp32 >= max_normal
    denormal_mask = (not saturate_mask) & (qx_fp32 < min_normal)
    normal_mask = not (saturate_mask | denormal_mask)

    # Denormal numbers
    denorm_exp: tl.constexpr = (
        (EXP_BIAS_FP32 - EXP_BIAS_FP4) + (MBITS_F32 - MBITS_FP4) + 1
    )
    denorm_mask_int: tl.constexpr = denorm_exp << MBITS_F32
    denorm_mask_float: tl.constexpr = tl.cast(denorm_mask_int, tl.float32, bitcast=True)

    if ROUNDING_MODE == 0:
        denormal_x = qx_fp32 + denorm_mask_float
        denormal_x = denormal_x.to(tl.uint32, bitcast=True)
        denormal_x -= denorm_mask_int
        denormal_x = denormal_x.to(tl.uint8)
    else:
        tl.static_assert(ROUNDING_MODE == 1)
        # Codes 0, 1 and 2 are 0, 0.5 and 1; the ties 0.25 and 0.75 go up.
        denormal_x = (qx_fp32 >= 0.25).to(tl.uint8) + (qx_fp32 >= 0.75).to(tl.uint8)

    # Normal numbers
    normal_x = qx
    # resulting mantissa is odd
    mant_odd = (normal_x >> (MBITS_F32 - MBITS_FP4)) & 1
    # update exponent, rounding bias part 1
    val_to_add = ((EXP_BIAS_FP4 - EXP_BIAS_FP32) << MBITS_F32) + (1 << 21) - 1
    normal_x += val_to_add
    # rounding bias part 2
    if ROUNDING_MODE == 0:
        normal_x += mant_odd
    else:
        # The bias is then exactly half a step, so a tie always carries.
        normal_x += 1
    # take the bits!
    normal_x = normal_x >> (MBITS_F32 - MBITS_FP4)
    normal_x = normal_x.to(tl.uint8)

    # Merge results
    e2m1_value = tl.full(qx.type.get_block_shapes(), 0x7, dtype=tl.uint8)
    e2m1_value = tl.where(normal_mask, normal_x, e2m1_value)
    e2m1_value = tl.where(denormal_mask, denormal_x, e2m1_value)
    # add sign back
    sign_lp = s >> (MBITS_F32 + EBITS_F32 - MBITS_FP4 - EBITS_FP4)
    sign_lp = sign_lp.to(tl.uint8)
    e2m1_value = e2m1_value | sign_lp
    e2m1_value = tl.reshape(
        e2m1_value, [BLOCK_SIZE_M, NUM_QUANT_BLOCKS, MXFP4_QUANT_BLOCK_SIZE // 2, 2]
    )
    evens, odds = tl.split(e2m1_value)
    x_fp4 = evens | (odds << 4)
    return x_fp4.reshape(BLOCK_SIZE_M, BLOCK_SIZE_N // 2)


@triton.jit
def _nvfp4_quant_op(
    x,
    BLOCK_SIZE_N,
    BLOCK_SIZE_M,
    NVFP4_QUANT_BLOCK_SIZE,
):
    """
    Converts given x (in fp32) to nvfp4 format.
    x: [BLOCK_SIZE_M, BLOCK_SIZE_N], fp32

    """
    EXP_BIAS_FP32: tl.constexpr = 127
    EXP_BIAS_FP4: tl.constexpr = 1
    EBITS_F32: tl.constexpr = 8
    EBITS_FP4: tl.constexpr = 2
    MBITS_F32: tl.constexpr = 23
    MBITS_FP4: tl.constexpr = 1

    max_normal: tl.constexpr = 6
    min_normal: tl.constexpr = 1

    NUM_QUANT_BLOCKS: tl.constexpr = BLOCK_SIZE_N // NVFP4_QUANT_BLOCK_SIZE
    x = x.reshape(BLOCK_SIZE_M, NUM_QUANT_BLOCKS, NVFP4_QUANT_BLOCK_SIZE)
    # Calculate scale
    amax = tl.max(tl.abs(x), axis=-1, keep_dims=True)
    scale_e4m3 = amax.to(tl.float32) / 6.0
    quant_scale = 1.0 / scale_e4m3

    # Compute quantized x
    qx = x * quant_scale

    # Convert quantized fp32 tensor to uint32 before converting to nvfp4 format
    # Note: NVFP4  S:1-bit, E:2-bit, M:1-bit
    #   Zeros: S000 -> +/-0
    #   Denormal Numbers: S001 -> +/- 0.5
    #   Normal Numbers:
    #           S010 -> +/- 1.0
    #           S011 -> +/- 1.5
    #           S100 -> +/- 2.0
    #           S101 -> +/- 3.0
    #           S110 -> +/- 4.0
    #           S111 -> +/- 6.0
    qx = qx.to(tl.uint32, bitcast=True)

    # Extract sign
    s = qx & 0x80000000
    # Set everything to positive, will add sign back at the end
    qx = qx ^ s

    qx_fp32 = qx.to(tl.float32, bitcast=True)
    saturate_mask = qx_fp32 >= max_normal
    denormal_mask = (not saturate_mask) & (qx_fp32 < min_normal)
    normal_mask = not (saturate_mask | denormal_mask)

    # Denormal numbers
    denorm_exp: tl.constexpr = (
        (EXP_BIAS_FP32 - EXP_BIAS_FP4) + (MBITS_F32 - MBITS_FP4) + 1
    )
    denorm_mask_int: tl.constexpr = denorm_exp << MBITS_F32
    denorm_mask_float: tl.constexpr = tl.cast(denorm_mask_int, tl.float32, bitcast=True)

    denormal_x = qx_fp32 + denorm_mask_float
    denormal_x = denormal_x.to(tl.uint32, bitcast=True)
    denormal_x -= denorm_mask_int
    denormal_x = denormal_x.to(tl.uint8)

    # Normal numbers
    normal_x = qx
    # resulting mantissa is odd
    mant_odd = (normal_x >> (MBITS_F32 - MBITS_FP4)) & 1
    # update exponent, rounding bias part 1
    val_to_add = ((EXP_BIAS_FP4 - EXP_BIAS_FP32) << MBITS_F32) + (1 << 21) - 1
    normal_x += val_to_add
    # rounding bias part 2
    normal_x += mant_odd
    # take the bits!
    normal_x = normal_x >> (MBITS_F32 - MBITS_FP4)
    normal_x = normal_x.to(tl.uint8)

    # Merge results. Built from qx so it keeps qx's layout when called from a Gluon kernel.
    e2m1_value = (qx * 0 + 0x7).to(tl.uint8)
    e2m1_value = tl.where(normal_mask, normal_x, e2m1_value)
    e2m1_value = tl.where(denormal_mask, denormal_x, e2m1_value)
    # add sign back
    sign_lp = s >> (MBITS_F32 + EBITS_F32 - MBITS_FP4 - EBITS_FP4)
    sign_lp = sign_lp.to(tl.uint8)
    e2m1_value = e2m1_value | sign_lp
    e2m1_value = tl.reshape(
        e2m1_value, [BLOCK_SIZE_M, NUM_QUANT_BLOCKS, NVFP4_QUANT_BLOCK_SIZE // 2, 2]
    )
    evens, odds = tl.split(e2m1_value)
    x_fp4 = evens | (odds << 4)
    x_fp4 = x_fp4.reshape(BLOCK_SIZE_M, BLOCK_SIZE_N // 2)

    return x_fp4, scale_e4m3.reshape(BLOCK_SIZE_M, NUM_QUANT_BLOCKS)


@triton.jit
def _mxfp4_e8m0_to_fp32(scales):
    """Decode E8M0, including raw zero's exact value of 2^-127."""
    scale_bits = scales.to(tl.uint32) << 23
    scale_bits = tl.where(scales == 0, 0x00400000, scale_bits)
    return scale_bits.to(tl.float32, bitcast=True)


@triton.jit
def _mxfp4_sr_random_words(
    rows,
    pid_n,
    N,
    philox_seed,
    philox_offset,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
):
    """Generate one random word per packed pair from non-overlapping counters."""
    COUNTERS_PER_TILE_ROW: tl.constexpr = BLOCK_SIZE_N // 8
    rows_u64 = rows.to(tl.uint64)
    pid_n_u64 = tl.cast(pid_n, tl.uint64)
    counter_cols_u64 = pid_n_u64 * COUNTERS_PER_TILE_ROW + tl.arange(
        0, COUNTERS_PER_TILE_ROW
    ).to(tl.uint64)
    counters_per_row = tl.cast(N // 8, tl.uint64)
    offsets = (
        tl.cast(philox_offset, tl.uint64)
        + rows_u64[:, None] * counters_per_row
        + counter_cols_u64[None, :]
    )
    r0, r1, r2, r3 = tl.randint4x(philox_seed, offsets)
    return tl.join(tl.join(r0, r1), tl.join(r2, r3)).reshape(
        BLOCK_SIZE_M, BLOCK_SIZE_N // 2
    )


@triton.jit
def _mxfp4_sr_pack(
    x,
    scales,
    random_words,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    MXFP4_QUANT_BLOCK_SIZE: tl.constexpr,
):
    """Pack pairs with gfx950 stochastic scaled E2M1 conversion."""
    HALF_BLOCK_SIZE_N: tl.constexpr = BLOCK_SIZE_N // 2
    HALF_QUANT_BLOCK_SIZE: tl.constexpr = MXFP4_QUANT_BLOCK_SIZE // 2
    NUM_QUANT_BLOCKS: tl.constexpr = BLOCK_SIZE_N // MXFP4_QUANT_BLOCK_SIZE

    x0, x1 = tl.split(x.reshape(BLOCK_SIZE_M, HALF_BLOCK_SIZE_N, 2))
    scale_fp32 = _mxfp4_e8m0_to_fp32(scales)
    scale_fp32 = (
        scale_fp32.expand_dims(axis=2)
        .broadcast_to(BLOCK_SIZE_M, NUM_QUANT_BLOCKS, HALF_QUANT_BLOCK_SIZE)
        .reshape(BLOCK_SIZE_M, HALF_BLOCK_SIZE_N)
    )

    if x0.type.element_ty == tl.float32:
        packed_input = (x1.to(tl.uint32, bitcast=True).to(tl.uint64) << 32) | x0.to(
            tl.uint32, bitcast=True
        )
        packed = tl.inline_asm_elementwise(
            asm="v_cvt_scalef32_sr_pk_fp4_f32 $0, $1, $2, $3 op_sel:[0,0,0,0];",
            constraints="=&v,v,v,v",
            args=[packed_input, random_words, scale_fp32],
            dtype=tl.uint32,
            is_pure=True,
            pack=1,
        )
    else:
        tl.static_assert(x0.type.element_ty == tl.bfloat16)
        packed_input = (x1.to(tl.uint16, bitcast=True).to(tl.uint32) << 16) | x0.to(
            tl.uint16, bitcast=True
        )
        packed = tl.inline_asm_elementwise(
            asm="v_cvt_scalef32_sr_pk_fp4_bf16 $0, $1, $2, $3 op_sel:[0,0,0,0];",
            constraints="=&v,v,v,v",
            args=[packed_input, random_words, scale_fp32],
            dtype=tl.uint32,
            is_pure=True,
            pack=1,
        )

    return (packed & 0xFF).to(tl.uint8).reshape(BLOCK_SIZE_M, HALF_BLOCK_SIZE_N)


_dynamic_mxfp4_quant_repr = make_kernel_repr(
    "_dynamic_mxfp4_quant_kernel",
    [
        "BLOCK_SIZE_M",
        "BLOCK_SIZE_N",
        "NUM_ITER",
        "NUM_STAGES",
        "MXFP4_QUANT_BLOCK_SIZE",
        "EVEN_M_N",
        "SCALING_MODE",
        "USE_SR",
        "num_warps",
    ],
)


@triton.heuristics(
    {
        "EVEN_M_N": lambda args: args["M"] % args["BLOCK_SIZE_M"] == 0
        and args["N"] % (args["BLOCK_SIZE_N"] * args["NUM_ITER"]) == 0,
    }
)
@triton.jit(repr=_dynamic_mxfp4_quant_repr)
def _dynamic_mxfp4_quant_kernel(
    x_ptr,
    x_fp4_ptr,
    bs_ptr,
    stride_x_m_in,
    stride_x_n_in,
    stride_x_fp4_m_in,
    stride_x_fp4_n_in,
    stride_bs_m_in,
    stride_bs_n_in,
    M,
    N,
    philox_seed,
    philox_offset,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    NUM_ITER: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    MXFP4_QUANT_BLOCK_SIZE: tl.constexpr,
    EVEN_M_N: tl.constexpr,
    SCALING_MODE: tl.constexpr,
    USE_SR: tl.constexpr,
    # Keep the launch warp count in the repr for traceable specializations.
    num_warps: tl.constexpr,
):
    if USE_SR:
        tl.static_assert(
            x_ptr.type.element_ty == tl.float32 or x_ptr.type.element_ty == tl.bfloat16
        )
        tl.static_assert(BLOCK_SIZE_N % MXFP4_QUANT_BLOCK_SIZE == 0)
        tl.static_assert(SCALING_MODE == 0, "USE_SR needs SCALING_MODE=0")

    pid_m = tl.program_id(0)
    start_n = tl.program_id(1) * NUM_ITER
    if USE_SR:
        loop_limit = tl.cdiv(N, BLOCK_SIZE_N)
    else:
        loop_limit = N
    stride_x_m = tl.cast(stride_x_m_in, tl.int64)
    stride_x_n = tl.cast(stride_x_n_in, tl.int64)
    stride_x_fp4_m = tl.cast(stride_x_fp4_m_in, tl.int64)
    stride_x_fp4_n = tl.cast(stride_x_fp4_n_in, tl.int64)
    stride_bs_m = tl.cast(stride_bs_m_in, tl.int64)
    stride_bs_n = tl.cast(stride_bs_n_in, tl.int64)

    NUM_QUANT_BLOCKS: tl.constexpr = BLOCK_SIZE_N // MXFP4_QUANT_BLOCK_SIZE

    for pid_n in tl.range(
        start_n,
        min(start_n + NUM_ITER, loop_limit),
        num_stages=NUM_STAGES,
    ):
        x_offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        x_offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        x_offs = x_offs_m[:, None] * stride_x_m + x_offs_n[None, :] * stride_x_n

        if USE_SR:
            if EVEN_M_N:
                x = tl.load(x_ptr + x_offs, cache_modifier=".cg")
            else:
                x_mask = (x_offs_m < M)[:, None] & (x_offs_n < N)[None, :]
                x = tl.load(
                    x_ptr + x_offs,
                    mask=x_mask,
                    other=0.0,
                    cache_modifier=".cg",
                )

            x_grouped = x.to(tl.float32).reshape(
                BLOCK_SIZE_M, NUM_QUANT_BLOCKS, MXFP4_QUANT_BLOCK_SIZE
            )
            amax = tl.max(tl.abs(x_grouped), axis=-1, keep_dims=True)
            bs_e8m0, _ = _mxfp4_scale_from_amax(amax)
            bs_e8m0 = bs_e8m0.reshape(BLOCK_SIZE_M, NUM_QUANT_BLOCKS)
            random_words = _mxfp4_sr_random_words(
                x_offs_m,
                pid_n,
                N,
                philox_seed,
                philox_offset,
                BLOCK_SIZE_M=BLOCK_SIZE_M,
                BLOCK_SIZE_N=BLOCK_SIZE_N,
            )
            out_tensor = _mxfp4_sr_pack(
                x,
                bs_e8m0,
                random_words,
                BLOCK_SIZE_M=BLOCK_SIZE_M,
                BLOCK_SIZE_N=BLOCK_SIZE_N,
                MXFP4_QUANT_BLOCK_SIZE=MXFP4_QUANT_BLOCK_SIZE,
            )
        else:
            if EVEN_M_N:
                x = tl.load(x_ptr + x_offs, cache_modifier=".cg").to(tl.float32)
            else:
                x_mask = (x_offs_m < M)[:, None] & (x_offs_n < N)[None, :]
                x = tl.load(x_ptr + x_offs, mask=x_mask, cache_modifier=".cg").to(
                    tl.float32
                )

            out_tensor, bs_e8m0 = _mxfp4_quant_op(
                x, BLOCK_SIZE_N, BLOCK_SIZE_M, MXFP4_QUANT_BLOCK_SIZE, SCALING_MODE
            )

        out_offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        out_offs_n = pid_n * BLOCK_SIZE_N // 2 + tl.arange(0, BLOCK_SIZE_N // 2)
        out_offs = (
            out_offs_m[:, None] * stride_x_fp4_m + out_offs_n[None, :] * stride_x_fp4_n
        )
        bs_offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        bs_offs_n = pid_n * NUM_QUANT_BLOCKS + tl.arange(0, NUM_QUANT_BLOCKS)
        bs_offs = bs_offs_m[:, None] * stride_bs_m + bs_offs_n[None, :] * stride_bs_n

        if EVEN_M_N:
            tl.store(x_fp4_ptr + out_offs, out_tensor)
            tl.store(bs_ptr + bs_offs, bs_e8m0)
        else:
            out_mask = (out_offs_m < M)[:, None] & (out_offs_n < (N // 2))[None, :]
            bs_mask = (bs_offs_m < M)[:, None] & (
                bs_offs_n < (N + MXFP4_QUANT_BLOCK_SIZE - 1) // MXFP4_QUANT_BLOCK_SIZE
            )[None, :]
            tl.store(x_fp4_ptr + out_offs, out_tensor, mask=out_mask)
            tl.store(bs_ptr + bs_offs, bs_e8m0, mask=bs_mask)


_dynamic_mxfp4_quant_blockscale_repr = make_kernel_repr(
    "_dynamic_mxfp4_quant_blockscale_kernel",
    [
        "BLOCK_SIZE",
    ],
)


@triton.jit(repr=_dynamic_mxfp4_quant_blockscale_repr)
def _dynamic_mxfp4_quant_blockscale_kernel(
    x_ptr,
    x_fp4_ptr,
    bs_ptr,
    stride_x_m_in,
    stride_x_n_in,
    stride_x_fp4_m_in,
    stride_x_fp4_n_in,
    stride_bs_m_in,
    stride_bs_n_in,
    BLOCK_SIZE: tl.constexpr,
):
    """Quantize one 32x32 input tile with one shared E8M0 scale."""
    tl.static_assert(BLOCK_SIZE == 32)

    pid_m = tl.cast(tl.program_id(0), tl.int64)
    pid_n = tl.cast(tl.program_id(1), tl.int64)

    stride_x_m = tl.cast(stride_x_m_in, tl.int64)
    stride_x_n = tl.cast(stride_x_n_in, tl.int64)
    stride_x_fp4_m = tl.cast(stride_x_fp4_m_in, tl.int64)
    stride_x_fp4_n = tl.cast(stride_x_fp4_n_in, tl.int64)
    stride_bs_m = tl.cast(stride_bs_m_in, tl.int64)
    stride_bs_n = tl.cast(stride_bs_n_in, tl.int64)

    offsets_m = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offsets_n = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(
        x_ptr + offsets_m[:, None] * stride_x_m + offsets_n[None, :] * stride_x_n,
        cache_modifier=".cg",
    ).to(tl.float32)

    row_amax = tl.max(tl.abs(x), axis=1)
    tile_amax = tl.max(row_amax, axis=0)
    bs_e8m0, quant_scale = _mxfp4_scale_from_amax(tile_amax)

    # Avoid the gfx950 flush of exp2(-127) by applying exp2(-126) and 0.5 separately.
    safe_quant_scale = tl.where(bs_e8m0 == 254, tl.exp2(-126.0), quant_scale)
    x_scaled = x * safe_quant_scale
    x_scaled = tl.where(bs_e8m0 == 254, x_scaled * 0.5, x_scaled)
    x_grouped = x_scaled.reshape(BLOCK_SIZE, 1, BLOCK_SIZE)
    x_fp4 = _mxfp4_pack_op(
        x_grouped,
        BLOCK_SIZE,
        BLOCK_SIZE,
        BLOCK_SIZE,
    )

    offsets_n_packed = pid_n * (BLOCK_SIZE // 2) + tl.arange(0, BLOCK_SIZE // 2)
    tl.store(
        x_fp4_ptr
        + offsets_m[:, None] * stride_x_fp4_m
        + offsets_n_packed[None, :] * stride_x_fp4_n,
        x_fp4,
    )
    tl.store(bs_ptr + pid_m * stride_bs_m + pid_n * stride_bs_n, bs_e8m0)


# MXFP8 (1x32 e8m0) quant: derives a per-block uint8 e8m0 scale + FP8 e4m3
# values. The bit-trick (bitcast amax to int32, add 0x200000, mask 0xFF800000,
# bitcast back to fp32) rounds amax up to a power of 2; log2(amax).floor() -
# LOG2_DTYPE_MAX is the unbiased e8m0 exponent (8 for OCP e4m3fn, 7 for fnuz).


@triton.jit
def _mxfp8_quant_op(
    x_grouped,
    QUANT_AXIS: tl.constexpr,
    LOG2_DTYPE_MAX: tl.constexpr = 8,
    AMAX_FLOOR: tl.constexpr = 0.0,
):
    """Shared MXFP8 (1x32 e8m0) scale derivation.

    Given a fp32 tile where the QUANT_AXIS dim is sized QUANT_BLOCK_SIZE (=32),
    returns (scale_e8m0, quant_scale): the per-group uint8 e8m0 scale and the
    matching fp32 multiplicative scale. Both outputs keep QUANT_AXIS with size 1
    so they broadcast against the input for in-place quantization.
    AMAX_FLOOR > 0 floors each group's amax (none by default).
    """
    amax = tl.max(tl.abs(x_grouped), axis=QUANT_AXIS, keep_dims=True)
    if AMAX_FLOOR > 0:
        amax = tl.maximum(amax, AMAX_FLOOR)
    amax_i32 = amax.to(tl.int32, bitcast=True)
    amax_i32 = (amax_i32 + 0x200000).to(tl.uint32, bitcast=True) & 0xFF800000
    amax_p2 = amax_i32.to(tl.float32, bitcast=True)
    scale_unbiased = tl.log2(amax_p2).floor() - LOG2_DTYPE_MAX
    scale_unbiased = tl.clamp(scale_unbiased, min=-127, max=127)
    scale_e8m0 = (scale_unbiased.to(tl.int32) + 127).to(tl.uint8)
    quant_scale = tl.exp2(-scale_unbiased)
    return scale_e8m0, quant_scale


_dynamic_mxfp8_quant_repr = make_kernel_repr(
    "_dynamic_mxfp8_quant_kernel",
    [
        "BLOCK_SIZE_N",
        "QUANT_BLOCK_SIZE",
    ],
)


@triton.jit(repr=_dynamic_mxfp8_quant_repr)
def _dynamic_mxfp8_quant_kernel(
    x_ptr,
    y_ptr,
    s_ptr,
    M,
    N,
    stride_xm,
    stride_xn,
    stride_ym,
    stride_yn,
    stride_sm,
    stride_sn,
    BLOCK_SIZE_N: tl.constexpr,  # power-of-2 covering full N
    QUANT_BLOCK_SIZE: tl.constexpr,  # =32
    NUM_PRGMS: tl.constexpr,  # row-loop range (usually =M)
    LOG2_DTYPE_MAX: tl.constexpr = 8,
):
    """
    Per-1x32 MXFP8 quant. One program per row, holding the full row in
    registers so a single launch handles all K-groups. Mirrors
    _fused_rms_mxfp8_kernel shape (in fused_mxfp8_quant.py) and minimizes
    grid overhead.
    """
    row_start = tl.program_id(0)
    col_offsets = tl.arange(0, BLOCK_SIZE_N)
    mask = col_offsets < N
    n_groups: tl.constexpr = BLOCK_SIZE_N // QUANT_BLOCK_SIZE

    for row_idx in tl.range(row_start, M, NUM_PRGMS, num_stages=2):
        # row_idx * stride_xm can exceed int32 for stacked expert weights.
        row_idx = row_idx.to(tl.int64)
        x = tl.load(
            x_ptr + row_idx * stride_xm + col_offsets * stride_xn,
            mask=mask,
            other=0.0,
        ).to(tl.float32)

        # (BLOCK_SIZE_N,) -> (n_groups, QUANT_BLOCK_SIZE)
        x_2d = tl.reshape(x, (n_groups, QUANT_BLOCK_SIZE))
        scale_e8m0, quant_scale = _mxfp8_quant_op(
            x_2d, QUANT_AXIS=1, LOG2_DTYPE_MAX=LOG2_DTYPE_MAX
        )

        qx_2d = x_2d * quant_scale
        qx = tl.reshape(qx_2d, (BLOCK_SIZE_N,))
        y = qx.to(y_ptr.type.element_ty)

        tl.store(
            y_ptr + row_idx * stride_ym + col_offsets * stride_yn,
            y,
            mask=mask,
        )

        group_offsets = tl.arange(0, n_groups)
        group_mask = group_offsets < (N // QUANT_BLOCK_SIZE)
        scale_flat = tl.reshape(scale_e8m0, (n_groups,))
        tl.store(
            s_ptr + row_idx * stride_sm + group_offsets * stride_sn,
            scale_flat,
            mask=group_mask,
        )


_dynamic_mxfp8_quant_n32k4_mbn_repr = make_kernel_repr(
    "_dynamic_mxfp8_quant_n32k4_mbn_kernel",
    [
        "BLOCK_SIZE_N",
        "QUANT_BLOCK_SIZE",
    ],
)


@triton.jit(repr=_dynamic_mxfp8_quant_n32k4_mbn_repr)
def _dynamic_mxfp8_quant_n32k4_mbn_kernel(
    x_ptr,
    y_ptr,
    s_ptr,
    R,  # total rows = M_tok * B
    N,  # K
    B,  # batch (n_groups in the mbn sense; here the middle dim)
    stride_xm,
    stride_xn,
    stride_ym,
    stride_yn,
    S_SUPER,  # (K//32)*32 = bytes per (super, batch) e8m0 block
    BLOCK_SIZE_N: tl.constexpr,  # power-of-2 covering full N
    QUANT_BLOCK_SIZE: tl.constexpr,  # =32
    NUM_PRGMS: tl.constexpr,
):
    """Per-1x32 MXFP8 quant that writes the e8m0 scale *directly* in the n32k4
    (mbn) layout the batched a8w4 kernel reads -- fusing the quant + scale
    preshuffle so no separate transpose/permute copies are needed.

    Input rows are ordered ``r = m*B + b`` (mbn: [M_tok, B, K] contiguous).
    The fp8 payload is written row-major (== mbn [M_tok, B, K]).  The scale for
    (row m, batch b, group g) lands at::

        s[(super*B + b)*S_SUPER + (g//4)*128 + (m%32)*4 + (g%4)]

    with ``super = m//32`` -- i.e. the [M_tok//32, B, (K//32)*32] n32k4 buffer
    (column order ``remain_k*128 + row32*4 + r``, matching shuffle_scale_n32k4).
    The destination buffer must be pre-zeroed so padded (m >= M_tok) supers are
    benign.
    """
    row_start = tl.program_id(0)
    col_offsets = tl.arange(0, BLOCK_SIZE_N)
    mask = col_offsets < N
    n_groups: tl.constexpr = BLOCK_SIZE_N // QUANT_BLOCK_SIZE

    for row_idx in tl.range(row_start, R, NUM_PRGMS, num_stages=2):
        # int64: a row offset can reach 2**31 elements.
        row_idx_i64 = row_idx.to(tl.int64)
        x = tl.load(
            x_ptr + row_idx_i64 * stride_xm + col_offsets * stride_xn,
            mask=mask,
            other=0.0,
        ).to(tl.float32)

        x_2d = tl.reshape(x, (n_groups, QUANT_BLOCK_SIZE))
        scale_e8m0, quant_scale = _mxfp8_quant_op(x_2d, QUANT_AXIS=1)

        qx_2d = x_2d * quant_scale
        qx = tl.reshape(qx_2d, (BLOCK_SIZE_N,))
        y = qx.to(y_ptr.type.element_ty)
        tl.store(
            y_ptr + row_idx_i64 * stride_ym + col_offsets * stride_yn,
            y,
            mask=mask,
        )

        # Decompose the flat mbn row into (token m, batch b) and scatter each
        # group's e8m0 byte to its n32k4 destination.
        m = row_idx // B
        b = row_idx % B
        super_idx = m // 32
        row32 = m % 32
        base = (super_idx * B + b) * S_SUPER + row32 * 4

        g = tl.arange(0, n_groups)
        group_mask = g < (N // QUANT_BLOCK_SIZE)
        dst = base + (g // 4) * 128 + (g % 4)
        scale_flat = tl.reshape(scale_e8m0, (n_groups,))
        tl.store(s_ptr + dst, scale_flat, mask=group_mask)


# Transcoder: (FP8 fnuz, fp32 1x128 scale) -> (FP8 fn, e8m0 1x32 scale).
# Replaces the Python dequant+requant cascade (fp32 cast + multiply + bf16 cast
# + per_1x32_mxfp8 quant) used in linear.py's MXFP8 fallback path for MLA wq_b
# when q_norm emits the legacy fp8 fnuz + fp32 1x128 format.
#
# In: x_fp8_fnuz (M, N) — fp8 e4m3fnuz bits (interpreted with bias 8 -> value)
#     x_scale_fp32 (M, N//128) — fp32 per-token-block scale
# Out: y_fp8_fn (M, N) — fp8 e4m3fn bits (NV format, bias 7)
#      y_scale_e8m0 (M, N//32) — uint8 e8m0 (1x32 MX scale)


_fp8_legacy_to_mxfp8_repr = make_kernel_repr(
    "_fp8_legacy_to_mxfp8_kernel",
    [
        "BLOCK_SIZE_M",
        "QUANT_BLOCK_SIZE",
        "LEGACY_BLOCK_SIZE",
    ],
)


@triton.jit(repr=_fp8_legacy_to_mxfp8_repr)
def _fp8_legacy_to_mxfp8_kernel(
    x_fnuz_ptr,
    x_scale_fp32_ptr,
    y_fn_ptr,
    y_scale_e8m0_ptr,
    M,
    N,
    stride_xm,
    stride_xn,
    stride_xsm,
    stride_xsn,
    stride_ym,
    stride_yn,
    stride_ysm,
    stride_ysn,
    BLOCK_SIZE_M: tl.constexpr,
    QUANT_BLOCK_SIZE: tl.constexpr,  # =32 (MXFP8 group)
    LEGACY_BLOCK_SIZE: tl.constexpr,  # =128 (input scale group)
):
    """
    One program per (BLOCK_SIZE_M rows, QUANT_BLOCK_SIZE-element column window).
    For each 1x32 block, dequantize fnuz fp8 values using the corresponding
    1x128 fp32 scale, derive the e8m0 (1x32) scale, then re-quantize to fp8 fn.
    """
    # int64: a row offset can reach 2**31 elements.
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * QUANT_BLOCK_SIZE + tl.arange(0, QUANT_BLOCK_SIZE)

    x_offs = offs_m[:, None] * stride_xm + offs_n[None, :] * stride_xn
    x_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)

    # Load fp8 fnuz values; .to(fp32) decodes via fnuz bias 8 semantically.
    x_fnuz = tl.load(x_fnuz_ptr + x_offs, mask=x_mask, other=0.0).to(tl.float32)

    # Which legacy 1x128 group does this 1x32 block fall into?
    legacy_n = (pid_n * QUANT_BLOCK_SIZE) // LEGACY_BLOCK_SIZE
    xs_offs = offs_m * stride_xsm + legacy_n * stride_xsn
    xs_mask = offs_m < M
    x_scale = tl.load(x_scale_fp32_ptr + xs_offs, mask=xs_mask, other=1.0)

    # Dequantize: bf16-equivalent reconstruction.
    x_dq = x_fnuz * x_scale[:, None]

    # Derive new e8m0 (1x32) scale from x_dq amax.
    scale_e8m0, quant_scale = _mxfp8_quant_op(x_dq, QUANT_AXIS=1)

    # Re-quantize to fp8 fn.
    qx = x_dq * quant_scale
    y = qx.to(y_fn_ptr.type.element_ty)

    y_offs = offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn
    tl.store(y_fn_ptr + y_offs, y, mask=x_mask)

    s_offs = offs_m[:, None] * stride_ysm + pid_n * stride_ysn
    s_mask = offs_m[:, None] < M
    tl.store(y_scale_e8m0_ptr + s_offs, scale_e8m0, mask=s_mask)


_dynamic_nvfp4_quant_repr = make_kernel_repr(
    "_dynamic_nvfp4_quant_kernel",
    [
        "BLOCK_SIZE_M",
        "BLOCK_SIZE_N",
        "NUM_ITER",
        "NUM_STAGES",
        "NVFP4_QUANT_BLOCK_SIZE",
        "EVEN_M_N",
    ],
)


@triton.heuristics(
    {
        "EVEN_M_N": lambda args: args["M"] % args["BLOCK_SIZE_M"] == 0
        and args["N"] % (args["BLOCK_SIZE_N"] * args["NUM_ITER"]) == 0,
    }
)
@triton.jit(repr=_dynamic_nvfp4_quant_repr)
def _dynamic_nvfp4_quant_kernel(
    x_ptr,
    x_fp4_ptr,
    bs_ptr,
    stride_x_m_in,
    stride_x_n_in,
    stride_x_fp4_m_in,
    stride_x_fp4_n_in,
    stride_bs_m_in,
    stride_bs_n_in,
    M,
    N,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    NUM_ITER: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    NVFP4_QUANT_BLOCK_SIZE: tl.constexpr,
    EVEN_M_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    start_n = tl.program_id(1) * NUM_ITER
    # cast strides to int64, in case M*N > max int32
    stride_x_m = tl.cast(stride_x_m_in, tl.int64)
    stride_x_n = tl.cast(stride_x_n_in, tl.int64)
    stride_x_fp4_m = tl.cast(stride_x_fp4_m_in, tl.int64)
    stride_x_fp4_n = tl.cast(stride_x_fp4_n_in, tl.int64)
    stride_bs_m = tl.cast(stride_bs_m_in, tl.int64)
    stride_bs_n = tl.cast(stride_bs_n_in, tl.int64)

    NUM_QUANT_BLOCKS: tl.constexpr = BLOCK_SIZE_N // NVFP4_QUANT_BLOCK_SIZE

    for pid_n in tl.range(start_n, min(start_n + NUM_ITER, N), num_stages=NUM_STAGES):
        x_offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        x_offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        x_offs = x_offs_m[:, None] * stride_x_m + x_offs_n[None, :] * stride_x_n

        if EVEN_M_N:
            x = tl.load(x_ptr + x_offs, cache_modifier=".cg").to(tl.float32)
        else:
            x_mask = (x_offs_m < M)[:, None] & (x_offs_n < N)[None, :]
            x = tl.load(x_ptr + x_offs, mask=x_mask, cache_modifier=".cg").to(
                tl.float32
            )

        out_tensor, scale_e4m3 = _nvfp4_quant_op(
            x, BLOCK_SIZE_N, BLOCK_SIZE_M, NVFP4_QUANT_BLOCK_SIZE
        )

        out_offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        out_offs_n = pid_n * BLOCK_SIZE_N // 2 + tl.arange(0, BLOCK_SIZE_N // 2)
        out_offs = (
            out_offs_m[:, None] * stride_x_fp4_m + out_offs_n[None, :] * stride_x_fp4_n
        )

        if EVEN_M_N:
            tl.store(x_fp4_ptr + out_offs, out_tensor)
        else:
            out_mask = (out_offs_m < M)[:, None] & (out_offs_n < (N // 2))[None, :]
            tl.store(x_fp4_ptr + out_offs, out_tensor, mask=out_mask)

        bs_offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        bs_offs_n = pid_n * NUM_QUANT_BLOCKS + tl.arange(0, NUM_QUANT_BLOCKS)
        bs_offs = bs_offs_m[:, None] * stride_bs_m + bs_offs_n[None, :] * stride_bs_n
        if EVEN_M_N:
            tl.store(bs_ptr + bs_offs, scale_e4m3.to(bs_ptr.type.element_ty))
        else:
            bs_mask = (bs_offs_m < M)[:, None] & (
                bs_offs_n < (N + NVFP4_QUANT_BLOCK_SIZE - 1) // NVFP4_QUANT_BLOCK_SIZE
            )[None, :]
            tl.store(
                bs_ptr + bs_offs,
                scale_e4m3.to(bs_ptr.type.element_ty),
                mask=bs_mask,
            )
