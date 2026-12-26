# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
#
# MXFP8 quantization Triton kernels: scale calculation, pack/unpack, and
# full-tensor convert-to / convert-from helpers for the MX FP8 format.
#
# Scale-rounding note
# -------------------
# _calculate_scales uses torchao round-to-nearest-even (adaptive to the
# input mantissa width).  This differs from _downcast_to_mxfp in
# quant_moe.py, which uses selectable round-up / round-down for MoE
# throughput on gfx942 (e4m3fnuz).  The two functions target different
# use cases and intentionally produce different bits for the same input:
#   * This file  — OCP FP8 (e4m3fn / e5m2), gfx950, nearest-even, training accuracy
#   * quant_moe  — fnuz, gfx942, configurable direction, MoE inference throughput
#
# TE_SCALE=True instead follows Transformer Engine's MXFP8BlockScaling (Megatron-LM
# --fp8-recipe mxfp8): biased exponent = ceil(log2(amax / max_pos)) in TE's bit form
# (float_to_e8m0 of amax * fp32(1 / max_pos)), then a saturating RNE cast of
# x * 2^(127 - byte). torchao's floor(log2(rne_3bit(amax))) - 8 can come out one
# binade lower (amax 460 or 230 on e4m3), which clips the block max at max_pos.

import triton
import triton.language as tl

from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

# repr keys are the int/bool constexprs that select the compiled variant.
_convert_to_mxfp8_kernel_repr = make_kernel_repr(
    "_convert_to_mxfp8_kernel",
    [
        "BLOCK_M",
        "BLOCK_N",
        "QUANT_BLOCK_SIZE",
        "IS_2D_BLOCK",
        "USE_SR",
        "USE_ASM",
        "TE_SCALE",
        "DEQUANT_OUT",
        "ROUND_BF16",
        "PRESHUFFLE",
        "MASKED",
    ],
)
_convert_from_mxfp8_kernel_repr = make_kernel_repr(
    "_convert_from_mxfp8_kernel",
    ["BLOCK_M", "BLOCK_N", "QUANT_BLOCK_SIZE", "IS_2D_BLOCK", "USE_ASM", "TE_SCALE"],
)


@triton.jit
def _calculate_scales(
    x,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    QUANT_BLOCK_SIZE: tl.constexpr,
    IS_2D_BLOCK: tl.constexpr = False,
    float8_dtype: tl.constexpr = tl.float8e4nv,
    TE_SCALE: tl.constexpr = False,
):
    E8M0_EXPONENT_BIAS: tl.constexpr = 127

    if IS_2D_BLOCK:
        tl.static_assert(
            BLOCK_M % QUANT_BLOCK_SIZE == 0,
            "block m must be divided by QUANT_BLOCK_SIZE",
        )
    tl.static_assert(
        BLOCK_N % QUANT_BLOCK_SIZE == 0, "block N must be divided by QUANT_BLOCK_SIZE"
    )
    if x.type.element_ty == tl.float32:
        hp_int_dtype = tl.int32
        hp_mbits = 23
        hp_ebits = 8
        hp_exp_bias = 127
    else:
        # bf16
        hp_int_dtype = tl.int16
        hp_mbits = 7
        hp_ebits = 8
        hp_exp_bias = 127

    sbits = 1
    if float8_dtype == tl.float8e4nv:
        mbits = 3
        target_max_pow2 = 8
    elif float8_dtype == tl.float8e5:
        mbits = 2
        target_max_pow2 = 15
    else:
        tl.static_assert(
            False, "unsupported fp8_dtype: only float8e4nv and float8e5 are supported"
        )

    NEW_BLOCK_N: tl.constexpr = BLOCK_N // QUANT_BLOCK_SIZE
    if IS_2D_BLOCK:
        NEW_BLOCK_M: tl.constexpr = BLOCK_M // QUANT_BLOCK_SIZE
        x = x.reshape(NEW_BLOCK_M, QUANT_BLOCK_SIZE, NEW_BLOCK_N, QUANT_BLOCK_SIZE)
        x = tl.permute(x, (0, 2, 1, 3))
        max_abs = tl.max(tl.abs(x), axis=-1)
        max_abs = tl.max(max_abs, axis=-1)
    else:
        x = x.reshape(BLOCK_M, NEW_BLOCK_N, QUANT_BLOCK_SIZE)
        max_abs = tl.max(tl.abs(x), axis=-1)

    if TE_SCALE:
        # Transformer Engine MXFP8BlockScaling: float_to_e8m0(amax * fp32(1 / max_pos)),
        # the biased exponent rounded toward +inf and saturating at 254 (a subnormal
        # at or below 2^-127 stays 0); NaN amax -> 255, inf -> 254.
        if float8_dtype == tl.float8e4nv:
            inv_max_pos: tl.constexpr = 1.0 / 448.0
        else:
            inv_max_pos: tl.constexpr = 1.0 / 57344.0
        bits = (max_abs.to(tl.float32) * inv_max_pos).to(tl.int32, bitcast=True)
        exp = (bits >> 23) & 0xFF
        man = bits & 0x7FFFFF
        up = (man > 0) & (exp != 0xFE) & ((exp != 0) | (man > 0x400000))
        biased = exp + up.to(tl.int32)
        biased = tl.where(exp == 0xFF, tl.where(man == 0, 0xFE, 0xFF), biased)
        return biased.to(tl.uint8)

    max_abs = max_abs.to(x.type.element_ty)

    # Round-to-nearest-even (adaptive to input mantissa width), per torchao:
    # https://github.com/pytorch/ao/blob/a5f2693089b4c6528f019a0fb17235c9f22180a9/torchao/prototype/mx_formats/mx_tensor.py#L148
    # _downcast_to_mxfp (quant_moe.py) uses round-up or round-down instead;
    # see the file-level note for why the two differ intentionally.
    max_abs = max_abs.to(hp_int_dtype, bitcast=True)
    val_to_add = 1 << (hp_mbits - mbits - 1)
    mask = ((1 << (hp_ebits + sbits)) - 1) << hp_mbits
    max_abs = (max_abs + val_to_add) & mask

    extracted_pow2 = ((max_abs >> hp_mbits) & 0b11111111) - hp_exp_bias
    scale_e8m0_unbiased = extracted_pow2 - target_max_pow2

    # Upper clamp: E8M0_EXPONENT_BIAS (127) gives biased byte 254, the largest
    # normal e8m0 value. E8M0_EXPONENT_BIAS+1 would give 255, the NaN encoding.
    scale_e8m0_unbiased = tl.minimum(
        tl.maximum(scale_e8m0_unbiased, -1 * E8M0_EXPONENT_BIAS), E8M0_EXPONENT_BIAS
    )
    scale_e8m0_biased = scale_e8m0_unbiased + E8M0_EXPONENT_BIAS

    return scale_e8m0_biased.to(tl.uint8)


@triton.jit
def _generate_randval(m, n, philox_seed, philox_offset):
    ms = tl.arange(0, m)
    ns = tl.arange(0, n)
    rng_offsets = philox_offset + ms[:, None] * n + ns[None, :]
    r1, _, _, _ = tl.randint4x(philox_seed, rng_offsets)
    return r1


@triton.jit
def _per_element(
    v,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    QUANT_BLOCK_SIZE: tl.constexpr,
    IS_2D_BLOCK: tl.constexpr,
):
    """A per-block value broadcast to the [BLOCK_M, BLOCK_N] elements of its block."""
    SCALE_BLOCK_M: tl.constexpr = BLOCK_M // QUANT_BLOCK_SIZE
    SCALE_BLOCK_N: tl.constexpr = BLOCK_N // QUANT_BLOCK_SIZE
    # one return: code after a constexpr-taken early return is still compiled,
    # and the 1-D broadcast does not type-check on 2-D block scales
    if IS_2D_BLOCK:
        out = (
            v.expand_dims(axis=(1, 3))
            .broadcast_to(
                SCALE_BLOCK_M, QUANT_BLOCK_SIZE, SCALE_BLOCK_N, QUANT_BLOCK_SIZE
            )
            .reshape(BLOCK_M, BLOCK_N)
        )
    else:
        out = (
            v.expand_dims(axis=2)
            .broadcast_to(BLOCK_M, SCALE_BLOCK_N, QUANT_BLOCK_SIZE)
            .reshape(BLOCK_M, BLOCK_N)
        )
    return out


@triton.jit
def _te_dequant(
    q,
    scales,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    QUANT_BLOCK_SIZE: tl.constexpr,
    IS_2D_BLOCK: tl.constexpr,
):
    """fp32 q * 2^(byte - 127) per element, as TE decodes E8M0: byte 0 is
    2^-127 (no clamp to byte 1), byte 255 is NaN. Byte 0 applies 2^-63 and then
    2^-64, so no subnormal scale is used (exact whenever the result is normal)."""
    e = scales.to(tl.int32)
    hi_bits = tl.where(e == 0, 64 << 23, e << 23)
    hi_bits = tl.where(e == 255, 0x7FC00000, hi_bits)
    lo_bits = tl.where(e == 0, 63 << 23, 127 << 23)
    hi = _per_element(
        hi_bits.to(tl.float32, bitcast=True),
        BLOCK_M,
        BLOCK_N,
        QUANT_BLOCK_SIZE,
        IS_2D_BLOCK,
    )
    lo = _per_element(
        lo_bits.to(tl.float32, bitcast=True),
        BLOCK_M,
        BLOCK_N,
        QUANT_BLOCK_SIZE,
        IS_2D_BLOCK,
    )
    return (q.to(tl.float32) * hi) * lo


@triton.jit
def _pack_fp8(
    x,
    scales,
    philox_seed,
    philox_offset,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    QUANT_BLOCK_SIZE: tl.constexpr,
    IS_2D_BLOCK: tl.constexpr = False,
    USE_SR: tl.constexpr = False,
    USE_ASM: tl.constexpr = False,
    float8_dtype: tl.constexpr = tl.float8e4nv,
    TE_SCALE: tl.constexpr = False,
):
    if float8_dtype == tl.float8e4nv:
        max_pos: tl.constexpr = 448.0
    else:
        max_pos: tl.constexpr = 57344.0

    HALF_BLOCK_N: tl.constexpr = BLOCK_N // 2
    HALF_QUANT_BLOCK_SIZE: tl.constexpr = QUANT_BLOCK_SIZE // 2
    SCALE_BLOCK_M: tl.constexpr = BLOCK_M // QUANT_BLOCK_SIZE
    SCALE_BLOCK_N: tl.constexpr = BLOCK_N // QUANT_BLOCK_SIZE

    if TE_SCALE:
        # TE: x * exp2f_rcp(byte) (2^(127 - byte); 2^-127 as a subnormal for byte 254),
        # then a saturating round-to-nearest-even cast
        tl.static_assert(not USE_ASM and not USE_SR, "TE scaling is portable, no SR")
        e = scales.to(tl.int32)
        rcp_bits = tl.where(e == 254, 0x00400000, (254 - e) << 23)
        rcp_bits = tl.where(e == 255, 0x7FC00000, rcp_bits)
        rcp = _per_element(
            rcp_bits.to(tl.float32, bitcast=True),
            BLOCK_M,
            BLOCK_N,
            QUANT_BLOCK_SIZE,
            IS_2D_BLOCK,
        )
        y = tl.clamp(x.to(tl.float32) * rcp, -max_pos, max_pos)
        return y.to(float8_dtype, fp_downcast_rounding="rtne")

    x0, x1 = tl.split(x.reshape(BLOCK_M, HALF_BLOCK_N, 2))

    scales = tl.where(scales < 1, 1, scales)
    scales_fp32 = (scales.to(tl.uint32) << 23).to(tl.float32, bitcast=True)
    F32_MIN_NORMAL = tl.constexpr(2**-126)
    min_frag = (F32_MIN_NORMAL).to(tl.float32)
    scales_fp32 = tl.where(scales_fp32 < min_frag, min_frag, scales_fp32)

    if IS_2D_BLOCK:
        scales_fp32 = (
            scales_fp32.expand_dims(axis=(1, 3))
            .broadcast_to(
                SCALE_BLOCK_M, QUANT_BLOCK_SIZE, SCALE_BLOCK_N, HALF_QUANT_BLOCK_SIZE
            )
            .reshape(BLOCK_M, HALF_BLOCK_N)
        )
    else:
        scales_fp32 = (
            scales_fp32.expand_dims(axis=2)
            .broadcast_to(BLOCK_M, SCALE_BLOCK_N, HALF_QUANT_BLOCK_SIZE)
            .reshape(BLOCK_M, HALF_BLOCK_N)
        )

    if USE_SR:
        randval0 = _generate_randval(BLOCK_M, BLOCK_N, philox_seed, philox_offset)
    else:
        randval0 = 0

    if USE_ASM:
        tl.static_assert(float8_dtype == tl.float8e4nv)
        if x0.type.element_ty == tl.float32:
            if not USE_SR:
                y = tl.inline_asm_elementwise(
                    asm="""
                    v_cvt_scalef32_pk_fp8_f32 $0, $1, $2, $3 op_sel:[0,0,0,0];
                    """,
                    constraints="=&v,v,v,v",
                    args=[x0, x1, scales_fp32],
                    dtype=tl.uint16,
                    is_pure=True,
                    pack=1,
                )
            else:
                x0 = (x1.to(tl.uint32, bitcast=True).to(tl.uint64) << 32) | x0.to(
                    tl.uint32, bitcast=True
                )
                y = tl.inline_asm_elementwise(
                    asm="""
                    v_cvt_scalef32_sr_pk_fp8_f32 $0, $1, $2, $3 op_sel:[0,0,0,0];
                    """,
                    constraints="=&v,v,v,v",
                    args=[x0, randval0, scales_fp32],
                    dtype=tl.uint16,
                    is_pure=True,
                    pack=1,
                )
        else:
            if not USE_SR:
                x0 = (x1.to(tl.uint16, bitcast=True).to(tl.uint32) << 16) | x0.to(
                    tl.uint16, bitcast=True
                )
                y = tl.inline_asm_elementwise(
                    asm="""
                    v_cvt_scalef32_pk_fp8_bf16 $0, $1, $2 op_sel:[0,0,0,0];
                    """,
                    constraints="=&v,v,v",
                    args=[x0, scales_fp32],
                    dtype=tl.uint16,
                    is_pure=True,
                    pack=1,
                )
            else:
                scales_uint8 = scales.to(tl.uint8)
                scales_fp32 = (
                    scales_fp32.expand_dims(axis=2)
                    .broadcast_to(BLOCK_M, HALF_BLOCK_N, 2)
                    .reshape(BLOCK_M, BLOCK_N)
                )
                y = tl.inline_asm_elementwise(
                    asm="""
                    v_cvt_scalef32_sr_fp8_bf16 $0, $1, $2, $3 op_sel:[0,0,0,0];
                    """,
                    constraints="=&v,v,v,v",
                    args=[x, randval0, scales_uint8],
                    dtype=float8_dtype,
                    is_pure=True,
                    pack=1,
                )

        if x0.type.element_ty == tl.float32 or not USE_SR:
            y1 = (y >> 8).to(tl.uint8).to(float8_dtype, bitcast=True)
            y0 = (y & 0x00FF).to(tl.uint8).to(float8_dtype, bitcast=True)
            y = tl.join(y0, y1).reshape(BLOCK_M, BLOCK_N)
        y = y.to(tl.float32)
        mask_pos = (y != y) & (x > 0)  # noqa: PLR0124
        mask_neg = (y != y) & (x < 0)  # noqa: PLR0124
        y = tl.where(mask_neg, -max_pos, y)
        y = tl.where(mask_pos, max_pos, y)
        y = y.to(float8_dtype)
    else:
        x_scaled = x / scales_fp32.expand_dims(axis=2).broadcast_to(
            BLOCK_M, HALF_BLOCK_N, 2
        ).reshape(BLOCK_M, BLOCK_N)

        if USE_SR:
            noise = randval0.to(tl.float32) * (1.0 / 4294967296.0)
            x_scaled = x_scaled + (noise - 0.5) * 0.01

        y = x_scaled.to(float8_dtype)

    return y.reshape(BLOCK_M, BLOCK_N)


@triton.jit
def _unpack_fp8(
    x,
    scales,
    output_dtype: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    QUANT_BLOCK_SIZE: tl.constexpr,
    IS_2D_BLOCK: tl.constexpr,
    USE_ASM: tl.constexpr = False,
):
    HALF_BLOCK_N: tl.constexpr = BLOCK_N // 2
    HALF_QUANT_BLOCK_SIZE: tl.constexpr = QUANT_BLOCK_SIZE // 2
    SCALE_BLOCK_M: tl.constexpr = BLOCK_M // QUANT_BLOCK_SIZE
    SCALE_BLOCK_N: tl.constexpr = BLOCK_N // QUANT_BLOCK_SIZE
    x0, x1 = tl.split(x.reshape(BLOCK_M, HALF_BLOCK_N, 2))

    scales = tl.where(scales < 1, 1, scales)
    scales_fp32 = (scales.to(tl.uint32) << 23).to(tl.float32, bitcast=True)
    if IS_2D_BLOCK:
        scales_fp32 = (
            scales_fp32.expand_dims(axis=(1, 3))
            .broadcast_to(
                SCALE_BLOCK_M, QUANT_BLOCK_SIZE, SCALE_BLOCK_N, HALF_QUANT_BLOCK_SIZE
            )
            .reshape(BLOCK_M, HALF_BLOCK_N)
        )
    else:
        scales_fp32 = (
            scales_fp32.expand_dims(axis=2)
            .broadcast_to(BLOCK_M, SCALE_BLOCK_N, HALF_QUANT_BLOCK_SIZE)
            .reshape(BLOCK_M, HALF_BLOCK_N)
        )

    if USE_ASM:
        tl.static_assert(x.type.element_ty == tl.float8e4nv)
        x0 = (x1.to(tl.uint8, bitcast=True).to(tl.uint16) << 8) | x0.to(
            tl.uint8, bitcast=True
        )
        if output_dtype == tl.float32:
            y_packed = tl.inline_asm_elementwise(
                asm="""
                v_cvt_scalef32_pk_f32_fp8 $0, $1, $2 op_sel:[0,0];
                """,
                constraints="=&v,v,v",
                args=[x0, scales_fp32],
                dtype=tl.uint64,
                is_pure=True,
                pack=1,
            )
            y1 = (y_packed >> 32).to(tl.uint32).to(tl.float32, bitcast=True)
            y0 = (
                (y_packed & 0x00000000FFFFFFFF)
                .to(tl.uint32)
                .to(tl.float32, bitcast=True)
            )
        else:
            y_packed = tl.inline_asm_elementwise(
                asm="""
                v_cvt_scalef32_pk_bf16_fp8 $0, $1, $2 op_sel:[0,0];
                """,
                constraints="=&v,v,v",
                args=[x0, scales_fp32],
                dtype=tl.uint32,
                is_pure=True,
                pack=1,
            )
            y1 = (y_packed >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True)
            y0 = (y_packed & 0x0000FFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True)
        y = tl.join(y0, y1).reshape(BLOCK_M, BLOCK_N)
    else:
        y = x.to(output_dtype)
        y = y * scales_fp32.expand_dims(axis=2).broadcast_to(
            BLOCK_M, HALF_BLOCK_N, 2
        ).reshape(BLOCK_M, BLOCK_N)

    return y


@triton.jit(repr=_convert_to_mxfp8_kernel_repr)
def _convert_to_mxfp8_kernel(
    x_ptr,
    y_ptr,
    s_ptr,
    stride_xm,
    stride_xn,
    stride_ym,
    stride_yn,
    stride_sm,
    stride_sn,
    philox_seed,
    philox_offset,
    M,
    N_IN,
    N_OUT,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    QUANT_BLOCK_SIZE: tl.constexpr,
    IS_2D_BLOCK: tl.constexpr,
    USE_SR: tl.constexpr,
    USE_ASM: tl.constexpr,
    TE_SCALE: tl.constexpr = False,
    DEQUANT_OUT: tl.constexpr = False,
    ROUND_BF16: tl.constexpr = False,
    PRESHUFFLE: tl.constexpr = False,
    MASKED: tl.constexpr = False,
):
    # MASKED: x is [M, N_IN] and y [M, N_OUT] (N_OUT >= N_IN) with no tile
    # alignment; elements past them read as 0, as zero padding would
    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)
    SCALE_BLOCK_M: tl.constexpr = BLOCK_M // QUANT_BLOCK_SIZE
    SCALE_BLOCK_N: tl.constexpr = BLOCK_N // QUANT_BLOCK_SIZE
    offs_m = tl.cast(pid_m * BLOCK_M + tl.arange(0, BLOCK_M), tl.int64)
    offs_xn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_yn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_sn = pid_n * SCALE_BLOCK_N + tl.arange(0, SCALE_BLOCK_N)
    if IS_2D_BLOCK:
        offs_sm = pid_m * SCALE_BLOCK_M + tl.arange(0, SCALE_BLOCK_M)
    else:
        offs_sm = offs_m

    offs_x = offs_m[:, None] * stride_xm + offs_xn[None, :] * stride_xn
    offs_s = offs_sm[:, None] * stride_sm + offs_sn[None, :] * stride_sn

    tl.static_assert(
        x_ptr.type.element_ty == tl.float32 or x_ptr.type.element_ty == tl.bfloat16
    )

    if DEQUANT_OUT:
        # y receives the dequantized values (TE scaling, e4m3)
        tl.static_assert(TE_SCALE)
        float8_dtype: tl.constexpr = tl.float8e4nv
    else:
        float8_dtype: tl.constexpr = y_ptr.type.element_ty
    tl.static_assert(float8_dtype == tl.float8e4nv or float8_dtype == tl.float8e5)

    if MASKED:
        x_mask = (offs_m[:, None] < M) & (offs_xn[None, :] < N_IN)
        x = tl.load(x_ptr + offs_x, mask=x_mask, other=0.0)
    else:
        x = tl.load(x_ptr + offs_x)
    if ROUND_BF16:
        # quantize the bf16 rounding of an fp32 input (as a bf16 copy would be)
        x = x.to(tl.bfloat16, fp_downcast_rounding="rtne")

    scales = _calculate_scales(
        x,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        QUANT_BLOCK_SIZE=QUANT_BLOCK_SIZE,
        IS_2D_BLOCK=IS_2D_BLOCK,
        float8_dtype=float8_dtype,
        TE_SCALE=TE_SCALE,
    )
    y = _pack_fp8(
        x,
        scales,
        philox_seed,
        philox_offset,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        QUANT_BLOCK_SIZE=QUANT_BLOCK_SIZE,
        IS_2D_BLOCK=IS_2D_BLOCK,
        USE_SR=USE_SR,
        USE_ASM=USE_ASM,
        float8_dtype=float8_dtype,
        TE_SCALE=TE_SCALE,
    )
    if DEQUANT_OUT:
        y = _te_dequant(y, scales, BLOCK_M, BLOCK_N, QUANT_BLOCK_SIZE, IS_2D_BLOCK)

    if PRESHUFFLE:
        # the bytes aiter's shuffle_weight(y, layout=(16, 16)) would produce for
        # a contiguous fp8 [M, N] (row stride stride_ym): 16-row blocks of
        # [N / 32, 2, 16 rows, 16] tiles
        offs_y = (
            (offs_m[:, None] // 16) * (16 * stride_ym)
            + (offs_yn[None, :] // 32) * 512
            + ((offs_yn[None, :] % 32) // 16) * 256
            + (offs_m[:, None] % 16) * 16
            + offs_yn[None, :] % 16
        )
    else:
        offs_y = offs_m[:, None] * stride_ym + offs_yn[None, :] * stride_yn
    if MASKED:
        y_mask = (offs_m[:, None] < M) & (offs_yn[None, :] < N_OUT)
        s_mask = (offs_sm[:, None] < M) & (
            offs_sn[None, :] < (N_OUT + QUANT_BLOCK_SIZE - 1) // QUANT_BLOCK_SIZE
        )
        tl.store(y_ptr + offs_y, y.to(y_ptr.type.element_ty), mask=y_mask)
        tl.store(s_ptr + offs_s, scales, mask=s_mask)
    else:
        tl.store(y_ptr + offs_y, y.to(y_ptr.type.element_ty))
        tl.store(s_ptr + offs_s, scales)


@triton.jit(repr=_convert_from_mxfp8_kernel_repr)
def _convert_from_mxfp8_kernel(
    x_ptr,
    y_ptr,
    s_ptr,
    stride_xm,
    stride_xn,
    stride_ym,
    stride_yn,
    stride_sm,
    stride_sn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    QUANT_BLOCK_SIZE: tl.constexpr,
    IS_2D_BLOCK: tl.constexpr,
    USE_ASM: tl.constexpr,
    TE_SCALE: tl.constexpr = False,
):
    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)
    SCALE_BLOCK_M: tl.constexpr = BLOCK_M // QUANT_BLOCK_SIZE
    SCALE_BLOCK_N: tl.constexpr = BLOCK_N // QUANT_BLOCK_SIZE
    offs_m = tl.cast(pid_m * BLOCK_M + tl.arange(0, BLOCK_M), tl.int64)
    offs_xn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_yn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_sn = pid_n * SCALE_BLOCK_N + tl.arange(0, SCALE_BLOCK_N)
    if IS_2D_BLOCK:
        offs_sm = pid_m * SCALE_BLOCK_M + tl.arange(0, SCALE_BLOCK_M)
    else:
        offs_sm = offs_m

    offs_x = offs_m[:, None] * stride_xm + offs_xn[None, :] * stride_xn
    offs_s = offs_sm[:, None] * stride_sm + offs_sn[None, :] * stride_sn

    x = tl.load(x_ptr + offs_x)
    s = tl.load(s_ptr + offs_s)

    tl.static_assert(
        y_ptr.type.element_ty == tl.float32 or y_ptr.type.element_ty == tl.bfloat16
    )
    tl.static_assert(
        x_ptr.type.element_ty == tl.float8e4nv or x_ptr.type.element_ty == tl.float8e5
    )

    if TE_SCALE:
        # TE decoding: byte 0 is 2^-127, not clamped to byte 1
        tl.static_assert(not USE_ASM, "TE scale decoding is portable")
        y = _te_dequant(x, s, BLOCK_M, BLOCK_N, QUANT_BLOCK_SIZE, IS_2D_BLOCK)
        offs_y = offs_m[:, None] * stride_ym + offs_yn[None, :] * stride_yn
        tl.store(y_ptr + offs_y, y.to(y_ptr.type.element_ty))
    else:
        y = _unpack_fp8(
            x,
            s,
            y_ptr.type.element_ty,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            QUANT_BLOCK_SIZE=QUANT_BLOCK_SIZE,
            IS_2D_BLOCK=IS_2D_BLOCK,
            USE_ASM=USE_ASM,
        )
        offs_y = offs_m[:, None] * stride_ym + offs_yn[None, :] * stride_yn
        tl.store(y_ptr + offs_y, y)
