# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""
Triton kernels pooling MHA v4's packed MXFP4 operands along the sequence axis into one row per block
of tokens, for Sol-Attn's pooled Q/K/V: the mean of the dequantized values, decoded on the fly from
the E2M1 codes and E8M0 scales without materialising them.

The layouts are those of the hd128 producers in csrc/kernels/mha_v4_quant.cu:

- Q (rotate_activation_mxfp4_quant): row-major, 64 bytes per token and head, byte j holding
  channels 2j (low nibble) and 2j + 1; one E8M0 scale per token, head and 32 channels.
- K (the coalesced layout of rotate_activation_mxfp4_quant_k): one 8192-byte record per batch, head
  and 128-token tile, ordered [32-channel chunk][token][16 bytes]; the scales token-major, one per
  token, head and chunk.
- V for the FP6-P rows (quantize_v_mxfp4_kernel<FP6_P>): one 8192-byte record per batch, head and
  128-token tile, ordered [32-channel block][64-token half][32-token block][column][channel pair],
  each column a token of the half in the FP6-P order; a 512-byte scale record per tile, one scale
  per channel and 32-token block.
"""

import triton
import triton.language as tl

from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

# Bytes of one hd128 MXFP4 K or V tile record, and of one V tile's scale record.
MXFP4_TILE_BYTES = 8192
MXFP4_V_SCALE_TILE_BYTES = 512


@triton.jit
def _e2m1_value(code):
    """The E2M1 value of a 4-bit code (int32): 0, 0.5, 1, 1.5, 2, 3, 4, 6, sign in bit 3."""
    magnitude = code & 7
    exponent = magnitude >> 1
    mantissa = (magnitude & 1).to(tl.float32)
    power = ((exponent + 126) << 23).to(tl.float32, bitcast=True)
    value = tl.where(exponent == 0, 0.5 * mantissa, (1.0 + 0.5 * mantissa) * power)
    return tl.where(code >= 8, -value, value)


@triton.jit
def _e8m0_factor(scale):
    """2^(scale - 127) for an E8M0 byte, built from its exponent bits; 0 for the code 0."""
    return (scale.to(tl.int32) << 23).to(tl.float32, bitcast=True)


@triton.jit
def _fp6_p_v_token(column):
    """The token, within its 64-token half, that column (0-63) of an FP6-P V record holds."""
    token = (
        (column & 0x23)
        | ((column & 0x10) >> 2)
        | ((column & 0x04) << 1)
        | ((column & 0x08) << 1)
    )
    return (token & ~0x24) | ((token & 0x04) << 3) | ((token & 0x20) >> 3)


_rows_kernel_repr = make_kernel_repr(
    "_sol_attn_pool_mxfp4_rows_kernel", ["BLOCK", "ROWS"]
)


@triton.jit(repr=_rows_kernel_repr)
def _sol_attn_pool_mxfp4_rows_kernel(
    x_ptr,
    scale_ptr,
    mean_ptr,
    seqlen,
    nheads,
    num_blocks,
    stride_x_b,
    stride_x_s,
    stride_x_h,
    stride_scale_b,
    stride_scale_s,
    stride_scale_h,
    stride_scale_d,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
):
    """
    Each program pools one block of BLOCK tokens of one head of a row-major MXFP4 operand (Q),
    ROWS tokens at a time. Outputs are contiguous fp32 (batch, num_blocks, nheads, 128). A short
    last block is divided by its real token count.
    """
    pid = tl.program_id(0)
    head = pid % nheads
    block = (pid // nheads) % num_blocks
    b = pid // (nheads * num_blocks)
    token0 = block * BLOCK
    count = tl.minimum(seqlen - token0, BLOCK).to(tl.float32)
    byte = tl.arange(0, 64)
    x_base = x_ptr + b.to(tl.int64) * stride_x_b + head.to(tl.int64) * stride_x_h
    scale_base = (
        scale_ptr
        + b.to(tl.int64) * stride_scale_b
        + head.to(tl.int64) * stride_scale_h
        + (byte // 16)[None, :] * stride_scale_d
    )

    acc_lo = tl.zeros([ROWS, 64], dtype=tl.float32)
    acc_hi = tl.zeros([ROWS, 64], dtype=tl.float32)
    for r0 in tl.static_range(0, BLOCK, ROWS):
        tokens = token0 + r0 + tl.arange(0, ROWS)
        ok = (tokens < seqlen)[:, None]
        rows = tokens.to(tl.int64)[:, None]
        codes = tl.load(
            x_base + rows * stride_x_s + byte[None, :], mask=ok, other=0
        ).to(tl.int32)
        factor = _e8m0_factor(
            tl.load(scale_base + rows * stride_scale_s, mask=ok, other=0)
        )
        acc_lo += _e2m1_value(codes & 15) * factor
        acc_hi += _e2m1_value(codes >> 4) * factor

    out = (
        mean_ptr
        + ((b.to(tl.int64) * num_blocks + block) * nheads + head) * 128
        + 2 * byte
    )
    tl.store(out, tl.sum(acc_lo, axis=0) / count)
    tl.store(out + 1, tl.sum(acc_hi, axis=0) / count)


_k_kernel_repr = make_kernel_repr("_sol_attn_pool_mxfp4_k_kernel", ["BLOCK", "ROWS"])


@triton.jit(repr=_k_kernel_repr)
def _sol_attn_pool_mxfp4_k_kernel(
    k_ptr,
    scale_ptr,
    mean_ptr,
    seqlen,
    nheads,
    tiles,
    num_blocks,
    stride_scale_b,
    stride_scale_s,
    stride_scale_h,
    stride_scale_d,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
):
    """
    Each program pools one block of BLOCK (64 or 128) tokens of one head of a coalesced MXFP4 K,
    one 32-channel chunk at a time: 16 contiguous bytes per token. Tokens at or past seqlen, whose
    bytes the producer does not write, are masked by their scale. Outputs as for the rows kernel.
    """
    pid = tl.program_id(0)
    head = pid % nheads
    block = (pid // nheads) % num_blocks
    b = pid // (nheads * num_blocks)
    token0 = block * BLOCK
    tile = token0 // 128
    count = tl.minimum(seqlen - token0, BLOCK).to(tl.float32)
    record = k_ptr + ((b.to(tl.int64) * nheads + head) * tiles + tile) * 8192
    scale_base = (
        scale_ptr + b.to(tl.int64) * stride_scale_b + head.to(tl.int64) * stride_scale_h
    )
    byte = tl.arange(0, 16)
    out = (
        mean_ptr
        + ((b.to(tl.int64) * num_blocks + block) * nheads + head) * 128
        + 2 * byte
    )

    for chunk in tl.static_range(4):
        acc_lo = tl.zeros([ROWS, 16], dtype=tl.float32)
        acc_hi = tl.zeros([ROWS, 16], dtype=tl.float32)
        for r0 in tl.static_range(0, BLOCK, ROWS):
            tile_tokens = token0 % 128 + r0 + tl.arange(0, ROWS)
            tokens = tile * 128 + tile_tokens
            ok = tokens < seqlen
            codes = tl.load(
                record + chunk * 2048 + tile_tokens[:, None] * 16 + byte[None, :]
            ).to(tl.int32)
            scale = tl.load(
                scale_base
                + tokens.to(tl.int64) * stride_scale_s
                + chunk * stride_scale_d,
                mask=ok,
                other=0,
            )
            factor = _e8m0_factor(scale)[:, None]
            acc_lo += _e2m1_value(codes & 15) * factor
            acc_hi += _e2m1_value(codes >> 4) * factor
        tl.store(out + chunk * 32, tl.sum(acc_lo, axis=0) / count)
        tl.store(out + chunk * 32 + 1, tl.sum(acc_hi, axis=0) / count)


_v_kernel_repr = make_kernel_repr("_sol_attn_pool_mxfp4_fp6_p_v_kernel", ["BLOCK"])


@triton.jit(repr=_v_kernel_repr)
def _sol_attn_pool_mxfp4_fp6_p_v_kernel(
    v_ptr,
    scale_ptr,
    mean_ptr,
    seqlen,
    nheads,
    tiles,
    num_blocks,
    BLOCK: tl.constexpr,
):
    """
    Each program pools one block of BLOCK (64 or 128) tokens of one head of an FP6-P MXFP4 V. A
    32-token block's scale is shared by its 32 columns, so their codes are summed first and scaled
    once; tokens at or past seqlen are masked by the FP6-P order. Outputs as for the rows kernel.
    """
    pid = tl.program_id(0)
    head = pid % nheads
    block = (pid // nheads) % num_blocks
    b = pid // (nheads * num_blocks)
    token0 = block * BLOCK
    tile = token0 // 128
    first_half = (token0 % 128) // 64
    count = tl.minimum(seqlen - token0, BLOCK).to(tl.float32)
    group = (b.to(tl.int64) * nheads + head) * tiles + tile
    record = v_ptr + group * 8192
    scales = scale_ptr + group * 512
    column = tl.arange(0, 32)
    pair = tl.arange(0, 16)
    out = (
        mean_ptr
        + ((b.to(tl.int64) * num_blocks + block) * nheads + head) * 128
        + 2 * pair
    )

    for channel_block in tl.static_range(4):
        acc_lo = tl.zeros([16], dtype=tl.float32)
        acc_hi = tl.zeros([16], dtype=tl.float32)
        for half_offset in tl.static_range(BLOCK // 64):
            half = first_half + half_offset
            for token_block in tl.static_range(2):
                tokens = (
                    tile * 128 + half * 64 + _fp6_p_v_token(token_block * 32 + column)
                )
                ok = (tokens < seqlen).to(tl.float32)[:, None]
                codes = tl.load(
                    record
                    + channel_block * 2048
                    + half * 1024
                    + token_block * 512
                    + column[:, None] * 16
                    + pair[None, :]
                ).to(tl.int32)
                lo = tl.sum(_e2m1_value(codes & 15) * ok, axis=0)
                hi = tl.sum(_e2m1_value(codes >> 4) * ok, axis=0)
                slot = (
                    scales + half * 256 + token_block * 128 + pair * 8 + channel_block
                )
                acc_lo += lo * _e8m0_factor(tl.load(slot))
                acc_hi += hi * _e8m0_factor(tl.load(slot + 4))
        tl.store(out + channel_block * 32, acc_lo / count)
        tl.store(out + channel_block * 32 + 1, acc_hi / count)
