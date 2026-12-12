# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""
Triton kernels pooling MHA v4's packed MXFP4 and MXFP6 operands along the sequence axis into one row
per block of tokens, for Sol-Attn's pooled Q/K/V: the mean of the dequantized values, decoded on the
fly from the E2M1 or E2M3 codes and E8M0 scales without materialising them. gfx950 only, as MHA v4:
the E2M1 codes are decoded by v_cvt_scalef32_pk_f32_fp4, the E2M3 ones, moved into FP8 E4M3 bytes
worth 2^-6 of them, by v_cvt_scalef32_pk_f32_fp8.

The MXFP4 layouts are those of the hd128 producers in csrc/kernels/mha_v4_quant.cu:

- Q (rotate_activation_mxfp4_quant): row-major, 64 bytes per token and head, byte j holding
  channels 2j (low nibble) and 2j + 1; one E8M0 scale per token, head and 32 channels.
- K (the coalesced layout of rotate_activation_mxfp4_quant_k): one 8192-byte record per batch, head
  and 128-token tile, ordered [32-channel chunk][token][16 bytes]; the scales token-major, one per
  token, head and chunk.
- V for the FP6-P rows (quantize_v_mxfp4_kernel<FP6_P>): one 8192-byte record per batch, head and
  128-token tile, ordered [32-channel block][64-token half][32-token block][column][channel pair],
  each column a token of the half in the FP6-P order; a 512-byte scale record per tile, one scale
  per channel and 32-token block.

The MXFP4 codes are read as int32 words of 8: in all three layouts code n of a word is channel
8 * word + n of its 32-channel run, so a word's 8 codes decode into consecutive channels. A token
is [4 runs of 32 channels, 4 words].

The MXFP6 layouts (those of aiter/ops/triton/quant/mxfp6_fmha_pack.py, which the HIP producers
match) pack four 6-bit codes into 3 bytes, little endian, 32 codes per 24 bytes, code 2i of a run
being its channel i and code 2i + 1 channel 16 + i (the K and Q of MHA v4's MXFP6 rows):

- Q (quantize_mxfp6_q): row-major, 96 bytes per token and head, a 24-byte run per 32 channels; one
  E8M0 scale per token, head and 32 channels.
- K (quantize_mxfp6_k): one 17408-byte record per batch, head and 128-token tile, the runs in the
  attention kernel's LDS order (12288 bytes), then 4096 unused, then a 1024-byte scale tail.
- V for the FP6-P rows (quantize_v_mxfp6_fp6_p): one 12288-byte record per batch, head and
  128-token tile, a 24-byte row per channel, 64-token half and 32 tokens of the half, in the FP6-P
  order; a 512-byte scale record per tile, one scale per row.

The MXFP6 codes are read as 12-byte parts of three uint32 words: four 3-byte groups of four codes,
the 16 codes of half a run.

Each program pools one block of one head: it walks the block ROWS tokens at a time, adds the decoded
values into per-thread accumulators, and reduces across tokens once, at the end. Outputs are
contiguous fp32 (batch, num_blocks, nheads, 128); a short last block is divided by its real token
count.

The three operands pool in one launch (_sol_attn_pool_mx_qkv_kernel), which keeps the GPU's memory
system busy across all of them; the per-operand kernels are the same programs alone.
"""

import triton
import triton.language as tl

from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

# Bytes of one hd128 MXFP4 K or V tile record, and of one V tile's scale record.
MXFP4_TILE_BYTES = 8192
MXFP4_V_SCALE_TILE_BYTES = 512
# Bytes of one hd128 MXFP6 K tile record (codes, unused bytes, scale tail), of one MXFP6 V tile
# record, and of one V tile's scale record.
MXFP6_K_TILE_BYTES = 17408
MXFP6_V_TILE_BYTES = 12288
MXFP6_V_SCALE_TILE_BYTES = 512


@triton.jit
def _e8m0_factor(scale):
    """An fp32 whose exponent field is the E8M0 byte: 2^(scale - 127), and the scale operand of
    v_cvt_scalef32_pk_f32_fp4, which reads only that field (0 still scales by 2^-127 there).
    """
    return (scale.to(tl.int32) << 23).to(tl.float32, bitcast=True)


@triton.jit
def _e2m1_byte(words, factor, BYTE: tl.constexpr):
    """Codes 2 * BYTE (lo) and 2 * BYTE + 1 (hi) of each int32 word, times factor (_e8m0_factor),
    as two fp32 tensors: one v_cvt_scalef32_pk_f32_fp4, whose op_sel:[a, b] picks byte a + 2b.
    """
    if BYTE == 0:
        pair = tl.inline_asm_elementwise(
            "v_cvt_scalef32_pk_f32_fp4 $0, $1, $2 op_sel:[0,0]",
            "=&v,v,v",
            args=[words, factor],
            dtype=tl.uint64,
            is_pure=True,
            pack=1,
        )
    elif BYTE == 1:
        pair = tl.inline_asm_elementwise(
            "v_cvt_scalef32_pk_f32_fp4 $0, $1, $2 op_sel:[1,0]",
            "=&v,v,v",
            args=[words, factor],
            dtype=tl.uint64,
            is_pure=True,
            pack=1,
        )
    elif BYTE == 2:
        pair = tl.inline_asm_elementwise(
            "v_cvt_scalef32_pk_f32_fp4 $0, $1, $2 op_sel:[0,1]",
            "=&v,v,v",
            args=[words, factor],
            dtype=tl.uint64,
            is_pure=True,
            pack=1,
        )
    else:
        pair = tl.inline_asm_elementwise(
            "v_cvt_scalef32_pk_f32_fp4 $0, $1, $2 op_sel:[1,1]",
            "=&v,v,v",
            args=[words, factor],
            dtype=tl.uint64,
            is_pure=True,
            pack=1,
        )
    lo = (pair & 0xFFFFFFFF).to(tl.uint32).to(tl.float32, bitcast=True)
    hi = (pair >> 32).to(tl.uint32).to(tl.float32, bitcast=True)
    return lo, hi


@triton.jit
def _add_codes(words, factor, acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7):
    """acc_n += code n of each word times factor."""
    lo, hi = _e2m1_byte(words, factor, 0)
    acc0 += lo
    acc1 += hi
    lo, hi = _e2m1_byte(words, factor, 1)
    acc2 += lo
    acc3 += hi
    lo, hi = _e2m1_byte(words, factor, 2)
    acc4 += lo
    acc5 += hi
    lo, hi = _e2m1_byte(words, factor, 3)
    acc6 += lo
    acc7 += hi
    return acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7


@triton.jit
def _store_means(out, count, acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7):
    """Sums [ROWS, 4 runs, 4 words] of code n into out[32 * run + 8 * word + n], divided by count."""
    channels = out + tl.arange(0, 4)[:, None] * 32 + tl.arange(0, 4)[None, :] * 8
    tl.store(channels + 0, tl.sum(acc0, axis=0) / count)
    tl.store(channels + 1, tl.sum(acc1, axis=0) / count)
    tl.store(channels + 2, tl.sum(acc2, axis=0) / count)
    tl.store(channels + 3, tl.sum(acc3, axis=0) / count)
    tl.store(channels + 4, tl.sum(acc4, axis=0) / count)
    tl.store(channels + 5, tl.sum(acc5, axis=0) / count)
    tl.store(channels + 6, tl.sum(acc6, axis=0) / count)
    tl.store(channels + 7, tl.sum(acc7, axis=0) / count)


@triton.jit
def _group_factor(slots, ROWS: tl.constexpr):
    """[4 runs, 4 words] E8M0 bytes of a V group as the scale operand of [ROWS, 4, 4] words."""
    return tl.broadcast_to(_e8m0_factor(tl.load(slots))[None, :, :], (ROWS, 4, 4))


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


@triton.jit
def _pool_rows(
    x_ptr,
    scale_ptr,
    mean_ptr,
    pid,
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
    """Program pid: one block of BLOCK tokens of one head of a row-major MXFP4 operand (Q). Rows
    past seqlen read the last token, in bounds and without a mask, so that the compiler can issue
    every step's loads up front, and are zeroed before the decode."""
    head = pid % nheads
    block = (pid // nheads) % num_blocks
    b = pid // (nheads * num_blocks)
    token0 = block * BLOCK
    count = tl.minimum(seqlen - token0, BLOCK).to(tl.float32)
    run = tl.arange(0, 4)
    word = tl.arange(0, 4)
    words_base = (
        x_ptr + b.to(tl.int64) * stride_x_b + head.to(tl.int64) * stride_x_h
    ).to(tl.pointer_type(tl.int32))
    scale_base = (
        scale_ptr + b.to(tl.int64) * stride_scale_b + head.to(tl.int64) * stride_scale_h
    )
    stride_words = stride_x_s // 4
    acc0 = tl.zeros([ROWS, 4, 4], dtype=tl.float32)
    acc1 = tl.zeros([ROWS, 4, 4], dtype=tl.float32)
    acc2 = tl.zeros([ROWS, 4, 4], dtype=tl.float32)
    acc3 = tl.zeros([ROWS, 4, 4], dtype=tl.float32)
    acc4 = tl.zeros([ROWS, 4, 4], dtype=tl.float32)
    acc5 = tl.zeros([ROWS, 4, 4], dtype=tl.float32)
    acc6 = tl.zeros([ROWS, 4, 4], dtype=tl.float32)
    acc7 = tl.zeros([ROWS, 4, 4], dtype=tl.float32)
    for r0 in tl.static_range(0, BLOCK, ROWS):
        tokens = token0 + r0 + tl.arange(0, ROWS)
        ok = tokens < seqlen
        rows = tl.minimum(tokens, seqlen - 1)
        words = tl.load(
            words_base
            + rows[:, None, None] * stride_words
            + run[None, :, None] * 4
            + word[None, None, :]
        )
        words = tl.where(ok[:, None, None], words, 0)
        scales = tl.load(
            scale_base + rows[:, None] * stride_scale_s + run[None, :] * stride_scale_d
        )
        factor = tl.broadcast_to(_e8m0_factor(scales)[:, :, None], (ROWS, 4, 4))
        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _add_codes(
            words, factor, acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7
        )

    out = mean_ptr + ((b.to(tl.int64) * num_blocks + block) * nheads + head) * 128
    _store_means(out, count, acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7)


@triton.jit
def _pool_k(
    k_ptr,
    scale_ptr,
    mean_ptr,
    pid,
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
    """Program pid: one block of BLOCK (64 or 128) tokens of one head of a coalesced MXFP4 K; a
    run's 4 words of a token are contiguous. Tokens at or past seqlen, whose bytes the producer
    does not write, are zeroed before the decode, and their scales read the last token's.
    """
    head = pid % nheads
    block = (pid // nheads) % num_blocks
    b = pid // (nheads * num_blocks)
    token0 = block * BLOCK
    tile = token0 // 128
    count = tl.minimum(seqlen - token0, BLOCK).to(tl.float32)
    record = (k_ptr + ((b.to(tl.int64) * nheads + head) * tiles + tile) * 8192).to(
        tl.pointer_type(tl.int32)
    )
    scale_base = (
        scale_ptr + b.to(tl.int64) * stride_scale_b + head.to(tl.int64) * stride_scale_h
    )
    run = tl.arange(0, 4)
    word = tl.arange(0, 4)
    acc0 = tl.zeros([ROWS, 4, 4], dtype=tl.float32)
    acc1 = tl.zeros([ROWS, 4, 4], dtype=tl.float32)
    acc2 = tl.zeros([ROWS, 4, 4], dtype=tl.float32)
    acc3 = tl.zeros([ROWS, 4, 4], dtype=tl.float32)
    acc4 = tl.zeros([ROWS, 4, 4], dtype=tl.float32)
    acc5 = tl.zeros([ROWS, 4, 4], dtype=tl.float32)
    acc6 = tl.zeros([ROWS, 4, 4], dtype=tl.float32)
    acc7 = tl.zeros([ROWS, 4, 4], dtype=tl.float32)
    for r0 in tl.static_range(0, BLOCK, ROWS):
        tile_tokens = token0 % 128 + r0 + tl.arange(0, ROWS)
        tokens = tile * 128 + tile_tokens
        ok = tokens < seqlen
        words = tl.load(
            record
            + run[None, :, None] * 512
            + tile_tokens[:, None, None] * 4
            + word[None, None, :]
        )
        words = tl.where(ok[:, None, None], words, 0)
        scales = tl.load(
            scale_base
            + tl.minimum(tokens, seqlen - 1)[:, None] * stride_scale_s
            + run[None, :] * stride_scale_d
        )
        factor = tl.broadcast_to(_e8m0_factor(scales)[:, :, None], (ROWS, 4, 4))
        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _add_codes(
            words, factor, acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7
        )

    out = mean_ptr + ((b.to(tl.int64) * num_blocks + block) * nheads + head) * 128
    _store_means(out, count, acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7)


@triton.jit
def _pool_fp6_p_v(
    v_ptr,
    scale_ptr,
    mean_ptr,
    pid,
    seqlen,
    nheads,
    tiles,
    num_blocks,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
):
    """Program pid: one block of BLOCK (64 or 128) tokens of one head of an FP6-P MXFP4 V. The
    block's records are BLOCK rows, a 32-token group per 32 rows, walked ROWS (at most 32) rows at
    a time. A group shares one scale per channel, at slot group * 128 + channel pair * 8 +
    4 * nibble + run of the tile's scale record; the two codes of a byte are different channels,
    so each byte decodes once per code, under that code's scale. Rows of tokens at or past seqlen,
    found through the FP6-P order, are zeroed before the decode."""
    head = pid % nheads
    block = (pid // nheads) % num_blocks
    b = pid // (nheads * num_blocks)
    token0 = block * BLOCK
    tile = token0 // 128
    first_row = token0 % 128
    count = tl.minimum(seqlen - token0, BLOCK).to(tl.float32)
    group = (b.to(tl.int64) * nheads + head) * tiles + tile
    record = (v_ptr + group * 8192).to(tl.pointer_type(tl.int32))
    scales = scale_ptr + group * 512
    run = tl.arange(0, 4)
    word = tl.arange(0, 4)
    acc0 = tl.zeros([ROWS, 4, 4], dtype=tl.float32)
    acc1 = tl.zeros([ROWS, 4, 4], dtype=tl.float32)
    acc2 = tl.zeros([ROWS, 4, 4], dtype=tl.float32)
    acc3 = tl.zeros([ROWS, 4, 4], dtype=tl.float32)
    acc4 = tl.zeros([ROWS, 4, 4], dtype=tl.float32)
    acc5 = tl.zeros([ROWS, 4, 4], dtype=tl.float32)
    acc6 = tl.zeros([ROWS, 4, 4], dtype=tl.float32)
    acc7 = tl.zeros([ROWS, 4, 4], dtype=tl.float32)
    for g0 in tl.static_range(0, BLOCK, 32):
        # The group's scale of code n of each word: pair 4 * word + n // 2, nibble n % 2.
        slots = (
            scales + (first_row + g0) // 32 * 128 + word[None, :] * 32 + run[:, None]
        )
        f0 = _group_factor(slots + 0, ROWS)
        f1 = _group_factor(slots + 4, ROWS)
        f2 = _group_factor(slots + 8, ROWS)
        f3 = _group_factor(slots + 12, ROWS)
        f4 = _group_factor(slots + 16, ROWS)
        f5 = _group_factor(slots + 20, ROWS)
        f6 = _group_factor(slots + 24, ROWS)
        f7 = _group_factor(slots + 28, ROWS)
        for r0 in tl.static_range(0, 32, ROWS):
            # A record row is (64-token half, 32-token group, column); its token follows the
            # FP6-P order.
            rows = first_row + g0 + r0 + tl.arange(0, ROWS)
            tokens = tile * 128 + (rows // 64) * 64 + _fp6_p_v_token(rows % 64)
            ok = tokens < seqlen
            words = tl.load(
                record
                + run[None, :, None] * 512
                + rows[:, None, None] * 4
                + word[None, None, :]
            )
            words = tl.where(ok[:, None, None], words, 0)
            lo, _ = _e2m1_byte(words, f0, 0)
            _, hi = _e2m1_byte(words, f1, 0)
            acc0 += lo
            acc1 += hi
            lo, _ = _e2m1_byte(words, f2, 1)
            _, hi = _e2m1_byte(words, f3, 1)
            acc2 += lo
            acc3 += hi
            lo, _ = _e2m1_byte(words, f4, 2)
            _, hi = _e2m1_byte(words, f5, 2)
            acc4 += lo
            acc5 += hi
            lo, _ = _e2m1_byte(words, f6, 3)
            _, hi = _e2m1_byte(words, f7, 3)
            acc6 += lo
            acc7 += hi

    out = mean_ptr + ((b.to(tl.int64) * num_blocks + block) * nheads + head) * 128
    _store_means(out, count, acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7)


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
    """A row-major MXFP4 operand (Q), one program per batch, block and head."""
    _pool_rows(
        x_ptr,
        scale_ptr,
        mean_ptr,
        tl.program_id(0),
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
        BLOCK,
        ROWS,
    )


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
    """A coalesced MXFP4 K, one program per batch, block and head."""
    _pool_k(
        k_ptr,
        scale_ptr,
        mean_ptr,
        tl.program_id(0),
        seqlen,
        nheads,
        tiles,
        num_blocks,
        stride_scale_b,
        stride_scale_s,
        stride_scale_h,
        stride_scale_d,
        BLOCK,
        ROWS,
    )


_v_kernel_repr = make_kernel_repr(
    "_sol_attn_pool_mxfp4_fp6_p_v_kernel", ["BLOCK", "ROWS"]
)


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
    ROWS: tl.constexpr,
):
    """An FP6-P MXFP4 V, one program per batch, block and head."""
    _pool_fp6_p_v(
        v_ptr,
        scale_ptr,
        mean_ptr,
        tl.program_id(0),
        seqlen,
        nheads,
        tiles,
        num_blocks,
        BLOCK,
        ROWS,
    )


@triton.jit
def _e4m3_pair(words, factor, HALF: tl.constexpr):
    """Bytes 2 * HALF (lo) and 2 * HALF + 1 (hi) of each 32-bit word as FP8 E4M3, times factor
    (_e8m0_factor), as two fp32 tensors: one v_cvt_scalef32_pk_f32_fp8, whose op_sel:[a, 0] picks
    bytes 2a and 2a + 1."""
    if HALF == 0:
        pair = tl.inline_asm_elementwise(
            "v_cvt_scalef32_pk_f32_fp8 $0, $1, $2 op_sel:[0,0]",
            "=&v,v,v",
            args=[words, factor],
            dtype=tl.uint64,
            is_pure=True,
            pack=1,
        )
    else:
        pair = tl.inline_asm_elementwise(
            "v_cvt_scalef32_pk_f32_fp8 $0, $1, $2 op_sel:[1,0]",
            "=&v,v,v",
            args=[words, factor],
            dtype=tl.uint64,
            is_pure=True,
            pack=1,
        )
    lo = (pair & 0xFFFFFFFF).to(tl.uint32).to(tl.float32, bitcast=True)
    hi = (pair >> 32).to(tl.uint32).to(tl.float32, bitcast=True)
    return lo, hi


@triton.jit
def _fp6_groups(w0, w1, w2):
    """The four 3-byte groups of 12 bytes held as three little-endian uint32 words, each in the low
    24 bits of a uint32: four 6-bit codes, code j at bits 6j."""
    return (
        w0 & 0xFFFFFF,
        (w0 >> 24) | ((w1 & 0xFFFF) << 8),
        (w1 >> 16) | ((w2 & 0xFF) << 16),
        w2 >> 8,
    )


@triton.jit
def _e2m3_as_e4m3(group):
    """A 3-byte group's four E2M3 codes as the four bytes of a uint32, each an FP8 E4M3 code worth
    2^-6 of the E2M3 one: E4M3's exponent bias is E2M3's plus 6 and both have 3 mantissa bits, so
    the exponent and mantissa bits stay, subnormals included, and only the sign moves, from bit 5
    to bit 7."""
    codes = (
        (group & 0x3F)
        | ((group << 2) & 0x3F00)
        | ((group << 4) & 0x3F0000)
        | ((group << 6) & 0x3F000000)
    )
    return (codes & 0x1F1F1F1F) | ((codes & 0x20202020) << 2)


@triton.jit
def _add_fp6_group(group, factor, acc0, acc1, acc2, acc3):
    """acc_j += 2^-6 times code j of each 3-byte group (_fp6_groups), times factor."""
    fp8 = _e2m3_as_e4m3(group)
    lo, hi = _e4m3_pair(fp8, factor, 0)
    acc0 += lo
    acc1 += hi
    lo, hi = _e4m3_pair(fp8, factor, 1)
    acc2 += lo
    acc3 += hi
    return acc0, acc1, acc2, acc3


@triton.jit
def _fp6_group_sum(group, factor):
    """2^-6 times the sum of each 3-byte group's four codes, times factor."""
    fp8 = _e2m3_as_e4m3(group)
    lo0, hi0 = _e4m3_pair(fp8, factor, 0)
    lo1, hi1 = _e4m3_pair(fp8, factor, 1)
    return lo0 + hi0 + lo1 + hi1


@triton.jit
def _store_fp6_means(
    out,
    count,
    a00,
    a01,
    a02,
    a03,
    a10,
    a11,
    a12,
    a13,
    a20,
    a21,
    a22,
    a23,
    a30,
    a31,
    a32,
    a33,
):
    """Sums [ROWS, 4 runs, 2 parts] of 2^-6 times code j of 3-byte group g of each 12-byte part of
    a 32-channel run (a_gj) into out[32 * run + 8 * part + 2g + j // 2 + 16 * (j % 2)], divided by
    count: code 2i of a run is channel i, code 2i + 1 channel 16 + i."""
    base = out + tl.arange(0, 4)[:, None] * 32 + tl.arange(0, 2)[None, :] * 8
    scale = 64.0 / count
    tl.store(base + 0, tl.sum(a00, axis=0) * scale)
    tl.store(base + 16, tl.sum(a01, axis=0) * scale)
    tl.store(base + 1, tl.sum(a02, axis=0) * scale)
    tl.store(base + 17, tl.sum(a03, axis=0) * scale)
    tl.store(base + 2, tl.sum(a10, axis=0) * scale)
    tl.store(base + 18, tl.sum(a11, axis=0) * scale)
    tl.store(base + 3, tl.sum(a12, axis=0) * scale)
    tl.store(base + 19, tl.sum(a13, axis=0) * scale)
    tl.store(base + 4, tl.sum(a20, axis=0) * scale)
    tl.store(base + 20, tl.sum(a21, axis=0) * scale)
    tl.store(base + 5, tl.sum(a22, axis=0) * scale)
    tl.store(base + 21, tl.sum(a23, axis=0) * scale)
    tl.store(base + 6, tl.sum(a30, axis=0) * scale)
    tl.store(base + 22, tl.sum(a31, axis=0) * scale)
    tl.store(base + 7, tl.sum(a32, axis=0) * scale)
    tl.store(base + 23, tl.sum(a33, axis=0) * scale)


@triton.jit
def _fp6_p_v_mxfp6_token(row, field):
    """The token, within its 64-token half, that code `field` (0-31) of row `row` (0-63) of an
    FP6-P MXFP6 V record holds: the slot of the canonical MXFP6 V layout, whose token the FP6-P
    order takes with bits 2 and 5 swapped."""
    physical = 32 * (row // 32) + field
    paired = (physical & 0x0F) | ((physical & 0x10) << 1) | ((physical & 0x20) >> 1)
    byte = paired % 32
    slot = 32 * (byte // 16) + 8 * ((byte % 16) // 4) + byte % 4 + 4 * (paired // 32)
    return (slot & ~0x24) | ((slot & 0x04) << 3) | ((slot & 0x20) >> 3)


@triton.jit
def _fp6_group_sum_masked(group, factor, row, field, limit):
    """_fp6_group_sum of the codes of a 3-byte group of FP6-P V row `row`, code j being the row's
    code field + j, without those whose token in the half is at or past limit."""
    fp8 = _e2m3_as_e4m3(group)
    lo0, hi0 = _e4m3_pair(fp8, factor, 0)
    lo1, hi1 = _e4m3_pair(fp8, factor, 1)
    total = tl.where(_fp6_p_v_mxfp6_token(row, field) < limit, lo0, 0.0)
    total += tl.where(_fp6_p_v_mxfp6_token(row, field + 1) < limit, hi0, 0.0)
    total += tl.where(_fp6_p_v_mxfp6_token(row, field + 2) < limit, lo1, 0.0)
    total += tl.where(_fp6_p_v_mxfp6_token(row, field + 3) < limit, hi1, 0.0)
    return total


@triton.jit
def _pool_rows_fp6(
    x_ptr,
    scale_ptr,
    mean_ptr,
    pid,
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
    """Program pid: one block of BLOCK tokens of one head of a row-major MXFP6 operand (Q), 96
    bytes per token: per 32-channel run, two 12-byte parts read as three uint32 words each. Rows
    past seqlen read the last token and are zeroed before the decode, as in _pool_rows.
    """
    head = pid % nheads
    block = (pid // nheads) % num_blocks
    b = pid // (nheads * num_blocks)
    token0 = block * BLOCK
    count = tl.minimum(seqlen - token0, BLOCK).to(tl.float32)
    run = tl.arange(0, 4)
    part = tl.arange(0, 2)
    words_base = (
        x_ptr + b.to(tl.int64) * stride_x_b + head.to(tl.int64) * stride_x_h
    ).to(tl.pointer_type(tl.int32))
    scale_base = (
        scale_ptr + b.to(tl.int64) * stride_scale_b + head.to(tl.int64) * stride_scale_h
    )
    stride_words = stride_x_s // 4
    a00 = tl.zeros([ROWS, 4, 2], dtype=tl.float32)
    a01 = tl.zeros([ROWS, 4, 2], dtype=tl.float32)
    a02 = tl.zeros([ROWS, 4, 2], dtype=tl.float32)
    a03 = tl.zeros([ROWS, 4, 2], dtype=tl.float32)
    a10 = tl.zeros([ROWS, 4, 2], dtype=tl.float32)
    a11 = tl.zeros([ROWS, 4, 2], dtype=tl.float32)
    a12 = tl.zeros([ROWS, 4, 2], dtype=tl.float32)
    a13 = tl.zeros([ROWS, 4, 2], dtype=tl.float32)
    a20 = tl.zeros([ROWS, 4, 2], dtype=tl.float32)
    a21 = tl.zeros([ROWS, 4, 2], dtype=tl.float32)
    a22 = tl.zeros([ROWS, 4, 2], dtype=tl.float32)
    a23 = tl.zeros([ROWS, 4, 2], dtype=tl.float32)
    a30 = tl.zeros([ROWS, 4, 2], dtype=tl.float32)
    a31 = tl.zeros([ROWS, 4, 2], dtype=tl.float32)
    a32 = tl.zeros([ROWS, 4, 2], dtype=tl.float32)
    a33 = tl.zeros([ROWS, 4, 2], dtype=tl.float32)
    for r0 in tl.static_range(0, BLOCK, ROWS):
        tokens = token0 + r0 + tl.arange(0, ROWS)
        ok = (tokens < seqlen)[:, None, None]
        rows = tl.minimum(tokens, seqlen - 1)
        word = (
            words_base
            + rows[:, None, None] * stride_words
            + run[None, :, None] * 6
            + part[None, None, :] * 3
        )
        w0 = tl.where(ok, tl.load(word + 0), 0).to(tl.uint32, bitcast=True)
        w1 = tl.where(ok, tl.load(word + 1), 0).to(tl.uint32, bitcast=True)
        w2 = tl.where(ok, tl.load(word + 2), 0).to(tl.uint32, bitcast=True)
        scales = tl.load(
            scale_base + rows[:, None] * stride_scale_s + run[None, :] * stride_scale_d
        )
        factor = tl.broadcast_to(_e8m0_factor(scales)[:, :, None], (ROWS, 4, 2))
        g0, g1, g2, g3 = _fp6_groups(w0, w1, w2)
        a00, a01, a02, a03 = _add_fp6_group(g0, factor, a00, a01, a02, a03)
        a10, a11, a12, a13 = _add_fp6_group(g1, factor, a10, a11, a12, a13)
        a20, a21, a22, a23 = _add_fp6_group(g2, factor, a20, a21, a22, a23)
        a30, a31, a32, a33 = _add_fp6_group(g3, factor, a30, a31, a32, a33)

    out = mean_ptr + ((b.to(tl.int64) * num_blocks + block) * nheads + head) * 128
    _store_fp6_means(
        out,
        count,
        a00,
        a01,
        a02,
        a03,
        a10,
        a11,
        a12,
        a13,
        a20,
        a21,
        a22,
        a23,
        a30,
        a31,
        a32,
        a33,
    )


@triton.jit
def _pool_k_fp6(
    k_ptr,
    mean_ptr,
    pid,
    seqlen,
    nheads,
    tiles,
    num_blocks,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
):
    """Program pid: one block of BLOCK (64 or 128) tokens of one head of an MXFP6 K in its LDS-order
    tile records. Of a token's 24 bytes of a 32-channel group, 16 sit in the record's first 8192
    bytes and 8 in the next 4096; its E8M0 scales are in the record's scale tail, which is what the
    attention kernel reads. Tokens at or past seqlen are zeroed before the decode."""
    head = pid % nheads
    block = (pid // nheads) % num_blocks
    b = pid // (nheads * num_blocks)
    token0 = block * BLOCK
    tile = token0 // 128
    count = tl.minimum(seqlen - token0, BLOCK).to(tl.float32)
    record = k_ptr + ((b.to(tl.int64) * nheads + head) * tiles + tile) * 17408
    words = record.to(tl.pointer_type(tl.int32))
    group = tl.arange(0, 4)[None, :]
    upper = (tl.arange(0, 2) == 1)[None, None, :]
    a00 = tl.zeros([ROWS, 4, 2], dtype=tl.float32)
    a01 = tl.zeros([ROWS, 4, 2], dtype=tl.float32)
    a02 = tl.zeros([ROWS, 4, 2], dtype=tl.float32)
    a03 = tl.zeros([ROWS, 4, 2], dtype=tl.float32)
    a10 = tl.zeros([ROWS, 4, 2], dtype=tl.float32)
    a11 = tl.zeros([ROWS, 4, 2], dtype=tl.float32)
    a12 = tl.zeros([ROWS, 4, 2], dtype=tl.float32)
    a13 = tl.zeros([ROWS, 4, 2], dtype=tl.float32)
    a20 = tl.zeros([ROWS, 4, 2], dtype=tl.float32)
    a21 = tl.zeros([ROWS, 4, 2], dtype=tl.float32)
    a22 = tl.zeros([ROWS, 4, 2], dtype=tl.float32)
    a23 = tl.zeros([ROWS, 4, 2], dtype=tl.float32)
    a30 = tl.zeros([ROWS, 4, 2], dtype=tl.float32)
    a31 = tl.zeros([ROWS, 4, 2], dtype=tl.float32)
    a32 = tl.zeros([ROWS, 4, 2], dtype=tl.float32)
    a33 = tl.zeros([ROWS, 4, 2], dtype=tl.float32)
    for r0 in tl.static_range(0, BLOCK, ROWS):
        local = token0 % 128 + r0 + tl.arange(0, ROWS)
        ok = ((tile * 128 + local) < seqlen)[:, None, None]
        quarter = (local // 32)[:, None]
        lane = (local % 32)[:, None]
        # The 16-byte chunk: chunk index lane + 32 * (group % 2) + 64 * (2 * (quarter % 2) +
        # group // 2 + 4 * (quarter // 2)); the 8-byte one: [2 * quarter + group // 2]
        # [group % 2][lane] after the first 8192 bytes. Both in int32 words. A run's first
        # 12-byte part is the 16-byte chunk's words 0-2, its second the chunk's word 3 and the
        # 8-byte chunk.
        first = 4 * (
            lane
            + 32 * (group % 2)
            + 64 * (2 * (quarter % 2) + group // 2 + 4 * (quarter // 2))
        )
        second = 2048 + (2 * quarter + group // 2) * 128 + (group % 2) * 64 + lane * 2
        first = first[:, :, None]
        second = second[:, :, None]
        word0 = tl.where(upper, first + 3, first)
        word1 = tl.where(upper, second, first + 1)
        word2 = tl.where(upper, second + 1, first + 2)
        w0 = tl.where(ok, tl.load(words + word0), 0).to(tl.uint32, bitcast=True)
        w1 = tl.where(ok, tl.load(words + word1), 0).to(tl.uint32, bitcast=True)
        w2 = tl.where(ok, tl.load(words + word2), 0).to(tl.uint32, bitcast=True)
        # The tail's first 512 bytes: [lane // 16][4 * (lane % 16) + quarter][group].
        scales = tl.load(
            record
            + 16384
            + (lane // 16) * 256
            + (4 * (lane % 16) + quarter) * 4
            + group
        )
        factor = tl.broadcast_to(_e8m0_factor(scales)[:, :, None], (ROWS, 4, 2))
        g0, g1, g2, g3 = _fp6_groups(w0, w1, w2)
        a00, a01, a02, a03 = _add_fp6_group(g0, factor, a00, a01, a02, a03)
        a10, a11, a12, a13 = _add_fp6_group(g1, factor, a10, a11, a12, a13)
        a20, a21, a22, a23 = _add_fp6_group(g2, factor, a20, a21, a22, a23)
        a30, a31, a32, a33 = _add_fp6_group(g3, factor, a30, a31, a32, a33)

    out = mean_ptr + ((b.to(tl.int64) * num_blocks + block) * nheads + head) * 128
    _store_fp6_means(
        out,
        count,
        a00,
        a01,
        a02,
        a03,
        a10,
        a11,
        a12,
        a13,
        a20,
        a21,
        a22,
        a23,
        a30,
        a31,
        a32,
        a33,
    )


@triton.jit
def _pool_fp6_p_v_fp6(
    v_ptr,
    scale_ptr,
    mean_ptr,
    pid,
    seqlen,
    nheads,
    tiles,
    num_blocks,
    BLOCK: tl.constexpr,
):
    """Program pid: one block of BLOCK (64 or 128) tokens of one head of an FP6-P MXFP6 V. A tile
    record holds, per 32-channel group n and 64-token half k, 64 rows of 24 bytes: row L is channel
    32n + L % 32 over 32 tokens of the half in the FP6-P order, under one E8M0 scale at
    k * 256 + 4L + n of the tile's scale record, so a row's codes add up under its scale. Only a
    half that runs past seqlen finds each code's token, to leave out those at or past it.
    """
    head = pid % nheads
    block = (pid // nheads) % num_blocks
    b = pid // (nheads * num_blocks)
    token0 = block * BLOCK
    tile = token0 // 128
    count = tl.minimum(seqlen - token0, BLOCK).to(tl.float32)
    group = (b.to(tl.int64) * nheads + head) * tiles + tile
    words = (v_ptr + group * 12288).to(tl.pointer_type(tl.int32))
    scales = scale_ptr + group * 512
    row = tl.arange(0, 64)
    part = tl.arange(0, 2)
    first_half = (token0 % 128) // 64
    out = mean_ptr + ((b.to(tl.int64) * num_blocks + block) * nheads + head) * 128
    for n in tl.static_range(4):
        total = tl.zeros([32], dtype=tl.float32)
        for h in tl.static_range(BLOCK // 64):
            half = first_half + h
            # A row's two 12-byte parts, three uint32 words each.
            word = words + (2 * n + half) * 384 + row[:, None] * 6 + part[None, :] * 3
            w0 = tl.load(word + 0).to(tl.uint32, bitcast=True)
            w1 = tl.load(word + 1).to(tl.uint32, bitcast=True)
            w2 = tl.load(word + 2).to(tl.uint32, bitcast=True)
            factor = _e8m0_factor(tl.load(scales + half * 256 + row * 4 + n))
            factor = tl.broadcast_to(factor[:, None], (64, 2))
            g0, g1, g2, g3 = _fp6_groups(w0, w1, w2)
            limit = seqlen - (tile * 128 + half * 64)
            if limit >= 64:
                sums = (
                    _fp6_group_sum(g0, factor)
                    + _fp6_group_sum(g1, factor)
                    + _fp6_group_sum(g2, factor)
                    + _fp6_group_sum(g3, factor)
                )
            else:
                rows = row[:, None]
                field = 16 * part[None, :]
                sums = (
                    _fp6_group_sum_masked(g0, factor, rows, field, limit)
                    + _fp6_group_sum_masked(g1, factor, rows, field + 4, limit)
                    + _fp6_group_sum_masked(g2, factor, rows, field + 8, limit)
                    + _fp6_group_sum_masked(g3, factor, rows, field + 12, limit)
                )
            # Rows L and L + 32 are the same channel.
            total += tl.sum(tl.reshape(tl.sum(sums, axis=1), (2, 32)), axis=0)
        tl.store(out + n * 32 + tl.arange(0, 32), total * (64.0 / count))


_rows_fp6_kernel_repr = make_kernel_repr(
    "_sol_attn_pool_mxfp6_rows_kernel", ["BLOCK", "ROWS"]
)


@triton.jit(repr=_rows_fp6_kernel_repr)
def _sol_attn_pool_mxfp6_rows_kernel(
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
    """A row-major MXFP6 operand (Q), one program per batch, block and head."""
    _pool_rows_fp6(
        x_ptr,
        scale_ptr,
        mean_ptr,
        tl.program_id(0),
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
        BLOCK,
        ROWS,
    )


_k_fp6_kernel_repr = make_kernel_repr(
    "_sol_attn_pool_mxfp6_k_kernel", ["BLOCK", "ROWS"]
)


@triton.jit(repr=_k_fp6_kernel_repr)
def _sol_attn_pool_mxfp6_k_kernel(
    k_ptr,
    mean_ptr,
    seqlen,
    nheads,
    tiles,
    num_blocks,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
):
    """An LDS-order MXFP6 K, one program per batch, block and head."""
    _pool_k_fp6(
        k_ptr,
        mean_ptr,
        tl.program_id(0),
        seqlen,
        nheads,
        tiles,
        num_blocks,
        BLOCK,
        ROWS,
    )


_v_fp6_kernel_repr = make_kernel_repr("_sol_attn_pool_mxfp6_fp6_p_v_kernel", ["BLOCK"])


@triton.jit(repr=_v_fp6_kernel_repr)
def _sol_attn_pool_mxfp6_fp6_p_v_kernel(
    v_ptr,
    scale_ptr,
    mean_ptr,
    seqlen,
    nheads,
    tiles,
    num_blocks,
    BLOCK: tl.constexpr,
):
    """An FP6-P MXFP6 V, one program per batch, block and head."""
    _pool_fp6_p_v_fp6(
        v_ptr,
        scale_ptr,
        mean_ptr,
        tl.program_id(0),
        seqlen,
        nheads,
        tiles,
        num_blocks,
        BLOCK,
    )


_qkv_kernel_repr = make_kernel_repr(
    "_sol_attn_pool_mx_qkv_kernel",
    ["Q_FORMAT", "K_FORMAT", "V_FORMAT", "Q_BLOCK", "KV_BLOCK", "Q_ROWS", "KV_ROWS"],
)


@triton.jit(repr=_qkv_kernel_repr)
def _sol_attn_pool_mx_qkv_kernel(
    q_ptr,
    q_scale_ptr,
    q_mean_ptr,
    k_ptr,
    k_scale_ptr,
    k_mean_ptr,
    v_ptr,
    v_scale_ptr,
    v_mean_ptr,
    seqlen_q,
    seqlen_kv,
    nheads_q,
    nheads_kv,
    q_blocks,
    kv_blocks,
    kv_tiles,
    q_programs,
    k_programs,
    stride_q_b,
    stride_q_s,
    stride_q_h,
    stride_q_scale_b,
    stride_q_scale_s,
    stride_q_scale_h,
    stride_q_scale_d,
    stride_k_scale_b,
    stride_k_scale_s,
    stride_k_scale_h,
    stride_k_scale_d,
    Q_FORMAT: tl.constexpr,
    K_FORMAT: tl.constexpr,
    V_FORMAT: tl.constexpr,
    Q_BLOCK: tl.constexpr,
    KV_BLOCK: tl.constexpr,
    Q_ROWS: tl.constexpr,
    KV_ROWS: tl.constexpr,
):
    """Q, K and V in one grid: q_programs Q programs, then k_programs K programs, then the V
    programs, each the per-operand kernel's program. An operand's FORMAT is 4 (MXFP4) or 6
    (MXFP6), or 0 for one pooled elsewhere, which then has no programs here."""
    pid = tl.program_id(0)
    if pid < q_programs:
        if Q_FORMAT == 4:
            _pool_rows(
                q_ptr,
                q_scale_ptr,
                q_mean_ptr,
                pid,
                seqlen_q,
                nheads_q,
                q_blocks,
                stride_q_b,
                stride_q_s,
                stride_q_h,
                stride_q_scale_b,
                stride_q_scale_s,
                stride_q_scale_h,
                stride_q_scale_d,
                Q_BLOCK,
                Q_ROWS,
            )
        elif Q_FORMAT == 6:
            _pool_rows_fp6(
                q_ptr,
                q_scale_ptr,
                q_mean_ptr,
                pid,
                seqlen_q,
                nheads_q,
                q_blocks,
                stride_q_b,
                stride_q_s,
                stride_q_h,
                stride_q_scale_b,
                stride_q_scale_s,
                stride_q_scale_h,
                stride_q_scale_d,
                Q_BLOCK,
                Q_ROWS,
            )
    elif pid < q_programs + k_programs:
        if K_FORMAT == 4:
            _pool_k(
                k_ptr,
                k_scale_ptr,
                k_mean_ptr,
                pid - q_programs,
                seqlen_kv,
                nheads_kv,
                kv_tiles,
                kv_blocks,
                stride_k_scale_b,
                stride_k_scale_s,
                stride_k_scale_h,
                stride_k_scale_d,
                KV_BLOCK,
                KV_ROWS,
            )
        elif K_FORMAT == 6:
            _pool_k_fp6(
                k_ptr,
                k_mean_ptr,
                pid - q_programs,
                seqlen_kv,
                nheads_kv,
                kv_tiles,
                kv_blocks,
                KV_BLOCK,
                KV_ROWS,
            )
    else:
        if V_FORMAT == 4:
            _pool_fp6_p_v(
                v_ptr,
                v_scale_ptr,
                v_mean_ptr,
                pid - q_programs - k_programs,
                seqlen_kv,
                nheads_kv,
                kv_tiles,
                kv_blocks,
                KV_BLOCK,
                KV_ROWS,
            )
        elif V_FORMAT == 6:
            _pool_fp6_p_v_fp6(
                v_ptr,
                v_scale_ptr,
                v_mean_ptr,
                pid - q_programs - k_programs,
                seqlen_kv,
                nheads_kv,
                kv_tiles,
                kv_blocks,
                KV_BLOCK,
            )
