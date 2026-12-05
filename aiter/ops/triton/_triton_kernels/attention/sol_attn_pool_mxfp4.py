# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""
Triton kernels pooling MHA v4's packed MXFP4 operands along the sequence axis into one row per block
of tokens, for Sol-Attn's pooled Q/K/V: the mean of the dequantized values, decoded on the fly from
the E2M1 codes and E8M0 scales without materialising them. gfx950 only, as MHA v4: the codes are
decoded by v_cvt_scalef32_pk_f32_fp4.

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

The codes are read as int32 words of 8: in all three layouts code n of a word is channel
8 * word + n of its 32-channel run, so a word's 8 codes decode into consecutive channels. A token
is [4 runs of 32 channels, 4 words]. Each program pools one block of one head: it walks the block
ROWS tokens at a time, adds the decoded values into one accumulator per code of a word, and reduces
across tokens once, at the end. Outputs are contiguous fp32 (batch, num_blocks, nheads, 128); a
short last block is divided by its real token count.

The three operands pool in one launch (_sol_attn_pool_mxfp4_qkv_kernel), which keeps the GPU's
memory system busy across all of them; the per-operand kernels are the same programs alone.
"""

import triton
import triton.language as tl

from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

# Bytes of one hd128 MXFP4 K or V tile record, and of one V tile's scale record.
MXFP4_TILE_BYTES = 8192
MXFP4_V_SCALE_TILE_BYTES = 512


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


_qkv_kernel_repr = make_kernel_repr(
    "_sol_attn_pool_mxfp4_qkv_kernel", ["Q_BLOCK", "KV_BLOCK", "Q_ROWS", "KV_ROWS"]
)


@triton.jit(repr=_qkv_kernel_repr)
def _sol_attn_pool_mxfp4_qkv_kernel(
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
    Q_BLOCK: tl.constexpr,
    KV_BLOCK: tl.constexpr,
    Q_ROWS: tl.constexpr,
    KV_ROWS: tl.constexpr,
):
    """Q, K and V in one grid: q_programs Q programs, then k_programs K programs, then as many V
    programs, each the per-operand kernel's program."""
    pid = tl.program_id(0)
    if pid < q_programs:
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
    elif pid < q_programs + k_programs:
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
    else:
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
