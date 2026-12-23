# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""
Triton kernels of Sol^3 routing. The block level classifies each (query tile, KV block) pair as
Full, Mixed or Pure from pooled statistics. The token level scores each query tile's mean against
the individual keys of its Mixed blocks and keeps those above a cut, the mean plus beta3 standard
deviations of those scores. The cut's moments come from the block level too: a block's mean score
is exact from its pooled key mean, and its spread follows from the per-channel key variances
scaled by a per-row correction for cross-channel key covariance, sampled from a subset of the
blocks. The finalize kernel writes the kernel inputs from both levels.
"""

import triton
import triton.language as tl

from aiter.ops.triton._triton_kernels.common.pid_preprocessing import remap_xcd
from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

SOL3_CLASSIFY_RISK = 0
SOL3_CLASSIFY_DECIDE = 1

_sol3_kstats_kernel_repr = make_kernel_repr(
    "_sol3_kstats_kernel", ["BLOCK_N", "BLOCK_J", "HEAD_DIM"]
)
_sol3_ratio_kernel_repr = make_kernel_repr(
    "_sol3_ratio_kernel", ["BLOCK_I", "BLOCK_N", "HEAD_DIM"]
)
_sol3_classify_kernel_repr = make_kernel_repr(
    "_sol3_classify_kernel",
    [
        "PASS",
        "BLOCK_M",
        "BLOCK_N",
        "LOCAL_BAND",
        "HAS_FORCE",
        "USE_BETA2",
        "BLOCK_R",
        "BLOCK_J",
        "CHUNKS",
        "HEAD_DIM",
        "NUM_XCDS",
    ],
)
_sol3_token_kernel_repr = make_kernel_repr(
    "_sol3_token_kernel",
    ["BLOCK_I", "BLOCK_T", "CHUNKS", "BLOCK_N", "HEAD_DIM", "NUM_XCDS"],
)
_sol3_cut_kernel_repr = make_kernel_repr("_sol3_cut_kernel", ["BLOCK_W", "BLOCK_S"])
_sol3_scan_kernel_repr = make_kernel_repr("_sol3_scan_kernel", ["BLOCK_W"])
_sol3_finalize_kernel_repr = make_kernel_repr(
    "_sol3_finalize_kernel", ["BLOCK_B", "BLOCK_N", "BLOCK_P"]
)


@triton.jit
def _sol3_block_scores(
    q,
    q2,
    k_base,
    kvar_base,
    vvar_base,
    blocks,
    ok,
    seqlen_k,
    stride_t,
    score_scale,
    risk_scale,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    """
    (proxy [R, J], risk [R, J], key term [R, J], block lengths [J]) of one chunk of KV blocks.
    The key term is risk_scale * sum_d q_d^2 kvar_d.
    """
    dims = tl.arange(0, HEAD_DIM)
    off = blocks[:, None].to(tl.int64) * stride_t + dims[None, :]
    kc = tl.load(k_base + off, mask=ok[:, None], other=0.0)
    kv = tl.load(kvar_base + off, mask=ok[:, None], other=0.0)
    vv = tl.load(vvar_base + off, mask=ok[:, None], other=0.0)
    proxy = tl.dot(q, tl.trans(kc), input_precision="ieee") * score_scale
    kterm = tl.dot(q2, tl.trans(kv), input_precision="ieee") * risk_scale
    block_len = tl.minimum(seqlen_k - blocks * BLOCK_N, BLOCK_N).to(tl.float32)
    v_std = tl.sqrt(tl.sum(vv, 1) / HEAD_DIM)
    v_spread = tl.log2(block_len * tl.maximum(v_std, 1e-6))
    return proxy, proxy + v_spread[None, :] + kterm, kterm, block_len


@triton.jit(repr=_sol3_kstats_kernel_repr)
def _sol3_kstats_kernel(
    km_ptr,
    kvar_ptr,
    vvar_ptr,
    part_ptr,
    seqlen_k,
    num_kv_blocks,
    blocks_per_split,
    num_splits,
    nheads_kv,
    stride_b,
    stride_t,
    stride_h,
    BLOCK_N: tl.constexpr,
    BLOCK_J: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    """
    Program (b * nheads_kv + kv head, split) sums, over its range of KV blocks, the key means about
    block 0's, their squares, the key variances and the value spread. Writes part
    (b * nheads_kv + kv head, split, 4, d) fp32; the spread sum is in element 0 of row 3.
    """
    bkv = tl.program_id(0)
    split = tl.program_id(1)
    b = bkv // nheads_kv
    hk = bkv % nheads_kv
    dims = tl.arange(0, HEAD_DIM)
    off0 = b.to(tl.int64) * stride_b + hk.to(tl.int64) * stride_h
    k0 = tl.load(km_ptr + off0 + dims)
    acc1 = tl.zeros([BLOCK_J, HEAD_DIM], dtype=tl.float32)
    acc2 = tl.zeros([BLOCK_J, HEAD_DIM], dtype=tl.float32)
    acck = tl.zeros([BLOCK_J, HEAD_DIM], dtype=tl.float32)
    accv = tl.zeros([BLOCK_J], dtype=tl.float32)
    start = split * blocks_per_split
    end = tl.minimum(start + blocks_per_split, num_kv_blocks)
    for j0 in range(start, end, BLOCK_J):
        blocks = j0 + tl.arange(0, BLOCK_J)
        ok = blocks < end
        off = off0 + blocks[:, None].to(tl.int64) * stride_t + dims[None, :]
        kc = tl.load(km_ptr + off, mask=ok[:, None], other=0.0)
        d = tl.where(ok[:, None], kc - k0[None, :], 0.0)
        acc1 += d
        acc2 += d * d
        acck += tl.load(kvar_ptr + off, mask=ok[:, None], other=0.0)
        vv = tl.load(vvar_ptr + off, mask=ok[:, None], other=0.0)
        block_len = tl.minimum(seqlen_k - blocks * BLOCK_N, BLOCK_N).to(tl.float32)
        spread = tl.log2(
            block_len * tl.maximum(tl.sqrt(tl.sum(vv, 1) / HEAD_DIM), 1e-6)
        )
        accv += tl.where(ok, spread, 0.0)
    base = part_ptr + (bkv.to(tl.int64) * num_splits + split) * 4 * HEAD_DIM + dims
    tl.store(base, tl.sum(acc1, 0))
    tl.store(base + HEAD_DIM, tl.sum(acc2, 0))
    tl.store(base + 2 * HEAD_DIM, tl.sum(acck, 0))
    tl.store(base + 3 * HEAD_DIM, tl.where(dims == 0, tl.sum(accv, 0), 0.0))


@triton.jit(repr=_sol3_ratio_kernel_repr)
def _sol3_ratio_kernel(
    qm_ptr,
    k_ptr,
    km_ptr,
    kvar_ptr,
    part_ptr,
    num_q_tiles,
    rows_per_kv_head,
    nheads_q,
    nheads_kv,
    sample_stride,
    num_sampled,
    sampled_per_split,
    num_splits,
    stride_qm_b,
    stride_qm_t,
    stride_qm_h,
    stride_k_b,
    stride_k_s,
    stride_k_h,
    stride_km_b,
    stride_km_t,
    stride_km_h,
    BLOCK_I: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    """
    Program (row group, split, b * nheads_kv + kv head) measures, for BLOCK_I work items of one KV
    head, how far the per-channel key variances understate the spread of their scores: over the
    sampled KV blocks j = i * sample_stride, i in the split's range of num_sampled, it sums
    sum_t (qbar . (k_t - kmean_j))^2 over the block's keys, and BLOCK_N * sum_d qbar_d^2 kvar_jd.
    Every sampled block is whole. Writes the two sums to part (items, num_splits, 2) fp32.

    qm is fp32 (batch, num_q_tiles, nheads_q, d) query tile means; km and kvar are fp32 (batch,
    num_kv_blocks, nheads_kv, d) with one set of strides.
    """
    row_group = tl.program_id(0)
    split = tl.program_id(1)
    bkv = tl.program_id(2)
    b = bkv // nheads_kv
    hk = bkv % nheads_kv
    group = nheads_q // nheads_kv
    rows = row_group * BLOCK_I + tl.arange(0, BLOCK_I)
    row_ok = rows < rows_per_kv_head
    head = hk * group + rows // num_q_tiles
    tile = rows % num_q_tiles
    items = bkv.to(tl.int64) * rows_per_kv_head + rows
    dims = tl.arange(0, HEAD_DIM)
    q = tl.load(
        qm_ptr
        + b.to(tl.int64) * stride_qm_b
        + (tile.to(tl.int64) * stride_qm_t + head.to(tl.int64) * stride_qm_h)[:, None]
        + dims[None, :],
        mask=row_ok[:, None],
        other=0.0,
    )
    qb = q.to(tl.bfloat16)
    k_base = k_ptr + b.to(tl.int64) * stride_k_b + hk.to(tl.int64) * stride_k_h
    kv_off = b.to(tl.int64) * stride_km_b + hk.to(tl.int64) * stride_km_h
    toks = tl.arange(0, BLOCK_N)
    num = tl.zeros([BLOCK_I, BLOCK_N], dtype=tl.float32)
    kvs = tl.zeros([HEAD_DIM], dtype=tl.float32)
    start = split * sampled_per_split
    end = tl.minimum(start + sampled_per_split, num_sampled)
    for i in range(start, end):
        j = i * sample_stride
        kb = tl.load(
            k_base
            + (j * BLOCK_N + toks)[:, None].to(tl.int64) * stride_k_s
            + dims[None, :]
        )
        km = tl.load(km_ptr + kv_off + j * stride_km_t + dims)
        kc = (kb.to(tl.float32) - km[None, :]).to(tl.bfloat16)
        d = tl.dot(qb, tl.trans(kc))
        num += d * d
        kvs += tl.load(kvar_ptr + kv_off + j * stride_km_t + dims)
    base = part_ptr + (items * num_splits + split) * 2
    tl.store(base, tl.sum(num, 1), mask=row_ok)
    tl.store(base + 1, BLOCK_N * tl.sum(q * q * kvs[None, :], 1), mask=row_ok)


@triton.jit(repr=_sol3_classify_kernel_repr)
def _sol3_classify_kernel(
    qm_ptr,
    km_ptr,
    kvar_ptr,
    vvar_ptr,
    part_ptr,
    risk_ptr,
    force_ptr,
    full_ptr,
    mixed_ptr,
    shift_ptr,
    qbar_ptr,
    ratio_ptr,
    stats_ptr,
    seqlen_k,
    num_q_tiles,
    num_kv_blocks,
    num_splits,
    num_spans,
    num_ratio_splits,
    rows_per_kv_head,
    nheads_q,
    nheads_kv,
    stride_qm_b,
    stride_qm_t,
    stride_qm_h,
    stride_km_b,
    stride_km_t,
    stride_km_h,
    num_row_groups,
    num_programs,
    score_scale,
    risk_scale,
    beta1,
    beta2,
    PASS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    LOCAL_BAND: tl.constexpr,
    HAS_FORCE: tl.constexpr,
    USE_BETA2: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_J: tl.constexpr,
    CHUNKS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_XCDS: tl.constexpr,
):
    """
    Program (row group, span, b * nheads_kv + kv head) classifies BLOCK_R work items of one KV
    head against a span of CHUNKS * BLOCK_J KV blocks. The grid is 1D with row groups fastest,
    remapped so that the programs that read the same blocks share an XCD.

    qm is fp32 (batch, num_q_tiles, nheads_q, d) query tile means. km, kvar and vvar are fp32
    (batch, num_kv_blocks, nheads_kv, d) with one set of strides: the key means and the key and
    value per-dimension variances. part is _sol3_kstats_kernel's output. force is bool (items,
    num_kv_blocks) when HAS_FORCE.

    The Full threshold and the mean of a row's risk over the blocks follow from part alone, as
    both are linear in the block statistics. With USE_BETA2 the risk's spread does not: PASS
    CLASSIFY_RISK first writes each row's risk sum and sum of squares per span to risk (items,
    num_spans, 2), and PASS CLASSIFY_DECIDE reads them. PASS CLASSIFY_DECIDE writes full and mixed
    bool (items, num_kv_blocks), Mixed excluding Full, and from span 0 the row's mean block score
    to shift (items) fp32 and its query mean to qbar (items, d) bf16.

    PASS CLASSIFY_DECIDE also writes the moments of the row's token scores over its Mixed blocks
    to stats (items, num_spans, 3) fp32: the key count, the sum of the block scores about shift,
    and the sum of their squares plus the block variances, all weighted by block length. A block's
    variance is its key term scaled by the row's covariance ratio from ratio, the
    _sol3_ratio_kernel output (items, num_ratio_splits, 2).
    """
    pid = remap_xcd(tl.program_id(0), num_programs, NUM_XCDS)
    row_group = pid % num_row_groups
    span = (pid // num_row_groups) % num_spans
    bkv = pid // (num_row_groups * num_spans)
    b = bkv // nheads_kv
    hk = bkv % nheads_kv
    group = nheads_q // nheads_kv

    rows = row_group * BLOCK_R + tl.arange(0, BLOCK_R)
    row_ok = rows < rows_per_kv_head
    head = hk * group + rows // num_q_tiles
    tile = rows % num_q_tiles
    items = bkv.to(tl.int64) * rows_per_kv_head + rows
    dims = tl.arange(0, HEAD_DIM)
    q = tl.load(
        qm_ptr
        + b.to(tl.int64) * stride_qm_b
        + (tile.to(tl.int64) * stride_qm_t + head.to(tl.int64) * stride_qm_h)[:, None]
        + dims[None, :],
        mask=row_ok[:, None],
        other=0.0,
    )
    q2 = q * q
    # Under torch.compile the float arguments arrive as fp64.
    s2 = score_scale.to(tl.float32)
    rs = risk_scale.to(tl.float32)
    kv_off = b.to(tl.int64) * stride_km_b + hk.to(tl.int64) * stride_km_h
    k_base = km_ptr + kv_off
    kvar_base = kvar_ptr + kv_off
    vvar_base = vvar_ptr + kv_off

    if PASS == 1:
        b1 = beta1.to(tl.float32)
        n = num_kv_blocks * 1.0
        acc1 = tl.zeros([HEAD_DIM], dtype=tl.float32)
        acc2 = tl.zeros([HEAD_DIM], dtype=tl.float32)
        acck = tl.zeros([HEAD_DIM], dtype=tl.float32)
        accv = tl.zeros([HEAD_DIM], dtype=tl.float32)
        part = part_ptr + bkv.to(tl.int64) * num_splits * 4 * HEAD_DIM + dims
        for sp in range(num_splits):
            acc1 += tl.load(part + sp * 4 * HEAD_DIM)
            acc2 += tl.load(part + sp * 4 * HEAD_DIM + HEAD_DIM)
            acck += tl.load(part + sp * 4 * HEAD_DIM + 2 * HEAD_DIM)
            accv += tl.load(part + sp * 4 * HEAD_DIM + 3 * HEAD_DIM)
        dm = acc1 / n
        k_mean = tl.load(k_base + dims) + dm
        k_var = tl.maximum(acc2 / n - dm * dm, 0.0)
        mu = s2 * tl.sum(q * k_mean[None, :], 1)
        sigma = tl.sqrt(s2 * s2 * tl.sum(q2 * k_var[None, :], 1) + 1e-6)
        full_cut = mu + b1 * sigma
        if USE_BETA2:
            spans = tl.arange(0, 32)
            r_off = (items[:, None] * num_spans + spans[None, :]) * 2
            r_ok = row_ok[:, None] & (spans < num_spans)[None, :]
            r1 = tl.zeros([BLOCK_R, 32], dtype=tl.float32)
            r2 = tl.zeros([BLOCK_R, 32], dtype=tl.float32)
            for s0 in range(0, num_spans, 32):
                r1 += tl.load(
                    risk_ptr + r_off + s0 * 2,
                    mask=r_ok & (s0 + spans < num_spans)[None, :],
                    other=0.0,
                )
                r2 += tl.load(
                    risk_ptr + r_off + s0 * 2 + 1,
                    mask=r_ok & (s0 + spans < num_spans)[None, :],
                    other=0.0,
                )
            risk_cut = tl.sum(r1, 1) / n
            risk_var = tl.maximum(tl.sum(r2, 1) / n - risk_cut * risk_cut, 0.0)
            risk_cut += beta2.to(tl.float32) * tl.sqrt(risk_var + 1e-6)
        else:
            spread_mean = tl.sum(tl.where(dims == 0, accv, 0.0), 0) / n
            risk_cut = mu + spread_mean + rs * tl.sum(q2 * (acck / n)[None, :], 1)
        if span == 0:
            tl.store(shift_ptr + items, mu, mask=row_ok)
            tl.store(
                qbar_ptr + items[:, None] * HEAD_DIM + dims[None, :],
                q.to(tl.bfloat16),
                mask=row_ok[:, None],
            )
        rsplits = tl.arange(0, 16)
        rnum = tl.zeros([BLOCK_R, 16], dtype=tl.float32)
        rden = tl.zeros([BLOCK_R, 16], dtype=tl.float32)
        for s0 in range(0, num_ratio_splits, 16):
            ratio_ok = row_ok[:, None] & (s0 + rsplits < num_ratio_splits)[None, :]
            ratio_off = (items[:, None] * num_ratio_splits + s0 + rsplits[None, :]) * 2
            rnum += tl.load(ratio_ptr + ratio_off, mask=ratio_ok, other=0.0)
            rden += tl.load(ratio_ptr + ratio_off + 1, mask=ratio_ok, other=0.0)
        rn = tl.sum(rnum, 1)
        rd = tl.sum(rden, 1)
        # The key term carries risk_scale; a block's score variance carries score_scale^2.
        var_scale = tl.where(rd > 0, rn / rd, 1.0) * (s2 * s2 / rs)
        m_n = tl.zeros([BLOCK_R], dtype=tl.float32)
        m_1 = tl.zeros([BLOCK_R], dtype=tl.float32)
        m_2 = tl.zeros([BLOCK_R], dtype=tl.float32)
    else:
        r1 = tl.zeros([BLOCK_R], dtype=tl.float32)
        r2 = tl.zeros([BLOCK_R], dtype=tl.float32)

    for c in range(CHUNKS):
        blocks = (span * CHUNKS + c) * BLOCK_J + tl.arange(0, BLOCK_J)
        ok = blocks < num_kv_blocks
        proxy, risk, kterm, block_len = _sol3_block_scores(
            q,
            q2,
            k_base,
            kvar_base,
            vvar_base,
            blocks,
            ok,
            seqlen_k,
            stride_km_t,
            s2,
            rs,
            BLOCK_N,
            HEAD_DIM,
        )
        if PASS == 0:
            risk = tl.where(ok[None, :], risk, 0.0)
            r1 += tl.sum(risk, 1)
            r2 += tl.sum(risk * risk, 1)
        else:
            full = proxy > full_cut[:, None]
            if LOCAL_BAND:
                band = (
                    (blocks[None, :] + 1) * BLOCK_N > tile[:, None] * BLOCK_M - BLOCK_N
                ) & (
                    blocks[None, :] * BLOCK_N < (tile[:, None] + 1) * BLOCK_M + BLOCK_N
                )
                full = full | band
            tile_ok = row_ok[:, None] & ok[None, :]
            off = items[:, None] * num_kv_blocks + blocks[None, :]
            if HAS_FORCE:
                full = full | (tl.load(force_ptr + off, mask=tile_ok, other=0) != 0)
            mixed = ~full & (risk >= risk_cut[:, None])
            tl.store(full_ptr + off, full, mask=tile_ok)
            tl.store(mixed_ptr + off, mixed, mask=tile_ok)
            w = tl.where(mixed & tile_ok, block_len[None, :], 0.0)
            x = proxy - mu[:, None]
            m_n += tl.sum(w, 1)
            m_1 += tl.sum(w * x, 1)
            m_2 += tl.sum(w * (x * x + var_scale[:, None] * kterm), 1)
    if PASS == 0:
        base = risk_ptr + (items * num_spans + span) * 2
        tl.store(base, r1, mask=row_ok)
        tl.store(base + 1, r2, mask=row_ok)
    else:
        base = stats_ptr + (items * num_spans + span) * 3
        tl.store(base, m_n, mask=row_ok)
        tl.store(base + 1, m_1, mask=row_ok)
        tl.store(base + 2, m_2, mask=row_ok)


@triton.jit(repr=_sol3_token_kernel_repr)
def _sol3_token_kernel(
    qbar_ptr,
    k_ptr,
    mixed_ptr,
    cut_ptr,
    count_ptr,
    bits_ptr,
    seqlen_k,
    rows_per_kv_head,
    num_kv_blocks,
    num_spans,
    nheads_kv,
    num_row_groups,
    num_programs,
    stride_k_b,
    stride_k_s,
    stride_k_h,
    score_scale,
    BLOCK_I: tl.constexpr,
    BLOCK_T: tl.constexpr,
    CHUNKS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_XCDS: tl.constexpr,
):
    """
    Program (row group, span, b * nheads_kv + kv head) scores BLOCK_I query tiles of one KV head
    against a span of CHUNKS * BLOCK_T keys, BLOCK_T at a time. Work items are (b, q head,
    q tile) in launch order, so the items of one KV head are contiguous. The grid is 1D with row
    groups fastest, remapped so that the programs that read the same keys share an XCD.

    qbar is bf16 (items, HEAD_DIM). mixed is bool (items, num_kv_blocks). cut is fp32 (items).
    Writes, per block, the number of Mixed-block keys above the cut to count (items,
    num_kv_blocks) and their bit mask to bits (items, num_kv_blocks, WORDS)
    int32, bit t of word w for key block * BLOCK_N + w * BLOCK_N / WORDS + t, where
    WORDS = max(2, BLOCK_N / 32). Every chunk reads its keys, Mixed blocks or not: a branch on the
    Mixed flags would stall each chunk's key load behind its flag load, and some row of a group
    almost always has a Mixed block in the chunk anyway.
    """
    NB: tl.constexpr = BLOCK_T // BLOCK_N
    pid = remap_xcd(tl.program_id(0), num_programs, NUM_XCDS)
    row_group = pid % num_row_groups
    span = (pid // num_row_groups) % num_spans
    bkv = pid // (num_row_groups * num_spans)
    b = bkv // nheads_kv
    hk = bkv % nheads_kv

    rows = row_group * BLOCK_I + tl.arange(0, BLOCK_I)
    row_ok = rows < rows_per_kv_head
    items = bkv.to(tl.int64) * rows_per_kv_head + rows
    dims = tl.arange(0, HEAD_DIM)
    q = tl.load(
        qbar_ptr + items[:, None] * HEAD_DIM + dims[None, :],
        mask=row_ok[:, None],
        other=0.0,
    )
    k_base = k_ptr + b.to(tl.int64) * stride_k_b + hk.to(tl.int64) * stride_k_h
    mixed_row = mixed_ptr + items * num_kv_blocks
    cut = tl.load(cut_ptr + items, mask=row_ok, other=0.0)
    WORDS: tl.constexpr = max(2, BLOCK_N // 32)
    WORD_BITS: tl.constexpr = BLOCK_N // WORDS
    lane_bit = tl.full([WORD_BITS], 1, tl.int32) << tl.arange(0, WORD_BITS)
    # Under torch.compile score_scale arrives as fp64.
    scale = score_scale.to(tl.float32)

    for c in range(CHUNKS):
        chunk = span * CHUNKS + c
        blocks = chunk * NB + tl.arange(0, NB)
        tile_ok = row_ok[:, None] & (blocks < num_kv_blocks)[None, :]
        tile_mixed = tl.load(
            mixed_row[:, None] + blocks[None, :], mask=tile_ok, other=0
        )
        tokens = chunk * BLOCK_T + tl.arange(0, BLOCK_T)
        tok_ok = tokens < seqlen_k
        kb = tl.load(
            k_base + tokens[:, None].to(tl.int64) * stride_k_s + dims[None, :],
            mask=tok_ok[:, None],
            other=0.0,
        )
        score = tl.dot(q, tl.trans(kb)) * scale
        elig = (
            tl.reshape(
                tl.broadcast_to(tile_mixed[:, :, None] != 0, [BLOCK_I, NB, BLOCK_N]),
                [BLOCK_I, BLOCK_T],
            )
            & tok_ok[None, :]
        )
        chosen = tl.reshape(
            (elig & (score > cut[:, None])).to(tl.int32),
            [BLOCK_I, NB, BLOCK_N],
        )
        tile_off = items[:, None] * num_kv_blocks + blocks[None, :]
        tl.store(count_ptr + tile_off, tl.sum(chosen, 2), mask=tile_ok)
        words = tl.sum(
            tl.reshape(chosen, [BLOCK_I, NB, WORDS, WORD_BITS])
            * lane_bit[None, None, None, :],
            3,
        )
        word_idx = tl.arange(0, WORDS)[None, None, :]
        tl.store(
            bits_ptr + tile_off[:, :, None] * WORDS + word_idx,
            words,
            mask=tile_ok[:, :, None],
        )


@triton.jit(repr=_sol3_cut_kernel_repr)
def _sol3_cut_kernel(
    stats_ptr,
    shift_ptr,
    cut_ptr,
    num_items,
    num_spans,
    beta3,
    BLOCK_W: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    """
    Each row's token cut from classify's moments: shift + mean + beta3 * std of its eligible
    scores, or +inf for a row with none. stats is fp32 (items, num_spans, 3).
    """
    items = tl.program_id(0) * BLOCK_W + tl.arange(0, BLOCK_W)
    ok = items < num_items
    acc_n = tl.zeros([BLOCK_W, BLOCK_S], dtype=tl.float32)
    acc_1 = tl.zeros([BLOCK_W, BLOCK_S], dtype=tl.float32)
    acc_2 = tl.zeros([BLOCK_W, BLOCK_S], dtype=tl.float32)
    for s0 in range(0, num_spans, BLOCK_S):
        spans = s0 + tl.arange(0, BLOCK_S)
        m = ok[:, None] & (spans < num_spans)[None, :]
        base = (
            stats_ptr + (items[:, None].to(tl.int64) * num_spans + spans[None, :]) * 3
        )
        acc_n += tl.load(base, mask=m, other=0.0)
        acc_1 += tl.load(base + 1, mask=m, other=0.0)
        acc_2 += tl.load(base + 2, mask=m, other=0.0)
    cnt = tl.sum(acc_n, 1)
    s1 = tl.sum(acc_1, 1)
    sq = tl.sum(acc_2, 1)
    n = tl.maximum(cnt, 1.0)
    m1 = s1 / n
    var = tl.maximum(sq / n - m1 * m1, 0.0)
    shift = tl.load(shift_ptr + items, mask=ok, other=0.0)
    cut = tl.where(
        cnt > 0, shift + m1 + beta3.to(tl.float32) * tl.sqrt(var + 1e-6), float("inf")
    )
    tl.store(cut_ptr + items, cut, mask=ok)


@triton.jit(repr=_sol3_scan_kernel_repr)
def _sol3_scan_kernel(
    total_ptr,
    count_ptr,
    start_ptr,
    overflow_ptr,
    num_items,
    capacity,
    BLOCK_W: tl.constexpr,
):
    """
    One program over all work items in launch order. An item fits while the running sum of the
    selected keys, its own included, is within capacity; every later item then overflows too.
    Writes the fitting items' counts and exclusive starts (0 and the fitted total past them) and
    the number of items that overflow.
    """
    carry = tl.zeros([1], dtype=tl.int64)
    kept = tl.zeros([1], dtype=tl.int64)
    over = tl.zeros([1], dtype=tl.int32)
    for w0 in range(0, num_items, BLOCK_W):
        w = w0 + tl.arange(0, BLOCK_W)
        ok = w < num_items
        t = tl.load(total_ptr + w, mask=ok, other=0).to(tl.int64)
        fits = carry + tl.cumsum(t, 0) <= capacity
        cnt = tl.where(fits, t, 0)
        tl.store(count_ptr + w, cnt.to(tl.int32), mask=ok)
        tl.store(start_ptr + w, (kept + tl.cumsum(cnt, 0) - cnt).to(tl.int32), mask=ok)
        carry += tl.sum(t, 0)
        kept += tl.sum(cnt, 0)
        over += tl.sum((ok & ~fits).to(tl.int32), 0)
    tl.store(overflow_ptr + tl.arange(0, 1), over)


@triton.jit(repr=_sol3_finalize_kernel_repr)
def _sol3_finalize_kernel(
    count_ptr,
    bits_ptr,
    total_ptr,
    start_ptr,
    token_count_ptr,
    full_ptr,
    mixed_ptr,
    remaining_ptr,
    tok_ptr,
    lut_ptr,
    lut_start_ptr,
    lut_count_ptr,
    seqlen_k,
    num_kv_blocks,
    remaining_Ds,
    split_blocks,
    BLOCK_B: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    """
    Program (w, s) finishes blocks [s * split_blocks, (s + 1) * split_blocks) of work item w,
    BLOCK_B blocks at a time. A fitting item writes its selected key ids, ascending, from start[w]
    on. An item over the capacity instead has its Mixed blocks with a selected key promoted to
    Full. Then full and mixed hold the final routing in place, and remaining (items, remaining_Ds)
    uint8 each block's keys not computed exactly, 0 past num_kv_blocks.

    The item's Full blocks go to lut[w * num_kv_blocks:], ascending, with lut_start and lut_count
    their span. A split's first token and LUT slots count the selected keys and Full blocks of the
    item's earlier blocks, BLOCK_P at a time, so splits need not wait for each other. Another
    split may be promoting those blocks meanwhile, so an item over the capacity counts them Full
    from full | (count > 0), which promotion only grows, rather than from mixed, which it clears:
    only Mixed blocks have selected keys.
    """
    item = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    WORDS: tl.constexpr = max(2, BLOCK_N // 32)
    WORD_BITS: tl.constexpr = BLOCK_N // WORDS
    over = tl.load(token_count_ptr + item) != tl.load(total_ptr + item)
    b_lo = split * split_blocks
    b_hi = tl.minimum(b_lo + split_blocks, remaining_Ds)
    b_end = tl.minimum(b_hi, num_kv_blocks)

    running = tl.load(start_ptr + item)
    lut_running = 0
    for p0 in range(0, tl.minimum(b_lo, num_kv_blocks), BLOCK_P):
        prev = p0 + tl.arange(0, BLOCK_P)
        before = prev < tl.minimum(b_lo, num_kv_blocks)
        off = item * num_kv_blocks + prev
        cnt = tl.load(count_ptr + off, mask=before, other=0)
        full = tl.load(full_ptr + off, mask=before, other=0) != 0
        if over:
            full = full | (cnt > 0)
        else:
            running += tl.sum(cnt)
        lut_running += tl.sum(full.to(tl.int32))

    lut_base = lut_ptr + item * num_kv_blocks
    lane = tl.arange(0, BLOCK_N)
    for b0 in range(b_lo, b_hi, BLOCK_B):
        blocks = b0 + tl.arange(0, BLOCK_B)
        ok = blocks < b_end
        off = item * num_kv_blocks + blocks
        cnt = tl.load(count_ptr + off, mask=ok, other=0)
        full = tl.load(full_ptr + off, mask=ok, other=0) != 0
        mixed = tl.load(mixed_ptr + off, mask=ok, other=0) != 0
        if over:
            full = full | (mixed & (cnt > 0))
            cnt = tl.zeros_like(cnt)
        block_len = tl.minimum(seqlen_k - blocks * BLOCK_N, BLOCK_N)
        left = tl.where(full | ~ok, 0, block_len - cnt)
        tl.store(
            remaining_ptr + item * remaining_Ds + blocks,
            left.to(tl.uint8),
            mask=blocks < b_hi,
        )
        if over:
            tl.store(full_ptr + off, full, mask=ok)
            tl.store(mixed_ptr + off, mixed & ~full, mask=ok)
        f = (full & ok).to(tl.int32)
        tl.store(
            lut_base + lut_running + tl.cumsum(f, 0) - f,
            blocks.to(tl.int32),
            mask=f != 0,
        )
        lut_running += tl.sum(f)
        n = tl.sum(cnt)
        if n > 0:
            word = off[:, None] * WORDS + lane[None, :] // WORD_BITS
            bits = tl.load(
                bits_ptr + word, mask=ok[:, None] & (cnt > 0)[:, None], other=0
            )
            hit = (bits >> (lane[None, :] % WORD_BITS)) & 1
            first = running + tl.cumsum(cnt, 0) - cnt
            slot = first[:, None] + tl.cumsum(hit, 1) - 1
            tl.store(
                tok_ptr + slot,
                blocks[:, None] * BLOCK_N + lane[None, :],
                mask=hit != 0,
            )
            running += n
    if split == tl.num_programs(1) - 1:
        tl.store(lut_count_ptr + item, lut_running)
    if split == 0:
        tl.store(lut_start_ptr + item, (item * num_kv_blocks).to(tl.int32))
