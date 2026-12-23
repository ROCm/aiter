# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# Adapted, through ROCm/ATOM#4724, from TokenSpeed's gfx950 QSA sparse attention
# (tokenspeed-kernel-amd 0.1.4.post20261130,
# tokenspeed_kernel_amd/ops/gfx950/attention/qsa/sparse_attention.py),
# Copyright (c) 2026 LightSeek Foundation, MIT licensed:
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Gluon kernels of QSA sparse paged GQA for gfx950 (one-wave workgroups).

The wrapper is ``aiter.ops.triton.attention.qsa.qsa_sparse_paged_gqa``. Each
query row attends to its own logical token selection (-1 is padding) through
the block table of its request. K/V are BF16, or FP8 with one FP32 scale for
each (token, KV head).

Design (from TokenSpeed): a one-wave workgroup owns one query row, the 16-row
MFMA block of the GQA group of one KV head, and a share of the selection of
the row. The kernel translates the selection to physical slots and compacts
it in LDS, so padding costs no gathers. It gathers each 16-slot tile one tile
before the compute, as whole cache rows (16 bytes for each lane). The tiles
go through LDS into the MFMA operand layouts. Small batches split the slots
over more workgroups. A second kernel merges the partial softmax states.

Changes from TokenSpeed: the block table translation is part of the
compaction. FP8 K/V have one scale for each (token, KV head): the key scale
multiplies the score column, and the value scale multiplies the probability
of that column (the row sum stays over unscaled probabilities). Padding rows
(token_to_request < 0) give zeros. Lanes after the valid slots read the first
valid slot of the row again, not a reserved slot.
"""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

cdna4 = gl.amd.cdna4

# The kernels need the Gluon CDNA4 buffer and async-copy API of Triton 3.9.
# Older Triton builds do not have cdna4.buffer: the Triton kernel runs there.
GLUON_RUNTIME_OK = hasattr(cdna4, "buffer") and hasattr(cdna4, "async_copy")

# Slots in one tile: the N size of the 16x16 MFMA. The kernel takes no other value.
BLOCK_N = 16
# Widest selection: the slots of a row stay in LDS (4 bytes each, a power-of-two
# head and tail) next to the K/V tiles, and 8192 keeps them at 32 KB.
MAX_WIDTH = 8192


@gluon.jit
def _compacted_slot(
    head_smem,
    tail_smem,
    position,
    num_head_valid,
    WIDTH_HEAD: gl.constexpr,
    WIDTH_TAIL: gl.constexpr,
):
    slot = head_smem.gather(gl.minimum(position, WIDTH_HEAD - 1), 0)
    if WIDTH_TAIL > 0:
        tail = tail_smem.gather(
            gl.minimum(gl.maximum(position - num_head_valid, 0), WIDTH_TAIL - 1), 0
        )
        slot = gl.where(position < num_head_valid, slot, tail)
    return slot


@gluon.jit
def _gather_rows(
    cache_words,
    slots,
    head_words,
    row_words,
    layout: gl.constexpr,
    DIM_WORDS: gl.constexpr,
):
    d = gl.arange(0, DIM_WORDS, layout=gl.SliceLayout(0, layout))
    return gl.load(
        cache_words + head_words + slots.to(gl.int64)[:, None] * row_words + d[None, :]
    )


@gluon.jit
def _tile_slots(
    slots_smem,
    tail_smem,
    num_head_valid,
    first_slot,
    n,
    num_valid,
    active,
    WIDTH_HEAD: gl.constexpr,
    WIDTH_TAIL: gl.constexpr,
):
    # Lanes past the row's valid slots re-read its first valid slot (finite,
    # written data), so the gathers need no predication.
    return gl.where(
        (n < num_valid) & active,
        _compacted_slot(
            slots_smem, tail_smem, n, num_head_valid, WIDTH_HEAD, WIDTH_TAIL
        ),
        first_slot,
    )


@gluon.jit
def _load_tile(
    slots_smem,
    tail_smem,
    num_head_valid,
    first_slot,
    k_words,
    v_words,
    k_scale,
    v_scale,
    tile,
    num_valid,
    active,
    k_head,
    v_head,
    k_row_words,
    v_row_words,
    s_row,
    s_head,
    k_load: gl.constexpr,
    v_load: gl.constexpr,
    s_layout: gl.constexpr,
    K_WORDS: gl.constexpr,
    V_WORDS: gl.constexpr,
    BLOCK_N: gl.constexpr,
    WIDTH_HEAD: gl.constexpr,
    WIDTH_TAIL: gl.constexpr,
    HAS_SCALES: gl.constexpr,
):
    k_n = tile * BLOCK_N + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(1, k_load))
    v_n = tile * BLOCK_N + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(1, v_load))
    s_n = tile * BLOCK_N + gl.arange(0, BLOCK_N, layout=s_layout)
    k_slots = _tile_slots(
        slots_smem,
        tail_smem,
        num_head_valid,
        first_slot,
        k_n,
        num_valid,
        active,
        WIDTH_HEAD,
        WIDTH_TAIL,
    )
    v_slots = _tile_slots(
        slots_smem,
        tail_smem,
        num_head_valid,
        first_slot,
        v_n,
        num_valid,
        active,
        WIDTH_HEAD,
        WIDTH_TAIL,
    )
    keys = _gather_rows(k_words, k_slots, k_head, k_row_words, k_load, K_WORDS)
    values = _gather_rows(v_words, v_slots, v_head, v_row_words, v_load, V_WORDS)
    if HAS_SCALES:
        s_slots = _tile_slots(
            slots_smem,
            tail_smem,
            num_head_valid,
            first_slot,
            s_n,
            num_valid,
            active,
            WIDTH_HEAD,
            WIDTH_TAIL,
        )
        offs = s_slots.to(gl.int64) * s_row + s_head
        ks = gl.load(k_scale + offs)
        vs = gl.load(v_scale + offs)
    else:
        ks = gl.full([BLOCK_N], 1.0, gl.float32, s_layout)
        vs = ks
    return keys, values, ks, vs, s_n < num_valid


@gluon.jit
def _attend_tile(
    q_op,
    k_tile,
    v_tile,
    ks,
    vs,
    s_valid,
    m_i,
    l_i,
    acc,
    qk_scale,
    k_word_smem,
    k_smem,
    v_word_smem,
    v_smem,
    qk_mma: gl.constexpr,
    k_layout: gl.constexpr,
    pv_mma: gl.constexpr,
    p_layout: gl.constexpr,
    v_layout: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    IS_FP8: gl.constexpr,
    HAS_SCALES: gl.constexpr,
):
    k_word_smem.store(k_tile)
    keys = k_smem.permute([1, 0]).load(k_layout)
    if IS_FP8:
        keys = keys.to(q_op.dtype)
    scores = gl.zeros([BLOCK_M, BLOCK_N], gl.float32, qk_mma)
    scores = cdna4.mfma(q_op, keys, scores)
    if HAS_SCALES:
        scores = scores * (ks * qk_scale)[None, :]
    else:
        scores = scores * qk_scale
    scores = gl.where(s_valid[None, :], scores, float("-inf"))
    m_new = gl.maximum(m_i, gl.max(scores, axis=1))
    m_safe = gl.where(m_new == float("-inf"), 0.0, m_new)
    alpha = gl.exp2(m_i - m_safe)
    p = gl.exp2(scores - m_safe[:, None])
    l_i = l_i * alpha + gl.sum(p, axis=1)
    acc = acc * gl.convert_layout(alpha, gl.SliceLayout(1, pv_mma))[:, None]
    if HAS_SCALES:
        p = p * vs[None, :]
    p_op = gl.convert_layout(p.to(q_op.dtype), p_layout)
    v_word_smem.store(v_tile)
    v_op = v_smem.load(v_layout)
    if IS_FP8:
        v_op = v_op.to(q_op.dtype)
    acc = cdna4.mfma(p_op, v_op, acc)
    return m_new, l_i, acc


@gluon.constexpr_function
def _tile_layouts(dim, block_n, element_bits):
    words = dim * element_bits // 32
    pad_words = 16 * element_bits // 32
    return (
        gl.PaddedSharedLayout.with_identity_for([[dim, 16]], [block_n, dim], [1, 0]),
        gl.PaddedSharedLayout.with_identity_for(
            [[words, pad_words]], [block_n, words], [1, 0]
        ),
    )


@gluon.constexpr_function
def _word_load_layout(dim, element_bits):
    lanes = dim * element_bits // 128
    return gl.BlockedLayout([1, 4], [64 // lanes, lanes], [1, 1], [1, 0])


_qsa_sparse_paged_gqa_repr = make_kernel_repr(
    "_qsa_sparse_paged_gqa_gluon_kernel",
    [
        "GROUP",
        "NUM_KV_HEADS",
        "HEAD_DIM",
        "WIDTH",
        "PAGE_SIZE",
        "BLOCK_N",
        "SPLIT",
        "HAS_SCALES",
    ],
)


@gluon.jit(
    repr=_qsa_sparse_paged_gqa_repr,
    do_not_specialize=["num_splits", "num_rows", "num_cache_pages", "num_requests"],
)
def _qsa_sparse_paged_gqa_gluon_kernel(
    q,
    k_cache,
    v_cache,
    k_scale,
    v_scale,
    logical_indices,
    block_table,
    token_to_request,
    output,
    partial_out,
    partial_lse,
    scale_log2,
    num_splits,
    num_rows,
    num_cache_pages,
    num_requests,
    stride_q_n,
    stride_q_h,
    stride_k_slot,
    stride_k_h,
    stride_v_slot,
    stride_v_h,
    stride_s_slot,
    stride_s_h,
    stride_i_n,
    stride_t_r,
    stride_o_n,
    stride_o_h,
    GROUP: gl.constexpr,
    NUM_KV_HEADS: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    VALUE_DIM: gl.constexpr,
    WIDTH: gl.constexpr,
    WIDTH_HEAD: gl.constexpr,
    WIDTH_TAIL: gl.constexpr,
    PAGE_SIZE: gl.constexpr,
    TABLE_WIDTH: gl.constexpr,
    BLOCK_N: gl.constexpr,
    SPLIT: gl.constexpr,
    HAS_SCALES: gl.constexpr,
    num_warps: gl.constexpr,
):
    BLOCK_M: gl.constexpr = 16
    HEAD_BLOCKS: gl.constexpr = (GROUP + BLOCK_M - 1) // BLOCK_M
    gl.static_assert(num_warps == 1)
    gl.static_assert(BLOCK_N == 16)
    kv_dtype: gl.constexpr = k_cache.dtype.element_ty
    IS_FP8: gl.constexpr = kv_dtype.primitive_bitwidth == 8
    qk_mma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 32], transposed=True, warps_per_cta=[1, 1]
    )
    pv_mma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 16], transposed=True, warps_per_cta=[1, 1]
    )
    q_layout: gl.constexpr = gl.DotOperandLayout(0, qk_mma, 8)
    k_layout: gl.constexpr = gl.DotOperandLayout(1, qk_mma, 8)
    p_layout: gl.constexpr = gl.DotOperandLayout(0, pv_mma, 4)
    v_layout: gl.constexpr = gl.DotOperandLayout(1, pv_mma, 4)
    KV_BITS: gl.constexpr = kv_dtype.primitive_bitwidth
    K_WORDS: gl.constexpr = HEAD_DIM * KV_BITS // 32
    V_WORDS: gl.constexpr = VALUE_DIM * KV_BITS // 32
    k_load: gl.constexpr = _word_load_layout(HEAD_DIM, KV_BITS)
    v_load: gl.constexpr = _word_load_layout(VALUE_DIM, KV_BITS)
    head_layout: gl.constexpr = gl.BlockedLayout([4], [64], [1], [0])
    tail_layout: gl.constexpr = gl.BlockedLayout([1], [64], [1], [0])
    s_layout: gl.constexpr = gl.SliceLayout(0, qk_mma)
    slots_layout: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])

    work = gl.program_id(0)
    split = work % num_splits
    row_head = work // num_splits
    head_block = row_head % HEAD_BLOCKS
    kv_head = row_head // HEAD_BLOCKS % NUM_KV_HEADS
    row = row_head // (HEAD_BLOCKS * NUM_KV_HEADS)
    group_start = head_block * BLOCK_M

    request = gl.load(token_to_request + row).to(gl.int32)
    row_ok = (request >= 0) & (request < num_requests) & (row < num_rows)
    safe_request = gl.minimum(gl.maximum(request, 0), num_requests - 1)
    table_row = block_table + safe_request.to(gl.int64) * stride_t_r
    index_row = logical_indices + row.to(gl.int64) * stride_i_n

    # Translate the row's logical selection to physical slots (-1 invalid) and
    # compact the valid ones to the front, in LDS: a power-of-two head plus a
    # short padded tail, each compacted in its own list.
    head_cols = gl.arange(0, WIDTH_HEAD, layout=head_layout)
    logical = cdna4.buffer_load(index_row, head_cols)
    lpage = gl.maximum(logical, 0) // PAGE_SIZE
    ok = row_ok & (logical >= 0) & (lpage < TABLE_WIDTH)
    page = gl.load(table_row + gl.minimum(lpage, TABLE_WIDTH - 1), mask=ok, other=-1)
    ok = ok & (page >= 0) & (page < num_cache_pages)
    head = gl.where(ok, page * PAGE_SIZE + gl.maximum(logical, 0) % PAGE_SIZE, -1)
    head_valid = ok.to(gl.int32)
    head_before = gl.cumsum(head_valid, axis=0) - head_valid
    num_head_valid = gl.sum(head_valid, axis=0)
    num_valid = num_head_valid
    slots_smem = gl.allocate_shared_memory(gl.int32, [WIDTH_HEAD], slots_layout)
    tail_smem = slots_smem
    first_slot = gl.max(gl.where(head_before == 0, head, -1), axis=0)
    if WIDTH_TAIL > 0:
        tail_smem = gl.allocate_shared_memory(gl.int32, [WIDTH_TAIL], slots_layout)
        tail_cols = gl.arange(0, WIDTH_TAIL, layout=tail_layout)
        tl_logical = cdna4.buffer_load(
            index_row,
            WIDTH_HEAD + tail_cols,
            mask=WIDTH_HEAD + tail_cols < WIDTH,
            other=-1,
        )
        tl_lpage = gl.maximum(tl_logical, 0) // PAGE_SIZE
        tl_ok = row_ok & (tl_logical >= 0) & (tl_lpage < TABLE_WIDTH)
        tl_page = gl.load(
            table_row + gl.minimum(tl_lpage, TABLE_WIDTH - 1), mask=tl_ok, other=-1
        )
        tl_ok = tl_ok & (tl_page >= 0) & (tl_page < num_cache_pages)
        tail = gl.where(
            tl_ok, tl_page * PAGE_SIZE + gl.maximum(tl_logical, 0) % PAGE_SIZE, -1
        )
        tail_valid = tl_ok.to(gl.int32)
        tail_before = gl.cumsum(tail_valid, axis=0) - tail_valid
        num_tail_valid = gl.sum(tail_valid, axis=0)
        num_valid = num_head_valid + num_tail_valid
        first_tail = gl.max(
            gl.where((tail_before == 0) & (tail_valid > 0), tail, -1), axis=0
        )
        first_slot = gl.where(num_head_valid > 0, first_slot, first_tail)
        tail_pos = gl.where(
            tail_valid > 0, tail_before, num_tail_valid + tail_cols - tail_before
        )
        tail_smem.scatter(tail, tail_pos, 0)
    head_pos = gl.where(
        head_valid > 0, head_before, num_head_valid + head_cols - head_before
    )
    slots_smem.scatter(head, head_pos, 0)
    first_slot = gl.maximum(first_slot, 0)

    num_tiles = gl.cdiv(num_valid, BLOCK_N)
    per_split = gl.cdiv(num_tiles, num_splits)
    first = split * per_split
    last = gl.minimum(first + per_split, num_tiles)

    q_m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, q_layout))
    q_d = gl.arange(0, HEAD_DIM, layout=gl.SliceLayout(0, q_layout))
    q_offsets = (
        row.to(gl.int64) * stride_q_n
        + ((kv_head * GROUP + group_start + q_m) * stride_q_h)[:, None]
        + q_d[None, :]
    )
    q_op = gl.load(q + q_offsets, mask=(group_start + q_m < GROUP)[:, None], other=0.0)
    k_tile_layout: gl.constexpr = _tile_layouts(HEAD_DIM, BLOCK_N, KV_BITS)
    v_tile_layout: gl.constexpr = _tile_layouts(VALUE_DIM, BLOCK_N, KV_BITS)
    k_smem = gl.allocate_shared_memory(kv_dtype, [BLOCK_N, HEAD_DIM], k_tile_layout[0])
    k_word_smem = k_smem.reinterpret(gl.int32, [BLOCK_N, K_WORDS], k_tile_layout[1])
    v_smem = gl.allocate_shared_memory(kv_dtype, [BLOCK_N, VALUE_DIM], v_tile_layout[0])
    v_word_smem = v_smem.reinterpret(gl.int32, [BLOCK_N, V_WORDS], v_tile_layout[1])

    ELEMS_PER_WORD: gl.constexpr = 32 // KV_BITS
    k_words = k_cache.to(gl.pointer_type(gl.int32))
    v_words = v_cache.to(gl.pointer_type(gl.int32))
    k_head = kv_head * (stride_k_h // ELEMS_PER_WORD)
    v_head = kv_head * (stride_v_h // ELEMS_PER_WORD)
    k_row_words = stride_k_slot // ELEMS_PER_WORD
    v_row_words = stride_v_slot // ELEMS_PER_WORD
    s_head = kv_head * stride_s_h
    m_i = gl.full([BLOCK_M], float("-inf"), gl.float32, gl.SliceLayout(1, qk_mma))
    l_i = gl.zeros([BLOCK_M], gl.float32, gl.SliceLayout(1, qk_mma))
    acc = gl.zeros([BLOCK_M, VALUE_DIM], gl.float32, pv_mma)
    qk_scale = scale_log2

    k_cur, v_cur, ks_cur, vs_cur, s_cur = _load_tile(
        slots_smem,
        tail_smem,
        num_head_valid,
        first_slot,
        k_words,
        v_words,
        k_scale,
        v_scale,
        first,
        num_valid,
        first < last,
        k_head,
        v_head,
        k_row_words,
        v_row_words,
        stride_s_slot,
        s_head,
        k_load,
        v_load,
        s_layout,
        K_WORDS,
        V_WORDS,
        BLOCK_N,
        WIDTH_HEAD,
        WIDTH_TAIL,
        HAS_SCALES,
    )
    for i in range(first, last):
        k_nxt, v_nxt, ks_nxt, vs_nxt, s_nxt = _load_tile(
            slots_smem,
            tail_smem,
            num_head_valid,
            first_slot,
            k_words,
            v_words,
            k_scale,
            v_scale,
            i + 1,
            num_valid,
            i + 1 < last,
            k_head,
            v_head,
            k_row_words,
            v_row_words,
            stride_s_slot,
            s_head,
            k_load,
            v_load,
            s_layout,
            K_WORDS,
            V_WORDS,
            BLOCK_N,
            WIDTH_HEAD,
            WIDTH_TAIL,
            HAS_SCALES,
        )
        m_i, l_i, acc = _attend_tile(
            q_op,
            k_cur,
            v_cur,
            ks_cur,
            vs_cur,
            s_cur,
            m_i,
            l_i,
            acc,
            qk_scale,
            k_word_smem,
            k_smem,
            v_word_smem,
            v_smem,
            qk_mma,
            k_layout,
            pv_mma,
            p_layout,
            v_layout,
            BLOCK_M,
            BLOCK_N,
            IS_FP8,
            HAS_SCALES,
        )
        k_cur = k_nxt
        v_cur = v_nxt
        ks_cur = ks_nxt
        vs_cur = vs_nxt
        s_cur = s_nxt

    l_i = gl.convert_layout(l_i, gl.SliceLayout(1, pv_mma))
    m_i = gl.convert_layout(m_i, gl.SliceLayout(1, pv_mma))
    out = acc * (1.0 / gl.where(l_i > 0, l_i, 1.0))[:, None]
    o_m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, pv_mma))
    o_d = gl.arange(0, VALUE_DIM, layout=gl.SliceLayout(0, pv_mma))
    o_heads = kv_head * GROUP + group_start + o_m
    o_valid = group_start + o_m < GROUP
    head_mask = o_valid[:, None]
    if SPLIT:
        part = (
            row.to(gl.int64) * (GROUP * NUM_KV_HEADS) + o_heads
        ) * num_splits + split
        gl.store(
            partial_out + part[:, None] * VALUE_DIM + o_d[None, :], out, mask=head_mask
        )
        lse = gl.where(l_i > 0, m_i + gl.log2(l_i), float("-inf"))
        gl.store(partial_lse + part, lse, mask=o_valid)
    else:
        o_offsets = (
            row.to(gl.int64) * stride_o_n
            + o_heads[:, None].to(gl.int64) * stride_o_h
            + o_d[None, :]
        )
        gl.store(output + o_offsets, out.to(output.dtype.element_ty), mask=head_mask)


_qsa_merge_splits_repr = make_kernel_repr(
    "_qsa_merge_splits_gluon_kernel", ["NUM_HEADS", "VALUE_DIM", "MAX_SPLITS"]
)


@gluon.jit(repr=_qsa_merge_splits_repr, do_not_specialize=["num_splits"])
def _qsa_merge_splits_gluon_kernel(
    partial_out,
    partial_lse,
    output,
    num_splits,
    stride_o_n,
    stride_o_h,
    NUM_HEADS: gl.constexpr,
    VALUE_DIM: gl.constexpr,
    MAX_SPLITS: gl.constexpr,
    num_warps: gl.constexpr,
):
    layout: gl.constexpr = gl.BlockedLayout([1, 4], [1, 64], [num_warps, 1], [1, 0])
    row = gl.program_id(0)
    head = gl.program_id(1)
    splits = gl.arange(0, MAX_SPLITS, layout=gl.SliceLayout(1, layout))
    dv = gl.arange(0, VALUE_DIM, layout=gl.SliceLayout(0, layout))
    split_mask = splits < num_splits
    base = (row.to(gl.int64) * NUM_HEADS + head) * num_splits
    lse = gl.load(partial_lse + base + splits, mask=split_mask, other=float("-inf"))
    parts = gl.load(
        partial_out + (base + splits)[:, None] * VALUE_DIM + dv[None, :],
        mask=split_mask[:, None],
        other=0.0,
    )
    lse_max = gl.max(lse, axis=0)
    lse_max = gl.where(lse_max == float("-inf"), 0.0, lse_max)
    weights = gl.exp2(lse - lse_max)
    total = gl.sum(weights, axis=0)
    acc = gl.sum(parts * weights[:, None], axis=0)
    acc = acc / gl.where(total > 0, total, 1.0)
    gl.store(
        output + row.to(gl.int64) * stride_o_n + head * stride_o_h + dv,
        acc.to(output.dtype.element_ty),
    )
