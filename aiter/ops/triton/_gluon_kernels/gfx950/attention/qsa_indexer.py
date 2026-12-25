# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# Adapted, through ROCm/ATOM#4724, from TokenSpeed's gfx950 QSA indexer
# (tokenspeed-kernel-amd 0.1.4.post20261130,
# tokenspeed_kernel_amd/ops/gfx950/attention/qsa/indexer.py),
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
"""Gluon kernels of the QSA indexer for gfx950: block scores and top-k.

The wrappers are in ``aiter.ops.triton.attention.qsa_indexer``. For each query
row, the kernels select the ``block_topk`` best visible compressed groups. The
score of a group is ``sum_h relu(q_h . k) / score_divisor``. Padding is -1.

Design (from TokenSpeed): the score kernel stacks the index heads of a tile of
query rows into the MFMA M dimension. Thus all rows of the tile that belong to
one request share each gathered key tile. Keys go through two LDS stages. The
top-k kernel bounds the threshold with a histogram of group maxima. It then
compacts the candidates into LDS and finds the threshold with 8-bit radix
passes. At the threshold, ties keep the smaller column ids.

Changes from TokenSpeed: both kernels get the visible group count of a row
from ``token_to_request``, ``query_positions`` and ``context_lens``, as the
Triton scorers do. The compressed cache is ``[pages, page_size, 1, head_dim]``
with its own page and row strides. A page table entry outside the cache gives
a score of 0, as in the Triton scorers. The score is divided by
``score_divisor``. Wave prefix sums use DPP in inline assembly, not an LLVM
IR library.
"""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

cdna4 = gl.amd.cdna4

# The kernels need the Gluon CDNA4 buffer and async-copy API of Triton 3.9.
# Older Triton builds do not have cdna4.buffer: the other kernels run there.
GLUON_RUNTIME_OK = hasattr(cdna4, "buffer") and hasattr(cdna4, "async_copy")

# Widest top-k: the candidate list (scores and ids, 2 * block_topk) and the
# 16 KB histogram must fit in the 160 KB LDS of gfx950.
MAX_TOPK = 8192
_FP32_LOWEST = gl.constexpr(-3.4028234663852886e38)


@gluon.jit
def _wave_inclusive_sum(value):
    # Inclusive int32 prefix sum over the 64 lanes of a wave, with the DPP steps of
    # _wave_sum_pair (fused_gdn_decode_qkvz.py). Each s_nop is a needed wait state.
    return gl.inline_asm_elementwise(
        """
        v_mov_b32 $0, $1
        s_nop 1
        v_add_u32 $0, $0, $0 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1
        s_nop 1
        v_add_u32 $0, $0, $0 row_shr:2 row_mask:0xf bank_mask:0xf bound_ctrl:1
        s_nop 1
        v_add_u32 $0, $0, $0 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:1
        s_nop 1
        v_add_u32 $0, $0, $0 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:1
        s_nop 1
        v_add_u32 $0, $0, $0 row_bcast:15 row_mask:0xa bank_mask:0xf bound_ctrl:1
        s_nop 1
        v_add_u32 $0, $0, $0 row_bcast:31 row_mask:0xc bank_mask:0xf bound_ctrl:1
        s_nop 1
        """,
        "=&v,v",
        [value],
        dtype=gl.int32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _row_visible(
    token_to_request,
    positions,
    context_lens,
    rows,
    mask,
    num_requests,
    max_visible,
    RATIO: gl.constexpr,
):
    # Returns the request and min((pos + 1) // R, ctx // R, max_visible), or -1
    # and 0 for a padded row. The values keep their loaded width until the clamp.
    loaded = gl.load(token_to_request + rows, mask=mask, other=-1)
    ok = mask & (loaded >= 0) & (loaded < num_requests)
    request = gl.where(ok, loaded, -1).to(gl.int32)
    position = gl.load(positions + rows, mask=mask, other=-1)
    context = gl.load(context_lens + gl.maximum(request, 0), mask=ok, other=0)
    visible = gl.minimum((position + 1) // RATIO, context // RATIO)
    visible = gl.maximum(gl.minimum(visible, max_visible), 0).to(gl.int32)
    return request, gl.where(ok, visible, 0)


@gluon.jit
def _load_tile_slots(
    page_table,
    request,
    slot_smem,
    first_tile,
    tile_step,
    frontier,
    num_cache_pages,
    stride_pt_b,
    PAGE_SIZE: gl.constexpr,
    BLOCK_N: gl.constexpr,
    CHUNK_TILES: gl.constexpr,
    num_warps: gl.constexpr,
):
    layout: gl.constexpr = gl.BlockedLayout(
        [1, BLOCK_N // 64], [1, 64], [num_warps, 1], [1, 0]
    )
    tiles = first_tile + tile_step * gl.arange(
        0, CHUNK_TILES, layout=gl.SliceLayout(1, layout)
    )
    k_n = (
        tiles[:, None] * BLOCK_N
        + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, layout))[None, :]
    )
    live = k_n < frontier
    pages = cdna4.buffer_load(
        page_table,
        (request * stride_pt_b + k_n // PAGE_SIZE).to(gl.int32),
        mask=live,
        other=0,
    )
    # Compressed slot = page * PAGE_SIZE + row. The slot is -1 at or after the
    # frontier, and for a page table entry outside the cache.
    live = live & (pages >= 0) & (pages < num_cache_pages)
    slot_smem.reshape([CHUNK_TILES, BLOCK_N]).store(
        gl.where(live, pages * PAGE_SIZE + k_n % PAGE_SIZE, -1).to(gl.int32)
    )


@gluon.jit
def _copy_key_tile(
    key_cache,
    key_smem,
    slot_smem,
    tile,
    chunk_tiles,
    stride_k_page,
    stride_k_row,
    PAGE_SIZE: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    HEAD_DIM_PAD: gl.constexpr,
    BLOCK_N: gl.constexpr,
    NUM_STAGES: gl.constexpr,
    CHUNK_TILES: gl.constexpr,
    num_warps: gl.constexpr,
):
    VEC: gl.constexpr = 8
    layout: gl.constexpr = gl.BlockedLayout(
        [VEC, 1],
        [HEAD_DIM_PAD // VEC, 64 // (HEAD_DIM_PAD // VEC)],
        [1, num_warps],
        [0, 1],
    )
    cols = gl.minimum(tile, CHUNK_TILES - 1) * BLOCK_N + gl.arange(
        0, BLOCK_N, layout=gl.SliceLayout(0, layout)
    )
    slots = slot_smem.gather(cols, axis=0)
    d = gl.arange(0, HEAD_DIM_PAD, layout=gl.SliceLayout(1, layout))
    # The launcher checks 16-byte aligned rows and pages.
    page_vecs = stride_k_page // VEC
    row_vecs = stride_k_row // VEC
    if HEAD_DIM == HEAD_DIM_PAD:
        safe = gl.maximum(slots, 0)
        rows = (
            (safe // PAGE_SIZE).to(gl.int64) * page_vecs
            + (safe % PAGE_SIZE).to(gl.int64) * row_vecs
        ) * VEC
        cdna4.async_copy.global_load_to_shared(
            key_smem.index(tile % NUM_STAGES), key_cache + rows[None, :] + d[:, None]
        )
    else:
        live = ((slots >= 0) & (tile < chunk_tiles))[None, :]
        safe = gl.maximum(slots, 0)
        rows = (
            (safe // PAGE_SIZE).to(gl.int64) * page_vecs
            + (safe % PAGE_SIZE).to(gl.int64) * row_vecs
        ) * VEC
        cdna4.async_copy.global_load_to_shared(
            key_smem.index(tile % NUM_STAGES),
            key_cache + rows[None, :] + d[:, None],
            mask=live & (d < HEAD_DIM)[:, None],
            other=0.0,
        )
    cdna4.async_copy.commit_group()


@gluon.jit
def _store_scores(scores, out_base, out_offsets, block_ids, limits):
    cdna4.buffer_store(
        scores,
        out_base,
        out_offsets[:, None] + block_ids[None, :],
        mask=block_ids[None, :] < limits[:, None],
    )


@gluon.jit
def _head_sum(
    acc, BLOCK_Q: gl.constexpr, HEADS_PAD: gl.constexpr, BLOCK_N: gl.constexpr
):
    if HEADS_PAD == 1:
        return gl.reshape(acc, [BLOCK_Q, BLOCK_N])
    else:
        halves = gl.sum(gl.reshape(acc, [BLOCK_Q, 2, HEADS_PAD // 2, BLOCK_N]), axis=1)
        return _head_sum(
            gl.reshape(halves, [BLOCK_Q * (HEADS_PAD // 2), BLOCK_N]),
            BLOCK_Q,
            HEADS_PAD // 2,
            BLOCK_N,
        )


_qsa_index_scores_repr = make_kernel_repr(
    "_qsa_index_scores_gluon_kernel",
    [
        "NUM_HEADS",
        "HEAD_DIM",
        "PAGE_SIZE",
        "RATIO",
        "BLOCK_Q",
        "BLOCK_N",
        "NUM_STAGES",
        "CHUNK_TILES",
        "NUM_XCDS",
        "num_warps",
    ],
)


@gluon.jit(
    repr=_qsa_index_scores_repr,
    do_not_specialize=[
        "rows",
        "num_blocks",
        "col_splits",
        "num_requests",
        "num_cache_pages",
    ],
)
def _qsa_index_scores_gluon_kernel(
    query,
    key_cache,
    page_table,
    token_to_request,
    positions,
    context_lens,
    logits,
    rows,
    num_blocks,
    col_splits,
    num_requests,
    num_cache_pages,
    score_divisor,
    stride_q_n,
    stride_q_h,
    stride_k_page,
    stride_k_row,
    stride_pt_b,
    stride_l_n,
    NUM_HEADS: gl.constexpr,
    HEADS_PAD: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    HEAD_DIM_PAD: gl.constexpr,
    PAGE_SIZE: gl.constexpr,
    RATIO: gl.constexpr,
    BLOCK_Q: gl.constexpr,
    BLOCK_N: gl.constexpr,
    NUM_STAGES: gl.constexpr,
    CHUNK_TILES: gl.constexpr,
    NUM_XCDS: gl.constexpr,
    num_warps: gl.constexpr,
):
    BLOCK_M: gl.constexpr = BLOCK_Q * HEADS_PAD
    mma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=False,
        warps_per_cta=[1, num_warps],
    )
    q_layout: gl.constexpr = gl.DotOperandLayout(0, mma, 8)
    k_layout: gl.constexpr = gl.DotOperandLayout(1, mma, 8)
    meta_layout: gl.constexpr = gl.BlockedLayout([1], [64], [num_warps], [0])

    pid = gl.program_id(0)
    xcd_index = pid // NUM_XCDS
    row_tiles = gl.cdiv(rows, BLOCK_Q)
    row0 = (xcd_index % row_tiles) * BLOCK_Q
    split = pid % NUM_XCDS + NUM_XCDS * (xcd_index // row_tiles)
    q_idx = gl.arange(0, BLOCK_Q, layout=meta_layout)
    q_rows = row0 + q_idx
    row_mask = q_rows < rows
    requests, complete = _row_visible(
        token_to_request,
        positions,
        context_lens,
        q_rows,
        row_mask,
        num_requests,
        num_blocks,
        RATIO,
    )

    m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, q_layout))
    d = gl.arange(0, HEAD_DIM_PAD, layout=gl.SliceLayout(0, q_layout))
    m_row = row0 + m // HEADS_PAD
    m_head = m % HEADS_PAD
    q_tile = cdna4.buffer_load(
        query,
        (m_row * stride_q_n + m_head * stride_q_h)[:, None] + d[None, :],
        mask=((m_row < rows) & (m_head < NUM_HEADS))[:, None] & (d < HEAD_DIM)[None, :],
        other=0.0,
    )

    key_smem = gl.allocate_shared_memory(
        key_cache.type.element_ty,
        [NUM_STAGES, HEAD_DIM_PAD, BLOCK_N],
        gl.SwizzledSharedLayout(
            vec=8, per_phase=1, max_phase=HEAD_DIM_PAD // 8, order=[0, 1]
        ),
    )
    slot_smem = gl.allocate_shared_memory(
        gl.int32, [CHUNK_TILES * BLOCK_N], gl.SwizzledSharedLayout(1, 1, 1, [0])
    )

    score_layout: gl.constexpr = _head_sum(
        gl.zeros([BLOCK_M, BLOCK_N], gl.float32, mma), BLOCK_Q, HEADS_PAD, BLOCK_N
    ).type.layout
    score_rows: gl.constexpr = gl.SliceLayout(1, score_layout)
    score_cols: gl.constexpr = gl.SliceLayout(0, score_layout)
    s_rows = row0 + gl.arange(0, BLOCK_Q, layout=score_rows)
    s_requests, s_complete = _row_visible(
        token_to_request,
        positions,
        context_lens,
        s_rows,
        s_rows < rows,
        num_requests,
        num_blocks,
        RATIO,
    )
    out_base = logits + row0.to(gl.int64) * stride_l_n
    out_offsets = (s_rows - row0) * stride_l_n

    start = 0
    while start < BLOCK_Q:
        request = gl.sum(gl.where(q_idx == start, requests, 0), axis=0)
        run_end = gl.min(
            gl.where((q_idx > start) & (requests != request), q_idx, BLOCK_Q), axis=0
        )
        in_run = row_mask & (q_idx >= start) & (q_idx < run_end)
        frontier = gl.where(
            request >= 0,
            gl.max(gl.where(in_run, complete, 0), axis=0),
            0,
        ).to(gl.int32)
        my_tiles = gl.maximum(gl.cdiv(frontier, BLOCK_N) - split, 0)
        my_tiles = gl.cdiv(my_tiles, col_splits)
        # Only the rows of this run: another run of the request has its own frontier.
        s_run = (s_rows >= row0 + start) & (s_rows < row0 + run_end)
        s_limit = gl.where(
            (s_rows < rows) & s_run & (s_requests == request) & (request >= 0),
            s_complete,
            0,
        )
        for chunk in range(0, my_tiles, CHUNK_TILES):
            chunk_tiles = gl.minimum(my_tiles - chunk, CHUNK_TILES)
            first_tile = split + chunk * col_splits
            _load_tile_slots(
                page_table,
                request,
                slot_smem,
                first_tile,
                col_splits,
                frontier,
                num_cache_pages,
                stride_pt_b,
                PAGE_SIZE,
                BLOCK_N,
                CHUNK_TILES,
                num_warps,
            )
            for s in gl.static_range(NUM_STAGES - 1):
                _copy_key_tile(
                    key_cache,
                    key_smem,
                    slot_smem,
                    s,
                    chunk_tiles,
                    stride_k_page,
                    stride_k_row,
                    PAGE_SIZE,
                    HEAD_DIM,
                    HEAD_DIM_PAD,
                    BLOCK_N,
                    NUM_STAGES,
                    CHUNK_TILES,
                    num_warps,
                )
            pending = gl.zeros([BLOCK_Q, BLOCK_N], gl.float32, score_layout)
            pending_ids = gl.full([BLOCK_N], 2147483647, gl.int32, score_cols)
            for t in range(chunk_tiles):
                cdna4.async_copy.wait_group(NUM_STAGES - 2)
                _store_scores(pending, out_base, out_offsets, pending_ids, s_limit)
                keys = key_smem.index(t % NUM_STAGES).load(k_layout)
                _copy_key_tile(
                    key_cache,
                    key_smem,
                    slot_smem,
                    t + NUM_STAGES - 1,
                    chunk_tiles,
                    stride_k_page,
                    stride_k_row,
                    PAGE_SIZE,
                    HEAD_DIM,
                    HEAD_DIM_PAD,
                    BLOCK_N,
                    NUM_STAGES,
                    CHUNK_TILES,
                    num_warps,
                )
                acc = gl.zeros([BLOCK_M, BLOCK_N], gl.float32, mma)
                acc = cdna4.mfma(q_tile, keys, acc)
                pending = (
                    _head_sum(gl.maximum(acc, 0.0), BLOCK_Q, HEADS_PAD, BLOCK_N)
                    / score_divisor
                )
                cols = gl.arange(0, BLOCK_N, layout=score_cols)
                # A column without a valid page read a stand-in row: its score is 0.
                slots = slot_smem.gather(t * BLOCK_N + cols, axis=0)
                pending = gl.where(slots[None, :] >= 0, pending, 0.0)
                pending_ids = (first_tile + t * col_splits) * BLOCK_N + cols
            _store_scores(pending, out_base, out_offsets, pending_ids, s_limit)
            cdna4.async_copy.wait_group(0)
        start = run_end


@gluon.jit
def _select_key(values):
    # -0.0 gets the key of +0.0, so equal scores keep the smaller ids.
    bits = gl.where(values == 0.0, 0.0, values).to(gl.uint32, bitcast=True)
    return bits ^ gl.where((bits >> 31) != 0, 0, 0x7FFFFFFF).to(gl.uint32)


@gluon.jit
def _key_score(keys):
    return (keys ^ gl.where(keys < 0x80000000, 0x7FFFFFFF, 0).to(gl.uint32)).to(
        gl.float32, bitcast=True
    )


@gluon.jit
def _chunk_scores(row_desc, start, cols, n_cols):
    values = cdna4.buffer.load(row_desc, cols, soffset=start)
    return gl.where(start + cols < n_cols, values, float("-inf"))


@gluon.jit
def _pick_digit(hist, topk, BINS: gl.constexpr, num_warps: gl.constexpr):
    V: gl.constexpr = BINS // 64
    layout: gl.constexpr = gl.BlockedLayout([1, V], [64, 1], [num_warps, 1], [1, 0])
    counts = hist.slice(0, BINS).load(gl.BlockedLayout([V], [64], [num_warps], [0]))
    counts = gl.convert_layout(gl.reshape(counts, [64, V]), layout)
    lane_total = gl.sum(counts, axis=1)
    lane_inclusive = _wave_inclusive_sum(lane_total)
    total = gl.max(lane_inclusive, axis=0)
    k = gl.minimum(total, topk)
    inclusive = (lane_inclusive - lane_total)[:, None] + gl.cumsum(counts, 1)
    before = inclusive - counts
    chosen = (before < k) & (inclusive >= k)
    bins = (
        gl.arange(0, 64, layout=gl.SliceLayout(1, layout))[:, None] * V
        + gl.arange(0, V, layout=gl.SliceLayout(0, layout))[None, :]
    )
    digit = gl.sum(gl.sum(gl.where(chosen, bins, 0), axis=1), axis=0)
    above = gl.sum(gl.sum(gl.where(chosen, before, 0), axis=1), axis=0)
    bucket = gl.sum(gl.sum(gl.where(chosen, counts, 0), axis=1), axis=0)
    return digit, above, bucket, total


@gluon.jit
def _exclusive_scan(counts, num_warps: gl.constexpr):
    lane_total = gl.sum(counts, axis=1)
    lane_inclusive = _wave_inclusive_sum(lane_total)
    waves_layout: gl.constexpr = gl.BlockedLayout(
        [1, num_warps], [64, 1], [num_warps, 1], [1, 0]
    )
    wave_total = gl.max(gl.reshape(lane_inclusive, [num_warps, 64]), axis=1)
    totals = gl.convert_layout(wave_total, gl.SliceLayout(0, waves_layout))
    waves = gl.arange(0, num_warps, layout=gl.SliceLayout(1, waves_layout))
    lower = gl.arange(0, num_warps, layout=gl.SliceLayout(0, waves_layout))
    wave_below = gl.sum(
        gl.where(lower[None, :] < waves[:, None], totals[None, :], 0), axis=1
    )
    wave_below = gl.convert_layout(wave_below, wave_total.type.layout)
    lane_below = gl.reshape(
        wave_below[:, None] + gl.reshape(lane_inclusive - lane_total, [num_warps, 64]),
        [num_warps * 64],
    )
    lane_below = gl.convert_layout(lane_below, lane_total.type.layout)
    return gl.cumsum(counts, 1) - counts + lane_below[:, None], gl.sum(totals, axis=0)


@gluon.jit
def _write_selected(
    out_row,
    ids,
    keys,
    live,
    threshold,
    remaining,
    written_above,
    equal_seen,
    num_warps: gl.constexpr,
):
    above = live & (keys < threshold)
    equal = live & (keys == threshold)
    exclusive, total = _exclusive_scan(
        above.to(gl.int32) | (equal.to(gl.int32) << 16), num_warps
    )
    equal_rank = equal_seen + (exclusive >> 16)
    take = above | (equal & (equal_rank < remaining))
    position = written_above + (exclusive & 0xFFFF) + gl.minimum(equal_rank, remaining)
    gl.store(out_row + position, ids, mask=take)
    return written_above + (total & 0xFFFF), equal_seen + (total >> 16)


@gluon.jit
def _spare_slots(values, base):
    lane = gl.arange(0, values.shape[0], layout=gl.SliceLayout(1, values.type.layout))
    return base + lane[:, None] % 64


@gluon.jit
def _count_digits(hist, keys, mask, shift):
    digits = gl.where(
        mask, ((keys >> shift) & 0xFF).to(gl.int32), _spare_slots(keys, 0)
    )
    hist.atomic_scatter_add(
        gl.reshape(mask.to(gl.int32), [keys.numel]), gl.reshape(digits, [keys.numel]), 0
    )


@gluon.jit
def _radix_digits(hist_smem, keys, live, topk, num_warps: gl.constexpr):
    hist = hist_smem.slice(0, 256)
    _count_digits(hist, keys, live, 24)
    digit, before, bucket, total = _pick_digit(hist, topk, 256, num_warps)
    prefix = digit.to(gl.uint32)
    remaining = gl.minimum(total, topk) - before
    shift = gl.to_tensor(24).to(gl.uint32)
    for p in gl.static_range(1, 4):
        if bucket > remaining:
            _count_digits(
                hist_smem.slice(256 * p, 256),
                keys,
                live & ((keys >> shift) == prefix),
                24 - 8 * p,
            )
            digit, before, bucket, _ = _pick_digit(
                hist_smem.slice(256 * p, 256), remaining, 256, num_warps
            )
            prefix = (prefix << 8) | digit.to(gl.uint32)
            remaining -= before
            shift = gl.to_tensor(24 - 8 * p).to(gl.uint32)
    return prefix, shift, remaining


@gluon.jit
def _select_full_rows(
    out_row,
    row_desc,
    n_cols,
    hist_smem,
    TOPK: gl.constexpr,
    VEC: gl.constexpr,
    num_warps: gl.constexpr,
):
    layout: gl.constexpr = gl.BlockedLayout([1, VEC], [64, 1], [num_warps, 1], [1, 0])
    CHUNK: gl.constexpr = 64 * num_warps * VEC
    lane = gl.arange(0, 64 * num_warps, layout=gl.SliceLayout(1, layout))
    cols = (
        lane[:, None] * VEC
        + gl.arange(0, VEC, layout=gl.SliceLayout(0, layout))[None, :]
    )
    prefix = gl.to_tensor(0).to(gl.uint32)
    remaining = gl.to_tensor(TOPK)
    selected = gl.to_tensor(0)
    for p in gl.static_range(4):
        hist = hist_smem.slice(256 * (4 + p), 256)
        for start in range(0, n_cols, CHUNK):
            values = _chunk_scores(row_desc, start, cols, n_cols)
            keys = _select_key(values)
            live = values >= _FP32_LOWEST
            if p > 0:
                live = live & ((keys >> (32 - 8 * p)) == prefix)
            _count_digits(hist, keys, live, 24 - 8 * p)
        digit, before, _, total = _pick_digit(hist, remaining, 256, num_warps)
        if p == 0:
            selected = gl.minimum(total, TOPK)
            remaining = selected
        prefix = (prefix << 8) | digit.to(gl.uint32)
        remaining -= before
    written_above = gl.to_tensor(0)
    equal_seen = gl.to_tensor(0)
    for start in range(0, n_cols, CHUNK):
        values = _chunk_scores(row_desc, start, cols, n_cols)
        written_above, equal_seen = _write_selected(
            out_row,
            start + cols,
            _select_key(values),
            values >= _FP32_LOWEST,
            prefix,
            remaining,
            written_above,
            equal_seen,
            num_warps,
        )
    return selected


_qsa_index_topk_repr = make_kernel_repr(
    "_qsa_index_topk_gluon_kernel",
    ["RATIO", "TOPK", "GROUP", "LIST_VEC", "GROUP_UNROLL", "num_warps"],
)


@gluon.jit(
    repr=_qsa_index_topk_repr,
    do_not_specialize=["n_cols", "stride_l_n", "stride_o_n", "num_requests"],
)
def _qsa_index_topk_gluon_kernel(
    logits,
    token_to_request,
    positions,
    context_lens,
    out,
    n_cols,
    stride_l_n,
    stride_o_n,
    num_requests,
    RATIO: gl.constexpr,
    TOPK: gl.constexpr,
    GROUP: gl.constexpr,
    LIST_VEC: gl.constexpr,
    GROUP_UNROLL: gl.constexpr,
    num_warps: gl.constexpr,
):
    # TokenSpeed's selection (see the module docstring). The length of a row is
    # its visible group count.
    THREADS: gl.constexpr = 64 * num_warps
    CAP: gl.constexpr = THREADS * LIST_VEC
    BINS: gl.constexpr = 2048
    DIGIT_SHIFT: gl.constexpr = 20
    group_layout: gl.constexpr = gl.BlockedLayout(
        [GROUP_UNROLL, GROUP], [64, 1], [num_warps, 1], [1, 0]
    )
    COMPACT_VEC: gl.constexpr = 32
    compact_layout: gl.constexpr = gl.BlockedLayout(
        [1, COMPACT_VEC], [64, 1], [num_warps, 1], [1, 0]
    )
    list_layout: gl.constexpr = gl.BlockedLayout(
        [1, LIST_VEC], [64, 1], [num_warps, 1], [1, 0]
    )
    out_layout: gl.constexpr = gl.BlockedLayout([1], [64], [num_warps], [0])
    row = gl.program_id(0)
    row_ptr = gl.multiple_of(logits + row.to(gl.int64) * stride_l_n, 16)
    out_row = out + row.to(gl.int64) * stride_o_n
    # The range check uses the loaded width, so an int64 id is not truncated.
    loaded = gl.load(token_to_request + row)
    ok = (loaded >= 0) & (loaded < num_requests)
    request = gl.where(ok, loaded, 0).to(gl.int32)
    # Positions and lengths keep their loaded width until the clamp to n_cols.
    position = gl.load(positions + row)
    context = gl.load(context_lens + request, mask=ok, other=0)
    visible = gl.minimum((position + 1) // RATIO, context // RATIO)
    visible = gl.maximum(gl.minimum(visible, n_cols), 0)
    n_cols = gl.where(ok, visible, 0).to(gl.int32)
    row_desc = cdna4.buffer.make_buffer_descriptor(row_ptr, n_cols * 4)

    smem_layout: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    LIST_CAP: gl.constexpr = CAP - 64
    GROUP_REGION: gl.constexpr = BINS
    HIST_SIZE: gl.constexpr = GROUP_REGION + 8 * 256
    hist_smem = gl.allocate_shared_memory(gl.int32, [HIST_SIZE], smem_layout)
    list_scores = gl.allocate_shared_memory(gl.int32, [CAP], smem_layout)
    list_cols = gl.allocate_shared_memory(gl.int32, [CAP], smem_layout)
    hist_smem.store(
        gl.zeros(
            [HIST_SIZE],
            gl.int32,
            gl.BlockedLayout([HIST_SIZE // THREADS], [64], [num_warps], [0]),
        )
    )
    group_hist = hist_smem.slice(0, BINS)

    GROUP_CHUNK: gl.constexpr = THREADS * GROUP_UNROLL * GROUP
    lane = gl.arange(0, THREADS * GROUP_UNROLL, layout=gl.SliceLayout(1, group_layout))
    cols = (
        lane[:, None] * GROUP
        + gl.arange(0, GROUP, layout=gl.SliceLayout(0, group_layout))[None, :]
    )
    ahead = _chunk_scores(row_desc, 0, cols, n_cols)
    for start in range(0, n_cols, GROUP_CHUNK):
        values = ahead
        ahead = _chunk_scores(row_desc, start + GROUP_CHUNK, cols, n_cols)
        group_max = gl.max(values, axis=1)
        keys = _select_key(group_max)
        live = group_max > float("-inf")
        digits = gl.where(
            live, gl.minimum(keys >> DIGIT_SHIFT, BINS - 1).to(gl.int32), lane % 64
        )
        group_hist.atomic_scatter_add(live.to(gl.int32), digits, 0)
    digit, _, _, live_groups = _pick_digit(group_hist, TOPK, BINS, num_warps)
    bound = gl.where(
        (live_groups > TOPK) & (digit < BINS - 1),
        _key_score(((digit.to(gl.uint32) + 1) << DIGIT_SHIFT) - 1),
        _FP32_LOWEST,
    )

    COMPACT_CHUNK: gl.constexpr = THREADS * COMPACT_VEC
    lane = gl.arange(0, THREADS, layout=gl.SliceLayout(1, compact_layout))
    cols = (
        lane[:, None] * COMPACT_VEC
        + gl.arange(0, COMPACT_VEC, layout=gl.SliceLayout(0, compact_layout))[None, :]
    )
    listed = gl.to_tensor(0)
    ahead = _chunk_scores(row_desc, 0, cols, n_cols)
    for start in range(0, n_cols, COMPACT_CHUNK):
        values = ahead
        ahead = _chunk_scores(row_desc, start + COMPACT_CHUNK, cols, n_cols)
        keep = values >= bound
        slot, kept = _exclusive_scan(keep.to(gl.int32), num_warps)
        slot = gl.where(
            keep, gl.minimum(slot + listed, LIST_CAP), _spare_slots(values, LIST_CAP)
        )
        slot = gl.reshape(slot, [COMPACT_CHUNK])
        list_scores.scatter(
            gl.reshape(values.to(gl.int32, bitcast=True), [COMPACT_CHUNK]), slot, 0
        )
        list_cols.scatter(gl.reshape(start + cols, [COMPACT_CHUNK]), slot, 0)
        listed += kept

    if listed <= LIST_CAP:
        shape: gl.constexpr = [THREADS, LIST_VEC]
        keys = _select_key(
            list_scores.reshape(shape).load(list_layout).to(gl.float32, bitcast=True)
        )
        list_lane = gl.arange(0, THREADS, layout=gl.SliceLayout(1, list_layout))
        index = (
            list_lane[:, None] * LIST_VEC
            + gl.arange(0, LIST_VEC, layout=gl.SliceLayout(0, list_layout))[None, :]
        )
        live = index < listed
        prefix, shift, remaining = _radix_digits(
            hist_smem.slice(GROUP_REGION, 8 * 256), keys, live, TOPK, num_warps
        )
        _write_selected(
            out_row,
            list_cols.reshape(shape).load(list_layout),
            keys >> shift,
            live,
            prefix,
            remaining,
            0,
            0,
            num_warps,
        )
        selected = gl.minimum(listed, TOPK)
    else:
        selected = _select_full_rows(
            out_row,
            row_desc,
            n_cols,
            hist_smem.slice(GROUP_REGION, 8 * 256),
            TOPK,
            COMPACT_VEC,
            num_warps,
        )
    pad = gl.arange(0, TOPK, layout=out_layout)
    gl.store(
        out_row + pad, gl.full([TOPK], -1, gl.int32, out_layout), mask=pad >= selected
    )
