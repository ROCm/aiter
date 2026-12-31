# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Gluon two-KV-head split-KV decode producer for gfx1250 (GQA 8, head 64, page 64, fp8).

Grid (KV-head pair, sequence, segment). The 8 query heads of each of the two KV heads
make one block-diagonal 16 x 128 fp8 query, so one WMMA covers both heads. It writes
the fp32 split partials that the split-KV reduces read. K and V pages come in by TDM
(64 tokens x the pair's 128 bytes of a 256-byte NHD row) through an LDS ring of
NUM_STAGES pages, K waited for before QK and V before PV, so V lands under the softmax.
"""

import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

_decode_2h_gluon_repr = make_kernel_repr(
    "kernel_unified_attention_decode_2h_gluon",
    ["NUM_SEGMENTS_PER_SEQ", "USE_SINKS", "NUM_STAGES", "NUM_WARPS"],
)


@gluon.jit(repr=_decode_2h_gluon_repr)
def kernel_unified_attention_decode_2h_gluon(
    segm_output_ptr,  # [num_seqs, num_query_heads, NUM_SEGMENTS_PER_SEQ, 64] fp32
    segm_max_ptr,  # [num_seqs, num_query_heads, NUM_SEGMENTS_PER_SEQ] fp32
    segm_expsum_ptr,  # [num_seqs, num_query_heads, NUM_SEGMENTS_PER_SEQ] fp32
    query_ptr,  # [num_seqs, num_query_heads, 64] fp8, one decode token per seq
    key_cache_ptr,  # [num_blks, 64, num_kv_heads, 64] fp8, pages contiguous
    value_cache_ptr,  # [num_blks, 64, num_kv_heads, 64] fp8, pages contiguous
    sink_ptr,  # [num_query_heads] or None
    block_tables_ptr,  # [num_seqs, max_num_blocks_per_seq]
    seq_lens_ptr,  # [num_seqs]
    segm_tiles_ptr,  # [1] int32 tiles a KV segment covers (split rebalance), or None
    scale,  # float32
    q_descale_ptr,
    k_descale_ptr,
    v_descale_ptr,
    num_kv_rows,  # int32: num_blks * 64, the token rows of the cache
    kv_row_stride,  # int32: elements between token rows (num_kv_heads * 64 when contiguous)
    block_table_stride: tl.int64,
    query_stride_0: tl.int64,
    query_stride_1: tl.int64,
    NUM_QUERY_HEADS: gl.constexpr,
    NUM_KV_HEADS: gl.constexpr,
    NUM_SEGMENTS_PER_SEQ: gl.constexpr,
    USE_SINKS: gl.constexpr,
    NUM_STAGES: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    HD: gl.constexpr = 64
    TILE: gl.constexpr = 64
    M: gl.constexpr = 16  # 8 query heads x 2 KV heads
    W: gl.constexpr = 2 * HD  # both heads' dims
    RCP_LN2: gl.constexpr = 1.4426950408889634
    gl.static_assert(NUM_SEGMENTS_PER_SEQ > 1)
    gl.static_assert(NUM_STAGES >= 2)

    if NUM_WARPS == 1:
        qk_warp_bases: gl.constexpr = []
        pv_warp_bases: gl.constexpr = []
    elif NUM_WARPS == 2:
        qk_warp_bases: gl.constexpr = [[0, 1]]
        pv_warp_bases: gl.constexpr = [[0, 1]]
    else:
        gl.static_assert(NUM_WARPS == 4)
        qk_warp_bases: gl.constexpr = [[0, 1], [0, 2]]
        pv_warp_bases: gl.constexpr = [[0, 1], [0, 2]]
    QK_LAYOUT: gl.constexpr = gl.amd.AMDWMMALayout(
        version=3,
        transposed=True,
        warp_bases=qk_warp_bases,
        reg_bases=[],
        instr_shape=[16, 16, 128],
    )
    PV_LAYOUT: gl.constexpr = gl.amd.AMDWMMALayout(
        version=3,
        transposed=True,
        warp_bases=pv_warp_bases,
        reg_bases=[],
        instr_shape=[16, 16, 64],
    )
    Q_DOT: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=QK_LAYOUT, k_width=16
    )
    K_DOT: gl.constexpr = gl.DotOperandLayout(
        operand_index=1, parent=QK_LAYOUT, k_width=16
    )
    P_DOT: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=PV_LAYOUT, k_width=16
    )
    V_DOT: gl.constexpr = gl.DotOperandLayout(
        operand_index=1, parent=PV_LAYOUT, k_width=16
    )
    IO_LAYOUT: gl.constexpr = gl.BlockedLayout(
        size_per_thread=[1, 16],
        threads_per_warp=[4, 8],
        warps_per_cta=[NUM_WARPS, 1],
        order=[1, 0],
    )
    KV_SHARED: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[W, 16]], [TILE, W], [1, 0]
    )

    pair_idx = gl.program_id(0)
    seq_idx = gl.program_id(1)
    segm_idx = gl.program_id(2)

    seq_len = gl.load(seq_lens_ptr + seq_idx).to(gl.int32)
    if segm_tiles_ptr is not None:
        # split rebalance: every segment covers the same number of tiles
        tiles_per_segment = gl.load(segm_tiles_ptr)
    else:
        tiles_per_segment = (seq_len + NUM_SEGMENTS_PER_SEQ * TILE - 1) // (
            NUM_SEGMENTS_PER_SEQ * TILE
        )
    tile_start = segm_idx * tiles_per_segment
    if tile_start * TILE >= seq_len:
        return
    num_tiles = (seq_len + TILE - 1) // TILE
    tile_end = gl.minimum(tile_start + tiles_per_segment, num_tiles)
    n = tile_end - tile_start

    k_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=key_cache_ptr,
        shape=[num_kv_rows, NUM_KV_HEADS * HD],
        strides=[kv_row_stride, 1],
        block_shape=[TILE, W],
        layout=KV_SHARED,
    )
    v_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=value_cache_ptr,
        shape=[num_kv_rows, NUM_KV_HEADS * HD],
        strides=[kv_row_stride, 1],
        block_shape=[TILE, W],
        layout=KV_SHARED,
    )
    k_bufs = gl.allocate_shared_memory(
        key_cache_ptr.dtype.element_ty, [NUM_STAGES, TILE, W], KV_SHARED
    )
    v_bufs = gl.allocate_shared_memory(
        value_cache_ptr.dtype.element_ty, [NUM_STAGES, TILE, W], KV_SHARED
    )
    col = pair_idx * W
    blk_tbl = block_tables_ptr + seq_idx * block_table_stride

    # Every step issues the same TDM ops (pred turns them off past the segment; a
    # predicated-off TDM op still issues and counts), so the waits below keep fixed
    # counts; a TDM op in a branch makes the compiler drain all.
    # prologue: the first NUM_STAGES - 1 pages in flight
    for st in gl.static_range(NUM_STAGES - 1):
        row = (
            gl.load(blk_tbl + gl.minimum(tile_start + st, num_tiles - 1)).to(gl.int32)
            * TILE
        )
        gl.amd.gfx1250.tdm.async_load(k_desc, [row, col], k_bufs.index(st), pred=st < n)
        gl.amd.gfx1250.tdm.async_load(v_desc, [row, col], v_bufs.index(st), pred=st < n)

    # block-diagonal Q [16, 128]: row m holds its query in its own KV head's 64 columns
    offs_m = gl.arange(0, M, layout=gl.SliceLayout(1, IO_LAYOUT))
    offs_c = gl.arange(0, W, layout=gl.SliceLayout(0, IO_LAYOUT))
    own = (offs_c[None, :] // HD) == (offs_m[:, None] // 8)
    q_head_io = pair_idx * M + offs_m
    q = gl.amd.cdna4.buffer_load(
        ptr=query_ptr + seq_idx * query_stride_0,
        offsets=(q_head_io[:, None] * query_stride_1 + (offs_c[None, :] % HD)).to(
            gl.int32
        ),
        mask=own,
        other=0.0,
    )
    q_dot = gl.convert_layout(q, Q_DOT)

    qk_scale = scale * RCP_LN2
    if q_descale_ptr is not None:
        qk_scale = qk_scale * gl.load(q_descale_ptr)
    if k_descale_ptr is not None:
        qk_scale = qk_scale * gl.load(k_descale_ptr)
    out_factor: gl.float32 = 1.0
    if v_descale_ptr is not None:
        out_factor = gl.load(v_descale_ptr)

    q_head_qk = pair_idx * M + gl.arange(0, M, layout=gl.SliceLayout(1, QK_LAYOUT))
    if USE_SINKS:
        if segm_idx == 0:
            m_i = gl.load(sink_ptr + q_head_qk).to(gl.float32) * RCP_LN2
        else:
            m_i = gl.full(
                [M], float("-inf"), gl.float32, layout=gl.SliceLayout(1, QK_LAYOUT)
            )
    else:
        m_i = gl.full(
            [M], float("-inf"), gl.float32, layout=gl.SliceLayout(1, QK_LAYOUT)
        )
    l_i = gl.full([M], 1.0, gl.float32, layout=gl.SliceLayout(1, QK_LAYOUT))
    acc = gl.zeros([M, W], dtype=gl.float32, layout=PV_LAYOUT)
    offs_t = gl.arange(0, TILE, layout=gl.SliceLayout(0, QK_LAYOUT))

    for i in tl.range(0, n):
        # page i + NUM_STAGES - 1 into the slot page i - 1 left
        t = i + NUM_STAGES - 1
        row = (
            gl.load(blk_tbl + gl.minimum(tile_start + t, num_tiles - 1)).to(gl.int32)
            * TILE
        )
        gl.amd.gfx1250.tdm.async_load(
            k_desc, [row, col], k_bufs.index(t % NUM_STAGES), pred=t < n
        )
        gl.amd.gfx1250.tdm.async_load(
            v_desc, [row, col], v_bufs.index(t % NUM_STAGES), pred=t < n
        )
        buf = i % NUM_STAGES
        # TDM ops finish in issue order: K_i lands with V_i and the NUM_STAGES - 1 later
        # pages still out
        gl.amd.gfx1250.tdm.async_wait(2 * NUM_STAGES - 1)
        # relaxed: the async_wait orders the read, the compiler need not drain every
        # TDM load in flight (it cannot tell the ring slots apart)
        k_t = gl.amd.cdna4.async_copy.load_shared_relaxed(
            k_bufs.index(buf).permute([1, 0]), K_DOT
        )
        sc = gl.amd.gfx1250.wmma(
            q_dot, k_t, gl.zeros([M, TILE], dtype=gl.float32, layout=QK_LAYOUT)
        )
        sc = sc * qk_scale
        j = tile_start + i
        if (j + 1) * TILE > seq_len:
            sc = gl.where((j * TILE + offs_t)[None, :] < seq_len, sc, float("-inf"))
        m_j = gl.maximum(m_i, gl.max(sc, axis=1))
        m_j = gl.where(m_j > float("-inf"), m_j, 0.0)
        p = gl.exp2(sc - m_j[:, None])
        alpha = gl.exp2(m_i - m_j)
        l_i = l_i * alpha + gl.sum(p, axis=1)
        m_i = m_j
        p_dot = gl.convert_layout(p.to(value_cache_ptr.dtype.element_ty), P_DOT)
        gl.amd.gfx1250.tdm.async_wait(2 * NUM_STAGES - 2)
        v_t = gl.amd.cdna4.async_copy.load_shared_relaxed(
            v_bufs.index(buf), V_DOT
        )  # [64, 128]
        acc = acc * gl.convert_layout(alpha[:, None], layout=PV_LAYOUT)
        acc = gl.amd.gfx1250.wmma(p_dot, v_t, acc)
        if NUM_WARPS > 1:
            # every warp has read this slot before the next step refills it
            gl.barrier()

    # keep each row's own head half
    out = gl.convert_layout(acc * out_factor, IO_LAYOUT)
    segm_base = seq_idx.to(gl.int64) * (NUM_QUERY_HEADS * NUM_SEGMENTS_PER_SEQ * HD)
    gl.amd.cdna4.buffer_store(
        out,
        ptr=segm_output_ptr + segm_base,
        offsets=(
            q_head_io[:, None] * (NUM_SEGMENTS_PER_SEQ * HD)
            + segm_idx * HD
            + (offs_c[None, :] % HD)
        ).to(gl.int32),
        mask=own,
    )
    stat_base = seq_idx.to(gl.int64) * (NUM_QUERY_HEADS * NUM_SEGMENTS_PER_SEQ)
    stat_offs = (q_head_qk * NUM_SEGMENTS_PER_SEQ + segm_idx).to(gl.int32)
    gl.amd.cdna4.buffer_store(m_i, ptr=segm_max_ptr + stat_base, offsets=stat_offs)
    gl.amd.cdna4.buffer_store(l_i, ptr=segm_expsum_ptr + stat_base, offsets=stat_offs)
