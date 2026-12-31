# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Stream-K Gluon decode for gfx1250 (GQA 8, head 64, page 64, fp8): producer and reduce in one.

The work is every sequence's pages, laid end to end. A persistent grid takes equal
contiguous slices of it, each slice by num_kv_heads / 2 adjacent programs (one per KV-head
pair, so the two halves of every 256-byte token row are read together), so every program
streams the same number of pages and the grid ends together, with no spare programs. A
(sequence, pair) unit inside one slice writes its output directly. A unit cut by slice
boundaries leaves one partial per slice it touches (at most two per program: the slice's
first piece, slot 0, and its last, slot 1); the program whose piece completes the unit
(an atomic count per unit) merges them and writes the output. The math per piece is the
decode_2h producer's (block-diagonal 16 x 128 fp8 query, K/V pages by TDM through an LDS
ring); the merge is the split reduce's: out = sum o_j 2^(m_j - M) / sum l_j 2^(m_j - M).
A sequence with no context gets a zero output. The counters must
be zero on entry; the merging program puts its unit's back to zero, so one zeroed buffer
serves every call on a stream.
"""

import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

_decode_2h_streamk_repr = make_kernel_repr(
    "kernel_unified_attention_decode_2h_streamk_gluon",
    [
        "USE_SINKS",
        "NUM_STAGES",
        "NUM_WARPS",
        "MIN_TILES",
        "SEQ_BLOCK",
        "IS_FP8_OUT",
        "MERGE_PIECES",
    ],
)


@gluon.jit(repr=_decode_2h_streamk_repr)
def kernel_unified_attention_decode_2h_streamk_gluon(
    out_ptr,  # [num_seqs, num_query_heads, 64]
    part_o_ptr,  # [PROGRAMS, 2, 16, 64] fp32 partial outputs
    part_ml_ptr,  # [PROGRAMS, 2, 2, 16] fp32 partial running max (log2) and sum
    counter_ptr,  # [num_pairs * num_seqs] int32, zero on entry, zero on exit
    query_ptr,  # [num_seqs, num_query_heads, 64] fp8
    key_cache_ptr,  # [num_blks, 64, num_kv_heads, 64] fp8, pages contiguous
    value_cache_ptr,  # [num_blks, 64, num_kv_heads, 64] fp8, pages contiguous
    sink_ptr,  # [num_query_heads] or None
    block_tables_ptr,  # [num_seqs, max_num_blocks_per_seq]
    seq_lens_ptr,  # [num_seqs], contiguous
    scale,  # float32
    q_descale_ptr,
    k_descale_ptr,
    v_descale_ptr,
    out_scale_ptr,
    num_seqs,
    num_kv_rows,  # int32: num_blks * 64
    kv_row_stride,  # int32: elements between token rows
    block_table_stride: tl.int64,
    query_stride_0: tl.int64,
    query_stride_1: tl.int64,
    out_stride_0: tl.int64,
    out_stride_1: tl.int64,
    NUM_KV_HEADS: gl.constexpr,
    USE_SINKS: gl.constexpr,
    NUM_STAGES: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    MIN_TILES: gl.constexpr,  # fewest pages per slice
    SEQ_BLOCK: gl.constexpr,  # power of two >= num_seqs
    IS_FP8_OUT: gl.constexpr,
    FP8_MIN: gl.constexpr,
    FP8_MAX: gl.constexpr,
    MERGE_PIECES: gl.constexpr,  # partials the merge reads per step
):
    HD: gl.constexpr = 64
    TILE: gl.constexpr = 64
    M: gl.constexpr = 16  # 8 query heads x 2 KV heads
    W: gl.constexpr = 2 * HD  # both heads' dims
    NP: gl.constexpr = NUM_KV_HEADS // 2
    RCP_LN2: gl.constexpr = 1.4426950408889634
    gl.static_assert(NUM_STAGES >= 2)

    if NUM_WARPS == 1:
        warp_bases: gl.constexpr = []
    elif NUM_WARPS == 2:
        warp_bases: gl.constexpr = [[0, 1]]
    else:
        gl.static_assert(NUM_WARPS == 4)
        warp_bases: gl.constexpr = [[0, 1], [0, 2]]
    QK_LAYOUT: gl.constexpr = gl.amd.AMDWMMALayout(
        version=3,
        transposed=True,
        warp_bases=warp_bases,
        reg_bases=[],
        instr_shape=[16, 16, 128],
    )
    PV_LAYOUT: gl.constexpr = gl.amd.AMDWMMALayout(
        version=3,
        transposed=True,
        warp_bases=warp_bases,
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
    RED3: gl.constexpr = gl.BlockedLayout(
        size_per_thread=[1, 1, 4],
        threads_per_warp=[1, 2, 16],
        warps_per_cta=[1, NUM_WARPS, 1],
        order=[2, 1, 0],
    )
    RED_P: gl.constexpr = gl.SliceLayout(2, RED3)  # [MERGE_PIECES, M]
    RED_O: gl.constexpr = gl.SliceLayout(0, RED3)  # [M, HD]
    KV_SHARED: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[W, 16]], [TILE, W], [1, 0]
    )
    out_ty: gl.constexpr = out_ptr.dtype.element_ty

    # The NP programs of a slice (adjacent ids) take the same pages, one KV-head pair
    # each, so they read the two halves of the same 256-byte token rows together.
    # Every program lays out the pages itself (one load of all the lengths), so there is
    # no setup launch and no dependent-load search before its first page.
    pid = gl.program_id(0)
    slice_idx = pid // NP
    pair = pid % NP
    SEQ_LAYOUT: gl.constexpr = gl.BlockedLayout([1], [32], [NUM_WARPS], [0])
    offs_s = gl.arange(0, SEQ_BLOCK, layout=SEQ_LAYOUT)
    lens = gl.load(seq_lens_ptr + offs_s, mask=offs_s < num_seqs, other=0).to(gl.int32)
    tiles = (lens + TILE - 1) // TILE
    ends = gl.cumsum(tiles, 0)
    total = gl.sum(tiles, 0)
    slices = gl.num_programs(0) // NP
    # A sequence with no context is in no slice, so its zero output is written here:
    # (sequence, pair) by the pair's program of slice sequence % slices.
    num_empty = gl.sum(((tiles == 0) & (offs_s < num_seqs)).to(gl.int32), 0)
    if (num_empty > 0) & (slice_idx < slices):
        zr = gl.arange(0, M, layout=gl.SliceLayout(1, IO_LAYOUT))
        zc = gl.arange(0, W, layout=gl.SliceLayout(0, IO_LAYOUT))
        z_own = (zc[None, :] // HD) == (zr[:, None] // 8)
        zeros = gl.zeros([M, W], gl.float32, layout=IO_LAYOUT).to(out_ty)
        for se in range(slice_idx, num_seqs, slices):
            if gl.sum(gl.where(offs_s == se, tiles, 0), 0) == 0:
                z_rows = (
                    out_ptr
                    + se.to(gl.int64) * out_stride_0
                    + (pair * M + zr).to(gl.int64)[:, None] * out_stride_1
                )
                gl.store(z_rows + (zc % HD)[None, :], zeros, mask=z_own)
    tpp = gl.maximum((total + slices - 1) // slices, MIN_TILES)
    g0 = slice_idx * tpp
    if g0 >= total:
        return
    g1 = gl.minimum(g0 + tpp, total)
    # the sequence holding page g: the first one ending after it (empty ones never do)
    s = gl.sum((ends <= g0).to(gl.int32), 0)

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

    qk_scale = scale * RCP_LN2
    if q_descale_ptr is not None:
        qk_scale = qk_scale * gl.load(q_descale_ptr)
    if k_descale_ptr is not None:
        qk_scale = qk_scale * gl.load(k_descale_ptr)
    out_factor: gl.float32 = 1.0
    if v_descale_ptr is not None:
        out_factor = gl.load(v_descale_ptr)
    out_mult: gl.float32 = 1.0
    if out_scale_ptr is not None:
        out_mult = 1.0 / gl.load(out_scale_ptr)

    offs_m = gl.arange(0, M, layout=gl.SliceLayout(1, IO_LAYOUT))
    offs_c = gl.arange(0, W, layout=gl.SliceLayout(0, IO_LAYOUT))
    own = (offs_c[None, :] // HD) == (offs_m[:, None] // 8)
    offs_mq = gl.arange(0, M, layout=gl.SliceLayout(1, QK_LAYOUT))
    offs_t = gl.arange(0, TILE, layout=gl.SliceLayout(0, QK_LAYOUT))
    offs_rp = gl.arange(0, MERGE_PIECES, layout=gl.SliceLayout(1, RED_P))
    offs_rm = gl.arange(0, M, layout=gl.SliceLayout(0, RED_P))
    offs_rd3 = gl.arange(0, HD, layout=gl.SliceLayout(0, gl.SliceLayout(1, RED3)))
    offs_om = gl.arange(0, M, layout=gl.SliceLayout(1, RED_O))
    offs_od = gl.arange(0, HD, layout=gl.SliceLayout(0, RED_O))

    g = g0
    while g < g1:
        sel = offs_s == s
        unit_hi = gl.sum(gl.where(sel, ends, 0), 0)
        num_tiles = gl.sum(gl.where(sel, tiles, 0), 0)
        seq_len = gl.sum(gl.where(sel, lens, 0), 0)
        unit_lo = unit_hi - num_tiles
        t0 = g - unit_lo
        n = gl.minimum(unit_hi, g1) - g
        col = pair * W
        blk_tbl = block_tables_ptr + s.to(gl.int64) * block_table_stride

        # Every step issues the same TDM ops (pred turns them off past the piece; a
        # predicated-off TDM op still issues and counts), so the waits keep fixed counts.
        for st in gl.static_range(NUM_STAGES - 1):
            row = (
                gl.load(blk_tbl + gl.minimum(t0 + st, num_tiles - 1)).to(gl.int32)
                * TILE
            )
            gl.amd.gfx1250.tdm.async_load(
                k_desc, [row, col], k_bufs.index(st), pred=st < n
            )
            gl.amd.gfx1250.tdm.async_load(
                v_desc, [row, col], v_bufs.index(st), pred=st < n
            )

        q_head_io = pair * M + offs_m
        q = gl.amd.cdna4.buffer_load(
            ptr=query_ptr + s.to(gl.int64) * query_stride_0,
            offsets=(q_head_io[:, None] * query_stride_1 + (offs_c[None, :] % HD)).to(
                gl.int32
            ),
            mask=own,
            other=0.0,
        )
        q_dot = gl.convert_layout(q, Q_DOT)
        m_i = gl.full(
            [M], float("-inf"), gl.float32, layout=gl.SliceLayout(1, QK_LAYOUT)
        )
        if USE_SINKS and t0 == 0:
            m_i = gl.load(sink_ptr + pair * M + offs_mq).to(gl.float32) * RCP_LN2
        l_i = gl.full([M], 1.0, gl.float32, layout=gl.SliceLayout(1, QK_LAYOUT))
        acc = gl.zeros([M, W], dtype=gl.float32, layout=PV_LAYOUT)

        for i in tl.range(0, n):
            t = i + NUM_STAGES - 1
            row = (
                gl.load(blk_tbl + gl.minimum(t0 + t, num_tiles - 1)).to(gl.int32) * TILE
            )
            gl.amd.gfx1250.tdm.async_load(
                k_desc, [row, col], k_bufs.index(t % NUM_STAGES), pred=t < n
            )
            gl.amd.gfx1250.tdm.async_load(
                v_desc, [row, col], v_bufs.index(t % NUM_STAGES), pred=t < n
            )
            buf = i % NUM_STAGES
            gl.amd.gfx1250.tdm.async_wait(2 * NUM_STAGES - 1)
            k_t = gl.amd.cdna4.async_copy.load_shared_relaxed(
                k_bufs.index(buf).permute([1, 0]), K_DOT
            )
            sc = gl.amd.gfx1250.wmma(
                q_dot, k_t, gl.zeros([M, TILE], dtype=gl.float32, layout=QK_LAYOUT)
            )
            sc = sc * qk_scale
            j = t0 + i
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
            v_t = gl.amd.cdna4.async_copy.load_shared_relaxed(v_bufs.index(buf), V_DOT)
            acc = acc * gl.convert_layout(alpha[:, None], layout=PV_LAYOUT)
            acc = gl.amd.gfx1250.wmma(p_dot, v_t, acc)
            if NUM_WARPS > 1:
                gl.barrier()

        o = gl.convert_layout(acc * out_factor, IO_LAYOUT)
        out_rows = (
            out_ptr
            + s.to(gl.int64) * out_stride_0
            + (pair * M + offs_m).to(gl.int64)[:, None] * out_stride_1
        )
        if n == num_tiles:
            # the whole unit in this slice
            l_io = gl.convert_layout(l_i, gl.SliceLayout(1, IO_LAYOUT))
            res = gl.where(l_io[:, None] == 0.0, 0.0, o / l_io[:, None]) * out_mult
            if IS_FP8_OUT:
                res = gl.clamp(res, FP8_MIN, FP8_MAX)
            gl.store(out_rows + (offs_c % HD)[None, :], res.to(out_ty), mask=own)
        else:
            slot = (g != g0).to(gl.int32)
            piece = pid * 2 + slot
            gl.store(
                part_o_ptr
                + (piece * M + offs_m)[:, None] * HD
                + (offs_c % HD)[None, :],
                o,
                mask=own,
            )
            gl.store(part_ml_ptr + piece * (2 * M) + offs_mq, m_i)
            gl.store(part_ml_ptr + piece * (2 * M) + M + offs_mq, l_i)
            if NUM_WARPS > 1:
                gl.barrier()
            first = unit_lo // tpp
            last = (unit_hi - 1) // tpp
            unit = s * NP + pair
            # release per piece; only the merging program pays the acquire (its RMW reads
            # the end of the count's release sequence, so it sees every piece's partial)
            done = gl.atomic_add(counter_ptr + unit, 1, sem="release", scope="gpu")
            if done == last - first:
                gl.atomic_add(counter_ptr + unit, 0, sem="acquire", scope="gpu")
                # every other piece of this unit is in: merge them all, MERGE_PIECES per
                # step (one load each, so the steps' latencies overlap)
                m_run = gl.full(
                    [M], float("-inf"), gl.float32, layout=gl.SliceLayout(0, RED_P)
                )
                l_run = gl.zeros([M], gl.float32, layout=gl.SliceLayout(0, RED_P))
                o_run = gl.zeros([M, HD], gl.float32, layout=RED_O)
                for c in range(first, last + 1, MERGE_PIECES):
                    sl = c + offs_rp
                    valid = (sl <= last)[:, None] & (offs_rm[None, :] < M)
                    pc = (sl * NP + pair) * 2 + (sl * tpp < unit_lo).to(gl.int32)
                    ml_rows = part_ml_ptr + pc[:, None] * (2 * M) + offs_rm[None, :]
                    m_p = gl.load(ml_rows, mask=valid, other=float("-inf"))
                    l_p = gl.load(ml_rows + M, mask=valid, other=0.0)
                    o_rows = (pc[:, None] * M + offs_rm[None, :])[
                        :, :, None
                    ] * HD + offs_rd3[None, None, :]
                    valid3 = valid[:, :, None] & (offs_rd3[None, None, :] < HD)
                    o_p = gl.load(part_o_ptr + o_rows, mask=valid3, other=0.0)
                    # a step always holds a live piece, whose max is finite
                    m_new = gl.maximum(m_run, gl.max(m_p, axis=0))
                    a = gl.exp2(m_run - m_new)
                    b = gl.exp2(m_p - m_new[None, :])
                    l_run = l_run * a + gl.sum(l_p * b, axis=0)
                    a_o = gl.convert_layout(a, gl.SliceLayout(1, RED_O))
                    o_run = o_run * a_o[:, None] + gl.sum(o_p * b[:, :, None], axis=0)
                    m_run = m_new
                l_o = gl.convert_layout(l_run, gl.SliceLayout(1, RED_O))
                res = (
                    gl.where(l_o[:, None] == 0.0, 0.0, o_run / l_o[:, None]) * out_mult
                )
                if IS_FP8_OUT:
                    res = gl.clamp(res, FP8_MIN, FP8_MAX)
                red_rows = (
                    out_ptr
                    + s.to(gl.int64) * out_stride_0
                    + (pair * M + offs_om).to(gl.int64)[:, None] * out_stride_1
                )
                gl.store(red_rows + offs_od[None, :], res.to(out_ty))
                gl.store(counter_ptr + unit, 0)

        g = gl.minimum(unit_hi, g1)
        s = gl.sum((ends <= g).to(gl.int32), 0)
