# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Gluon (gfx1250) sparse MLA on a per-tensor fp8 KV cache ("fp8_scalar") with fp8
dots. Rows are 512 e4m3 bytes, rope inside the row, V is the whole row.
sparse_mla_fwd (attention/sparse_mla.py) launches it on gfx1250."""

import math

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from aiter.ops.triton._gluon_kernels.gfx950.attention.sparse_mla import (
    _epilogue_store,
    _next_pow2,
)
from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

LOG2E: gl.constexpr = gl.constexpr(1.4426950408889634)
LN2: gl.constexpr = gl.constexpr(0.6931471805599453)
E4M3_MAX: gl.constexpr = gl.constexpr(448.0)
_LOG2_E4M3_MAX = math.log2(448.0)
D: gl.constexpr = gl.constexpr(512)  # row width = QK width = V width
QK_K: gl.constexpr = gl.constexpr(128)  # K of one QK WMMA
INV_ROPE_DIM: gl.constexpr = gl.constexpr(64)  # dims the output's inverse RoPE turns


@gluon.constexpr_function
def _warp_bases(num_warps, n_warps):
    """WMMA warp bases in tile units: n_warps along N first, the rest along M."""
    bases = []
    b = 1
    while b < n_warps:
        bases.append([0, b])
        b *= 2
    m = 1
    while b < num_warps:
        bases.append([m, 0])
        m *= 2
        b *= 2
    return bases


@gluon.constexpr_function
def _cmax(a, b):
    return max(a, b)


@gluon.constexpr_function
def _cmin(a, b):
    return min(a, b)


@gluon.constexpr_function
def _p_scale_log2(lazy_log2):
    return _LOG2_E4M3_MAX - lazy_log2


@gluon.constexpr_function
def _inv_p_scale(lazy_log2):
    return 2.0 ** (lazy_log2 - _LOG2_E4M3_MAX)


@gluon.jit
def _tile_span(j, main_tiles, n_main, n_extra, BLOCK_K: gl.constexpr):
    """(first key of tile j in its list, that list's length, is_main)."""
    is_main = j < main_tiles
    k0 = gl.where(is_main, j, j - main_tiles) * BLOCK_K
    n = gl.where(is_main, n_main, n_extra)
    return k0, n, is_main


@gluon.jit
def _tile_ids(
    j, main_tiles, n_main, n_extra, idx_main, idx_extra, BLOCK_K: gl.constexpr,
    ID_L: gl.constexpr,
):  # fmt: skip
    """Slot ids of tile j's keys, one vector load spread over the lanes, used a
    step later. Keys past the list end repeat its last key, so a masked column
    still reads a real row."""
    k0, n, is_main = _tile_span(j, main_tiles, n_main, n_extra, BLOCK_K)
    kk = gl.minimum(k0 + gl.arange(0, BLOCK_K, layout=ID_L), n - 1)
    return gl.amd.cdna4.buffer_load(
        gl.where(is_main, idx_main, idx_extra), kk, mask=kk >= 0
    )


@gluon.jit
def _gather(
    j, s, dst, main_tiles, kv_ptr, x_kv_ptr, main_rows, extra_rows, main_row0,
    extra_row0, main_stride, extra_stride, MAIN_BLOCK_LOG2: gl.constexpr,
    EXTRA_BLOCK_LOG2: gl.constexpr, BLOCK_K: gl.constexpr, KV_SH: gl.constexpr,
    SLOT_L: gl.constexpr,
):  # fmt: skip
    """Tile j (slot ids s) into dst by TDM gather, from the list's cache. The
    gather takes its row ids in scalar registers: every lane holds all."""
    is_main = j < main_tiles
    if is_main:
        rows = (
            main_row0
            + (s >> MAIN_BLOCK_LOG2) * main_stride
            + (s & ((1 << MAIN_BLOCK_LOG2) - 1))
        )
    else:
        rows = (
            extra_row0
            + (s >> EXTRA_BLOCK_LOG2) * extra_stride
            + (s & ((1 << EXTRA_BLOCK_LOG2) - 1))
        )
    desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=gl.where(is_main, kv_ptr, x_kv_ptr),
        shape=[gl.where(is_main, main_rows, extra_rows), D],
        strides=[D, 1],
        block_shape=[BLOCK_K, D],
        layout=KV_SH,
    )
    gl.amd.gfx1250.tdm.async_gather(desc, gl.convert_layout(rows, SLOT_L), dst)


@gluon.jit
def _attend_tile(
    kvt, q0, q1, q2, q3, c, m_i, l_i, acc, k0, n,
    QK_L: gl.constexpr, PV_L: gl.constexpr, LAZY_LOG2: gl.constexpr,
):  # fmt: skip
    """One tile: scores, online softmax with a lazy max, P (e4m3) V."""
    BLOCK_M: gl.constexpr = q0.shape[0]
    BLOCK_K: gl.constexpr = kvt.shape[0]
    P_SCALE_LOG2: gl.constexpr = _p_scale_log2(LAZY_LOG2)
    dk: gl.constexpr = gl.DotOperandLayout(1, QK_L, 16)
    dp: gl.constexpr = gl.DotOperandLayout(0, PV_L, 8)
    dv: gl.constexpr = gl.DotOperandLayout(1, PV_L, 8)
    S = gl.zeros([BLOCK_M, BLOCK_K], gl.float32, QK_L)
    S = gl.amd.gfx1250.wmma(q0, kvt.slice(0, QK_K, dim=1).permute([1, 0]).load(dk), S)
    S = gl.amd.gfx1250.wmma(
        q1, kvt.slice(QK_K, QK_K, dim=1).permute([1, 0]).load(dk), S
    )
    S = gl.amd.gfx1250.wmma(
        q2, kvt.slice(2 * QK_K, QK_K, dim=1).permute([1, 0]).load(dk), S
    )
    S = gl.amd.gfx1250.wmma(
        q3, kvt.slice(3 * QK_K, QK_K, dim=1).permute([1, 0]).load(dk), S
    )
    kcol = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(0, QK_L))
    S = gl.where((k0 + kcol < n)[None, :], S, float("-inf"))
    # c > 0, so the max of the scaled scores is the scaled max
    m_cand = gl.maximum(m_i, gl.max(S, axis=1) * c)
    m_new = gl.where(m_cand > m_i + LAZY_LOG2, m_cand, m_i)
    # a row with no key so far keeps m = -inf: subtract 0, rescale by 1
    live = m_new > float("-inf")
    alpha = gl.where(live, gl.exp2(m_i - m_new), 1.0)
    m_sub = gl.where(live, m_new - P_SCALE_LOG2, 0.0)
    p = gl.exp2(S * c[:, None] - m_sub[:, None])
    l_i = l_i * alpha + gl.sum(p, axis=1)
    p8 = gl.convert_layout(p.to(gl.float8e4nv), dp)
    acc = acc * gl.convert_layout(alpha, gl.SliceLayout(1, PV_L))[:, None]
    acc = gl.amd.gfx1250.wmma(p8, kvt.load(dv), acc)
    return m_new, l_i, acc


_sparse_mla_fp8_repr = make_kernel_repr(
    "_sparse_mla_fp8_gfx1250",
    [
        "BLOCK_H",
        "BLOCK_K",
        "NUM_BUFFERS",
        "QK_N_WARPS",
        "HAS_EXTRA",
        "Q_BF16",
        "SPLIT",
    ],
)


@gluon.jit(
    repr=_sparse_mla_fp8_repr,
    do_not_specialize=[
        "num_queries", "num_splits", "main_row0", "extra_row0", "main_stride",
        "extra_stride", "main_rows", "extra_rows",
    ],
    do_not_specialize_on_alignment=["pos_ptr"],
)  # fmt: skip
def _sparse_mla_fp8(
    q_ptr,  # [C, H, 512] e4m3 or bf16
    kv_ptr,  # e4m3 base of the main list's cache, rows of 512 B
    x_kv_ptr,  # e4m3 base of the extra list's cache (may be kv_ptr)
    out_ptr,  # [C, H, 512] bf16 or MXFP8 e4m3 data; unused when split
    indptr_ptr,  # [C + 1] int32
    idx_ptr,  # int32 slot ids
    x_indptr_ptr,  # [C + 1] int32, the extra list (ignored without HAS_EXTRA)
    x_idx_ptr,
    sink_ptr,  # [H] f32 or None
    q_scale_ptr,  # [1] f32 for fp8 q
    ks_ptr,  # [1] f32 cache scale, both lists
    lse_ptr,  # [C, H] f32 or None
    part_m_ptr,  # [C, P, H] f32 split partials
    part_l_ptr,
    part_acc_ptr,  # [C, P, H, 512] bf16
    # output epilogue as on gfx950; None when off
    pos_ptr,
    cos_sin_ptr,
    out_scale_ptr,
    main_rows,  # descriptor row extents
    extra_rows,
    main_row0,  # slot s -> row0 + (s >> log2 block) * stride + s % block
    main_stride,
    extra_row0,
    extra_stride,
    num_queries,
    sm_scale,
    num_splits,
    num_heads: gl.constexpr,
    q_stride0: gl.constexpr,
    q_stride1: gl.constexpr,
    out_stride0: gl.constexpr,
    out_stride1: gl.constexpr,
    cs_stride: gl.constexpr,
    os_stride0: gl.constexpr,
    BLOCK_H: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    QK_N_WARPS: gl.constexpr,  # warps sharing a tile's keys in QK
    LAZY_LOG2: gl.constexpr,
    MAIN_BLOCK_LOG2: gl.constexpr,
    EXTRA_BLOCK_LOG2: gl.constexpr,
    HEAD_BLOCKS: gl.constexpr,
    HAS_EXTRA: gl.constexpr,
    Q_BF16: gl.constexpr,
    SPLIT: gl.constexpr,
):
    NUM_WARPS: gl.constexpr = gl.num_warps()
    BLOCK_M: gl.constexpr = _cmax(BLOCK_H, 16)
    PV_K: gl.constexpr = _cmin(BLOCK_K, 128)
    P_SCALE_LOG2: gl.constexpr = _p_scale_log2(LAZY_LOG2)
    INV_P_SCALE: gl.constexpr = _inv_p_scale(LAZY_LOG2)
    QK_L: gl.constexpr = gl.amd.AMDWMMALayout(
        3, True, _warp_bases(NUM_WARPS, QK_N_WARPS), instr_shape=[16, 16, QK_K]
    )
    PV_L: gl.constexpr = gl.amd.AMDWMMALayout(
        3, True, _warp_bases(NUM_WARPS, NUM_WARPS), instr_shape=[16, 16, PV_K]
    )
    ROW_L: gl.constexpr = gl.SliceLayout(1, QK_L)
    dq: gl.constexpr = gl.DotOperandLayout(0, QK_L, 16)
    SLOT_L: gl.constexpr = gl.BlockedLayout([BLOCK_K], [32], [NUM_WARPS], [0])
    ID_L: gl.constexpr = gl.BlockedLayout([BLOCK_K // 32], [32], [NUM_WARPS], [0])
    KV_SH: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[D, 16]], [BLOCK_K, D], [1, 0]
    )
    Q_SH: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[D, 16]], [BLOCK_M, D], [1, 0]
    )
    WIDE_L: gl.constexpr = gl.BlockedLayout([1, 8], [1, 32], [NUM_WARPS, 1], [1, 0])

    pid = gl.program_id(0)
    row = pid // HEAD_BLOCKS
    h0 = (pid % HEAD_BLOCKS) * BLOCK_H
    split = gl.program_id(2)

    # main tiles first, then extra tiles; each list is rounded up to a tile
    main_start = gl.load(indptr_ptr + row)
    n_main = gl.load(indptr_ptr + row + 1) - main_start
    if HAS_EXTRA:
        x_start = gl.load(x_indptr_ptr + row)
        n_extra = gl.load(x_indptr_ptr + row + 1) - x_start
    else:
        x_start = 0
        n_extra = 0
    idx_main = idx_ptr + main_start
    idx_extra = x_idx_ptr + x_start
    main_tiles = gl.cdiv(n_main, BLOCK_K)
    n_tiles = main_tiles + gl.cdiv(n_extra, BLOCK_K)
    per = gl.cdiv(n_tiles, num_splits)
    t0 = gl.minimum(split * per, n_tiles)
    t1 = gl.minimum(t0 + per, n_tiles)

    hq = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, WIDE_L))
    dcol = gl.arange(0, D, layout=gl.SliceLayout(0, WIDE_L))
    h_ok = (hq < BLOCK_H) & (h0 + hq < num_heads)
    q_off = (row.to(gl.int64) * q_stride0 + (h0 + hq) * q_stride1)[:, None] + dcol[
        None, :
    ]

    kv_bufs = gl.allocate_shared_memory(
        kv_ptr.dtype.element_ty, [NUM_BUFFERS, BLOCK_K, D], KV_SH
    )
    ids = _tile_ids(t0, main_tiles, n_main, n_extra, idx_main, idx_extra, BLOCK_K, ID_L)
    PRE: gl.constexpr = _cmax(NUM_BUFFERS - 1, 1)
    for b in gl.static_range(PRE):
        if t0 + b < t1:
            _gather(
                t0 + b, ids, kv_bufs.index(b), main_tiles, kv_ptr, x_kv_ptr,
                main_rows, extra_rows, main_row0, extra_row0, main_stride,
                extra_stride, MAIN_BLOCK_LOG2, EXTRA_BLOCK_LOG2, BLOCK_K, KV_SH,
                SLOT_L,
            )  # fmt: skip
        ids = _tile_ids(
            t0 + b + 1, main_tiles, n_main, n_extra, idx_main, idx_extra,
            BLOCK_K, ID_L,
        )  # fmt: skip

    # c is the per-head base-2 score scale: q scale x cache scale x softmax scale
    k_scale = gl.load(ks_ptr)
    q_smem = gl.allocate_shared_memory(gl.float8e4nv, [BLOCK_M, D], Q_SH)
    if Q_BF16:
        qf = gl.load(q_ptr + q_off, mask=h_ok[:, None], other=0.0).to(gl.float32)
        q_s = gl.maximum(gl.max(gl.abs(qf), axis=1), 1e-30) / E4M3_MAX
        q_smem.store((qf / q_s[:, None]).to(gl.float8e4nv))
        c = gl.convert_layout(q_s, ROW_L) * (k_scale * sm_scale * LOG2E)
    else:
        q_smem.store(gl.load(q_ptr + q_off, mask=h_ok[:, None], other=0.0))
        c = gl.zeros([BLOCK_M], gl.float32, ROW_L) + (
            gl.load(q_scale_ptr) * k_scale * sm_scale * LOG2E
        )
    gl.barrier()
    q0 = q_smem.slice(0, QK_K, dim=1).load(dq)
    q1 = q_smem.slice(QK_K, QK_K, dim=1).load(dq)
    q2 = q_smem.slice(2 * QK_K, QK_K, dim=1).load(dq)
    q3 = q_smem.slice(3 * QK_K, QK_K, dim=1).load(dq)

    m_i = gl.full([BLOCK_M], float("-inf"), gl.float32, ROW_L)
    l_i = gl.zeros([BLOCK_M], gl.float32, ROW_L)
    acc = gl.zeros([BLOCK_M, D], gl.float32, PV_L)

    if NUM_BUFFERS == 1:
        for j in range(t0, t1):
            gl.amd.gfx1250.tdm.async_wait(0)
            gl.barrier()
            k0, n, _ = _tile_span(j, main_tiles, n_main, n_extra, BLOCK_K)
            m_i, l_i, acc = _attend_tile(
                kv_bufs.index(0), q0, q1, q2, q3, c, m_i, l_i, acc, k0, n, QK_L,
                PV_L, LAZY_LOG2,
            )  # fmt: skip
            if j + 1 < t1:
                gl.barrier()
                _gather(
                    j + 1, ids, kv_bufs.index(0), main_tiles, kv_ptr, x_kv_ptr,
                    main_rows, extra_rows, main_row0, extra_row0, main_stride,
                    extra_stride, MAIN_BLOCK_LOG2, EXTRA_BLOCK_LOG2, BLOCK_K, KV_SH,
                    SLOT_L,
                )  # fmt: skip
                ids = _tile_ids(
                    j + 2, main_tiles, n_main, n_extra, idx_main, idx_extra,
                    BLOCK_K, ID_L,
                )  # fmt: skip
    else:
        for j in range(t0, t1):
            i = j - t0
            # the barrier also retires every wave's reads of the slot refilled next
            if j + NUM_BUFFERS - 2 < t1:
                gl.amd.gfx1250.tdm.async_wait(NUM_BUFFERS - 2)
            else:
                gl.amd.gfx1250.tdm.async_wait(0)
            gl.barrier()
            jn = j + NUM_BUFFERS - 1
            if jn < t1:
                _gather(
                    jn, ids, kv_bufs.index((i + NUM_BUFFERS - 1) % NUM_BUFFERS),
                    main_tiles, kv_ptr, x_kv_ptr, main_rows, extra_rows, main_row0,
                    extra_row0, main_stride, extra_stride, MAIN_BLOCK_LOG2,
                    EXTRA_BLOCK_LOG2, BLOCK_K, KV_SH, SLOT_L,
                )  # fmt: skip
            ids = _tile_ids(
                jn + 1, main_tiles, n_main, n_extra, idx_main, idx_extra, BLOCK_K, ID_L
            )
            k0, n, _ = _tile_span(j, main_tiles, n_main, n_extra, BLOCK_K)
            m_i, l_i, acc = _attend_tile(
                kv_bufs.index(i % NUM_BUFFERS), q0, q1, q2, q3, c, m_i, l_i, acc, k0,
                n, QK_L, PV_L, LAZY_LOG2,
            )  # fmt: skip

    hs = gl.arange(0, BLOCK_M, layout=ROW_L)
    hm = (hs < BLOCK_H) & (h0 + hs < num_heads)
    if SPLIT:
        base = (row * gl.num_programs(2) + split).to(gl.int64) * num_heads + h0
        gl.store(part_m_ptr + base + hs, m_i, mask=hm)
        gl.store(part_l_ptr + base + hs, l_i * INV_P_SCALE, mask=hm)
        x = acc * (k_scale * INV_P_SCALE)
        o = gl.convert_layout(x.to(gl.bfloat16), WIDE_L)
        gl.store(
            part_acc_ptr + (base + hq)[:, None] * D + dcol[None, :],
            o,
            mask=h_ok[:, None],
        )
    else:
        if sink_ptr is not None:
            sink = gl.load(sink_ptr + h0 + hs, mask=hm, other=0.0) * LOG2E
            # an empty row gets l = inf here, so 0
            r = k_scale / (l_i + gl.exp2(sink - m_i + P_SCALE_LOG2))
        else:
            r = gl.where(l_i > 0.0, k_scale / l_i, 0.0)
        if lse_ptr is not None:
            m_f = m_i
            if sink_ptr is not None:
                m_f = gl.maximum(m_i, sink)
            l_t = gl.where(
                m_i > float("-inf"), l_i * gl.exp2(m_i - m_f - P_SCALE_LOG2), 0.0
            )
            if sink_ptr is not None:
                l_t = l_t + gl.exp2(sink - m_f)
            gl.store(
                lse_ptr + row.to(gl.int64) * num_heads + h0 + hs,
                (m_f + gl.log2(l_t)) * LN2,
                mask=hm,
            )
        x = acc * gl.convert_layout(r, gl.SliceLayout(1, PV_L))[:, None]
        INV_ROPE: gl.constexpr = pos_ptr is not None
        OUT_MXFP8: gl.constexpr = out_scale_ptr is not None
        if INV_ROPE or OUT_MXFP8:
            # 32 dims per lane = one MXFP8 scale block
            EPI_L: gl.constexpr = gl.BlockedLayout(
                [1, 32], [8, 4], [_cmax(NUM_WARPS // 4, 1), _cmin(NUM_WARPS, 4)], [1, 0]
            )
            _epilogue_store(
                x, out_ptr, out_stride0, out_stride1, row, h0, h0 + BLOCK_H, EPI_L,
                pos_ptr, cos_sin_ptr, cs_stride, out_scale_ptr, os_stride0,
                INV_ROPE_DIM, INV_ROPE, OUT_MXFP8,
            )  # fmt: skip
        else:
            o = gl.convert_layout(x.to(gl.bfloat16), WIDE_L)
            o_off = (row.to(gl.int64) * out_stride0 + (h0 + hq) * out_stride1)[
                :, None
            ] + dcol[None, :]
            gl.store(out_ptr + o_off, o, mask=h_ok[:, None])


_sparse_mla_fp8_reduce_repr = make_kernel_repr(
    "_sparse_mla_fp8_reduce_gfx1250", ["NUM_SPLITS", "HAS_SINK", "HAS_LSE"]
)


@gluon.jit(repr=_sparse_mla_fp8_reduce_repr, do_not_specialize_on_alignment=["pos_ptr"])
def _sparse_mla_fp8_reduce(
    part_m_ptr,  # [C, P, H] f32, base-2 row max
    part_l_ptr,  # [C, P, H] f32
    part_acc_ptr,  # [C, P, H, 512] bf16, unnormalized
    sink_ptr,
    out_ptr,
    lse_ptr,
    pos_ptr,  # output epilogue, as in _sparse_mla_fp8
    cos_sin_ptr,
    out_scale_ptr,
    out_stride0: gl.constexpr,
    out_stride1: gl.constexpr,
    cs_stride: gl.constexpr,
    os_stride0: gl.constexpr,
    num_heads: gl.constexpr,
    NUM_SPLITS: gl.constexpr,
    HAS_SINK: gl.constexpr,
    HAS_LSE: gl.constexpr,
):
    """Split-K combine, one (query, head) per program. A split with no keys
    keeps m = -inf and adds exactly 0."""
    NUM_WARPS: gl.constexpr = gl.num_warps()
    SP: gl.constexpr = _next_pow2(NUM_SPLITS)
    TILE: gl.constexpr = gl.BlockedLayout(
        [SP, D // (32 * NUM_WARPS)], [1, 32], [1, NUM_WARPS], [1, 0]
    )
    row = gl.program_id(0).to(gl.int64)
    h = gl.program_id(1)
    offs_s = gl.arange(0, SP, layout=gl.SliceLayout(1, TILE))
    offs_d = gl.arange(0, D, layout=gl.SliceLayout(0, TILE))
    ok = offs_s < NUM_SPLITS
    st = (row * NUM_SPLITS + offs_s) * num_heads + h
    m_s = gl.load(part_m_ptr + st, mask=ok, other=float("-inf"))
    l_s = gl.load(part_l_ptr + st, mask=ok, other=0.0)
    a_s = gl.load(
        part_acc_ptr + st[:, None] * D + offs_d[None, :], mask=ok[:, None], other=0.0
    )
    m_f = gl.max(m_s, axis=0)
    if HAS_SINK:
        sink = gl.load(sink_ptr + h) * LOG2E
        m_f = gl.maximum(m_f, sink)
    used = m_s > float("-inf")
    w = gl.where(used, gl.exp2(m_s - m_f), 0.0)
    l_f = gl.sum(w * l_s, axis=0)
    if HAS_SINK:
        l_f = l_f + gl.exp2(sink - m_f)
    acc = gl.sum(gl.where(used[:, None], w[:, None] * a_s.to(gl.float32), 0.0), 0)
    if HAS_LSE:
        gl.store(lse_ptr + row * num_heads + h, (m_f + gl.log2(l_f)) * LN2)
    o = acc * gl.where(l_f > 0.0, 1.0 / l_f, 0.0)
    INV_ROPE: gl.constexpr = pos_ptr is not None
    OUT_MXFP8: gl.constexpr = out_scale_ptr is not None
    if INV_ROPE or OUT_MXFP8:
        # the row over every lane, an even run per lane for the RoPE pairs
        EPI_L: gl.constexpr = gl.BlockedLayout(
            [1, _cmax(2, D // (32 * NUM_WARPS))], [1, 32], [1, NUM_WARPS], [1, 0]
        )
        _epilogue_store(
            gl.expand_dims(o, 0), out_ptr, out_stride0, out_stride1, row, h,
            num_heads, EPI_L, pos_ptr, cos_sin_ptr, cs_stride, out_scale_ptr,
            os_stride0, INV_ROPE_DIM, INV_ROPE, OUT_MXFP8,
        )  # fmt: skip
    else:
        gl.store(
            out_ptr + row * out_stride0 + h * out_stride1 + offs_d, o.to(gl.bfloat16)
        )
