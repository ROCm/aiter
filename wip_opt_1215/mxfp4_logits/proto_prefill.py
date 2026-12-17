"""Prototype optimized MXFP4 prefill kernel with in-register relative scales, 32x16x128 WMMA, store hold, and interior fast path."""

import glob
import os
import re
import statistics
import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from aiter.ops.triton._gluon_kernels.gfx1250.attention.fp8_mqa_logits import (
    _bases3,
    _fp32_leaves,
    _head_sum_fp32,
    _head_sum_mma,
    _hs_rows,
    _hs_rows_hl,
    _iota3,
    _join_keys,
    _k_scales,
)
from bench_mxfp4_logits import make_prefill_inputs, roofline_us


@gluon.jit
def _rel_k_inreg(ks_raw):
    """[SUB_N, 4] uint8 e8m0 -> (relative uint8 [SUB_N, 4], fp32 factor [SUB_N])."""
    ks_i = ks_raw.to(gl.int32)
    k_mx = gl.max(ks_i, axis=1)
    ks_rel = gl.maximum(ks_i - k_mx[:, None] + 127, 0).to(gl.uint8)
    kf = (k_mx << 23).to(gl.float32, bitcast=True)
    return ks_rel, kf


@gluon.jit
def _join_kf(k0, k1, k2, k3, V: gl.constexpr):
    """Join V [SUB_N] scale factors into [V * SUB_N] matching _join_keys layout."""
    if V == 2:
        x = gl.join(k0, k3)
    else:
        x = gl.join(gl.join(k0, k2), gl.join(k1, k3))
    return gl.reshape(x, [x.shape[0] * V])


@gluon.jit
def _store_v1(
    red,
    cb,
    dst,
    STORE: gl.constexpr,
    CACHE: gl.constexpr,
    tile_base=None,
    REL: gl.constexpr = -1,
    FORCE_FULL: gl.constexpr = False,
):
    lo, hi, f_lo, f_hi, o_base, o_offs, o_ptrs = dst
    if STORE == 2:
        gl.store(o_ptrs + cb, red, mask=(cb >= lo) & (cb < hi))
    elif STORE == 0:
        if FORCE_FULL:
            if REL >= 0:
                gl.amd.gfx1250.buffer_store(red, ptr=tile_base, offsets=o_offs + REL, cache=CACHE)
            else:
                gl.amd.gfx1250.buffer_store(red, ptr=o_base + cb, offsets=o_offs, cache=CACHE)
        else:
            if (cb >= f_lo) & (cb <= f_hi):
                if REL >= 0:
                    gl.amd.gfx1250.buffer_store(red, ptr=tile_base, offsets=o_offs + REL, cache=CACHE)
                else:
                    gl.amd.gfx1250.buffer_store(red, ptr=o_base + cb, offsets=o_offs, cache=CACHE)
            else:
                mask = (cb >= lo) & (cb < hi)
                gl.amd.gfx1250.buffer_store(red, ptr=o_base + cb, offsets=o_offs, mask=mask, cache=CACHE)
    else:
        gl.store(o_base + cb + o_offs, red, mask=(cb >= lo) & (cb < hi))
    return red


@gluon.jit
def _gluon_mxfp4_mqa_logits_v1(
    Q_ptr,
    KV_ptr,
    kv_scales_ptr,  # int32 view of [seq_len_kv, 4] uint8
    weights_ptr,
    cu_start_ptr,
    cu_end_ptr,
    logits_ptr,
    q_scales_ptr,  # uint8 [seq_len, 32, 4]
    seq_len: gl.int32,
    seq_len_kv: gl.int32,
    stride_q_s: gl.int32,
    stride_q_h: gl.int32,
    stride_kv_s: gl.int32,
    stride_w_s: gl.int32,
    stride_w_h: gl.int32,
    stride_logits_s: gl.int32,
    num_kv_splits: gl.int32,
    BM: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    BLOCK_KV: gl.constexpr,
    SUB_N: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    HEADSUM_MMA: gl.constexpr,
    USE_BUFFER_STORE: gl.constexpr,
    EXACT_ROWS: gl.constexpr,
    KEY_VEC: gl.constexpr,
    K_EARLY: gl.constexpr,
    K_WIDE: gl.constexpr,
    M_INSTR: gl.constexpr = 32,
    HOLD_STORE: gl.constexpr = True,
    STORE_CACHE: gl.constexpr = None,
):
    H: gl.constexpr = 32
    D: gl.constexpr = 64
    NW: gl.constexpr = NUM_WARPS
    ROWS: gl.constexpr = BM * NW
    MW: gl.constexpr = BM * H
    mma: gl.constexpr = gl.amd.AMDWMMALayout(
        version=3,
        transposed=False,
        instr_shape=[M_INSTR, 16, 128],
        rank=3,
        warp_bases=_bases3(NW, 1, 0),
        reg_bases=_bases3(MW // M_INSTR, 1, 1) + _bases3(SUB_N // 16, 1, 2),
    )
    op: gl.constexpr = gl.amd.AMDWMMALayout(
        version=3,
        transposed=False,
        instr_shape=[M_INSTR, 16, 64],
        rank=3,
        warp_bases=_bases3(NW, 1, 0),
        reg_bases=_bases3(MW // M_INSTR, 1, 1) + _bases3(SUB_N // 16, 1, 2),
    )
    dot_a: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=op, k_width=16)
    dot_b: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=op, k_width=16)
    k_l: gl.constexpr = gl.SliceLayout(0, dot_b)
    sc_b: gl.constexpr = gl.amd.gfx1250.get_wmma_scale_layout(dot_b, [NW, SUB_N, 4])
    ks_l: gl.constexpr = gl.SliceLayout(0, sc_b)

    hs_l: gl.constexpr = gl.amd.AMDWMMALayout(
        version=3,
        transposed=False,
        instr_shape=[16, 16, 32],
        rank=3,
        warp_bases=_bases3(NW, 1, 0),
        reg_bases=_bases3(SUB_N // 16, 1, 2),
    )
    dot_w: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=hs_l, k_width=8)
    STORE: gl.constexpr = 0 if USE_BUFFER_STORE else 1
    V: gl.constexpr = KEY_VEC
    GN: gl.constexpr = SUB_N * V
    KEY_ALIGN: gl.constexpr = 16
    LAG: gl.constexpr = 2 if HEADSUM_MMA else 1
    WIDE: gl.constexpr = K_WIDE and V > 1
    KT: gl.constexpr = 1 if WIDE else V
    KW: gl.constexpr = (V * D) if WIDE else D

    pid_m = gl.num_programs(0) - 1 - gl.program_id(0)
    pid_s = gl.program_id(1)
    row0 = pid_m * ROWS
    if seq_len >= ROWS:
        row0 = gl.minimum(row0, seq_len - ROWS)

    u_start = seq_len_kv
    u_end = 0
    lo_max = 0
    hi_min = seq_len_kv
    for r in gl.static_range(ROWS):
        rr = gl.minimum(row0 + r, seq_len - 1)
        s_r = gl.maximum(gl.load(cu_start_ptr + rr), 0)
        e_r = gl.minimum(gl.load(cu_end_ptr + rr), seq_len_kv)
        ok = (e_r > s_r) & (row0 + r < seq_len)
        u_start = gl.where(ok, gl.minimum(u_start, s_r), u_start)
        u_end = gl.where(ok, gl.maximum(u_end, e_r), u_end)
        lo_max = gl.maximum(lo_max, s_r)
        hi_min = gl.minimum(hi_min, gl.where(row0 + r < seq_len, e_r, -1))
    u_start = gl.minimum(u_start, u_end)
    if V > 1:
        u_start = u_start // KEY_ALIGN * KEY_ALIGN
    n_tiles = gl.cdiv(u_end - u_start, BLOCK_KV)
    tiles_per_split = gl.cdiv(n_tiles, num_kv_splits)
    t_begin = pid_s * tiles_per_split
    n_my = gl.maximum(gl.minimum(t_begin + tiles_per_split, n_tiles) - t_begin, 0)
    kv0 = u_start + t_begin * BLOCK_KV

    if n_my > 0:
        # Q and Q-scales
        q_b = _iota3(NW, dot_a, 0)
        q_m = _iota3(MW, dot_a, 1)
        q_d = _iota3(D, dot_a, 2)
        q_row = gl.minimum(row0 + q_b * BM + q_m // H, seq_len - 1).to(gl.int64)
        mfma_q = gl.load(Q_ptr + q_row * stride_q_s + (q_m % H) * stride_q_h + q_d)

        sc_l: gl.constexpr = gl.amd.gfx1250.get_wmma_scale_layout(dot_a, [NW, MW, 4])
        s_m = _iota3(MW, sc_l, 1)
        s_row = gl.minimum(row0 + _iota3(NW, sc_l, 0) * BM + s_m // H, seq_len - 1)
        q_sx = gl.load(q_scales_ptr + (s_row * H + s_m % H) * 4 + _iota3(4, sc_l, 2))

        if HEADSUM_MMA:
            q_si = q_sx.to(gl.int32)
            q_mx = gl.max(q_si, axis=2)
            q_sc = gl.maximum(q_si - q_mx[:, :, None] + 114, 0).to(gl.uint8)
            eb = gl.minimum(q_mx + 13, 254)

            wbd_l: gl.constexpr = gl.BlockedLayout(
                [1, 1, 8], [1, 2, 16], [NW, 1, 1], [2, 1, 0]
            )
            w_i = _iota3(16, wbd_l, 1)
            w_j = _iota3(MW, wbd_l, 2)
            w_r = w_j // H
            w_row = gl.minimum(row0 + _iota3(NW, wbd_l, 0) * BM + w_r, seq_len - 1)
            w = gl.load(weights_ptr + w_row * stride_w_s + (w_j % H) * stride_w_h)
            e_w = gl.convert_layout(eb, gl.SliceLayout(1, wbd_l))[:, None, :]
            w = w * (e_w << 23).to(gl.float32, bitcast=True) + (w_i * 0).to(gl.float32)
            w4 = gl.reshape(w, [NW, 16, BM, H])
            w_rexp = (gl.max(gl.abs(w4), axis=3).to(gl.int32, bitcast=True) >> 23) & 255
            w_rexp = gl.maximum(w_rexp, 1)
            w4 = w4 * ((254 - w_rexp) << 23).to(gl.float32, bitcast=True)[:, :, :, None]
            w = gl.convert_layout(gl.reshape(w4, [NW, 16, MW]), wbd_l)
            w_hi = w.to(gl.float16)
            w_lo = (w - w_hi.to(gl.float32)).to(gl.float16)
            zero_h = gl.zeros_like(w_hi)
            hs_row = 2 * ((w_i % 8) // 2) + w_i // 8
            w_bd = gl.where(w_i % 2 == 0, w_hi, w_lo)
            w_bd = gl.where((hs_row == w_r) & ((w_i % 8) // 2 < BM // 2), w_bd, zero_h)
            w_bd = gl.convert_layout(w_bd, dot_w)
            wl = 0

            z = gl.zeros([NW, 16, SUB_N], gl.int32, hs_l)
            cols = z + _iota3(SUB_N, hs_l, 2)
            i_idx = _iota3(16, hs_l, 1)
            rows = z + _iota3(NW, hs_l, 0) * BM + 2 * ((i_idx % 8) // 2) + i_idx // 8
            col_r = _hs_rows(cols, BM, False)
            row_r = _hs_rows(rows, BM, False)
            p_zero = gl.zeros_like(col_r.to(gl.float32))
        else:
            q_sc = q_sx
            w_bd = 0
            m_b = _iota3(NW, mma, 0)
            m_m = _iota3(MW, mma, 1)
            z = gl.zeros([NW, MW, SUB_N], gl.int32, mma)
            w_row = gl.minimum(row0 + m_b * BM + m_m // H, seq_len - 1)
            w = gl.load(weights_ptr + w_row * stride_w_s + (m_m % H) * stride_w_h)
            wl, col_r, row_r = _fp32_leaves(w, z, BM)
            p_zero = gl.zeros_like(col_r.to(gl.float32))

        STEP_RL: gl.constexpr = col_r.type.layout
        if V > 1:
            GL: gl.constexpr = _join_keys(col_r, col_r, col_r, col_r, V).type.layout
            zg = gl.zeros([ROWS, GN], gl.int32, GL)
            col_r = zg + gl.arange(0, GN, gl.SliceLayout(0, GL))[None, :]
            row_r = zg + gl.arange(0, ROWS, gl.SliceLayout(1, GL))[:, None]
        RL: gl.constexpr = col_r.type.layout
        if HEADSUM_MMA:
            rexp = gl.reshape(gl.max(w_rexp, axis=1), [ROWS])
            rexp = gl.convert_layout(rexp, gl.SliceLayout(1, RL))
            out_sc = (rexp << 23).to(gl.float32, bitcast=True)[:, None]
        else:
            out_sc = 1.0

        grow = row0 + row_r
        growc = gl.minimum(grow, seq_len - 1)
        if EXACT_ROWS:
            lo = gl.maximum(gl.load(cu_start_ptr + growc), 0)
            hi = gl.minimum(gl.load(cu_end_ptr + growc), seq_len_kv)
            f_lo = lo_max - kv0
            f_hi = hi_min - kv0 - GN
        else:
            lo = gl.zeros_like(growc) + u_start
            hi = gl.zeros_like(growc) + u_end
            f_lo = u_start - kv0
            f_hi = gl.where(hi_min >= 0, u_end - kv0 - GN, -(1 << 30))
        hi = gl.where(grow < seq_len, hi, lo)
        lo = lo - kv0 - col_r
        hi = hi - kv0 - col_r
        o_base = logits_ptr + row0.to(gl.int64) * stride_logits_s + kv0
        o_offs = row_r * stride_logits_s + col_r
        dst = (lo, hi, f_lo, f_hi, o_base, o_offs, logits_ptr)

        # TDM descriptors + LDS ring (NO f_smem, NO _rel_k_scales barriers!)
        k_sl: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
            [[KW, 16]], [BLOCK_KV // V, KW], [1, 0]
        )
        s_sl: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[0])
        s_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
            base=kv_scales_ptr + kv0,
            shape=(seq_len_kv - kv0,),
            strides=(1,),
            block_shape=(BLOCK_KV,),
            layout=s_sl,
        )
        k_smem = gl.allocate_shared_memory(
            KV_ptr.type.element_ty,
            [NUM_BUFFERS * KT, BLOCK_KV // V, KW],
            layout=k_sl,
        )
        s_smem = gl.allocate_shared_memory(
            kv_scales_ptr.type.element_ty, [NUM_BUFFERS, BLOCK_KV], layout=s_sl
        )
        k_descs = ()
        for t in gl.static_range(KT):
            k_descs = k_descs + (
                gl.amd.gfx1250.tdm.make_tensor_descriptor(
                    base=KV_ptr + (kv0 + t).to(gl.int64) * stride_kv_s,
                    shape=(gl.maximum(gl.cdiv(seq_len_kv - kv0 - t, V), 0), KW),
                    strides=(V * stride_kv_s, 1),
                    block_shape=(BLOCK_KV // V, KW),
                    layout=k_sl,
                ),
            )
        for b in gl.static_range(NUM_BUFFERS):
            for tv in gl.static_range(KT):
                gl.amd.gfx1250.tdm.async_load(
                    k_descs[tv],
                    [b * (BLOCK_KV // V), 0],
                    k_smem.index(KT * b + tv),
                    pred=b < n_my,
                )
            gl.amd.gfx1250.tdm.async_load(
                s_desc, [b * BLOCK_KV], s_smem.index(b), pred=b < n_my
            )
        TDM_OPS: gl.constexpr = KT + 1
        gl.amd.gfx1250.tdm.async_wait(TDM_OPS * (NUM_BUFFERS - 1))

        kf_step_l: gl.constexpr = gl.SliceLayout(0, STEP_RL)
        kvs_l: gl.constexpr = gl.SliceLayout(0, RL)
        k_bcast = gl.zeros([NW, D, SUB_N], KV_ptr.type.element_ty, dot_b)
        ks_bcast = gl.zeros([NW, SUB_N, 4], gl.uint8, sc_b)

        k_first = k_smem.index(0).slice(0, SUB_N)
        if WIDE:
            k_first = k_first.slice(0, D, 1)
        k_cur = k_first.permute([1, 0]).load(layout=k_l)
        ks_raw0 = _k_scales(s_smem.index(0), 0, SUB_N, V, ks_l)
        if HEADSUM_MMA:
            ks_cur, kf_cur = _rel_k_inreg(ks_raw0)
            kf_cur = gl.convert_layout(kf_cur, kf_step_l)
        else:
            ks_cur = ks_raw0
            kf_cur = gl.full([SUB_N], 1.0, gl.float32, kf_step_l)

        s_prev = gl.zeros([NW, MW, SUB_N], gl.float32, mma)
        kf_prev = gl.full([SUB_N], 1.0, gl.float32, kf_step_l)
        kf_pp = kf_prev
        p0 = p_zero
        p1 = p_zero
        p2 = p_zero
        q0 = p_zero
        q1 = p_zero
        q2 = p_zero
        k0 = kf_prev
        k1 = kf_prev
        k2 = kf_prev
        cb_prev = -(1 << 30)
        if HEADSUM_MMA:
            hs_prev = gl.zeros([NW, 16, SUB_N], gl.float32, hs_l)
            cb_pp = cb_prev
        else:
            hs_prev = 0
            cb_pp = 0
        stored = gl.zeros([ROWS, GN], gl.float32, RL)

        for i in range(n_my):
            buf = i % NUM_BUFFERS
            tile_base = o_base + (i * BLOCK_KV - (V + 1) * SUB_N)
            for sn in gl.static_range(BLOCK_KV // SUB_N):
                gl.amd.hint.sched_barrier()
                if not K_EARLY:
                    k3, _k = gl.broadcast(gl.expand_dims(k_cur, 0), k_bcast)
                    ks3, _ks = gl.broadcast(gl.expand_dims(ks_cur, 0), ks_bcast)
                    acc = gl.zeros_like(s_prev)
                    s_cur = gl.amd.gfx1250.wmma_scaled(
                        mfma_q, q_sc, "e2m1", k3, ks3, "e2m1", acc
                    )
                if (sn + 1) * SUB_N < BLOCK_KV:
                    if WIDE:
                        k_next = k_smem.index(buf).slice((sn + 1) // V * SUB_N, SUB_N).slice((sn + 1) % V * D, D, 1)
                    else:
                        k_next = k_smem.index(buf * V + (sn + 1) % V).slice((sn + 1) // V * SUB_N, SUB_N)
                    k_nx = k_next.permute([1, 0]).load(layout=k_l)
                    ks_raw_nx = _k_scales(s_smem.index(buf), sn + 1, SUB_N, V, ks_l)
                else:
                    gl.amd.gfx1250.tdm.async_wait(TDM_OPS * (NUM_BUFFERS - 2))
                    nx = (i + 1) % NUM_BUFFERS
                    k_next = k_smem.index(nx * KT).slice(0, SUB_N)
                    if WIDE:
                        k_next = k_next.slice(0, D, 1)
                    k_nx = k_next.permute([1, 0]).load(layout=k_l)
                    ks_raw_nx = _k_scales(s_smem.index(nx), 0, SUB_N, V, ks_l)
                    nb = i + NUM_BUFFERS
                    for tv in gl.static_range(KT):
                        gl.amd.gfx1250.tdm.async_load(
                            k_descs[tv],
                            [nb * (BLOCK_KV // V), 0],
                            k_smem.index(KT * buf + tv),
                            pred=nb < n_my,
                        )
                    gl.amd.gfx1250.tdm.async_load(
                        s_desc, [nb * BLOCK_KV], s_smem.index(buf), pred=nb < n_my
                    )

                if K_EARLY:
                    gl.amd.hint.sched_barrier()
                    k3, _k = gl.broadcast(gl.expand_dims(k_cur, 0), k_bcast)
                    ks3, _ks = gl.broadcast(gl.expand_dims(ks_cur, 0), ks_bcast)
                    acc = gl.zeros_like(s_prev)
                    s_cur = gl.amd.gfx1250.wmma_scaled(
                        mfma_q, q_sc, "e2m1", k3, ks3, "e2m1", acc
                    )

                if HEADSUM_MMA:
                    ks_nx, kf_nx = _rel_k_inreg(ks_raw_nx)
                    kf_nx = gl.convert_layout(kf_nx, kf_step_l)
                else:
                    ks_nx = ks_raw_nx
                    kf_nx = kf_cur

                k_cur = k_nx
                ks_cur = ks_nx

                if V > 1:
                    if HEADSUM_MMA:
                        hs_cur = _head_sum_mma(s_prev, w_bd)
                        fin, fin_lo = _hs_rows_hl(hs_prev, BM)
                        cb_fin = cb_pp
                        kf_fin = kf_pp
                        hs_prev = hs_cur
                        cb_pp = cb_prev
                        kf_pp = kf_prev
                    else:
                        fin = _head_sum_fp32(
                            gl.reshape(s_prev, [ROWS * H, SUB_N]), wl, ROWS, SUB_N
                        )
                        cb_fin = cb_prev
                        kf_fin = kf_prev
                    pos = (sn + 2 * V - LAG) % V
                    if pos == V - 1:
                        red = _join_keys(p0, p1, p2, fin, V)
                        if HEADSUM_MMA:
                            red = red + _join_keys(q0, q1, q2, fin_lo, V)
                            kfg = gl.convert_layout(
                                _join_kf(k0, k1, k2, kf_fin, V), kvs_l, assert_trivial=True
                            )
                            red = red * out_sc * kfg[None, :]
                        if HOLD_STORE:
                            gl.inline_asm_elementwise(
                                "; hold $1",
                                "=v,v",
                                [stored],
                                dtype=gl.float32,
                                is_pure=False,
                                pack=1,
                            )
                        cb_g = cb_fin - (V - 1) * SUB_N
                        stored = _store_v1(
                            red, cb_g, dst, STORE, STORE_CACHE, tile_base, (sn + 2 - LAG) * SUB_N
                        )
                    elif pos == 0:
                        p0 = fin
                        if HEADSUM_MMA:
                            q0 = fin_lo
                            k0 = kf_fin
                    elif pos == 1:
                        p1 = fin
                        if HEADSUM_MMA:
                            q1 = fin_lo
                            k1 = kf_fin
                    else:
                        p2 = fin
                        if HEADSUM_MMA:
                            q2 = fin_lo
                            k2 = kf_fin
                else:
                    if HEADSUM_MMA:
                        hs_cur = _head_sum_mma(s_prev, w_bd)
                        red = _hs_rows(hs_prev, BM, True) * out_sc * kf_pp[None, :]
                        if HOLD_STORE:
                            gl.inline_asm_elementwise(
                                "; hold $1",
                                "=v,v",
                                [stored],
                                dtype=gl.float32,
                                is_pure=False,
                                pack=1,
                            )
                        stored = _store_v1(red, cb_pp, dst, STORE, STORE_CACHE, tile_base, sn * SUB_N)
                        hs_prev = hs_cur
                        cb_pp = cb_prev
                        kf_pp = kf_prev
                    else:
                        red = _head_sum_fp32(
                            gl.reshape(s_prev, [ROWS * H, SUB_N]), wl, ROWS, SUB_N
                        )
                        stored = _store_v1(red, cb_prev, dst, STORE, STORE_CACHE)

                s_prev = s_cur
                kf_prev = kf_cur
                kf_cur = kf_nx
                cb_prev = i * BLOCK_KV + sn * SUB_N

        gl.amd.hint.sched_barrier()
        if V > 1 and HEADSUM_MMA:
            p_m, q_m = _hs_rows_hl(hs_prev, BM)
            p_l, q_l = _hs_rows_hl(_head_sum_mma(s_prev, w_bd), BM)
            if V == 2:
                p0 = p_m
                q0 = q_m
                k0 = kf_pp
            red = _join_keys(p0, p1, p_m, p_l, V) + _join_keys(q0, q1, q_m, q_l, V)
            kfg = gl.convert_layout(
                _join_kf(k0, k1, kf_pp, kf_prev, V), kvs_l, assert_trivial=True
            )
            red = red * out_sc * kfg[None, :]
            _store_v1(red, cb_prev - (V - 1) * SUB_N, dst, STORE, STORE_CACHE)
        elif V > 1:
            p_l = _head_sum_fp32(gl.reshape(s_prev, [ROWS * H, SUB_N]), wl, ROWS, SUB_N)
            red = _join_keys(p0, p1, p2, p_l, V)
            _store_v1(red, cb_prev - (V - 1) * SUB_N, dst, STORE, STORE_CACHE)
        elif HEADSUM_MMA:
            red0 = _hs_rows(hs_prev, BM, True) * out_sc * kf_pp[None, :]
            _store_v1(red0, cb_pp, dst, STORE, STORE_CACHE)
            red1 = _hs_rows(_head_sum_mma(s_prev, w_bd), BM, True) * out_sc * kf_prev[None, :]
            _store_v1(red1, cb_prev, dst, STORE, STORE_CACHE)
        else:
            red = _head_sum_fp32(gl.reshape(s_prev, [ROWS * H, SUB_N]), wl, ROWS, SUB_N)
            _store_v1(red, cb_prev, dst, STORE, STORE_CACHE)
        gl.amd.gfx1250.tdm.async_wait(0)


def verify_and_bench():
    # Stage (a)+(b): verify exactness against reference on 3 cases!
    from op_tests.triton_tests.attention.test_mqa_logits_mxfp4 import (
        calc_diff,
        mxfp4_dequant,
        mxfp4_quant,
    )

    for rows, keys, bm, m_instr in [(64, 1024, 2, 32), (128, 2048, 4, 32), (700, 4096, 4, 16)]:
        g = torch.Generator(device="cuda").manual_seed(rows + keys)
        q4, q4s = mxfp4_quant(torch.randn(rows, 32, 128, device="cuda", generator=g) * 3)
        k4, k4s = mxfp4_quant(torch.randn(keys, 128, device="cuda", generator=g))
        k4s[::7] += 3
        w = torch.randn(rows, 32, device="cuda", generator=g)
        r = torch.arange(rows, device="cuda", dtype=torch.int32)
        starts = torch.zeros_like(r)
        ends = (keys - rows + 1 + r).int()
        cols = triton.cdiv(keys, 256) * 256
        out = torch.full((rows, cols), float("-inf"), dtype=torch.float32, device="cuda")[:, :keys]
        nw = 4
        bkv = 256
        n_blocks = triton.cdiv(rows, bm * nw)
        splits = max(1, min(triton.cdiv(1024, n_blocks), triton.cdiv(triton.cdiv(keys, bkv), 2)))
        _gluon_mxfp4_mqa_logits_v1[(n_blocks, splits)](
            q4, k4, k4s.view(torch.int32).reshape(-1), w, starts, ends, out, q4s,
            seq_len=rows, seq_len_kv=keys,
            stride_q_s=q4.stride(0), stride_q_h=q4.stride(1),
            stride_kv_s=k4.stride(0), stride_w_s=w.stride(0), stride_w_h=w.stride(1),
            stride_logits_s=out.stride(0), num_kv_splits=splits,
            BM=bm, NUM_WARPS=nw, BLOCK_KV=bkv, SUB_N=16, NUM_BUFFERS=3,
            HEADSUM_MMA=True, USE_BUFFER_STORE=True, EXACT_ROWS=True,
            KEY_VEC=4, K_EARLY=True, K_WIDE=True, M_INSTR=m_instr,
            HOLD_STORE=True, STORE_CACHE=None, num_warps=nw,
        )
        torch.cuda.synchronize()
        s = torch.einsum("mhd,nd->mhn", mxfp4_dequant(q4, q4s), mxfp4_dequant(k4, k4s))
        ref = (s.relu() * w[:, :, None]).sum(1)
        col = torch.arange(keys, device="cuda")[None, :]
        outside = (col < starts[:, None]) | (col >= ends[:, None])
        ref = ref.masked_fill(outside, float("-inf"))
        assert torch.equal(out == float("-inf"), outside), f"mask mismatch for {rows}x{keys}"
        diff = calc_diff(out[~outside], ref[~outside])
        err = (out[~outside] - ref[~outside]).abs().max() / ref[~outside].abs().max()
        print(f"VERIFY ({rows}x{keys} BM={bm} M_INSTR={m_instr}): diff={diff:.2e} err={err:.2e}")
        assert diff < 1e-4 and err < 1e-3

    # Benchmark V1 variants across key prefill shapes!
    flush_buf = torch.empty((128 * 1024 * 1024,), dtype=torch.int32, device="cuda")
    cases = [
        ("pf_1149_93k_c48sub", 1149, 93500, "subchunk_mid"),
        ("pf_3390_16k_c16sub", 3390, 16384, "causal"),
        ("pf_6892_93k_c48", 6892, 93500, "causal"),
        ("pf_3903_128k_c1", 3903, 128000, "causal"),
    ]
    cfgs = [
        dict(name="v1_bm2_m32_nb3_ke1_hold1_none", BM=2, NW=4, BKV=256, SN=16, NB=3, KE=1, MI=32, HOLD=1, CACHE=None, WPE=4),
        dict(name="v1_bm2_m32_nb3_ke1_hold1_cs",   BM=2, NW=4, BKV=256, SN=16, NB=3, KE=1, MI=32, HOLD=1, CACHE=".cs", WPE=4),
        dict(name="v1_bm2_m32_nb3_ke1_hold1_wt",   BM=2, NW=4, BKV=256, SN=16, NB=3, KE=1, MI=32, HOLD=1, CACHE=".wt", WPE=4),
        dict(name="v1_bm2_m16_nb3_ke1_hold1_none", BM=2, NW=4, BKV=256, SN=16, NB=3, KE=1, MI=16, HOLD=1, CACHE=None, WPE=4),
        dict(name="v1_bm4_m32_nb3_ke1_hold1_none", BM=4, NW=4, BKV=256, SN=16, NB=3, KE=1, MI=32, HOLD=1, CACHE=None, WPE=0),
        dict(name="v1_bm4_m32_nb3_ke1_hold1_cs",   BM=4, NW=4, BKV=256, SN=16, NB=3, KE=1, MI=32, HOLD=1, CACHE=".cs", WPE=0),
        dict(name="v1_bm4_m32_nb2_ke1_hold1_none", BM=4, NW=4, BKV=256, SN=16, NB=2, KE=1, MI=32, HOLD=1, CACHE=None, WPE=0),
        dict(name="v1_bm4_m32_nb3_ke0_hold1_none", BM=4, NW=4, BKV=256, SN=16, NB=3, KE=0, MI=32, HOLD=1, CACHE=None, WPE=0),
        dict(name="v1_bm4_m16_nb3_ke1_hold1_none", BM=4, NW=4, BKV=256, SN=16, NB=3, KE=1, MI=16, HOLD=1, CACHE=None, WPE=0),
        dict(name="v1_bm4_m32_nb3_ke1_hold0_none", BM=4, NW=4, BKV=256, SN=16, NB=3, KE=1, MI=32, HOLD=0, CACHE=None, WPE=0),
        dict(name="v1_bm2_m32_nb3_ke1_bkv128",     BM=2, NW=4, BKV=128, SN=16, NB=3, KE=1, MI=32, HOLD=1, CACHE=None, WPE=4),
        dict(name="v1_bm4_m32_nb3_ke1_bkv128",     BM=4, NW=4, BKV=128, SN=16, NB=3, KE=1, MI=32, HOLD=1, CACHE=None, WPE=0),
    ]
    for cname, rows, keys, mode in cases:
        inp, pl = make_prefill_inputs(rows, keys, mode)
        q, q_s, kv, kv_s, w, starts, ends, out, mw = inp
        roof, _, _, _, flops, _ = roofline_us(rows, keys, pl)
        print(f"\n=== {cname} (M={rows}, KV={keys}, roof={roof:.2f} us) ===")
        for c in cfgs:
            n_blocks = triton.cdiv(rows, c["BM"] * c["NW"])
            kv_tiles = triton.cdiv(keys, c["BKV"])
            splits = max(1, min(triton.cdiv(4096, n_blocks), triton.cdiv(kv_tiles, 4)))
            def fn():
                _gluon_mxfp4_mqa_logits_v1[(n_blocks, splits)](
                    q, kv, kv_s.view(torch.int32).reshape(-1), w, starts, ends, out, q_s,
                    seq_len=rows, seq_len_kv=keys,
                    stride_q_s=q.stride(0), stride_q_h=q.stride(1),
                    stride_kv_s=kv.stride(0), stride_w_s=w.stride(0), stride_w_h=w.stride(1),
                    stride_logits_s=out.stride(0), num_kv_splits=splits,
                    BM=c["BM"], NUM_WARPS=c["NW"], BLOCK_KV=c["BKV"], SUB_N=c["SN"],
                    NUM_BUFFERS=c["NB"], HEADSUM_MMA=True, USE_BUFFER_STORE=True,
                    EXACT_ROWS=False, KEY_VEC=4, K_EARLY=bool(c["KE"]), K_WIDE=True,
                    M_INSTR=c["MI"], HOLD_STORE=bool(c["HOLD"]), STORE_CACHE=c["CACHE"],
                    num_warps=c["NW"], waves_per_eu=c["WPE"],
                )
            fn()
            torch.cuda.synchronize()
            for _ in range(3):
                fn()
            torch.cuda.synchronize()
            ts = []
            for _ in range(10):
                flush_buf.zero_()
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record()
                fn()
                e1.record()
                e1.synchronize()
                ts.append(e0.elapsed_time(e1) * 1e3)
            us = statistics.median(ts)
            tf = flops / (us * 1e-6) / 1e12
            print(f"  {c['name']:36s}: {us:7.2f} us ({roof/us*100:5.1f}% roof, {tf:6.0f} TF)")
        del inp
        torch.cuda.empty_cache()

    # Check ISA spills & wait counts
    print("\n=== V1 ISA SUMMARY ===")
    for p in sorted(glob.glob(os.environ["TRITON_CACHE_DIR"] + "/**/*.amdgcn", recursive=True)):
        txt = open(p).read()
        vgpr = re.search(r"\.vgpr_count:\s*(\d+)", txt).group(1)
        sgpr = re.search(r"\.sgpr_count:\s*(\d+)", txt).group(1)
        vsp = re.search(r"\.vgpr_spill_count:\s*(\d+)", txt).group(1)
        ssp = re.search(r"\.sgpr_spill_count:\s*(\d+)", txt).group(1)
        w4 = len(re.findall(r"v_wmma_scale_f32_\w+", txt))
        w16 = len(re.findall(r"v_wmma_f32_16x16x32", txt))
        ds_st = len(re.findall(r"\bds_store_", txt))
        bar = len(re.findall(r"s_barrier_wait", txt))
        xcnt = len(re.findall(r"s_wait_xcnt", txt))
        dscnt = len(re.findall(r"s_wait_dscnt", txt))
        print(f"  VGPR={vgpr:>3s} SGPR={sgpr:>2s} spill={vsp}/{ssp} w4={w4:>3d} w16={w16:>2d} ds_st={ds_st:>2d} bar={bar:>2d} xcnt={xcnt:>2d} dscnt={dscnt:>2d}")


if __name__ == "__main__":
    verify_and_bench()
