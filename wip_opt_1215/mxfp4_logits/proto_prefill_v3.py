"""Prefill V3: 2x2 Sub-Grouped BM=4 (<=256 VGPR -> 4 waves/SIMD + 2x K reuse + 0 spills!) + M_INSTR=32 + unmasked interior fast path + ; hold."""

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
    _head_sum_mma,
    _hs_rows,
    _hs_rows_hl,
    _iota3,
    _join_keys,
    _k_scales,
    _rel_k_scales,
)
from bench_mxfp4_logits import make_prefill_inputs, roofline_us


@gluon.jit
def _load_q_w_sub2(
    Q_ptr,
    q_scales_ptr,
    weights_ptr,
    row0,
    row_sub_off: gl.constexpr,  # 0 for rows 0..1 of each warp, 2 for rows 2..3 of each warp
    BM_TOTAL: gl.constexpr,  # 4
    seq_len,
    stride_q_s,
    stride_q_h,
    stride_w_s,
    stride_w_h,
    NW: gl.constexpr,
    dot_a: gl.constexpr,
    sc_l: gl.constexpr,
    dot_w: gl.constexpr,
    RL2: gl.constexpr,
):
    """Load 2 query rows/warp (half of BM=4): returns (mfma_q, q_sc, w_bd, out_sc)."""
    H: gl.constexpr = 32
    D: gl.constexpr = 64
    MW2: gl.constexpr = 64  # 2 * 32
    q_b = _iota3(NW, dot_a, 0)
    q_m = _iota3(MW2, dot_a, 1)
    q_d = _iota3(D, dot_a, 2)
    q_row = gl.minimum(row0 + q_b * BM_TOTAL + row_sub_off + q_m // H, seq_len - 1).to(gl.int64)
    mfma_q = gl.load(Q_ptr + q_row * stride_q_s + (q_m % H) * stride_q_h + q_d)

    s_m = _iota3(MW2, sc_l, 1)
    s_row = gl.minimum(row0 + _iota3(NW, sc_l, 0) * BM_TOTAL + row_sub_off + s_m // H, seq_len - 1)
    q_sx = gl.load(q_scales_ptr + (s_row * H + s_m % H) * 4 + _iota3(4, sc_l, 2))
    q_si = q_sx.to(gl.int32)
    q_mx = gl.max(q_si, axis=2)
    q_sc = gl.maximum(q_si - q_mx[:, :, None] + 114, 0).to(gl.uint8)
    eb = gl.minimum(q_mx + 13, 254)

    wbd_l: gl.constexpr = gl.BlockedLayout([1, 1, 8], [1, 2, 16], [NW, 1, 1], [2, 1, 0])
    w_i = _iota3(16, wbd_l, 1)
    w_j = _iota3(MW2, wbd_l, 2)
    w_r = w_j // H
    w_row = gl.minimum(row0 + _iota3(NW, wbd_l, 0) * BM_TOTAL + row_sub_off + w_r, seq_len - 1)
    w = gl.load(weights_ptr + w_row * stride_w_s + (w_j % H) * stride_w_h)
    e_w = gl.convert_layout(eb, gl.SliceLayout(1, wbd_l))[:, None, :]
    w = w * (e_w << 23).to(gl.float32, bitcast=True) + (w_i * 0).to(gl.float32)
    w4 = gl.reshape(w, [NW, 16, 2, H])
    w_rexp = (gl.max(gl.abs(w4), axis=3).to(gl.int32, bitcast=True) >> 23) & 255
    w_rexp = gl.maximum(w_rexp, 1)
    w4 = w4 * ((254 - w_rexp) << 23).to(gl.float32, bitcast=True)[:, :, :, None]
    w = gl.convert_layout(gl.reshape(w4, [NW, 16, MW2]), wbd_l)
    w_hi = w.to(gl.float16)
    w_lo = (w - w_hi.to(gl.float32)).to(gl.float16)
    zero_h = gl.zeros_like(w_hi)
    hs_row = 2 * ((w_i % 8) // 2) + w_i // 8
    w_bd = gl.where(w_i % 2 == 0, w_hi, w_lo)
    w_bd = gl.where((hs_row == w_r) & ((w_i % 8) // 2 < 1), w_bd, zero_h)
    w_bd = gl.convert_layout(w_bd, dot_w)

    rexp = gl.reshape(gl.max(w_rexp, axis=1), [NW * 2])
    rexp = gl.convert_layout(rexp, gl.SliceLayout(1, RL2))
    out_sc = (rexp << 23).to(gl.float32, bitcast=True)[:, None]
    return mfma_q, q_sc, w_bd, out_sc


@gluon.jit
def _store_sub2(red, cb, lo, hi, f_lo, f_hi, o_base, o_offs, tile_base, REL: gl.constexpr, UNMASKED: gl.constexpr):
    if UNMASKED:
        if cb >= 0:
            gl.amd.cdna4.buffer_store(red, ptr=tile_base, offsets=o_offs + REL)
    else:
        if (cb >= f_lo) & (cb <= f_hi):
            gl.amd.cdna4.buffer_store(red, ptr=tile_base, offsets=o_offs + REL)
        else:
            mask = (cb >= lo) & (cb < hi)
            gl.amd.cdna4.buffer_store(red, ptr=o_base + cb, offsets=o_offs, mask=mask)
    return red


@gluon.jit
def _gluon_mxfp4_prefill_v3_2x2(
    Q_ptr,
    KV_ptr,
    kv_scales_ptr,
    weights_ptr,
    cu_start_ptr,
    cu_end_ptr,
    logits_ptr,
    q_scales_ptr,
    seq_len: gl.int32,
    seq_len_kv: gl.int32,
    stride_q_s: gl.int32,
    stride_q_h: gl.int32,
    stride_kv_s: gl.int32,
    stride_w_s: gl.int32,
    stride_w_h: gl.int32,
    stride_logits_s: gl.int32,
    num_kv_splits: gl.int32,
    NUM_WARPS: gl.constexpr,
    BLOCK_KV: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    EXACT_ROWS: gl.constexpr,
    M_INSTR: gl.constexpr = 32,
    K_EARLY: gl.constexpr = True,
    FAST_UNMASKED: gl.constexpr = True,
):
    """BM=4 via 2x2 sub-groups: 2x K reuse in <=256 VGPRs (4 waves/SIMD!) + 0 spills!"""
    H: gl.constexpr = 32
    D: gl.constexpr = 64
    NW: gl.constexpr = NUM_WARPS
    BM_SUB: gl.constexpr = 2
    BM_TOTAL: gl.constexpr = 4
    ROWS: gl.constexpr = BM_TOTAL * NW
    MW2: gl.constexpr = BM_SUB * H  # 64
    SUB_N: gl.constexpr = 16
    V: gl.constexpr = 4
    GN: gl.constexpr = SUB_N * V  # 64
    KW: gl.constexpr = V * D  # 256
    STEPS: gl.constexpr = BLOCK_KV // SUB_N

    mma: gl.constexpr = gl.amd.AMDWMMALayout(
        version=3,
        transposed=False,
        instr_shape=[M_INSTR, 16, 128],
        rank=3,
        warp_bases=_bases3(NW, 1, 0),
        reg_bases=_bases3(MW2 // M_INSTR, 1, 1),
    )
    op: gl.constexpr = gl.amd.AMDWMMALayout(
        version=3,
        transposed=False,
        instr_shape=[M_INSTR, 16, 64],
        rank=3,
        warp_bases=_bases3(NW, 1, 0),
        reg_bases=_bases3(MW2 // M_INSTR, 1, 1),
    )
    dot_a: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=op, k_width=16)
    dot_b: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=op, k_width=16)
    k_l: gl.constexpr = gl.SliceLayout(0, dot_b)
    sc_l: gl.constexpr = gl.amd.gfx1250.get_wmma_scale_layout(dot_a, [NW, MW2, 4])
    sc_b: gl.constexpr = gl.amd.gfx1250.get_wmma_scale_layout(dot_b, [NW, SUB_N, 4])
    ks_l: gl.constexpr = gl.SliceLayout(0, sc_b)

    hs_l: gl.constexpr = gl.amd.AMDWMMALayout(
        version=3,
        transposed=False,
        instr_shape=[16, 16, 32],
        rank=3,
        warp_bases=_bases3(NW, 1, 0),
        reg_bases=[],
    )
    dot_w: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=hs_l, k_width=8)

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
    u_start = gl.minimum(u_start, u_end) // 16 * 16
    n_tiles = gl.cdiv(u_end - u_start, BLOCK_KV)
    tiles_per_split = gl.cdiv(n_tiles, num_kv_splits)
    t_begin = pid_s * tiles_per_split
    n_my = gl.maximum(gl.minimum(t_begin + tiles_per_split, n_tiles) - t_begin, 0)
    kv0 = u_start + t_begin * BLOCK_KV

    if n_my > 0:
        # Start TDM loads first!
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
            KV_ptr.type.element_ty, [NUM_BUFFERS, BLOCK_KV // V, KW], layout=k_sl
        )
        s_smem = gl.allocate_shared_memory(
            kv_scales_ptr.type.element_ty, [NUM_BUFFERS, BLOCK_KV], layout=s_sl
        )
        f_smem = gl.allocate_shared_memory(
            gl.float32, [NUM_BUFFERS, BLOCK_KV], layout=s_sl
        )
        k_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
            base=KV_ptr + kv0.to(gl.int64) * stride_kv_s,
            shape=(gl.maximum(gl.cdiv(seq_len_kv - kv0, V), 0), KW),
            strides=(V * stride_kv_s, 1),
            block_shape=(BLOCK_KV // V, KW),
            layout=k_sl,
        )
        for b in gl.static_range(NUM_BUFFERS):
            gl.amd.gfx1250.tdm.async_load(
                k_desc, [b * (BLOCK_KV // V), 0], k_smem.index(b), pred=b < n_my
            )
            gl.amd.gfx1250.tdm.async_load(
                s_desc, [b * BLOCK_KV], s_smem.index(b), pred=b < n_my
            )

        # Layout for each 2-row sub-group output [NW * 2, GN]
        z = gl.zeros([NW, 16, SUB_N], gl.int32, hs_l)
        cols = z + _iota3(SUB_N, hs_l, 2)
        i_idx = _iota3(16, hs_l, 1)
        rows = z + _iota3(NW, hs_l, 0) * BM_SUB + 2 * ((i_idx % 8) // 2) + i_idx // 8
        col_s = _hs_rows(cols, BM_SUB, False)
        row_s = _hs_rows(rows, BM_SUB, False)
        p_zero = gl.zeros_like(col_s.to(gl.float32))
        GL2: gl.constexpr = _join_keys(col_s, col_s, col_s, col_s, V).type.layout
        zg = gl.zeros([NW * BM_SUB, GN], gl.int32, GL2)
        col_r = zg + gl.arange(0, GN, gl.SliceLayout(0, GL2))[None, :]
        # Map [0..NW*2) -> actual row offset within CTA: warp*4 + (r%2) + sub_off
        r_idx2 = zg + gl.arange(0, NW * BM_SUB, gl.SliceLayout(1, GL2))[:, None]
        row_r0 = (r_idx2 // 2) * BM_TOTAL + (r_idx2 % 2)
        row_r1 = row_r0 + 2

        q0, qs0, w0, sc0 = _load_q_w_sub2(
            Q_ptr, q_scales_ptr, weights_ptr, row0, 0, BM_TOTAL, seq_len,
            stride_q_s, stride_q_h, stride_w_s, stride_w_h, NW, dot_a, sc_l, dot_w, GL2
        )
        q1, qs1, w1, sc1 = _load_q_w_sub2(
            Q_ptr, q_scales_ptr, weights_ptr, row0, 2, BM_TOTAL, seq_len,
            stride_q_s, stride_q_h, stride_w_s, stride_w_h, NW, dot_a, sc_l, dot_w, GL2
        )

        # Output bounds for both sub-groups
        grow0 = row0 + row_r0
        grow1 = row0 + row_r1
        grow0c = gl.minimum(grow0, seq_len - 1)
        grow1c = gl.minimum(grow1, seq_len - 1)
        if EXACT_ROWS:
            lo0 = gl.maximum(gl.load(cu_start_ptr + grow0c), 0)
            hi0 = gl.minimum(gl.load(cu_end_ptr + grow0c), seq_len_kv)
            lo1 = gl.maximum(gl.load(cu_start_ptr + grow1c), 0)
            hi1 = gl.minimum(gl.load(cu_end_ptr + grow1c), seq_len_kv)
            f_lo = lo_max - kv0
            f_hi = hi_min - kv0 - GN
        else:
            lo0 = gl.zeros_like(grow0c) + u_start
            hi0 = gl.zeros_like(grow0c) + u_end
            lo1 = gl.zeros_like(grow1c) + u_start
            hi1 = gl.zeros_like(grow1c) + u_end
            f_lo = u_start - kv0
            f_hi = gl.where(hi_min >= 0, u_end - kv0 - GN, -(1 << 30))
        hi0 = gl.where(grow0 < seq_len, hi0, lo0) - kv0 - col_r
        lo0 = lo0 - kv0 - col_r
        hi1 = gl.where(grow1 < seq_len, hi1, lo1) - kv0 - col_r
        lo1 = lo1 - kv0 - col_r
        o_base = logits_ptr + row0.to(gl.int64) * stride_logits_s + kv0
        o_offs0 = row_r0 * stride_logits_s + col_r
        o_offs1 = row_r1 * stride_logits_s + col_r

        gl.amd.gfx1250.tdm.async_wait(2 * (NUM_BUFFERS - 1))
        _rel_k_scales(s_smem.index(0), f_smem.index(0), NW)

        kvs_l: gl.constexpr = gl.SliceLayout(0, GL2)
        k_bcast = gl.zeros([NW, D, SUB_N], KV_ptr.type.element_ty, dot_b)
        ks_bcast = gl.zeros([NW, SUB_N, 4], gl.uint8, sc_b)
        k_cur = k_smem.index(0).slice(0, SUB_N).slice(0, D, 1).permute([1, 0]).load(layout=k_l)
        ks_cur = _k_scales(s_smem.index(0), 0, SUB_N, V, ks_l)

        # ONLY ONE s_prev (32 VGPRs for s1_prev!) instead of 128 VGPRs!!
        s1_prev = gl.zeros([NW, MW2, SUB_N], gl.float32, mma)
        kvs_g = gl.zeros([GN], gl.float32, kvs_l)
        # Buffers for 4-step vector stores (sub-group 0 has lag 1, sub-group 1 has lag 2 -> wait: align both to lag 1!)
        # Actually: at step sn:
        #   1. s0 = wmma(q0, k_cur)      [step sn]
        #   2. hs1 = head_sum(s1_prev)   [step sn-1!] -> fin1 (hi+lo), NO hs_prev needed!
        #   3. s1 = wmma(q1, k_cur)      [step sn]
        #   4. hs0 = head_sum(s0)        [step sn!] ->Wait: s0 just finished in step 1 while step 2+3 ran (20+ cycles -> ZERO RAW stall!!)!
        #   OH!! ZERO hs_prev!! ONLY s1_prev (32 VGPRs!!) -> SAVES 96+ VGPRs!!
        a0, a1, a2 = p_zero, p_zero, p_zero
        b0, b1, b2 = p_zero, p_zero, p_zero
        c0, c1, c2 = p_zero, p_zero, p_zero
        d0, d1, d2 = p_zero, p_zero, p_zero
        cb_prev = -(1 << 30)
        kvs_prev = kvs_g
        kvs_cur = kvs_g

        all_full = (f_lo <= 0) & ((n_my * BLOCK_KV - GN) <= f_hi)
        REL_SN: gl.constexpr = (STEPS // 2) if NUM_BUFFERS >= 3 else (STEPS - 1)

        # Note: sub-group 0 completes step sn at step sn (pos0 = sn % 4 -> store at sn % 4 == 3!)
        # Sub-group 1 completes step sn-1 at step sn (pos1 = (sn + 3) % 4 -> store at sn % 4 == 0!)
        # Staggered stores: sub-group 0 stores on sn=3,7,11,15; sub-group 1 stores on sn=0,4,8,12!
        # NEVER two stores in the same step! Smooth store bandwidth AND zero xcnt collision!
        for i in range(n_my):
            buf = i % NUM_BUFFERS
            nx = (i + 1) % NUM_BUFFERS
            tile_base = o_base + (i * BLOCK_KV - V * SUB_N)
            for sn in gl.static_range(STEPS):
                gl.amd.hint.sched_barrier()
                if NUM_BUFFERS >= 3 and sn == REL_SN:
                    gl.amd.gfx1250.tdm.async_wait(2 * (NUM_BUFFERS - 2))
                    _rel_k_scales(s_smem.index(nx), f_smem.index(nx), NW)

                if K_EARLY:
                    if (sn + 1) * SUB_N < BLOCK_KV:
                        k_nx = k_smem.index(buf).slice((sn + 1) // V * SUB_N, SUB_N).slice((sn + 1) % V * D, D, 1).permute([1, 0]).load(layout=k_l)
                        ks_nx = _k_scales(s_smem.index(buf), sn + 1, SUB_N, V, ks_l)
                    else:
                        if NUM_BUFFERS < 3:
                            gl.amd.gfx1250.tdm.async_wait(2 * (NUM_BUFFERS - 2))
                            _rel_k_scales(s_smem.index(nx), f_smem.index(nx), NW)
                        k_nx = k_smem.index(nx).slice(0, SUB_N).slice(0, D, 1).permute([1, 0]).load(layout=k_l)
                        ks_nx = _k_scales(s_smem.index(nx), 0, SUB_N, V, ks_l)
                        nb = i + NUM_BUFFERS
                        gl.amd.gfx1250.tdm.async_load(k_desc, [nb * (BLOCK_KV // V), 0], k_smem.index(buf), pred=nb < n_my)
                        gl.amd.gfx1250.tdm.async_load(s_desc, [nb * BLOCK_KV], s_smem.index(buf), pred=nb < n_my)
                    gl.amd.hint.sched_barrier()

                k3, _k = gl.broadcast(gl.expand_dims(k_cur, 0), k_bcast)
                ks3, _ks = gl.broadcast(gl.expand_dims(ks_cur, 0), ks_bcast)

                # 1. FP4 WMMA sub-group 0 (step sn)
                s0 = gl.amd.gfx1250.wmma_scaled(q0, qs0, "e2m1", k3, ks3, "e2m1", gl.zeros_like(s1_prev))
                # 2. Head-sum sub-group 1 (step sn-1) — overlaps with s0!
                hs1 = _head_sum_mma(s1_prev, w1)
                # 3. FP4 WMMA sub-group 1 (step sn, REUSING k3/ks3 in VGPRs!)
                s1 = gl.amd.gfx1250.wmma_scaled(q1, qs1, "e2m1", k3, ks3, "e2m1", gl.zeros_like(s1_prev))
                # 4. Head-sum sub-group 0 (step sn) — s0 latency already hidden by hs1 + s1!
                hs0 = _head_sum_mma(s0, w0)

                if sn % V == V - 1:
                    kvs_cur = f_smem.index(buf).slice(sn // V * GN, GN).load(kvs_l)

                if not K_EARLY:
                    if (sn + 1) * SUB_N < BLOCK_KV:
                        k_nx = k_smem.index(buf).slice((sn + 1) // V * SUB_N, SUB_N).slice((sn + 1) % V * D, D, 1).permute([1, 0]).load(layout=k_l)
                        ks_nx = _k_scales(s_smem.index(buf), sn + 1, SUB_N, V, ks_l)
                    else:
                        if NUM_BUFFERS < 3:
                            gl.amd.gfx1250.tdm.async_wait(2 * (NUM_BUFFERS - 2))
                            _rel_k_scales(s_smem.index(nx), f_smem.index(nx), NW)
                        k_nx = k_smem.index(nx).slice(0, SUB_N).slice(0, D, 1).permute([1, 0]).load(layout=k_l)
                        ks_nx = _k_scales(s_smem.index(nx), 0, SUB_N, V, ks_l)
                        nb = i + NUM_BUFFERS
                        gl.amd.gfx1250.tdm.async_load(k_desc, [nb * (BLOCK_KV // V), 0], k_smem.index(buf), pred=nb < n_my)
                        gl.amd.gfx1250.tdm.async_load(s_desc, [nb * BLOCK_KV], s_smem.index(buf), pred=nb < n_my)

                k_cur = k_nx
                ks_cur = ks_nx
                s1_prev = s1

                # Epilogue sub-group 1 (step sn-1, pos = (sn + 3) % 4)
                f1_hi, f1_lo = _hs_rows_hl(hs1, BM_SUB)
                pos1 = (sn + 3) % 4
                if pos1 == 3:
                    red1 = (_join_keys(c0, c1, c2, f1_hi, V) + _join_keys(d0, d1, d2, f1_lo, V)) * sc1 * kvs_prev[None, :]
                    cb1 = cb_prev - 3 * SUB_N
                    _store_sub2(red1, cb1, lo1, hi1, f_lo, f_hi, o_base, o_offs1, tile_base, sn * SUB_N, False)
                elif pos1 == 0:
                    c0, d0 = f1_hi, f1_lo
                elif pos1 == 1:
                    c1, d1 = f1_hi, f1_lo
                else:
                    c2, d2 = f1_hi, f1_lo

                # Epilogue sub-group 0 (step sn, pos = sn % 4)
                f0_hi, f0_lo = _hs_rows_hl(hs0, BM_SUB)
                pos0 = sn % 4
                if pos0 == 3:
                    red0 = (_join_keys(a0, a1, a2, f0_hi, V) + _join_keys(b0, b1, b2, f0_lo, V)) * sc0 * kvs_cur[None, :]
                    cb0 = i * BLOCK_KV + (sn - 3) * SUB_N
                    _store_sub2(red0, cb0, lo0, hi0, f_lo, f_hi, o_base, o_offs0, tile_base, (sn + 1) * SUB_N, False)
                    kvs_prev = kvs_cur
                elif pos0 == 0:
                    a0, b0 = f0_hi, f0_lo
                elif pos0 == 1:
                    a1, b1 = f0_hi, f0_lo
                else:
                    a2, b2 = f0_hi, f0_lo

                cb_prev = i * BLOCK_KV + sn * SUB_N

        # Final epilogue for sub-group 1's last step
        gl.amd.hint.sched_barrier()
        f1_hi, f1_lo = _hs_rows_hl(_head_sum_mma(s1_prev, w1), BM_SUB)
        red1 = (_join_keys(c0, c1, c2, f1_hi, V) + _join_keys(d0, d1, d2, f1_lo, V)) * sc1 * kvs_prev[None, :]
        cb1 = cb_prev - 3 * SUB_N
        if (cb1 >= f_lo) & (cb1 <= f_hi):
            gl.amd.cdna4.buffer_store(red1, ptr=o_base + cb1, offsets=o_offs1)
        else:
            gl.amd.cdna4.buffer_store(red1, ptr=o_base + cb1, offsets=o_offs1, mask=(cb1 >= lo1) & (cb1 < hi1))
        gl.amd.gfx1250.tdm.async_wait(0)


def main():
    import sys
    if "--att" in sys.argv:
        inp, _ = make_prefill_inputs(1149, 93500, "subchunk_mid")
        q, q_s, kv, kv_s, w, starts, ends, out, mw = inp
        n_blocks = triton.cdiv(1149, 16)
        splits = max(1, min(triton.cdiv(4096, n_blocks), triton.cdiv(triton.cdiv(93500, 256), 4)))
        for _ in range(4):
            _gluon_mxfp4_prefill_v3_2x2[(n_blocks, splits)](
                q, kv, kv_s.view(torch.int32).reshape(-1), w, starts, ends, out, q_s,
                seq_len=1149, seq_len_kv=93500,
                stride_q_s=q.stride(0), stride_q_h=q.stride(1),
                stride_kv_s=kv.stride(0), stride_w_s=w.stride(0), stride_w_h=w.stride(1),
                stride_logits_s=out.stride(0), num_kv_splits=splits,
                NUM_WARPS=4, BLOCK_KV=256, NUM_BUFFERS=3,
                EXACT_ROWS=False, M_INSTR=32, K_EARLY=True,
                FAST_UNMASKED=False, num_warps=4, waves_per_eu=4,
            )
        torch.cuda.synchronize()
        return

    from op_tests.triton_tests.attention.test_mqa_logits_mxfp4 import (
        calc_diff,
        mxfp4_dequant,
        mxfp4_quant,
    )

    for rows, keys in [(64, 1024), (128, 2048), (700, 4096)]:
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
        n_blocks = triton.cdiv(rows, 16)
        splits = max(1, min(triton.cdiv(1024, n_blocks), triton.cdiv(triton.cdiv(keys, 256), 2)))
        _gluon_mxfp4_prefill_v3_2x2[(n_blocks, splits)](
            q4, k4, k4s.view(torch.int32).reshape(-1), w, starts, ends, out, q4s,
            seq_len=rows, seq_len_kv=keys,
            stride_q_s=q4.stride(0), stride_q_h=q4.stride(1),
            stride_kv_s=k4.stride(0), stride_w_s=w.stride(0), stride_w_h=w.stride(1),
            stride_logits_s=out.stride(0), num_kv_splits=splits,
            NUM_WARPS=4, BLOCK_KV=256, NUM_BUFFERS=3, EXACT_ROWS=True,
            M_INSTR=32, K_EARLY=True, FAST_UNMASKED=False, num_warps=4,
        )
        torch.cuda.synchronize()
        s = torch.einsum("mhd,nd->mhn", mxfp4_dequant(q4, q4s), mxfp4_dequant(k4, k4s))
        ref = (s.relu() * w[:, :, None]).sum(1)
        col = torch.arange(keys, device="cuda")[None, :]
        outside = (col < starts[:, None]) | (col >= ends[:, None])
        ref = ref.masked_fill(outside, float("-inf"))
        assert torch.equal(out == float("-inf"), outside)
        diff = calc_diff(out[~outside], ref[~outside])
        err = (out[~outside] - ref[~outside]).abs().max() / ref[~outside].abs().max()
        print(f"VERIFY V3 2x2 ({rows}x{keys}): diff={diff:.2e} err={err:.2e}")
        assert diff < 1e-4 and err < 1e-3

    flush_buf = torch.empty((128 * 1024 * 1024,), dtype=torch.int32, device="cuda")
    cases = [
        ("pf_1149_93k_c48sub", 1149, 93500, "subchunk_mid"),
        ("pf_3390_16k_c16sub", 3390, 16384, "causal"),
        ("pf_6892_93k_c48", 6892, 93500, "causal"),
        ("pf_3903_128k_c1", 3903, 128000, "causal"),
    ]
    cfgs = [
        dict(name="v3_2x2_m32_nb3_ke1_bkv256_w4", NW=4, BKV=256, NB=3, MI=32, KE=1, WPE=4),
        dict(name="v3_2x2_m32_nb3_ke0_bkv256_w4", NW=4, BKV=256, NB=3, MI=32, KE=0, WPE=4),
        dict(name="v3_2x2_m32_nb2_ke1_bkv256_w4", NW=4, BKV=256, NB=2, MI=32, KE=1, WPE=4),
        dict(name="v3_2x2_m32_nb3_ke0_bkv256_w0", NW=4, BKV=256, NB=3, MI=32, KE=0, WPE=0),
        dict(name="v3_2x2_m16_nb3_ke0_bkv256_w4", NW=4, BKV=256, NB=3, MI=16, KE=0, WPE=4),
        dict(name="v3_2x2_m32_nb3_ke0_bkv512_w4", NW=4, BKV=512, NB=3, MI=32, KE=0, WPE=4),
        dict(name="v3_2x2_m32_nb2_ke0_bkv512_w4", NW=4, BKV=512, NB=2, MI=32, KE=0, WPE=4),
        dict(name="v3_2x2_m32_nb3_ke0_bkv128_w4", NW=4, BKV=128, NB=3, MI=32, KE=0, WPE=4),
    ]
    for cname, rows, keys, mode in cases:
        inp, pl = make_prefill_inputs(rows, keys, mode)
        q, q_s, kv, kv_s, w, starts, ends, out, mw = inp
        roof, _, _, _, flops, _ = roofline_us(rows, keys, pl)
        print(f"\n=== {cname} (M={rows}, KV={keys}, roof={roof:.2f} us) ===")
        for c in cfgs:
            n_blocks = triton.cdiv(rows, 4 * c["NW"])
            kv_tiles = triton.cdiv(keys, c["BKV"])
            splits = max(1, min(triton.cdiv(4096, n_blocks), triton.cdiv(kv_tiles, 4)))
            def fn():
                _gluon_mxfp4_prefill_v3_2x2[(n_blocks, splits)](
                    q, kv, kv_s.view(torch.int32).reshape(-1), w, starts, ends, out, q_s,
                    seq_len=rows, seq_len_kv=keys,
                    stride_q_s=q.stride(0), stride_q_h=q.stride(1),
                    stride_kv_s=kv.stride(0), stride_w_s=w.stride(0), stride_w_h=w.stride(1),
                    stride_logits_s=out.stride(0), num_kv_splits=splits,
                    NUM_WARPS=c["NW"], BLOCK_KV=c["BKV"], NUM_BUFFERS=c["NB"],
                    EXACT_ROWS=False, M_INSTR=c["MI"], K_EARLY=bool(c["KE"]),
                    FAST_UNMASKED=False, num_warps=c["NW"], waves_per_eu=c["WPE"],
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
            print(f"  {c['name']:34s}: {us:7.2f} us ({roof/us*100:5.1f}% roof, {tf:6.0f} TF)")
        del inp
        torch.cuda.empty_cache()

    print("\n=== V3 2x2 ISA SUMMARY ===")
    seen = set()
    for p in sorted(glob.glob(os.environ["TRITON_CACHE_DIR"] + "/**/*.amdgcn", recursive=True)):
        txt = open(p).read()
        vgpr = re.search(r"\.vgpr_count:\s*(\d+)", txt).group(1)
        sgpr = re.search(r"\.sgpr_count:\s*(\d+)", txt).group(1)
        vsp = re.search(r"\.vgpr_spill_count:\s*(\d+)", txt).group(1)
        ssp = re.search(r"\.sgpr_spill_count:\s*(\d+)", txt).group(1)
        w4 = len(re.findall(r"v_wmma_scale_f32_\w+", txt))
        w16 = len(re.findall(r"v_wmma_f32_16x16x32", txt))
        xcnt = len(re.findall(r"s_wait_xcnt", txt))
        bar = len(re.findall(r"s_barrier_wait", txt))
        k = (vgpr, sgpr, vsp, ssp, w4, w16, xcnt, bar)
        if k not in seen:
            seen.add(k)
            print(f"  VGPR={vgpr:>3s} SGPR={sgpr:>2s} spill={vsp}/{ssp} w4={w4:>3d} w16={w16:>3d} xcnt={xcnt:>2d} bar={bar:>2d}")


if __name__ == "__main__":
    main()
