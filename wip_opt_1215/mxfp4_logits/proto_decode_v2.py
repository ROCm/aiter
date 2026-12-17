"""Decode V2: 4-chain FMA (kill s_delay_alu!), BM=1/NW=8 (8 waves/SIMD!), unmasked fast path (kill 15 s_wait_xcnt + b32 stores!), M_INSTR=32."""

import glob
import os
import re
import statistics
import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.language.core import PropagateNan

from aiter.ops.triton._gluon_kernels.gfx1250.attention.fp8_mqa_logits import (
    _bases3,
    _fp32_leaves,
    _head_leaves,
    _iota3,
    _join_keys,
)
from bench_mxfp4_logits import make_decode_inputs, roofline_us

_PN_ALL = gl.constexpr(PropagateNan.ALL)


@gluon.jit
def _head_sum_fp32_4chain(s, wl, ROWS: gl.constexpr, N: gl.constexpr, CHAINS: gl.constexpr = 4):
    """Exact fp32 head sum with 4 independent FMA chains (eliminates s_delay_alu VALU_DEP_2 stalls)."""
    s = gl.maximum(s, 0.0, propagate_nan=_PN_ALL)
    sl = _head_leaves(s, ROWS, N)
    if CHAINS == 4:
        a = sl[0] * wl[0]
        b = sl[1] * wl[1]
        c = sl[2] * wl[2]
        d = sl[3] * wl[3]
        for h in gl.static_range(4, 16, 4):
            a = gl.fma(sl[h], wl[h], a)
            b = gl.fma(sl[h + 1], wl[h + 1], b)
            c = gl.fma(sl[h + 2], wl[h + 2], c)
            d = gl.fma(sl[h + 3], wl[h + 3], d)
        return gl.sum((a + b) + (c + d), axis=1)
    else:
        a = sl[0] * wl[0]
        b = sl[1] * wl[1]
        for h in gl.static_range(2, 16, 2):
            a = gl.fma(sl[h], wl[h], a)
            b = gl.fma(sl[h + 1], wl[h + 1], b)
        return gl.sum(a + b, axis=1)


@gluon.jit
def _page_descs_wide(kv_ptr, page, stride_blk, PAGE: gl.constexpr, V: gl.constexpr, k_sl, s_sl):
    base = kv_ptr + page.to(gl.int64) * stride_blk
    k_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=base,
        shape=(PAGE // V, V * 64),
        strides=(V * 64, 1),
        block_shape=(PAGE // V, V * 64),
        layout=k_sl,
    )
    s_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=base + PAGE * 64,
        shape=(PAGE // V, V * 4),
        strides=(V * 4, 1),
        block_shape=(PAGE // V, V * 4),
        layout=s_sl,
    )
    return k_desc, s_desc


@gluon.jit
def _gluon_mxfp4_paged_v2(
    q_ptr,
    kv_ptr,
    weights_ptr,
    ctx_ptr,
    block_tables_ptr,
    logits_ptr,
    q_scale_ptr,
    stride_q_b: gl.int32,
    stride_blk: gl.int32,
    stride_bt: gl.int32,
    stride_logits: gl.int32,
    max_blocks: gl.int32,
    num_blocks: gl.int32,
    max_model_len: gl.int32,
    num_kv_splits: gl.int32,
    NEXT_N: gl.constexpr,
    CTX_PER_ROW: gl.constexpr,
    PAGE: gl.constexpr,
    BM: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    SUB_N: gl.constexpr,
    KEY_VEC: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    M_INSTR: gl.constexpr = 32,
    CHAINS: gl.constexpr = 4,
    HOLD_STORE: gl.constexpr = True,
    FAST_UNMASKED: gl.constexpr = True,
):
    H: gl.constexpr = 32
    D: gl.constexpr = 64
    NB: gl.constexpr = NUM_BUFFERS
    NW: gl.constexpr = NUM_WARPS
    MW: gl.constexpr = BM * H
    V: gl.constexpr = KEY_VEC
    GN: gl.constexpr = SUB_N * V
    STEPS: gl.constexpr = PAGE // SUB_N
    gl.static_assert(PAGE % GN == 0, "SUB_N * KEY_VEC must divide PAGE")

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

    b = gl.program_id(0)
    pid_s = gl.program_id(1)
    bt_row = block_tables_ptr + b.to(gl.int64) * stride_bt

    # Load Q, Q-scales, weights while ctx loads
    q_m = _iota3(MW, dot_a, 1)
    q_n = gl.minimum(_iota3(NW, dot_a, 0) * BM + q_m // H, NEXT_N - 1)
    q_off = b.to(gl.int64) * stride_q_b + (q_n * H + q_m % H) * D
    mfma_q = gl.load(q_ptr + q_off + _iota3(D, dot_a, 2))
    sc_a: gl.constexpr = gl.amd.gfx1250.get_wmma_scale_layout(dot_a, [NW, MW, 4])
    s_m = _iota3(MW, sc_a, 1)
    s_n = gl.minimum(_iota3(NW, sc_a, 0) * BM + s_m // H, NEXT_N - 1)
    s_off = ((b * NEXT_N + s_n) * H + s_m % H) * 4 + _iota3(4, sc_a, 2)
    q_sc = gl.load(q_scale_ptr + s_off)
    m_m = _iota3(MW, mma, 1)
    w_n = gl.minimum(_iota3(NW, mma, 0) * BM + m_m // H, NEXT_N - 1)
    w = gl.load(weights_ptr + (b * NEXT_N + w_n) * H + m_m % H)

    if CTX_PER_ROW:
        ctx = 0
        ctx_lo = max_model_len
        for n in gl.static_range(NEXT_N):
            c_n = gl.load(ctx_ptr + b * NEXT_N + n)
            ctx = gl.maximum(ctx, c_n)
            ctx_lo = gl.minimum(ctx_lo, c_n)
    else:
        ctx = gl.load(ctx_ptr + b)
        ctx_lo = ctx - NEXT_N + 1
    ctx = gl.minimum(gl.maximum(ctx, 0), max_model_len)
    n_tiles = gl.cdiv(ctx, PAGE)
    tiles_per_split = gl.cdiv(n_tiles, num_kv_splits)
    tile_start = pid_s * tiles_per_split
    n_my = gl.minimum(gl.maximum(n_tiles - tile_start, 0), tiles_per_split)

    if n_my > 0:
        k_sl: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
            [[V * D, 16]], [PAGE // V, V * D], [1, 0]
        )
        k_smem = gl.allocate_shared_memory(gl.uint8, [NB, PAGE // V, V * D], k_sl)
        s_sl: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0])
        s_smem = gl.allocate_shared_memory(gl.uint8, [NB, PAGE // V, V * 4], s_sl)

        for j in gl.static_range(NB):
            t = gl.minimum(tile_start + j, max_blocks - 1)
            page = gl.minimum(gl.maximum(gl.load(bt_row + t), 0), num_blocks - 1)
            kd, sd = _page_descs_wide(kv_ptr, page, stride_blk, PAGE, V, k_sl, s_sl)
            gl.amd.gfx1250.tdm.async_load(kd, [0, 0], k_smem.index(j), pred=j < n_my)
            gl.amd.gfx1250.tdm.async_load(sd, [0, 0], s_smem.index(j), pred=j < n_my)

        z = gl.zeros([NW, MW, SUB_N], gl.int32, mma)
        wl, col_r, row_r = _fp32_leaves(w, z, BM)
        p_zero = gl.zeros_like(col_r.to(gl.float32))
        if V > 1:
            GL: gl.constexpr = _join_keys(col_r, col_r, col_r, col_r, V).type.layout
            zg = gl.zeros([NW * BM, GN], gl.int32, GL)
            col_r = zg + gl.arange(0, GN, gl.SliceLayout(0, GL))[None, :]
            row_r = zg + gl.arange(0, NW * BM, gl.SliceLayout(1, GL))[:, None]

        row_c = gl.minimum(row_r, NEXT_N - 1)
        if CTX_PER_ROW:
            row_ctx = gl.load(ctx_ptr + b * NEXT_N + row_c)
        else:
            row_ctx = ctx - NEXT_N + row_c + 1
        kv0 = tile_start * PAGE
        hi = gl.where(row_r < NEXT_N, gl.minimum(row_ctx, ctx), 0) - kv0 - col_r
        cb_full = gl.minimum(ctx_lo, ctx) - kv0 - GN
        real = row_r < NEXT_N
        EXACT_N: gl.constexpr = (NW * BM) == NEXT_N
        o_base = logits_ptr + (b * NEXT_N).to(gl.int64) * stride_logits + kv0
        o_offs = row_c * stride_logits + col_r
        gl.amd.gfx1250.tdm.async_wait(2 * (NB - 1))

        k_bcast = gl.zeros([NW, D, SUB_N], gl.uint8, dot_b)
        ks_bcast = gl.zeros([NW, SUB_N, 4], gl.uint8, sc_b)
        k_cur = k_smem.index(0).slice(0, SUB_N).slice(0, D, 1).permute([1, 0]).load(layout=k_l)
        ks_cur = s_smem.index(0).slice(0, SUB_N).slice(0, 4, 1).load(layout=ks_l)

        # Number of completely full interior pages in this split
        n_full = gl.minimum(n_my, gl.maximum((gl.minimum(ctx_lo, ctx) - kv0) // PAGE, 0))
        if FAST_UNMASKED and (n_full == n_my) and EXACT_N:
            # 100% interior split & power-of-2 NEXT_N: ZERO masks, ZERO branches, pure b128 stores!
            # Prologue step (i=0, sn=0): compute first s_prev so loop stores are ALWAYS valid!
            s_prev = gl.zeros([NW, MW, SUB_N], gl.float32, mma)
            p0 = p_zero
            p1 = p_zero
            p2 = p_zero
            cb_prev = -(1 << 30)
            stored = gl.zeros([NW * BM, GN], gl.float32, col_r.type.layout)
            for i in range(n_my):
                buf = i % NB
                for sn in gl.static_range(STEPS):
                    gl.amd.hint.sched_barrier()
                    if (sn + 1) * SUB_N < PAGE:
                        k_nx = k_smem.index(buf).slice((sn + 1) // V * SUB_N, SUB_N).slice((sn + 1) % V * D, D, 1).permute([1, 0]).load(layout=k_l)
                        ks_nx = s_smem.index(buf).slice((sn + 1) // V * SUB_N, SUB_N).slice((sn + 1) % V * 4, 4, 1).load(layout=ks_l)
                    else:
                        gl.amd.gfx1250.tdm.async_wait(2 * (NB - 2))
                        nx = (i + 1) % NB
                        k_nx = k_smem.index(nx).slice(0, SUB_N).slice(0, D, 1).permute([1, 0]).load(layout=k_l)
                        ks_nx = s_smem.index(nx).slice(0, SUB_N).slice(0, 4, 1).load(layout=ks_l)
                        nb = i + NB
                        t = gl.minimum(tile_start + nb, max_blocks - 1)
                        page = gl.minimum(gl.maximum(gl.load(bt_row + t), 0), num_blocks - 1)
                        kd, sd = _page_descs_wide(kv_ptr, page, stride_blk, PAGE, V, k_sl, s_sl)
                        gl.amd.gfx1250.tdm.async_load(kd, [0, 0], k_smem.index(buf), pred=nb < n_my)
                        gl.amd.gfx1250.tdm.async_load(sd, [0, 0], s_smem.index(buf), pred=nb < n_my)

                    gl.amd.hint.sched_barrier()
                    k3, _k = gl.broadcast(gl.expand_dims(k_cur, 0), k_bcast)
                    ks3, _ks = gl.broadcast(gl.expand_dims(ks_cur, 0), ks_bcast)
                    acc = gl.zeros([NW, MW, SUB_N], gl.float32, mma)
                    s_cur = gl.amd.gfx1250.wmma_scaled(mfma_q, q_sc, "e2m1", k3, ks3, "e2m1", acc)
                    k_cur = k_nx
                    ks_cur = ks_nx

                    fin = _head_sum_fp32_4chain(gl.reshape(s_prev, [NW * MW, SUB_N]), wl, NW * BM, SUB_N, CHAINS)
                    if V > 1:
                        pos = (sn + 2 * V - 1) % V
                        if pos == V - 1:
                            red = _join_keys(p0, p1, p2, fin, V)
                            cb_g = cb_prev - (V - 1) * SUB_N
                            if HOLD_STORE:
                                gl.inline_asm_elementwise("; hold $1", "=v,v", [stored], dtype=gl.float32, is_pure=False, pack=1)
                            if cb_g >= 0:
                                gl.amd.cdna4.buffer_store(red, ptr=o_base + cb_g, offsets=o_offs)
                            stored = red
                        elif pos == 0:
                            p0 = fin
                        elif pos == 1:
                            p1 = fin
                        else:
                            p2 = fin
                    else:
                        if HOLD_STORE:
                            gl.inline_asm_elementwise("; hold $1", "=v,v", [stored], dtype=gl.float32, is_pure=False, pack=1)
                        if cb_prev >= 0:
                            gl.amd.cdna4.buffer_store(fin, ptr=o_base + cb_prev, offsets=o_offs)
                        stored = fin
                    s_prev = s_cur
                    cb_prev = i * PAGE + sn * SUB_N

            gl.amd.hint.sched_barrier()
            fin = _head_sum_fp32_4chain(gl.reshape(s_prev, [NW * MW, SUB_N]), wl, NW * BM, SUB_N, CHAINS)
            red = _join_keys(p0, p1, p2, fin, V) if V > 1 else fin
            cb_g = cb_prev - (V - 1) * SUB_N if V > 1 else cb_prev
            gl.amd.cdna4.buffer_store(red, ptr=o_base + cb_g, offsets=o_offs)
            gl.amd.gfx1250.tdm.async_wait(0)
        else:
            s_prev = gl.zeros([NW, MW, SUB_N], gl.float32, mma)
            p0 = p_zero
            p1 = p_zero
            p2 = p_zero
            cb_prev = -(1 << 30)
            stored = gl.zeros([NW * BM, GN], gl.float32, col_r.type.layout)
            for i in range(n_my):
                buf = i % NB
                for sn in gl.static_range(STEPS):
                    gl.amd.hint.sched_barrier()
                    if (sn + 1) * SUB_N < PAGE:
                        k_nx = k_smem.index(buf).slice((sn + 1) // V * SUB_N, SUB_N).slice((sn + 1) % V * D, D, 1).permute([1, 0]).load(layout=k_l)
                        ks_nx = s_smem.index(buf).slice((sn + 1) // V * SUB_N, SUB_N).slice((sn + 1) % V * 4, 4, 1).load(layout=ks_l)
                    else:
                        gl.amd.gfx1250.tdm.async_wait(2 * (NB - 2))
                        nx = (i + 1) % NB
                        k_nx = k_smem.index(nx).slice(0, SUB_N).slice(0, D, 1).permute([1, 0]).load(layout=k_l)
                        ks_nx = s_smem.index(nx).slice(0, SUB_N).slice(0, 4, 1).load(layout=ks_l)
                        nb = i + NB
                        t = gl.minimum(tile_start + nb, max_blocks - 1)
                        page = gl.minimum(gl.maximum(gl.load(bt_row + t), 0), num_blocks - 1)
                        kd, sd = _page_descs_wide(kv_ptr, page, stride_blk, PAGE, V, k_sl, s_sl)
                        gl.amd.gfx1250.tdm.async_load(kd, [0, 0], k_smem.index(buf), pred=nb < n_my)
                        gl.amd.gfx1250.tdm.async_load(sd, [0, 0], s_smem.index(buf), pred=nb < n_my)

                    gl.amd.hint.sched_barrier()
                    k3, _k = gl.broadcast(gl.expand_dims(k_cur, 0), k_bcast)
                    ks3, _ks = gl.broadcast(gl.expand_dims(ks_cur, 0), ks_bcast)
                    acc = gl.zeros([NW, MW, SUB_N], gl.float32, mma)
                    s_cur = gl.amd.gfx1250.wmma_scaled(mfma_q, q_sc, "e2m1", k3, ks3, "e2m1", acc)
                    k_cur = k_nx
                    ks_cur = ks_nx

                    fin = _head_sum_fp32_4chain(gl.reshape(s_prev, [NW * MW, SUB_N]), wl, NW * BM, SUB_N, CHAINS)
                    if V > 1:
                        pos = (sn + 2 * V - 1) % V
                        if pos == V - 1:
                            red = _join_keys(p0, p1, p2, fin, V)
                            cb_g = cb_prev - (V - 1) * SUB_N
                            if HOLD_STORE:
                                gl.inline_asm_elementwise("; hold $1", "=v,v", [stored], dtype=gl.float32, is_pure=False, pack=1)
                            if (cb_g >= 0) & (cb_g <= cb_full):
                                gl.amd.cdna4.buffer_store(red, ptr=o_base + cb_g, offsets=o_offs, mask=real)
                            else:
                                st_mask = (cb_g >= -col_r) & (cb_g < hi)
                                gl.amd.cdna4.buffer_store(red, ptr=o_base + cb_g, offsets=o_offs, mask=st_mask)
                            stored = red
                        elif pos == 0:
                            p0 = fin
                        elif pos == 1:
                            p1 = fin
                        else:
                            p2 = fin
                    else:
                        if HOLD_STORE:
                            gl.inline_asm_elementwise("; hold $1", "=v,v", [stored], dtype=gl.float32, is_pure=False, pack=1)
                        if (cb_prev >= 0) & (cb_prev <= cb_full):
                            gl.amd.cdna4.buffer_store(fin, ptr=o_base + cb_prev, offsets=o_offs, mask=real)
                        else:
                            st_mask = (cb_prev >= -col_r) & (cb_prev < hi)
                            gl.amd.cdna4.buffer_store(fin, ptr=o_base + cb_prev, offsets=o_offs, mask=st_mask)
                        stored = fin
                    s_prev = s_cur
                    cb_prev = i * PAGE + sn * SUB_N

            gl.amd.hint.sched_barrier()
            fin = _head_sum_fp32_4chain(gl.reshape(s_prev, [NW * MW, SUB_N]), wl, NW * BM, SUB_N, CHAINS)
            red = _join_keys(p0, p1, p2, fin, V) if V > 1 else fin
            cb_g = cb_prev - (V - 1) * SUB_N if V > 1 else cb_prev
            if (cb_g >= 0) & (cb_g <= cb_full):
                gl.amd.cdna4.buffer_store(red, ptr=o_base + cb_g, offsets=o_offs, mask=real)
            else:
                st_mask = (cb_g >= -col_r) & (cb_g < hi)
                gl.amd.cdna4.buffer_store(red, ptr=o_base + cb_g, offsets=o_offs, mask=st_mask)
            gl.amd.gfx1250.tdm.async_wait(0)


def main():
    from op_tests.triton_tests.attention.test_mqa_logits_mxfp4 import mxfp4_dequant, mxfp4_quant

    for batch, next_n, ctx, bm, nw in [(1, 1, 100, 1, 1), (2, 4, 1000, 1, 4), (3, 8, 5000, 1, 8), (3, 6, 5000, 1, 8), (3, 8, 5000, 2, 4)]:
        g = torch.Generator(device="cuda").manual_seed(batch * 1000 + ctx + next_n)
        bs, max_model_len, stride = 64, 8192, 64 * 68 + 256
        pages = (ctx + bs - 1) // bs
        num_blocks = batch * pages + 3
        k4, k4s = mxfp4_quant(torch.randn(num_blocks, bs, 128, device="cuda", generator=g))
        raw = torch.zeros(num_blocks, stride, dtype=torch.uint8, device="cuda")
        raw[:, : bs * 64] = k4.reshape(num_blocks, -1)
        raw[:, bs * 64 : bs * 68] = k4s.reshape(num_blocks, -1)
        cache = raw.as_strided((num_blocks, bs, 1, 68), (stride, 68, 68, 1))
        perm = torch.randperm(num_blocks, device="cuda", generator=g)
        bt = perm[: batch * pages].reshape(batch, pages).int()
        q4, q4s = mxfp4_quant(torch.randn(batch, next_n, 32, 128, device="cuda", generator=g))
        w = torch.randn(batch * next_n, 32, device="cuda", generator=g)
        ctx_lens = torch.full((batch,), ctx, dtype=torch.int32, device="cuda")
        out = torch.full((batch * next_n, max_model_len), float("nan"), device="cuda")
        flat_cache = cache.reshape(num_blocks, -1)
        splits = max(1, min(triton.cdiv(1024, batch), pages))
        _gluon_mxfp4_paged_v2[(batch, splits)](
            q4, flat_cache, w, ctx_lens, bt, out, q4s,
            stride_q_b=q4.stride(0), stride_blk=flat_cache.stride(0),
            stride_bt=bt.stride(0), stride_logits=out.stride(0),
            max_blocks=bt.shape[1], num_blocks=num_blocks, max_model_len=max_model_len,
            num_kv_splits=splits, NEXT_N=next_n, CTX_PER_ROW=False, PAGE=bs,
            BM=bm, NUM_WARPS=nw, SUB_N=16, KEY_VEC=4, NUM_BUFFERS=3,
            M_INSTR=32, CHAINS=4, HOLD_STORE=True, FAST_UNMASKED=True, num_warps=nw,
        )
        torch.cuda.synchronize()
        keys = mxfp4_dequant(k4, k4s)[bt.long()].reshape(batch, -1, 128)
        s = torch.einsum("bnhd,bkd->bnhk", mxfp4_dequant(q4, q4s), keys).relu()
        ref = (s * w.view(batch, next_n, 32, 1)).sum(2).reshape(batch * next_n, -1)
        row_ctx = (ctx - next_n + 1 + torch.arange(next_n, device="cuda")).repeat(batch)
        inside = torch.arange(ref.shape[1], device="cuda")[None, :] < row_ctx[:, None]
        got = out[:, : ref.shape[1]]
        assert torch.isnan(got[~inside]).all() and torch.isnan(out[:, ref.shape[1] :]).all()
        err = (got[inside] - ref[inside]).abs().max() / ref[inside].abs().max()
        print(f"VERIFY V2 ({batch}x{next_n}x{ctx} BM={bm} NW={nw}): err={err:.2e}")
        assert err < 1e-5

    flush_buf = torch.empty((128 * 1024 * 1024,), dtype=torch.int32, device="cuda")
    cases = [
        ("dc_1x8_317k", 1, 8, 317440),
        ("dc_12x8_317k", 12, 8, 317440),
        ("dc_16x6_79k", 16, 6, 79360),
        ("dc_32x6_128k", 32, 6, 131072),
        ("dc_48x6_79k", 48, 6, 79360),
        ("dc_96x1_317k", 96, 1, 317440),
    ]
    cfgs = [
        dict(name="bm1_nw8_sn16_v4_nb3_c4_fu1_tp1024", BM=1, SN=16, V=4, NB=3, C=4, FU=1, TP=1024, WPE=0),
        dict(name="bm1_nw8_sn16_v4_nb4_c4_fu1_tp1024", BM=1, SN=16, V=4, NB=4, C=4, FU=1, TP=1024, WPE=0),
        dict(name="bm1_nw8_sn16_v4_nb3_c4_fu1_tp512",  BM=1, SN=16, V=4, NB=3, C=4, FU=1, TP=512,  WPE=0),
        dict(name="bm1_nw8_sn32_v2_nb3_c4_fu1_tp1024", BM=1, SN=32, V=2, NB=3, C=4, FU=1, TP=1024, WPE=0),
        dict(name="bm1_nw8_sn32_v1_nb4_c4_fu1_tp1024", BM=1, SN=32, V=1, NB=4, C=4, FU=1, TP=1024, WPE=0),
        dict(name="bm2_nw4_sn16_v4_nb3_c4_fu1_tp1024", BM=2, SN=16, V=4, NB=3, C=4, FU=1, TP=1024, WPE=0),
        dict(name="bm2_nw4_sn16_v4_nb3_c4_fu1_tp2048", BM=2, SN=16, V=4, NB=3, C=4, FU=1, TP=2048, WPE=0),
        dict(name="bm2_nw4_sn32_v1_nb4_c4_fu1_tp1024", BM=2, SN=32, V=1, NB=4, C=4, FU=1, TP=1024, WPE=0),
        dict(name="bm1_nw8_sn16_v4_nb3_c2_fu1_tp1024", BM=1, SN=16, V=4, NB=3, C=2, FU=1, TP=1024, WPE=0),
    ]
    for cname, b, nn, ctx in cases:
        inp, pl, keys_local = make_decode_inputs(b, nn, ctx)
        q, q_s, kv_cache, w, ctx_lens, bt, mml, out = inp
        flat_cache = kv_cache.reshape(kv_cache.shape[0], -1)
        roof, _, _, bnd, flops, _ = roofline_us(b * nn, keys_local, pl)
        print(f"\n=== {cname} (roof={roof:.2f} us [{bnd}]) ===")
        for c in cfgs:
            bm = min(c["BM"], nn)
            nw = max(1, triton.next_power_of_2(nn) // bm)
            tp = 4096 if nn == 1 else c["TP"]
            splits = max(1, min(triton.cdiv(tp, b), triton.cdiv(mml, 64)))
            def fn():
                _gluon_mxfp4_paged_v2[(b, splits)](
                    q, flat_cache, w, ctx_lens, bt, out, q_s,
                    stride_q_b=q.stride(0), stride_blk=flat_cache.stride(0),
                    stride_bt=bt.stride(0), stride_logits=out.stride(0),
                    max_blocks=bt.shape[1], num_blocks=kv_cache.shape[0], max_model_len=mml,
                    num_kv_splits=splits, NEXT_N=nn, CTX_PER_ROW=False, PAGE=64,
                    BM=bm, NUM_WARPS=nw, SUB_N=c["SN"], KEY_VEC=c["V"],
                    NUM_BUFFERS=c["NB"], M_INSTR=32, CHAINS=c["C"],
                    HOLD_STORE=True, FAST_UNMASKED=bool(c["FU"]),
                    num_warps=nw, waves_per_eu=c["WPE"],
                )
            try:
                fn()
                torch.cuda.synchronize()
                for _ in range(3):
                    fn()
                torch.cuda.synchronize()
                ts = []
                for _ in range(15):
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
            except Exception as e:
                print(f"  {c['name']:36s}: ERR {type(e).__name__}: {str(e)[:100]}")
        del inp
        torch.cuda.empty_cache()

    print("\n=== DECODE V2 ISA SUMMARY (unique VGPR/spill) ===")
    seen = set()
    for p in sorted(glob.glob(os.environ["TRITON_CACHE_DIR"] + "/**/*.amdgcn", recursive=True)):
        txt = open(p).read()
        vgpr = re.search(r"\.vgpr_count:\s*(\d+)", txt).group(1)
        vsp = re.search(r"\.vgpr_spill_count:\s*(\d+)", txt).group(1)
        ssp = re.search(r"\.sgpr_spill_count:\s*(\d+)", txt).group(1)
        w4 = len(re.findall(r"v_wmma_scale_f32_\w+", txt))
        xcnt = len(re.findall(r"s_wait_xcnt", txt))
        dly = len(re.findall(r"s_delay_alu", txt))
        key = (vgpr, vsp, ssp, w4, xcnt, dly)
        if key not in seen:
            seen.add(key)
            print(f"  VGPR={vgpr:>3s} spill={vsp}/{ssp} w4={w4:>2d} xcnt={xcnt:>2d} delay_alu={dly:>3d}")


if __name__ == "__main__":
    main()
