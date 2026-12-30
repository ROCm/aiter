# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Pipelined unmasked BF16 attention for long aligned BSHD sequences on gfx950.

Eight waves share two K and two V tiles. A phase computes QK for tile t
while completing softmax and PV for t-1. K is two tiles ahead of the
compute phase. The head dimensions and tile alignment are checked by the
caller before selecting this kernel.
"""

import functools
import math

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, ptrtoint, range_constexpr, rocdl
from flydsl.expr.typing import Vector as Vec

from aiter.aot.flydsl.aot_launch import aot_factory

from .tensor_shim import ptr_buf_tensor


@aot_factory("fmha_dense_long_gfx950")
@functools.lru_cache(maxsize=128)
def build_long_fwd(heads, kv_heads, d, dv, scale, device):
    assert (d, dv) in ((64, 64), (128, 128), (192, 128))
    elem = fx.BFloat16
    D, DV = d, dv
    M, BLOCK_M, BLOCK_N = 32, 256, 64
    THREADS = 512
    D_TILES = DV // 32
    # Pad each 8x64 strip by one 16-byte K vector or one 64-byte V
    # fragment to spread the normal and transposed LDS reads over banks.
    KP, VP = 520, 544
    K_SIZE, V_SIZE = D // 64 * 8 * KP, DV // 64 * 8 * VP
    # The largest double buffer takes 84,736 bytes (D192/V128).
    SIZE = max(2 * (K_SIZE + V_SIZE), BLOCK_M * DV)
    SPLIT = D == 192
    CUT = 0 if SPLIT else 16
    EXPS = 24

    @fx.struct
    class SharedStorage:
        work: fx.Array[elem, SIZE, 16]

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def long_dense_fwd_kernel(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        O: fx.Pointer,
        sq: fx.Int32,
        sk: fx.Int32,
    ):
        tid = fx.Int32(gpu.thread_idx.x)
        wave = tid // 64
        lane = tid % 64
        lm = lane % 32
        h = lane // 32
        pos = fx.Int32(gpu.block_idx.x)
        head = (pos % kv_heads) * (heads // kv_heads) + pos // kv_heads
        batch = fx.Int32(gpu.block_idx.z)
        q0 = fx.Int32(gpu.block_idx.y) * BLOCK_M
        qbase = (fx.Int64(batch) * fx.Int64(sq) + fx.Int64(q0)) * heads + fx.Int64(head)
        kvbase = fx.Int64(batch) * fx.Int64(sk) * kv_heads + fx.Int64(pos % kv_heads)
        kdesc = ptr_buf_tensor(
            fx.Int64(ptrtoint(K)) + kvbase * (2 * D), elem, unit_elems=8
        )
        vdesc = ptr_buf_tensor(
            fx.Int64(ptrtoint(V)) + kvbase * (2 * DV), elem, unit_elems=8
        )
        qdesc = ptr_buf_tensor(
            fx.Int64(ptrtoint(Q)) + qbase * (2 * D), elem, unit_elems=8
        )
        odesc = ptr_buf_tensor(
            fx.Int64(ptrtoint(O)) + qbase * (2 * DV), elem, unit_elems=8
        )
        shared = fx.SharedAllocator().allocate(SharedStorage).peek()
        k_lds = shared.work.ptr
        v_lds = k_lds + 2 * K_SIZE

        def lds_load(base, off):
            return Vec(fx.make_view(base + fx.Int32(off), fx.make_layout(8, 1)).load())

        tr_atom = fx.make_copy_atom(fx.rocdl.cdna4.LDSReadTrans16_64b(), elem)

        def lds_load_tr(base, off):
            frag = fx.make_rmem_tensor(4, elem)
            fx.copy(
                tr_atom, fx.make_view(base + fx.Int32(off), fx.make_layout(4, 1)), frag
            )
            return Vec(frag.load())

        atom = fx.make_mma_atom(fx.rocdl.MFMA(32, 32, 16, elem))
        a_frag = fx.make_rmem_tensor(8, elem)
        b_frag = fx.make_rmem_tensor(8, elem)
        c_frag = fx.make_rmem_tensor(16, fx.Float32)

        def mma(a, b, c):
            a_frag.store(a)
            b_frag.store(b)
            c_frag.store(c)
            fx.gemm(atom, c_frag, a_frag, b_frag, c_frag)
            return Vec(c_frag.load())

        q_frag = []
        for ks in range_constexpr(D // 16):
            reg = fx.make_rmem_tensor(8, elem)
            offset = (wave * M + lm) * (heads * D // 8) + h + ks * 2
            fx.copy(
                fx.make_copy_atom(fx.rocdl.BufferCopy128b(), elem),
                fx.slice(qdesc, (offset, None)),
                reg,
            )
            q_frag.append(Vec(reg.load()))
        zero = fx.Int32(0)
        f_zero = fx.Float32(0.0)
        neg_inf = fx.Float32(float("-inf"))
        c_scale = fx.Float32(scale * math.log2(math.e))
        zero_acc = Vec.filled(16, 0.0, fx.Float32)
        dma = fx.make_copy_atom(fx.rocdl.cdna4.BufferLoadAsyncLDS128b(), elem)
        # FlyDSL has no typed readfirstlane. DMA's LDS destination is wave uniform.
        wave_u = fx.Int32(rocdl.readfirstlane(fx.Int32.ir_type, wave))

        def issue(base, desc, t, dim, pitch):
            index = fx.Int32((t < n_tiles).select(t, n_tiles - 1))
            row = wave_u + (lane // 8) * 8
            for i in range_constexpr(dim // 64):
                src = fx.slice(
                    desc, (row * (kv_heads * dim // 8) + i * 8 + lane % 8, None)
                )
                dst = fx.make_view(
                    base + (wave_u + i * 8) * pitch, fx.make_layout(8, 1)
                )
                fx.copy(
                    dma, src, dst, soffset=fx.Int32(index * BLOCK_N * kv_heads * dim)
                )
            rocdl.asyncmark()

        def load_k(t, buf):
            issue(k_lds + buf * K_SIZE, kdesc, t, D, KP)

        def load_v(t, buf):
            issue(v_lds + buf * V_SIZE, vdesc, t, DV, VP)

        def read_v(dt, c, vb):
            # P is in MFMA accumulator order. A transposed LDS read spans
            # four keys, with the next four at an eight-row displacement.
            y = h * 4 + (lane % 16) // 4
            vc = (lm // 16) * 16 + (lane % 4) * 4
            off = vb + y * VP + c * 128 + vc + (dt % 2) * 32 + (dt // 2) * 8 * VP
            lo = lds_load_tr(v_lds, off)
            hi = lds_load_tr(v_lds, off + 64)
            return Vec.from_elements(
                [lo[j] for j in range_constexpr(4)]
                + [hi[j] for j in range_constexpr(4)],
                elem,
            )

        # gpu.barrier() also drains pending DMA. Keep the next K and V
        # transfers outstanding until their own consumer phase.
        def fence():
            rocdl.sched_barrier(0)
            rocdl.s_barrier()
            rocdl.sched_barrier(0)

        def sync():
            rocdl.s_waitcnt(lgkmcnt=0)
            rocdl.s_waitcnt(vmcnt=(D + DV) // 64)
            rocdl.s_barrier()
            rocdl.sched_barrier(0)

        def fetch_k(start, count, buf):
            kb = buf * K_SIZE + (lm % 8) * KP + (lm // 8) * 64 + h * 8
            return [
                [
                    lds_load(k_lds, kb + b * 256 + (ks % 4) * 16 + (ks // 4) * 8 * KP)
                    for ks in range_constexpr(D // 16)
                ]
                for b in range_constexpr(start, start + count)
            ]

        def qk(frags):
            vals = []
            for b in range_constexpr(len(frags)):
                prod = zero_acc
                for ks in range_constexpr(D // 16):
                    prod = mma(frags[b][ks], q_frag[ks], prod)
                vals.extend([fx.Float32(prod[j]) for j in range_constexpr(16)])
            return vals

        def maximum(vals, m_old):
            peak = vals[0]
            for j in range_constexpr(31):
                peak = fx.maxnumf(peak, vals[j + 1])
            peak = fx.Float32(peak)
            peak = fx.maxnumf(peak, peak.shuffle_xor(fx.Int32(32), fx.Int32(64)))
            m_new = fx.maxnumf(m_old, peak * c_scale)
            # BF16 can represent unnormalized weights up to 2**6 here.
            # Rebase numerator and denominator together. A wave vote avoids
            # redundant scaling of every output register on most tiles.
            # FlyDSL 0.5.5 has no typed wave vote.
            bits = rocdl.ballot(
                fx.Int64.ir_type, fx.as_ir_value(m_new - m_old > fx.Float32(6.0))
            )
            update = fx.Int64(bits) != fx.Int64(0)
            return fx.Float32(update.select(m_new, m_old)), update

        def shift(vals, m_new):
            tmp = [fx.math.fma(v, c_scale, f_zero - m_new) for v in vals]
            p = [
                fx.Float32(fx.exp2(tmp[j], fastmath="afn")) if j < CUT else tmp[j]
                for j in range_constexpr(32)
            ]
            return p

        def weights(prev, l):
            p = [
                prev[j] if j < CUT else fx.Float32(fx.exp2(prev[j], fastmath="afn"))
                for j in range_constexpr(32)
            ]
            return pack(p, l)

        def pack(p, l):
            total = l
            for j in range_constexpr(32):
                total = total + p[j]
            pb = [
                Vec.from_elements(p[c * 8 : c * 8 + 8], fx.Float32).to(elem)
                for c in range_constexpr(4)
            ]
            return total, pb

        def fetch_v(start, count, buf):
            return [
                [read_v(dt, c, buf * V_SIZE) for c in range_constexpr(4)]
                for dt in range_constexpr(start, start + count)
            ]

        def pv(o, v, p, start):
            for dt in range_constexpr(len(v)):
                for c in range_constexpr(4):
                    o[start + dt] = mma(v[dt][c], p[c], o[start + dt])
            return o

        n_tiles = sk // BLOCK_N
        load_k(zero, 0)
        load_k(fx.Int32(1), 1)
        load_v(zero, 0)
        sync()
        first_k = fetch_k(0, 2, 0)
        rocdl.s_waitcnt(lgkmcnt=0)
        rocdl.s_barrier()
        load_k(fx.Int32(2), 0)
        first = qk(first_k)
        first_m, _ = maximum(first, neg_inf)
        init = (
            [first_m, f_zero]
            + [zero_acc for _ in range_constexpr(D_TILES)]
            + [Vec.from_elements(shift(first, first_m), fx.Float32)]
        )
        sync()
        # Stagger the two groups by one stage. The other four waves
        # execute their balancing barrier after the loop.
        if wave_u < fx.Int32(4):
            rocdl.s_barrier()
        rocdl.sched_barrier(0)

        def phase(it, state, buf):
            m = fx.Float32(state[0])
            total = fx.Float32(state[1])
            o = [Vec(state[2 + i]) for i in range_constexpr(D_TILES)]
            prev = Vec(state[2 + D_TILES])
            # Split D192 into two register loads for each operand. Holding
            # all 96 K registers at once would spill at eight waves per CU.
            k0 = fetch_k(0, 1 if SPLIT else 2, buf)
            load_v(it, buf)
            sync()
            x = qk(k0)
            if const_expr(SPLIT):
                p0 = [
                    fx.Float32(fx.exp2(prev[j], fastmath="afn"))
                    for j in range_constexpr(EXPS)
                ]
                fence()
                k1 = fetch_k(1, 1, buf)
                rocdl.s_waitcnt(lgkmcnt=0)
                fence()
                x = x + qk(k1)
                pp = p0 + [
                    fx.Float32(fx.exp2(prev[j], fastmath="afn"))
                    for j in range_constexpr(EXPS, 32)
                ]
                total, p = pack(pp, total)
            else:
                total, p = weights(prev, total)
            fence()
            v0 = fetch_v(0, D_TILES // 2 if SPLIT else D_TILES, 1 - buf)
            load_k(it + 2, buf)
            sync()
            o = pv(o, v0, p, 0)
            new_m, update = maximum(x, m)
            if const_expr(SPLIT):
                fence()
                v1 = fetch_v(D_TILES // 2, D_TILES // 2, 1 - buf)
                rocdl.s_waitcnt(lgkmcnt=0)
                fence()
                o = pv(o, v1, p, D_TILES // 2)
            nx = shift(x, new_m)
            rocdl.sched_barrier(0)
            if update:
                alpha = fx.Float32(fx.exp2(m - new_m, fastmath="afn"))
                factor = Vec.from_elements([alpha], fx.Float32).broadcast_to(16)
                o = [acc * factor for acc in o]
                total = total * alpha
            fence()
            return [new_m, total] + o + [Vec.from_elements(nx, fx.Float32)]

        for t, state in range(fx.Int32(1), n_tiles - 1, fx.Int32(2), init=init):
            it = fx.Int32(t)
            half = phase(it, state, 1)
            both = yield phase(it + 1, half, 0)
        stage = phase(n_tiles - 1, both, 1)
        rocdl.sched_barrier(0)
        if wave_u >= fx.Int32(4):
            rocdl.s_barrier()
        rocdl.sched_barrier(0)
        rocdl.wait_asyncmark(0)
        rocdl.s_barrier()
        last_l, last_p = weights(Vec(stage[2 + D_TILES]), fx.Float32(stage[1]))
        last_o = [Vec(stage[2 + i]) for i in range_constexpr(D_TILES)]
        last_o = pv(last_o, fetch_v(0, D_TILES, 1), last_p, 0)

        total = fx.Float32(last_l)
        total = total + total.shuffle_xor(fx.Int32(32), fx.Int32(64))
        inv4 = Vec.from_elements([fx.Float32(1.0) / total], fx.Float32).broadcast_to(4)
        # V is dead. Reuse LDS for contiguous 16-byte output stores.
        rocdl.s_waitcnt(lgkmcnt=0)
        fence()
        qr = wave * M + lm
        for dt in range_constexpr(D_TILES):
            acc = last_o[dt]
            for i in range_constexpr(4):
                val = (
                    Vec.from_elements(
                        [acc[i * 4 + j] for j in range_constexpr(4)], fx.Float32
                    )
                    * inv4
                ).to(elem)
                col = dt * M + i * 8 + h * 4
                off = qr * DV + (col ^ ((qr % (DV // 8)) * 8))
                fx.make_view(k_lds + off, fx.make_layout(4, 1)).store(val)
        rocdl.s_waitcnt(lgkmcnt=0)
        fence()
        for i in range_constexpr(DV // 16):
            r = tid // (DV // 8) + i * (THREADS // (DV // 8))
            c = tid % (DV // 8)
            reg = fx.make_rmem_tensor(8, elem)
            reg.store(lds_load(k_lds, r * DV + ((c ^ (r % (DV // 8))) * 8)))
            dst = fx.slice(odesc, (r * (heads * DV // 8) + c, None))
            fx.copy(fx.make_copy_atom(fx.rocdl.BufferCopy128b(), elem), reg, dst)

    @flyc.jit
    def launch(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        O: fx.Pointer,
        sq: fx.Int32,
        sk: fx.Int32,
        batch_size: fx.Int32,
        stream: fx.Stream,
    ):
        long_dense_fwd_kernel(Q, K, V, O, sq, sk).launch(
            grid=(heads, fx.Int64(sq // BLOCK_M), fx.Int64(batch_size)),
            block=(THREADS, 1, 1),
            stream=stream,
        )

    return launch
