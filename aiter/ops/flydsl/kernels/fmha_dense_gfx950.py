# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Dense BSHD flash attention forward on gfx950.

A workgroup covers one query tile of one (batch, head). S^T = K Q^T
and O^T = V^T P^T keep each query row in the same lanes for both MFMAs
and the online softmax. K and V stream directly into separate LDS tiles.
Only the causal diagonal and the last partial key tile need masking.
"""

import functools
import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import const_expr, gpu, ptrtoint, range_constexpr, rocdl
from flydsl.expr.typing import Vector as Vec

from aiter.jit.utils.chip_info import get_lds_capacity_bytes

from .tensor_shim import torch_to_fx_dtype

LOG2E = math.log2(math.e)
LN2 = math.log(2.0)
WAVE = 64
VEC = 8  # elements per 16-byte global load


@functools.lru_cache(maxsize=256)
def build_dense_fwd(
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    softmax_scale: float,
    causal: bool,
    has_lse: bool,
    block_m: int,
    block_n: int,
    waves: int,
    aligned: bool,
    dropout_p: float,
    store_rand: bool,
    device_index: int,  # Keep the JitFunction's own HIP module cache per device.
):
    D = head_dim
    GROUP = num_heads // num_kv_heads
    elem = torch_to_fx_dtype(dtype)
    BLOCK_M, BLOCK_N = block_m, block_n
    THREADS = waves * WAVE
    M = BLOCK_M // waves
    LANE_K = 8
    KD = WAVE * LANE_K // M
    GROUPS = WAVE // M
    ACC = M * M // WAVE
    CHUNKS = D // VEC
    # The main 16x16x32 or 32x32x16 instruction consumes KD columns.
    # Use 16-wide instructions for the tail, zeroing missing columns of Q.
    QK_STEPS = [(o, KD) for o in range(0, D - D % KD, KD)]
    QK_STEPS += [(o, 16) for o in range(D - D % KD, D, 16)]
    D_OFFS = list(range(0, D - M + 1, M)) + ([D - M] if D % M else [])
    D_TILES = len(D_OFFS)
    N_BLK = BLOCK_N // M
    PV_STEPS = BLOCK_N // KD
    RED_SHIFTS = [s for s in (16, 32) if s >= M]
    LOADS = (BLOCK_N * CHUNKS + THREADS - 1) // THREADS
    # Only positive scaling commutes with the row max.
    FOLD = softmax_scale > 0
    SCALE_LOG2E = softmax_scale * LOG2E
    # DMA writes lane i at base + 16*i. Rotate the row index for an XOR
    # permutation that spreads both K and transposed V reads over LDS banks.
    SWZ = min(CHUNKS & -CHUNKS, 16)
    SHIFT = max(0, SWZ.bit_length() - 2)
    # Extra lanes in the last DMA land past the tile, inside the allocation.
    LDS_SIZE = LOADS * THREADS * VEC
    assert BLOCK_N % KD == 0 and D >= M and M in (16, 32)
    assert BLOCK_N % (GROUPS * 16) == 0
    assert 2 * LDS_SIZE * (elem.width // 8) <= get_lds_capacity_bytes("gfx950")

    def swz(row):
        return ((row << 1) | (row >> SHIFT)) & (SWZ - 1)

    @fx.struct
    class SharedStorage:
        k: fx.Array[elem, LDS_SIZE, 16]
        v: fx.Array[elem, LDS_SIZE, 16]

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def dense_fwd_kernel(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        O: fx.Pointer,
        Lse: fx.Pointer,
        Seed: fx.Pointer,
        Rand: fx.Pointer,
        sq: fx.Int32,
        sk: fx.Int32,
        q_s_batch: fx.Int32,
        k_s_batch: fx.Int32,
        v_s_batch: fx.Int32,
        q_s_tok: fx.Int32,
        q_s_head: fx.Int32,
        k_s_tok: fx.Int32,
        k_s_head: fx.Int32,
        v_s_tok: fx.Int32,
        v_s_head: fx.Int32,
        num_q_tiles: fx.Int32,
    ):
        def gptr(base, off, ty, align):
            pt = fx.PointerType.get(
                ty.ir_type, address_space=fx.AddressSpace.Global, alignment=align
            )
            return fx.inttoptr(pt, base + fx.Int64(off) * fx.Int64(ty.width // 8))

        def gload(base, off, n, ty=elem):
            view = fx.make_view(
                gptr(base, off, ty, n * ty.width // 8), fx.make_layout(n, 1)
            )
            return Vec(view.load())

        def gstore(base, off, vec, ty=elem):
            n = vec.numel
            view = fx.make_view(
                gptr(base, off, ty, n * ty.width // 8), fx.make_layout(n, 1)
            )
            view.store(vec)

        def imin(a, b):
            return fx.Int32((a < b).select(a, b))

        q_base = fx.Int64(ptrtoint(Q))
        k_base = fx.Int64(ptrtoint(K))
        v_base = fx.Int64(ptrtoint(V))
        o_base = fx.Int64(ptrtoint(O))
        lse_base = fx.Int64(ptrtoint(Lse))
        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        k_lds = lds.k.ptr
        v_lds = lds.v.ptr

        def lds_load(base, off, n):
            return Vec(fx.make_view(base + fx.Int32(off), fx.make_layout(n, 1)).load())

        tr_atom = fx.make_copy_atom(fx.rocdl.cdna4.LDSReadTrans16_64b(), elem)

        def lds_load_tr(base, off):
            frag = fx.make_rmem_tensor(4, elem)
            fx.copy(
                tr_atom, fx.make_view(base + fx.Int32(off), fx.make_layout(4, 1)), frag
            )
            return Vec(frag.load())

        c_frag = fx.make_rmem_tensor(ACC, fx.Float32)

        def make_mfma(k):
            # MxMxk: a lane feeds M * k // 64 contiguous A / B elements.
            mma_atom = fx.make_mma_atom(fx.rocdl.MFMA(M, M, k, elem))
            a_frag = fx.make_rmem_tensor(M * k // WAVE, elem)
            b_frag = fx.make_rmem_tensor(M * k // WAVE, elem)

            def call(a, b, c):
                a_frag.store(Vec(a))
                b_frag.store(Vec(b))
                c_frag.store(Vec(c))
                fx.gemm(mma_atom, c_frag, a_frag, b_frag, c_frag)
                return Vec(c_frag.load())

            return call

        mfma = {k: make_mfma(k) for k in sorted({KD} | {w for _, w in QK_STEPS})}

        tid = fx.Int32(gpu.thread_idx.x)
        # Issue the heaviest causal tiles first. Adjacent K/V heads
        # are distributed across XCDs, grouped queries reuse their L2.
        pos = fx.Int32(gpu.block_idx.x)
        head = (pos % num_kv_heads) * GROUP + pos // num_kv_heads
        q_tile = num_q_tiles - 1 - fx.Int32(gpu.block_idx.y)
        batch = fx.Int32(gpu.block_idx.z)
        kv_head = head // GROUP
        wave = tid // WAVE
        lane = tid % WAVE
        lm = lane % M
        h = lane // M
        l16 = lane % 16
        q0 = q_tile * BLOCK_M
        q_row = q0 + wave * M + lm
        q_ok = q_row < sq
        bh = fx.Int64(batch) * num_heads + fx.Int64(head)
        row = bh * fx.Int64(sq) + fx.Int64(q_row)

        def acc_row(i):
            return (i // 4) * 4 * GROUPS + i % 4

        def offset(s_batch, s_head, hd):
            return fx.Int64(batch) * fx.Int64(s_batch) + fx.Int64(hd) * fx.Int64(s_head)

        q_off = offset(q_s_batch, q_s_head, head) + fx.Int64(
            imin(q_row, sq - 1)
        ) * fx.Int64(q_s_tok)
        k_head = offset(k_s_batch, k_s_head, kv_head)
        v_head = offset(v_s_batch, v_s_head, kv_head)

        # For an 8-element tail redirect missing lanes to column 0 and
        # zero the corresponding Q register. No extra padding tensor.
        def column(o, n):
            col = h * n + o
            if const_expr(o + n * GROUPS > D):
                col = col % 8 + o
            return col

        q_frag = []
        for ks in range_constexpr(len(QK_STEPS)):
            o, w = QK_STEPS[ks]
            n = M * w // WAVE
            frag = gload(q_base, q_off + fx.Int64(column(o, n)), n)
            if const_expr(o + w > D):
                frag = (h * n < 8).select(frag, Vec.filled(n, 0.0, elem))
            q_frag.append(frag)

        if const_expr(causal):
            end = q_row + sk - sq + 1
            hi = imin(q0 + BLOCK_M, sq) + sk - sq
            hi = fx.Int32((hi > 0).select(hi, fx.Int32(0)))
            full = q0 + sk - sq + 1
            full = fx.Int32((full > 0).select(full, fx.Int32(0)))
        else:
            end = sk
            hi = sk
            full = sk
        tile_hi = (hi + BLOCK_N - 1) // BLOCK_N
        dma = fx.make_copy_atom(fx.rocdl.cdna4.GlobalLoadAsyncLDS128b(), elem)
        # gpu has no typed readfirstlane. DMA requires wave-uniform m0.
        wave_u = fx.Int32(rocdl.readfirstlane(fx.Int32.ir_type, wave))

        def issue(buf, base, hd, stride, kv0):
            for i in range_constexpr(LOADS):
                c = tid + i * THREADS
                r = c // CHUNKS
                col = ((c % CHUNKS) ^ swz(r % SWZ)) * VEC
                key = kv0 + r
                if const_expr(not aligned or BLOCK_N * CHUNKS % THREADS != 0):
                    key = imin(key, sk - 1)
                off = hd + fx.Int64(key) * fx.Int64(stride) + fx.Int64(col)
                src = fx.make_view(gptr(base, off, elem, 16), fx.make_layout(VEC, 1))
                dst = fx.make_view(
                    buf + (wave_u * WAVE + i * THREADS) * VEC,
                    fx.make_layout(VEC, 1),
                )
                fx.copy(dma, src, dst)
            rocdl.asyncmark()

        def lds_col(r, col):
            return ((col // VEC) ^ swz(r % SWZ)) * VEC + col % VEC

        # Each 16-lane group reads four rows and sixteen columns. The
        # transposed read returns one column of those four rows per lane.
        y = h * 4 + l16 // 4
        vc = (lm // 16) * 16 + (l16 % 4) * 4

        # The P operand is packed in the score accumulator order. Read
        # the corresponding four-key groups of V in exactly that order.
        def read_v(dt, c):
            parts = []
            for part in range_constexpr(LANE_K // 4):
                f = c * LANE_K + part * 4
                kb = (f // ACC) * M + acc_row(f % ACC)
                r = kb + y
                off = r * D + lds_col(r, vc + D_OFFS[dt])
                vec = lds_load_tr(v_lds, off)
                parts.extend([vec[i] for i in range_constexpr(4)])
            return Vec.from_elements(parts, elem)

        neg_inf = fx.Float32(float("-inf"))
        f_zero = fx.Float32(0.0)
        zero_acc = Vec.filled(ACC, 0.0, fx.Float32)
        c_scale = fx.Float32(SCALE_LOG2E)
        width = fx.Int32(WAVE)

        def row_reduce(x, op):
            for sh in RED_SHIFTS:
                x = op(x, x.shuffle_xor(fx.Int32(sh), width))
            return x

        if const_expr(dropout_p > 0):
            seed = gload(fx.Int64(ptrtoint(Seed)), 0, 1, fx.Int64)[0]
            rand_base = fx.Int64(ptrtoint(Rand))

        def dropout(p, tile):
            # One Philox draw supplies 16 uint8 values. Each (row, tile,
            # lane group, draw) has its own counter. CK keeps bytes <=
            # floor(255*(1-p)). Only PV sees the mask, never the LSE.
            draws = BLOCK_N // GROUPS // 16
            ctr = (
                (row * fx.Int64((sk + BLOCK_N - 1) // BLOCK_N) + fx.Int64(tile))
                * GROUPS
                + fx.Int64(h)
            ) * draws
            keep = math.floor(255 * (1 - dropout_p))
            result = []
            for draw in range_constexpr(draws):
                words = fx.random.randint4x(seed, ctr + draw)
                for j in range_constexpr(16):
                    f = draw * 16 + j
                    byte = fx.Int32(
                        (words[j // 4] >> fx.Uint32(8 * (j % 4))) & fx.Uint32(255)
                    )
                    if const_expr(store_rand):
                        key = tile * BLOCK_N + (f // ACC) * M + h * 4 + acc_row(f % ACC)
                        if q_ok & (key < sk):
                            gstore(
                                rand_base,
                                row * fx.Int64(sk) + fx.Int64(key),
                                Vec.from_elements([fx.Uint8(byte)], fx.Uint8),
                                fx.Uint8,
                            )
                    result.append(fx.Float32((byte <= keep).select(p[f], f_zero)))
            return result

        issue(k_lds, k_base, k_head, k_s_tok, fx.Int32(0))

        def dma_barrier():
            # gpu.barrier() may drain VMEM. A separate hardware barrier
            # preserves the partial wait (vmcnt(6) at D192, N64), keeping
            # K(t+1) in flight during PV(t). Pin the scheduler at the boundary.
            rocdl.s_barrier()
            rocdl.sched_barrier(0)

        def process_tile(state, t, with_mask):
            m_old = fx.Float32(state[0])
            l_old = fx.Float32(state[1])
            o_acc = [Vec(state[2 + i]) for i in range_constexpr(D_TILES)]
            tile = fx.Int32(t)
            kv0 = tile * BLOCK_N

            # K(t) is ready and all waves have finished reading V(t-1).
            rocdl.wait_asyncmark(0)
            dma_barrier()
            issue(v_lds, v_base, v_head, v_s_tok, kv0)

            x = []
            for b in range_constexpr(N_BLK):
                s = zero_acc
                for ks in range_constexpr(len(QK_STEPS)):
                    o, w = QK_STEPS[ks]
                    n = M * w // WAVE
                    r = lm + b * M
                    k_a = lds_load(k_lds, r * D + lds_col(r, column(o, n)), n)
                    s = mfma[w](k_a, q_frag[ks], s)
                for i in range_constexpr(ACC):
                    score = s[i]
                    if const_expr(not FOLD):
                        score = score * c_scale
                    if const_expr(with_mask):
                        key = kv0 + h * 4 + b * M + acc_row(i)
                        score = (key < end).select(score, neg_inf)
                    x.append(fx.Float32(score))

            # Overlap K(t+1) with softmax and PV. On the final tile
            # reissue K(t) to keep the same wait count on every tile.
            # At D256 the scheduler can place the barrier ahead of the
            # last two ds_read_b128 waits. Finish reading K before any
            # wave starts overwriting it, without waiting for V's DMA.
            rocdl.s_waitcnt(lgkmcnt=0)
            dma_barrier()
            issue(
                k_lds,
                k_base,
                k_head,
                k_s_tok,
                imin(tile + 1, tile_hi - 1) * BLOCK_N,
            )

            row_max = x[0]
            for i in range_constexpr(len(x) - 1):
                row_max = row_max.maximumf(x[i + 1])
            row_max = row_reduce(row_max, lambda a, b: a.maximumf(b))
            if const_expr(FOLD):
                row_max = row_max * c_scale
            m_new = m_old.maximumf(row_max)
            m_use = fx.Float32((m_new == neg_inf).select(f_zero, m_new))
            alpha = fx.Float32(fx.exp2(m_old - m_use, fastmath="afn"))
            if const_expr(FOLD):
                e = [fx.math.fma(xi, c_scale, f_zero - m_use) for xi in x]
            else:
                e = [xi - m_use for xi in x]
            p = [fx.Float32(fx.exp2(ei, fastmath="afn")) for ei in e]
            l_new = l_old * alpha
            for pi in p:
                l_new = l_new + pi
            alpha_acc = Vec.from_elements([alpha], fx.Float32).broadcast_to(ACC)
            o_acc = [o * alpha_acc for o in o_acc]
            if const_expr(dropout_p > 0):
                p = dropout(p, tile)
            p_b = [
                Vec.from_elements(p[c * LANE_K : (c + 1) * LANE_K], fx.Float32).to(elem)
                for c in range_constexpr(PV_STEPS)
            ]

            # V(t) must be ready but K(t+1) can still be in flight.
            rocdl.wait_asyncmark(1)
            dma_barrier()
            for dt in range_constexpr(D_TILES):
                acc = o_acc[dt]
                for c in range_constexpr(PV_STEPS):
                    acc = mfma[KD](read_v(dt, c), p_b[c], acc)
                o_acc[dt] = acc
            return [m_new, l_new] + o_acc

        init = [neg_inf, f_zero] + [zero_acc for _ in range_constexpr(D_TILES)]
        first_edge = full // BLOCK_N
        for t, state in range(fx.Int32(0), first_edge, fx.Int32(1), init=init):
            main = yield process_tile(state, t, False)
        results = [main[i] for i in range_constexpr(len(init))]
        if const_expr(causal or not aligned):
            for t, state in range(first_edge, tile_hi, fx.Int32(1), init=results):
                results = yield process_tile(state, t, True)
        rocdl.wait_asyncmark(0)
        m_fin = fx.Float32(results[0])
        l_sum = row_reduce(fx.Float32(results[1]), lambda a, b: a + b)
        l_pos = l_sum > f_zero
        inv = fx.Float32(l_pos.select(fx.Float32(1.0) / l_sum, f_zero))
        if const_expr(dropout_p > 0):
            inv = inv * fx.Float32(1 / (1 - dropout_p))
        inv4 = Vec.from_elements([inv], fx.Float32).broadcast_to(4)

        o_off = (
            (fx.Int64(batch) * fx.Int64(sq) + fx.Int64(q_row)) * num_heads
            + fx.Int64(head)
        ) * D
        if q_ok:
            for dt in range_constexpr(D_TILES):
                acc = Vec(results[2 + dt])
                for i in range_constexpr(ACC // 4):
                    vec = Vec.from_elements(
                        [acc[i * 4 + j] for j in range_constexpr(4)], fx.Float32
                    )
                    out = (vec * inv4).to(elem)
                    col = h * 4 + acc_row(i * 4) + D_OFFS[dt]
                    if const_expr(dt * M != D_OFFS[dt]):
                        # The final V read overlaps the previous MFMA.
                        # Each output vector still has exactly one writer.
                        if col >= dt * M:
                            gstore(o_base, o_off + fx.Int64(col), out)
                    else:
                        gstore(o_base, o_off + fx.Int64(col), out)
            if const_expr(has_lse):  # noqa: SIM102 - separate static and per-lane tests
                if h == 0:
                    lse = fx.Float32(
                        l_pos.select(
                            (
                                m_fin
                                + fx.log2(
                                    fx.Float32(l_pos.select(l_sum, fx.Float32(1.0)))
                                )
                            )
                            * fx.Float32(LN2),
                            neg_inf,
                        )
                    )
                    gstore(
                        lse_base,
                        row,
                        Vec.from_elements([lse], fx.Float32),
                        fx.Float32,
                    )

    @flyc.jit
    def launch(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        O: fx.Pointer,
        Lse: fx.Pointer,
        Seed: fx.Pointer,
        Rand: fx.Pointer,
        sq: fx.Int32,
        sk: fx.Int32,
        q_s_batch: fx.Int32,
        k_s_batch: fx.Int32,
        v_s_batch: fx.Int32,
        q_s_tok: fx.Int32,
        q_s_head: fx.Int32,
        k_s_tok: fx.Int32,
        k_s_head: fx.Int32,
        v_s_tok: fx.Int32,
        v_s_head: fx.Int32,
        num_q_tiles: fx.Int32,
        batch: fx.Int32,
        stream: fx.Stream,
    ):
        grid = (num_heads, fx.Int64(num_q_tiles), fx.Int64(batch))
        dense_fwd_kernel(
            Q,
            K,
            V,
            O,
            Lse,
            Seed,
            Rand,
            sq,
            sk,
            q_s_batch,
            k_s_batch,
            v_s_batch,
            q_s_tok,
            q_s_head,
            k_s_tok,
            k_s_head,
            v_s_tok,
            v_s_head,
            num_q_tiles,
        ).launch(
            grid=grid,
            block=(THREADS, 1, 1),
            stream=stream,
        )

    return launch
