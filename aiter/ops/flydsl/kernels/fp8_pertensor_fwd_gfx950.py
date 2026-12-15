# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL fp8 flash-attention forward with per-tensor descales for gfx950.

It serves the calls of ``flash_attn_varlen_fp8_pertensor_func`` and
``flash_attn_fp8_pertensor_func`` that the ASM v3 kernels do not take and that
ran on the CK ``fp8bf16`` kernels, with the same arithmetic as CK:

  * Q / K / V are e4m3fn, the output is bf16;
  * ``q_descale * k_descale`` scales the logits, ``v_descale`` scales the output;
  * the probabilities go to fp8 for the second GEMM.

Layouts: packed ``[total, heads, head_dim]`` with ``cu_seqlens`` (``uniform`` is
False), or batches of one length ``[batch, seqlen, heads, head_dim]``. Bottom-right
causal mask and sliding windows as CK applies them for each sequence, tanh logits
soft cap, a learned sink logit for each head, LSE (natural log).

This is the naive revision, a base to optimize from:

  * one workgroup is 4 waves, 64 query rows of one (batch, head); a wave owns 16 rows;
  * for each tile of 64 keys: copy the K and V rows to LDS, barrier;
  * S^T = K Q^T and O^T = V^T P^T with the 16x16x32 fp8 MFMA, so a lane holds the
    scores and the output of one query row (lane % 16) and the softmax state moves
    between lanes only for the row maximum and the row sum;
  * V stays row-major in LDS; a V^T operand is one ds_read_b64_tr_b8;
  * the grid is (head, q tile, batch) with the kv head fastest and the last q tile
    first: an XCD has few kv heads in its L2 and the longest workgroups start first;
  * online softmax in base 2, a mask test for each score, no software pipeline.
"""

import functools
import math

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, ptrtoint, range_constexpr
from flydsl.expr.typing import Vector as Vec

LOG2E = math.log2(math.e)
LN2 = math.log(2.0)
WAVE = 64
NUM_WAVES = 4
THREADS = NUM_WAVES * WAVE
BLOCK_M = NUM_WAVES * 16
BLOCK_N = 64
MFMA_K = 32  # v_mfma_f32_16x16x32_fp8_fp8: a lane feeds 8 bytes of A and of B
LDS_PAD = 8
VEC = 8  # bytes of one global K / V load
# P is at most 1. It goes to fp8 as P * 2^P_SHIFT (at most 256, the e4m3 maximum is
# 448), so a probability down to 2^-17 of the row maximum is not rounded to zero. The
# row sum has the same factor, which cancels in O / l.
P_SHIFT = 8


def _round_up(x, m):
    return (x + m - 1) // m * m


@functools.cache
def build_fp8_pertensor_fwd(
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    head_dim_v: int,
    softmax_scale: float,
    masked: bool,
    logits_soft_cap: float = 0.0,
    has_sink: bool = False,
    has_lse: bool = False,
    uniform: bool = False,
):
    """Launcher of the kernel for one configuration.

    ``softmax_scale`` does not include the descales. ``uniform`` selects the batched
    layout: each sequence has ``seqlen_q`` queries and ``seqlen_k`` keys and
    ``cu_seqlens`` are not read.
    """
    D = head_dim
    DV = head_dim_v
    GROUP = num_heads // num_kv_heads
    fp8 = fx.Float8E4M3FN
    QK_STEPS = list(range(0, D, MFMA_K))
    N_TILES = BLOCK_N // 16
    PV_STEPS = BLOCK_N // MFMA_K
    SUBS = MFMA_K // 16  # S^T sub-tiles that feed one PV MFMA
    DV_TILES = (DV + 15) // 16
    K_STRIDE = _round_up(D, MFMA_K) + LDS_PAD
    V_STRIDE = _round_up(DV, 16) + LDS_PAD
    SOFT_CAP = logits_soft_cap > 0.0

    @fx.struct
    class SharedStorage:
        k: fx.Array[fp8, BLOCK_N * K_STRIDE, 16]
        v: fx.Array[fp8, BLOCK_N * V_STRIDE, 16]

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def fp8_pertensor_fwd_kernel(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        O: fx.Pointer,
        Lse: fx.Pointer,
        CuQ: fx.Pointer,
        CuK: fx.Pointer,
        Sink: fx.Pointer,
        QDescale: fx.Pointer,
        KDescale: fx.Pointer,
        VDescale: fx.Pointer,
        q_s_batch: fx.Int32,
        q_s_tok: fx.Int32,
        q_s_head: fx.Int32,
        k_s_batch: fx.Int32,
        k_s_tok: fx.Int32,
        k_s_head: fx.Int32,
        v_s_batch: fx.Int32,
        v_s_tok: fx.Int32,
        v_s_head: fx.Int32,
        o_s_batch: fx.Int32,
        o_s_tok: fx.Int32,
        o_s_head: fx.Int32,
        lse_s_batch: fx.Int32,
        lse_s_head: fx.Int32,
        seqlen_q: fx.Int32,
        seqlen_k: fx.Int32,
        window_left: fx.Int32,
        window_right: fx.Int32,
        num_q_tiles: fx.Int32,
    ):
        def gptr(base, byte_off, ty, align):
            pt = fx.PointerType.get(
                ty.ir_type, address_space=fx.AddressSpace.Global, alignment=align
            )
            return fx.inttoptr(pt, base + byte_off)

        def gload(base, byte_off, n, ty, align=1):
            view = fx.make_view(gptr(base, byte_off, ty, align), fx.make_layout(n, 1))
            return Vec(view.load())

        def gstore(base, byte_off, vec, ty, align):
            view = fx.make_view(
                gptr(base, byte_off, ty, align), fx.make_layout(vec.numel, 1)
            )
            view.store(vec)

        def load_i32(base, idx):
            return gload(base, fx.Int64(idx) * fx.Int64(4), 1, fx.Int32, 4)[0]

        def load_f32(base, idx):
            return fx.Float32(
                gload(base, fx.Int64(idx) * fx.Int64(4), 1, fx.Float32, 4)[0]
            )

        def imin(a, b):
            return fx.Int32((a < b).select(a, b))

        def imax(a, b):
            return fx.Int32((a > b).select(a, b))

        q_base = fx.Int64(ptrtoint(Q))
        k_base = fx.Int64(ptrtoint(K))
        v_base = fx.Int64(ptrtoint(V))
        o_base = fx.Int64(ptrtoint(O))
        lse_base = fx.Int64(ptrtoint(Lse))
        cuq_base = fx.Int64(ptrtoint(CuQ))
        cuk_base = fx.Int64(ptrtoint(CuK))
        sink_base = fx.Int64(ptrtoint(Sink))

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        k_lds = lds.k.ptr
        v_lds = lds.v.ptr

        def lds_store(base, off, vec):
            fx.make_view(base + fx.Int32(off), fx.make_layout(vec.numel, 1)).store(vec)

        def lds_load(base, off, n):
            return Vec(fx.make_view(base + fx.Int32(off), fx.make_layout(n, 1)).load())

        mma_atom = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, MFMA_K, fp8))
        a_frag = fx.make_rmem_tensor(MFMA_K // 4, fp8)
        b_frag = fx.make_rmem_tensor(MFMA_K // 4, fp8)
        c_frag = fx.make_rmem_tensor(4, fx.Float32)

        def mfma(a, b, c):
            a_frag.store(Vec(a))
            b_frag.store(Vec(b))
            c_frag.store(Vec(c))
            fx.mma_atom_call(mma_atom, c_frag, a_frag, b_frag, c_frag)
            return Vec(c_frag.load())

        tr_atom = fx.make_copy_atom(fx.rocdl.cdna4.LDSReadTrans8_64b(), fp8)

        def lds_load_tr(base, off):
            frag = fx.make_rmem_tensor(8, fp8)
            view = fx.make_view(base + fx.Int32(off), fx.make_layout(8, 1))
            fx.copy(tr_atom, view, frag)
            return Vec(frag.load())

        zero8 = Vec.filled(1, 0, fx.Int64).bitcast(fp8)

        tid = fx.Int32(gpu.thread_idx.x)
        # Consecutive workgroups go round-robin to the 8 XCDs. The kv head steps
        # fastest in x, so one XCD keeps the K / V of few kv heads in its L2.
        head_pos = fx.Int32(gpu.block_idx.x)
        head = (head_pos % num_kv_heads) * GROUP + head_pos // num_kv_heads
        # Workgroups dispatch in x, y, z order: the last q tiles of a sequence (the
        # most keys with a causal mask) go first, the lightest ones last.
        q_tile = num_q_tiles - 1 - fx.Int32(gpu.block_idx.y)
        batch = fx.Int32(gpu.block_idx.z)
        kv_head = head // GROUP
        wave = tid // WAVE
        lane = tid % WAVE
        l16 = lane % 16
        g = lane // 16

        if const_expr(uniform):
            q_beg = fx.Int32(0)
            q_len = seqlen_q
            k_beg = fx.Int32(0)
            kv_len = seqlen_k
        else:
            q_beg = load_i32(cuq_base, batch)
            q_len = load_i32(cuq_base, batch + 1) - q_beg
            k_beg = load_i32(cuk_base, batch)
            kv_len = load_i32(cuk_base, batch + 1) - k_beg
        batch64 = fx.Int64(batch)
        head64 = fx.Int64(head)
        kv_head64 = fx.Int64(kv_head)

        q0 = q_tile * BLOCK_M
        q_row = q0 + wave * 16 + l16
        q_ok = q_row < q_len
        if q0 < q_len:
            # Clamped, so a row after the last one does not read after the last Q token.
            q_tok = q_beg + imin(q_row, q_len - 1)
            q_off = (
                batch64 * fx.Int64(q_s_batch)
                + fx.Int64(q_tok) * fx.Int64(q_s_tok)
                + head64 * fx.Int64(q_s_head)
            )
            # Head-dim bytes [o + g * 8, o + g * 8 + 8) of one MFMA step. A head dim that
            # is not a multiple of 32 leaves lanes of the last step after the row: they
            # feed zeros for Q and K.
            d_lane = [g * 8 + o for o in QK_STEPS]
            q_frag = []
            for ks in range_constexpr(len(QK_STEPS)):
                if const_expr(QK_STEPS[ks] + MFMA_K > D):
                    d_ok = d_lane[ks] < D
                    d_off = fx.Int32(d_ok.select(d_lane[ks], fx.Int32(0)))
                    q_frag.append(
                        d_ok.select(
                            gload(q_base, q_off + fx.Int64(d_off), 8, fp8), zero8
                        )
                    )
                else:
                    q_frag.append(gload(q_base, q_off + fx.Int64(d_lane[ks]), 8, fp8))

            # CK's bottom-right generic mask (block_masking.hpp) for this sequence: row
            # i sees keys [i + 1 - y, min(i + x, kv_len)). Causal is left < 0, right = 0.
            if const_expr(masked):
                left = fx.Int32((window_left >= 0).select(window_left, kv_len - 1))
                right = fx.Int32((window_right >= 0).select(window_right, q_len - 1))
                mx = 1 + right + kv_len - q_len
                my = 1 + left + q_len - kv_len
                x_start = q_row - my + 1
                x_end = imin(q_row + mx, kv_len)
                q_last = imin(q0 + BLOCK_M, q_len) - 1
                kv_hi = imax(imin(q_last + mx, kv_len), fx.Int32(0))
                kv_lo = imin(imax(q0 - my + 1, fx.Int32(0)), kv_hi)
            else:
                kv_hi = kv_len
                kv_lo = fx.Int32(0)
            tile_lo = kv_lo // BLOCK_N
            tile_hi = (kv_hi + BLOCK_N - 1) // BLOCK_N

            def load_tile(kv0, base, s_batch, s_tok, s_head, lds_ptr, dim, stride):
                # 8-byte chunks of the 64 rows, 256 for each pass of the workgroup.
                vecs_per_row = dim // VEC
                tile_vecs = BLOCK_N * vecs_per_row
                row_off = batch64 * fx.Int64(s_batch) + kv_head64 * fx.Int64(s_head)
                for i in range_constexpr((tile_vecs + THREADS - 1) // THREADS):
                    c = tid + i * THREADS
                    r = c // vecs_per_row
                    col = (c % vecs_per_row) * VEC
                    key = kv0 + r
                    key_ok = key < kv_len
                    if const_expr(tile_vecs % THREADS != 0):
                        key_ok = key_ok & (c < tile_vecs)
                    tok = fx.Int64(k_beg + fx.Int32(key_ok.select(key, fx.Int32(0))))
                    off = row_off + tok * fx.Int64(s_tok) + fx.Int64(col)
                    vec = key_ok.select(gload(base, off, VEC, fp8), zero8)
                    dst = r * stride + col
                    if const_expr(tile_vecs % THREADS != 0):
                        # A chunk after the tile goes to the padding of row 0.
                        dst = fx.Int32(
                            (c < tile_vecs).select(dst, fx.Int32(stride - VEC))
                        )
                    lds_store(lds_ptr, dst, vec)

            neg_inf = fx.Float32(float("-inf"))
            f_zero = fx.Float32(0.0)
            zero4 = Vec.filled(4, 0.0, fx.Float32)
            scale = (
                fx.Float32(softmax_scale)
                * load_f32(fx.Int64(ptrtoint(QDescale)), 0)
                * load_f32(fx.Int64(ptrtoint(KDescale)), 0)
            )
            c_scale = scale * fx.Float32(LOG2E)
            c_shift = fx.Float32(float(P_SHIFT))
            sh16 = fx.Int32(16)
            sh32 = fx.Int32(32)
            width = fx.Int32(WAVE)

            # A learned sink is one more logit in the softmax denominator, with no value:
            # the running maximum starts at it and l at exp(0) (in one lane of the 4 that
            # share a row). A -inf sink drops out at the first rescale.
            if const_expr(has_sink):
                m_init = load_f32(sink_base, head) * fx.Float32(LOG2E)
                l_init = fx.Float32((g == 0).select(fx.Float32(2.0**P_SHIFT), f_zero))
            else:
                m_init = neg_inf
                l_init = f_zero

            init = [m_init, l_init] + [zero4 for _ in range_constexpr(DV_TILES)]
            for t, state in range(tile_lo, tile_hi, fx.Int32(1), init=init):
                m_old = fx.Float32(state[0])
                l_old = fx.Float32(state[1])
                o_acc = [Vec(state[2 + i]) for i in range_constexpr(DV_TILES)]
                kv0 = fx.Int32(t) * BLOCK_N

                gpu.barrier()
                load_tile(kv0, k_base, k_s_batch, k_s_tok, k_s_head, k_lds, D, K_STRIDE)
                load_tile(
                    kv0, v_base, v_s_batch, v_s_tok, v_s_head, v_lds, DV, V_STRIDE
                )
                gpu.barrier()

                # S^T tile j = 2c + s: MFMA row a is key c * 32 + (a // 4) * 8 + s * 4 + a % 4,
                # so the lane holds keys kv0 + c * 32 + g * 8 + s * 4 + [0..3] of q_row and
                # the two tiles of one c give it 8 consecutive keys.
                k_row = (l16 // 4) * 8 + l16 % 4
                x = []
                for j in range_constexpr(N_TILES):
                    j_row = (j // SUBS) * MFMA_K + (j % SUBS) * 4
                    s = zero4
                    for ks in range_constexpr(len(QK_STEPS)):
                        k_a = lds_load(
                            k_lds, (k_row + j_row) * K_STRIDE + d_lane[ks], 8
                        )
                        if const_expr(QK_STEPS[ks] + MFMA_K > D):
                            k_a = (d_lane[ks] < D).select(k_a, zero8)
                        s = mfma(k_a, q_frag[ks], s)
                    for i in range_constexpr(4):
                        key = kv0 + g * 8 + (j_row + i)
                        if const_expr(SOFT_CAP):
                            z = fx.Float32(logits_soft_cap) * fx.tanh(
                                s[i] * (scale * fx.Float32(1.0 / logits_soft_cap))
                            )
                            xl = z * fx.Float32(LOG2E)
                        else:
                            xl = s[i] * c_scale
                        if const_expr(masked):
                            vis = (key >= x_start) & (key < x_end)
                        else:
                            vis = key < kv_len
                        x.append(fx.Float32(vis.select(xl, neg_inf)))

                row_max = x[0]
                for i in range_constexpr(len(x) - 1):
                    row_max = row_max.maximumf(x[i + 1])
                row_max = row_max.maximumf(row_max.shuffle_xor(sh16, width))
                row_max = row_max.maximumf(row_max.shuffle_xor(sh32, width))
                m_new = m_old.maximumf(row_max)
                m_use = fx.Float32((m_new == neg_inf).select(f_zero, m_new))
                alpha = fx.Float32(fx.exp2(m_old - m_use, fastmath="afn"))

                m_p = m_use - c_shift
                p = [fx.Float32(fx.exp2(xi - m_p, fastmath="afn")) for xi in x]
                l_new = l_old * alpha
                for pi in p:
                    l_new = l_new + pi
                alpha4 = Vec.from_elements([alpha], fx.Float32).broadcast_to(4)

                # PV step c: operand byte b of lane group g is key c * 32 + g * 8 + b, the
                # order of the S^T accumulators. ds_read_b64_tr_b8 gives V^T in this order:
                # in a group of 16 lanes, lane l16 addresses row l16 // 2, bytes
                # 8 * (l16 % 2) + [0..7], and receives byte l16 of the 8 rows.
                tr_off = (g * 8 + l16 // 2) * V_STRIDE + (l16 % 2) * 8
                p_b = [
                    Vec.from_elements(
                        p[c * SUBS * 4 : (c + 1) * SUBS * 4], fx.Float32
                    ).to(fp8)
                    for c in range_constexpr(PV_STEPS)
                ]
                for dt in range_constexpr(DV_TILES):
                    acc = o_acc[dt] * alpha4
                    for c in range_constexpr(PV_STEPS):
                        v_a = lds_load_tr(
                            v_lds, tr_off + c * MFMA_K * V_STRIDE + dt * 16
                        )
                        acc = mfma(v_a, p_b[c], acc)
                    o_acc[dt] = acc

                results = yield [m_new, l_new] + o_acc

            m_fin = fx.Float32(results[0])
            l_sum = fx.Float32(results[1])
            l_sum = l_sum + l_sum.shuffle_xor(sh16, width)
            l_sum = l_sum + l_sum.shuffle_xor(sh32, width)
            l_pos = l_sum > f_zero
            v_descale = load_f32(fx.Int64(ptrtoint(VDescale)), 0)
            inv = fx.Float32(l_pos.select(v_descale / l_sum, f_zero))
            inv4 = Vec.from_elements([inv], fx.Float32).broadcast_to(4)

            o_off = (
                batch64 * fx.Int64(o_s_batch)
                + fx.Int64(q_beg + q_row) * fx.Int64(o_s_tok)
                + head64 * fx.Int64(o_s_head)
            )
            if q_ok:
                for dt in range_constexpr(DV_TILES):
                    out = (Vec(results[2 + dt]) * inv4).to(fx.BFloat16)
                    d_o = g * 4 + dt * 16
                    if const_expr(dt * 16 + 16 > DV):
                        if d_o < DV:
                            gstore(
                                o_base,
                                (o_off + fx.Int64(d_o)) * fx.Int64(2),
                                out,
                                fx.BFloat16,
                                2,
                            )
                    else:
                        gstore(
                            o_base,
                            (o_off + fx.Int64(d_o)) * fx.Int64(2),
                            out,
                            fx.BFloat16,
                            2,
                        )
                if const_expr(has_lse):  # noqa: SIM102 - preserve DSL staging
                    if g == 0:
                        l_safe = fx.Float32(l_pos.select(l_sum, fx.Float32(1.0)))
                        lse = fx.Float32(
                            l_pos.select(
                                (m_fin + fx.log2(l_safe) - c_shift) * fx.Float32(LN2),
                                neg_inf,
                            )
                        )
                        lse_off = (
                            batch64 * fx.Int64(lse_s_batch)
                            + head64 * fx.Int64(lse_s_head)
                            + fx.Int64(q_beg + q_row)
                        )
                        gstore(
                            lse_base,
                            lse_off * fx.Int64(4),
                            Vec.from_elements([lse], fx.Float32),
                            fx.Float32,
                            4,
                        )

    @flyc.jit
    def launch(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        O: fx.Pointer,
        Lse: fx.Pointer,
        CuQ: fx.Pointer,
        CuK: fx.Pointer,
        Sink: fx.Pointer,
        QDescale: fx.Pointer,
        KDescale: fx.Pointer,
        VDescale: fx.Pointer,
        q_s_batch: fx.Int32,
        q_s_tok: fx.Int32,
        q_s_head: fx.Int32,
        k_s_batch: fx.Int32,
        k_s_tok: fx.Int32,
        k_s_head: fx.Int32,
        v_s_batch: fx.Int32,
        v_s_tok: fx.Int32,
        v_s_head: fx.Int32,
        o_s_batch: fx.Int32,
        o_s_tok: fx.Int32,
        o_s_head: fx.Int32,
        lse_s_batch: fx.Int32,
        lse_s_head: fx.Int32,
        seqlen_q: fx.Int32,
        seqlen_k: fx.Int32,
        window_left: fx.Int32,
        window_right: fx.Int32,
        num_q_tiles: fx.Int32,
        batch: fx.Int32,
        stream: fx.Stream,
    ):
        fp8_pertensor_fwd_kernel(
            Q,
            K,
            V,
            O,
            Lse,
            CuQ,
            CuK,
            Sink,
            QDescale,
            KDescale,
            VDescale,
            q_s_batch,
            q_s_tok,
            q_s_head,
            k_s_batch,
            k_s_tok,
            k_s_head,
            v_s_batch,
            v_s_tok,
            v_s_head,
            o_s_batch,
            o_s_tok,
            o_s_head,
            lse_s_batch,
            lse_s_head,
            seqlen_q,
            seqlen_k,
            window_left,
            window_right,
            num_q_tiles,
        ).launch(
            grid=(num_heads, fx.Int64(num_q_tiles), fx.Int64(batch)),
            block=(THREADS, 1, 1),
            stream=stream,
        )

    return launch
