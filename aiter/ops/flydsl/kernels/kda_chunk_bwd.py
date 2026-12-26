# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL kernels of the KDA chunk backward (K = V = 128, chunk 64, no GVA).

The stages of the FLA-style chunked KDA backward (``chunk_kda_bwd`` in
flash-linear-attention):

* ``dav``: ``dAqk = tril(do @ v_new^T) * scale``, ``dv = tril(Aqk)^T @ do``.
* ``dhu``: reverse-time state gradient ``dh`` per chunk, ``dh0`` and
  ``dv2 = dv + kg @ dh``.
* ``wy_dqkg``: inter-chunk ``dq``/``dk``/``dg``, the WY gradients
  ``dv``/``dbeta`` and ``dAkk``.
* ``intra``: intra-chunk ``dq``/``dk``/``dg``/``dbeta``; optionally the l2norm
  backward of q/k and the beta-sigmoid backward.
* ``gate_cumsum``: reverse chunk cumsum of ``dg``; optionally the gate
  activation backward with per-program ``dA_log`` / ``dt_bias`` partials.

Every program owns one 64-token chunk of one head (``dhu``: one 32-column V
block of one state) with 256 threads. Operand tiles are staged in LDS and the
contractions run as fp32 FMAs: thread ``tid`` owns row ``tid // 4`` and the
columns ``tid % 4 + 4 * e`` of each ``[64, *]`` output, so a row reduction is
two lane shuffles. The LDS budget (up to ~147 KB in ``wy_dqkg``) needs gfx950.

Layouts are token-major ``[B, T, H, *]`` throughout, except ``h`` (the FlyDSL
K5 snapshot, ``[B, NT, H, V, K]``) and ``v_new`` (head-major ``[B, H, T, V]``),
which are read as the K5 kernel writes them; ``dh`` is ``[B, NT, H, K, V]``.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.expr import const_expr, gpu, ptrtoint, range_constexpr
from flydsl.expr.typing import T as T_

BT = 64
K = 128
V = 128
BV = 32
NUM_THREADS = 256
_LOG2E = 1.4426950408889634
_EXTENT = 1 << 30


def _num(dtype: torch.dtype):
    if dtype == torch.bfloat16:
        return fx.BFloat16
    if dtype == torch.float32:
        return fx.Float32
    raise ValueError(f"KDA FlyDSL backward: unsupported dtype {dtype}")


def _flat(tensor, base):
    """1-D element view of ``tensor`` starting at element ``base``."""
    it = fx.get_iter(fx.rocdl.make_buffer_tensor(tensor, max_size=True))
    if base is not None:
        it = fx.add_offset(it, base)
    return fx.Tensor(fx.make_view(it, fx.make_layout((_EXTENT, 1), (1, 1))))


def _lds(arr, n):
    return arr.view(fx.make_layout((n, 1), (1, 1)))


def _g_atom(num):
    if num is fx.BFloat16:
        return fx.make_copy_atom(fx.rocdl.BufferCopy16b(), fx.BFloat16)
    return fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Float32)


def _s_atom(num):
    return fx.make_copy_atom(fx.UniversalCopy(16 if num is fx.BFloat16 else 32), num)


def _rd(atom, view, i, num):
    frag = fx.make_rmem_tensor(1, num)
    fx.copy(atom, fx.slice(view, (i, None)), frag)
    val = frag.load()[0]
    return val if num is fx.Float32 else val.to(fx.Float32)


def _wr(atom, view, i, val, num):
    frag = fx.make_rmem_tensor(1, num)
    val = fx.Float32(val)
    if num is not fx.Float32:
        val = val.to(num)
    frag.store(fx.Vector.from_elements([val], dtype=num))
    fx.copy(atom, frag, fx.slice(view, (i, None)))


def ldg(view, i, num):
    return _rd(_g_atom(num), view, i, num)


def stg(view, i, val, num):
    _wr(_g_atom(num), view, i, val, num)


def lds_ld(view, i, num=fx.Float32):
    return _rd(_s_atom(num), view, i, num)


def lds_st(view, i, val, num=fx.Float32):
    _wr(_s_atom(num), view, i, val, num)


def _results(res, n):
    return [res] if n == 1 and not isinstance(res, (list, tuple)) else list(res)


def _zero():
    return fx.Float32(0.0)


def _sel(cond, a, b):
    return cond.select(a, b)


def _min(a, b):
    return (a < b).select(a, b)


def _exp2(x):
    return fx.exp2(x, fastmath="afn")


def _decay(x):
    """``exp2(x)`` of a log2 gate difference, which is <= 0 for every causal pair.

    Clamping keeps a masked or padded pair from overflowing to inf, which a
    zeroed operand would turn into NaN (0 * inf).
    """
    return _exp2(_min(x, fx.Float32(0.0)))


def _sigmoid(x):
    return fx.Float32(1.0) / (fx.Float32(1.0) + _exp2(-x * _LOG2E))


def _row_sum(x, lanes=4):
    """Sum over the ``lanes`` adjacent lanes (a power of two) that share a row."""
    sh = 1
    while sh < lanes:
        x = x + x.shuffle_xor(fx.Int32(sh), fx.Int32(64))
        sh *= 2
    return x


def _load_tile(view, ld_stride, lds_view, rows, cols, nvalid, tid, num, lds_num):
    """Stage a ``[rows, cols]`` token tile into LDS, zeroing rows ``>= nvalid``."""
    for e in range_constexpr(rows * cols // NUM_THREADS):
        i = tid + e * NUM_THREADS
        t = i // cols
        c = i % cols
        ok = t < nvalid
        x = ldg(view, _sel(ok, t, 0) * ld_stride + c, num)
        lds_st(lds_view, i, _sel(ok, x, _zero()), lds_num)


def ldi(view, i):
    frag = fx.make_rmem_tensor(1, fx.Int32)
    atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Int32)
    fx.copy(atom, fx.slice(view, (i, None)), frag)
    return frag.load()[0]


def _chunk(i_t, T):
    t0 = i_t * BT
    return t0, _min(T - t0, fx.Int32(BT))


def _chunk_pos(i_t, T, cu, ci, varlen):
    """Start ``pos`` of program chunk ``i_t`` within its batch row and its valid rows.

    Dense: chunk ``i_t`` of a length-``T`` row. Varlen (``B = 1``): ``ci`` is
    ``chunk_indices`` (``[NT, 2]`` int32 ``(sequence, chunk)``), ``cu`` the int32
    ``cu_seqlens``; the chunk stops at its sequence's end.
    """
    if const_expr(varlen):
        ci_v = _flat(ci, None)
        cu_v = _flat(cu, None)
        i_n = ldi(ci_v, i_t * 2)
        t0 = ldi(ci_v, i_t * 2 + 1) * BT
        bos = ldi(cu_v, i_n)
        eos = ldi(cu_v, i_n + 1)
        return bos + t0, _min(eos - bos - t0, fx.Int32(BT))
    return _chunk(i_t, T)


def _real_chunks(ci, NT):
    """Real chunk count of a bounded (captured) varlen schedule: ``ci`` then
    has ``NT + 1`` rows, the bound's entries and one holding that count."""
    return ldi(_flat(ci, None), NT * 2)


# ---------------------------------------------------------------------------
# dav
# ---------------------------------------------------------------------------
@functools.cache
def compile_dav(
    H: int, v_dtype: torch.dtype, a_dtype: torch.dtype, varlen: bool = False
):
    VN = _num(v_dtype)
    AN = _num(a_dtype)

    @fx.struct
    class Smem:
        do: fx.Array[fx.Float32, BT * V, 16]
        vn: fx.Array[fx.Float32, BT * V, 16]
        a: fx.Array[fx.Float32, BT * BT, 16]

    @flyc.kernel(name="kda_bwd_dav_flydsl")
    def kernel(
        vnew: fx.Tensor,
        A: fx.Tensor,
        do: fx.Tensor,
        dA: fx.Tensor,
        dv: fx.Tensor,
        cu: fx.Tensor,
        ci: fx.Tensor,
        T: fx.Int32,
        scale: fx.Float32,
    ):
        i_t = fx.block_idx.x
        i_bh = fx.block_idx.y
        b = i_bh // H
        h = i_bh % H
        tid = fx.thread_idx.x
        r = tid // 4
        seg = tid % 4
        t0, nvalid = _chunk_pos(i_t, T, cu, ci, varlen)
        tok = fx.Int64(b * T + t0)
        do_v = _flat(do, (tok * H + fx.Int64(h)) * V)
        dv_v = _flat(dv, (tok * H + fx.Int64(h)) * V)
        vn_v = _flat(vnew, (fx.Int64(i_bh) * fx.Int64(T) + fx.Int64(t0)) * V)
        a_v = _flat(A, (tok * H + fx.Int64(h)) * BT)
        da_v = _flat(dA, (tok * H + fx.Int64(h)) * BT)

        lds = fx.SharedAllocator().allocate(Smem).peek()
        s_do = _lds(lds.do, BT * V)
        s_vn = _lds(lds.vn, BT * V)
        s_a = _lds(lds.a, BT * BT)
        _load_tile(do_v, H * V, s_do, BT, V, nvalid, tid, VN, fx.Float32)
        _load_tile(vn_v, V, s_vn, BT, V, nvalid, tid, VN, fx.Float32)
        _load_tile(a_v, H * BT, s_a, BT, BT, nvalid, tid, AN, fx.Float32)
        gpu.barrier()

        # dA[r, j] = scale * sum_v do[r, v] v_new[j, v], j <= r
        for c, st in range(0, V, 1, init=[_zero()] * 16):
            cc = fx.Int32(c)
            d = lds_ld(s_do, r * V + cc)
            acc = [
                st[e] + d * lds_ld(s_vn, (seg + 4 * e) * V + cc)
                for e in range_constexpr(16)
            ]
            res = yield acc
        acc_da = _results(res, 16)
        # dv[r, v] = sum_{t >= r} A[t, r] do[t, v]
        for t, st in range(0, BT, 1, init=[_zero()] * 32):
            tt = fx.Int32(t)
            a = _sel(tt >= r, lds_ld(s_a, tt * BT + r), _zero())
            acc = [
                st[e] + a * lds_ld(s_do, tt * V + seg + 4 * e)
                for e in range_constexpr(32)
            ]
            res = yield acc
        acc_dv = _results(res, 32)
        if r < nvalid:
            for e in range_constexpr(16):
                j = seg + 4 * e
                stg(
                    da_v,
                    r * (H * BT) + j,
                    _sel(j <= r, acc_da[e] * scale, _zero()),
                    fx.Float32,
                )
            for e in range_constexpr(32):
                stg(dv_v, r * (H * V) + seg + 4 * e, acc_dv[e], VN)

    @flyc.jit
    def launch(
        vnew: fx.Tensor,
        A: fx.Tensor,
        do: fx.Tensor,
        dA: fx.Tensor,
        dv: fx.Tensor,
        cu: fx.Tensor,
        ci: fx.Tensor,
        T: fx.Int32,
        scale: fx.Float32,
        NT: fx.Int32,
        NBH: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(vnew, A, do, dA, dv, cu, ci, T, scale).launch(
            grid=(NT, NBH, 1), block=(NUM_THREADS, 1, 1), stream=stream
        )

    return launch


# ---------------------------------------------------------------------------
# dhu
# ---------------------------------------------------------------------------
@functools.cache
def compile_dhu(
    H: int,
    k_dtype: torch.dtype,
    v_dtype: torch.dtype,
    use_initial_state: bool,
    use_final_state_gradient: bool,
    transpose_state: bool,
    varlen: bool = False,
):
    KN = _num(k_dtype)
    VN = _num(v_dtype)
    NE = BV * K // NUM_THREADS  # 16 state cells per thread

    @fx.struct
    class Smem:
        kg: fx.Array[fx.Float32, BT * K, 16]
        qg: fx.Array[fx.Float32, BT * K, 16]
        w: fx.Array[fx.Float32, BT * K, 16]
        dh: fx.Array[fx.Float32, K * BV, 16]
        do: fx.Array[fx.Float32, BT * BV, 16]
        dv: fx.Array[fx.Float32, BT * BV, 16]
        dv2: fx.Array[fx.Float32, BT * BV, 16]
        gl: fx.Array[fx.Float32, K, 16]

    @flyc.kernel(name="kda_bwd_dhu_flydsl")
    def kernel(
        qg: fx.Tensor,
        kg: fx.Tensor,
        w: fx.Tensor,
        g: fx.Tensor,
        do: fx.Tensor,
        dv: fx.Tensor,
        dht: fx.Tensor,
        dh: fx.Tensor,
        dh0: fx.Tensor,
        dv2: fx.Tensor,
        cu: fx.Tensor,
        co: fx.Tensor,
        T: fx.Int32,
        scale: fx.Float32,
    ):
        i_v = fx.block_idx.x
        i_bh = fx.block_idx.y
        b = i_bh // H
        h = i_bh % H
        tid = fx.thread_idx.x
        kr = tid // 2  # state row (K)
        sc = tid % 2
        r = tid // 4  # chunk row for dv2
        seg = tid % 4
        # Varlen (B = 1): state i_bh is sequence b's, which spans tokens
        # [bos, eos) and global chunks from chunk_offsets[b].
        if const_expr(varlen):
            cu_v = _flat(cu, None)
            bos = ldi(cu_v, b)
            T_loc = ldi(cu_v, b + 1) - bos
            boh = ldi(_flat(co, None), b)
            row0 = bos
        else:
            T_loc = T
            boh = b * ((T + (BT - 1)) // BT)
            row0 = b * T
        NT = (T_loc + (BT - 1)) // BT
        v0 = i_v * BV

        lds = fx.SharedAllocator().allocate(Smem).peek()
        s_kg = _lds(lds.kg, BT * K)
        s_qg = _lds(lds.qg, BT * K)
        s_w = _lds(lds.w, BT * K)
        s_dh = _lds(lds.dh, K * BV)
        s_do = _lds(lds.do, BT * BV)
        s_dv = _lds(lds.dv, BT * BV)
        s_dv2 = _lds(lds.dv2, BT * BV)
        s_gl = _lds(lds.gl, K)

        state_v = _flat(dht, fx.Int64(i_bh) * (K * V))
        h0_v = _flat(dh0, fx.Int64(i_bh) * (K * V))

        def state_idx(kk, vv):
            return vv * K + kk if transpose_state else kk * V + vv

        init = []
        for e in range_constexpr(NE):
            if const_expr(use_final_state_gradient):
                init.append(ldg(state_v, state_idx(kr, v0 + sc + 2 * e), fx.Float32))
            else:
                init.append(_zero())

        for i, st in range(0, NT, 1, init=init):
            it = NT - 1 - fx.Int32(i)
            t0, nvalid = _chunk(it, T_loc)
            tok = fx.Int64(row0 + t0)
            hk = (tok * H + fx.Int64(h)) * K
            hv = (tok * H + fx.Int64(h)) * V
            gpu.barrier()
            dh_v = _flat(dh, ((fx.Int64(boh + it)) * H + fx.Int64(h)) * (K * V))
            for e in range_constexpr(NE):
                c = sc + 2 * e
                stg(dh_v, kr * V + v0 + c, st[e], KN)
                lds_st(s_dh, kr * BV + c, st[e])
            _load_tile(_flat(kg, hk), H * K, s_kg, BT, K, nvalid, tid, KN, fx.Float32)
            _load_tile(_flat(qg, hk), H * K, s_qg, BT, K, nvalid, tid, KN, fx.Float32)
            _load_tile(_flat(w, hk), H * K, s_w, BT, K, nvalid, tid, KN, fx.Float32)
            _load_tile(
                _flat(do, hv + fx.Int64(v0)),
                H * V,
                s_do,
                BT,
                BV,
                nvalid,
                tid,
                VN,
                fx.Float32,
            )
            _load_tile(
                _flat(dv, hv + fx.Int64(v0)),
                H * V,
                s_dv,
                BT,
                BV,
                nvalid,
                tid,
                VN,
                fx.Float32,
            )
            if tid < K:
                gl = ldg(_flat(g, hk), (nvalid - 1) * (H * K) + tid, fx.Float32)
                lds_st(s_gl, tid, gl)
            gpu.barrier()

            # dv2 = dv + kg @ dh
            for kk, st2 in range(0, K, 1, init=[_zero()] * 8):
                kq = fx.Int32(kk)
                a = lds_ld(s_kg, r * K + kq)
                acc = [
                    st2[e] + a * lds_ld(s_dh, kq * BV + seg + 4 * e)
                    for e in range_constexpr(8)
                ]
                res2 = yield acc
            acc2 = _results(res2, 8)
            dv2_v = _flat(dv2, hv + fx.Int64(v0))
            for e in range_constexpr(8):
                c = seg + 4 * e
                val = acc2[e] + lds_ld(s_dv, r * BV + c)
                lds_st(s_dv2, r * BV + c, val)
                if r < nvalid:
                    stg(dv2_v, r * (H * V) + c, val, VN)
            gpu.barrier()

            # dh = dh * exp2(g_last) + scale * qg^T do - w^T dv2
            decay = _decay(lds_ld(s_gl, kr))
            for t, st3 in range(0, BT, 1, init=[_zero()] * NE):
                tt = fx.Int32(t)
                q_ = lds_ld(s_qg, tt * K + kr) * scale
                w_ = lds_ld(s_w, tt * K + kr)
                acc = [
                    st3[e]
                    + q_ * lds_ld(s_do, tt * BV + sc + 2 * e)
                    - w_ * lds_ld(s_dv2, tt * BV + sc + 2 * e)
                    for e in range_constexpr(NE)
                ]
                res3 = yield acc
            acc3 = _results(res3, NE)
            res = yield [st[e] * decay + acc3[e] for e in range_constexpr(NE)]
        final = _results(res, NE)
        if const_expr(use_initial_state):
            for e in range_constexpr(NE):
                stg(h0_v, state_idx(kr, v0 + sc + 2 * e), final[e], fx.Float32)

    @flyc.jit
    def launch(
        qg: fx.Tensor,
        kg: fx.Tensor,
        w: fx.Tensor,
        g: fx.Tensor,
        do: fx.Tensor,
        dv: fx.Tensor,
        dht: fx.Tensor,
        dh: fx.Tensor,
        dh0: fx.Tensor,
        dv2: fx.Tensor,
        cu: fx.Tensor,
        co: fx.Tensor,
        T: fx.Int32,
        scale: fx.Float32,
        NBH: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(qg, kg, w, g, do, dv, dht, dh, dh0, dv2, cu, co, T, scale).launch(
            grid=(V // BV, NBH, 1), block=(NUM_THREADS, 1, 1), stream=stream
        )

    return launch


# ---------------------------------------------------------------------------
# wy_dqkg
# ---------------------------------------------------------------------------
@functools.cache
def compile_wy_dqkg(
    H: int,
    k_dtype: torch.dtype,
    v_dtype: torch.dtype,
    beta_dtype: torch.dtype,
    a_dtype: torch.dtype,
    h_dtype: torch.dtype,
    varlen: bool = False,
):
    KN = _num(k_dtype)
    VN = _num(v_dtype)
    BN = _num(beta_dtype)
    AN = _num(a_dtype)
    HN = _num(h_dtype)

    @fx.struct
    class Smem:
        h: fx.Array[fx.BFloat16, K * V, 16]  # h[k][v], later kg[t][k]
        dh: fx.Array[fx.BFloat16, K * V, 16]  # dh[k][v], later dw[t][k]
        do: fx.Array[fx.BFloat16, BT * V, 16]
        vn: fx.Array[fx.BFloat16, BT * V, 16]  # v_new, later v
        dv: fx.Array[fx.BFloat16, BT * V, 16]
        a: fx.Array[fx.Float32, BT * BT, 16]
        m: fx.Array[fx.Float32, BT * BT, 16]
        beta: fx.Array[fx.Float32, BT, 16]
        dgk: fx.Array[fx.Float32, K, 16]
        col: fx.Array[fx.Float32, 4 * K, 16]

    BF = fx.BFloat16

    @flyc.kernel(name="kda_bwd_wy_dqkg_flydsl")
    def kernel(
        q: fx.Tensor,
        k: fx.Tensor,
        v: fx.Tensor,
        vnew: fx.Tensor,
        g: fx.Tensor,
        beta: fx.Tensor,
        A: fx.Tensor,
        hs: fx.Tensor,
        do: fx.Tensor,
        dh: fx.Tensor,
        dv: fx.Tensor,
        dq: fx.Tensor,
        dk: fx.Tensor,
        dv_out: fx.Tensor,
        dg: fx.Tensor,
        db: fx.Tensor,
        dA: fx.Tensor,
        cu: fx.Tensor,
        ci: fx.Tensor,
        T: fx.Int32,
        scale: fx.Float32,
    ):
        i_t = fx.block_idx.x
        i_bh = fx.block_idx.y
        b = i_bh // H
        h = i_bh % H
        tid = fx.thread_idx.x
        r = tid // 4
        seg = tid % 4
        lane = tid % 64
        wave = tid // 64
        t0, nvalid = _chunk_pos(i_t, T, cu, ci, varlen)
        last = nvalid - 1
        rv = r < nvalid
        tok = fx.Int64(b * T + t0)
        hk = (tok * H + fx.Int64(h)) * K
        hv = (tok * H + fx.Int64(h)) * V
        # Global chunk of this program: chunk_indices enumerates them in order.
        if const_expr(varlen):
            i_c = i_t
        else:
            i_c = b * ((T + (BT - 1)) // BT) + i_t
        state = (fx.Int64(i_c) * H + fx.Int64(h)) * (K * V)

        lds = fx.SharedAllocator().allocate(Smem).peek()
        s_h = _lds(lds.h, K * V)
        s_dh = _lds(lds.dh, K * V)
        s_do = _lds(lds.do, BT * V)
        s_vn = _lds(lds.vn, BT * V)
        s_dv = _lds(lds.dv, BT * V)
        s_a = _lds(lds.a, BT * BT)
        s_m = _lds(lds.m, BT * BT)
        s_beta = _lds(lds.beta, BT)
        s_dgk = _lds(lds.dgk, K)
        s_col = _lds(lds.col, 4 * K)

        # h is the K5 snapshot [V][K]; dh is [K][V].
        h_v = _flat(hs, state)
        dh_v = _flat(dh, state)
        for e in range_constexpr(K * V // NUM_THREADS):
            i = tid + e * NUM_THREADS
            kk = i // V
            vv = i % V
            lds_st(s_h, i, ldg(h_v, vv * K + kk, HN), BF)
            lds_st(s_dh, i, ldg(dh_v, i, HN), BF)
        _load_tile(_flat(do, hv), H * V, s_do, BT, V, nvalid, tid, VN, BF)
        _load_tile(
            _flat(vnew, (fx.Int64(i_bh) * fx.Int64(T) + fx.Int64(t0)) * V),
            V,
            s_vn,
            BT,
            V,
            nvalid,
            tid,
            VN,
            BF,
        )
        _load_tile(_flat(dv, hv), H * V, s_dv, BT, V, nvalid, tid, VN, BF)
        a_off = (tok * H + fx.Int64(h)) * BT
        # Akk is lower triangular; its upper triangle is not guaranteed written.
        a_v = _flat(A, a_off)
        for e in range_constexpr(BT * BT // NUM_THREADS):
            i = tid + e * NUM_THREADS
            t = i // BT
            sc_ = i % BT
            ok = (t < nvalid) & (sc_ <= t)
            x = _sel(ok, ldg(a_v, _sel(t < nvalid, t, 0) * (H * BT) + sc_, AN), _zero())
            lds_st(s_a, i, x)
        beta_v = _flat(beta, tok * H + fx.Int64(h))
        if tid < BT:
            bb = ldg(beta_v, _sel(tid < nvalid, tid, 0) * H, BN)
            lds_st(s_beta, tid, _sel(tid < nvalid, bb, _zero()))
        gpu.barrier()

        # dgk[k] = sum_v h[k, v] dh[k, v]
        if tid < K:
            for vv, st in range(0, V, 1, init=[_zero()]):
                vq = fx.Int32(vv)
                res = yield [
                    st[0]
                    + lds_ld(s_h, tid * V + vq, BF) * lds_ld(s_dh, tid * V + vq, BF)
                ]
            lds_st(s_dgk, tid, _results(res, 1)[0])

        # dq = do h^T, dk = v_new dh^T, dw = dv h^T  (per row r, columns k_e)
        for vv, st in range(0, V, 1, init=[_zero()] * 96):
            vq = fx.Int32(vv)
            d_o = lds_ld(s_do, r * V + vq, BF)
            d_n = lds_ld(s_vn, r * V + vq, BF)
            d_v = lds_ld(s_dv, r * V + vq, BF)
            acc = []
            for e in range_constexpr(32):
                kk = seg + 4 * e
                hh = lds_ld(s_h, kk * V + vq, BF)
                acc.append(st[e] + d_o * hh)
            for e in range_constexpr(32):
                kk = seg + 4 * e
                acc.append(st[32 + e] + d_n * lds_ld(s_dh, kk * V + vq, BF))
            for e in range_constexpr(32):
                kk = seg + 4 * e
                acc.append(st[64 + e] + d_v * lds_ld(s_h, kk * V + vq, BF))
            res = yield acc
        acc = _results(res, 96)
        b_dq, b_dk, b_dw = acc[:32], acc[32:64], acc[64:]
        gpu.barrier()

        # v replaces v_new in LDS.
        _load_tile(_flat(v, hv), H * V, s_vn, BT, V, nvalid, tid, VN, BF)
        gpu.barrier()

        # dA = dv v^T ; dvb = A^T dv
        for vv, st in range(0, V, 1, init=[_zero()] * 16):
            vq = fx.Int32(vv)
            d_v = lds_ld(s_dv, r * V + vq, BF)
            res = yield [
                st[e] + d_v * lds_ld(s_vn, (seg + 4 * e) * V + vq, BF)
                for e in range_constexpr(16)
            ]
        b_da = _results(res, 16)
        for s, st in range(0, BT, 1, init=[_zero()] * 32):
            sq = fx.Int32(s)
            a = lds_ld(s_a, sq * BT + r)
            res = yield [
                st[e] + a * lds_ld(s_dv, sq * V + seg + 4 * e, BF)
                for e in range_constexpr(32)
            ]
        dvb = _results(res, 32)
        beta_r = lds_ld(s_beta, r)
        dvo_v = _flat(dv_out, hv)
        db_r = _zero()
        for e in range_constexpr(32):
            c = seg + 4 * e
            db_r = db_r + dvb[e] * lds_ld(s_vn, r * V + c, BF)
            if rv:
                stg(dvo_v, r * (H * V) + c, dvb[e] * beta_r, VN)

        q_v = _flat(q, hk)
        k_v = _flat(k, hk)
        g_v = _flat(g, hk)
        rc = _sel(rv, r, 0)
        gexp = []
        kg_r = []
        k_r = []
        gn = []
        for e in range_constexpr(32):
            kk = seg + 4 * e
            gg = ldg(g_v, rc * (H * K) + kk, fx.Float32)
            gl = ldg(g_v, last * (H * K) + kk, fx.Float32)
            kx = _sel(rv, ldg(k_v, rc * (H * K) + kk, KN), _zero())
            ge = _decay(gg)
            gexp.append(ge)
            gn.append(gl)
            k_r.append(kx)
            kg_r.append(kx * ge)
            b_dq[e] = b_dq[e] * ge * scale
            b_dk[e] = _sel(rv, b_dk[e] * _decay(gl - gg), _zero())
            b_dw[e] = -b_dw[e]
        gpu.barrier()
        for e in range_constexpr(32):
            kk = seg + 4 * e
            lds_st(s_h, r * K + kk, kg_r[e], BF)
            lds_st(s_dh, r * K + kk, b_dw[e], BF)
        gpu.barrier()

        # dA += dw kg^T ; dkgb = A^T dw
        for kk, st in range(0, K, 1, init=b_da):
            kq = fx.Int32(kk)
            w_ = lds_ld(s_dh, r * K + kq, BF)
            res = yield [
                st[e] + w_ * lds_ld(s_h, (seg + 4 * e) * K + kq, BF)
                for e in range_constexpr(16)
            ]
        b_da = _results(res, 16)
        for s, st in range(0, BT, 1, init=[_zero()] * 32):
            sq = fx.Int32(s)
            a = lds_ld(s_a, sq * BT + r)
            res = yield [
                st[e] + a * lds_ld(s_dh, sq * K + seg + 4 * e, BF)
                for e in range_constexpr(32)
            ]
        dkgb = _results(res, 32)

        kdk = []
        for e in range_constexpr(32):
            db_r = db_r + dkgb[e] * kg_r[e]
            kdk.append(k_r[e] * b_dk[e])
        # Column sums of k * dk: lanes sharing seg in a wave, then the 4 waves.
        for e in range_constexpr(32):
            x = kdk[e]
            for sh in (4, 8, 16, 32):
                x = x + x.shuffle_xor(fx.Int32(sh), fx.Int32(64))
            if lane < 4:
                lds_st(s_col, wave * K + seg + 4 * e, x)
        gpu.barrier()

        dq_v = _flat(dq, hk)
        dk_v = _flat(dk, hk)
        dg_v = _flat(dg, hk)
        is_last = r == last
        for e in range_constexpr(32):
            kk = seg + 4 * e
            col = (
                lds_ld(s_col, kk)
                + lds_ld(s_col, K + kk)
                + lds_ld(s_col, 2 * K + kk)
                + lds_ld(s_col, 3 * K + kk)
            )
            dgk = lds_ld(s_dgk, kk) * _decay(gn[e]) + col
            qx = _sel(rv, ldg(q_v, rc * (H * K) + kk, KN), _zero())
            dgv = (
                qx * b_dq[e]
                - kdk[e]
                + _sel(is_last, dgk, _zero())
                + kg_r[e] * dkgb[e] * beta_r
            )
            dkv = b_dk[e] + dkgb[e] * gexp[e] * beta_r
            if rv:
                stg(dq_v, r * (H * K) + kk, b_dq[e], fx.Float32)
                stg(dk_v, r * (H * K) + kk, dkv, fx.Float32)
                stg(dg_v, r * (H * K) + kk, dgv, fx.Float32)
        db_r = _row_sum(db_r)
        if rv & (seg == 0):
            stg(_flat(db, tok * H + fx.Int64(h)), r * H, db_r, fx.Float32)

        # dAkk = -mask(A^T (mask(dA * beta) A^T)), strictly lower.
        for e in range_constexpr(16):
            s = seg + 4 * e
            m_a = (s < r) & rv
            lds_st(s_m, r * BT + s, _sel(m_a, b_da[e] * lds_ld(s_beta, s), _zero()))
        gpu.barrier()
        for j, st in range(0, BT, 1, init=[_zero()] * 16):
            jq = fx.Int32(j)
            m_ = lds_ld(s_m, r * BT + jq)
            res = yield [
                st[e] + m_ * lds_ld(s_a, (seg + 4 * e) * BT + jq)
                for e in range_constexpr(16)
            ]
        m1 = _results(res, 16)
        gpu.barrier()
        for e in range_constexpr(16):
            lds_st(s_m, r * BT + seg + 4 * e, m1[e])
        gpu.barrier()
        for j, st in range(0, BT, 1, init=[_zero()] * 16):
            jq = fx.Int32(j)
            a = lds_ld(s_a, jq * BT + r)
            res = yield [
                st[e] + a * lds_ld(s_m, jq * BT + seg + 4 * e)
                for e in range_constexpr(16)
            ]
        m2 = _results(res, 16)
        da_v = _flat(dA, a_off)
        if rv:
            for e in range_constexpr(16):
                s = seg + 4 * e
                stg(da_v, r * (H * BT) + s, _sel(s < r, -m2[e], _zero()), fx.Float32)

    @flyc.jit
    def launch(
        q: fx.Tensor,
        k: fx.Tensor,
        v: fx.Tensor,
        vnew: fx.Tensor,
        g: fx.Tensor,
        beta: fx.Tensor,
        A: fx.Tensor,
        hs: fx.Tensor,
        do: fx.Tensor,
        dh: fx.Tensor,
        dv: fx.Tensor,
        dq: fx.Tensor,
        dk: fx.Tensor,
        dv_out: fx.Tensor,
        dg: fx.Tensor,
        db: fx.Tensor,
        dA: fx.Tensor,
        cu: fx.Tensor,
        ci: fx.Tensor,
        T: fx.Int32,
        scale: fx.Float32,
        NT: fx.Int32,
        NBH: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            q,
            k,
            v,
            vnew,
            g,
            beta,
            A,
            hs,
            do,
            dh,
            dv,
            dq,
            dk,
            dv_out,
            dg,
            db,
            dA,
            cu,
            ci,
            T,
            scale,
        ).launch(grid=(NT, NBH, 1), block=(NUM_THREADS, 1, 1), stream=stream)

    return launch


# ---------------------------------------------------------------------------
# intra
# ---------------------------------------------------------------------------
@functools.cache
def compile_intra(
    H: int,
    k_dtype: torch.dtype,
    beta_dtype: torch.dtype,
    raw_k_dtype: torch.dtype,
    raw_beta_dtype: torch.dtype,
    out_k_dtype: torch.dtype,
    out_beta_dtype: torch.dtype,
    l2norm_qk: bool,
    beta_sigmoid: bool,
    varlen: bool = False,
):
    KN = _num(k_dtype)
    BN = _num(beta_dtype)
    RKN = _num(raw_k_dtype)
    RBN = _num(raw_beta_dtype)
    OKN = _num(out_k_dtype)
    OBN = _num(out_beta_dtype)
    EPS = 1e-6

    @fx.struct
    class Smem:
        q: fx.Array[fx.Float32, BT * K, 16]
        k: fx.Array[fx.Float32, BT * K, 16]
        g: fx.Array[fx.Float32, BT * K, 16]
        aq: fx.Array[fx.Float32, BT * BT, 16]
        ak: fx.Array[fx.Float32, BT * BT, 16]
        beta: fx.Array[fx.Float32, BT, 16]

    def l2norm_bwd(x, dy):
        """``dx`` for ``y = x / sqrt(sum(x^2) + eps)`` along this thread's row."""
        ss = _zero()
        for e in range_constexpr(32):
            ss = ss + x[e] * x[e]
        rstd = fx.rsqrt(_row_sum(ss) + EPS)
        y = [x[e] * rstd for e in range_constexpr(32)]
        sdy = _zero()
        for e in range_constexpr(32):
            sdy = sdy + dy[e] * y[e]
        sdy = _row_sum(sdy)
        return [dy[e] * rstd - sdy * y[e] * rstd for e in range_constexpr(32)]

    @flyc.kernel(name="kda_bwd_intra_flydsl")
    def kernel(
        q: fx.Tensor,
        k: fx.Tensor,
        g: fx.Tensor,
        beta: fx.Tensor,
        dAqk: fx.Tensor,
        dAkk: fx.Tensor,
        dq: fx.Tensor,
        dk: fx.Tensor,
        dg: fx.Tensor,
        db: fx.Tensor,
        q_raw: fx.Tensor,
        k_raw: fx.Tensor,
        beta_raw: fx.Tensor,
        dq2: fx.Tensor,
        dk2: fx.Tensor,
        dg2: fx.Tensor,
        db2: fx.Tensor,
        cu: fx.Tensor,
        ci: fx.Tensor,
        T: fx.Int32,
    ):
        i_t = fx.block_idx.x
        i_bh = fx.block_idx.y
        b = i_bh // H
        h = i_bh % H
        tid = fx.thread_idx.x
        r = tid // 4
        seg = tid % 4
        t0, nvalid = _chunk_pos(i_t, T, cu, ci, varlen)
        rv = r < nvalid
        rc = _sel(rv, r, 0)
        tok = fx.Int64(b * T + t0)
        hk = (tok * H + fx.Int64(h)) * K
        hb = tok * H + fx.Int64(h)

        lds = fx.SharedAllocator().allocate(Smem).peek()
        s_q = _lds(lds.q, BT * K)
        s_k = _lds(lds.k, BT * K)
        s_g = _lds(lds.g, BT * K)
        s_aq = _lds(lds.aq, BT * BT)
        s_ak = _lds(lds.ak, BT * BT)
        s_b = _lds(lds.beta, BT)
        _load_tile(_flat(q, hk), H * K, s_q, BT, K, nvalid, tid, KN, fx.Float32)
        _load_tile(_flat(k, hk), H * K, s_k, BT, K, nvalid, tid, KN, fx.Float32)
        _load_tile(_flat(g, hk), H * K, s_g, BT, K, nvalid, tid, fx.Float32, fx.Float32)
        _load_tile(
            _flat(dAqk, hb * BT),
            H * BT,
            s_aq,
            BT,
            BT,
            nvalid,
            tid,
            fx.Float32,
            fx.Float32,
        )
        _load_tile(
            _flat(dAkk, hb * BT),
            H * BT,
            s_ak,
            BT,
            BT,
            nvalid,
            tid,
            fx.Float32,
            fx.Float32,
        )
        if tid < BT:
            bb = ldg(_flat(beta, hb), _sel(tid < nvalid, tid, 0) * H, BN)
            lds_st(s_b, tid, _sel(tid < nvalid, bb, _zero()))
        gpu.barrier()

        g_r = [lds_ld(s_g, r * K + seg + 4 * e) for e in range_constexpr(32)]

        # dq2 / dk2 = sum_{j <= r} dA[r, j] k[j] exp2(g[r] - g[j])
        for j, st in range(0, BT, 1, init=[_zero()] * 64):
            jq = fx.Int32(j)
            ok = (jq <= r) & (jq < nvalid)
            aq = _sel(ok, lds_ld(s_aq, r * BT + jq), _zero())
            ak = _sel(ok, lds_ld(s_ak, r * BT + jq), _zero())
            acc_q, acc_k = [], []
            for e in range_constexpr(32):
                kk = seg + 4 * e
                ex = _decay(_sel(ok, g_r[e] - lds_ld(s_g, jq * K + kk), _zero()))
                kx = lds_ld(s_k, jq * K + kk) * ex
                acc_q.append(st[e] + aq * kx)
                acc_k.append(st[32 + e] + ak * kx)
            res = yield acc_q + acc_k
        acc = _results(res, 64)
        b_dq2, b_dk2 = acc[:32], acc[32:]

        k_r = [lds_ld(s_k, r * K + seg + 4 * e) for e in range_constexpr(32)]
        q_r = [lds_ld(s_q, r * K + seg + 4 * e) for e in range_constexpr(32)]
        beta_r = lds_ld(s_b, r)
        db_r = _zero()
        for e in range_constexpr(32):
            db_r = db_r + b_dk2[e] * k_r[e]
        db_r = _row_sum(db_r)
        b_dk2 = [b_dk2[e] * beta_r for e in range_constexpr(32)]

        dq_v = _flat(dq, hk)
        dk_v = _flat(dk, hk)
        dg_v = _flat(dg, hk)
        b_dg2 = [q_r[e] * b_dq2[e] for e in range_constexpr(32)]
        b_dq2 = [
            b_dq2[e] + ldg(dq_v, rc * (H * K) + seg + 4 * e, fx.Float32)
            for e in range_constexpr(32)
        ]
        if const_expr(l2norm_qk):
            qraw_v = _flat(q_raw, hk)
            xr = [
                ldg(qraw_v, rc * (H * K) + seg + 4 * e, RKN)
                for e in range_constexpr(32)
            ]
            b_dq2 = l2norm_bwd(xr, b_dq2)
        dq2_v = _flat(dq2, hk)
        if rv:
            for e in range_constexpr(32):
                stg(dq2_v, r * (H * K) + seg + 4 * e, b_dq2[e], OKN)

        db_r = db_r + ldg(_flat(db, hb), rc * H, fx.Float32)
        if const_expr(beta_sigmoid):
            sgm = _sigmoid(ldg(_flat(beta_raw, hb), rc * H, RBN))
            db_r = db_r * sgm * (fx.Float32(1.0) - sgm)
        if rv & (seg == 0):
            stg(_flat(db2, hb), r * H, db_r, OBN)

        # dkt = sum_{j >= r} (dAqk[j, r] q[j] + dAkk[j, r] beta[j] k[j]) exp2(g[j] - g[r])
        for j, st in range(0, BT, 1, init=[_zero()] * 32):
            jq = fx.Int32(j)
            # Padded rows j >= nvalid hold g = 0, so g[j] - g[r] > 0 there.
            ok = (jq >= r) & (jq < nvalid)
            aq = _sel(ok, lds_ld(s_aq, jq * BT + r), _zero())
            ak = _sel(ok, lds_ld(s_ak, jq * BT + r) * lds_ld(s_b, jq), _zero())
            acc = []
            for e in range_constexpr(32):
                kk = seg + 4 * e
                ex = _decay(_sel(ok, lds_ld(s_g, jq * K + kk) - g_r[e], _zero()))
                acc.append(
                    st[e]
                    + (aq * lds_ld(s_q, jq * K + kk) + ak * lds_ld(s_k, jq * K + kk))
                    * ex
                )
            res = yield acc
        dkt = _results(res, 32)

        dk_out = []
        for e in range_constexpr(32):
            kk = seg + 4 * e
            b_dg2[e] = (
                b_dg2[e]
                + (b_dk2[e] - dkt[e]) * k_r[e]
                + ldg(dg_v, rc * (H * K) + kk, fx.Float32)
            )
            dk_out.append(b_dk2[e] + ldg(dk_v, rc * (H * K) + kk, fx.Float32) + dkt[e])
        if const_expr(l2norm_qk):
            kraw_v = _flat(k_raw, hk)
            xr = [
                ldg(kraw_v, rc * (H * K) + seg + 4 * e, RKN)
                for e in range_constexpr(32)
            ]
            dk_out = l2norm_bwd(xr, dk_out)
        dk2_v = _flat(dk2, hk)
        dg2_v = _flat(dg2, hk)
        if rv:
            for e in range_constexpr(32):
                kk = seg + 4 * e
                stg(dk2_v, r * (H * K) + kk, dk_out[e], OKN)
                stg(dg2_v, r * (H * K) + kk, b_dg2[e], fx.Float32)

    @flyc.jit
    def launch(
        q: fx.Tensor,
        k: fx.Tensor,
        g: fx.Tensor,
        beta: fx.Tensor,
        dAqk: fx.Tensor,
        dAkk: fx.Tensor,
        dq: fx.Tensor,
        dk: fx.Tensor,
        dg: fx.Tensor,
        db: fx.Tensor,
        q_raw: fx.Tensor,
        k_raw: fx.Tensor,
        beta_raw: fx.Tensor,
        dq2: fx.Tensor,
        dk2: fx.Tensor,
        dg2: fx.Tensor,
        db2: fx.Tensor,
        cu: fx.Tensor,
        ci: fx.Tensor,
        T: fx.Int32,
        NT: fx.Int32,
        NBH: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            q,
            k,
            g,
            beta,
            dAqk,
            dAkk,
            dq,
            dk,
            dg,
            db,
            q_raw,
            k_raw,
            beta_raw,
            dq2,
            dk2,
            dg2,
            db2,
            cu,
            ci,
            T,
        ).launch(grid=(NT, NBH, 1), block=(NUM_THREADS, 1, 1), stream=stream)

    return launch


# ---------------------------------------------------------------------------
# gate_cumsum
# ---------------------------------------------------------------------------
@functools.cache
def compile_gate_cumsum(
    H: int,
    g_dtype: torch.dtype,
    out_dtype: torch.dtype,
    use_gate: bool,
    has_bias: bool,
    use_lower_bound: bool,
    varlen: bool = False,
    bounded: bool = False,
):
    """Reverse chunk-local cumsum of ``s`` (``dg``), then the gate activation
    backward, with per-chunk ``dA_log`` / ``dt_bias`` partials.

    Each thread walks ``CW`` adjacent columns of one head down the chunk's
    rows, one serial sum per column in row order (the same adds as one thread
    per column), with ``CW``-wide row loads and stores; a workgroup takes
    ``HPW`` heads of one chunk. Rows go in blocks of ``RB`` (a runtime loop:
    unrolled, the 64 rows spill), the next block's loads issued before the
    current block's math.
    """
    assert varlen or not bounded
    GN = _num(g_dtype)
    ON = _num(out_dtype)
    # Kernel trace, MI355X, H12, us per call: one column a thread (64-row
    # unroll) 89; 4 columns 80-83; 2 columns, 4 heads, 8-row blocks 76-81.
    CW = 2  # columns per thread
    TPH = K // CW  # threads per head
    HPW = 4 if H % 4 == 0 else (2 if H % 2 == 0 else 1)
    RB = 8  # rows per block
    NB = BT // RB

    def atom(num):
        return fx.make_copy_atom(
            (
                fx.rocdl.BufferCopy32b()
                if num is fx.BFloat16
                else fx.rocdl.BufferCopy64b()
            ),
            num,
        )

    @flyc.kernel(name="kda_bwd_gate_cumsum_flydsl")
    def kernel(
        s: fx.Tensor,
        g: fx.Tensor,
        A_log: fx.Tensor,
        dt_bias: fx.Tensor,
        o: fx.Tensor,
        dA_part: fx.Tensor,
        db_part: fx.Tensor,
        cu: fx.Tensor,
        ci: fx.Tensor,
        T: fx.Int32,
        lower_bound: fx.Float32,
        NBH: fx.Int32,
    ):
        i_t = fx.block_idx.x
        tid = fx.thread_idx.x
        i_bh = fx.Int32(fx.block_idx.y) * HPW + tid // TPH
        b = i_bh // H
        h = i_bh % H
        c0 = (tid % TPH) * CW
        t0, nvalid = _chunk_pos(i_t, T, cu, ci, varlen)

        def body():
            tok = fx.Int64(b * T + t0)
            hk = (tok * H + fx.Int64(h)) * K
            s3 = _bview(s, hk, (BT, K // CW, CW), (H * K, CW, 1))
            g3 = _bview(g, hk, (BT, K // CW, CW), (H * K, CW, 1))
            o3 = _bview(o, hk, (BT, K // CW, CW), (H * K, CW, 1))
            part = (fx.Int64(i_t) * fx.Int64(NBH) + fx.Int64(i_bh)) * K + fx.Int64(c0)
            cpf = atom(fx.Float32)
            if const_expr(use_gate):
                a = fx.exp(ldg(_flat(A_log, None), h, fx.Float32))
                bias = [_zero()] * CW
                if const_expr(has_bias):
                    bv_ = _load_vec(
                        cpf,
                        fx.slice(
                            _bview(
                                dt_bias, fx.Int64(h * K + c0), (1, 1, CW), (CW, CW, 1)
                            ),
                            (0, 0, None),
                        ),
                        CW,
                        fx.Float32,
                    )
                    bias = [bv_[p] for p in range(CW)]

            def load(blk):
                # Block blk holds rows BT - RB * (blk + 1) .. BT - RB * blk - 1.
                out = []
                for e in range_constexpr(RB):
                    t = fx.Int32(BT - 1 - e) - blk * RB
                    tc = _sel(t < nvalid, t, fx.Int32(0))
                    out.append(
                        _load_vec(
                            cpf, fx.slice(s3, (tc, c0 // CW, None)), CW, fx.Float32
                        )
                    )
                    if const_expr(use_gate):
                        out.append(
                            _load_vec(
                                atom(GN), fx.slice(g3, (tc, c0 // CW, None)), CW, GN
                            )
                        )
                return out

            NL = RB * (2 if use_gate else 1)
            init = [_zero()] * (3 * CW) + load(fx.Int32(0))
            for blk, st in range(0, NB, 1, init=init):
                bi = fx.Int32(blk)
                run = list(st[0:CW])
                da = list(st[CW : 2 * CW])
                dbias = list(st[2 * CW : 3 * CW])
                cur = st[3 * CW :]
                nxt = load(_min(bi + 1, fx.Int32(NB - 1)))
                for e in range_constexpr(RB):
                    t = fx.Int32(BT - 1 - e) - bi * RB
                    ok = t < nvalid
                    if const_expr(use_gate):
                        sv = fx.Vector(cur[2 * e])
                        gv = fx.Vector(cur[2 * e + 1])
                    else:
                        sv = fx.Vector(cur[e])
                    outs = []
                    for p in range_constexpr(CW):
                        run[p] = run[p] + _sel(ok, sv[p], _zero())
                        out = run[p]
                        if const_expr(use_gate):
                            gz = gv[p] if GN is fx.Float32 else gv[p].to(fx.Float32)
                            z = gz + bias[p]
                            if const_expr(use_lower_bound):
                                sgm = _sigmoid(a * z)
                                dgz = (
                                    run[p]
                                    * (lower_bound * sgm * (fx.Float32(1.0) - sgm))
                                    * a
                                )
                                da[p] = da[p] + _sel(ok, dgz * z, _zero())
                            else:
                                sp = _sel(
                                    z > fx.Float32(20.0),
                                    z,
                                    fx.log(fx.Float32(1.0) + fx.exp(z)),
                                )
                                dgz = -a * (run[p] * _sigmoid(z))
                                da[p] = da[p] + _sel(ok, run[p] * (-a * sp), _zero())
                            dbias[p] = dbias[p] + _sel(ok, dgz, _zero())
                            out = dgz
                        outs.append(out)
                    if ok:
                        frag = fx.make_rmem_tensor(CW, ON)
                        frag.store(
                            fx.Vector.from_elements(
                                [
                                    x if ON is fx.Float32 else fx.Float32(x).to(ON)
                                    for x in outs
                                ],
                                dtype=ON,
                            )
                        )
                        fx.copy(atom(ON), frag, fx.slice(o3, (t, c0 // CW, None)))
                res = yield run + da + dbias + nxt
            fin = _results(res, 3 * CW + NL)
            da = fin[CW : 2 * CW]
            dbias = fin[2 * CW : 3 * CW]
            if const_expr(use_gate):
                for part_t, vals, on in (
                    (dA_part, da, True),
                    (db_part, dbias, has_bias),
                ):
                    if const_expr(on):
                        frag = fx.make_rmem_tensor(CW, fx.Float32)
                        frag.store(fx.Vector.from_elements(vals, dtype=fx.Float32))
                        fx.copy(
                            cpf,
                            frag,
                            fx.slice(
                                _bview(part_t, part, (1, 1, CW), (CW, CW, 1)),
                                (0, 0, None),
                            ),
                        )

        if const_expr(bounded):
            # Bounded (captured) schedule: padding chunks do nothing.
            if nvalid > 0:
                body()
        else:
            body()

    @flyc.jit
    def launch(
        s: fx.Tensor,
        g: fx.Tensor,
        A_log: fx.Tensor,
        dt_bias: fx.Tensor,
        o: fx.Tensor,
        dA_part: fx.Tensor,
        db_part: fx.Tensor,
        cu: fx.Tensor,
        ci: fx.Tensor,
        T: fx.Int32,
        lower_bound: fx.Float32,
        NT: fx.Int32,
        NBH: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            s, g, A_log, dt_bias, o, dA_part, db_part, cu, ci, T, lower_bound, NBH
        ).launch(grid=(NT, NBH // HPW, 1), block=(TPH * HPW, 1, 1), stream=stream)

    return launch


# ---------------------------------------------------------------------------
# MFMA building blocks
# ---------------------------------------------------------------------------
# LDS row strides (elements) for MFMA operands: 4 elements of padding keep
# each row 8-byte aligned for the b64 operand copies and stagger the banks.
LDK = K + 4  # rows of 128 (K or V) columns
LDT = BT + 4  # rows of 64 (token) columns
LDC = 64 + 4  # fp32 [64, 64] accumulator staging


def _tcoord(i, rows, cv):
    """(row, 16-byte column group) of vector ``i`` of a transposed stage.

    Each 64-vector block covers 8 rows x 8 column groups: per row, 8 lanes read
    128 contiguous bytes (one cache line), and per column the lanes write 8
    consecutive LDS elements, so neither the global loads nor the transposed
    LDS writes collapse onto a few lines / banks. Needs rows % 8 == cv % 8 == 0.
    """
    blk = i // 64
    lane = i % 64
    rb = rows // 8
    return (blk % rb) * 8 + lane % 8, (blk // rb) * 8 + lane // 8


def _src(tensor, base):
    """A global tile for ``_stage``'s 128-bit loads: ``tensor`` from element ``base``."""
    return tensor, base


def _load_vec(atom, tile, width, numeric):
    frag = fx.make_rmem_tensor(width, numeric)
    fx.copy(atom, tile, frag)
    return frag.load()


def _stage(
    view,
    ld_stride,
    dst,
    ld_dst,
    rows,
    cols,
    nvalid,
    tid,
    num,
    dst_num,
    transpose=False,
    nthreads=NUM_THREADS,
):
    """Stage a ``[rows, cols]`` token tile into LDS at row stride ``ld_dst``.

    ``transpose`` writes it as ``[cols, rows]``. Rows ``>= nvalid`` are zeroed.
    With ``view = _src(tensor, base)`` each thread loads 16 contiguous bytes
    per instruction (8 bf16 or 4 fp32); row starts must be 16-byte aligned.

    A transposed stage walks the tile in 8 x 8 blocks (``_tcoord``): row-major
    order would put neighbouring lanes' LDS writes ``vec * ld_dst`` elements
    apart (a few banks per wave), row-fastest order would scatter the global
    loads over 64 rows.
    """
    if isinstance(view, tuple):
        tensor, base = view
        vec = 8 if num is fx.BFloat16 else 4
        cv = cols // vec
        if (rows * cv) % nthreads != 0:
            # A ragged tile (e.g. 64 x 16 bf16) takes the scalar path below:
            # helpers outside the kernel body cannot branch at runtime.
            view = _flat(tensor, base)
        else:
            it = fx.get_iter(fx.rocdl.make_buffer_tensor(tensor, max_size=True))
            if base is not None:
                it = fx.add_offset(it, base)
            v3 = fx.Tensor(
                fx.make_view(it, fx.make_layout((rows, cv, vec), (ld_stride, vec, 1)))
            )
            atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), num)
            for e in range_constexpr(rows * cv // nthreads):
                i = tid + e * nthreads
                if const_expr(transpose and rows % 8 == 0 and cv % 8 == 0):
                    t, cvi = _tcoord(i, rows, cv)
                else:
                    t = i // cv
                    cvi = i % cv
                c0 = cvi * vec
                ok = t < nvalid
                vals = _load_vec(
                    atom, fx.slice(v3, (_sel(ok, t, 0), cvi, None)), vec, num
                )
                for p in range_constexpr(vec):
                    x = vals[p] if num is fx.Float32 else vals[p].to(fx.Float32)
                    x = _sel(ok, x, _zero())
                    c = c0 + p
                    idx = c * ld_dst + t if transpose else t * ld_dst + c
                    lds_st(dst, idx, x, dst_num)
            return
    for e in range_constexpr(rows * cols // nthreads):
        i = tid + e * nthreads
        if const_expr(transpose and rows % 8 == 0 and cols % 8 == 0):
            t, c = _tcoord(i, rows, cols)
        else:
            t = i // cols
            c = i % cols
        ok = t < nvalid
        x = _sel(ok, ldg(view, _sel(ok, t, 0) * ld_stride + c, num), _zero())
        lds_st(dst, c * ld_dst + t if transpose else t * ld_dst + c, x, dst_num)


def _view3(tensor, base, rows, ld, cols, num):
    """``[rows, cols]`` tile at element ``base`` (row stride ``ld``) in 16-byte vectors."""
    vec = 8 if num is fx.BFloat16 else 4
    it = fx.add_offset(
        fx.get_iter(fx.rocdl.make_buffer_tensor(tensor, max_size=True)), base
    )
    return fx.Tensor(
        fx.make_view(it, fx.make_layout((rows, cols // vec, vec), (ld, vec, 1)))
    )


def _ldv(view3, row, col0, n, num):
    """``n`` contiguous elements of ``row`` from column ``col0`` (a multiple of the vector), as fp32."""
    vec = 8 if num is fx.BFloat16 else 4
    atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), num)
    out = []
    for j in range_constexpr(n // vec):
        vals = _load_vec(atom, fx.slice(view3, (row, col0 // vec + j, None)), vec, num)
        for p in range_constexpr(vec):
            out.append(vals[p] if num is fx.Float32 else vals[p].to(fx.Float32))
    return out


def _stv(view3, row, col0, values, num):
    """Store fp32 ``values`` to ``row`` from column ``col0`` in 16-byte vectors."""
    vec = 8 if num is fx.BFloat16 else 4
    atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), num)
    for j in range_constexpr(len(values) // vec):
        chunk = [fx.Float32(v) for v in values[j * vec : (j + 1) * vec]]
        if num is not fx.Float32:
            chunk = [v.to(num) for v in chunk]
        frag = fx.make_rmem_tensor(vec, num)
        frag.store(fx.Vector.from_elements(chunk, dtype=num))
        fx.copy(atom, frag, fx.slice(view3, (row, col0 // vec + j, None)))


def _lds_row(view, off, n, num):
    """``n`` contiguous LDS elements from ``off`` (16-byte aligned), as fp32, in b128 reads."""
    vec = 8 if num is fx.BFloat16 else 4
    atom = fx.make_copy_atom(fx.UniversalCopy128b(), num)
    v2 = fx.make_view(
        fx.get_iter(view) + off, fx.make_layout((n // vec, vec), (vec, 1))
    )
    out = []
    for j in range_constexpr(n // vec):
        frag = fx.make_rmem_tensor(vec, num)
        fx.copy(atom, fx.slice(v2, (j, None)), frag)
        vals = frag.load()
        for p in range_constexpr(vec):
            out.append(vals[p] if num is fx.Float32 else vals[p].to(fx.Float32))
    return out


class _Mma:
    """``C[64, N] += A[64, Kd] @ B[N, Kd]^T`` on bf16 LDS operands (K contiguous).

    One 16x16x32 bf16 MFMA per 32-wide K slice (``Kd`` a multiple of 32). 4
    waves split M; with ``waves=8`` waves 4..7 take the second half of N (N a
    multiple of 32). ``store`` writes C as fp32 into a row-major LDS view.
    """

    KW = 32

    def __init__(self, tid, waves=4):
        self.atom = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, self.KW, fx.BFloat16))
        if waves == 8:
            wave_layout = fx.make_layout((4, 2, 1), (1, 4, 0))
        else:
            wave_layout = fx.make_layout((4, 1, 1), (1, 0, 0))
        self.tiled = fx.make_tiled_mma(self.atom, wave_layout)
        self.thr = self.tiled.thr_slice(tid)
        self.cp64 = fx.make_copy_atom(fx.UniversalCopy64b(), fx.BFloat16)
        self.cp32 = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32)
        self.cpA = fx.make_tiled_copy_A(self.cp64, self.tiled).get_slice(tid)
        self.cpB = fx.make_tiled_copy_B(self.cp64, self.tiled).get_slice(tid)
        self.cpC = fx.make_tiled_copy_C(self.cp32, self.tiled).get_slice(tid)

    def acc(self, c_view):
        frag = self.thr.make_fragment_C(c_view)
        frag.fill(0.0)
        return frag

    def gemm(self, acc, a, lda, b, ldb, n, kd):
        """``a``/``b``: bf16 LDS views at the operand's first element."""
        kw = self.KW
        assert kd % kw == 0, kd
        for ek in range_constexpr(kd // kw):
            a_t = fx.make_view(
                fx.get_iter(a) + ek * kw, fx.make_layout((64, kw), (lda, 1))
            )
            b_t = fx.make_view(
                fx.get_iter(b) + ek * kw, fx.make_layout((n, kw), (ldb, 1))
            )
            f_a = self.thr.make_fragment_A(a_t)
            f_b = self.thr.make_fragment_B(b_t)
            fx.copy(self.cp64, self.cpA.partition_S(a_t), self.cpA.retile(f_a))
            fx.copy(self.cp64, self.cpB.partition_S(b_t), self.cpB.retile(f_b))
            fx.gemm(self.atom, acc, f_a, f_b, acc)

    def store(self, acc, c_view):
        fx.copy(self.cp32, self.cpC.retile(acc), self.cpC.partition_D(c_view))


def _lds_st_vec(view, off, values, num):
    """Store fp32 ``values`` as ``num`` at LDS ``off`` in one write (8 or 16 bytes, aligned)."""
    n = len(values)
    nbits = n * (16 if num is fx.BFloat16 else 32)
    atom = fx.make_copy_atom(
        fx.UniversalCopy128b() if nbits == 128 else fx.UniversalCopy64b(), num
    )
    vals = [fx.Float32(v) for v in values]
    if num is not fx.Float32:
        vals = [v.to(num) for v in vals]
    frag = fx.make_rmem_tensor(n, num)
    frag.store(fx.Vector.from_elements(vals, dtype=num))
    v2 = fx.make_view(fx.get_iter(view) + off, fx.make_layout((1, n), (n, 1)))
    fx.copy(atom, frag, fx.slice(v2, (0, None)))


def _flat_bounded(tensor, base, n, num):
    """``_flat`` from element ``base`` with hardware range checking: accesses at
    element ``>= n`` read 0 / are dropped."""
    nb = num.width // 8
    pt = fx.PointerType.get(
        num.ir_type, address_space=fx.AddressSpace.Global, alignment=nb
    )
    addr = fx.Int64(ptrtoint(fx.get_iter(tensor))) + fx.Int64(base) * nb
    view = fx.make_view(fx.inttoptr(pt, addr), fx.make_layout((_EXTENT, 1), (1, 1)))
    it = fx.get_iter(
        fx.rocdl.make_buffer_tensor(view, num_records_bytes=fx.Int64(n) * nb)
    )
    return fx.Tensor(fx.make_view(it, fx.make_layout((_EXTENT, 1), (1, 1))))


def _view3_bounded(tensor, base, n, rows, ld, cols):
    """bf16 ``_view3`` with ``_flat_bounded``'s range check: 16-byte vectors at
    element ``>= n`` read 0."""
    pt = fx.PointerType.get(
        fx.BFloat16.ir_type, address_space=fx.AddressSpace.Global, alignment=2
    )
    addr = fx.Int64(ptrtoint(fx.get_iter(tensor))) + fx.Int64(base) * 2
    view = fx.make_view(fx.inttoptr(pt, addr), fx.make_layout((_EXTENT, 1), (1, 1)))
    it = fx.get_iter(
        fx.rocdl.make_buffer_tensor(view, num_records_bytes=fx.Int64(n) * 2)
    )
    return fx.Tensor(fx.make_view(it, fx.make_layout((rows, cols // 8, 8), (ld, 8, 1))))


def _lds_st_bf16(view, off, values):
    """Store bf16 ``values`` (4 or 8) at LDS ``off`` in one aligned b64 / b128 write."""
    n = len(values)
    atom = fx.make_copy_atom(
        fx.UniversalCopy128b() if n == 8 else fx.UniversalCopy64b(), fx.BFloat16
    )
    frag = fx.make_rmem_tensor(n, fx.BFloat16)
    frag.store(fx.Vector.from_elements(values, dtype=fx.BFloat16))
    v2 = fx.make_view(fx.get_iter(view) + off, fx.make_layout((1, n), (n, 1)))
    fx.copy(atom, frag, fx.slice(v2, (0, None)))


def _offset_view(base, off, n):
    return fx.make_view(fx.get_iter(base) + off, fx.make_layout((n, 1), (1, 1)))


# ---------------------------------------------------------------------------
# wy_dqkg on MFMA
# ---------------------------------------------------------------------------
@functools.cache
def compile_wy_dqkg_mfma(
    H: int,
    k_dtype: torch.dtype,
    v_dtype: torch.dtype,
    beta_dtype: torch.dtype,
    a_dtype: torch.dtype,
    h_dtype: torch.dtype,
    varlen: bool = False,
    bounded: bool = False,
    mid_dtype: torch.dtype = torch.float32,
):
    """``compile_wy_dqkg`` with every contraction on 16x16x32 bf16 MFMA.

    Same arguments and outputs; launches 512 threads. The operands are the
    bf16 values the Triton kernel feeds ``tl.dot`` (h, dh, do, v_new, dv, v,
    Akk, and kg, dw, the masked dA rounded to bf16); accumulation is fp32.
    Each ``[64, 128]`` product runs as two ``N = 64`` halves (8 waves: 4 along
    M x 2 along N) stored side by side in one fp32 LDS tile. Each thread then
    reads only its 16 contiguous columns for the elementwise epilogue.

    Persistent: one workgroup per CU walks the (chunk, head) items with a
    stride of the grid size; the next item's h / do / v_new / dv / Akk / beta
    loads are issued into registers before the current item's dAkk phase and
    written to LDS at the top of the next iteration, so they overlap compute.
    """
    assert varlen or not bounded
    KN = _num(k_dtype)
    VN = _num(v_dtype)
    BN = _num(beta_dtype)
    AN = _num(a_dtype)
    MN = _num(mid_dtype)  # dq / dk handed to intra
    HN = _num(h_dtype)
    BF = fx.BFloat16
    # 512 threads (8 waves): one workgroup per CU (157952 B LDS) still runs two
    # waves per SIMD. RL = 8 lanes own a row, CPT = 16 contiguous columns each;
    # the [64, 64] dA tiles use DCOLS contiguous columns seg * DCOLS + e.
    NTH = 512
    NWAVE = NTH // 64
    # Persistent grid: one 512-thread workgroup per CU (LDS allows one).
    NP = torch.cuda.get_device_properties(
        torch.cuda.current_device()
    ).multi_processor_count
    RL = NTH // BT
    CPT = K // RL
    DCOLS = BT // RL

    @fx.struct
    class KgDw:
        kg: fx.Array[fx.BFloat16, BT * LDK, 16]
        dw: fx.Array[fx.BFloat16, BT * LDK, 16]

    @fx.union
    class Big:
        hd: fx.Array[fx.BFloat16, K * LDK, 16]  # h[k][v], then dh[k][v]
        kgdw: KgDw

    @fx.struct
    class Smem:
        big: Big
        do: fx.Array[fx.BFloat16, BT * LDK, 16]  # do[t][v], later M[r][j]
        vn: fx.Array[fx.BFloat16, BT * LDK, 16]  # v_new, then v, later M1^T
        dv: fx.Array[fx.BFloat16, BT * LDK, 16]
        dvT: fx.Array[fx.BFloat16, V * LDT, 16]  # dv^T[v][t], later dw^T[k][t]
        a: fx.Array[fx.BFloat16, BT * LDT, 16]  # Akk[t][s]
        aT: fx.Array[fx.BFloat16, BT * LDT, 16]  # Akk^T[t][s] = Akk[s][t]
        c: fx.Array[fx.Float32, BT * LDK, 16]  # both halves, 4 floats of padding
        beta: fx.Array[fx.Float32, BT, 16]
        dgk: fx.Array[fx.Float32, K, 16]
        col: fx.Array[fx.Float32, NWAVE * K, 16]  # wave partials, then totals in row 0

    @flyc.kernel(name="kda_bwd_wy_dqkg_mfma_flydsl")
    def kernel(
        q: fx.Tensor,
        k: fx.Tensor,
        v: fx.Tensor,
        vnew: fx.Tensor,
        g: fx.Tensor,
        beta: fx.Tensor,
        A: fx.Tensor,
        hs: fx.Tensor,
        do: fx.Tensor,
        dh: fx.Tensor,
        dv: fx.Tensor,
        dq: fx.Tensor,
        dk: fx.Tensor,
        dv_out: fx.Tensor,
        dg: fx.Tensor,
        db: fx.Tensor,
        dA: fx.Tensor,
        cu: fx.Tensor,
        ci: fx.Tensor,
        T: fx.Int32,
        scale: fx.Float32,
        NT: fx.Int32,
        NBH: fx.Int32,
    ):
        tid0 = fx.thread_idx.x
        # Persistent: workgroup pid walks work items pid, pid + NP, ...
        # (item = chunk i_t of head row i_bh, i_t fastest).
        NP = fx.Int32(fx.grid_dim.x)
        pid = fx.Int32(fx.block_idx.x)
        NT_w = NT
        if const_expr(bounded):
            # Bounded (captured) schedule: walk the real chunks only.
            NT_w = _real_chunks(ci, NT)
        total = NT_w * NBH
        n_iter = (total - pid + (NP - 1)) // NP

        def lookup(wi):
            """``(t0, nvalid)`` of item ``wi``: varlen reads them from ci / cu
            (two dependent loads), so the loop carries them a step ahead."""
            wi = _min(wi, total - 1)
            t0_, nv_ = _chunk_pos(wi % NT_w, T, cu, ci, varlen)
            # Wave-uniform: keep them in SGPRs, off the 256-VGPR budget.
            return (
                fx.Int32(
                    fx.rocdl.readfirstlane(fx.Int32.ir_type, fx.Int32(t0_).ir_value())
                ),
                fx.Int32(
                    fx.rocdl.readfirstlane(fx.Int32.ir_type, fx.Int32(nv_).ir_value())
                ),
            )

        def item(wi, pos=None):
            wi = _min(wi, total - 1)
            i_t = wi % NT_w
            i_bh = wi // NT_w
            b = i_bh // H
            h = i_bh % H
            if const_expr(pos is None):
                t0, nvalid = _chunk_pos(i_t, T, cu, ci, varlen)
            else:
                t0, nvalid = pos
            tok = fx.Int64(b * T + t0)
            if const_expr(varlen):
                i_c = i_t
            else:
                i_c = b * ((T + (BT - 1)) // BT) + i_t
            return {
                "i_bh": i_bh,
                "h": h,
                "t0": t0,
                "nvalid": nvalid,
                "tok": tok,
                "hk": (tok * H + fx.Int64(h)) * K,
                "hv": (tok * H + fx.Int64(h)) * V,
                "state": (fx.Int64(i_c) * H + fx.Int64(h)) * (K * V),
                "a_off": (tok * H + fx.Int64(h)) * BT,
                "vn_off": (fx.Int64(i_bh) * fx.Int64(T) + fx.Int64(t0)) * V,
            }

        # The next item's h, do, v_new, dv, Akk and beta are loaded into
        # registers (16-byte vectors) during this item's dAkk phase and written
        # to LDS at the top of the next iteration.
        HVEC = 8 if HN is fx.BFloat16 else 4
        VVEC = 8 if VN is fx.BFloat16 else 4
        AVEC = 8 if AN is fx.BFloat16 else 4
        NHV = V * (K // HVEC) // NTH
        NVV = BT * (V // VVEC) // NTH
        NAV = BT * (BT // AVEC) // NTH
        cp_h = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), HN)
        cp_v = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), VN)
        cp_a = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), AN)

        lds = fx.SharedAllocator().allocate(Smem)
        s_hd = _lds(lds.big.hd.peek(), K * LDK)
        s_kg = _lds(lds.big.kgdw.kg.peek(), BT * LDK)
        s_dw = _lds(lds.big.kgdw.dw.peek(), BT * LDK)
        s_do = _lds(lds.do.peek(), BT * LDK)
        s_vn = _lds(lds.vn.peek(), BT * LDK)
        s_dv = _lds(lds.dv.peek(), BT * LDK)
        s_dvT = _lds(lds.dvT.peek(), V * LDT)
        s_a = _lds(lds.a.peek(), BT * LDT)
        s_aT = _lds(lds.aT.peek(), BT * LDT)
        s_c = _lds(lds.c.peek(), BT * LDK)
        s_beta = _lds(lds.beta.peek(), BT)
        s_dgk = _lds(lds.dgk.peek(), K)
        s_col = _lds(lds.col.peek(), NWAVE * K)
        c_layout = fx.make_layout((BT, 64), (LDK, 1))
        c_tile = fx.make_view(fx.get_iter(s_c), c_layout)
        c_hi = fx.make_view(fx.get_iter(s_c) + 64, c_layout)

        def mk(tid):
            """Staging closures for thread id ``tid`` (fetch: global -> registers, put: -> LDS)."""
            HPACK = NHV == 4

            def h_coord(e):
                # 4 consecutive rows of one 8-column group per thread: a half
                # wave covers 8 row groups x 4 column groups, so a load reads
                # 8 rows of 128 contiguous bytes (as dhu's tile_coord).
                if const_expr(HPACK):
                    wv = tid // 64
                    ln = tid % 64
                    rg = (ln // 4) % 8 + 8 * (wv % 4)
                    cg = ln % 4 + 4 * (ln // 32) + 8 * (wv // 4)
                    return rg * 4 + e, cg
                return _tcoord(tid + e * NTH, V, K // HVEC)

            def row_coord(e, cols, vec):
                i = tid + e * NTH
                return i // (cols // vec), i % (cols // vec)

            def fetch(wi, pos=None):
                it_ = item(wi, pos)
                nv_ = it_["nvalid"]
                out = []
                h3 = _view3(hs, it_["state"], V, K, K, HN)
                for e in range_constexpr(NHV):
                    t_, c_ = h_coord(e)
                    out.append(_load_vec(cp_h, fx.slice(h3, (t_, c_, None)), HVEC, HN))
                views = (
                    _view3(do, it_["hv"], BT, H * V, V, VN),
                    _view3(vnew, it_["vn_off"], BT, V, V, VN),
                )
                for v3_ in views:
                    for e in range_constexpr(NVV):
                        t_, c_ = row_coord(e, V, VVEC)
                        out.append(
                            _load_vec(
                                cp_v,
                                fx.slice(v3_, (_sel(t_ < nv_, t_, 0), c_, None)),
                                VVEC,
                                VN,
                            )
                        )
                dv3 = _view3(dv, it_["hv"], BT, H * V, V, VN)
                for e in range_constexpr(NVV):
                    t_, c_ = _tcoord(tid + e * NTH, BT, V // VVEC)
                    out.append(
                        _load_vec(
                            cp_v,
                            fx.slice(dv3, (_sel(t_ < nv_, t_, 0), c_, None)),
                            VVEC,
                            VN,
                        )
                    )
                a3 = _view3(A, it_["a_off"], BT, H * BT, BT, AN)
                for e in range_constexpr(NAV):
                    t_, c_ = _tcoord(tid + e * NTH, BT, BT // AVEC)
                    out.append(
                        _load_vec(
                            cp_a,
                            fx.slice(a3, (_sel(t_ < nv_, t_, 0), c_, None)),
                            AVEC,
                            AN,
                        )
                    )
                tb = tid % BT
                out.append(
                    ldg(
                        _flat(beta, it_["tok"] * H + fx.Int64(it_["h"])),
                        _sel(tb < nv_, tb, 0) * H,
                        BN,
                    )
                )
                return out

            def _tof32(x, num):
                return x if num is fx.Float32 else x.to(fx.Float32)

            def put(pf, nvalid):
                """Write ``fetch``'s registers to LDS (rows >= nvalid zeroed, Akk masked)."""
                o = 0
                if const_expr(HPACK and HN is BF):
                    t_, c_ = h_coord(0)
                    vs = [fx.Vector(pf[o + e]) for e in range(NHV)]
                    # The thread's 4 rows of each column: one b64 write each.
                    for p in range_constexpr(HVEC):
                        _lds_st_bf16(
                            s_hd,
                            (c_ * HVEC + p) * LDK + t_,
                            [vs[e][p] for e in range(4)],
                        )
                else:
                    for e in range_constexpr(NHV):
                        t_, c_ = h_coord(e)
                        vals = fx.Vector(pf[o + e])
                        for p in range_constexpr(HVEC):
                            lds_st(
                                s_hd,
                                (c_ * HVEC + p) * LDK + t_,
                                _tof32(vals[p], HN),
                                BF,
                            )
                o += NHV
                for dst in (s_do, s_vn):
                    for e in range_constexpr(NVV):
                        t_, c_ = row_coord(e, V, VVEC)
                        ok = t_ < nvalid
                        vals = fx.Vector(pf[o + e])
                        xs = [
                            _sel(ok, _tof32(vals[p], VN), _zero()) for p in range(VVEC)
                        ]
                        for j in range_constexpr(VVEC // 4):
                            _lds_st_vec(
                                dst,
                                t_ * LDK + c_ * VVEC + 4 * j,
                                xs[4 * j : 4 * j + 4],
                                BF,
                            )
                    o += NVV
                for e in range_constexpr(NVV):
                    t_, c_ = _tcoord(tid + e * NTH, BT, V // VVEC)
                    ok = t_ < nvalid
                    vals = fx.Vector(pf[o + e])
                    xs = [_sel(ok, _tof32(vals[p], VN), _zero()) for p in range(VVEC)]
                    for j in range_constexpr(VVEC // 4):
                        _lds_st_vec(
                            s_dv,
                            t_ * LDK + c_ * VVEC + 4 * j,
                            xs[4 * j : 4 * j + 4],
                            BF,
                        )
                    for p in range_constexpr(VVEC):
                        lds_st(s_dvT, (c_ * VVEC + p) * LDT + t_, xs[p], BF)
                o += NVV
                # Akk is lower triangular; its upper triangle is not guaranteed
                # written (Triton zero-fills it, other prepare backends may not).
                for e in range_constexpr(NAV):
                    t_, c_ = _tcoord(tid + e * NTH, BT, BT // AVEC)
                    ok = t_ < nvalid
                    vals = fx.Vector(pf[o + e])
                    xs = [
                        _sel(ok & (c_ * AVEC + p <= t_), _tof32(vals[p], AN), _zero())
                        for p in range(AVEC)
                    ]
                    for j in range_constexpr(AVEC // 4):
                        _lds_st_vec(
                            s_a, t_ * LDT + c_ * AVEC + 4 * j, xs[4 * j : 4 * j + 4], BF
                        )
                    for p in range_constexpr(AVEC):
                        lds_st(s_aT, (c_ * AVEC + p) * LDT + t_, xs[p], BF)
                o += NAV
                if tid < BT:
                    lds_st(s_beta, tid, _sel(tid < nvalid, pf[o], _zero()))

            return fetch, put

        fetch0, _ = mk(tid0)
        # Varlen: the (t0, nvalid) of the next two items ride in the loop
        # state, looked up an iteration early, so neither this item's set-up
        # nor the next item's prefetch waits on the ci -> cu loads.
        CARRY = varlen
        init0 = fetch0(pid)
        if const_expr(CARRY):
            p1 = lookup(pid)
            p2 = lookup(pid + NP)
            init0 = init0 + [p1[0], p1[1], p2[0], p2[1]]
        NPF0 = len(init0) - (4 if CARRY else 0)
        for i_w, st in range(0, n_iter, 1, init=init0):
            wi = pid + fx.Int32(i_w) * NP
            # tid made opaque per iteration (wi < total always): keeps the
            # tid-derived addresses inside the loop instead of hoisted and
            # live across the whole body.
            tid = tid0 + (wi >= total).select(fx.Int32(1), fx.Int32(0))
            r = tid // RL
            seg = tid % RL
            lane = tid % 64
            wave = tid // 64
            fetch, put = mk(tid)
            mma = _Mma(tid, waves=NWAVE)

            # The closures below are traced within this iteration of the
            # scf.for body, so binding loop variables late is intended (B023).
            def run(a, lda, b_, ldb, kd, acc=None):
                """One [64, 64] product into ``acc`` (a fresh one if None)."""
                if const_expr(acc is None):
                    acc = mma.acc(c_tile)  # noqa: B023
                mma.gemm(acc, a, lda, b_, ldb, 64, kd)  # noqa: B023
                return acc

            c0 = seg * CPT

            def to_regs32(a, lda, b_half, ldb, kd):
                """A [64, 128] product (two N = 64 halves) -> columns ``seg * CPT + e``."""
                # Disjoint stores: publish both halves together. The second
                # barrier protects these reads before the next product reuses c.
                mma.store(run(a, lda, b_half(0), ldb, kd), c_tile)  # noqa: B023
                mma.store(run(a, lda, b_half(1), ldb, kd), c_hi)  # noqa: B023
                gpu.barrier()
                out = _lds_row(s_c, r * LDK + c0, CPT, fx.Float32)  # noqa: B023
                gpu.barrier()
                return out

            def hd_half(half):
                return _offset_view(s_hd, half * 64 * LDK, 64 * LDK)

            def dvT_half(half):
                return _offset_view(s_dvT, half * 64 * LDT, 64 * LDT)

            def to_regs(acc):
                """Stage a [64, 64] ``acc``; read this thread's columns ``seg * DCOLS + e``."""
                mma.store(acc, c_tile)  # noqa: B023
                gpu.barrier()
                out = [
                    lds_ld(s_c, r * LDK + seg * DCOLS + e)  # noqa: B023
                    for e in range(DCOLS)
                ]
                gpu.barrier()
                return out

            if const_expr(CARRY):
                pos_c = (fx.Int32(st[NPF0]), fx.Int32(st[NPF0 + 1]))
                pos_n = (fx.Int32(st[NPF0 + 2]), fx.Int32(st[NPF0 + 3]))
                it_c = item(wi, pos_c)
            else:
                it_c = item(wi)
            h = it_c["h"]
            nvalid = it_c["nvalid"]
            tok = it_c["tok"]
            hk = it_c["hk"]
            hv = it_c["hv"]
            state = it_c["state"]
            a_off = it_c["a_off"]
            last = nvalid - 1
            rv = r < nvalid
            # The previous item's dAkk phase still reads s_do / s_vn / s_a.
            gpu.barrier()
            put(list(st)[:NPF0], nvalid)
            if const_expr(CARRY):
                # Item wi + 2 NP's position, resolved under the products below.
                pos_nn = lookup(wi + 2 * NP)

            # Prefetch dh and v into registers so their latency overlaps the
            # dq / dw products (one workgroup per CU: nothing else hides it).
            it_dh = fx.add_offset(
                fx.get_iter(fx.rocdl.make_buffer_tensor(dh, max_size=True)), state
            )
            dh3 = fx.Tensor(
                fx.make_view(it_dh, fx.make_layout((K, V // 8, 8), (V, 8, 1)))
            )
            cp_dh = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), HN)
            kr = tid // 4
            v_base = (tid % 4) * (V // 4)
            dh_vals = [
                _load_vec(cp_dh, fx.slice(dh3, (kr, v_base // 8 + e8, None)), 8, HN)
                for e8 in range(V // 32)
            ]
            v3 = _view3(v, hv, BT, H * V, V, VN)
            cp_v = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), VN)
            v_t, v_c, v_ok, v_vals = [], [], [], []
            for e in range_constexpr(BT * (V // 8) // NTH):
                i = tid + e * NTH
                t = i // (V // 8)
                ok = t < nvalid
                v_t.append(t)
                v_c.append(i % (V // 8))
                v_ok.append(ok)
                v_vals.append(
                    _load_vec(
                        cp_v, fx.slice(v3, (_sel(ok, t, 0), i % (V // 8), None)), 8, VN
                    )
                )
            gpu.barrier()

            # dq = do h^T, dw = dv h^T
            b_dq = to_regs32(s_do, LDK, hd_half, LDK, V)
            b_dw = to_regs32(s_dv, LDK, hd_half, LDK, V)

            # dh replaces h in place: 4 threads per row k walk a quarter each, so
            # dgk[k] = sum_v h[k, v] dh[k, v] accumulates from the h still in LDS
            # from the prefetched dh registers.
            part = _zero()
            for e8 in range_constexpr(V // 32):
                vals = dh_vals[e8]
                for p in range_constexpr(8):
                    vv = v_base + e8 * 8 + p
                    x = vals[p].to(fx.Float32)
                    part = part + lds_ld(s_hd, kr * LDK + vv, BF) * x
                    lds_st(s_hd, kr * LDK + vv, x, BF)
            part = _row_sum(part, 4)
            if tid % 4 == 0:
                lds_st(s_dgk, kr, part)
            gpu.barrier()

            # g / k / q rows: issued here so they are in flight during the dk product.
            rc = _sel(rv, r, 0)
            g3 = _view3(g, hk, BT, H * K, K, fx.Float32)
            g_row = _ldv(g3, rc, c0, CPT, fx.Float32)
            g_last = _ldv(g3, last, c0, CPT, fx.Float32)
            k_row = _ldv(_view3(k, hk, BT, H * K, K, KN), rc, c0, CPT, KN)
            q_row = _ldv(_view3(q, hk, BT, H * K, K, KN), rc, c0, CPT, KN)

            # dk = v_new dh^T
            b_dk = to_regs32(s_vn, LDK, hd_half, LDK, V)

            # v (prefetched) replaces v_new; dA = dv v^T (kept in registers), dvb = A^T dv
            for e in range_constexpr(len(v_vals)):
                for p in range_constexpr(8):
                    x = _sel(v_ok[e], v_vals[e][p].to(fx.Float32), _zero())
                    lds_st(s_vn, v_t[e] * LDK + v_c[e] * 8 + p, x, BF)
            gpu.barrier()
            acc_da = run(s_dv, LDK, s_vn, LDK, V)
            dvb = to_regs32(s_aT, LDT, dvT_half, LDT, BT)
            beta_r = lds_ld(s_beta, r)
            db_r = _zero()
            for e in range_constexpr(CPT):
                db_r = db_r + dvb[e] * lds_ld(s_vn, r * LDK + c0 + e, BF)
            if rv:
                _stv(
                    _view3(dv_out, hv, BT, H * V, V, VN),
                    r,
                    c0,
                    [x * beta_r for x in dvb],
                    VN,
                )

            gexp, kg_r, kdk = [], [], []
            for e in range_constexpr(CPT):
                gg = g_row[e]
                gl = g_last[e]
                kx = _sel(rv, k_row[e], _zero())
                ge = _decay(gg)
                gexp.append(ge)
                kg_r.append(kx * ge)
                b_dq[e] = b_dq[e] * ge * scale
                b_dk[e] = _sel(rv, b_dk[e] * _decay(gl - gg), _zero())
                kdk.append(kx * b_dk[e])
                b_dw[e] = -b_dw[e]
            # dq is final here: store it now (in flight under the dA products)
            # and keep only q * dq for dg.
            if rv:
                _stv(_view3(dq, hk, BT, H * K, K, MN), r, c0, b_dq, MN)
            qdq = [_sel(rv, q_row[e], _zero()) * b_dq[e] for e in range(CPT)]
            # Next item's staging loads, in flight from here through dAkk.
            pf_next = fetch(wi + NP, pos_n if CARRY else None)

            # Reduce k * dk once per column, using the two existing barriers
            # around the kg/dw exchange. Keep the original wave tree and
            # ascending wave order; padding rows contributed zero above.
            for e in range_constexpr(CPT):
                x = kdk[e]
                for sh in (RL, 2 * RL, 4 * RL):
                    x = x + x.shuffle_xor(fx.Int32(sh), fx.Int32(64))
                if lane < RL:
                    lds_st(s_col, wave * K + c0 + e, x)
            gpu.barrier()
            # Each of the first two waves owns 64 distinct columns. Only
            # the lane reading a column overwrites its wave-0 partial.
            if tid < K:
                total_k = lds_ld(s_col, tid)
                for w_ in range_constexpr(1, NWAVE):
                    total_k = total_k + lds_ld(s_col, w_ * K + tid)
                lds_st(s_col, tid, total_k)
            # kg, dw (row-major) and dw^T replace dh and dv^T.
            for e in range_constexpr(CPT):
                kk = c0 + e
                lds_st(s_kg, r * LDK + kk, kg_r[e], BF)
                lds_st(s_dw, r * LDK + kk, b_dw[e], BF)
                lds_st(s_dvT, kk * LDT + r, b_dw[e], BF)
            gpu.barrier()

            # dA += dw kg^T ; dkgb = A^T dw
            acc_da = run(s_dw, LDK, s_kg, LDK, K, acc_da)
            dkgb = to_regs32(s_aT, LDT, dvT_half, LDT, BT)

            o_dk = []
            for e in range_constexpr(CPT):
                db_r = db_r + dkgb[e] * kg_r[e]
                o_dk.append(b_dk[e] + dkgb[e] * gexp[e] * beta_r)
            if rv:
                _stv(_view3(dk, hk, BT, H * K, K, MN), r, c0, o_dk, MN)

            is_last = r == last
            o_dg = []
            cols = _lds_row(s_col, c0, CPT, fx.Float32)
            dgk_raw = _lds_row(s_dgk, c0, CPT, fx.Float32)
            for e in range_constexpr(CPT):
                # Only the last row consumes dgk, and there g_row == g_last.
                dgk = dgk_raw[e] * gexp[e] + cols[e]
                dgv = (
                    qdq[e]
                    - kdk[e]
                    + _sel(is_last, dgk, _zero())
                    + kg_r[e] * dkgb[e] * beta_r
                )
                o_dg.append(dgv)
            if rv:
                f32 = fx.Float32
                _stv(_view3(dg, hk, BT, H * K, K, f32), r, c0, o_dg, f32)
            db_r = _row_sum(db_r, RL)
            if rv & (seg == 0):
                stg(_flat(db, tok * H + fx.Int64(h)), r * H, db_r, fx.Float32)

            # dAkk = -mask(A^T (mask(dA * beta) A^T)), strictly lower.
            b_da = to_regs(acc_da)
            s_m = _lds(lds.do.peek(), BT * LDT)  # M[r][j], bf16
            s_m1T = _lds(lds.vn.peek(), BT * LDT)  # M1^T[s][j], bf16
            for e in range_constexpr(DCOLS):
                s = seg * DCOLS + e
                m_a = (s < r) & rv
                lds_st(
                    s_m,
                    r * LDT + s,
                    _sel(m_a, b_da[e] * lds_ld(s_beta, s), _zero()),
                    BF,
                )
            gpu.barrier()
            m1 = to_regs(run(s_m, LDT, s_a, LDT, BT))
            for e in range_constexpr(DCOLS):
                lds_st(s_m1T, (seg * DCOLS + e) * LDT + r, m1[e], BF)
            gpu.barrier()
            m2 = to_regs(run(s_aT, LDT, s_m1T, LDT, BT))
            # The thread's DCOLS contiguous columns: two 16-byte stores.
            if rv:
                _stv(
                    _view3(dA, a_off, BT, H * BT, BT, fx.Float32),
                    r,
                    seg * DCOLS,
                    [_sel(seg * DCOLS + e < r, -m2[e], _zero()) for e in range(DCOLS)],
                    fx.Float32,
                )
            if const_expr(CARRY):
                pf_next = pf_next + [pos_n[0], pos_n[1], pos_nn[0], pos_nn[1]]
            res = yield pf_next  # noqa: F841

    @flyc.jit
    def launch(
        q: fx.Tensor,
        k: fx.Tensor,
        v: fx.Tensor,
        vnew: fx.Tensor,
        g: fx.Tensor,
        beta: fx.Tensor,
        A: fx.Tensor,
        hs: fx.Tensor,
        do: fx.Tensor,
        dh: fx.Tensor,
        dv: fx.Tensor,
        dq: fx.Tensor,
        dk: fx.Tensor,
        dv_out: fx.Tensor,
        dg: fx.Tensor,
        db: fx.Tensor,
        dA: fx.Tensor,
        cu: fx.Tensor,
        ci: fx.Tensor,
        T: fx.Int32,
        scale: fx.Float32,
        NT: fx.Int32,
        NBH: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            q,
            k,
            v,
            vnew,
            g,
            beta,
            A,
            hs,
            do,
            dh,
            dv,
            dq,
            dk,
            dv_out,
            dg,
            db,
            dA,
            cu,
            ci,
            T,
            scale,
            NT,
            NBH,
        ).launch(grid=(NP, 1, 1), block=(NTH, 1, 1), stream=stream)

    return launch


# ---------------------------------------------------------------------------
# dav on MFMA
# ---------------------------------------------------------------------------
@functools.cache
def compile_dav_mfma(
    H: int,
    v_dtype: torch.dtype,
    a_dtype: torch.dtype,
    varlen: bool = False,
    compute_da: bool = True,
    compute_dv: bool = True,
):
    """``compile_dav`` on 16x16x32 bf16 MFMA; same arguments and launch.
    ``compute_da`` / ``compute_dv`` select the outputs: dv does not read ``vnew``, so it can
    run before fwd_h has finished (the other output's pointer is unused).
    Either output alone is the same products as both together, bit for bit.
    """
    assert compute_da or compute_dv
    VN = _num(v_dtype)
    AN = _num(a_dtype)
    BF = fx.BFloat16

    @fx.struct
    class Smem:
        do: fx.Array[fx.BFloat16, BT * LDK, 16]  # do[t][v]
        vn: fx.Array[fx.BFloat16, BT * LDK, 16]  # v_new[t][v]
        doT: fx.Array[fx.BFloat16, V * LDT, 16]  # do^T[v][t]
        amT: fx.Array[fx.BFloat16, BT * LDT, 16]  # mask(Aqk)^T[s][t]
        c: fx.Array[fx.Float32, BT * LDC, 16]

    @flyc.kernel(name="kda_bwd_dav_mfma_flydsl")
    def kernel(
        vnew: fx.Tensor,
        A: fx.Tensor,
        do: fx.Tensor,
        dA: fx.Tensor,
        dv: fx.Tensor,
        cu: fx.Tensor,
        ci: fx.Tensor,
        T: fx.Int32,
        scale: fx.Float32,
    ):
        i_t = fx.block_idx.x
        i_bh = fx.block_idx.y
        b = i_bh // H
        h = i_bh % H
        tid = fx.thread_idx.x
        r = tid // 4
        seg = tid % 4
        t0, nvalid = _chunk_pos(i_t, T, cu, ci, varlen)
        tok = fx.Int64(b * T + t0)
        do_v = _src(do, (tok * H + fx.Int64(h)) * V)
        vn_v = _src(vnew, (fx.Int64(i_bh) * fx.Int64(T) + fx.Int64(t0)) * V)

        lds = fx.SharedAllocator().allocate(Smem)
        s_do = _lds(lds.do.peek(), BT * LDK)
        s_vn = _lds(lds.vn.peek(), BT * LDK)
        s_doT = _lds(lds.doT.peek(), V * LDT)
        s_amT = _lds(lds.amT.peek(), BT * LDT)
        s_c = _lds(lds.c.peek(), BT * LDC)
        c_tile = fx.make_view(fx.get_iter(s_c), fx.make_layout((BT, 64), (LDC, 1)))
        mma = _Mma(tid)

        if const_expr(VN is BF):
            # do: one 16-byte load per vector, written as a b128 row piece
            # (s_do) and as 8 transposed elements (s_doT); v_new: b128 rows.
            dcv = V // 8
            do3 = _view3(do, (tok * H + fx.Int64(h)) * V, BT, H * V, V, BF)
            vn3 = _view3(
                vnew, (fx.Int64(i_bh) * fx.Int64(T) + fx.Int64(t0)) * V, BT, V, V, BF
            )
            cpb = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), BF)
            zero8 = [fx.BFloat16(0.0)] * 8
            for e in range_constexpr(BT * dcv // NUM_THREADS):
                t, cvi = _tcoord(tid + e * NUM_THREADS, BT, dcv)
                ok_t = t < nvalid
                vals = _load_vec(
                    cpb, fx.slice(do3, (_sel(ok_t, t, 0), cvi, None)), 8, BF
                )
                vb = [_sel(ok_t, vals[p], zero8[p]) for p in range(8)]
                if const_expr(compute_da):
                    _lds_st_bf16(s_do, t * LDK + cvi * 8, vb)
                if const_expr(compute_dv):
                    for p in range_constexpr(8):
                        lds_st(s_doT, (cvi * 8 + p) * LDT + t, vb[p].to(fx.Float32), BF)
                if const_expr(compute_da):
                    vv = _load_vec(
                        cpb, fx.slice(vn3, (_sel(ok_t, t, 0), cvi, None)), 8, BF
                    )
                    _lds_st_bf16(
                        s_vn,
                        t * LDK + cvi * 8,
                        [_sel(ok_t, vv[p], zero8[p]) for p in range(8)],
                    )
        else:
            if const_expr(compute_da):
                _stage(do_v, H * V, s_do, LDK, BT, V, nvalid, tid, VN, BF)
            if const_expr(compute_dv):
                _stage(
                    do_v, H * V, s_doT, LDT, BT, V, nvalid, tid, VN, BF, transpose=True
                )
            if const_expr(compute_da):
                _stage(vn_v, V, s_vn, LDK, BT, V, nvalid, tid, VN, BF)
        if const_expr(compute_dv):
            # amT[s][t] = A[t, s] for t >= s (Aqk's upper triangle is never
            # written). 16-byte row loads; the transposed LDS writes walk 8 x 8
            # blocks.
            a_vec = 8 if AN is fx.BFloat16 else 4
            a_cv = BT // a_vec
            a3 = _view3(A, (tok * H + fx.Int64(h)) * BT, BT, H * BT, BT, AN)
            a_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), AN)
            for e in range_constexpr(BT * a_cv // NUM_THREADS):
                t, cvi = _tcoord(tid + e * NUM_THREADS, BT, a_cv)
                ok_t = t < nvalid
                vals = _load_vec(
                    a_atom, fx.slice(a3, (_sel(ok_t, t, 0), cvi, None)), a_vec, AN
                )
                for p in range_constexpr(a_vec):
                    s = cvi * a_vec + p
                    x = vals[p] if AN is fx.Float32 else vals[p].to(fx.Float32)
                    lds_st(s_amT, s * LDT + t, _sel(ok_t & (t >= s), x, _zero()), BF)
        gpu.barrier()

        # Row r, 16 contiguous columns from seg * 16: 16-byte global stores.
        c0 = seg * 16

        def to_regs(acc):
            mma.store(acc, c_tile)
            gpu.barrier()
            out = _lds_row(s_c, r * LDC + c0, 16, fx.Float32)
            gpu.barrier()
            return out

        b_da = []
        if const_expr(compute_da):
            acc = mma.acc(c_tile)
            mma.gemm(acc, s_do, LDK, s_vn, LDK, 64, V)
            b_da = to_regs(acc)
        acc_dv = []
        if const_expr(compute_dv):
            for half in range_constexpr(2):
                acc = mma.acc(c_tile)
                mma.gemm(
                    acc,
                    s_amT,
                    LDT,
                    _offset_view(s_doT, half * 64 * LDT, 64 * LDT),
                    LDT,
                    64,
                    BT,
                )
                acc_dv.append(to_regs(acc))
        if r < nvalid:
            if const_expr(compute_da):
                da3 = _view3(
                    dA, (tok * H + fx.Int64(h)) * BT, BT, H * BT, BT, fx.Float32
                )
                _stv(
                    da3,
                    r,
                    c0,
                    [
                        _sel(c0 + e <= r, b_da[e] * scale, _zero())
                        for e in range_constexpr(16)
                    ],
                    fx.Float32,
                )
            if const_expr(compute_dv):
                dv3 = _view3(dv, (tok * H + fx.Int64(h)) * V, BT, H * V, V, VN)
                for half in range_constexpr(2):
                    _stv(dv3, r, half * 64 + c0, acc_dv[half], VN)

    @flyc.jit
    def launch(
        vnew: fx.Tensor,
        A: fx.Tensor,
        do: fx.Tensor,
        dA: fx.Tensor,
        dv: fx.Tensor,
        cu: fx.Tensor,
        ci: fx.Tensor,
        T: fx.Int32,
        scale: fx.Float32,
        NT: fx.Int32,
        NBH: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(vnew, A, do, dA, dv, cu, ci, T, scale).launch(
            grid=(NT, NBH, 1), block=(NUM_THREADS, 1, 1), stream=stream
        )

    return launch


# ---------------------------------------------------------------------------
# dhu on MFMA
# ---------------------------------------------------------------------------
LDB = BV + 4  # fp32 [64, BV] staging
# intra's padded rows: fp32 g [*, 128], bf16 q/k [*, 128], fp32 dA [*, 64]. The
# off-diagonal gathers read 4 rows apart per lane group; 16-byte padding moves
# those groups 16 banks apart and keeps rows 16-byte aligned for b128 reads.
LDG = K + 4
LDQ = K + 8
LDA = BT + 4
# dhu token rows: 16-byte aligned for the b128 transposed tile writes.
LDT8 = BT + 8


def _mfma_bf16_k32(a_lo, a_hi, b_lo, b_hi, c4):
    """``c4 + A_lo @ B_lo + A_hi @ B_hi`` as one 16x16x32 bf16 MFMA.

    A and B concatenate the same two K16 fragments per lane, so the K
    permutation they share leaves the dot product unchanged.
    """

    def cat(lo, hi):
        lo, hi = fx.Vector(lo), fx.Vector(hi)
        return fx.Vector.from_elements(
            [lo[i] for i in range(4)] + [hi[i] for i in range(4)], dtype=fx.BFloat16
        )

    return fx.Vector(
        fx.rocdl.mfma_f32_16x16x32_bf16(
            T_.vec(4, T_.f32), [cat(a_lo, a_hi), cat(b_lo, b_hi), c4, 0, 0, 0]
        )
    )


def _bf4(vals):
    return fx.Vector.from_elements(
        [fx.Float32(v).to(fx.BFloat16) for v in vals], dtype=fx.BFloat16
    )


def _zero4():
    return fx.Vector.filled(4, 0.0, fx.Float32)


def _affine_on(co, n, min_nt):
    """Whether the segmented dhu splits the sequences: the longest has at
    least ``min_nt`` chunks (read from ``co``; ``n`` compile-time)."""
    longest = fx.Int32(0)
    prev = ldi(co, fx.Int32(0))
    for i in range(n):
        nxt = ldi(co, fx.Int32(i + 1))
        longest = _sel(nxt - prev > longest, nxt - prev, longest)
        prev = nxt
    return longest >= fx.Int32(min_nt)


def _affine_slot_span(cu, co, n, slots, j, fwd_split=False):
    """Slot ``j`` of the segmented dhu: ``(row0, T_loc, boh, first, last,
    later)``. A sequence of ``nt`` chunks (``NT`` in all) gets ``S = ceil(nt
    / ceil(nt / c))`` non-empty slots of ``ceil(nt / c)`` chunks, ``c =
    clamp(ceil(slots * nt / NT), 1, nt)`` (``compile_affine_seg_tables``'
    split without its empty slots): at most ``slots + n`` in all, numbered
    in sequence order. ``fwd_split`` keeps that split's numbering instead:
    ``c`` slots per sequence (one for an empty sequence), the trailing ones
    possibly empty, so slot ``j`` is the forward's slot ``j``. ``first`` /
    ``last`` (0 / 1) mark the sequence's first / last slot, ``later`` counts
    the slots after ``j`` in it. Slots past the used ones are empty.
    Integer-only, from ``cu`` / ``co`` (``n`` a compile-time constant), so
    graph replays follow the contents.
    """
    zero = fx.Int32(0)
    one = fx.Int32(1)
    total = ldi(co, fx.Int32(n))
    div = _sel(total > zero, total, one)
    row0, T_loc, boh = zero, zero, zero
    first, last, later = one, zero, zero
    start = zero
    for i in range(n):
        bos = ldi(cu, fx.Int32(i))
        ln = ldi(cu, fx.Int32(i + 1)) - bos
        c0 = ldi(co, fx.Int32(i))
        nt = ldi(co, fx.Int32(i + 1)) - c0
        cnt = (fx.Int32(slots) * nt + div - 1) // div
        cnt = _min(_sel(cnt > one, cnt, one), _sel(nt > one, nt, one))
        seg_len = (nt + cnt - 1) // cnt
        seg_len = _sel(seg_len > zero, seg_len, one)
        if const_expr(not fwd_split):
            cnt = _sel(nt > zero, (nt + seg_len - 1) // seg_len, zero)
        s = j - start
        mine = (s >= zero) & (s < cnt)
        cs = s * seg_len
        ce = _min(cs + seg_len, nt)
        tok0 = _min(cs * BT, ln)
        row0 = _sel(mine, bos + tok0, row0)
        T_loc = _sel(mine, _min(ce * BT, ln) - tok0, T_loc)
        boh = _sel(mine, c0 + cs, boh)
        first = _sel(mine, _sel(s == zero, one, zero), first)
        last = _sel(mine, _sel(s == cnt - 1, one, zero), last)
        later = _sel(mine, cnt - 1 - s, later)
        start = start + cnt
    return row0, T_loc, boh, first, last, later


@functools.cache
def compile_dhu_mfma(
    H: int,
    k_dtype: torch.dtype,
    v_dtype: torch.dtype,
    use_initial_state: bool,
    use_final_state_gradient: bool,
    transpose_state: bool,
    varlen: bool = False,
    bv: int = BV,
    num_xcds: int = 8,
    parts: bool = False,
    mixed: bool = False,
    seg: str = "",
    nseq: int = 0,
    slots: int = 0,
    min_nt: int = 0,
    yield_nt: int = 0,
    fwd_split: bool = False,
):
    """``compile_dhu`` with the per-chunk contractions on 16x16x32 bf16 MFMA.

    Same arguments and launch. Per chunk: ``dv2 = dv + kg @ dh`` (B = dh^T in
    bf16, as Triton's ``b_dh.to(b_k.dtype)``), then the state update
    ``dh * exp2(g_last) + scale * qg^T do - w^T dv2`` as two 64-row halves of K,
    each from two products so ``scale`` applies after the dot as in Triton.
    The state itself stays fp32 in registers. ``bv`` (16, 32 or 64) is the
    V-block width per workgroup, a tunable (``AITER_CONFIG_KDA_CHUNK_BWD``).
    Workgroups are renumbered so the V blocks of one state run on one of the
    ``num_xcds`` XCDs and share its L2 for their common kg / qg / w / g loads.
    ``parts=True`` returns ``(Smem, body)`` for the fused or mixed launcher.
    Only the mixed launcher supplies a precomputed per-CTA sequence span.

    ``seg`` (varlen, ``parts``; for ``compile_dhu_affine``) runs program
    ``slot * H + h`` on slot ``slot`` of ``_affine_slot_span`` (``nseq``
    sequences cut into at most ``slots + nseq`` slots) instead of a whole
    sequence. ``dh0`` then holds bf16 ``A`` ``[NSH][K][K]`` row-major and
    ``dht`` fp32 ``B^T`` ``[NSH][V][K]`` (``NSH = (slots + nseq) * H``)
    of each slot's affine map ``dh_in = A dh_out + B`` of the reverse
    recurrence. ``"b"`` walks from ``dh = 0`` with the real do / dv and
    stores ``B``; ``"a"`` from ``dh = I`` with do = dv = 0 (the ``V``
    columns stand for the K columns of ``A``) and stores ``A``; neither
    stores dh / dv2, and the maps no later step reads (``A`` and ``B`` of a
    sequence's first slot, ``A`` of its last) are skipped. ``"r"`` first
    chains the maps of the slot's later slots into its entry dh (``E <- A
    bf16(E) + B``, from 0 at the sequence's end), then walks the slot from
    there as the plain kernel does, storing dh and dv2. Every ``seg`` program
    runs no chunk unless ``_affine_on(co, nseq, min_nt)``. ``yield_nt``
    (varlen, ``nseq`` sequences) makes the plain kernel run no chunk where
    ``_affine_on(co, nseq, yield_nt)``, so it and ``compile_dhu_affine``
    can both be launched and the device picks the one that walks.

    ``seg="ab"`` runs ``"a"`` and ``"b"`` of one program in one workgroup:
    both walks step through the same staged kg / w / g tiles of each chunk,
    each with its own dh^T, dv2^T and staging tile, and store what the two
    separate programs store, bit for bit (the same products in the same
    order). Its ``Smem`` holds both runs' tiles (one workgroup per CU).

    ``fwd_split`` (``seg`` only) numbers the slots as the forward's
    ``compile_affine_seg_tables`` (see ``_affine_slot_span``).
    """
    assert bv in (16, 32, 64), bv
    assert not fwd_split or seg
    assert seg in ("", "a", "b", "r", "ab"), seg
    AB = seg == "ab"
    assert not AB or (bv == 64 and parts)
    assert not yield_nt or (varlen and not seg and not mixed and nseq > 0)
    assert not seg or (
        varlen
        and parts
        and not mixed
        and nseq > 0
        and not use_initial_state
        and not use_final_state_gradient
        and not transpose_state
    )
    NV = V // bv
    ldb = bv + 4
    KN = _num(k_dtype)
    VN = _num(v_dtype)
    BF = fx.BFloat16
    wave_local = (
        H == 12
        and varlen
        and (not parts or mixed or bool(seg))
        and bv in (16, 32)
        and KN is BF
        and VN is BF
    )
    assert not mixed or (parts and wave_local and num_xcds == 1)
    narrow = wave_local and bv == 16
    # The standalone narrow grid leaves most CUs empty on an imbalanced
    # pack. Use two four-wave teams per V tile, one per K half.
    teams = narrow and not (
        parts or use_initial_state or use_final_state_gradient or transpose_state
    )
    threads = NUM_THREADS * (2 if teams else 1)
    VEC = 4 if narrow or VN is fx.Float32 else 8
    NE = bv * K // threads

    @fx.struct
    class SmemOne:
        kg: fx.Array[fx.BFloat16, BT * LDQ, 16]  # kg[t][k], 16-byte rows
        qgT: fx.Array[fx.BFloat16, K * LDT, 16]  # qg^T[k][t]
        wT: fx.Array[fx.BFloat16, K * LDT, 16]  # w^T[k][t]
        doT: fx.Array[fx.BFloat16, bv * LDT, 16]  # do^T[c][t]
        dv2T: fx.Array[fx.BFloat16, bv * LDT, 16]  # dv2^T[c][t]
        dhT: fx.Array[fx.BFloat16, bv * LDK, 16]  # dh^T[c][k]
        # One fp32 staging tile, reused by every product: it keeps LDS under
        # 80 KB, so two workgroups fit a gfx950 CU.
        c_q: fx.Array[fx.Float32, BT * ldb, 16]
        gl: fx.Array[fx.Float32, K, 16]

    @fx.struct
    class SmemAB:
        kg: fx.Array[fx.BFloat16, BT * LDQ, 16]
        qgT: fx.Array[fx.BFloat16, K * LDT, 16]
        wT: fx.Array[fx.BFloat16, K * LDT, 16]
        doT: fx.Array[fx.BFloat16, bv * LDT, 16]
        dv2T: fx.Array[fx.BFloat16, bv * LDT, 16]  # the B run's dv2^T
        dhT: fx.Array[fx.BFloat16, bv * LDK, 16]  # the B run's dh^T
        c_q: fx.Array[fx.Float32, BT * ldb, 16]
        gl: fx.Array[fx.Float32, K, 16]
        dv2Ta: fx.Array[fx.BFloat16, bv * LDT, 16]  # the A run's dv2^T
        dhTa: fx.Array[fx.BFloat16, bv * LDK, 16]  # the A run's dh^T
        c_qa: fx.Array[fx.Float32, BT * ldb, 16]  # the A run's staging

    Smem = SmemAB if AB else SmemOne

    @ASTRewriter.transform
    def body(
        alloc,
        n_pid,
        pid,
        qg,
        kg,
        w,
        g,
        do,
        dv,
        dht,
        dh,
        dh0,
        dv2,
        cu,
        co,
        T,
        scale,
        span,
    ):
        # Dispatch puts linear workgroup p on XCD p % num_xcds; remap so each
        # XCD gets a contiguous range of (state, V block) programs.
        per_xcd = (n_pid + (num_xcds - 1)) // num_xcds
        tall = n_pid % num_xcds
        tall = (tall == 0).select(fx.Int32(num_xcds), tall)
        xcd = pid % num_xcds
        local = pid // num_xcds
        pid = (xcd < tall).select(
            xcd * per_xcd + local,
            tall * per_xcd + (xcd - tall) * (per_xcd - 1) + local,
        )
        i_v = pid % NV
        i_bh = pid // NV
        b = i_bh // H
        h = i_bh % H
        tid = fx.thread_idx.x
        if const_expr(mixed):
            row0, T_loc, boh = span
        elif const_expr(bool(seg)):
            row0, T_loc, boh, s_first, s_last, s_later = _affine_slot_span(
                _flat(cu, None), _flat(co, None), nseq, slots, b, fwd_split
            )
            seg_on = _affine_on(_flat(co, None), nseq, min_nt)
            T_loc = _sel(seg_on, T_loc, fx.Int32(0))
            s_later = _sel(seg_on, s_later, fx.Int32(0))
        elif const_expr(varlen):
            cu_v = _flat(cu, None)
            bos = ldi(cu_v, b)
            T_loc = ldi(cu_v, b + 1) - bos
            boh = ldi(_flat(co, None), b)
            row0 = bos
        else:
            T_loc = T
            boh = b * ((T + (BT - 1)) // BT)
            row0 = b * T
        NT = (T_loc + (BT - 1)) // BT
        if const_expr(yield_nt > 0):
            NT = _sel(_affine_on(_flat(co, None), nseq, yield_nt), fx.Int32(0), NT)
        if const_expr(seg in ("a", "b", "ab")):
            # A sequence's last slot is entered with dh = 0: only its B counts.
            skip = s_first != 0
            if const_expr(seg == "a"):
                skip = skip | (s_last != 0)
            NT = _sel(skip, fx.Int32(0), NT)
        if const_expr(AB):
            # The A walk of a last slot is skipped (its A stays I): its update
            # is dropped while the B walk runs.
            a_on = s_last == 0
        if const_expr(varlen):
            # An empty sequence runs no chunk; its (unused) prologue prefetch
            # reads the input's first chunk instead, so it stays in range.
            row0 = _sel(NT > 0, row0, fx.Int32(0))
            T_loc = _sel(NT > 0, T_loc, _min(T, fx.Int32(BT)))
        v0 = i_v * bv

        lds = alloc()
        s_kg = _lds(lds.kg.peek(), BT * LDQ)
        s_qgT = _lds(lds.qgT.peek(), K * LDT)
        s_wT = _lds(lds.wT.peek(), K * LDT)
        s_doT = _lds(lds.doT.peek(), bv * LDT)
        s_dv2T = _lds(lds.dv2T.peek(), bv * LDT)
        s_dhT = _lds(lds.dhT.peek(), bv * LDK)
        s_cq = _lds(lds.c_q.peek(), BT * ldb)
        s_gl = _lds(lds.gl.peek(), K)
        cq_tile = fx.make_view(fx.get_iter(s_cq), fx.make_layout((BT, bv), (ldb, 1)))
        if const_expr(AB):
            s_dv2Ta = _lds(lds.dv2Ta.peek(), bv * LDT)
            s_dhTa = _lds(lds.dhTa.peek(), bv * LDK)
            s_cqa = _lds(lds.c_qa.peek(), BT * ldb)
            cqa_tile = fx.make_view(
                fx.get_iter(s_cqa), fx.make_layout((BT, bv), (ldb, 1))
            )
        mma = _Mma(tid % NUM_THREADS if teams else tid)
        k_base = (tid // NUM_THREADS) * 64 if teams else 0

        state_v = _flat(dht, fx.Int64(i_bh) * (K * V))
        h0_v = _flat(dh0, fx.Int64(i_bh) * (K * V))

        def state_idx(kk, vv):
            return vv * K + kk if transpose_state else kk * V + vv

        # The state lives in the MFMA accumulator layout of the two 64-row K
        # halves of the update products: cell e of half hf is state row
        # 64 * hf + st_row[e], column st_col[e]. The update then needs no LDS
        # round trip.
        c_rows = mma.thr.partition_C(fx.make_view(0, fx.make_layout((64, bv), (1, 0))))
        c_cols = mma.thr.partition_C(fx.make_view(0, fx.make_layout((64, bv), (0, 1))))
        NC = NE if teams else NE // 2
        st_row = [fx.get_scalar(c_rows[e]) for e in range_constexpr(NC)]
        st_col = [fx.get_scalar(c_cols[e]) for e in range_constexpr(NC)]

        def cell(e):
            if const_expr(teams):
                return k_base + st_row[e], st_col[e]
            return 64 * (e // NC) + st_row[e % NC], st_col[e % NC]

        # Cells come in fours: rows 4 * (lane // 16) + p of one column
        # (_Mma's 16x16 C layout).
        vec_dh = seg in ("a", "b", "ab") and not teams

        init = []
        for e in range_constexpr(NE):
            if const_expr(use_final_state_gradient):
                kk, cc = cell(e)
                init.append(ldg(state_v, state_idx(kk, v0 + cc), fx.Float32))
            elif const_expr(seg == "a"):
                kk, cc = cell(e)
                init.append(_sel(kk == v0 + cc, fx.Float32(1.0), _zero()))
            else:
                init.append(_zero())
        # "ab": the A walk's state follows the B walk's in the carry.
        NSA = NE if AB else 0
        for e in range_constexpr(NSA):
            kk, cc = cell(e)
            init.append(_sel(kk == v0 + cc, fx.Float32(1.0), _zero()))

        if const_expr(seg == "r"):
            # Entry dh of this slot: chain the maps of the later slots of the
            # sequence, last first, on this workgroup's V columns.
            NAV = 64 * K // 8 // threads
            cpf4 = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.Float32)
            cp8 = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.BFloat16)
            for t_s, e_st in range(0, s_later, 1, init=init):
                i_q = (b + s_later - fx.Int32(t_s)) * H + h
                gpu.barrier()
                for e in range_constexpr(NE):
                    kk, cc = cell(e)
                    lds_st(s_dhT, cc * LDK + kk, e_st[e], BF)
                b3 = _bview(dht, fx.Int64(i_q) * (V * K), (V, K // 4, 4), (K, 4, 1))
                # B^T rows: a lane's 4 cells are K rows kk .. kk + 3 of one
                # column, contiguous in B^T; loaded before the products.
                bq = []
                for g4 in range_constexpr(NE // 4):
                    kk, cc = cell(4 * g4)
                    bq.append(
                        _load_vec(
                            cpf4, fx.slice(b3, (v0 + cc, kk // 4, None)), 4, fx.Float32
                        )
                    )
                e_new = []
                for half in range_constexpr(2):
                    if const_expr(half > 0):
                        gpu.barrier()
                    a3 = _view3(
                        dh0,
                        fx.Int64(i_q) * (K * K) + half * 64 * K,
                        64,
                        K,
                        K,
                        fx.BFloat16,
                    )
                    for e in range_constexpr(NAV):
                        v_ = tid + e * threads
                        r_ = v_ // (K // 8)
                        c8 = v_ % (K // 8)
                        vals = _load_vec(cp8, fx.slice(a3, (r_, c8, None)), 8, BF)
                        _lds_st_bf16(
                            s_kg, r_ * LDQ + c8 * 8, [vals[p] for p in range(8)]
                        )
                    gpu.barrier()
                    acc_e = mma.acc(cq_tile)
                    mma.gemm(acc_e, s_kg, LDQ, s_dhT, LDK, bv, K)
                    for e in range_constexpr(NC):
                        g4 = (half * NC + e) // 4
                        e_new.append(acc_e[e] + fx.Vector(bq[g4])[e % 4])
                res_s = yield e_new
            init = _results(res_s, NE)

        # The kg / qg / w tiles of the next chunk (in time order, the previous
        # one) are loaded into registers while the current chunk computes, so
        # the serial chunk chain does not wait on their global loads.
        NVT = BT * (K // 8) // threads  # 128-bit loads per thread per tile
        cp8 = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.BFloat16)

        def tile_coord(e, transpose):
            """(row, 8-column group) of this thread's e-th vector of a tile.

            A thread holds 4 rows (2 with two teams) of one 8-column group, so the
            transposed LDS write packs its rows per column into one b64 (b32) and
            the row-major one writes each row as one b128. Row-major (kg): 16
            lanes cover one row's 16 column groups. Transposed (qg / w): a
            half wave covers 8 row groups x 4 column groups and the other half
            the next 4 columns, so a load reads 8 rows of 128 contiguous bytes,
            and a half wave's b64 column writes (rows 8 bytes apart, columns
            8 * LDT elements apart) fall on distinct banks.
            """
            if const_expr(transpose):
                wv = tid // 64
                ln = tid % 64
                rg = (ln // 4) % 8 + 8 * (wv // 2)
                cg = ln % 4 + 4 * (ln // 32) + 8 * (wv % 2)
                return rg * NVT + e, cg
            return (tid // (K // 8)) * NVT + e, tid % (K // 8)

        # Only the reverse walk's prologue can load a partial *last* chunk.
        # All live lookaheads are full. For the unused lookahead at it=0
        # keep rows in range even if the whole sequence is shorter than BT.
        if const_expr(wave_local):
            next_valid = _min(T_loc, fx.Int32(BT))

        def next_rows(coord, count):
            rows = []
            for e in range_constexpr(count):
                row, _ = coord(e)
                rows.append(_sel(row < next_valid, row, 0))
            return rows

        if const_expr(wave_local):
            kg_rows = next_rows(lambda e: tile_coord(e, False), NVT)
            qw_rows = next_rows(lambda e: tile_coord(e, True), NVT)

        def tile_regs(tensor, it_, transpose, ahead=False):
            t0_, nv_ = _chunk(it_, T_loc)
            v3 = _view3(
                tensor,
                (fx.Int64(row0 + t0_) * H + fx.Int64(h)) * K,
                BT,
                H * K,
                K,
                fx.BFloat16,
            )
            out = []
            for e in range_constexpr(NVT):
                t_, cv_ = tile_coord(e, transpose)
                if const_expr(wave_local and ahead):
                    row = qw_rows[e] if transpose else kg_rows[e]
                else:
                    row = _sel(t_ < nv_, t_, 0)
                out.append(_load_vec(cp8, fx.slice(v3, (row, cv_, None)), 8, BF))
            return out

        # Rows past the chunk hold row 0 instead of zeros: every product they
        # enter meets a zeroed do / dv2 row or feeds a dropped dv2 row, so the
        # tiles move to LDS without per-element selects.
        def tile_store(vecs, it_, dst, ld_dst, transpose):
            t_, cv_ = tile_coord(0, transpose)
            vals = [fx.Vector(vecs[e]) for e in range(NVT)]
            if const_expr(transpose):
                for p in range_constexpr(8):
                    off = (cv_ * 8 + p) * ld_dst + t_
                    if const_expr(teams):
                        atom = fx.make_copy_atom(fx.UniversalCopy32b(), BF)
                        frag = fx.make_rmem_tensor(2, BF)
                        pair = [vals[0][p], vals[1][p]]
                        frag.store(fx.Vector.from_elements(pair, dtype=BF))
                        v2 = fx.make_view(
                            fx.get_iter(dst) + off, fx.make_layout((1, 2), (2, 1))
                        )
                        fx.copy(atom, frag, fx.slice(v2, (0, None)))
                    else:
                        _lds_st_bf16(dst, off, [vals[e][p] for e in range(NVT)])
            else:
                for e in range_constexpr(NVT):
                    _lds_st_bf16(
                        dst, (t_ + e) * ld_dst + cv_ * 8, [vals[e][p] for p in range(8)]
                    )

        # In standalone BF16 BV16, one b64 vector per lane covers [64, 16]
        # exactly once. With b128 the last two waves would wrap onto the
        # first two waves' do/dv loads, dv2 adds and stores.
        CVN = bv // VEC
        NDV = max(1, BT * CVN // NUM_THREADS)
        cpv = fx.make_copy_atom(
            fx.rocdl.BufferCopy64b() if narrow else fx.rocdl.BufferCopy128b(), VN
        )

        def vt_coord(e):
            i_ = (tid + e * NUM_THREADS) % (BT * CVN)
            return i_ // CVN, i_ % CVN

        if const_expr(wave_local):
            v_rows = next_rows(vt_coord, NDV)

        def vt_view(tensor, it_):
            t0_, _ = _chunk(it_, T_loc)
            base = (fx.Int64(row0 + t0_) * H + fx.Int64(h)) * V + fx.Int64(v0)
            return _bview(tensor, base, (BT, CVN, VEC), (H * V, VEC, 1))

        def vt_store(view, t_, cv_, values):
            if const_expr(narrow):
                frag = fx.make_rmem_tensor(4, BF)
                frag.store(_bf4(values))
                fx.copy(cpv, frag, fx.slice(view, (t_, cv_, None)))
            else:
                _stv(view, t_, cv_ * VEC, values, VN)

        def vt_regs(tensor, it_, ahead=False):
            _, nv_ = _chunk(it_, T_loc)
            v3 = vt_view(tensor, it_)
            out = []
            for e in range_constexpr(NDV):
                t_, cv_ = vt_coord(e)
                if const_expr(wave_local and ahead):
                    row = v_rows[e]
                else:
                    row = _sel(t_ < nv_, t_, 0)
                out.append(_load_vec(cpv, fx.slice(v3, (row, cv_, None)), VEC, VN))
            return out

        def gl_reg(it_, ahead=False):
            t0_, nv_ = _chunk(it_, T_loc)
            if const_expr(wave_local and ahead):
                nv_ = next_valid
            row = fx.Int64(row0 + t0_ + nv_ - 1)
            return ldg(_flat(g, (row * H + fx.Int64(h)) * K), tid % K, fx.Float32)

        def team_vt(it_, ahead=False):
            # Both teams use the same [64, 16] coordinates. Only team 0
            # needs dv; only team 1 publishes do to the entire workgroup.
            _, nv_ = _chunk(it_, T_loc)
            t_, cv_ = vt_coord(0)
            row = v_rows[0] if ahead else _sel(t_ < nv_, t_, 0)
            frag = fx.make_rmem_tensor(4, BF)
            if tid < NUM_THREADS:
                fx.copy(cpv, fx.slice(vt_view(dv, it_), (row, cv_, None)), frag)
            else:
                fx.copy(cpv, fx.slice(vt_view(do, it_), (row, cv_, None)), frag)
            return [frag.load()]

        # seg "a" (do = dv = 0) reads no qg / do / dv.
        use_q = seg != "a"
        NQT = NVT if use_q else 0
        NDQ = NDV if use_q else 0

        def prefetch(it_):
            if const_expr(not use_q):
                return (
                    tile_regs(kg, it_, False) + tile_regs(w, it_, True) + [gl_reg(it_)]
                )
            return (
                tile_regs(kg, it_, False)
                + tile_regs(qg, it_, True)
                + tile_regs(w, it_, True)
                + (team_vt(it_) if teams else vt_regs(do, it_) + vt_regs(dv, it_))
                + [gl_reg(it_)]
            )

        def publish_do(vt_r, nvalid):
            for e in range_constexpr(NDV):
                t_, cv_ = vt_coord(e)
                ok = t_ < nvalid
                vals = fx.Vector(vt_r[e])
                for p in range_constexpr(VEC):
                    x = vals[p] if VN is fx.Float32 else vals[p].to(fx.Float32)
                    lds_st(s_doT, (cv_ * VEC + p) * LDT + t_, _sel(ok, x, _zero()), BF)

        def produce_dv2(dv_r, t0, nvalid):
            # dv2 = dv + kg @ dh
            acc = mma.acc(cq_tile)
            mma.gemm(acc, s_kg, LDQ, s_dhT, LDK, bv, K)
            mma.store(acc, cq_tile)
            if const_expr(AB):
                # The A walk's dv2 = kg @ dh_A, into its own staging tile,
                # published by the same barrier.
                acc_a = mma.acc(cqa_tile)
                mma.gemm(acc_a, s_kg, LDQ, s_dhTa, LDK, bv, K)
                mma.store(acc_a, cqa_tile)
            # Four vectors per row, one per lane: vt_coord reads row tid//4.
            # _Mma assigns those same 16 rows to wave tid//64 for every
            # 16-column tile. Its LDS stores and reads are wave-local; the
            # barrier publishing s_dv2T to the other waves below must stay.
            if const_expr(not wave_local):
                gpu.barrier()
            # Rows past the chunk fall outside the descriptor's range and are
            # dropped by the hardware: no branches before the next loads.
            dv2_b = _flat_bounded(
                dv2,
                (fx.Int64(row0 + t0) * H + fx.Int64(h)) * V + fx.Int64(v0),
                (nvalid - 1) * (H * V) + bv,
                VN,
            )
            dv2_3 = fx.Tensor(
                fx.make_view(
                    fx.get_iter(dv2_b),
                    fx.make_layout((BT, bv // VEC, VEC), (H * V, VEC, 1)),
                )
            )
            for e in range_constexpr(NDV):
                t_, cv_ = vt_coord(e)
                ok = t_ < nvalid
                cq = _lds_row(s_cq, t_ * ldb + cv_ * VEC, VEC, fx.Float32)
                if const_expr(use_q):
                    vals = fx.Vector(dv_r[e])
                out = []
                for p in range_constexpr(VEC):
                    if const_expr(use_q):
                        x = vals[p] if VN is fx.Float32 else vals[p].to(fx.Float32)
                        val = _sel(ok, cq[p] + x, _zero())
                    else:
                        val = _sel(ok, cq[p], _zero())
                    lds_st(s_dv2T, (cv_ * VEC + p) * LDT + t_, val, BF)
                    out.append(val)
                if const_expr(seg in ("", "r")):
                    vt_store(dv2_3, t_, cv_, out)
                if const_expr(AB):
                    # The A walk's dv2 (do = dv = 0), as the "a" program forms it.
                    cqa = _lds_row(s_cqa, t_ * ldb + cv_ * VEC, VEC, fx.Float32)
                    for p in range_constexpr(VEC):
                        val_a = _sel(ok, cqa[p], _zero())
                        lds_st(s_dv2Ta, (cv_ * VEC + p) * LDT + t_, val_a, BF)

        def query_product(base_k):
            acc_q = mma.acc(cq_tile)
            mma.gemm(
                acc_q,
                _offset_view(s_qgT, base_k * LDT, 64 * LDT),
                LDT,
                s_doT,
                LDT,
                bv,
                BT,
            )
            return acc_q

        NPF = NVT + NQT + NVT + (1 if teams else 2 * NDQ) + 1
        it_first = _sel(NT > 0, NT - 1, fx.Int32(0))
        for i, st in range(0, NT, 1, init=init + prefetch(it_first)):
            it = NT - 1 - fx.Int32(i)
            t0, nvalid = _chunk(it, T_loc)
            gpu.barrier()
            dh_v = _flat(dh, ((fx.Int64(boh + it)) * H + fx.Int64(h)) * (K * V))
            if const_expr(vec_dh):
                # The maps store no dh: each 4 cells (rows kk .. kk + 3 of one
                # column) go to dh^T in one b64 write.
                for g4 in range_constexpr(NE // 4):
                    kk, cc = cell(4 * g4)
                    _lds_st_bf16(
                        s_dhT,
                        cc * LDK + kk,
                        [fx.Float32(st[4 * g4 + p]).to(BF) for p in range(4)],
                    )
                    if const_expr(AB):
                        _lds_st_bf16(
                            s_dhTa,
                            cc * LDK + kk,
                            [fx.Float32(st[NE + 4 * g4 + p]).to(BF) for p in range(4)],
                        )
            else:
                for e in range_constexpr(NE):
                    kk, cc = cell(e)
                    if const_expr(seg in ("", "r")):
                        stg(dh_v, kk * V + v0 + cc, st[e], KN)
                    lds_st(s_dhT, cc * LDK + kk, st[e], BF)
            pf = st[NE + NSA :]
            tile_store(pf[0:NVT], it, s_kg, LDQ, False)
            if const_expr(use_q):
                tile_store(pf[NVT : 2 * NVT], it, s_qgT, LDT, True)
            tile_store(pf[NVT + NQT : 2 * NVT + NQT], it, s_wT, LDT, True)
            # In team mode the same prefetch slot has dv or do by wave.
            o_v = 2 * NVT + NQT
            vt_r = pf[o_v : o_v + NDQ]
            if const_expr(teams):
                if tid >= NUM_THREADS:
                    publish_do(vt_r, nvalid)
            elif const_expr(seg != "a"):
                publish_do(vt_r, nvalid)
            if tid < K:
                # All V columns use the same fp32 decay. Compute it before
                # the products rather than on the recurrent update edge.
                gl = fx.Float32(pf[NPF - 1])
                lds_st(s_gl, tid, _decay(gl) if wave_local else gl)
            it_next = (it > 0).select(it - 1, 0)
            # dv is still read below, so its next tile is loaded after the
            # dv2 pass: loaded now it would need other registers and a copy
            # at the loop edge, and that copy waits for every load in flight.
            pf_next = (
                tile_regs(kg, it_next, False, True)
                + (tile_regs(qg, it_next, True, True) if use_q else [])
                + tile_regs(w, it_next, True, True)
                + ([] if teams or not use_q else vt_regs(do, it_next, True))
            )
            gl_next = gl_reg(it_next, True)
            gpu.barrier()

            if const_expr(teams):
                # Only team 0 forms dv2. Team 1 can start its independent
                # upper-half query product without waiting for that chain.
                if tid < NUM_THREADS:
                    produce_dv2(vt_r, t0, nvalid)
                team_q = query_product(k_base)
                dv_next = team_vt(it_next, True)
            elif const_expr(not use_q):
                produce_dv2(None, t0, nvalid)
                dv_next = []
            else:
                dv_r = pf[o_v + NDV : o_v + 2 * NDV]
                produce_dv2(dv_r, t0, nvalid)
                dv_next = vt_regs(dv, it_next, True)
            gpu.barrier()

            # dh = dh * exp2(g_last) + scale * qg^T do - w^T dv2, by K halves
            new_st = []
            for half in range_constexpr(1 if teams else 2):
                base_k = k_base if teams else half * 64
                if const_expr(teams):
                    acc_q = team_q
                elif const_expr(seg != "a"):
                    acc_q = query_product(base_k)
                acc_w = mma.acc(cq_tile)
                mma.gemm(
                    acc_w,
                    _offset_view(s_wT, base_k * LDT, 64 * LDT),
                    LDT,
                    s_dv2T,
                    LDT,
                    bv,
                    BT,
                )
                for e in range_constexpr(NC):
                    kk, _ = cell(half * NC + e)
                    gl_k = lds_ld(s_gl, kk)
                    decay = gl_k if wave_local else _decay(gl_k)
                    if const_expr(seg == "a"):
                        upd = -acc_w[e]
                    else:
                        upd = acc_q[e] * scale - acc_w[e]
                    new_st.append(st[half * NC + e] * decay + upd)
            if const_expr(AB):
                # The A walk's update, as the "a" program's: -w^T dv2_A.
                new_a = []
                for half in range_constexpr(2):
                    base_k = half * 64
                    acc_w = mma.acc(cq_tile)
                    mma.gemm(
                        acc_w,
                        _offset_view(s_wT, base_k * LDT, 64 * LDT),
                        LDT,
                        s_dv2Ta,
                        LDT,
                        bv,
                        BT,
                    )
                    for e in range_constexpr(NC):
                        kk, _ = cell(half * NC + e)
                        gl_k = lds_ld(s_gl, kk)
                        decay = gl_k if wave_local else _decay(gl_k)
                        upd = -acc_w[e]
                        old = st[NE + half * NC + e]
                        new_a.append(_sel(a_on, old * decay + upd, old))
                new_st = new_st + new_a
            res = yield new_st + pf_next + dv_next + [gl_next]
        res_all = _results(res, NE + NSA + NPF)
        final = res_all[:NE]
        final_a = res_all[NE : NE + NSA]
        if const_expr(use_initial_state):
            for e in range_constexpr(NE):
                kk, cc = cell(e)
                stg(h0_v, state_idx(kk, v0 + cc), final[e], fx.Float32)
        if const_expr(seg in ("a", "ab")):
            # Also for the skipped slots: a sequence's last slot keeps A = I,
            # which the replay's chain reads (its B is the real map).
            # bf16, as the replay's product reads it.
            fin_a = final_a if AB else final
            a_v = _flat(dh0, fx.Int64(i_bh) * (K * K))
            for e in range_constexpr(NE):
                kk, cc = cell(e)
                stg(a_v, kk * K + v0 + cc, fin_a[e], BF)
        if const_expr(seg in ("b", "ab")):
            # B^T [V][K]: a lane's 4 cells are one b128 piece of a row.
            cpf4 = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.Float32)
            b3 = _bview(dht, fx.Int64(i_bh) * (V * K), (V, K // 4, 4), (K, 4, 1))
            for g4 in range_constexpr(NE // 4):
                kk, cc = cell(4 * g4)
                frag = fx.make_rmem_tensor(4, fx.Float32)
                frag.store(
                    fx.Vector.from_elements(
                        [fx.Float32(final[4 * g4 + p]) for p in range(4)],
                        dtype=fx.Float32,
                    )
                )
                fx.copy(cpf4, frag, fx.slice(b3, (v0 + cc, kk // 4, None)))

    if parts:
        return Smem, body

    @flyc.kernel(name="kda_bwd_dhu_mfma_flydsl")
    def kernel(
        qg: fx.Tensor,
        kg: fx.Tensor,
        w: fx.Tensor,
        g: fx.Tensor,
        do: fx.Tensor,
        dv: fx.Tensor,
        dht: fx.Tensor,
        dh: fx.Tensor,
        dh0: fx.Tensor,
        dv2: fx.Tensor,
        cu: fx.Tensor,
        co: fx.Tensor,
        T: fx.Int32,
        scale: fx.Float32,
    ):
        body(
            lambda: fx.SharedAllocator().allocate(Smem),
            fx.Int32(fx.grid_dim.y) * NV,
            fx.Int32(fx.block_idx.y) * NV + fx.Int32(fx.block_idx.x),
            qg,
            kg,
            w,
            g,
            do,
            dv,
            dht,
            dh,
            dh0,
            dv2,
            cu,
            co,
            T,
            scale,
            None,
        )

    @flyc.jit
    def launch(
        qg: fx.Tensor,
        kg: fx.Tensor,
        w: fx.Tensor,
        g: fx.Tensor,
        do: fx.Tensor,
        dv: fx.Tensor,
        dht: fx.Tensor,
        dh: fx.Tensor,
        dh0: fx.Tensor,
        dv2: fx.Tensor,
        cu: fx.Tensor,
        co: fx.Tensor,
        T: fx.Int32,
        scale: fx.Float32,
        NBH: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(qg, kg, w, g, do, dv, dht, dh, dh0, dv2, cu, co, T, scale).launch(
            grid=(V // bv, NBH, 1), block=(threads, 1, 1), stream=stream
        )

    return launch


def _dhu_column_task(cu, n, pid):
    """Map a physical block to a complete reverse walk, without a host plan."""
    # Load all boundaries together. Derive the same exclusive chunk prefix
    # as the device tables, avoiding dependent cu/co loads after selection.
    starts = [ldi(cu, fx.Int32(i)) for i in range(n + 1)]
    lengths = [starts[i + 1] - starts[i] for i in range(n)]
    chunks = [(length + (BT - 1)) // BT for length in lengths]
    largest = chunks[0]
    runner = fx.Int32(0)
    winner = fx.Int32(0)
    for i in range(1, n):
        count = chunks[i]
        larger = count > largest
        runner = _sel(larger, largest, _sel(count > runner, count, runner))
        winner = _sel(larger, fx.Int32(i), winner)
        largest = _sel(larger, count, largest)

    # The runner-up stays wide. Allow an extra 1/12 of its walk for the
    # added V traffic; require at least four chunks of absolute headroom
    # so small length differences alone don't double the longest grid.
    # One sequence occupies 48 wide or 96 narrow CTAs (H=12, V=128).
    gap = largest - runner
    extra = _sel((gap >= 4) & (gap * 12 > runner), fx.Int32(48), fx.Int32(0))
    narrow_count = extra * 2
    wide_count = fx.Int32(n * 48) - extra
    # Place the longest walk first. Remap each population independently
    # across eight XCDs so that adjacent V tiles can share the common loads.
    xcd = pid % 8
    narrow_pid = winner * 96 + xcd * 12 + pid // 8
    compact = xcd * (wide_count // 8) + (pid - narrow_count) // 8
    wide_pid = compact + _sel(compact >= winner * 48, extra, fx.Int32(0))
    seq = _sel(pid < narrow_count, winner, wide_pid // 48)
    row0, length, boh = starts[0], lengths[0], fx.Int32(0)
    prefix = fx.Int32(0)
    for i in range(1, n):
        prefix = prefix + chunks[i - 1]
        row0 = _sel(seq == i, starts[i], row0)
        length = _sel(seq == i, lengths[i], length)
        boh = _sel(seq == i, prefix, boh)
    span = (row0, length, boh)
    return narrow_count, narrow_count + wide_count, narrow_pid, wide_pid, span


@functools.cache
def compile_dhu_mfma_skew(n: int, yield_nt: int = 0):
    """H12 saved-state training: split only the critical chain along V.

    One fixed-size grid for each N, including graph replays that change
    sequence lengths. No workgroup produces a state for another workgroup.
    ``yield_nt``: no workgroup walks where ``_affine_on(co, n, yield_nt)``
    (``compile_dhu_affine`` does), as ``compile_dhu_mfma``'s.
    """
    assert n in (3, 4)
    bf = torch.bfloat16
    # Pass linear logical IDs; _dhu_column_task already did the XCD remap.
    S16, walk16 = compile_dhu_mfma(
        12, bf, bf, False, False, False, True, 16, num_xcds=1, parts=True, mixed=True
    )
    S32, walk32 = compile_dhu_mfma(
        12, bf, bf, False, False, False, True, 32, num_xcds=1, parts=True, mixed=True
    )

    @fx.union
    class Smem:
        narrow: S16
        wide: S32

    @flyc.kernel(name="kda_bwd_dhu_mfma_flydsl")
    def kernel(
        qg: fx.Tensor,
        kg: fx.Tensor,
        w: fx.Tensor,
        g: fx.Tensor,
        do: fx.Tensor,
        dv: fx.Tensor,
        dht: fx.Tensor,
        dh: fx.Tensor,
        dh0: fx.Tensor,
        dv2: fx.Tensor,
        cu: fx.Tensor,
        co: fx.Tensor,
        T: fx.Int32,
        scale: fx.Float32,
    ):
        pid = fx.Int32(fx.block_idx.x)
        limit, active, narrow_id, wide_id, span = _dhu_column_task(
            _flat(cu, None), n, pid
        )
        if const_expr(yield_nt > 0):
            off = _affine_on(_flat(co, None), n, yield_nt)
            limit = _sel(off, fx.Int32(0), limit)
            active = _sel(off, fx.Int32(0), active)
        lds = fx.SharedAllocator().allocate(Smem)
        if pid < limit:
            walk16(
                lambda: lds.narrow,
                fx.Int32(n * 96),
                narrow_id,
                qg,
                kg,
                w,
                g,
                do,
                dv,
                dht,
                dh,
                dh0,
                dv2,
                cu,
                co,
                T,
                scale,
                span,
            )
        else:
            if pid < active:
                walk32(
                    lambda: lds.wide,
                    fx.Int32(n * 48),
                    wide_id,
                    qg,
                    kg,
                    w,
                    g,
                    do,
                    dv,
                    dht,
                    dh,
                    dh0,
                    dv2,
                    cu,
                    co,
                    T,
                    scale,
                    span,
                )

    @flyc.jit
    def launch(
        qg: fx.Tensor,
        kg: fx.Tensor,
        w: fx.Tensor,
        g: fx.Tensor,
        do: fx.Tensor,
        dv: fx.Tensor,
        dht: fx.Tensor,
        dh: fx.Tensor,
        dh0: fx.Tensor,
        dv2: fx.Tensor,
        cu: fx.Tensor,
        co: fx.Tensor,
        T: fx.Int32,
        scale: fx.Float32,
        NBH: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(qg, kg, w, g, do, dv, dht, dh, dh0, dv2, cu, co, T, scale).launch(
            grid=((n + 1) * 48, 1, 1), block=(NUM_THREADS, 1, 1), stream=stream
        )

    return launch


# The segmented dhu's maps run each slot's A and B walks in one workgroup
# (compile_dhu_mfma(seg="ab"), one round of workgroups) instead of one
# workgroup per walk (two rounds on 256 CUs). Same products, same order;
# MI355X, H12, the step 11 - 13 packs: maps 204 -> 177.5 us per launch.
_DHU_MAPS_FUSED = True


@functools.cache
def compile_dhu_affine(
    H: int,
    bv: int,
    nseq: int,
    slots: int,
    min_nt: int,
    num_xcds: int = 8,
    fwd_maps: bool = False,
):
    """Segmented dhu for ``nseq`` packed sequences: ``(maps, replay)``.

    Only where the longest sequence has at least ``min_nt`` chunks
    (``_affine_on``, decided on the device); otherwise both return at once
    and ``compile_dhu_mfma(yield_nt=min_nt)``, launched as well, walks.

    The sequences are cut into at most ``NS = slots + nseq`` slots
    (``_affine_slot_span``). ``maps`` builds every slot's affine map of the
    reverse recurrence into ``ab``: one workgroup per (slot, head, V block)
    runs ``compile_dhu_mfma(seg="ab")``, both walks of the slot (with
    ``_DHU_MAPS_FUSED`` off, the first ``NS * H * V // bv`` workgroups run
    ``seg="a"`` and the rest ``seg="b"``);
    ``replay`` (``seg="r"``) chains each slot's entry dh from them and
    walks the slots in parallel, writing dh and dv2 where the serial kernel
    does. bf16 inputs, ``varlen`` tables ``cu`` / ``co``. Both launch as
    ``(qg, kg, w, g, do, dv, dh, ab, bb, dv2, cu, co, T, scale, stream)``:
    ``ab`` bf16 ``[NS * H, K, K]`` (``A``), ``bb`` fp32 ``[NS * H, V, K]``
    (``B^T``).

    ``fwd_maps``: ``ab`` holds the forward's maps of the same slots (its
    ``compile_seg_rec("ab", store_at=True)``, the transposes of the forward
    maps, which are the reverse recurrence's ``A``); the slots follow the
    forward's split (``slots`` its target) and ``maps`` builds only ``B``
    (``seg="b"``, one workgroup per slot, head and V block).
    """
    bf = torch.bfloat16
    NSH = (slots + nseq) * H
    NV = V // bv
    n_prog = NSH * NV
    kw = {"parts": True, "nseq": nseq, "slots": slots, "min_nt": min_nt}
    if fwd_maps:
        kw["fwd_split"] = True
    SA, body_a = compile_dhu_mfma(
        H, bf, bf, False, False, False, True, bv, num_xcds, seg="a", **kw
    )
    SB, body_b = compile_dhu_mfma(
        H, bf, bf, False, False, False, True, bv, num_xcds, seg="b", **kw
    )
    SR, body_r = compile_dhu_mfma(
        H, bf, bf, False, False, False, True, bv, num_xcds, seg="r", **kw
    )
    fused = _DHU_MAPS_FUSED and bv == 64 and not fwd_maps
    if fused:
        SAB, body_ab = compile_dhu_mfma(
            H, bf, bf, False, False, False, True, bv, num_xcds, seg="ab", **kw
        )

    @fx.union
    class Smem:
        a: SA
        b: SB

    @flyc.kernel(name="kda_bwd_dhu_affine_maps_flydsl")
    def maps_kernel(
        qg: fx.Tensor,
        kg: fx.Tensor,
        w: fx.Tensor,
        g: fx.Tensor,
        do: fx.Tensor,
        dv: fx.Tensor,
        dh: fx.Tensor,
        ab: fx.Tensor,
        bb: fx.Tensor,
        dv2: fx.Tensor,
        cu: fx.Tensor,
        co: fx.Tensor,
        T: fx.Int32,
        scale: fx.Float32,
    ):
        pid = fx.Int32(fx.block_idx.x)
        lds = fx.SharedAllocator().allocate(SB if fwd_maps else SAB if fused else Smem)
        args = (qg, kg, w, g, do, dv, bb, dh, ab, dv2, cu, co, T, scale, None)
        if _affine_on(_flat(co, None), nseq, min_nt):
            if const_expr(fwd_maps):
                body_b(lambda: lds, fx.Int32(n_prog), pid, *args)
            elif const_expr(fused):
                body_ab(lambda: lds, fx.Int32(n_prog), pid, *args)
            elif pid < n_prog:
                body_a(lambda: lds.a, fx.Int32(n_prog), pid, *args)
            else:
                body_b(lambda: lds.b, fx.Int32(n_prog), pid - n_prog, *args)

    @flyc.kernel(name="kda_bwd_dhu_affine_replay_flydsl")
    def replay_kernel(
        qg: fx.Tensor,
        kg: fx.Tensor,
        w: fx.Tensor,
        g: fx.Tensor,
        do: fx.Tensor,
        dv: fx.Tensor,
        dh: fx.Tensor,
        ab: fx.Tensor,
        bb: fx.Tensor,
        dv2: fx.Tensor,
        cu: fx.Tensor,
        co: fx.Tensor,
        T: fx.Int32,
        scale: fx.Float32,
    ):
        body_r(
            lambda: fx.SharedAllocator().allocate(SR),
            fx.Int32(n_prog),
            fx.Int32(fx.block_idx.x),
            qg,
            kg,
            w,
            g,
            do,
            dv,
            bb,
            dh,
            ab,
            dv2,
            cu,
            co,
            T,
            scale,
            None,
        )

    @flyc.jit
    def maps(
        qg: fx.Tensor,
        kg: fx.Tensor,
        w: fx.Tensor,
        g: fx.Tensor,
        do: fx.Tensor,
        dv: fx.Tensor,
        dh: fx.Tensor,
        ab: fx.Tensor,
        bb: fx.Tensor,
        dv2: fx.Tensor,
        cu: fx.Tensor,
        co: fx.Tensor,
        T: fx.Int32,
        scale: fx.Float32,
        stream: fx.Stream,
    ):
        maps_kernel(qg, kg, w, g, do, dv, dh, ab, bb, dv2, cu, co, T, scale).launch(
            grid=((1 if fused or fwd_maps else 2) * n_prog, 1, 1),
            block=(NUM_THREADS, 1, 1),
            stream=stream,
        )

    @flyc.jit
    def replay(
        qg: fx.Tensor,
        kg: fx.Tensor,
        w: fx.Tensor,
        g: fx.Tensor,
        do: fx.Tensor,
        dv: fx.Tensor,
        dh: fx.Tensor,
        ab: fx.Tensor,
        bb: fx.Tensor,
        dv2: fx.Tensor,
        cu: fx.Tensor,
        co: fx.Tensor,
        T: fx.Int32,
        scale: fx.Float32,
        stream: fx.Stream,
    ):
        replay_kernel(qg, kg, w, g, do, dv, dh, ab, bb, dv2, cu, co, T, scale).launch(
            grid=(n_prog, 1, 1), block=(NUM_THREADS, 1, 1), stream=stream
        )

    return maps, replay


@functools.cache
def compile_dhu_mfma_wcol(
    H: int,
    k_dtype: torch.dtype,
    v_dtype: torch.dtype,
    use_initial_state: bool,
    use_final_state_gradient: bool,
    transpose_state: bool,
    varlen: bool = False,
    bv: int = BV,
    num_xcds: int = 8,
):
    """``compile_dhu_mfma`` for many states: same arguments, math and launch.

    Per chunk: ``dv2 = dv + kg @ dh`` (B = dh^T in
    bf16, as Triton's ``b_dh.to(b_k.dtype)``), then the state update
    ``dh * exp2(g_last) + scale * qg^T do - w^T dv2``, each half of the update
    from two products so ``scale`` applies after the dot as in Triton.

    Each wave owns 16 columns of the ``bv``-wide V block (``bv / 16`` waves)
    and every row of K and of the chunk, so nothing but the shared kg / qg / w
    tiles crosses waves: ``kg @ dh`` and ``w^T dv2`` take their B operand
    straight from the other product's accumulator (an MFMA 16 x 16 C fragment,
    rows 4 * (lane // 16) + j of column lane % 16, is the B fragment of K-rows
    4 * (lane // 16) + j: the same registers) and the fp32 state lives in the
    update's accumulators. bf16 ``do`` / ``dv`` move as b128 rows into a
    per-wave LDS region and come back as B fragments by transposed reads; the
    wave then reuses its region to stage the bf16 ``dh`` snapshot as column
    runs and stores it in 4-column row pieces. fp32 ``do`` / ``dv`` / ``dh``
    go to and from global memory in fragment order instead. Products over
    pairs of 16-row tiles run as 16x16x32 MFMAs. One barrier pair per chunk
    publishes the next chunk's prefetched tiles. ``bv`` (16, 32 or 64) is the
    V-block width per workgroup, a tunable (``AITER_CONFIG_KDA_CHUNK_BWD``).
    Workgroups are renumbered so the V blocks of one state run on one of the
    ``num_xcds`` XCDs and share its L2 for their common kg / qg / w / g loads.

    Compiled for 2 waves per SIMD (<= 256 registers a lane, <= 72 KB LDS), so
    two workgroups share a CU: slower than ``compile_dhu_mfma`` while every
    program has a CU of its own, faster once they outnumber the CUs (B8
    T2048 varlen, 1536 programs).
    """
    assert bv in (16, 32, 64), bv
    NV = V // bv
    NW = bv // 16  # waves; wave w owns V columns [16 w, 16 w + 16) of the block
    NTH = 64 * NW
    KN = _num(k_dtype)
    VN = _num(v_dtype)
    BF = fx.BFloat16
    MK = K // 16  # 16-row K tiles of the state
    MT = BT // 16  # 16-row token tiles of the chunk
    # Per-wave region (bf16): do[t][16] and dv[t][16], then the wave's dh
    # snapshot as dh^T[16][LDD]. LDD = K + 16 puts the 16 columns' runs 8
    # banks apart; RW * 2 bytes is 64 past a multiple of 256 so the b128 row
    # writes into neighbouring regions take different banks.
    STAGE = VN is BF and KN is BF
    LDD = K + 16
    RW = (max(2 * BT * 16, 16 * LDD) + 95) // 128 * 128 + 32
    NCV = BT * (bv // 8) // NTH  # b128 do / dv vectors per thread

    @fx.struct
    class Smem:
        kg: fx.Array[fx.BFloat16, BT * LDQ, 16]  # kg[t][k]
        qg: fx.Array[fx.BFloat16, BT * LDQ, 16]  # qg[t][k], read transposed
        w: fx.Array[fx.BFloat16, BT * LDQ, 16]  # w[t][k], read transposed
        gl: fx.Array[fx.Float32, K, 16]
        cols: fx.Array[fx.BFloat16, NW * RW if STAGE else 8, 16]

    @flyc.kernel(name="kda_bwd_dhu_wcol_mfma_flydsl")
    def kernel(
        qg: fx.Tensor,
        kg: fx.Tensor,
        w: fx.Tensor,
        g: fx.Tensor,
        do: fx.Tensor,
        dv: fx.Tensor,
        dht: fx.Tensor,
        dh: fx.Tensor,
        dh0: fx.Tensor,
        dv2: fx.Tensor,
        cu: fx.Tensor,
        co: fx.Tensor,
        T: fx.Int32,
        scale: fx.Float32,
    ):
        # Dispatch puts linear workgroup p on XCD p % num_xcds; remap so each
        # XCD gets a contiguous range of (state, V block) programs.
        n_pid = fx.Int32(fx.grid_dim.y) * NV
        pid = fx.Int32(fx.block_idx.y) * NV + fx.Int32(fx.block_idx.x)
        per_xcd = (n_pid + (num_xcds - 1)) // num_xcds
        tall = n_pid % num_xcds
        tall = (tall == 0).select(fx.Int32(num_xcds), tall)
        xcd = pid % num_xcds
        local = pid // num_xcds
        pid = (xcd < tall).select(
            xcd * per_xcd + local,
            tall * per_xcd + (xcd - tall) * (per_xcd - 1) + local,
        )
        i_v = pid % NV
        i_bh = pid // NV
        b = i_bh // H
        h = i_bh % H
        tid = fx.thread_idx.x
        wave = tid // 64
        lane = tid % 64
        ln = lane % 16  # MFMA column / A row
        lg = lane // 16  # MFMA 4-row group / A k-group
        if const_expr(varlen):
            cu_v = _flat(cu, None)
            bos = ldi(cu_v, b)
            T_loc = ldi(cu_v, b + 1) - bos
            boh = ldi(_flat(co, None), b)
            row0 = bos
        else:
            T_loc = T
            boh = b * ((T + (BT - 1)) // BT)
            row0 = b * T
        NT = (T_loc + (BT - 1)) // BT
        if const_expr(varlen):
            # An empty sequence runs no chunk; its (unused) prologue prefetch
            # reads the input's first chunk instead, so it stays in range.
            row0 = _sel(NT > 0, row0, fx.Int32(0))
            T_loc = _sel(NT > 0, T_loc, _min(T, fx.Int32(BT)))
        col = i_v * bv + wave * 16 + ln  # this lane's V column

        lds = fx.SharedAllocator().allocate(Smem)
        s_kg = _lds(lds.kg.peek(), BT * LDQ)
        s_qg = _lds(lds.qg.peek(), BT * LDQ)
        s_w = _lds(lds.w.peek(), BT * LDQ)
        s_gl = _lds(lds.gl.peek(), K)
        s_cols = _lds(lds.cols.peek(), NW * RW if STAGE else 8)
        reg = wave * RW  # this wave's region in s_cols
        cp_a = fx.make_copy_atom(fx.UniversalCopy64b(), fx.BFloat16)
        cp_tr = fx.make_copy_atom(fx.rocdl.cdna4.LDSReadTrans16_64b(), fx.BFloat16)

        def a_frag_t(view, k0, t0_, ld=LDQ, base=0):
            """A fragment of the 16 x 16 tile (rows k0.., cols t0_..) of X^T
            from a row-major X[t][k] LDS tile (row stride ``ld``, at element
            ``base``), by ds_read_b64_tr_b16: lane ln addresses
            X[t0_ + 4 lg + ln // 4][k0 + 4 (ln % 4) ...] and receives
            X[t0_ + 4 lg + p][k0 + ln] (p < 4)."""
            v2 = fx.make_view(
                fx.get_iter(view)
                + base
                + (t0_ + 4 * lg + ln // 4) * ld
                + k0
                + 4 * (ln % 4),
                fx.make_layout((1, 4), (4, 1)),
            )
            frag = fx.make_rmem_tensor(4, fx.BFloat16)
            fx.copy(cp_tr, fx.slice(v2, (0, None)), frag)
            return frag.load()

        def a_frag(view, ld, row0_, k0):
            """A fragment of the 16 x 16 tile at (row0_, k0) of a row-major LDS tile."""
            v2 = fx.make_view(
                fx.get_iter(view) + (row0_ + ln) * ld + k0 + 4 * lg,
                fx.make_layout((1, 4), (4, 1)),
            )
            frag = fx.make_rmem_tensor(4, fx.BFloat16)
            fx.copy(cp_a, fx.slice(v2, (0, None)), frag)
            return frag.load()

        def state_idx(kk, vv):
            return vv * K + kk if transpose_state else kk * V + vv

        # State cell (m, j): K row 16 m + 4 lg + j, column col.
        init = []
        st_v = _flat(dht, fx.Int64(i_bh) * (K * V))
        for m in range_constexpr(MK):
            for j in range_constexpr(4):
                if const_expr(use_final_state_gradient):
                    init.append(
                        ldg(st_v, state_idx(16 * m + 4 * lg + j, col), fx.Float32)
                    )
                else:
                    init.append(_zero())

        # Prefetched [BT, K] tiles: a thread holds rows NVT * (tid // 16) + e
        # of one 8-column group, so the transposed LDS write packs NVT rows
        # per column into one write and the row-major one writes b128 rows.
        NVT = BT * (K // 8) // NTH
        cp8 = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.BFloat16)

        def tile_coord(e, transpose):
            # Row-major (kg): 16 lanes cover one row's 16 column groups, so a
            # quarter-wave writes 256 contiguous LDS bytes. Transposed (qg /
            # w): 16 lanes cover rows 4 l + e of one column group, so their b64
            # column writes are 8 bytes apart instead of on one bank.
            if const_expr(transpose):
                return (tid % 16) * NVT + e, tid // 16
            return (tid // (K // 8)) * NVT + e, tid % (K // 8)

        # Rows past the chunk load row 0 instead of zeros: every product they
        # enter is masked through a zero do / dv2 row (or an unstored dv2
        # row), so the tiles move to LDS without per-element selects.
        def tile_regs(tensor, it_, transpose):
            t0_, nv_ = _chunk(it_, T_loc)
            v3 = _view3(
                tensor, (fx.Int64(row0 + t0_) * H + fx.Int64(h)) * K, BT, H * K, K, BF
            )
            out = []
            for e in range_constexpr(NVT):
                t_, cv_ = tile_coord(e, transpose)
                out.append(
                    _load_vec(
                        cp8, fx.slice(v3, (_sel(nv_ > t_, t_, 0), cv_, None)), 8, BF
                    )
                )
            return out

        def tile_store(vecs, dst, ld_dst, transpose):
            t_, cv_ = tile_coord(0, transpose)
            vals = [fx.Vector(vecs[e]) for e in range(NVT)]
            if const_expr(transpose):
                for p in range_constexpr(8):
                    _lds_st_bf16(
                        dst,
                        (cv_ * 8 + p) * ld_dst + t_,
                        [vals[e][p] for e in range(NVT)],
                    )
            else:
                for e in range_constexpr(NVT):
                    _lds_st_bf16(
                        dst, (t_ + e) * ld_dst + cv_ * 8, [vals[e][p] for p in range(8)]
                    )

        # do / dv in B-fragment order: tile n holds token rows 16 n + 4 lg + j
        # (j < 4) of column col; rows past the chunk read as 0.
        cps = fx.make_copy_atom(
            fx.rocdl.BufferCopy16b() if VN is fx.BFloat16 else fx.rocdl.BufferCopy32b(),
            VN,
        )

        def col_regs(tensor, it_):
            # Raw loads, consumed a chunk later; rows past the chunk fall
            # outside the descriptor's range and read 0.
            t0_, nv_ = _chunk(it_, T_loc)
            v = _flat_bounded(
                tensor,
                (fx.Int64(row0 + t0_) * H + fx.Int64(h)) * V,
                (nv_ - 1) * (H * V) + V,
                VN,
            )
            out = []
            for n in range_constexpr(MT):
                for j in range_constexpr(4):
                    t_ = 16 * n + 4 * lg + j
                    frag = fx.make_rmem_tensor(1, VN)
                    fx.copy(cps, fx.slice(v, (t_ * (H * V) + col, None)), frag)
                    out.append(frag.load())
            return out

        def col_f32(x):
            v = fx.Vector(x)[0]
            return v if VN is fx.Float32 else v.to(fx.Float32)

        # bf16 do / dv: thread vector e * NTH + tid is row // (bv / 8), 8-column
        # group % (bv / 8), so 8 lanes read 128 contiguous bytes of a row.
        def colv_regs(tensor, it_):
            # Rows past the chunk fall outside the descriptor's range and read 0.
            t0_, nv_ = _chunk(it_, T_loc)
            v3 = _view3_bounded(
                tensor,
                (fx.Int64(row0 + t0_) * H + fx.Int64(h)) * V + i_v * bv,
                (nv_ - 1) * (H * V) + bv,
                BT,
                H * V,
                bv,
            )
            out = []
            for e in range_constexpr(NCV):
                idx = e * NTH + tid
                tile = fx.slice(v3, (idx // (bv // 8), idx % (bv // 8), None))
                out.append(_load_vec(cp8, tile, 8, BF))
            return out

        def colv_store(vecs, sub):
            # Group cg goes to wave cg // 2's region, half cg % 2 of the row.
            for e in range_constexpr(NCV):
                idx = e * NTH + tid
                r = idx // (bv // 8)
                cg = idx % (bv // 8)
                vals = fx.Vector(vecs[e])
                _lds_st_bf16(
                    s_cols,
                    (cg // 2) * RW + sub + r * 16 + (cg % 2) * 8,
                    [vals[p] for p in range(8)],
                )

        NGL = max(1, K // NTH)  # g_last entries per thread

        def gl_regs(it_):
            t0_, nv_ = _chunk(it_, T_loc)
            row = fx.Int64(row0 + t0_ + nv_ - 1)
            gv = _flat(g, (row * H + fx.Int64(h)) * K)
            return [ldg(gv, (tid + e * NTH) % K, fx.Float32) for e in range(NGL)]

        cols_regs = colv_regs if STAGE else col_regs

        def prefetch(it_):
            return (
                tile_regs(kg, it_, False)
                + tile_regs(qg, it_, False)
                + tile_regs(w, it_, False)
                + cols_regs(do, it_)
                + cols_regs(dv, it_)
                + gl_regs(it_)
            )

        def cols_store(pf_do, pf_dv):
            colv_store(pf_do, 0)
            colv_store(pf_dv, BT * 16)

        def cols_keep(pf_do, pf_dv):
            pass

        def frags_lds(pf_do, pf_dv):
            """do B fragments (bf16) and dv in B-fragment order (fp32) from this
            wave's region."""
            do_b = [a_frag_t(s_cols, 0, 16 * n, 16, reg) for n in range_constexpr(MT)]
            dv_f = []
            for n in range_constexpr(MT):
                v = fx.Vector(a_frag_t(s_cols, 0, 16 * n, 16, reg + BT * 16))
                dv_f.extend([v[j].to(fx.Float32) for j in range(4)])
            return do_b, dv_f

        def frags_regs(pf_do, pf_dv):
            do_b = [
                _bf4([col_f32(x) for x in pf_do[4 * n : 4 * n + 4]])
                for n in range_constexpr(MT)
            ]
            return do_b, [col_f32(x) for x in pf_dv]

        cp_g64 = fx.make_copy_atom(fx.rocdl.BufferCopy64b(), BF)

        def dh_lds(st_, dh_b, it_):
            # The region is free once this wave has read its do / dv fragments
            # (a wave's LDS operations run in order). dh^T[c][k] gets b64 runs
            # of 4 K rows; transposed reads return 4 columns of one K row.
            for m in range_constexpr(MK):
                vals = fx.Vector(dh_b[m])
                _lds_st_bf16(
                    s_cols,
                    reg + ln * LDD + 16 * m + 4 * lg,
                    [vals[j] for j in range(4)],
                )
            it_dh = fx.add_offset(
                fx.get_iter(fx.rocdl.make_buffer_tensor(dh, max_size=True)),
                (fx.Int64(boh + it_) * H + fx.Int64(h)) * (K * V),
            )
            dh4 = fx.Tensor(
                fx.make_view(it_dh, fx.make_layout((K, V // 4, 4), (V, 4, 1)))
            )
            for m in range_constexpr(MK):
                frag = fx.make_rmem_tensor(4, BF)
                frag.store(fx.Vector(a_frag_t(s_cols, 16 * m, 0, LDD, reg)))
                fx.copy(
                    cp_g64,
                    frag,
                    fx.slice(dh4, (16 * m + ln, i_v * (bv // 4) + wave * 4 + lg, None)),
                )

        def dh_regs(st_, dh_b, it_):
            dh_v = _flat(dh, ((fx.Int64(boh + it_)) * H + fx.Int64(h)) * (K * V))
            for m in range_constexpr(MK):
                for j in range_constexpr(4):
                    stg(dh_v, (16 * m + 4 * lg + j) * V + col, st_[4 * m + j], KN)

        put_cols = cols_store if STAGE else cols_keep
        get_cols = frags_lds if STAGE else frags_regs
        put_dh = dh_lds if STAGE else dh_regs

        NS = 4 * MK  # state registers
        NCOL = NCV if STAGE else 4 * MT
        NPF = 3 * NVT + 2 * NCOL + NGL
        it_first = _sel(NT > 0, NT - 1, fx.Int32(0))
        for i, st in range(0, NT, 1, init=init + prefetch(it_first)):
            it = NT - 1 - fx.Int32(i)
            t0, nvalid = _chunk(it, T_loc)
            pf = st[NS:]
            gpu.barrier()  # the previous chunk is done reading the tiles
            tile_store(pf[0:NVT], s_kg, LDQ, False)
            tile_store(pf[NVT : 2 * NVT], s_qg, LDQ, False)
            tile_store(pf[2 * NVT : 3 * NVT], s_w, LDQ, False)
            pf_do = pf[3 * NVT : 3 * NVT + NCOL]
            pf_dv = pf[3 * NVT + NCOL : 3 * NVT + 2 * NCOL]
            put_cols(pf_do, pf_dv)
            for e in range_constexpr(NGL):
                if tid + e * NTH < K:
                    lds_st(s_gl, tid + e * NTH, pf[NPF - NGL + e])
            it_next = (it > 0).select(it - 1, 0)
            pf_next = prefetch(it_next)
            gpu.barrier()

            do_b, dv_f = get_cols(pf_do, pf_dv)
            # dh snapshot (bf16) from the state registers, issued after the
            # prefetch loads (memory ops retire in order).
            dh_b = [_bf4(st[4 * m : 4 * m + 4]) for m in range_constexpr(MK)]
            put_dh(st, dh_b, it)

            # dv2 = dv + kg @ dh: B = dh (K x 16 cols) straight from the state.
            # K outer (two tiles per MFMA), token tiles inner: MT independent
            # accumulator chains.
            accs = [_zero4() for _ in range(MT)]
            for mp in range_constexpr(MK // 2):
                for n in range_constexpr(MT):
                    accs[n] = _mfma_bf16_k32(
                        a_frag(s_kg, LDQ, 16 * n, 32 * mp),
                        a_frag(s_kg, LDQ, 16 * n, 32 * mp + 16),
                        dh_b[2 * mp],
                        dh_b[2 * mp + 1],
                        accs[n],
                    )
            dv2_c = []
            for n in range_constexpr(MT):
                for j in range_constexpr(4):
                    t_ = 16 * n + 4 * lg + j
                    dv2_c.append(
                        _sel(nvalid > t_, accs[n][j] + dv_f[4 * n + j], _zero())
                    )
            # Rows past the chunk fall outside the descriptor's range and are
            # dropped by the hardware: no branches.
            dv2_v = _flat_bounded(
                dv2,
                (fx.Int64(row0 + t0) * H + fx.Int64(h)) * V,
                (nvalid - 1) * (H * V) + V,
                VN,
            )
            for n in range_constexpr(MT):
                for j in range_constexpr(4):
                    t_ = 16 * n + 4 * lg + j
                    stg(dv2_v, t_ * (H * V) + col, dv2_c[4 * n + j], VN)

            # dh = dh * exp2(g_last) + scale * qg^T do - w^T dv2
            dv2_b = [_bf4(dv2_c[4 * n : 4 * n + 4]) for n in range_constexpr(MT)]
            # Two K tiles at a time: four independent accumulator chains, each
            # MFMA over two token tiles.
            new_st = []
            for mp in range_constexpr(MK // 2):
                acc_q = [_zero4(), _zero4()]
                acc_w = [_zero4(), _zero4()]
                for np_ in range_constexpr(MT // 2):
                    for s in range_constexpr(2):
                        m = 2 * mp + s
                        acc_q[s] = _mfma_bf16_k32(
                            a_frag_t(s_qg, 16 * m, 32 * np_),
                            a_frag_t(s_qg, 16 * m, 32 * np_ + 16),
                            do_b[2 * np_],
                            do_b[2 * np_ + 1],
                            acc_q[s],
                        )
                        acc_w[s] = _mfma_bf16_k32(
                            a_frag_t(s_w, 16 * m, 32 * np_),
                            a_frag_t(s_w, 16 * m, 32 * np_ + 16),
                            dv2_b[2 * np_],
                            dv2_b[2 * np_ + 1],
                            acc_w[s],
                        )
                for s in range_constexpr(2):
                    m = 2 * mp + s
                    for j in range_constexpr(4):
                        decay = _decay(lds_ld(s_gl, 16 * m + 4 * lg + j))
                        upd = acc_q[s][j] * scale - acc_w[s][j]
                        new_st.append(st[4 * m + j] * decay + upd)
            res = yield new_st + pf_next
        final = _results(res, NS + NPF)[:NS]
        if const_expr(use_initial_state):
            h0_v = _flat(dh0, fx.Int64(i_bh) * (K * V))
            for m in range_constexpr(MK):
                for j in range_constexpr(4):
                    stg(
                        h0_v,
                        state_idx(16 * m + 4 * lg + j, col),
                        final[4 * m + j],
                        fx.Float32,
                    )

    @flyc.jit
    def launch(
        qg: fx.Tensor,
        kg: fx.Tensor,
        w: fx.Tensor,
        g: fx.Tensor,
        do: fx.Tensor,
        dv: fx.Tensor,
        dht: fx.Tensor,
        dh: fx.Tensor,
        dh0: fx.Tensor,
        dv2: fx.Tensor,
        cu: fx.Tensor,
        co: fx.Tensor,
        T: fx.Int32,
        scale: fx.Float32,
        NBH: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(qg, kg, w, g, do, dv, dht, dh, dh0, dv2, cu, co, T, scale).launch(
            grid=(V // bv, NBH, 1), block=(NTH, 1, 1), stream=stream
        )

    # 2 waves per SIMD (<= 256 VGPRs + AGPRs): two workgroups share a CU
    # once the programs outnumber the CUs.
    launch.compile_hints = {"waves_per_eu": 2}
    return launch


def _mfma16_f32(a_f32x4, b_f32x4, c_f32x4):
    """``C += A @ B`` for one 16x16 fp32 tile as four 16x16x4 fp32 MFMAs.

    Lane ``l`` holds ``A[l % 16][(l // 16) * 4 + p]``, ``B[(l // 16) * 4 + p][l % 16]``
    and ``C[(l // 16) * 4 + p][l % 16]`` (``p`` < 4), as in ``gdn_prepare``.
    """
    frag_a = fx.make_rmem_tensor(1, fx.Float32)
    frag_b = fx.make_rmem_tensor(1, fx.Float32)
    frag_c = fx.make_rmem_tensor(4, fx.Float32)
    frag_c.store(fx.Float32x4(c_f32x4))
    a = fx.Float32x4(a_f32x4)
    b = fx.Float32x4(b_f32x4)
    mma = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 4, fx.Float32))
    for p in range_constexpr(4):
        frag_a[0] = a[p]
        frag_b[0] = b[p]
        fx.gemm(mma, frag_c, frag_a, frag_b, frag_c)
    return fx.Float32x4(frag_c.load())


@functools.cache
def compile_intra_mfma(
    H: int,
    k_dtype: torch.dtype,
    beta_dtype: torch.dtype,
    raw_k_dtype: torch.dtype,
    raw_beta_dtype: torch.dtype,
    out_k_dtype: torch.dtype,
    out_beta_dtype: torch.dtype,
    l2norm_qk: bool,
    beta_sigmoid: bool,
    varlen: bool = False,
    safe_gate: bool = False,
    bounded: bool = False,
    mid_dtype: torch.dtype = torch.float32,
    balance: bool = False,
    persist: bool = False,
    prio: bool = False,
    drain_first: bool = False,
):
    """``compile_intra`` with the off-diagonal sub-chunk products on MFMA.

    Same arguments and launch. Rows split into four 16-row sub-chunks, one per
    wave. Between sub-chunks the decay factors through the sub-chunk pivot,
    ``exp2(g[m] - g[j]) = exp2(g[m] - g_n) * exp2(g_n - g[j])`` with both
    exponents <= 0, which makes those terms fp32 16x16x4 MFMA products (fp32
    operands, as Triton keeps them). Pairs inside a sub-chunk stay elementwise,
    16 per row instead of 64.

    ``balance`` gives each wave two sub-chunks (0 + 3 or 1 + 2) on half as many
    K tiles, so the waves do equal MFMA work before each barrier; every
    output is computed by the same operations as without it.

    ``persist`` runs one workgroup per CU over the (chunk, head) tiles with
    a stride of the grid, the next tile's loads in flight under the current
    tile's products (also across what were workgroup boundaries); same
    per-tile operations.

    ``prio`` raises a wave's issue priority (s_setprio) while it has more
    off-diagonal work units left, so the waves that fall behind on a SIMD
    catch up before the barrier; instruction order only.

    ``drain_first`` (with ``persist``) waits for the first tile's loads before
    the tile loop. The loop header then has no loads pending on entry, and
    the compiler no longer drains vmcnt there, so each trip's output stores
    stay in flight under the next trip (the loop waits on its loads with
    partial counts). Instruction order only.
    """
    KN = _num(k_dtype)
    BN = _num(beta_dtype)
    RKN = _num(raw_k_dtype)
    RBN = _num(raw_beta_dtype)
    OKN = _num(out_k_dtype)
    OBN = _num(out_beta_dtype)
    MN = _num(mid_dtype)  # dq / dk in
    assert varlen or not bounded
    EPS = 1e-6
    # 512 threads (8 waves, 2 per SIMD) with one workgroup per CU (134 KB LDS):
    # each row is owned by RL = 8 lanes, CPT = 16 contiguous columns apiece.
    NTH = 512
    TPW = 2  # chunk tiles per workgroup
    RL = NTH // BT
    CPT = K // RL

    @fx.struct
    class Smem:
        q: fx.Array[fx.BFloat16, BT * LDQ, 16]
        k: fx.Array[fx.BFloat16, BT * LDQ, 16]
        g: fx.Array[fx.Float32, BT * LDG, 16]
        aq: fx.Array[fx.Float32, BT * LDA, 16]
        ak: fx.Array[fx.Float32, BT * LDA, 16]
        beta: fx.Array[fx.Float32, BT, 16]
        s: fx.Array[fx.Float32, BT * LDK, 16]

    def _pcol(c):
        """LDS column of dA column ``c``: each 16-group stored 4 x 4 transposed."""
        return (c // 16) * 16 + (c % 4) * 4 + (c // 4) % 4

    def l2norm_bwd(x, dy):
        """``dx`` for ``y = x / sqrt(sum(x^2) + eps)`` along this thread's row."""
        ss = _zero()
        for e in range_constexpr(CPT):
            ss = ss + x[e] * x[e]
        rstd = fx.rsqrt(_row_sum(ss, RL) + EPS)
        y = [x[e] * rstd for e in range_constexpr(CPT)]
        sdy = _zero()
        for e in range_constexpr(CPT):
            sdy = sdy + dy[e] * y[e]
        sdy = _row_sum(sdy, RL)
        return [dy[e] * rstd - sdy * y[e] * rstd for e in range_constexpr(CPT)]

    @flyc.kernel(name="kda_bwd_intra_mfma_flydsl")
    def kernel(
        q: fx.Tensor,
        k: fx.Tensor,
        g: fx.Tensor,
        beta: fx.Tensor,
        dAqk: fx.Tensor,
        dAkk: fx.Tensor,
        dq: fx.Tensor,
        dk: fx.Tensor,
        dg: fx.Tensor,
        db: fx.Tensor,
        q_raw: fx.Tensor,
        k_raw: fx.Tensor,
        beta_raw: fx.Tensor,
        dq2: fx.Tensor,
        dk2: fx.Tensor,
        dg2: fx.Tensor,
        db2: fx.Tensor,
        cu: fx.Tensor,
        ci: fx.Tensor,
        T: fx.Int32,
        NT: fx.Int32,
        NBH: fx.Int32,
    ):
        i_bh = fx.block_idx.y
        tid0 = fx.thread_idx.x

        lds = fx.SharedAllocator().allocate(Smem).peek()
        s_q = _lds(lds.q, BT * LDQ)
        s_k = _lds(lds.k, BT * LDQ)
        s_g = _lds(lds.g, BT * LDG)
        s_aq = _lds(lds.aq, BT * LDA)
        s_ak = _lds(lds.ak, BT * LDA)
        s_b = _lds(lds.beta, BT)
        s_s = _lds(lds.s, BT * LDK)

        NT_w = NT
        if const_expr(bounded):
            NT_w = _real_chunks(ci, NT)

        def tile_pos(u):
            """(t0, nvalid, live) of this workgroup's tile ``u``; a tile past NT
            reads the last chunk and writes nothing."""
            i_t = fx.block_idx.x * TPW + u
            live = i_t < NT_w
            t0, nv = _chunk_pos(_min(i_t, NT_w - 1), T, cu, ci, varlen)
            return t0, _sel(live, nv, 0), live

        def bases(t0, bh=None):
            """Element offsets of tile row 0 (K-wide rows, scalar rows) for head
            row ``bh`` (default: this workgroup's ``block_idx.y``)."""
            if const_expr(bh is None):
                bh = i_bh
            tok = fx.Int64((bh // H) * T + t0)
            hh = fx.Int64(bh % H)
            return (tok * H + hh) * K, tok * H + hh

        # Staging in two halves: tile_load issues the 16-byte global loads
        # (12 per thread), tile_store writes them to LDS. Splitting them lets
        # the next tile's loads fly under this tile's products.
        def tile_load(t0, nvalid, bh=None, tid=tid0):
            hk, hb = bases(t0, bh)
            out = []
            for src, num, vec, cols, base, ld in (
                (q, KN, 8, K, hk, H * K),
                (k, KN, 8, K, hk, H * K),
                (g, fx.Float32, 4, K, hk, H * K),
                (dAqk, fx.Float32, 4, BT, hb * BT, H * BT),
                (dAkk, fx.Float32, 4, BT, hb * BT, H * BT),
            ):
                v3 = _view3(src, base, BT, ld, cols, num)
                atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), num)
                cv = cols // vec
                for e in range_constexpr(BT * cv // NTH):
                    i = tid + e * NTH
                    t = i // cv
                    out.append(
                        _load_vec(
                            atom,
                            fx.slice(v3, (_sel(t < nvalid, t, 0), i % cv, None)),
                            vec,
                            num,
                        )
                    )
            bb = ldg(_flat(beta, hb), _sel(tid < nvalid, tid, 0) * H, BN)
            return out, bb

        def tile_store(loaded, nvalid, tid=tid0):
            vals, bb = loaded
            n = 0
            for dst, num, vec, cols, ld, dnum in (
                (s_q, KN, 8, K, LDQ, fx.BFloat16),
                (s_k, KN, 8, K, LDQ, fx.BFloat16),
                (s_g, fx.Float32, 4, K, LDG, fx.Float32),
                (s_aq, fx.Float32, 4, BT, LDA, fx.Float32),
                (s_ak, fx.Float32, 4, BT, LDA, fx.Float32),
            ):
                cv = cols // vec
                for e in range_constexpr(BT * cv // NTH):
                    i = tid + e * NTH
                    t = i // cv
                    cvi = i % cv
                    ok = t < nvalid
                    v = vals[n]
                    n += 1
                    for pp in range_constexpr(vec):
                        x = v[pp] if num is fx.Float32 else v[pp].to(fx.Float32)
                        x = _sel(ok, x, _zero())
                        if const_expr(cols == BT):
                            # dA columns of each 16-group stored 4 x 4 transposed
                            # (``_pcol``): the MFMA K order 4 p + lane // 16
                            # (Triton's) is then 4 contiguous floats per lane.
                            col = (cvi // 4) * 16 + pp * 4 + cvi % 4
                        else:
                            col = cvi * vec + pp
                        lds_st(dst, t * ld + col, x, dnum)
            if tid < BT:
                lds_st(s_b, tid, _sel(tid < nvalid, bb, _zero()))

        def compute_tile(t0, nvalid, bh=None, tid=tid0):
            r = tid // RL
            seg = tid % RL
            rv = r < nvalid
            rc = _sel(rv, r, 0)
            hk, hb = bases(t0, bh)

            # Each thread owns the CPT contiguous columns from c0: 16-byte row I/O.
            c0 = seg * CPT
            f32 = fx.Float32

            def row_in(t, num):
                return _ldv(_view3(t, hk, BT, H * K, K, num), rc, c0, CPT, num)

            def row_out(t, vals, num):
                _stv(_view3(t, hk, BT, H * K, K, num), r, c0, vals, num)

            # The epilogue's row inputs are issued up front: their latency hides
            # behind the sub-chunk products instead of stalling the tail.
            if const_expr(not balance):
                dq_row = row_in(dq, MN)
                if const_expr(l2norm_qk):
                    qr_row = row_in(q_raw, RKN)

            if const_expr(not safe_gate):
                # Rows are read as b128: each thread owns CPT contiguous columns.
                g_r = _lds_row(s_g, r * LDG + seg * CPT, CPT, fx.Float32)

            # dq2 / dk2 = sum_{j <= r} dA[r, j] k[j] exp2(g[r] - g[j]), sub-chunks apart
            lane = tid % 64
            wave = tid // 64
            # Two waves per 16-row sub-chunk, each taking half of the K tiles.
            sub = wave // 2
            kt0 = (wave % 2) * (K // 32)
            m0 = sub * 16
            n16 = lane % 16
            kq4 = (lane // 16) * 4
            kq = lane // 16

            def kidx(p):
                """K index of 16x16x4 MFMA step ``p`` in this lane, ``4 p + lane // 16``:
                the K order of Triton's fp32 ``tl.dot``, so the partial sums round alike.
                """
                return 4 * p + kq

            # Triton's compiler contracts ``a * b + c`` into one FMA; doing the same
            # keeps the products bit-compatible.
            fma_ = fx.fma
            pc16 = _pcol(n16)  # LDS column of dA column m0 + n16 (m0 % 16 == 0)
            # Work units (sub-chunk, its first row, this lane's K column), one
            # per 16-column K tile.
            if const_expr(balance):
                # A unit of sub-chunk s costs s + 1 blocks below the diagonal and
                # 4 - s above it: waves 0-3 take sub-chunks 0 and 3, waves 4-7 1
                # and 2, two K tiles each, so every wave does 10 blocks per pass
                # (one sub-chunk per wave: 4 to 16).
                # Wave-uniform in an SGPR: the units' row offsets then stay scalar.
                wave_u = fx.Int32(fx.rocdl.readfirstlane(fx.Int32.ir_type, wave))
                sa = wave_u // 4
                units = []
                for i in range_constexpr(K // 32):
                    us = sa if i < 2 else 3 - sa
                    units.append((us, us * 16, ((wave_u % 4) * 2 + i % 2) * 16 + n16))
            else:
                units = [
                    (sub, m0, (kt0 + ktl) * 16 + n16)
                    for ktl in range_constexpr(K // 32)
                ]

            def unit_prio(ui):
                """Issue priority before work unit ``ui`` (0 after the last): a
                wave with more units left goes first on its SIMD."""
                if const_expr(prio):
                    # s_setprio takes 0..3.
                    fx.rocdl.s_setprio(max(0, min(3, len(units) - 1 - ui)))

            def off_lower(early=None):
                """s_s[m] = sum over earlier sub-chunks of s_a[m, j] k[j] exp2(g[m] - g[j])
                for s_a = dAqk, then dAkk. Both products share the decayed k operand,
                which is built once per (j, c)."""
                accs = []
                for ui, (sub, m0, c) in enumerate(units):
                    unit_prio(ui)
                    # Diagonal-block pivot: the sub-chunk midpoint (or its last valid row).
                    g_mid = _min(m0 + 8, nvalid - 1)
                    gn = lds_ld(s_g, m0 * LDG + c)  # pivot: first row of the sub-chunk
                    acc_q = fx.Float32x4(0.0)
                    acc_k = fx.Float32x4(0.0)
                    for J in range_constexpr(BT // 16 - 1):
                        # Only sub-chunks before this wave's; the branch is wave-uniform.
                        if sub > J:
                            arow = (m0 + n16) * LDA + J * 16 + 4 * kq
                            aq = _lds_row(s_aq, arow, 4, fx.Float32)
                            ak = _lds_row(s_ak, arow, 4, fx.Float32)
                            bv = []
                            for p in range_constexpr(4):
                                j = J * 16 + kidx(p)
                                bv.append(
                                    lds_ld(s_k, j * LDQ + c, fx.BFloat16)
                                    * _decay(gn - lds_ld(s_g, j * LDG + c))
                                )
                            bv = fx.Float32x4(bv)
                            acc_q = _mfma16_f32(fx.Float32x4(aq), bv, acc_q)
                            acc_k = _mfma16_f32(fx.Float32x4(ak), bv, acc_k)
                    scl, scl_d, dq_d, dk_d = [], [], acc_q, acc_k
                    if const_expr(safe_gate):
                        # Own sub-chunk (j <= m) on MFMA too, pivoted on its midpoint as
                        # Triton's safe-gate path: the bounded gate keeps both factors
                        # in fp32 range.
                        gm = lds_ld(s_g, g_mid * LDG + c)
                        arow = (m0 + n16) * LDA + m0 + 4 * kq
                        aq = _lds_row(s_aq, arow, 4, fx.Float32)
                        ak = _lds_row(s_ak, arow, 4, fx.Float32)
                        bv = []
                        for p in range_constexpr(4):
                            j = m0 + kidx(p)
                            tri = kidx(p) <= n16
                            aq[p] = _sel(tri, aq[p], _zero())
                            ak[p] = _sel(tri, ak[p], _zero())
                            bv.append(
                                lds_ld(s_k, j * LDQ + c, fx.BFloat16)
                                * _exp2(gm - lds_ld(s_g, j * LDG + c))
                            )
                        bv = fx.Float32x4(bv)
                        dq_d = _mfma16_f32(fx.Float32x4(aq), bv, fx.Float32x4(0.0))
                        dk_d = _mfma16_f32(fx.Float32x4(ak), bv, fx.Float32x4(0.0))
                        for p in range_constexpr(4):
                            m = m0 + kq4 + p
                            g_m = lds_ld(s_g, m * LDG + c)
                            scl.append(_decay(g_m - gn))
                            # Padded rows (g = 0) could overflow; their products are 0.
                            scl_d.append(_sel(m < nvalid, _exp2(g_m - gm), _zero()))
                    else:
                        for p in range_constexpr(4):
                            scl.append(
                                _decay(lds_ld(s_g, (m0 + kq4 + p) * LDG + c) - gn)
                            )
                            scl_d.append(_zero())
                    if const_expr(balance):
                        # dq goes to s_s now and only dk's 4 sums stay live:
                        # four units' accumulators would not fit in VGPRs.
                        fin_k = []
                        for p in range_constexpr(4):
                            lds_st(
                                s_s,
                                (m0 + kq4 + p) * LDK + c,
                                fma_(dq_d[p], scl_d[p], acc_q[p] * scl[p]),
                            )
                            fin_k.append(fma_(dk_d[p], scl_d[p], acc_k[p] * scl[p]))
                        accs.append((m0, c, fin_k))
                    else:
                        accs.append((m0, c, scl, scl_d, acc_q, acc_k, dq_d, dk_d))
                unit_prio(len(units))
                outs = []
                if const_expr(balance):
                    # The epilogue row loads go out once the dq sums have left
                    # the VGPRs; they fly under the dk pass.
                    pre = early()
                    gpu.barrier()
                    outs = _lds_row(s_s, r * LDK + seg * CPT, CPT, fx.Float32)
                    gpu.barrier()
                    for m0, c, fin_k in accs:
                        for p in range_constexpr(4):
                            lds_st(s_s, (m0 + kq4 + p) * LDK + c, fin_k[p])
                    gpu.barrier()
                    outs = outs + _lds_row(s_s, r * LDK + seg * CPT, CPT, fx.Float32)
                    gpu.barrier()
                    return outs, pre
                for which in range_constexpr(2):
                    for m0, c, scl, scl_d, acc_q, acc_k, dq_d, dk_d in accs:
                        acc = acc_q if which == 0 else acc_k
                        acc_d = dq_d if which == 0 else dk_d
                        for p in range_constexpr(4):
                            # Triton: off * decay first, then + diag * decay_d (fused).
                            lds_st(
                                s_s,
                                (m0 + kq4 + p) * LDK + c,
                                fma_(acc_d[p], scl_d[p], acc[p] * scl[p]),
                            )
                    gpu.barrier()
                    outs = outs + _lds_row(s_s, r * LDK + seg * CPT, CPT, fx.Float32)
                    gpu.barrier()
                return outs

            def off_upper():
                """s_s[m] = sum over later sub-chunks of (dAqk[j, m] q[j] + dAkk[j, m] beta[j] k[j]) exp2(g[j] - g[m])."""
                for ui, (sub, m0, c) in enumerate(units):
                    unit_prio(ui)
                    g_mid = _min(m0 + 8, nvalid - 1)
                    # pivot: last valid row of the sub-chunk
                    g_row = _min(m0 + 15, nvalid - 1)
                    gn = lds_ld(s_g, g_row * LDG + c)
                    acc = fx.Float32x4(0.0)
                    for J in range_constexpr(1, BT // 16):
                        # Only sub-chunks after this wave's; the branch is wave-uniform.
                        if J > sub:
                            aq, ak, bq, bk = [], [], [], []
                            for p in range_constexpr(4):
                                j = J * 16 + kidx(p)
                                aq.append(lds_ld(s_aq, j * LDA + m0 + pc16))
                                dec = _decay(lds_ld(s_g, j * LDG + c) - gn)
                                bq.append(lds_ld(s_q, j * LDQ + c, fx.BFloat16) * dec)
                                # beta scales k before the decay, as Triton's kbg.
                                ak.append(lds_ld(s_ak, j * LDA + m0 + pc16))
                                kb = lds_ld(s_k, j * LDQ + c, fx.BFloat16) * lds_ld(
                                    s_b, j
                                )
                                bk.append(kb * dec)
                            acc = _mfma16_f32(fx.Float32x4(aq), fx.Float32x4(bq), acc)
                            acc = _mfma16_f32(fx.Float32x4(ak), fx.Float32x4(bk), acc)
                    if const_expr(safe_gate):
                        # Own sub-chunk (j >= m), midpoint pivot.
                        gm = lds_ld(s_g, g_mid * LDG + c)
                        aq, ak, bq, bk = [], [], [], []
                        for p in range_constexpr(4):
                            j = m0 + kidx(p)
                            ok = (kidx(p) >= n16) & (j < nvalid)
                            aq.append(
                                _sel(ok, lds_ld(s_aq, j * LDA + m0 + pc16), _zero())
                            )
                            # Padded rows (g = 0) could overflow and poison the product.
                            dec = _sel(
                                j < nvalid,
                                _exp2(lds_ld(s_g, j * LDG + c) - gm),
                                _zero(),
                            )
                            bq.append(lds_ld(s_q, j * LDQ + c, fx.BFloat16) * dec)
                            ak.append(
                                _sel(ok, lds_ld(s_ak, j * LDA + m0 + pc16), _zero())
                            )
                            kb = lds_ld(s_k, j * LDQ + c, fx.BFloat16) * lds_ld(s_b, j)
                            bk.append(kb * dec)
                        # Two products from zero, each scaled and added in turn,
                        # as Triton's two diagonal tl.dot terms.
                        d_q = _mfma16_f32(
                            fx.Float32x4(aq), fx.Float32x4(bq), fx.Float32x4(0.0)
                        )
                        d_k = _mfma16_f32(
                            fx.Float32x4(ak), fx.Float32x4(bk), fx.Float32x4(0.0)
                        )
                        for p in range_constexpr(4):
                            m = m0 + kq4 + p
                            g_m = lds_ld(s_g, m * LDG + c)
                            e_d = _sel(m < nvalid, _exp2(gm - g_m), _zero())
                            v = acc[p] * _decay(gn - g_m)
                            v = fma_(d_q[p], e_d, v)
                            v = fma_(d_k[p], e_d, v)
                            lds_st(s_s, m * LDK + c, v)
                    else:
                        for p in range_constexpr(4):
                            m = m0 + kq4 + p
                            lds_st(
                                s_s,
                                m * LDK + c,
                                acc[p] * _decay(gn - lds_ld(s_g, m * LDG + c)),
                            )
                unit_prio(len(units))
                gpu.barrier()
                out = _lds_row(s_s, r * LDK + seg * CPT, CPT, fx.Float32)
                gpu.barrier()
                return out

            if const_expr(balance):

                def early():
                    rows = [row_in(dq, MN), ldg(_flat(db, hb), rc * H, fx.Float32)]
                    if const_expr(beta_sigmoid):
                        rows.append(ldg(_flat(beta_raw, hb), rc * H, RBN))
                    if const_expr(l2norm_qk):
                        rows.append(row_in(q_raw, RKN))
                    return rows

                acc, pre = off_lower(early)
                dq_row, db_in, braw_in = pre[0], pre[1], None
                if const_expr(beta_sigmoid):
                    braw_in = pre[2]
                if const_expr(l2norm_qk):
                    qr_row = pre[-1]
            else:
                acc = off_lower()
            if const_expr(safe_gate):
                b_dq2, b_dk2 = acc[:CPT], acc[CPT:]
            else:
                jb = (r // 16) * 16
                init = acc
                # Pairs inside the row's own sub-chunk.
                for jj, st in range(0, 16, 1, init=init):
                    jq = jb + fx.Int32(jj)
                    ok = (jq <= r) & (jq < nvalid)
                    aq = _sel(ok, lds_ld(s_aq, r * LDA + _pcol(jq)), _zero())
                    ak = _sel(ok, lds_ld(s_ak, r * LDA + _pcol(jq)), _zero())
                    acc_q, acc_k = [], []
                    g_j = _lds_row(s_g, jq * LDG + seg * CPT, CPT, fx.Float32)
                    k_j = _lds_row(s_k, jq * LDQ + seg * CPT, CPT, fx.BFloat16)
                    for e in range_constexpr(CPT):
                        ex = _decay(_sel(ok, g_r[e] - g_j[e], _zero()))
                        kx = k_j[e] * ex
                        acc_q.append(st[e] + aq * kx)
                        acc_k.append(st[CPT + e] + ak * kx)
                    res = yield acc_q + acc_k
                acc = _results(res, 2 * CPT)
                b_dq2, b_dk2 = acc[:CPT], acc[CPT:]

            k_r = _lds_row(s_k, r * LDQ + seg * CPT, CPT, fx.BFloat16)
            q_r = _lds_row(s_q, r * LDQ + seg * CPT, CPT, fx.BFloat16)
            beta_r = lds_ld(s_b, r)
            db_r = _zero()
            for e in range_constexpr(CPT):
                db_r = db_r + b_dk2[e] * k_r[e]
            db_r = _row_sum(db_r, RL)
            b_dk2 = [b_dk2[e] * beta_r for e in range_constexpr(CPT)]

            def db_out(db_in, braw_in):
                d = db_r + db_in
                if const_expr(beta_sigmoid):
                    sgm = _sigmoid(braw_in)
                    d = d * sgm * (fx.Float32(1.0) - sgm)
                if rv & (seg == 0):
                    stg(_flat(db2, hb), r * H, d, OBN)

            if const_expr(balance):
                # Before the dq2 stores: a wait for db's load would also wait
                # for them (stores count in vmcnt).
                db_out(db_in, braw_in)

            b_dq2_pre = b_dq2
            b_dq2 = [b_dq2[e] + dq_row[e] for e in range_constexpr(CPT)]
            if const_expr(l2norm_qk):
                b_dq2 = l2norm_bwd(qr_row, b_dq2)
            if rv:
                row_out(dq2, b_dq2, OKN)

            if const_expr(not balance):
                db_in, braw_in = ldg(_flat(db, hb), rc * H, fx.Float32), None
                if const_expr(beta_sigmoid):
                    braw_in = ldg(_flat(beta_raw, hb), rc * H, RBN)
                db_out(db_in, braw_in)

            # dk / dg / k_raw rows load under off_upper's products.
            dk_row = row_in(dk, MN)
            dg_row = row_in(dg, f32)
            if const_expr(l2norm_qk):
                kr_row = row_in(k_raw, RKN)

            # dkt = sum_{j >= r} (dAqk[j, r] q[j] + dAkk[j, r] beta[j] k[j]) exp2(g[j] - g[r])
            if const_expr(safe_gate):
                dkt = off_upper()
            else:
                for jj, st in range(0, 16, 1, init=off_upper()):
                    jq = jb + fx.Int32(jj)
                    # Padded rows j >= nvalid hold g = 0, so g[j] - g[r] > 0 there.
                    ok = (jq >= r) & (jq < nvalid)
                    aq = _sel(ok, lds_ld(s_aq, jq * LDA + _pcol(r)), _zero())
                    ak = _sel(
                        ok, lds_ld(s_ak, jq * LDA + _pcol(r)) * lds_ld(s_b, jq), _zero()
                    )
                    acc = []
                    g_j = _lds_row(s_g, jq * LDG + seg * CPT, CPT, fx.Float32)
                    q_j = _lds_row(s_q, jq * LDQ + seg * CPT, CPT, fx.BFloat16)
                    k_j = _lds_row(s_k, jq * LDQ + seg * CPT, CPT, fx.BFloat16)
                    for e in range_constexpr(CPT):
                        ex = _decay(_sel(ok, g_j[e] - g_r[e], _zero()))
                        acc.append(st[e] + (aq * q_j[e] + ak * k_j[e]) * ex)
                    res = yield acc
                dkt = _results(res, CPT)

            dk_out, b_dg2 = [], []
            for e in range_constexpr(CPT):
                # Triton's order: dg2 = q * dq2 + ((dk2 - dkt) * k + dg), both
                # contracted to FMAs.
                b_dg2.append(
                    fma_(
                        q_r[e], b_dq2_pre[e], fma_(b_dk2[e] - dkt[e], k_r[e], dg_row[e])
                    )
                )
                dk_out.append(b_dk2[e] + dk_row[e] + dkt[e])
            if const_expr(l2norm_qk):
                dk_out = l2norm_bwd(kr_row, dk_out)
            if rv:
                row_out(dk2, dk_out, OKN)
                row_out(dg2, b_dg2, f32)

        def run_tiles():
            pos0 = tile_pos(0)
            loaded = tile_load(pos0[0], pos0[1])
            pos_n = pos0
            for u in range_constexpr(TPW):
                t0_u, nv_u, _live_u = pos_n
                if const_expr(u > 0):
                    # The previous tile's last LDS reads finish before the overwrite.
                    gpu.barrier()
                tile_store(loaded, nv_u)
                gpu.barrier()
                if const_expr(u + 1 < TPW):
                    pos_n = tile_pos(u + 1)
                    loaded = tile_load(pos_n[0], pos_n[1])
                compute_tile(t0_u, nv_u)

        def run_persistent():
            # Work item wi = (head row, chunk), chunk fastest; workgroup pid
            # takes pid, pid + NP, ...
            NP = fx.Int32(fx.grid_dim.x)
            pid = fx.Int32(fx.block_idx.x)
            total = NT_w * NBH
            n_iter = (total - pid + (NP - 1)) // NP

            def item(wi):
                wi = _min(wi, total - 1)
                bh = wi // NT_w
                t0, nv = _chunk_pos(wi % NT_w, T, cu, ci, varlen)
                return t0, nv, bh

            def fetch(wi, tid=tid0):
                t0, nv, bh = item(wi)
                vals, bb = tile_load(t0, nv, bh, tid)
                return vals + [bb, t0, nv, bh]

            st0 = fetch(pid)
            if const_expr(drain_first):
                # The first tile's loads complete before the loop: the loop
                # header then has no pending loads on either incoming path,
                # so the compiler need not drain vmcnt there (the previous
                # trip's output stores would stay in flight).
                fx.rocdl.s_waitcnt(vmcnt=0)
            for i_w, st in range(0, n_iter, 1, init=st0):
                st = list(st)
                t0, nv, bh = st[-3], st[-2], st[-1]
                # tid made opaque per iteration (always + 0): keeps the
                # tid-derived addresses inside the loop instead of hoisted
                # and live (spilled) across the whole body.
                tid = tid0 + (fx.Int32(i_w) >= n_iter).select(fx.Int32(1), fx.Int32(0))
                # The previous tile's last LDS reads finish before the overwrite.
                gpu.barrier()
                tile_store((st[:-4], st[-4]), nv, tid)
                gpu.barrier()
                nxt = fetch(pid + (fx.Int32(i_w) + 1) * NP, tid)
                compute_tile(t0, nv, bh, tid)
                res = yield nxt  # noqa: F841

        if const_expr(persist):
            run_persistent()
        elif const_expr(bounded):
            # Bounded (captured) schedule: a workgroup whose first tile is past
            # the real chunks only has padding tiles.
            if fx.block_idx.x * TPW < NT_w:
                run_tiles()
        else:
            run_tiles()

    # Persistent grid: one 512-thread workgroup per CU (LDS allows one).
    NP = torch.cuda.get_device_properties(
        torch.cuda.current_device()
    ).multi_processor_count

    @flyc.jit
    def launch(
        q: fx.Tensor,
        k: fx.Tensor,
        g: fx.Tensor,
        beta: fx.Tensor,
        dAqk: fx.Tensor,
        dAkk: fx.Tensor,
        dq: fx.Tensor,
        dk: fx.Tensor,
        dg: fx.Tensor,
        db: fx.Tensor,
        q_raw: fx.Tensor,
        k_raw: fx.Tensor,
        beta_raw: fx.Tensor,
        dq2: fx.Tensor,
        dk2: fx.Tensor,
        dg2: fx.Tensor,
        db2: fx.Tensor,
        cu: fx.Tensor,
        ci: fx.Tensor,
        T: fx.Int32,
        NT: fx.Int32,
        NBH: fx.Int32,
        stream: fx.Stream,
    ):
        grid = ((NT + TPW - 1) // TPW, NBH, 1)
        if const_expr(persist):
            grid = (NP, 1, 1)
        kernel(
            q,
            k,
            g,
            beta,
            dAqk,
            dAkk,
            dq,
            dk,
            dg,
            db,
            q_raw,
            k_raw,
            beta_raw,
            dq2,
            dk2,
            dg2,
            db2,
            cu,
            ci,
            T,
            NT,
            NBH,
        ).launch(grid=grid, block=(NTH, 1, 1), stream=stream)

    return launch


# ---------------------------------------------------------------------------
# fwd_h (chunk-state recurrence) on MFMA, V split over waves
# ---------------------------------------------------------------------------
def _bview(tensor, base, shape, stride):
    """Buffer view of ``tensor`` from element ``base`` with ``shape`` / ``stride``."""
    it = fx.get_iter(fx.rocdl.make_buffer_tensor(tensor, max_size=True))
    if base is not None:
        it = fx.add_offset(it, base)
    return fx.Tensor(fx.make_view(it, fx.make_layout(shape, stride)))


@functools.cache
def compile_fwd_h_mfma(
    H: int,
    use_h0: bool,
    varlen: bool = False,
    bv: int = 64,
    num_xcds: int = 8,
    parts: bool = False,
):
    """KDA's chunk-state recurrence: per chunk, the bf16 snapshot of ``h``,
    ``v_new = u - w @ h`` and ``h = h * exp2(gk_last) + kg^T @ v_new``.

    Each wave owns 16 V columns of the ``[K, bv]`` state over all 128 K, so the
    state stays in the MFMA accumulator layout of ``kg^T @ v_new``, which (in
    bf16) is also the B operand of ``w @ h``; and ``w @ h``'s accumulator is
    the B operand of ``kg^T @ v_new``: the state never goes through LDS. The
    per-chunk inputs (w, kg^T, u^T, exp2(gk_last)) are loaded two chunks ahead
    and written to one of two LDS buffers a chunk ahead, so a chunk needs one
    barrier. The snapshot and v_new are staged in the same buffer and stored
    one chunk later as full b128 rows (the global stores, not the products,
    bound the chunk step). Same products, bf16 operand roundings and
    accumulation order as the K5 recurrence in KDA's configuration
    (``kernels/kda_chunk_delta_h.py``): the outputs match it bit for bit.

    ~141 KB of LDS (bv = 64): one workgroup per CU, which suits the
    latency-bound few-state shapes; many states (varlen batches) stay on K5.

    Launch: ``(kg, w, u, gk, h0, h, v_new, cu, co, T, NBH, stream)``: kg / w /
    u token-major bf16 ``[B, T, H, *]``, gk fp32 log2 ``[B, T, H, K]``, h0 fp32
    ``[N, H, V, K]``, h bf16 ``[B, NT, H, V, K]``, v_new bf16 ``[B, H, T, V]``.
    ``parts=True`` returns ``(Smem, body)`` instead, for ``compile_fwd_h_dhu``.
    """
    from flydsl.compiler.protocol import dsl_size_of
    from flydsl.expr import rocdl
    from flydsl.expr.typing import T as TT

    assert bv in (16, 32, 64), bv
    NV = V // bv
    NW = bv // 16  # waves; each owns 16 V columns
    NTH = 64 * NW
    NVT = BT * (K // 8) // NTH  # 16-byte tile vectors per thread (16 / 8 / 4)
    MT = BT // 16  # token tiles
    NS = K // 16  # state tiles (K rows) per wave
    LQ = K + 8  # w[t][k] LDS row stride (bf16)
    # LDS row strides (bf16) of w[t][k] and kg^T[k][t]: 68 / 36 dwords keep
    # each half-wave's b64 A-operand reads (16 rows x 2 lane groups) on
    # distinct banks.
    LT = BT + 8
    W_BYTES = BT * LQ * 2
    U_OFF = W_BYTES + K * LT * 2  # u^T[c][t]
    G_OFF = U_OFF + bv * LT * 2  # exp2(gk_last)[k], fp32
    LH = K + 8  # snapshot staging h[c][k] row stride (bf16)
    LV = bv + 8  # v_new staging [t][c] row stride (bf16)
    HS_OFF = G_OFF + K * 4
    VS_OFF = HS_OFF + bv * LH * 2
    BUF = VS_OFF + BT * LV * 2
    NHV = bv * K // 8 // NTH  # b128 snapshot stores per thread
    NVV = BT * bv // 8 // NTH  # b128 v_new stores per thread
    NUV = BT * bv // 8 // NTH // 2  # pairs of u rows per thread (1)
    assert NUV == 1 and NHV * NTH * 8 == bv * K and NVV * NTH * 8 == BT * bv
    BF = fx.BFloat16
    I16 = fx.Int16

    @fx.struct
    class Smem:
        buf: fx.Array[fx.Int32, 2 * BUF // 4, 16]

    @ASTRewriter.transform
    def body(alloc, n_pid, pid, kg, w, u, gk, h0, hs, vn, cu, co, T):
        # Dispatch puts linear workgroup p on XCD p % num_xcds; remap so the
        # V blocks of one state run on one XCD and share its L2.
        per_xcd = (n_pid + (num_xcds - 1)) // num_xcds
        tall = n_pid % num_xcds
        tall = (tall == 0).select(fx.Int32(num_xcds), tall)
        xcd = pid % num_xcds
        local = pid // num_xcds
        pid = (xcd < tall).select(
            xcd * per_xcd + local,
            tall * per_xcd + (xcd - tall) * (per_xcd - 1) + local,
        )
        i_v = pid % NV
        i_nh = pid // NV
        n = i_nh // H
        h = i_nh % H
        tid = fx.thread_idx.x
        wid = tid // 64
        lane = tid % 64
        l16 = lane % 16
        l4 = lane // 16
        if const_expr(varlen):
            cu_v = _flat(cu, None)
            bos = ldi(cu_v, n)
            T_loc = ldi(cu_v, n + 1) - bos
            boh = ldi(_flat(co, None), n)
            vn_base = (fx.Int64(h) * fx.Int64(T) + fx.Int64(bos)) * V
        else:
            bos = n * T
            T_loc = T
            boh = n * ((T + (BT - 1)) // BT)
            vn_base = (fx.Int64(n) * H + fx.Int64(h)) * fx.Int64(T) * V
        NT = (T_loc + (BT - 1)) // BT
        # An empty varlen sequence has bos == T: its (unused) loads read from
        # token 0 instead, so they stay inside the inputs.
        bos_s = fx.Int64((T_loc > 0).select(bos, fx.Int32(0)))
        col = i_v * bv + wid * 16 + l16  # this lane's V column

        lds = alloc().peek()
        lds_base = fx.recast_iter(fx.Uint8, lds.buf.ptr)

        def lptr(byte_off, ty):
            p = fx.add_offset(lds_base, fx.make_int_tuple(byte_off))
            pty = fx.PointerType.get(
                ty.ir_type, fx.AddressSpace.Shared, dsl_size_of(ty)
            )
            return fx.recast_iter(pty, p)

        def lload4(byte_off):
            v4 = fx.ptr_load(lptr(byte_off, BF), result_type=fx.Vector.make_type(4, BF))
            return fx.Vector(v4).bitcast(I16)

        def clamp(row):
            # Rows past the end read row 0 (finite); their products are masked.
            return (row < T_loc).select(row, fx.Int32(0))

        cp8 = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), BF)
        cpf4 = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.Float32)
        tok_base = (bos_s * H + fx.Int64(h)) * K
        w3 = _bview(w, tok_base, (_EXTENT, K // 8, 8), (H * K, 8, 1))
        k3 = _bview(kg, tok_base, (_EXTENT, K // 8, 8), (H * K, 8, 1))
        gk3 = _bview(gk, tok_base, (_EXTENT, K // 4, 4), (H * K, 4, 1))
        u3 = _bview(
            u,
            (bos_s * H + fx.Int64(h)) * V + fx.Int64(i_v * bv),
            (_EXTENT, bv // 8, 8),
            (H * V, 8, 1),
        )
        g_q = tid % (K // 4)

        # w: thread vector e is row (tid // 16) * NVT + e, 8-column group
        # tid % 16 (row-major b128 LDS writes). kg: vector q * 4 + r is row
        # 4 * (v % 16) + r, column group v // 16 with v = q * NTH + tid, so the
        # 4 rows of a column pack into one b64 kg^T write.
        w_cg = tid % (K // 8)
        w_r0 = (tid // (K // 8)) * NVT

        def k_pos(q, r):
            v = q * NTH + tid
            return (v % 16) * 4 + r, v // 16

        def u_pos(q):
            v = q * NTH + tid
            return v // (bv // 8), v % (bv // 8)

        def tile_regs(chunk):
            t0 = chunk * BT
            out = []
            for e in range_constexpr(NVT):
                row = clamp(t0 + w_r0 + e)
                out.append(_load_vec(cp8, fx.slice(w3, (row, w_cg, None)), 8, BF))
            for q in range_constexpr(NVT // 4):
                for r in range_constexpr(4):
                    row, cg = k_pos(q, r)
                    out.append(
                        _load_vec(cp8, fx.slice(k3, (clamp(t0 + row), cg, None)), 8, BF)
                    )
            for q in range_constexpr(NUV):
                rp, ucg = u_pos(q)
                for r in range_constexpr(2):
                    out.append(
                        _load_vec(
                            cp8,
                            fx.slice(u3, (clamp(t0 + 2 * rp + r), ucg, None)),
                            8,
                            BF,
                        )
                    )
            end = t0 + BT
            last = clamp((end < T_loc).select(end, T_loc) - 1)
            out.append(_load_vec(cpf4, fx.slice(gk3, (last, g_q, None)), 4, fx.Float32))
            return out

        def tile_store(regs, buf):
            for e in range_constexpr(NVT):
                fx.ptr_store(
                    fx.Vector(regs[e], (8,), BF),
                    lptr(buf + ((w_r0 + e) * LQ + w_cg * 8) * 2, BF),
                )
            for q in range_constexpr(NVT // 4):
                kv = [fx.Vector(regs[NVT + q * 4 + r], (8,), BF) for r in range(4)]
                row0, cg = k_pos(q, 0)
                for j in range_constexpr(8):
                    fx.ptr_store(
                        fx.Vector.from_elements([kv[r][j] for r in range(4)], dtype=BF),
                        lptr(buf + W_BYTES + ((cg * 8 + j) * LT + row0) * 2, BF),
                    )
            o = 2 * NVT
            for q in range_constexpr(NUV):
                rp, ucg = u_pos(q)
                uv = [fx.Vector(regs[o + 2 * q + r], (8,), BF) for r in range(2)]
                for j in range_constexpr(8):
                    fx.ptr_store(
                        fx.Vector.from_elements([uv[0][j], uv[1][j]], dtype=BF),
                        lptr(buf + U_OFF + ((ucg * 8 + j) * LT + 2 * rp) * 2, BF),
                    )
            g4 = fx.Vector(regs[o + 2 * NUV], (4,), fx.Float32)
            fx.ptr_store(
                fx.Vector.from_elements(
                    [_exp2(g4[p]) for p in range(4)], dtype=fx.Float32
                ),
                lptr(buf + G_OFF + g_q * 16, fx.Float32),
            )

        NTR = 2 * NVT + 2 * NUV + 1  # tile registers (w, kg, u, gk)
        st0 = []
        for mt in range_constexpr(NS):
            if const_expr(use_h0):
                h03 = _bview(h0, fx.Int64(i_nh) * (V * K), (V, K // 4, 4), (K, 4, 1))
                st0.append(
                    _load_vec(
                        cpf4, fx.slice(h03, (col, mt * 4 + l4, None)), 4, fx.Float32
                    )
                )
            else:
                st0.append(fx.Vector.filled(4, 0.0, fx.Float32))

        hs_v = _bview(hs, None, (_EXTENT, 8), (8, 1))
        vn3 = _bview(vn, vn_base + fx.Int64(i_v * bv), (_EXTENT, bv // 8, 8), (V, 8, 1))

        def flush(chunk, sbuf, pred):
            """b128 global stores of ``chunk``'s staged snapshot and v_new."""
            if pred:
                hbase = (fx.Int64(boh + chunk) * H + fx.Int64(h)) * (V * K) + fx.Int64(
                    i_v * bv * K
                )
                for e in range_constexpr(NHV):
                    v = e * NTH + tid
                    c = v // (K // 8)
                    kq = v % (K // 8)
                    val = fx.ptr_load(
                        lptr(sbuf + HS_OFF + (c * LH + kq * 8) * 2, BF),
                        result_type=fx.Vector.make_type(8, BF),
                    )
                    frag = fx.make_rmem_tensor(8, BF)
                    frag.store(fx.Vector(val))
                    fx.copy(
                        cp8, frag, fx.slice(hs_v, ((hbase + c * K + kq * 8) // 8, None))
                    )
                for e in range_constexpr(NVV):
                    v = e * NTH + tid
                    t = v // (bv // 8)
                    cq = v % (bv // 8)
                    row = chunk * BT + t
                    val = fx.ptr_load(
                        lptr(sbuf + VS_OFF + (t * LV + cq * 8) * 2, BF),
                        result_type=fx.Vector.make_type(8, BF),
                    )
                    if row < T_loc:
                        frag = fx.make_rmem_tensor(8, BF)
                        frag.store(fx.Vector(val))
                        fx.copy(cp8, frag, fx.slice(vn3, (row, cq, None)))

        tile_store(tile_regs(fx.Int32(0)), 0)
        gpu.barrier()
        init = st0 + tile_regs(fx.Int32(1))
        # Per-lane A-operand offsets within a buffer: w[t][k] and kg^T[k][t].
        a_w = (l16 * LQ + l4 * 4) * 2
        a_k = W_BYTES + (l16 * LT + l4 * 4) * 2

        for i, s in range(0, NT, 1, init=init):
            it = fx.Int32(i)
            buf = (it % 2) * BUF
            nbuf = BUF - buf
            st = [fx.Vector(s[j], (4,), fx.Float32) for j in range_constexpr(NS)]
            tr = list(s[NS : NS + NTR])
            a_u = buf + U_OFF + (col % bv * LT + l4 * 4) * 2
            uf = []
            for mt in range_constexpr(MT):
                u4 = fx.ptr_load(
                    lptr(a_u + mt * 32, BF), result_type=fx.Vector.make_type(4, BF)
                )
                u4 = fx.Vector(u4)
                uf += [u4[p].to(fx.Float32) for p in range(4)]
            gke = [
                fx.Vector(
                    fx.ptr_load(
                        lptr(buf + G_OFF + (mt * 16 + l4 * 4) * 4, fx.Float32),
                        result_type=fx.Vector.make_type(4, fx.Float32),
                    )
                )
                for mt in range_constexpr(NS)
            ]

            # Snapshot of the state entering this chunk; bf16 is also the
            # B operand of w @ h.
            sb = [st[mt].to(BF) for mt in range_constexpr(NS)]
            # Stage the snapshot (flushed in b128 rows next iteration).
            for mt in range_constexpr(NS):
                fx.ptr_store(
                    sb[mt],
                    lptr(buf + HS_OFF + ((col % bv) * LH + mt * 16 + l4 * 4) * 2, BF),
                )
            flush(it - 1, nbuf, it > 0)

            tile_store(tr, nbuf)
            nxt = tile_regs(it + 2)

            # v_new = u - w @ h
            acc = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(MT)]
            for ks in range_constexpr(NS):
                b_op = sb[ks].bitcast(I16)
                for mt in range_constexpr(MT):
                    a_op = lload4(buf + a_w + (mt * 16 * LQ + ks * 16) * 2)
                    acc[mt] = fx.Vector(
                        rocdl.mfma_f32_16x16x16bf16_1k(
                            TT.f32x4, [a_op, b_op, acc[mt], 0, 0, 0]
                        )
                    )
            gated = []
            t0 = it * BT
            for mt in range_constexpr(MT):
                vals = []
                for p in range_constexpr(4):
                    row = t0 + mt * 16 + l4 * 4 + p
                    x = uf[mt * 4 + p] - acc[mt][p]
                    fx.ptr_store(
                        x.to(BF),
                        lptr(
                            buf + VS_OFF + ((mt * 16 + l4 * 4 + p) * LV + col % bv) * 2,
                            BF,
                        ),
                    )
                    vals.append((row < T_loc).select(x, fx.Float32(0.0)))
                gated.append(
                    fx.Vector.from_elements(vals, dtype=fx.Float32).to(BF).bitcast(I16)
                )

            # h = h * exp2(gk_last) + kg^T @ v_new
            acc2 = [st[mt] * gke[mt] for mt in range_constexpr(NS)]
            for ks in range_constexpr(MT):
                for mt in range_constexpr(NS):
                    a_op = lload4(buf + a_k + (mt * 16 * LT + ks * 16) * 2)
                    acc2[mt] = fx.Vector(
                        rocdl.mfma_f32_16x16x16bf16_1k(
                            TT.f32x4, [a_op, gated[ks], acc2[mt], 0, 0, 0]
                        )
                    )
            gpu.barrier()
            res = yield acc2 + nxt  # noqa: F841
        last_c = NT - 1
        flush(last_c, (last_c % 2) * BUF, NT > 0)

    if parts:
        return Smem, body

    @flyc.kernel(name="kda_bwd_fwd_h_mfma_flydsl")
    def kernel(
        kg: fx.Tensor,
        w: fx.Tensor,
        u: fx.Tensor,
        gk: fx.Tensor,
        h0: fx.Tensor,
        hs: fx.Tensor,
        vn: fx.Tensor,
        cu: fx.Tensor,
        co: fx.Tensor,
        T: fx.Int32,
    ):
        body(
            lambda: fx.SharedAllocator().allocate(Smem),
            fx.Int32(fx.grid_dim.y) * NV,
            fx.Int32(fx.block_idx.y) * NV + fx.Int32(fx.block_idx.x),
            kg,
            w,
            u,
            gk,
            h0,
            hs,
            vn,
            cu,
            co,
            T,
        )

    @flyc.jit
    def launch(
        kg: fx.Tensor,
        w: fx.Tensor,
        u: fx.Tensor,
        gk: fx.Tensor,
        h0: fx.Tensor,
        hs: fx.Tensor,
        vn: fx.Tensor,
        cu: fx.Tensor,
        co: fx.Tensor,
        T: fx.Int32,
        NBH: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(kg, w, u, gk, h0, hs, vn, cu, co, T).launch(
            grid=(NV, NBH, 1), block=(NTH, 1, 1), stream=stream
        )

    return launch


@functools.cache
def compile_fwd_h_dhu(
    H: int,
    k_dtype: torch.dtype,
    v_dtype: torch.dtype,
    use_initial_state: bool,
    use_final_state_gradient: bool,
    transpose_state: bool,
    dhu_bv: int,
    num_xcds: int = 8,
):
    """``compile_fwd_h_mfma`` (bv = 64) and ``compile_dhu_mfma`` in one launch.

    With few states each recurrence leaves most CUs idle and they are
    independent (dhu reads dv, not v_new), so the first workgroups run fwd_h
    and the rest dhu, each the unchanged kernel body over its own share of
    one LDS union. The fwd_h share is padded to a multiple of ``num_xcds``
    (the pad workgroups exit at once), so both keep their own XCD placement.
    Dense inputs only. The grid should fit the CUs: a workgroup left waiting
    for a free CU serializes the two walks again.

    Launch: fwd_h's ``(kg, w, u, gk, h0, h, v_new)``, then dhu's ``(qg, g, do,
    dv, dht, dh, dh0, dv2)``, then ``(cu, co, T, scale, NBH, n_wg, stream)``
    with ``n_wg`` = ``fwd_h_dhu_workgroups(NBH, dhu_bv, num_xcds)``.
    """
    SF, fwd_body = compile_fwd_h_mfma(
        H, use_initial_state, False, DEFAULT_FWD_H_BV_MFMA, num_xcds, parts=True
    )
    SD, dhu_body = compile_dhu_mfma(
        H,
        k_dtype,
        v_dtype,
        use_initial_state,
        use_final_state_gradient,
        transpose_state,
        False,
        dhu_bv,
        num_xcds,
        parts=True,
    )
    NVF = V // DEFAULT_FWD_H_BV_MFMA
    NVD = V // dhu_bv

    @fx.union
    class Smem:
        f: SF
        d: SD

    @flyc.kernel(name="kda_bwd_fwd_h_dhu_mfma_flydsl")
    def kernel(
        kg: fx.Tensor,
        w: fx.Tensor,
        u: fx.Tensor,
        gk: fx.Tensor,
        h0: fx.Tensor,
        hs: fx.Tensor,
        vn: fx.Tensor,
        qg: fx.Tensor,
        g: fx.Tensor,
        do: fx.Tensor,
        dv: fx.Tensor,
        dht: fx.Tensor,
        dh: fx.Tensor,
        dh0: fx.Tensor,
        dv2: fx.Tensor,
        cu: fx.Tensor,
        co: fx.Tensor,
        T: fx.Int32,
        scale: fx.Float32,
        NBH: fx.Int32,
    ):
        pid = fx.Int32(fx.block_idx.x)
        lds = fx.SharedAllocator().allocate(Smem)
        n_f = NBH * NVF
        n_fp = (n_f + (num_xcds - 1)) // num_xcds * num_xcds
        if pid < n_f:
            fwd_body(lambda: lds.f, n_f, pid, kg, w, u, gk, h0, hs, vn, cu, co, T)
        else:
            if pid >= n_fp:
                dhu_body(
                    lambda: lds.d,
                    NBH * NVD,
                    pid - n_fp,
                    qg,
                    kg,
                    w,
                    g,
                    do,
                    dv,
                    dht,
                    dh,
                    dh0,
                    dv2,
                    cu,
                    co,
                    T,
                    scale,
                    None,
                )

    @flyc.jit
    def launch(
        kg: fx.Tensor,
        w: fx.Tensor,
        u: fx.Tensor,
        gk: fx.Tensor,
        h0: fx.Tensor,
        hs: fx.Tensor,
        vn: fx.Tensor,
        qg: fx.Tensor,
        g: fx.Tensor,
        do: fx.Tensor,
        dv: fx.Tensor,
        dht: fx.Tensor,
        dh: fx.Tensor,
        dh0: fx.Tensor,
        dv2: fx.Tensor,
        cu: fx.Tensor,
        co: fx.Tensor,
        T: fx.Int32,
        scale: fx.Float32,
        NBH: fx.Int32,
        n_wg: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            kg,
            w,
            u,
            gk,
            h0,
            hs,
            vn,
            qg,
            g,
            do,
            dv,
            dht,
            dh,
            dh0,
            dv2,
            cu,
            co,
            T,
            scale,
            NBH,
        ).launch(grid=(n_wg, 1, 1), block=(NUM_THREADS, 1, 1), stream=stream)

    return launch


DEFAULT_FWD_H_BV_MFMA = 64  # 4 waves: the dhu workgroup size


def fwd_h_dhu_workgroups(n_states: int, dhu_bv: int, num_xcds: int = 8) -> int:
    """Grid of ``compile_fwd_h_dhu``: padded fwd_h share, then dhu's."""
    n_f = n_states * (V // DEFAULT_FWD_H_BV_MFMA)
    return -(-n_f // num_xcds) * num_xcds + n_states * (V // dhu_bv)
