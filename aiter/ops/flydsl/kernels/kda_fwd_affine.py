# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL KDA forward recurrence, plain and chunk-parallel ("affine context").

Per chunk (64 tokens) of one head the state ``S`` (``[K, V]``, kept as
``S^T`` ``[V, K]`` in memory like the K5 snapshot) advances as

    v_new = u - w S            (rows past the sequence end are 0)
    S'    = diag(exp2(g_last)) S + kg^T v_new = A_c S + B_c,
    A_c   = diag(exp2(g_last)) - kg^T w,   B_c = kg^T u.

``compile_seg_rec`` runs this recurrence over segments of ``L`` chunks; a
segment is one workgroup per ``bv`` V columns. Mode ``"rec"`` starts every
segment from its entry state (``h0[seg * NH + nh]``) and writes the bf16 h
snapshots and v_new, so with one segment per sequence it is the plain
recurrence (the FlyDSL backward's ``compile_fwd_h_mfma``, same products and
roundings as the GDN K5 kernel). Mode ``"ab"`` produces each segment's affine
map ``S_out = A S_in + B``: it runs the recurrence from ``S = 0`` with the real
``u`` (giving ``B``, fp32) and from ``S = I`` with ``u = 0`` (giving ``A``,
stored bf16), on the same staged tiles (FlashKDA's affine producer, on 64-token
chunks). ``compile_affine_scan`` then walks a state's segments serially,
``E <- A bf16(E) + B``, writing each segment's entry state over its ``B`` and
the final state after the last; ``"rec"`` replays the segments from there in
parallel.

Inputs are the prepare outputs ``kg / w / u`` (bf16, token-major
``[B, T, H, *]``) and ``g_cumsum`` (fp32 log2, ``[B, T, H, K]``). Packed
(varlen) sequences: ``compile_affine_seg_tables`` cuts each sequence into a
number of segments that follows its length and lists them as varlen
sequences ("slots"); the ``varlen`` variants of ``"ab"`` and the scan run on
those slots, and ``compile_recurrence`` replays them as varlen sequences.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr

from .kda_chunk_fwd import _min, _sel, ldg_i32
from .kda_chunk_fwd_varlen import sti

BT = 64
K = 128
V = 128
_EXTENT = 1 << 30


def _flat(tensor, base):
    it = fx.get_iter(fx.rocdl.make_buffer_tensor(tensor, max_size=True))
    if base is not None:
        it = fx.add_offset(it, base)
    return fx.Tensor(fx.make_view(it, fx.make_layout((_EXTENT, 1), (1, 1))))


def _bview(tensor, base, shape, stride):
    """Buffer view of ``tensor`` from element ``base`` with ``shape`` / ``stride``."""
    it = fx.get_iter(fx.rocdl.make_buffer_tensor(tensor, max_size=True))
    if base is not None:
        it = fx.add_offset(it, base)
    return fx.Tensor(fx.make_view(it, fx.make_layout(shape, stride)))


def _load_vec(atom, tile, width, numeric):
    frag = fx.make_rmem_tensor(width, numeric)
    fx.copy(atom, tile, frag)
    return frag.load()


def _store_vec(atom, vec, width, numeric, tile):
    frag = fx.make_rmem_tensor(width, numeric)
    frag.store(vec)
    fx.copy(atom, frag, tile)


def _exp2(x):
    return fx.exp2(x, fastmath="afn")


def _lds_helpers(lds_base, BF, I16):
    from flydsl.compiler.protocol import dsl_size_of

    def lptr(byte_off, ty):
        p = fx.add_offset(lds_base, fx.make_int_tuple(byte_off))
        pty = fx.PointerType.get(ty.ir_type, fx.AddressSpace.Shared, dsl_size_of(ty))
        return fx.recast_iter(pty, p)

    def lload4(byte_off):
        v4 = fx.ptr_load(lptr(byte_off, BF), result_type=fx.Vector.make_type(4, BF))
        return fx.Vector(v4).bitcast(I16)

    return lptr, lload4


@functools.cache
def compile_seg_rec(
    H: int,
    mode: str,
    use_h0: bool,
    bv: int = 64,
    num_xcds: int = 8,
    varlen: bool = False,
    store_last: bool = True,
    pin_prefetch: bool = False,
    drain_first: bool = False,
    store_at: bool = False,
):
    """Segment recurrence (see the module docstring); dense ``[B, T, H, *]``.

    Launch: ``(kg, w, u, gk, h0, hs, vn, a_out, b_out, seg_cu, seg_last, T, L,
    n_seg, NBH, stream)``: grid ``(V // bv, n_seg * NBH)``. ``"rec"``: h0 fp32
    ``[n_seg * NBH, V, K]`` (entry states; unused without ``use_h0``), hs bf16
    ``[B, NT, H, V, K]``, vn bf16 ``[B, H, T, V]``. ``"ab"``: a_out bf16
    ``[n_seg * NBH, K, K]`` (row-major ``A``), b_out fp32
    ``[n_seg * NBH, V, K]`` (``B^T``).

    ``varlen`` (``"ab"`` only, B = 1): the segments are the slots of
    ``compile_affine_seg_tables`` (``seg_cu`` / ``seg_last``), ``n_seg`` = 1
    and ``NBH`` = slots * H; rows ``[slot][h]``. Without ``store_last`` the
    last slot of each sequence (whose map only the final state needs) is
    skipped: its rows get the identity map.

    ``pin_prefetch`` applies only to the single-stage packed H12 producer
    (the one shape where it was measured to win; others compile unchanged):
    a scheduling barrier keeps the next tile's loads ahead of this chunk's
    MFMAs (the compiler otherwise sinks them to the loop end, and the next
    iteration opens on their full latency). Same products and order.

    ``drain_first`` waits for the first tile's loads before the chunk loop,
    so the loop header has no loads pending on entry and the compiler does
    not drain vmcnt there (the loop then waits on its tile with partial
    counts). Instruction order only.

    ``store_at`` (varlen ``"ab"``) also writes every slot's ``A^T`` (bf16
    ``[NS * H, K, K]`` row-major, the same rounded values) to ``hs``, which
    ``"ab"`` does not use otherwise: the reverse recurrence's map of the slot,
    which the FlyDSL backward's segmented dhu reads instead of building it.
    """
    from flydsl.expr import rocdl
    from flydsl.expr.typing import T as TT

    assert mode in ("rec", "ab"), mode
    assert bv in (16, 32, 64), bv
    assert mode == "ab" or not varlen
    assert not store_at or (mode == "ab" and varlen)
    AB = mode == "ab"
    # The packed H12 producer typically launches ~2 workgroups per CU.
    # One LDS stage leaves space for both. The next tile waits in registers,
    # so we trade a second barrier for a shorter prefetch and more occupancy.
    single = AB and varlen and H == 12 and bv == 64
    pin_prefetch = pin_prefetch and single
    NV = V // bv
    NW = bv // 16  # waves; each owns 16 V columns
    NTH = 64 * NW
    NVT = BT * (K // 8) // NTH
    MT = BT // 16
    NS = K // 16
    LQ = K + 8
    LT = BT + (4 if single else 8)
    W_BYTES = BT * LQ * 2
    U_OFF = W_BYTES + K * LT * 2
    G_OFF = U_OFF + bv * LT * 2
    LH = K + 8
    LV = bv + 8
    HS_OFF = G_OFF + K * 4
    VS_OFF = HS_OFF + bv * LH * 2
    BUF = VS_OFF + BT * LV * 2 if not AB else HS_OFF
    LDS_BYTES = BUF if single else 2 * BUF
    NHV = bv * K // 8 // NTH
    NVV = BT * bv // 8 // NTH
    NUV = BT * bv // 8 // NTH // 2
    assert NUV == 1 and NHV * NTH * 8 == bv * K and NVV * NTH * 8 == BT * bv
    BF = fx.BFloat16
    I16 = fx.Int16

    @fx.struct
    class Smem:
        buf: fx.Array[fx.Int32, LDS_BYTES // 4, 16]

    @flyc.kernel(name="kda_fwd_seg_ab_flydsl" if AB else "kda_fwd_seg_rec_flydsl")
    def kernel(
        kg: fx.Tensor,
        w: fx.Tensor,
        u: fx.Tensor,
        gk: fx.Tensor,
        h0: fx.Tensor,
        hs: fx.Tensor,
        vn: fx.Tensor,
        a_out: fx.Tensor,
        b_out: fx.Tensor,
        seg_cu: fx.Tensor,
        seg_last: fx.Tensor,
        T: fx.Int32,
        L: fx.Int32,
        n_seg: fx.Int32,
    ):
        # Linear workgroup p runs on XCD p % num_xcds; remap so the V blocks
        # of one segment share an XCD (and its L2 copy of the tiles).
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
        rest = pid // NV
        tid = fx.thread_idx.x
        wid = tid // 64
        lane = tid % 64
        l16 = lane % 16
        l4 = lane // 16
        if const_expr(varlen):
            # Slot j as one varlen sequence; an empty slot (bos may be T)
            # reads from token 0 instead and writes the identity map.
            i_sn = rest  # [slot][h] row
            j = rest // H
            h = rest % H
            sc_v = _flat(seg_cu, None)
            bos = ldg_i32(sc_v, j)
            T_loc = ldg_i32(sc_v, j + 1) - bos
            bos = (T_loc > 0).select(bos, fx.Int32(0))
            T_cl = (T_loc > 0).select(T_loc, fx.Int32(1))
            NT = (T_loc + (BT - 1)) // BT
            boh = fx.Int32(0)
            vn_base = fx.Int64(0)
            c_lo = fx.Int32(0)
            c_hi = NT
            n_loc = NT
            if const_expr(not store_last):
                n_loc = (ldg_i32(_flat(seg_last, None), j) != 0).select(fx.Int32(0), NT)
        else:
            seg = rest % n_seg
            i_nh = rest // n_seg
            i_sn = seg * (fx.Int32(fx.grid_dim.y) // n_seg) + i_nh  # [seg][nh] row
            n = i_nh // H
            h = i_nh % H
            bos = n * T
            T_loc = T
            T_cl = T
            NT = (T + (BT - 1)) // BT
            boh = n * NT
            vn_base = (fx.Int64(n) * H + fx.Int64(h)) * fx.Int64(T) * V
            c_lo = seg * L
            c_hi = c_lo + L
            c_hi = (c_hi < NT).select(c_hi, NT)
            n_loc = c_hi - c_lo
        bos_s = fx.Int64(bos)
        col = i_v * bv + wid * 16 + l16  # this lane's V column

        lds = fx.SharedAllocator().allocate(Smem).peek()
        lds_base = fx.recast_iter(fx.Uint8, lds.buf.ptr)
        lptr, lload4 = _lds_helpers(lds_base, BF, I16)

        def clamp(row):
            # Loads only; T_cl >= 1, so an empty slot reads its token 0.
            return (row < T_cl).select(row, fx.Int32(0))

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
        w_cg = tid % (K // 8)
        w_r0 = (tid // (K // 8)) * NVT

        def k_pos(q, r):
            if const_expr(single):
                # Each wave reads 8 rows x 128 B of kg. With LT=68 the
                # half-wave's four groups of transposed b64 writes start
                # 8*LT bf16 (=16 banks mod 64) apart; each uses 8 pairs.
                rg = (lane // 4) % 8 + 8 * (wid // 2)
                cg = lane % 4 + 4 * (lane // 32) + 8 * (wid % 2)
                return rg * 4 + r, cg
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
            last = clamp((end < T_cl).select(end, T_cl) - 1)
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

        NTR = 2 * NVT + 2 * NUV + 1
        st0 = []
        for mt in range_constexpr(NS):
            if const_expr(use_h0 and not AB):
                h03 = _bview(h0, fx.Int64(i_sn) * (V * K), (V, K // 4, 4), (K, 4, 1))
                st0.append(
                    _load_vec(
                        cpf4, fx.slice(h03, (col, mt * 4 + l4, None)), 4, fx.Float32
                    )
                )
            else:
                st0.append(fx.Vector.filled(4, 0.0, fx.Float32))
        sa0 = []
        if const_expr(AB):
            # A-run starts from the identity: column col, rows mt * 16 + l4 * 4 + p.
            for mt in range_constexpr(NS):
                sa0.append(
                    fx.Vector.from_elements(
                        [
                            (fx.Int32(mt * 16 + p) + l4 * 4 == col).select(
                                fx.Float32(1.0), fx.Float32(0.0)
                            )
                            for p in range(4)
                        ],
                        dtype=fx.Float32,
                    )
                )

        hs_v = _bview(hs, None, (_EXTENT, 8), (8, 1))
        vn3 = _bview(vn, vn_base + fx.Int64(i_v * bv), (_EXTENT, bv // 8, 8), (V, 8, 1))

        def flush(chunk, sbuf, pred):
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
                    _store_vec(
                        cp8,
                        fx.Vector(val),
                        8,
                        BF,
                        fx.slice(hs_v, ((hbase + c * K + kq * 8) // 8, None)),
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
                        _store_vec(
                            cp8, fx.Vector(val), 8, BF, fx.slice(vn3, (row, cq, None))
                        )

        if const_expr(single):
            init = st0 + sa0 + tile_regs(c_lo)
        else:
            tile_store(tile_regs(c_lo), 0)
            gpu.barrier()
            init = st0 + sa0 + tile_regs(c_lo + 1)
        if const_expr(drain_first):
            rocdl.s_waitcnt(vmcnt=0)
        NST = len(st0) + len(sa0)
        a_w = (l16 * LQ + l4 * 4) * 2
        a_k = W_BYTES + (l16 * LT + l4 * 4) * 2

        def step(st, sb, uf, gke, buf, t0, stage):
            """One chunk: v_new = u - w bf16(S), S' = S exp2(g_last) + kg^T v_new."""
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
            for mt in range_constexpr(MT):
                vals = []
                for p in range_constexpr(4):
                    row = t0 + mt * 16 + l4 * 4 + p
                    x = (
                        (uf[mt * 4 + p] - acc[mt][p])
                        if const_expr(uf is not None)
                        else -acc[mt][p]
                    )
                    if const_expr(stage):
                        fx.ptr_store(
                            x.to(BF),
                            lptr(
                                buf
                                + VS_OFF
                                + ((mt * 16 + l4 * 4 + p) * LV + col % bv) * 2,
                                BF,
                            ),
                        )
                    vals.append((row < T_loc).select(x, fx.Float32(0.0)))
                gated.append(
                    fx.Vector.from_elements(vals, dtype=fx.Float32).to(BF).bitcast(I16)
                )
            acc2 = [st[mt] * gke[mt] for mt in range_constexpr(NS)]
            for ks in range_constexpr(MT):
                for mt in range_constexpr(NS):
                    a_op = lload4(buf + a_k + (mt * 16 * LT + ks * 16) * 2)
                    acc2[mt] = fx.Vector(
                        rocdl.mfma_f32_16x16x16bf16_1k(
                            TT.f32x4, [a_op, gated[ks], acc2[mt], 0, 0, 0]
                        )
                    )
            return acc2

        for i, s in range(0, n_loc, 1, init=init):
            it = fx.Int32(i)
            chunk = c_lo + it
            if const_expr(single):
                buf = 0
            else:
                buf = (it % 2) * BUF
                nbuf = BUF - buf
            st = [fx.Vector(s[j], (4,), fx.Float32) for j in range_constexpr(NS)]
            sa = [
                fx.Vector(s[NS + j], (4,), fx.Float32)
                for j in range_constexpr(NST - NS)
            ]
            tr = list(s[NST : NST + NTR])
            if const_expr(single):
                # The loop-end barrier retires both A and B reads before we
                # overwrite their tile. Publish all four waves' stores here.
                tile_store(tr, buf)
                gpu.barrier()
                nxt = tile_regs(chunk + 1)
                if const_expr(pin_prefetch):
                    rocdl.sched_barrier(0)
            a_u = buf + U_OFF + (col % bv * LT + l4 * 4) * 2
            uf = []
            for mt in range_constexpr(MT):
                u4 = fx.Vector(
                    fx.ptr_load(
                        lptr(a_u + mt * 32, BF), result_type=fx.Vector.make_type(4, BF)
                    )
                )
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
            sb = [st[mt].to(BF) for mt in range_constexpr(NS)]
            if const_expr(not AB):
                for mt in range_constexpr(NS):
                    fx.ptr_store(
                        sb[mt],
                        lptr(
                            buf + HS_OFF + ((col % bv) * LH + mt * 16 + l4 * 4) * 2, BF
                        ),
                    )
                flush(chunk - 1, nbuf, it > 0)
            if const_expr(not single):
                tile_store(tr, nbuf)
                nxt = tile_regs(chunk + 2)
            t0 = chunk * BT
            new = step(st, sb, uf, gke, buf, t0, not AB)
            if const_expr(AB):
                sab = [sa[mt].to(BF) for mt in range_constexpr(NS)]
                new = new + step(sa, sab, None, gke, buf, t0, False)
            gpu.barrier()
            res = yield new + nxt
        fin = list(res)[:NST]
        if const_expr(not AB):
            last_c = c_hi - 1
            flush(last_c, ((n_loc - 1) % 2) * BUF, n_loc > 0)
        else:
            # B^T [V][K] fp32 (b128 rows), A [K][K] bf16 row-major.
            b3 = _bview(b_out, fx.Int64(i_sn) * (V * K), (V, K // 4, 4), (K, 4, 1))
            a_v = _bview(a_out, fx.Int64(i_sn) * (K * K), (_EXTENT, 1), (1, 1))
            cpb = fx.make_copy_atom(fx.rocdl.BufferCopy16b(), BF)
            if const_expr(store_at):
                # A^T row col holds this lane's 4 consecutive rows: one b64.
                at_v = _bview(hs, fx.Int64(i_sn) * (K * K), (_EXTENT, 4), (4, 1))
                cp4 = fx.make_copy_atom(fx.rocdl.BufferCopy64b(), BF)
            for mt in range_constexpr(NS):
                _store_vec(
                    cpf4,
                    fx.Vector(fin[mt], (4,), fx.Float32),
                    4,
                    fx.Float32,
                    fx.slice(b3, (col, mt * 4 + l4, None)),
                )
                av = fx.Vector(fin[NS + mt], (4,), fx.Float32)
                for p in range_constexpr(4):
                    row = mt * 16 + l4 * 4 + p
                    _store_vec(
                        cpb,
                        fx.Vector.from_elements([av[p].to(BF)], dtype=BF),
                        1,
                        BF,
                        fx.slice(a_v, (row * K + col, None)),
                    )
                if const_expr(store_at):
                    _store_vec(
                        cp4,
                        fx.Vector.from_elements(
                            [av[p].to(BF) for p in range(4)], dtype=BF
                        ),
                        4,
                        BF,
                        fx.slice(at_v, ((col * K + mt * 16 + l4 * 4) // 4, None)),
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
        a_out: fx.Tensor,
        b_out: fx.Tensor,
        seg_cu: fx.Tensor,
        seg_last: fx.Tensor,
        T: fx.Int32,
        L: fx.Int32,
        n_seg: fx.Int32,
        NBH: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            kg, w, u, gk, h0, hs, vn, a_out, b_out, seg_cu, seg_last, T, L, n_seg
        ).launch(grid=(NV, n_seg * NBH, 1), block=(NTH, 1, 1), stream=stream)

    if pin_prefetch:
        # The early tile loads lengthen their registers' lives: keep the
        # unpinned kernel's two waves per SIMD (<= 256 registers).
        launch.compile_hints["waves_per_eu"] = 2
    return launch


@functools.cache
def compile_affine_scan(
    use_h0: bool,
    store_fs: bool,
    bv: int = 64,
    nm: int = 1,
    varlen: bool = False,
    H: int = 0,
):
    """Serial scan over a state's segments: ``E <- A bf16(E) + B``.

    Launch: ``(a, b, h0, fs, seq_seg, n_seg, NBH, stream)``, grid
    ``(V // bv, NBH)``: a bf16 ``[n_seg * NBH, K, K]``, b fp32
    ``[n_seg * NBH, V, K]`` (``B^T``; overwritten with each segment's entry
    state ``E^T``), h0 / fs fp32 ``[NBH, V, K]``. ``bv // 16 * nm`` waves:
    each owns 16 V columns and ``K // 16 // nm`` 16-row blocks of ``E`` in the
    MFMA accumulator layout; with ``nm > 1`` the waves of a column group
    exchange bf16 ``E`` through LDS. ``A`` (bf16) is staged in LDS a segment
    ahead. The products and their order do not depend on ``bv`` / ``nm``.

    ``varlen`` (``H`` heads): a / b hold the ``[slot][h]`` rows of
    ``compile_affine_seg_tables``' slots and state ``n * H + h`` walks slots
    ``seq_seg[n] .. seq_seg[n + 1] - 1``; ``n_seg`` is unused.
    """
    from flydsl.expr import rocdl
    from flydsl.expr.typing import T as TT

    assert H > 0 or not varlen
    NV = V // bv
    NC = bv // 16
    NW = NC * nm
    NTH = 64 * NW
    NS = K // 16
    NMW = NS // nm
    LA = K + 8
    NAV = K * K // 8 // NTH  # b128 A vectors per thread
    E_OFF = K * LA * 2
    LDS_BYTES = E_OFF + (NS * 4 * bv * 8 if nm > 1 else 0)
    assert NS % nm == 0 and K * K // 8 % NTH == 0
    BF = fx.BFloat16
    I16 = fx.Int16

    @fx.struct
    class Smem:
        buf: fx.Array[fx.Int32, LDS_BYTES // 4, 16]

    @flyc.kernel(name="kda_fwd_affine_scan_flydsl")
    def kernel(
        a: fx.Tensor,
        b: fx.Tensor,
        h0: fx.Tensor,
        fs: fx.Tensor,
        seq_seg: fx.Tensor,
        n_seg: fx.Int32,
    ):
        i_v = fx.Int32(fx.block_idx.x)
        i_nh = fx.Int32(fx.block_idx.y)
        NBH = fx.Int32(fx.grid_dim.y)
        # Row of segment s: (r0 + s) * r_mul + r_add.
        if const_expr(varlen):
            ss_v = _flat(seq_seg, None)
            r0 = ldg_i32(ss_v, i_nh // H)
            n_seg = ldg_i32(ss_v, i_nh // H + 1) - r0
            r_mul = fx.Int32(H)
            r_add = i_nh % H
        else:
            r0 = fx.Int32(0)
            r_mul = NBH
            r_add = i_nh
        tid = fx.thread_idx.x
        wid = tid // 64
        lane = tid % 64
        l16 = lane % 16
        l4 = lane // 16
        cw = (wid % NC) * 16 + l16
        mg = wid // NC
        col = i_v * bv + cw
        lds = fx.SharedAllocator().allocate(Smem).peek()
        lds_base = fx.recast_iter(fx.Uint8, lds.buf.ptr)
        lptr, lload4 = _lds_helpers(lds_base, BF, I16)
        cp8 = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), BF)
        cpf4 = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.Float32)

        def mrow(j):
            # 16-row block of E held in this wave's slot j.
            return mg * NMW + j

        def e_off(mt):
            return E_OFF + ((mt * 4 + l4) * bv + cw) * 8

        def a_regs(s):
            sc = (s < n_seg).select(s, n_seg - 1)
            a3 = _bview(
                a,
                fx.Int64((r0 + sc) * r_mul + r_add) * (K * K),
                (K, K // 8, 8),
                (K, 8, 1),
            )
            out = []
            for e in range_constexpr(NAV):
                v = e * NTH + tid
                out.append(
                    _load_vec(
                        cp8, fx.slice(a3, (v // (K // 8), v % (K // 8), None)), 8, BF
                    )
                )
            return out

        def b_view(s):
            return _bview(
                b,
                fx.Int64((r0 + s) * r_mul + r_add) * (V * K),
                (V, K // 4, 4),
                (K, 4, 1),
            )

        def b_regs(s):
            # Read a segment ahead, before the step that overwrites it.
            b3 = b_view((s < n_seg).select(s, n_seg - 1))
            return [
                _load_vec(
                    cpf4, fx.slice(b3, (col, mrow(j) * 4 + l4, None)), 4, fx.Float32
                )
                for j in range_constexpr(NMW)
            ]

        e0 = []
        for j in range_constexpr(NMW):
            if const_expr(use_h0):
                h3 = _bview(h0, fx.Int64(i_nh) * (V * K), (V, K // 4, 4), (K, 4, 1))
                e0.append(
                    _load_vec(
                        cpf4, fx.slice(h3, (col, mrow(j) * 4 + l4, None)), 4, fx.Float32
                    )
                )
            else:
                e0.append(fx.Vector.filled(4, 0.0, fx.Float32))
        a_off = (l16 * LA + l4 * 4) * 2
        init = e0 + a_regs(fx.Int32(0)) + b_regs(fx.Int32(0))
        for i, s in range(0, n_seg, 1, init=init):
            sg = fx.Int32(i)
            e = [fx.Vector(s[j], (4,), fx.Float32) for j in range_constexpr(NMW)]
            ar = list(s[NMW : NMW + NAV])
            bb = list(s[NMW + NAV :])
            b3 = b_view(sg)
            gpu.barrier()
            for j in range_constexpr(NAV):
                v = j * NTH + tid
                fx.ptr_store(
                    fx.Vector(ar[j], (8,), BF),
                    lptr(((v // (K // 8)) * LA + (v % (K // 8)) * 8) * 2, BF),
                )
            if const_expr(nm > 1):
                for j in range_constexpr(NMW):
                    fx.ptr_store(e[j].to(BF), lptr(e_off(mrow(j)), BF))
            # Entry state of segment sg replaces its B.
            for j in range_constexpr(NMW):
                _store_vec(
                    cpf4,
                    e[j],
                    4,
                    fx.Float32,
                    fx.slice(b3, (col, mrow(j) * 4 + l4, None)),
                )
            nxt = a_regs(sg + 1) + b_regs(sg + 1)
            gpu.barrier()
            acc = [fx.Vector(bb[j], (4,), fx.Float32) for j in range_constexpr(NMW)]
            for ks in range_constexpr(NS):
                if const_expr(nm > 1):
                    b_op = lload4(e_off(ks))
                else:
                    b_op = e[ks].to(BF).bitcast(I16)
                for j in range_constexpr(NMW):
                    a_op = lload4(a_off + (mrow(j) * 16 * LA + ks * 16) * 2)
                    acc[j] = fx.Vector(
                        rocdl.mfma_f32_16x16x16bf16_1k(
                            TT.f32x4, [a_op, b_op, acc[j], 0, 0, 0]
                        )
                    )
            res = yield acc + nxt
        if const_expr(store_fs):
            fin = list(res)[:NMW]
            f3 = _bview(fs, fx.Int64(i_nh) * (V * K), (V, K // 4, 4), (K, 4, 1))
            for j in range_constexpr(NMW):
                _store_vec(
                    cpf4,
                    fx.Vector(fin[j], (4,), fx.Float32),
                    4,
                    fx.Float32,
                    fx.slice(f3, (col, mrow(j) * 4 + l4, None)),
                )

    @flyc.jit
    def launch(
        a: fx.Tensor,
        b: fx.Tensor,
        h0: fx.Tensor,
        fs: fx.Tensor,
        seq_seg: fx.Tensor,
        n_seg: fx.Int32,
        NBH: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(a, b, h0, fs, seq_seg, n_seg).launch(
            grid=(NV, NBH, 1), block=(NTH, 1, 1), stream=stream
        )

    return launch


@functools.cache
def compile_affine_seg_tables(NP: int = 64):
    """Slots of the varlen affine route for ``N <= NP`` sequences (``NP`` a
    power of two, 64 .. 1024), one workgroup with thread ``n`` on sequence
    ``n``: a sequence of ``nt`` chunks (``NT`` in all) gets
    ``S = clamp(ceil(P * nt / NT), 1, max(nt, 1))`` slots of
    ``ceil(nt / S)`` chunks (the last ones may be empty), so at most
    ``P + N`` slots are used and the longest segment is about ``NT / P``
    chunks whatever the packing. Integer-only and read from the device tables,
    so a captured graph replays it for any ``cu_seqlens``.

    Launch: ``(cu, co, seg_cu, seg_co, seg_last, seq_seg, N, P, NS, stream)``:
    ``cu`` / ``co`` int32 ``[N + 1]`` (``cu_seqlens``, K5 chunk offsets).
    Writes ``seg_cu`` / ``seg_co`` ``[NS + 1]``: first token / chunk of every
    slot, ordered ``[sequence][slot]`` (as varlen ``cu_seqlens`` / chunk
    offsets of the slots; the ``NS - used`` slots past the last sequence are
    empty); ``seg_last`` ``[NS + 1]``: 1 on each sequence's last slot and on
    the unused ones; ``seq_seg`` ``[N + 1]``: each sequence's first slot.
    """
    assert NP & (NP - 1) == 0 and 64 <= NP <= 1024
    LOG = NP.bit_length() - 1

    @fx.struct
    class Smem:
        incl: fx.Array[fx.Int32, NP, 16]

    @flyc.kernel(name="kda_fwd_affine_seg_tables_flydsl")
    def kernel(
        cu: fx.Tensor,
        co: fx.Tensor,
        seg_cu: fx.Tensor,
        seg_co: fx.Tensor,
        seg_last: fx.Tensor,
        seq_seg: fx.Tensor,
        N: fx.Int32,
        P: fx.Int32,
        NS: fx.Int32,
    ):
        t = fx.thread_idx.x
        zero = fx.Int32(0)
        one = fx.Int32(1)
        cu_v = _flat(cu, None)
        co_v = _flat(co, None)
        sc_v = _flat(seg_cu, None)
        so_v = _flat(seg_co, None)
        sl_v = _flat(seg_last, None)
        ss_v = _flat(seq_seg, None)
        lds = fx.SharedAllocator().allocate(Smem).peek()
        s_incl = lds.incl.view(fx.make_layout(NP, 1))

        own = t < N
        tc = _sel(own, t, zero)
        bos = ldg_i32(cu_v, tc)
        ln = ldg_i32(cu_v, tc + 1) - bos
        c0 = ldg_i32(co_v, tc)
        nt = ldg_i32(co_v, tc + 1) - c0
        total_c = ldg_i32(co_v, N)
        div = _sel(total_c > zero, total_c, one)
        cnt = (P * nt + div - 1) // div
        cnt = _min(_sel(cnt > one, cnt, one), _sel(nt > one, nt, one))
        cnt = _sel(own, cnt, zero)
        seg_len = (nt + cnt - 1) // _sel(cnt > zero, cnt, one)
        incl = cnt
        s_incl[t] = incl
        gpu.barrier()
        for k in range_constexpr(LOG):
            d = 1 << k
            far = t >= d
            prev = s_incl[_sel(far, t - d, zero)]
            incl = incl + _sel(far, prev, zero)
            gpu.barrier()
            s_incl[t] = incl
            gpu.barrier()
        used = s_incl[N - 1]
        start = incl - cnt

        if own:
            sti(ss_v, t, start)
        if t == 0:
            sti(ss_v, N, used)
        for it in range(0, cnt, 1):
            s = fx.Int32(it)
            cs = _min(s * seg_len, nt)
            sti(sc_v, start + s, bos + _min(cs * BT, ln))
            sti(so_v, start + s, c0 + cs)
            sti(sl_v, start + s, _sel(s == cnt - 1, one, zero))
        end_t = ldg_i32(cu_v, N)
        for it in range(used + t, NS + 1, fx.Int32(NP)):
            s = fx.Int32(it)
            sti(sc_v, s, end_t)
            sti(so_v, s, total_c)
            sti(sl_v, s, one)

    @flyc.jit
    def launch(
        cu: fx.Tensor,
        co: fx.Tensor,
        seg_cu: fx.Tensor,
        seg_co: fx.Tensor,
        seg_last: fx.Tensor,
        seq_seg: fx.Tensor,
        N: fx.Int32,
        P: fx.Int32,
        NS: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(cu, co, seg_cu, seg_co, seg_last, seq_seg, N, P, NS).launch(
            grid=(1, 1, 1), block=(NP, 1, 1), stream=stream
        )

    return launch
