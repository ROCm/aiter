# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""gfx1250 DSA decode top-k: a 1024-thread workgroup a row; rows up to 32K entries alone, longer rows from launch 1's slots.

Wave w holds a contiguous span of the row in registers (wide loads). A strided sample, taken while
the row loads, gives a threshold; one pass keeps the entries above it in the wave's LDS region
(index order; a crowded wave: a second pass into one list); radix levels select among them and
ballot ranks store them. A missed sample falls back to radix levels over the registers. Same output as
top_k_per_row_decode(stable=True): index order, ties to the smallest index, NaN above +inf, -0 < +0.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr import rocdl as fly_rocdl
from flydsl.expr.typing import T
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects import rocdl as _rocdl_ops

from aiter.ops.flydsl.kernels import buffer_ops
from aiter.ops.flydsl.kernels.kernels_common import atomic_add_i32
from aiter.ops.flydsl.kernels.topk.topk_common import _wave32_inclusive_sum_i32

NT = 1024  # threads
NW = NT // 32  # waves
G = 8  # groups of 4 keys a lane: rows up to 32 * NT
NB = 2048  # histogram bins (11 key bits a level)
R = 448  # candidates a wave's LDS region holds
RS = R + 32  # a wave's region and a spare slot a lane

MAX_LEN = 4 * G * NT
GMAX = 64  # filter blocks a row (longer rows: launch 1's table and slots)
NSL = 8192  # candidate slots a row
CHMIN = 4096  # fewest entries of a filter block
SEG = 8192  # a filter block's candidates past its slots
_NEG = -0x7F800001  # key of -inf: the lowest real key
_IMIN = -0x80000000  # no key: an empty slot
_IMAX = 0x7FFFFFFF  # key of every NaN


def build_topk_decode_onewg(K: int, HAS_VALS: bool):
    assert K & (K - 1) == 0 and 256 <= K <= 4096

    @fx.struct
    class Shared:
        hist: fx.Array[fx.Int32, 2 * NB, 16]
        slot: fx.Array[fx.Int32, 16 * NW, 16]
        ck: fx.Array[fx.Int32, NW * RS, 16]
        ci: fx.Array[fx.Int32, NW * RS, 16]

    @flyc.kernel(name=f"topk_decode_onewg_k{K}_v{int(HAS_VALS)}", known_block_size=[NT, 1, 1])
    def kernel(
        arg_x: fx.Int64,
        i32_stride: fx.Int32,
        arg_lens: fx.Int64,
        i32_next_n: fx.Int32,
        i32_width: fx.Int32,
        arg_out: fx.Int64,
        i32_ostride: fx.Int32,
        arg_val: fx.Int64,
        i32_vstride: fx.Int32,
        arg_slot: fx.Int64,
        arg_cand: fx.Int64,
        arg_tie: fx.Int64,
        arg_tab: fx.Int64,
        i32_g: fx.Int32,
    ):
        st = fx.SharedAllocator().allocate(Shared)
        hist = st.hist.peek().view(fx.make_layout(2 * NB, 1))
        slot = st.slot.peek().view(fx.make_layout(16 * NW, 1))
        ck = st.ck.peek().view(fx.make_layout(NW * RS, 1))
        ci = st.ci.peek().view(fx.make_layout(NW * RS, 1))
        tid = fx.Int32(fx.thread_idx.x)
        lane = tid & 31
        wave = fx.Int32(fly_rocdl.readfirstlane(T.i32, tid >> 5))
        r = fx.Int32(fx.block_idx.x)
        zero = fx.Int32(0)
        one = fx.Int32(1)
        imin = fx.Int32(_IMIN)
        imax = fx.Int32(_IMAX)

        def bar():
            # gpu.barrier's fences also wait for the row's global loads: LDS-only barrier (dscnt, then signal / wait)
            _llvm.inline_asm(
                None, [], "s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait -1", "~{memory}", has_side_effects=True
            )

        def imx(a, b):
            return (a > b).select(a, b)

        def imn(a, b):
            return (a < b).select(a, b)

        def wave_max(v):
            for i in range_constexpr(5):
                v = imx(v, v.shuffle_xor(fx.Int32(1 << i), fx.Int32(32)))
            return v

        def rdl(v, ln):
            return fx.Int32(fly_rocdl.readlane(T.i32, v, ln))

        def bal(pred):
            return fx.Int32(fly_rocdl.ballot(T.i32, pred))

        def first_lane(pred):
            return fx.Int32(fx.math.cttz(bal(pred)))

        def popc(m):
            return fx.Int32(fx.math.ctpop(m))

        def below(m, base):
            return fx.Int32(_rocdl_ops.mbcnt_lo(T.i32, m.ir_value(), fx.Int32(base).ir_value()))

        def shift_of(lo, hi):
            """Shift putting the keys of [lo, hi] into NB bins (from the float exponent of the span)."""
            e = (((hi - lo).shrui(one).to(fx.Float32).bitcast(fx.Int32)) >> 23) - 125
            return imx(e - 11, zero)

        def wave_red(wv, m1, m2, m3, reg, slot=slot):
            """Exclusive prefix of the wave-uniform wv over waves and its total; block max of m1 and of the wave-uniform m2, m3: one barrier."""
            sb = reg * 4 * NW
            w1 = wave_max(m1)
            if lane == 0:
                slot[sb + wave] = wv
                slot[sb + NW + wave] = w1
                slot[sb + 2 * NW + wave] = m2
                slot[sb + 3 * NW + wave] = m3
            bar()
            s = slot[sb + lane]
            si = _wave32_inclusive_sum_i32(s, lane)
            return (
                rdl(si - s, wave),
                rdl(si, fx.Int32(31)),
                wave_max(slot[sb + NW + lane]),
                wave_max(slot[sb + 2 * NW + lane]),
                wave_max(slot[sb + 3 * NW + lane]),
            )

        def hist_cross(need, par, hist=hist, slot=slot):
            """After the bins of buffer par are complete and a barrier: (bin of the need-th largest, keys above it, keys in it)."""
            hb = par * NB
            b1 = NB - 1 - 2 * tid
            h1 = hist[hb + b1]
            h0 = hist[hb + b1 - 1]
            hist[NB - hb + b1] = zero  # the other buffer: the next level's
            hist[NB - hb + b1 - 1] = zero
            inc = _wave32_inclusive_sum_i32(h1 + h0, lane)
            if lane == 31:
                slot[12 * NW + wave] = inc
            bar()
            sw = slot[12 * NW + lane]
            swi = _wave32_inclusive_sum_i32(sw, lane)
            wc = imn(first_lane(swi >= need), fx.Int32(NW - 1))
            n2 = need - rdl(swi - sw, wc)
            c1 = NB - 1 - 64 * wc - 2 * lane
            x1 = hist[hb + c1]
            x0 = hist[hb + c1 - 1]
            pi = _wave32_inclusive_sum_i32(x1 + x0, lane)
            lc = imn(first_lane(pi >= n2), fx.Int32(31))
            ex = rdl(pi - x1 - x0, lc)
            y1 = rdl(x1, lc)
            y0 = rdl(x0, lc)
            up = y1 >= n2 - ex
            b = NB - 1 - 64 * wc - 2 * lc - up.select(zero, one)
            return b, need - n2 + ex + up.select(zero, y1), up.select(y1, y0)

        def hadd(groups, lo, hi, s, par, hist=hist):
            """Histogram of the groups' keys of [lo, hi] at shift s into buffer par."""
            for guard, keys in groups:
                if guard:
                    for k in keys:
                        # lane 0's bin takes every lane's in one atomic (ties: no same-address serialization)
                        d = ((k >= lo) & (k <= hi)).select((k - lo).shrui(s), fx.Int32(-1))
                        f = rdl(d, zero)
                        eqf = d == f
                        nf = popc(bal(eqf))
                        if (lane == 0) & (f >= 0):
                            atomic_add_i32(hist, nf, par * NB + f, "workgroup")
                        if (d >= 0) & (d != f):
                            atomic_add_i32(hist, one, par * NB + d, "workgroup")

        def level(groups, lo, hi, need, par):
            """One radix level over the keys of [lo, hi]: (bin, keys above it, keys in it, shift)."""
            s = shift_of(lo, hi)
            hadd(groups, lo, hi, s, par)
            bar()
            b, above, cnt = hist_cross(need, par)
            return b, above, cnt, s

        def step(b, above, cnt, s, lo, hi, need):
            """Narrow [lo, hi] to bin b: (lo, hi, need, done, T, neq) for the next level."""
            need = need - above
            lo = lo + (b << s)
            top = lo + ((one << s) - 1)
            hi = (top < lo).select(hi, imn(hi, top))
            exact = cnt == need
            fin = exact | (s == zero)
            return lo, hi, need, fin.select(one, zero), exact.select(imax, need)

        def select(lvl, lo, hi, need, done, tk, neq, par):
            """Radix levels (lvl: one level) until the need-th largest key T of the keys in [lo, hi] is known: (T, keys equal to T to take)."""
            for it, sv in range(0, 3, 1, init=[lo, hi, need, done, tk, neq, par]):
                lo_, hi_, nd, dn, tk_, nq, pa = sv
                if dn == zero:
                    b, above, cnt, s = lvl(lo_, hi_, nd, pa)
                    pa = one - pa
                    lo_, hi_, nd, dn, nq = step(b, above, cnt, s, lo_, hi_, nd)
                    tk_ = lo_
                res = yield [lo_, hi_, nd, dn, tk_, nq, pa]
            return res[4], res[5]

        def emit(groups, idx_of, tk, neq, rs_x, rs_o, rs_v, g0=zero, e0=zero, reg=fx.Int32(2)):
            """Store keys above tk and the first neq equal to tk in index order after g0 above and e0 equal: wave totals, then ballot ranks
            (returns the groups' totals)."""
            wc = zero
            for guard, keys in groups:
                if guard:
                    for k in keys:
                        wc = wc + popc(bal(k > tk)) + (popc(bal(k == tk)) << 13)
            wp, wt, _m, _n, _o = wave_red(wc, zero, zero, zero, reg)
            gp = g0 + (wp & 0x1FFF)
            ep = e0 + (wp >> 13)
            for gi in range_constexpr(len(groups)):
                guard, keys = groups[gi]
                if guard:
                    mg = [bal(k > tk) for k in keys]
                    me = [bal(k == tk) for k in keys]
                    lg = gp
                    le = ep
                    for j in range_constexpr(len(keys)):
                        lg = below(mg[j], lg)
                        le = below(me[j], le)
                    for j in range_constexpr(len(keys)):
                        k = keys[j]
                        gt = k > tk
                        eq = k == tk
                        if gt | (eq & (le < neq)):
                            pos = lg + imn(le, neq)
                            idx = idx_of(gi, j)
                            buffer_ops.buffer_store(idx, rs_o, pos)
                            if const_expr(HAS_VALS):
                                v = k ^ ((k >> 31) & imax)
                                if k == imax:
                                    v = fx.Int32(buffer_ops.buffer_load(rs_x, idx, vec_width=1, dtype=T.i32))
                                buffer_ops.buffer_store(v, rs_v, pos)
                        lg = lg + gt.select(one, zero)
                        le = le + eq.select(one, zero)
                    for j in range_constexpr(len(keys)):
                        gp = gp + popc(mg[j])
                        ep = ep + popc(me[j])
            return wt & 0x1FFF, wt >> 13

        nn = i32_next_n
        lens_rs = buffer_ops.create_buffer_resource_from_addr(arg_lens)
        sl = buffer_ops.buffer_load(lens_rs, r // nn, vec_width=1, dtype=T.i32)
        Lf = imn(imx(fx.Int32(sl) - nn + r % nn + 1, zero), i32_width)
        L = imn(Lf, fx.Int32(MAX_LEN))
        rx = arg_x + fx.Int64(r) * fx.Int64(i32_stride) * 4
        rs_x = buffer_ops.create_buffer_resource_from_addr(rx, num_records_bytes=fx.Int64((L + 3) & -4) * 4)
        rs_o = buffer_ops.create_buffer_resource_from_addr(
            arg_out + fx.Int64(r) * fx.Int64(i32_ostride) * 4, num_records_bytes=K * 4
        )
        rs_v = rs_o
        if const_expr(HAS_VALS):
            rs_v = buffer_ops.create_buffer_resource_from_addr(
                arg_val + fx.Int64(r) * fx.Int64(i32_vstride) * 4, num_records_bytes=K * 4
            )
        for i in range_constexpr(2 * NB // NT):
            hist[tid + i * NT] = zero
        if L <= K:
            # the whole row in index order, -1 / -inf padded
            for i in range_constexpr((K + NT - 1) // NT):
                o = tid + i * NT
                if o < K:
                    buffer_ops.buffer_store((o < L).select(o, fx.Int32(-1)), rs_o, o)
                    if const_expr(HAS_VALS):
                        v = buffer_ops.buffer_load(rs_x, o, vec_width=1, dtype=T.i32, mask=o < L)
                        buffer_ops.buffer_store((o < L).select(v, fx.Int32(-0x800000)), rs_v, o)
        elif Lf > fx.Int32(MAX_LEN):
            # a row past MAX_LEN: launch 1 (split filter) left its keys above T in the row's slots, block j's in [j << ls, (j + 1) << ls)
            rs_xl = buffer_ops.create_buffer_resource_from_addr(rx, num_records_bytes=fx.Int64((Lf + 3) & -4) * 4)
            rs_t = buffer_ops.create_buffer_resource_from_addr(
                arg_tab + fx.Int64(r) * (4 * (2 * GMAX + 1)), num_records_bytes=4 * (2 * GMAX + 1)
            )
            ge = imn(imx(i32_g, one), (Lf + (CHMIN - 1)) >> 12)
            # 13 - bit length of ge - 1 (from its float exponent), as launch 1
            ls = fx.Int32(13) - imx((((ge - one).to(fx.Float32).bitcast(fx.Int32)) >> 23) - 126, zero)
            cap = one << ls
            tf = fx.Int32(buffer_ops.buffer_load(rs_t, fx.Int32(2 * GMAX), vec_width=1, dtype=T.i32))
            c0 = fx.Int32(buffer_ops.buffer_load(rs_t, lane, vec_width=1, dtype=T.i32, mask=lane < ge))
            c1 = fx.Int32(buffer_ops.buffer_load(rs_t, lane + 32, vec_width=1, dtype=T.i32, mask=lane + 32 < ge))
            c0 = (lane < ge).select(c0, zero)
            c1 = (lane + 32 < ge).select(c1, zero)
            ovf = popc(bal((c0 > cap) | (c1 > cap)))
            # past its slots a block keeps up to SEG more in its own segment
            lost = popc(bal((c0 > cap + SEG) | (c1 > cap + SEG)))
            i0 = _wave32_inclusive_sum_i32(c0, lane)
            i1 = _wave32_inclusive_sum_i32(c1, lane) + rdl(i0, fx.Int32(31))
            gtot = rdl(i1, fx.Int32(31))
            q0 = fx.Int32(buffer_ops.buffer_load(rs_t, lane + GMAX, vec_width=1, dtype=T.i32, mask=lane < ge))
            q1 = fx.Int32(buffer_ops.buffer_load(rs_t, lane + GMAX + 32, vec_width=1, dtype=T.i32, mask=lane + 32 < ge))
            q0 = (lane < ge).select(q0, zero)
            q1 = (lane + 32 < ge).select(q1, zero)
            j0 = _wave32_inclusive_sum_i32(imn(q0, fx.Int32(K)), lane)
            j1 = _wave32_inclusive_sum_i32(imn(q1, fx.Int32(K)), lane) + rdl(j0, fx.Int32(31))
            etot = rdl(_wave32_inclusive_sum_i32(q0 + q1, lane), fx.Int32(31))
            wr = wave * RS
            if (lost == zero) & (gtot >= fx.Int32(K)) & (gtot <= fx.Int32(NW * R)):
                rs_s = buffer_ops.create_buffer_resource_from_addr(
                    arg_slot + fx.Int64(r) * (8 * NSL), num_records_bytes=8 * NSL
                )
                cw = zero
                kx = imin
                if ovf == zero:
                    # wave w compacts slots [256 w, 256 w + 256): their valid ones are in index order
                    es = []
                    for i in range_constexpr(NSL // NT):
                        es.append(buffer_ops.buffer_load(rs_s, (256 * wave + 32 * i + lane) * 2, vec_width=2, dtype=T.i32))
                    for i in range_constexpr(NSL // NT):
                        sw = 256 * wave + 32 * i
                        bj = sw >> ls
                        cg = (bj < 32).select(rdl(c0, bj & 31), rdl(c1, bj & 31))
                        v = (bj < ge) & (((sw + lane) & (cap - 1)) < cg)
                        ev = fx.Vector(es[i])
                        kb = fx.Int32(ev[0])
                        mv = bal(v)
                        q = below(mv, cw)
                        if v:
                            ck[wr + q] = kb
                            ci[wr + q] = fx.Int32(ev[1]) & 0xFFFFFF
                        k = kb ^ ((kb >> 31) & imax)
                        k = ((kb & imax) > fx.Int32(0x7F800000)).select(imax, k)
                        kx = imx(kx, v.select(k, imin))
                        cw = cw + popc(mv)
                else:
                    # a block overflowed into its segment: candidate q (index order) of block b sits at q - pre[b] of slots, then segment
                    rs_c = buffer_ops.create_buffer_resource_from_addr(
                        arg_cand + fx.Int64(r) * fx.Int64(i32_g) * (8 * SEG), num_records_bytes=fx.Int64(i32_g) * (8 * SEG)
                    )
                    bar()  # the start's zeroing of hist is done
                    if wave == zero:
                        # exclusive prefix of the block counts (no block: past every candidate) in hist (zeroed by the first level)
                        hist[lane] = (lane < ge).select(i0 - c0, imax)
                        hist[lane + 32] = (lane + 32 < ge).select(i1 - c1, imax)
                    bar()
                    cs = (gtot + 31) >> 5
                    cw = imx(imn(gtot - wave * cs, cs), zero)
                    # every search, then every load, then the stores: the loads overlap
                    pbs = []
                    for i in range_constexpr(R // 32):
                        q = wave * cs + 32 * i + lane
                        pb = zero
                        for st_ in range_constexpr(6):
                            pr = hist[pb + (32 >> st_)]
                            pb = (pr <= q).select(pb + (32 >> st_), pb)
                        pbs.append((pb, q - hist[pb]))
                    evs = []
                    for i in range_constexpr(R // 32):
                        pb, p = pbs[i]
                        v = fx.Int32(32 * i) + lane < cw
                        ins = p < cap
                        e1 = buffer_ops.buffer_load(rs_s, ((pb << ls) + p) * 2, vec_width=2, dtype=T.i32, mask=v & ins)
                        e2 = buffer_ops.buffer_load(rs_c, (pb * SEG + p - cap) * 2, vec_width=2, dtype=T.i32, mask=v & ~ins)
                        evs.append((v, ins, e1, e2))
                    for i in range_constexpr(R // 32):
                        v, ins, e1, e2 = evs[i]
                        e1 = fx.Vector(e1)
                        e2 = fx.Vector(e2)
                        kb = ins.select(fx.Int32(e1[0]), fx.Int32(e2[0]))
                        if v:
                            ck[wr + 32 * i + lane] = kb
                            ci[wr + 32 * i + lane] = ins.select(fx.Int32(e1[1]), fx.Int32(e2[1])) & 0xFFFFFF
                        k = kb ^ ((kb >> 31) & imax)
                        k = ((kb & imax) > fx.Int32(0x7F800000)).select(imax, k)
                        kx = imx(kx, v.select(k, imin))
                _p, _n, kmax, _c, _f = wave_red(zero, kx, zero, zero, 1)
                lgroups = []
                for j in range_constexpr(R // 32):
                    q = 32 * j + lane
                    cb = ck[wr + q]
                    k = cb ^ ((cb >> 31) & imax)
                    k = ((cb & imax) > fx.Int32(0x7F800000)).select(imax, k)
                    lgroups.append((fx.Int32(32 * j) < cw, [(q < cw).select(k, imin)]))
                # launch 1 keeps keys strictly above its T (an unsigned key: ours with the sign bit flipped)
                lo = (tf ^ imin) + one
                tk, neq = select(lambda a, b_, c, d: level(lgroups, a, b_, c, d), lo, kmax, fx.Int32(K), zero, lo, zero, one)
                emit(lgroups, lambda gi, j: ci[wr + 32 * gi + lane], tk, neq, rs_xl, rs_o, rs_v)
            elif (lost == zero) & (gtot < fx.Int32(K)) & (gtot + etot >= fx.Int32(K)):
                # T is the K-th key: the candidates and the first K - GT of T's ties (launch 1's tie lists), merged by rank
                need = fx.Int32(K) - gtot
                rs_s = buffer_ops.create_buffer_resource_from_addr(
                    arg_slot + fx.Int64(r) * (8 * NSL), num_records_bytes=8 * NSL
                )
                rs_c = buffer_ops.create_buffer_resource_from_addr(
                    arg_cand + fx.Int64(r) * fx.Int64(i32_g) * (8 * SEG), num_records_bytes=fx.Int64(i32_g) * (8 * SEG)
                )
                rs_e = buffer_ops.create_buffer_resource_from_addr(
                    arg_tie + fx.Int64(r) * fx.Int64(i32_g) * (4 * K), num_records_bytes=fx.Int64(i32_g) * (4 * K)
                )
                bar()  # the start's zeroing of hist is done
                if wave == zero:
                    # exclusive prefixes of the block counts and of their first K ties (no block: past every one)
                    hist[lane] = (lane < ge).select(i0 - c0, imax)
                    hist[lane + 32] = (lane + 32 < ge).select(i1 - c1, imax)
                    hist[64 + lane] = (lane < ge).select(j0 - imn(q0, fx.Int32(K)), imax)
                    hist[96 + lane] = (lane + 32 < ge).select(j1 - imn(q1, fx.Int32(K)), imax)
                bar()
                mg = []
                for i in range_constexpr(K // NT if K >= NT else 1):
                    q = tid + i * NT
                    va = q < gtot
                    vb = q < need
                    pa = zero
                    pe = zero
                    for st_ in range_constexpr(6):
                        pr = hist[pa + (32 >> st_)]
                        pa = (pr <= q).select(pa + (32 >> st_), pa)
                        pr = hist[64 + pe + (32 >> st_)]
                        pe = (pr <= q).select(pe + (32 >> st_), pe)
                    p = q - hist[pa]
                    ins = p < cap
                    e1 = fx.Vector(buffer_ops.buffer_load(rs_s, ((pa << ls) + p) * 2, vec_width=2, dtype=T.i32, mask=va & ins))
                    e2 = fx.Vector(buffer_ops.buffer_load(rs_c, (pa * SEG + p - cap) * 2, vec_width=2, dtype=T.i32, mask=va & ~ins))
                    ib = fx.Int32(buffer_ops.buffer_load(rs_e, pe * K + q - hist[64 + pe], vec_width=1, dtype=T.i32, mask=vb))
                    ia = va.select(ins.select(fx.Int32(e1[1]), fx.Int32(e2[1])) & 0xFFFFFF, imax)
                    ib = vb.select(ib, imax)
                    if q < fx.Int32(K):
                        ck[q] = ia
                        ci[q] = ib
                    mg.append((q, va, vb, ia, ib, ins.select(fx.Int32(e1[0]), fx.Int32(e2[0]))))
                bar()
                for q, va, vb, ia, ib, ba in mg:
                    # place = own rank + entries of the other (sorted) list below it
                    oa = zero
                    ob = zero
                    for st_ in range_constexpr(K.bit_length() - 1):
                        h = K >> (st_ + 1)
                        oa = (ci[oa + h - 1] < ia).select(oa + h, oa)
                        ob = (ck[ob + h - 1] < ib).select(ob + h, ob)
                    oa = oa + (ci[oa] < ia).select(one, zero)
                    ob = ob + (ck[ob] < ib).select(one, zero)
                    if va:
                        buffer_ops.buffer_store(ia, rs_o, q + oa)
                        if const_expr(HAS_VALS):
                            buffer_ops.buffer_store(ba, rs_v, q + oa)
                    if vb:
                        buffer_ops.buffer_store(ib, rs_o, q + ob)
                        if const_expr(HAS_VALS):
                            buffer_ops.buffer_store(
                                fx.Int32(buffer_ops.buffer_load(rs_xl, ib, vec_width=1, dtype=T.i32)), rs_v, q + ob
                            )
            else:
                # too many keys above T, or too few with its ties: exact levels in chunks of MAX_LEN, chunked emit
                nch = (Lf + (MAX_LEN - 1)) >> 15

                def chunk(c, rs_xl=rs_xl):
                    cb = fx.Int32(c) * MAX_LEN + wave * (MAX_LEN // NW)
                    gs = []
                    for g in range_constexpr(G):
                        o = cb + 128 * g + 4 * lane
                        rv = fx.Vector(buffer_ops.buffer_load(rs_xl, o, vec_width=4, dtype=T.i32, mask=o < Lf))
                        ks = []
                        for j in range_constexpr(4):
                            bb = fx.Int32(rv[j])
                            k = bb ^ ((bb >> 31) & imax)
                            k = ((bb & imax) > fx.Int32(0x7F800000)).select(imax, k)
                            ks.append((o + j < Lf).select(k, imin))
                        gs.append((cb + 128 * g < Lf, ks))
                    return gs

                def slevel(lo, hi, need, par):
                    s = shift_of(lo, hi)
                    for c in range(zero, nch, 1):
                        hadd(chunk(c), lo, hi, s, par)
                    bar()
                    b, above, cnt = hist_cross(need, par)
                    return b, above, cnt, s

                bar()
                tk, neq = select(slevel, fx.Int32(_NEG), imax, fx.Int32(K), zero, fx.Int32(_NEG), zero, zero)
                for c, sv in range(zero, nch, 1, init=[zero, zero]):
                    g0, e0 = sv
                    tg, te = emit(
                        chunk(c),
                        lambda gi, j: fx.Int32(c) * MAX_LEN + wave * (MAX_LEN // NW) + 128 * gi + 4 * lane + j,
                        tk,
                        neq,
                        rs_xl,
                        rs_o,
                        rs_v,
                        g0,
                        e0,
                        2 + (fx.Int32(c) & 1),
                    )
                    res = yield [g0 + tg, e0 + te]
        else:
            ept = imn(((L + 4095) >> 12) << 2, fx.Int32(4 * G))
            ng = ept >> 2
            # wave w holds entries [w * 32 * ept, (w + 1) * 32 * ept); its group g: 128 entries, 4 a lane (wide loads)
            wbase = wave * (ept << 5)
            big = L >= 2 * K
            # the sample (a key a thread, spread over the row) loads first: its threshold is found while the row loads
            sb_ = fx.Int32(
                buffer_ops.buffer_load(
                    rs_x, (tid * L) >> 10, vec_width=1, dtype=T.i32, mask=big
                )
            )
            # no stable FlyDSL op orders loads: an empty asm with a memory clobber keeps the sample's load first
            _llvm.inline_asm(None, [], "", "~{memory}", has_side_effects=True)
            raw = []
            for g in range_constexpr(G):
                o = wbase + 128 * g + 4 * lane
                raw.append(buffer_ops.buffer_load(rs_x, o, vec_width=4, dtype=T.i32, mask=(fx.Int32(g) < ng) & (o < L)))
            t0 = fx.Int32(_NEG)
            if big:
                sk = sb_ ^ ((sb_ >> 31) & imax)
                sk = ((sb_ & imax) > fx.Int32(0x7F800000)).select(imax, sk)
                _e, _n, smax, nsmin, _f = wave_red(zero, sk, wave_max(~sk), zero, 0)
                smin = ~nsmin
                lam = fx.Float32(K * NT) / L.to(fx.Float32)
                z = (lam < fx.Float32(48.0)).select(fx.Float32(6.0), fx.Float32(4.5))
                m = imn((lam + z * fx.math.sqrt(lam)).to(fx.Int32) + 2, fx.Int32(NT))
                b, _a, _c, s = level([(big, [sk])], smin, smax, m, zero)
                t0 = smin + (b << s)
                # keys -0 and +0 are one float: below both
                t0 = ((t0 == zero) | (t0 == fx.Int32(-1))).select(fx.Int32(-2), t0)
            else:
                bar()
            # keys >= t0 are the floats >= f0, and NaN
            f0 = (t0 ^ ((t0 >> 31) & imax)).bitcast(fx.Float32)
            # one pass: entries >= f0 (and NaN) to the wave's region in index order
            lim = L - wbase - 4 * lane

            def compact(base, spread, ck=ck, ci=ci):
                """Entries >= f0 (and NaN) to LDS from base in index order (spread: a wave's region, the overflow to a
                spare slot a lane; else one list): (the wave's count, the max float)."""
                cw = zero
                kmf = fx.Float32(float("-inf"))
                for gi in range_constexpr(G):
                    guard = fx.Int32(gi) < ng
                    if guard:
                        rv = fx.Vector(raw[gi])
                        bs = [fx.Int32(rv[j]) for j in range_constexpr(4)]
                        sel = []
                        ms = []
                        for j in range_constexpr(4):
                            x = bs[j].bitcast(fx.Float32)
                            # not below f0: NaN too
                            sj = (fx.Int32(128 * gi + j) < lim) & ~(x < f0)
                            sel.append(sj)
                            ms.append(bal(sj))
                            if const_expr(spread):
                                kmf = kmf.maximumf(x)
                        q = cw
                        for j in range_constexpr(4):
                            q = below(ms[j], q)
                        if sel[0] | sel[1] | sel[2] | sel[3]:
                            for j in range_constexpr(4):
                                a = base + q
                                if const_expr(spread):
                                    a = sel[j].select(base + imn(q, fx.Int32(R)), base + R + lane)
                                if const_expr(spread):
                                    ck[a] = bs[j]
                                    ci[a] = wbase + 128 * gi + 4 * lane + j
                                else:
                                    if sel[j]:
                                        ck[a] = bs[j]
                                        ci[a] = wbase + 128 * gi + 4 * lane + j
                                q = q + sel[j].select(one, zero)
                        for j in range_constexpr(4):
                            cw = cw + popc(ms[j])
                return cw, kmf

            wr = wave * RS
            cw, kmf = compact(wr, True)
            # NaN-propagating max: any NaN makes it the NaN key
            kb = kmf.bitcast(fx.Int32)
            kb = ((kb & imax) > fx.Int32(0x7F800000)).select(imax, kb ^ ((kb >> 31) & imax))
            p, nc, kmax, cmax, _f = wave_red(cw, kb, cw, zero, 1)
            fits = (nc >= K) & (nc <= NW * R)
            if fits & (cmax > R):
                # a crowded wave (keys above f0 bunched in the row): again into one list, then even shares a wave
                _c, _m = compact(p, False)
                bar()
                cs = (nc + 31) >> 5
                wr = wave * cs
                cw = imx(imn(nc - wr, cs), zero)
            if fits:
                cgroups = []
                for j in range_constexpr(R // 32):
                    q = 32 * j + lane
                    cb = ck[wr + q]
                    k = cb ^ ((cb >> 31) & imax)
                    k = ((cb & imax) > fx.Int32(0x7F800000)).select(imax, k)
                    cgroups.append((fx.Int32(32 * j) < cw, [(q < cw).select(k, imin)]))
                tk, neq = select(lambda a, b_, c, d: level(cgroups, a, b_, c, d), t0, kmax, fx.Int32(K), zero, t0, zero, one)
                emit(cgroups, lambda gi, j: ci[wr + 32 * gi + lane], tk, neq, rs_x, rs_o, rs_v)
            else:
                # the sample missed (too few or too many entries above it) or a wave is crowded: levels over the registers
                ks = []
                for g in range_constexpr(G):
                    rv = fx.Vector(raw[g])
                    for j in range_constexpr(4):
                        bb = fx.Int32(rv[j])
                        k = bb ^ ((bb >> 31) & imax)
                        k = ((bb & imax) > fx.Int32(0x7F800000)).select(imax, k)
                        ks.append((wbase + 128 * g + 4 * lane + j < L).select(k, imin))
                rgroups = [(fx.Int32(g) < ng, ks[4 * g : 4 * g + 4]) for g in range_constexpr(G)]
                b1 = NB - 1 - 2 * tid
                hist[b1] = zero
                hist[b1 - 1] = zero
                hist[NB + b1] = zero
                hist[NB + b1 - 1] = zero
                bar()
                tk, neq = select(
                    lambda a, b_, c, d: level(rgroups, a, b_, c, d), fx.Int32(_NEG), kmax, fx.Int32(K), zero, fx.Int32(_NEG), zero, zero
                )
                emit(rgroups, lambda gi, j: wbase + 128 * gi + 4 * lane + j, tk, neq, rs_x, rs_o, rs_v)

    @flyc.jit
    def launch(
        arg_x: fx.Int64,
        i32_stride: fx.Int32,
        arg_lens: fx.Int64,
        i32_next_n: fx.Int32,
        i32_width: fx.Int32,
        arg_out: fx.Int64,
        i32_ostride: fx.Int32,
        arg_val: fx.Int64,
        i32_vstride: fx.Int32,
        arg_slot: fx.Int64,
        arg_cand: fx.Int64,
        arg_tie: fx.Int64,
        arg_tab: fx.Int64,
        i32_g: fx.Int32,
        i32_rows: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            arg_x, i32_stride, arg_lens, i32_next_n, i32_width, arg_out, i32_ostride, arg_val, i32_vstride, arg_slot, arg_cand, arg_tie, arg_tab, i32_g
        ).launch(
            grid=(fx.Int64(i32_rows), 1, 1), block=(NT, 1, 1), stream=stream
        )

    return launch
