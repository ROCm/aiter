# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""gfx1250 DSA decode top-k in one launch: a 1024-thread workgroup a row of up to 32K entries.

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

        def level(groups, lo, hi, need, par, hist=hist):
            """One radix level over the keys of [lo, hi]: (bin, keys above it, keys in it, shift)."""
            s = shift_of(lo, hi)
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

        def select(groups, lo, hi, need, done, tk, neq, par):
            """Radix levels until the need-th largest key T of the groups' keys in [lo, hi] is known: (T, keys equal to T to take)."""
            for it, sv in range(0, 3, 1, init=[lo, hi, need, done, tk, neq, par]):
                lo_, hi_, nd, dn, tk_, nq, pa = sv
                if dn == zero:
                    b, above, cnt, s = level(groups, lo_, hi_, nd, pa)
                    pa = one - pa
                    lo_, hi_, nd, dn, nq = step(b, above, cnt, s, lo_, hi_, nd)
                    tk_ = lo_
                res = yield [lo_, hi_, nd, dn, tk_, nq, pa]
            return res[4], res[5]

        def emit(groups, idx_of, tk, neq, rs_x, rs_o, rs_v):
            """Store keys above tk and the first neq equal to tk in index order: wave totals, then ballot ranks."""
            wc = zero
            for guard, keys in groups:
                if guard:
                    for k in keys:
                        wc = wc + popc(bal(k > tk)) + (popc(bal(k == tk)) << 13)
            wp, _t, _m, _n, _o = wave_red(wc, zero, zero, zero, 2)
            gp = wp & 0x1FFF
            ep = wp >> 13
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

        nn = i32_next_n
        lens_rs = buffer_ops.create_buffer_resource_from_addr(arg_lens)
        sl = buffer_ops.buffer_load(lens_rs, r // nn, vec_width=1, dtype=T.i32)
        L = imn(imx(fx.Int32(sl) - nn + r % nn + 1, zero), imn(i32_width, fx.Int32(MAX_LEN)))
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
                tk, neq = select(cgroups, t0, kmax, fx.Int32(K), zero, t0, zero, one)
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
                tk, neq = select(rgroups, fx.Int32(_NEG), kmax, fx.Int32(K), zero, fx.Int32(_NEG), zero, zero)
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
        i32_rows: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(arg_x, i32_stride, arg_lens, i32_next_n, i32_width, arg_out, i32_ostride, arg_val, i32_vstride).launch(
            grid=(fx.Int64(i32_rows), 1, 1), block=(NT, 1, 1), stream=stream
        )

    return launch
