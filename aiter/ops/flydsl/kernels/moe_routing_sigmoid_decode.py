# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""gfx1250 decode MoE routing in one launch: sigmoid(+bias) flat top-16, renorm, expert sort, ExptData.

Workgroup 0 routes every row, one wave a row: approximate scores and the 16th-largest lane maximum give a
candidate set (<= 64, else an exact radix select over the row), the exact scores of the candidates are ranked
against each other (LDS broadcast), the winners are renormed. LDS row bitmasks per expert give counts and
token-order ranks; after one barrier every wave scans all experts itself, so no other barrier follows and the
global stores never wait. Workgroups 1..T only quantize their row to MXFP8. No workgroup waits on another.
Bit for bit the outputs of routing_sigmoid_decode_gluon (MODE 0).
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl._mlir.dialects import rocdl as _rocdl_ops
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr import rocdl as fly_rocdl
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels import buffer_ops
from aiter.ops.flydsl.kernels.kernels_common import atomic_or_i32
from aiter.ops.flydsl.kernels.topk.topk_common import _wave32_inclusive_sum_i32

K = 16
NCAND = 64  # candidates a row takes on the fast path
_NLOG2E = -1.44269502162933349609375  # f32 of -log2(e), as Triton's exp lowering
_IMAX = 0x7FFFFFFF
_IMIN = -0x80000000


def tree(vs, op):
    """Pairwise reduction of a Python list of values: a log-depth dependency chain (plain Python, not traced)."""
    return vs[0] if len(vs) == 1 else op(tree(vs[: len(vs) // 2], op), tree(vs[len(vs) // 2 :], op))


@functools.cache
def build_routing_decode(E, NW, TMAX, X_BF16, HAS_BIAS, LOW_ID, RS, BML2, QUANT, QD):
    assert E % 128 == 0 and E <= 1024 and TMAX % 32 == 0
    NT = 32 * NW
    EPL = E // 32  # columns a lane holds: lane l has [l * EPL, (l + 1) * EPL)
    EP = 1 << (E - 1).bit_length()
    NWORDS = TMAX // 32
    GPT = (TMAX * K + NT - 1) // NT  # gates a thread places
    ROUND_W = HAS_BIAS and X_BF16
    QPASS = (QD + 8 * NT - 1) // (8 * NT) if QUANT else 0
    XEL = fx.BFloat16 if X_BF16 else fx.Float32

    @fx.struct
    class Shared:
        s_x: fx.Array[fx.Float32, NW * E, 16]
        s_bias: fx.Array[fx.Float32, E, 16]
        s_q: fx.Array[fx.Int64, NW * NCAND, 16]
        s_cc: fx.Array[fx.Int32, NW * NCAND + 32, 16]
        s_wk: fx.Array[fx.Int32, NW * K + 32, 16]
        s_wc: fx.Array[fx.Int32, NW * K + 32, 16]
        s_col: fx.Array[fx.Int32, TMAX * K + 32, 16]
        s_w: fx.Array[fx.Float32, TMAX * K + 32, 16]
        s_mask: fx.Array[fx.Int32, NWORDS * EP, 16]
        s_base: fx.Array[fx.Int32, NW * E, 16]
        s_tm: fx.Array[fx.Int32, TMAX * K + 32, 16]

    name = f"routing_decode_fly_e{E}_w{NW}_t{TMAX}_x{int(X_BF16)}_b{int(HAS_BIAS)}_l{int(LOW_ID)}_m{BML2}_q{QD if QUANT else 0}"

    @flyc.kernel(name=name, known_block_size=[NT, 1, 1])
    def kernel(
        arg_x: fx.Int64,
        i32_sx: fx.Int32,
        arg_bias: fx.Int64,
        arg_topk: fx.Int64,
        arg_hist: fx.Int64,
        arg_oraw: fx.Int64,
        arg_opad: fx.Int64,
        arg_bpm: fx.Int64,
        arg_gidx: fx.Int64,
        arg_sidx: fx.Int64,
        arg_gs: fx.Int64,
        i32_t: fx.Int32,
        i32_mnt: fx.Int32,
        arg_h: fx.Int64,
        i32_sh: fx.Int32,
        arg_hq: fx.Int64,
        arg_hs: fx.Int64,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        bid = fx.Int32(fx.block_idx.x)
        lane = tid & 31
        wave = tid >> 5
        zero = fx.Int32(0)
        one = fx.Int32(1)
        imax = fx.Int32(_IMAX)
        imin = fx.Int32(_IMIN)
        nt = fx.Int32(i32_t)
        ng = nt * K

        def lds_barrier():
            # workgroup barrier for LDS only: unlike gpu.barrier it does not wait for outstanding global stores
            llvm.inline_asm(
                None, [], "s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait -1", "", has_side_effects=True
            )

        def bal(pred):
            return fx.Int32(fly_rocdl.ballot(T.i32, pred))

        def popc(m):
            return fx.Int32(fx.math.ctpop(m))

        def below(m):
            return fx.Int32(_rocdl_ops.mbcnt_lo(T.i32, m.ir_value(), zero.ir_value()))

        def rdl(v, ln):
            return fx.Int32(fly_rocdl.readlane(T.i32, v, ln))

        def xl(v, o):
            # lane i gets lane i ^ o: DPP row_xmask inside 16-lane rows, permlanex16 across them (no LDS)
            isf = isinstance(v, fx.Float32)
            raw = (v.bitcast(fx.Int32) if isf else v).ir_value()
            if const_expr(o < 16):
                mv = _rocdl_ops.update_dpp(T.i32, raw, raw, 0x160 | o, 0xF, 0xF, False)
            else:
                mv = _rocdl_ops.permlanex16(
                    T.i32, raw, raw, fx.Int32(0x76543210).ir_value(), fx.Int32(-0x1234568).ir_value(), False, False
                )
            return fx.Int32(mv).bitcast(fx.Float32) if isf else fx.Int32(mv)

        def wred(v, mx):
            for i in range_constexpr(5):
                v = mx(v, xl(v, 1 << i))
            return v

        def imax_(a, b):
            return (a > b).select(a, b)

        def imin_(a, b):
            return (a < b).select(a, b)

        def iadd(a, b):
            return a + b

        def skey(v):
            # float -> int32 ordered as the float (signed compare); -0 < +0
            b = v.bitcast(fx.Int32)
            return b ^ ((b >> 31) & imax)

        def exact(xk, bk):
            # bit for bit routing_sigmoid_decode_gluon's exact score
            v = fx.Float32(1.0) / (fx.Float32(1.0) + fx.math.exp2(xk * fx.Float32(_NLOG2E)))
            if const_expr(HAS_BIAS):
                v = v + bk
            return v

        if bid == zero:
            st = fx.SharedAllocator().allocate(Shared).peek()
            s_x = st.s_x.view(fx.make_layout(NW * E, 1))
            s_bias = st.s_bias.view(fx.make_layout(E, 1))
            s_q = st.s_q.view(fx.make_layout(NW * NCAND, 1))
            s_cc = st.s_cc.view(fx.make_layout(NW * NCAND + 32, 1))
            s_wk = st.s_wk.view(fx.make_layout(NW * K + 32, 1))
            s_wc = st.s_wc.view(fx.make_layout(NW * K + 32, 1))
            s_col = st.s_col.view(fx.make_layout(TMAX * K + 32, 1))
            s_w = st.s_w.view(fx.make_layout(TMAX * K + 32, 1))
            s_mask = st.s_mask.view(fx.make_layout(NWORDS * EP, 1))
            s_base = st.s_base.view(fx.make_layout(NW * E, 1))
            s_tm = st.s_tm.view(fx.make_layout(TMAX * K + 32, 1))
            rs_x = buffer_ops.create_buffer_resource_from_addr(
                arg_x, num_records_bytes=fx.Int64(nt - 1) * fx.Int64(i32_sx) * (2 if X_BF16 else 4) + E * (2 if X_BF16 else 4)
            )
            rs_b = buffer_ops.create_buffer_resource_from_addr(arg_bias, num_records_bytes=E * 4)
            rs_topk = buffer_ops.create_buffer_resource_from_addr(arg_topk, num_records_bytes=ng * 2)
            rs_hist = buffer_ops.create_buffer_resource_from_addr(arg_hist, num_records_bytes=E * 4)
            rs_oraw = buffer_ops.create_buffer_resource_from_addr(arg_oraw, num_records_bytes=(E + 1) * 4)
            rs_opad = buffer_ops.create_buffer_resource_from_addr(arg_opad, num_records_bytes=(E + 1) * 4)
            rs_bpm = buffer_ops.create_buffer_resource_from_addr(arg_bpm, num_records_bytes=i32_mnt * 4)
            rs_gidx = buffer_ops.create_buffer_resource_from_addr(arg_gidx, num_records_bytes=ng * 2)
            rs_sidx = buffer_ops.create_buffer_resource_from_addr(arg_sidx, num_records_bytes=ng * 2)
            rs_gs = buffer_ops.create_buffer_resource_from_addr(arg_gs, num_records_bytes=ng * (2 if X_BF16 else 4))
            lb = lane * EPL

            def load_row(rr):
                return [
                    buffer_ops.buffer_load(rs_x, rr * i32_sx + lb + 4 * i, vec_width=4, dtype=XEL, mask=rr < nt)
                    for i in range_constexpr(EPL // 4)
                ]

            xpre = load_row(wave)
            # bias: registers (approximate scores) and LDS (exact scores of candidates)
            bias = []
            for i in range_constexpr(EPL // 4):
                if const_expr(HAS_BIAS):
                    bv = fx.Vector(buffer_ops.buffer_load(rs_b, lb + 4 * i, vec_width=4, dtype=T.f32))
                    bias += [fx.Float32(bv[j]) for j in range_constexpr(4)]
                else:
                    bias += [fx.Float32(0.0)] * 4
            if const_expr(HAS_BIAS):
                # every wave holds the whole bias vector: each writes it (same values)
                for i in range_constexpr(EPL):
                    s_bias[lb + i] = bias[i]
            for i in range_constexpr(NWORDS * EP // NT if NWORDS * EP >= NT else 1):
                if tid + i * NT < NWORDS * EP:
                    s_mask[tid + i * NT] = zero
            lds_barrier()
            # ---------------- top-k: one wave a row, the next row's logits in flight ----------------
            for ri, rstate in range(wave, nt, NW, init=xpre):
                r = fx.Int32(ri)
                xraw = list(rstate)
                xnext = load_row(r + NW)
                xs = []
                for i in range_constexpr(EPL // 4):
                    xv = fx.Vector(xraw[i])
                    for j in range_constexpr(4):
                        xs.append(xv[j].to(fx.Float32) if X_BF16 else fx.Float32(xv[j]))
                for i in range_constexpr(EPL):
                    s_x[wave * E + lb + i] = xs[i]
                # approximate scores (hardware exp / reciprocal) pick a candidate superset; exact scores rank it
                va = []
                for i in range_constexpr(EPL):
                    ea = fx.math.exp2(xs[i] * fx.Float32(_NLOG2E), fastmath="afn")
                    ra = fx.Float32(fly_rocdl.rcp(T.f32, (ea + fx.Float32(1.0)).ir_value()))
                    va.append(ra + bias[i])
                lm = tree(va, lambda a, b: a.maximumf(b))
                bad = bal(lm != lm) != zero
                # 16th-largest lane maximum: bitonic sort of the 32 lane maxima (ascending), lane 16
                sv = lm
                for kk in range_constexpr(1, 6):
                    for jj in range_constexpr(kk - 1, -1, -1):
                        p = xl(sv, 1 << jj)
                        takemin = ((lane >> kk) & 1) == ((lane >> jj) & 1)
                        sv = takemin.select(sv.minimumf(p), sv.maximumf(p))
                tau = fx.Float32(fly_rocdl.readlane(T.f32, sv, fx.Int32(16)))
                thr = tau - (fx.math.absf(tau) * fx.Float32(3.814697265625e-06) + fx.Float32(9.5367431640625e-07))
                m = tree([(va[i] < thr).select(zero, fx.Int32(1 << i)) for i in range_constexpr(EPL)], lambda a, b: a | b)
                cnt = popc(m)
                n = rdl(_wave32_inclusive_sum_i32(cnt, lane), fx.Int32(31))
                bad = bad | (n > NCAND) | (n < K)
                if bad:
                    # rare rows (ties, NaN, flat): exact top-16 over the whole row, radix select on exact keys
                    sk = []
                    for i in range_constexpr(EPL):
                        sk.append(skey(exact(xs[i], bias[i])))
                    tu = zero
                    for it, tstate in range(0, 32, 1, init=[tu]):
                        tr = tstate[0] | (fx.Int32(1) << (31 - fx.Int32(it)))
                        trs = tr ^ imin
                        c = zero
                        for i in range_constexpr(EPL):
                            c = c + (sk[i] >= trs).select(one, zero)
                        c = wred(c, iadd)
                        tn = (c >= K).select(tr, tstate[0])
                        tres = yield [tn]
                    ts = fx.Int32(tres) ^ imin
                    cg = zero
                    ce = zero
                    for i in range_constexpr(EPL):
                        cg = cg + (sk[i] > ts).select(one, zero)
                        ce = ce + (sk[i] == ts).select(one, zero)
                    need = K - wred(cg, iadd)
                    ie = _wave32_inclusive_sum_i32(ce, lane)
                    te = rdl(ie, fx.Int32(31))
                    q = ie - ce
                    m = zero
                    for i in range_constexpr(EPL):
                        eq = sk[i] == ts
                        take = (q < need) if LOW_ID else (q >= te - need)
                        m = m | ((sk[i] > ts) | (eq & take)).select(fx.Int32(1 << i), zero)
                        q = q + eq.select(one, zero)
                    cnt = popc(m)
                    n = fx.Int32(K)
                # candidate columns to slots in column order (each lane walks its bits)
                inc = _wave32_inclusive_sum_i32(cnt, lane)
                slot = wave * NCAND + inc - cnt
                cmax = fx.Int32(fly_rocdl.readfirstlane(T.i32, wred(cnt, imax_)))
                for k, kstate in range(0, cmax, 1, init=[m]):
                    mk = kstate[0]
                    has = mk != zero
                    # lanes out of candidates write a dummy slot past the waves' regions
                    s_cc[has.select(slot + fx.Int32(k), fx.Int32(NW * NCAND) + lane)] = lb + fx.Int32(
                        fx.math.cttz(mk | has.select(zero, one))
                    )
                    kres = yield [mk & (mk - 1)]
                # exact keys of candidates lane and 32 + lane; rank = larger keys (ties: column order)
                v0 = lane < n
                v1 = lane + 32 < n
                c0 = imin_(imax_(s_cc[wave * NCAND + lane], zero), fx.Int32(E - 1))
                c1 = imin_(imax_(s_cc[wave * NCAND + 32 + lane], zero), fx.Int32(E - 1))
                k0 = skey(exact(s_x[wave * E + c0], s_bias[c0] if HAS_BIAS else fx.Float32(0.0)))
                k1 = skey(exact(s_x[wave * E + c1], s_bias[c1] if HAS_BIAS else fx.Float32(0.0)))
                tie = 63 if LOW_ID else 0
                q0 = v0.select((fx.Int64(k0) << 32) | fx.Int64(lane ^ tie), fx.Int64(-(1 << 63)))
                q1 = v1.select((fx.Int64(k1) << 32) | fx.Int64((lane + 32) ^ tie), fx.Int64(-(1 << 63)))
                s_q[wave * NCAND + lane] = q0
                s_q[wave * NCAND + 32 + lane] = q1
                r0 = zero
                r1 = zero
                if n > 32:
                    qs = [s_q[wave * NCAND + jj] for jj in range_constexpr(NCAND)]
                    r0 = tree([(qj > q0).select(one, zero) for qj in qs], iadd)
                    r1 = tree([(qj > q1).select(one, zero) for qj in qs], iadd)
                else:
                    r0 = tree([(s_q[wave * NCAND + jj] > q0).select(one, zero) for jj in range_constexpr(32)], iadd)
                    r1 = fx.Int32(K)
                w0 = v0 & (r0 < K)
                w1 = v1 & (r1 < K)
                mw0 = bal(w0)
                p0 = below(mw0)
                p1 = popc(mw0) + below(bal(w1))
                d0 = w0.select(wave * K + p0, fx.Int32(NW * K) + lane)
                s_wk[d0] = k0
                s_wc[d0] = c0
                d1 = w1.select(wave * K + p1, fx.Int32(NW * K) + lane)
                s_wk[d1] = k1
                s_wc[d1] = c1
                j = lane & 15
                wk = s_wk[wave * K + j]
                wc = s_wc[wave * K + j]
                ws = (wk ^ ((wk >> 31) & imax)).bitcast(fx.Float32)
                if const_expr(HAS_BIAS):
                    ws = ws - s_bias[wc]
                if const_expr(ROUND_W):
                    ws = ws.to(fx.BFloat16).to(fx.Float32)
                tot = ws
                for o in (8, 4, 2, 1):
                    tot = tot + xl(tot, o)
                wn = ws / (tot + fx.Float32(1e-20)) * fx.Float32(RS)
                if const_expr(X_BF16):
                    wn = wn.to(fx.BFloat16).to(fx.Float32)
                # LDS stores in the row loop stay unconditional (dummy slots): lanes >= K write past the rows
                g = (lane < K).select(r * K + lane, fx.Int32(TMAX * K) + lane)
                s_col[g] = wc
                s_w[g] = wn
                atomic_or_i32(s_mask, (lane < K).select(one << (r & 31), zero), (r >> 5) * EP + wc, "workgroup")
                rres = yield xnext
            lds_barrier()
            # ---------------- counts, offsets, tile map: every wave scans all experts (no more barriers) ----------------
            # lane l holds experts [l * EPL, (l + 1) * EPL), as the columns
            cs = []
            for i in range_constexpr(EPL):
                c = zero
                for w in range_constexpr(NWORDS):
                    c = c + popc(s_mask[w * EP + lb + i])
                cs.append(c)
            pk = [c | (((c + ((1 << BML2) - 1)) >> BML2) << 16) for c in cs]
            tl = zero
            for i in range_constexpr(EPL):
                tl = tl + pk[i]
            inc = _wave32_inclusive_sum_i32(tl, lane)
            n_tiles = rdl(inc, fx.Int32(31)) >> 16
            pre = inc - tl
            pres = []
            for i in range_constexpr(EPL):
                pres.append(pre)
                s_base[wave * E + lb + i] = pre & 0xFFFF
                pre = pre + pk[i]
            # expert outputs: wave q (mod NW) stores the quad q of every lane's experts (128-bit stores)
            for qd in range_constexpr(EPL // 4):
                if wave == qd % NW:
                    pq = [pres[4 * qd + j] for j in range_constexpr(4)]
                    buffer_ops.buffer_store(
                        fx.Vector.from_elements([pk[4 * qd + j] & 0xFFFF for j in range_constexpr(4)], fx.Int32),
                        rs_hist, lb + 4 * qd,
                    )
                    buffer_ops.buffer_store(fx.Vector.from_elements([v & 0xFFFF for v in pq], fx.Int32), rs_oraw, lb + 4 * qd)
                    buffer_ops.buffer_store(fx.Vector.from_elements([v >> 16 for v in pq], fx.Int32), rs_opad, lb + 4 * qd)
            # tile map: the last wave puts every expert's tiles into LDS, then stores them in tile order
            NTMAX = max(1, TMAX >> BML2)
            if wave == NW - 1:
                for i in range_constexpr(EPL):
                    for jt in range_constexpr(NTMAX):
                        ok = fx.Int32(jt) < (pk[i] >> 16)
                        s_tm[ok.select((pres[i] >> 16) + jt, fx.Int32(TMAX * K) + lane)] = (fx.Int32(jt) << 16) | (lb + i)
                for k in range_constexpr(TMAX * K // 128):
                    if fx.Int32(k * 128) < i32_mnt:
                        t0 = (k * 32 + lane) * 4
                        tv = [(t0 + j < n_tiles).select(s_tm[t0 + j], fx.Int32(-1)) for j in range_constexpr(4)]
                        buffer_ops.buffer_store(fx.Vector.from_elements(tv, fx.Int32), rs_bpm, t0, mask=t0 + 3 < i32_mnt)
                        for j in range_constexpr(4):
                            buffer_ops.buffer_store(tv[j], rs_bpm, t0 + j, mask=(t0 + 3 >= i32_mnt) & (t0 + j < i32_mnt))
            buffer_ops.buffer_store(ng, rs_oraw, fx.Int32(E), mask=tid == zero)
            buffer_ops.buffer_store(n_tiles, rs_opad, fx.Int32(E), mask=tid == zero)
            # ---------------- place the gates: base + earlier rows of the expert (token order) ----------------
            for i in range_constexpr(GPT):
                g = tid + i * NT
                gm = g < ng
                g = imin_(g, ng - 1)
                e = s_col[g]
                r = g >> 4
                rank = popc(s_mask[(r >> 5) * EP + e] & ((one << (r & 31)) - 1))
                for w in range_constexpr(NWORDS - 1):
                    rank = rank + (w < (r >> 5)).select(popc(s_mask[w * EP + e]), zero)
                pos = s_base[wave * E + e] + rank
                buffer_ops.buffer_store(e.to(fx.Int16), rs_topk, g, mask=gm)
                buffer_ops.buffer_store(pos.to(fx.Int16), rs_sidx, g, mask=gm)
                buffer_ops.buffer_store(g.to(fx.Int16), rs_gidx, pos, mask=gm)
                wv = s_w[g]
                if const_expr(X_BF16):
                    buffer_ops.buffer_store(wv.to(fx.BFloat16), rs_gs, pos, mask=gm)
                else:
                    buffer_ops.buffer_store(wv, rs_gs, pos, mask=gm)
        else:
            if const_expr(QUANT):
                # one row a workgroup, same math as the Gluon quant programs (power-of-two scale)
                rs_h = buffer_ops.create_buffer_resource_from_addr(
                    arg_h, num_records_bytes=(fx.Int64(nt - 1) * fx.Int64(i32_sh) + QD) * 2
                )
                rs_hq = buffer_ops.create_buffer_resource_from_addr(arg_hq, num_records_bytes=fx.Int64(nt) * QD)
                rs_hs = buffer_ops.create_buffer_resource_from_addr(arg_hs, num_records_bytes=fx.Int64(nt) * (QD // 32))
                row = bid - 1
                for ps in range_constexpr(QPASS):
                    u = tid + ps * NT
                    ok = (u * 8 < QD) & (row < nt)
                    hv = fx.Vector(buffer_ops.buffer_load(rs_h, row * i32_sh + u * 8, vec_width=8, dtype=T.bf16, mask=ok))
                    hf = [hv[j].to(fx.Float32) for j in range_constexpr(8)]
                    am = tree([fx.math.absf(h) for h in hf], lambda a, b: a.maximumf(b))
                    for o in (1, 2):
                        am = am.maximumf(xl(am, o))
                    ai = ((am.bitcast(fx.Int32) + 0x200000) & fx.Int32(-8388608)).bitcast(fx.Float32)
                    su = fx.math.floor(fx.math.log2(ai)) - fx.Float32(8.0)
                    su = su.maximumf(fx.Float32(-127.0)).minimumf(fx.Float32(127.0))
                    qs = fx.math.exp2(-su, fastmath="afn")
                    qv = fx.Vector.from_elements([hf[j] * qs for j in range_constexpr(8)], fx.Float32)
                    pq = llvm.inline_asm(
                        T.vec(2, T.i32),
                        [qv.ir_value(), fx.Float32(1.0).ir_value()],
                        "v_cvt_scalef32_pk8_fp8_f32 $0, $1, $2",
                        "=v,v,v",
                        has_side_effects=False,
                    )
                    buffer_ops.buffer_store(pq, rs_hq, (row * QD + u * 8) >> 2, mask=ok)
                    buffer_ops.buffer_store(
                        (su.to(fx.Int32) + 127).to(fx.Int8), rs_hs, row * (QD // 32) + (u >> 2), mask=ok & ((u & 3) == zero)
                    )

    @flyc.jit
    def launch(
        arg_x: fx.Int64,
        i32_sx: fx.Int32,
        arg_bias: fx.Int64,
        arg_topk: fx.Int64,
        arg_hist: fx.Int64,
        arg_oraw: fx.Int64,
        arg_opad: fx.Int64,
        arg_bpm: fx.Int64,
        arg_gidx: fx.Int64,
        arg_sidx: fx.Int64,
        arg_gs: fx.Int64,
        i32_t: fx.Int32,
        i32_mnt: fx.Int32,
        arg_h: fx.Int64,
        i32_sh: fx.Int32,
        arg_hq: fx.Int64,
        arg_hs: fx.Int64,
        i32_grid: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            arg_x, i32_sx, arg_bias, arg_topk, arg_hist, arg_oraw, arg_opad, arg_bpm, arg_gidx, arg_sidx, arg_gs,
            i32_t, i32_mnt, arg_h, i32_sh, arg_hq, arg_hs,
        ).launch(grid=(fx.Int64(i32_grid), 1, 1), block=(NT, 1, 1), stream=stream)

    return launch
