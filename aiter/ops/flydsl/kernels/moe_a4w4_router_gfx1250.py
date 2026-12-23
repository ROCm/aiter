"""Route + sort + MXFP4 quantization of the MoE step in one launch for gfx1250 in FlyDSL 0.5.4: a 1:1 port of moe/hip/router_v5.hip.
One wave per token row: top-16 of sigmoid(logits) + bias (fast tanh scores pick candidates, exact scores decide, low expert id wins ties),
normalized gates, per-workgroup expert counts, one global atomicAdd per expert, all waves quantize their hidden row while the other workgroups
finish their atomics, a bounded wait (watchdog) for all workgroups, prefix sums, then scatter / gather / gate stores (out-of-range offsets are
dropped by the buffer unit). The last workgroup to read the counters zeroes them for the next launch.
Every device branch and loop is an explicit scf op; Python loops and ifs run at trace time.
"""

import os

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, llvm, scf
from flydsl._mlir.dialects import math as mmath
from flydsl.expr import rocdl
from flydsl.expr.typing import T

from .moe_a4w4_gemm1_gfx1250 import (
    IF,
    V,
    add,
    band,
    bor,
    c32,
    c64,
    cb,
    cmp,
    ext,
    lshr,
    mul,
    sel,
    shl,
    sub,
    vec,
    wait_ds,
)

NK = 16
LOG2E = 1.4426950408889634
TIMEOUT = 200000
RING_DROP = -(
    1 << 29
)  # 0xE0000000 as i32: an offset past every buffer, the store is dropped
BUF_CFG = 0x31004000
ARG = [
    "logits",
    "hidden",
    "bias",
    "state",
    "hq",
    "hs",
    "ids",
    "hist",
    "offs",
    "offs_pad",
    "pid_map",
    "gather",
    "scatter",
    "gate",
]


def S_DONE(NE):
    return NE + 32


def S_READERS(NE):
    return NE + 64


def S_ERR(NE):
    return NE + 96


def state_words(NE):
    return NE + 128 + 256 * 640


def body(
    P,
    T_,
    n_wg,
    sx,
    sh,
    bm_log2,
    max_tiles,
    lds,
    NE,
    NW,
    idx16,
    J=None,
    code_pf=True,
    ss=False,
    decode_tree=False,
):
    i1, i16, i32, i64, f32 = ir.IntegerType.get_signless(1), T.i16, T.i32, T.i64, T.f32
    v2i16, v4i, v4f, v8bf = V(2, i16), V(4, i32), V(4, f32), V(8, ir.BF16Type.get())
    p1, p3 = llvm.PointerType.get(address_space=1), llvm.PointerType.get(
        address_space=3
    )
    p8 = llvm.PointerType.get(address_space=8)
    NT = NW * 32
    CH = (NE + NT - 1) // NT
    TW = CH * NW
    assert NE % 128 == 0 and TW <= 32
    O_CNT, O_BASE, O_LBASE = 0, 4 * NE, 8 * NE
    O_TOT, O_LTOT = 12 * NE, 12 * NE + 128
    O_U = 12 * NE + 256
    O_CAND, O_WIN = O_U, O_U + NW * 64
    O_POS, O_Q, O_G = O_U, O_U + NW * 64, O_U + NW * 128
    O_STOP = O_U + NW * 192
    O_LAST = O_STOP + 4
    O_T3 = O_LAST + 4  # jobs: wave totals of the tile scan (TR = 192)
    tid = fx.as_ir_value(fx.Int32(fx.thread_idx.x))
    wg = fx.as_ir_value(fx.Int32(fx.block_idx.x))
    lane = band(tid, 31)
    wave = rocdl.readfirstlane(i32, lshr(tid, 5))
    llvm.inline_asm(None, [lds], "", "s", has_side_effects=True)

    def la(off, i=None, sz=4):
        a_ = add(lds, off) if i is None else add(lds, add(off, mul(i, sz)))
        return llvm.inttoptr(p3, a_)

    def lget(off, i=None, ty=None, sz=4):
        return llvm.load(ty or i32, la(off, i, sz), alignment=sz)

    def lset(off, i, v, sz=4):
        llvm.store(v, la(off, i, sz), alignment=sz)

    def bar_ds():
        cb()
        wait_ds(0)
        rocdl.s_barrier_signal(-1)
        rocdl.s_barrier_wait(-1)
        cb()

    def gp(name):
        return llvm.inttoptr(p1, fx.as_ir_value(fx.ptrtoint(P[name])))

    def gat(base, off_bytes, ty, align):
        return llvm.load(
            ty,
            llvm.getelementptr(p1, base, [off_bytes], [-2147483648], T.i8, 0),
            alignment=align,
        )

    p0 = llvm.PointerType.get()

    def rsrc_of(ptr1, nbytes):
        base = llvm.inttoptr(p0, llvm.ptrtoint(i64, ptr1))
        return rocdl.make_buffer_rsrc(
            p8, base, arith.constant(i16, 0), arith.extui(i64, nbytes), c32(BUF_CFG)
        )

    def make_rsrc(name, nbytes):
        return rsrc_of(gp(name), nbytes)

    no_flags = ir.IntegerAttr.get(i32, 0)

    def bstore(v, r, off):
        rocdl.raw_ptr_buffer_store(v, r, off, c32(0), aux=no_flags)

    def fcon(x):
        return arith.constant(f32, x)

    def bc_i(v):
        return arith.bitcast(i32, v)

    def bc_f(v):
        return arith.bitcast(f32, v)

    def dpp(old, src, ctrl):
        return rocdl.update_dpp(i32, old, src, ctrl, 0xF, 0xF, True)

    def xf(v, xm):
        return bc_f(dpp(llvm.mlir_poison(i32), bc_i(v), 0x160 + xm))

    def xu(v, xm):
        return dpp(llvm.mlir_poison(i32), v, 0x160 + xm)

    def shr_(v, n):
        return dpp(c32(0), v, 0x110 + n)

    def fxor(v, m):
        return bc_f(arith.xori(bc_i(v), m))

    def fmax(a_, b_):
        return llvm.intr_maxnum(a_, b_, fastmath_flags=llvm.FastmathFlags.nnan)

    def fmin(a_, b_):
        return llvm.intr_minnum(a_, b_, fastmath_flags=llvm.FastmathFlags.nnan)

    def mbcnt(m):
        return rocdl.mbcnt_lo(i32, m, c32(0))

    def ballot(p_):
        return rocdl.ballot(i32, p_)

    def popc(x):
        return llvm.call_intrinsic(i32, "llvm.ctpop.i32", [x], [], [])

    def cttz(x):
        return llvm.call_intrinsic(
            i32, "llvm.cttz.i32", [x, arith.constant(i1, 0)], [], []
        )

    def ctlz(x):
        return llvm.call_intrinsic(
            i32, "llvm.ctlz.i32", [x, arith.constant(i1, 0)], [], []
        )

    def alignbit31(h, x):
        return llvm.call_intrinsic(i32, "llvm.fshr.i32", [h, x, c32(31)], [], [])

    def plx16(old, src, lo, hi):
        return rocdl.permlanex16(i32, old, src, c32(lo), c32(hi), False, False)

    def score_exact(x, b):
        e2 = rocdl.exp2(f32, arith.mulf(arith.negf(x), fcon(LOG2E)))
        return arith.addf(arith.divf(fcon(1.0), arith.addf(fcon(1.0), e2)), b)

    def score_fast(x, b):
        return arith.addf(
            mmath.fma(fcon(0.5), rocdl.tanh(f32, arith.mulf(fcon(0.5), x)), fcon(0.5)),
            b,
        )

    def u32(v):
        return v

    # lane signs of the selection network
    la_ = shl(lane, 31)
    lb_ = shl(lshr(lane, 1), 31)
    lc_ = shl(lshr(lane, 2), 31)
    ld_ = shl(lshr(lane, 3), 31)
    SG = {
        "s0": la_,
        "f01": arith.xori(la_, lb_),
        "f02": arith.xori(la_, lc_),
        "f12": arith.xori(lb_, lc_),
        "f03": arith.xori(la_, ld_),
        "f23": arith.xori(lc_, ld_),
    }

    def sel16(v):
        """16th largest of 32 lanes"""
        for F, XM in (
            ("s0", 1),
            ("f01", 3),
            ("f01", 1),
            ("f02", 7),
            ("f12", 2),
            ("f01", 1),
            ("f03", 15),
            ("f23", 4),
            ("f12", 2),
            ("f01", 1),
        ):
            v = fxor(v, SG[F])
            v = fmax(v, arith.negf(xf(v, XM)))
        v = fxor(v, SG["s0"])
        v = fmax(v, bc_f(plx16(llvm.mlir_poison(i32), bc_i(v), -1985229329, 19088743)))
        for xm in (8, 4, 2, 1):
            v = fmin(v, xf(v, xm))
        return v

    def sort32_asc(v):
        def cs(o, hi):
            mn = sel(cmp("ult", v, o), v, o)
            mx = sel(cmp("ugt", v, o), v, o)
            return sel(hi, mx, mn)

        b = [cmp("ne", band(lshr(lane, k), 1), 0) for k in range(5)]
        for m, hk, dk in (
            (1, 0, 1),
            (2, 1, 2),
            (1, 0, 2),
            (4, 2, 3),
            (2, 1, 3),
            (1, 0, 3),
            (8, 3, 4),
            (4, 2, 4),
            (2, 1, 4),
            (1, 0, 4),
        ):
            v = cs(xu(v, m), arith.xori(b[hk], b[dk]))
        v = cs(
            plx16(llvm.mlir_poison(i32), v, 0x76543210, -19088744), cmp("sge", lane, 16)
        )
        for m, hk in ((8, 3), (4, 2), (2, 1), (1, 0)):
            v = cs(xu(v, m), b[hk])
        return v

    def shfl_xor(v, d):
        return rocdl.ds_bpermute(i32, shl(arith.xori(lane, c32(d)), 2), v)

    def top16_slow(lrow, BIAS, win_off):
        """exact selection, 16 passes over the row; only for more than 32 equal scores at the border, or NaN"""
        S = {"prev_hi": c32(-1), "prev_lo": c32(-1)}

        def pass_(p_, S):
            B = {"hi": c32(0), "lo": c32(0)}

            def col(c, B):
                bv = bc_i(
                    score_exact(
                        gat(lrow, mul(c, 4), f32, 4), gat(BIAS, mul(c, 4), f32, 4)
                    )
                )
                key_hi = sel(
                    cmp("ne", lshr(bv, 31), 0),
                    arith.xori(bv, c32(-1)),
                    bor(bv, c32(-2147483648)),
                )
                key_lo = arith.xori(c, c32(0xFFFF))
                k = arith.ori(shl64(key_hi, 16), arith.extui(i64, key_lo))
                prev = arith.ori(
                    shl64(S["prev_hi"], 32), arith.extui(i64, S["prev_lo"])
                )
                best = arith.ori(shl64(B["hi"], 32), arith.extui(i64, B["lo"]))
                take = arith.andi(cmp("ult", k, prev), cmp("ugt", k, best))
                nb = arith.select(take, k, best)
                B["hi"], B["lo"] = arith.trunci(
                    i32, arith.shrui(nb, c64(32))
                ), arith.trunci(i32, nb)

            FOR_S(lane, c32(NE), 32, B, col)
            for d in (16, 8, 4, 2, 1):
                oh, ol = shfl_xor(B["hi"], d), shfl_xor(B["lo"], d)
                o = arith.ori(shl64(oh, 32), arith.extui(i64, ol))
                best = arith.ori(shl64(B["hi"], 32), arith.extui(i64, B["lo"]))
                nb = arith.select(cmp("ugt", best, o), best, o)
                B["hi"], B["lo"] = arith.trunci(
                    i32, arith.shrui(nb, c64(32))
                ), arith.trunci(i32, nb)
            S["prev_hi"], S["prev_lo"] = B["hi"], B["lo"]

            def w0(_):
                c = arith.xori(band(B["lo"], 0xFFFF), c32(0xFFFF))
                bb = gat(BIAS, mul(c, 4), f32, 4)
                vv = arith.subf(score_exact(gat(lrow, mul(c, 4), f32, 4), bb), bb)
                lset(win_off, mul(p_, 2), bc_i(vv))
                lset(win_off, add(mul(p_, 2), 1), c)

            IF(cmp("eq", lane, 0), {}, w0)

        FOR_S(c32(0), c32(NK), 1, S, pass_)
        ex = lget(win_off, mul(band(lane, 15), 2))
        ey = lget(win_off, add(mul(band(lane, 15), 2), 1))
        r = c32(0)
        for i in range(NK):
            r = add(r, arith.extui(i32, cmp("ult", lget(win_off, c32(2 * i + 1)), ey)))
        IF(
            cmp("slt", lane, NK),
            {},
            lambda _: (
                lset(win_off, mul(r, 2), ex),
                lset(win_off, add(mul(r, 2), 1), ey),
            ),
        )

    def shl64(v, n):
        return arith.shli(arith.extui(i64, v), c64(n))

    def top16(lrow, BIAS, lx, bx):
        f = []
        for i in range(NE // 128):
            for k in range(4):
                f.append(score_fast(ext(lx[i], k), ext(bx[i], k)))
        nf = len(f)
        per = nf // 4
        m = []
        for q in range(4):
            mq = f[q]
            for i in range(q + 4, nf, 4):
                mq = fmax(mq, f[i])
            m.append(mq)
        t = sel16(fmax(fmax(m[0], m[1]), fmax(m[2], m[3])))
        S = {
            "t": t,
            "thr": fcon(float("-inf")),
            "W": c32(0),
            "sc": fcon(0.0),
            "b": fcon(0.0),
            "col": c32(0),
            "it": c32(0),
            "go": arith.constant(i1, 1),
        }
        cand = add(O_CAND, mul(wave, 64))

        def it_body(S):
            nxt = arith.subf(
                S["t"],
                mmath.fma(
                    mmath.absf(S["t"]), fcon(7.62939453125e-6), fcon(1.9073486328125e-6)
                ),
            )
            ok = rocdl.readfirstlane(
                i32,
                arith.extui(i32, arith.cmpf(arith.CmpFPredicate.OGT, nxt, S["thr"])),
            )

            def stop(S):
                S["W"] = c32(0)
                S["go"] = arith.constant(i1, 0)

            def round_(S):
                S["thr"] = nxt
                hs = []
                for q in range(4):
                    h = c32(0)
                    for i in range(per - 1, -1, -1):
                        h = alignbit31(h, bc_i(arith.subf(f[q * per + i], nxt)))
                    hs.append(h)
                hit = band(
                    arith.xori(
                        bor(
                            bor(hs[0], shl(hs[1], per)),
                            bor(shl(hs[2], 2 * per), shl(hs[3], 3 * per)),
                        ),
                        c32(-1),
                    ),
                    (1 << (4 * per)) - 1,
                )
                c = popc(hit)
                pv, nv = c32(0), c32(0)
                for q in range(5):
                    B = ballot(cmp("ne", band(lshr(c, q), 1), 0))
                    pv = add(pv, shl(mbcnt(B), q))
                    nv = add(nv, shl(popc(B), q))
                H = {"hit": hit, "p": pv}

                def wl_before(H):
                    return cmp("ne", ballot(cmp("ne", H["hit"], 0)), 0)

                def wl_body(H):
                    def one(H):
                        j = cttz(H["hit"])
                        cid = add(add(shl(lshr(j, 2), 7), shl(lane, 2)), band(j, 3))

                        def st(_):
                            llvm.store(
                                arith.trunci(i16, cid), la(cand, H["p"], 2), alignment=2
                            )

                        IF(cmp("slt", H["p"], 32), {}, st)
                        H["hit"] = band(H["hit"], sub(H["hit"], 1))
                        H["p"] = add(H["p"], 1)

                    IF(cmp("ne", H["hit"], 0), H, one)

                WHILE(H, wl_before, wl_body)
                cid = sel(
                    cmp("slt", lane, nv),
                    arith.extui(i32, llvm.load(i16, la(cand, lane, 2), alignment=2)),
                    c32(0xFFFF),
                )
                SC = {"cid": cid}
                IF(
                    cmp("sle", nv, 32),
                    SC,
                    lambda SC: SC.__setitem__("cid", sort32_asc(SC["cid"])),
                )
                cid = SC["cid"]
                R = {"sc": fcon(float("-inf")), "b": fcon(0.0), "col": c32(0)}

                def ex_(R):
                    R["col"] = cid
                    R["b"] = gat(BIAS, mul(cid, 4), f32, 4)
                    R["sc"] = score_exact(gat(lrow, mul(cid, 4), f32, 4), R["b"])

                IF(cmp("slt", lane, nv), R, ex_)
                S["sc"], S["b"], S["col"] = R["sc"], R["b"], R["col"]
                S["t"] = sel16(R["sc"])
                S["W"] = ballot(arith.cmpf(arith.CmpFPredicate.OGE, R["sc"], S["t"]))
                S["go"] = arith.xori(cmp("sle", nv, 32), arith.constant(i1, 1))

            IF(cmp("ne", ok, 0), S, round_, stop)
            S["it"] = add(S["it"], 1)
            return arith.andi(S["go"], cmp("slt", S["it"], 16))

        DO_WHILE_R(S, it_body)
        # still going after the last round: more than 32 candidates remain, take the slow exact path
        W, sc, t, b, col = sel(S["go"], 0, S["W"]), S["sc"], S["t"], S["b"], S["col"]
        over = sub(popc(W), NK)
        OV = {"W": W}

        def trim(OV):
            Q = {
                "q": ballot(arith.cmpf(arith.CmpFPredicate.OEQ, sc, t)),
                "W": OV["W"],
                "i": c32(0),
            }

            def tb(Q):
                top = lshr(c32(-2147483648), ctlz(Q["q"]))
                Q["q"] = arith.xori(Q["q"], top)
                Q["W"] = arith.xori(Q["W"], top)
                Q["i"] = add(Q["i"], 1)

            WHILE(Q, lambda Q: cmp("slt", Q["i"], over), tb)
            OV["W"] = Q["W"]

        IF(cmp("sgt", over, 0), OV, trim)
        W = OV["W"]
        win = add(O_WIN, mul(wave, 128))

        def slow(_):
            top16_slow(lrow, BIAS, win)

        def fast(_):
            def put(_):
                k = mbcnt(W)
                lset(win, mul(k, 2), bc_i(arith.subf(sc, b)))
                lset(win, add(mul(k, 2), 1), col)

            IF(cmp("ne", band(lshr(W, lane), 1), 0), {}, put)

        IF(cmp("slt", over, 0), {}, slow, fast)
        rocdl.sched_barrier(0)
        cb()
        E = {"e": c32(0), "ws": fcon(0.0)}

        def rd(E):
            E["ws"] = bc_f(lget(win, mul(lane, 2)))
            E["e"] = lget(win, add(mul(lane, 2), 1))

        IF(cmp("slt", lane, NK), E, rd)
        s = E["ws"]
        for xm in ((8, 4, 2, 1) if decode_tree else (1, 8, 4, 2)):
            s = arith.addf(s, xf(s, xm))
        g = arith.divf(E["ws"], arith.addf(s, fcon(1e-20)))
        return E["e"], g

    def quant_direct(hrow, hq_row, hs_row):
        hq_r = rsrc_of(hq_row, c32(1792))
        hs_r = rsrc_of(hs_row, c32(112))
        l4 = shl(lane, 2)
        shift_q = shl(band(lane, 12), 1)
        is_q0 = cmp("eq", band(lane, 3), 0)
        qv = []
        scale_dw = c32(0)
        cur = gat(hrow, mul(lane, 16), v4i, 16)
        for gg in range(14):
            nxt_ = (
                gat(hrow, add(c32((gg + 1) * 512), mul(lane, 16)), v4i, 16)
                if gg + 1 < 14
                else None
            )
            ms = [llvm.bitcast(v2i16, band(ext(cur, k), 0x7FFF7FFF)) for k in range(4)]
            m0 = arith.maxui(ms[0], ms[1])
            m2 = arith.maxui(ms[2], ms[3])
            m0 = arith.maxui(m0, m2)
            mx = llvm.bitcast(i32, m0)
            amax = fmax(bc_f(band(mx, -65536)), bc_f(shl(mx, 16)))
            amax = fmax(amax, xf(amax, 1))
            amax = fmax(amax, xf(amax, 2))
            amax = fmax(amax, fcon(float(__import__("numpy").float32(1e-10))))
            r = add(
                bc_i(
                    arith.mulf(
                        amax, fcon(float(__import__("numpy").float32(1.0 / 6.0)))
                    )
                ),
                0x7FFFFF,
            )
            qv.append(
                rocdl.cvt_scalef32_pk8_fp4_bf16(
                    i32, llvm.bitcast(v8bf, cur), bc_f(band(r, 0x7F800000))
                )
            )
            sw = sel(is_q0, shl(lshr(r, 23), shift_q), c32(0))
            sw = bor(sw, xu(sw, 4))
            sw = bor(sw, xu(sw, 8))
            w0_ = rocdl.readlane(i32, sw, c32(0))
            w1_ = rocdl.readlane(i32, sw, c32(16))
            scale_dw = sel(cmp("eq", lane, 2 * gg), w0_, scale_dw)
            scale_dw = sel(cmp("eq", lane, 2 * gg + 1), w1_, scale_dw)
            if nxt_ is not None:
                cur = nxt_
        hs_off = sel(cmp("slt", lane, 28), l4, RING_DROP)
        rocdl.sched_barrier(0)
        for gg in range(14):
            bstore(qv[gg], hq_r, add(c32(gg * 128), l4))
        bstore(scale_dw, hs_r, hs_off)
        rocdl.sched_barrier(0)

    def wave_scan_inc(s):
        for n in (1, 2, 4, 8):
            s = add(s, shr_(s, n))
        lo = plx16(llvm.mlir_poison(i32), s, -1, -1)
        return sel(cmp("sge", lane, 16), add(s, lo), s)

    # ---- kernel
    n_wg_log2 = rocdl.readfirstlane(i32, cttz(n_wg))
    n_wg_mask = sub(n_wg, 1)
    r0 = lshr(mul(wg, T_), n_wg_log2)
    nr = sub(lshr(mul(add(wg, 1), T_), n_wg_log2), r0)
    row = add(r0, wave)
    on = cmp("slt", wave, nr)
    LG, BIAS, HID = gp("logits"), gp("bias"), gp("hidden")
    lrow = llvm.getelementptr(
        p1, LG, [arith.extsi(i64, mul(row, sx))], [-2147483648], T.i8, 0
    )
    nl = NE // 128
    LX = {f"l{i}": llvm.mlir_poison(v4f) for i in range(nl)}
    LX.update({f"b{i}": llvm.mlir_poison(v4f) for i in range(nl)})

    def ldl(LX):
        for i in range(nl):
            LX[f"l{i}"] = gat(lrow, add(c32(i * 512), mul(lane, 16)), v4f, 16)
        for i in range(nl):
            LX[f"b{i}"] = gat(BIAS, add(c32(i * 512), mul(lane, 16)), v4f, 16)
        rocdl.sched_barrier(0)

    IF(on, LX, ldl)
    if code_pf:
        # issue I$ prefetch AFTER kernargs & logits loads (avoids delaying s_load_kmcnt), capped at 8 KB <= .text size
        llvm.call_intrinsic(
            None, "llvm.amdgcn.s.setreg", [c32(1 | (24 << 6)), c32(1)], [], []
        )
        pc = llvm.inline_asm(i64, [], "s_getpc_b64 $0", "=s", has_side_effects=True)

        def pf_code(_):
            a_ = arith.addi(
                arith.andi(pc, c64(~127)), arith.extui(i64, mul(wave, 4096))
            )
            llvm.call_intrinsic(
                None,
                "llvm.amdgcn.s.prefetch.inst.p1",
                [llvm.inttoptr(p1, a_), c32(31)],
                [],
                [],
            )

        IF(cmp("slt", mul(wave, 4096), 8192), {}, pf_code)
    cb()
    rocdl.s_barrier_signal(-1)
    rocdl.s_barrier_wait(-1)
    cb()
    hr = llvm.getelementptr(
        p1, HID, [arith.extsi(i64, mul(row, sh))], [-2147483648], T.i8, 0
    )

    def pf(_):
        a1 = llvm.getelementptr(p1, hr, [mul(lane, 128)], [-2147483648], T.i8, 0)
        a2 = llvm.getelementptr(
            p1,
            hr,
            [add(c32(4096), mul(sel(cmp("slt", lane, 24), lane, 23), 128))],
            [-2147483648],
            T.i8,
            0,
        )
        llvm.call_intrinsic(
            None, "llvm.prefetch.p1", [a1, c32(0), c32(3), c32(1)], [], []
        )
        llvm.call_intrinsic(
            None, "llvm.prefetch.p1", [a2, c32(0), c32(3), c32(1)], [], []
        )
        rocdl.sched_barrier(0)

    IF(on, {}, pf)
    for k in range((NE + NT - 1) // NT):
        e_ = add(tid, k * NT)
        IF(cmp("slt", e_, NE), {}, lambda _, e_=e_: lset(O_CNT, e_, c32(0)))
    bar_ds()
    ids_r = make_rsrc("ids", mul(T_, NK * 2))
    K = {"e": c32(0), "rk": c32(0), "g": fcon(0.0)}

    def route(K):
        lx = [LX[f"l{i}"] for i in range(nl)]
        bx = [LX[f"b{i}"] for i in range(nl)]
        e, g = top16(lrow, BIAS, lx, bx)
        K["e"], K["g"] = e, g
        RK = {"rk": c32(0)}

        def at(RK):
            RK["rk"] = llvm.atomicrmw(
                llvm.AtomicBinOp.add,
                la(O_CNT, e),
                c32(1),
                llvm.AtomicOrdering.monotonic,
                syncscope="workgroup",
            )

        IF(cmp("slt", lane, NK), RK, at)
        K["rk"] = RK["rk"]
        bstore(
            arith.trunci(i16, e),
            ids_r,
            sel(cmp("slt", lane, NK), mul(add(mul(row, NK), lane), 2), RING_DROP),
        )

    IF(on, K, route)
    e, rk, g = K["e"], K["rk"], K["g"]
    bar_ds()
    ST = gp("state")

    def stp(i):
        return llvm.getelementptr(p1, ST, [i], [-2147483648], i32, 0)

    # Two-pass pipelined global atomicAdds: overlap all CH chunks in flight before one s_wait_loadcnt(0) + L.base stores
    cnts = []
    for k in range(CH):
        ex = add(tid, k * NT)
        CC = {"c": c32(0)}
        IF(
            cmp("slt", ex, NE),
            CC,
            lambda CC, ex=ex: CC.__setitem__("c", lget(O_CNT, ex)),
        )
        cnts.append(CC["c"])
    bases = []
    for k in range(CH):
        ex = add(tid, k * NT)
        B = {"v": c32(0)}

        def a_(B, ex=ex, c=cnts[k]):
            B["v"] = llvm.atomicrmw(
                llvm.AtomicBinOp.add,
                stp(ex),
                c,
                llvm.AtomicOrdering.monotonic,
                syncscope="agent",
            )

        IF(arith.andi(cmp("slt", ex, NE), cmp("ne", cnts[k], 0)), B, a_)
        bases.append(B["v"])
    cb()
    rocdl.s_wait_loadcnt(0)
    for k in range(CH):
        ex = add(tid, k * NT)
        IF(cmp("slt", ex, NE), {}, lambda _, ex=ex, v=bases[k]: lset(O_BASE, ex, v))
    bar_ds()
    IF(
        cmp("eq", tid, 0),
        {},
        lambda _: llvm.atomicrmw(
            llvm.AtomicBinOp.add,
            stp(c32(S_DONE(NE))),
            c32(1),
            llvm.AtomicOrdering.monotonic,
            syncscope="agent",
        ),
    )
    rowq = sel(on, row, 0)

    def qd(_):
        quant_direct(
            llvm.getelementptr(
                p1, HID, [arith.extsi(i64, mul(rowq, sh))], [-2147483648], T.i8, 0
            ),
            llvm.getelementptr(
                p1,
                gp("hq"),
                [arith.extsi(i64, mul(rowq, 1792))],
                [-2147483648],
                T.i8,
                0,
            ),
            llvm.getelementptr(
                p1, gp("hs"), [arith.extsi(i64, mul(rowq, 112))], [-2147483648], T.i8, 0
            ),
        )

    IF(on, {}, qd)

    def waiter(_):
        t0 = llvm.call_intrinsic(i64, "llvm.readsteadycounter", [], [], [])
        Wt = {"i": c32(1), "stop": c32(0)}

        def wb(Wt):
            d = llvm.load(
                i32,
                stp(c32(S_DONE(NE))),
                alignment=4,
                ordering=llvm.AtomicOrdering.monotonic,
                syncscope="agent",
            )
            return arith.andi(cmp("ult", d, n_wg), cmp("eq", Wt["stop"], 0))

        def wa(Wt):
            def chk(Wt):
                now = llvm.call_intrinsic(i64, "llvm.readsteadycounter", [], [], [])

                def to(Wt):
                    llvm.store(
                        c32(1),
                        stp(c32(S_ERR(NE))),
                        alignment=4,
                        ordering=llvm.AtomicOrdering.monotonic,
                        syncscope="agent",
                    )
                    Wt["stop"] = c32(1)

                IF(
                    arith.cmpi(
                        arith.CmpIPredicate.ugt, arith.subi(now, t0), c64(TIMEOUT)
                    ),
                    Wt,
                    to,
                )

            IF(cmp("eq", band(Wt["i"], 15), 0), Wt, chk)
            IF(cmp("eq", Wt["stop"], 0), {}, lambda _: rocdl.s_sleep(1))
            Wt["i"] = add(Wt["i"], 1)

        WHILE(Wt, wb, wa)
        lset(O_STOP, None, Wt["stop"])

    IF(cmp("eq", tid, 0), {}, waiter)
    bar_ds()
    stop_ = lget(O_STOP)
    good = cmp("eq", stop_, 0)
    gc, gown, lown = [], [], []
    for k in range(CH):
        ex = add(tid, k * NT)
        C = {"c": c32(0), "lc": c32(0)}

        def ldc(C, ex=ex):
            c = llvm.load(
                i32,
                stp(ex),
                alignment=4,
                ordering=llvm.AtomicOrdering.monotonic,
                syncscope="agent",
            )
            C["c"] = sel(cmp("ne", stop_, 0), 0, c)
            C["lc"] = lget(O_CNT, ex)

        IF(cmp("slt", ex, NE), C, ldc)
        gc.append(C["c"])
        tiles = lshr(sub(add(C["c"], shl(c32(1), bm_log2)), 1), bm_log2)
        gown.append(bor(C["c"], shl(tiles, 18)))
        lown.append(C["lc"])
    # every wave's counter loads must have returned before tid 0 counts this workgroup as a reader (the last reader zeroes them)
    cb()
    rocdl.s_wait_loadcnt(0)
    bar_ds()

    # Issue S_READERS atomic directly (bypassing LLVM's wave-atomic optimizer which would otherwise insert s_wait_loadcnt 0x0 + v_readfirstlane before wave_scan_inc);
    # keep return in VGPR and wait+store O_LAST at end of Seg 8 (~2,000 cycles later, hiding the ~800-cycle round-trip completely).
    RD = {"old": c32(0)}

    def rdl(RD):
        RD["old"] = llvm.inline_asm(
            i32,
            [c32(0), c32(1), ST],
            f"global_atomic_add_u32 $0, $1, $2, $3 offset:{4 * S_READERS(NE)} th:TH_ATOMIC_RETURN scope:SCOPE_DEV\n\ts_wait_xcnt 0x0",
            "=&v,v,v,s",
            has_side_effects=True,
        )

    IF(cmp("eq", tid, 0), RD, rdl)
    cb()
    gs, ls_, tw, ts = [], [], [], []
    TR = 192  # rows per W13 / W2 tile of the job lists
    for k in range(CH):
        gs.append(wave_scan_inc(gown[k]))
        ls_.append(wave_scan_inc(lown[k]))
        if J is not None:
            tw.append(arith.divui(add(gc[k], TR - 1), c32(TR)))
            ts.append(wave_scan_inc(tw[k]))

        def wt(_, k=k):
            lset(O_TOT, add(c32(k * NW), wave), gs[k])
            lset(O_LTOT, add(c32(k * NW), wave), ls_[k])
            if J is not None:
                lset(O_T3, add(c32(k * NW), wave), ts[k])

        IF(cmp("eq", lane, 31), {}, wt)
    bar_ds()
    gpre = sel(cmp("slt", lane, TW), lget(O_TOT, lane), c32(0))
    lpre = sel(cmp("slt", lane, TW), lget(O_LTOT, lane), c32(0))
    tpre = (
        sel(cmp("slt", lane, TW), lget(O_T3, lane), c32(0)) if J is not None else None
    )
    old_bases = []
    for k in range(CH):
        ex = add(tid, k * NT)
        OB = {"b": c32(0)}
        IF(
            cmp("slt", ex, NE),
            OB,
            lambda OB, ex=ex: OB.__setitem__("b", lget(O_BASE, ex)),
        )
        old_bases.append(OB["b"])
    ginc = wave_scan_inc(gpre)
    gall = rocdl.readlane(i32, ginc, c32(31))
    gscan = sub(ginc, gpre)
    lscan = sub(wave_scan_inc(lpre), lpre)
    n_tiles = lshr(gall, 18)

    def owned(t0):
        # the first tile at or after t0 that this workgroup owns (t % n_wg == wg) and its index among the workgroup's tiles (n_wg is power of 2)
        q = lshr(t0, n_wg_log2)
        r = band(t0, n_wg_mask)
        ahead = cmp("slt", wg, r)
        return add(add(t0, sub(wg, r)), sel(ahead, n_wg, c32(0))), add(
            q, arith.extui(i32, ahead)
        )

    hist_r = make_rsrc("hist", c32(NE * 4))
    offs_r = make_rsrc("offs", c32((NE + 1) * 4))
    opad_r = make_rsrc("offs_pad", c32((NE + 1) * 4))
    PM = gp("pid_map")
    o_rows = []
    for k in range(CH):
        ex = add(tid, k * NT)
        gpk = rocdl.readlane(i32, gscan, add(c32(k * NW), wave))
        lpk = rocdl.readlane(i32, lscan, add(c32(k * NW), wave))
        off = sub(add(gpk, gs[k]), gown[k])
        o_row = band(off, 0x3FFFF)
        o_rows.append(o_row)
        o_tile = lshr(off, 18)
        loff = sub(add(lpk, ls_[k]), lown[k])

        def upd(_, ex=ex, ob=old_bases[k], o_row=o_row, loff=loff):
            lset(O_BASE, ex, add(ob, o_row))
            lset(O_LBASE, ex, loff)

        IF(cmp("slt", ex, NE), {}, upd)
        # workgroup 0 writes the histogram even after a timeout (gc is 0 then), so a list kernel queued behind it reads defined counts
        hist_owner = arith.andi(cmp("eq", wg, 0), cmp("slt", ex, NE))
        bstore(gc[k], hist_r, sel(hist_owner, mul(ex, 4), RING_DROP))
        w0 = arith.andi(hist_owner, good)
        bstore(o_row, offs_r, sel(w0, mul(ex, 4), RING_DROP))
        bstore(o_tile, opad_r, sel(w0, mul(ex, 4), RING_DROP))
        # pid_map tile t is written by workgroup t % n_wg, by the lane that holds its expert (one store per lane, not a loop over the tiles)
        p_first, _ = owned(o_tile)
        p_end = sel(
            good, arith.minsi(add(o_tile, lshr(gown[k], 18)), max_tiles), p_first
        )
        FOR_S(
            p_first,
            p_end,
            None,
            {},
            lambda tt, _, ex=ex, o_tile=o_tile: llvm.store(
                bor(shl(sub(tt, o_tile), 16), ex),
                llvm.getelementptr(p1, PM, [tt], [-2147483648], i32, 0),
                alignment=4,
            ),
            step_v=n_wg,
        )

    def fin(_):
        llvm.store(
            mul(T_, NK),
            llvm.getelementptr(p1, gp("offs"), [c32(NE)], [-2147483648], i32, 0),
            alignment=4,
        )
        llvm.store(
            n_tiles,
            llvm.getelementptr(p1, gp("offs_pad"), [c32(NE)], [-2147483648], i32, 0),
            alignment=4,
        )

    IF(arith.andi(arith.andi(cmp("eq", wg, 0), cmp("eq", tid, 0)), good), {}, fin)
    if J is not None:
        # tile t of the job lists (192 rows, the tiles of one expert in a row) belongs to workgroup t % n_wg: the lane that holds its expert writes a
        # 16-byte record (expert, first row, rows, single-tile flag) into the dead counter LDS, emitted in Seg 9 alongside gather/gate
        tinc = wave_scan_inc(tpre)
        tall = rocdl.readlane(i32, tinc, c32(31))
        tscan = sub(tinc, tpre)
        NJ13 = mul(tall, 3)
        n_last = band(NJ13, 255)
        split = arith.andi(cmp("sgt", n_last, 0), cmp("sle", n_last, 128))
        J13n = sel(split, add(NJ13, n_last), NJ13)
        cut = sub(NJ13, n_last)
        J13p, J2p = llvm.inttoptr(
            p1, fx.as_ir_value(fx.ptrtoint(J["j13"]))
        ), llvm.inttoptr(p1, fx.as_ir_value(fx.ptrtoint(J["j2"])))
        SS = ss  # W13 list in sorted snake order (jobs_mc.sorted_snake) instead of round robin (jobs_simple.w13); only with NW = 8
        RS = (
            32 if SS else 16
        )  # record bytes: (expert, first row, rows, one-tile flag) [+ (rows, earlier equal rows in the expert, 0, 0)]
        MAPN = 64 if SS else NE // 4  # records that fit in the counter LDS
        QMAX, O_SSC, O_SSQ = (
            8,
            2048,
            2176,
        )  # sorted snake: queries per workgroup, cut partials, query partials (inside the counter LDS)
        sst = []  # per chunk k: (expert, in range, A, B, L, cA, cB, nt)
        cmin = c32(NE)
        total = add(mul(tall, 20000), mul(mul(T_, NK), 48))

        def put(Jp, pos, v):
            q_ = band(pos, 255)
            hh = lshr(q_, 7)
            rr = band(q_, 127)
            u = add(
                mul(lshr(rr, 2), 8),
                sel(
                    cmp("eq", hh, 0),
                    sel(cmp("eq", band(rr, 3), 0), 0, add(band(rr, 3), 4)),
                    add(band(rr, 3), 1),
                ),
            )
            llvm.store(
                v,
                llvm.getelementptr(
                    p1, Jp, [add(sub(pos, q_), u)], [-2147483648], v4i, 0
                ),
                alignment=16,
            )

        for k in range(CH):
            ex = add(tid, k * NT)
            t0 = sub(
                add(rocdl.readlane(i32, tscan, add(c32(k * NW), wave)), ts[k]), tw[k]
            )
            t1 = sel(good, add(t0, tw[k]), t0)
            first, i0 = owned(t0)
            r0e = o_rows[k]
            if SS:
                hv_, nt_ = gc[k], tw[k]
                g16_ = lshr(add(hv_, 15), 4)
                qq_ = arith.divui(g16_, sel(cmp("eq", nt_, 0), 1, nt_))
                rm_ = sub(g16_, mul(qq_, nt_))
                lst = sel(cmp("sgt", nt_, 0), sub(nt_, 1), c32(0))
                cA = sel(cmp("slt", rm_, lst), rm_, lst)
                cB = sub(lst, cA)
                Lr = sub(
                    hv_,
                    mul(add(mul(lst, qq_), sel(cmp("slt", lst, rm_), lst, rm_)), 16),
                )
                inr = arith.andi(cmp("slt", ex, NE), cmp("sgt", nt_, 0))
                sst.append(
                    (ex, inr, mul(add(qq_, 1), 16), mul(qq_, 16), Lr, cA, cB, nt_)
                )
                cand = arith.andi(
                    cmp("slt", ex, NE),
                    cmp("sge", mul(add(mul(t0, 20000), mul(r0e, 48)), 2), total),
                )
                cmin = arith.minui(cmin, sel(cand, ex, c32(NE)))

            def jobs_of(_, ex=ex, k=k, t0=t0, t1=t1, first=first, i0=i0, r0e=r0e):
                hv, nt = gc[k], tw[k]

                def one_tile(_):
                    def wr1(_):
                        lset(
                            O_CNT,
                            mul(i0, RS // 16),
                            vec(i32, 4, [ex, r0e, hv, c32(16)]),
                            16,
                        )
                        if SS:
                            lset(
                                O_CNT,
                                add(mul(i0, 2), 1),
                                vec(i32, 4, [hv, c32(0), c32(0), c32(0)]),
                                16,
                            )

                    IF(cmp("slt", i0, MAPN), {}, wr1)

                def multi_tile(_):
                    g16 = lshr(add(hv, 15), 4)
                    qq = arith.divui(g16, nt)
                    rem = sub(g16, mul(qq, nt))

                    def tile(tt, R):
                        kk = sub(tt, t0)
                        ik = mul(
                            add(mul(kk, qq), sel(cmp("slt", kk, rem), kk, rem)), 16
                        )
                        rk_ = mul(add(qq, arith.extui(i32, cmp("slt", kk, rem))), 16)
                        rk_ = sel(cmp("slt", rk_, sub(hv, ik)), rk_, sub(hv, ik))
                        i = R["i"]

                        def wrm(_):
                            lset(
                                O_CNT,
                                mul(i, RS // 16),
                                vec(i32, 4, [ex, add(r0e, ik), rk_, c32(0)]),
                                16,
                            )
                            if SS:
                                _, _, A_, B_, L_, cA_, cB_, _ = sst[k]
                                weq = sel(
                                    cmp("slt", kk, cA_),
                                    kk,
                                    sel(
                                        cmp("slt", kk, add(cA_, cB_)),
                                        sub(kk, cA_),
                                        add(
                                            sel(cmp("eq", L_, A_), cA_, 0),
                                            sel(cmp("eq", L_, B_), cB_, 0),
                                        ),
                                    ),
                                )
                                lset(
                                    O_CNT,
                                    add(mul(i, 2), 1),
                                    vec(i32, 4, [rk_, weq, c32(0), c32(0)]),
                                    16,
                                )

                        IF(cmp("slt", i, MAPN), {}, wrm)
                        R["i"] = add(i, 1)

                    FOR_S(first, t1, None, {"i": i0}, tile, step_v=n_wg)

                IF(cmp("eq", nt, 1), {}, one_tile, multi_tile)

            IF(cmp("slt", first, t1), {}, jobs_of)
        if SS:
            for d in (1, 2, 4, 8, 16):
                cmin = arith.minui(cmin, shfl_xor(cmin, d))
            IF(cmp("eq", lane, 0), {}, lambda _: lset(O_CNT + O_SSC, wave, cmin))
    bar_ds()
    if J is not None and SS:
        # sorted snake: sorted position of this workgroup's tiles in their half = tiles of the half with more rows + earlier tiles with as many
        cut_e = c32(NE)
        for wv in range(NW):
            cut_e = arith.minui(cut_e, lget(O_CNT + O_SSC, c32(wv)))
        n_my_ = sel(
            cmp("slt", wg, tall), add(lshr(sub(sub(tall, 1), wg), n_wg_log2), 1), c32(0)
        )
        hs_ = [arith.extui(i32, cmp("sge", sst[k][0], cut_e)) for k in range(CH)]

        def query(qi):
            # tiles of the half with more rows (low 16 bits) + earlier tiles with as many rows (high 16 bits), summed over the workgroup
            r1 = lget(O_CNT, c32(2 * qi + 1), v4i, 16)
            r0_ = lget(O_CNT, c32(2 * qi), v4i, 16)
            eq_, rq = ext(r0_, 0), ext(r1, 0)
            hq = arith.extui(i32, cmp("sge", eq_, cut_e))
            GE = c32(0)
            for k in range(CH):
                ex_, inr, A_, B_, L_, cA_, cB_, nt_ = sst[k]
                same = arith.andi(inr, cmp("eq", hs_[k], hq))
                gt = add(
                    add(
                        sel(cmp("sgt", A_, rq), cA_, 0), sel(cmp("sgt", B_, rq), cB_, 0)
                    ),
                    arith.extui(i32, cmp("sgt", L_, rq)),
                )
                eqc = add(
                    add(sel(cmp("eq", A_, rq), cA_, 0), sel(cmp("eq", B_, rq), cB_, 0)),
                    arith.extui(i32, cmp("eq", L_, rq)),
                )
                v = add(gt, sel(cmp("slt", ex_, eq_), shl(eqc, 16), 0))
                GE = add(GE, sel(same, v, 0))
            GE = rocdl.readlane(i32, wave_scan_inc(GE), c32(31))
            IF(
                cmp("eq", lane, 0),
                {},
                lambda _: lset(O_CNT + O_SSQ, add(mul(wave, QMAX), c32(qi)), GE),
            )

        for qi in range(QMAX):
            IF(cmp("slt", c32(qi), n_my_), {}, lambda _, qi=qi: query(qi))
        # tiles of half 0 (experts below the cut)
        t_lo = c32(0)
        for k in range(CH):
            t_lo = add(
                t_lo, sel(arith.andi(cmp("slt", sst[k][0], cut_e), sst[k][1]), tw[k], 0)
            )
        t_lo = rocdl.readlane(i32, wave_scan_inc(t_lo), c32(31))
        IF(cmp("eq", lane, 0), {}, lambda _: lset(O_CNT + O_SSC + 64, wave, t_lo))
    n_pairs = mul(T_, NK)
    isz = 2 if idx16 else 4
    scat_r = make_rsrc("scatter", mul(n_pairs, isz))
    gath_r = make_rsrc("gather", mul(n_pairs, isz))
    gate_r = make_rsrc("gate", mul(n_pairs, 4))
    valid = arith.andi(arith.andi(on, cmp("slt", lane, NK)), cmp("eq", stop_, 0))
    ob_e = lget(O_BASE, e)
    olb_e = lget(O_LBASE, e)
    cb()
    pos = sel(valid, add(ob_e, rk), 0)
    lpos = sel(valid, add(olb_e, rk), 0)
    q = add(mul(row, NK), lane)

    def idx(v):
        return arith.trunci(i16, v) if idx16 else v

    sc_off = sel(valid, mul(q, isz), RING_DROP)

    def loc(_):
        lset(O_POS, lpos, pos)
        lset(O_Q, lpos, q)
        lset(O_G, lpos, bc_i(g))

    IF(valid, {}, loc)
    bstore(idx(pos), scat_r, sc_off)

    def wr_last(_):
        old_r = llvm.inline_asm(
            i32,
            [RD["old"]],
            "s_wait_loadcnt 0x0",
            "=v,0",
            has_side_effects=True,
        )
        lset(O_LAST, None, arith.extui(i32, cmp("eq", old_r, sub(n_wg, 1))))

    IF(cmp("eq", tid, 0), {}, wr_last)
    bar_ds()
    last = lget(O_LAST)
    n_local = sel(cmp("ne", stop_, 0), 0, mul(nr, NK))
    w_rot = arith.xori(wave, band(wg, (NW // 2) - 1))
    tid_rot = bor(shl(w_rot, 5), lane)

    def emit(_):
        ok = cmp("slt", tid_rot, n_local)
        at = sel(ok, tid_rot, 0)
        sp = sel(ok, lget(O_POS, at), 0)
        sq = sel(ok, lget(O_Q, at), 0)
        sgv = sel(ok, bc_f(lget(O_G, at)), fcon(0.0))
        bstore(idx(sq), gath_r, sel(ok, mul(sp, isz), RING_DROP))
        bstore(sgv, gate_r, sel(ok, mul(sp, 4), RING_DROP))

    IF(
        arith.andi(cmp("slt", wave, NW // 2), cmp("slt", shl(w_rot, 5), n_local)),
        {},
        emit,
    )

    def clean(_):
        for k in range((NE + NT - 1) // NT):
            ex = add(tid, k * NT)
            IF(
                cmp("slt", ex, NE),
                {},
                lambda _, ex=ex: llvm.store(
                    c32(0),
                    stp(ex),
                    alignment=4,
                    ordering=llvm.AtomicOrdering.monotonic,
                    syncscope="agent",
                ),
            )

        def z(_):
            llvm.store(
                c32(0),
                stp(c32(S_DONE(NE))),
                alignment=4,
                ordering=llvm.AtomicOrdering.monotonic,
                syncscope="agent",
            )
            llvm.store(
                c32(0),
                stp(c32(S_READERS(NE))),
                alignment=4,
                ordering=llvm.AtomicOrdering.monotonic,
                syncscope="agent",
            )

        IF(cmp("eq", tid, 0), {}, z)

    IF(cmp("ne", last, 0), {}, clean)
    if J is not None:
        # O_CNT (0..3583 B) is untouched after Seg 7 barrier; emit job entries & zero tails in Seg 9 overlapped with gather/gate drain
        n_my = sel(
            cmp("slt", wg, tall),
            add(lshr(sub(sub(tall, 1), wg), n_wg_log2), 1),
            c32(0),
        )
        n_my = sel(cmp("slt", n_my, MAPN), n_my, c32(MAPN))
        c_ = band(tid, 15)

        if SS:
            n_lo = c32(0)
            for wv in range(NW):
                n_lo = add(n_lo, lget(O_CNT + O_SSC + 64, c32(wv)))
            N3 = [mul(n_lo, 3), mul(sub(tall, n_lo), 3)]

        def ent(p_, _):
            i = add(p_, lshr(tid, 4))

            def wr(_):
                rec = lget(O_CNT, mul(i, RS // 16), v4i, 16)
                t = add(wg, mul(i, n_wg))
                if SS:
                    rec1 = lget(O_CNT, add(mul(i, 2), 1), v4i, 16)
                    GEs = c32(0)
                    for wv in range(NW):
                        GEs = add(GEs, lget(O_CNT + O_SSQ, add(c32(wv * QMAX), i)))
                    Gs, Es = band(GEs, 0xFFFF), lshr(GEs, 16)
                    hf = arith.extui(i32, cmp("sge", ext(rec, 0), cut_e))
                    cw3 = sel(cmp("slt", c_, 3), c_, c32(0))
                    js = add(mul(add(add(Gs, Es), ext(rec1, 1)), 3), cw3)
                    kr, qr_ = lshr(js, 7), band(js, 127)
                    qs = sel(cmp("ne", band(kr, 1), 0), sub(127, qr_), qr_)
                    p13 = add(add(shl(kr, 8), shl(hf, 7)), qs)
                w2 = cmp("sge", c_, 6)
                h2 = arith.andi(cmp("sge", c_, 3), cmp("slt", c_, 6))
                cw = sel(cmp("slt", c_, 3), c_, sub(c_, 3))
                j = add(mul(t, 3), cw)
                sp = arith.andi(split, cmp("sge", j, cut))
                w13 = bor(bor(cw, ext(rec, 3)), sel(sp, sel(h2, 8, 4), 0))
                pos = sel(w2, add(mul(t, 7), sub(c_, 6)), sel(h2, add(j, n_last), j))
                w = sel(w2, sub(c_, 6), w13)
                act = arith.ori(
                    arith.andi(w2, cmp("slt", c_, 13)),
                    arith.ori(cmp("slt", c_, 3), arith.andi(h2, sp)),
                )
                if SS:
                    # no split of a last round in the sorted snake list; positions only for the first QMAX records, inside the list
                    a13 = arith.andi(
                        arith.andi(cmp("slt", c_, 3), cmp("slt", i, QMAX)),
                        cmp("slt", p13, J["cap13"]),
                    )
                    act = arith.ori(arith.andi(w2, cmp("slt", c_, 13)), a13)
                    pos = sel(w2, pos, p13)
                    w = sel(w2, w, bor(cw3, ext(rec, 3)))
                IF(
                    act,
                    {},
                    lambda _: put(
                        arith.select(w2, J2p, J13p),
                        pos,
                        vec(i32, 4, [ext(rec, 0), ext(rec, 1), ext(rec, 2), w]),
                    ),
                )

            IF(cmp("slt", i, n_my), {}, wr)

        FOR_S(c32(0), n_my, NT // 16, {}, ent)
        z4_ = vec(i32, 4, [0, 0, 0, 0])
        g0_ = add(mul(wg, NT), tid)
        if SS:

            def z13(p_, _):
                kr, qs = lshr(p_, 8), band(p_, 127)
                hf = band(lshr(p_, 7), 1)
                js = add(shl(kr, 7), sel(cmp("ne", band(kr, 1), 0), sub(127, qs), qs))
                n3 = sel(cmp("eq", hf, 0), N3[0], N3[1])
                IF(
                    cmp("sge", js, n3), {}, lambda _: put(J13p, p_, z4_)
                )  # p_ is a list position (round, half, slot), put maps it to its unit

            FOR_S(
                sel(good, g0_, J["cap13"]),
                J["cap13"],
                None,
                {},
                z13,
                step_v=mul(n_wg, NT),
            )
        else:
            FOR_S(
                sel(good, add(J13n, g0_), J["cap13"]),
                J["cap13"],
                None,
                {},
                lambda i, _: put(J13p, i, z4_),
                step_v=mul(n_wg, NT),
            )
        FOR_S(
            sel(good, add(mul(tall, 7), g0_), J["cap2"]),
            J["cap2"],
            None,
            {},
            lambda i, _: put(J2p, i, z4_),
            step_v=mul(n_wg, NT),
        )
    FOR_S(
        sel(good, add(add(n_tiles, mul(wg, NT)), tid), max_tiles),
        max_tiles,
        None,
        {},
        lambda t, _: llvm.store(
            c32(-1), llvm.getelementptr(p1, PM, [t], [-2147483648], i32, 0), alignment=4
        ),
        step_v=mul(n_wg, NT),
    )


def FOR_S(lo, hi, step, S, fn, step_v=None):
    keys = list(S)
    op = scf.ForOp(
        lo, hi, step_v if step_v is not None else c32(step), [S[k] for k in keys]
    )
    with ir.InsertionPoint(op.body):
        S2 = dict(zip(keys, op.inner_iter_args))
        fn(op.induction_variable, S2)
        scf.YieldOp([S2[k] for k in keys])
    S.update(zip(keys, op.results))


def WHILE(S, before, after):
    """while (before(S)) after(S): test first"""
    keys = list(S)
    tys = [S[k].type for k in keys]
    w = scf.WhileOp(tys, [S[k] for k in keys])
    w.regions[0].blocks.append(*tys)
    w.regions[1].blocks.append(*tys)
    with ir.InsertionPoint(w.regions[0].blocks[0]):
        S2 = dict(zip(keys, w.regions[0].blocks[0].arguments))
        c = before(S2)
        scf.ConditionOp(c, [S2[k] for k in keys])
    with ir.InsertionPoint(w.regions[1].blocks[0]):
        S2 = dict(zip(keys, w.regions[1].blocks[0].arguments))
        after(S2)
        scf.YieldOp([S2[k] for k in keys])
    S.update(zip(keys, w.results))


def DO_WHILE_R(S, body_fn):
    """do { c = body(S) } while (c)"""
    keys = list(S)
    tys = [S[k].type for k in keys]
    w = scf.WhileOp(tys, [S[k] for k in keys])
    w.regions[0].blocks.append(*tys)
    w.regions[1].blocks.append(*tys)
    with ir.InsertionPoint(w.regions[0].blocks[0]):
        S2 = dict(zip(keys, w.regions[0].blocks[0].arguments))
        c = body_fn(S2)
        scf.ConditionOp(c, [S2[k] for k in keys])
    with ir.InsertionPoint(w.regions[1].blocks[0]):
        scf.YieldOp(list(w.regions[1].blocks[0].arguments))
    S.update(zip(keys, w.results))


def lds_bytes(NE, NW):
    return 12 * NE + 256 + NW * 192 + 8 + 128


def build(
    NW=32,
    idx16=False,
    NE=896,
    cs=16,
    jobs=False,
    code_pf=True,
    ss=False,
    decode_tree=False,
):
    assert not ss or (jobs and NW == 8)
    name = (
        f"k_route_fly_nw{NW}_{'u16' if idx16 else 'i32'}"
        + ("_jobs" if jobs else "")
        + ("_ss" if ss else "")
        + ("" if code_pf else "_nopf")
        + ("_tree0" if decode_tree else "")
    )

    if jobs:

        @flyc.kernel(name=name)
        def k_route(
            logits: fx.Pointer,
            hidden: fx.Pointer,
            bias: fx.Pointer,
            state: fx.Pointer,
            hq: fx.Pointer,
            hs: fx.Pointer,
            ids: fx.Pointer,
            hist: fx.Pointer,
            offs: fx.Pointer,
            offs_pad: fx.Pointer,
            pid_map: fx.Pointer,
            gather: fx.Pointer,
            scatter: fx.Pointer,
            gate: fx.Pointer,
            T_: fx.Int32,
            n_wg: fx.Int32,
            sx: fx.Int32,
            sh: fx.Int32,
            bm_log2: fx.Int32,
            max_tiles: fx.Int32,
            j13: fx.Pointer,
            j2: fx.Pointer,
            cap13: fx.Int32,
            cap2: fx.Int32,
        ):
            shared = fx.SharedAllocator(static=True).allocate(
                lds_bytes(NE, NW), alignment=256
            )
            lds = fx.as_ir_value(
                fx.Int32(fx.ptrtoint(object.__getattribute__(shared, "_ptr")))
            )
            P = dict(
                zip(
                    ARG,
                    [
                        logits,
                        hidden,
                        bias,
                        state,
                        hq,
                        hs,
                        ids,
                        hist,
                        offs,
                        offs_pad,
                        pid_map,
                        gather,
                        scatter,
                        gate,
                    ],
                )
            )
            body(
                P,
                fx.as_ir_value(T_),
                fx.as_ir_value(n_wg),
                fx.as_ir_value(sx),
                fx.as_ir_value(sh),
                fx.as_ir_value(bm_log2),
                fx.as_ir_value(max_tiles),
                lds,
                NE,
                NW,
                idx16,
                J={
                    "j13": j13,
                    "j2": j2,
                    "cap13": fx.as_ir_value(cap13),
                    "cap2": fx.as_ir_value(cap2),
                },
                code_pf=code_pf,
                decode_tree=decode_tree,
                ss=ss,
            )

        @flyc.jit
        def launch(
            logits: fx.Pointer,
            hidden: fx.Pointer,
            bias: fx.Pointer,
            state: fx.Pointer,
            hq: fx.Pointer,
            hs: fx.Pointer,
            ids: fx.Pointer,
            hist: fx.Pointer,
            offs: fx.Pointer,
            offs_pad: fx.Pointer,
            pid_map: fx.Pointer,
            gather: fx.Pointer,
            scatter: fx.Pointer,
            gate: fx.Pointer,
            T_: fx.Int32,
            n_wg: fx.Int32,
            sx: fx.Int32,
            sh: fx.Int32,
            bm_log2: fx.Int32,
            max_tiles: fx.Int32,
            j13: fx.Pointer,
            j2: fx.Pointer,
            cap13: fx.Int32,
            cap2: fx.Int32,
            stream: fx.Stream,
        ):
            k_route(
                logits,
                hidden,
                bias,
                state,
                hq,
                hs,
                ids,
                hist,
                offs,
                offs_pad,
                pid_map,
                gather,
                scatter,
                gate,
                T_,
                n_wg,
                sx,
                sh,
                bm_log2,
                max_tiles,
                j13,
                j2,
                cap13,
                cap2,
                value_attrs={"rocdl.cluster_dims": f"{cs},1,1"},
            ).launch(
                grid=(n_wg, 1, 1),
                block=(NW * 32, 1, 1),
                stream=stream,
                cluster=(cs, 1, 1),
            )

        return launch

    @flyc.kernel(name=name)
    def k_route(
        logits: fx.Pointer,
        hidden: fx.Pointer,
        bias: fx.Pointer,
        state: fx.Pointer,
        hq: fx.Pointer,
        hs: fx.Pointer,
        ids: fx.Pointer,
        hist: fx.Pointer,
        offs: fx.Pointer,
        offs_pad: fx.Pointer,
        pid_map: fx.Pointer,
        gather: fx.Pointer,
        scatter: fx.Pointer,
        gate: fx.Pointer,
        T_: fx.Int32,
        n_wg: fx.Int32,
        sx: fx.Int32,
        sh: fx.Int32,
        bm_log2: fx.Int32,
        max_tiles: fx.Int32,
    ):
        shared = fx.SharedAllocator(static=True).allocate(
            lds_bytes(NE, NW), alignment=256
        )
        lds = fx.as_ir_value(
            fx.Int32(fx.ptrtoint(object.__getattribute__(shared, "_ptr")))
        )
        P = dict(
            zip(
                ARG,
                [
                    logits,
                    hidden,
                    bias,
                    state,
                    hq,
                    hs,
                    ids,
                    hist,
                    offs,
                    offs_pad,
                    pid_map,
                    gather,
                    scatter,
                    gate,
                ],
            )
        )
        body(
            P,
            fx.as_ir_value(T_),
            fx.as_ir_value(n_wg),
            fx.as_ir_value(sx),
            fx.as_ir_value(sh),
            fx.as_ir_value(bm_log2),
            fx.as_ir_value(max_tiles),
            lds,
            NE,
            NW,
            idx16,
            code_pf=code_pf,
            decode_tree=decode_tree,
        )

    @flyc.jit
    def launch(
        logits: fx.Pointer,
        hidden: fx.Pointer,
        bias: fx.Pointer,
        state: fx.Pointer,
        hq: fx.Pointer,
        hs: fx.Pointer,
        ids: fx.Pointer,
        hist: fx.Pointer,
        offs: fx.Pointer,
        offs_pad: fx.Pointer,
        pid_map: fx.Pointer,
        gather: fx.Pointer,
        scatter: fx.Pointer,
        gate: fx.Pointer,
        T_: fx.Int32,
        n_wg: fx.Int32,
        sx: fx.Int32,
        sh: fx.Int32,
        bm_log2: fx.Int32,
        max_tiles: fx.Int32,
        stream: fx.Stream,
    ):
        k_route(
            logits,
            hidden,
            bias,
            state,
            hq,
            hs,
            ids,
            hist,
            offs,
            offs_pad,
            pid_map,
            gather,
            scatter,
            gate,
            T_,
            n_wg,
            sx,
            sh,
            bm_log2,
            max_tiles,
            value_attrs={"rocdl.cluster_dims": f"{cs},1,1"},
        ).launch(
            grid=(n_wg, 1, 1), block=(NW * 32, 1, 1), stream=stream, cluster=(cs, 1, 1)
        )

    return launch


def compile_args(jobs=False):
    P = lambda: flyc.from_c_void_p(fx.Uint8, 0)
    return (
        [P() for _ in ARG]
        + [7770, 256, 3584, 7168, 7, 1024]
        + ([P(), P(), 4096, 8192] if jobs else [])
        + [fx.Stream(0)]
    )


if __name__ == "__main__":
    import sys

    nw = int(sys.argv[1]) if len(sys.argv) > 1 else 32
    u16 = len(sys.argv) > 2 and sys.argv[2] == "u16"
    jobs = "jobs" in sys.argv[2:]
    ss = "ss" in sys.argv[2:]
    flyc.compile(
        build(nw, u16, jobs=jobs, ss=ss), *compile_args(jobs), compile_only=True
    )
    print(
        f"compiled router nw={nw} u16={u16}; dump dir: {os.environ.get('FLYDSL_DUMP_DIR')}"
    )
