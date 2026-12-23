"""W13 (first MoE GEMM: FP4 x FP4, SiTU, FP4 + E8M0 scale out) for gfx1250 in FlyDSL 0.5.4: a 1:1 port of moe/hip/w13.hip (PART 0).
One 8-wave workgroup per CU, persistent job list (expert, first row, rows <= 192, word 3), weights through a 5-slot LDS ring (wave 7),
weight scales (wave 6) and gathered x rows + x scales (waves 0-5) through a 3-slot ring, one split barrier per K step of 128.
exact=True (default): the SiTU epilogue in the operation order of today's W13, every output byte identical to it; exact=False: the v_tanh_f32
form (the default HIP build), faster, about 3 FP4 values per million one code step away.
Every device branch and loop is an explicit scf op; Python loops and ifs run at trace time (HIP #pragma unroll / if constexpr).
"""

import os

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, llvm, scf, vector
from flydsl._mlir.dialects import math as mmath
from flydsl.expr import rocdl
from flydsl.expr.rocdl.cluster import cluster_signal_once_per_wg, cluster_wait
from flydsl.expr.typing import T

NW, NX, KR, RG, NC = 5, 3, 14, 6, 3
LKEYS = ("ga", "d", "n", "nt", "g1", "i0", "i1", "i2", "i3")
TR = 2 * RG * 16
W_B, X_P, S_P = 32 * 1024, 144, 80
X_B = TR * X_P
XR_B = X_B + 16 * 256
OX = NW * W_B
OXS = OX + NX * XR_B
OY = OXS + 2 * TR * S_P
OYS = OY + TR * X_P
LDS_B = OYS + TR * 16
ARG = {
    "x": 0,
    "xs": 8,
    "w": 16,
    "ws": 24,
    "gi": 32,
    "jobs": 40,
    "y": 48,
    "ys": 56,
    "n_jobs": 64,
    "M": 68,
    "n_wg": 72,
    "sx": 76,
    "sxs": 80,
    "dbg": 88,
    "cnt": 96,
}
O_NX = LDS_B  # dyn: index of the job after next, one dword per job parity
# exact epilogue software pipeline: value v = 2 w + p (p = 0, 1) runs op n at beat 12 w + EPI[n][p], one trans op (e*, r*)
# per beat, sched_barrier between beats; EPI_LAST overrides EPI for the last pair (values 30, 31: the trans slots of pair 16 are
# free); the x ops of values < EPI_PRE go first; stage k of the half 0 scale runs EPI_H0[0] + k EPI_H0[1] beats after the last m[0]
EPI = {
    "e1": (0, 1),
    "e2": (2, 3),
    "e3": (4, 5),
    "r1": (18, 19),
    "r2": (20, 21),
    "r3": (22, 23),
    "x1": (-3, -3),
    "x2": (-4, -4),
    "x3": (-1, 0),
    "s1": (4, 4),
    "s2": (6, 6),
    "s3": (19, 19),
    "a": (21, 22),
    "b": (26, 27),
    "p1": (26, 26),
    "p2": (29, 29),
    "o": (32, 32),
    "m": (37, 37),
}
EPI_LAST = {
    "s2": (7, 7),
    "s1": (4, 4),
    "b": (23, 26),
    "p1": (23, 23),
    "s3": (20, 20),
    "r1": (17, 18),
}
EPI_PRE, EPI_H0 = 4, (74, 2)


def V(n, t):
    return ir.VectorType.get([n], t)


def c32(v):
    return arith.constant(T.i32, v)


def c64(v):
    return arith.constant(T.i64, v)


def iv(v):
    return c32(v) if isinstance(v, int) else v


def add(a, b):
    return arith.addi(iv(a), iv(b))


def sub(a, b):
    return arith.subi(iv(a), iv(b))


def mul(a, b):
    return arith.muli(iv(a), iv(b))


def band(a, b):
    return arith.andi(iv(a), iv(b))


def bor(a, b):
    return arith.ori(iv(a), iv(b))


def shl(a, b):
    return arith.shli(iv(a), iv(b))


def lshr(a, b):
    return arith.shrui(iv(a), iv(b))


def ashr(a, b):
    return arith.shrsi(iv(a), iv(b))


def cmp(pred, a, b):
    return arith.cmpi(getattr(arith.CmpIPredicate, pred), iv(a), iv(b))


def sel(c, a, b):
    return arith.select(c, iv(a), iv(b))


def ext(v, i):
    return vector.extract(v, [], [i])


def ins(v, x, i):
    return vector.insert(iv(x), v, [], [i])


def vec(t, n, xs):
    return vector.from_elements(V(n, t), [iv(x) for x in xs])


def lds_ptr(a):
    return llvm.inttoptr(llvm.PointerType.get(address_space=3), iv(a))


def ld16(a):
    return llvm.load(V(4, T.i32), lds_ptr(a), alignment=16)


def ld4(a):
    return llvm.load(T.i32, lds_ptr(a), alignment=4)


def st16(a, v):
    llvm.store(v, lds_ptr(a), alignment=16)


def st8(a, v):
    llvm.store(arith.trunci(T.i8, iv(v)), lds_ptr(a), alignment=1)


def cat8(a, b):
    return llvm.shufflevector(V(8, T.i32), a, b, list(range(8)))


def cat16(a, b):
    return llvm.shufflevector(V(16, T.i32), a, b, list(range(16)))


def opq(x, volatile=False, cons="=v,0"):
    return llvm.inline_asm(iv(x).type, [iv(x)], "", cons, has_side_effects=volatile)


def cb():
    llvm.inline_asm(None, [], "", "~{memory}", has_side_effects=True)


def sb():
    rocdl.sched_barrier(0)


def bsig():
    cb()
    rocdl.s_barrier_signal(-1)
    cb()


def bwait():
    cb()
    rocdl.s_barrier_wait(-1)
    cb()


def wait_t(n):
    rocdl.s_wait_tensorcnt(n)


def wait_ds(n):
    rocdl.s_wait_dscnt(n)


def IF(cond, S, then_fn, else_fn=None):
    """scf.if on an i1 (or a Python bool at trace time); S: dict of the values that the branches may change, updated in place"""
    if isinstance(cond, bool):
        fn = then_fn if cond else else_fn
        if fn is not None:
            fn(S)
        return
    keys = list(S)
    op = scf.IfOp(
        cond, [S[k].type for k in keys], has_else=bool(keys) or else_fn is not None
    )
    for ri, (region, fn) in enumerate(zip(op.regions, (then_fn, else_fn))):
        if ri == 1 and not (keys or else_fn):
            continue
        if len(region.blocks) == 0:
            region.blocks.append()
        with ir.InsertionPoint(region.blocks[0]):
            S2 = dict(S)
            if fn is not None:
                fn(S2)
            scf.YieldOp([S2[k] for k in keys])
    S.update(zip(keys, op.results))


def FOR(lo, hi, S, body):
    """for (X = lo; X < hi; ++X) body(X, S), never unrolled, S carried in registers"""
    keys = list(S)
    op = scf.ForOp(c32(lo), c32(hi), c32(1), [S[k] for k in keys])
    op.attributes["loop_annotation"] = ir.Attribute.parse(
        "#llvm.loop_annotation<unroll = <count = 1 : i32, disable = true>>"
    )
    with ir.InsertionPoint(op.body):
        S2 = dict(zip(keys, op.inner_iter_args))
        body(op.induction_variable, S2)
        scf.YieldOp([S2[k] for k in keys])
    S.update(zip(keys, op.results))


def DO_WHILE(S, body):
    """do { c = body(S) } while (c)"""
    keys = list(S)
    tys = [S[k].type for k in keys]
    w = scf.WhileOp(tys, [S[k] for k in keys])
    w.regions[0].blocks.append(*tys)
    w.regions[1].blocks.append(*tys)
    with ir.InsertionPoint(w.regions[0].blocks[0]):
        S2 = dict(zip(keys, w.regions[0].blocks[0].arguments))
        c = body(S2)
        scf.ConditionOp(c, [S2[k] for k in keys])
    with ir.InsertionPoint(w.regions[1].blocks[0]):
        scf.YieldOp(list(w.regions[1].blocks[0].arguments))
    S.update(zip(keys, w.results))


def twait(n):
    """wait until at most n tensor operations of this wave are open (tdm.h twait: n < 0 -> 0, n > 9 -> 10)"""

    def case(op, i, c):
        wait_t(int(c))
        scf.YieldOp([])

    def default(op):
        IF(cmp("slt", n, 0), {}, lambda _: wait_t(0), lambda _: wait_t(10))
        scf.YieldOp([])

    scf.IndexSwitchOp(
        [],
        arith.index_cast(ir.IndexType.get(), iv(n)),
        list(range(10)),
        case_body_builder=case,
        default_body_builder=default,
    )


def body(
    lds,
    exact,
    part=0,
    xplain=False,
    dyn=False,
    mc=False,
    xcp=0,
    wcp=0,
    guard=False,
    mca=0,
    mask=True,
):
    """mc: pair multicast (clusters of 2): a job with word 3 bit 5 is paired, both members of the cluster run one at the same list position on the
    same expert and chunk, and both issue every weight load of it with workgroup mask 3; every workgroup meets its peer once before its first load
    and once after its last tensor operation (no exit before the final meet). mca > 0: in a paired job both members also meet at the start of every
    step 2 X + h with (2 X + h) % mca == 0 (right after the workgroup barrier wait, before any refill), so their weight requests stay together.
    mask=False (diagnostic): paired jobs keep their meets but load with workgroup mask 0
    """
    i1, i8, i32, i64, f32 = ir.IntegerType.get_signless(1), T.i8, T.i32, T.i64, T.f32
    v4i, v8i, v2f, v8f, v16f = (
        V(4, i32),
        V(8, i32),
        V(2, f32),
        V(8, f32),
        V(16, f32),
    )
    p1, p4 = llvm.PointerType.get(address_space=1), llvm.PointerType.get(
        address_space=4
    )
    llvm.inline_asm(None, [lds], "", "s", has_side_effects=True)
    tid = fx.as_ir_value(fx.Int32(fx.thread_idx.x))
    if mc:
        bid = add(mul(rocdl.cluster_id_x(i32), 2), rocdl.cluster_workgroup_id_x())
    else:
        bid = fx.as_ir_value(fx.Int32(fx.block_idx.x))
    w = w0 = rocdl.readfirstlane(i32, lshr(tid, 5))
    lane = band(tid, 31)

    def A(name, ty=None):
        """an argument, read again where it is used, so it does not hold scalar registers in the loops (HIP A()->field)"""
        kp = opq(
            llvm.call_intrinsic(p4, "llvm.amdgcn.kernarg.segment.ptr", [], [], []),
            True,
            "=s,0",
        )
        ty = ty or (i32 if 64 <= ARG[name] < 88 else i64)
        return llvm.load(
            ty,
            llvm.getelementptr(p4, kp, [], [ARG[name]], i8, 0),
            alignment=4 if ty == i32 else 8,
            invariant=True,
        )

    def zx64(v):
        return arith.extui(i64, v)

    def gaddr(a):
        """i64 address -> TDM global address (type 2 in bits 62-63)"""
        return arith.ori(arith.andi(a, c64(0x01FFFFFFFFFFFFFF)), c64(-(1 << 63)))

    z4 = vec(i32, 4, [0] * 4)
    z8 = vec(i32, 8, [0] * 8)

    # dyn: unit = rank q of 128 in chip half hh (workgroup id & 7 in {0,5,6,7} or {1,2,3,4}); half hh owns list entries 2 j + hh, j < n_hh
    # (cnt[2 + hh]); the first two jobs of a unit are j = q and q + 128, the next ones come from counter cnt[hh] (set to 256 before the launch)
    b7 = band(bid, 7)
    hh = arith.extui(i32, arith.andi(cmp("ne", b7, 0), cmp("slt", b7, 5)))
    qr = add(
        mul(lshr(bid, 3), 4),
        sel(cmp("eq", hh, 0), sel(cmp("eq", b7, 0), 0, sub(b7, 4)), sub(b7, 1)),
    )

    def cntp(i):
        return llvm.getelementptr(p1, A("cnt", p1), [add(hh, i)], [-2147483648], i32, 0)

    nh_ = []

    def n_half():
        """jobs in the list of this half: loaded once with a scalar load (written before the launch)"""
        if not nh_:
            nh_.append(
                llvm.load(
                    i32,
                    llvm.getelementptr(
                        p4, A("cnt", p4), [add(hh, 2)], [-2147483648], i32, 0
                    ),
                    alignment=4,
                    invariant=True,
                )
            )
        return nh_[0]

    def job_dyn(j):
        S = {"t": z4}

        def ld(S):
            S["t"] = llvm.load(
                v4i,
                llvm.getelementptr(
                    p4, A("jobs", p4), [add(mul(j, 2), hh)], [-2147483648], v4i, 0
                ),
                alignment=16,
                invariant=True,
            )

        IF(cmp("slt", j, n_half()), S, ld)
        return S["t"]

    def job(r):
        p = add(bid, mul(r, A("n_wg")))
        S = {"t": z4}

        def ld(S):
            S["t"] = llvm.load(
                v4i,
                llvm.getelementptr(p4, A("jobs", p4), [p], [-2147483648], v4i, 0),
                alignment=16,
                invariant=True,
            )

        IF(cmp("slt", p, A("n_jobs")), S, ld)
        return S["t"]

    li = add(
        add(mul(add(w, mul(lshr(lane, 4), 6)), 16), mul(band(lane, 7), 2)),
        band(lshr(lane, 3), 1),
    )

    def gi_of(t):
        t1, t2 = ext(t, 1), ext(t, 2)
        r = add(t1, sel(cmp("slt", li, t2), li, sub(t2, 1)))
        gp = llvm.getelementptr(p1, A("gi", p1), [r], [-2147483648], i32, 0)
        return llvm.load(i32, gp, alignment=4)

    def rows_of(t, p):
        m = opq(ashr(sub(li, ext(t, 2)), 31))
        return bor(band(ashr(p, 4), m), band(A("M"), arith.xori(m, c32(-1))))

    def dim(pad, rowb, nrow, rows, stride):
        return vec(
            i32,
            8,
            [
                pad,
                shl(rowb, 16),
                shl(nrow, 16),
                bor(lshr(nrow, 16), shl(rowb, 16)),
                rows,
                stride,
                1 << 16,
                0,
            ],
        )

    def tload(kind, d, ga, g1, i0, i1_, cp=0):
        g0 = vec(
            i32,
            4,
            [
                kind,
                d,
                arith.trunci(i32, ga),
                arith.trunci(i32, arith.shrui(ga, c64(32))),
            ],
        )
        rocdl.tensor_load_to_lds(g0, g1, i0, i1_, z8, cache_policy=cp)

    def tstore(d, ga, rowb, pitch, rows, stride):
        g0 = vec(
            i32,
            4,
            [1, d, arith.trunci(i32, ga), arith.trunci(i32, arith.shrui(ga, c64(32)))],
        )
        g1 = vec(
            i32,
            8,
            [0, shl(rowb, 16), shl(rows, 16), pitch << 16, rows, stride, 1 << 16, 0],
        )
        rocdl.tensor_store_from_lds(g0, g1, z4, z4, z8, cache_policy=0)

    g1w0_4 = (1 << 20) | (4 << 22) | (3 << 25)
    g1w0_3 = (1 << 20) | (3 << 22) | (3 << 25)

    def start(t, S, gp, w):
        """the load side moves to job t; without a job wave 7 still loads one row per step"""
        e = arith.extui(i64, ext(t, 0))
        t3 = ext(t, 3)
        c = arith.extui(i64, add(mul(band(t3, 3), 2), band(lshr(t3, 3), 1)))
        nb = sel(cmp("eq", ext(t, 2), 0), 1, sel(cmp("ne", band(t3, 12), 0), 16, 32))

        def w7(S):
            S["ga"] = gaddr(
                arith.addi(
                    arith.addi(A("w"), arith.muli(e, c64(2752512))),
                    arith.muli(c, c64(16 * 28672)),
                )
            )
            S["n"] = c32(1)
            S["nt"] = cmp("ne", band(lshr(t3, 4), 1), 0)
            S["g1"] = dim(
                mul(band(lshr(t3, 5), 1), 3) if mc and mask else 0, 1024, nb, nb, 28672
            )

        def w6(S):
            S["ga"] = gaddr(
                arith.addi(
                    arith.addi(A("ws"), arith.muli(e, c64(172032))),
                    arith.muli(c, c64(8 * 3584)),
                )
            )
            S["n"] = arith.extui(i32, cmp("sgt", nb, 1))
            h = arith.divsi(nb, c32(2))
            S["g1"] = dim(0, 256, h, h, 3584)

        def wx(S):
            g = ashr(add(ext(t, 2), 15), 4)
            v = rows_of(t, gp)
            if xplain:
                rb = add(
                    arith.remsi(mul(lshr(ext(t, 1), 4), 37), sub(A("M"), 192)),
                    mul(w, 16),
                )
                S["ga"] = gaddr(arith.addi(A("x"), arith.muli(zx64(rb), zx64(A("sx")))))
            else:
                S["ga"] = gaddr(A("x"))
            S["n"] = add(
                arith.extui(i32, cmp("slt", w, g)),
                arith.extui(i32, cmp("slt", add(w, 6), g)),
            )
            S["g1"] = dim(g1w0_4, 128, A("M"), 16, A("sx"))
            for k in range(4):
                xs_ = []
                for q in range(4):
                    a = q + 4 * (k & 1) + 16 * (k >> 1)
                    xs_.append(
                        bor(
                            rocdl.readlane(i32, v, c32(a)),
                            shl(rocdl.readlane(i32, v, c32(a + 8)), 16),
                        )
                    )
                S[f"i{k}"] = vec(i32, 4, xs_)

        IF(cmp("eq", w, 7), S, w7, lambda S: IF(cmp("eq", w, 6), S, w6, wx))

    def load_w(S):
        def nt(_):
            tload(1, S["d"], S["ga"], S["g1"], z4, z4, cp=1)

        def rt(_):
            tload(1, S["d"], S["ga"], S["g1"], z4, z4, cp=wcp)

        IF(S["nt"], {}, nt, rt)
        S["ga"] = arith.addi(S["ga"], c64(1024))
        nd = add(S["d"], W_B)
        S["d"] = sel(cmp("eq", nd, OX), 0, nd)

    def load_x(S, sc, second, w):
        """one round of x or weight scales; sc: with the scales of x. Returns when only these loads are open"""
        if part & 8:
            return  # diagnostic: weight loads only (no x, x scale or weight scale loads)

        def w6(S):
            def has(_):
                tload(1, add(S["d"], X_B), S["ga"], S["g1"], z4, z4)
                wait_t(1)

            IF(cmp("ne", S["n"], 0), {}, has, lambda S: wait_t(0))
            S["ga"] = arith.addi(S["ga"], c64(256))

        def wx(S):
            K = c32(-2147483647)
            d = add(S["d"], mul(w, 16 * X_P))
            n = S["n"]
            if sc:
                g = S["g1"]
                g = ins(g, g1w0_3, 0)
                g = ins(g, 64 << 16, 1)
                g = ins(g, bor(lshr(A("M"), 16), 64 << 16), 3)
                g = ins(g, A("sxs"), 5)
                ds = add(OXS + (TR * S_P if second else 0), mul(w, 16 * S_P))
                gs = gaddr(A("xs"))
                if second:
                    gs = arith.addi(gs, c64(48))
                IF(
                    cmp("sgt", n, 0),
                    {},
                    lambda _: tload(K, ds, gs, g, S["i0"], S["i1"], cp=xcp),
                )
                IF(
                    cmp("sgt", n, 1),
                    {},
                    lambda _: tload(
                        K, add(ds, 6 * 16 * S_P), gs, g, S["i2"], S["i3"], cp=xcp
                    ),
                )
            if xplain:
                g16r = dim(g1w0_4, 128, 16, 16, A("sx"))
                IF(cmp("sgt", n, 0), {}, lambda _: tload(1, d, S["ga"], g16r, z4, z4))
                IF(
                    cmp("sgt", n, 1),
                    {},
                    lambda _: tload(
                        1,
                        add(d, 6 * 16 * X_P),
                        arith.addi(S["ga"], arith.muli(c64(96), zx64(A("sx")))),
                        g16r,
                        z4,
                        z4,
                    ),
                )
            else:
                IF(
                    cmp("sgt", n, 0),
                    {},
                    lambda _: tload(K, d, S["ga"], S["g1"], S["i0"], S["i1"], cp=xcp),
                )
                IF(
                    cmp("sgt", n, 1),
                    {},
                    lambda _: tload(
                        K,
                        add(d, 6 * 16 * X_P),
                        S["ga"],
                        S["g1"],
                        S["i2"],
                        S["i3"],
                        cp=xcp,
                    ),
                )
            if sc:
                twait(mul(n, 2))
            else:
                IF(
                    cmp("sgt", n, 1),
                    {},
                    lambda _: wait_t(2),
                    lambda _: IF(
                        cmp("sgt", n, 0), {}, lambda _: wait_t(1), lambda _: wait_t(0)
                    ),
                )
            S["ga"] = arith.addi(S["ga"], c64(128))

        IF(cmp("eq", w, 6), S, w6, wx)
        nd = add(S["d"], XR_B)
        S["d"] = sel(cmp("eq", nd, OXS), OX, nd)

    def store_out(prv):
        r = arith.extsi(i64, ext(prv, 1))
        p3 = ext(prv, 3)
        c = arith.extsi(i64, add(mul(band(p3, 3), 2), band(lshr(p3, 3), 1)))
        half = sel(cmp("ne", band(p3, 12), 0), 1, 0)
        rows = ext(prv, 2)
        tstore(
            OY,
            gaddr(
                arith.addi(
                    arith.addi(A("y"), arith.muli(r, c64(384))), arith.muli(c, c64(64))
                )
            ),
            lshr(c32(128), half),
            X_P,
            rows,
            384,
        )
        tstore(
            OYS,
            gaddr(
                arith.addi(
                    arith.addi(A("ys"), arith.muli(r, c64(24))), arith.muli(c, c64(4))
                )
            ),
            lshr(c32(8), half),
            16,
            rows,
            24,
        )

    def xeq(X, k):
        return X == k if isinstance(X, int) else cmp("eq", X, k)

    def step(X, h, first, last, S, nxt):
        """start of step 2 X + h: wait for the others, refill the ring slot that they released, signal"""
        bwait()
        if mc and mca and not last:
            sx = 2 * X + h if isinstance(X, int) else add(mul(X, 2), h)
            on = cmp("ne", band(ext(S["cur"], 3), 32), 0)
            if isinstance(sx, int):
                if sx % mca == 0:
                    IF(
                        on,
                        {},
                        lambda _: (cluster_signal_once_per_wg(), cluster_wait(), cb()),
                    )
            else:
                on = arith.andi(on, cmp("eq", band(sx, mca - 1), 0))
                IF(
                    on,
                    {},
                    lambda _: (cluster_signal_once_per_wg(), cluster_wait(), cb()),
                )
        w = opq(w0, True, "=s,0")
        prv2 = ext(S["prv"], 2)
        if first and h == 0:

            def so(_):
                wait_t(1)
                store_out(S["prv"])

            IF(arith.andi(cmp("eq", w, 6), cmp("ne", prv2, 0)), {}, so)
        if not first and h == 1:
            c = xeq(X, 1)
            if not isinstance(c, bool) or c:
                cond = (
                    cmp("eq", w, 6)
                    if isinstance(c, bool)
                    else arith.andi(cmp("eq", w, 6), c)
                )
                IF(cond, {}, lambda _: wait_t(0))

        def w7(S):
            if first:
                wait_t(NW - 3 if h else NW - 2)
            else:
                if ((KR * 2 - NW + 2 - h) & 1) == 0:
                    IF(
                        xeq(X, (KR * 2 - NW + 2 - h) // 2),
                        S,
                        lambda S: start(nxt, S, gp, w),
                    )
                load_w(S)
                if not last:
                    wait_t(NW - 3)

        def other(S):
            if first:
                IF(
                    arith.ori(cmp("slt", w, 6), cmp("eq", prv2, 0)),
                    {},
                    lambda _: twait(S["n"]),
                )
            else:
                Y = X + NX - 1 if isinstance(X, int) else add(X, NX - 1)
                IF(xeq(Y, KR), S, lambda S: start(nxt, S, gp, w))
                IF(
                    xeq(Y, KR),
                    S,
                    lambda S: load_x(S, True, 0, w),
                    lambda S: IF(
                        xeq(Y, 8),
                        S,
                        lambda S: load_x(S, True, 1, w),
                        lambda S: load_x(S, False, 0, w),
                    ),
                )

        gp = S["gp"]
        L = {k: S[k] for k in LKEYS}
        IF(cmp("eq", w, 7), L, w7, other if h else None)
        S.update(L)
        if not last:
            bsig()

    def pair(Av, j):
        B = Av[j >> 3]
        return ext(B, 2 * (j & 7)), ext(B, 2 * (j & 7) + 1)

    def fmax(a, b):
        return arith.maxnumf(a, b)

    def fabs(a):
        return mmath.absf(a)

    def fma(a, b, c):
        return mmath.fma(a, b, c)

    def cf(v):
        return arith.constant(f32, v)

    def xhalf(v):
        return rocdl.permlanex16(
            i32, v, v, c32(0x76543210), c32(-19088744), False, False
        )

    def epi16(Av):
        """16 rows x 128 columns -> 64 FP4 values and two scales per row (w13.hip epi16)"""
        hl = cmp("ne", lshr(lane, 4), 0)
        o = [None] * 32
        m = [cf(0.0), cf(0.0)]
        q = [[None, None], [None, None]]
        es = [None, None]
        sixth = float(__import__("numpy").float32(1.0 / 6.0))
        tiny = float(__import__("numpy").float32(1e-10))
        H = {}

        def scale(s, k):
            """stage k of the scale and FP4 conversion of half s (rows 16 s + 0..15 of the 32 values)"""
            if k == 0:
                H[s] = arith.bitcast(f32, xhalf(arith.bitcast(i32, m[s])))
            elif k == 1:
                H[s] = fmax(fmax(m[s], H[s]), cf(tiny))
            elif k == 2:
                H[s] = arith.mulf(H[s], cf(sixth))
            elif k == 3:
                H[s] = add(arith.bitcast(i32, H[s]), 0x7FFFFF)
            elif k == 4:
                rr = H[s]
                H[s] = arith.bitcast(f32, band(rr, 0x7F800000))
                es[s] = lshr(rr, 23)
            else:
                for i in range(2):
                    v8 = vector.from_elements(
                        v8f, o[16 * s + 8 * i : 16 * s + 8 * i + 8]
                    )
                    q[s][i] = rocdl.cvt_scalef32_pk8_fp4_f32(i32, v8, H[s])

        if exact:
            # value v = 16 s + j, g, u = pair(Av, v): the operations, operands and order of the serial form
            # a = fma(rcp(exp2(g c1) + 1), 2, -1), b = fma(rcp(exp2(u c2) + 1), 2, -1), o = ((a 100) rcp(exp2(g c3) + 1)) b and,
            # for odd v in increasing v, m[s] = max(m[s], max(|o[v - 1]|, |o[v]|)), emitted in the order of the EPI schedule
            c1 = float(__import__("numpy").float32(-2.0 * 1.4426950408889634 / 4.0))
            c2 = float(__import__("numpy").float32(-2.0 * 1.4426950408889634 / 25.0))
            c3 = float(__import__("numpy").float32(-1.4426950408889634))
            R = {}

            def op(n, v):
                g, u = pair(Av, v)
                if n[0] == "x":
                    R[n, v] = arith.mulf(
                        u if n == "x2" else g, cf({"x1": c1, "x2": c2, "x3": c3}[n])
                    )
                elif n[0] == "e":
                    R[n, v] = rocdl.exp2(f32, R["x" + n[1], v])
                elif n[0] == "s":
                    R[n, v] = arith.addf(R["e" + n[1], v], cf(1.0))
                elif n[0] == "r":
                    R[n, v] = rocdl.rcp(f32, R["s" + n[1], v])
                elif n in ("a", "b"):
                    R[n, v] = fma(R["r1" if n == "a" else "r2", v], cf(2.0), cf(-1.0))
                elif n == "p1":
                    R[n, v] = arith.mulf(R["a", v], cf(100.0))
                elif n == "p2":
                    R[n, v] = arith.mulf(R["p1", v], R["r3", v])
                elif n == "o":
                    o[v] = arith.mulf(R["p2", v], R["b", v])
                elif n == "m":
                    m[v >> 4] = fmax(m[v >> 4], fmax(fabs(o[v - 1]), fabs(o[v])))
                else:
                    scale(0, v)

            ev, mt = {}, []
            for v in range(32):
                for n, t in EPI.items():
                    if n != "m" or v & 1:
                        t = EPI_LAST.get(n, t) if v >= 30 else t
                        t = (
                            -99
                            if n[0] == "x" and v < EPI_PRE
                            else 12 * (v >> 1) + t[v & 1]
                        )
                        ev.setdefault(t, ([], []))[n[0] not in "er"].append((n, v))
                        mt += [t] if n == "m" else []
            assert (
                mt == sorted(set(mt)) and EPI_H0[0] > 0
            )  # m[s] updates in increasing v, the half 0 scale after the last one
            for k in range(6):
                ev.setdefault(mt[7] + EPI_H0[0] + k * EPI_H0[1], ([], []))[1].append(
                    ("h", k)
                )
            for t in sorted(ev):
                for n, v in ev[t][0]:
                    op(n, v)
                    sb()
                for n, v in ev[t][1]:
                    op(n, v)
                sb()
            for k in range(6):
                scale(1, k)
        else:
            k = vector.from_elements(v2f, [cf(0.25), cf(0.04)])
            r = [None] * 32
            t = [None] * 32
            for b in range(-1, 19):
                a0, c0, d0, e0 = 2 * b + 2, 2 * b - 2, 2 * b - 4, 2 * b - 6
                for i in range(6):
                    j = 2 * b + i // 3
                    if 0 <= b < 16:
                        if i % 3 == 0:
                            r[j] = vector.insert(
                                rocdl.tanh(f32, ext(r[j], 0)), r[j], [], [0]
                            )
                        elif i % 3 == 1:
                            r[j] = vector.insert(
                                rocdl.tanh(f32, ext(r[j], 1)), r[j], [], [1]
                            )
                        else:
                            t[j] = rocdl.tanh(f32, t[j])
                    sb()
                    if i < 2 and a0 < 32:
                        g, u = pair(Av, a0 + i)
                        r[a0 + i] = arith.mulf(vector.from_elements(v2f, [g, u]), k)
                    if i == 2 and a0 < 32:
                        t[a0] = arith.mulf(pair(Av, a0)[0], cf(0.5))
                        t[a0 + 1] = arith.mulf(pair(Av, a0 + 1)[0], cf(0.5))
                    if i == 3 and 0 <= c0 < 32:
                        o[c0] = arith.mulf(ext(r[c0], 0), ext(r[c0], 1))
                        o[c0 + 1] = arith.mulf(ext(r[c0 + 1], 0), ext(r[c0 + 1], 1))
                    if i == 4 and 0 <= c0 < 32:
                        t[c0] = fma(t[c0], cf(50.0), cf(50.0))
                        t[c0 + 1] = fma(t[c0 + 1], cf(50.0), cf(50.0))
                    if i == 5 and 0 <= d0 < 32:
                        o[d0] = arith.mulf(o[d0], t[d0])
                        o[d0 + 1] = arith.mulf(o[d0 + 1], t[d0 + 1])
                    sb()
                if e0 >= 0:
                    m[e0 >> 4] = fmax(m[e0 >> 4], fmax(fabs(o[e0]), fabs(o[e0 + 1])))
                sb()
            for s in range(2):
                for k in range(6):
                    scale(s, k)
        out = []
        for i in range(2):
            own = sel(hl, q[1][i], q[0][i])
            oth = xhalf(sel(hl, q[0][i], q[1][i]))
            lo = sel(hl, oth, own)
            hi = sel(hl, own, oth)
            out += [
                bor(band(lo, 0xFFFF), shl(hi, 16)),
                bor(lshr(lo, 16), band(hi, -65536)),
            ]
        return vec(i32, 4, out), sel(hl, es[1], es[0])

    poison = {
        "ga": llvm.mlir_poison(i64),
        "n": llvm.mlir_poison(i32),
        "nt": llvm.mlir_poison(i1),
        "g1": llvm.mlir_poison(v8i),
        "i0": llvm.mlir_poison(v4i),
        "i1": llvm.mlir_poison(v4i),
        "i2": llvm.mlir_poison(v4i),
        "i3": llvm.mlir_poison(v4i),
    }
    if mc:
        cb()
        cluster_signal_once_per_wg()
        cluster_wait()
        cb()
    cur0 = job_dyn(qr) if dyn else job(0)

    def main(_):
        S = dict(poison)
        S["gp"] = gi_of(cur0)
        start(cur0, S, S["gp"], w0)
        S["d"] = sel(cmp("eq", w, 7), 0, OX)

        def pro7(S):
            for _ in range(NW):
                load_w(S)

        def prox(S):
            for X in range(NX):
                load_x(S, X == 0, 0, w0)

        IF(cmp("eq", w, 7), S, pro7, prox)
        S.update(prv=z4, cur=cur0, njob=c32(0), cw=c32(0), cx=c32(OX))
        if dyn:
            S["inx"] = add(qr, 128)

        def job_body(S):
            nxt = job_dyn(S["inx"]) if dyn else job(add(S["njob"], 1))
            lead = arith.andi(cmp("eq", w0, 0), cmp("eq", lane, 0))
            if dyn:
                AT = {"v": c32(0)}

                def grab(AT):
                    AT["v"] = llvm.atomicrmw(
                        llvm.AtomicBinOp.add,
                        cntp(0),
                        c32(1),
                        llvm.AtomicOrdering.monotonic,
                        syncscope="agent",
                    )

                IF(lead, AT, grab)
            IF(
                cmp("eq", w, 7),
                {},
                lambda _: wait_t(NW - 1),
                lambda _: twait(mul(S["n"], 2)),
            )
            wait_ds(0)
            bsig()
            t = S["cur"]
            rows, t3 = ext(t, 2), ext(t, 3)
            two = cmp("ne", band(t3, 12), 0)
            cg = band(w, sel(two, 1, 3))
            p = lshr(w, sel(two, 1, 2))
            g16 = ashr(add(rows, 15), 4)
            q = sel(two, ashr(add(g16, 3), 2), ashr(add(g16, 1), 1))
            pq = mul(p, q)
            g0 = sel(cmp("slt", pq, g16), pq, g16)
            nrg = sel(cmp("slt", sub(g16, g0), q), sub(g16, g0), q)
            row0 = mul(g0, 16)
            l15 = band(lane, 15)
            vw = add(mul(cg, 8192), mul(lane, 16))
            vs = add(add(X_B, mul(cg, 1024)), mul(lane, 4))
            vx = add(mul(add(row0, l15), X_P), band(lane, 16))
            vxs = add(OXS, mul(add(row0, l15), S_P))
            for a in range(4 * RG):
                S[f"a{a}"] = llvm.mlir_poison(v16f)
            zero = vector.from_elements(v16f, [cf(0.0)] * 16)

            nrgl = [nrg]

            def products(S, aw, ax, as_, axs, h, first):
                nrgl[0] = opq(nrg, True, "=s,0")

                def run(S):
                    xv, xsc = [None] * RG, [None] * RG

                    def lx(i):
                        p_ = add(ax, h * 64 + i * 16 * X_P)
                        xv[i] = cat8(ld16(p_), ld16(add(p_, 32)))
                        xsc[i] = ld4(add(axs, h * 4 + i * 16 * S_P))

                    def lw(b):
                        p_ = add(aw, b * 2048)
                        return cat16(
                            cat8(ld16(p_), ld16(add(p_, 512))),
                            cat8(ld16(add(p_, 1024)), ld16(add(p_, 1536))),
                        )

                    lx(0)
                    s = [ld4(add(as_, h * 128 + b * 256)) for b in range(4)]
                    wb = [lw(0), lw(1)]
                    lx(1)
                    wb += [lw(2), lw(3)]
                    lx(2)
                    sb()

                    def group(i, S):
                        if i and i + 2 < RG:
                            if guard:
                                XV = {
                                    "v": (
                                        xv[i + 2]
                                        if xv[i + 2] is not None
                                        else llvm.mlir_poison(V(8, i32))
                                    ),
                                    "s": llvm.mlir_poison(i32),
                                }

                                def gl(XV, i=i):
                                    lx(i + 2)
                                    XV["v"], XV["s"] = xv[i + 2], xsc[i + 2]

                                IF(cmp("sgt", nrgl[0], i + 2), XV, gl)
                                xv[i + 2], xsc[i + 2] = XV["v"], XV["s"]
                            else:
                                lx(i + 2)
                        for b in range(4):
                            c = zero if first and h == 0 else S[f"a{4 * i + b}"]
                            S[f"a{4 * i + b}"] = rocdl.wmma_scale_f32_32x16x128_f4(
                                v16f, wb[b], xv[i], c, s[b], xsc[i]
                            )
                        sb()
                        if i + 1 < RG:
                            IF(cmp("sgt", nrgl[0], i + 1), S, lambda S: group(i + 1, S))

                    group(0, S)
                    wait_ds(0)

                if part & 1:

                    def one_read(_):
                        v = arith.xori(
                            arith.xori(ld4(aw), ld4(ax)), arith.xori(ld4(as_), ld4(axs))
                        )
                        llvm.inline_asm(None, [v], "", "v", has_side_effects=True)

                    IF(cmp("ne", nrgl[0], 0), {}, one_read)
                    return
                A_ = {k: S[k] for k in S if k[0] == "a" and k[1:].isdigit()}
                IF(cmp("ne", nrgl[0], 0), A_, run)
                S.update(A_)

            def rnd(X, first, S):
                as_ = add(vs, S["cx"])
                ax = add(vx, S["cx"])
                xo = (
                    X * 8 + (TR * S_P - 48 if X >= 8 else 0)
                    if isinstance(X, int)
                    else add(mul(X, 8), sel(cmp("sge", X, 8), TR * S_P - 48, 0))
                )
                axs = opq(add(vxs, xo))
                for h in range(2):
                    step(X, h, first, False, S, nxt)
                    aw = add(vw, S["cw"])
                    ncw = add(S["cw"], W_B)
                    S["cw"] = sel(cmp("eq", ncw, OX), 0, ncw)
                    products(S, aw, ax, as_, axs, h, first)
                ncx = add(S["cx"], XR_B)
                S["cx"] = sel(cmp("eq", ncx, OXS), OX, ncx)

            rnd(0, True, S)
            if dyn:
                IF(
                    lead,
                    {},
                    lambda _: llvm.store(
                        AT["v"],
                        lds_ptr(add(O_NX, mul(band(S["njob"], 1), 4))),
                        alignment=4,
                    ),
                )

            def newgp(S):
                S["gp"] = gi_of(nxt)

            IF(cmp("ne", ext(nxt, 2), 0), S, newgp)
            FOR(1, KR - 2, S, lambda X, S: rnd(X, False, S))
            rnd(KR - 2, False, S)
            rnd(KR - 1, False, S)
            step(KR, 0, False, False, S, nxt)
            step(KR, 1, False, True, S, nxt)
            r2 = llvm.inline_asm(
                llvm.StructType.get_literal([i32, i32]),
                [
                    add(
                        add(add(OY, mul(add(row0, l15), X_P)), mul(cg, 32)),
                        band(lane, 16),
                    ),
                    add(
                        add(add(OYS, mul(add(row0, l15), 16)), mul(cg, 2)),
                        lshr(lane, 4),
                    ),
                ],
                "",
                "=v,=v,0,1",
                has_side_effects=True,
            )
            oy, os_ = llvm.extractvalue(i32, r2, [0]), llvm.extractvalue(i32, r2, [1])

            def epi(i, _):
                out, esc = epi16([S[f"a{4 * i + b}"] for b in range(4)])
                st16(add(oy, i * 16 * X_P), out)
                st8(add(os_, i * 16 * 16), esc)
                if i + 1 < RG:
                    IF(cmp("sgt", nrg, i + 1), {}, lambda _: epi(i + 1, None))

            if part & 4:
                if not part & 1:
                    tt = cf(0.0)
                    for a_ in range(4 * RG):
                        for z in range(16):
                            tt = arith.addf(tt, ext(S[f"a{a_}"], z))
                    llvm.store(tt, lds_ptr(oy), alignment=4)
            else:
                IF(cmp("sgt", nrg, 0), {}, lambda _: epi(0, None))
            for a in range(4 * RG):
                del S[f"a{a}"]
            S["prv"] = S["cur"]
            S["cur"] = nxt
            if dyn:
                S["inx"] = rocdl.readfirstlane(
                    i32, ld4(add(O_NX, mul(band(S["njob"], 1), 4)))
                )
            S["njob"] = add(S["njob"], 1)
            return cmp("ne", ext(nxt, 2), 0)

        DO_WHILE(S, job_body)
        wait_ds(0)
        bsig()
        bwait()
        IF(cmp("eq", w, 6), {}, lambda _: store_out(S["prv"]))
        llvm.inline_asm(
            None, [], "s_wait_tensorcnt 0", "~{memory}", has_side_effects=True
        )

    IF(cmp("ne", ext(cur0, 2), 0), {}, main)
    if mc:
        # every wave of both members: own tensor and LDS operations done, workgroup barrier closed, then the final meet
        llvm.inline_asm(
            None, [], "s_wait_tensorcnt 0", "~{memory}", has_side_effects=True
        )
        wait_ds(0)
        bsig()
        bwait()
        cluster_signal_once_per_wg()
        cluster_wait()
        cb()


def build(
    exact=True,
    part=0,
    xplain=False,
    dyn=False,
    mc=False,
    xcp=0,
    wcp=0,
    guard=False,
    mca=0,
    mask=True,
):
    assert mca in (0, 1, 2, 4, 8) and (mc or not mca) and (mc or mask)
    name = (
        ("k_w13_fly" if exact else "k_w13_fly_tanh")
        + (f"_p{part}" if part else "")
        + ("_xp" if xplain else "")
        + ("_dyn" if dyn else "")
        + ("_mc" if mc else "")
        + (f"_a{mca}" if mca else "")
        + ("" if mask else "_m0")
    )
    name += (
        (f"_x{xcp}" if xcp else "")
        + (f"_w{wcp}" if wcp else "")
        + ("_g" if guard else "")
    )
    nb = LDS_B + (16 if dyn else 0)

    if dyn:

        @flyc.kernel(name=name)
        def k_w13(
            x: fx.Pointer,
            xs: fx.Pointer,
            w: fx.Pointer,
            ws: fx.Pointer,
            gi: fx.Pointer,
            jobs: fx.Pointer,
            y: fx.Pointer,
            ys: fx.Pointer,
            n_jobs: fx.Int32,
            M: fx.Int32,
            n_wg: fx.Int32,
            sx: fx.Int32,
            sxs: fx.Int32,
            dbg: fx.Pointer,
            cnt: fx.Pointer,
        ):
            shared = fx.SharedAllocator(static=True).allocate(nb, alignment=256)
            lds = fx.as_ir_value(
                fx.Int32(fx.ptrtoint(object.__getattribute__(shared, "_ptr")))
            )
            body(lds, exact, part, xplain, dyn)

        @flyc.jit
        def launch(
            x: fx.Pointer,
            xs: fx.Pointer,
            w: fx.Pointer,
            ws: fx.Pointer,
            gi: fx.Pointer,
            jobs: fx.Pointer,
            y: fx.Pointer,
            ys: fx.Pointer,
            n_jobs: fx.Int32,
            M: fx.Int32,
            n_wg: fx.Int32,
            sx: fx.Int32,
            sxs: fx.Int32,
            dbg: fx.Pointer,
            cnt: fx.Pointer,
            stream: fx.Stream,
        ):
            k_w13(
                x, xs, w, ws, gi, jobs, y, ys, n_jobs, M, n_wg, sx, sxs, dbg, cnt
            ).launch(
                grid=(n_wg, 1, 1),
                block=(arith.constant(ir.IndexType.get(), 256), 1, 1),
                stream=stream,
            )

    elif mc:

        @flyc.kernel(name=name)
        def k_w13(
            x: fx.Pointer,
            xs: fx.Pointer,
            w: fx.Pointer,
            ws: fx.Pointer,
            gi: fx.Pointer,
            jobs: fx.Pointer,
            y: fx.Pointer,
            ys: fx.Pointer,
            n_jobs: fx.Int32,
            M: fx.Int32,
            n_wg: fx.Int32,
            sx: fx.Int32,
            sxs: fx.Int32,
            dbg: fx.Pointer,
        ):
            shared = fx.SharedAllocator(static=True).allocate(nb, alignment=256)
            lds = fx.as_ir_value(
                fx.Int32(fx.ptrtoint(object.__getattribute__(shared, "_ptr")))
            )
            body(lds, exact, part, xplain, dyn, mc, mca=mca, mask=mask)

        @flyc.jit
        def launch(
            x: fx.Pointer,
            xs: fx.Pointer,
            w: fx.Pointer,
            ws: fx.Pointer,
            gi: fx.Pointer,
            jobs: fx.Pointer,
            y: fx.Pointer,
            ys: fx.Pointer,
            n_jobs: fx.Int32,
            M: fx.Int32,
            n_wg: fx.Int32,
            sx: fx.Int32,
            sxs: fx.Int32,
            dbg: fx.Pointer,
            stream: fx.Stream,
        ):
            k_w13(
                x,
                xs,
                w,
                ws,
                gi,
                jobs,
                y,
                ys,
                n_jobs,
                M,
                n_wg,
                sx,
                sxs,
                dbg,
                value_attrs={"rocdl.cluster_dims": "2,1,1"},
            ).launch(
                grid=(n_wg, 1, 1),
                block=(arith.constant(ir.IndexType.get(), 256), 1, 1),
                stream=stream,
                cluster=(2, 1, 1),
            )

    else:

        @flyc.kernel(name=name)
        def k_w13(
            x: fx.Pointer,
            xs: fx.Pointer,
            w: fx.Pointer,
            ws: fx.Pointer,
            gi: fx.Pointer,
            jobs: fx.Pointer,
            y: fx.Pointer,
            ys: fx.Pointer,
            n_jobs: fx.Int32,
            M: fx.Int32,
            n_wg: fx.Int32,
            sx: fx.Int32,
            sxs: fx.Int32,
            dbg: fx.Pointer,
        ):
            shared = fx.SharedAllocator(static=True).allocate(nb, alignment=256)
            lds = fx.as_ir_value(
                fx.Int32(fx.ptrtoint(object.__getattribute__(shared, "_ptr")))
            )
            body(lds, exact, part, xplain, dyn, False, xcp, wcp, guard)

        @flyc.jit
        def launch(
            x: fx.Pointer,
            xs: fx.Pointer,
            w: fx.Pointer,
            ws: fx.Pointer,
            gi: fx.Pointer,
            jobs: fx.Pointer,
            y: fx.Pointer,
            ys: fx.Pointer,
            n_jobs: fx.Int32,
            M: fx.Int32,
            n_wg: fx.Int32,
            sx: fx.Int32,
            sxs: fx.Int32,
            dbg: fx.Pointer,
            stream: fx.Stream,
        ):
            k_w13(x, xs, w, ws, gi, jobs, y, ys, n_jobs, M, n_wg, sx, sxs, dbg).launch(
                grid=(n_wg, 1, 1),
                block=(arith.constant(ir.IndexType.get(), 256), 1, 1),
                stream=stream,
            )

    launch.compile_hints["waves_per_eu"] = (2, 2)
    launch.compile_hints["llvm_options"] = {"vectorize-slp": False}
    return launch


def compile_args(dyn=False):
    P = lambda: flyc.from_c_void_p(fx.Uint8, 0)
    return (
        [P(), P(), P(), P(), P(), P(), P(), P(), 1, 1, 256, 1792, 24, P()]
        + ([P()] if dyn else [])
        + [fx.Stream(0)]
    )


if __name__ == "__main__":
    import sys

    exact = "tanh" not in sys.argv[1:]
    dyn = "dyn" in sys.argv[1:]
    mc = "mc" in sys.argv[1:]
    mca = int(next((v[3:] for v in sys.argv[1:] if v.startswith("mca")), 0))
    part = int(next((v[4:] for v in sys.argv[1:] if v.startswith("part")), 0))
    mask = "nomask" not in sys.argv[1:]
    flyc.compile(
        build(exact, part=part, dyn=dyn, mc=mc or mca > 0, mca=mca, mask=mask),
        *compile_args(dyn),
        compile_only=True,
    )
    print(
        "compiled w13 (exact={}); dump dir: {}".format(
            exact, os.environ.get("FLYDSL_DUMP_DIR")
        )
    )
