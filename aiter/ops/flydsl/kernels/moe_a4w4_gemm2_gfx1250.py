"""W2 (second MoE GEMM: FP4 x FP4, times the gate of the row, BF16 out) for gfx1250 in FlyDSL 0.5.4: a 1:1 port of moe/hip/w2.hip (PART 0, FIFO=1).
One 8-wave workgroup per CU, persistent job list (expert, first row, rows <= 192, column chunk 0..6 of 512), K = 768 in 6 steps of 128, one LDS slot per
step (weights 32 KB + scales 2 KB); the last 3 slots are lent to the output. Output: BF16 rows into LDS pieces, tensor stores from there.
Tensor operations of a wave are numbered (nq); waiting for number s = at most nq - s open (loads and stores complete in one order, FIFO=1).
Every device branch is an explicit scf op; Python loops and ifs run at trace time (HIP #pragma unroll / if constexpr / template recursion).
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, llvm, vector
from flydsl.expr import rocdl
from flydsl.expr.typing import T

from .gemm_common_gfx1250 import prefetch_kernel_code
from .moe_a4w4_gemm1_gfx1250 import (
    DO_WHILE,
    IF,
    V,
    add,
    band,
    bsig,
    bwait,
    c32,
    c64,
    cat8,
    cat16,
    cb,
    cmp,
    ext,
    ld4,
    ld16,
    lds_ptr,
    lshr,
    mul,
    opq,
    sb,
    sel,
    shl,
    st16,
    sub,
    vec,
    wait_ds,
    wait_t,
)

KS, RG, NC = 6, 6, 7
TR = 2 * RG * 16
W_B = 32 * 1024
S_B = W_B + 16 * 128
P = 144
X_B = TR * P
XS_B = TR * 24 + 128
G_B = (
    TR * 8 + 128
)  # gates: word 1 of the 8-byte [gather, gate] records of the job's rows
PC = 16 * 272
HP = PC // 2
E_B = HP + 128
XF = 96
OX = KS * S_B
OXS = OX + 3 * X_B
OG = OXS + 2 * XS_B
OC = OG + 2 * G_B
LDS_B = OC + 8 * E_B
YP = 3584 * 2
ARG = {
    "x": 0,
    "xs": 8,
    "w": 16,
    "ws": 24,
    "g": 32,
    "jobs": 40,
    "y": 48,
    "n_jobs": 56,
    "n_wg": 60,
    "dbg": 64,
}
SQ = [[0, 1, 2, 3, 4, 2, 3, 4, 0, 1, 2, 3], [5, 6, 0, 1, 2, 3, 4, 2, 3, 4, 0, 1]]


def one(v, i):
    return SQ[v][2 * i + 1] == SQ[v][2 * i] + 1 and SQ[v][2 * i] not in (1, 3, 4)


def ops(v, i):
    return sum(1 if one(v, g) else 2 for g in range(i))


def before(v, h):
    for p in range(h - 1, -1, -1):
        if SQ[v][p] == SQ[v][h]:
            return ops(v, p // 2) + (0 if one(v, p // 2) else p & 1)
    return -1


def need(v, i):
    return max(before(v, 2 * i), before(v, 2 * i + 1))


def split(v, i):
    return before(v, 2 * i) < 0 and before(v, 2 * i + 1) >= 0


def awaited(v, i):
    return before(v, 2 * i + 1) if split(v, i) else need(v, i)


def known(v, i):
    return any(awaited(v, g) >= awaited(v, i) for g in range(i)) or awaited(v, i) < 0


def slot(v, h):
    return 0 if SQ[v][h] == 4 else 3 if SQ[v][h] > 4 else 4 + SQ[v][h] // 2


def body(lds, dyn_tail):
    D = KS - 3
    i8, i32, i64, f32 = T.i8, T.i32, T.i64, T.f32
    v4i, v2f, v16f = V(4, i32), V(2, f32), V(16, f32)
    v2bf = V(2, ir.BF16Type.get())
    p4 = llvm.PointerType.get(address_space=4)
    p1 = llvm.PointerType.get(address_space=1)
    llvm.inline_asm(None, [lds], "", "s", has_side_effects=True)
    tid = fx.as_ir_value(fx.Int32(fx.thread_idx.x))
    bid = fx.as_ir_value(fx.Int32(fx.block_idx.x))
    w = rocdl.readfirstlane(i32, lshr(tid, 5))
    lane = band(tid, 31)
    cg = band(w, 3)
    hf = lshr(w, 2)

    def K(name, ty=None):
        """a field of the argument block (HIP a.field: an invariant load from the kernarg segment)"""
        kp = llvm.call_intrinsic(p4, "llvm.amdgcn.kernarg.segment.ptr", [], [], [])
        ty = ty or (i32 if ARG[name] in (56, 60) else i64)
        return llvm.load(
            ty,
            llvm.getelementptr(p4, kp, [], [ARG[name]], i8, 0),
            alignment=4 if ty == i32 else 8,
            invariant=True,
        )

    def gaddr(a):
        return arith.ori(arith.andi(a, c64(0x01FFFFFFFFFFFFFF)), c64(-(1 << 63)))

    def zx(v):
        return arith.extui(i64, v)

    def unit_pos(ix):
        """plain list position ix -> (q, u), the raw entry is ix - q + u (unit_pos of GEMM1)"""
        q = band(ix, 255)
        r = band(q, 127)
        u = add(
            mul(lshr(r, 2), 8),
            sel(
                cmp("eq", lshr(q, 7), 0),
                sel(cmp("eq", band(r, 3), 0), 0, add(band(r, 3), 4)),
                add(band(r, 3), 1),
            ),
        )
        return q, u

    z4 = vec(i32, 4, [0] * 4)
    z8 = vec(i32, 8, [0] * 8)

    def tload(d, src, pad, rowb, rows, stride):
        ga = gaddr(src)
        g0 = vec(
            i32,
            4,
            [1, d, arith.trunci(i32, ga), arith.trunci(i32, arith.shrui(ga, c64(32)))],
        )
        g1 = vec(
            i32,
            8,
            [
                pad,
                shl(rowb, 16),
                shl(rows, 16),
                shl(rowb, 16),
                rows,
                stride,
                1 << 16,
                0,
            ],
        )
        # one piece of code: a context save can drop a tensor load that has no v_nop directly behind it
        sb()
        llvm.inline_asm(
            None,
            [g0, g1],
            "s_wait_tensorcnt 10\n\ttensor_load_to_lds $0, $1\n\tv_nop",
            "s,s,~{memory}",
            has_side_effects=True,
        )
        sb()

    def tstore(d, ga, rows):
        g0 = vec(
            i32,
            4,
            [1, d, arith.trunci(i32, ga), arith.trunci(i32, arith.shrui(ga, c64(32)))],
        )
        g1 = vec(i32, 8, [0, 256 << 16, shl(rows, 16), 272 << 16, rows, YP, 1 << 16, 0])
        rocdl.tensor_store_from_lds(g0, g1, z4, z4, z8, cache_policy=0)

    def job(r):
        p = add(bid, mul(r, K("n_wg")))
        J = {"t": z4}

        def ld(J):
            J["t"] = llvm.load(
                v4i,
                llvm.getelementptr(p4, K("jobs", p4), [p], [-2147483648], v4i, 0),
                alignment=16,
                invariant=True,
            )

        IF(cmp("slt", p, K("n_jobs")), J, ld)
        return J["t"]

    def tw(n):
        """at most n tensor operations of this wave stay open (n = 7: 6, above 8: 8)"""
        IF(
            cmp("slt", n, 4),
            {},
            lambda _: IF(
                cmp("slt", n, 2),
                {},
                lambda _: IF(
                    cmp("slt", n, 1), {}, lambda _: wait_t(0), lambda _: wait_t(1)
                ),
                lambda _: IF(
                    cmp("slt", n, 3), {}, lambda _: wait_t(2), lambda _: wait_t(3)
                ),
            ),
            lambda _: IF(
                cmp("slt", n, 6),
                {},
                lambda _: IF(
                    cmp("slt", n, 5), {}, lambda _: wait_t(4), lambda _: wait_t(5)
                ),
                lambda _: IF(
                    cmp("slt", n, 8), {}, lambda _: wait_t(6), lambda _: wait_t(8)
                ),
            ),
        )

    def seen(n, S):
        """at most n operations are open"""
        v = sub(S["nq"], n)
        S["dn"] = sel(cmp("sgt", v, S["dn"]), v, S["dn"])

    def wq(s, S):
        def go(S):
            n = sub(S["nq"], s)
            tw(n)
            seen(n, S)

        IF(cmp("sgt", s, S["dn"]), S, go)

    def load_w(t, k, S, nz=False):
        """slot k: weights and their scales; nz: t is known to be a job (no test, and no two scf.if on one condition in a row)"""

        def go(S):
            own = opq(add(mul(cg, 2), hf), True, "=s,0")
            W0 = opq(K("w"), True, "=s,0")
            S0 = opq(K("ws"), True, "=s,0")
            e, c = ext(t, 0), ext(t, 3)
            pw = arith.addi(
                arith.addi(
                    arith.addi(W0, arith.muli(zx(e), c64(1376256))), zx(mul(c, 196608))
                ),
                c64(k * 1024),
            )
            ps = arith.addi(
                arith.addi(arith.addi(S0, zx(mul(e, 86016))), zx(mul(c, 12288))),
                c64(k * 128),
            )
            if k >= D:
                tload(
                    add(k * S_B, mul(own, PC)),
                    arith.addi(pw, zx(mul(own, 24576))),
                    0,
                    1024,
                    4,
                    6144,
                )
                tload(
                    add(k * S_B + 4096, mul(own, PC)),
                    arith.addi(ps, zx(mul(own, 1536))),
                    0,
                    128,
                    2,
                    768,
                )
                S["nq"] = add(S["nq"], 2)
            else:

                def w7(S):
                    tload(k * S_B, pw, 0, 1024, 32, 6144)
                    S["nq"] = add(S["nq"], 1)

                def w6(S):
                    tload(k * S_B + W_B, ps, 0, 128, 16, 768)
                    S["nq"] = add(S["nq"], 1)

                IF(cmp("eq", w, 7), S, w7, lambda S: IF(cmp("eq", w, 6), S, w6))
            if k >= D:
                S[f"q{k}"] = S["nq"]
            else:
                IF(cmp("sgt", w, 5), S, lambda S: S.__setitem__(f"q{k}", S["nq"]))

        if nz:
            go(S)
        else:
            IF(cmp("ne", ext(t, 2), 0), S, go)

    def load_x(t, X, S):
        tload(
            OX + X * X_B,
            arith.addi(
                arith.addi(K("x"), arith.muli(zx(ext(t, 1)), c64(384))), c64(X * 128)
            ),
            (1 << 20) | (4 << 22) | (3 << 25),
            128,
            ext(t, 2),
            384,
        )
        S["nq"] = add(S["nq"], 1)
        S[f"q{X}"] = S["nq"]

    def load_info(t, js, S):
        """x scales and gates of job t: whole 128-byte lines, from the line in which the first row starts"""
        p = arith.addi(K("xs"), arith.muli(zx(ext(t, 1)), c64(24)))
        u = arith.addi(K("g"), arith.muli(zx(ext(t, 1)), c64(8)))
        tload(
            add(OXS, mul(js, XS_B)),
            arith.andi(p, c64(~127)),
            0,
            band(
                add(
                    add(mul(ext(t, 2), 24), arith.trunci(i32, arith.andi(p, c64(127)))),
                    127,
                ),
                ~127,
            ),
            1,
            0,
        )
        tload(
            add(OG, mul(js, G_B)),
            arith.andi(u, c64(~127)),
            0,
            band(
                add(
                    add(mul(ext(t, 2), 8), arith.trunci(i32, arith.andi(u, c64(127)))),
                    127,
                ),
                ~127,
            ),
            1,
            0,
        )
        S["nq"] = add(S["nq"], 2)
        S["q0"] = S["nq"]

    def used(k, S):
        """my output needs my part of slot k"""
        return arith.andi(
            cmp("eq", S["shrt"], 0),
            cmp("sgt", S["nrg"], 3 if k == 3 else k - 4),
        )

    def late(k, S, t):
        def go(S):
            wq(S[f"qs{k - 3}"], S)
            load_w(t, k, S)
            S[f"lt{k - 3}"] = c32(0)

        IF(cmp("ne", S[f"lt{k - 3}"], 0), S, go)

    def step(k, S, give=None):
        """step k: wait for the others, load the next job into what they released, wait for my loads of step k + 1, signal"""
        bwait()
        if give:
            give()
        nxt = S["nxt"]

        def nx_loads(S):
            if k > 1:
                if k - 2 < D:
                    load_w(nxt, k - 2, S)
                else:
                    IF(
                        arith.xori(
                            used(k - 2, S),
                            arith.constant(ir.IntegerType.get_signless(1), 1),
                        ),
                        S,
                        lambda S: load_w(nxt, k - 2, S),
                    )
            if k in (3, 5):
                IF(
                    arith.andi(cmp("eq", w, 5), cmp("ne", S["mx"], 0)),
                    S,
                    lambda S: load_x(nxt, (k - 3) >> 1, S),
                )
            if k == 0:
                IF(
                    cmp("eq", w, 4),
                    S,
                    lambda S: load_info(nxt, band(add(S["njob"], 1), 1), S),
                )

        IF(cmp("ne", ext(nxt, 2), 0), S, nx_loads)
        if k == 0:
            IF(
                arith.andi(cmp("eq", w, 5), cmp("ne", S["nx"], 0)),
                S,
                lambda S: load_x(S["cur"], 2, S),
            )
        if k < KS - 1:
            if k + 1 >= D:
                wq(S[f"q{k + 1}"], S)
            else:
                IF(cmp("sgt", w, 5), S, lambda S: wq(S[f"q{k + 1}"], S))
            if k & 1:
                IF(cmp("eq", w, 5), S, lambda S: wq(S[f"q{(k + 1) >> 1}"], S))
        if k == 2:
            wq(S["qe"], S)
        if k < KS + 1:
            bsig()

    def bf2(a, b):
        return llvm.bitcast(i32, arith.truncf(v2bf, vector.from_elements(v2f, [a, b])))

    def readback(p):
        a = opq(add(p, 7 * 32), True, "=v,0,~{memory}")
        return ld4(a)

    def use(x):
        llvm.inline_asm(None, [x], "", "v", has_side_effects=True)

    poison_keys = [
        "nq",
        "dn",
        "q0",
        "q1",
        "q2",
        "q3",
        "q4",
        "q5",
        "qs0",
        "qs1",
        "qs2",
        "qe",
        "lt0",
        "lt1",
        "lt2",
        "nx",
        "mx",
        "nrg",
        "shrt",
    ]
    cur0 = job(0)
    nxt0 = job(1)

    def main(_):
        S = {k: c32(0) for k in poison_keys}
        S["cur"], S["nxt"] = cur0, nxt0
        for k in range(KS):
            load_w(cur0, k, S, nz=True)

        def w5(S):
            for X in range(3):
                load_x(cur0, X, S)

        IF(
            cmp("eq", w, 5),
            S,
            w5,
            lambda S: IF(cmp("eq", w, 4), S, lambda S: load_info(cur0, c32(0), S)),
        )
        # the whole code into the instruction cache, behind the first loads (a kernel before this one evicted it)
        prefetch_kernel_code(8)
        # job entries are asked for one job ahead with vector loads; behind the list the last entry is read (rows 0)
        jb = opq(K("jobs"), False, "=v,0")
        jl = opq(K("n_jobs"), False, "=v,0")
        S["jp"] = opq(add(bid, 512), False, "=v,0")
        # the router writes the job count into word 0 of the last entry (plain position n_jobs - 1 = raw entry n_jobs - 4)
        j2n = llvm.load(
            i32,
            llvm.getelementptr(
                p4, K("jobs", p4), [sub(K("n_jobs"), 4)], [-2147483648], v4i, 0
            ),
            alignment=16,
            invariant=True,
        )
        r_stat = sub(lshr(add(j2n, 255), 8), dyn_tail)
        r_stat = sel(cmp("sgt", r_stat, 2), r_stat, 2)
        cut = mul(r_stat, 256)
        S["njob"] = c32(0)

        def job_body(S):
            cur, nxt = S["cur"], S["nxt"]
            ji = sel(cmp("slt", S["jp"], jl), S["jp"], sub(jl, 4))
            J = {}

            def ask(ji):
                a = arith.addi(jb, arith.muli(zx(ji), c64(16)))
                return llvm.load(v4i, llvm.inttoptr(p1, a), alignment=16)

            dyn_on = cmp("sge", add(S["njob"], 2), r_stat)
            B = {"off": c32(0)}

            def book(B):
                # lane 0 of wave 0 books the index of job njob + 2 and does not wait. The address is in a vector register,
                # else LLVM reads the result back at once
                a = opq(arith.addi(K("dbg", i64), c64(4)), False, "=v,0")
                B["off"] = llvm.atomicrmw(
                    llvm.AtomicBinOp.add,
                    llvm.inttoptr(p1, a),
                    c32(1),
                    llvm.AtomicOrdering.monotonic,
                    syncscope="agent",
                    alignment=4,
                )

            IF(arith.andi(cmp("eq", tid, 0), dyn_on), B, book)
            S["jp"] = add(S["jp"], 256)

            def give():
                # step 3, between barrier wait and signal: the index to LDS, all waves read it in step 4
                IF(
                    arith.andi(cmp("eq", tid, 0), dyn_on),
                    {},
                    lambda _: (
                        llvm.store(add(cut, B["off"]), lds_ptr(LDS_B), alignment=4),
                        wait_ds(0),
                    ),
                )

            S["mx"] = arith.extui(
                i32,
                arith.andi(
                    cmp("ne", ext(nxt, 2), 0),
                    arith.ori(
                        cmp("ne", ext(nxt, 1), ext(cur, 1)),
                        cmp("ne", ext(nxt, 2), ext(cur, 2)),
                    ),
                ),
            )
            IF(cmp("sgt", w, 3), S, lambda S: wq(S["q0"], S))
            bsig()
            t = cur
            rows = ext(t, 2)
            g16 = lshr(add(rows, 15), 4)
            lo = lshr(add(g16, 1), 1)
            hfb = cmp("ne", hf, 0)
            row0 = sel(hfb, mul(lo, 16), 0)
            js = band(S["njob"], 1)
            nrg = sel(hfb, sub(g16, lo), lo)
            S["nrg"] = nrg
            left = sel(
                cmp("slt", sub(rows, row0), mul(nrg, 16)), sub(rows, row0), mul(nrg, 16)
            )
            S["shrt"] = arith.extui(
                i32, arith.andi(cmp("sle", rows, 48), cmp("sle", ext(nxt, 2), XF))
            )
            ln = opq(lane, True)
            l15 = band(ln, 15)
            vw = add(mul(cg, 8192), mul(ln, 16))
            vs = add(add(W_B, mul(cg, 512)), mul(ln, 4))
            vx = add(add(OX, mul(add(row0, l15), P)), band(ln, 16))
            xs_lo = arith.trunci(
                i32,
                arith.andi(
                    arith.addi(K("xs"), arith.muli(zx(ext(t, 1)), c64(24))), c64(127)
                ),
            )
            vxs = add(add(add(OXS, mul(js, XS_B)), xs_lo), mul(add(row0, l15), 24))
            acc = {f"a{a}": llvm.mlir_poison(v16f) for a in range(4 * RG)}
            zero = vector.from_elements(v16f, [arith.constant(f32, 0.0)] * 16)

            def rnd(X, first):
                ax = add(vx, X * X_B)
                axs = opq(add(vxs, X * 8))
                for h in range(2):
                    k = 2 * X + h
                    step(k, S, give if k == 3 else None)
                    if k == 4:
                        ix = rocdl.readfirstlane(i32, ld4(LDS_B))
                        q, u = unit_pos(ix)
                        ix = sel(cmp("ult", ix, j2n), add(sub(ix, q), u), sub(jl, 4))
                        J["v"] = ask(opq(sel(dyn_on, ix, ji), False, "=v,0"))
                    le = k >= D
                    aw = opq(
                        add(vw, k * S_B)
                        if not le
                        else add(add(vw, k * S_B), mul(cg, 512))
                    )
                    as_ = opq(
                        add(vs, k * S_B)
                        if not le
                        else add(
                            add(vs, k * S_B), add(mul(cg, 2 * PC - 512), 4096 - W_B)
                        )
                    )

                    nrg_l = opq(nrg, True, "=s,0")

                    def run(SA, h=h, k=k, le=le, aw=aw, as_=as_, nrg_l=nrg_l):
                        xv, xsc = [None] * RG, [None] * RG

                        def lx(i):
                            p_ = add(ax, h * 64 + i * 16 * P)
                            xv[i] = cat8(ld16(p_), ld16(add(p_, 32)))
                            xsc[i] = ld4(add(axs, h * 4 + i * 16 * 24))

                        def lw(b):
                            p_ = add(aw, b * 2048 + ((b >> 1) * 256 if le else 0))
                            return cat16(
                                cat8(ld16(p_), ld16(add(p_, 512))),
                                cat8(ld16(add(p_, 1024)), ld16(add(p_, 1536))),
                            )

                        lx(0)
                        s = [
                            ld4(
                                add(
                                    as_,
                                    (b >> 1) * PC + (b & 1) * 128 if le else b * 128,
                                )
                            )
                            for b in range(4)
                        ]
                        wb = [lw(0), lw(1)]
                        lx(1)
                        wb += [lw(2), lw(3)]
                        lx(2)
                        sb()

                        def group(i, SA):
                            if i and i + 2 < RG:
                                lx(i + 2)
                            for b in range(4):
                                c = zero if first and h == 0 else SA[f"a{4 * i + b}"]
                                SA[f"a{4 * i + b}"] = rocdl.wmma_scale_f32_32x16x128_f4(
                                    v16f, wb[b], xv[i], c, s[b], xsc[i]
                                )
                            sb()
                            if k == 1 and i == 2:
                                late(5, SA, cur)
                            if i + 1 < RG:
                                IF(
                                    cmp("sgt", nrg_l, i + 1),
                                    SA,
                                    lambda SA: group(i + 1, SA),
                                )

                        group(0, SA)
                        wait_ds(0)

                    SA = dict(acc)
                    SA.update(S)
                    IF(cmp("ne", nrg_l, 0), SA, run)
                    for kk in acc:
                        acc[kk] = SA[kk]
                    for kk in S:
                        S[kk] = SA[kk]
                    if k == 0:
                        late(3, S, cur)
                        late(4, S, cur)
                    if k == 1:
                        late(5, S, cur)

            rnd(0, True)
            rnd(1, False)
            rnd(2, False)
            gp = add(
                add(
                    add(OG, mul(js, G_B)),
                    arith.trunci(
                        i32,
                        arith.andi(
                            arith.addi(K("g"), arith.muli(zx(ext(t, 1)), c64(8))),
                            c64(127),
                        ),
                    ),
                ),
                add(mul(add(row0, l15), 8), 4),
            )
            gt = [arith.bitcast(f32, ld4(add(gp, i * 128))) for i in range(RG)]
            step(KS, S)

            def last(S):
                step(KS + 1, S)

            ll = opq(lane, True)
            vv = opq(w, True, "=s,0")
            y0 = opq(K("y"), True, "=s,0")
            yw = arith.addi(
                arith.addi(
                    arith.addi(y0, arith.muli(zx(add(ext(t, 1), row0)), c64(YP))),
                    arith.extsi(i64, mul(ext(t, 3), 1024)),
                ),
                arith.extsi(i64, mul(band(vv, 3), 256)),
            )
            pt = mul(add(mul(band(vv, 3), 2), lshr(vv, 2)), PC)
            x0 = add(sel(hfb, mul(lo, 4), 0), band(vv, 3))
            x1 = add(x0, 4)
            shrt_b = cmp("ne", S["shrt"], 0)

            def xp(n):
                return sel(
                    cmp("ult", n, 9),
                    add(
                        add(add(OX, mul(arith.divui(n, c32(3)), X_B)), XF * P),
                        mul(arith.remui(n, c32(3)), PC),
                    ),
                    add(OC, mul(sub(n, 9), PC)),
                )

            Ab = sel(shrt_b, xp(x0), add(4 * S_B, pt))
            Bb = sel(shrt_b, xp(x1), add(5 * S_B, pt))
            o_lo = add(mul(band(ll, 7), 272), mul(lshr(ll, 4), 16))
            base = [
                Ab,
                add(Ab, HP),
                Bb,
                add(Bb, HP),
                add(OC, mul(vv, E_B)),
                add(3 * S_B, pt),
                add(add(3 * S_B, pt), HP),
            ]
            up = cmp("ne", band(ll, 8), 0)
            oy = gaddr(yw)

            def at(v, h):
                return (
                    add(base[SQ[v][h]], 128)
                    if SQ[v][h] == 4 and not h & 1
                    else base[SQ[v][h]]
                )

            def put(sl, p_, y, r, S):
                tstore(p_, y, r)
                S["nq"] = add(S["nq"], 1)
                if sl:
                    S[f"qs{sl - 3}"] = S["nq"]

            def yI(I):
                return arith.addi(oy, c64(I * 16 * YP))

            def mn8(n):
                return (
                    n
                    if isinstance(n, int) and n <= 8
                    else (8 if isinstance(n, int) else sel(cmp("slt", n, 8), n, 8))
                )

            def send(v, I, n, S):
                y = yI(I)
                if one(v, I):
                    put(slot(v, 2 * I), at(v, 2 * I), y, n, S)
                else:
                    if not split(v, I):
                        put(slot(v, 2 * I), at(v, 2 * I), y, mn8(n), S)
                    if isinstance(n, int):
                        if n > 8:
                            put(
                                slot(v, 2 * I + 1),
                                at(v, 2 * I + 1),
                                arith.addi(y, c64(8 * YP)),
                                n - 8,
                                S,
                            )
                    else:
                        IF(
                            cmp("sgt", n, 8),
                            S,
                            lambda S: put(
                                slot(v, 2 * I + 1),
                                at(v, 2 * I + 1),
                                arith.addi(y, c64(8 * YP)),
                                sub(n, 8),
                                S,
                            ),
                        )

            def refill(k, S):
                """called where my stores from slot k are (nearly) complete"""

                def go(S):
                    wq(S[f"qs{k - 3}"], S)
                    load_w(S["nxt"], k, S)
                    S[f"lt{k - 3}"] = c32(0)

                IF(cmp("ne", S[f"lt{k - 3}"], 0), S, go)

            def epi(v, I, S, back, hook):
                def grp(S):
                    d = []
                    for j in range(8):
                        A_ = acc[f"a{4 * I + (j >> 1)}"]
                        z = 8 * (j & 1)
                        f = gt[I]
                        m = [arith.mulf(ext(A_, z + q), f) for q in range(8)]
                        d.append(
                            vec(
                                i32,
                                4,
                                [
                                    bf2(m[0], m[1]),
                                    bf2(m[2], m[3]),
                                    bf2(m[4], m[5]),
                                    bf2(m[6], m[7]),
                                ],
                            )
                        )
                    if I > 0:
                        sb()
                        cb()
                        wait_ds(0)
                        use(back)
                        cb()
                        send(v, I - 1, 16, S)
                        cb()
                    R = {"rb": c32(0)}
                    if split(v, I):
                        n = sub(left, 16 * I)
                        pa = add(o_lo, at(v, 2 * I))
                        ra = {"ra": c32(0)}

                        def lo_st(ra):
                            for j in range(8):
                                st16(add(pa, j * 32), d[j])
                            ra["ra"] = readback(pa)

                        IF(
                            arith.xori(
                                up, arith.constant(ir.IntegerType.get_signless(1), 1)
                            ),
                            ra,
                            lo_st,
                        )
                        cb()
                        wait_ds(0)
                        use(ra["ra"])
                        cb()
                        put(
                            slot(v, 2 * I),
                            at(v, 2 * I),
                            yI(I),
                            sel(cmp("slt", n, 8), n, 8),
                            S,
                        )
                        cb()

                        def more(SR):
                            if not known(v, I):
                                n1 = ops(v, I) - awaited(v, I)
                                wait_t(n1)
                                seen(c32(n1), SR)
                                cb()
                            pr = add(o_lo, at(v, 2 * I + 1))

                            def hi_st(SR):
                                for j in range(8):
                                    st16(add(pr, j * 32), d[j])
                                SR["rb"] = readback(pr)

                            IF(up, SR, hi_st)

                        SR = dict(S)
                        SR.update(R)
                        IF(cmp("sgt", n, 8), SR, more)
                        R["rb"] = SR.pop("rb")
                        S.update(SR)
                    else:
                        if not known(v, I):
                            n1 = ops(v, I) - 1 - awaited(v, I)
                            wait_t(n1)
                            seen(c32(n1), S)
                            hook(I, S)
                            cb()
                        pa = sel(
                            up, add(o_lo, at(v, 2 * I + 1)), add(o_lo, at(v, 2 * I))
                        )
                        for j in range(8):
                            st16(add(pa, j * 32), d[j])
                        R["rb"] = readback(pa)
                    cb()
                    sb()
                    if I == 0:
                        last(S)
                    epi(v, I + 1, S, R["rb"], hook)

                def tail(S):
                    if I > 0:
                        cb()
                        wait_ds(0)
                        use(back)
                        cb()
                        send(v, I - 1, sub(left, 16 * (I - 1)), S)
                        cb()

                if I < RG:
                    IF(cmp("sgt", S["nrg"], I), S, grp, tail)
                else:
                    tail(S)

            for k in range(D, KS):
                S[f"lt{k - 3}"] = arith.extui(i32, used(k, S))

            def v1(S):
                epi(1, 0, S, c32(0), lambda i, S: refill(3, S) if i == 4 else None)
                refill(3, S)
                IF(cmp("slt", S["nrg"], 6), S, lambda S: refill(4, S))

            def v0(S):
                epi(0, 0, S, c32(0), lambda i, S: None)
                IF(
                    arith.andi(cmp("ne", S["nrg"], 5), cmp("sgt", left, 40)),
                    S,
                    lambda S: refill(4, S),
                )

            def some(S):
                IF(cmp("sgt", S["nrg"], 3), S, v1, v0)

            IF(cmp("eq", S["nrg"], 0), S, last, some)
            S["qe"] = S["nq"]
            go_on = cmp("ne", ext(nxt, 2), 0)

            def adv(S):
                S["cur"] = S["nxt"]
                S["nxt"] = vec(
                    i32, 4, [rocdl.readfirstlane(i32, ext(J["v"], q)) for q in range(4)]
                )
                S["nx"] = S["mx"]
                S["njob"] = add(S["njob"], 1)

            adv(S)
            return go_on

        DO_WHILE(S, job_body)
        llvm.inline_asm(
            None, [], "s_wait_tensorcnt 0", "~{memory}", has_side_effects=True
        )

    IF(cmp("ne", ext(cur0, 2), 0), {}, main)


def build(dyn_tail=5):
    """dyn_tail: the jobs of the last dyn_tail rounds come from a counter in dbg word 1, not from the fixed order"""
    assert dyn_tail >= 1, dyn_tail

    @flyc.kernel(name="k_w2_fly_no3")
    def k_w2(
        x: fx.Pointer,
        xs: fx.Pointer,
        w: fx.Pointer,
        ws: fx.Pointer,
        g: fx.Pointer,
        jobs: fx.Pointer,
        y: fx.Pointer,
        n_jobs: fx.Int32,
        n_wg: fx.Int32,
        dbg: fx.Pointer,
    ):
        shared = fx.SharedAllocator(static=True).allocate(LDS_B + 16, alignment=256)
        lds = fx.as_ir_value(
            fx.Int32(fx.ptrtoint(object.__getattribute__(shared, "_ptr")))
        )
        body(lds, dyn_tail)

    @flyc.jit
    def launch(
        x: fx.Pointer,
        xs: fx.Pointer,
        w: fx.Pointer,
        ws: fx.Pointer,
        g: fx.Pointer,
        jobs: fx.Pointer,
        y: fx.Pointer,
        n_jobs: fx.Int32,
        n_wg: fx.Int32,
        dbg: fx.Pointer,
        stream: fx.Stream,
    ):
        k_w2(x, xs, w, ws, g, jobs, y, n_jobs, n_wg, dbg).launch(
            grid=(n_wg, 1, 1),
            block=(arith.constant(ir.IndexType.get(), 256), 1, 1),
            stream=stream,
        )

    launch.compile_hints["waves_per_eu"] = (2, 2)
    launch.compile_hints["llvm_options"] = {"vectorize-slp": False}
    return launch
