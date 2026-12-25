"""SiTU gated activation for gfx1250 in FlyDSL: x [M, 2 d] BF16 -> out [M, d] BF16,
out = BF16(beta * tanh(g / beta) * sigmoid(g) * linear_beta * tanh(u / linear_beta)) with beta = 4, linear_beta = 25.

Every output bit equals torch.compile of the FP32 formula on gfx1250, which computes
go = (tanh(g * 0.25) * 4) * (1 / (exp2(g * -log2(e)) + 1)), uo = tanh(u * 0.04) * 25, out = BF16(uo * go)
with v_tanh_f32, exp2 and fdiv as LLVM lowers them without fast-math flags, and RNE BF16 conversion. This kernel issues the same
operations, with two shortcuts that give the same values: 1 + exp2(x) uses v_exp_f32 alone (below 2^-126 the term adds nothing to 1),
and 1 / d for 1 <= d < 2^126 is the FMA chain of the fdiv lowering without its scaling and fixup steps; a chunk with any other d
(huge, Inf or NaN) is computed again with fdiv.
Layout: x rows [gate d | up d], or with interleaved=True [gate 16, up 16] blocks (the un-interleave of the gate_up projection
done by the loads). Each thread takes `unroll` chunks of 8 outputs: 16-byte loads of gate and up, all before the math, one 16-byte
store per chunk.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, llvm, scf, vector
from flydsl._mlir.dialects import math as mmath
from flydsl.expr.typing import T

NUM_THREADS = 256
NEG_LOG2E = -1.4426950408889634


def build_situ_and_mul(d=1536, unroll=4, interleaved=False):
    """Launcher (x, out, n_chunks, n_wg, stream) for rows of d outputs; n_chunks = M * d / 8, n_wg = ceil(n_chunks / (256 unroll))."""
    assert d % 16 == 0 and unroll in (1, 2, 4)
    cpr = d // 8

    def body(x, out, n_chunks):
        i32, f32 = T.i32, T.f32
        v4i = ir.VectorType.get([4], i32)
        v2f = ir.VectorType.get([2], f32)
        v2bf = ir.VectorType.get([2], ir.BF16Type.get())
        p1 = llvm.PointerType.get(address_space=1)
        ci = lambda v: arith.constant(i32, v)
        cf = lambda v: arith.constant(f32, v)
        tid = fx.as_ir_value(fx.Int32(fx.thread_idx.x))
        bid = fx.as_ir_value(fx.Int32(fx.block_idx.x))
        # raw global pointers: 16-byte vector loads and stores of packed BF16 at computed byte offsets
        xb = llvm.inttoptr(p1, fx.as_ir_value(fx.ptrtoint(x)))
        ob = llvm.inttoptr(p1, fx.as_ir_value(fx.ptrtoint(out)))
        last = arith.subi(n_chunks, ci(1))
        base = arith.addi(arith.muli(bid, ci(NUM_THREADS * unroll)), tid)
        chunks, gates, ups = [], [], []
        for k in range(unroll):
            c = arith.addi(base, ci(k * NUM_THREADS))
            # past the end: load the last chunk again, its store is skipped
            cc = arith.minsi(c, last)
            row = arith.divui(cc, ci(cpr))
            col = arith.subi(cc, arith.muli(row, ci(cpr)))
            if interleaved:
                goff = arith.addi(
                    arith.muli(arith.shrui(col, ci(1)), ci(64)),
                    arith.muli(arith.andi(col, ci(1)), ci(16)),
                )
                off = arith.addi(arith.muli(row, ci(4 * d)), goff)
                uoff = arith.addi(off, ci(32))
            else:
                off = arith.addi(arith.muli(row, ci(4 * d)), arith.muli(col, ci(16)))
                uoff = arith.addi(off, ci(2 * d))
            gp = llvm.getelementptr(p1, xb, [off], [-2147483648], T.i8, 0)
            up = llvm.getelementptr(p1, xb, [uoff], [-2147483648], T.i8, 0)
            gates.append(llvm.load(v4i, gp, alignment=16))
            ups.append(llvm.load(v4i, up, alignment=16))
            ooff = arith.addi(arith.muli(row, ci(2 * d)), arith.muli(col, ci(16)))
            chunks.append((c, ooff))

        def f32_of(w, hi):
            return arith.bitcast(
                f32, arith.andi(w, ci(-65536)) if hi else arith.shli(w, ci(16))
            )

        def tanh(v):
            # v_tanh_f32, the instruction of the compiled reference (fx / math.tanh lower to a longer sequence)
            return llvm.call_intrinsic(f32, "llvm.amdgcn.tanh.f32", [v], [], [])

        def act_ref(g, u):
            go = arith.mulf(tanh(arith.mulf(g, cf(0.25))), cf(4.0))
            e = llvm.call_intrinsic(
                f32, "llvm.exp2.f32", [arith.mulf(g, cf(NEG_LOG2E))], [], []
            )
            go = arith.mulf(go, arith.divf(cf(1.0), arith.addf(e, cf(1.0))))
            uo = arith.mulf(tanh(arith.mulf(u, cf(0.04))), cf(25.0))
            return arith.mulf(uo, go), None

        def per_lane(fn, v):
            # the transcendental steps have no packed form: one call per value of the pair
            return vector.from_elements(
                v2f, [fn(vector.extract(v, [], [i])) for i in range(2)]
            )

        def splat(v):
            return vector.from_elements(v2f, [cf(v), cf(v)])

        def act_lean2(g, u):
            # two values: v_exp_f32 alone for 1 + exp2 (below 2^-126 it adds nothing to 1) and the FMA chain of the fdiv
            # lowering for 1 <= d < 2^126, as packed FP32 operations (the same values per lane); other d are flagged
            go = arith.mulf(per_lane(tanh, arith.mulf(g, splat(0.25))), splat(4.0))
            e = per_lane(
                lambda v: llvm.call_intrinsic(f32, "llvm.amdgcn.exp2.f32", [v], [], []),
                arith.mulf(g, splat(NEG_LOG2E)),
            )
            dv = arith.addf(e, splat(1.0))
            r0 = per_lane(
                lambda v: llvm.call_intrinsic(f32, "llvm.amdgcn.rcp.f32", [v], [], []),
                dv,
            )
            nd = arith.negf(dv)
            one = splat(1.0)
            f1 = mmath.fma(mmath.fma(nd, r0, one), r0, r0)
            f3 = mmath.fma(mmath.fma(nd, f1, one), f1, f1)
            q = mmath.fma(mmath.fma(nd, f3, one), f1, f3)
            uo = arith.mulf(per_lane(tanh, arith.mulf(u, splat(0.04))), splat(25.0))
            big = arith.cmpf(arith.CmpFPredicate.UGE, dv, splat(2.0**126))
            bad = arith.ori(vector.extract(big, [], [0]), vector.extract(big, [], [1]))
            return arith.mulf(uo, arith.mulf(go, q)), bad

        def words_of(k, fn):
            words, bad = [], None
            for j in range(4):
                gw = vector.extract(gates[k], [], [j])
                uw = vector.extract(ups[k], [], [j])
                if fn is act_lean2:
                    gv = vector.from_elements(
                        v2f, [f32_of(gw, False), f32_of(gw, True)]
                    )
                    uv = vector.from_elements(
                        v2f, [f32_of(uw, False), f32_of(uw, True)]
                    )
                    pv, b = act_lean2(gv, uv)
                    bad = b if bad is None else arith.ori(bad, b)
                else:
                    vals = []
                    for hi in (False, True):
                        r, b = fn(f32_of(gw, hi), f32_of(uw, hi))
                        if b is not None:
                            bad = b if bad is None else arith.ori(bad, b)
                        vals.append(r)
                    pv = vector.from_elements(v2f, vals)
                words.append(llvm.bitcast(i32, arith.truncf(v2bf, pv)))
            return words, bad

        for k in range(unroll):
            words, bad = words_of(k, act_lean2)
            # the rare chunk with d outside [1, 2^126) takes the fdiv form
            ifop = scf.IfOp(bad, [w.type for w in words], has_else=True)
            for ri, fn in enumerate((act_ref, None)):
                region = ifop.regions[ri]
                if len(region.blocks) == 0:
                    region.blocks.append()
                with ir.InsertionPoint(region.blocks[0]):
                    scf.YieldOp(words_of(k, fn)[0] if fn is not None else words)
            words = list(ifop.results)
            c, ooff = chunks[k]
            st = scf.IfOp(
                arith.cmpi(arith.CmpIPredicate.slt, c, n_chunks), [], has_else=False
            )
            if len(st.regions[0].blocks) == 0:
                st.regions[0].blocks.append()
            with ir.InsertionPoint(st.regions[0].blocks[0]):
                op = llvm.getelementptr(p1, ob, [ooff], [-2147483648], T.i8, 0)
                llvm.store(vector.from_elements(v4i, words), op, alignment=16)
                scf.YieldOp([])

    name = f"k_situ_and_mul_d{d}_u{unroll}" + ("_il" if interleaved else "")

    @flyc.kernel(name=name)
    def k_situ(x: fx.Pointer, out: fx.Pointer, n_chunks: fx.Int32):
        body(x, out, fx.as_ir_value(n_chunks))

    @flyc.jit
    def launch(
        x: fx.Pointer,
        out: fx.Pointer,
        n_chunks: fx.Int32,
        n_wg: fx.Int32,
        stream: fx.Stream,
    ):
        k_situ(x, out, n_chunks).launch(
            grid=(n_wg, 1, 1),
            block=(arith.constant(ir.IndexType.get(), NUM_THREADS), 1, 1),
            stream=stream,
        )

    return launch
