# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL helper kernels of the MXFP6 MoE (gfx950): MX row quantization, routing
(one-block and multi-block counting sort) and the deterministic combine. The launch
wrappers are in aiter.ops.flydsl.mxfp6_moe_kernels.

Row quantizer: bf16 [R, K] -> "A" rows (mxfp6_moe_quant storage, MFMA K order) and
[R, KQ, 4] int32 scales. One thread per 32-block, one wave per (row, 64 blocks); row
bases are 64-bit (rebased descriptors), so R * K may exceed 2^31 bytes. Numerics =
mxfp6_moe_quant.quant_mx (scale 2^ceil(log2(amax/max)), RNE onto the grid, clamp): codes
by the gfx950 hardware convert, by bit arithmetic for a block holding inf / NaN
(mx6_quant_store_hw / mx6_quant_store_exact, which the GEMM's stage-1 epilogue also
uses for h).

Routers: counting sort of the (token, slot) entries by expert into BM-row tiles. An
entry whose expert id is outside [0, E) is routed nowhere (pos -1).

Combine: y[t, :] = sum_{j<K} w[t, j] * o[pos[t, j], :] in fixed j order (fp32), bf16
out; an entry of pos -1 adds nothing.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T

from .tensor_shim import buf_copy_load, buf_copy_store, ptr_buf_tensor

# fmt: (max, mbits, min normal exponent, max code magnitude, bits)
QFMT = {
    "e2m3": (7.5, 3, 0, 31, 6),
    "e3m2": (28.0, 2, -2, 31, 6),
    "e4m3": (448.0, 3, -6, 126, 8),
}


def _i64(p):
    return fx.Int64(fx.ptrtoint(p))


def _i2f(v):
    return fx.Int32(v).bitcast(fx.Float32)


def _abs_max_bits(words):
    """Bit pattern (i32) of the largest |bf16| of a block held as 32 bf16 in 16 dwords,
    by a packed u16 max (v_pk_max_u16, two elements per op)."""
    acc = None
    for w in words:
        a = fx.Vector.from_elements([w & fx.Int32(0x7FFF7FFF)], fx.Int32).bitcast(
            fx.Uint16
        )
        acc = a if acc is None else fx.max(acc, a)
    m = fx.Int32(acc.bitcast(fx.Int32)[0])
    return fx.max(m & fx.Int32(0xFFFF), fx.Int32(fx.Uint32(m) >> fx.Uint32(16)))


def _store_scale_byte(s_base, s_row_off, kb, sbyte):
    """E8M0 scale byte of K-block kb into the [R][KQ][4 b][4 j] h-scale layout: kb =
    16 * quad + 4 * j + b (K step 4 * quad + j) is byte [quad][b][j] of its row."""
    # kb as the index (b, j, quad) of a layout onto the row's bytes; the outer extent
    # enters no stride
    row_bytes = fx.make_layout((4, 4, 1 << 24), (4, 1, 16))
    boff = s_row_off + fx.get_scalar(fx.crd2idx(kb, row_bytes))
    buf_copy_store(ptr_buf_tensor(s_base, fx.Int8), boff, fx.Int8(sbyte), fx.Int8, 1)


def mx6_nonfinite(words):
    """The block holds inf or NaN (|bf16| bit pattern >= 0x7F80): mx6_quant_store_hw's
    own maximum, shared by CSE."""
    return _abs_max_bits(words) >= fx.Int32(0x7F80)


def _cvt_fp8(words, scale):
    """32 bf16 (16 dwords) / scale -> 32 fp8 E4M3 codes (8 dwords):
    v_cvt_scalef32_pk_fp8_bf16, 2 bf16 into the lo / hi half of a dword per op; word wi
    = codes 4wi..4wi+3."""
    # Raw rocdl.cvt_scalef32_pk_fp8_bf16 (the upstream op, outside flydsl.expr.rocdl's
    # stable list): fx has no scaled convert. The stable form is mx6_quant_store_exact's
    # per-element arithmetic: 609 instructions per 32-element block against 138 with the
    # convert (ISA of the 256x256 swiglu_q kernel)
    out = []
    for wi in range_constexpr(8):
        t = fx.as_ir_value(
            fx.Vector.from_elements([fx.Int32(0)], fx.Int32).bitcast(fx.Int16)
        )
        for h in range_constexpr(2):
            src2 = fx.Vector.from_elements([words[2 * wi + h]], fx.Int32).bitcast(
                fx.BFloat16
            )
            t = rocdl.cvt_scalef32_pk_fp8_bf16(
                T.vec(2, T.i16), t, fx.as_ir_value(src2), fx.as_ir_value(scale), h == 1
            )
        out.append(fx.Int32(fx.Vector(t, (2,), fx.Int16).bitcast(fx.Int32)[0]))
    return out


def _cvt_fp6(words, scale, fmt):
    """32 bf16 (16 dwords) / scale -> 32 packed 6-bit codes (6 dwords): one
    v_cvt_scalef32_pk32_{fp6,bf6}_bf16."""
    # Raw rocdl.cvt_scalef32_pk32_{fp6,bf6}_bf16, as in _cvt_fp8: fx has no scaled
    # convert; mx6_quant_store_exact's arithmetic is 591 instructions per block, 90-92
    # (ISA)
    src = fx.Vector.from_elements(words, fx.Int32).bitcast(fx.BFloat16)
    cvt = (
        rocdl.cvt_scalef32_pk32_fp6_bf16
        if fmt == "e2m3"
        else rocdl.cvt_scalef32_pk32_bf6_bf16
    )
    return fx.Vector(
        cvt(T.vec(6, T.i32), fx.as_ir_value(src), fx.as_ir_value(scale)), (6,), fx.Int32
    )


def mx6_quant_store_hw(
    words, fmt, y_base, y_row_off, kb, s_base, s_row_off, y_dw, y_dw_t
):
    """One 32-element block held as 32 bf16 in 16 dwords (element 2k in the low half of
    word k), MX-quantized as mxfp6_moe_quant.quant_mx: scale byte 2^ceil(log2(amax /
    vmax)), clamped, and codes by the gfx950 hardware convert (divides by 2^e, RNE,
    saturating) for a block without inf / NaN (mx6_nonfinite). An exactly -0.0 element
    keeps the sign bit (quant_mx gives it the +0 code). 8-bit codes go to the row at byte
    y_row_off, 6-bit ones to the dword offsets y_dw (the block's first 16 B) and y_dw_t
    (its last 8 B)."""
    vmax = QFMT[fmt][0]
    amax = (_abs_max_bits(words) << fx.Int32(16)).bitcast(fx.Float32)
    # multiply by the rounded reciprocal instead of an IEEE divide (~11 VALU per block):
    # bit-identical scale byte here, since amax is bf16 (8 significant bits) and vmax
    # has 3-4: amax / vmax is a power of two only at amax = vmax * 2^j, where vmax *
    # fl(1/vmax) = 1 + (< 2^-24) rounds to 1, and otherwise lies >= 2^-9 away from one
    tb = (amax * fx.Float32(1.0 / vmax)).bitcast(fx.Int32)
    ex = (tb >> fx.Int32(23)) - fx.Int32(127)
    ex = ((tb & fx.Int32(0x7FFFFF)) != fx.Int32(0)).select(ex + fx.Int32(1), ex)
    ex = fx.max(ex, fx.Int32(-126))
    ex = fx.min(ex, fx.Int32(127))
    sbyte = (amax > fx.Float32(0.0)).select(ex + fx.Int32(127), fx.Int32(0))
    # 2^e: the cvt divides by it
    scale = ((ex + fx.Int32(127)) << fx.Int32(23)).bitcast(fx.Float32)
    if const_expr(fmt == "e4m3"):
        out = _cvt_fp8(words, scale)
        s = kb // fx.Int32(4)
        b = kb % fx.Int32(4)
        p0 = (
            y_row_off
            + s * fx.Int32(128)
            + (b % fx.Int32(2)) * fx.Int32(64)
            + (b // fx.Int32(2)) * fx.Int32(16)
        )
        y4 = ptr_buf_tensor(y_base, fx.Int32, unit_elems=4, unit_stride=1)
        buf_copy_store(
            y4,
            p0 // fx.Int32(4),
            fx.Vector.from_elements(out[:4], fx.Int32),
            fx.Int32,
            4,
        )
        buf_copy_store(
            y4,
            (p0 + fx.Int32(32)) // fx.Int32(4),
            fx.Vector.from_elements(out[4:], fx.Int32),
            fx.Int32,
            4,
        )
        _store_scale_byte(s_base, s_row_off, kb, sbyte)
        return
    packed = _cvt_fp6(words, scale, fmt)
    y4 = ptr_buf_tensor(y_base, fx.Int32, unit_elems=4, unit_stride=1)
    y2 = ptr_buf_tensor(y_base, fx.Int32, unit_elems=2, unit_stride=1)
    buf_copy_store(y4, y_dw, packed.shuffle(packed, [0, 1, 2, 3]), fx.Int32, 4)
    buf_copy_store(y2, y_dw_t, packed.shuffle(packed, [4, 5]), fx.Int32, 2)
    _store_scale_byte(s_base, s_row_off, kb, sbyte)


def mx6_quant_store_exact(
    words, fmt, y_base, y_row_off, kb, s_base, s_row_off, y_dw, y_dw_t
):
    """mx6_quant_store_hw's block by per-element bit arithmetic (the numerics of
    mxfp6_moe_quant.quant_mx), for blocks holding inf or NaN: there 2^-e is 0 (e clamps
    at 127), so finite elements get code 0 and inf / NaN the max code, at scale byte 254
    (inf) / 0 (NaN); the hardware convert keeps inf / NaN (fp8 NaN codes) instead."""
    vmax, mbits, minexp, cmax, bits = QFMT[fmt]
    vals = []
    for w in words:
        vals += [
            (w << fx.Int32(16)).bitcast(fx.Float32),
            (w & fx.Int32(-65536)).bitcast(fx.Float32),
        ]
    amax = fx.Float32(0.0)
    for v in vals:
        amax = fx.max(amax, fx.absf(v))
    tb = (amax / fx.Float32(vmax)).bitcast(fx.Int32)
    ex = (tb >> fx.Int32(23)) - fx.Int32(127)
    ex = ((tb & fx.Int32(0x7FFFFF)) != fx.Int32(0)).select(ex + fx.Int32(1), ex)
    ex = fx.max(ex, fx.Int32(-126))
    ex = fx.min(ex, fx.Int32(127))
    sbyte = (amax > fx.Float32(0.0)).select(ex + fx.Int32(127), fx.Int32(0))
    inv = ((fx.Int32(127) - ex) << fx.Int32(23)).bitcast(fx.Float32)  # 2^-e
    codes = []
    for v in vals:
        u = fx.absf(v) * inv
        ue = (u.bitcast(fx.Int32) >> fx.Int32(23)) - fx.Int32(127)
        ee = fx.max(ue, fx.Int32(minexp))
        inv_step = ((fx.Int32(127 + mbits) - ee) << fx.Int32(23)).bitcast(fx.Float32)
        qv = fx.Int32(fx.roundeven(u * inv_step))
        code = fx.min(
            (ee - fx.Int32(minexp)) * fx.Int32(1 << mbits) + qv, fx.Int32(cmax)
        )
        codes.append(
            code | (v < fx.Float32(0.0)).select(fx.Int32(1 << (bits - 1)), fx.Int32(0))
        )
    s = kb // fx.Int32(4)
    b = kb % fx.Int32(4)
    y4 = ptr_buf_tensor(y_base, fx.Int32, unit_elems=4, unit_stride=1)
    if const_expr(bits == 8):
        out = []
        for wi in range_constexpr(8):
            acc = fx.Int32(0)
            for bi in range_constexpr(4):
                acc = acc | ((codes[4 * wi + bi] & fx.Int32(0xFF)) << fx.Int32(8 * bi))
            out.append(acc)
        p0 = (
            y_row_off
            + s * fx.Int32(128)
            + (b % fx.Int32(2)) * fx.Int32(64)
            + (b // fx.Int32(2)) * fx.Int32(16)
        )
        buf_copy_store(
            y4,
            p0 // fx.Int32(4),
            fx.Vector.from_elements(out[:4], fx.Int32),
            fx.Int32,
            4,
        )
        buf_copy_store(
            y4,
            (p0 + fx.Int32(32)) // fx.Int32(4),
            fx.Vector.from_elements(out[4:], fx.Int32),
            fx.Int32,
            4,
        )
    else:
        out = []
        for wi in range_constexpr(6):
            acc = fx.Int32(0)
            for j in range_constexpr(32):
                lo = 6 * j
                if lo // 32 == wi:
                    acc = acc | (codes[j] << fx.Int32(lo % 32))
                elif (lo + 5) // 32 == wi:
                    acc = acc | fx.Int32(fx.Uint32(codes[j]) >> fx.Uint32(32 - lo % 32))
            out.append(acc)
        y2 = ptr_buf_tensor(y_base, fx.Int32, unit_elems=2, unit_stride=1)
        buf_copy_store(
            y4, y_dw, fx.Vector.from_elements(out[:4], fx.Int32), fx.Int32, 4
        )
        buf_copy_store(
            y2, y_dw_t, fx.Vector.from_elements(out[4:], fx.Int32), fx.Int32, 2
        )
    _store_scale_byte(s_base, s_row_off, kb, sbyte)


def compile_mxfp6_moe_quant_rows(K: int, fmt: str):
    """Row quantizer of K-wide bf16 rows to MX `fmt`: launch(X, Y, S, rows, stream)
    writes the "A" rows Y and their [KQ, 4] int32 scales S (mx6_quant_store_hw, or
    mx6_quant_store_exact for a block holding inf / NaN)."""
    bits = QFMT[fmt][4]
    NB = K // 32
    KS = K // 128
    KQ = (KS + 3) // 4
    out_row_bytes = K * bits // 8
    WPB = 64  # threads per block
    name = f"mxfp6_moe_quant_rows_{fmt}_k{K}"

    @flyc.kernel(name=name, known_block_size=[WPB, 1, 1])
    def qk(X: fx.Pointer, Y: fx.Pointer, S: fx.Pointer):
        tid = fx.thread_idx.x
        row = fx.block_idx.y
        kb = fx.block_idx.x * fx.Int32(WPB) + tid
        if kb < fx.Int32(NB):
            # row bases folded into 64-bit addresses: per-row offsets stay small
            # whatever R * K is
            xt = ptr_buf_tensor(
                _i64(X) + fx.Int64(row) * fx.Int64(K * 2),
                fx.Int32,
                unit_elems=4,
                unit_stride=1,
            )
            y_base = _i64(Y) + fx.Int64(row) * fx.Int64(out_row_bytes)
            s_base = _i64(S) + fx.Int64(row) * fx.Int64(4 * KQ * 4)
            words = []
            for c in range_constexpr(4):
                v = buf_copy_load(xt, kb * fx.Int32(16) + fx.Int32(4 * c), fx.Int32, 4)
                words += [fx.Int32(v[i]) for i in range(4)]
            y_dw = kb * fx.Int32(6)  # a 6-bit block: 24 B of its row, in dwords
            args = (y_base, fx.Int32(0), kb, s_base, fx.Int32(0), y_dw, y_dw + 4)
            if mx6_nonfinite(words):
                mx6_quant_store_exact(words, fmt, *args)
            else:
                # an exactly -0.0 bf16 to +0.0, whose code quant_mx gives it (the
                # convert keeps the sign bit): a half keeps its sign where its
                # magnitude + 0x7FFF carries into bit 15 (no carry crosses the halves)
                keep = [
                    fx.Int32(0x7FFF7FFF)
                    | (
                        ((w & fx.Int32(0x7FFF7FFF)) + fx.Int32(0x7FFF7FFF))
                        & fx.Int32(-0x7FFF8000)  # 0x80008000: the two sign bits
                    )
                    for w in words
                ]
                words = [w & m for w, m in zip(words, keep)]
                mx6_quant_store_hw(words, fmt, *args)

    @flyc.jit
    def launch(
        X: fx.Pointer, Y: fx.Pointer, S: fx.Pointer, rows: fx.Int32, stream: fx.Stream
    ):
        qk(X, Y, S).launch(
            grid=((NB + WPB - 1) // WPB, rows, 1), block=(WPB, 1, 1), stream=stream
        )

    return launch


def compile_mxfp6_moe_combine(H: int, K: int):
    """Combine of K routed rows per token: launch(O, POS, W, Y, tokens, stream) writes
    y[t, :] = sum_{j<K} w[t, j] * o[pos[t, j], :], H bf16 columns, summed in fp32 in
    fixed j order (no atomics: deterministic); an entry of pos -1 adds nothing."""
    if H % 8:
        raise ValueError(f"mxfp6_moe_combine: H {H} must be a multiple of 8")
    TPB = 256
    CH = TPB * 8
    name = f"mxfp6_moe_combine_h{H}_k{K}"

    @flyc.kernel(name=name, known_block_size=[TPB, 1, 1])
    def ck(O: fx.Pointer, POS: fx.Pointer, W: fx.Pointer, Y: fx.Pointer):
        tid = fx.thread_idx.x
        t = fx.block_idx.y
        c0 = fx.block_idx.x * fx.Int32(CH) + tid * fx.Int32(8)
        if c0 < fx.Int32(H):
            i32pt = fx.PointerType.get(
                T.i32, address_space=fx.AddressSpace.Global, alignment=4
            )
            f32pt = fx.PointerType.get(
                T.f32, address_space=fx.AddressSpace.Global, alignment=4
            )
            posp = fx.inttoptr(i32pt, _i64(POS))
            wp = fx.inttoptr(f32pt, _i64(W))
            acc = [fx.Float32(0.0) for _ in range(8)]
            for j in range_constexpr(K):
                # rocdl.readfirstlane: pos[t, j] is the same in every lane (t is the
                # block), and the buffer descriptor based on its row must be
                # wave-uniform. flydsl.expr has no fx-level form of it
                p = fx.Int32(
                    rocdl.readfirstlane(
                        T.i32,
                        fx.Int32(posp[t * fx.Int32(K) + fx.Int32(j)]).ir_value(),
                    )
                )
                # pos -1: an expert id outside [0, E), the slot adds nothing (a zero
                # weight and zero data: 0 * inf would be NaN)
                ok = p >= fx.Int32(0)
                wj = ok.select(wp[t * fx.Int32(K) + fx.Int32(j)], fx.Float32(0.0))
                ot = ptr_buf_tensor(
                    _i64(O) + fx.Int64(ok.select(p, fx.Int32(0))) * fx.Int64(H * 2),
                    fx.Int32,
                    unit_elems=4,
                    unit_stride=1,
                )
                v = buf_copy_load(ot, c0 // fx.Int32(2), fx.Int32, 4)
                for i in range_constexpr(4):
                    wd = ok.select(fx.Int32(v[i]), fx.Int32(0))
                    acc[2 * i] = acc[2 * i] + wj * _i2f(wd << fx.Int32(16))
                    acc[2 * i + 1] = acc[2 * i + 1] + wj * _i2f(wd & fx.Int32(-65536))
            out = fx.Vector.from_elements(acc, fx.Float32).to(fx.BFloat16)
            yt = ptr_buf_tensor(
                _i64(Y) + fx.Int64(t) * fx.Int64(H * 2),
                fx.BFloat16,
                unit_elems=8,
                unit_stride=1,
            )
            buf_copy_store(yt, c0, out, fx.BFloat16, 8)

    @flyc.jit
    def launch(
        O: fx.Pointer,
        POS: fx.Pointer,
        W: fx.Pointer,
        Y: fx.Pointer,
        T_: fx.Int32,
        stream: fx.Stream,
    ):
        ck(O, POS, W, Y).launch(
            grid=((H + CH - 1) // CH, T_, 1), block=(TPB, 1, 1), stream=stream
        )

    return launch


def _tile_scan(tid, counts, sc, E: int, BM: int):
    """Routing tiles before each expert, by every thread of a 1024-thread block: thread
    e < E puts ceil(counts[e] / BM) in sc (1024 int32 of LDS, 0 past E), and a
    Hillis-Steele inclusive scan over ceil(log2 E) rounds sums it. Returns (tiles of
    expert tid, tiles of the experts up to tid, tiles of all E experts); the caller
    writes them out. Integer sums: the same tile starts as a serial loop."""
    on = tid < fx.Int32(E)
    c = fx.ptr_load(fx.add_offset(counts, on.select(tid, fx.Int32(0))))
    own = on.select((c + fx.Int32(BM - 1)) // fx.Int32(BM), fx.Int32(0))
    fx.ptr_store(own, fx.add_offset(sc, tid))
    fx.barrier()
    for k in range_constexpr(max(1, (E - 1).bit_length())):
        far = tid >= fx.Int32(1 << k)
        back = fx.ptr_load(fx.add_offset(sc, far.select(tid - fx.Int32(1 << k), tid)))
        upto = fx.ptr_load(fx.add_offset(sc, tid)) + far.select(back, fx.Int32(0))
        fx.barrier()
        fx.ptr_store(upto, fx.add_offset(sc, tid))
        fx.barrier()
    upto = fx.ptr_load(fx.add_offset(sc, tid))
    return own, upto, fx.ptr_load(fx.add_offset(sc, fx.Int32(E - 1)))


def compile_mxfp6_moe_route(E: int, K: int, BM: int):
    """Routing in one kernel (one 1024-thread block): counting sort by expert with LDS
    atomics. The slot of a token inside its expert block is arbitrary, but every output
    row depends only on its own input row, so the result is bitwise independent of that
    order (deterministic output).

    Outputs: RIDX [n_tiles*BM] (pad slots -> row 0), POS [TK] (-1 for an expert id
    outside [0, E): not routed), TEXP [n_tiles + 1] (tile -> expert, -1 for unused,
    TEXP[n_tiles] = number of used tiles). RANK [TK] is scratch."""
    NTH = 1024
    if E > NTH:
        raise ValueError(f"mxfp6_moe_route: {E} experts, at most {NTH}")
    name = f"mxfp6_moe_route_e{E}_k{K}_bm{BM}"

    @fx.struct
    class SS:
        cnt: fx.Array[fx.Int32, E, 4]
        tst: fx.Array[fx.Int32, E + 1, 4]
        sc: fx.Array[fx.Int32, NTH, 4]

    @flyc.kernel(name=name, known_block_size=[NTH, 1, 1])
    def rk(
        IDS: fx.Pointer,
        RIDX: fx.Pointer,
        POS: fx.Pointer,
        TEXP: fx.Pointer,
        RANK: fx.Pointer,
        TK: fx.Int32,
        NTILES: fx.Int32,
    ):
        ss = fx.SharedAllocator().allocate(SS).peek()
        cnt = fx.recast_iter(fx.Int32, ss.cnt.ptr)
        tst = fx.recast_iter(fx.Int32, ss.tst.ptr)
        sc = fx.recast_iter(fx.Int32, ss.sc.ptr)
        tid = fx.thread_idx.x
        i32pt = fx.PointerType.get(
            T.i32, address_space=fx.AddressSpace.Global, alignment=4
        )
        ids = fx.inttoptr(i32pt, _i64(IDS))
        ridx = fx.inttoptr(i32pt, _i64(RIDX))
        pos = fx.inttoptr(i32pt, _i64(POS))
        texp = fx.inttoptr(i32pt, _i64(TEXP))
        rank = fx.inttoptr(i32pt, _i64(RANK))
        if tid < fx.Int32(E):
            fx.ptr_store(fx.Int32(0), fx.add_offset(cnt, tid))
        fx.barrier()
        for i in range(tid, TK, fx.Int32(NTH)):
            e = ids[i]
            if (e >= fx.Int32(0)) & (e < fx.Int32(E)):
                rank[i] = fx.atomic_add(
                    fx.add_offset(cnt, e),
                    fx.Int32(1),
                    syncscope=fx.rocdl.SyncScope.Workgroup,
                )
        fx.barrier()
        own, upto, total = _tile_scan(tid, cnt, sc, E, BM)
        if tid < fx.Int32(E):
            fx.ptr_store(upto - own, fx.add_offset(tst, tid))
        if tid == fx.Int32(0):
            fx.ptr_store(total, fx.add_offset(tst, fx.Int32(E)))
            texp[NTILES] = total
        fx.barrier()
        if tid < fx.Int32(E):
            t0 = fx.ptr_load(fx.add_offset(tst, tid))
            t1 = fx.ptr_load(fx.add_offset(tst, tid + fx.Int32(1)))
            for t in range(t0, t1, fx.Int32(1)):
                texp[t] = tid
            c = fx.ptr_load(fx.add_offset(cnt, tid))
            for sl in range(t0 * fx.Int32(BM) + c, t1 * fx.Int32(BM), fx.Int32(1)):
                ridx[sl] = fx.Int32(0)
        for t in range(total + tid, NTILES, fx.Int32(NTH)):
            texp[t] = fx.Int32(-1)
        for i in range(tid, TK, fx.Int32(NTH)):
            e = ids[i]
            ok = (e >= fx.Int32(0)) & (e < fx.Int32(E))
            dest = (
                fx.ptr_load(fx.add_offset(tst, ok.select(e, fx.Int32(0))))
                * fx.Int32(BM)
                + rank[i]
            )
            if ok:
                ridx[dest] = i // fx.Int32(K)
            pos[i] = ok.select(dest, fx.Int32(-1))

    @flyc.jit
    def launch(
        IDS: fx.Pointer,
        RIDX: fx.Pointer,
        POS: fx.Pointer,
        TEXP: fx.Pointer,
        RANK: fx.Pointer,
        TK: fx.Int32,
        NTILES: fx.Int32,
        stream: fx.Stream,
    ):
        rk(IDS, RIDX, POS, TEXP, RANK, TK, NTILES).launch(
            grid=(1, 1, 1), block=(NTH, 1, 1), stream=stream
        )

    return launch


# multi-block router: entries per block, threads per block
RCH = 4096
RNT = 256


def compile_mxfp6_moe_route_mb(E: int, K: int, BM: int):
    """Multi-block router, three kernels in one launch: (1) per-block LDS histograms ->
    CNT[nb, E]; (2) one block: per-expert scan over blocks (BOFF), expert tile starts,
    tile -> expert map, pad slots, used-tile count, TST; (3) per-block scatter: dest =
    TST[e]*BM + BOFF[b, e] + LDS-atomic rank. Same outputs and contract as
    compile_mxfp6_moe_route; the slot order inside an expert is arbitrary (output bits
    do not depend on it)."""
    if E > 1024:
        raise ValueError(f"mxfp6_moe_route_mb: {E} experts, at most 1024")

    @fx.struct
    class SH:
        cnt: fx.Array[fx.Int32, E, 4]

    @flyc.kernel(name=f"mxfp6_moe_route_hist_e{E}", known_block_size=[RNT, 1, 1])
    def hist(IDS: fx.Pointer, CNT: fx.Pointer, TK: fx.Int32):
        cnt = fx.recast_iter(fx.Int32, fx.SharedAllocator().allocate(SH).peek().cnt.ptr)
        tid = fx.thread_idx.x
        b = fx.block_idx.x
        i32pt = fx.PointerType.get(
            T.i32, address_space=fx.AddressSpace.Global, alignment=4
        )
        ids = fx.inttoptr(i32pt, _i64(IDS))
        cg = fx.inttoptr(i32pt, _i64(CNT))
        for e in range(tid, fx.Int32(E), fx.Int32(RNT)):
            fx.ptr_store(fx.Int32(0), fx.add_offset(cnt, e))
        fx.barrier()
        i0 = b * fx.Int32(RCH)
        i1 = i0 + fx.Int32(RCH)
        i1 = (i1 < TK).select(i1, TK)
        for i in range(i0 + tid, i1, fx.Int32(RNT)):
            eid = ids[i]
            if (eid >= fx.Int32(0)) & (eid < fx.Int32(E)):
                fx.atomic_add(
                    fx.add_offset(cnt, eid),
                    fx.Int32(1),
                    syncscope=fx.rocdl.SyncScope.Workgroup,
                )
        fx.barrier()
        for e in range(tid, fx.Int32(E), fx.Int32(RNT)):
            cg[b * fx.Int32(E) + e] = fx.ptr_load(fx.add_offset(cnt, e))

    @fx.struct
    class SS:
        tst: fx.Array[fx.Int32, E + 1, 4]
        tot: fx.Array[fx.Int32, E, 4]
        sc: fx.Array[fx.Int32, 1024, 4]

    @flyc.kernel(
        name=f"mxfp6_moe_route_scan_e{E}_bm{BM}", known_block_size=[1024, 1, 1]
    )
    def scan(
        CNT: fx.Pointer,
        BOFF: fx.Pointer,
        TST: fx.Pointer,
        RIDX: fx.Pointer,
        TEXP: fx.Pointer,
        NB: fx.Int32,
        NTILES: fx.Int32,
    ):
        sp = fx.SharedAllocator().allocate(SS).peek()
        tst = fx.recast_iter(fx.Int32, sp.tst.ptr)
        tot = fx.recast_iter(fx.Int32, sp.tot.ptr)
        sc = fx.recast_iter(fx.Int32, sp.sc.ptr)
        tid = fx.thread_idx.x
        i32pt = fx.PointerType.get(
            T.i32, address_space=fx.AddressSpace.Global, alignment=4
        )
        cg = fx.inttoptr(i32pt, _i64(CNT))
        bo_ = fx.inttoptr(i32pt, _i64(BOFF))
        tg = fx.inttoptr(i32pt, _i64(TST))
        ridx = fx.inttoptr(i32pt, _i64(RIDX))
        texp = fx.inttoptr(i32pt, _i64(TEXP))
        if tid < fx.Int32(E):
            run = fx.Int32(0)
            for b, st in range(fx.Int32(0), NB, fx.Int32(1), init=[run]):
                acc = st[0]
                bo_[fx.Int32(b) * fx.Int32(E) + tid] = acc
                res = yield [acc + cg[fx.Int32(b) * fx.Int32(E) + tid]]
            fx.ptr_store(
                res[0] if isinstance(res, (list, tuple)) else res,
                fx.add_offset(tot, tid),
            )
        fx.barrier()
        own, upto, total = _tile_scan(tid, tot, sc, E, BM)
        if tid < fx.Int32(E):
            fx.ptr_store(upto - own, fx.add_offset(tst, tid))
            tg[tid] = upto - own
        if tid == fx.Int32(0):
            fx.ptr_store(total, fx.add_offset(tst, fx.Int32(E)))
            tg[fx.Int32(E)] = total
            texp[NTILES] = total
        fx.barrier()
        if tid < fx.Int32(E):
            t0 = fx.ptr_load(fx.add_offset(tst, tid))
            t1 = fx.ptr_load(fx.add_offset(tst, tid + fx.Int32(1)))
            for t in range(t0, t1, fx.Int32(1)):
                texp[t] = tid
            c = fx.ptr_load(fx.add_offset(tot, tid))
            for sl in range(t0 * fx.Int32(BM) + c, t1 * fx.Int32(BM), fx.Int32(1)):
                ridx[sl] = fx.Int32(0)
        for t in range(total + tid, NTILES, fx.Int32(1024)):
            texp[t] = fx.Int32(-1)

    @flyc.kernel(
        name=f"mxfp6_moe_route_scatter_e{E}_k{K}_bm{BM}", known_block_size=[RNT, 1, 1]
    )
    def scatter(
        IDS: fx.Pointer,
        BOFF: fx.Pointer,
        TST: fx.Pointer,
        RIDX: fx.Pointer,
        POS: fx.Pointer,
        TK: fx.Int32,
    ):
        cnt = fx.recast_iter(fx.Int32, fx.SharedAllocator().allocate(SH).peek().cnt.ptr)
        tid = fx.thread_idx.x
        b = fx.block_idx.x
        i32pt = fx.PointerType.get(
            T.i32, address_space=fx.AddressSpace.Global, alignment=4
        )
        ids = fx.inttoptr(i32pt, _i64(IDS))
        bo_ = fx.inttoptr(i32pt, _i64(BOFF))
        tg = fx.inttoptr(i32pt, _i64(TST))
        ridx = fx.inttoptr(i32pt, _i64(RIDX))
        pos = fx.inttoptr(i32pt, _i64(POS))
        for e in range(tid, fx.Int32(E), fx.Int32(RNT)):
            fx.ptr_store(
                tg[e] * fx.Int32(BM) + bo_[b * fx.Int32(E) + e], fx.add_offset(cnt, e)
            )
        fx.barrier()
        i0 = b * fx.Int32(RCH)
        i1 = i0 + fx.Int32(RCH)
        i1 = (i1 < TK).select(i1, TK)
        for i in range(i0 + tid, i1, fx.Int32(RNT)):
            eid = ids[i]
            pos[i] = fx.Int32(-1)
            if (eid >= fx.Int32(0)) & (eid < fx.Int32(E)):
                dest = fx.atomic_add(
                    fx.add_offset(cnt, eid),
                    fx.Int32(1),
                    syncscope=fx.rocdl.SyncScope.Workgroup,
                )
                ridx[dest] = i // fx.Int32(K)
                pos[i] = dest

    @flyc.jit
    def launch(
        IDS: fx.Pointer,
        CNT: fx.Pointer,
        BOFF: fx.Pointer,
        TST: fx.Pointer,
        RIDX: fx.Pointer,
        POS: fx.Pointer,
        TEXP: fx.Pointer,
        TK: fx.Int32,
        NB: fx.Int32,
        NTILES: fx.Int32,
        stream: fx.Stream,
    ):
        hist(IDS, CNT, TK).launch(grid=(NB, 1, 1), block=(RNT, 1, 1), stream=stream)
        scan(CNT, BOFF, TST, RIDX, TEXP, NB, NTILES).launch(
            grid=(1, 1, 1), block=(1024, 1, 1), stream=stream
        )
        scatter(IDS, BOFF, TST, RIDX, POS, TK).launch(
            grid=(NB, 1, 1), block=(RNT, 1, 1), stream=stream
        )

    return launch
