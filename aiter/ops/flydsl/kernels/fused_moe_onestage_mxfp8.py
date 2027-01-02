# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""One-stage fused MoE with MXFP8 experts (FlyDSL, gfx950); op: aiter.ops.flydsl.fused_moe_onestage.

One workgroup (D / 64 waves) per 64-row block of one expert, rows in routing-sort order, on gfx950's scaled MFMA
(v_mfma_scale_f32_16x16x128_f8f6f4):

    X  [64, D]  bf16 rows gathered by token and quantized to MXFP8 in the kernel (fp8 E4M3 + one E8M0
                scale per 32 values, quant_mx8's rule), into an XOR-swizzled LDS tile
    for each chunk c (D / 2 wide) of the expert dim, the next chunk's W1 and scales prefetched:
        G, U = X @ W1[c]                 scaled MFMA, K = D in 128-steps (2 at D 256, 4 at D 512)
        H    = swiglu(G, U)              f32 registers
        H    -> MXFP8 in registers       per row and 32 columns: block amax over 16 lanes, E8M0 scale
                                          2^ceil(log2(amax / 448)), fp8 to LDS
        Y   += H @ W2[c]                 scaled MFMA, K = D / 2 in 128-steps
    out[token] += routing_weight * Y     bf16 atomic scatter

Operand layout of the 16x16x128 fp8 MFMA: lane l, g = l // 16, holds row l % 16 and K bytes [16g, 16g+16)
and [64+16g, 64+16g+16) of the 128-K step; its scale operand is the E8M0 of (row l % 16, K block g).

prepare_w() quantizes the expert weights once: fp8 preshuffled so a lane's B fragment is one contiguous 16 B
load per half (preshuffle_q), E8M0 scales repacked to one dword(x2) per lane per chunk in MFMA opsel order
(repack_w1s / repack_w2s). Blocks are remapped so each XCD takes a contiguous run of sorted blocks (one
expert's blocks share an L2). The routing sort is fused_moe_onestage_common.sort_routes.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import Float8E4M3FN, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from aiter.ops.flydsl.kernels.act import situ_params
from aiter.ops.flydsl.kernels.fused_moe_onestage_common import (
    atomic_bf16_epilog,
    epilog_lds_bytes,
    repack_w1s,
    repack_w2s,
    sort_routes,
    swiglu4s,
)
from aiter.ops.flydsl.kernels.moe_2stage_a16wmix.utils import _global_i32_at
from aiter.ops.flydsl.kernels.mxfp4_gemm_common import (
    lds_typed_ptr,
    lds_vec_load,
)
from aiter.ops.flydsl.kernels.tensor_shim import (
    _run_compiled,
    buf_copy_load,
    ptr_buf_tensor,
)
from aiter.ops.flydsl.kernels.tensor_shim import _to_raw as _raw

FP8_MAX = 448.0


def _body(
    lds_i32,
    arg_xq,
    arg_w1q,
    arg_w1s,
    arg_w2q,
    arg_w2s,
    arg_eids,
    arg_mind,
    arg_sweights,
    arg_out,
    bx,
    lane,
    wave,
    i32_ntok,
    situ,
    *,
    BM,
    D,
    INTER,
    NE,
    TILE_I,
):
    NW = D // 64  # waves: 4 at D 256, 8 at D 512 (TILE_I = 32 * NW)
    NTHR = 64 * NW
    m_repeat = BM // 16
    KS1 = D // 128  # stage-1 K steps
    KS2 = TILE_I // 128  # stage-2 K steps per chunk
    NKB2 = INTER // 128  # W2 K blocks
    n1_per_wave = TILE_I // NW  # gate (and up) columns of a chunk per wave
    num_acc_1 = n1_per_wave // 16
    ny_per_wave = D // NW
    num_acc_y = ny_per_wave // 16
    n_chunks = INTER // TILE_I
    WS1 = 2 * num_acc_1 * KS1 // 4  # W1 scale dwords per lane per chunk: gate then up, byte ni * KS1 + ks
    GW = WS1 // 2
    assert (
        n1_per_wave == 32 and m_repeat == 4
    ), "H scale blocks are one wave's 32 columns"

    g = lane // fx.Int32(16)
    r16 = lane % fx.Int32(16)
    e = rocdl.readfirstlane(T.i32, _raw(_global_i32_at(arg_eids, bx)))
    m_row = bx * fx.Int32(BM)
    tx = fx.Int32(gpu.thread_id("x"))

    # LDS (bytes): X [BM, D] fp8 | X scales [BM, D/32] | H [BM, TILE_I] fp8 | H scales [BM, TILE_I/32]
    XS_OFF = BM * D
    H_OFF = XS_OFF + BM * (D // 32)
    HS_OFF = H_OFF + BM * TILE_I
    HBUF = BM * TILE_I + BM * (
        TILE_I // 32
    )  # H is double-buffered by chunk parity: one barrier per chunk
    ldsw = lds_typed_ptr(lds_i32, T.i32)
    ldsb = lds_typed_ptr(lds_i32, T.i8)

    ntok = fx.Int64(i32_ntok)
    xq = ptr_buf_tensor(
        arg_xq, fx.Int32, unit_elems=4, num_records_bytes=ntok * (D * 2)
    )  # bf16 rows
    w1 = ptr_buf_tensor(
        arg_w1q, fx.Int32, unit_elems=4, num_records_bytes=fx.Int64(NE * 2 * INTER * D)
    )
    # repacked scales (prepare): w1s WS1 dwords per lane per chunk [gate.., up..], byte ni*KS1+ks (MFMA opsel_a);
    # w2s one dword per lane per chunk and K step, byte ni (MFMA opsel_b)
    w1s = ptr_buf_tensor(
        arg_w1s,
        fx.Int32,
        unit_elems=WS1,
        num_records_bytes=fx.Int64(NE * 2 * INTER * (D // 32)),
    )
    w2 = ptr_buf_tensor(
        arg_w2q, fx.Int32, unit_elems=4, num_records_bytes=fx.Int64(NE * D * INTER)
    )
    w2s = ptr_buf_tensor(
        arg_w2s, fx.Int32, num_records_bytes=fx.Int64(NE * D * (INTER // 32))
    )

    def token(row_local):
        return fx.Int32(_global_i32_at(arg_mind, m_row + row_local)) & fx.Int32(
            0x00FFFFFF
        )

    # ---- X: bf16 rows gathered and quantized to MXFP8 here (quant_mx8's rule), a thread per 32-element block.
    # Padding rows (token >= ntok) load row 0; never stored out.
    NBR = D // 32  # blocks per row
    n_b = BM * NBR // NTHR
    SW = D // 128  # X scale words per row
    toks = []
    for i in range_constexpr(n_b):
        c = tx + fx.Int32(i * NTHR)
        t = token(c // fx.Int32(NBR))
        toks.append((t < i32_ntok).select(t, fx.Int32(0)))
    raw = []
    for i in range_constexpr(n_b):
        c = tx + fx.Int32(i * NTHR)
        b = c % fx.Int32(NBR)
        words = []
        for j in range_constexpr(4):
            v = buf_copy_load(
                xq,
                toks[i] * fx.Int32(D // 8) + b * fx.Int32(4) + fx.Int32(j),
                fx.Int32,
                4,
            )
            words += [fx.Int32(v[k]) for k in range(4)]
        raw.append(words)
    v2i16 = T.vec(2, T.i16)
    for i in range_constexpr(n_b):
        c = tx + fx.Int32(i * NTHR)
        row, b = c // fx.Int32(NBR), c % fx.Int32(NBR)
        vals = []
        for w in raw[i]:
            vals.append((w << fx.Int32(16)).bitcast(fx.Float32))
            vals.append((w & fx.Int32(-65536)).bitcast(fx.Float32))
        amax = vals[0].maximumf(-vals[0])
        for x in vals[1:]:
            amax = amax.maximumf(x.maximumf(-x))
        xb = (amax / fx.Float32(FP8_MAX)).bitcast(fx.Int32)
        ex = (xb + fx.Int32(0x7FFFFF)) >> fx.Int32(23)
        ex = (amax == fx.Float32(0.0)).select(fx.Int32(127), ex)
        ex = (ex < fx.Int32(1)).select(fx.Int32(1), ex)
        sc = (ex << fx.Int32(23)).bitcast(fx.Float32)
        qs = []
        for k in range_constexpr(8):
            q = rocdl.cvt_scalef32_pk_fp8_f32(
                v2i16,
                _raw(fx.full(2, 0, fx.Int16)),
                _raw(vals[4 * k]),
                _raw(vals[4 * k + 1]),
                _raw(sc),
                False,
            )
            q = rocdl.cvt_scalef32_pk_fp8_f32(
                v2i16, q, _raw(vals[4 * k + 2]), _raw(vals[4 * k + 3]), _raw(sc), True
            )
            qs.append(Vec(q).bitcast(fx.Int32)[0])
        for jj in range_constexpr(2):
            # XOR swizzle of 16 B units by row % 16: the 16 rows a 16-lane group reads spread over all banks
            piece = b * fx.Int32(2) + fx.Int32(jj)
            xoff = row * fx.Int32(D) + (piece ^ (row & fx.Int32(15))) * fx.Int32(16)
            fx.ptr_store(
                Vec.from_elements(
                    [fx.Int32(qs[4 * jj + k]) for k in range(4)], fx.Int32
                ),
                lds_typed_ptr(lds_i32, T.i32, align=16, byte_offset=xoff),
            )
        ldsb[fx.Int32(XS_OFF) + row * fx.Int32(NBR) + b] = fx.Int8(_raw(ex))

    def lds_frag(lo_off, hi_off):
        lo = Vec(
            lds_vec_load(
                lds_i32, lo_off, Vec.make_type(4, fx.Int32), fx.Int32, align=16
            )
        )
        hi = Vec(
            lds_vec_load(
                lds_i32, hi_off, Vec.make_type(4, fx.Int32), fx.Int32, align=16
            )
        )
        f = fx.make_rmem_tensor(8, fx.Int32)
        f.store(
            Vec.from_elements(
                [lo[i] for i in range(4)] + [hi[i] for i in range(4)], fx.Int32
            )
        )
        return f

    def glob_frag(buf, unit16):
        # preshuffled (prepare): a 16-row x 128-K fragment is 2 KB, lo half then hi half, lane-contiguous 16 B
        lo = buf_copy_load(buf, unit16, fx.Int32, 4)
        hi = buf_copy_load(buf, unit16 + fx.Int32(64), fx.Int32, 4)
        f = fx.make_rmem_tensor(8, fx.Int32)
        f.store(
            Vec.from_elements(
                [lo[i] for i in range(4)] + [hi[i] for i in range(4)], fx.Int32
            )
        )
        return f

    shift = g * fx.Int32(8)
    _atoms = {}

    def atom_at(oa, ob):
        if (oa, ob) not in _atoms:
            _atoms[(oa, ob)] = fx.make_mma_atom(
                fx.rocdl.cdna4.MFMA_Scale(
                    16, 16, 128, Float8E4M3FN, Float8E4M3FN, opsel_a=oa, opsel_b=ob
                )
            )
        return _atoms[(oa, ob)]

    zero4 = fx.full(4, 0.0, fx.Float32)
    acc_y = [
        [fx.make_rmem_tensor(4, fx.Float32) for _ in range(num_acc_y)]
        for _ in range(m_repeat)
    ]
    for mi in range_constexpr(m_repeat):
        for ni in range_constexpr(num_acc_y):
            acc_y[mi][ni].store(zero4)
    acc_g = [
        [fx.make_rmem_tensor(4, fx.Float32) for _ in range(num_acc_1)]
        for _ in range(m_repeat)
    ]
    acc_u = [
        [fx.make_rmem_tensor(4, fx.Float32) for _ in range(num_acc_1)]
        for _ in range(m_repeat)
    ]
    rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()
    # X scales for the whole kernel in m_repeat * KS1 / 4 dwords: byte mi * KS1 + ks (MFMA opsel_b)
    xsw = []
    for h in range_constexpr(m_repeat * KS1 // 4):
        wv = fx.Int32(0)
        for j in range_constexpr(4):
            mi, ks = (4 * h + j) // KS1, (4 * h + j) % KS1
            row = fx.Int32(mi * 16) + r16
            b = (
                fx.Int32(
                    ldsw[fx.Int32(XS_OFF // 4) + row * fx.Int32(SW) + fx.Int32(ks)]
                )
                >> shift
            ) & fx.Int32(0xFF)
            wv = wv | (b << fx.Int32(8 * j)) if j else b
        xsw.append(wv)

    def load_w1(cc, ks):
        bg, bu = [], []
        for ni in range_constexpr(num_acc_1):
            # 16-row group of gate row e*2I + cc*TILE_I + wave*32 + ni*16 (+ I for up); fragment = group*KS1 + ks
            bgrp = (
                e * fx.Int32(2 * INTER // 16)
                + fx.Int32((cc * TILE_I + ni * 16) // 16)
                + wave * fx.Int32(n1_per_wave // 16)
            )
            fg = (bgrp * fx.Int32(KS1) + fx.Int32(ks)) * fx.Int32(128) + lane
            fu = fg + fx.Int32((INTER // 16) * KS1 * 128)
            bg.append(glob_frag(w1, fg))
            bu.append(glob_frag(w1, fu))
        return bg, bu

    def load_w1s(cc):
        return buf_copy_load(
            w1s,
            (e * fx.Int32(n_chunks) + fx.Int32(cc)) * fx.Int32(NTHR)
            + wave * fx.Int32(64)
            + lane,
            fx.Int32,
            WS1,
        )

    # chunk c+1's first K step of W1 (and its scales) is issued at the end of chunk c's quantize
    pre_w1s = load_w1s(0)
    pre_w1 = load_w1(0, 0)
    for c in range_constexpr(n_chunks):
        # ---- stage 1: G, U for this wave's 32 gate / 32 up columns of chunk c
        for mi in range_constexpr(m_repeat):
            for ni in range_constexpr(num_acc_1):
                acc_g[mi][ni].store(zero4)
                acc_u[mi][ni].store(zero4)
        w1s_c = pre_w1s
        sgw = [fx.Int32(w1s_c[i]) for i in range(GW)]
        suw = [fx.Int32(w1s_c[GW + i]) for i in range(GW)]
        hs_all, amaxes = [], []
        # K steps software-pipelined: step ks + 1's W1 is issued before step ks's MFMAs
        w1_cur = pre_w1
        for ks in range_constexpr(KS1):
            w1_nxt = load_w1(c, ks + 1) if ks + 1 < KS1 else None
            bg, bu = w1_cur
            for mi in range_constexpr(m_repeat):
                row = fx.Int32(mi * 16) + r16
                xrow = row * fx.Int32(D)
                a = lds_frag(
                    xrow + ((fx.Int32(ks * 8) + g) ^ r16) * fx.Int32(16),
                    xrow + ((fx.Int32(ks * 8 + 4) + g) ^ r16) * fx.Int32(16),
                )
                # transposed: A = W1 rows (expert columns), B = X rows (tokens), so a lane's 4 accumulators
                # are 4 consecutive expert columns of one token (packs to one fp8 dword for H)
                xb = mi * KS1 + ks
                for ni in range_constexpr(num_acc_1):
                    wb = ni * KS1 + ks
                    fx.gemm(
                        atom_at(wb % 4, xb % 4),
                        acc_g[mi][ni],
                        bg[ni],
                        a,
                        acc_g[mi][ni],
                        scale_a=sgw[wb // 4],
                        scale_b=xsw[xb // 4],
                    )
                    fx.gemm(
                        atom_at(wb % 4, xb % 4),
                        acc_u[mi][ni],
                        bu[ni],
                        a,
                        acc_u[mi][ni],
                        scale_a=suw[wb // 4],
                        scale_b=xsw[xb // 4],
                    )
            w1_cur = w1_nxt
        # W2[c] for stage 2, issued before the H quantize so its latency hides under it
        bys = [[None] * num_acc_y for _ in range(KS2)]
        for k2 in range_constexpr(KS2):
            for ni in range_constexpr(num_acc_y):
                ngrp = (
                    e * fx.Int32(D // 16)
                    + wave * fx.Int32(ny_per_wave // 16)
                    + fx.Int32(ni)
                )
                bys[k2][ni] = glob_frag(
                    w2,
                    (ngrp * fx.Int32(NKB2) + fx.Int32(c * KS2 + k2)) * fx.Int32(128)
                    + lane,
                )
        sbw = [
            fx.Int32(
                w2s[
                    (
                        ((e * fx.Int32(n_chunks) + fx.Int32(c)) * fx.Int32(NW) + wave)
                        * fx.Int32(KS2)
                        + fx.Int32(k2)
                    )
                    * fx.Int32(64)
                    + lane
                ]
            )
            for k2 in range(KS2)
        ]
        # ---- H = swiglu7(G, U) -> MXFP8 in LDS (transposed stage 1: lane (g, r16) holds token row
        # 16mi + r16, columns 32*wave + 16ni + 4g + i; a 32-column scale block is one wave's two tiles).
        hb = (
            c % 2
        ) * HBUF  # chunk c-2's stage 2 (same buffer) finished before chunk c-1's H barrier
        hrow_sw = (r16 >> fx.Int32(1)) & fx.Int32(
            7
        )  # H swizzle: 16 B unit ^ (row / 2) % 8
        for mi in range_constexpr(m_repeat):
            hs = [
                swiglu4s(
                    fx.Vector(fx.memref_load_vec(acc_g[mi][ni])),
                    fx.Vector(fx.memref_load_vec(acc_u[mi][ni])),
                    situ.neg_clamp_limit,
                )
                for ni in range_constexpr(num_acc_1)
            ]
            # lane (g, r16): token row 16mi + r16, columns 32*wave + 16ni + 4g + i; block = wave's 32 columns
            amax = hs[0][0].maximumf(-hs[0][0])
            for ni in range_constexpr(num_acc_1):
                for i in range_constexpr(4):
                    if ni + i > 0:
                        amax = amax.maximumf(hs[ni][i].maximumf(-hs[ni][i]))
            hs_all.append(hs)
            amaxes.append(amax)

        def _swap(fn, x, y):
            pr = fn(
                ir.Type.parse("!llvm.struct<(i32, i32)>"),
                _raw(x.bitcast(fx.Int32)),
                _raw(y.bitcast(fx.Int32)),
                False,
                True,
            )
            return (
                fx.Int32(llvm.extractvalue(T.i32, pr, [0])).bitcast(fx.Float32),
                fx.Int32(llvm.extractvalue(T.i32, pr, [1])).bitcast(fx.Float32),
            )

        # reduce-scatter over the 4 lane rows (g) of all 4 mi at once: row g ends with mi = g's block amax
        x0, x1 = _swap(
            rocdl.permlane16_swap, amaxes[0], amaxes[1]
        )  # rows [a01, b01, a23, b23]
        y0, y1 = _swap(rocdl.permlane16_swap, amaxes[2], amaxes[3])
        p01 = x0.maximumf(x1)
        p23 = y0.maximumf(y1)
        z0, z1 = _swap(rocdl.permlane32_swap, p01, p23)  # rows [a, b, c, d] halves
        amax = z0.maximumf(z1)
        # 2^ceil(log2(amax/448)) on the f32 bits; clamp to >= 1 (amax = 0 quantizes 0s at any scale)
        xb = (amax * fx.Float32(1.0 / FP8_MAX)).bitcast(fx.Int32)
        ex = (xb + fx.Int32(0x7FFFFF)) >> fx.Int32(23)
        ex = (ex < fx.Int32(1)).select(fx.Int32(1), ex)
        sc = (ex << fx.Int32(23)).bitcast(
            fx.Float32
        )  # 2^(ex - 127): the cvt divides by it
        # H scales: word (block w, r16) holds byte mi; lane (g, r16) holds mi = g's
        ldsb[fx.Int32(HS_OFF + hb) + g + (wave * fx.Int32(16) + r16) * fx.Int32(4)] = (
            fx.Int8(_raw(ex))
        )
        # broadcast row mi's scale to every row
        v0, v1 = _swap(rocdl.permlane32_swap, sc, sc)  # [s0 s1 s0 s1], [s2 s3 s2 s3]
        s0, s1 = _swap(rocdl.permlane16_swap, v0, v0)
        s2, s3 = _swap(rocdl.permlane16_swap, v1, v1)
        scs = [s0, s1, s2, s3]
        v2i16 = T.vec(2, T.i16)
        for mi in range_constexpr(m_repeat):
            hs = hs_all[mi]
            sc = scs[mi]
            row = fx.Int32(mi * 16) + r16
            for ni in range_constexpr(num_acc_1):
                q = rocdl.cvt_scalef32_pk_fp8_f32(
                    v2i16,
                    llvm.mlir_poison(v2i16),
                    _raw(hs[ni][0]),
                    _raw(hs[ni][1]),
                    _raw(sc),
                    False,
                )
                q = rocdl.cvt_scalef32_pk_fp8_f32(
                    v2i16, q, _raw(hs[ni][2]), _raw(hs[ni][3]), _raw(sc), True
                )
                q = Vec(q).bitcast(fx.Int32)[0]
                unit = (wave * fx.Int32(2) + fx.Int32(ni)) ^ hrow_sw
                ldsw[
                    (
                        fx.Int32(H_OFF + hb)
                        + row * fx.Int32(TILE_I)
                        + unit * fx.Int32(16)
                    )
                    // fx.Int32(4)
                    + g
                ] = q
        if c + 1 < n_chunks:
            pre_w1s = load_w1s(c + 1)
            pre_w1 = load_w1(c + 1, 0)
        gpu.barrier()
        # ---- stage 2: Y += H @ W2[c] for this wave's 64 output columns (K = TILE_I, KS2 steps of 128)
        for k2 in range_constexpr(KS2):
            # H scale block k2 * 4 + g of row 16mi + r16: word (block, r16), byte mi
            hsw = fx.Int32(ldsw[fx.Int32((HS_OFF + hb) // 4 + k2 * 64) + lane])
            for mi in range_constexpr(m_repeat):
                row = fx.Int32(mi * 16) + r16
                hrow = fx.Int32(H_OFF + hb) + row * fx.Int32(TILE_I)
                a = lds_frag(
                    hrow + ((fx.Int32(k2 * 8) + g) ^ hrow_sw) * fx.Int32(16),
                    hrow + ((fx.Int32(k2 * 8 + 4) + g) ^ hrow_sw) * fx.Int32(16),
                )
                for ni in range_constexpr(num_acc_y):
                    fx.gemm(
                        atom_at(mi, ni),
                        acc_y[mi][ni],
                        a,
                        bys[k2][ni],
                        acc_y[mi][ni],
                        scale_a=hsw,
                        scale_b=sbw[k2],
                    )

    gpu.barrier()
    accm = [
        [acc_y[i][j].load().ir_value() for j in range(num_acc_y)]
        for i in range(m_repeat)
    ]
    atomic_bf16_epilog(
        lds_i32,
        accm,
        arg_out,
        arg_mind,
        arg_sweights,
        m_row,
        wave,
        lane,
        i32_ntok,
        BM,
        D,
    )


@functools.cache
def compile_mx8(*, BM, D, INTER, NE, TILE_I):
    assert D in (256, 512) and TILE_I == D // 2 and INTER % TILE_I == 0 and BM == 64
    NTHR = 64 * (D // 64)
    lds_bytes = max(
        BM * D + BM * (D // 32) + 2 * (BM * TILE_I + BM * (TILE_I // 32)),
        epilog_lds_bytes(BM, D),
    )

    @fx.struct
    class SharedStorage:
        raw: fx.Array[fx.Uint8, lds_bytes, 16]

    @flyc.kernel(
        name=f"fused_moe_onestage_mxfp8_bm{BM}_d{D}_i{INTER}_ne{NE}_ti{TILE_I}",
        known_block_size=[NTHR, 1, 1],
    )
    def kernel(
        arg_xq: fx.Int64,
        arg_w1q: fx.Int64,
        arg_w1s: fx.Int64,
        arg_w2q: fx.Int64,
        arg_w2s: fx.Int64,
        arg_eids: fx.Int64,
        arg_cumsum: fx.Int64,
        arg_mind: fx.Int64,
        arg_sweights: fx.Int64,
        i32_ntok: fx.Int32,
        f32_limit: fx.Float32,
        arg_out: fx.Int64,
    ):
        lds_raw_ptr = fx.SharedAllocator().allocate(SharedStorage).peek().raw.ptr
        lds_i32 = fx.Int32(fx.ptrtoint(lds_raw_ptr))
        tx = fx.Int32(gpu.thread_id("x"))
        bx = fx.Int32(gpu.block_id("x"))
        lane = tx % 64
        wave = rocdl.readfirstlane(T.i32, tx // 64)
        bound = _global_i32_at(arg_cumsum, fx.Int32(0)) // fx.Int32(BM)
        if bx < bound:
            # XCD-aware remap over the live count (raw-id exit above): hardware deals bx to XCD bx % 8;
            # give XCD x a contiguous run of sorted blocks so one expert's blocks share one L2.
            q = bound // fx.Int32(8)
            r = bound % fx.Int32(8)
            xcd = bx % fx.Int32(8)
            xr = (xcd < r).select(xcd, r)
            lbx = xcd * q + xr + bx // fx.Int32(8)
            lbx = rocdl.readfirstlane(T.i32, _raw(lbx))
            one = fx.Float32(1.0)
            situ = situ_params(one, one, one, one, f32_limit)
            _body(
                lds_i32,
                arg_xq,
                arg_w1q,
                arg_w1s,
                arg_w2q,
                arg_w2s,
                arg_eids,
                arg_mind,
                arg_sweights,
                arg_out,
                fx.Int32(lbx),
                lane,
                wave,
                i32_ntok,
                situ,
                BM=BM,
                D=D,
                INTER=INTER,
                NE=NE,
                TILE_I=TILE_I,
            )

    @flyc.jit
    def launch(
        arg_xq: fx.Int64,
        arg_w1q: fx.Int64,
        arg_w1s: fx.Int64,
        arg_w2q: fx.Int64,
        arg_w2s: fx.Int64,
        arg_eids: fx.Int64,
        arg_cumsum: fx.Int64,
        arg_mind: fx.Int64,
        arg_sweights: fx.Int64,
        i32_ntok: fx.Int32,
        i32_grid: fx.Int32,
        f32_limit: fx.Float32,
        arg_out: fx.Int64,
        stream: fx.Stream,
    ):
        kernel(
            arg_xq,
            arg_w1q,
            arg_w1s,
            arg_w2q,
            arg_w2s,
            arg_eids,
            arg_cumsum,
            arg_mind,
            arg_sweights,
            i32_ntok,
            f32_limit,
            arg_out,
            value_attrs={"rocdl.waves_per_eu": 2},
        ).launch(grid=(fx.Int64(i32_grid), 1, 1), block=(NTHR, 1, 1), stream=stream)

    # SLP off: keep the swiglu VOP2 (packed f32 does not issue beside the other wave's MFMAs)
    launch.compile_hints = {
        **launch.compile_hints,
        "llvm_options": {"slp-threshold": 100000},
    }
    return launch


CONFIG = {"BM": 64, "TILE_I": 128}


def config(D):
    """TILE_I = 32 columns (one H scale block) per wave: 128 at D 256, 256 at D 512."""
    return {**CONFIG, "TILE_I": D // 2}


def quant_mx8(x: torch.Tensor):
    """x [..., K] -> (fp8 E4M3 [..., K], E8M0 exponent bytes uint8 [..., K/32]): per block of 32 along K,
    scale 2^ceil(log2(amax / 448)) (the OCP MX convention), values rounded to nearest.
    """
    shape = x.shape
    v = x.float().reshape(-1, 32)
    amax = v.abs().amax(1, keepdim=True)
    ex = torch.ceil(torch.log2(amax.clamp_min(1e-30) / FP8_MAX)).clamp(-126, 127)
    ex = torch.where(amax == 0, torch.zeros_like(ex), ex)
    q = (
        (v / torch.exp2(ex))
        .clamp(-FP8_MAX, FP8_MAX)
        .to(torch.float8_e4m3fn)
        .reshape(shape)
    )
    return q, (ex + 127).to(torch.uint8).reshape(*shape[:-1], shape[-1] // 32)


def prepare_w(w1: torch.Tensor, w2: torch.Tensor):
    """w1 [E, 2I, D] (gate rows then up rows), w2 [E, D, I] float -> the kernel's MXFP8 weights
    (codes and E8M0 scales, preshuffled / repacked), all expert-major."""
    w1 = w1.contiguous()
    w2 = w2.contiguous()
    w1q, w1s = quant_mx8(w1)
    w2q, w2s = quant_mx8(w2)
    return preshuffle_q(w1q), repack_w1s(w1s), preshuffle_q(w2q), repack_w2s(w2s)


def preshuffle_q(wq):
    """[E, N, K] fp8 -> same shape, each 16-row x 128-K block stored as [half 2, g 4, r16 16, 16 B]: the MFMA
    fragment of lane l = 16g + r16 (row r16, K bytes [16g, +16) and [64 + 16g, +16)) is bytes [16l, +16) of the
    block's first 1 KB (lo) and of its second (hi). Blocks ordered [E, N/16, K/128]."""
    E, N, K = wq.shape
    assert N % 16 == 0 and K % 128 == 0
    t = wq.view(torch.uint8).reshape(
        E, N // 16, 16, K // 128, 2, 4, 16
    )  # E, n16, r16, kb, half, g, b
    t = t.permute(0, 1, 3, 4, 5, 2, 6).contiguous()  # E, n16, kb, half, g, r16, b
    return t.reshape(E, N, K).view(wq.dtype)


def moe(rows, prepared, topk_weight, topk_ids, out, swiglu_limit, stream) -> None:
    """out [M, D] bf16 = sum_k topk_weight[m, k] * expert_{topk_ids[m, k]}(rows[m]); rows [M, D] bf16, prepared
    = prepare_w(...), topk_weight [M, K] f32, topk_ids [M, K] int32, all contiguous (the op checks them).
    """
    w1q, w1s, w2q, w2s = prepared
    M, D = rows.shape
    E, two_i, _ = w1q.shape
    sorted_ids, sorted_weights, sorted_experts, num_valid = sort_routes(
        topk_ids, topk_weight, E, CONFIG["BM"], out, stream
    )
    _run_compiled(
        compile_mx8(D=D, INTER=two_i // 2, NE=E, **config(D)),
        rows.data_ptr(),
        w1q.data_ptr(),
        w1s.data_ptr(),
        w2q.data_ptr(),
        w2s.data_ptr(),
        sorted_experts.data_ptr(),
        num_valid.data_ptr(),
        sorted_ids.data_ptr(),
        sorted_weights.data_ptr(),
        int(M),
        int(sorted_experts.numel()),
        float(swiglu_limit),
        out.data_ptr(),
        stream,
    )
