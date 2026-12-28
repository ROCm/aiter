# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""One-stage fused MoE with MXFP6 (W6A6) experts (FlyDSL, gfx950); op: aiter.ops.flydsl.fused_moe_onestage.

The MXFP8 kernel (fused_moe_onestage_mxfp8.py) with the format layer changed to E2M3. One workgroup (D / 64 waves) per
64-row block of one expert, rows in routing-sort order, on gfx950's scaled MFMA (v_mfma_scale_f32_16x16x128_f8f6f4,
both operands E2M3):

    X  [64, D]  MXFP6 rows (E8M0 scale 2^ceil(log2(amax / 7.5)) per 32 values, round-half-even, clamp 7.5),
                quantized by compile_xquant before the kernel and gathered as fp6; the X MFMA fragments are read
                from LDS once and held in registers across chunks
    for each chunk c (D / 2 wide) of the expert dim, W1 loads spread over the SwiGLU:
        G, U = X @ W1[c]                 scaled MFMA, K = D in 128-steps (2 at D 256, 4 at D 512)
        H    = swiglu(G, U)              f32 registers
        H    -> MXFP6 in registers       a 4x4 permlane transpose gives each lane a full 32-column block, encoded
                                          with v_cvt_scalef32_2xpk16_fp6_f32; one 16 B + one 8 B LDS write
        Y   += H @ W2[c]                 scaled MFMA, K = D / 2 in 128-steps
    out[token] += routing_weight * Y     bf16 atomic scatter
    16-row groups that are all padding skip their stage-1 MFMAs.

FP6 operand of the 16x16x128 MFMA: lane l, g = l // 16, holds row l % 16 and K [32g, 32g + 32) contiguous, code j at
bits [6j, 6j + 6) little-endian over 6 dwords (24 B); its scale operand is the E8M0 of (row l % 16, K block g), as
for FP8. In LDS each 32-value block keeps a 32-B slot (24 B used), so the MXFP8 tile geometry and swizzles carry over.

prepare_w() quantizes the expert weights once (quant_mx6) and preshuffles them in pairs (preshuffle_w1_pairs: a gate
and an up row group; preshuffle_w2_pairs: two row groups), 48 B per lane in 16-B sections; E8M0 scales repacked as
for MXFP8. The routing sort is fused_moe_onestage_common.sort_routes.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import Float6E2M3FN, const_expr, gpu, range_constexpr, rocdl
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
    buf_copy_store,
    ptr_buf_tensor,
)
from aiter.ops.flydsl.kernels.tensor_shim import _to_raw as _raw

FP6_MAX = 7.5


def _mx6_scale_bits(amax):
    """_mx6_scale's exponent without the f32 division, exactly: amax = m * 2^E, m in [1, 2); amax / 7.5 =
    (m / 1.875) * 2^(E - 2), whose ceil(log2) is E - 2, + 1 when m > 1.875 (mantissa bits > 0x700000).
    """
    ex = ((amax.bitcast(fx.Int32) + fx.Int32(0xFFFFF)) >> fx.Int32(23)) - fx.Int32(2)
    ex = (amax == fx.Float32(0.0)).select(fx.Int32(127), ex)
    return (ex < fx.Int32(1)).select(fx.Int32(1), ex)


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
    # D 256 holds all X fragments in registers and staggers the W1 prefetch (the tuned path); D 512's 16
    # fragments would not fit beside 8 waves' accumulators, so it reads X per K step and pipelines W1 by step
    TUNED_256 = D == 256
    assert (
        n1_per_wave == 32 and m_repeat == 4
    ), "H scale blocks are one wave's 32 columns"

    g = lane // fx.Int32(16)
    r16 = lane % fx.Int32(16)
    e = rocdl.readfirstlane(T.i32, _raw(_global_i32_at(arg_eids, bx)))
    m_row = bx * fx.Int32(BM)
    tx = fx.Int32(gpu.thread_id("x"))

    # LDS (bytes): X [BM, D] (32-B slot per 32-value fp6 block, 24 B used) | X scales [BM, D/32] | H [BM, TILE_I]
    # (same slots) | H scales [BM, TILE_I/32]
    XS_OFF = BM * D
    H_OFF = XS_OFF + BM * (D // 32)
    HS_OFF = H_OFF + BM * TILE_I
    HBUF = BM * TILE_I + BM * (
        TILE_I // 32
    )  # H is double-buffered by chunk parity: one barrier per chunk
    SCRATCH = H_OFF + 2 * HBUF  # 64 B of write sink for predicated-off lanes
    ldsw = lds_typed_ptr(lds_i32, T.i32)
    ldsb = lds_typed_ptr(lds_i32, T.i8)

    W1B, W2B = NE * 2 * INTER * D * 3 // 4, NE * D * INTER * 3 // 4  # packed fp6 bytes
    w1 = ptr_buf_tensor(
        arg_w1q, fx.Int32, unit_elems=4, num_records_bytes=fx.Int64(W1B)
    )
    # repacked scales (prepare): w1s one dwordx2 per lane per chunk [gate, up], byte ni*2+ks (MFMA opsel_a);
    # w2s one dword per lane per chunk, byte ni (MFMA opsel_b)
    w1s = ptr_buf_tensor(
        arg_w1s,
        fx.Int32,
        unit_elems=WS1,
        num_records_bytes=fx.Int64(NE * 2 * INTER * (D // 32)),
    )
    w2 = ptr_buf_tensor(
        arg_w2q, fx.Int32, unit_elems=4, num_records_bytes=fx.Int64(W2B)
    )
    w2s = ptr_buf_tensor(
        arg_w2s, fx.Int32, num_records_bytes=fx.Int64(NE * D * (INTER // 32))
    )

    def token(row_local):
        return fx.Int32(_global_i32_at(arg_mind, m_row + row_local)) & fx.Int32(
            0x00FFFFFF
        )

    # ---- X: pre-quantized by xquant (quant_mx6's rule) as 32-B slots per 32-value block (24 B of codes, byte 24 =
    # the E8M0 scale), D bytes per row; gathered here a 16-B unit per lane, units XOR-swizzled by row % 16 into LDS.
    # Padding rows (token >= ntok) load row 0; never stored out.
    NBR = D // 32  # blocks per row
    UPR = D // 16  # 16-B units per row
    SW = D // 128  # X scale words per row
    n_u = BM * UPR // NTHR
    xq6 = ptr_buf_tensor(
        arg_xq, fx.Int32, unit_elems=4, num_records_bytes=fx.Int64(i32_ntok) * D
    )
    toks = []
    for i in range_constexpr(n_u):
        c = tx + fx.Int32(i * NTHR)
        t = token(c // fx.Int32(UPR))
        toks.append((t < i32_ntok).select(t, fx.Int32(0)))
    # a 16-row group whose first row is padding is all padding (padding ends an expert's last block)
    live_tok = [
        fx.Int32(rocdl.readfirstlane(T.i32, _raw(token(fx.Int32(mi * 16)))))
        for mi in range(m_repeat)
    ]
    raw = []
    for i in range_constexpr(n_u):
        c = tx + fx.Int32(i * NTHR)
        raw.append(
            buf_copy_load(xq6, toks[i] * fx.Int32(UPR) + c % fx.Int32(UPR), fx.Int32, 4)
        )
    for i in range_constexpr(n_u):
        c = tx + fx.Int32(i * NTHR)
        row, u = c // fx.Int32(UPR), c % fx.Int32(UPR)
        xoff = row * fx.Int32(D) + (u ^ (row & fx.Int32(15))) * fx.Int32(16)
        fx.ptr_store(
            Vec.from_elements([fx.Int32(raw[i][k]) for k in range(4)], fx.Int32),
            lds_typed_ptr(lds_i32, T.i32, align=16, byte_offset=xoff),
        )
        # odd units carry their block's scale byte; even units write it to the scratch sink
        sdst = ((u & fx.Int32(1)) == fx.Int32(1)).select(
            fx.Int32(XS_OFF) + row * fx.Int32(NBR) + (u >> fx.Int32(1)),
            fx.Int32(SCRATCH) + (tx & fx.Int32(63)),
        )
        ldsb[sdst] = fx.Int8(_raw(fx.Int32(raw[i][2])))

    def lds_frag(lo_off, hi_off):
        # a lane's 24 B: 16 B at lo_off, 8 B at hi_off
        lo = Vec(
            lds_vec_load(
                lds_i32, lo_off, Vec.make_type(4, fx.Int32), fx.Int32, align=16
            )
        )
        hi = Vec(
            lds_vec_load(lds_i32, hi_off, Vec.make_type(2, fx.Int32), fx.Int32, align=8)
        )
        f = fx.make_rmem_tensor(6, fx.Int32)
        f.store(
            Vec.from_elements(
                [lo[i] for i in range(4)] + [hi[i] for i in range(2)], fx.Int32
            )
        )
        return f

    def glob_pair(b4, pi):
        # paired preshuffle (prepare): pair pi (two 16-row x 128-K fragments) is 3072 B in 3 sections of 1024 B;
        # lane l's 48 B (fragment 0's 24 B then fragment 1's) are its 16 B at section s, [16l, +16)
        d = []
        for s in range_constexpr(3):
            v = buf_copy_load(
                b4, pi * fx.Int32(192) + fx.Int32(s * 64) + lane, fx.Int32, 4
            )
            d += [v[i] for i in range(4)]
        f0 = fx.make_rmem_tensor(6, fx.Int32)
        f0.store(Vec.from_elements(d[0:6], fx.Int32))
        f1 = fx.make_rmem_tensor(6, fx.Int32)
        f1.store(Vec.from_elements(d[6:12], fx.Int32))
        return f0, f1

    shift = g * fx.Int32(8)
    _atoms = {}

    def atom_at(oa, ob):
        if (oa, ob) not in _atoms:
            _atoms[(oa, ob)] = fx.make_mma_atom(
                fx.rocdl.cdna4.MFMA_Scale(
                    16, 16, 128, Float6E2M3FN, Float6E2M3FN, opsel_a=oa, opsel_b=ob
                )
            )
        return _atoms[(oa, ob)]

    for _oa in range(4):
        for _ob in range(4):
            atom_at(_oa, _ob)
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
            # pair (gate group, up group) of row group e*I/16 + cc*TILE_I/16 + wave*2 + ni, K step ks
            bgrp = (
                e * fx.Int32(INTER // 16)
                + fx.Int32((cc * TILE_I + ni * 16) // 16)
                + wave * fx.Int32(n1_per_wave // 16)
            )
            fgp, fup = glob_pair(w1, bgrp * fx.Int32(KS1) + fx.Int32(ks))
            bg.append(fgp)
            bu.append(fup)
        return bg, bu

    def load_w1_ni(cc, ks, ni):
        bgrp = (
            e * fx.Int32(INTER // 16)
            + fx.Int32((cc * TILE_I + ni * 16) // 16)
            + wave * fx.Int32(n1_per_wave // 16)
        )
        return glob_pair(w1, bgrp * fx.Int32(KS1) + fx.Int32(ks))

    def load_w1s(cc):
        return buf_copy_load(
            w1s,
            (e * fx.Int32(n_chunks) + fx.Int32(cc)) * fx.Int32(NTHR)
            + wave * fx.Int32(64)
            + lane,
            fx.Int32,
            WS1,
        )

    def _stage1(mi, ks, a, bg, bu):
        tg = acc_g[mi]
        tu = acc_u[mi]
        # transposed: A = W1 rows (expert columns), B = X rows (tokens), so a lane's 4 accumulators
        # are 4 consecutive expert columns of one token (one 3-byte fp6 group of H)
        xb = mi * KS1 + ks
        for ni in range_constexpr(num_acc_1):
            wb = ni * KS1 + ks
            fx.gemm(
                atom_at(wb % 4, xb % 4),
                tg[ni],
                bg[ni],
                a,
                tg[ni],
                scale_a=sgw[wb // 4],
                scale_b=xsw[xb // 4],
            )
            fx.gemm(
                atom_at(wb % 4, xb % 4),
                tu[ni],
                bu[ni],
                a,
                tu[ni],
                scale_a=suw[wb // 4],
                scale_b=xsw[xb // 4],
            )

    @flyc.jit
    def _stage1_if(is_live, mi, ks, a, bg, bu):
        # runtime branch (a jit helper, so the frontend rewrites it): a 16-row group of padding skips its MFMAs
        if is_live:
            _stage1(mi, ks, a, bg, bu)

    # chunk c+1's first K step of W1 (and its scales) is issued at the end of chunk c's quantize
    pre_w1s = load_w1s(0)
    pre_w1 = load_w1(0, 0)
    live = [t < i32_ntok for t in live_tok]
    def x_frags(ks):
        xfr = []
        for mi in range_constexpr(m_repeat):
            row = fx.Int32(mi * 16) + r16
            xrow = row * fx.Int32(D)
            ub = fx.Int32(ks * 8) + g * fx.Int32(2)  # block ks*4 + g
            xfr.append(
                lds_frag(
                    xrow + (ub ^ r16) * fx.Int32(16),
                    xrow + ((ub + fx.Int32(1)) ^ r16) * fx.Int32(16),
                )
            )
        return xfr

    xfr_all = [x_frags(ks) for ks in range(KS1)] if TUNED_256 else None
    pre_ks1_0 = None  # chunk c + 1's first W1 pair, loaded at the end of chunk c (c is unrolled)
    for c in range_constexpr(n_chunks):
        # ---- stage 1: G, U for this wave's 32 gate / 32 up columns of chunk c
        for mi in range_constexpr(m_repeat):
            for ni in range_constexpr(num_acc_1):
                acc_g[mi][ni].store(zero4)
                acc_u[mi][ni].store(zero4)
        w1s_c = pre_w1s
        sgw = [fx.Int32(w1s_c[i]) for i in range(GW)]
        suw = [fx.Int32(w1s_c[GW + i]) for i in range(GW)]
        if TUNED_256:
            if c > 0:
                f1g, f1u = load_w1_ni(c, 1, 1)
                w1_ks1 = ([pre_ks1_0[0], f1g], [pre_ks1_0[1], f1u])
            else:
                w1_ks1 = load_w1(c, 1)
        w1_cur = pre_w1
        for ks in range_constexpr(KS1):
            if const_expr(TUNED_256):
                bg, bu = pre_w1 if ks == 0 else w1_ks1
                xfr = xfr_all[ks]
            else:
                # K steps software-pipelined: step ks + 1's W1 is issued before step ks's MFMAs
                w1_nxt = load_w1(c, ks + 1) if ks + 1 < KS1 else None
                bg, bu = w1_cur
                w1_cur = w1_nxt
                xfr = x_frags(ks)
            for mi in range_constexpr(m_repeat):
                a = xfr[mi]
                if const_expr(mi == 0):
                    _stage1(mi, ks, a, bg, bu)
                else:
                    _stage1_if(live[mi], mi, ks, a, bg, bu)
        # W2[c] for stage 2, issued before the H quantize so its latency hides under it
        bys = [[] for _ in range(KS2)]
        for k2 in range_constexpr(KS2):
            for np_ in range_constexpr(num_acc_y // 2):
                # pair (ni = 2np, 2np + 1) of K block c * KS2 + k2
                pgrp = (
                    e * fx.Int32(D // 32)
                    + wave * fx.Int32(ny_per_wave // 32)
                    + fx.Int32(np_)
                )
                f0, f1 = glob_pair(w2, pgrp * fx.Int32(NKB2) + fx.Int32(c * KS2 + k2))
                bys[k2] += [f0, f1]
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
        # ---- H = swiglu7(G, U) -> MXFP6 in LDS (transposed stage 1: lane (g, r16) holds token row
        # 16mi + r16, columns 32*wave + 16ni + 4g + i; a 32-column scale block is one wave's two tiles).
        hb = (
            c % 2
        ) * HBUF  # chunk c-2's stage 2 (same buffer) finished before chunk c-1's H barrier
        hrow_sw = (r16 >> fx.Int32(1)) & fx.Int32(
            7
        )  # H swizzle: 16 B unit ^ (row / 2) % 8
        hs_all = []
        for mi in range_constexpr(m_repeat):
            hs = [
                swiglu4s(
                    fx.Vector(fx.memref_load_vec(acc_g[mi][ni])),
                    fx.Vector(fx.memref_load_vec(acc_u[mi][ni])),
                    situ.neg_clamp_limit,
                )
                for ni in range_constexpr(num_acc_1)
            ]
            hs_all.append(
                [hs[ni][i] for ni in range(num_acc_1) for i in range(4)]
            )  # 8 values, ni*4 + i
            if const_expr(c + 1 < n_chunks):
                # next chunk's W1 ks0 spread over the SwiGLU instead of one burst before the barrier
                if const_expr(mi == 0):
                    nxt_w1s = load_w1s(c + 1)
                if const_expr(mi == 1):
                    nxt_p0 = load_w1_ni(c + 1, 0, 0)
                if const_expr(mi == 3):
                    nxt_p1 = load_w1_ni(c + 1, 0, 1)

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

        # 4x4 block transpose over (g, mi): afterwards slot k of lane (g, r16) holds source lane k's values of
        # row mi = g, i.e. lane (g, r16) holds all 32 columns of token row 16g + r16 (column 16ni + 4k + i)
        a = [[None] * 8 for _ in range(4)]
        for j in range(8):
            a[0][j], a[2][j] = _swap(rocdl.permlane32_swap, hs_all[0][j], hs_all[2][j])
            a[1][j], a[3][j] = _swap(rocdl.permlane32_swap, hs_all[1][j], hs_all[3][j])
        b = [[None] * 8 for _ in range(4)]
        for j in range(8):
            b[0][j], b[1][j] = _swap(rocdl.permlane16_swap, a[0][j], a[1][j])
            b[2][j], b[3][j] = _swap(rocdl.permlane16_swap, a[2][j], a[3][j])
        cols = [None] * 32
        for k in range(4):
            for ni in range(num_acc_1):
                for i in range(4):
                    cols[16 * ni + 4 * k + i] = b[k][ni * 4 + i]
        amax = cols[0].maximumf(-cols[0])
        for x in cols[1:]:
            amax = amax.maximumf(x.maximumf(-x))
        ex = _mx6_scale_bits(
            amax
        )  # 2^ceil(log2(amax / 7.5)); an all-zero block gets 127 (any scale codes 0s)
        sc = (ex << fx.Int32(23)).bitcast(fx.Float32)
        # H scales: word (block w, r16) holds byte mi; lane (g, r16) holds mi = g's
        ldsb[fx.Int32(HS_OFF + hb) + g + (wave * fx.Int32(16) + r16) * fx.Int32(4)] = (
            fx.Int8(_raw(ex))
        )
        pk = Vec(
            rocdl.cvt_scalef32_2xpk16_fp6_f32(
                ir.VectorType.get([6], T.i32),
                _raw(Vec.from_elements(cols[0::2], fx.Float32)),
                _raw(Vec.from_elements(cols[1::2], fx.Float32)),
                _raw(sc),
            )
        )
        hwords = [fx.Int32(pk[i]) for i in range(6)]
        hrow = fx.Int32(H_OFF + hb) + (g * fx.Int32(16) + r16) * fx.Int32(TILE_I)
        for jj, (w0, nw) in enumerate(((0, 4), (4, 2))):
            hoff = hrow + ((wave * fx.Int32(2) + fx.Int32(jj)) ^ hrow_sw) * fx.Int32(16)
            fx.ptr_store(
                Vec.from_elements(hwords[w0 : w0 + nw], fx.Int32),
                lds_typed_ptr(lds_i32, T.i32, align=4 * nw, byte_offset=hoff),
            )
        if c + 1 < n_chunks:
            pre_w1s = nxt_w1s
            pre_w1 = ([nxt_p0[0], nxt_p1[0]], [nxt_p0[1], nxt_p1[1]])
            if TUNED_256:
                pre_ks1_0 = load_w1_ni(c + 1, 1, 0)
        gpu.barrier()
        # ---- stage 2: Y += H @ W2[c] for this wave's 64 output columns (K = TILE_I, KS2 steps of 128)
        for k2 in range_constexpr(KS2):
            # H scale block k2 * 4 + g of row 16mi + r16: word (block, r16), byte mi
            hsw = fx.Int32(ldsw[fx.Int32((HS_OFF + hb) // 4 + k2 * 64) + lane])
            for mi in range_constexpr(m_repeat):
                row = fx.Int32(mi * 16) + r16
                hrow = fx.Int32(H_OFF + hb) + row * fx.Int32(TILE_I)
                a = lds_frag(
                    hrow + ((fx.Int32(k2 * 8) + g * fx.Int32(2)) ^ hrow_sw) * fx.Int32(16),
                    hrow
                    + ((fx.Int32(k2 * 8 + 1) + g * fx.Int32(2)) ^ hrow_sw) * fx.Int32(16),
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
def compile_mx6(*, BM, D, INTER, NE, TILE_I):
    assert D in (256, 512) and TILE_I == D // 2 and INTER % TILE_I == 0 and BM == 64
    NTHR = 64 * (D // 64)
    lds_bytes = max(
        # X, X scales, double-buffered H and its scales, 64 B write sink (SCRATCH)
        BM * D + BM * (D // 32) + 2 * (BM * TILE_I + BM * (TILE_I // 32)) + 64,
        epilog_lds_bytes(BM, D),
    )

    @fx.struct
    class SharedStorage:
        raw: fx.Array[fx.Uint8, lds_bytes, 16]

    @flyc.kernel(
        name=f"fused_moe_onestage_mxfp6_bm{BM}_d{D}_i{INTER}_ne{NE}_ti{TILE_I}",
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


def _xq_block(raw):
    """4 x 4 words of bf16 (one 32-value block) -> its 6 fp6 code words and E8M0 exponent (quant_mx6's rule)."""
    vals = []
    for v in raw:
        for k in range(4):
            w = fx.Int32(v[k])
            vals.append((w << fx.Int32(16)).bitcast(fx.Float32))
            vals.append((w & fx.Int32(-65536)).bitcast(fx.Float32))
    amax = vals[0].maximumf(-vals[0])
    for x in vals[1:]:
        amax = amax.maximumf(x.maximumf(-x))
    ex = _mx6_scale_bits(amax)
    xpk = Vec(
        rocdl.cvt_scalef32_2xpk16_fp6_f32(
            ir.VectorType.get([6], T.i32),
            _raw(Vec.from_elements(vals[0::2], fx.Float32)),
            _raw(Vec.from_elements(vals[1::2], fx.Float32)),
            _raw((ex << fx.Int32(23)).bitcast(fx.Float32)),
        )
    )
    return [fx.Int32(xpk[i]) for i in range(6)], ex


@functools.cache
def compile_xquant(D):

    @flyc.kernel(
        name=f"fused_moe_onestage_mxfp6_xquant_d{D}", known_block_size=[256, 1, 1]
    )
    def kq(arg_x: fx.Int64, arg_q: fx.Int64, i32_nblk: fx.Int32):
        tx = fx.Int32(gpu.thread_id("x"))
        bx = fx.Int32(gpu.block_id("x"))
        c = bx * fx.Int32(256) + tx
        if c < i32_nblk:
            xb = ptr_buf_tensor(
                arg_x,
                fx.Int32,
                unit_elems=4,
                num_records_bytes=fx.Int64(i32_nblk) * fx.Int64(64),
            )
            q4 = ptr_buf_tensor(
                arg_q,
                fx.Int32,
                unit_elems=4,
                num_records_bytes=fx.Int64(i32_nblk) * fx.Int64(32),
            )
            raw = [
                buf_copy_load(xb, c * fx.Int32(4) + fx.Int32(j), fx.Int32, 4)
                for j in range_constexpr(4)
            ]
            words, ex = _xq_block(raw)
            buf_copy_store(
                q4,
                c * fx.Int32(2),
                Vec.from_elements(words[0:4], fx.Int32),
                fx.Int32,
                4,
            )
            buf_copy_store(
                q4,
                c * fx.Int32(2) + fx.Int32(1),
                Vec.from_elements(words[4:6] + [ex, fx.Int32(0)], fx.Int32),
                fx.Int32,
                4,
            )

    @flyc.jit
    def run(
        arg_x: fx.Int64,
        arg_q: fx.Int64,
        i32_nblk: fx.Int32,
        i32_grid: fx.Int32,
        stream: fx.Stream,
    ):
        kq(arg_x, arg_q, i32_nblk).launch(
            grid=(fx.Int64(i32_grid), 1, 1), block=(256, 1, 1), stream=stream
        )

    return run


def quant_mx6(x: torch.Tensor):
    """x [..., K] -> (packed E2M3 uint8 [..., K * 3 / 4]: 32 codes per 24 B, code j at bits [6j, 6j + 6)
    little-endian; E8M0 exponent bytes uint8 [..., K / 32]): per block of 32 along K, scale
    2^ceil(log2(amax / 7.5)) (127 for an all-zero block), round-half-even onto the E2M3 grid, clamp 7.5.
    """
    shape = x.shape
    v = x.float().reshape(-1, 32)
    amax = v.abs().amax(1, keepdim=True)
    ex = torch.ceil(torch.log2(amax.clamp_min(1e-30) / FP6_MAX)).clamp(-126, 127)
    ex = torch.where(amax == 0, torch.zeros_like(ex), ex)
    u = v.abs() * torch.exp2(-ex)
    e = ((u.view(torch.int32) >> 23) - 127).clamp(0, 2)
    q = torch.round(u * torch.exp2(3 - e.float()))
    code = (e * 8 + q.to(torch.int32)).clamp(max=31) | torch.where(v < 0, 32, 0).to(
        torch.int32
    )
    c = code.reshape(-1, 8, 4)
    p = (
        c[..., 0] | (c[..., 1] << 6) | (c[..., 2] << 12) | (c[..., 3] << 18)
    )  # 8 x 24 bits per block
    by = torch.stack([p & 255, (p >> 8) & 255, (p >> 16) & 255], -1).to(torch.uint8)
    return (
        by.reshape(*shape[:-1], shape[-1] * 3 // 4),
        (ex + 127).to(torch.uint8).reshape(*shape[:-1], shape[-1] // 32),
    )


def prepare_w(w1: torch.Tensor, w2: torch.Tensor):
    """w1 [E, 2I, D] (gate rows then up rows), w2 [E, D, I] float -> the kernel's MXFP6 weights
    (codes and E8M0 scales, preshuffled / repacked), all expert-major."""
    w1 = w1.contiguous()
    w2 = w2.contiguous()
    w1q, w1s = quant_mx6(w1)
    w2q, w2s = quant_mx6(w2)
    return (
        preshuffle_w1_pairs(w1q),
        repack_w1s(w1s),
        preshuffle_w2_pairs(w2q),
        repack_w2s(w2s),
    )


def _lane_frags(wq):
    """[E, N, KB] packed fp6 -> [E, N/16, KB/96, 64, 24]: lane l = 16g + r16's 24 B (row r16, K block g)."""
    E, N, KB = wq.shape
    assert N % 16 == 0 and KB % 96 == 0
    t = wq.reshape(E, N // 16, 16, KB // 96, 4, 24).permute(
        0, 1, 3, 4, 2, 5
    )  # E, n16, kb, g, r16, 24
    return t.reshape(E, N // 16, KB // 96, 64, 24)


def _sections(p):
    """[..., 64, 48] -> [..., 3, 64, 16] bytes: section s holds every lane's bytes [16s, 16s + 16)."""
    return p.reshape(*p.shape[:-2], 64, 3, 16).transpose(-3, -2)


def preshuffle_w1_pairs(wq):
    """w1 [E, 2I, D*3/4] -> same shape: pairs [E, I/16, D/128] of (gate group n, up group n) at one K step, each
    3072 B as _sections of lane l's gate 24 B then up 24 B."""
    E, N, KB = wq.shape
    t = _lane_frags(wq)
    h = N // 32
    p = torch.cat([t[:, :h], t[:, h:]], -1)  # E, I/16, kb, 64, 48
    return _sections(p).contiguous().reshape(E, N, KB)


def preshuffle_w2_pairs(wq):
    """w2 [E, D, I*3/4] -> same shape: pairs [E, D/32, I/128] of row groups (2p, 2p + 1) at one chunk, each
    3072 B as _sections of lane l's group-2p 24 B then group-2p+1 24 B."""
    E, N, KB = wq.shape
    t = _lane_frags(wq)  # E, n16, c, 64, 24
    t = t.reshape(E, N // 32, 2, KB // 96, 64, 24)
    p = torch.cat([t[:, :, 0], t[:, :, 1]], -1)  # E, D/32, c, 64, 48
    return _sections(p).contiguous().reshape(E, N, KB)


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
    xq = torch.empty((M, D), dtype=torch.uint8, device=rows.device)
    nblk = M * (D // 32)
    _run_compiled(
        compile_xquant(D),
        rows.data_ptr(),
        xq.data_ptr(),
        int(nblk),
        int((nblk + 255) // 256),
        stream,
    )
    _run_compiled(
        compile_mx6(D=D, INTER=two_i // 2, NE=E, **config(D)),
        xq.data_ptr(),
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
