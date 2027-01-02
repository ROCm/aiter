# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""One-stage fused MoE with MXFP8 experts (FlyDSL, gfx950); op: aiter.ops.flydsl.fused_moe_onestage.

One workgroup (D / 64 waves) per 64-row block of one expert, rows in routing-sort order, on gfx950's scaled MFMA
(v_mfma_scale_f32_16x16x128_f8f6f4):

    X  [64, D]  bf16 rows gathered by token and quantized to MXFP8 in the kernel (fp8 E4M3 + one E8M0
                scale per 32 values, quant_mx8's rule), into an XOR-swizzled LDS tile
    phase A, for each chunk c (D / 2 wide) of the expert dim:
        G, U = X @ W1[c]                 scaled MFMA, K = D in 128-steps (2 at D 256, 4 at D 512)
        H    = swiglu(G, U)              f32 registers
        H[c] -> MXFP8 in LDS             per row and 32 columns: block amax over 16 lanes, E8M0 scale
                                          2^ceil(log2(amax / 448)); every chunk's H stays in LDS, the
                                          last chunk's over the (by then consumed) X tile
    phase B, for each chunk c:
        Y   += H[c] @ W2[c]              scaled MFMA, K = D / 2 in 128-steps
    out[token] += routing_weight * Y     bf16 atomic scatter

Only one phase's accumulators (G, U or Y) are live at a time, which removes the register spills D 512 had with
both live and leaves registers for a deeper weight prefetch: the K steps of each phase form one flat software pipeline, W1
fragments and scales issued PD1 steps ahead, W2 PD2 steps ahead, the first W2 steps issued during phase A's last
chunk. Each weight fragment load puts its wave-uniform fragment offset in the buffer soffset and shares one
per-lane voffset.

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
from aiter.ops.flydsl.kernels import buffer_ops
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


PD1 = 2  # W1 K steps in flight ahead (phase A)
PD2 = 3  # W2 K steps in flight ahead (phase B)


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
    # W1 scale dwords per lane per chunk: gate then up, byte ni * KS1 + ks
    WS1 = 2 * num_acc_1 * KS1 // 4
    GW = WS1 // 2
    assert (
        n1_per_wave == 32 and m_repeat == 4
    ), "H scale blocks are one wave's 32 columns"

    g = lane // fx.Int32(16)
    r16 = lane % fx.Int32(16)
    e = rocdl.readfirstlane(T.i32, _raw(_global_i32_at(arg_eids, bx)))
    m_row = bx * fx.Int32(BM)
    tx = fx.Int32(gpu.thread_id("x"))

    # LDS (bytes): X [BM, D] fp8 | X scales [BM, D/32] | per chunk c < n_chunks - 1: H [BM, TILE_I] fp8 then
    # H scales [BM, TILE_I/32]. The last chunk's H and H scales go at offset 0, over X (see h_base).
    XS_OFF = BM * D
    H_OFF = XS_OFF + BM * (D // 32)
    HBUF = BM * TILE_I + BM * (TILE_I // 32)  # one chunk's H + H scales
    ldsw = lds_typed_ptr(lds_i32, T.i32)
    ldsb = lds_typed_ptr(lds_i32, T.i8)

    ntok = fx.Int64(i32_ntok)
    xq = ptr_buf_tensor(
        arg_xq, fx.Int32, unit_elems=4, num_records_bytes=ntok * (D * 2)
    )  # bf16 rows

    # Weights through legacy buffer_ops descriptors: their buffer_load takes an soffset operand, which
    # tensor_shim's buf_copy_load lacks; glob_frag / load_w1s / load_w2 put the wave-uniform offset there.
    # Repacked scales (prepare_w): w1s WS1 dwords per lane per chunk [gate.., up..], byte ni*KS1+ks (MFMA
    # opsel_a); w2s one dword per lane per chunk and K step, byte ni (MFMA opsel_b).
    w1r = buffer_ops.create_buffer_resource_from_addr(
        _raw(arg_w1q), num_records_bytes=NE * 2 * INTER * D
    )
    w1sr = buffer_ops.create_buffer_resource_from_addr(
        _raw(arg_w1s), num_records_bytes=NE * 2 * INTER * (D // 32)
    )
    w2r = buffer_ops.create_buffer_resource_from_addr(
        _raw(arg_w2q), num_records_bytes=NE * D * INTER
    )
    w2sr = buffer_ops.create_buffer_resource_from_addr(
        _raw(arg_w2s), num_records_bytes=NE * D * (INTER // 32)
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

    lane4 = lane * fx.Int32(4)  # one shared voffset (dwords): lane * 16 B

    def gload4(rsrc, soff_bytes, imm_dw=0):
        # buffer_ops: dwordx4 load with soff_bytes in soffset (wave-uniform) and lane * 16 B (+ imm_dw) in voffset
        return Vec(
            buffer_ops.buffer_load(
                rsrc,
                lane4 + fx.Int32(imm_dw) if imm_dw else lane4,
                vec_width=4,
                dtype=T.i32,
                soffset_bytes=soff_bytes,
            )
        )

    def glob_frag(rsrc, frag_idx):
        # preshuffled (prepare_w): a 16-row x 128-K fragment is 2 KB, lo half then hi half, lane-contiguous 16 B;
        # frag_idx (wave-uniform) goes to soffset, the lane part is one shared voffset
        soff = frag_idx * fx.Int32(2048)
        lo = gload4(rsrc, soff)
        hi = gload4(rsrc, soff, 256)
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
            fg = bgrp * fx.Int32(KS1) + fx.Int32(ks)
            fu = fg + fx.Int32((INTER // 16) * KS1)
            bg.append(glob_frag(w1r, fg))
            bu.append(glob_frag(w1r, fu))
        return bg, bu

    def load_w1s(cc):
        assert WS1 == 4
        return gload4(
            w1sr,
            ((e * fx.Int32(n_chunks) + fx.Int32(cc)) * fx.Int32(NTHR // 64) + wave)
            * fx.Int32(64 * 16),
        )

    xbase = [
        [
            r16 * fx.Int32(D) + ((fx.Int32(p * 8 + h * 4) + g) ^ r16) * fx.Int32(16)
            for h in range(2)
        ]
        for p in range(2)
    ]

    # Phase A: stage 1 (G, U, swiglu, H quantize) of every chunk, H of all chunks kept in LDS (chunk n-1's in
    # the X region once X is consumed). Phase B: Y += H @ W2 over all chunks. Each phase holds only its own
    # accumulators, so the freed registers carry a deeper weight prefetch.
    def h_base(cc):
        return H_OFF + cc * HBUF if cc + 1 < n_chunks else 0

    def load_w2(cc, k2):
        # buffer_ops: one scale dword per lane, the wave-uniform (chunk, wave, K step) offset in soffset
        sb = fx.Int32(
            buffer_ops.buffer_load(
                w2sr,
                lane,
                vec_width=1,
                dtype=T.i32,
                soffset_bytes=(
                    ((e * fx.Int32(n_chunks) + fx.Int32(cc)) * fx.Int32(NW) + wave)
                    * fx.Int32(KS2)
                    + fx.Int32(k2)
                )
                * fx.Int32(64 * 4),
            )
        )
        frs = []
        for ni in range_constexpr(num_acc_y):
            ngrp = (
                e * fx.Int32(D // 16)
                + wave * fx.Int32(ny_per_wave // 16)
                + fx.Int32(ni)
            )
            frs.append(glob_frag(w2r, ngrp * fx.Int32(NKB2) + fx.Int32(cc * KS2 + k2)))
        return frs, sb

    # Weight loads in flight, keyed by flat K step: issue1(i) / issue2(i) issue step i of phase A / B
    steps1 = [(cc, kk) for cc in range(n_chunks) for kk in range(KS1)]
    steps2 = [(cc, kk) for cc in range(n_chunks) for kk in range(KS2)]
    q1, q1s, q2 = {}, {}, {}

    def issue1(i):
        if i < len(steps1):
            cc, kk = steps1[i]
            if kk == 0:
                q1s[cc] = load_w1s(cc)
            q1[i] = load_w1(cc, kk)

    def issue2(i):
        if i < len(steps2):
            q2[i] = load_w2(*steps2[i])

    for i in range(PD1):
        issue1(i)
    hrow_sw = (r16 >> fx.Int32(1)) & fx.Int32(7)  # H swizzle: 16 B unit ^ (row / 2) % 8
    hbase = [
        r16 * fx.Int32(TILE_I) + ((fx.Int32(h * 4) + g) ^ hrow_sw) * fx.Int32(16)
        for h in range(2)
    ]
    v2i16 = T.vec(2, T.i16)
    for c in range_constexpr(n_chunks):
        for mi in range_constexpr(m_repeat):
            for ni in range_constexpr(num_acc_1):
                acc_g[mi][ni].store(zero4)
                acc_u[mi][ni].store(zero4)
        w1s_c = q1s.pop(c)
        sgw = [fx.Int32(w1s_c[i]) for i in range(GW)]
        suw = [fx.Int32(w1s_c[GW + i]) for i in range(GW)]
        hs_all, amaxes = [], []
        # raise wave priority over phase A's MFMA loop (no fx wrapper for s_setprio); reset to 0 after it
        rocdl.s_setprio(1)
        for ks in range_constexpr(KS1):
            si = c * KS1 + ks
            if ks:
                # scheduling fence (no fx equivalent): keep each K step's prefetch issue in program order
                rocdl.sched_barrier(0)
            issue1(si + PD1)
            if si + PD1 >= len(steps1):
                issue2(si + PD1 - len(steps1))
            bg, bu = q1.pop(si)
            xa = []
            for mi in range_constexpr(m_repeat):
                cst = fx.Int32(mi * 16 * D + (ks // 2) * 256)
                xa.append(lds_frag(xbase[ks % 2][0] + cst, xbase[ks % 2][1] + cst))
            # transposed: A = W1 rows (expert columns), B = X rows (tokens), so a lane's 4 accumulators
            # are 4 consecutive expert columns of one token (packs to one fp8 dword for H)
            for ni in range_constexpr(num_acc_1):
                wb = ni * KS1 + ks
                for accs, bw, sw in ((acc_g, bg, sgw), (acc_u, bu, suw)):
                    for mi in range_constexpr(m_repeat):
                        xb = mi * KS1 + ks
                        fx.gemm(
                            atom_at(wb % 4, xb % 4),
                            accs[mi][ni],
                            bw[ni],
                            xa[mi],
                            accs[mi][ni],
                            scale_a=sw[wb // 4],
                            scale_b=xsw[xb // 4],
                        )
        if c + 1 == n_chunks:
            for i in range(PD1, PD2):
                issue2(i)
        hb = h_base(c)
        rocdl.s_setprio(0)
        for mi in range_constexpr(m_repeat):
            hs = [
                swiglu4s(
                    fx.Vector(fx.memref_load_vec(acc_g[mi][ni])),
                    fx.Vector(fx.memref_load_vec(acc_u[mi][ni])),
                    situ.neg_clamp_limit,
                )
                for ni in range_constexpr(num_acc_1)
            ]
            amax = hs[0][0].maximumf(-hs[0][0])
            for ni in range_constexpr(num_acc_1):
                for i in range_constexpr(4):
                    if ni + i > 0:
                        amax = amax.maximumf(hs[ni][i].maximumf(-hs[ni][i]))
            hs_all.append(hs)
            amaxes.append(amax)

        def _swap(fn, x, y):
            # gfx950 v_permlane16/32_swap: exchange values between lane halves in one instruction, with no
            # LDS round trip; fx has no wrapper, so the raw rocdl op and its {i32, i32} result are unpacked here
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
        x0, x1 = _swap(rocdl.permlane16_swap, amaxes[0], amaxes[1])
        y0, y1 = _swap(rocdl.permlane16_swap, amaxes[2], amaxes[3])
        p01 = x0.maximumf(x1)
        p23 = y0.maximumf(y1)
        z0, z1 = _swap(rocdl.permlane32_swap, p01, p23)
        amax = z0.maximumf(z1)
        # 2^ceil(log2(amax/448)) on the f32 bits; clamp to >= 1 (amax = 0 quantizes 0s at any scale)
        xb = (amax * fx.Float32(1.0 / FP8_MAX)).bitcast(fx.Int32)
        ex = (xb + fx.Int32(0x7FFFFF)) >> fx.Int32(23)
        ex = (ex < fx.Int32(1)).select(fx.Int32(1), ex)
        sc = (ex << fx.Int32(23)).bitcast(fx.Float32)
        if c + 1 == n_chunks:
            gpu.barrier()  # every wave is done reading X before the last chunk's H overwrites it
        # H scales: word (block w, r16) holds byte mi; lane (g, r16) holds mi = g's
        ldsb[
            fx.Int32(hb + BM * TILE_I) + g + (wave * fx.Int32(16) + r16) * fx.Int32(4)
        ] = fx.Int8(_raw(ex))
        # broadcast row mi's scale to every row
        v0, v1 = _swap(rocdl.permlane32_swap, sc, sc)
        s0, s1 = _swap(rocdl.permlane16_swap, v0, v0)
        s2, s3 = _swap(rocdl.permlane16_swap, v1, v1)
        scs = [s0, s1, s2, s3]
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
                    (fx.Int32(hb) + row * fx.Int32(TILE_I) + unit * fx.Int32(16))
                    // fx.Int32(4)
                    + g
                ] = q
    gpu.barrier()
    # ---- Phase B: Y += H[c] @ W2[c] for this wave's 64 output columns, all chunks
    for c in range_constexpr(n_chunks):
        hb = h_base(c)
        for k2 in range_constexpr(KS2):
            si = c * KS2 + k2
            # scheduling fence (no fx equivalent): keep each K step's prefetch issue in program order
            rocdl.sched_barrier(0)
            issue2(si + PD2)
            bys, sbk = q2.pop(si)
            # H scale block k2 * 4 + g of row 16mi + r16: word (block, r16), byte mi
            hsw = fx.Int32(ldsw[fx.Int32((hb + BM * TILE_I) // 4 + k2 * 64) + lane])
            ha = []
            for mi in range_constexpr(m_repeat):
                cst = fx.Int32(hb + mi * 16 * TILE_I + k2 * 128)
                ha.append(lds_frag(hbase[0] + cst, hbase[1] + cst))
            for ni in range_constexpr(num_acc_y):
                for mi in range_constexpr(m_repeat):
                    fx.gemm(
                        atom_at(mi, ni),
                        acc_y[mi][ni],
                        ha[mi],
                        bys[ni],
                        acc_y[mi][ni],
                        scale_a=hsw,
                        scale_b=sbk,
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
    assert D == 512 and TILE_I == D // 2 and INTER % TILE_I == 0 and BM == 64
    assert supports(INTER), f"I {INTER}: H for every chunk must fit in LDS (I <= 2048)"
    NTHR = 64 * (D // 64)
    lds_bytes = max(
        BM * D
        + BM * (D // 32)
        + (INTER // TILE_I - 1) * (BM * TILE_I + BM * (TILE_I // 32)),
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

    # SLP off: keep the swiglu VOP2 (packed f32 does not issue beside the other wave's MFMAs); max-ilp
    # machine scheduler
    launch.compile_hints = {
        **launch.compile_hints,
        "llvm_options": {"slp-threshold": 100000, "amdgpu-sched-strategy": "max-ilp"},
    }
    return launch


CONFIG = {"BM": 64, "TILE_I": 128}


def supports(inter: int) -> bool:
    """Inter dims this kernel takes at D 512: every chunk's H stays in LDS until phase B, so LDS grows with
    I and I = 3072 no longer fits in 160 KiB."""
    return inter % 256 == 0 and 256 <= inter <= 2048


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


def moe(
    rows, prepared, topk_weight, topk_ids, out, swiglu_limit=7.0, stream=None
) -> None:
    """out [M, D] bf16 = sum_k topk_weight[m, k] * expert_{topk_ids[m, k]}(rows[m]); rows [M, D] bf16, prepared
    = prepare_w(...), topk_weight [M, K] f32, topk_ids [M, K] int32, all contiguous (the op checks them).
    """
    if stream is None:
        stream = torch.cuda.current_stream()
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
