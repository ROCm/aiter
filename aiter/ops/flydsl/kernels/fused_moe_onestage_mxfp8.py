# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""One-stage fused MoE in MXFP8 for many small experts (FlyDSL, gfx950); op: aiter.ops.flydsl.fused_moe_onestage.

One workgroup (4 waves) per 64-row block of one flattened head*expert expert, rows in routing-sort order,
on gfx950's scaled MFMA (v_mfma_scale_f32_16x16x128_f8f6f4):

    X  [64, D]  bf16 rows gathered by token and quantized to MXFP8 in the kernel (fp8 E4M3 + one E8M0
                scale per 32 values, quant_mx8's rule), into an XOR-swizzled LDS tile
    for each 128-wide chunk c of the expert dim (I = 1280), the next chunk's W1 and scales prefetched:
        G, U = X @ W1[c]                 scaled MFMA, K = D = 256 in two 128-steps
        H    = swiglu7(G, U)             f32 registers
        H    -> MXFP8 in registers       per row and 32 columns: block amax over 16 lanes, E8M0 scale
                                          2^ceil(log2(amax / 448)) , fp8 to LDS
        Y   += H @ W2[c]                 scaled MFMA, K = 128
    out[token] += routing_weight * Y     bf16 atomic scatter

Operand layout of the 16x16x128 fp8 MFMA: lane l, g = l // 16, holds row l % 16 and K bytes [16g, 16g+16)
and [64+16g, 64+16g+16) of the 128-K step; its scale operand is the E8M0 of (row l % 16, K block g).

prepare() quantizes the expert weights once: fp8 preshuffled so a lane's B fragment is one contiguous 16 B
load per half (preshuffle_q), E8M0 scales repacked to one dword(x2) per lane per chunk in MFMA opsel order
(repack_w1s / repack_w2s). Blocks are remapped so each XCD takes a contiguous run of sorted blocks (one
expert's blocks share an L2).

The routing sort is this module's own (sort_routes): one co-resident launch (count, last-arriver scan,
device-wide epoch wait, scatter) when the grid fits, else a count + scatter pair; AITER moe_sorting is the
fallback for shapes outside both. Hill-climbed from the first prototype (1.51 ms per 57840x3 call on
MI355X, against 2.09 ms for the bf16 fused_moe_onestage_bf16.py).
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import Float8E4M3FN, const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from aiter.ops.flydsl.kernels.act import situ_params
from aiter.ops.flydsl.kernels.moe_2stage_a16wmix.utils import _global_i32_at
from aiter.ops.flydsl.kernels.mxfp4_gemm_common import (
    global_typed_ptr,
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

# ---- from fused_moe_onestage_bf16.py (the bf16 climbed kernel), inlined so this file stands alone
_NEG_ALPHA_LOG2E = -1.702 * 1.4426950408889634


def _swiglu4s(gv, uv, neg_lim):
    """_swiglu4 as scalar (VOP2) f32 ops: packed f32 does not issue beside the other wave's MFMAs."""
    lim = -neg_lim
    big = fx.Float32(-3.0e38)
    c = fx.Float32(_NEG_ALPHA_LOG2E)
    one = fx.Float32(1.0)
    out = []
    for i in range(4):
        g = fx.Float32(
            rocdl.fmed3(T.f32, _raw(fx.Float32(gv[i])), _raw(big), _raw(lim))
        )
        u = fx.Float32(
            rocdl.fmed3(T.f32, _raw(fx.Float32(uv[i])), _raw(neg_lim), _raw(lim))
        )
        e = fx.Float32(rocdl.exp2(T.f32, _raw(g * c)))
        r = fx.Float32(rocdl.rcp(T.f32, _raw(e + one)))
        gr = g * r
        out.append(fx.fma(gr, u, gr))
    return out


@flyc.jit
def _atomic_bf16_epilog_batched(
    lds_acc_base_i32,
    accm,
    arg_out,
    arg_stids,
    arg_sweights,
    m_row,
    n_block_idx,
    wave,
    lane,
    i32_M,
    BM,
    N_OUT,
    BN,
    is_gfx942=False,
):
    """aiter's _atomic_bf16_epilog (gfx950 path) with every LDS read and weight multiply issued before the
    guarded atomics, so the reads are not waited on one at a time."""
    _kMChunks = BM // 16
    M_REPS = BM // 8
    _n_per_wave = BN // 4
    num_acc_n = _n_per_wave // 16
    _s_count = BN // 64
    lane_div_16 = lane // fx.Int32(16)
    lane_mod_16 = lane % fx.Int32(16)
    lds_base_fptr = lds_typed_ptr(lds_acc_base_i32, T.f32)

    tx_i32 = fx.Int32(gpu.thread_id("x"))
    m_lane = tx_i32 // fx.Int32(32)
    n_lane = tx_i32 % fx.Int32(32)
    col_start = n_lane * fx.Int32(2)

    def _flat_buffer(arg, elem_ty, align):
        ptr = global_typed_ptr(arg, elem_ty, align=align)
        view = fx.Tensor(fx.make_view(ptr, fx.make_layout((1, 1), (1, 1))))
        return fx.rocdl.make_buffer_tensor(view, max_size=True)

    stids = _flat_buffer(arg_stids, T.i32, 4)
    sweights = _flat_buffer(arg_sweights, T.f32, 4)
    out_bf16 = _flat_buffer(arg_out, T.bf16, 4)

    load_i32 = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Int32)
    load_f32 = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Float32)
    atomic_bf16x2 = fx.make_copy_atom(
        fx.rocdl.BufferAtomicPkAdd(fx.BFloat16), fx.BFloat16
    )

    def load_scalar(atom, src, index, elem_ty):
        frag = fx.make_rmem_tensor(1, elem_ty)
        fx.copy(atom, src[None, index], frag)
        return Vec(frag.load())[0]

    packed = []
    weight = []
    for mr in range_constexpr(M_REPS):
        sorted_pos = m_row + fx.Int32(mr * 8) + m_lane
        packed.append(load_scalar(load_i32, stids, sorted_pos, fx.Int32))
        weight.append(load_scalar(load_f32, sweights, sorted_pos, fx.Float32))

    for i in range_constexpr(_kMChunks):
        row_base = fx.Int32(i * 16) + lane_div_16 * fx.Int32(4)
        for J in range_constexpr(num_acc_n):
            col = wave * fx.Int32(_n_per_wave) + fx.Int32(J * 16) + lane_mod_16
            vec = Vec(accm[i][J])
            for v in range_constexpr(4):
                idx = (row_base + fx.Int32(v)) * fx.Int32(BN) + col
                lds_base_fptr[idx] = fx.Float32(vec[v])

    gpu.barrier()

    vals = []
    for mr in range_constexpr(M_REPS):
        row_in_block = fx.Int32(mr * 8) + m_lane
        vrow = []
        for s in range_constexpr(_s_count):
            idx0 = row_in_block * fx.Int32(BN) + col_start + fx.Int32(s * 64)
            vrow.append(
                Vec(
                    lds_vec_load(
                        lds_acc_base_i32,
                        idx0 * fx.Int32(4),
                        Vec.make_type(2, fx.Float32),
                        fx.Float32,
                        align=8,
                    )
                )
            )
        vals.append(vrow)
    pks = []
    for mr in range_constexpr(M_REPS):
        wv = Vec.from_elements([weight[mr], weight[mr]], fx.Float32)
        pks.append(
            [(vals[mr][s] * wv).to(fx.BFloat16) for s in range_constexpr(_s_count)]
        )

    # Every id/weight load done here (long since), so the waits at the joins of the guarded atomics
    # below no longer count the atomics in flight (vmcnt(N) there waited for atomics to return).
    rocdl.s_waitcnt(vmcnt=0)
    for mr in range_constexpr(M_REPS):
        token_id = packed[mr] & fx.Int32(0x00FFFFFF)
        if token_id < i32_M:
            row_base_addr = (
                token_id * fx.Int32(N_OUT) + n_block_idx * fx.Int32(BN) + col_start
            )
            for s in range_constexpr(_s_count):
                out_off = row_base_addr + fx.Int32(s * 64)
                out_frag = fx.make_rmem_tensor(2, fx.BFloat16)
                out_frag.store(pks[mr][s])
                fx.copy(atomic_bf16x2, out_frag, out_bf16[None, out_off])


FP8_MAX = 448.0


def _mx8_exponent(amax):
    """E8M0 exponent byte (bias 127) of 2^ceil(log2(amax / 448)), exact on the f32 bits; 127 for 0."""
    x = amax * fx.Float32(1.0 / FP8_MAX)
    bits = x.bitcast(fx.Int32)
    e = (bits >> 23) & fx.Int32(0xFF)
    e = ((bits & fx.Int32(0x7FFFFF)) != fx.Int32(0)).select(e + fx.Int32(1), e)
    e = (amax == fx.Float32(0.0)).select(fx.Int32(127), e)
    return (e < fx.Int32(1)).select(fx.Int32(1), e)


def _body(
    lds_i32,
    arg_xq,
    arg_xs,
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
    m_repeat = BM // 16
    KS1 = D // 128  # stage-1 K steps
    n1_per_wave = TILE_I // 4  # gate (and up) columns of a chunk per wave
    num_acc_1 = n1_per_wave // 16
    ny_per_wave = D // 4
    num_acc_y = ny_per_wave // 16
    n_chunks = INTER // TILE_I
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
    # repacked scales (prepare): w1s one dwordx2 per lane per chunk [gate, up], byte ni*2+ks (MFMA opsel_a);
    # w2s one dword per lane per chunk, byte ni (MFMA opsel_b)
    w1s = ptr_buf_tensor(
        arg_w1s,
        fx.Int32,
        unit_elems=2,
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
    n_b = BM * NBR // 256
    SW = D // 128  # X scale words per row
    toks = []
    for i in range_constexpr(n_b):
        c = tx + fx.Int32(i * 256)
        t = token(c // fx.Int32(NBR))
        toks.append((t < i32_ntok).select(t, fx.Int32(0)))
    raw = []
    for i in range_constexpr(n_b):
        c = tx + fx.Int32(i * 256)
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
        c = tx + fx.Int32(i * 256)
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
    # X scales for the whole kernel in two dwords: xsw[mi // 2] byte (mi % 2) * 2 + ks (MFMA opsel_b)
    xsw = []
    for h in range_constexpr(m_repeat // 2):
        wv = fx.Int32(0)
        for j in range_constexpr(4):
            mi, ks = 2 * h + j // 2, j % 2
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
            (e * fx.Int32(n_chunks) + fx.Int32(cc)) * fx.Int32(256)
            + wave * fx.Int32(64)
            + lane,
            fx.Int32,
            2,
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
        sgw = fx.Int32(w1s_c[0])
        suw = fx.Int32(w1s_c[1])
        hs_all, amaxes = [], []
        w1_ks1 = load_w1(c, 1)
        for ks in range_constexpr(KS1):
            bg, bu = pre_w1 if ks == 0 else w1_ks1
            for mi in range_constexpr(m_repeat):
                row = fx.Int32(mi * 16) + r16
                xrow = row * fx.Int32(D)
                a = lds_frag(
                    xrow + ((fx.Int32(ks * 8) + g) ^ r16) * fx.Int32(16),
                    xrow + ((fx.Int32(ks * 8 + 4) + g) ^ r16) * fx.Int32(16),
                )
                # transposed: A = W1 rows (expert columns), B = X rows (tokens), so a lane's 4 accumulators
                # are 4 consecutive expert columns of one token (packs to one fp8 dword for H)
                for ni in range_constexpr(num_acc_1):
                    ob = (mi % 2) * 2 + ks
                    fx.gemm(
                        atom_at(ni * 2 + ks, ob),
                        acc_g[mi][ni],
                        bg[ni],
                        a,
                        acc_g[mi][ni],
                        scale_a=sgw,
                        scale_b=xsw[mi // 2],
                    )
                    fx.gemm(
                        atom_at(ni * 2 + ks, ob),
                        acc_u[mi][ni],
                        bu[ni],
                        a,
                        acc_u[mi][ni],
                        scale_a=suw,
                        scale_b=xsw[mi // 2],
                    )
        # W2[c] for stage 2, issued before the H quantize so its latency hides under it
        bys = []
        for ni in range_constexpr(num_acc_y):
            ngrp = (
                e * fx.Int32(D // 16)
                + wave * fx.Int32(ny_per_wave // 16)
                + fx.Int32(ni)
            )
            bys.append(
                glob_frag(
                    w2, (ngrp * fx.Int32(n_chunks) + fx.Int32(c)) * fx.Int32(128) + lane
                )
            )
        sbw = fx.Int32(
            w2s[
                ((e * fx.Int32(n_chunks) + fx.Int32(c)) * fx.Int32(4) + wave)
                * fx.Int32(64)
                + lane
            ]
        )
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
                _swiglu4s(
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
        # ---- stage 2: Y += H @ W2[c] for this wave's 64 output columns (K = 128, one step)
        hsw = fx.Int32(ldsw[fx.Int32((HS_OFF + hb) // 4) + lane])
        for mi in range_constexpr(m_repeat):
            row = fx.Int32(mi * 16) + r16
            hrow = fx.Int32(H_OFF + hb) + row * fx.Int32(TILE_I)
            a = lds_frag(
                hrow + (g ^ hrow_sw) * fx.Int32(16),
                hrow + ((g + fx.Int32(4)) ^ hrow_sw) * fx.Int32(16),
            )
            for ni in range_constexpr(num_acc_y):
                fx.gemm(
                    atom_at(mi, ni),
                    acc_y[mi][ni],
                    a,
                    bys[ni],
                    acc_y[mi][ni],
                    scale_a=hsw,
                    scale_b=sbw,
                )

    gpu.barrier()
    accm = [
        [acc_y[i][j].load().ir_value() for j in range(num_acc_y)]
        for i in range(m_repeat)
    ]
    _atomic_bf16_epilog_batched(
        lds_i32,
        accm,
        arg_out,
        arg_mind,
        arg_sweights,
        m_row,
        fx.Int32(0),
        wave,
        lane,
        i32_ntok,
        BM,
        D,
        D,
        False,
    )


@functools.cache
def compile_mx8(*, BM, D, INTER, NE, TILE_I):
    assert D % 128 == 0 and INTER % TILE_I == 0 and TILE_I == 128 and BM % 16 == 0
    lds_bytes = max(
        BM * D + BM * (D // 32) + 2 * (BM * TILE_I + BM * (TILE_I // 32)) + 64,
        BM * D * 4,
    )

    @fx.struct
    class SharedStorage:
        raw: fx.Array[fx.Uint8, lds_bytes, 16]

    @flyc.kernel(
        name=f"fused_moe_onestage_mxfp8_bm{BM}_d{D}_i{INTER}_ne{NE}",
        known_block_size=[256, 1, 1],
    )
    def kernel(
        arg_xq: fx.Int64,
        arg_xs: fx.Int64,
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
                arg_xs,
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
        arg_xs: fx.Int64,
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
            arg_xs,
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
        ).launch(grid=(fx.Int64(i32_grid), 1, 1), block=(256, 1, 1), stream=stream)

    # SLP off: keep the swiglu VOP2 (packed f32 does not issue beside the other wave's MFMAs)
    launch.compile_hints = {
        **launch.compile_hints,
        "llvm_options": {"slp-threshold": 100000},
    }
    return launch


CONFIG = {"BM": 64, "TILE_I": 128}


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


@functools.cache
def compile_quant_x():
    """One FlyDSL launch for quant_mx8 on bf16 rows: a thread per 32-element block (64 B in, 32 B + 1 B out)."""

    @flyc.kernel(name="fused_moe_onestage_mxfp8_xquant", known_block_size=[256, 1, 1])
    def qkernel(
        arg_x: fx.Int64, arg_xq: fx.Int64, arg_xs: fx.Int64, i32_nblk: fx.Int32
    ):
        tx = fx.Int32(gpu.thread_id("x"))
        bx = fx.Int32(gpu.block_id("x"))
        blk = bx * fx.Int32(256) + tx
        nb = fx.Int64(i32_nblk)
        xin = ptr_buf_tensor(arg_x, fx.Int32, unit_elems=4, num_records_bytes=nb * 64)
        xq = ptr_buf_tensor(arg_xq, fx.Int32, unit_elems=4, num_records_bytes=nb * 32)
        xs = ptr_buf_tensor(arg_xs, fx.Int8, num_records_bytes=nb)
        words = []
        for j in range_constexpr(4):
            v = buf_copy_load(xin, blk * fx.Int32(4) + fx.Int32(j), fx.Int32, 4)
            words += [fx.Int32(v[i]) for i in range(4)]
        vals = []
        for w in words:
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
        v2i16 = T.vec(2, T.i16)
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
        for j in range_constexpr(2):
            buf_copy_store(
                xq,
                blk * fx.Int32(2) + fx.Int32(j),
                Vec.from_elements(
                    [fx.Int32(qs[4 * j + i]) for i in range(4)], fx.Int32
                ),
                fx.Int32,
                4,
            )
        buf_copy_store(xs, blk, fx.Int8(_raw(ex)), fx.Int8, 1)

    @flyc.jit
    def qlaunch(
        arg_x: fx.Int64,
        arg_xq: fx.Int64,
        arg_xs: fx.Int64,
        i32_nblk: fx.Int32,
        i32_grid: fx.Int32,
        stream: fx.Stream,
    ):
        qkernel(arg_x, arg_xq, arg_xs, i32_nblk).launch(
            grid=(fx.Int64(i32_grid), 1, 1), block=(256, 1, 1), stream=stream
        )

    return qlaunch


def quant_x(rows: torch.Tensor):
    """quant_mx8(rows) in one FlyDSL launch for contiguous bf16 rows (torch fallback otherwise)."""
    M, D = rows.shape
    if rows.dtype != torch.bfloat16 or D % 32 or not rows.is_contiguous():
        return quant_mx8(rows)
    xq = torch.empty((M, D), dtype=torch.float8_e4m3fn, device=rows.device)
    xs = torch.empty((M, D // 32), dtype=torch.uint8, device=rows.device)
    nblk = M * D // 32
    _run_compiled(
        compile_quant_x(),
        rows.data_ptr(),
        xq.data_ptr(),
        xs.data_ptr(),
        int(nblk),
        int((nblk + 255) // 256),
        torch.cuda.current_stream(),
    )
    return xq, xs


def prepare_w(w1: torch.Tensor, w2: torch.Tensor):
    """w1 [E, 2I, D] (gate rows then up rows), w2 [E, D, I] float -> the kernel's MXFP8 weights
    (codes and E8M0 scales, preshuffled / repacked), all expert-major."""
    w1 = w1.contiguous()
    w2 = w2.contiguous()
    w1q, w1s = quant_mx8(w1)
    w2q, w2s = quant_mx8(w2)
    return preshuffle_q(w1q), repack_w1s(w1s), preshuffle_q(w2q), repack_w2s(w2s)


def prepare(W_gate: torch.Tensor, W_up: torch.Tensor, W_down: torch.Tensor):
    """W_gate/W_up [E, D, I], W_down [E, I, D] -> prepare_w of the stacked w1 / transposed w2."""
    return prepare_w(
        torch.cat([W_gate.transpose(1, 2), W_up.transpose(1, 2)], 1),
        W_down.transpose(1, 2),
    )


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


def repack_w1s(w1s):
    """[E, 2I, D/32] -> [E, C, wave 4, lane (g, r16), gate|up, ni, ks] bytes (D = 256, TILE_I = 128): lane (g, r16)
    of wave w at chunk c needs row c*128 + w*32 + ni*16 + r16 (gate, and + I for up), K block ks*4 + g.
    """
    E, two_i, nb = w1s.shape
    assert nb == 8 and two_i % 256 == 0
    C = two_i // 256
    t = w1s.reshape(E, 2, C, 4, 2, 16, 2, 4)  # E, gu, c, w, ni, r16, ks, g
    return t.permute(0, 2, 3, 7, 5, 1, 4, 6).contiguous()


def repack_w2s(w2s):
    """[E, D, I/32] -> [E, C, wave 4, lane (g, r16), ni] bytes (D = 256): lane (g, r16) of wave w at chunk c
    needs row w*64 + ni*16 + r16, K block c*4 + g."""
    E, D, nb = w2s.shape
    assert D == 256 and nb % 4 == 0
    C = nb // 4
    t = w2s.reshape(E, 4, 4, 16, C, 4)  # E, w, ni, r16, c, g
    return t.permute(0, 4, 1, 5, 3, 2).contiguous()


# ---- routing sort in two FlyDSL launches (replaces aiter moe_sorting): count (+ zero out, + the last
# workgroup to finish scans the counts), then scatter (+ padding and per-block expert ids)
SORT_R = 16  # routes per thread in the count kernel


@functools.cache
def compile_sort(E, K, BM):
    assert E <= 1024
    EPT = (E + 255) // 256  # experts per thread in the scan

    @fx.struct
    class CountLds:
        raw: fx.Array[fx.Uint8, (1024 + 512 + 4) * 4, 16]

    @flyc.kernel(
        name=f"fused_moe_onestage_mxfp8_sort_count_e{E}", known_block_size=[256, 1, 1]
    )
    def kcount(
        arg_ids: fx.Int64,
        arg_rank: fx.Int64,
        arg_cnt: fx.Int64,
        i32_n: fx.Int32,
        arg_out: fx.Int64,
        i32_u: fx.Int32,
        i32_nz: fx.Int32,
        i32_nwg: fx.Int32,
        arg_offs: fx.Int64,
        arg_cumsum: fx.Int64,
    ):
        lds_i32 = fx.Int32(
            fx.ptrtoint(fx.SharedAllocator().allocate(CountLds).peek().raw.ptr)
        )
        tx = fx.Int32(gpu.thread_id("x"))
        bx = fx.Int32(gpu.block_id("x"))
        hist = lds_typed_ptr(lds_i32, T.i32)
        for k in range_constexpr((E + 255) // 256):
            if const_expr((k + 1) * 256 <= E):
                hist[tx + fx.Int32(k * 256)] = fx.Int32(0)
            else:
                if tx + fx.Int32(k * 256) < fx.Int32(E):
                    hist[tx + fx.Int32(k * 256)] = fx.Int32(0)
        gpu.barrier()
        ids = global_typed_ptr(arg_ids, T.i32)
        nm1 = i32_n - fx.Int32(1)
        es, lrs, js = [], [], []
        for k in range_constexpr(SORT_R):
            j = bx * fx.Int32(256 * SORT_R) + fx.Int32(k * 256) + tx
            jj = (j < i32_n).select(j, nm1)
            es.append(fx.Int32(ids[jj]))
            js.append(j)
        for k in range_constexpr(SORT_R):
            inc = (js[k] < i32_n).select(fx.Int32(1), fx.Int32(0))
            p = lds_typed_ptr(lds_i32, T.i32, byte_offset=es[k] * fx.Int32(4))
            lrs.append(
                fx.Int32(fx.atomic_add(p, inc, syncscope=fx.rocdl.SyncScope.Workgroup))
            )
        # zero the output while the LDS atomics drain
        z4 = fx.full(4, 0, fx.Int32)
        for k in range(i32_nz):
            u = (fx.Int32(k) * i32_nwg + bx) * fx.Int32(256) + tx
            if u < i32_u:
                fx.ptr_store(
                    Vec(z4),
                    global_typed_ptr(
                        arg_out, T.i32, align=16, byte_offset=fx.Int64(u) * fx.Int64(16)
                    ),
                )
        gpu.barrier()
        for k in range_constexpr((E + 255) // 256):
            idx = tx + fx.Int32(k * 256)
            if idx < fx.Int32(E):
                c = fx.Int32(hist[idx])
                if c > fx.Int32(0):
                    gp = global_typed_ptr(
                        arg_cnt, T.i32, byte_offset=fx.Int64(idx) * fx.Int64(4)
                    )
                    hist[idx] = fx.Int32(
                        fx.atomic_add(gp, c, syncscope=fx.rocdl.SyncScope.Agent)
                    )
        gpu.barrier()
        rank = global_typed_ptr(arg_rank, T.i32)
        for k in range_constexpr(SORT_R):
            if js[k] < i32_n:
                rank[js[k]] = fx.Int32(hist[es[k]]) + lrs[k]
        # arrival ticket (cnt[E]): the last workgroup scans the counts
        flag = lds_typed_ptr(lds_i32, T.i32, byte_offset=fx.Int32((1024 + 512) * 4))
        if tx == fx.Int32(0):
            tp = global_typed_ptr(arg_cnt, T.i32, byte_offset=fx.Int64(E * 4))
            flag[0] = fx.Int32(
                fx.atomic_add(tp, fx.Int32(1), syncscope=fx.rocdl.SyncScope.Agent)
            )
        gpu.barrier()
        if fx.Int32(flag[0]) == i32_nwg - fx.Int32(1):
            cs, nbs = [], []
            tot = fx.Int32(0)
            for k in range_constexpr(EPT):
                e = tx * fx.Int32(EPT) + fx.Int32(k)
                ee = (e < fx.Int32(E)).select(e, fx.Int32(0))
                gp = global_typed_ptr(
                    arg_cnt, T.i32, byte_offset=fx.Int64(ee) * fx.Int64(4)
                )
                c = fx.Int32(
                    fx.atomic_xchg(gp, fx.Int32(0), syncscope=fx.rocdl.SyncScope.Agent)
                )
                c = (e < fx.Int32(E)).select(c, fx.Int32(0))
                nb = (c + fx.Int32(BM - 1)) // fx.Int32(BM)
                cs.append(c)
                nbs.append(nb)
                tot = tot + nb if k else nb
            buf = [
                lds_typed_ptr(lds_i32, T.i32, byte_offset=fx.Int32(1024 * 4)),
                lds_typed_ptr(lds_i32, T.i32, byte_offset=fx.Int32((1024 + 256) * 4)),
            ]
            buf[0][tx] = tot
            gpu.barrier()
            v = tot
            for s in range_constexpr(8):
                d = 1 << s
                src, dst = buf[s % 2], buf[(s + 1) % 2]
                o = fx.Int32(src[(tx >= fx.Int32(d)).select(tx - fx.Int32(d), tx)])
                v = v + (tx >= fx.Int32(d)).select(o, fx.Int32(0))
                dst[tx] = v
                gpu.barrier()
            off = v - tot
            offs = global_typed_ptr(arg_offs, T.i32)
            for k in range_constexpr(EPT):
                e = tx * fx.Int32(EPT) + fx.Int32(k)
                if e < fx.Int32(E):
                    offs[e] = off
                    offs[e + fx.Int32(E)] = cs[k]
                off = off + nbs[k]
            if tx == fx.Int32(255):
                global_typed_ptr(arg_cumsum, T.i32)[0] = v * fx.Int32(BM)
            if tx == fx.Int32(0):
                global_typed_ptr(arg_cnt, T.i32)[E] = fx.Int32(0)

    @flyc.kernel(
        name=f"fused_moe_onestage_mxfp8_sort_scatter_e{E}", known_block_size=[256, 1, 1]
    )
    def kscatter(
        arg_ids: fx.Int64,
        arg_w: fx.Int64,
        arg_rank: fx.Int64,
        arg_offs: fx.Int64,
        arg_sids: fx.Int64,
        arg_sw: fx.Int64,
        arg_sexp: fx.Int64,
        i32_n: fx.Int32,
        i32_m: fx.Int32,
        i32_g: fx.Int32,
    ):
        tx = fx.Int32(gpu.thread_id("x"))
        bx = fx.Int32(gpu.block_id("x"))
        if bx < i32_g:
            j = bx * fx.Int32(256) + tx
            if j < i32_n:
                e = fx.Int32(global_typed_ptr(arg_ids, T.i32)[j])
                r = fx.Int32(global_typed_ptr(arg_rank, T.i32)[j])
                w = fx.Float32(global_typed_ptr(arg_w, T.f32)[j])
                pos = fx.Int32(global_typed_ptr(arg_offs, T.i32)[e]) * fx.Int32(BM) + r
                global_typed_ptr(arg_sids, T.i32)[pos] = j // fx.Int32(K)
                global_typed_ptr(arg_sw, T.f32)[pos] = w
        else:
            # thread (e, s): padding slot s of expert e's last block, and expert ids of blocks s, s + BM, ...
            t = (bx - i32_g) * fx.Int32(256) + tx
            e = t // fx.Int32(BM)
            s = t % fx.Int32(BM)
            if e < fx.Int32(E):
                offs = global_typed_ptr(arg_offs, T.i32)
                o = fx.Int32(offs[e])
                c = fx.Int32(offs[e + fx.Int32(E)])
                nb = (c + fx.Int32(BM - 1)) // fx.Int32(BM)
                rem = c % fx.Int32(BM)
                # nested: both are runtime values, and `and` on them would not branch in the IR
                if rem != fx.Int32(0):  # noqa: SIM102
                    if s >= rem:
                        pos = (o + nb - fx.Int32(1)) * fx.Int32(BM) + s
                        global_typed_ptr(arg_sids, T.i32)[pos] = i32_m
                        global_typed_ptr(arg_sw, T.f32)[pos] = fx.Float32(0.0)
                if s < nb:
                    sexp = global_typed_ptr(arg_sexp, T.i32)
                    for i in range((nb - s + fx.Int32(BM - 1)) // fx.Int32(BM)):
                        sexp[o + s + fx.Int32(i) * fx.Int32(BM)] = e

    @flyc.jit
    def run(
        arg_ids: fx.Int64,
        arg_w: fx.Int64,
        arg_rank: fx.Int64,
        arg_cnt: fx.Int64,
        arg_offs: fx.Int64,
        arg_sids: fx.Int64,
        arg_sw: fx.Int64,
        arg_sexp: fx.Int64,
        arg_cumsum: fx.Int64,
        arg_out: fx.Int64,
        i32_n: fx.Int32,
        i32_m: fx.Int32,
        i32_u: fx.Int32,
        i32_nz: fx.Int32,
        i32_g1: fx.Int32,
        i32_g3: fx.Int32,
        i32_g3b: fx.Int32,
        stream: fx.Stream,
    ):
        kcount(
            arg_ids,
            arg_rank,
            arg_cnt,
            i32_n,
            arg_out,
            i32_u,
            i32_nz,
            i32_g1,
            arg_offs,
            arg_cumsum,
        ).launch(grid=(fx.Int64(i32_g1), 1, 1), block=(256, 1, 1), stream=stream)
        kscatter(
            arg_ids,
            arg_w,
            arg_rank,
            arg_offs,
            arg_sids,
            arg_sw,
            arg_sexp,
            i32_n,
            i32_m,
            i32_g3,
        ).launch(
            grid=(fx.Int64(i32_g3 + i32_g3b), 1, 1), block=(256, 1, 1), stream=stream
        )

    return run


@functools.cache
def compile_sort1(E, K, BM):
    """The whole routing sort in one launch, for a grid that is co-resident (<= 512 workgroups): count, an
    arrival ticket whose last workgroup scans, a device-wide wait on an epoch flag, then each workgroup scatters
    its own routes (no rank array). Cross-workgroup values go through device-scope atomics only.
    """
    assert E <= 1024
    EPT = (E + 255) // 256
    AG = fx.rocdl.SyncScope.Agent

    @fx.struct
    class CountLds:
        raw: fx.Array[fx.Uint8, (1024 + 512 + 4) * 4, 16]

    def gp(arg, idx):
        return global_typed_ptr(arg, T.i32, byte_offset=fx.Int64(idx) * fx.Int64(4))

    @flyc.kernel(
        name=f"fused_moe_onestage_mxfp8_sort1_e{E}", known_block_size=[256, 1, 1]
    )
    def ksort(
        arg_ids: fx.Int64,
        arg_w: fx.Int64,
        arg_cnt: fx.Int64,
        arg_offs: fx.Int64,
        arg_sids: fx.Int64,
        arg_sw: fx.Int64,
        arg_sexp: fx.Int64,
        arg_cumsum: fx.Int64,
        arg_out: fx.Int64,
        i32_n: fx.Int32,
        i32_m: fx.Int32,
        i32_u: fx.Int32,
        i32_nz: fx.Int32,
        i32_nwg: fx.Int32,
        i32_np: fx.Int32,
        i32_epoch: fx.Int32,
    ):
        lds_i32 = fx.Int32(
            fx.ptrtoint(fx.SharedAllocator().allocate(CountLds).peek().raw.ptr)
        )
        tx = fx.Int32(gpu.thread_id("x"))
        bx = fx.Int32(gpu.block_id("x"))
        hist = lds_typed_ptr(lds_i32, T.i32)
        for k in range_constexpr((E + 255) // 256):
            if const_expr((k + 1) * 256 <= E):
                hist[tx + fx.Int32(k * 256)] = fx.Int32(0)
            else:
                if tx + fx.Int32(k * 256) < fx.Int32(E):
                    hist[tx + fx.Int32(k * 256)] = fx.Int32(0)
        gpu.barrier()
        ids = global_typed_ptr(arg_ids, T.i32)
        wts = global_typed_ptr(arg_w, T.f32)
        nm1 = i32_n - fx.Int32(1)
        es, lrs, js, ws = [], [], [], []
        for k in range_constexpr(SORT_R):
            j = bx * fx.Int32(256 * SORT_R) + fx.Int32(k * 256) + tx
            jj = (j < i32_n).select(j, nm1)
            es.append(fx.Int32(ids[jj]))
            ws.append(fx.Float32(wts[jj]))
            js.append(j)
        for k in range_constexpr(SORT_R):
            inc = (js[k] < i32_n).select(fx.Int32(1), fx.Int32(0))
            p = lds_typed_ptr(lds_i32, T.i32, byte_offset=es[k] * fx.Int32(4))
            lrs.append(
                fx.Int32(fx.atomic_add(p, inc, syncscope=fx.rocdl.SyncScope.Workgroup))
            )
        z4 = fx.full(4, 0, fx.Int32)
        for k in range(i32_nz):
            u = (fx.Int32(k) * i32_nwg + bx) * fx.Int32(256) + tx
            if u < i32_u:
                fx.ptr_store(
                    Vec(z4),
                    global_typed_ptr(
                        arg_out, T.i32, align=16, byte_offset=fx.Int64(u) * fx.Int64(16)
                    ),
                )
        gpu.barrier()
        for k in range_constexpr((E + 255) // 256):
            idx = tx + fx.Int32(k * 256)
            if idx < fx.Int32(E):
                c = fx.Int32(hist[idx])
                if c > fx.Int32(0):
                    hist[idx] = fx.Int32(
                        fx.atomic_add(gp(arg_cnt, idx), c, syncscope=AG)
                    )
        gpu.barrier()
        flag = lds_typed_ptr(lds_i32, T.i32, byte_offset=fx.Int32((1024 + 512) * 4))
        if tx == fx.Int32(0):
            # the done flag's value before this launch's last workgroup bumps it (read before the ticket)
            f0 = fx.Int32(fx.atomic_add(gp(arg_cnt, E + 1), fx.Int32(0), syncscope=AG))
            flag[1] = f0
            rocdl.s_waitcnt(vmcnt=0)
            flag[0] = fx.Int32(fx.atomic_add(gp(arg_cnt, E), fx.Int32(1), syncscope=AG))
        gpu.barrier()
        if fx.Int32(flag[0]) == i32_nwg - fx.Int32(1):
            cs, nbs = [], []
            tot = fx.Int32(0)
            for k in range_constexpr(EPT):
                e = tx * fx.Int32(EPT) + fx.Int32(k)
                ee = (e < fx.Int32(E)).select(e, fx.Int32(0))
                c = fx.Int32(fx.atomic_xchg(gp(arg_cnt, ee), fx.Int32(0), syncscope=AG))
                c = (e < fx.Int32(E)).select(c, fx.Int32(0))
                nb = (c + fx.Int32(BM - 1)) // fx.Int32(BM)
                cs.append(c)
                nbs.append(nb)
                tot = tot + nb if k else nb
            buf = [
                lds_typed_ptr(lds_i32, T.i32, byte_offset=fx.Int32(1024 * 4)),
                lds_typed_ptr(lds_i32, T.i32, byte_offset=fx.Int32((1024 + 256) * 4)),
            ]
            buf[0][tx] = tot
            gpu.barrier()
            v = tot
            for s in range_constexpr(8):
                d = 1 << s
                src, dst = buf[s % 2], buf[(s + 1) % 2]
                o = fx.Int32(src[(tx >= fx.Int32(d)).select(tx - fx.Int32(d), tx)])
                v = v + (tx >= fx.Int32(d)).select(o, fx.Int32(0))
                dst[tx] = v
                gpu.barrier()
            off = v - tot
            for k in range_constexpr(EPT):
                e = tx * fx.Int32(EPT) + fx.Int32(k)
                if e < fx.Int32(E):
                    fx.atomic_xchg(gp(arg_offs, e), off, syncscope=AG)
                    fx.atomic_xchg(gp(arg_offs, e + fx.Int32(E)), cs[k], syncscope=AG)
                off = off + nbs[k]
            if tx == fx.Int32(255):
                global_typed_ptr(arg_cumsum, T.i32)[0] = v * fx.Int32(BM)
            rocdl.s_waitcnt(vmcnt=0)
            gpu.barrier()
            if tx == fx.Int32(0):
                fx.atomic_xchg(gp(arg_cnt, E), fx.Int32(0), syncscope=AG)
                fx.atomic_add(gp(arg_cnt, E + 1), fx.Int32(1), syncscope=AG)
        if tx == fx.Int32(0):
            f0r = fx.Int32(flag[1])
            fv = f0r
            while fv == f0r:
                fv = fx.Int32(
                    fx.atomic_add(gp(arg_cnt, E + 1), fx.Int32(0), syncscope=AG)
                )
        gpu.barrier()
        # scatter this workgroup's routes
        os_ = []
        for k in range_constexpr(SORT_R):
            os_.append(
                fx.Int32(fx.atomic_add(gp(arg_offs, es[k]), fx.Int32(0), syncscope=AG))
            )
        sids = global_typed_ptr(arg_sids, T.i32)
        sw = global_typed_ptr(arg_sw, T.f32)
        for k in range_constexpr(SORT_R):
            if js[k] < i32_n:
                pos = os_[k] * fx.Int32(BM) + fx.Int32(hist[es[k]]) + lrs[k]
                sids[pos] = js[k] // fx.Int32(K)
                sw[pos] = ws[k]
        # padding slots and per-block expert ids: thread (e, s)
        for k in range(i32_np):
            t = (fx.Int32(k) * i32_nwg + bx) * fx.Int32(256) + tx
            e = t // fx.Int32(BM)
            s = t % fx.Int32(BM)
            if e < fx.Int32(E):
                o = fx.Int32(fx.atomic_add(gp(arg_offs, e), fx.Int32(0), syncscope=AG))
                c = fx.Int32(
                    fx.atomic_add(
                        gp(arg_offs, e + fx.Int32(E)), fx.Int32(0), syncscope=AG
                    )
                )
                nb = (c + fx.Int32(BM - 1)) // fx.Int32(BM)
                rem = c % fx.Int32(BM)
                # nested: both are runtime values, and `and` on them would not branch in the IR
                if rem != fx.Int32(0):  # noqa: SIM102
                    if s >= rem:
                        pos = (o + nb - fx.Int32(1)) * fx.Int32(BM) + s
                        sids[pos] = i32_m
                        sw[pos] = fx.Float32(0.0)
                if s < nb:
                    sexp = global_typed_ptr(arg_sexp, T.i32)
                    for i in range((nb - s + fx.Int32(BM - 1)) // fx.Int32(BM)):
                        sexp[o + s + fx.Int32(i) * fx.Int32(BM)] = e

    @flyc.jit
    def run(
        arg_ids: fx.Int64,
        arg_w: fx.Int64,
        arg_cnt: fx.Int64,
        arg_offs: fx.Int64,
        arg_sids: fx.Int64,
        arg_sw: fx.Int64,
        arg_sexp: fx.Int64,
        arg_cumsum: fx.Int64,
        arg_out: fx.Int64,
        i32_n: fx.Int32,
        i32_m: fx.Int32,
        i32_u: fx.Int32,
        i32_nz: fx.Int32,
        i32_nwg: fx.Int32,
        i32_np: fx.Int32,
        i32_epoch: fx.Int32,
        stream: fx.Stream,
    ):
        ksort(
            arg_ids,
            arg_w,
            arg_cnt,
            arg_offs,
            arg_sids,
            arg_sw,
            arg_sexp,
            arg_cumsum,
            arg_out,
            i32_n,
            i32_m,
            i32_u,
            i32_nz,
            i32_nwg,
            i32_np,
            i32_epoch,
        ).launch(grid=(fx.Int64(i32_nwg), 1, 1), block=(256, 1, 1), stream=stream)

    return run


_SORT_WS = {}


def sort_routes(topk_ids, topk_weight, E, BM, out):
    """-> sorted_ids (token, padding = M), sorted_weights f32, sorted_experts (per BM block), cumsum[0] =
    padded total; zeroes out."""
    M, K = topk_ids.shape
    dev = topk_ids.device
    ids = topk_ids if topk_ids.dtype == torch.int32 else topk_ids.to(torch.int32)
    ids = ids.contiguous()
    w = topk_weight if topk_weight.dtype == torch.float32 else topk_weight.float()
    w = w.contiguous()
    N = M * K
    key = (dev, E)
    if key not in _SORT_WS:
        _SORT_WS[key] = [
            torch.zeros(E + 2, dtype=torch.int32, device=dev),
            0,
        ]  # counts, ticket, epoch flag
    ws_ = _SORT_WS[key]
    cnt = ws_[0]
    nblk = N // BM + E + 1
    i32 = torch.int32
    offs = torch.empty(2 * E, dtype=i32, device=dev)
    sids = torch.empty(nblk * BM, dtype=i32, device=dev)
    sw = torch.empty(nblk * BM, dtype=torch.float32, device=dev)
    sexp = torch.empty(nblk, dtype=i32, device=dev)
    cumsum = torch.empty(1, dtype=i32, device=dev)
    g1 = (N + 256 * SORT_R - 1) // (256 * SORT_R)
    u = out.numel() * out.element_size() // 16
    nz = (u + g1 * 256 - 1) // (g1 * 256)
    if g1 <= 256:  # one workgroup per CU at most: co-resident for the device-wide wait
        ws_[1] = ws_[1] % 2000000000 + 1
        npad = (E * BM + g1 * 256 - 1) // (g1 * 256)
        _run_compiled(
            compile_sort1(E, K, BM),
            ids.data_ptr(),
            w.data_ptr(),
            cnt.data_ptr(),
            offs.data_ptr(),
            sids.data_ptr(),
            sw.data_ptr(),
            sexp.data_ptr(),
            cumsum.data_ptr(),
            out.data_ptr(),
            int(N),
            int(M),
            int(u),
            int(nz),
            int(g1),
            int(npad),
            int(ws_[1]),
            torch.cuda.current_stream(),
        )
        return sids, sw, sexp, cumsum
    rank = torch.empty(N, dtype=i32, device=dev)
    g3 = (N + 255) // 256
    g3b = (E * BM + 255) // 256
    _run_compiled(
        compile_sort(E, K, BM),
        ids.data_ptr(),
        w.data_ptr(),
        rank.data_ptr(),
        cnt.data_ptr(),
        offs.data_ptr(),
        sids.data_ptr(),
        sw.data_ptr(),
        sexp.data_ptr(),
        cumsum.data_ptr(),
        out.data_ptr(),
        int(N),
        int(M),
        int(u),
        int(nz),
        int(g1),
        int(g3),
        int(g3b),
        torch.cuda.current_stream(),
    )
    return sids, sw, sexp, cumsum


def precompile(M, E, D, INTER):
    """Compile what moe() launches for this problem, launching nothing (COMPILE_ONLY)."""
    import os

    old = os.environ.get("COMPILE_ONLY")
    os.environ["COMPILE_ONLY"] = "1"
    try:
        flyc.compile(
            compile_mx8(D=D, INTER=INTER, NE=E, **CONFIG),
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            int(M),
            8,
            7.0,
            0,
            fx.Stream(None),
        )
    finally:
        if old is None:
            os.environ.pop("COMPILE_ONLY", None)
        else:
            os.environ["COMPILE_ONLY"] = old


def moe(
    rows: torch.Tensor,
    prepared,
    topk_weight: torch.Tensor,
    topk_ids: torch.Tensor,
    out: torch.Tensor,
    swiglu_limit: float = 7.0,
) -> None:
    """rows [M, D] bf16; prepared = prepare(...); topk [M, K] (flattened head*expert ids). out [M, D] bf16."""
    from flydsl.runtime.device import get_rocm_arch  # noqa: F401

    from aiter.fused_moe import moe_sorting

    w1q, w1s, w2q, w2s = prepared
    M, D = rows.shape
    E, two_i, _ = w1q.shape
    INTER = two_i // 2
    assert rows.dtype == torch.bfloat16 and rows.is_contiguous() and D % 32 == 0
    # The sort's count / scan gives each of its 256 threads E / 256 experts: run it over E rounded up to a
    # multiple of 256 (the extra experts get no routes, hence no blocks; the GEMM kernel never reads their weights).
    E_sort = -(-E // 256) * 256
    if (
        E_sort <= 1024
        and out.is_contiguous()
        and (out.numel() * out.element_size()) % 16 == 0
    ):
        sorted_ids, sorted_weights, sorted_experts, cumsum = sort_routes(
            topk_ids, topk_weight, E_sort, CONFIG["BM"], out
        )
    else:
        sorted_ids, sorted_weights, sorted_experts, cumsum, _ = moe_sorting(
            topk_ids, topk_weight, E, D, rows.dtype, CONFIG["BM"], output=out
        )  # the sort kernel zeroes out
    grid = int(sorted_experts.numel())
    launch = compile_mx8(D=D, INTER=INTER, NE=E, **CONFIG)
    _run_compiled(
        launch,
        rows.data_ptr(),
        0,
        w1q.data_ptr(),
        w1s.data_ptr(),
        w2q.data_ptr(),
        w2s.data_ptr(),
        sorted_experts.data_ptr(),
        cumsum.data_ptr(),
        sorted_ids.data_ptr(),
        sorted_weights.data_ptr(),
        int(M),
        grid,
        float(swiglu_limit),
        out.data_ptr(),
        torch.cuda.current_stream(),
    )
