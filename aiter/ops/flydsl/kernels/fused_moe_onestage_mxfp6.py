# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""One-stage fused MoE in MXFP6 for many small experts (FlyDSL, gfx950); op: aiter.ops.flydsl.fused_moe_onestage.

The MXFP8 kernel (fused_moe_onestage_mxfp8.py) with the format layer changed to E2M3 and hill-climbed. One workgroup
(4 waves) per 64-row block of one flattened head*expert expert, rows in routing-sort order, on gfx950's scaled MFMA
(v_mfma_scale_f32_16x16x128_f8f6f4, both operands E2M3):

    X  [64, D]  MXFP6 rows (E8M0 scale 2^ceil(log2(amax / 7.5)) per 32 values, round-half-even, clamp 7.5),
                quantized inside the routing-sort launch and gathered as fp6; the X MFMA fragments are read from
                LDS once and held in registers across chunks
    for each 128-wide chunk c of the expert dim (I = 1280), W1 loads spread over the SwiGLU:
        G, U = X @ W1[c]                 scaled MFMA, K = D = 256 in two 128-steps
        H    = swiglu7(G, U)             f32 registers
        H    -> MXFP6 in registers       a 4x4 permlane transpose gives each lane a full 32-column block, encoded
                                          with v_cvt_scalef32_2xpk16_fp6_f32; one 16 B + one 8 B LDS write
        Y   += H @ W2[c]                 scaled MFMA, K = 128
    out[token] += routing_weight * Y     bf16 atomic scatter
    16-row groups that are all padding skip their stage-1 MFMAs.

FP6 operand of the 16x16x128 MFMA: lane l, g = l // 16, holds row l % 16 and K [32g, 32g + 32) contiguous, code j at
bits [6j, 6j + 6) little-endian over 6 dwords (24 B); its scale operand is the E8M0 of (row l % 16, K block g), as
for FP8. In LDS each 32-value block keeps a 32-B slot (24 B used), so the MXFP8 tile geometry and swizzles carry over.

prepare() quantizes the expert weights once (quant_mx6) and
preshuffles them in pairs (preshuffle_w1_pairs: a gate and an up row group; preshuffle_w2_pairs: two row groups),
48 B per lane in 16-B sections; E8M0 scales repacked as for MXFP8. Outputs are expert-major. Weights prepared by an
earlier layout (preshuffle_q6) do not work with this kernel.

The routing sort is this module's own (sort_routes): the co-resident one-launch sort also quantizes X when its
count grid fits (<= 256 workgroups, the 57840 x 3 production call); larger calls take the count + scatter sort and a
separate FlyDSL X-quant launch. Hill-climbed: 1.03 ms per 57840x3 call on MI355X, against 1.36 ms for the MXFP8
kernel and 2.14 ms for the bf16 one in the same harness; rel 0.37 % vs a torch MXFP6 reference.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm, scf
from flydsl.expr import Float6E2M3FN, const_expr, gpu, range_constexpr, rocdl
from flydsl.expr import math as fmath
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

    _flat_buffer(arg_stids, T.i32, 4)
    _flat_buffer(arg_sweights, T.f32, 4)
    out_bf16 = _flat_buffer(arg_out, T.bf16, 4)

    fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Int32)
    fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Float32)
    atomic_bf16x2 = fx.make_copy_atom(
        fx.rocdl.BufferAtomicPkAdd(fx.BFloat16), fx.BFloat16
    )

    def load_scalar(atom, src, index, elem_ty):
        frag = fx.make_rmem_tensor(1, elem_ty)
        fx.copy(atom, src[None, index], frag)
        return Vec(frag.load())[0]

    # thread row group m_lane holds block rows m_lane * M_REPS + mr: its ids and weights are contiguous, read
    # as M_REPS / 4 dwordx4 each
    assert M_REPS % 4 == 0
    stids4 = ptr_buf_tensor(
        arg_stids, fx.Int32, unit_elems=4, num_records_bytes=fx.Int64(0x7FFFFFF0)
    )
    sw4 = ptr_buf_tensor(
        arg_sweights, fx.Int32, unit_elems=4, num_records_bytes=fx.Int64(0x7FFFFFF0)
    )
    packed = []
    weight = []
    q0 = (m_row + m_lane * fx.Int32(M_REPS)) // fx.Int32(4)
    for q in range_constexpr(M_REPS // 4):
        pv = buf_copy_load(stids4, q0 + fx.Int32(q), fx.Int32, 4)
        wv4 = buf_copy_load(sw4, q0 + fx.Int32(q), fx.Int32, 4)
        for k in range_constexpr(4):
            packed.append(fx.Int32(pv[k]))
            weight.append(fx.Int32(wv4[k]).bitcast(fx.Float32))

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
        row_in_block = m_lane * fx.Int32(M_REPS) + fx.Int32(mr)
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


FP6_MAX = 7.5


def _e2m3_code(v, inv):
    """E2M3 code (sign bit 5 | 5-bit magnitude) of v * inv: round-half-even onto the grid, clamped to 7.5
    (aiter mxfp6_moe_quant.quant_mx's bit arithmetic). inv is an exact power of two."""
    u = fmath.absf(v) * inv
    ue = (u.bitcast(fx.Int32) >> fx.Int32(23)) - fx.Int32(127)
    ee = (ue < fx.Int32(0)).select(fx.Int32(0), ue)
    inv_step = ((fx.Int32(127 + 3) - ee) << fx.Int32(23)).bitcast(fx.Float32)
    qv = fx.Int32(fmath.roundeven(u * inv_step))
    code = ee * fx.Int32(8) + qv
    code = (code > fx.Int32(31)).select(fx.Int32(31), code)
    return code | (v < fx.Float32(0.0)).select(fx.Int32(32), fx.Int32(0))


def _pack6(codes):
    """32 6-bit codes -> 6 dwords, code j at bits [6j, 6j + 6) little-endian."""
    words = []
    for wi in range(6):
        acc = None
        for j in range(32):
            lo = 6 * j
            if lo // 32 == wi:
                t = codes[j] << fx.Int32(lo % 32) if lo % 32 else codes[j]
            elif (lo + 5) // 32 == wi:
                t = fx.Int32(fx.Uint32(codes[j]) >> fx.Uint32(32 - lo % 32))
            else:
                continue
            acc = t if acc is None else acc | t
        words.append(acc)
    return words


def _mx6_scale(amax):
    """Biased E8M0 exponent of 2^ceil(log2(amax / 7.5)) on the f32 bits (127 for amax = 0, >= 1), and 2^-e."""
    xb = (amax / fx.Float32(FP6_MAX)).bitcast(fx.Int32)
    ex = (xb + fx.Int32(0x7FFFFF)) >> fx.Int32(23)
    ex = (amax == fx.Float32(0.0)).select(fx.Int32(127), ex)
    ex = (ex < fx.Int32(1)).select(fx.Int32(1), ex)
    return ex, ((fx.Int32(254) - ex) << fx.Int32(23)).bitcast(fx.Float32)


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

    ntok = fx.Int64(i32_ntok)
    ptr_buf_tensor(
        arg_xq, fx.Int32, unit_elems=4, num_records_bytes=ntok * (D * 2)
    )  # bf16 rows
    W1B, W2B = NE * 2 * INTER * D * 3 // 4, NE * D * INTER * 3 // 4  # packed fp6 bytes
    w1 = ptr_buf_tensor(
        arg_w1q, fx.Int32, unit_elems=4, num_records_bytes=fx.Int64(W1B)
    )
    ptr_buf_tensor(arg_w1q, fx.Int32, unit_elems=2, num_records_bytes=fx.Int64(W1B))
    # repacked scales (prepare): w1s one dwordx2 per lane per chunk [gate, up], byte ni*2+ks (MFMA opsel_a);
    # w2s one dword per lane per chunk, byte ni (MFMA opsel_b)
    w1s = ptr_buf_tensor(
        arg_w1s,
        fx.Int32,
        unit_elems=2,
        num_records_bytes=fx.Int64(NE * 2 * INTER * (D // 32)),
    )
    w2 = ptr_buf_tensor(
        arg_w2q, fx.Int32, unit_elems=4, num_records_bytes=fx.Int64(W2B)
    )
    ptr_buf_tensor(arg_w2q, fx.Int32, unit_elems=2, num_records_bytes=fx.Int64(W2B))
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
    n_u = BM * UPR // 256
    xq6 = ptr_buf_tensor(arg_xq, fx.Int32, unit_elems=4, num_records_bytes=ntok * D)
    toks = []
    for i in range_constexpr(n_u):
        c = tx + fx.Int32(i * 256)
        t = token(c // fx.Int32(UPR))
        toks.append((t < i32_ntok).select(t, fx.Int32(0)))
    # a 16-row group whose first row is padding is all padding (padding ends an expert's last block)
    live_tok = [
        fx.Int32(rocdl.readfirstlane(T.i32, _raw(token(fx.Int32(mi * 16)))))
        for mi in range(m_repeat)
    ]
    raw = []
    for i in range_constexpr(n_u):
        c = tx + fx.Int32(i * 256)
        raw.append(
            buf_copy_load(xq6, toks[i] * fx.Int32(UPR) + c % fx.Int32(UPR), fx.Int32, 4)
        )
    for i in range_constexpr(n_u):
        c = tx + fx.Int32(i * 256)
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

    def glob_frag(b4, b2, fi):
        # preshuffled (prepare): fragment fi (16 rows x 128 K) is 1536 B: lane l's first 16 B at [16l, +16),
        # its last 8 B at 1024 + [8l, +8)
        lo = buf_copy_load(b4, fi * fx.Int32(96) + lane, fx.Int32, 4)
        hi = buf_copy_load(b2, fi * fx.Int32(192) + fx.Int32(128) + lane, fx.Int32, 2)
        f = fx.make_rmem_tensor(6, fx.Int32)
        f.store(
            Vec.from_elements(
                [lo[i] for i in range(4)] + [hi[i] for i in range(2)], fx.Int32
            )
        )
        return f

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
            (e * fx.Int32(n_chunks) + fx.Int32(cc)) * fx.Int32(256)
            + wave * fx.Int32(64)
            + lane,
            fx.Int32,
            2,
        )

    def _stage1(mi, ks, a, bg, bu, tg=None, tu=None):
        tg = tg or acc_g[mi]
        tu = tu or acc_u[mi]
        # transposed: A = W1 rows (expert columns), B = X rows (tokens), so a lane's 4 accumulators
        # are 4 consecutive expert columns of one token (one 3-byte fp6 group of H)
        for ni in range_constexpr(num_acc_1):
            ob = (mi % 2) * 2 + ks
            fx.gemm(
                atom_at(ni * 2 + ks, ob),
                tg[ni],
                bg[ni],
                a,
                tg[ni],
                scale_a=sgw,
                scale_b=xsw[mi // 2],
            )
            fx.gemm(
                atom_at(ni * 2 + ks, ob),
                tu[ni],
                bu[ni],
                a,
                tu[ni],
                scale_a=suw,
                scale_b=xsw[mi // 2],
            )

    # chunk c+1's first K step of W1 (and its scales) is issued at the end of chunk c's quantize
    pre_w1s = load_w1s(0)
    pre_w1 = load_w1(0, 0)
    live = [t < i32_ntok for t in live_tok]
    xfr_all = []
    for ks in range_constexpr(KS1):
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
        xfr_all.append(xfr)
    pre_ks1_0 = None  # chunk c + 1's first W1 pair, loaded at the end of chunk c (c is unrolled)
    for c in range_constexpr(n_chunks):
        # ---- stage 1: G, U for this wave's 32 gate / 32 up columns of chunk c
        for mi in range_constexpr(m_repeat):
            for ni in range_constexpr(num_acc_1):
                acc_g[mi][ni].store(zero4)
                acc_u[mi][ni].store(zero4)
        w1s_c = pre_w1s
        sgw = fx.Int32(w1s_c[0])
        suw = fx.Int32(w1s_c[1])
        if c > 0:
            f1g, f1u = load_w1_ni(c, 1, 1)
            w1_ks1 = ([pre_ks1_0[0], f1g], [pre_ks1_0[1], f1u])
        else:
            w1_ks1 = load_w1(c, 1)
        for ks in range_constexpr(KS1):
            bg, bu = pre_w1 if ks == 0 else w1_ks1
            for mi in range_constexpr(m_repeat):
                a = xfr_all[ks][mi]
                if const_expr(mi == 0):
                    _stage1(mi, ks, a, bg, bu)
                else:
                    _accs = [acc_g[mi][ni] for ni in range(num_acc_1)] + [
                        acc_u[mi][ni] for ni in range(num_acc_1)
                    ]
                    _old = [t.load().ir_value() for t in _accs]
                    _ifop = scf.IfOp(
                        _raw(live[mi]), [v.type for v in _old], has_else=True
                    )
                    with ir.InsertionPoint(_ifop.then_block):
                        _tg = [
                            fx.make_rmem_tensor(4, fx.Float32) for _ in range(num_acc_1)
                        ]
                        _tu = [
                            fx.make_rmem_tensor(4, fx.Float32) for _ in range(num_acc_1)
                        ]
                        for _k, _t in enumerate(_tg + _tu):
                            _t.store(fx.Vector(_old[_k]))
                        _stage1(mi, ks, a, bg, bu, _tg, _tu)
                        scf.YieldOp([t.load().ir_value() for t in _tg + _tu])
                    with ir.InsertionPoint(_ifop.else_block):
                        scf.YieldOp(_old)
                    for _k, _t in enumerate(_accs):
                        _t.store(fx.Vector(_ifop.results[_k]))
        # W2[c] for stage 2, issued before the H quantize so its latency hides under it
        bys = []
        for np_ in range_constexpr(num_acc_y // 2):
            # pair (ni = 2np, 2np + 1) of chunk c
            pgrp = (
                e * fx.Int32(D // 32)
                + wave * fx.Int32(ny_per_wave // 32)
                + fx.Int32(np_)
            )
            f0, f1 = glob_pair(w2, pgrp * fx.Int32(n_chunks) + fx.Int32(c))
            bys += [f0, f1]
        sbw = fx.Int32(
            w2s[
                ((e * fx.Int32(n_chunks) + fx.Int32(c)) * fx.Int32(4) + wave)
                * fx.Int32(64)
                + lane
            ]
        )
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
                _swiglu4s(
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
            pre_ks1_0 = load_w1_ni(c + 1, 1, 0)
        gpu.barrier()
        # ---- stage 2: Y += H @ W2[c] for this wave's 64 output columns (K = 128, one step)
        hsw = fx.Int32(ldsw[fx.Int32((HS_OFF + hb) // 4) + lane])
        for mi in range_constexpr(m_repeat):
            row = fx.Int32(mi * 16) + r16
            hrow = fx.Int32(H_OFF + hb) + row * fx.Int32(TILE_I)
            a = lds_frag(
                hrow + ((g * fx.Int32(2)) ^ hrow_sw) * fx.Int32(16),
                hrow + ((g * fx.Int32(2) + fx.Int32(1)) ^ hrow_sw) * fx.Int32(16),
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
def compile_mx6(*, BM, D, INTER, NE, TILE_I):
    assert D % 128 == 0 and INTER % TILE_I == 0 and TILE_I == 128 and BM % 16 == 0
    lds_bytes = max(
        BM * D + BM * (D // 32) + 2 * (BM * TILE_I + BM * (TILE_I // 32)) + 64,
        BM * D * 4,
    )

    @fx.struct
    class SharedStorage:
        raw: fx.Array[fx.Uint8, lds_bytes, 16]

    @flyc.kernel(
        name=f"fused_moe_onestage_mxfp6_bm{BM}_d{D}_i{INTER}_ne{NE}",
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


def prepare(W_gate: torch.Tensor, W_up: torch.Tensor, W_down: torch.Tensor):
    """W_gate/W_up [E, D, I], W_down [E, I, D] -> prepare_w of the stacked w1 / transposed w2."""
    return prepare_w(
        torch.cat([W_gate.transpose(1, 2), W_up.transpose(1, 2)], 1),
        W_down.transpose(1, 2),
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


def preshuffle_q6(wq):
    """[E, N, K * 3 / 4] packed fp6 -> same shape, each 16-row x 128-K fragment (1536 B) stored as lane l = 16g + r16's
    first 16 B at [16l, +16) then its last 8 B at 1024 + [8l, +8): lane l holds row r16, K block g (24 B).
    Fragments ordered [E, N/16, K/128]."""
    E, N, KB = wq.shape
    assert N % 16 == 0 and KB % 96 == 0
    t = wq.reshape(E, N // 16, 16, KB // 96, 4, 24).permute(
        0, 1, 3, 4, 2, 5
    )  # E, n16, kb, g, r16, 24
    t = t.reshape(E, N // 16, KB // 96, 64, 24)
    out = torch.cat(
        [
            t[..., :16].reshape(E, N // 16, KB // 96, 1024),
            t[..., 16:].reshape(E, N // 16, KB // 96, 512),
        ],
        -1,
    )
    return out.reshape(E, N, KB).contiguous()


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
def compile_sort1(E, K, BM, D=256):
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
        arg_x: fx.Int64,
        arg_xq: fx.Int64,
        i32_nxb: fx.Int32,
        i32_nxq: fx.Int32,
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
        # X rows -> MXFP6 slots for the expert kernel (compile_xquant's work), while the last workgroup scans
        xb = ptr_buf_tensor(
            arg_x,
            fx.Int32,
            unit_elems=4,
            num_records_bytes=fx.Int64(i32_nxb) * fx.Int64(64),
        )
        q4 = ptr_buf_tensor(
            arg_xq,
            fx.Int32,
            unit_elems=4,
            num_records_bytes=fx.Int64(i32_nxb) * fx.Int64(32),
        )
        for k in range(i32_nxq):
            cq = (fx.Int32(k) * i32_nwg + bx) * fx.Int32(256) + tx
            if cq < i32_nxb:
                xwords, xex = _xq_block(
                    [
                        buf_copy_load(xb, cq * fx.Int32(4) + fx.Int32(j), fx.Int32, 4)
                        for j in range_constexpr(4)
                    ]
                )
                buf_copy_store(
                    q4,
                    cq * fx.Int32(2),
                    Vec.from_elements(xwords[0:4], fx.Int32),
                    fx.Int32,
                    4,
                )
                buf_copy_store(
                    q4,
                    cq * fx.Int32(2) + fx.Int32(1),
                    Vec.from_elements(xwords[4:6] + [xex, fx.Int32(0)], fx.Int32),
                    fx.Int32,
                    4,
                )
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
        arg_x: fx.Int64,
        arg_xq: fx.Int64,
        i32_nxb: fx.Int32,
        i32_nxq: fx.Int32,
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
            arg_x,
            arg_xq,
            i32_nxb,
            i32_nxq,
        ).launch(grid=(fx.Int64(i32_nwg), 1, 1), block=(256, 1, 1), stream=stream)

    return run


_SORT_WS = {}


def sort_routes(topk_ids, topk_weight, E, BM, out, rows=None, xq=None):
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
        Mx, Dx = rows.shape
        nxb = Mx * (Dx // 32)
        nxq = (nxb + g1 * 256 - 1) // (g1 * 256)
        _run_compiled(
            compile_sort1(E, K, BM, Dx),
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
            rows.data_ptr(),
            xq.data_ptr(),
            int(nxb),
            int(nxq),
            torch.cuda.current_stream(),
        )
        return sids, sw, sexp, cumsum, True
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
    return sids, sw, sexp, cumsum, False


def precompile(M, E, D, INTER):
    """Compile what moe() launches for this problem, launching nothing (COMPILE_ONLY)."""
    import os

    old = os.environ.get("COMPILE_ONLY")
    os.environ["COMPILE_ONLY"] = "1"
    try:
        flyc.compile(
            compile_mx6(D=D, INTER=INTER, NE=E, **CONFIG),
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
    xq = torch.empty((M, D), dtype=torch.uint8, device=rows.device)
    xq_done = False
    # The sort's count / scan gives each of its 256 threads E / 256 experts: run it over E rounded up to a
    # multiple of 256 (the extra experts get no routes, hence no blocks; the GEMM kernel never reads their weights).
    E_sort = -(-E // 256) * 256
    if (
        E_sort <= 1024
        and out.is_contiguous()
        and (out.numel() * out.element_size()) % 16 == 0
    ):
        sorted_ids, sorted_weights, sorted_experts, cumsum, xq_done = sort_routes(
            topk_ids, topk_weight, E_sort, CONFIG["BM"], out, rows, xq
        )
    else:
        sorted_ids, sorted_weights, sorted_experts, cumsum, _ = moe_sorting(
            topk_ids, topk_weight, E, D, rows.dtype, CONFIG["BM"], output=out
        )  # the sort kernel zeroes out
    grid = int(sorted_experts.numel())
    if not xq_done:
        nblk = M * (D // 32)
        _run_compiled(
            compile_xquant(D),
            rows.data_ptr(),
            xq.data_ptr(),
            int(nblk),
            int((nblk + 255) // 256),
            torch.cuda.current_stream(),
        )
    launch = compile_mx6(D=D, INTER=INTER, NE=E, **CONFIG)
    _run_compiled(
        launch,
        xq.data_ptr(),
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
