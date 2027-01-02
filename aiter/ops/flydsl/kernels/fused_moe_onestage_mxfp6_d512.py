# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""One-stage fused MoE with MXFP6 (W6A6) experts (FlyDSL, gfx950); op: aiter.ops.flydsl.fused_moe_onestage.

The MXFP8 kernel (fused_moe_onestage_mxfp8.py) with the format layer changed to E2M3, built for D 512 (TILE_I 256,
8 waves). A persistent grid (_persist_grid: one workgroup per CU, a multiple of 8) walks the 64-row blocks of the
routing sort, block p, p + P, ..., remapped so each XCD takes a contiguous run of sorted blocks (one expert's blocks
share an L2). Each block runs on gfx950's scaled MFMA v_mfma_scale_f32_32x32x64_f8f6f4, both operands E2M3:

    X  [64, D]  MXFP6 rows (E8M0 scale 2^ceil(log2(amax / 7.5)) per 32 values, round-half-even, clamp 7.5),
                quantized by compile_xquant before the kernel and gathered as fp6 into LDS rows of pitch D + 16;
                the next block's X rows, expert id and first W1 step are loaded during this block's tail
    for each chunk c (D / 2 wide) of the expert dim:
        G, U = X @ W1[c]                 scaled MFMA (transposed: A = W1 rows, B = X rows), K = D in 64-steps;
                                          W1 one 128-K step and X one 64-K step ahead of their MFMAs
        H    = swiglu(G, U)              f32 registers, interleaved with chunk c - 1's stage-2 MFMAs
        H    -> MXFP6 in registers       one permlane32 swap gives each lane a full 32-column block, encoded
                                          with v_cvt_scalef32_2xpk16_fp6_f32; H double-buffered in LDS by chunk
        Y   += H @ W2[c - 1]             scaled MFMA, K = D / 2 in 64-steps, one chunk behind stage 1; W2 two
                                          64-K steps ahead, the first two during chunk c's last stage-1 steps
    out[token] += routing_weight * Y     bf16 atomic scatter (atomic_bf16_epilog32)

The two wave halves meet each chunk's one barrier at different stage-1 steps, so one half's SwiGLU / quantize
(run at s_setprio 1) overlaps the other half's MFMAs.

FP6 operand of the 32x32x64 MFMA: lane l = 32h + r holds row r and K block 2k + h (32 values, 24 B), code j at
bits [6j, 6j + 6) little-endian over 6 dwords; its scale operand is the E8M0 of (row r, K block 2k + h), one byte
of a dword picked by the MFMA's opsel.

prepare_w() quantizes the expert weights once (quant_mx6) and preshuffles them in pairs of 32-row groups at one
64-K step (preshuffle_w1_pairs32: a gate and an up group; preshuffle_w2_pairs32: two output-column groups), 48 B
per lane in three 1024-B sections, so a pair is three dwordx4 buffer loads at one wave-uniform offset. The E8M0
scales are repacked per lane (repack_w1s32, repack_w2s32) with bytes in MFMA opsel order. The routing sort is
fused_moe_onestage_common.sort_routes.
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
    epilog_lds_bytes,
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


@flyc.jit
def atomic_bf16_epilog32(lds_i32, accm, pre, arg_out, m_row, wave, lane, i32_M, BM, D):
    """atomic_bf16_epilog (fused_moe_onestage_common) for 32x32 accumulators: accm[mt][nt] holds, at lane l,
    value j, row 32 mt + 8 (j // 4) + 4 (l // 32) + j % 4 and column 64 wave + 32 nt + l % 32.
    """
    assert D % 64 == 0
    m_groups = D // 32
    M_REPS = BM // m_groups
    s_count = D // 64
    pitch = D + 4
    U = min(4, M_REPS)
    assert M_REPS % U == 0 and U in (2, 4)
    lane_div_32 = lane // fx.Int32(32)
    lane_mod_32 = lane % fx.Int32(32)
    stage = lds_typed_ptr(lds_i32, T.f32)
    tx = fx.Int32(gpu.thread_id("x"))
    m_lane = tx // fx.Int32(32)
    col_start = (tx % fx.Int32(32)) * fx.Int32(2)
    out2 = ptr_buf_tensor(
        arg_out,
        fx.BFloat16,
        unit_elems=2,
        num_records_bytes=fx.Int64(i32_M) * fx.Int64(D * 2),
    )
    atomic_bf16x2 = fx.make_copy_atom(
        fx.rocdl.BufferAtomicPkAdd(fx.BFloat16), fx.BFloat16
    )

    packed = [fx.Int32(pre[i]) for i in range(M_REPS)]
    weight = [fx.Int32(pre[M_REPS + i]).bitcast(fx.Float32) for i in range(M_REPS)]

    for mt in range_constexpr(2):
        for nt in range_constexpr(2):
            col = wave * fx.Int32(64) + fx.Int32(nt * 32) + lane_mod_32
            vec = Vec(accm[mt][nt])
            for j in range_constexpr(16):
                row = fx.Int32(mt * 32 + 8 * (j // 4) + j % 4) + lane_div_32 * fx.Int32(
                    4
                )
                stage[row * fx.Int32(pitch) + col] = fx.Float32(vec[j])

    gpu.barrier()

    pks = []
    for mr in range_constexpr(M_REPS):
        row = m_lane * fx.Int32(M_REPS) + fx.Int32(mr)
        wv = Vec.from_elements([weight[mr], weight[mr]], fx.Float32)
        prow = []
        for s in range_constexpr(s_count):
            v2 = Vec(
                lds_vec_load(
                    lds_i32,
                    (row * fx.Int32(pitch) + col_start + fx.Int32(s * 64))
                    * fx.Int32(4),
                    Vec.make_type(2, fx.Float32),
                    fx.Float32,
                    align=8,
                )
            )
            prow.append((v2 * wv).to(fx.BFloat16))
        pks.append(prow)

    # raw s_waitcnt (no fx wait op): every id / weight load is done long since; wait for them once here, so the
    # waits at the joins of the guarded atomics below do not count the atomics in flight
    rocdl.s_waitcnt(vmcnt=0)
    for mr in range_constexpr(M_REPS):
        token = packed[mr] & fx.Int32(0x00FFFFFF)
        if token < i32_M:
            pair0 = (token * fx.Int32(D) + col_start) // fx.Int32(2)
            for s in range_constexpr(s_count):
                frag = fx.make_rmem_tensor(2, fx.BFloat16)
                frag.store(pks[mr][s])
                fx.copy(
                    atomic_bf16x2,
                    frag,
                    fx.slice(out2, (pair0 + fx.Int32(s * 32), None)),
                )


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
    pf=None,
    nxt=None,
    fetch_only=False,
):
    NW = D // 64  # waves: 4 at D 256, 8 at D 512 (TILE_I = 32 * NW)
    NTHR = 64 * NW
    m_repeat = BM // 16
    KS1 = D // 128  # stage-1 K steps
    n1_per_wave = TILE_I // NW  # gate (and up) columns of a chunk per wave
    num_acc_1 = n1_per_wave // 16
    n_chunks = INTER // TILE_I
    WS1 = (
        2 * num_acc_1 * KS1 // 4
    )  # W1 scale dwords per lane per chunk: gate then up, byte k per 64-K step
    GW = WS1 // 2
    # only D 512 is built: stage 1 on the 32x32x64 MFMA (asserted below)
    TUNED_256 = D == 256
    assert (
        n1_per_wave == 32 and m_repeat == 4
    ), "H scale blocks are one wave's 32 columns"

    m_row = bx * fx.Int32(BM)
    tx = fx.Int32(gpu.thread_id("x"))

    # LDS (bytes): X [BM, XPITCH] (32-B slot per 32-value fp6 block, 24 B used) | X scales [BM, D/32] | two H
    # buffers, each H [BM, TILE_I] (paired records, row pitch HP) | H scales [BM, TILE_I/32]
    XPITCH = (
        D + 16
    )  # padded X row pitch: 16 rows hit 16 distinct 16-B bank slots, no swizzle needed
    XS_OFF = BM * XPITCH
    H_OFF = XS_OFF + BM * (D // 32)
    HS_OFF = H_OFF + BM * TILE_I
    HBUF = BM * TILE_I + BM * (
        TILE_I // 32
    )  # H is double-buffered by chunk parity: one barrier per chunk
    HP = (
        3 * (TILE_I // 32) + 1
    ) * 16  # H row pitch (bytes): per token r, 48 B per wave (rows r, r + 32) + 16 pad
    SCRATCH = H_OFF + 2 * HBUF  # 64 B of write sink for predicated-off lanes
    ldsw = lds_typed_ptr(lds_i32, T.i32)
    ldsb = lds_typed_ptr(lds_i32, T.i8)

    W1B, W2B = NE * 2 * INTER * D * 3 // 4, NE * D * INTER * 3 // 4  # packed fp6 bytes
    # raw buffer resources: glob_pair issues raw_ptr_buffer_load with a wave-uniform soffset, which
    # buf_copy_load (one element index, all in voffset) does not expose
    w1 = (
        None,
        rocdl.get_buffer_rsrc(
            fx.get_iter(
                ptr_buf_tensor(
                    arg_w1q, fx.Int32, unit_elems=4, num_records_bytes=fx.Int64(W1B)
                )
            )
        ),
    )
    # repacked scales (repack_w1s32): WS1 dwords per lane per chunk, gate then up, byte k per 64-K step (MFMA opsel_a)
    w1s = ptr_buf_tensor(
        arg_w1s,
        fx.Int32,
        unit_elems=WS1,
        num_records_bytes=fx.Int64(NE * 2 * INTER * (D // 32)),
    )
    w2 = (
        None,
        rocdl.get_buffer_rsrc(
            fx.get_iter(
                ptr_buf_tensor(
                    arg_w2q, fx.Int32, unit_elems=4, num_records_bytes=fx.Int64(W2B)
                )
            )
        ),
    )
    # repacked for 32x32x64 (repack_w2s32): a dwordx2 per lane per chunk, byte 2k + nt
    w2s = ptr_buf_tensor(
        arg_w2s,
        fx.Int32,
        unit_elems=2,
        num_records_bytes=fx.Int64(NE * D * (INTER // 32)),
    )

    def token(row_local, mrow=None):
        return fx.Int32(
            _global_i32_at(arg_mind, (m_row if mrow is None else mrow) + row_local)
        ) & fx.Int32(0x00FFFFFF)

    lane16 = lane * fx.Int32(16)
    _v4i32 = T.vec(4, T.i32)

    def glob_pair(b4, pi):
        # paired preshuffle (prepare_w): pair pi (two 32-row x 64-K fragments) is 3072 B in 3 sections of 1024 B;
        # lane l's 48 B (fragment 0's 24 B then fragment 1's) are its 16 B at section s, [16l, +16).
        # voffset = 16 lane (one VGPR for every load), soffset = 3072 pi (wave-uniform), section = immediate;
        # raw readfirstlane / raw_ptr_buffer_load: buf_copy_load has no soffset operand
        rs = b4[1]
        soff = rocdl.readfirstlane(T.i32, _raw(pi * fx.Int32(3072)))
        d = []
        for s in range_constexpr(3):
            v = Vec(
                rocdl.raw_ptr_buffer_load(
                    _v4i32, rs, _raw(lane16 + fx.Int32(s * 1024)), soff, 0
                )
            )
            d += [v[i] for i in range(4)]
        f0 = fx.make_rmem_tensor(6, fx.Int32)
        f0.store(Vec.from_elements(d[0:6], fx.Int32))
        f1 = fx.make_rmem_tensor(6, fx.Int32)
        f1.store(Vec.from_elements(d[6:12], fx.Int32))
        return f0, f1

    KS64 = D // 64

    def load_w1_ni(cc, ks, ni, ee=None):
        # 32x32x64 pairs [E, I/32, D/64]: 32-row group e*I/32 + cc*TILE_I/32 + wave, 64-K step 2 ks + ni
        bgrp = (
            (e if ee is None else ee) * fx.Int32(INTER // 32)
            + fx.Int32(cc * TILE_I // 32)
            + wave
        )
        return glob_pair(w1, bgrp * fx.Int32(KS64) + fx.Int32(2 * ks + ni))

    def load_w1(cc, ks, ee=None):
        bg, bu = [], []
        for ni in range_constexpr(2):
            fgp, fup = load_w1_ni(cc, ks, ni, ee)
            bg.append(fgp)
            bu.append(fup)
        return bg, bu

    def load_w1s(cc, ee=None):
        return buf_copy_load(
            w1s,
            ((e if ee is None else ee) * fx.Int32(n_chunks) + fx.Int32(cc))
            * fx.Int32(NTHR)
            + wave * fx.Int32(64)
            + lane,
            fx.Int32,
            WS1,
        )

    NBR = D // 32  # blocks per row
    UPR = D // 16  # 16-B units per row
    SW = D // 128  # X scale words per row
    n_u = BM * UPR // NTHR
    xq6 = ptr_buf_tensor(
        arg_xq, fx.Int32, unit_elems=4, num_records_bytes=fx.Int64(i32_ntok) * D
    )

    def fetch(bxl):
        # a block's expert id, chunk 0's first W1 step and scales, and its X rows (pre-quantized by xquant as
        # 32-B slots per 32-value block, a 16-B unit per lane; padding rows load row 0), as flat vectors so the
        # persistent loop can carry them from the previous block's tail; raw readfirstlane keeps the expert id in
        # an SGPR (no fx uniform-value op)
        ee = rocdl.readfirstlane(T.i32, _raw(_global_i32_at(arg_eids, bxl)))
        mrow = bxl * fx.Int32(BM)
        ws = Vec(load_w1s(0, ee))
        bg, bu = load_w1(0, 0, ee)
        ww = []
        for ni in range(2):
            for f in (bg[ni], bu[ni]):
                fv = Vec(f.load())
                ww += [fx.Int32(fv[i]) for i in range(6)]
        xw = []
        for i in range_constexpr(n_u):
            c = tx + fx.Int32(i * NTHR)
            t = token(c // fx.Int32(UPR), mrow)
            t = (t < i32_ntok).select(t, fx.Int32(0))
            v = buf_copy_load(xq6, t * fx.Int32(UPR) + c % fx.Int32(UPR), fx.Int32, 4)
            xw += [fx.Int32(v[k]) for k in range(4)]
        return (
            fx.Int32(ee),
            Vec.from_elements(xw, fx.Int32),
            Vec.from_elements(ww, fx.Int32),
            Vec.from_elements([fx.Int32(ws[i]) for i in range(WS1)], fx.Int32),
        )

    if fetch_only:
        return fetch(bx)
    pe, px, pw, ps = pf
    # the carried expert id is wave-uniform: back into an SGPR (raw readfirstlane, no fx uniform-value op)
    e = rocdl.readfirstlane(T.i32, _raw(pe))
    pre_w1s = ps
    pre_w1 = ([], [])
    for ni in range(2):
        for j in range(2):
            f = fx.make_rmem_tensor(6, fx.Int32)
            f.store(
                Vec.from_elements(
                    [fx.Int32(pw[12 * ni + 6 * j + i]) for i in range(6)], fx.Int32
                )
            )
            pre_w1[j].append(f)
    raw = [[px[4 * i + k] for k in range(4)] for i in range(n_u)]
    # unused since padding groups no longer skip stage 1; kept because it emits global loads and readfirstlanes
    # (expected dead, but dropping them has not been checked against the generated ISA)
    live_tok = [  # noqa: F841
        fx.Int32(rocdl.readfirstlane(T.i32, _raw(token(fx.Int32(mi * 16)))))
        for mi in range(m_repeat)
    ]
    for i in range_constexpr(n_u):
        c = tx + fx.Int32(i * NTHR)
        row, u = c // fx.Int32(UPR), c % fx.Int32(UPR)
        xoff = row * fx.Int32(XPITCH) + u * fx.Int32(16)
        # tail units (odd u) of rows with bit 4 set keep their 8 B in the upper half: the b64 tail reads of
        # rows r and r + 16 (one 32-lane phase) then hit different banks
        swp = ((u & fx.Int32(1)) | (row & fx.Int32(16))) == fx.Int32(17)
        xw = [fx.Int32(raw[i][k]) for k in range(4)]
        xw = [swp.select(xw[k ^ 2], xw[k]) for k in range(4)]
        fx.ptr_store(
            Vec.from_elements(xw, fx.Int32),
            lds_typed_ptr(lds_i32, T.i32, align=16, byte_offset=xoff),
        )
        # odd units carry their block's scale byte; even units write it to the scratch sink
        sdst = ((u & fx.Int32(1)) == fx.Int32(1)).select(
            fx.Int32(XS_OFF) + row * fx.Int32(NBR) + (u >> fx.Int32(1)),
            fx.Int32(SCRATCH) + (tx & fx.Int32(63)),
        )
        ldsb[sdst] = fx.Int8(_raw(fx.Int32(raw[i][2])))

    def lds_pair(off):
        # a lane's 48 B at off (16-B aligned): fragment of token r32 then of token 32 + r32
        d = []
        for s in range_constexpr(3):
            v = Vec(
                lds_vec_load(
                    lds_i32,
                    off + fx.Int32(16 * s),
                    Vec.make_type(4, fx.Int32),
                    fx.Int32,
                    align=16,
                )
            )
            d += [v[i] for i in range(4)]
        f0 = fx.make_rmem_tensor(6, fx.Int32)
        f0.store(Vec.from_elements(d[0:6], fx.Int32))
        f1 = fx.make_rmem_tensor(6, fx.Int32)
        f1.store(Vec.from_elements(d[6:12], fx.Int32))
        return [f0, f1]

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
    _atoms32 = {}

    def atom32(oa, ob):
        if (oa, ob) not in _atoms32:
            _atoms32[(oa, ob)] = fx.make_mma_atom(
                fx.rocdl.cdna4.MFMA_Scale(
                    32, 32, 64, Float6E2M3FN, Float6E2M3FN, opsel_a=oa, opsel_b=ob
                )
            )
        return _atoms32[(oa, ob)]

    for _oa in range(4):
        for _ob in range(4):
            atom32(_oa, _ob)
    h32 = lane // fx.Int32(32)
    r32 = lane % fx.Int32(32)
    # stage 2 on 32x32x64: acc_y[mt][nt], lane l: token 32 mt + 8 (j // 4) + 4 (l // 32) + j % 4,
    # output column 64 wave + 32 nt + l % 32
    acc_y = [[fx.make_rmem_tensor(16, fx.Float32) for _ in range(2)] for _ in range(2)]
    for mt in range_constexpr(2):
        for nt in range_constexpr(2):
            acc_y[mt][nt].store(fx.full(16, 0.0, fx.Float32))
    # stage 1 on 32x32x64: acc_g[mt] / acc_u[mt] 16 values each (mt = 32-token half)
    acc_g = [fx.make_rmem_tensor(16, fx.Float32) for _ in range(2)]
    acc_u = [fx.make_rmem_tensor(16, fx.Float32) for _ in range(2)]
    zt = fx.make_rmem_tensor(16, fx.Float32)
    zt.store(fx.full(16, 0.0, fx.Float32))
    KS64 = D // 64
    gpu.barrier()
    # X scales in 2 * KS64 / 4 dwords: byte mt * KS64 + k = E8M0 of (token 32 mt + r32, K block 2k + h32)
    xsw = []
    for hh in range_constexpr(2 * KS64 // 4):
        wv = fx.Int32(0)
        for j in range_constexpr(4):
            mt, k = (4 * hh + j) // KS64, (4 * hh + j) % KS64
            row = fx.Int32(mt * 32) + r32
            b = (
                fx.Int32(
                    ldsw[fx.Int32(XS_OFF // 4) + row * fx.Int32(SW) + fx.Int32(k // 2)]
                )
                >> (h32 * fx.Int32(8) + fx.Int32((k % 2) * 16))
            ) & fx.Int32(0xFF)
            wv = wv | (b << fx.Int32(8 * j)) if j else b
        xsw.append(wv)

    def _stage1(mt, k, a, fg, fu):
        # transposed: A = W1 rows (32 expert columns), B = X rows (32 tokens); lane l holds token 32 mt + l % 32,
        # columns 8 (j // 4) + 4 (l // 32) + j % 4
        xb = mt * KS64 + k
        fx.gemm(
            atom32(k % 4, xb % 4),
            acc_g[mt],
            fg,
            a,
            zt if k == 0 else acc_g[mt],
            scale_a=sgw[k // 4],
            scale_b=xsw[xb // 4],
        )
        fx.gemm(
            atom32(k % 4, xb % 4),
            acc_u[mt],
            fu,
            a,
            zt if k == 0 else acc_u[mt],
            scale_a=suw[k // 4],
            scale_b=xsw[xb // 4],
        )

    @flyc.jit
    def _stage1_if(is_live, mi, ks, a, bg, bu):
        # runtime branch (a jit helper, so the frontend rewrites it): a 16-row group of padding skips its MFMAs
        if is_live:
            _stage1(mi, ks, a, bg, bu)

    # X fragment of (mt, k): token 32 mt + r32, block 2k + h32 = 16-B units 4k + 2h32 (+1) of the padded row; the
    # 8-B tail is in the upper half of its unit for rows with bit 4 set (see the X store above).
    # k = 4q + p -> 256 q + 64 p + 32 h32, so one base per p and the rest as ds_read immediates
    xb_lo0 = r32 * fx.Int32(XPITCH) + h32 * fx.Int32(32)
    xb_lo = [xb_lo0 + fx.Int32(64 * p) for p in range(4)]
    xb_hi0 = xb_lo0 + fx.Int32(16) + (r32 & fx.Int32(16)) // fx.Int32(2)
    xb_hi = [xb_hi0 + fx.Int32(64 * p) for p in range(4)]

    def x_frag_k(k):
        row_f = []
        for mt in range_constexpr(2):
            row_f.append(
                lds_frag(
                    xb_lo[k % 4] + fx.Int32(mt * 32 * XPITCH + (k // 4) * 256),
                    xb_hi[k % 4] + fx.Int32(mt * 32 * XPITCH + (k // 4) * 256),
                )
            )
            # raw sched_barrier (no fx scheduling op): only DS reads (mask 0x100) may be scheduled across it, so
            # no other instruction moves past an X fragment's reads
            rocdl.sched_barrier(0x100)
        return row_f

    assert not TUNED_256, "32x32x64 stage 1 is built for D 512"
    KS2b = TILE_I // 64

    def _w2_pair(cc, k, dst):
        # pair (nt = 0, 1) of 32-column group e*D/64 + wave, 64-K step cc * KS2b + k
        pgrp = e * fx.Int32(D // 64) + wave
        f0, f1 = glob_pair(w2, pgrp * fx.Int32(INTER // 64) + fx.Int32(cc * KS2b + k))
        dst.append([f0, f1])

    def _w2_scales(cc):
        sbv = buf_copy_load(
            w2s,
            ((e * fx.Int32(n_chunks) + fx.Int32(cc)) * fx.Int32(NW) + wave)
            * fx.Int32(64)
            + lane,
            fx.Int32,
            2,
        )
        return [fx.Int32(sbv[i]) for i in range(2)]

    hbase = r32 * fx.Int32(HP) + h32 * fx.Int32(48)

    def stage2_ops(hb, bys, sbw, more=None):
        # stage 2 of one chunk (Y += H @ W2) as a list of closures, one MFMA pair each, so callers can
        # interleave them with other work; H fragments one 64-K step ahead of their MFMAs
        st = {}

        def _prep():
            hsv = Vec(
                lds_vec_load(
                    lds_i32,
                    fx.Int32(HS_OFF + hb) + lane * fx.Int32(8),
                    Vec.make_type(2, fx.Int32),
                    fx.Int32,
                    align=8,
                )
            )
            st["hsw2"] = [fx.Int32(hsv[i]) for i in range(2)]
            st["hf"] = lds_pair(hbase + fx.Int32(H_OFF + hb))

        ops = []
        for k in range(KS2b):
            for mt in range(2):

                def _op(k=k, mt=mt):
                    if k == 0 and mt == 0:
                        _prep()
                    if mt == 0:
                        if more is not None and k + 2 < KS2b:
                            more(k + 2)
                        st["cur"] = st["hf"]
                        if k + 1 < KS2b:
                            st["hf"] = lds_pair(
                                hbase + fx.Int32(H_OFF + hb + (k + 1) * 96)
                            )
                    a = st["cur"][mt]
                    for nt in range_constexpr(2):
                        fx.gemm(
                            atom32((k % 2) * 2 + mt, (k % 2) * 2 + nt),
                            acc_y[mt][nt],
                            a,
                            bys[k][nt],
                            acc_y[mt][nt],
                            scale_a=st["hsw2"][k // 2],
                            scale_b=sbw[k // 2],
                        )

                ops.append(_op)
        return ops

    pend = None  # H buffer offset (hb) of the chunk whose stage 2 is still to run
    # ping-pong by barrier placement: the two waves of a SIMD (wave w and w + 4) do the same work per chunk but
    # meet the chunk's one barrier at different points: group A (w < 4) before its last stage-1 step (ks 3),
    # group B (w >= 4) before its stage 1. Between two barriers A runs stage-1 step 3 (c), SwiGLU(c) + stage
    # 2(c-1), H(c), stage-1 steps 0-2 (c+1) while B runs stage 1(c), SwiGLU(c) + stage 2(c-1), H(c), so one
    # wave's VALU phase faces the other's MFMAs.
    # The SwiGLU / stage 2 / H window runs at s_setprio 1 so the VALU wave wins issue.
    # Every H(c-1) is written before the barrier that precedes any stage 2(c-1); H(c+1) reuses H(c-1)'s
    # buffer only after the next barrier, which both groups reach after their stage 2(c-1).
    grp_a = wave < fx.Int32(NW // 2)
    grp_b = wave >= fx.Int32(NW // 2)

    @flyc.jit
    def _bar_if(cond):
        if cond:
            gpu.barrier()

    for c in range_constexpr(n_chunks):
        _bar_if(grp_b)
        # ---- stage 1: G, U for this wave's 32 gate / 32 up columns of chunk c
        for mt in range_constexpr(2):
            acc_g[mt] = fx.make_rmem_tensor(16, fx.Float32)
            acc_u[mt] = fx.make_rmem_tensor(16, fx.Float32)
        w1s_c = pre_w1s
        sgw = [fx.Int32(w1s_c[i]) for i in range(GW)]
        suw = [fx.Int32(w1s_c[GW + i]) for i in range(GW)]
        w1_cur = pre_w1
        last = c + 1 == n_chunks
        if pend is not None:
            pbys = []
            psbw = None
        for ks in range_constexpr(KS1):
            if const_expr(pend is not None and ks >= 2):
                # previous chunk's W2 pairs 0, 1 in the last stage-1 steps, the rest two pairs ahead of use
                _w2_pair(c - 1, ks - 2, pbys)
                if const_expr(ks == 2):
                    psbw = _w2_scales(c - 1)
            w1_nxt = load_w1(c, ks + 1) if ks + 1 < KS1 else None
            bg, bu = w1_cur
            w1_cur = w1_nxt
            if const_expr(ks == 3):
                _bar_if(grp_a)
            for ni in range_constexpr(2):
                kk = 2 * ks + ni
                if const_expr(kk == 0):
                    x_cur = x_frag_k(0)
                # X fragments one 64-K step ahead of their MFMAs (not across the SwiGLU)
                x_nxt = x_frag_k(kk + 1) if kk + 1 < 2 * KS1 else None
                for mt in range_constexpr(2):
                    _stage1(mt, kk, x_cur[mt], bg[ni], bu[ni])
                x_cur = x_nxt
        bys = []
        sbw = None
        hb = (c % 2) * HBUF
        s2 = (
            stage2_ops(pend, pbys, psbw, lambda kk: _w2_pair(c - 1, kk, pbys))
            if pend is not None
            else []
        )
        n_s2 = len(s2)
        s2_i = 0
        hs_all = []
        # raw s_setprio (no fx priority op): see the ping-pong note above
        rocdl.s_setprio(1)
        for mt in range_constexpr(2):
            gv = fx.Vector(fx.memref_load_vec(acc_g[mt]))
            uv = fx.Vector(fx.memref_load_vec(acc_u[mt]))
            vals = []
            for q in range_constexpr(4):
                if const_expr(c + 1 < n_chunks and mt == 0 and q == 0):
                    nxt_w1s = load_w1s(c + 1)
                # previous chunk's stage 2 MFMAs interleaved with this chunk's SwiGLU VALU
                grp = mt * 4 + q
                while s2_i < n_s2 * (grp + 1) // 8:
                    s2[s2_i]()
                    s2_i += 1
                hq = swiglu4s(
                    [gv[4 * q + i] for i in range(4)],
                    [uv[4 * q + i] for i in range(4)],
                    situ.neg_clamp_limit,
                )
                vals += hq
            hs_all.append(vals)
        while s2_i < n_s2:
            s2[s2_i]()
            s2_i += 1
        if const_expr(last):
            sbw = _w2_scales(c)
            _w2_pair(c, 0, bys)
            _w2_pair(c, 1, bys)
        if const_expr(c + 1 < n_chunks):
            nxt_p0 = load_w1_ni(c + 1, 0, 0)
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

        # swap the two 32-token halves (raw permlane32_swap, no fx lane-permute op): afterwards lane (h32, r32)
        # holds all 32 columns of token 32 h32 + r32
        cols = [None] * 32
        for j in range(16):
            x0, x1 = _swap(rocdl.permlane32_swap, hs_all[0][j], hs_all[1][j])
            cols[8 * (j // 4) + j % 4] = x0
            cols[8 * (j // 4) + 4 + j % 4] = x1
        amax = cols[0].maximumf(-cols[0])
        for x in cols[1:]:
            amax = amax.maximumf(x.maximumf(-x))
        ex = _mx6_scale_bits(amax)
        sc = (ex << fx.Int32(23)).bitcast(fx.Float32)
        ldsb[
            fx.Int32(HS_OFF + hb)
            + ((wave % fx.Int32(2)) * fx.Int32(32) + r32) * fx.Int32(8)
            + (wave // fx.Int32(4)) * fx.Int32(4)
            + ((wave // fx.Int32(2)) % fx.Int32(2)) * fx.Int32(2)
            + h32
        ] = fx.Int8(_raw(ex))
        pk = Vec(
            rocdl.cvt_scalef32_2xpk16_fp6_f32(
                ir.VectorType.get([6], T.i32),
                _raw(Vec.from_elements(cols[0::2], fx.Float32)),
                _raw(Vec.from_elements(cols[1::2], fx.Float32)),
                _raw(sc),
            )
        )
        hwords = [fx.Int32(pk[i]) for i in range(6)]
        hrec = fx.Int32(H_OFF + hb) + r32 * fx.Int32(HP) + wave * fx.Int32(48)
        for q in range_constexpr(3):
            fx.ptr_store(
                Vec.from_elements(hwords[2 * q : 2 * q + 2], fx.Int32),
                lds_typed_ptr(
                    lds_i32,
                    T.i32,
                    align=8,
                    byte_offset=hrec + h32 * fx.Int32(24) + fx.Int32(8 * q),
                ),
            )
        rocdl.s_setprio(0)  # back to normal priority at the end of the VALU window
        if c + 1 < n_chunks:
            pre_w1s = nxt_w1s
            pre_w1 = ([nxt_p0[0], nxt_p1[0]], [nxt_p0[1], nxt_p1[1]])
        pend = hb

    gpu.barrier()
    # the next block's expert, X rows and first W1 step, loaded behind this block's last stage 2 and epilogue
    npf = fetch(nxt)
    # the epilogue's sorted ids and routing weights, issued before the last stage 2 so their latency hides behind it
    M_REPS_E = BM // (D // 32)
    U_E = min(4, M_REPS_E)
    sids4 = ptr_buf_tensor(
        arg_mind, fx.Int32, unit_elems=U_E, num_records_bytes=fx.Int64(0x7FFFFFF0)
    )
    sw4 = ptr_buf_tensor(
        arg_sweights, fx.Int32, unit_elems=U_E, num_records_bytes=fx.Int64(0x7FFFFFF0)
    )
    q0e = (m_row + (tx // fx.Int32(32)) * fx.Int32(M_REPS_E)) // fx.Int32(U_E)
    pre_p, pre_w = [], []
    for q in range_constexpr(M_REPS_E // U_E):
        pv = buf_copy_load(sids4, q0e + fx.Int32(q), fx.Int32, U_E)
        wv4 = buf_copy_load(sw4, q0e + fx.Int32(q), fx.Int32, U_E)
        for k in range_constexpr(U_E):
            pre_p.append(_raw(fx.Int32(pv[k])))
            pre_w.append(_raw(fx.Int32(wv4[k])))

    for op in stage2_ops(pend, bys, sbw, lambda kk: _w2_pair(n_chunks - 1, kk, bys)):
        op()
    gpu.barrier()
    accm = [[acc_y[i][j].load().ir_value() for j in range(2)] for i in range(2)]
    atomic_bf16_epilog32(
        lds_i32,
        accm,
        pre_p + pre_w,
        arg_out,
        m_row,
        wave,
        lane,
        i32_ntok,
        BM,
        D,
    )
    return npf


@functools.cache
def compile_mx6(*, BM, D, INTER, NE, TILE_I):
    assert D == 512 and TILE_I == D // 2 and INTER % TILE_I == 0 and BM == 64
    NTHR = 64 * (D // 64)
    lds_bytes = max(
        # X, X scales, double-buffered H and its scales, 64 B write sink (SCRATCH)
        BM * (D + 16) + BM * (D // 32) + 2 * (BM * TILE_I + BM * (TILE_I // 32)) + 64,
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
        # persistent: workgroup p takes blocks p, p + P, ... (P = grid; a multiple of 8, so a block keeps its XCD, unless there are fewer blocks than CUs)
        P = fx.Int32(gpu.grid_dim.x)
        bx0 = bx
        n_it = (bound - bx0 + P - fx.Int32(1)) // P
        q = bound // fx.Int32(8)
        r = bound % fx.Int32(8)
        last_b = (bound > fx.Int32(0)).select(bound - fx.Int32(1), fx.Int32(0))

        def remap(b):
            # XCD-aware remap over the live count: hardware deals bx to XCD bx % 8; give XCD x a contiguous run
            # of sorted blocks so one expert's blocks share one L2. b is clamped to a live block (prefetch only).
            b = (b < last_b).select(b, last_b)
            xcd = b % fx.Int32(8)
            xr = (xcd < r).select(xcd, r)
            return fx.Int32(
                rocdl.readfirstlane(T.i32, _raw(xcd * q + xr + b // fx.Int32(8)))
            )

        one = fx.Float32(1.0)
        situ = situ_params(one, one, one, one, f32_limit)
        args = (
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
        )
        kw = dict(BM=BM, D=D, INTER=INTER, NE=NE, TILE_I=TILE_I)
        pe, px, pw, ps = _body(
            *args, remap(bx0), lane, wave, i32_ntok, situ, fetch_only=True, **kw
        )
        for it in range(n_it):
            bx = bx0 + it * P
            pe, px, pw, ps = _body(
                *args,
                remap(bx),
                lane,
                wave,
                i32_ntok,
                situ,
                pf=(pe, px, pw, ps),
                nxt=remap(bx + P),
                **kw,
            )
            # the epilogue's LDS reads end before the next block's X writes
            gpu.barrier()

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


def supports(inter: int) -> bool:
    """Inter dims this kernel takes at D 512 (chunks of 256)."""
    return inter % 256 == 0 and inter >= 256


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
        preshuffle_w1_pairs32(w1q),
        repack_w1s32(w1s),
        preshuffle_w2_pairs32(w2q),
        repack_w2s32(w2s),
    )


def _sections(p):
    """[..., 64, 48] -> [..., 3, 64, 16] bytes: section s holds every lane's bytes [16s, 16s + 16)."""
    return p.reshape(*p.shape[:-2], 64, 3, 16).transpose(-3, -2)


def preshuffle_w1_pairs32(wq):
    """w1 [E, 2I, D*3/4] -> same shape: pairs [E, I/32, D/64] of (gate group n, up group n) of 32 rows at one 64-K
    step (the 32x32x64 MFMA's A operand: lane l = 32h + r holds row r, K block 2k + h, 24 B), each 3072 B as
    _sections of lane l's gate 24 B then up 24 B."""
    E, N, KB = wq.shape
    assert N % 64 == 0 and KB % 48 == 0
    t = wq.reshape(E, N // 32, 32, KB // 48, 2, 24).permute(
        0, 1, 3, 4, 2, 5
    )  # E, n32, k, h, r, 24
    t = t.reshape(E, N // 32, KB // 48, 64, 24)
    h = N // 64
    p = torch.cat([t[:, :h], t[:, h:]], -1)  # E, I/32, k, 64, 48
    return _sections(p).contiguous().reshape(E, N, KB)


def repack_w1s32(w1s):
    """MX scales of w1 [E, 2I, D/32] -> [E, C, wave NW, lane (h, r), gate|up, k] bytes (D = 512: NW = 8, chunks of
    TILE_I = 256): lane (h, r) of wave w at chunk c needs row c*TILE_I + w*32 + r (+ I for up), K block 2k + h;
    byte k of the gate (then up) dwords is the MFMA's opsel_a."""
    E, two_i, nb = w1s.shape
    D = nb * 32
    assert D == 512
    NW, KS64 = D // 64, D // 64
    tile_i = 32 * NW
    C = two_i // (2 * tile_i)
    t = w1s.reshape(E, 2, C, NW, 32, KS64, 2)  # E, gu, c, w, r, k, h
    return t.permute(0, 2, 3, 6, 4, 1, 5).contiguous()


def preshuffle_w2_pairs32(wq):
    """w2 [E, D, I*3/4] -> same shape: pairs [E, D/64, I/64] of 32-row groups (2p, 2p + 1) at one 64-K step (lane
    l = 32h + r: row r, K block 2k + h), each 3072 B as _sections of group 2p's 24 B then group 2p+1's.
    """
    E, N, KB = wq.shape
    assert N % 64 == 0 and KB % 48 == 0
    t = wq.reshape(E, N // 32, 32, KB // 48, 2, 24).permute(
        0, 1, 3, 4, 2, 5
    )  # E, n32, k, h, r, 24
    t = t.reshape(E, N // 64, 2, KB // 48, 64, 24)
    p = torch.cat([t[:, :, 0], t[:, :, 1]], -1)  # E, D/64, k, 64, 48
    return _sections(p).contiguous().reshape(E, N, KB)


def repack_w2s32(w2s):
    """MX scales of w2 [E, D, I/32] -> [E, C, wave NW, lane (h, r), k, nt] bytes (chunks of TILE_I = 256 = 4
    64-K steps): lane (h, r) of wave w at chunk c needs row 64 w + 32 nt + r, K block 8 c + 2k + h.
    """
    E, D, nb = w2s.shape
    assert D == 512
    NW = D // 64
    C = nb // 8
    t = w2s.reshape(E, NW, 2, 32, C, 4, 2)  # E, w, nt, r, c, k, h
    return t.permute(0, 4, 1, 6, 3, 5, 2).contiguous()


@functools.cache
def _persist_grid(dev):
    # one resident workgroup per CU (LDS and VGPRs allow one); a multiple of 8 keeps each block on its XCD
    return (torch.cuda.get_device_properties(dev).multi_processor_count // 8) * 8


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
        int(min(sorted_experts.numel(), _persist_grid(rows.device))),
        float(swiglu_limit),
        out.data_ptr(),
        stream,
    )
