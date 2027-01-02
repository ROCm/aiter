# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""One-stage fused MoE with bf16 experts (FlyDSL, gfx950); op: aiter.ops.flydsl.fused_moe_onestage.

One workgroup (D / 64 waves: 4 at D 256, 8 at D 512) per 64-row block of one expert, rows in
routing-sort order:
    X  [64, D]   gathered once into LDS (D = 256 or 512)
    for each 128-wide chunk c of the expert dim, as two 64-wide sub-chunks:
        G, U = X @ W1[c]            MFMA 16x16x32 bf16, gate/up accumulators in registers
        H    = swiglu(G, U) -> bf16 written to LDS in the A-operand layout
        Y   += H @ W2[c]            second MFMA, Y [64, D] accumulated in registers
    out[token] += routing_weight * Y   (bf16 atomic scatter)
so the [rows * topk, I] intermediate of a two-stage MoE never reaches HBM.

Weight loads are software-pipelined in compute order (per sub-chunk the two 128-wide K halves of W1, then
W2), each XCD takes a contiguous run of sorted blocks (one expert's blocks share an L2), and an expert's
last block runs as a 32-row block when its second half is all padding.

Uses AITER's a16wmix MoE pieces (aiter/ops/flydsl/kernels/moe_2stage_a16wmix): the bf16 MFMA helper and the
gpt-oss SwiGLU parameters. Weights are the shuffle_weight(16,16) layouts prepare_w makes: w1 [E, 2I, D]
(gate rows then up rows), w2 [E, D, I]. The routing sort is fused_moe_onestage_common.sort_routes.
"""

import functools
import struct

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels.act import situ_params
from aiter.ops.flydsl.kernels.fused_moe_onestage_common import (
    NEG_ALPHA_LOG2E,
    atomic_bf16_epilog,
    epilog_lds_bytes,
    sort_routes,
)
from aiter.ops.flydsl.kernels.moe_2stage_a16wmix.utils import _global_i32_at, _mma_bf16
from aiter.ops.flydsl.kernels.mxfp4_gemm_common import (
    _global_i32_buffer_view,
    lds_typed_ptr,
)
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled
from aiter.ops.flydsl.kernels.tensor_shim import _to_raw as _raw

# -alpha * log2(e) as the f32 bit pattern the inline asm takes as a literal
_NEG_ALPHA_LOG2E_HEX = (
    f"0x{struct.unpack('<I', struct.pack('<f', NEG_ALPHA_LOG2E))[0]:08x}"
)


def _swiglu_asm_text(n):
    """n interleaved chains: inputs g_i = $(2+3n+i)? see _swiglu_asm. h = (g*u + g) * rcp(1 + exp2(c*g))."""
    no = n // 2 + 2 * n  # outputs: n/2 packed words, n e-temps, n gu-temps

    def G(i):
        return f"${no + i}"

    def U(i):
        return f"${no + n + i}"

    def E(i):
        return f"${n // 2 + i}"

    def H(i):
        return f"${n // 2 + n + i}"

    L = []
    L += [f"v_mul_f32 {E(i)}, {_NEG_ALPHA_LOG2E_HEX}, {G(i)}" for i in range(n)]
    L += [f"v_exp_f32 {E(i)}, {E(i)}" for i in range(n)]
    L += [f"v_fma_f32 {H(i)}, {G(i)}, {U(i)}, {G(i)}" for i in range(n)]
    L += [f"v_add_f32 {E(i)}, 1.0, {E(i)}" for i in range(n)]
    L += [f"v_rcp_f32 {E(i)}, {E(i)}" for i in range(n)]
    if n < 2:
        L += ["s_nop 0"]
    L += [f"v_mul_f32 {H(i)}, {H(i)}, {E(i)}" for i in range(n)]
    L += [f"v_cvt_pk_bf16_f32 ${k}, {H(2 * k)}, {H(2 * k + 1)}" for k in range(n // 2)]
    return "\n".join(L)


def _swiglu_asm(gv, uv, neg_lim):
    """swiglu7 on n elements: clamps by the compiler, the rest as one asm block with the n chains
    interleaved so no TRANS result is consumed by the next instruction. Returns n/2 packed bf16 words.

    Raw inline asm (and rocdl.fmed3): the same math in fx ops compiles to the chains back to back, each exp / rcp
    result read by the next instruction; the interleaving hides the TRANS latency.
    """
    from flydsl._mlir import ir
    from flydsl._mlir.dialects import llvm as _llvm

    n = len(gv)
    lim = -neg_lim
    big = fx.Float32(-3.0e38)
    g = [
        fx.Float32(rocdl.fmed3(T.f32, _raw(fx.Float32(gv[i])), _raw(big), _raw(lim)))
        for i in range(n)
    ]
    u = [
        fx.Float32(
            rocdl.fmed3(T.f32, _raw(fx.Float32(uv[i])), _raw(neg_lim), _raw(lim))
        )
        for i in range(n)
    ]
    i32 = ir.IntegerType.get_signless(32)
    st = _llvm.StructType.get_literal([i32] * (n // 2) + [ir.F32Type.get()] * (2 * n))
    cons = ",".join(["=&v"] * (n // 2 + 2 * n) + ["v"] * (2 * n))
    res = _llvm.inline_asm(
        st,
        [_raw(x) for x in g] + [_raw(x) for x in u],
        _swiglu_asm_text(n),
        cons,
        has_side_effects=False,
    )
    return [fx.Int32(_llvm.extractvalue(i32, res, [k])) for k in range(n // 2)]


def _fused_body(
    lds_raw_ptr,
    arg_x,
    arg_w1,
    arg_w2,
    arg_eids,
    arg_mind,
    arg_sweights,
    arg_out,
    bx_i32,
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
    PIPELINE=True,
    SUB=1,
    e_idx=None,
):
    NW = D // 64  # waves; each owns 64 output columns and SUB_I / NW columns of a stage-1 sub-chunk
    NTHR = 64 * NW
    m_repeat = BM // 16
    SUB_I = (
        TILE_I // SUB
    )  # stage 1 runs a chunk as SUB sub-chunks (fewer live accumulators)
    n1_per_wave = SUB_I // NW  # gate (and up) columns of a sub-chunk per wave
    num_acc_1 = n1_per_wave // 16
    ny_per_wave = D // NW  # output columns per wave
    num_acc_y = ny_per_wave // 16
    k_unroll_2 = (TILE_I * 2) // 64  # K micro-steps over one H chunk
    n_chunks = INTER // TILE_I

    lane_div_16 = lane // fx.Int32(16)
    lane_mod_16 = lane % fx.Int32(16)
    e = rocdl.readfirstlane(
        T.i32, _raw(_global_i32_at(arg_eids, bx_i32 if e_idx is None else e_idx))
    )
    m_row = bx_i32 * fx.Int32(BM)

    c_k_div4 = (D * 2) // 4

    def _x_row_dwords(row_local):
        fused = fx.Int32(_global_i32_at(arg_mind, m_row + row_local))
        return (fused & 0x00FFFFFF) * fx.Int32(c_k_div4)

    # Padded A layout (gfx950 b128 phases: a 16-row MFMA operand read is conflict-free at a row
    # pitch of 8 dwords mod 64). X rows: 512 B data + 32 B pad; H rows share the same 544 B pitch
    # so X and H fragment reads use one lane base VGPR plus immediate offsets.
    # Pitch 35 slots plus an XOR of slot bit 2 by (row bit 2 ^ row bit 3): each b128 read phase
    # ({0-3,12-15,20-23,24-27} etc.) then hits 16 distinct bank quads (34 alone was 2-way).
    PITCH16 = (D * 2) // 16 + 3  # row pitch in 16 B slots (35)
    X_SLOTS = BM * PITCH16
    n_x_loads = (X_SLOTS + NTHR - 1) // NTHR
    H_OFF16 = n_x_loads * NTHR  # H region starts past the last DMA slot (16 B units)
    num_i32 = (H_OFF16 + BM * PITCH16) * 4
    chunks_per_row = (D * 2) // 16
    tx_i32 = fx.Int32(gpu.thread_id("x"))
    x_buf = _global_i32_buffer_view(arg_x, fx.Int64(i32_ntok) * fx.Int64(c_k_div4) * 4)
    x_dma_tiles4 = fx.logical_divide(x_buf, fx.make_layout(4, 1))
    x_dma_atom = fx.make_copy_atom(fx.rocdl.BufferCopyLDS128b(), fx.Int32)
    s_i32_flat = fx.make_view(
        fx.recast_iter(fx.Int32, lds_raw_ptr), fx.make_layout(num_i32, 1)
    )
    lds_tiles = fx.logical_divide(s_i32_flat, fx.make_layout(4, 1))
    lds_atom = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)

    def x_store_tile():
        # All row-index loads first, so the DMAs wait on them once instead of one round trip each.
        row_dw = []
        for i in range_constexpr(n_x_loads):
            slot = tx_i32 + fx.Int32(i * NTHR)
            row = (slot // fx.Int32(PITCH16)) & fx.Int32(BM - 1)
            row_dw.append(_x_row_dwords(row))
        for i in range_constexpr(n_x_loads):
            slot = tx_i32 + fx.Int32(
                i * NTHR
            )  # contiguous LDS slots per DMA instruction
            chunk = slot % fx.Int32(PITCH16)
            row = (slot // fx.Int32(PITCH16)) & fx.Int32(BM - 1)
            hx = (
                ((row >> fx.Int32(2)) ^ (row >> fx.Int32(3))) & fx.Int32(1)
            ) * fx.Int32(4)
            chunk = (chunk ^ hx) & fx.Int32(
                chunks_per_row - 1
            )  # pad slots load a valid duplicate
            global_byte = row_dw[i] * fx.Int32(4) + chunk * fx.Int32(16)
            src = fx.slice(x_dma_tiles4, (None, global_byte // fx.Int32(16)))
            dst = fx.slice(lds_tiles, (None, slot))
            fx.copy(x_dma_atom, src, dst)

    h_rd = (
        ((lane_mod_16 >> fx.Int32(2)) ^ (lane_mod_16 >> fx.Int32(3))) & fx.Int32(1)
    ) * fx.Int32(4)
    a_base16 = lane_mod_16 * fx.Int32(PITCH16) + ((lane_div_16 * fx.Int32(4)) ^ h_rd)

    def _lds_frag(idx16):
        r = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
        fx.copy_atom_call(lds_atom, fx.slice(lds_tiles, (None, idx16)), r)
        return fx.Vector(fx.memref_load_vec(r)).bitcast(fx.BFloat16)  # v8bf16

    def x_load(mi, ku):
        return _lds_frag(
            a_base16 + fx.Int32(mi * 16 * PITCH16 + (ku // 4) * 16 + ku % 4)
        )

    # H is double-buffered inside its rows: a 128-wide chunk fills 16 of the 32 data slots of a row,
    # chunk c uses slots 16*(c%2).. so the next chunk's H write need not wait for this chunk's reads.
    H_BUF16 = (TILE_I * 2) // 16
    assert 2 * H_BUF16 <= (D * 2) // 16

    def h_load(mi, ku, buf):
        return _lds_frag(
            a_base16
            + fx.Int32(
                H_OFF16 + mi * 16 * PITCH16 + (ku // 4) * 16 + ku % 4 + buf * H_BUF16
            )
        )

    lds_i32 = fx.Int32(fx.ptrtoint(lds_raw_ptr))
    mma_atom = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 32, fx.BFloat16))
    _mma = functools.partial(_mma_bf16, mma_atom, False)

    acc_layout = fx.make_layout(4, 1)
    zero4 = fx.full(4, 0.0, fx.Float32)
    acc_y = [
        [fx.make_rmem_tensor(acc_layout, fx.Float32) for _ in range(num_acc_y)]
        for _ in range(m_repeat)
    ]
    for mi in range_constexpr(m_repeat):
        for ni in range_constexpr(num_acc_y):
            acc_y[mi][ni].store(zero4)
    acc_g = [
        [fx.make_rmem_tensor(acc_layout, fx.Float32) for _ in range(num_acc_1)]
        for _ in range(m_repeat)
    ]
    acc_u = [
        [fx.make_rmem_tensor(acc_layout, fx.Float32) for _ in range(num_acc_1)]
        for _ in range(m_repeat)
    ]

    wave_n1 = wave * fx.Int32(n1_per_wave)
    # W1 is read in 128-K units (K halves at D 256): 8 b128 loads per lane (gate and up).
    KH = 128  # W1 K unit: one 128-K block of the shuffle_weight layout (the per-ku immediates stay inside it)
    NKH = D // KH  # W1 units per sub-chunk; the W2 unit is u == NKH
    k_unroll_h = (KH * 2) // 64
    # Load units in compute order: per chunk, per sub-chunk the two W1 K halves, then W2.
    units = [
        x
        for c in range(n_chunks)
        for x in [(c, sb, u) for sb in range(SUB) for u in range(NKH)] + [(c, None, NKH)]
    ]

    # Preshuffled bf16 W (shuffle_weight(16,16)): 16 B tile index of (row n, k) =
    # (n//16)*(K/32)*64 + (k//32... ) -> lane part (n%16, k-lane) and wave part hoisted into one
    # VGPR per weight; every per-load term is a compile-time constant (immediate / folded add).
    W1_N0 = (D // 32) * 64  # tiles per 16-row block of W1
    W2_N0 = (INTER // 32) * 64
    lane_t = lane_div_16 * fx.Int32(64) + lane_mod_16
    w1_lane = lane_t + wave * fx.Int32((n1_per_wave // 16) * W1_N0)
    w2_lane = lane_t + wave * fx.Int32((ny_per_wave // 16) * W2_N0)
    w1_e = fx.Int64(arg_w1) + fx.Int64(e) * fx.Int64(2 * INTER * D * 2)
    w2_e = fx.Int64(arg_w2) + fx.Int64(e) * fx.Int64(D * INTER * 2)
    W1_BYTES = 2 * INTER * D * 2
    W2_BYTES = D * INTER * 2
    # One VGPR per weight column (gate, up; W2 per ni); the per-unit offset lives in the descriptor base.
    w1_vb = [
        w1_lane * fx.Int32(16),
        (w1_lane + fx.Int32((INTER // 16) * W1_N0)) * fx.Int32(16),
    ]
    w2_vb = [(w2_lane + fx.Int32(ni * W2_N0)) * fx.Int32(16) for ni in range(num_acc_y)]
    v4i32 = T.vec(4, T.i32)

    def _rsrc(base_e, nbytes, off):
        return fx.rocdl.get_buffer_rsrc(
            fx.get_iter(_global_i32_buffer_view(base_e + fx.Int64(off), nbytes - off))
        )

    def _wl(rsrc, vb, imm):
        v = rocdl.raw_ptr_buffer_load(
            v4i32, _raw(rsrc), _raw(vb + fx.Int32(imm)), _raw(fx.Int32(0)), 0
        )
        return fx.Vector(v).bitcast(fx.BFloat16)

    def issue(unit):
        c, sb, u = unit
        if u < NKH:
            assert num_acc_1 == 1
            off = ((c * TILE_I + sb * SUB_I) // 16 * W1_N0 + (u * KH // 32) * 64) * 16
            rs = _rsrc(w1_e, W1_BYTES, off)
            return tuple(
                [[_wl(rs, w1_vb[h], ku * 256) for ku in range(k_unroll_h)]]
                for h in range(2)
            )
        assert k_unroll_2 == 4
        rs = _rsrc(w2_e, W2_BYTES, (c * TILE_I // 32) * 64 * 16)
        return [
            [_wl(rs, w2_vb[ni], ku * 256) for ku in range(k_unroll_2)]
            for ni in range(num_acc_y)
        ]

    def stage1_half(u, raw):
        g_raw, u_raw = raw
        for kl in range_constexpr(k_unroll_h):
            gbs = [g_raw[ni][kl] for ni in range_constexpr(num_acc_1)]
            ubs = [u_raw[ni][kl] for ni in range_constexpr(num_acc_1)]
            a8s = [x_load(mi, u * k_unroll_h + kl) for mi in range_constexpr(m_repeat)]
            for mi in range_constexpr(m_repeat):
                a8 = a8s[mi]
                for ni in range_constexpr(num_acc_1):
                    _mma(acc_g[mi][ni], gbs[ni], a8)
                    _mma(acc_u[mi][ni], ubs[ni], a8)

    # Stage 1 computes G^T, U^T (W1 fragment as the MFMA A operand), so lane l holds H row l%16 and
    # 4 consecutive H columns 4*(l/16)..+3: one 8-byte LDS write per lane, no cross-lane exchange.
    assert num_acc_1 == 1
    h_t_dw = (
        fx.Int32(H_OFF16 * 4)
        + lane_mod_16 * fx.Int32(PITCH16 * 4)
        + ((wave_n1 // fx.Int32(2) + lane_div_16 * fx.Int32(2)) ^ (h_rd * fx.Int32(4)))
    )
    lds_h_i32 = lds_typed_ptr(lds_i32, T.i32)

    def write_h(sb, buf):
        assert m_repeat % 2 == 0
        for mp in range_constexpr(m_repeat // 2):
            for ni in range_constexpr(num_acc_1):
                gs, us = [], []
                for mi in (2 * mp, 2 * mp + 1):
                    gv = fx.Vector(fx.memref_load_vec(acc_g[mi][ni]))
                    uv = fx.Vector(fx.memref_load_vec(acc_u[mi][ni]))
                    gs += [gv[i] for i in range(4)]
                    us += [uv[i] for i in range(4)]
                ws = _swiglu_asm(gs, us, situ.neg_clamp_limit)
                for q in range(2):
                    mi = 2 * mp + q
                    dw = h_t_dw + fx.Int32(
                        mi * 16 * PITCH16 * 4 + (sb * SUB_I) // 2 + buf * H_BUF16 * 4
                    )
                    lds_h_i32[dw] = ws[2 * q]
                    lds_h_i32[dw + fx.Int32(1)] = ws[2 * q + 1]
        if const_expr(sb == SUB - 1):
            gpu.barrier()

    def stage2(y_raw, buf):
        a_next = [h_load(mi, 0, buf) for mi in range_constexpr(m_repeat)]
        for ku in range_constexpr(k_unroll_2):
            bbs = [y_raw[ni][ku] for ni in range_constexpr(num_acc_y)]
            a8s = a_next
            if const_expr(ku + 1 < k_unroll_2):
                a_next = [h_load(mi, ku + 1, buf) for mi in range_constexpr(m_repeat)]
            for mi in range_constexpr(m_repeat):
                a8 = a8s[mi]
                for ni in range_constexpr(num_acc_y):
                    _mma(acc_y[mi][ni], a8, bbs[ni])

    # 16 load slots per unit (a W2 unit's loads; a W1 unit has 8), the MFMAs spread over them
    SCHED_SLOTS = 16
    mfma_1 = k_unroll_h * m_repeat * num_acc_1 * 2  # per W1 unit
    mfma_2 = k_unroll_2 * m_repeat * num_acc_y  # per W2 unit

    # X tile -> LDS once; the first W1 unit is issued behind the X DMAs.
    x_store_tile()
    inflight = issue(units[0])
    rocdl.s_waitcnt(lgkmcnt=0)
    gpu.barrier()
    for k in range_constexpr(len(units)):
        c, sb, u = units[k]
        cur = inflight
        if const_expr(PIPELINE and k + 1 < len(units)):
            inflight = issue(
                units[k + 1]
            )  # one unit ahead, overlapping this unit's MFMAs
        if const_expr(u == 0):
            for mi in range_constexpr(m_repeat):
                for ni in range_constexpr(num_acc_1):
                    acc_g[mi][ni].store(zero4)
                    acc_u[mi][ni].store(zero4)
        nxt_loads = PIPELINE and k + 1 < len(units)
        if const_expr(u < NKH):
            stage1_half(u, cur)
            if const_expr(nxt_loads):
                # spread the next unit's loads over this half's MFMAs
                for _j in range_constexpr(SCHED_SLOTS):
                    rocdl.sched_vmem(1)
                    rocdl.sched_mfma(mfma_1 // SCHED_SLOTS)
            if const_expr(u == NKH - 1):
                write_h(sb, c % 2)
        else:
            stage2(cur, c % 2)
            if const_expr(nxt_loads):
                for _j in range_constexpr(SCHED_SLOTS):
                    rocdl.sched_vmem(1)
                    rocdl.sched_mfma(mfma_2 // SCHED_SLOTS)
        if const_expr(not PIPELINE and k + 1 < len(units)):
            inflight = issue(units[k + 1])

    gpu.barrier()
    accm_v = [
        [acc_y[i][j].load().ir_value() for j in range(num_acc_y)]
        for i in range(m_repeat)
    ]
    atomic_bf16_epilog(
        lds_i32,
        accm_v,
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
def compile_fused_moe_onestage(
    *, BM, D, INTER, NE, TILE_I, XCD_REMAP=True, PIPELINE=True, SUB=1
):
    # BM 64: the X tile's row mask, the H writes' row pairs and the half-block path assume it
    assert D in (256, 512) and INTER % TILE_I == 0 and TILE_I == 128 and BM == 64
    assert TILE_I // SUB // (D // 64) == 16, "one 16-column MFMA tile of a sub-chunk per wave"
    NTHR = 64 * (D // 64)
    pitch16 = (D * 2) // 16 + 3
    lds_bytes = max(
        ((BM * pitch16 + NTHR - 1) // NTHR * NTHR + BM * pitch16) * 16,
        epilog_lds_bytes(BM, D),
    )

    @fx.struct
    class SharedStorage:
        raw: fx.Array[fx.Uint8, lds_bytes, 16]

    @flyc.kernel(
        name=f"fused_moe_onestage_bf16_bm{BM}_d{D}_i{INTER}_ne{NE}_ti{TILE_I}_x{int(XCD_REMAP)}_p{int(PIPELINE)}_s{SUB}",
        known_block_size=[NTHR, 1, 1],
    )
    def kernel(
        arg_x: fx.Int64,
        arg_w1: fx.Int64,
        arg_w2: fx.Int64,
        arg_eids: fx.Int64,
        arg_cumsum: fx.Int64,
        arg_mind: fx.Int64,
        arg_sweights: fx.Int64,
        i32_ntok: fx.Int32,
        f32_limit: fx.Float32,
        arg_out: fx.Int64,
    ):
        lds_raw_ptr = fx.SharedAllocator().allocate(SharedStorage).peek().raw.ptr
        tx = fx.Int32(gpu.thread_id("x"))
        bx = fx.Int32(gpu.block_id("x"))
        lane = tx % 64
        wave = rocdl.readfirstlane(T.i32, tx // 64)
        bound = _global_i32_at(arg_cumsum, fx.Int32(0)) // fx.Int32(BM)
        # Exit dead workgroups on the raw id, then remap the live ids [0, bound) bijectively so each
        # XCD (raw id % 8) gets a contiguous, equal (+-1) share of the live blocks.
        if bx < bound:
            if const_expr(XCD_REMAP):
                q = bound // fx.Int32(8)
                r = bound % fx.Int32(8)
                k = bx % fx.Int32(8)
                kmin = (k < r).select(k, r)
                bx = k * q + kmin + bx // fx.Int32(8)
            one = fx.Float32(1.0)
            situ = situ_params(one, one, one, one, f32_limit)
            # An expert's last block is often half padding: when its rows BM/2.. are all padding (sorted
            # padding ids carry a token id >= M, at the end of the expert's run), run it as a BM/2 block
            # (row block 2*bx at BM/2 is rows bx*BM..+BM/2), skipping half the MFMAs and swiglu.
            tok_h = _global_i32_at(
                arg_mind, bx * fx.Int32(BM) + fx.Int32(BM // 2)
            ) & fx.Int32(0x00FFFFFF)
            if tok_h < i32_ntok:
                _fused_body(
                    lds_raw_ptr,
                    arg_x,
                    arg_w1,
                    arg_w2,
                    arg_eids,
                    arg_mind,
                    arg_sweights,
                    arg_out,
                    bx,
                    lane,
                    wave,
                    i32_ntok,
                    situ,
                    BM=BM,
                    D=D,
                    INTER=INTER,
                    NE=NE,
                    TILE_I=TILE_I,
                    PIPELINE=PIPELINE,
                    SUB=SUB,
                )
            else:
                _fused_body(
                    lds_raw_ptr,
                    arg_x,
                    arg_w1,
                    arg_w2,
                    arg_eids,
                    arg_mind,
                    arg_sweights,
                    arg_out,
                    bx * fx.Int32(2),
                    lane,
                    wave,
                    i32_ntok,
                    situ,
                    BM=BM // 2,
                    D=D,
                    INTER=INTER,
                    NE=NE,
                    TILE_I=TILE_I,
                    PIPELINE=PIPELINE,
                    SUB=SUB,
                    e_idx=bx,
                )

    @flyc.jit
    def launch(
        arg_x: fx.Int64,
        arg_w1: fx.Int64,
        arg_w2: fx.Int64,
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
            arg_x,
            arg_w1,
            arg_w2,
            arg_eids,
            arg_cumsum,
            arg_mind,
            arg_sweights,
            i32_ntok,
            f32_limit,
            arg_out,
        ).launch(grid=(fx.Int64(i32_grid), 1, 1), block=(NTHR, 1, 1), stream=stream)

    launch.compile_hints = {
        **launch.compile_hints,
        "llvm_options": {"slp-threshold": 100000},
    }
    return launch


# The tuned config (MI355X, D 256, I 1280, 768 experts, top-6). D 512 runs each 128-wide chunk as one
# sub-chunk over its 8 waves (16 columns each, as D 256's two sub-chunks over 4 waves).
CONFIG = {"BM": 64, "TILE_I": 128, "XCD_REMAP": True, "PIPELINE": True, "SUB": 2}


def config(D):
    return {**CONFIG, "SUB": 2 * 256 // D}


def prepare_w(w1: torch.Tensor, w2: torch.Tensor):
    """w1 [E, 2I, D] (gate rows then up rows), w2 [E, D, I] -> both bf16 in shuffle_weight(16,16)."""
    from aiter.ops.shuffle import shuffle_weight

    return (
        shuffle_weight(w1.to(torch.bfloat16).contiguous(), (16, 16)),
        shuffle_weight(w2.to(torch.bfloat16).contiguous(), (16, 16)),
    )


def moe(rows, prepared, topk_weight, topk_ids, out, swiglu_limit, stream) -> None:
    """out [M, D] bf16 = sum_k topk_weight[m, k] * expert_{topk_ids[m, k]}(rows[m]); rows [M, D] bf16, prepared
    = prepare_w(...), topk_weight [M, K] f32, topk_ids [M, K] int32, all contiguous (the op checks them).
    """
    w1, w2 = prepared
    M, D = rows.shape
    E, two_i, _ = w1.shape
    sorted_ids, sorted_weights, sorted_experts, num_valid = sort_routes(
        topk_ids, topk_weight, E, CONFIG["BM"], out, stream
    )
    _run_compiled(
        compile_fused_moe_onestage(D=D, INTER=two_i // 2, NE=E, **config(D)),
        rows.data_ptr(),
        w1.data_ptr(),
        w2.data_ptr(),
        sorted_experts.data_ptr(),
        num_valid.data_ptr(),
        sorted_ids.data_ptr(),
        sorted_weights.data_ptr(),
        int(M),
        (int(sorted_experts.numel()) + 7) // 8 * 8,
        float(swiglu_limit),
        out.data_ptr(),
        stream,
    )
