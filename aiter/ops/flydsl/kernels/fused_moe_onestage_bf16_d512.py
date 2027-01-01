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

Weight loads are software-pipelined PF units ahead in compute order; every unit is 8 b128 loads per lane
(a 128-K block of W1 gate + up, or one K half of a chunk's W2). H takes HB chunk slots per LDS row (4 at
D 512, 2 at D 256), so the H hand-off barrier runs once per CG = HB / 2 chunks, with sched_barrier fences
between the chunks in between; the last DEFER W2 half-units of a chunk group run after the next group's
swiglu. Each block starts its I-chunk sweep at a phase c0 read from s_memrealtime, so concurrent blocks of
one expert stream the same chunk's weights together (L2 reuse). Each XCD takes a contiguous run of sorted
blocks (one expert's blocks share an L2), and an expert's last block runs as a 32-row block when its second
half is all padding.

Uses AITER's a16wmix MoE pieces (aiter/ops/flydsl/kernels/moe_2stage_a16wmix): the bf16 MFMA helper and the
gpt-oss SwiGLU parameters. prepare_w owns the weight layouts: w1 [E, 2I, D] (gate rows then up rows) with
gate and up interleaved in 16-row blocks, shuffle_weight(16,16), then regrouped so each W1 load unit is one
contiguous 8 KB run; w2 [E, D, I] in shuffle_weight(16,16). The routing sort is
fused_moe_onestage_common.sort_routes.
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

PF = 2  # weight units in flight ahead of the one computing
# realtime (100 MHz) ticks per 128-wide I chunk of one block (tuned value)
TC_TICKS = 400
# realtime offset: <= 0 joins the chunk the running blocks are on (L2 hits on the first loads)
TC_BIAS = -200
DEFER = 3  # W2 half-units of a chunk group deferred past the next group's swiglu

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
    # waves; each owns 64 output columns and SUB_I / NW columns of a stage-1 sub-chunk
    NW = D // 64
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

    # H is multi-buffered inside its rows: a 128-wide chunk fills 16 data slots of a row, chunk c uses
    # slots 16*(c%HB).. so the next chunk's H write need not wait for this chunk's reads.
    H_BUF16 = (TILE_I * 2) // 16
    # H chunk slots per row (4 at D 512: barrier every 2 chunks)
    HB = min(4, ((D * 2) // 16) // H_BUF16)
    CG = HB // 2  # chunks per H hand-off barrier
    assert n_chunks % CG == 0

    from flydsl._mlir.dialects import llvm as _llvm

    # Raw inline asm: an opaque v_mov keeps the H lane base (a_base16 + H_OFF16) in its own VGPR, which the
    # compiler cannot fold back into a_base16; H reads then use this base plus immediate offsets.
    h_base16 = fx.Int32(
        _llvm.inline_asm(
            T.i32,
            [_raw(a_base16 + fx.Int32(H_OFF16))],
            "v_mov_b32 $0, $1",
            "=v,v",
            has_side_effects=False,
        )
    )

    def h_load(mi, ku, buf):
        return _lds_frag(
            h_base16
            + fx.Int32(mi * 16 * PITCH16 + (ku // 4) * 16 + ku % 4 + buf * H_BUF16)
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
    # Load units in compute order, per group of CG chunks: the W1 units (per chunk, per sub-chunk, per
    # 128-K block), the previous group's deferred W2 units, the H barrier, then this group's W2 units.
    # W2 runs as two K halves (2 ku each) so every unit is 8 b128 loads per lane.
    # DEFER: the last DEFER W2 half-units of group p run after group p+1's stage 1 (its swiglu), before the
    # H barrier, so the barrier's tail is MFMAs of H already published instead of swiglu VALU.
    w1_of = [
        [
            (c, sb, u, 0)
            for c in range(cg, cg + CG)
            for sb in range(SUB)
            for u in range(NKH)
        ]
        for cg in range(0, n_chunks, CG)
    ]
    w2_of = [
        [(c, None, NKH, kh) for c in range(cg, cg + CG) for kh in range(2)]
        for cg in range(0, n_chunks, CG)
    ]
    NP = len(w1_of)
    nd = len(w2_of[0]) - DEFER
    units = []  # "B" marks the H barrier
    for p in range(NP):
        units += w1_of[p]
        if p > 0:
            units += w2_of[p - 1][nd:]
        units += ["B"]
        units += w2_of[p][:nd]
    units += w2_of[NP - 1][nd:]
    bar_after = set(i - 1 for i, x in enumerate(units) if x == "B")
    units = [x for x in units if x != "B"]
    bar_after = set(i - k for k, i in enumerate(sorted(bar_after)))

    # Preshuffled bf16 W (shuffle_weight(16,16)): 16 B tile index of (row n, k) =
    # (n//16)*(K/32)*64 + (k//32... ) -> lane part (n%16, k-lane) and wave part hoisted into one
    # VGPR per weight; every per-load term is a compile-time constant (immediate / folded add).
    W1_N0 = (D // 32) * 64  # tiles per 16-row block of W1
    W2_N0 = (INTER // 32) * 64
    lane_t = lane_div_16 * fx.Int32(64) + lane_mod_16
    # gate/up 16-row blocks interleaved
    w1_lane = lane_t + wave * fx.Int32((n1_per_wave // 16) * 2 * W1_N0)
    w2_lane = lane_t + wave * fx.Int32((ny_per_wave // 16) * W2_N0)
    w1_e = fx.Int64(arg_w1) + fx.Int64(e) * fx.Int64(2 * INTER * D * 2)
    w2_e = fx.Int64(arg_w2) + fx.Int64(e) * fx.Int64(D * INTER * 2)
    W2_BYTES = D * INTER * 2
    # One VGPR per weight column (gate, up; W2 per ni); the per-unit offset lives in the descriptor base.
    w1_vb = [
        w1_lane * fx.Int32(16),
        # up: 256 tiles past gate (prepare_w layout)
        (w1_lane + fx.Int32(256)) * fx.Int32(16),
    ]
    w2_vb = [(w2_lane + fx.Int32(ni * W2_N0)) * fx.Int32(16) for ni in range(num_acc_y)]
    v4i32 = T.vec(4, T.i32)

    def _rsrc(base_e, nbytes, off):
        return fx.rocdl.get_buffer_rsrc(
            fx.get_iter(_global_i32_buffer_view(base_e + fx.Int64(off), nbytes - off))
        )

    # Chunk phase: every block of an XCD reads chunk (c + c0) % n_chunks at step c, c0 from the realtime
    # clock, so concurrent blocks of one expert stream the same chunk's weights together (L2 reuse).
    # Raw inline asm: FlyDSL has no s_memrealtime op (a constant-rate clock, unlike s_memtime).
    t_rt = _llvm.inline_asm(
        T.i32,
        [],
        "s_memrealtime s[100:101]\ns_waitcnt lgkmcnt(0)\ns_mov_b32 $0, s100",
        "=s,~{s100},~{s101}",
        has_side_effects=True,
    )
    c0_all = (fx.Int32(t_rt) + fx.Int32(TC_BIAS)) // fx.Int32(TC_TICKS)
    # Each wave reads its clock at a different time; all waves write one LDS dword and read it back after the
    # barrier, so the block agrees on c0 (readfirstlane: keep it in an SGPR for the descriptor bases).
    c0_dw = fx.Int32(num_i32 - 1)
    lds_c0 = lds_typed_ptr(lds_i32, T.i32)
    lds_c0[c0_dw] = c0_all
    rocdl.s_waitcnt(lgkmcnt=0)
    gpu.barrier()
    c0 = fx.Int32(
        rocdl.readfirstlane(
            T.i32, _raw(fx.Int32(lds_c0[c0_dw]) & fx.Int32(n_chunks - 1))
        )
    )
    CH1 = (TILE_I // 16) * 2 * W1_N0 * 16
    CH2 = (TILE_I // 32) * 64 * 16

    def _wl(rsrc, vb, imm):
        # raw buffer load: the byte offset is split into a per-lane voffset and a compile-time immediate,
        # which buf_copy_load (one offset operand) does not expose; one b128 load per call
        v = rocdl.raw_ptr_buffer_load(
            v4i32, _raw(rsrc), _raw(vb + fx.Int32(imm)), _raw(fx.Int32(0)), 0
        )
        return fx.Vector(v).bitcast(fx.BFloat16)

    def issue(unit):
        c, sb, u, kh = unit
        if u < NKH:
            assert num_acc_1 == 1
            # prepare stores [pair of gate/up 16-row blocks][128-K block][gate, up][256 tiles]
            off = ((sb * SUB_I) // 16 * 2 * W1_N0 + u * 512) * 16
            cd = (fx.Int32(c) + c0) & fx.Int32(n_chunks - 1)
            rs = _rsrc(w1_e + fx.Int64(cd * fx.Int32(CH1)), CH1, off)
            return tuple(
                [[_wl(rs, w1_vb[h], ku * 256) for ku in range(k_unroll_h)]]
                for h in range(2)
            )
        assert k_unroll_2 == 4
        cd = (fx.Int32(c) + c0) & fx.Int32(n_chunks - 1)
        rs = _rsrc(
            w2_e + fx.Int64(cd * fx.Int32(CH2)), W2_BYTES - (n_chunks - 1) * CH2, 0
        )
        return [
            [_wl(rs, w2_vb[ni], ku * 256) for ku in range(2 * kh, 2 * kh + 2)]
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

    def write_h(sb, buf, c):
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
        if const_expr(sb == SUB - 1 and c % CG != CG - 1):
            # raw rocdl: scheduling fence (no fx equivalent) so the next chunk's work is not hoisted over the
            # H writes of a chunk that has no barrier after it
            rocdl.sched_barrier(0)

    def stage2(y_raw, buf, kh):
        ku0 = 2 * kh
        a_next = [h_load(mi, ku0, buf) for mi in range_constexpr(m_repeat)]
        for ku in range_constexpr(ku0, ku0 + 2):
            bbs = [y_raw[ni][ku - ku0] for ni in range_constexpr(num_acc_y)]
            a8s = a_next
            if const_expr(ku + 1 < ku0 + 2):
                a_next = [h_load(mi, ku + 1, buf) for mi in range_constexpr(m_repeat)]
            for mi in range_constexpr(m_repeat):
                a8 = a8s[mi]
                for ni in range_constexpr(num_acc_y):
                    _mma(acc_y[mi][ni], a8, bbs[ni])

    # Every unit is 8 loads; a later unit's loads are spread over this unit's MFMAs (W1: 4 groups of 2,
    # W2 half: 2 groups of 4).
    mfma_1 = k_unroll_h * m_repeat * num_acc_1 * 2  # per W1 unit
    mfma_2 = 2 * m_repeat * num_acc_y  # per W2 half unit

    # X tile -> LDS once; the first PF units are issued behind the X DMAs.
    x_store_tile()
    # raw rocdl: scheduling fences (no fx equivalent) keep the X DMAs ahead of the first PF units' loads
    rocdl.sched_barrier(0)
    queue = [issue(units[j]) for j in range(min(PF, len(units)))]
    rocdl.sched_barrier(0)
    rocdl.s_waitcnt(lgkmcnt=0)
    gpu.barrier()
    for k in range_constexpr(len(units)):
        c, sb, u, kh = units[k]
        cur = queue.pop(0)
        nxt_loads = k + PF < len(units)
        if const_expr(nxt_loads):
            queue.append(issue(units[k + PF]))  # PF units ahead
        if const_expr(u == 0):
            for mi in range_constexpr(m_repeat):
                for ni in range_constexpr(num_acc_1):
                    acc_g[mi][ni].store(zero4)
                    acc_u[mi][ni].store(zero4)
        if const_expr(u < NKH):
            stage1_half(u, cur)
            if const_expr(nxt_loads):
                # spread the next unit's loads over this half's MFMAs
                for _j in range_constexpr(8 // 2):
                    rocdl.sched_vmem(2)
                    rocdl.sched_mfma(mfma_1 // (8 // 2))
            if const_expr(u == NKH - 1):
                write_h(sb, c % HB, c)
        else:
            stage2(cur, c % HB, kh)
            if const_expr(nxt_loads):
                for _j in range_constexpr(8 // 4):
                    rocdl.sched_vmem(4)
                    rocdl.sched_mfma(mfma_2 // (8 // 4))
        if const_expr(k in bar_after):
            gpu.barrier()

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
    assert D == 512 and INTER % TILE_I == 0 and TILE_I == 128 and BM == 64
    assert supports(INTER), f"I {INTER}: I / 128 must be a power of two >= 2"
    assert (
        TILE_I // SUB // (D // 64) == 16
    ), "one 16-column MFMA tile of a sub-chunk per wave"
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


def supports(inter: int) -> bool:
    """Inter dims this kernel takes at D 512: the chunk phase wraps with & (n_chunks - 1), and the H hand-off
    runs per CG = 2 chunks, so I / 128 must be a power of two >= 2."""
    n = inter // 128
    return inter % 128 == 0 and n >= 2 and n & (n - 1) == 0


def config(D):
    return {**CONFIG, "SUB": 2 * 256 // D}


def _prepare_w_shuffled(w1: torch.Tensor, w2: torch.Tensor):
    from aiter.ops.shuffle import shuffle_weight

    return (
        shuffle_weight(w1.to(torch.bfloat16).contiguous(), (16, 16)),
        shuffle_weight(w2.to(torch.bfloat16).contiguous(), (16, 16)),
    )


def prepare_w(w1: torch.Tensor, w2: torch.Tensor):
    """w1 [E, 2I, D] (gate rows then up rows), w2 [E, D, I] -> the kernel's layouts: W1 gate and up rows interleaved
    in 16-row blocks, shuffle_weight(16,16), then each W1 load unit (gate + up of a 16-column block, 128 K) as one
    contiguous 8 KB run; W2 shuffle_weight(16,16)."""
    E_, two_i, D_ = w1.shape
    I_ = two_i // 2
    w1 = w1.reshape(E_, 2, I_ // 16, 16, D_).transpose(1, 2).reshape(E_, 2 * I_, D_)
    w1s, w2s = _prepare_w_shuffled(w1, w2)
    w1s = (
        w1s.reshape(E_, I_ // 16, 2, D_ // 128, 2048)
        .permute(0, 1, 3, 2, 4)
        .contiguous()
        .reshape(E_, 2 * I_, D_)
    )
    return w1s, w2s


def moe(
    rows, prepared, topk_weight, topk_ids, out, swiglu_limit=7.0, stream=None
) -> None:
    """out [M, D] bf16 = sum_k topk_weight[m, k] * expert_{topk_ids[m, k]}(rows[m]); rows [M, D] bf16, prepared
    = prepare_w(...), topk_weight [M, K] f32, topk_ids [M, K] int32, all contiguous (the op checks them).
    """
    if stream is None:
        stream = torch.cuda.current_stream()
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
