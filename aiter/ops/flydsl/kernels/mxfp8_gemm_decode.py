# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# Two decode MXFP8 GEMMs for gfx950 (row-major A and A scales, no upstream layout change):
#   - K-wave (``compile_mxfp8_gemm_kwave``), built on amd-kernels ``gemm/mxfp8_decode_prequant``
#     (the decode-row MXFP8 GEMM: W straight from global memory into the MFMA operands,
#     K-waves summed in LDS); here A and its scales are staged through LDS by each K-wave.
#   - decsk (``compile_mxfp8_gemm_decsk``, the decode split-K section at the end), built on
#     amd-kernels ``gemm/mxfp8_common/mxfp8_gemm_decode_splitk.py`` (Apache-2.0).
"""K-wave MXFP8 decode GEMM for gfx950: C[M, N] = A[M, K] @ W[N, K]^T, per-32 e8m0 scales on
both operands, bf16 out, one launch (no split-K workspace or reduce kernel).

A workgroup covers a 16*RT x 16*NI output tile with ``KW`` waves; wave w (a K-wave) owns the
whole tile for the K range [w * K / KW, (w + 1) * K / KW) and the K-waves add their partial
sums in LDS at the end (tile i is summed and stored by K-wave i % KW, in wave order).

  W     ``shuffle_weight(.., (16, 16))``: one non-temporal ``buffer_load_dwordx4`` brings
        1 KB of a 16-column tile straight into the 64 lanes; two make the 8-VGPR operand of
        ``v_mfma_scale_f32_16x16x128_f8f6f4`` (operand order (W, A)).
  W_s   32x32 e8m0 [N / 32, K / 32], row-major (``w32``): one 8-byte load per 32-column group
        and 256-K block, the MFMA dword [b[k], b[k], b[k + 4], b[k + 4]] built by one v_perm
        at its first use; or the 1x32 scale in AITER's ``shuffle_scale_a16w4`` order.
  A     row-major fp8 [M, K]. Loaded straight into the MFMA layout it would touch 16 rows x
        64 B per load (measured 1.6x slower), so each K-wave stages its rows through a private
        LDS ring of ``D + 1`` 128-K steps: async ``global_load_lds_dwordx4`` (lane L of a
        load: row 8 i + L / 8, 16-byte chunk (L % 8) XOR (L / 8), so a load is 8 whole
        128-byte rows and the reads below hit 8 distinct chunks), ``D`` steps ahead, and
        ``ds_read_b128`` into the operand one step ahead. No barrier: the ring is the wave's.
  A_s   row-major e8m0 [M, K / 32]: the K-wave's whole range (SW * 4 bytes a row) goes to an
        LDS panel with the first ring step (``panel_layout``: 64 chunks of 16 B, or 4 B
        when a row is not a whole number of them, per load; chunk c of row r sits at
        c XOR r % chunks-a-row, or rotated by r); per 256-K block a row pair's two dwords
        come back with two ds_read_b64 (four 4-byte reads for 4-byte chunks) and three
        v_perm_b32 build the MFMA's scale dword (the 4-wave kernel's row-major reader).

Per step a wave issues its W loads before its A copies: vmcnt retires in order, so a wait
for this step's W would otherwise wait for the A copies issued after it too.
The K-reduce reuses the ring (after a barrier every K-wave has finished its ring).
Rows past M: A and A_s loads clamp the row to M - 1, the stores are masked.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from aiter.ops.flydsl.kernels.qkv_chain_cooperative import (
    VGPR_BUDGET,
    W_CACHE_MOD,
    _mfma,
    _pack8,
    _pin_accumulators,
    _raw,
)

# VGPR_BUDGET (192, the QKV front's): VGPRs for the operands in flight, accumulators in
# AGPRs (amd-kernels' budget; past it the allocator parks operands in AGPRs)
LDS_MAX = 160 * 1024


# a buffer view's static extent: the hardware bound is its num_records_bytes, not this
_VIEW_ELEMS = 1 << 30


def _buffer_view(addr, elem, nbytes):
    """``elem`` buffer tensor at the raw global byte address ``addr``, bounded by
    ``nbytes`` (the hardware drops an access past it), split into single elements:
    ``fx.slice(t, (None, i))`` is element i, where a copy atom of any width starts."""
    ptr_ty = fx.PointerType.get(elem.ir_type, fx.AddressSpace.Global, elem.width // 8)
    view = fx.make_view(
        fx.inttoptr(ptr_ty, fx.Int64(addr)), fx.make_layout(_VIEW_ELEMS, 1)
    )
    buf = fx.rocdl.make_buffer_tensor(
        fx.Tensor(view), max_size=False, num_records_bytes=nbytes
    )
    return fx.logical_divide(buf, fx.make_layout(1, 1))


def _lds_ptr(addr):
    """``!llvm.ptr<3>`` of an LDS byte address, for the LDS loads / stores and the
    async-copy destinations below."""
    ptr_ty = fx.PointerType.get(fx.Int8.ir_type, fx.AddressSpace.Shared, 1)
    return fx.to_llvm_ptr(fx.inttoptr(ptr_ty, fx.Int64(addr)))


def _global_ptr(addr):
    """``!llvm.ptr<1>`` of a global byte address (an async LDS copy's source)."""
    ptr_ty = fx.PointerType.get(fx.Int8.ir_type, fx.AddressSpace.Global, 1)
    return fx.to_llvm_ptr(fx.inttoptr(ptr_ty, fx.Int64(addr)))


def lookahead(SW, RT, NI, RP, CP, w32):
    """(W steps, A blocks) read ahead of the MFMAs: the longest common horizon whose registers
    fit VGPR_BUDGET (amd-kernels' budget: 4 raw A-scale dwords per row pair; a 32x32 W scale
    holds its 8 raw bytes, 2 VGPRs, per group). None: not even one step fits. An A block is
    one (step, row tile) operand read from LDS. Past the budget the allocator parks operands
    in AGPRs, where the copy back races the MFMA's AGPR write: a 96x16 tile with 32x32 scales
    counted as 1 VGPR came out wrong (rel 3-5e-2)."""
    # less the per-tile offsets and 2 VGPRs per A copy (BM / 8 copies a step: one offset
    # VGPR each in the saddr form, plus margin): budgeted without them, 96x16 / 64x32
    # tiles parked operands in AGPRs (v_accvgpr_write in the ISA)
    budget = VGPR_BUDGET - (RT + NI) - 4 * RT
    best = None
    w_sc = CP * (2 if w32 else 1)
    # 4+ row tiles: one W step ahead (64x32 / 96x16 tiles two steps ahead parked operands
    # in AGPRs within the budget)
    max_w = 1 if RT >= 4 else SW
    for la_a in range(1, SW * RT + 1):
        la_w = min(SW, -(-la_a // RT))
        if la_w > max_w:
            break
        regs = 8 * (la_a + 1) + 8 * NI * (la_w + 1) + (w_sc + 4 * RP) * (la_w // 2 + 2)
        if regs > budget:
            break
        best = (la_w, la_a)
    return best


def _pairs(RT, NI):
    """(32-row A-scale pairs, W-scale dwords per step) of a tile."""
    rp = max(1, RT // 2) if RT % 2 == 0 or RT == 1 else (RT + 1) // 2
    return rp, (NI if NI % 2 else NI // 2)


def panel_layout(K, KW, BM):
    """A K-wave's A-scale panel: (row bytes, DMA chunk bytes, chunks a row, DMAs, panel bytes).
    The panel is row-major, BM rows of the K-wave's SW * 4 scale bytes, copied in 16-byte
    chunks (4-byte when a row is not a whole number of them), 64 chunks a DMA; the last DMA's
    spare lanes run past the rows into the panel's padding."""
    sc_row = K // KW // 32
    chb = 16 if sc_row % 16 == 0 else 4
    cpr = sc_row // chb
    n_dma = -(-BM * cpr // 64)
    return sc_row, chb, cpr, n_dma, n_dma * 64 * chb


def lds_bytes(K, RT, NI, KW, D):
    """LDS of a workgroup: the K-waves' A rings (the K-reduce reuses them) + scale panels."""
    BM = 16 * RT
    ring = KW * (D + 1) * BM * 128
    red = (KW - 1) * RT * NI * 1024
    return max(ring, red) + KW * panel_layout(K, KW, BM)[4]


def config_ok(K, RT, NI, KW, D):
    """Static constraints of a (RT, NI, KW, D) configuration for a K: at most 4 K-waves, each
    starting on a 256-K scale block, and the LDS budget."""
    if RT < 1 or NI < 1 or D < 1:
        return False
    # one wave a SIMD: the kernel holds ~360 registers a wave (5+ K-waves measured wrong sums)
    if not 1 <= KW <= 4:
        return False
    if K % (256 * KW) != 0:
        return False
    rp, cp = _pairs(RT, NI)
    if lookahead(K // 128 // KW, RT, NI, rp, cp, True) is None:
        return False  # the operands of one step do not fit the VGPR budget
    return lds_bytes(K, RT, NI, KW, D) <= LDS_MAX


def compile_mxfp8_gemm_kwave(
    *, N: int, K: int, RT: int, NI: int, KW: int, D: int, w32: bool
):
    """Launcher for one (N, K) and configuration. Grid = ceil(M / (16 RT)) * N / (16 NI)
    workgroups of 64 KW threads."""
    assert config_ok(K, RT, NI, KW, D), (K, RT, NI, KW, D)
    assert N % (16 * NI) == 0 and N % 32 == 0, (N, NI)
    assert N * K <= 0xFFFFFFFF
    KSTEPS = K // 128
    # 128-K steps per K-wave (even: a K-wave starts on a 256-K scale block)
    SW = KSTEPS // KW
    BM = 16 * RT
    NB = N // (16 * NI)
    SCB = K // 256  # shuffled 1x32 W scale: 64-dword blocks per 32-column group
    # 32-row A-scale pairs; W scale dwords per step (per 32-col group, or per tile)
    RP, CP = _pairs(RT, NI)
    LA_W, LA_A = lookahead(SW, RT, NI, RP, CP, w32)
    LA_A = min(LA_A, D * RT)  # an A read needs its step's copies issued (D steps ahead)
    NA = SW * RT  # A blocks per K-wave
    RED_SLOT = RT * NI * 1024  # bytes parked per K-wave
    RING_D = D + 1
    SLOT_B = BM * 128  # one 128-K step of the tile's rows
    SC_ROW, CHB, CPR, N_SC_DMA, SCP_B = panel_layout(K, KW, BM)
    # where chunk c of panel row r sits: XOR-swizzled (a power-of-two count) or rotated by
    # the row, so the 16 rows a ds_read covers start in different banks
    POW2 = CPR & (CPR - 1) == 0
    RING_B = max(KW * RING_D * SLOT_B, (KW - 1) * RED_SLOT, 16)
    SCP_TOT = KW * SCP_B

    @fx.struct
    class Shared:
        ring: fx.Array[fx.Uint8, RING_B, 16]
        scp: fx.Array[fx.Uint8, SCP_TOT, 16]

    name = (
        f"flydsl_mxfp8_kw_{BM}x{16 * NI}_kw{KW}_d{D}"
        + ("_w32" if w32 else "")
        + f"_n{N}_k{K}_la{LA_W}x{LA_A}"
    )

    @flyc.kernel(name=name, known_block_size=[64 * KW, 1, 1])
    def kernel(
        # in the order the prologue needs them (i32_m, the A-scale panel and A ring
        # copies, W, then W_s and Out); all 12 dwords arrive preloaded in SGPRs (kernarg
        # preload count 16, set by the launcher)
        i32_m: fx.Int32,
        arg_as: fx.Int64,
        arg_a: fx.Int64,
        arg_w: fx.Int64,
        arg_ws: fx.Int64,
        arg_out: fx.Int64,
    ):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        tx, bx = fx.thread_idx.x, fx.block_idx.x
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        l16, q16 = lane % 16, lane // 16
        kwave = wave
        mb, nb = bx // NB, bx % NB
        lane_off = q16 * 256 + l16 * 16  # a lane's 16 B inside a 1 KB W block
        k_base = kwave * (SW * 2048)  # this K-wave's first W block pair (bytes)

        # W, its scales and Out as buffer tensors bounded by their sizes. Each lane
        # addresses its own elements (preshuffled W / scale blocks, the MFMA output
        # layout), so the copies take a per-lane element index, not a tiled layout.
        w_buf = _buffer_view(arg_w, fx.Int32, N * K)
        ws_buf = _buffer_view(
            arg_ws,
            fx.Int32,
            (N // 32) * (K // 32) if w32 else (N // 32) * SCB * 256,
        )
        out_buf = _buffer_view(arg_out, fx.BFloat16, i32_m * (N * 2))
        w_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(W_CACHE_MOD), fx.Int32)
        ws_atom = fx.make_copy_atom(
            fx.rocdl.BufferCopy64b() if w32 else fx.rocdl.BufferCopy32b(), fx.Int32
        )
        out_atom = fx.make_copy_atom(fx.rocdl.BufferCopy64b(), fx.BFloat16)

        def buf_load(buf, atom, idx, n, soffset):
            """``n`` i32 from element ``idx`` of ``buf``, ``soffset`` elements (dwords)
            further: a copy atom's soffset counts elements, not bytes."""
            reg = fx.make_rmem_tensor(fx.make_layout(n, 1), fx.Int32)
            fx.copy(atom, fx.slice(buf, (None, idx)), reg, soffset=fx.Int32(soffset))
            return Vec(fx.memref_load_vec(reg))

        n16 = [nb * NI + ni for ni in range_constexpr(NI)]
        w_dw = [
            (n16[ni] * (16 * K) + k_base + lane_off) // 4 for ni in range_constexpr(NI)
        ]
        if const_expr(w32):
            # 32x32 W scale row-major: group g's 8 bytes of a 256-K block
            ws_dw = [
                ((n16[cp if NI % 2 else 2 * cp] // 2) * (K // 32) + kwave * SC_ROW) // 4
                for cp in range_constexpr(CP)
            ]
            w32_sel = q16 | (q16 << 8) | ((q16 + 4) << 16) | ((q16 + 4) << 24)
        else:
            sc_lane = q16 * 16 + l16
            # this K-wave's first 256-K scale block (dwords)
            sc_k = kwave * (SW // 2 * 64)
            ws_dw = [
                ((n16[cp if NI % 2 else 2 * cp] // 2) * SCB) * 64 + sc_k + sc_lane
                for cp in range_constexpr(CP)
            ]
        # an odd NI: a 16-column tile sits in either half of its 32-column scale group; move
        # its bytes (half, half + 2) down to (0, 2) and select half 0
        w_shift = [(n16[ni] % 2) * 8 for ni in range_constexpr(NI)] if NI % 2 else None

        def load_pair(dw, s):
            return _pack8(
                buf_load(w_buf, w_atom, dw, 4, s * 512),
                buf_load(w_buf, w_atom, dw, 4, s * 512 + 256),
            )

        def load_w_scales(s):
            """This 256-K block's W scales: the raw 8 bytes per group (w32, finished at first
            use by ``finish_w_scales``) or the shuffled dwords."""
            if const_expr(w32):
                return [buf_load(ws_buf, ws_atom, dw, 2, (s // 2) * 2) for dw in ws_dw]
            vals = [
                fx.Int32(buf_load(ws_buf, ws_atom, dw, 1, (s // 2) * 64)[0])
                for dw in ws_dw
            ]
            if const_expr(w_shift is None):
                return vals
            return [v.shrui(sh) for v, sh in zip(vals, w_shift)]

        def finish_w_scales(vals):
            if const_expr(not w32):
                return vals
            out = []
            for i, v in enumerate(vals):
                v = Vec(v)
                d = fx.Int32(fx.rocdl.perm_b32(fx.Int32(v[1]), fx.Int32(v[0]), w32_sel))
                if const_expr(NI % 2):
                    d = d.shrui(w_shift[i])
                out.append(d)
            return out

        def load_w_step(s):
            # the scales first: their wait at the step's top then covers no W data
            sc = load_w_scales(s) if s % 2 == 0 else None
            bb = [load_pair(w_dw[ni], s) for ni in range_constexpr(NI)]
            return bb, sc

        # ---- A ring and A-scale panel (per K-wave LDS) ----
        ring_base = fx.Int32(fx.ptrtoint(smem.ring.ptr)) + wave * (RING_D * SLOT_B)
        scp_base = fx.Int32(fx.ptrtoint(smem.scp.ptr)) + wave * SCP_B
        dma_issued = [0]
        d_r, d_p = lane // 8, lane % 8
        a_g_off = []
        for i in range_constexpr(BM // 8):
            r_ = mb * BM + i * 8 + d_r
            r_ = (r_ < i32_m).select(r_, i32_m - 1)
            # 32-bit byte offsets (M * K < 2^31): the copies take the saddr form, a uniform
            # 64-bit base and one offset VGPR each (64-bit per-lane addresses, 2 VGPRs a
            # copy, pushed long-lived values into AGPRs)
            a_g_off.append(fx.Int32(r_) * K + kwave * (SW * 128) + (d_p ^ d_r) * 16)

        # LDS reads / writes stay raw llvm.load / llvm.store at byte addresses: the same
        # reads through an LDS view + fx.copy(UniversalCopy128b) fold their constant into
        # the ds_read_b128 offset field for 59 of 220 reads instead of 187 (80x64_kw4,
        # 5120 x 8192): +76 instructions and 264 -> 288 VGPRs, past the lookahead budget.
        lds_ptr = _lds_ptr

        def gaddr32(base, off):
            """uniform 64-bit base + zero-extended 32-bit offset"""
            return fx.Int64(base) + fx.Int32(off).to(fx.Uint32).to(fx.Uint64).bitcast(
                fx.Int64
            )

        def dma(gaddr, laddr, size=16):
            # global_load_lds_dwordx4 in its saddr form (a uniform base, one offset VGPR):
            # FlyDSL's LDS copy atom is the buffer form (BufferCopyLDS), which the A ring's
            # per-row swizzled destinations do not fit
            lptr = _lds_ptr(fx.Int32(fx.rocdl.readfirstlane(T.i32, laddr)))
            fx.rocdl.global_load_async_lds(_global_ptr(gaddr), lptr, size, 0)

        def panel_pos(row, c):
            """LDS chunk position of chunk c of panel row ``row`` (an involution for POW2)."""
            if const_expr(POW2):
                return c ^ (row % CPR)
            return (c + row) % CPR

        def dma_scales():
            for i in range_constexpr(N_SC_DMA):
                idx = i * 64 + lane
                row, pos = idx // CPR, idx % CPR
                chunk = pos ^ (row % CPR) if POW2 else (pos + CPR - row % CPR) % CPR
                grow = mb * BM + row
                grow = (grow < i32_m).select(grow, i32_m - 1)
                gaddr = gaddr32(arg_as, grow * (K // 32) + kwave * SC_ROW + chunk * CHB)
                laddr = scp_base + i * (64 * CHB)
                dma(gaddr, laddr, 16 if CHB == 16 else 4)

        def dma_step(s):
            if const_expr(s == 0):
                dma_scales()
            slot = s % RING_D
            for i in range_constexpr(BM // 8):
                dma(
                    gaddr32(arg_a, a_g_off[i] + s * 128),
                    ring_base + slot * SLOT_B + i * 1024,
                )
            fx.rocdl.asyncmark()
            dma_issued[0] += 1

        def load_a(t):
            """A block t = (step t // RT, row tile t % RT) from the ring (the step's copies
            waited for at its first block)."""
            rt, s = t % RT, t // RT
            if const_expr(rt == 0):
                fx.rocdl.wait_asyncmark(dma_issued[0] - (s + 1))
            row = rt * 16 + l16
            base = ring_base + (s % RING_D) * SLOT_B + row * 128
            sw8 = l16 % 8
            halves = []
            for c in (q16, q16 + 4):
                halves.append(
                    llvm.LoadOp(
                        T.vec(4, T.i32), lds_ptr(base + ((c ^ sw8) * 16)), alignment=16
                    ).result
                )
            return _pack8(halves[0], halves[1])

        sel_rm = q16 | ((q16 + 4) << 8) | (q16 << 16) | ((q16 + 4) << 24)

        def read_a_scales(s):
            """The raw A-scale bytes of 256-K block s // 2: per 32-row pair, the 8 bytes of rows
            r and r + 16 (two ds_read_b64) at the block's first step; ``a_scale`` finishes them.
            (Read a block ahead instead, the reads land in the A reads' lgkm count: +32 waits,
            0.25 us slower at M 288.)"""
            col = (s // 2) * 8
            out = []
            for rp in range_constexpr(RP):
                rows = []
                for t in range_constexpr(2):
                    row = min(2 * rp + t, RT - 1) * 16 + l16
                    rbase = scp_base + row * (CPR * CHB)
                    if const_expr(CHB == 16):
                        addr = rbase + panel_pos(row, col // 16) * 16 + (col % 16)
                        rows.append(
                            Vec(
                                llvm.LoadOp(
                                    T.vec(2, T.i32), lds_ptr(addr), alignment=8
                                ).result
                            )
                        )
                    else:  # the block's two dwords sit in two (rotated) chunks
                        d0, d1 = (
                            fx.Int32(
                                llvm.LoadOp(
                                    T.i32,
                                    lds_ptr(rbase + panel_pos(row, col // 4 + j) * 4),
                                    alignment=4,
                                ).result
                            )
                            for j in range(2)
                        )
                        rows.append(Vec.from_elements([d0, d1], fx.Int32))
                out.append(rows)
            return out

        def a_scale(rows):
            """A row pair's MFMA scale dword [r.k, r16.k, r.k+4, r16.k+4] (byte = tile half +
            2 * K half) by three v_perm_b32, at its first MFMA (at the read it would wait).
            """
            lo = fx.Int32(
                fx.rocdl.perm_b32(fx.Int32(rows[1][0]), fx.Int32(rows[0][0]), sel_rm)
            )
            hi = fx.Int32(
                fx.rocdl.perm_b32(fx.Int32(rows[1][1]), fx.Int32(rows[0][1]), sel_rm)
            )
            return fx.Int32(fx.rocdl.perm_b32(hi, lo, fx.Int32(0x05040100)))

        # ---- main loop (unrolled): W LA_W steps ahead, A copies D steps ahead, A reads LA_A
        # blocks ahead ----
        acc = [[None] * NI for _ in range(RT)]
        w_q = [None] * SW
        a_q = [None] * NA
        for s in range_constexpr(min(D, SW)):
            dma_step(s)
        for s in range_constexpr(LA_W):
            w_q[s] = load_w_step(s)
        for t in range_constexpr(LA_A):
            a_q[t] = load_a(t)
        sw = sa = sa_raw = None
        for s in range_constexpr(SW):
            if const_expr(s + LA_W < SW):
                w_q[s + LA_W] = load_w_step(s + LA_W)
            if const_expr(s + D < SW):
                dma_step(s + D)
            bb, sc = w_q[s]
            if const_expr(s % 2 == 0):
                sw = finish_w_scales(sc)
                # the panel landed with step 0's copies (waited for by the first A read)
                sa_raw, sa = read_a_scales(s), [None] * RP
            for rt in range_constexpr(RT):
                if const_expr(sa[rt // 2] is None):
                    sa[rt // 2] = a_scale(sa_raw[rt // 2])
                t = s * RT + rt
                if const_expr(t + LA_A < NA):
                    a_q[t + LA_A] = load_a(t + LA_A)
                a_op = a_q[t]
                a_q[t] = None
                for ni in range_constexpr(NI):
                    # inline-asm MFMA (shared with the QKV front kernels): MFMA_Scale has
                    # the scale op_sel but no AGPR-pinned accumulator, and an accumulator
                    # the allocator moves races the copy back (see ``lookahead``)
                    acc[rt][ni] = _mfma(
                        bb[ni], a_op, acc[rt][ni],
                        sw[ni if NI % 2 else ni // 2], sa[rt // 2],
                        0 if NI % 2 else ni % 2, rt % 2, s % 2,
                    )  # fmt: skip
            w_q[s] = None

        # ---- K-reduce and store ----
        def store_tile(i, v):
            rt, ni = i // NI, i % NI
            row = mb * BM + rt * 16 + l16
            col = n16[ni] * 16 + q16 * 4
            # a row past M goes to an index past out_buf's bound: the store is dropped
            idx = (row < i32_m).select(row * N + col, _VIEW_ELEMS - 1)
            reg = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.BFloat16)
            fx.memref_store_vec(v.to(fx.BFloat16), reg)
            fx.copy(out_atom, reg, fx.slice(out_buf, (None, idx)))

        # an inline-asm fence with the XDL wait states: without it the reads below are
        # hoisted behind the last inline-asm MFMA, whose result half the lanes then miss
        flat = _pin_accumulators([acc[rt][ni] for rt in range(RT) for ni in range(NI)])
        if const_expr(KW > 1):
            red_base = fx.Int32(fx.ptrtoint(smem.ring.ptr))

            def red_ptr(i, w):
                """where K-wave w parks tile i (w != its owner i % KW)"""
                o = i % KW
                off = (w if w < o else w - 1) * RED_SLOT + i * 1024
                return lds_ptr(red_base + off + lane * 16)

            def park(w):
                for i in range_constexpr(RT * NI):
                    if const_expr(i % KW != w):
                        llvm.StoreOp(
                            _raw(Vec(flat[i]).bitcast(fx.Int32)),
                            red_ptr(i, w),
                            alignment=16,
                        )

            def reduce_store(o):
                for i in range_constexpr(RT * NI):
                    if const_expr(i % KW == o):
                        v = None
                        for w in range_constexpr(KW):
                            p = (
                                Vec(flat[i])
                                if w == o
                                else Vec(
                                    llvm.load(
                                        T.vec(4, T.i32), red_ptr(i, w), alignment=16
                                    )
                                ).bitcast(fx.Float32)
                            )
                            v = p if v is None else v + p
                        store_tile(i, v)

            # every K-wave is past its ring before any parks into it
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.gpu.barrier()
            for w in range_constexpr(KW):
                if wave == w:
                    park(w)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.gpu.barrier()
            for w in range_constexpr(KW):
                if wave == w:
                    reduce_store(w)
        else:
            for i in range_constexpr(RT * NI):
                store_tile(i, Vec(flat[i]))

    @flyc.jit
    def launch(
        A: fx.Tensor,
        W: fx.Tensor,
        OUT: fx.Tensor,
        A_scale: fx.Tensor,
        W_scale: fx.Tensor,
        i32_m: fx.Int32,
        grid: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            i32_m,
            fx.Int64(fx.ptrtoint(fx.get_iter(A_scale))),
            fx.Int64(fx.ptrtoint(fx.get_iter(A))),
            fx.Int64(fx.ptrtoint(fx.get_iter(W))),
            fx.Int64(fx.ptrtoint(fx.get_iter(W_scale))),
            fx.Int64(fx.ptrtoint(fx.get_iter(OUT))),
        ).launch(grid=(fx.Int64(grid), 1, 1), block=(64 * KW, 1, 1), stream=stream)

    launch.kernel_name = name
    return launch


# ===========================================================================
# decsk: decode split-K GEMM, K split over workgroups, MFMA + loader waves. Built on amd-kernels
# ``gemm/mxfp8_common/mxfp8_gemm_decode_splitk.py``; here A, its scales and 32x32 W
# scales stay row-major (the K-wave kernel's A ring / scale panel / w32 readers).
# ===========================================================================
DECSK_CNT_STRIDE = 32  # dwords: one 128-byte counter line per (tile, MFMA wave)
DECSK_EPOCH_SHIFT = 3
DECSK_EPOCH = 1 << DECSK_EPOCH_SHIFT  # what one call adds to each arrival word: >= KS
DECSK_LOOKS = (
    4  # an early split's looks at the arrival word before it hands its block off
)
DECSK_GRID_MAX = 256  # workgroups a launch may use: the counter set's capacity
DECSK_REG_BUDGET = (
    256  # 8 waves put two on each SIMD: 256 VGPRs a wave, accumulators included
)
DECSK_SLOT_ROW = 128  # LDS bytes of one A row in a ring slot (one 128-K step)


def decsk_geometry(N, M, RT, NIW, NWM, KS):
    """(grid, m-blocks, counter dwords, slab bytes) of one call."""
    nb = N // (16 * NIW * NWM)
    n_mb = -(-M // (16 * RT))
    grid = -(-nb // 8) * 8 * n_mb * KS
    return (
        grid,
        n_mb,
        (grid // KS) * NWM * DECSK_CNT_STRIDE,
        grid * NWM * RT * NIW * 1024,
    )


def decsk_ring(K, RT, KS, R=0):
    """Ring slots: R, or (0) as many as the LDS holds next to the A-scale panel."""
    slot = RT * 16 * DECSK_SLOT_ROW
    return min(R or (LDS_MAX - panel_layout(K, KS, 16 * RT)[4]) // slot, K // 128 // KS)


def decsk_config_ok(N, K, RT, NIW, NWM, NL, KS, LW, R=0):
    """Static constraints of a split-K configuration for an (N, K)."""
    steps = K // 128
    if RT < 1 or NIW < 1 or NWM < 1 or NL < 1 or NWM + NL > 8 or LW < 1:
        return False
    if K % 256 or not 2 <= KS <= DECSK_EPOCH or steps % KS or (steps // KS) % 2:
        return False
    if N % (16 * NIW * NWM) or N % 32:
        return False
    # accumulators + W operands in flight + addresses / scales (amd-kernels' bound)
    if RT * NIW * 4 + 8 * NIW * (LW + 1) + 40 > DECSK_REG_BUDGET:
        return False
    r = decsk_ring(K, RT, KS, R)
    return (
        r >= 2
        and r * RT * 16 * DECSK_SLOT_ROW + panel_layout(K, KS, 16 * RT)[4] <= LDS_MAX
    )


def _s_barrier():
    # a bare s_barrier: fx.gpu.barrier() may add a waitcnt that would drain the MFMA
    # waves' W lookahead
    llvm.inline_asm(None, [], "s_barrier", "", has_side_effects=True)


def _mfma_vgpr(w_op, a_op, acc, sw, sa, jw, ia, k2, vgpr_reg):
    """One scaled 16x16x128 fp8 MFMA, operand order (W, A), the accumulator pinned to
    v[vgpr_reg:+4]: two waves a SIMD leave no AGPRs. Scale byte of a dword = 16-row /
    16-col half + 2 * 128-K half."""
    from flydsl.expr.rocdl.experimental import sched_vgpr

    c = (
        Vec.filled(4, 0.0, fx.Float32)
        if acc is None
        else sched_vgpr(acc, regnum=vgpr_reg)
    )
    r = fx.rocdl.mfma_scale_f32_16x16x128_f8f6f4(
        T.vec(4, T.f32),
        [fx.as_ir_value(w_op), fx.as_ir_value(a_op), fx.as_ir_value(c), 0, 0,
         jw + 2 * k2, fx.as_ir_value(sw), ia + 2 * k2, fx.as_ir_value(sa)],
    )  # fmt: skip
    return sched_vgpr(r, regnum=vgpr_reg)


def compile_mxfp8_gemm_decsk(
    *,
    N: int,
    K: int,
    RT: int,
    NIW: int,
    NWM: int,
    NL: int,
    KS: int,
    LW: int,
    R: int = 0,
    w32: bool = True,
    looks: int = DECSK_LOOKS,
):
    """Launcher of the split-K decode GEMM for one (N, K) and tiling: C[M, N] = A[M, K] @ W[N, K]^T, bf16.

    Workgroup = one (m-block, column block, K split): BM = 16 RT rows, BN = 16 NIW NWM columns,
    128-K steps [kz SWG, (kz + 1) SWG), SWG = K / 128 / KS.
      - NWM MFMA waves: wave w owns the NIW 16-column tiles [w NIW, (w + 1) NIW) x all RT row
        tiles, accumulators in VGPRs; it streams its W straight into the MFMA operands (LW steps
        ahead), the W scales of its split first.
      - NL loader waves copy the split's row-major A scales into a panel (``panel_layout``; its
        chunk swizzle depends on the row's 16-row phase only, so every row pair reads off one
        base), then stream the workgroup's row-major A into an LDS ring of R step slots: one copy
        = 8 whole 128-B rows; LDS position p of row r holds 16-B chunk (p & 4) | ((p ^ (r >> 1)) & 3),
        so a lane's chunks q and q + 4 sit 64 B apart (one read base + an immediate) and 8 rows x
        one chunk hit distinct banks. Rows past M read 0 (the row is in the bounds-checked voffset); their stores are dropped.
      - One s_barrier a K step: loaders pass it once step s has landed, MFMA waves once their
        reads of step s - 1 are issued; after it the loaders refill step s - 1's slot.
    Hand-off, no atomics into outputs, a bounded number of steps per split: wave w of split
    kz cuts its RT NIW tiles into KS blocks (block q is split q's), publishes every block but
    its own as fp32 partials into the slab, drains them to L2 and adds its share of
    ``DECSK_EPOCH`` to the (tile, wave) arrival word. The split that completes the word reduces
    its block at once (split order, own part from registers, the others' read past L1), rounds
    once to bf16 and stores. An earlier split looks at the word up to ``looks`` times and
    reduces its block once the word completes; else it publishes its block, hands it off and
    leaves. An atomic max on a per-block word decides whether it or the last split reduces a
    handed-off block, so each block is reduced exactly once. No split's progress depends on
    another's, so a split that gets no CU (other kernels hold them) cannot hold up the ones
    that did: they leave, and the late split finishes the tile. The sum is the same whoever
    reduces (deterministic).
    Calls sharing a counter set must not overlap. Placement: workgroup
    b = (g KS + kz) 8 + x, g = (nb // 8) n_mb + mb, x = nb % 8, so the splits of a tile share
    b % 8, one XCD under gfx950's round-robin dispatch, and the partials stay in its L2.
    W_s: 32x32 e8m0 [N / 32, K / 32] row-major (``w32``) or the 1x32 scale in
    ``shuffle_scale_a16w4`` order.
    """
    assert looks >= 1, looks
    assert decsk_config_ok(N, K, RT, NIW, NWM, NL, KS, LW, R), (
        N,
        K,
        RT,
        NIW,
        NWM,
        NL,
        KS,
        LW,
        R,
    )
    LOOKS = looks
    SWG = K // 128 // KS
    BN = 16 * NIW * NWM
    NB = N // BN
    BM = 16 * RT
    SCB = K // 256
    RP, CP = _pairs(RT, NIW)
    NT = RT * NIW  # 16x16 tiles a MFMA wave
    SLOT = BM * DECSK_SLOT_ROW
    SC_ROW, CHB, CPR, N_SC_DMA, SCP_B = panel_layout(K, KS, BM)
    POW2 = CPR & (CPR - 1) == 0 and CPR <= 16
    R = decsk_ring(K, RT, KS, R)
    LW = min(LW, SWG)
    NWAVE = NWM + NL
    groups = [list(range(g * NT // KS, (g + 1) * NT // KS)) for g in range(KS)]
    A_BLOCKS = [
        (rt, h) for rt in range(RT) for h in range(2)
    ]  # 8-row halves of the row tiles

    @fx.struct
    class Shared:
        ring: fx.Array[fx.Uint8, R * SLOT, 16]
        scp: fx.Array[fx.Uint8, SCP_B, 16]

    name = (
        f"flydsl_mxfp8_decsk_t{BM}x{BN}x128_w1x{NWM}_sk{KS}_bd{LW}_r{R}"
        + ("_w32" if w32 else "")
        + ("" if looks == DECSK_LOOKS else f"_l{looks}")
        + f"_n{N}_k{K}"
    )

    @flyc.kernel(name=name, known_block_size=[64 * NWAVE, 1, 1])
    def kernel(
        i32_m: fx.Int32,
        n_mb: fx.Int32,
        arg_as: fx.Int64,
        arg_a: fx.Int64,
        arg_w: fx.Int64,
        arg_ws: fx.Int64,
        arg_out: fx.Int64,
        arg_slab: fx.Int64,
        arg_cnt: fx.Int64,
    ):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        tx, bx = fx.thread_idx.x, fx.block_idx.x
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        x = bx % 8
        kz = (bx // 8) % KS
        g = bx // (8 * KS)
        tile = g * 8 + x
        mb = g % n_mb
        nb = (g // n_mb) * 8 + x
        ring_base = fx.Int32(fx.ptrtoint(smem.ring.ptr))
        scp_base = fx.Int32(fx.ptrtoint(smem.scp.ptr))
        kstep0 = kz * SWG

        def _uniform(v):
            return fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.Int32(v)))

        # Async buffer-to-LDS DMA: one copy = 64 lanes x 16 (or 4) B to a uniform LDS address,
        # a per-lane byte offset and a uniform soffset; reads past the buffer bound (rows past M)
        # return zero. Completion by asyncmark group.
        dma16 = fx.make_copy_atom(fx.rocdl.cdna4.BufferLoadAsyncLDS128b(), 128)
        dma4 = fx.make_copy_atom(fx.rocdl.cdna4.BufferLoadAsyncLDS32b(), 32)
        lds_i8 = fx.PointerType.get(fx.Int8.ir_type, fx.AddressSpace.Shared, 16)
        ring_i8 = fx.recast_iter(lds_i8, smem.ring.ptr)
        scp_i8 = fx.recast_iter(lds_i8, smem.scp.ptr)

        def dma(atom, view, voff, soff, lds_iter, lds_off):
            dst = fx.make_view(
                fx.add_offset(lds_iter, fx.Int32(lds_off)), fx.make_layout(1, 1)
            )
            fx.copy(atom, fx.slice(view, (None, voff)), dst, soffset=_uniform(soff))

        if nb < NB:
            if wave >= NWM:
                # ---- loader waves: the A-scale panel, then the A ring (an asyncmark group each) ----
                a_view = _buffer_view(arg_a, fx.Int8, i32_m * K)
                as_view = _buffer_view(arg_as, fx.Int8, i32_m * (K // 32))
                lw_ = wave - NWM
                p8, r8 = lane % 8, lane // 8
                # lane: row r8 of an 8-row block, 16-B chunk (p & 4) | ((p ^ (r >> 1)) & 3) to LDS
                # position p8. The row (block base included) rides in the voffset, which the
                # buffer bounds check covers: rows past M read 0 (their stores are dropped).
                # Only the step's K offset rides in soffset, which the check skips.
                a_voff = (mb * BM + r8) * K + ((p8 & 4) | ((p8 ^ (r8 >> 1)) & 3)) * 16

                def issue_step(s, l):
                    for j, (rt, h) in enumerate(A_BLOCKS):
                        if const_expr(j % NL == l):
                            dma(dma16, a_view, a_voff + (rt * 16 + 8 * h) * K, (kstep0 + s) * 128,
                                ring_i8, (s % R) * SLOT + rt * 2048 + h * 1024)  # fmt: skip
                    fx.rocdl.asyncmark()

                for l in range_constexpr(NL):
                    if lw_ == l:
                        for i in range_constexpr(N_SC_DMA):
                            if const_expr(i % NL == l):
                                idx = i * 64 + lane
                                row, pos = idx // CPR, idx % CPR
                                # position pos of row r holds chunk pos ^ (r % CPR) (CPR a power
                                # of 2 <= 16) or (pos - r % 16) mod CPR: a function of r % 16
                                chunk = (
                                    pos ^ (row % CPR)
                                    if POW2
                                    else (pos + CPR - (row % 16) % CPR) % CPR
                                )
                                dma(dma16 if CHB == 16 else dma4, as_view,
                                    (mb * BM + row) * (K // 32) + chunk * CHB, kz * SC_ROW,
                                    scp_i8, i * (64 * CHB))  # fmt: skip
                        fx.rocdl.asyncmark()
                        for s in range_constexpr(R - 1):
                            issue_step(s, l)
                        for s in range_constexpr(SWG):
                            # step s landed: the groups younger than it may still fly
                            fx.rocdl.wait_asyncmark(min(s + R - 1, SWG) - (s + 1))
                            _s_barrier()
                            if const_expr(s + R - 1 < SWG):
                                issue_step(s + R - 1, l)
            else:
                # ---- MFMA waves ----
                l16, q16 = lane % 16, lane // 16
                w_buf = _buffer_view(arg_w, fx.Int32, N * K)
                ws_buf = _buffer_view(
                    arg_ws,
                    fx.Int32,
                    (N // 32) * (K // 32) if w32 else (N // 32) * SCB * 256,
                )
                out_buf = _buffer_view(arg_out, fx.BFloat16, i32_m * (N * 2))
                w_atom = fx.make_copy_atom(
                    fx.rocdl.BufferCopy128b(W_CACHE_MOD), fx.Int32
                )
                ws_atom = fx.make_copy_atom(
                    fx.rocdl.BufferCopy64b() if w32 else fx.rocdl.BufferCopy32b(),
                    fx.Int32,
                )
                out_atom = fx.make_copy_atom(fx.rocdl.BufferCopy64b(), fx.BFloat16)

                def buf_load(buf, atom, idx, n, soffset):
                    reg = fx.make_rmem_tensor(fx.make_layout(n, 1), fx.Int32)
                    fx.copy(
                        atom, fx.slice(buf, (None, idx)), reg, soffset=fx.Int32(soffset)
                    )
                    return Vec(fx.memref_load_vec(reg))

                n16 = [
                    nb * (NIW * NWM) + wave * NIW + ni for ni in range_constexpr(NIW)
                ]
                w_dw = (n16[0] * (16 * K) + kstep0 * 2048 + q16 * 256 + l16 * 16) // 4
                gcol = [
                    n16[cp if NIW % 2 else 2 * cp] // 2 for cp in range_constexpr(CP)
                ]
                if const_expr(w32):
                    ws_dw = [(gc * (K // 32) + kstep0 * 4) // 4 for gc in gcol]
                    w32_sel = q16 | (q16 << 8) | ((q16 + 4) << 16) | ((q16 + 4) << 24)
                else:
                    ws_dw = [
                        gc * SCB * 64 + (kstep0 // 2) * 64 + q16 * 16 + l16
                        for gc in gcol
                    ]
                w_shift = (
                    [(n16[ni] % 2) * 8 for ni in range_constexpr(NIW)]
                    if NIW % 2
                    else None
                )

                def load_pair(ni, s):
                    off = (ni * (16 * K) + s * 2048) // 4
                    return _pack8(
                        buf_load(w_buf, w_atom, w_dw, 4, off),
                        buf_load(w_buf, w_atom, w_dw, 4, off + 256),
                    )

                def load_w_scales(p):
                    """256-K block p of the split: the raw 8 bytes a group (w32) or the shuffled dwords."""
                    if const_expr(w32):
                        return [buf_load(ws_buf, ws_atom, d, 2, p * 2) for d in ws_dw]
                    sc = [
                        fx.Int32(buf_load(ws_buf, ws_atom, d, 1, p * 64)[0])
                        for d in ws_dw
                    ]
                    return (
                        sc
                        if w_shift is None
                        else [v.shrui(sh) for v, sh in zip(sc, w_shift)]
                    )

                def finish_w_scales(vals):
                    if const_expr(not w32):
                        return vals
                    out = []
                    for i, v in enumerate(vals):
                        d = fx.Int32(
                            fx.rocdl.perm_b32(
                                fx.Int32(Vec(v)[1]), fx.Int32(Vec(v)[0]), w32_sel
                            )
                        )
                        out.append(d.shrui(w_shift[i]) if NIW % 2 else d)
                    return out

                # LDS reads stay raw llvm.load at byte addresses with the slot in the base and the
                # tile / row offsets in the ds_read immediate (16-bit), as the K-wave kernel's
                rm_v = (
                    ring_base + l16 * DECSK_SLOT_ROW + (q16 ^ ((l16 % 8) >> 1)) * 16
                )  # chunk q16; q16 + 4 at +64

                def lds_at(base, off):
                    return llvm.getelementptr(_lds_ptr(base).type, _lds_ptr(base), [], [off], T.i8,
                                              llvm.GEPNoWrapFlags.inbounds)  # fmt: skip

                def read_a(s, rt):
                    base = rm_v + (s % R) * SLOT
                    return _pack8(
                        Vec(
                            llvm.load(
                                T.vec(4, T.i32), lds_at(base, rt * 2048), alignment=16
                            )
                        ),
                        Vec(
                            llvm.load(
                                T.vec(4, T.i32),
                                lds_at(base, rt * 2048 + 64),
                                alignment=16,
                            )
                        ),
                    )

                sc_base = scp_base + l16 * (CPR * CHB)  # row l16 of a 16-row panel tile

                def panel_pos(c):
                    return c ^ (l16 % CPR) if POW2 else (c + l16) % CPR

                sel_rm = q16 | ((q16 + 4) << 8) | (q16 << 16) | ((q16 + 4) << 24)

                def read_a_scales(s):
                    """Per 32-row pair, the A-scale dword [r.k, r16.k, r.k+4, r16.k+4] of 256-K block
                    s // 2 (two panel reads off one base and three v_perm_b32)."""
                    col = (s // 2) * 8
                    if const_expr(CHB == 16):
                        bases = [sc_base + panel_pos(col // 16) * 16]
                    else:
                        bases = [
                            sc_base + panel_pos(col // 4 + j) * 4 for j in range(2)
                        ]
                    out = []
                    for rp in range_constexpr(RP):
                        rows = []
                        for t in range_constexpr(2):
                            roff = min(2 * rp + t, RT - 1) * 16 * (CPR * CHB)
                            if const_expr(CHB == 16):
                                rows.append(Vec(llvm.load(T.vec(2, T.i32), lds_at(bases[0], roff + col % 16),
                                                          alignment=8)))  # fmt: skip
                            else:
                                rows.append(Vec.from_elements(
                                    [fx.Int32(llvm.load(T.i32, lds_at(bases[j], roff), alignment=4)) for j in range(2)],
                                    fx.Int32))  # fmt: skip
                        lo = fx.Int32(
                            fx.rocdl.perm_b32(
                                fx.Int32(rows[1][0]), fx.Int32(rows[0][0]), sel_rm
                            )
                        )
                        hi = fx.Int32(
                            fx.rocdl.perm_b32(
                                fx.Int32(rows[1][1]), fx.Int32(rows[0][1]), sel_rm
                            )
                        )
                        out.append(
                            fx.Int32(fx.rocdl.perm_b32(hi, lo, fx.Int32(0x05040100)))
                        )
                    return out

                acc = [[None] * NIW for _ in range(RT)]
                wq = [None] * SWG
                lw_sc = min(SWG // 2, (LW + 2) // 2 + 1)
                wsc = [None] * (SWG // 2)
                for p in range_constexpr(lw_sc):
                    wsc[p] = load_w_scales(p)
                fx.rocdl.sched_barrier(0)
                for s in range_constexpr(LW):
                    wq[s] = [load_pair(ni, s) for ni in range_constexpr(NIW)]
                fx.rocdl.sched_barrier(0)
                sw = sa = None
                for s in range_constexpr(SWG):
                    if const_expr(s + LW < SWG):
                        wq[s + LW] = [
                            load_pair(ni, s + LW) for ni in range_constexpr(NIW)
                        ]
                    if const_expr(s % 2 == 0 and s // 2 + lw_sc < SWG // 2):
                        wsc[s // 2 + lw_sc] = load_w_scales(s // 2 + lw_sc)
                    fx.rocdl.sched_barrier(0)
                    _s_barrier()
                    fx.rocdl.sched_barrier(0)
                    bb = wq[s]
                    if const_expr(s % 2 == 0):
                        sw = finish_w_scales(wsc[s // 2])
                        wsc[s // 2] = None
                        sa = read_a_scales(s)
                    aq = [None] * RT
                    for rt in range_constexpr(min(2, RT)):
                        aq[rt] = read_a(s, rt)
                    for rt in range_constexpr(RT):
                        if const_expr(rt + 2 < RT):
                            aq[rt + 2] = read_a(s, rt + 2)
                        for ni in range_constexpr(NIW):
                            acc[rt][ni] = _mfma_vgpr(
                                bb[ni], aq[rt], acc[rt][ni], sw[ni if NIW % 2 else ni // 2], sa[rt // 2],
                                0 if NIW % 2 else ni % 2, rt % 2, s % 2, 8 + (rt * NIW + ni) * 4,
                            )  # fmt: skip
                        aq[rt] = None
                        fx.rocdl.sched_barrier(0)
                    wq[s] = None
                fx.rocdl.sched_barrier(0)

                # ---- split-K hand-off ----
                flat = [acc[rt][ni] for rt in range(RT) for ni in range(NIW)]
                slab_buf = _buffer_view(arg_slab, fx.Int32, 0x7FFFFFFF)
                slab_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.Int32)

                def slab_idx(
                    k, i
                ):  # dword index of this lane's 4 floats of tile i in split k's part
                    return (
                        ((tile * KS + k) * NWM + wave) * (NT * 1024)
                        + i * 1024
                        + lane * 16
                    ) // 4

                def store_out(i, v):
                    row = mb * BM + (i // NIW) * 16 + l16
                    col = n16[i % NIW] * 16 + q16 * 4
                    idx = (row < i32_m).select(
                        row * N + col, _VIEW_ELEMS - 1
                    )  # a dropped store past M
                    reg = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.BFloat16)
                    fx.memref_store_vec(v.to(fx.BFloat16), reg)
                    fx.copy(out_atom, reg, fx.slice(out_buf, (None, idx)))

                # ---- split-K hand-off: a bounded number of steps per split ----
                # Each (tile, wave) has one 128-byte counter line: a 64-bit arrival word A at byte
                # 0, then 64-bit hand-off words H[q] at byte 8 + 8 q. A call adds DECSK_EPOCH to A,
                # split over the splits (split r adds ``inc``), so A is a multiple of it when a
                # call starts whatever the KS of the calls before; e = A / DECSK_EPOCH numbers the
                # calls (64-bit: never wraps). The split that completes A finds every other split's
                # partials in L2 (each drained them before its add) and reduces its own block at
                # once. An earlier split looks at A up to ``looks`` times: if A completes it
                # reduces its block; else it publishes its block and hands it off. Who reduces a
                # handed-off block is decided on H[r] by atomic max, monotonic over calls: the
                # owner writes 2 (e + 1), the last arrival 2 (e + 1) + 1, and whichever finds the
                # other's value reduces it. Every sum is in split order 0..KS-1, so the bits do not
                # depend on who reduces.
                cnt_base = arg_cnt + fx.Int64(
                    (tile * NWM + wave) * (DECSK_CNT_STRIDE * 4)
                )
                load_cv = fx.make_copy_atom(
                    fx.rocdl.BufferCopy128b(17), fx.Int32
                )  # sc0 sc1: past L1
                nz = [
                    q for q in range(KS) if groups[q]
                ]  # blocks with tiles (small tiles leave some empty)

                def store_part(r, i):
                    reg = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                    fx.memref_store_vec(Vec(flat[i]).bitcast(fx.Int32), reg)
                    fx.copy(slab_atom, reg, fx.slice(slab_buf, (None, slab_idx(r, i))))

                def reduce_block(q, r):
                    """Sum block q over the splits in split order (split r's part from registers),
                    round once to bf16 and store. Other splits' partials are read past L1 (sc0
                    sc1), from the L2 of the XCD every split of the tile runs on (acquire).
                    """
                    parts = [[None if k == r else buf_load(slab_buf, load_cv, slab_idx(k, i), 4, 0).bitcast(fx.Float32)
                              for k in range(KS)] for i in groups[q]]  # fmt: skip
                    for j, i in enumerate(groups[q]):
                        v = None
                        for k in range(KS):
                            p = Vec(flat[i]) if k == r else parts[j][k]
                            v = p if v is None else v + p
                        store_out(i, v)

                # Ordering of the counter atomics: every split of a tile runs on one XCD
                # (placement above), so its partials and counters meet in one L2. Release is the
                # s_waitcnt vmcnt(0) that drains the partials to L2 before an arrival or hand-off,
                # acquire the sc0 sc1 slab loads that read past L1; the atomics are acq_rel at
                # workgroup scope (as the bmm split-K reduction's), which adds no cache
                # writeback / invalidate to that ISA, where agent scope would.
                def counter_ptr(off):
                    return fx.inttoptr(fx.PointerType.get(T.i64, address_space=fx.AddressSpace.Global, alignment=8),
                                       cnt_base + fx.Int64(off))  # fmt: skip

                def atomic(rmw, off, v):
                    """``rmw`` (fx.llvm.atomic_add / atomic_max) on the 64-bit counter at byte
                    ``off`` of this line (wave-uniform); the old value"""
                    return rmw(counter_ptr(off), v, syncscope=fx.rocdl.SyncScope.Workgroup,
                               ordering=fx.AtomicOrdering.AcqRel)  # fmt: skip

                def lanes_atomic(rmw, offs, v):
                    """lane j applies ``rmw`` with ``v`` to the counter at byte offs[j]: one atomic
                    instruction keeps them all in flight (a wave-uniform address would let LLVM's
                    atomic optimizer serialize them, one return at a time). Lane j's old value.
                    """
                    old = fx.Uint64(0)
                    if lane < len(offs):
                        off = fx.Int32(offs[0])
                        for j, o in enumerate(offs):
                            off = (lane == j).select(fx.Int32(o), off)
                        old = atomic(rmw, off, v)
                    return old

                def lane_bits(flag, qs):
                    """bit q of the result = lane j's ``flag`` (0 / 1) for q = qs[j]"""
                    m = fx.Int32(0)
                    for j, q in enumerate(qs):
                        m = m | (
                            fx.Int32(
                                fx.rocdl.readlane(
                                    T.i32,
                                    fx.as_ir_value(flag),
                                    fx.as_ir_value(fx.Int32(j)),
                                )
                            )
                            << q
                        )
                    return m

                def uniform(v):
                    return fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.as_ir_value(v)))

                for r in range_constexpr(KS):
                    if kz == r:
                        inc = DECSK_EPOCH // KS + (1 if r < DECSK_EPOCH % KS else 0)
                        others = [q for q in nz if q != r]
                        one, zero = fx.Int32(1), fx.Int32(0)
                        # publish the blocks the other splits own, drained to L2 before the
                        # arrival (release)
                        for q in others:
                            for i in groups[q]:
                                store_part(r, i)
                        fx.rocdl.s_waitcnt(vmcnt=0)
                        arr_old = fx.Int64(0)
                        if lane == 0:
                            arr_old = atomic(fx.llvm.atomic_add, 0, fx.Int64(inc))
                        arr_lo = uniform(arr_old.to(fx.Int32))
                        arr_hi = uniform((arr_old >> 32).to(fx.Int32))
                        e = (
                            (fx.Int64(arr_hi) << 32) | (fx.Int64(arr_lo) & 0xFFFFFFFF)
                        ) >> DECSK_EPOCH_SHIFT
                        # hand-off word values of this call: the owner's, the last arrival's
                        h_own = (e * 2 + 2).to(fx.Uint64)
                        h_last = (e * 2 + 3).to(fx.Uint64)
                        if ((arr_lo & (DECSK_EPOCH - 1)) + inc) == DECSK_EPOCH:
                            # last arrival: mark every other block (lane j marks others[j]) and
                            # reduce block r while the marks are in flight
                            hand = fx.Int32(0)
                            if const_expr(len(others) > 0):
                                marks = lanes_atomic(
                                    fx.llvm.atomic_max,
                                    [8 + 8 * q for q in others],
                                    h_last,
                                )
                            if const_expr(r in nz):
                                reduce_block(r, r)
                            if const_expr(len(others) > 0):
                                handed = (marks == h_own).select(one, zero)
                                hand = lane_bits(handed, others)
                            for q in others:
                                if ((hand >> q) & 1) != 0:
                                    reduce_block(q, r)
                        else:
                            if const_expr(r in nz):
                                # look at A up to LOOKS times, then hand block r off
                                peek_a = fx.Int64(0)
                                if lane == 0:
                                    peek_a = atomic(fx.llvm.atomic_add, 0, fx.Int64(0))
                                    n_look = fx.Int32(1)
                                    while ((peek_a >> DECSK_EPOCH_SHIFT) <= e) & (
                                        n_look < LOOKS
                                    ):
                                        peek_a = atomic(
                                            fx.llvm.atomic_add, 0, fx.Int64(0)
                                        )
                                        n_look = n_look + 1
                                arrived = uniform(
                                    ((peek_a >> DECSK_EPOCH_SHIFT) > e).select(
                                        one, zero
                                    )
                                )
                                if arrived != 0:
                                    reduce_block(r, r)
                                else:
                                    for i in groups[r]:
                                        store_part(r, i)
                                    # release: block r before the hand-off
                                    fx.rocdl.s_waitcnt(vmcnt=0)
                                    hand_old = fx.Uint64(0)
                                    if lane == 0:
                                        hand_old = atomic(
                                            fx.llvm.atomic_max, 8 + 8 * r, h_own
                                        )
                                    marked = uniform(
                                        (hand_old == h_last).select(one, zero)
                                    )
                                    if marked != 0:  # the last split passed already
                                        reduce_block(r, r)

    @flyc.jit
    def launch(
        A: fx.Tensor,
        W: fx.Tensor,
        OUT: fx.Tensor,
        A_scale: fx.Tensor,
        W_scale: fx.Tensor,
        SLAB: fx.Tensor,
        CNT: fx.Tensor,
        i32_m: fx.Int32,
        n_mb: fx.Int32,
        grid: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            i32_m,
            n_mb,
            fx.Int64(fx.ptrtoint(fx.get_iter(A_scale))),
            fx.Int64(fx.ptrtoint(fx.get_iter(A))),
            fx.Int64(fx.ptrtoint(fx.get_iter(W))),
            fx.Int64(fx.ptrtoint(fx.get_iter(W_scale))),
            fx.Int64(fx.ptrtoint(fx.get_iter(OUT))),
            fx.Int64(fx.ptrtoint(fx.get_iter(SLAB))),
            fx.Int64(fx.ptrtoint(fx.get_iter(CNT))),
        ).launch(grid=(fx.Int64(grid), 1, 1), block=(64 * NWAVE, 1, 1), stream=stream)

    launch.kernel_name = name
    return launch
