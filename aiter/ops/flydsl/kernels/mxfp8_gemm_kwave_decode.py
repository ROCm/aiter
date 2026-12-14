# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# Built on amd-kernels ``gemm/mxfp8_decode_prequant`` (the decode-row MXFP8 GEMM: W straight
# from global memory into the MFMA operands, K-waves summed in LDS); here A and its scales
# stay row-major and are staged through LDS by each K-wave itself.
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
