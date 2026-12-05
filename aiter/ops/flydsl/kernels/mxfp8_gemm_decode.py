# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# Ported from amd-kernels (inferact/amd-kernels, SPDX-License-Identifier: Apache-2.0, Copyright
# contributors to the amd-kernels project): gemm/mxfp8_common/mxfp8_gemm_decode.py, the decode MXFP8
# GEMM of the MiniMax-M3.1 TP4 dense linears. The bf16-activation (fused quant) and folded modes are
# not ported; the A operand is the (16, 16) code layout ``mxfp8_quant_shuffled`` writes.
"""gfx950 MXFP8 x MXFP8 decode GEMM, one launch, no LDS staging of A or W:

    out[m, n] = sum_k A[m, k] * W[n, k]          (E4M3 codes, per-32 E8M0 scales, bf16 out)

A comes in the same (16, 16) preshuffled layout as W (``mxfp8_quant_shuffled``), so one
``buffer_load`` brings a contiguous 1 KB block of either operand into a wave; two blocks (K +0,
+64) make one operand of ``v_mfma_scale_f32_16x16x128_f8f6f4``. A workgroup is ``KW`` K-waves
over ``RT`` 16-row x ``NI`` 16-column tiles; the K-waves' fp32 partials are summed through LDS
in wave order (deterministic) and stored as bf16.

Layouts: A [RT*16, K] = shuffle_weight(A, (16, 16)); A_scale [ceil(M/32)*32, K/32] in
shuffle_scale_a16w4 order; W / W_scale the same shuffles of the weight; OUT [M, N] bf16.
An odd RT straddles the 32-row scale atoms: its scale dwords are re-paired to the even-parity
layout the MFMA op_sel immediates assume (``repair_a_scale``).
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

W_CACHE_MOD = 2  # non-temporal W loads: a decode GEMM reads every weight byte once
# VGPRs the kernel may hold at once. An MFMA operand is 8 contiguous VGPRs, so the register
# allocator runs out well before all 256 are live (measured: clean at 199 live, parking
# operands in AGPRs at 202). A parked operand is copied back with v_accvgpr_read right
# before its MFMA and races the AGPR write: wrong sums, some of them only now and then.
VGPR_BUDGET = 192
# kernel arguments preloaded into SGPRs instead of s_load'ed before the first loads
PRELOAD_HINTS = {
    "llvm_options": {
        "amdgpu-kernarg-preload": True,
        "amdgpu-kernarg-preload-count": 16,
    }
}


# (N, K, RT, NI, KW) rows that run the park-all K-reduce: every K-wave parks every tile in LDS
# and wave w sums tiles w, w + KW, ... in wave order (the owner form's sums, bit for bit,
# without its per-wave copies). Measured faster on these rows (-1.4..-3.7%); the others keep
# the owner form (the owner of tile i = K-wave i % KW adds the others' partials from LDS).
_PARK_ALL_ROWS = frozenset(
    [(2560, 6144, 4, 2, 4), (2560, 6144, 6, 2, 4)]
    + [(6144, 2048, 5, 3, 4), (6144, 2048, 6, 3, 4), (6144, 2048, 5, 6, 4)]
)
# owner form: read the owned accumulators inside the owning K-wave's branch (2.0-2.9% faster)
_OWNER_READ_ROWS = frozenset((6144, 2048, rt, 6, 2) for rt in (4, 6, 7, 8))
# interleave one W step with its A fragments in the prologue, A first (o_proj, -1.6..-4.7%)
_INTERLEAVED_PRIME_ROWS = frozenset(((6144, 2048, 5, 6, 4), (6144, 2048, 7, 6, 2)))


def _lookahead(SW, RT, NI, RP, CP, a_vgprs=8):
    """(W steps, A blocks) issued ahead of the MFMAs: the longest common horizon whose
    registers fit. Held at once: the operands in flight plus the one in use of each
    queue (8 VGPRs per 128-K operand), a scale dword per 32-row / 32-column group for
    every other W step, and the per-lane offset vector of every row / column tile.
    An A block is one (step, row tile) pair."""
    budget = VGPR_BUDGET - (RT + NI)
    best = None
    for la_a in range(1, SW * RT + 1):
        la_w = min(SW, -(-la_a // RT))
        regs = a_vgprs * (la_a + 1) + 8 * NI * (la_w + 1) + (CP + RP) * (la_w // 2 + 2)
        if regs > budget:
            break
        best = (la_w, la_a)
    assert best is not None, f"RT {RT} x NI {NI} leaves no VGPRs for the operands"
    return best


def _raw(v):
    if not isinstance(v, ir.Value) and hasattr(v, "ir_value"):
        return v.ir_value()
    return v


def _words(addr, nbytes):
    """``nbytes`` at a global address as an i32 buffer tensor: loads and stores past
    ``nbytes`` are dropped by the buffer unit (loads read 0)."""
    ptr = fx.inttoptr(
        fx.PointerType.get(T.i32, address_space=fx.AddressSpace.Global, alignment=16),
        addr,
    )
    view = fx.make_view(ptr, fx.make_layout(1 << 30, 1))
    buf = fx.rocdl.make_buffer_tensor(
        fx.Tensor(view), max_size=False, num_records_bytes=fx.Int64(nbytes)
    )
    return fx.logical_divide(buf, fx.make_layout(1, 1))


def _load(atom, src, dw, n, soffset=0):
    """``n`` dwords at dword ``dw`` (+ ``soffset`` dwords, the instruction's scalar
    offset: the copy atom counts it in elements) of ``src`` (``_words``)."""
    frag = fx.make_rmem_tensor(n, fx.Int32)
    fx.copy(atom, fx.slice(src, (None, fx.Int32(dw))), frag, soffset=fx.Int32(soffset))
    return fx.memref_load_vec(frag)


def _store(atom, vals, n, dst, dw, valid=None, soffset=0):
    """``n`` dwords to dword ``dw`` of ``dst``; ``valid`` false drops them (the offset
    moves past the buffer, as the bounds check does for rows past M)."""
    if const_expr(valid is not None):
        dw = fx.Boolean(valid).select(fx.Int32(dw), fx.Int32(0x1FFFFFFF))
    frag = fx.make_rmem_tensor(n, fx.Int32)
    frag.store(vals)
    fx.copy(atom, frag, fx.slice(dst, (None, fx.Int32(dw))), soffset=fx.Int32(soffset))


def _pack8(h0, h1):
    """two 4 x i32 halves -> one 8 x i32 MFMA operand (VGPRs 0-3 = K [16*klane, +16),
    VGPRs 4-7 = K [64 + 16*klane, +16))."""
    a, b = Vec(h0), Vec(h1)
    return Vec.from_elements(
        [a[k] for k in range(4)] + [b[k] for k in range(4)], fx.Int32
    )


def _mfma(w_op, a_op, acc, sw, sa, jw, ia, k2):
    """One scaled 16x16x128 fp8 MFMA, accumulator pinned in AGPR (``=a`` / tied ``0``).
    Operand order (W, A): lane (q, r) accumulates out[row r, columns 4q .. 4q+3].
    Scale byte of a dword = op_sel + 2 * op_sel_hi (16-row / 16-col half, 128-K half).
    """
    src2 = "$0" if acc is not None else "0"
    asm = (
        f"v_mfma_scale_f32_16x16x128_f8f6f4 $0, $1, $2, {src2}, $3, $4 "
        f"op_sel:[{jw},{ia},0] op_sel_hi:[{k2},{k2},0] cbsz:0 blgp:0"
    )
    ops = [
        fx.as_ir_value(w_op),
        fx.as_ir_value(a_op),
        fx.as_ir_value(sw),
        fx.as_ir_value(sa),
    ]
    cons = "=a,v,v,v,v"
    if acc is not None:
        ops.append(fx.as_ir_value(acc))
        cons += ",0"
    return llvm.inline_asm(
        Vec.make_type(4, fx.Float32), ops, asm, cons, has_side_effects=True
    )


def _acc_read(vec4, i):
    """``v_accvgpr_read_b32`` as inline asm: the compiler does not know the inline-asm
    MFMA's latency and would hoist a plain read up to the MFMA that writes the
    accumulator (a stale read); a side-effecting asm keeps its place in the stream."""
    el = fx.as_ir_value(Vec(vec4)[i])
    return fx.Float32(
        llvm.inline_asm(
            fx.Float32.ir_type,
            [el],
            "v_accvgpr_read_b32 $0, $1",
            "=v,a",
            has_side_effects=True,
        )
    )


def _pin_accumulators(values):
    """Route the accumulators through an inline asm that outputs them again (tied
    ``=a`` / ``0``) with the XDL wait states inside: the reads that follow depend on
    this fence and cannot be hoisted right behind the last inline-asm MFMA (the
    compiler sees no hazard through the asm; without it the last MFMA of a wave is
    missing from half of each accumulator)."""
    one = len(values) == 1  # an inline asm with one output returns it bare
    ty = ir.Type.parse(
        "vector<4xf32>"
        if one
        else "!llvm.struct<(" + ", ".join(["vector<4xf32>"] * len(values)) + ")>"
    )
    constraints = ",".join(["=a"] * len(values) + [str(i) for i in range(len(values))])
    r = llvm.inline_asm(
        ty,
        [_raw(v) for v in values],
        "s_nop 15\ns_nop 15",
        constraints,
        has_side_effects=True,
    )
    if one:
        return [r]
    return [llvm.extractvalue(T.vec(4, T.f32), r, [i]) for i in range(len(values))]


def compile_mxfp8_gemm_decode(
    *,
    N: int,
    K: int,
    RT: int,
    NI: int,
    KW: int,
    W_CM: int | None = None,
):
    """Kernel for one (N, K) weight, ``RT`` 16-row tiles per workgroup (M <= 16*RT per
    m-block), ``NI`` 16-column tiles per workgroup, ``KW`` K-waves. Grid =
    ``ceil(M / (16*RT)) * launch.n_blocks`` workgroups of ``64*KW`` threads. W and A run
    ahead of the MFMAs by the deepest (W steps, A blocks) pair that fits ``VGPR_BUDGET``;
    ``W_CM`` is the W loads' cache modifier (default non-temporal)."""
    row = (N, K, RT, NI, KW)
    interleave_prime = row in _INTERLEAVED_PRIME_ROWS
    a_first_prime = (N, K) == (6144, 2048)
    w_cm = W_CACHE_MOD if W_CM is None else W_CM
    assert w_cm in (0, 1, 2), w_cm
    assert K % 256 == 0 and N % (16 * NI) == 0
    KSTEPS = K // 128  # 128-K steps
    assert KSTEPS % KW == 0 and (KSTEPS // KW) % 2 == 0, (K, KW)
    SW = KSTEPS // KW  # steps per K-wave (even: starts on a 256-K scale block)
    BM = 16 * RT  # rows per m-block
    NB = N // (16 * NI)
    SCB = K // 256  # scale blocks (64 dwords) per 32-row / 32-column group
    RP = max(1, RT // 2)  # 32-row scale groups per workgroup
    if RT > 1 and RT % 2 == 1:
        RP = (RT + 1) // 2  # the parity-straddling block needs one group more
    # W scale dwords per step: one per 32-column group, or one per 16-column tile when
    # NI is odd (a group can then straddle two workgroups: each tile shifts its half down)
    CP = NI if NI % 2 else NI // 2
    LA_W, LA_A = _lookahead(SW, RT, NI, RP, CP)
    NA = SW * RT  # A blocks per K-wave
    assert 1 <= LA_W <= SW and 1 <= LA_A <= NA, (LA_W, LA_A, SW, RT)
    RED_SLOT = RT * NI * 64 * 16  # bytes parked per K-wave
    park_all = row in _PARK_ALL_ROWS and KW * RED_SLOT <= 160 * 1024
    owner_read = not park_all and row in _OWNER_READ_ROWS
    LDS_BYTES = KW * RED_SLOT if park_all else max(16, (KW - 1) * RED_SLOT)
    assert LDS_BYTES <= 160 * 1024, "K-reduce scratch exceeds the LDS"
    assert N * K <= 0xFFFFFFFF

    # The 80-column N2560 rows share both operands within each XCD's L2 when
    # its contiguous eighth of a column-major, four-row group is a 2D tile block.
    # The same four-row order improves N6144 K2048's 96-column, two-K-wave
    # rows at M385-512. Keep the preceding rows and the four-K-wave QKV tile.
    grouped = (
        N == 2560
        and K == 6144
        and NI == 5
        and RT in (4, 6, 7, 8, 9, 10, 11, 12)
        and KW == 3
    ) or (
        N == 6144
        and K == 2048
        and NI == 6
        and RT in (7, 8)
        and KW == 2
        and w_cm == W_CACHE_MOD
    )

    @fx.struct
    class Shared:
        red: fx.Array[fx.Uint8, LDS_BYTES, 16]

    name = (
        f"flydsl_mxfp8_dec_n{N}_k{K}_rt{RT}_ni{NI}_kw{KW}_la{LA_W}x{LA_A}"
        + (f"_wcm{w_cm}" if w_cm != W_CACHE_MOD else "")
        + ("_g4" if grouped else "")
        + ("_ip" if interleave_prime else "")
        + ("_pk" if park_all else ("_ownread" if owner_read else ""))
    )

    # addresses, not tensors (a tensor argument ends the preload): every argument
    # arrives preloaded in SGPRs
    @flyc.kernel(name=name, known_block_size=[64 * KW, 1, 1])
    def kernel(
        i32_m: fx.Int32,
        a_scale_bytes: fx.Int32,
        n_mb: fx.Int32,
        arg_w: fx.Int64,
        arg_ws: fx.Int64,
        arg_as: fx.Int64,
        arg_a: fx.Int64,
        arg_out: fx.Int64,
    ):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        tx, bx = fx.thread_idx.x, fx.block_idx.x
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        l16, q16 = lane % 16, lane // 16
        wg, kwave = bx, wave
        if const_expr(grouped):
            # Workgroup w runs on XCD w % 8. Deal each XCD a contiguous
            # eighth of the grouped order, with columns inside four-row groups.
            total = n_mb * NB
            x, q = wg % 8, wg // 8
            base, extra = total // 8, total % 8
            idx = x * base + (x < extra).select(x, extra) + q
            first = (idx // (4 * NB)) * 4
            rows_in = (n_mb - first < 4).select(n_mb - first, fx.Int32(4))
            rem = idx % (4 * NB)
            mb, nb = first + rem % rows_in, rem // rows_in
        else:
            mb, nb = wg // NB, wg % NB
        lane_off = q16 * 256 + l16 * 16  # a lane's 16 B inside a 1 KB block
        k_base = kwave * (SW * 2048)  # this K-wave's first block pair (bytes)

        a_buf = _words(arg_a, n_mb * (BM * K))
        w_buf = _words(arg_w, N * K)
        as_buf = _words(arg_as, a_scale_bytes)
        ws_buf = _words(arg_ws, (N // 32) * SCB * 256)
        out_buf = _words(arg_out, i32_m * (N * 2))
        ld16 = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), 32)
        ld16_w = fx.make_copy_atom(fx.rocdl.BufferCopy128b(w_cm), 32)
        ld4 = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), 32)
        st8 = fx.make_copy_atom(fx.rocdl.BufferCopy64b(), 32)

        n16 = [nb * NI + ni for ni in range_constexpr(NI)]
        r16 = [mb * RT + rt for rt in range_constexpr(RT)]
        w_dw = [
            (n16[ni] * (16 * K) + k_base + lane_off) // 4 for ni in range_constexpr(NI)
        ]
        a_dw = [
            (r16[rt] * (16 * K) + k_base + lane_off) // 4 for rt in range_constexpr(RT)
        ]
        sc_lane = q16 * 16 + l16
        sc_k = kwave * (SW // 2 * 64)  # this K-wave's first 256-K scale block (dwords)
        ws_dw = [
            ((n16[cp if NI % 2 else 2 * cp] // 2) * SCB) * 64 + sc_k + sc_lane
            for cp in range_constexpr(CP)
        ]
        if const_expr(RT > 1 and RT % 2 == 1):
            # odd RT: address the 32-row groups from the m-block's first tile rounded
            # down to even (r16[0] // 2 floors); the parity mix below re-pairs them
            # (const_expr: a bare if is rewritten to a dynamic scf.if whose branch
            # assignments never bind in this scope -> as_dw NameError)
            as_dw = [
                ((r16[0] // 2 + rp) * SCB) * 64 + sc_k + sc_lane
                for rp in range_constexpr(RP)
            ]
        else:
            as_dw = [
                ((r16[2 * rp] // 2) * SCB) * 64 + sc_k + sc_lane
                for rp in range_constexpr(RP)
            ]
        a_par = r16[0] % 2 if RT > 1 and RT % 2 == 1 else None  # m-block parity
        # a 16-column (row) tile of an odd count sits in either half of its 32 group:
        # move its bytes (half, half + 2) down to (0, 2) and select half 0
        w_shift = [(n16[ni] % 2) * 8 for ni in range_constexpr(NI)] if NI % 2 else None
        a_shift = (r16[0] % 2) * 8 if RT == 1 else None

        def load_pair(src, dw, s, nt):
            atom = ld16_w if const_expr(nt) else ld16
            return _pack8(
                _load(atom, src, dw, 4, s * 512),
                _load(atom, src, dw, 4, s * 512 + 256),
            )

        def load_scales(src, dws, s, shift):
            vals = [
                fx.Int32(Vec(_load(ld4, src, dw, 1, (s // 2) * 64))[0]) for dw in dws
            ]
            if const_expr(shift is None):
                return vals
            if const_expr(isinstance(shift, list)):
                return [v.shrui(sh) for v, sh in zip(vals, shift)]
            return [v.shrui(shift) for v in vals]

        def repair_a_scale(vals, p):
            """Odd RT: re-pair scale dword p to the even-parity layout the MFMA immediates
            assume -- dword p must carry block tiles 2p (bytes 0/2) and 2p+1 (bytes 1/3).
            An odd-parity block shifts every atom by one half: bytes 0/2 come from half 1
            of group p, bytes 1/3 from half 0 of group p+1 (the last pair's byte 1/3 name a
            tile past the block and are never consumed). Called at the dword's first MFMA,
            not at its load, so the load keeps its full look-ahead (VMLEAD)."""
            nxt = vals[p + 1] if p + 1 < RP else vals[p]
            return (a_par == 1).select(
                (vals[p].shrui(fx.Int32(8)) & fx.Int32(0x00FF00FF))
                | ((nxt & fx.Int32(0x00FF00FF)) << 8),
                vals[p],
            )

        def load_w_step(s):
            bb = [load_pair(w_buf, w_dw[ni], s, True) for ni in range_constexpr(NI)]
            if const_expr(s % 2 == 0):
                return bb, (
                    load_scales(ws_buf, ws_dw, s, w_shift),
                    load_scales(as_buf, as_dw, s, a_shift),
                )
            return bb, None

        def load_a(t):
            rt, s = t % RT, t // RT  # block t: row tile, step
            return load_pair(a_buf, a_dw[rt], s, False)

        # Both operands run ahead of the MFMAs: W by LA_W steps, A by LA_A (step, row
        # tile) blocks in the order the MFMAs consume them; with everything in flight
        # from the start a wave ends when its last block lands, not after one memory
        # latency per step.
        acc = [[None] * NI for _ in range(RT)]
        w_q = [None] * SW
        a_q = [None] * NA
        if const_expr(park_all):
            # K-wave `wave` parks tile i at (wave * RT * NI + i) KB, a lane's 16 B at lane * 16
            park_base = fx.Int32(fx.ptrtoint(smem.red.ptr)) + lane * 16

            def park_tile(i, v):
                llvm.StoreOp(
                    _raw(Vec(v).bitcast(fx.Int32)),
                    llvm.inttoptr(
                        ir.Type.parse("!llvm.ptr<3>"),
                        _raw(fx.Int64(park_base + (wave * (RT * NI) + i) * 1024)),
                    ),
                    alignment=16,
                )

        if const_expr(interleave_prime):
            for p in range_constexpr(max(LA_W, (LA_A + RT - 1) // RT)):
                if const_expr(not a_first_prime and p < LA_W):
                    w_q[p] = load_w_step(p)
                    fx.rocdl.sched_barrier(0)
                for rt in range_constexpr(RT):
                    if const_expr(p * RT + rt < LA_A):
                        a_q[p * RT + rt] = load_a(p * RT + rt)
                fx.rocdl.sched_barrier(0)
                if const_expr(a_first_prime and p < LA_W):
                    w_q[p] = load_w_step(p)
                    fx.rocdl.sched_barrier(0)
        else:
            for s in range_constexpr(LA_W):
                w_q[s] = load_w_step(s)
            for t in range_constexpr(LA_A):
                a_q[t] = load_a(t)
        sw = sa = None
        for s in range_constexpr(SW):
            if const_expr(s + LA_W < SW):
                w_q[s + LA_W] = load_w_step(s + LA_W)
            bb, sc = w_q[s]
            if const_expr(s % 2 == 0):
                sw, sa = sc
                if const_expr(RT > 1 and RT % 2 == 1):
                    sa_raw, sa = sa, [None] * RP  # repaired at first use (both steps)
            for rt in range_constexpr(RT):
                t = s * RT + rt
                if const_expr(t + LA_A < NA):
                    a_q[t + LA_A] = load_a(t + LA_A)
                if const_expr(RT > 1 and RT % 2 == 1 and sa[rt // 2] is None):
                    sa[rt // 2] = repair_a_scale(sa_raw, rt // 2)
                a_op, sa_v = a_q[t], sa[rt // 2]
                a_q[t] = None
                for ni in range_constexpr(NI):
                    acc[rt][ni] = _mfma(
                        bb[ni],
                        a_op,
                        acc[rt][ni],
                        sw[ni if NI % 2 else ni // 2],
                        sa_v,
                        0 if NI % 2 else ni % 2,
                        rt % 2,
                        s % 2,
                    )
                if const_expr(park_all and s == SW - 1 and rt >= 1):
                    # row tile rt - 1 is final: park it behind row tile rt's NI MFMAs (the
                    # >= 2 * 32 cycles they issue in cover the XDL-write -> LDS-read wait
                    # states, which the compiler cannot see through the asm); the fences
                    # keep the writes there
                    fx.rocdl.sched_barrier(0)
                    for ni in range_constexpr(NI):
                        park_tile((rt - 1) * NI + ni, acc[rt - 1][ni])
                    fx.rocdl.sched_barrier(0)
            w_q[s] = None

        def store_tile(i, v):
            rt, ni = i // NI, i % NI
            row = mb * BM + rt * 16 + l16
            valid = row < i32_m
            col = (nb * NI + ni) * 16 + q16 * 4
            _store(
                st8,
                v.to(fx.BFloat16).bitcast(fx.Int32),
                2,
                out_buf,
                (row * N + col) // 2,
                valid,
            )

        def store_tile_dyn(i, v, live):
            """store_tile for a wave-uniform runtime tile index (``live``: i < RT * NI): the
            lane's part of the offset is fixed, the tile's part goes in the scalar offset
            """
            rt_d, ni_d = i // NI, i % NI
            # rows past M: the lane offset is masked out of the buffer (as store_tile's)
            valid = l16 < i32_m - (mb * BM + rt_d * 16)
            if const_expr(live is not None):
                valid = valid & live
            _store(
                st8,
                v.to(fx.BFloat16).bitcast(fx.Int32),
                2,
                out_buf,
                lane_out // 4,
                valid,
                (rt_d * (16 * N) + ni_d * 16) // 2,
            )

        if const_expr(park_all):
            last = _pin_accumulators([acc[RT - 1][ni] for ni in range(NI)])
            for ni in range_constexpr(NI):
                park_tile((RT - 1) * NI + ni, last[ni])
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.gpu.barrier()
            lane_out = ((mb * BM + l16) * N + nb * (NI * 16) + q16 * 4) * 2
            n_t = RT * NI
            n_j = -(
                -n_t // KW
            )  # tiles per wave (the last one only for waves < n_t % KW)
            red_base = (
                park_base + wave * 1024
            )  # this wave's first tile, K-wave 0's slot
            # a wave whose last tile index runs past the tiles reads tile n_t - 1 instead
            # and masks the store
            last_i = (wave + (n_j - 1) * KW < n_t).select(
                wave + (n_j - 1) * KW, fx.Int32(n_t - 1)
            )

            def lds_vec(addr):
                return Vec(
                    llvm.load(
                        T.vec(4, T.i32),
                        llvm.inttoptr(
                            ir.Type.parse("!llvm.ptr<3>"), _raw(fx.Int64(addr))
                        ),
                        alignment=16,
                    )
                ).bitcast(fx.Float32)

            # all LDS reads of a group of tiles go out before its first store (the stores
            # would otherwise order every read behind the previous tile's store)
            GROUP = max(1, 24 // KW)
            for j0 in range_constexpr(0, n_j, GROUP):
                js = list(range(j0, min(n_j, j0 + GROUP)))
                parts = []
                for j in js:
                    if const_expr(j * KW + KW <= n_t):
                        base = red_base + j * KW * 1024
                    else:
                        base = park_base + last_i * 1024
                    parts.append(
                        [lds_vec(base + w * n_t * 1024) for w in range_constexpr(KW)]
                    )
                for j, ps in zip(js, parts):
                    v = ps[0]
                    for w in range_constexpr(1, KW):
                        v = v + ps[w]
                    full = j * KW + KW <= n_t
                    store_tile_dyn(
                        wave + j * KW if full else last_i,
                        v,
                        None if full else (wave + j * KW < n_t),
                    )
        else:
            flat = _pin_accumulators(
                [acc[rt][ni] for rt in range(RT) for ni in range(NI)]
            )
            if const_expr(KW > 1):
                # K-reduce: tile i belongs to K-wave i % KW; the other K-waves park their
                # partial sums of it in LDS, the owner adds the KW partials in wave order
                # (the sums one reducing wave made) and stores the tile
                lds_base = fx.Int32(fx.ptrtoint(smem.red.ptr))

                def lds_ptr(i, w):
                    """where K-wave w parks tile i (w != the owner)"""
                    o = i % KW
                    off = (w if w < o else w - 1) * RED_SLOT + i * 1024
                    return llvm.inttoptr(
                        ir.Type.parse("!llvm.ptr<3>"),
                        _raw(fx.Int64(lds_base + off + lane * 16)),
                    )

                def park(w):
                    for i in range_constexpr(RT * NI):
                        if const_expr(i % KW != w):
                            llvm.StoreOp(
                                _raw(Vec(flat[i]).bitcast(fx.Int32)),
                                lds_ptr(i, w),
                                alignment=16,
                            )

                def owned_value(v):
                    if const_expr(owner_read):
                        # Side-effecting AGPR reads stay after the ownership branch.
                        # Other rows retain their compiler-selected copies and ISA.
                        return Vec.from_elements(
                            [_acc_read(v, z) for z in range(4)], fx.Float32
                        )
                    return Vec(v)

                def reduce_store(o):
                    for i in range_constexpr(RT * NI):
                        if const_expr(i % KW == o):
                            v = None
                            for w in range_constexpr(KW):
                                p = (
                                    owned_value(flat[i])
                                    if w == o
                                    else Vec(
                                        llvm.load(
                                            T.vec(4, T.i32), lds_ptr(i, w), alignment=16
                                        )
                                    ).bitcast(fx.Float32)
                                )
                                v = p if v is None else v + p
                            store_tile(i, v)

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
        arg_a: fx.Int64,
        arg_w: fx.Int64,
        arg_out: fx.Int64,
        arg_as: fx.Int64,
        arg_ws: fx.Int64,
        i32_m: fx.Int32,
        a_scale_bytes: fx.Int32,
        n_mb: fx.Int32,
        grid: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            i32_m,
            a_scale_bytes,
            n_mb,
            arg_w,
            arg_ws,
            arg_as,
            arg_a,
            arg_out,
        ).launch(grid=(fx.Int64(grid), 1, 1), block=(64 * KW, 1, 1), stream=stream)

    launch.kernel_name = name
    launch.compile_hints = PRELOAD_HINTS
    launch.n_blocks = NB
    launch.block_m = BM
    return launch
