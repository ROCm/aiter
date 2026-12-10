# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""gfx950 FP8 / INT8 per-token / per-channel GEMM with a row-major B (gemm_a8w8) for large M: eight waves per
workgroup, A and B staged in LDS.

    C[m, n] = ScaleA[m] * ScaleB[n] * sum_k A[m, k] * B[n, k]

A is ``[M, K]`` and B ``[N, K]``, both row-major as the caller holds them, so B is staged exactly like A: a
workgroup of 8 waves covers ``BLOCK_M x BLOCK_N`` of C and copies, per 128-K step, the two row halves of its A
block and the two row halves of its B block from global memory straight into LDS (16 bytes per lane, XOR swizzle
of the 16-byte column, two buffers per half so the next step loads while this one is read). Each wave then reads
its 16-row tiles of both operands from LDS and runs the four half x half products of the step between barriers.
This is the plain-B mode of ``gemm_a8w8_8wave.py`` (``compile_fp8_gemm_8w(b_preshuffled=False)``) with the scales,
bounds and store of ``gemm_a8w8_1wave.py``. FP8: one ``v_mfma_f32_16x16x128_f8f6f4`` per tile pair and step.
``int8``: one ``v_mfma_i32_16x16x64_i8`` per 64-K half, i32 sums converted once, at the store. The B tile is the
MFMA's first operand, so a lane holds 4 adjacent columns of one row of C and stores them as one 8-byte write.

The grid reads each B block once per row of workgroups, where the 1-wave grid reads it once per 16-row tile.
A workgroup's time per 128-K step grows with its block (128x128 about 0.5 us, 128x256 0.7, 256x256 1.1), so a
grid that leaves compute units idle with a large block runs faster with the smallest one: 128x128 (one 16-row
B tile per wave and half) is for the shapes with up to about one workgroup per compute unit. ``BLOCK_M`` may be
any multiple of 64 from 128 up: a wave holds ``BLOCK_M / 64`` A tiles per half, and a half of 96 rows (192-row
blocks) is copied in a 64-row round plus a 32-row round that the waves issue in pairs.
Rows past M and B rows past N read zeros through the buffer bound, and stores past M fall outside the output's
bound; a column group past N is masked at the store, so N needs only whole 4-column groups. K needs whole 128-K
steps.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from aiter.ops.flydsl.kernels import buffer_ops
from aiter.ops.flydsl.kernels.kernels_common import (
    ceildiv,
    set_slp_vectorize_once_used,
)

BLOCK_K = 128
NUM_XCDS = 8  # gfx950 dispatches workgroup i to XCD i % 8
UNROLL_STEPS = 32  # 128-K steps up to which the K loop is emitted at trace time


def kernel_name(
    BLOCK_M,
    BLOCK_N,
    N,
    K,
    out_bf16,
    int8=False,
    big_out=False,
    s16=False,
    waves_per_eu=2,
    xcd_swizzle=4,
):
    return (
        f"gemm_a8w8_rm8w_{BLOCK_M}x{BLOCK_N}_n{N}_k{K}_{'bf16' if out_bf16 else 'f16'}"
        + ("_i8" if int8 else "")
        + ("_bo" if big_out else "")
        + ("_s16" if s16 else "")
        + f"_w{waves_per_eu}x{xcd_swizzle}"
    )


def _make_byte_buffer_tensor(arg_i8, elem_ir_t):
    """Buffer tensor over a flat 1-byte tensor; the descriptor's bound is the tensor's runtime extent."""
    t_i8 = fx.rocdl.make_buffer_tensor(arg_i8, max_size=False)
    iter_i8 = fx.get_iter(t_i8)
    buf_ptr_ty = fx.PointerType.get(
        elem_ty=elem_ir_t,
        address_space=rocdl.TargetAddressSpace.BufferDesc,
        alignment=fx.PointerType(iter_i8.type).alignment,
    )
    return fx.Tensor(
        fx.make_view(fx.recast_iter(buf_ptr_ty, iter_i8), fx.get_layout(t_i8))
    )


def _swizzle_128(row, col):
    offset = row * 128 + col
    swizzle = ((offset % (16 * 128)) >> 8) << 4
    swizzled_offset = offset ^ swizzle
    return swizzled_offset // 128, swizzled_offset % 128


def _round_wave(wave_id, rnd, n_rows):
    """The 8-row slice of 64-row round ``rnd`` a wave copies. When the last round of an ``n_rows`` half has only
    32 rows, waves w and w + 4 copy the same slice to the same LDS bytes: every wave issues the same number of
    copies, which the partial vmcnt waits of the K loop count."""
    return wave_id % 4 if n_rows - rnd * 64 < 64 else wave_id


def _global_offsets(lane_id, wave_id, K, n_rows):
    """Byte offset inside the block's rows of the 16 bytes a lane copies in each round of an ``n_rows`` half:
    wave w takes rows ``8 w .. 8 w + 7`` of a 64-row round, at the column that lands swizzled in LDS.
    """
    offsets = []
    for rnd in range_constexpr(ceildiv(n_rows, 64)):
        row = lane_id // 8 + _round_wave(wave_id, rnd, n_rows) * 8 + rnd * 64
        col = (lane_id % 8) * 16
        r, c = _swizzle_128(row, col)
        offsets.append(r * K + c)
    return offsets


def _wait_barrier(count):
    # No stable API emits a partial s_waitcnt vmcnt(n): the loads of the next step stay in flight across the
    # barrier (as in gemm_a8w8_8wave.py).
    _llvm.inline_asm(
        res=None,
        operands_=[],
        asm_string=f"s_waitcnt vmcnt({count})\ns_barrier",
        constraints="",
        has_side_effects=True,
    )


class _G2SLoader:
    """Global -> LDS copies of one operand half of ``n_rows`` rows: 64-row rounds, 8 rows per wave."""

    def __init__(self, gl_src, gl_offsets, n_rows, lds_dtype, wave_id):
        self.g2lds_atom = fx.make_copy_atom(fx.rocdl.BufferCopyLDS128b(), 128)
        self.LdsPtr_t = fx.PointerType.get(lds_dtype, 2, 512)
        self.gl_src = gl_src
        self.gl_offsets = gl_offsets
        self.n_rows = n_rows
        self.n_load_steps = ceildiv(n_rows, 64)
        # The LDS address of a copy is wave-uniform (it goes to m0). Taken from a per-lane wave id, LLVM
        # re-reads lane 0 (a VALU v_readfirstlane) next to each copy of the runtime K loop; read once, the
        # addresses are scalar adds outside the loop.
        self.wave_id = fx.Int32(rocdl.readfirstlane(T.i32, fx.as_ir_value(wave_id)))

    def _lds_dst_at(self, lds_dst, step):
        wave = _round_wave(self.wave_id, step, self.n_rows)
        step_off = wave * 1024 + step * (8 * 1024)
        base_i32 = fx.Int32(fx.ptrtoint(lds_dst.ptr))
        lds_ptr = fx.inttoptr(self.LdsPtr_t, base_i32 + fx.Int32(step_off))
        return fx.make_view(lds_ptr, fx.make_layout(1, 1))

    def load(self, lds_dst, k_offset):
        for step in range_constexpr(self.n_load_steps):
            src = fx.slice(self.gl_src, (None, fx.Int32(self.gl_offsets[step])))
            dst = self._lds_dst_at(lds_dst, step)
            fx.copy(self.g2lds_atom, src, dst, soffset=fx.Int32(k_offset))


class _S2RLoader:
    """LDS -> register reads of a wave's ``n_tiles`` 16-row tiles: per tile the two 64-K halves of a step, lane
    (q, r) = 16 bytes of row r at K ``16 q`` of the half."""

    def __init__(self, wave_idx, n_tiles):
        self.lane_id = fx.thread_idx.x % 64
        self.wave_idx = wave_idx
        self.n_tiles = n_tiles

    def _vec_load_16(self, lds_src, offset):
        ptr_off = fx.add_offset(lds_src.ptr, fx.make_int_tuple(offset))
        view = fx.make_view(fx.recast_iter(fx.Uint8, ptr_off), fx.make_layout(16, 1))
        return view.load()

    def load(self, lds_src):
        frag = []
        for i in range_constexpr(self.n_tiles):
            halves = []
            row = self.wave_idx * (self.n_tiles * 16) + i * 16 + self.lane_id % 16
            for step in range_constexpr(2):
                col = (self.lane_id // 16) * 16 + step * 64
                row_swz, col_swz = _swizzle_128(row, col)
                v = self._vec_load_16(lds_src, row_swz * 128 + col_swz)
                halves.append(v.bitcast(fx.Int32))
            frag.append(halves)
        return frag


class _Mma:
    """The MFMAs of one half x half product of a step: ``n_tiles_a x n_tiles_b`` accumulators."""

    def __init__(self, n_tiles_a, n_tiles_b, int8):
        self.int8 = int8
        self.n_tiles_a = n_tiles_a
        self.n_tiles_b = n_tiles_b
        if int8:
            self.zero_value = fx.as_ir_value(Vec.filled(4, 0, fx.Int32))
        else:
            self.atom = fx.make_mma_atom(
                fx.rocdl.cdna4.MFMA_Scale(16, 16, 128, fx.Float8E4M3FN)
            )
            self.zero_value = fx.full(4, 0.0, fx.Float32)

    def idx(self, i, j):
        return i * self.n_tiles_b + j

    def _operand_frag(self, halves):
        frag = fx.make_rmem_tensor(8, fx.Int32)
        frag.store(Vec(halves[0].shuffle(halves[1], list(range(8)))))
        return frag

    def _accum_frag(self, value):
        frag = fx.make_rmem_tensor(4, fx.Float32)
        frag.store(Vec(value))
        return frag

    def call(self, a, b, c, *, set_prio=True):
        n_acc = self.n_tiles_a * self.n_tiles_b
        if const_expr(self.int8):
            acc = list(c)
            if const_expr(set_prio):
                rocdl.s_setprio(1)
            # one v_mfma_i32_16x16x64_i8 per 64-K half
            for h in range_constexpr(2):
                for i in range_constexpr(self.n_tiles_a):
                    for j in range_constexpr(self.n_tiles_b):
                        # FlyDSL 0.5.5 has the generated op only: no list wrapper, no K64 INT8 MMA atom
                        acc[self.idx(i, j)] = rocdl.mfma_i32_16x16x64_i8(
                            T.vec(4, T.i32),
                            fx.as_ir_value(b[j][h]),
                            fx.as_ir_value(a[i][h]),
                            fx.as_ir_value(acc[self.idx(i, j)]),
                            0,
                            0,
                            ir.Attribute.parse("#rocdl.mfma_perm_b<none>"),
                        ).result
            if const_expr(set_prio):
                rocdl.s_setprio(0)
                rocdl.s_barrier()
            return acc
        a_frags = [self._operand_frag(a[i]) for i in range_constexpr(self.n_tiles_a)]
        b_frags = [self._operand_frag(b[j]) for j in range_constexpr(self.n_tiles_b)]
        c_frags = [self._accum_frag(c[idx]) for idx in range_constexpr(n_acc)]
        if const_expr(set_prio):
            rocdl.s_setprio(1)
        for i in range_constexpr(self.n_tiles_a):
            for j in range_constexpr(self.n_tiles_b):
                cf = c_frags[self.idx(i, j)]
                fx.gemm(self.atom, cf, b_frags[j], a_frags[i], cf)
        if const_expr(set_prio):
            rocdl.s_setprio(0)
            rocdl.s_barrier()
        return [c_frags[idx].load().ir_value() for idx in range_constexpr(n_acc)]


def _xcd_contiguous_index(wgid, num_wg):
    """Map round-robin physical XCD dispatch to contiguous logical ranges."""
    xcd = wgid % NUM_XCDS
    intra_xcd = wgid // NUM_XCDS
    base = num_wg // NUM_XCDS
    extra = num_wg % NUM_XCDS
    return xcd * base + fx.min(xcd, extra) + intra_xcd


def _xcd_swizzle(num_pid_m, num_pid_n, wgm):
    """(m-block, column block) of this workgroup: logically adjacent blocks share an XCD (and its L2), in groups
    of ``wgm`` m-blocks that walk the column blocks together."""
    wgid = _xcd_contiguous_index(fx.block_idx.x, num_pid_m * num_pid_n)
    num_wgid_in_group = wgm * num_pid_n
    group_id, intra_group = wgid // num_wgid_in_group, wgid % num_wgid_in_group
    first_pid_m = group_id * wgm
    group_size_m = fx.min(num_pid_m - first_pid_m, wgm)
    return first_pid_m + intra_group % group_size_m, intra_group // group_size_m


def compile_gemm_a8w8_rowmajor_8wave(
    *,
    BLOCK_M: int,
    BLOCK_N: int,
    N: int,
    K: int,
    out_bf16: bool = True,
    int8: bool = False,
    big_out: bool = False,
    s16: bool = False,
    waves_per_eu: int = 2,
    xcd_swizzle: int = 4,
):
    """Launcher of the ``BLOCK_M x BLOCK_N`` 8-wave block for one (N, K). Grid = ``ceil(M / BLOCK_M) *
    ceil(N / BLOCK_N)`` workgroups of 512 threads. A and B are flat 1-byte tensors (their extent is the read
    bound); the scales and C are device addresses. ``int8``: A and B are signed INT8, else FP8. ``big_out``: C may
    pass 2 GiB (32-bit buffer offsets): a workgroup then stores through a descriptor of its own rows. ``s16``: the
    scales have the output's 16-bit type, not fp32.
    """
    if BLOCK_M < 128 or BLOCK_N < 128 or BLOCK_M % 64 or BLOCK_N % 128:
        raise ValueError("a8w8 8-wave: need BLOCK_M % 64 == 0 and BLOCK_N % 128 == 0")
    if K % BLOCK_K or K <= 0:
        raise ValueError("a8w8 8-wave: need K % 128 == 0")
    if N % 4 or N <= 0:
        raise ValueError("a8w8 8-wave: need N % 4 == 0")
    if (N + BLOCK_N) * K >= 2**31:
        raise ValueError("a8w8 8-wave: need (N + BLOCK_N) * K < 2**31")

    K_ITERS = K // BLOCK_K
    # 16-row tiles a wave holds of an A half (2 waves share it) and of a B half (4 waves share it)
    N_TILES_A = BLOCK_M // 64
    N_TILES_B = BLOCK_N // 128
    N_ACCUMS = N_TILES_A * N_TILES_B
    LDS_BLOCK_M = BLOCK_M // 2
    LDS_BLOCK_N = BLOCK_N // 2
    # 64-row copy rounds of a half; a half of 96 rows (BLOCK_M = 192) ends with a 32-row round
    N_LDS_STEPS_A = ceildiv(LDS_BLOCK_M, 64)
    N_LDS_STEPS_B = ceildiv(LDS_BLOCK_N, 64)
    a_lds_size = LDS_BLOCK_M * BLOCK_K
    b_lds_size = LDS_BLOCK_N * BLOCK_K
    NBG = ceildiv(N, BLOCK_N)
    n_tail = N % BLOCK_N != 0
    s_bytes = 2 if s16 else 4
    s_fx = (fx.BFloat16 if out_bf16 else fx.Float16) if s16 else fx.Float32
    name = kernel_name(
        BLOCK_M, BLOCK_N, N, K, out_bf16, int8, big_out, s16, waves_per_eu, xcd_swizzle
    )
    # Steps 0 .. K_ITERS - 3 are the main loop. Up to UNROLL_STEPS steps it is emitted at trace time (1-4 %
    # faster at K <= 4096); a longer K runs it as a runtime loop over pairs of steps (the cur / next LDS buffers
    # swap every step, so two steps are one period), whose code size and compile time do not grow with K. An odd
    # step and the last two are emitted once.
    PAIRS = (K_ITERS - 2) // 2 if K_ITERS > UNROLL_STEPS else 0

    @fx.struct
    class SharedStorage:
        A_lds_cur_0: fx.Array[fx.Float8E4M3FN, a_lds_size, 16]
        A_lds_cur_1: fx.Array[fx.Float8E4M3FN, a_lds_size, 16]
        A_lds_next_0: fx.Array[fx.Float8E4M3FN, a_lds_size, 16]
        A_lds_next_1: fx.Array[fx.Float8E4M3FN, a_lds_size, 16]
        B_lds_cur_0: fx.Array[fx.Float8E4M3FN, b_lds_size, 16]
        B_lds_cur_1: fx.Array[fx.Float8E4M3FN, b_lds_size, 16]
        B_lds_next_0: fx.Array[fx.Float8E4M3FN, b_lds_size, 16]
        B_lds_next_1: fx.Array[fx.Float8E4M3FN, b_lds_size, 16]

    @flyc.kernel(name=name, known_block_size=[512, 1, 1])
    def kernel_gemm(
        A: fx.Tensor,
        B: fx.Tensor,
        arg_sa: fx.Int64,
        arg_sw: fx.Int64,
        arg_out: fx.Int64,
        c_m: fx.Int32,
    ):
        # LDS bytes are typed FP8 for INT8 too: they are only copied, then read back as bytes
        F8_IR_t = fx.Float8E4M3FN.ir_type

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        a_cur0 = lds.A_lds_cur_0
        a_cur1 = lds.A_lds_cur_1
        a_next0 = lds.A_lds_next_0
        a_next1 = lds.A_lds_next_1
        b_cur0 = lds.B_lds_cur_0
        b_cur1 = lds.B_lds_cur_1
        b_next0 = lds.B_lds_next_0
        b_next1 = lds.B_lds_next_1

        lane_id = fx.thread_idx.x % 64
        wave_id = fx.thread_idx.x // 64
        wave_m = wave_id // 4
        wave_n = wave_id % 4
        l16, q16 = lane_id % 16, lane_id // 16
        if const_expr(xcd_swizzle > 0):
            block_m, block_n = _xcd_swizzle(ceildiv(c_m, BLOCK_M), NBG, xcd_swizzle)
        else:
            block_m, block_n = fx.block_idx.x // NBG, fx.block_idx.x % NBG

        A0_gl_offset = (block_m * BLOCK_M) * K
        A1_gl_offset = (block_m * BLOCK_M + LDS_BLOCK_M) * K
        B0_gl_offset = (block_n * BLOCK_N) * K
        B1_gl_offset = (block_n * BLOCK_N + LDS_BLOCK_N) * K

        gA = _make_byte_buffer_tensor(A, F8_IR_t)
        gB = _make_byte_buffer_tensor(B, F8_IR_t)
        a_div = fx.logical_divide(gA, fx.make_layout(1, 1))
        b_div = fx.logical_divide(gB, fx.make_layout(1, 1))

        gl_off_a = _global_offsets(lane_id, wave_id, K, LDS_BLOCK_M)
        gl_off_b = _global_offsets(lane_id, wave_id, K, LDS_BLOCK_N)

        mfma = _Mma(N_TILES_A, N_TILES_B, int8)
        a_g2s = _G2SLoader(a_div, gl_off_a, LDS_BLOCK_M, F8_IR_t, wave_id)
        b_g2s = _G2SLoader(b_div, gl_off_b, LDS_BLOCK_N, F8_IR_t, wave_id)
        a_s2r = _S2RLoader(wave_m, N_TILES_A)
        b_s2r = _S2RLoader(wave_n, N_TILES_B)

        # accumulators of the 2 x 2 half products
        c00_frag = [mfma.zero_value] * N_ACCUMS
        c01_frag = [mfma.zero_value] * N_ACCUMS
        c10_frag = [mfma.zero_value] * N_ACCUMS
        c11_frag = [mfma.zero_value] * N_ACCUMS

        b_g2s.load(b_cur0, B0_gl_offset + 0 * BLOCK_K)
        a_g2s.load(a_cur0, A0_gl_offset + 0 * BLOCK_K)
        b_g2s.load(b_cur1, B1_gl_offset + 0 * BLOCK_K)
        a_g2s.load(a_cur1, A1_gl_offset + 0 * BLOCK_K)

        # the two wave rows run half a barrier phase apart
        if wave_m == 1:
            rocdl.s_barrier()

        if const_expr(K_ITERS > 1):
            _wait_barrier(N_LDS_STEPS_A + N_LDS_STEPS_B)

            b_g2s.load(b_next0, B0_gl_offset + 1 * BLOCK_K)
            a_g2s.load(a_next0, A0_gl_offset + 1 * BLOCK_K)
            b_g2s.load(b_next1, B1_gl_offset + 1 * BLOCK_K)

            _wait_barrier(N_LDS_STEPS_A + 2 * N_LDS_STEPS_B)
        else:
            # One step: nothing to prefetch. The wave rows are one barrier apart, so a wave's second barrier is
            # the first one every wave has reached with its own copies done: only then is the step in LDS.
            _wait_barrier(0)
            _wait_barrier(0)

        def main_step(k, bufs, acc):
            """Step ``k`` (a trace-time int or an i32) of the main loop: the four products of the step out of the
            cur buffers, while the rest of step k + 1 and step k + 2 load. A buffer is refilled only after the
            barrier that follows its last read."""
            a_c0, a_c1, _, a_n1, b_c0, b_c1, _, _ = bufs
            c00, c01, c10, c11 = acc
            b0_frag = b_s2r.load(b_c0)
            a0_frag = a_s2r.load(a_c0)
            a_g2s.load(a_n1, A1_gl_offset + (k + 1) * BLOCK_K)
            rocdl.s_waitcnt(lgkmcnt=0)
            rocdl.s_barrier()

            c00 = mfma.call(a0_frag, b0_frag, c00)

            b1_frag = b_s2r.load(b_c1)
            b_g2s.load(b_c0, B0_gl_offset + (k + 2) * BLOCK_K)
            rocdl.s_barrier()

            c01 = mfma.call(a0_frag, b1_frag, c01)

            a1_frag = a_s2r.load(a_c1)
            a_g2s.load(a_c0, A0_gl_offset + (k + 2) * BLOCK_K)
            rocdl.s_barrier()

            c10 = mfma.call(a1_frag, b0_frag, c10)

            b_g2s.load(b_c1, B1_gl_offset + (k + 2) * BLOCK_K)
            _wait_barrier(2 * N_LDS_STEPS_A + N_LDS_STEPS_B)

            c11 = mfma.call(a1_frag, b1_frag, c11)
            return [c00, c01, c10, c11]

        bufs = [a_cur0, a_cur1, a_next0, a_next1, b_cur0, b_cur1, b_next0, b_next1]

        def swapped(bufs):
            a_c0, a_c1, a_n0, a_n1, b_c0, b_c1, b_n0, b_n1 = bufs
            return [a_n0, a_n1, a_c0, a_c1, b_n0, b_n1, b_c0, b_c1]

        acc = [c00_frag, c01_frag, c10_frag, c11_frag]

        def pack(acc):
            return [fx.as_ir_value(v) for quad in acc for v in quad]

        def unpack(st):
            return [
                list(st[q * N_ACCUMS : (q + 1) * N_ACCUMS]) for q in range_constexpr(4)
            ]

        if const_expr(PAIRS):
            init = [fx.as_ir_value(fx.Int32(0))] + pack(acc)
            for _i, st in range(0, PAIRS, 1, init=init):
                base = fx.Int32(st[0])
                acc = unpack(st[1:])
                acc = main_step(base, bufs, acc)
                acc = main_step(base + 1, swapped(bufs), acc)
                results = yield [fx.as_ir_value(base + 2)] + pack(acc)
            acc = unpack(results[1:])
        for k in range_constexpr(2 * PAIRS, K_ITERS - 2):
            acc = main_step(k, bufs, acc)
            bufs = swapped(bufs)
        a_cur0, a_cur1, a_next0, a_next1, b_cur0, b_cur1, b_next0, b_next1 = bufs
        c00_frag, c01_frag, c10_frag, c11_frag = acc

        if const_expr(K_ITERS > 1):
            # Step k = K_ITERS - 2
            b0_frag = b_s2r.load(b_cur0)
            a0_frag = a_s2r.load(a_cur0)
            _wait_barrier(0)

            c00_frag = mfma.call(a0_frag, b0_frag, c00_frag)

            b1_frag = b_s2r.load(b_cur1)
            rocdl.s_barrier()

            c01_frag = mfma.call(a0_frag, b1_frag, c01_frag)

            a1_frag = a_s2r.load(a_cur1)
            # The main loop prefetches a_next1 one step behind: the last step's A1 half is issued here.
            a_g2s.load(a_next1, A1_gl_offset + (K_ITERS - 1) * BLOCK_K)
            rocdl.s_barrier()

            c10_frag = mfma.call(a1_frag, b0_frag, c10_frag)

            b0_frag = b_s2r.load(b_next0)
            rocdl.s_barrier()

            c11_frag = mfma.call(a1_frag, b1_frag, c11_frag)
            a_cur0, a_cur1 = a_next0, a_next1
            b_cur1 = b_next1
        else:
            b0_frag = b_s2r.load(b_cur0)

        # Step k = K_ITERS - 1
        a0_frag = a_s2r.load(a_cur0)
        _wait_barrier(0)

        c00_frag = mfma.call(a0_frag, b0_frag, c00_frag)

        b1_frag = b_s2r.load(b_cur1)
        rocdl.s_barrier()

        c01_frag = mfma.call(a0_frag, b1_frag, c01_frag)

        a1_frag = a_s2r.load(a_cur1)
        rocdl.s_barrier()

        rocdl.s_setprio(1)
        c10_frag = mfma.call(a1_frag, b0_frag, c10_frag, set_prio=False)
        c11_frag = mfma.call(a1_frag, b1_frag, c11_frag, set_prio=False)
        rocdl.s_setprio(0)
        if wave_m == 0:
            rocdl.s_barrier()

        # ---- scales ----
        sa_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_sa, num_records_bytes=c_m * s_bytes
        )
        sw_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_sw, num_records_bytes=N * s_bytes
        )
        row0 = block_m * BLOCK_M
        # rows / first columns of a lane in tile t of half h: lane (q, r) holds C[row r, columns 4 q .. 4 q + 3]
        rows = [
            [
                row0 + h * LDS_BLOCK_M + wave_m * (N_TILES_A * 16) + t * 16 + l16
                for t in range_constexpr(N_TILES_A)
            ]
            for h in range_constexpr(2)
        ]
        cols = [
            [
                block_n * BLOCK_N
                + h * LDS_BLOCK_N
                + wave_n * (N_TILES_B * 16)
                + t * 16
                + q16 * 4
                for t in range_constexpr(N_TILES_B)
            ]
            for h in range_constexpr(2)
        ]
        sa = [
            [
                buffer_ops.buffer_load(sa_rsrc, rows[h][t], vec_width=1, dtype=s_fx)
                for t in range_constexpr(N_TILES_A)
            ]
            for h in range_constexpr(2)
        ]
        sw = [
            [
                Vec(
                    buffer_ops.buffer_load(sw_rsrc, cols[h][t], vec_width=4, dtype=s_fx)
                )
                for t in range_constexpr(N_TILES_B)
            ]
            for h in range_constexpr(2)
        ]
        if const_expr(s16):
            sa = [[s_fx(v).to(fx.Float32) for v in half] for half in sa]
            sw = [[v.to(fx.Float32) for v in half] for half in sw]
        else:
            sa = [[fx.Float32(v) for v in half] for half in sa]

        # ---- scale and store ----
        if const_expr(big_out):
            left = c_m - row0
            out_rsrc = buffer_ops.create_buffer_resource_from_addr(
                arg_out + fx.Int64(row0) * (N * 2),
                num_records_bytes=(left < BLOCK_M).select(left, fx.Int32(BLOCK_M))
                * (N * 2),
            )
            out_rows = [[r - row0 for r in half] for half in rows]
        else:
            out_rsrc = buffer_ops.create_buffer_resource_from_addr(
                arg_out, num_records_bytes=c_m * (N * 2)
            )
            out_rows = rows

        quads = ((c00_frag, 0, 0), (c01_frag, 0, 1), (c10_frag, 1, 0), (c11_frag, 1, 1))
        for frag, hm, hn in quads:
            for ti in range_constexpr(N_TILES_A):
                for tj in range_constexpr(N_TILES_B):
                    c = Vec(frag[mfma.idx(ti, tj)])
                    if const_expr(int8):
                        c = c.to(fx.Float32)
                    v = Vec.from_elements(
                        [c[e] * (sa[hm][ti] * sw[hn][tj][e]) for e in range(4)],
                        fx.Float32,
                    )
                    if const_expr(out_bf16):
                        packed = Vec.from_elements(
                            [
                                fx.Int32(rocdl.cvt_pk_bf16_f32(v[0], v[1])),
                                fx.Int32(rocdl.cvt_pk_bf16_f32(v[2], v[3])),
                            ],
                            fx.Int32,
                        )
                    else:
                        packed = v.to(fx.Float16).bitcast(fx.Int32)
                    buffer_ops.buffer_store(
                        packed,
                        out_rsrc,
                        (out_rows[hm][ti] * N + cols[hn][tj]) * 2,
                        offset_is_bytes=True,
                        mask=(cols[hn][tj] < N) if n_tail else None,
                    )

    @flyc.jit
    def launch_gemm(
        A: fx.Tensor,
        B: fx.Tensor,
        arg_sa: fx.Int64,
        arg_sw: fx.Int64,
        arg_out: fx.Int64,
        c_m: fx.Int32,
        stream: fx.Stream,
    ):
        grid_x = ceildiv(c_m, BLOCK_M) * NBG
        kernel_gemm(
            A,
            B,
            arg_sa,
            arg_sw,
            arg_out,
            c_m,
            value_attrs={
                "rocdl.waves_per_eu": waves_per_eu,
                "rocdl.flat_work_group_size": "512,512",
            },
        ).launch(grid=(grid_x, 1, 1), block=(512, 1, 1), stream=stream)

    launch_gemm.kernel_name = name
    return set_slp_vectorize_once_used(launch_gemm, False)
