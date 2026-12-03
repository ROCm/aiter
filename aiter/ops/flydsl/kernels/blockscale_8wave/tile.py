# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors
# ruff: noqa: B008
# The FlyDSL body uses a typed Stream default for its tracing semantics.
"""gfx950 FP8 GEMM: C = A @ B.T, FP32 accumulation and BF16/FP16 output.

The blockscale contract is ScaleA[KB, M] and ScaleB[ceil(N/128), KB], KB=K/128.
The kernel uses a 256x256 WG tile, eight waves, and ping-pong padded LDS.
Optional preshuffle_b consumes aiter.shuffle_weight(B, layout=(16, 16)) directly;
B uses packed LDS tiles in that mode, while both scale layouts stay unchanged.
Only the half-M single-FIFO pipeline is supported: each wave's 64x32
quadrant is computed as two 32x32 M slices sharing A and partial registers.
Raw DMA loads A and B directly into LDS; tiled DMA is not supported.
A/B slice and chunk offsets are precomputed per lane. K offsets rebase the
DMA descriptors with shrinking byte bounds. A/B and ScaleA DMA use zero
soffset; ScaleB retains its scalar buffer loads.
The 16-bit epilogue regroups C with permlane16 swaps, stages it in the A/B
LDS tiles the K loop no longer needs, then stores whole rows of C, one 32-row
block while the next is staged.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import Float8E4M3FN, Float32, T
from flydsl.expr.typing import Vector as Vec

from aiter.ops.flydsl.gemm_tune.flydsl_gemm_a8w8_blockscale_common import (
    TILE_K,
    TILE_M,
    TILE_N,
)
from aiter.ops.flydsl.kernels.blockscale_8wave.plan import FULL_TILE
from aiter.ops.flydsl.kernels.kernels_common import ceildiv
from aiter.ops.flydsl.kernels.tensor_shim import (
    AITER_FLYDSL_KERNARG_PRELOAD,
    AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
)

# Low-level calls kept because no stable FlyDSL API gives the same ISA:
# - rocdl.sched_barrier / rocdl.s_barrier: phase boundaries of the ping-pong
#   schedule and the epilogue's block hand-offs. fx.barrier also fences
#   memory, which adds an s_waitcnt vmcnt(0) on the in-flight DMAs or C
#   stores at every boundary.
# - rocdl.raw_ptr_buffer_load_lds: global-to-LDS DMA paced by explicit vmcnt
#   counts. BufferCopyLDS waits for its own data before the LDS is read.
# - rocdl.readfirstlane: makes LDS DMA bases wave-uniform SGPR values.
# - rocdl.mfma_scale_f32_16x16x128_f8f6f4: each MFMA starts from a zero
#   accumulator so its K-block product can be scaled before accumulation.
# - rocdl.permlane16_swap, with ir.Type / _llvm.extractvalue for its i32
#   pair: one-VALU register swap between lane halves; fx.shuffle_* does not
#   produce v_permlane16_swap.
# - _llvm.inline_asm: the ScaleB loads (see load_scale_b; rocdl.s_buffer_load
#   adds an s_waitcnt vmcnt(0) before each), the K=256 loop bound, the
#   accumulator zeros (see _zero_frag) and the 4 KiB code alignment (FlyDSL
#   sets no function alignment).


def _buffer_resource(ptr, num_records_bytes):
    return rocdl.get_buffer_rsrc(
        rocdl.make_buffer_ptr(ptr, num_records_bytes=num_records_bytes)
    )


def _lds_byte_ptr(ptr, byte_offset):
    return fx.to_llvm_ptr(
        fx.add_offset(fx.recast_iter(fx.Uint8, ptr), fx.make_int_tuple(byte_offset))
    )


def compile_gemm_fp8_8wave(N, K, preshuffle_b=False, plan=FULL_TILE):
    """Compile the half-M single-FIFO blockscale kernel with raw A/B DMA.

    Scalar B scales, one-phase-ahead B_l reads, and four scalar FMAs per new
    MFMA retain the validated split pipeline. There are no s_setprio changes.
    preshuffle_b uses the FP8 (16, 16) weight shuffle, without gate/up interleave.
    Its coalesced raw B DMA retains the plain path's load count and scheduling.
    B scales use scalar buffer loads directly, without LDS staging.

    plan.live_rows (m_live): tile rows that can hold output, 256 or, for one M
    tile (M <= m_live), 32, 64 or 128. The phases of rows past it keep their
    loads, waits and barriers but issue no MFMA, FMA or A / ScaleA LDS read.
    """
    m_live = plan.live_rows
    if (plan.tile_m, plan.tile_n) != (TILE_M, TILE_N) or m_live not in (
        32,
        64,
        128,
        TILE_M,
    ):
        raise ValueError(f"FlyDSL blockscale tile kernel has no variant {plan}")
    assert (TILE_M, TILE_N, TILE_K) == (256, 256, 128)
    if preshuffle_b:
        assert N % 16 == 0 and K % 256 == 0
    BLOCK_M = TILE_M // 2
    BLOCK_N = TILE_N // 2
    BLOCK_K = TILE_K
    # BLOCK_M is split into two halves to reduce A VGPRs.
    M_SLICES = 2
    PHASE_M_REP = BLOCK_M // 32 // M_SLICES
    # Tile row = half * 128 + m_slice * 64 + m0 * 32 + wave_m * 16 + lane % 16.
    # With m_live <= 128 the bottom half (BL, BR phases) is padding, with
    # m_live <= 64 also M slice 1, with m_live <= 32 also m0 = 1.
    HALF_M = m_live <= BLOCK_M
    SLICES_LIVE = 1 if m_live <= BLOCK_M // M_SLICES else M_SLICES
    M0_LIVE = 1 if m_live <= 32 else PHASE_M_REP
    # The live-rows bodies issue some k+2 DMAs a phase earlier: with no
    # bottom-half reads, their WAR guards are met after TL s0.
    EARLY_DMA = HALF_M
    assert N % 8 == 0
    # Only descriptor-relative WG spans, including speculative prefetches,
    # must fit signed i32. Whole matrices may extend past 4 GiB.
    assert TILE_M * K + 2 * TILE_K < 2**31
    assert TILE_N * K + 2 * TILE_K * (16 if preshuffle_b else 1) < 2**31
    assert TILE_M * N * 2 < 2**31
    element_type = fx.Float8E4M3FN
    elements_per_128b = 16  # 128bit / fp8(8bit)
    scaleA_stride = K // 128
    scaleB_rows = TILE_N // 128
    scaleB_elems = scaleB_rows * scaleA_stride

    # Block ids are non-negative: unsigned math turns every division by a
    # constant into shifts or one multiply, with no sign fix-ups.
    @flyc.jit
    def get_pids_950(pid, M, GRID_MN, NUM_XCDS, GROUP_SIZE_M):
        pid = fx.Uint32(pid)
        M = fx.Uint32(M)
        GRID_MN = fx.Uint32(GRID_MN)
        num_pid_m = (M + TILE_M - 1) // TILE_M
        num_pid_n = ceildiv(N, TILE_N)
        if const_expr(NUM_XCDS != 1):
            pids_per_xcd = (GRID_MN + NUM_XCDS - 1) // NUM_XCDS
            tall_xcds = GRID_MN % NUM_XCDS
            tall_xcds = (tall_xcds == 0).select(NUM_XCDS, tall_xcds)
            xcd = pid % NUM_XCDS
            local_pid = pid // NUM_XCDS
            # A select, not a branch: a branch splits the entry block, so the
            # pointer kernarg loads wait behind the M load this remap needs.
            # The short XCDs' ids shift down by xcd - tall_xcds; an unsigned
            # max keeps it one SALU op rather than a VALU borrow and readback.
            pid = (
                xcd * pids_per_xcd
                + local_pid
                - ((xcd > tall_xcds).select(xcd, tall_xcds) - tall_xcds)
            )
        if const_expr(GROUP_SIZE_M == 1):
            pid_m = pid // num_pid_n
            pid_n = pid % num_pid_n
        else:
            num_pid_in_group = GROUP_SIZE_M * num_pid_n
            group_id = pid // num_pid_in_group
            first_pid_m = group_id * GROUP_SIZE_M
            remaining_pid_m = num_pid_m - first_pid_m
            in_group = pid - group_id * num_pid_in_group
            # The last group may be shorter: divide by every constant height it
            # can have and select, instead of one runtime division.
            pid_m_off = in_group % GROUP_SIZE_M
            pid_n = in_group // GROUP_SIZE_M
            for d in range_constexpr(1, GROUP_SIZE_M):
                short = remaining_pid_m == d
                pid_m_off = short.select(in_group % d, pid_m_off)
                pid_n = short.select(in_group // d, pid_n)
            pid_m = first_pid_m + pid_m_off
        return fx.Int32(pid_m), fx.Int32(pid_n)

    @flyc.jit
    def xcd_remap(pid, GRID, NUM_XCDS):
        # Deals contiguous id runs to each XCD (block id % NUM_XCDS), as
        # get_pids_950 does.
        pid = fx.Uint32(pid)
        GRID = fx.Uint32(GRID)
        pids_per_xcd = (GRID + NUM_XCDS - 1) // NUM_XCDS
        tall_xcds = GRID % NUM_XCDS
        tall_xcds = (tall_xcds == 0).select(NUM_XCDS, tall_xcds)
        xcd = pid % NUM_XCDS
        local_pid = pid // NUM_XCDS
        return fx.Int32(
            xcd * pids_per_xcd
            + local_pid
            - ((xcd > tall_xcds).select(xcd, tall_xcds) - tall_xcds)
        )

    # M rows per pid group. Row order at K=256 beat groups of 2 and 4. Up to
    # K=2048 groups of 2: 16384x7168x2048 gained 1.4% over 4 (8: 0.966x).
    # Groups of 4 above (K=6144).
    group_m = 1 if K == 2 * TILE_K else (2 if K <= 2048 else 4)

    # Pad each eight rows by 16 bytes and each sixteen rows by another 32.
    A_GROUP = 8 * BLOCK_K + 16
    a_lds_elems = (BLOCK_M // 16) * (2 * A_GROUP + 32)

    # The epilogue stages the 16-bit C tile with a 16-byte row pad, which
    # spreads a column of 16-byte lane stores across the LDS banks.
    c_stage_pitch_bytes = TILE_N * 2 + 16
    # Once the K loop is done, each A/B tile holds 32 rows of the C tile.
    # A union per tile, rather than one over all eight, keeps each tile its
    # own LDS object, so LLVM can still tell DMA writes from LDS reads.
    C_ROWS_PER_TILE = 32
    assert 8 * C_ROWS_PER_TILE == TILE_M
    assert C_ROWS_PER_TILE * c_stage_pitch_bytes <= a_lds_elems

    @fx.union
    class TileOrCRows:
        tile: fx.Array[Float8E4M3FN, a_lds_elems, 16]
        c_rows: fx.Array[fx.Uint8, C_ROWS_PER_TILE * c_stage_pitch_bytes, 16]

    # A/B ping-pong tiles use 132 KiB; ScaleA uses another 4 KiB.
    # ScaleB is wave-uniform and stays on the scalar global-memory path.
    @fx.struct
    class LDS:
        a_t0: TileOrCRows
        a_b0: TileOrCRows
        a_t1: TileOrCRows
        a_b1: TileOrCRows
        b_l0: TileOrCRows
        b_l1: TileOrCRows
        b_r0: TileOrCRows
        b_r1: TileOrCRows
        # scale a ping-pong LDS
        scale_a0: fx.Array[Float32, 512, 4]
        scale_a1: fx.Array[Float32, 512, 4]

    @flyc.kernel(known_block_size=[512, 1, 1])
    def gemm_kernel(
        argA: fx.Pointer,
        argB: fx.Pointer,
        argC: fx.Pointer,
        argScaleA: fx.Pointer,
        argScaleB: fx.Pointer,
        M: fx.Int32,
    ):
        rocdl.sched_barrier(0)
        tid = fx.thread_idx.x
        wave_id = tid // 64
        # Lane offsets of the A/B DMAs, computed at entry under the pid math
        # rather than between the descriptors and the first DMA.
        _elem_bytes = element_type.width // 8  # fp8 = 1
        # Per-wave LDS base in the dual-padding layout; readfirstlane is called once.
        _a_wave_off_elems = wave_id % 2 * (8 * BLOCK_K + 16) + wave_id // 2 * (
            2 * (8 * BLOCK_K + 16) + 32
        )
        _a_wave_off_bytes = rocdl.readfirstlane(
            T.i32, (_a_wave_off_elems * _elem_bytes).ir_value()
        )
        # Per-thread (row, k) source mapping: lane row tid // 8, K chunk tid % 8.
        a_lane_row = tid // 8
        a_lane_k = tid % 8 * elements_per_128b
        # Each group of 8 lanes copies one row per load (16 FP8 elements per lane).
        # 8 lane-rows per wave would divide BM/BN into 8 groups. each group is 16m/16n(16 contineous rows/columns).
        # 2 contineous lane-rows would have load A/B with stride of 16m/16n.
        a_local_row = a_lane_row % 8 * (BLOCK_M // 8) + a_lane_row // 8
        lane_src_offset = (a_local_row * K + a_lane_k) * _elem_bytes
        slice_chunk_src_offsets = [
            [
                lane_src_offset + (half * BLOCK_M + chunk * 8) * K * _elem_bytes
                for chunk in range_constexpr(BLOCK_M // 64)
            ]
            for half in range_constexpr(2)
        ]
        if const_expr(preshuffle_b):
            # Each wave copies a contiguous 16x64-byte block; two instructions
            # per quadrant retain the existing pipeline's vmcnt accounting.
            # [N//16, K//128, 4k2, 2k1, 16n0, 16k0] view as [N//16, K//128, 2k3, 2k2, 2k1, 16n0, 16k0]
            # [2k2, 2k1, 16n0, 16k0] is tile for one  DWORDx4 copy per wave.
            # Global offset(n,k) = (n//16)*16*K + (k//16)*256
            #                       + (n%16)*16 + k%16.
            src_voffset = (
                (wave_id // 2) * 16 * K + (wave_id % 2) * 1024 + (tid % 64) * 16
            )
            preshuffle_slice_chunk_src_offsets = [
                [
                    src_voffset + (quadrant * BLOCK_N + chunk * 64) * K
                    for chunk in range_constexpr(2)
                ]
                for quadrant in range_constexpr(2)
            ]
            lds_wave_offset = rocdl.readfirstlane(T.i32, (wave_id * 1024).ir_value())
        rocdl.sched_barrier(0)
        # Match launch grid; the restricted target prevents OCKL inlining.
        # The live-rows bodies launch only for M <= m_live: one M tile, so every
        # block id is an N tile and the grid is known at compile time. Their pid
        # math (XCD remap by constants, no M, no groups) gives get_pids_950's
        # mapping in a handful of SALU on the path to the first DMA.
        if const_expr(HALF_M):
            grid_mn = ceildiv(N, TILE_N)
            bid_x, bid_y = fx.Int32(0), xcd_remap(fx.block_idx.x, grid_mn, 8)
        else:
            grid_mn = fx.Int32(
                (fx.Uint32(M) + (TILE_M - 1)) // TILE_M * ceildiv(N, TILE_N)
            )
            bid_x, bid_y = get_pids_950(fx.block_idx.x, M, grid_mn, 8, group_m)

        # One M tile: block ids and descriptor offsets are non-negative, so they
        # widen with a zero extension (no s_ashr_i32 per 64-bit offset).
        def _i64(v):
            return fx.Int64(fx.Uint32(v)) if const_expr(HALF_M) else fx.Int64(v)

        # Rebase global pointers in i64 before building buffer descriptors.
        # All DMA/store offsets below are local to this WG; physical row
        # strides and the ScaleA/ScaleB descriptors remain unchanged.
        a_iter = fx.add_offset(
            fx.recast_iter(element_type, argA),
            _i64(bid_x) * TILE_M * K,
        )
        b_iter = fx.add_offset(
            fx.recast_iter(element_type, argB),
            _i64(bid_y) * TILE_N * K,
        )
        c_iter = fx.add_offset(
            argC,
            _i64(bid_x) * TILE_M * N + _i64(bid_y) * TILE_N,
        )
        a_rows_left = M - bid_x * TILE_M
        b_rows_left = N - bid_y * TILE_N
        a_rows = (a_rows_left < TILE_M).select(a_rows_left, TILE_M)
        b_rows = (b_rows_left < TILE_N).select(b_rows_left, TILE_N)
        C_2d = fx.make_view(c_iter, fx.make_layout((TILE_M, TILE_N), (N, 1)))

        a_num_bytes = a_rows * K

        # KROT_X (N <= 128, K >= 1024): every WG streams its own A rows past
        # the one L2-resident 128-row B panel. Each XCD (block id % 8) walks
        # the K tiles rotated by 1/8 of them, so concurrent requests fall on
        # eight K offsets instead of one, while the WGs of an XCD still share
        # B in lockstep. 131072x128x1024: ps 1.037x, plain 1.005x.
        num_k_tiles = K // TILE_K
        KROT_X = not HALF_M and N <= BLOCK_N and K >= 1024 and num_k_tiles % 8 == 0
        # KROT (one M tile, plain B): B is streamed once, and every WG would
        # read the same K offset of its B rows (row pitch K bytes) at the same
        # time. Each WG walks the K tiles rotated by its N tile instead, so the
        # concurrent requests spread over the K columns. Plain B 1.10-1.12x at
        # 128x28672x4096; preshuffled B (16-row blocks, contiguous per WG)
        # measured 0.84x with it.
        KROT = HALF_M and not preshuffle_b
        if const_expr(KROT):
            k_rot = fx.Int32(fx.Uint32(bid_y) % num_k_tiles)
        if const_expr(KROT_X):
            k_rot = fx.Int32(fx.Uint32(fx.block_idx.x) % 8 * (num_k_tiles // 8))

        def kmap(ki):
            """The K tile read at step ki. Steps past K keep their index."""
            if const_expr(not (KROT or KROT_X)):
                return ki
            ki = fx.Int32(ki)
            r = ki + k_rot
            r = (r >= num_k_tiles).select(r - num_k_tiles, r)
            return (ki < num_k_tiles).select(r, ki)

        b_num_bytes = b_rows * K

        def dma_resource(src_iter, num_bytes, byte_offset, k_end=None):
            base = fx.add_offset(fx.recast_iter(fx.Uint8, src_iter), _i64(byte_offset))
            # Keep the original end address, including empty tail halves.
            remaining = num_bytes - byte_offset
            remaining = (remaining > 0).select(remaining, fx.Int32(0))
            if const_expr(k_end is not None and (K <= 2048 or HALF_M)):
                # The last trip's A/B prefetch past K reads nothing: a zero-size
                # descriptor, same vmcnt. One M tile gains at every K
                # (128x28672x4096 +1-2%); full tiles at K >= 4096 measured
                # neutral to -1%.
                remaining = (byte_offset < k_end).select(remaining, fx.Int32(0))
            return rocdl.get_buffer_rsrc(
                rocdl.make_buffer_ptr(base, num_records_bytes=remaining)
            )

        # Include row-stride gaps, but stop at the last valid row/column.
        C = rocdl.make_buffer_tensor(
            C_2d, num_records_bytes=((a_rows - 1) * N + b_rows) * 2
        )

        ### all needed copy atom
        buffer_copy_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), element_type)
        lds_copy_atom = fx.make_copy_atom(fx.UniversalCopy128b(), element_type)

        ### Allocate LDS.
        lds_storage = fx.SharedAllocator().allocate(LDS)
        lds_tiles = [
            lds_storage.a_t0,
            lds_storage.a_b0,
            lds_storage.a_t1,
            lds_storage.a_b1,
            lds_storage.b_l0,
            lds_storage.b_l1,
            lds_storage.b_r0,
            lds_storage.b_r1,
        ]
        a_t_ptrs = [lds_tiles[0].tile.peek().ptr, lds_tiles[2].tile.peek().ptr]
        a_b_ptrs = [lds_tiles[1].tile.peek().ptr, lds_tiles[3].tile.peek().ptr]
        b_l_ptrs = [lds_tiles[4].tile.peek().ptr, lds_tiles[5].tile.peek().ptr]
        b_r_ptrs = [lds_tiles[6].tile.peek().ptr, lds_tiles[7].tile.peek().ptr]
        # C rows [32 * i, 32 * i + 32) are staged in lds_tiles[i].
        c_rows_ptrs = [t.c_rows.peek().ptr for t in lds_tiles]
        if const_expr(HALF_M and N <= BLOCK_N):
            # Only A_t and B_l are DMA targets, and at most 128 C rows are
            # staged: staging them there too leaves A_b and B_r unallocated
            # (about 70 KB of LDS, two WGs per CU).
            c_rows_ptrs = [c_rows_ptrs[i] for i in (0, 2, 4, 5, 1, 3, 6, 7)]
        scale_a_lds_ptrs = [
            lds_storage.scale_a0.peek().ptr,
            lds_storage.scale_a1.peek().ptr,
        ]

        # ScaleB still needs a global descriptor for the two scalar K-tile loads.
        scaleB_rsrc = _buffer_resource(
            argScaleB,
            num_records_bytes=ceildiv(N, 128) * scaleA_stride * 4,
        )

        ### read LDS layout and write LDS layout. AC copy tile
        ### LDS using dual padding to avoid swizzle. each 8 rows padded 16 elements and each 16 rows padded another 32 elements.
        _wr = fx.make_layout(
            ((8, 2, BLOCK_M // 16), BLOCK_K),
            ((BLOCK_K, 8 * BLOCK_K + 16, 2 * (8 * BLOCK_K + 16) + 32), 1),
        )
        _rd = fx.make_layout(
            ((2, BLOCK_M // 16, 8), (32, BLOCK_K // 32)),
            ((8 * BLOCK_K + 16, 2 * (8 * BLOCK_K + 16) + 32, BLOCK_K), (1, 32)),
        )
        ### LDS A write layout and read layout.
        ldsA_t_wr = [fx.make_view(a_t_ptrs[0], _wr), fx.make_view(a_t_ptrs[1], _wr)]
        ldsA_b_wr = [fx.make_view(a_b_ptrs[0], _wr), fx.make_view(a_b_ptrs[1], _wr)]
        ldsA_t_rd = [fx.make_view(a_t_ptrs[0], _rd), fx.make_view(a_t_ptrs[1], _rd)]
        ldsA_b_rd = [fx.make_view(a_b_ptrs[0], _rd), fx.make_view(a_b_ptrs[1], _rd)]
        ### LDS B would have different read layout when preshuffled.
        ### LDS B write layout is not useless when preshuffled.
        if const_expr(preshuffle_b):
            # [N, K] weight is preshuffled to [N//16, K//128, 4k2, 2k1, 16n0, 16k0] layout
            # in LDS[128n, 128k] is preshuffled to [8n1, 4k2, 2k1, 16n0, 16k0] layout
            # k_perm still assigns each MFMA lane the same contiguous 32 K values.
            _b_rd = fx.make_layout(
                ((16, BLOCK_N // 16), (16, BLOCK_K // 16)),
                ((16, BLOCK_K * 16), (1, 256)),
            )
        else:
            _b_rd = _rd
        ldsB_l_wr = [fx.make_view(b_l_ptrs[0], _wr), fx.make_view(b_l_ptrs[1], _wr)]
        ldsB_r_wr = [fx.make_view(b_r_ptrs[0], _wr), fx.make_view(b_r_ptrs[1], _wr)]
        ldsB_l_rd = [
            fx.make_view(b_l_ptrs[0], _b_rd),
            fx.make_view(b_l_ptrs[1], _b_rd),
        ]
        ldsB_r_rd = [
            fx.make_view(b_r_ptrs[0], _b_rd),
            fx.make_view(b_r_ptrs[1], _b_rd),
        ]

        # MMA computes transposed C: B is operand A, A is operand B.
        # The (4,2) MMA wave grid therefore partitions four N and two M groups.
        mma_atom = fx.make_mma_atom(
            fx.rocdl.cdna4.MFMA_Scale(16, 16, 128, element_type)
        )
        mma_atom = fx.atom_set_value(mma_atom, "scale_a", fx.Int32(0))
        mma_atom = fx.atom_set_value(mma_atom, "scale_b", fx.Int32(0))
        ### Scaled-MFMA specification: k_perm = fx.make_layout(((16, 2), 4), ((1, 64), 16)).
        ### Each lane processes 32 K elements in two contiguous 16-element segments.
        ### Here each lane instead processes 32 consecutive K elements. Applying the
        ### same permutation to A and B preserves the result despite the different mapping.
        ### The specification decomposes A as: A [16m, 128k] -> [16m, [2k2, 4k1, 16k0]].
        ### The current mapping is equivalent to decomposing and then permuting A:
        ### A.view(16, 2, 4, 16).permute(0, 2, 1, 3).contineous().view(16,128)
        ### A*B = A.view(16, 2, 4, 16).permute(0, 2, 1, 3).contineous().view(16,128) * B.view(16, 2, 4, 16).permute(0, 2, 1, 3).contineous().view(16,128)
        k_perm = fx.make_layout((32, 4), (1, 32))
        # 8waves: 4 waves on MMA 'logical M' dimension(operand A) and 2 waves  on MMA 'logical N' dimension(operand B)
        tiled_mma = fx.make_tiled_mma(
            mma_atom, fx.make_layout((4, 2, 1), (1, 4, 0)), (None, None, k_perm)
        )
        # 8waves: tensor A is the MFMA operand B, tensor B is the MFMA operand A.
        # physical A is operand B and physical B is operand A.
        # In physical world, 2 waves on real M(logical N) dimension and 4 waves on real N(logical M) dimension.
        copy_a = fx.make_tiled_copy_B(lds_copy_atom, tiled_mma).get_slice(tid)
        copy_b = fx.make_tiled_copy_A(lds_copy_atom, tiled_mma).get_slice(tid)
        s2r_src0_B_l = copy_b.partition_S(ldsB_l_rd[0])
        s2r_src0_B_r = copy_b.partition_S(ldsB_r_rd[0])
        s2r_src1_B_l = copy_b.partition_S(ldsB_l_rd[1])
        s2r_src1_B_r = copy_b.partition_S(ldsB_r_rd[1])

        thr_mma = tiled_mma.thr_slice(tid)

        def _a_m_slice_view(src, m_slice):
            return fx.flat_divide(src, (BLOCK_M // M_SLICES, BLOCK_K))[
                None, None, m_slice, 0
            ]

        # Both M slices reuse 16 A dwords per lane. The WG and full C
        # fragments stay 256x256.
        frag_A_t = thr_mma.make_fragment_B(_a_m_slice_view(ldsA_t_rd[0], 0))
        frag_B_l = thr_mma.make_fragment_A(ldsB_l_rd[0])
        frag_B_r = thr_mma.make_fragment_A(ldsB_r_rd[0])

        dest_frag_A_t = copy_a.retile(frag_A_t)
        dest_frag_B_l = copy_b.retile(frag_B_l)
        dest_frag_B_r = copy_b.retile(frag_B_r)

        # Four full accumulators survive both M slices; only the partial FIFO shrinks.
        bC_tl = fx.flat_divide(C, (BLOCK_M, BLOCK_N))[None, None, 0, 0]
        bC_tl = fx.composition(
            bC_tl, fx.make_ordered_layout((BLOCK_N, BLOCK_M), (1, 0))
        )

        frag_C_tl = thr_mma.make_fragment_C(bC_tl)
        frag_C_tr = thr_mma.make_fragment_C(bC_tl)
        frag_C_bl = thr_mma.make_fragment_C(bC_tl)
        frag_C_br = thr_mma.make_fragment_C(bC_tl)
        # frag_P VGPRs is half of frag_C_tl VGPRs.
        c_slice = fx.flat_divide(bC_tl, (BLOCK_N, BLOCK_M // M_SLICES))[
            None, None, 0, 0
        ]
        frag_P = thr_mma.make_fragment_C(c_slice)  # One 16-f32 FIFO.

        N_REP = BLOCK_N // 64
        ### Ascale layout: groups = K //128, [groups, M//256, 256m]
        ### Each K iteration needs 256 scales for its 256 rows (A top + A bottom).
        ### Each lane loads one dword. The 512 lanes load two copies of the same
        ### 256 A scales, so there are only 256 distinct scale values.
        scaleA_iter = argScaleA
        scaleA_num_bytes = M * scaleA_stride * 4
        lane_id = tid % 64
        wave_m = wave_id // 4
        scale_a_lds = [
            fx.make_view(scale_a_lds_ptrs[0], fx.make_layout(512, 1)),
            fx.make_view(scale_a_lds_ptrs[1], fx.make_layout(512, 1)),
        ]
        scale_lds_copy_atom = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32)
        scale_wave_dst_offset = rocdl.readfirstlane(T.i32, (tid * 4).ir_value())

        def _scale_dst_ptr(root_view, byte_offset):
            return _lds_byte_ptr(fx.get_iter(root_view), byte_offset)

        # FULL_SA (K > 256): ScaleA in fragment order. Slot
        # j = s * 128 + (wave_m * 16 + lane % 16) * 4 + b * 2 + m0 holds tile row
        # b * 128 + s * 64 + m0 * 32 + wave_m * 16 + lane % 16, so one
        # ds_read_b128 per M slice s gives a lane its four scales (top/bottom
        # half x m0) instead of two ds_read2_b32. K=256 (one trip, bound by the
        # prologue and epilogue) measured ~1% slower with it. The N <= 128
        # body keeps the ds_read2_b32 path: without TR / BR phases it has no
        # DMA-only interval for M slice 1's read.
        FULL_SA = not HALF_M and K > 2 * TILE_K and N > BLOCK_N
        if const_expr(FULL_SA):
            sa_j = tid % TILE_M
            scale_row = (
                (sa_j % 4) // 2 * BLOCK_M
                + sa_j // 128 * (BLOCK_M // M_SLICES)
                + sa_j % 2 * 32
                + (sa_j // 4) % 32
            )
        else:
            scale_row = tid % TILE_M
        scale_lane_src_offset = scale_row * 4
        scale_src_tile_base = bid_x * TILE_M * 4

        def async_copy_scale_a(lds_idx, ki):
            scale_dst = _scale_dst_ptr(scale_a_lds[lds_idx], scale_wave_dst_offset)
            rsrc = dma_resource(
                scaleA_iter, scaleA_num_bytes, scale_src_tile_base + kmap(ki) * M * 4
            )
            rocdl.raw_ptr_buffer_load_lds(
                rsrc,
                scale_dst,
                fx.Int32(4),
                scale_lane_src_offset,
                fx.Int32(0),
                fx.Int32(0),
                fx.Int32(0),
            )

        # ScaleB uses inline s_buffer_load_dword: this LLVM's
        # SITargetLowering::lowerSBuffer() drops the MachineMemOperand, so
        # LLVM cannot tell which buffer the load reads and adds waitcnts that
        # cost a lot of performance. Upstream llvm.amdgcn.ptr.s.buffer.load
        # fixes this.
        def load_scale_b(ki, left_only=False):
            addr = (bid_y * scaleB_elems + kmap(ki)) * 4
            if const_expr(left_only):
                # The half-N body loads only the left scale. Loading both and
                # leaving one unused lets LLVM reuse its SGPR while the load is
                # still in flight.
                left = fx.Float32(
                    _llvm.inline_asm(
                        T.f32,
                        [scaleB_rsrc, addr.ir_value()],
                        "s_buffer_load_dword $0, $1, $2",
                        "=&s,s,s,~{memory}",
                        has_side_effects=True,
                    )
                )
                return Vec.from_elements([left, left], fx.Float32)
            result_type = ir.Type.parse("!llvm.struct<(f32, f32)>")
            result = _llvm.inline_asm(
                result_type,
                [
                    scaleB_rsrc,
                    addr.ir_value(),
                    (addr + scaleA_stride * 4).ir_value(),
                ],
                "s_buffer_load_dword $0, $2, $3\n" "s_buffer_load_dword $1, $2, $4",
                "=&s,=&s,s,s,s,~{memory}",
                has_side_effects=True,
            )
            return Vec.from_elements(
                [
                    fx.Float32(_llvm.extractvalue(T.f32, result, [0])),
                    fx.Float32(_llvm.extractvalue(T.f32, result, [1])),
                ],
                fx.Float32,
            )

        # LDS read sources built in the prologue, under the first DMAs' latency,
        # instead of after the last prologue barrier on the path into the loop.
        _scale_src_cache = {}
        _at_src_cache = {}

        def scale_a_src(buf, bottom, m_slice, m0):
            scale_offset = (
                wave_m * TILE_M
                + bottom * BLOCK_M
                + wave_m * 16
                + lane_id % 16
                + (m_slice * PHASE_M_REP + m0) * 32
            )
            return fx.make_view(
                fx.add_offset(scale_a_lds_ptrs[buf], scale_offset),
                fx.make_layout(1, 1),
            )

        def lds_rd_scale_a(buf, bottom, m_slice=0):
            scales = []
            for m0 in range_constexpr(M0_LIVE):
                scale_src = _scale_src_cache.get((buf, bottom, m_slice, m0))
                if const_expr(scale_src is None):
                    scale_src = scale_a_src(buf, bottom, m_slice, m0)
                scale_frag = fx.make_fragment_like(scale_src)
                fx.copy(scale_lds_copy_atom, scale_src, scale_frag)
                scales.append(Vec(scale_frag.load())[0])
            return Vec.from_elements(scales, fx.Float32)

        scale128_copy_atom = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float32)

        def lds_rd_scale_a4(buf, m_slice):
            """FULL_SA: M slice m_slice's [top m0=0, top m0=1, bottom m0=0, bottom m0=1]."""
            scale_src = fx.make_view(
                fx.add_offset(
                    scale_a_lds_ptrs[buf],
                    wave_m * TILE_M
                    + m_slice * BLOCK_M
                    + (wave_m * 16 + lane_id % 16) * 4,
                ),
                fx.make_layout(4, 1),
            )
            scale_frag = fx.make_fragment_like(scale_src)
            fx.copy(scale128_copy_atom, scale_src, scale_frag)
            return Vec(scale_frag.load())

        def sa_half(sa4, bottom):
            return Vec.from_elements([sa4[2 * bottom], sa4[2 * bottom + 1]], fx.Float32)

        def do_gemm(
            frag_C,
            frag_B,
            frag_A,
            dq_scale_a,
            dq_scale_b,
            dq_m_slice,
            n_live,
        ):
            # n_live: the 64-column repeats holding live C columns (N_REP, or 1
            # on the TAIL_NQ body).
            # Half-M pipeline: M_SLICES=2, PHASE_M_REP=2, N_REP=2.
            # Per-lane fragment shapes for the 256x256x128 WG:
            #   frag_A [Kval, Mrep, Krep]: (32,2,1) fp8 -> 16 dwords
            #   frag_B [Kval, Nrep, Krep]: (32,2,1) fp8 -> 16 dwords
            #   frag_C [Cval, Nrep, Mrep]: (4,2,4) f32  -> 32 dwords/quadrant
            #   frag_P [Cval, Nrep, Mrep]: (4,2,2) f32  -> 16 dwords
            # These are logical register equivalents per fragment, not
            # additive physical VGPR allocations. A storage is reused across
            # M slices; both B fragments and all four C quadrants stay live.
            # One P FIFO is reused across slices/quadrants. dq_scale_a has
            # two f32 values; dq_scale_b is one wave-uniform scalar.

            # frag_P holds the previous phase's unscaled K128 dot product.
            # dq_scale_a/b and dq_m_slice describe that partial, not the current A/B.
            # Retire it into frag_C with FP32 FMA before reusing frag_P for the
            # current phase's MFMA, which starts from a zero accumulator.

            # Compiler-only sched_barrier fences preserve 4 scalar FMAs ->
            # 1 MFMA; the launch's -packed-fp32-ops disables FP32 packing.
            # This compute block uses fx.fma and the MFMA intrinsic, not
            # inline asm/early-clobber constraints. WG sync stays in the caller.

            # Hide the v_fmac_f32_e32 with mfma
            # v_mul_f32_e32 v18, s49, v18
            # v_fmac_f32_e32 v28, v14, v18
            # v_fmac_f32_e32 v29, v15, v18
            # v_fmac_f32_e32 v30, v16, v18
            # v_fmac_f32_e32 v31, v17, v18
            # v_mfma_f32_16x16x128_f8f6f4 v[14:17], v[168:175], v[194:201], 0....
            for m0 in range_constexpr(M0_LIVE):
                dq_scale = Vec(dq_scale_a)[m0] * dq_scale_b
                rocdl.sched_barrier(0)
                for n0 in range_constexpr(n_live):
                    sub_frag_C = frag_C[None, n0, dq_m_slice * PHASE_M_REP + m0]
                    sub_frag_P = frag_P[None, n0, m0]
                    partial = Vec(sub_frag_P.load())
                    accum = Vec(sub_frag_C.load())
                    values = []
                    for elem in range_constexpr(4):
                        values.append(fx.fma(partial[elem], dq_scale, accum[elem]))
                    sub_frag_C.store(Vec.from_elements(values, fx.Float32))
                    rocdl.sched_barrier(0)
                    sub_frag_P.store(
                        rocdl.mfma_scale_f32_16x16x128_f8f6f4(
                            T.vec(4, T.f32),
                            [
                                Vec(frag_B[None, n0, 0].load()).bitcast(fx.Int32),
                                Vec(frag_A[None, m0, 0].load()).bitcast(fx.Int32),
                                Vec.filled(4, 0.0, fx.Float32),
                                0,
                                0,
                                0,
                                fx.Int32(0),
                                0,
                                fx.Int32(0),
                            ],
                        )
                    )
                    rocdl.sched_barrier(0)

        num_tiles = K // BLOCK_K
        assert num_tiles % 2 == 0

        def _body(HALF_N, N_LIVE):
            """Prologue, K loop and epilogue of one WG.

            HALF_N: the half-N body (no B_r DMAs, no TR / BR phases).
            N_LIVE: the 64-column repeats holding live C columns.
            """
            # Each body fills these in its own prologue: a TAIL_HN kernel
            # traces two bodies in the two regions of one branch.
            _at_src_cache.clear()
            _scale_src_cache.clear()

            def begin_compute_phase():
                rocdl.sched_barrier(0)
                rocdl.s_waitcnt(lgkmcnt=0)
                rocdl.s_barrier()
                rocdl.sched_barrier(0)

            def end_compute_phase():
                rocdl.sched_barrier(0)
                rocdl.s_barrier()
                rocdl.sched_barrier(0)

            def compute_phase(
                live, pend, frag_C, frag_B, scale_a, scale_b, m_slice, sync=False
            ):
                """One DOT phase between its two barriers.

                pend = (C quadrant, M slice, ScaleA, ScaleB) of the partial in
                frag_P. A live phase retires it, then leaves its own partial
                (frag_C, m_slice, scale_a, scale_b) pending. A dead one (padding
                rows) computes nothing and drops its barriers, unless sync: BL
                s1's pair orders every wave's vmcnt wait before the next B_l,
                A_t and ScaleA reads. Every other LDS hand-off keeps a live
                phase's barrier pair between it and the access it guards (the
                two wave groups run one barrier apart).
                """
                if const_expr(live or sync):
                    begin_compute_phase()
                    if const_expr(live):
                        do_gemm(
                            pend[0], frag_B, frag_A_t, pend[2], pend[3], pend[1], N_LIVE
                        )
                        pend = (frag_C, m_slice, scale_a, scale_b)
                    end_compute_phase()
                return pend

            _s2r_Bl = [s2r_src0_B_l, s2r_src1_B_l]
            _s2r_Br = [s2r_src0_B_r, s2r_src1_B_r]

            def lds_rd_At(lds_idx, m_slice=0):
                src = _at_src_cache.get((lds_idx, m_slice))
                if const_expr(src is None):
                    src = copy_a.partition_S(
                        _a_m_slice_view(ldsA_t_rd[lds_idx], m_slice)
                    )
                fx.copy(lds_copy_atom, src, dest_frag_A_t)

            def lds_rd_Ab(lds_idx, m_slice=0):
                src = copy_a.partition_S(_a_m_slice_view(ldsA_b_rd[lds_idx], m_slice))
                fx.copy(lds_copy_atom, src, dest_frag_A_t)

            def lds_rd_Bl(lds_idx):
                fx.copy(lds_copy_atom, _s2r_Bl[lds_idx], dest_frag_B_l, pred=None)

            def lds_rd_Br(lds_idx):
                fx.copy(lds_copy_atom, _s2r_Br[lds_idx], dest_frag_B_r, pred=None)

            # Scalar LDS bases plus static chunk offsets avoid per-load address
            # VGPRs. A and unshuffled B share the grouped-row / dual-padding map.

            def dma_dst_ptr(root_view, byte_offset):
                # Keep a typed byte pointer until the final raw-DMA boundary,
                # so subsequent static chunk offsets stay byte-addressed.
                return fx.add_offset(
                    fx.recast_iter(fx.Uint8, fx.get_iter(root_view)),
                    fx.make_int_tuple(byte_offset),
                )

            # Global-to-LDS TV layout: 512 threads = 64 rows x 8 K groups; 1x16 FP8 per thread.
            _g2s_tile, _g2s_tv = fx.make_layout_tv(
                fx.make_layout((8 * 8, 8), (8, 1)),
                fx.make_layout((1, elements_per_128b), (1, 1)),
            )
            _copy_g2s = fx.make_tiled_copy(
                buffer_copy_atom, _g2s_tv, _g2s_tile
            ).get_slice(tid)
            _dst_stride = _copy_g2s.partition_D(ldsA_t_wr[0]).stride[1].to_py_value()

            _b_wave_off_bytes = (
                _a_wave_off_bytes  # Unshuffled B uses the same layout as A.
            )

            dma_aT_dst = [
                dma_dst_ptr(ldsA_t_wr[0], _a_wave_off_bytes),
                dma_dst_ptr(ldsA_t_wr[1], _a_wave_off_bytes),
            ]
            dma_aB_dst = [
                dma_dst_ptr(ldsA_b_wr[0], _a_wave_off_bytes),
                dma_dst_ptr(ldsA_b_wr[1], _a_wave_off_bytes),
            ]
            dma_bL_dst = [
                dma_dst_ptr(ldsB_l_wr[0], _b_wave_off_bytes),
                dma_dst_ptr(ldsB_l_wr[1], _b_wave_off_bytes),
            ]
            dma_bR_dst = [
                dma_dst_ptr(ldsB_r_wr[0], _b_wave_off_bytes),
                dma_dst_ptr(ldsB_r_wr[1], _b_wave_off_bytes),
            ]

            def a_dma_rsrc(ki):
                return dma_resource(
                    a_iter, a_num_bytes, fx.Int32(kmap(ki)) * BLOCK_K * _elem_bytes, K
                )

            def b_dma_rsrc(ki):
                byte_offset = fx.Int32(kmap(ki)) * BLOCK_K * _elem_bytes
                k_end = K * _elem_bytes
                if const_expr(preshuffle_b):
                    # Each 16-row group stores its K tile as one 16x128-byte block.
                    byte_offset = byte_offset * 16
                    k_end = k_end * 16
                return dma_resource(b_iter, b_num_bytes, byte_offset, k_end)

            # One N tile (preshuffled B): each A tile is read by one WG only, so
            # load it non-temporal (aux 2, nt). With plain B the effect changed
            # sign between processes, except at N <= 128 (131072x128x1024:
            # 38.98 -> 34.70 us with the nt C stores).
            a_aux = 2 if (N <= TILE_N and preshuffle_b) or N <= BLOCK_N else 0
            # One M tile: each B tile is read by one WG only, so it is streamed
            # non-temporal too: 128x28672x4096 preshuffled +4.5%.
            b_aux = 2 if HALF_M else 0

            def raw_g2s(rsrc, dst_base, half, aux=0, width=16, src_offsets=None):
                if const_expr(src_offsets is None):
                    src_offsets = slice_chunk_src_offsets[half]
                for chunk in range_constexpr(BLOCK_M // 64):
                    dest_lds_m0 = _lds_byte_ptr(
                        dst_base,
                        chunk * _dst_stride * _elem_bytes,
                    )
                    rocdl.raw_ptr_buffer_load_lds(
                        rsrc,
                        dest_lds_m0,
                        fx.Int32(width),
                        src_offsets[chunk],
                        fx.Int32(0),
                        fx.Int32(0),
                        aux,  # a Python int: an fx.Int32 aux is dropped silently
                    )

            # m_live <= 32: a wave's A_t DMA fills one 8-row LDS group, whose row
            # i is tile row wave + 8 * chunk + 16 * i, so rows i = 0, 1 hold every
            # live row. A dword DMA fills just those 256 bytes: lane l loads row
            # wave + 8 * chunk + 16 * (l // 32), bytes 4 * (l % 32). The
            # instruction count is unchanged, so the vmcnt counts hold.
            if const_expr(m_live <= 32):
                _a_dword_src = (
                    (wave_id + 16 * (lane_id // 32)) * K + lane_id % 32 * 4
                ) * _elem_bytes
                a_t_dword_src_offsets = [
                    _a_dword_src + chunk * 8 * K * _elem_bytes
                    for chunk in range_constexpr(BLOCK_M // 64)
                ]

            if const_expr(preshuffle_b):

                def preshuffle_g2s(b_rsrc, root_view, quadrant):
                    for chunk in range_constexpr(2):
                        dest_lds_m0 = _lds_byte_ptr(
                            fx.get_iter(root_view), lds_wave_offset + chunk * 8192
                        )
                        rocdl.raw_ptr_buffer_load_lds(
                            b_rsrc,
                            dest_lds_m0,
                            fx.Int32(16),
                            preshuffle_slice_chunk_src_offsets[quadrant][chunk],
                            fx.Int32(0),
                            fx.Int32(0),
                            b_aux,
                        )

            def async_copy_At(lds_idx, ki):
                if const_expr(m_live <= 32):
                    raw_g2s(
                        a_dma_rsrc(ki),
                        dma_aT_dst[lds_idx],
                        0,
                        a_aux,
                        4,
                        a_t_dword_src_offsets,
                    )
                else:
                    raw_g2s(a_dma_rsrc(ki), dma_aT_dst[lds_idx], 0, a_aux)

            def async_copy_Ab(lds_idx, ki):
                if const_expr(HALF_M):
                    return  # rows 128-255 are padding: no DMA and no vmcnt
                raw_g2s(a_dma_rsrc(ki), dma_aB_dst[lds_idx], 1, a_aux)

            # b_rsrc: a descriptor prebuilt by b_dma_rsrc(ki), built here if None.
            def async_copy_Bl(lds_idx, ki, b_rsrc=None):
                if const_expr(b_rsrc is None):
                    b_rsrc = b_dma_rsrc(ki)
                if const_expr(preshuffle_b):
                    preshuffle_g2s(b_rsrc, ldsB_l_rd[lds_idx], 0)
                else:
                    raw_g2s(b_rsrc, dma_bL_dst[lds_idx], 0, b_aux)

            def async_copy_Br(lds_idx, ki, b_rsrc=None):
                if const_expr(HALF_N):
                    return  # the right B half is padding
                if const_expr(b_rsrc is None):
                    b_rsrc = b_dma_rsrc(ki)
                if const_expr(preshuffle_b):
                    preshuffle_g2s(b_rsrc, ldsB_r_rd[lds_idx], 1)
                else:
                    raw_g2s(b_rsrc, dma_bR_dst[lds_idx], 1, b_aux)

            rocdl.sched_barrier(0)
            async_copy_scale_a(lds_idx=0, ki=fx.Int32(0))
            rocdl.sched_barrier(0)
            async_copy_Bl(lds_idx=0, ki=0)
            rocdl.sched_barrier(0)
            async_copy_At(lds_idx=0, ki=0)
            rocdl.sched_barrier(0)
            async_copy_Br(lds_idx=0, ki=0)
            rocdl.sched_barrier(0)
            async_copy_Ab(lds_idx=0, ki=0)
            rocdl.sched_barrier(0)
            # Live-rows bodies: tile 0's ScaleB s_buffer_load is issued with tile
            # 0's DMAs, so its cold latency hides under theirs instead of under
            # the lgkmcnt(0) before the loop, which each wave group waits in turn.
            # Full tiles measured neutral to 0.993x with it.
            sb0_early = None
            if const_expr(HALF_M):
                sb0_early = load_scale_b(ki=fx.Int32(0), left_only=HALF_N)
                rocdl.sched_barrier(0)
            _at_src_cache[(0, 0)] = copy_a.partition_S(_a_m_slice_view(ldsA_t_rd[0], 0))
            if const_expr(not FULL_SA):
                for m0 in range_constexpr(M0_LIVE):
                    _scale_src_cache[(0, 0, 0, m0)] = scale_a_src(0, 0, 0, m0)
            rocdl.sched_barrier(0)

            # Zero the accumulators and the P FIFO here, under the first DMAs'
            # latency. LLVM materialises fill(0), a constant, as ~150 v_mov_b32 at
            # the loop entry after the last prologue barrier; inline-asm zeros are
            # opaque, so they are issued where they stand.
            def _zero_frag(frag, n_rep, m_rep):
                n = 4 * n_rep * m_rep
                res = _llvm.inline_asm(
                    ir.Type.parse("!llvm.struct<(" + ", ".join(["f32"] * n) + ")>"),
                    [],
                    "\n".join(f"v_mov_b32 ${i}, 0" for i in range(n)),
                    ",".join(["=v"] * n),
                    has_side_effects=True,
                )
                for n0 in range_constexpr(n_rep):
                    for m in range_constexpr(m_rep):
                        base = 4 * (n0 * m_rep + m)
                        frag[None, n0, m].store(
                            Vec.from_elements(
                                [
                                    fx.Float32(
                                        _llvm.extractvalue(T.f32, res, [base + e])
                                    )
                                    for e in range(4)
                                ],
                                fx.Float32,
                            )
                        )

            for frag in (frag_C_tl, frag_C_tr, frag_C_bl, frag_C_br):
                _zero_frag(frag, N_REP, 2 * PHASE_M_REP)
            _zero_frag(frag_P, N_REP, PHASE_M_REP)
            rocdl.sched_barrier(0)
            # Offset the two groups of four waves by one stage. The lower group
            # closes this unmatched barrier after the final FIFO drain.
            if wave_id >= 4:
                rocdl.s_barrier()

            vm_load_cnt_a = 2
            vm_load_cnt_b = 2
            vm_load_cnt_scale_a = 1
            # The half-N body issues no B_r DMA, the live-rows bodies no A_b DMA.
            vm_load_cnt_br = 0 if HALF_N else vm_load_cnt_b
            vm_load_cnt_ab = 0 if HALF_M else vm_load_cnt_a

            # Tile 0's B_r and A_b DMAs, the last issued, may stay in flight.
            vmcnt = vm_load_cnt_br + vm_load_cnt_ab
            rocdl.s_waitcnt(vmcnt=vmcnt)
            rocdl.s_barrier()

            rocdl.sched_barrier(0)
            async_copy_scale_a(lds_idx=1, ki=fx.Int32(1))
            rocdl.sched_barrier(0)
            async_copy_At(lds_idx=1, ki=1)
            rocdl.sched_barrier(0)
            async_copy_Bl(lds_idx=1, ki=1)
            rocdl.sched_barrier(0)
            async_copy_Br(lds_idx=1, ki=1)
            rocdl.sched_barrier(0)

            vmcnt = vm_load_cnt_scale_a + vm_load_cnt_a + vm_load_cnt_b + vm_load_cnt_br
            rocdl.s_waitcnt(vmcnt=vmcnt)
            rocdl.s_barrier()
            rocdl.sched_barrier(0)

            lds_rd_Bl(0)

            # Register fragments are promoted to loop-carried SSA automatically;
            # FP8 register storage uses the compiler's integer representation.
            # Initialize the pending P scales once, then let range carry updates.
            fifo_scale_a_1 = Vec.filled(M0_LIVE, 0.0, fx.Float32)
            fifo_scale_b_1 = fx.Float32(0)

            def prefetch_first_phase(ki, scale_b=None):
                """Issue the TL s0 loads of even tile ki early.

                Called before the loop and at the end of each iteration, so the
                loads overlap the previous phase's MFMAs instead of stalling TL s0.
                Returns TL s0's ScaleA (VGPRs) and ScaleB (SGPRs).
                scale_b: tile ki's ScaleB if already loaded (tile 0, live rows).
                """
                lds_rd_At(0, 0)
                if const_expr(FULL_SA):
                    # Placeholder: TL s0's scales are read after TL s0 (see the loop).
                    scale_a = Vec.filled(M0_LIVE, 0.0, fx.Float32)
                else:
                    scale_a = lds_rd_scale_a(0, 0, 0)
                rocdl.sched_barrier(0)
                if const_expr(scale_b is None):
                    scale_b = load_scale_b(ki=ki, left_only=HALF_N)
                async_copy_Ab(lds_idx=1, ki=ki + 1)
                return scale_a, scale_b

            pre_scale_a, pre_scale_b = prefetch_first_phase(
                fx.Int32(0), scale_b=sb0_early
            )
            # LLVM counts no lgkmcnt for the inline-asm ScaleB loads; at K=256 it
            # hoists their first use above every lgkmcnt(0) it emits.
            rocdl.s_waitcnt(lgkmcnt=0)

            # LLVM flattens a one-iteration loop (K=256), then folds the zero
            # accumulators and schedules across phases, which needs 256 VGPRs plus
            # scratch spills. Hiding the trip count in an SGPR keeps the loop at
            # the K >= 512 register count. Inline asm because no stable FlyDSL op
            # is opaque to LLVM constant folding.
            loop_end = num_tiles
            if const_expr(num_tiles == 2):
                loop_end = fx.Int32(
                    _llvm.inline_asm(
                        T.i32, [], "s_mov_b32 $0, 2", "=s", has_side_effects=False
                    )
                )
            # One trip (K=256): every k+1 A_b reload and k+2 DMA of the loop lies
            # past K. Zero-size loads still pay VMEM issue and vmcnt slots, so none
            # is issued, and BL s1's wait waits for every load.
            ONE_TRIP = num_tiles == 2
            # The last live phase of a K tile: its partial crosses the loop edge
            # and is drained after the loop. The live-rows bodies' bottom-half
            # phases are dead.
            if const_expr(HALF_M):
                LAST_C = frag_C_tl if HALF_N else frag_C_tr
            else:
                LAST_C = frag_C_bl if HALF_N else frag_C_br
            LAST_M = SLICES_LIVE - 1
            for kidx in range(0, loop_end, 2):
                kiter = fx.Int32(kidx)

                # one K128 tile k (repeat for both unroll_idx values).
                # Ahs = A[half h, M-slice s]; B0/B1 = left/right; SA = ScaleA.
                # t = tick (k%2), u = tock; operands use tile k unless noted.
                # Each DOT phase: 4 MFMA + 16 FMA retiring the previous frag_P.
                # LDS reads / AC below precede that phase's begin barrier.
                # | Phase | MFMA/DOT | DQ (VALU)   | LDS read (slot) | AC (slot,tile) / wait |
                # |-------|----------|-------------|-----------------|----------------------|
                # | TL s0 | A00*B0   | BR s1 (k-1) | A00, SA00 (t)   | A1 (u,k+1)           |
                # | TR s0 | A00*B1   | TL s0       | B1 (t)          | -                    |
                # | BL s0 | A10*B0   | TR s0       | A10, SA10 (t)   | B0 (t,k+2)           |
                # | BR s0 | A10*B1   | BL s0       | -               | B1 (t,k+2)           |
                # | TL s1 | A01*B0   | BR s0       | A01, SA01 (t)   | -                    |
                # | TR s1 | A01*B1   | TL s1       | -               | A0 (t,k+2)           |
                # | BL s1 | A11*B0   | TR s1       | A11, SA11 (t)   | vmcnt(6)             |
                # | BR s1 | A11*B1   | BL s1       | B0 (u,k+1)      | SA (t,k+2), after LR |
                # Every phase: LR/AC/wait -> lgkmcnt(0) -> s_barrier -> DOT -> s_barrier.
                # TL s0 also loads two ScaleB SGPRs (SMEM, not LDS/AC).
                # For even k, prefetch_first_phase issues TL s0's loads at the end
                # of the previous iteration (or before the loop for k = 0).
                # B0(k=0) is read in the prologue; the first DQ retires zero.
                # BR s1's pending partial is retired by the next TL s0, or the epilogue.
                # The half-N body has no TR / BR phases: TL retires in BL and BL in
                # the next TL, so every sum keeps its order. The live-rows bodies
                # issue B0(t,k+2) after TL s0 and, with one live M slice, A0 and
                # SA (t,k+2) there too, and ScaleA(k+2) after TL s1 otherwise.

                pend = (LAST_C, LAST_M, fifo_scale_a_1, fifo_scale_b_1)
                for unroll_idx in range_constexpr(2):
                    tick = unroll_idx
                    tock = 1 - unroll_idx
                    ki = kiter + unroll_idx
                    # FULL_SA: M slice 1's scales, read during M slice 0.
                    sa4_s1 = None
                    for m_slice in range_constexpr(2):
                        slice_live = m_slice < SLICES_LIVE
                        if const_expr(unroll_idx == 0 and m_slice == 0):
                            mfma_scaleA = pre_scale_a
                            mfma_scaleB = pre_scale_b
                        elif const_expr(slice_live):
                            lds_rd_At(tick, m_slice)
                            if const_expr(not FULL_SA):
                                mfma_scaleA = lds_rd_scale_a(tick, 0, m_slice)
                            elif const_expr(m_slice == 0):
                                # Placeholder, as in prefetch_first_phase.
                                mfma_scaleA = Vec.filled(M0_LIVE, 0.0, fx.Float32)
                            else:
                                sa4 = sa4_s1
                                mfma_scaleA = sa_half(sa4, 0)
                        if const_expr(m_slice == 0 and unroll_idx == 1):
                            mfma_scaleB = load_scale_b(ki=ki, left_only=HALF_N)
                            if const_expr(not ONE_TRIP):
                                async_copy_Ab(lds_idx=tock, ki=ki + 1)
                        rocdl.sched_barrier(0)

                        # TL
                        pend = compute_phase(
                            slice_live,
                            pend,
                            frag_C_tl,
                            frag_B_l,
                            mfma_scaleA,
                            mfma_scaleB[0],
                            m_slice,
                        )

                        if const_expr(m_slice == 0):
                            if const_expr(not HALF_N):
                                lds_rd_Br(tick)
                            if const_expr(FULL_SA):
                                # TL s0's partial is first retired in TR s0, so
                                # M slice 0's scales are read here, in the B_r
                                # interval, not in TL s0's A interval.
                                sa4 = lds_rd_scale_a4(tick, 0)
                                mfma_scaleA = sa_half(sa4, 0)
                                pend = (pend[0], pend[1], mfma_scaleA, pend[3])
                            # Preshuffled B builds k+2's descriptor under this
                            # phase's LDS reads instead of in the next phase,
                            # which issues the B DMA. Plain B is no faster with it.
                            b_rsrc_k2 = None
                            if const_expr(preshuffle_b and not ONE_TRIP):
                                b_rsrc_k2 = b_dma_rsrc(ki + 2)
                            if const_expr(EARLY_DMA and not ONE_TRIP):
                                # Every wave's reads of B_l[tick] (and, with one
                                # live slice, of A_t and ScaleA[tick]) completed at
                                # TL s0's begin wait.
                                rocdl.sched_barrier(0)
                                async_copy_Bl(lds_idx=tick, ki=ki + 2, b_rsrc=b_rsrc_k2)
                                if const_expr(SLICES_LIVE == 1):
                                    async_copy_At(lds_idx=tick, ki=ki + 2)
                                    async_copy_scale_a(lds_idx=tick, ki=ki + 2)
                        elif const_expr(
                            not (EARLY_DMA and SLICES_LIVE == 1) and not ONE_TRIP
                        ):
                            async_copy_At(lds_idx=tick, ki=ki + 2)
                            if const_expr(EARLY_DMA):
                                async_copy_scale_a(lds_idx=tick, ki=ki + 2)

                        if const_expr(not HALF_N):
                            # TR
                            pend = compute_phase(
                                slice_live,
                                pend,
                                frag_C_tr,
                                frag_B_r,
                                mfma_scaleA,
                                mfma_scaleB[1],
                                m_slice,
                            )

                        bottom_live = slice_live and not HALF_M
                        if const_expr(bottom_live):
                            lds_rd_Ab(lds_idx=tick, m_slice=m_slice)
                            if const_expr(FULL_SA):
                                mfma_scaleA = sa_half(sa4, 1)
                            else:
                                mfma_scaleA = lds_rd_scale_a(tick, 1, m_slice)
                        rocdl.sched_barrier(0)
                        if const_expr(m_slice == 0):
                            # B survives in registers through slice1; its LDS
                            # slot is already free after slice0's reads.
                            if const_expr(not EARLY_DMA and not ONE_TRIP):
                                async_copy_Bl(lds_idx=tick, ki=ki + 2, b_rsrc=b_rsrc_k2)
                        else:
                            # Six k+2 A/B loads follow all k+1 loads (four on the
                            # half-N body); ScaleA(k+2) has not issued yet (live
                            # rows: it has). The wait before BL[s1].begin lets
                            # L.BL[s1].end confirm every producer's completion.
                            rocdl.s_waitcnt(
                                vmcnt=(
                                    0
                                    if ONE_TRIP
                                    else vm_load_cnt_a
                                    + vm_load_cnt_b
                                    + vm_load_cnt_br
                                    + (vm_load_cnt_scale_a if EARLY_DMA else 0)
                                )
                            )

                        # BL
                        pend = compute_phase(
                            bottom_live,
                            pend,
                            frag_C_bl,
                            frag_B_l,
                            mfma_scaleA,
                            mfma_scaleB[0],
                            m_slice,
                            sync=m_slice == 1,
                        )

                        if const_expr(m_slice == 0):
                            if const_expr(FULL_SA):
                                # M slice 1's scales, in BR s0's DMA-only interval.
                                sa4_s1 = lds_rd_scale_a4(tick, 1)
                                rocdl.sched_barrier(0)
                            if const_expr(not ONE_TRIP):
                                async_copy_Br(lds_idx=tick, ki=ki + 2, b_rsrc=b_rsrc_k2)
                        else:
                            lds_rd_Bl(lds_idx=tock)
                            if const_expr(not EARLY_DMA):
                                rocdl.sched_barrier(0)
                                if const_expr(not ONE_TRIP):
                                    async_copy_scale_a(lds_idx=tick, ki=ki + 2)

                        if const_expr(not HALF_N):
                            # BR
                            pend = compute_phase(
                                bottom_live,
                                pend,
                                frag_C_br,
                                frag_B_r,
                                mfma_scaleA,
                                mfma_scaleB[1],
                                m_slice,
                            )
                assert pend[0] is LAST_C and pend[1] == LAST_M
                fifo_scale_a_1, fifo_scale_b_1 = pend[2], pend[3]

                # On the last iteration this prefetch is dead work: it reads stale
                # A and ScaleA from LDS, loads ScaleB past K, and issues an A DMA
                # past K that the epilogue must wait for. A single-iteration loop
                # (K=256) omits it statically. Longer loops keep it: a runtime
                # branch or a peeled last iteration both spill over 200 VGPRs.
                if const_expr(num_tiles > 2):
                    pre_scale_a, pre_scale_b = prefetch_first_phase(kiter + 2)
            # Drain the last live phase's partial using the state retained by the loop.
            for m0 in range_constexpr(M0_LIVE):
                for n0 in range_constexpr(N_LIVE):
                    cs = LAST_C[None, n0, LAST_M * PHASE_M_REP + m0]
                    scale = Vec(fifo_scale_a_1)[m0] * fifo_scale_b_1
                    scale_vec = Vec.filled(4, scale, fx.Float32)
                    cs.store(fx.fma(frag_P[None, n0, m0].load(), scale_vec, cs.load()))
            if wave_id < 4:
                rocdl.s_barrier()

            # ---- epilogue store ----
            out_dtype = argC.dtype
            assert out_dtype in (fx.BFloat16, fx.Float16)
            N_tail = N % TILE_N != 0
            # In physical C, lane_id % 16 selects a row within the MFMA tile;
            # lane_group selects four consecutive columns in that row.
            pair_type = ir.Type.parse("!llvm.struct<(i32, i32)>")
            wave_n = wave_id % 4
            lane_group = lane_id // 16
            fragment_mode_0_repeat = TILE_N // 128

            c_stage_copy_atom = fx.make_copy_atom(fx.UniversalCopy128b(), out_dtype)
            # Non-temporal C stores (aux 2): at K=256 nt beat the default by 3-11%
            # and nt|sc1 by 5.5%; sc0|nt is neutral. Plain B at K >= 512 gains
            # 1-3% on most shapes.
            c_store_copy_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(2), out_dtype)

            # Each staged block: 32 C rows with a padded row pitch, split into
            # 8-column pieces indexed [row, col // 8].
            c_stage_pieces = [
                fx.flat_divide(
                    fx.make_view(
                        fx.recast_iter(out_dtype, ptr),
                        fx.make_layout(
                            (C_ROWS_PER_TILE, TILE_N), (c_stage_pitch_bytes // 2, 1)
                        ),
                    ),
                    (1, 8),
                )
                for ptr in c_rows_ptrs
            ]
            # This WG's C tile in 8-column pieces, also indexed [row, col // 8].
            c_pieces = fx.flat_divide(C, (1, 8))

            def c_stage_view(c_tile, row_in_tile, col):
                # C[row, col:col+8] staged in LDS; col is a multiple of 8.
                return c_stage_pieces[c_tile][0, None, row_in_tile, col // 8]

            def stage_c_quadrant(c_frag, quadrant_m, quadrant_n, rr_lo, rr_hi):
                # Stages the quadrant's row repeats [rr_lo, rr_hi), one 32-row
                # block each.
                for row_repeat in range_constexpr(rr_lo, rr_hi):
                    for col_repeat in range_constexpr(0, fragment_mode_0_repeat, 2):
                        acc_a = Vec(c_frag[None, col_repeat, row_repeat].load())
                        acc_b = Vec(c_frag[None, col_repeat + 1, row_repeat].load())
                        # These 4-column slices share a row but are 64 columns apart.
                        # Round to the output dtype, then pack low/high 16-bit pairs.
                        packed_a = acc_a.to(out_dtype).bitcast(fx.Int32)
                        packed_b = acc_b.to(out_dtype).bitcast(fx.Int32)
                        d0_a, d1_a = packed_a[0].ir_value(), packed_a[1].ir_value()
                        d0_b, d1_b = packed_b[0].ir_value(), packed_b[1].ir_value()

                        # | lane | d0_a      | d1_a      | d0_b      | d1_b      |
                        # |------|-----------|-----------|-----------|-----------|
                        # |    0 | [b0,b1]   | [b2,b3]   | [b64,b65] | [b66,b67] |
                        # |   16 | [b4,b5]   | [b6,b7]   | [b68,b69] | [b70,b71] |
                        # |   32 | [b8,b9]   | [b10,b11] | [b72,b73] | [b74,b75] |
                        # |   48 | [b12,b13] | [b14,b15] | [b76,b77] | [b78,b79] |
                        # Swap a's odd 16-lane groups with b's even groups
                        # (partner lane = lane_id ^ 16); keep the other values.

                        swap0 = rocdl.permlane16_swap(
                            pair_type,
                            d0_a,
                            d0_b,
                            False,
                            False,
                        )
                        # | lane | swap0[0]  | d1_a      | swap0[1]  | d1_b      |
                        # |------|-----------|-----------|-----------|-----------|
                        # |    0 | [b0,b1]   | [b2,b3]   | [b4,b5]   | [b66,b67] |
                        # |   16 | [b64,b65] | [b6,b7]   | [b68,b69] | [b70,b71] |
                        # |   32 | [b8,b9]   | [b10,b11] | [b12,b13] | [b74,b75] |
                        # |   48 | [b72,b73] | [b14,b15] | [b76,b77] | [b78,b79] |
                        swap1 = rocdl.permlane16_swap(
                            pair_type,
                            d1_a,
                            d1_b,
                            False,
                            False,
                        )
                        # | lane | swap0[0]  | swap1[0]  | swap0[1]  | swap1[1]  | columns |
                        # |------|-----------|-----------|-----------|-----------|---------|
                        # |    0 | [b0,b1]   | [b2,b3]   | [b4,b5]   | [b6,b7]   | N0-N7   |
                        # |   16 | [b64,b65] | [b66,b67] | [b68,b69] | [b70,b71] | N64-N71 |
                        # |   32 | [b8,b9]   | [b10,b11] | [b12,b13] | [b14,b15] | N8-N15  |
                        # |   48 | [b72,b73] | [b74,b75] | [b76,b77] | [b78,b79] | N72-N79 |
                        # repack swap0[0] , swap1[0] , swap0[1]  | swap1[1]
                        packed = Vec.from_elements(
                            [
                                fx.Int32(_llvm.extractvalue(T.i32, swap0, [0])),
                                fx.Int32(_llvm.extractvalue(T.i32, swap1, [0])),
                                fx.Int32(_llvm.extractvalue(T.i32, swap0, [1])),
                                fx.Int32(_llvm.extractvalue(T.i32, swap1, [1])),
                            ],
                            fx.Int32,
                        )
                        # C row quadrant_m * 128 + row_repeat * 32 + row_in_tile.
                        c_tile = (
                            quadrant_m * (TILE_M // 2 // C_ROWS_PER_TILE) + row_repeat
                        )
                        row_in_tile = wave_m * 16 + lane_id % 16
                        # Groups 0/1/2/3 now start at columns 0/64/8/72,
                        # relative to the quadrant/repeat/wave N base.
                        col = (
                            quadrant_n * (TILE_N // 2)
                            + col_repeat * 64
                            + lane_group % 2 * 64
                            + wave_n * 16
                            + lane_group // 2 * 8
                        )
                        # One 16-byte LDS store per lane: C[row, col:col+8].
                        c_dst = c_stage_view(c_tile, row_in_tile, col)
                        staged = fx.make_fragment_like(c_dst)
                        staged.store(packed.bitcast(out_dtype))
                        fx.copy(c_stage_copy_atom, staged, c_dst)

            # Before C overwrites the A/B tiles, every wave must be done
            # reading them, and the prefetch DMAs past K into them must land.
            rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
            fx.barrier()
            # Each wave store instruction writes two whole 512-byte rows:
            # lanes 0-31 one row, lanes 32-63 the next, each lane 8
            # contiguous 16-bit values. Wave w stores rows 4w..4w+3 of every
            # staged 32-row block.
            row_of_pair = lane_id // 32
            lane_col = lane_id % 32 * 8
            rows_per_wave = C_ROWS_PER_TILE // 8

            def store_c_block(c_tile):
                for pair in range_constexpr(rows_per_wave // 2):
                    row_in_tile = wave_id * rows_per_wave + pair * 2 + row_of_pair
                    c_row = c_tile * C_ROWS_PER_TILE + row_in_tile
                    c_src = c_stage_view(c_tile, row_in_tile, lane_col)
                    staged = fx.make_fragment_like(c_src)
                    fx.copy(c_stage_copy_atom, c_src, staged)
                    c_dst = c_pieces[0, None, c_row, lane_col // 8]
                    pred = None
                    if const_expr(N_tail):
                        # N % 8 == 0, so each 8-column piece is wholly in or out.
                        pred = fx.make_rmem_tensor(1, fx.Boolean)
                        pred[0] = lane_col < b_rows_left
                    fx.copy(c_store_copy_atom, staged, c_dst, pred=pred)

            # Eight groups, one 32-row block each, every block in its own LDS
            # tile: block g is stored while block g + 1 is staged, so the store
            # stream starts after one block's staging instead of the whole tile's.
            # Groups of two or four blocks measured 0.5% and more behind at K=256.
            # The hand-off waits on LDS only: fx.barrier would also wait for the
            # earlier blocks' global stores (vmcnt(0)).
            blocks_per_half = TILE_M // 2 // C_ROWS_PER_TILE
            quadrants_m = [(frag_C_tl, frag_C_tr), (frag_C_bl, frag_C_br)]

            def stage_c_block(c_tile):
                quadrant_m, row_repeat = divmod(c_tile, blocks_per_half)
                # The half-N body stages the left half only; the store's column
                # predicate drops the right half's stale LDS bytes.
                for quadrant_n in range_constexpr(1 if HALF_N else 2):
                    stage_c_quadrant(
                        quadrants_m[quadrant_m][quadrant_n],
                        quadrant_m,
                        quadrant_n,
                        row_repeat,
                        row_repeat + 1,
                    )

            # Blocks past m_live hold padding rows only: they are neither staged
            # nor stored (their stores would all fall outside C's descriptor).
            c_blocks = ceildiv(m_live, C_ROWS_PER_TILE)
            stage_c_block(0)
            fx.barrier()
            for c_tile in range_constexpr(c_blocks):
                store_c_block(c_tile)
                if const_expr(c_tile + 1 < c_blocks):
                    stage_c_block(c_tile + 1)
                    rocdl.sched_barrier(0)
                    rocdl.s_waitcnt(lgkmcnt=0)
                    rocdl.s_barrier()
                    rocdl.sched_barrier(0)

        # N <= 128: the right B half of every tile is padding. The half-N body
        # drops its DMAs and its phases (TR, BR) with their barriers.
        HALF_N_STATIC = N <= BLOCK_N
        # TAIL_HN: when the last N tile holds at most 128 live columns
        # (N = 3392: 64), its WGs run the half-N body, chosen by a branch on
        # the WG-uniform live column count; every other WG runs the full
        # body. TAIL_NQ: at most 64 live columns, so the 64-column repeat
        # n0 = 1 is padding too (no MFMA, retire or drain for it).
        TAIL_HN = not HALF_N_STATIC and not HALF_M and 0 < N % TILE_N <= BLOCK_N
        TAIL_NQ = TAIL_HN and N % TILE_N <= BLOCK_N // 2
        if const_expr(TAIL_HN):
            if b_rows_left <= BLOCK_N:
                _body(True, 1 if TAIL_NQ else N_REP)
            else:
                _body(False, N_REP)
        else:
            _body(HALF_N_STATIC, N_REP)

        # Instruction fetch misses at every 4 KiB code boundary (traced: 640
        # cycles at 0x2000 before the 1024^3 loop). A .p2align 12 behind an
        # s_endpgm no wave reaches raises .text to 4 KiB alignment, so the
        # kernel starts a page. LLVM's own s_endpgm follows, unreached.
        rocdl.sched_barrier(0)
        _llvm.inline_asm(None, [], "s_endpgm\n.p2align 12", "", has_side_effects=True)

    @flyc.jit
    def launch_gemm(
        A: fx.Pointer,
        B: fx.Pointer,
        C: fx.Pointer,
        scaleA: fx.Pointer,
        scaleB: fx.Pointer,
        M: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        value_attrs = {"llvm.passthrough": [["target-features", "-packed-fp32-ops"]]}
        gemm_kernel(A, B, C, scaleA, scaleB, M, value_attrs=value_attrs).launch(
            grid=(ceildiv(M, TILE_M) * ceildiv(N, TILE_N), 1, 1),
            block=(512, 1, 1),
            stream=stream,
        )

    # Pointer arguments and M preload into SGPRs at wave launch: no kernarg
    # s_load and lgkmcnt(0) round trip before the pid math and the first DMA.
    launch_gemm.compile_hints["llvm_options"] = {
        "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
        "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
    }
    return launch_gemm
