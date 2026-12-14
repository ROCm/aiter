# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors
# ruff: noqa: B008
# The FlyDSL body uses a typed Stream default for its tracing semantics.
"""gfx950 FP8 blockscale GEMM tile kernel: C = A @ B.T, FP32 accumulation,
BF16/FP16 output.

The blockscale contract is ScaleA[KB, M] and ScaleB[ceil(N/128), KB], KB=K/128.
Optional preshuffle_b consumes aiter.shuffle_weight(B, layout=(16, 16)) directly;
B uses packed LDS tiles in that mode, while both scale layouts stay unchanged.

Eight waves compute a 256x256 tile in four 128x128 quadrants (A_t / A_b rows x
B_l / B_r columns). The plan (plan.py) sets the WG tile (256x256, 256x128 or
32/64/128 x 128), the live rows, split-K and the mixed grid; variant.py derives
the compile-time feature flags (the names in caps below) from it.

Each K tile (128 deep) runs eight DOT phases between barrier pairs: TL, TR,
BL, BR (quadrant products) for each 64-row M slice s0 / s1 of a half. Each
MFMA starts from zero; its K-tile product waits in the partial FIFO (frag_P)
and is scaled (ScaleA x ScaleB) into the accumulator by the next phase's FMAs.
The two groups of four waves run one barrier apart, so one group's MFMAs
overlap the other's loads. Raw DMA loads A, B and ScaleA into a ping-pong LDS
ring (four slots with RING4); ScaleB uses scalar buffer loads.

The 16-bit epilogue regroups C with permlane16 swaps, stages it in the A/B
LDS tiles the K loop no longer needs, then stores whole rows of C, one group
of 32-row blocks while the next is staged.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from aiter.ops.flydsl.gemm_tune.flydsl_gemm_a8w8_blockscale_common import (
    TILE_K,
    TILE_M,
    TILE_N,
)
from aiter.ops.flydsl.kernels.blockscale_8wave.plan import (
    BLOCK_M,
    BLOCK_N,
    FULL_TILE,
    TICKET_HALF,
    TICKET_STRIDE,
    mixed_full_rows,
    split_ws_groups,
)
from aiter.ops.flydsl.kernels.blockscale_8wave.variant import (
    M_SLICES,
    PHASE_M_REP,
    tile_variant,
)
from aiter.ops.flydsl.kernels.kernels_common import ceildiv
from aiter.ops.flydsl.kernels.tensor_shim import (
    AITER_FLYDSL_KERNARG_PRELOAD,
    AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
)

# Out-of-range buffer offset: a store there is dropped and a load reads zeros.
OOB_OFFSET = 0x40000000

# Low-level calls (unstable rocdl ops and upstream MLIR) kept because no
# stable FlyDSL API gives the same ISA:
# - rocdl.sched_barrier / rocdl.s_barrier: phase boundaries of the ping-pong
#   schedule and the epilogue's block hand-offs. fx.barrier also fences
#   memory, which adds an s_waitcnt vmcnt(0) on the in-flight DMAs or C
#   stores at every boundary.
# - rocdl.raw_ptr_buffer_load_lds: global-to-LDS DMA paced by explicit vmcnt
#   counts. BufferCopyLDS waits for its own data before the LDS is read, and
#   cdna4.BufferLoadAsyncLDS* waits by asyncmark, not by vmcnt counts.
# - rocdl.raw_ptr_buffer_load / raw_ptr_buffer_store (split-K workspace and
#   ticket reset), with an ir.IntegerAttr cache-policy operand: per-lane
#   offsets with an out-of-range select, on descriptors built per tile.
# - rocdl.readfirstlane: makes LDS DMA bases and the ticket wave-uniform SGPR
#   values.
# - rocdl.mfma_scale_f32_16x16x128_f8f6f4: each MFMA starts from a zero
#   accumulator so its K-block product can be scaled before accumulation.
# - rocdl.permlane16_swap, with ir.Type / _llvm.extractvalue for its i32
#   pair: one-VALU register swap between lane halves; fx.shuffle_* does not
#   produce v_permlane16_swap.
# - _llvm.inline_asm, where LLVM must not see through or reorder the code:
#   - the ScaleB loads (see load_scale_b; rocdl.s_buffer_load adds an
#     s_waitcnt vmcnt(0) before each) and the lgkmcnt(0) that pins their
#     SGPRs before split-K's stores;
#   - the loop bounds of one-trip loops, kept opaque to constant folding;
#   - the accumulator zeros (see _zero_frag);
#   - the use that keeps split-K's C pointer in SGPRs;
#   - the s_endpgm of split-K's non-last splits;
#   - the 4 KiB code alignment (FlyDSL sets no function alignment).
# The DMA lane offsets are integer math rather than fx.crd2idx on layouts of
# tid: the layouts give the same offsets, but change the register allocation
# and schedule of most variants.


def _buffer_resource(ptr, num_records_bytes):
    return rocdl.get_buffer_rsrc(
        rocdl.make_buffer_ptr(ptr, num_records_bytes=num_records_bytes)
    )


def _lds_byte_ptr(ptr, byte_offset):
    return fx.to_llvm_ptr(
        fx.add_offset(fx.recast_iter(fx.Uint8, ptr), fx.make_int_tuple(byte_offset))
    )


def _group_magic(G, bound):
    """(shift, [m_1 .. m_G]) with (x * m_d) >> shift == x // d for every x <
    bound and d in 1..G, all in 32 bits, or None."""
    for shift in range(1, 32):
        mults = [-(-(1 << shift) // d) for d in range(1, G + 1)]
        if (bound - 1) * max(mults) >= 2**32:
            return None
        if all(
            (x * m) >> shift == x // d
            for d, m in zip(range(1, G + 1), mults)
            for x in range(bound)
        ):
            return shift, mults
    return None


def compile_gemm_fp8_8wave(N, K, preshuffle_b=False, plan=FULL_TILE):
    """Compile the tile kernel of plan for (N, K) and the B layout.

    preshuffle_b uses the FP8 (16, 16) weight shuffle, without gate/up
    interleave; its B DMA issues as many loads as plain B's, so both layouts
    share the vmcnt counts.

    plan.live_rows (m_live): tile rows that can hold output, 256 or, for one M
    tile (M <= m_live) or a short tile, 32, 64 or 128. The phases of rows past
    it keep their loads, waits and barriers but issue no MFMA, FMA or A /
    ScaleA LDS read.
    plan.tile_m (TM): rows between consecutive M tiles, 256, or m_live for
    short tiles (each WG then covers TM rows of any M).
    plan.tile_n (TN): 256, or 128 for narrow and short tiles, which run the
    half-N body on twice the WGs.
    plan.mixed (MIXED): a grid of 256x256 tiles over M tiles [0, r1) (block
    ids [0, MX_F)), then 256x128 tiles over M tiles [r1, mt) (ids
    [MX_F, MX_F + MX_G)) on the half-N body: the partial last round of full
    tiles runs in narrow tiles. r1 = mixed_full_rows(mt) of the runtime M.
    plan.splits (SPLITS > 1, 256-row tiles): each C tile's K tile pairs are
    dealt to SPLITS WGs. Each publishes its fp32 partial to the workspace and
    counts in on the tile's ticket; the last arrival folds the partials in
    split order (deterministic, no spin) and stores C. The launcher then also
    takes the workspace (split_ws_bytes), the tickets (2 * TICKET_HALF int32,
    zero before the first launch) and the ticket half to count on, which must
    alternate between consecutive launches on one ticket buffer.
    """
    v = tile_variant(N, K, preshuffle_b, plan)
    m_live, TM, TN = plan.live_rows, plan.tile_m, plan.tile_n
    MIXED = plan.mixed
    SPLITS = plan.splits
    SPLIT = SPLITS > 1
    NARROW = v.narrow

    def mixed_parts(m_tiles):
        # A mixed grid's 256x256 M tiles and the block ids of its two parts.
        r1 = mixed_full_rows(m_tiles, ceildiv(N, TILE_N))
        return r1, r1 * ceildiv(N, TILE_N), (m_tiles - r1) * ceildiv(N, BLOCK_N)

    assert (TILE_M, TILE_N, TILE_K) == (256, 256, 128)
    if preshuffle_b:
        assert N % 16 == 0 and K % 256 == 0
    BLOCK_K = TILE_K
    # Feature flags (variant.py derives and documents them). Tile row =
    # half * 128 + m_slice * 64 + m0 * 32 + wave_m * 16 + lane % 16. With
    # m_live <= 128 the bottom half (BL, BR phases) is padding (HALF_M), with
    # m_live <= 64 also M slice 1, with m_live <= 32 also m0 = 1.
    HALF_M = v.half_m
    SLICES_LIVE = v.slices_live
    M0_LIVE = v.m0_live
    EARLY_DMA = v.early_dma
    ONE_M_TILE = v.one_m_tile
    HALF_N_STATIC = v.half_n_static
    # RING4: a split of 4n + 2 tiles runs n + 1 trips, whose last two tiles
    # read zero-size descriptors (the MFMAs add exact zeros).
    RING4 = v.ring4
    SLOTS = v.slots
    DIST = v.dist
    # SHORT_SA: ScaleA slot j = (wave_m * 16 + lane % 16) * 4 + s * 2 + m0
    # holds tile row s * 64 + m0 * 32 + wave_m * 16 + lane % 16, so one
    # ds_read_b128 per K tile gives a lane both slices' scales.
    SHORT_SA = v.short_sa
    DIRECT_C = v.direct_c
    FAST_GROUP = v.fast_group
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
    def get_pids_950(pid, M, GRID_MN, NUM_XCDS, GROUP_SIZE_M, tile_n=TN):
        pid = fx.Uint32(pid)
        M = fx.Uint32(M)
        GRID_MN = fx.Uint32(GRID_MN)
        num_pid_m = (M + (TM - 1)) // TM
        num_pid_n = ceildiv(N, tile_n)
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
            magic = (
                _group_magic(GROUP_SIZE_M, GROUP_SIZE_M * num_pid_n)
                if const_expr(FAST_GROUP and GROUP_SIZE_M >= 8)
                else None
            )
            if const_expr(magic is not None):
                # One multiply-shift by the reciprocal of the group height,
                # selected per height, instead of a quotient and remainder per
                # height (about 60 SALU on the path to the first DMA at G = 8).
                shift, mults = magic
                gsz = (remaining_pid_m < GROUP_SIZE_M).select(
                    remaining_pid_m, GROUP_SIZE_M
                )
                mult = fx.Uint32(mults[GROUP_SIZE_M - 1])
                for d in range_constexpr(1, GROUP_SIZE_M):
                    mult = (remaining_pid_m == d).select(mults[d - 1], mult)
                pid_n = (in_group * mult) // (1 << shift)
                pid_m_off = in_group - pid_n * gsz
            else:
                # The last group may be shorter: divide by every constant
                # height it can have and select, instead of one runtime division.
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

    group_m = v.group_m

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
        tile: fx.Array[fx.Float8E4M3FN, a_lds_elems, 16]
        c_rows: fx.Array[fx.Uint8, C_ROWS_PER_TILE * c_stage_pitch_bytes, 16]

    # Eight 16.5 KiB A/B tiles (132 KiB) and 2 KiB per ScaleA slot. Fields
    # nothing references are not allocated: the half-M half-N bodies leave
    # A_b / B_r out unless RING4 uses them as slots 2 and 3. ScaleB is
    # wave-uniform and stays on the scalar global-memory path.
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
        scale_a0: fx.Array[fx.Float32, 512, 4]
        scale_a1: fx.Array[fx.Float32, 512, 4]
        # RING4 only.
        scale_a2: fx.Array[fx.Float32, 512, 16]
        scale_a3: fx.Array[fx.Float32, 512, 16]

    @flyc.jit
    def gemm_body(
        argA, argB, argC, argScaleA, argScaleB, M, argWs=None, argTk=None, argPar=None
    ):
        """The kernel, traced inline from each kernel signature. Split-K:
        argWs is the fp32 partial workspace, argTk the tickets and argPar the
        ticket half this launch counts on."""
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
        # Each group of 8 lanes copies one row per load (16 FP8 elements per
        # lane). Lane row r loads tile row (r % 8) * 16 + r // 8: the 8 lane rows
        # of a wave fall in the 8 LDS groups of 16 rows, and consecutive lane
        # rows are 16 tile rows apart.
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
            # Each wave copies a contiguous 16x64-byte block; two loads per
            # quadrant, as many as plain B issues, so the vmcnt counts hold.
            # Preshuffled B is [N//16, K//128, 2k3, 2k2, 2k1, 16n0, 16k0]; one
            # 16-byte-per-lane copy of a wave covers [2k2, 2k1, 16n0, 16k0].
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
        # The pid math recomputes the launch grid from M and the plan instead of
        # reading the grid size, which would be an OCKL call.
        # The live-rows bodies launch only for M <= m_live: one M tile, so every
        # block id is an N tile and the grid is known at compile time. Their pid
        # math (XCD remap by constants, no M, no groups) gives get_pids_950's
        # mapping in a handful of SALU on the path to the first DMA.
        k_first = 0
        if const_expr(SPLIT):
            # SPLITS consecutive remapped ids share one C tile (and one XCD
            # when SPLITS divides the XCD run). Split s takes the K tile pairs
            # [s * pairs // SPLITS, (s + 1) * pairs // SPLITS).
            if const_expr(ONE_M_TILE):
                grid_mn = ceildiv(N, TN)
            else:
                grid_mn = fx.Int32((fx.Uint32(M) + (TM - 1)) // TM * ceildiv(N, TN))
            split_pid = xcd_remap(fx.block_idx.x, grid_mn * SPLITS, 8)
            split_id = split_pid % SPLITS
            tile_id = split_pid // SPLITS
            if const_expr(ONE_M_TILE):
                bid_x, bid_y = fx.Int32(0), fx.Int32(tile_id)
            else:
                bid_x, bid_y = get_pids_950(tile_id, M, grid_mn, 1, group_m)
            split_pairs = K // TILE_K // 2
            k_first = (split_id * split_pairs // SPLITS) * 2
            k_last = ((split_id + 1) * split_pairs // SPLITS) * 2
        elif const_expr(ONE_M_TILE):
            grid_mn = ceildiv(N, TN)
            bid_x, bid_y = fx.Int32(0), xcd_remap(fx.block_idx.x, grid_mn, 8)
        elif const_expr(MIXED):
            # Each part has its own pid map (XCD runs, M groups); bid_y counts
            # 128-column units in both.
            mx_mt = (fx.Uint32(M) + (TILE_M - 1)) // TILE_M
            mx_r1, mx_f, mx_g = mixed_parts(mx_mt)
            mx_r1, mx_f, mx_mt = fx.Int32(mx_r1), fx.Int32(mx_f), fx.Int32(mx_mt)
            mx_bid = fx.Int32(fx.block_idx.x)
            mx_narrow = mx_bid >= mx_f
            mx_fx, mx_fy = get_pids_950(mx_bid, mx_r1 * TM, mx_f, 8, group_m, TILE_N)
            mx_nx, mx_ny = get_pids_950(
                mx_narrow.select(mx_bid - mx_f, fx.Int32(0)),
                (mx_mt - mx_r1) * TM,
                mx_g,
                8,
                group_m,
                BLOCK_N,
            )
            bid_x = mx_narrow.select(mx_nx + mx_r1, mx_fx)
            bid_y = mx_narrow.select(mx_ny, mx_fy * 2)
        else:
            grid_mn = fx.Int32((fx.Uint32(M) + (TM - 1)) // TM * ceildiv(N, TN))
            bid_x, bid_y = get_pids_950(fx.block_idx.x, M, grid_mn, 8, group_m)
        # Columns per bid_y unit.
        TNU = BLOCK_N if MIXED else TN

        # One M tile: block ids and descriptor offsets are non-negative, so they
        # widen with a zero extension (no s_ashr_i32 per 64-bit offset).
        def _i64(v):
            return fx.Int64(fx.Uint32(v)) if const_expr(ONE_M_TILE) else fx.Int64(v)

        # Rebase global pointers in i64 before building buffer descriptors.
        # All DMA/store offsets below are local to this WG; physical row
        # strides and the ScaleA/ScaleB descriptors remain unchanged.
        a_iter = fx.add_offset(
            fx.recast_iter(element_type, argA),
            _i64(bid_x) * TM * K,
        )
        b_iter = fx.add_offset(
            fx.recast_iter(element_type, argB),
            _i64(bid_y) * TNU * K,
        )
        c_iter = fx.add_offset(
            argC,
            _i64(bid_x) * TM * N + _i64(bid_y) * TNU,
        )
        a_rows_left = M - bid_x * TM
        b_rows_left = N - bid_y * TNU
        a_rows = (a_rows_left < TM).select(a_rows_left, TM)
        b_rows = (b_rows_left < TN).select(b_rows_left, TN)
        # C columns this WG stores (a mixed grid's narrow tile, whose B
        # descriptor still spans 256 rows, stores only its left 128).
        c_cols_live = b_rows_left
        if const_expr(MIXED):
            c_cols_live = mx_narrow.select(
                (b_rows_left < BLOCK_N).select(b_rows_left, BLOCK_N), b_rows_left
            )
        C_2d = fx.make_view(c_iter, fx.make_layout((TILE_M, TILE_N), (N, 1)))

        a_num_bytes = a_rows * K

        # KROT: each WG walks the K tiles rotated by its N tile; KROT_X: each
        # XCD (block id % 8) by 1/8 of them.
        num_k_tiles = K // TILE_K
        KROT_X = v.krot_x
        KROT = v.krot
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

        def dma_resource(src_iter, num_bytes, byte_offset, k_end=None, zext=False):
            base = fx.add_offset(
                fx.recast_iter(fx.Uint8, src_iter),
                (
                    fx.Int64(fx.Uint32(byte_offset))
                    if const_expr(zext)
                    else _i64(byte_offset)
                ),
            )
            # Keep the original end address, including empty tail halves.
            remaining = num_bytes - byte_offset
            if const_expr(not (RING4 and k_end is not None)):
                # RING4's A / B: below k_end the bytes left are positive
                # (k_end <= K <= a_rows * K; preshuffled 16 * K <= b_rows * K),
                # and the select below zeroes the rest, so no clamp.
                remaining = (remaining > 0).select(remaining, fx.Int32(0))
            if const_expr(
                k_end is not None and (K <= 2048 or ONE_M_TILE or RING4 or SPLIT)
            ):
                # The last trip's A/B prefetch past K reads nothing: a zero-size
                # descriptor, same vmcnt. Split-K: past the split's last tile,
                # whose next tiles the split epilogue's vmcnt(0) would wait for.
                # Full tiles at K > 2048 skip the select: it costs more there
                # than the bytes it saves.
                remaining = (byte_offset < k_end).select(remaining, fx.Int32(0))
            return rocdl.get_buffer_rsrc(
                rocdl.make_buffer_ptr(base, num_records_bytes=remaining)
            )

        # Include row-stride gaps, but stop at the last valid row/column.
        C = rocdl.make_buffer_tensor(
            C_2d, num_records_bytes=((a_rows - 1) * N + b_rows) * 2
        )

        buffer_copy_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), element_type)
        lds_copy_atom = fx.make_copy_atom(fx.UniversalCopy128b(), element_type)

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
        if const_expr(RING4):
            # Ring slots 2 and 3 are the A_b and B_r tiles, which RING4's
            # half-M half-N body never needs otherwise.
            a_t_ptrs = a_t_ptrs + a_b_ptrs
            b_l_ptrs = b_l_ptrs + b_r_ptrs
        # C rows [32 * i, 32 * i + 32) are staged in lds_tiles[i].
        c_rows_ptrs = [t.c_rows.peek().ptr for t in lds_tiles]
        if const_expr(HALF_M and HALF_N_STATIC):
            # Only A_t and B_l are DMA targets, and at most 128 C rows are
            # staged: staging them there too leaves A_b and B_r unallocated
            # (about 70 KB of LDS, two WGs per CU).
            c_rows_ptrs = [c_rows_ptrs[i] for i in (0, 2, 4, 5, 1, 3, 6, 7)]
        scale_a_lds_ptrs = [
            lds_storage.scale_a0.peek().ptr,
            lds_storage.scale_a1.peek().ptr,
        ]
        if const_expr(RING4):
            scale_a_lds_ptrs = scale_a_lds_ptrs + [
                lds_storage.scale_a2.peek().ptr,
                lds_storage.scale_a3.peek().ptr,
            ]

        # ScaleB still needs a global descriptor for the two scalar K-tile loads.
        scaleB_rsrc = _buffer_resource(
            argScaleB,
            num_records_bytes=ceildiv(N, 128) * scaleA_stride * 4,
        )

        # LDS write (DMA) and read (MFMA operand) layouts of an A or plain-B
        # tile. Dual padding instead of a swizzle: every 8 rows are padded by
        # 16 bytes and every 16 rows by another 32.
        _wr = fx.make_layout(
            ((8, 2, BLOCK_M // 16), BLOCK_K),
            ((BLOCK_K, 8 * BLOCK_K + 16, 2 * (8 * BLOCK_K + 16) + 32), 1),
        )
        _rd = fx.make_layout(
            ((2, BLOCK_M // 16, 8), (32, BLOCK_K // 32)),
            ((8 * BLOCK_K + 16, 2 * (8 * BLOCK_K + 16) + 32, BLOCK_K), (1, 32)),
        )
        ldsA_t_wr = [fx.make_view(p, _wr) for p in a_t_ptrs]
        ldsA_b_wr = [fx.make_view(a_b_ptrs[0], _wr), fx.make_view(a_b_ptrs[1], _wr)]
        ldsA_t_rd = [fx.make_view(p, _rd) for p in a_t_ptrs]
        ldsA_b_rd = [fx.make_view(a_b_ptrs[0], _rd), fx.make_view(a_b_ptrs[1], _rd)]
        # Preshuffled B lands in LDS in its global order, so only its read
        # layout differs (its DMA does not use _wr).
        if const_expr(preshuffle_b):
            # Global [N//16, K//128, 4k2, 2k1, 16n0, 16k0]; a 128x128 LDS tile
            # holds [8n1, 4k2, 2k1, 16n0, 16k0]. k_perm still assigns each MFMA
            # lane the same contiguous 32 K values.
            _b_rd = fx.make_layout(
                ((16, BLOCK_N // 16), (16, BLOCK_K // 16)),
                ((16, BLOCK_K * 16), (1, 256)),
            )
        else:
            _b_rd = _rd
        ldsB_l_wr = [fx.make_view(p, _wr) for p in b_l_ptrs]
        ldsB_r_wr = [fx.make_view(b_r_ptrs[0], _wr), fx.make_view(b_r_ptrs[1], _wr)]
        ldsB_l_rd = [fx.make_view(p, _b_rd) for p in b_l_ptrs]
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
        # The scaled MFMA's own K order, k_perm = ((16, 2), 4):((1, 64), 16),
        # gives each lane 32 K values in two 16-value segments. Here each lane
        # takes 32 consecutive K values instead. Both operands get the same
        # permutation, A.view(16, 2, 4, 16).permute(0, 2, 1, 3), so the dot
        # products are unchanged.
        k_perm = fx.make_layout((32, 4), (1, 32))
        # 4 waves along the MMA's M (operand A, physical B: 4 N groups) and 2
        # along its N (operand B, physical A: 2 M groups).
        tiled_mma = fx.make_tiled_mma(
            mma_atom, fx.make_layout((4, 2, 1), (1, 4, 0)), (None, None, k_perm)
        )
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
        # ScaleA is [K / 128, M]: each K tile needs the 256 scales of the WG's
        # rows. Each of the 512 lanes loads one dword, so every LDS slot holds
        # two copies of the 256 scales (wave_m selects the copy).
        scaleA_iter = argScaleA
        scaleA_num_bytes = M * scaleA_stride * 4
        lane_id = tid % 64
        wave_m = wave_id // 4
        scale_a_lds = [
            fx.make_view(p, fx.make_layout(512, 1)) for p in scale_a_lds_ptrs
        ]
        scale_lds_copy_atom = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32)
        scale_wave_dst_offset = rocdl.readfirstlane(T.i32, (tid * 4).ir_value())

        def _scale_dst_ptr(root_view, byte_offset):
            return _lds_byte_ptr(fx.get_iter(root_view), byte_offset)

        # FULL_SA: slot j = s * 128 + (wave_m * 16 + lane % 16) * 4 + b * 2 + m0
        # holds tile row b * 128 + s * 64 + m0 * 32 + wave_m * 16 + lane % 16,
        # so one ds_read_b128 per M slice s gives a lane its four scales
        # (top/bottom half x m0) instead of two ds_read2_b32.
        FULL_SA = v.full_sa
        if const_expr(FULL_SA):
            sa_j = tid % TILE_M
            scale_row = (
                (sa_j % 4) // 2 * BLOCK_M
                + sa_j // 128 * (BLOCK_M // M_SLICES)
                + sa_j % 2 * 32
                + (sa_j // 4) % 32
            )
        elif const_expr(SHORT_SA):
            # Slots 128..255 of a copy repeat rows 0..127; nothing reads them.
            sa_j = tid % TILE_M
            scale_row = (sa_j % 4) // 2 * 64 + sa_j % 2 * 32 + (sa_j // 4) % 32
        else:
            scale_row = tid % TILE_M
        scale_lane_src_offset = scale_row * 4
        scale_src_tile_base = bid_x * TM * 4

        def scale_a_rsrc(ki):
            # RING4: the offset is non-negative (zero extension, no s_ashr per
            # descriptor).
            return dma_resource(
                scaleA_iter,
                scaleA_num_bytes,
                scale_src_tile_base + kmap(ki) * M * 4,
                zext=RING4,
            )

        def async_copy_scale_a(lds_idx, ki, rsrc=None):
            scale_dst = _scale_dst_ptr(scale_a_lds[lds_idx], scale_wave_dst_offset)
            if const_expr(rsrc is None):
                rsrc = scale_a_rsrc(ki)
            rocdl.raw_ptr_buffer_load_lds(
                rsrc,
                scale_dst,
                fx.Int32(4),
                scale_lane_src_offset,
                fx.Int32(0),
                fx.Int32(0),
                fx.Int32(0),
            )

        # ScaleB uses inline s_buffer_load_dword: the LLVM of ROCm 7.x (FlyDSL
        # 0.5.3) drops the MachineMemOperand in
        # SITargetLowering::lowerSBuffer(), so it cannot tell which buffer the
        # load reads and adds an s_waitcnt vmcnt(0) before each. Upstream
        # llvm.amdgcn.ptr.s.buffer.load fixes this. LLVM counts no lgkmcnt for
        # the asm loads, so the kernel places their waits by hand (the op test
        # screens the ISA for early uses).
        def load_scale_b(ki, left_only=False):
            # Narrow tiles' and mixed grids' bid_y counts 128-column ScaleB rows.
            row_stride = scaleA_stride if (NARROW or MIXED) else scaleB_elems
            addr = (bid_y * row_stride + kmap(ki)) * 4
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
            """FULL_SA: M slice m_slice's [top m0=0, top m0=1, bottom m0=0, bottom m0=1].
            SHORT_SA (m_slice 0): [s0 m0=0, s0 m0=1, s1 m0=0, s1 m0=1]."""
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
            # Per-lane fragment shapes (M_SLICES = PHASE_M_REP = N_REP = 2):
            #   frag_A [Kval, Mrep, Krep]: (32,2,1) fp8 -> 16 dwords
            #   frag_B [Kval, Nrep, Krep]: (32,2,1) fp8 -> 16 dwords
            #   frag_C [Cval, Nrep, Mrep]: (4,2,4) f32  -> 32 dwords/quadrant
            #   frag_P [Cval, Nrep, Mrep]: (4,2,2) f32  -> 16 dwords
            # A storage is reused across M slices; both B fragments and all four
            # C quadrants stay live. One P FIFO is reused across slices and
            # quadrants. dq_scale_a has M0_LIVE f32 values; dq_scale_b is one
            # wave-uniform scalar.

            # frag_P holds the previous phase's unscaled K128 dot product;
            # dq_scale_a/b and dq_m_slice describe that partial, not the current
            # A/B. It is retired into frag_C with FP32 FMAs before frag_P takes
            # the current phase's MFMA, which starts from a zero accumulator.
            # The sched_barriers keep each group of 4 FMAs (one v_mul_f32 for the
            # scale, then 4 v_fmac_f32) next to the MFMA that hides them; the
            # launch's -packed-fp32-ops keeps the FMAs unpacked. WG sync stays in
            # the caller.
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
                if const_expr(RING4):
                    # The ring slot a DMA overwrites was last read three
                    # barriers or more earlier, so the reads issued in this
                    # wave's memory interval may complete under the barrier
                    # wait; the wait after it still precedes every use.
                    rocdl.s_barrier()
                    rocdl.s_waitcnt(lgkmcnt=0)
                else:
                    rocdl.s_waitcnt(lgkmcnt=0)
                    rocdl.s_barrier()
                rocdl.sched_barrier(0)

            def end_compute_phase():
                rocdl.sched_barrier(0)
                rocdl.s_barrier()
                rocdl.sched_barrier(0)

            def compute_phase(
                live,
                pend,
                frag_C,
                frag_B,
                scale_a,
                scale_b,
                m_slice,
                sync=False,
                end_vmcnt=None,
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
                end_vmcnt (FEWER_BAR): a vmcnt wait before the end barrier.
                """
                if const_expr(live or sync):
                    begin_compute_phase()
                    if const_expr(live):
                        do_gemm(
                            pend[0], frag_B, frag_A_t, pend[2], pend[3], pend[1], N_LIVE
                        )
                        pend = (frag_C, m_slice, scale_a, scale_b)
                    if const_expr(end_vmcnt is not None):
                        rocdl.sched_barrier(0)
                        rocdl.s_waitcnt(vmcnt=end_vmcnt)
                    end_compute_phase()
                return pend

            _s2r_Bl = [s2r_src0_B_l, s2r_src1_B_l] + [
                copy_b.partition_S(v) for v in ldsB_l_rd[2:]
            ]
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

            dma_aT_dst = [dma_dst_ptr(v, _a_wave_off_bytes) for v in ldsA_t_wr]
            dma_aB_dst = [
                dma_dst_ptr(ldsA_b_wr[0], _a_wave_off_bytes),
                dma_dst_ptr(ldsA_b_wr[1], _a_wave_off_bytes),
            ]
            # Plain B uses A's LDS layout.
            dma_bL_dst = [dma_dst_ptr(v, _a_wave_off_bytes) for v in ldsB_l_wr]
            dma_bR_dst = [
                dma_dst_ptr(ldsB_r_wr[0], _a_wave_off_bytes),
                dma_dst_ptr(ldsB_r_wr[1], _a_wave_off_bytes),
            ]

            k_end_bytes = (k_last * BLOCK_K if SPLIT else K) * _elem_bytes

            def a_dma_rsrc(ki):
                return dma_resource(
                    a_iter,
                    a_num_bytes,
                    fx.Int32(kmap(ki)) * BLOCK_K * _elem_bytes,
                    k_end_bytes,
                )

            def b_dma_rsrc(ki):
                byte_offset = fx.Int32(kmap(ki)) * BLOCK_K * _elem_bytes
                k_end = k_end_bytes
                if const_expr(preshuffle_b):
                    # Each 16-row group stores its K tile as one 16x128-byte block.
                    byte_offset = byte_offset * 16
                    k_end = k_end * 16
                return dma_resource(b_iter, b_num_bytes, byte_offset, k_end)

            a_aux, b_aux = v.a_aux, v.b_aux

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

            # a_rsrc: a descriptor prebuilt by a_dma_rsrc(ki), built here if None.
            def async_copy_At(lds_idx, ki, a_rsrc=None):
                if const_expr(a_rsrc is None):
                    a_rsrc = a_dma_rsrc(ki)
                if const_expr(m_live <= 32):
                    raw_g2s(
                        a_rsrc,
                        dma_aT_dst[lds_idx],
                        0,
                        a_aux,
                        4,
                        a_t_dword_src_offsets,
                    )
                else:
                    raw_g2s(a_rsrc, dma_aT_dst[lds_idx], 0, a_aux)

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
            # Split-K: this split's tiles from k_first (even) on.
            async_copy_scale_a(lds_idx=0, ki=k_first if SPLIT else fx.Int32(0))
            rocdl.sched_barrier(0)
            async_copy_Bl(lds_idx=0, ki=k_first)
            rocdl.sched_barrier(0)
            async_copy_At(lds_idx=0, ki=k_first)
            rocdl.sched_barrier(0)
            async_copy_Br(lds_idx=0, ki=k_first)
            rocdl.sched_barrier(0)
            async_copy_Ab(lds_idx=0, ki=k_first)
            rocdl.sched_barrier(0)
            # Live-rows bodies: tile 0's ScaleB s_buffer_load is issued with tile
            # 0's DMAs, so its cold latency hides under theirs instead of under
            # the lgkmcnt(0) before the loop, which each wave group waits in turn.
            # Full tiles gain nothing from it.
            sb0_early = None
            if const_expr(HALF_M):
                sb0_early = load_scale_b(
                    ki=k_first if SPLIT else fx.Int32(0), left_only=HALF_N
                )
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
            vm_load_cnt_a = 2
            vm_load_cnt_b = 2
            vm_load_cnt_scale_a = 1
            # The half-N body issues no B_r DMA, the live-rows bodies no A_b DMA.
            vm_load_cnt_br = 0 if HALF_N else vm_load_cnt_b
            vm_load_cnt_ab = 0 if HALF_M else vm_load_cnt_a

            def issue_tile1():
                rocdl.sched_barrier(0)
                async_copy_scale_a(lds_idx=1, ki=k_first + 1 if SPLIT else fx.Int32(1))
                rocdl.sched_barrier(0)
                async_copy_At(lds_idx=1, ki=k_first + 1)
                rocdl.sched_barrier(0)
                async_copy_Bl(lds_idx=1, ki=k_first + 1)
                rocdl.sched_barrier(0)
                async_copy_Br(lds_idx=1, ki=k_first + 1)
                rocdl.sched_barrier(0)

            def issue_ring_tiles():
                # Tiles 2 .. DIST-1 into ring slots nothing has read yet.
                for slot in range_constexpr(2, DIST):
                    async_copy_scale_a(
                        lds_idx=slot, ki=k_first + slot if SPLIT else fx.Int32(slot)
                    )
                    rocdl.sched_barrier(0)
                    async_copy_At(lds_idx=slot, ki=k_first + slot)
                    rocdl.sched_barrier(0)
                    async_copy_Bl(lds_idx=slot, ki=k_first + slot)
                    rocdl.sched_barrier(0)

            # RING4: tiles 1 .. DIST-1 (slots nothing reads yet) are issued under
            # tile 0's DMA latency, before the tile-0 wait, instead of after the
            # first prologue barrier: their issue leaves the path into the loop
            # and tile 1 lands before TL s0(0)'s end wait needs it.
            ring_cnt = 0
            if const_expr(RING4):
                issue_tile1()
                issue_ring_tiles()
                ring_cnt = (DIST - 2) * (
                    vm_load_cnt_scale_a + vm_load_cnt_a + vm_load_cnt_b
                )
            # Offset the two groups of four waves by one stage. The lower group
            # closes this unmatched barrier after the final FIFO drain.
            if wave_id >= 4:
                rocdl.s_barrier()

            # Tile 0's B_r and A_b DMAs, the last issued, may stay in flight
            # (RING4: and the later tiles').
            vmcnt = vm_load_cnt_br + vm_load_cnt_ab
            if const_expr(RING4):
                vmcnt = (
                    vmcnt
                    + vm_load_cnt_scale_a
                    + vm_load_cnt_a
                    + vm_load_cnt_b
                    + vm_load_cnt_br
                    + ring_cnt
                )
            rocdl.s_waitcnt(vmcnt=vmcnt)
            rocdl.s_barrier()

            if const_expr(not RING4):
                issue_tile1()

            vmcnt = (
                vm_load_cnt_scale_a
                + vm_load_cnt_a
                + vm_load_cnt_b
                + vm_load_cnt_br
                + ring_cnt
            )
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
                if const_expr(FULL_SA or SHORT_SA):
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
                k_first if SPLIT else fx.Int32(0), scale_b=sb0_early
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
            if const_expr(num_tiles == SLOTS):
                loop_end = fx.Int32(
                    _llvm.inline_asm(
                        T.i32,
                        [],
                        f"s_mov_b32 $0, {SLOTS}",
                        "=s",
                        has_side_effects=False,
                    )
                )
            # One trip (K=256, RING4 at K=512): every k+1 A_b reload and k+DIST
            # DMA of the loop lies past K. Zero-size loads still pay VMEM issue
            # and vmcnt slots, so none is issued, and BL s1's wait waits for
            # every load.
            ONE_TRIP = v.one_trip
            # FEWER_BAR (RING4): each wave waits for tile k+1 before TL s0's end
            # barrier (k+1 was issued DIST-1 tiles earlier; only k+2's DMAs may
            # stay in flight), so BL s1's dead barrier pair becomes one barrier:
            # the other wave group's wait precedes the barrier this group passes
            # before reading k+1 (the groups run one barrier apart). k+DIST's
            # DMAs go to the slot tile k-1 used, read before tile k began.
            FEWER_BAR = v.fewer_bar
            # BAR4 (two live slices): each wave waits for tile k+1 before TL
            # s0's end barrier (only k+2's DMAs in flight; k+3's are issued
            # after it), so the other group's wait precedes this group's TL s1
            # begin barrier, and the extra barrier after TL s1 goes: four
            # barriers per K tile, the two groups strictly alternating.
            BAR4 = v.bar4
            # EARLY_S1_RD (the SHORT_SA bodies): M slice 1's A_t and ScaleA
            # reads go ahead of the k+DIST DMAs, so their LDS latency starts
            # before the DMA issue instead of after it.
            EARLY_S1_RD = v.early_s1_rd
            # SA_IN_R (RING4, one live slice): ScaleA(k+DIST)'s descriptor and
            # DMA leave the DMA interval (k+DIST's A_t / B_l descriptors and
            # DMAs, the longest of a tile's three intervals) for the read
            # interval after B_l(k+1)'s reads. Its slot was last read in tile
            # k-1's read interval, and the k+1 vmcnt wait after it still finds
            # k+DIST's five loads the last issued.
            SA_IN_R = v.sa_in_r
            # The last live phase of a K tile: its partial crosses the loop edge
            # and is drained after the loop. The live-rows bodies' bottom-half
            # phases are dead.
            if const_expr(HALF_M):
                LAST_C = frag_C_tl if HALF_N else frag_C_tr
            else:
                LAST_C = frag_C_bl if HALF_N else frag_C_br
            LAST_M = SLICES_LIVE - 1
            loop_begin = 0
            if const_expr(SPLIT):
                loop_begin = k_first
                # Opaque bound: a split of one trip would otherwise be
                # flattened as K=256 is.
                loop_end = fx.Int32(
                    _llvm.inline_asm(
                        T.i32,
                        [k_last.ir_value()],
                        "s_mov_b32 $0, $1",
                        "=s,s",
                        has_side_effects=False,
                    )
                )
            for kidx in range(loop_begin, loop_end, SLOTS):
                kiter = fx.Int32(kidx)

                # One K tile k of the full-size two-slot body (repeated for every
                # unroll_idx); other bodies drop phases and recount the waits.
                # Ahs = A[half h, M slice s]; B0/B1 = left/right; SA = ScaleA.
                # Slots: t = tick (k % SLOTS), u = tock (the next slot); operands
                # are tile k's unless noted. DOT: the phase's 4 MFMAs. DQ: the 16
                # FMAs that retire (dequantize) the previous phase's frag_P. LR:
                # LDS reads. AC: async copies (DMAs) into LDS, which precede the
                # phase's begin barrier with the LDS reads.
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
                # vmcnt(6): the six k+2 A/B DMAs may stay in flight.
                # TL s0 also loads two ScaleB SGPRs (SMEM, not LDS/AC).
                # For even k, prefetch_first_phase issues TL s0's loads at the end
                # of the previous iteration (or before the loop for k = 0).
                # B0(k=0) is read in the prologue; the first DQ retires zero.
                # BR s1's pending partial is retired by the next TL s0, or the epilogue.
                # The half-N body has no TR / BR phases: TL retires in BL and BL in
                # the next TL, so every sum keeps its order. The live-rows bodies
                # issue B0(t,k+2) after TL s0 and, with one live M slice, A0 and
                # SA (t,k+2) there too, and ScaleA(k+2) after TL s1 otherwise.
                # RING4 runs four tiles a trip over four slots: tile k+DIST goes
                # to slot (t+DIST)%4 and u = (t+1)%4.

                pend = (LAST_C, LAST_M, fifo_scale_a_1, fifo_scale_b_1)
                for unroll_idx in range_constexpr(SLOTS):
                    tick = unroll_idx
                    tock = (unroll_idx + 1) % SLOTS
                    ki = kiter + unroll_idx
                    # The ring slot of this tile's k+DIST DMAs.
                    kd_slot = (tick + DIST) % SLOTS
                    # ONE_TRIP: tile k+DIST (and the A_b reload of k+1) past K
                    # is not issued at all.
                    KD_LIVE = not ONE_TRIP or unroll_idx + DIST < num_tiles
                    T2_LIVE = not ONE_TRIP or unroll_idx + 2 < num_tiles
                    # FULL_SA: M slice 1's scales, read during M slice 0.
                    sa4_s1 = None
                    # EARLY_S1_RD: M slice 1's ScaleA, read during M slice 0.
                    early_sa_s1 = None
                    for m_slice in range_constexpr(2):
                        slice_live = m_slice < SLICES_LIVE
                        if const_expr(unroll_idx == 0 and m_slice == 0):
                            mfma_scaleA = pre_scale_a
                            mfma_scaleB = pre_scale_b
                        elif const_expr(EARLY_S1_RD and m_slice == 1):
                            mfma_scaleA = early_sa_s1
                        elif const_expr(slice_live):
                            lds_rd_At(tick, m_slice)
                            if const_expr(SHORT_SA and m_slice == 0):
                                # Placeholder: replaced in pend after TL s0 by
                                # the b128 read issued with A_t s1.
                                mfma_scaleA = Vec.filled(M0_LIVE, 0.0, fx.Float32)
                            elif const_expr(not FULL_SA):
                                mfma_scaleA = lds_rd_scale_a(tick, 0, m_slice)
                            elif const_expr(m_slice == 0):
                                # Placeholder, as in prefetch_first_phase.
                                mfma_scaleA = Vec.filled(M0_LIVE, 0.0, fx.Float32)
                            else:
                                sa4 = sa4_s1
                                mfma_scaleA = sa_half(sa4, 0)
                        if const_expr(m_slice == 0 and unroll_idx >= 1):
                            mfma_scaleB = load_scale_b(ki=ki, left_only=HALF_N)
                            if const_expr(not ONE_TRIP or unroll_idx + 1 < num_tiles):
                                async_copy_Ab(lds_idx=tock, ki=ki + 1)
                        rocdl.sched_barrier(0)

                        # TL
                        end_vmcnt = None
                        if const_expr(FEWER_BAR and m_slice == (0 if BAR4 else LAST_M)):
                            # Only tile k+2's DMAs (and, two live slices, B_l of
                            # k+DIST, issued after TL s0) may stay in flight.
                            end_vmcnt = (DIST - 2) * (
                                vm_load_cnt_a
                                + vm_load_cnt_b
                                + vm_load_cnt_br
                                + vm_load_cnt_scale_a
                            ) * (1 if T2_LIVE else 0) + (
                                vm_load_cnt_b if (m_slice == 1 and KD_LIVE) else 0
                            )
                        pend = compute_phase(
                            slice_live,
                            pend,
                            frag_C_tl,
                            frag_B_l,
                            mfma_scaleA,
                            mfma_scaleB[0],
                            m_slice,
                            end_vmcnt=end_vmcnt,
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
                            if const_expr(preshuffle_b and KD_LIVE):
                                b_rsrc_k2 = b_dma_rsrc(ki + DIST)
                            if const_expr(EARLY_S1_RD):
                                rocdl.sched_barrier(0)
                                lds_rd_At(tick, 1)
                                sa4 = lds_rd_scale_a4(tick, 0)
                                pend = (pend[0], pend[1], sa_half(sa4, 0), pend[3])
                                early_sa_s1 = sa_half(sa4, 1)
                            if const_expr(EARLY_DMA and KD_LIVE):
                                # Every wave's reads of B_l[tick] (and, with one
                                # live slice, of A_t and ScaleA[tick]) completed at
                                # TL s0's begin wait.
                                rocdl.sched_barrier(0)
                                async_copy_Bl(
                                    lds_idx=kd_slot, ki=ki + DIST, b_rsrc=b_rsrc_k2
                                )
                                if const_expr(BAR4):
                                    # k+DIST's A_t / ScaleA descriptors are built
                                    # here, in the lighter interval, not in TL s1's.
                                    a_rsrc_kd = a_dma_rsrc(ki + DIST)
                                    sa_rsrc_kd = scale_a_rsrc(ki + DIST)
                                if const_expr(SLICES_LIVE == 1):
                                    async_copy_At(lds_idx=kd_slot, ki=ki + DIST)
                                    if const_expr(not SA_IN_R):
                                        async_copy_scale_a(
                                            lds_idx=kd_slot, ki=ki + DIST
                                        )
                        elif const_expr(BAR4):
                            pass  # issued after B_l(k+1)'s reads, below
                        elif const_expr(
                            not (EARLY_DMA and SLICES_LIVE == 1) and KD_LIVE
                        ):
                            async_copy_At(lds_idx=kd_slot, ki=ki + DIST)
                            if const_expr(EARLY_DMA):
                                async_copy_scale_a(lds_idx=kd_slot, ki=ki + DIST)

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
                            if const_expr(not EARLY_DMA and KD_LIVE):
                                async_copy_Bl(
                                    lds_idx=kd_slot, ki=ki + DIST, b_rsrc=b_rsrc_k2
                                )
                        elif const_expr(not FEWER_BAR):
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
                        if const_expr(BAR4 and m_slice == 1):
                            rocdl.sched_barrier(0)
                        elif const_expr(FEWER_BAR and m_slice == 1):
                            # One barrier: every wave's k+1 wait precedes it.
                            rocdl.sched_barrier(0)
                            rocdl.s_barrier()
                            rocdl.sched_barrier(0)
                        else:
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
                            if const_expr(KD_LIVE):
                                async_copy_Br(
                                    lds_idx=kd_slot, ki=ki + DIST, b_rsrc=b_rsrc_k2
                                )
                        else:
                            lds_rd_Bl(lds_idx=tock)
                            if const_expr(SA_IN_R and KD_LIVE):
                                rocdl.sched_barrier(0)
                                async_copy_scale_a(lds_idx=kd_slot, ki=ki + DIST)
                            if const_expr(BAR4 and KD_LIVE):
                                # B_l(k+1)'s reads go ahead of k+DIST's A_t /
                                # ScaleA DMAs.
                                rocdl.sched_barrier(0)
                                async_copy_At(
                                    lds_idx=kd_slot, ki=ki + DIST, a_rsrc=a_rsrc_kd
                                )
                                async_copy_scale_a(
                                    lds_idx=kd_slot, ki=ki + DIST, rsrc=sa_rsrc_kd
                                )
                            if const_expr(not EARLY_DMA):
                                rocdl.sched_barrier(0)
                                if const_expr(not ONE_TRIP):
                                    async_copy_scale_a(lds_idx=kd_slot, ki=ki + DIST)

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
                # (K=256, RING4 K=512) omits it statically. Longer loops keep it:
                # a runtime branch or a peeled last iteration both spill over 200
                # VGPRs.
                if const_expr(num_tiles > SLOTS):
                    pre_scale_a, pre_scale_b = prefetch_first_phase(kiter + SLOTS)
            # Drain the last live phase's partial using the state the loop carries out.
            for m0 in range_constexpr(M0_LIVE):
                for n0 in range_constexpr(N_LIVE):
                    cs = LAST_C[None, n0, LAST_M * PHASE_M_REP + m0]
                    scale = Vec(fifo_scale_a_1)[m0] * fifo_scale_b_1
                    scale_vec = Vec.filled(4, scale, fx.Float32)
                    cs.store(fx.fma(frag_P[None, n0, m0].load(), scale_vec, cs.load()))
            if wave_id < 4:
                rocdl.s_barrier()

            # C rows this WG stores (the split, narrow and 32 / 64-row short
            # tiles skip 32-row blocks past it).
            c_rows_live = a_rows
            C_out = C
            if const_expr(SPLIT):
                # Publish this split's fp32 partial, count in on the tile's
                # ticket, and let the last arrival fold all partials in split
                # order (wait-free, deterministic); the others end there.
                if const_expr(num_tiles > SLOTS):
                    # The last trip's ScaleB prefetch (inline asm, which LLVM
                    # does not count) is dead here; LLVM reused its SGPRs for
                    # the partial-store descriptor while the load could still
                    # land (N=8, K=2048). As inputs of this wait they stay
                    # allocated until the load is known complete.
                    _llvm.inline_asm(
                        None,
                        [Vec(pre_scale_b)[i].ir_value() for i in range(2)],
                        "s_waitcnt lgkmcnt(0)",
                        "s,s",
                        has_side_effects=True,
                    )
                # A split's slot holds only its live (quadrant, repeat, n0)
                # groups of 512 lanes x 16 bytes, so a tile's partials are one
                # dense run (m_live 64 half-N: 32 KB a split, not 256 KB). The
                # host sizes the workspace from the same groups.
                ws_groups = split_ws_groups(plan, N)
                # The quadrants the body covers, live rows or not.
                ws_quads = [0, 2] if HALF_N else [0, 1, 2, 3]
                WS_SLOT = len(ws_groups) * 512 * 16
                ws_base = fx.add_offset(
                    fx.recast_iter(fx.Uint8, argWs),
                    fx.Int64(tile_id) * (SPLITS * WS_SLOT),
                )
                # Publication across XCDs relies on the cache-policy bits, not
                # on atomic orderings: partials are stored and folded with sc1
                # (agent scope, written through to memory and read from it,
                # past each XCD's L2), and the s_waitcnt vmcnt(0) below makes
                # every store complete before the ticket's atomic. Keep both.
                WS_AUX = 16
                ws_aux = ir.IntegerAttr.get(ir.IntegerType.get_signless(32), WS_AUX)
                soff0 = fx.Int32(0).ir_value()
                frags_all = [frag_C_tl, frag_C_tr, frag_C_bl, frag_C_br]
                row_lane = wave_m * 16 + lane_id % 16
                lane_off = tid * 16

                def ws_offset(s, q, m, n0, skip_own=False):
                    g = ws_groups.index((q * 4 + m) * 2 + n0)
                    off = lane_off + (s * WS_SLOT + g * 512 * 16)
                    row = (q // 2) * BLOCK_M + m * 32 + row_lane
                    # Rows past M: an out-of-range offset drops the store and
                    # zeroes the load.
                    ok = row < a_rows
                    if const_expr(skip_own):
                        # The folder's own partial is still in its registers.
                        ok = ok & (split_id != s)
                    return ok.select(off, fx.Int32(OOB_OFFSET)).ir_value()

                ws_st_rsrc = rocdl.get_buffer_rsrc(
                    rocdl.make_buffer_ptr(ws_base, num_records_bytes=SPLITS * WS_SLOT)
                )
                # A wave holds 16-row slabs (row half qm, repeat m): slabs past
                # M are skipped whole, slabs at or past m_live statically.
                wave_m_s = fx.Int32(rocdl.readfirstlane(T.i32, wave_m.ir_value()))

                def slab_live(qm, m):
                    return qm * BLOCK_M + m * 32 < m_live

                for qm in range_constexpr(2):
                    for m in range_constexpr(4):
                        if const_expr(not slab_live(qm, m)):
                            continue
                        if qm * BLOCK_M + m * 32 + wave_m_s * 16 < a_rows:
                            for q in ws_quads:
                                if const_expr(q // 2 == qm):
                                    for n0 in range_constexpr(2):
                                        rocdl.raw_ptr_buffer_store(
                                            frags_all[q][None, n0, m].load().ir_value(),
                                            ws_st_rsrc,
                                            ws_offset(split_id, q, m, n0),
                                            soff0,
                                            aux=ws_aux,
                                        )
                rocdl.s_waitcnt(vmcnt=0)
                # C's pointer is a kernarg load (not preloaded) that LLVM sank
                # to its only use, the last split's C store: ~700 cycles after
                # the fold. An asm use here keeps it in SGPRs from the
                # publication on, its latency under the partial-store ack.
                _llvm.inline_asm(
                    None,
                    [fx.ptrtoint(argC).ir_value()],
                    "; c ptr $0",
                    "s",
                    has_side_effects=True,
                )
                rocdl.s_barrier()
                # One ticket word per 128-byte line: the S splits of a tile hit
                # one word at about the same time, and adjacent tiles' words on
                # one line serialized each other's atomics.
                tk_ptr = fx.add_offset(
                    argTk, argPar * TICKET_HALF + tile_id * TICKET_STRIDE
                )
                flag_ptr = fx.recast_iter(fx.Int32, scale_a_lds_ptrs[0])
                if tid == 0:
                    arrived0 = fx.atomic_add(
                        tk_ptr, fx.Int32(1), syncscope=rocdl.SyncScope.Agent
                    )
                    fx.ptr_store(arrived0, flag_ptr)
                    if arrived0 == SPLITS - 1:
                        # Last arrival: reset the ticket for the next launch.
                        fx.atomic_xchg(
                            tk_ptr, fx.Int32(0), syncscope=rocdl.SyncScope.Agent
                        )
                # A fencing barrier: lane 0's atomic result reaches every wave
                # through LDS (no loads are in flight here).
                fx.barrier()
                arrived = fx.Int32(
                    rocdl.readfirstlane(T.i32, fx.ptr_load(flag_ptr).ir_value())
                )
                is_last = arrived == SPLITS - 1
                # This launch counts on ticket half argPar and zeroes the other,
                # which the next launch on this buffer counts on (the host
                # alternates argPar): a ticket an interrupted launch left
                # non-zero is in the half the following launch zeroes. Tile 0's
                # non-last splits zero it (one store a lane, idempotent) once
                # their ticket is in, off every critical path.
                if (tile_id == 0) & (arrived != SPLITS - 1):
                    tk_clr_base = fx.add_offset(
                        fx.recast_iter(fx.Uint8, argTk),
                        fx.Int64((1 - argPar) * (TICKET_HALF * 4)),
                    )
                    tk_clr_rsrc = rocdl.get_buffer_rsrc(
                        rocdl.make_buffer_ptr(
                            tk_clr_base, num_records_bytes=TICKET_HALF * 4
                        )
                    )
                    # Lane t < 256 zeroes tile t's word (lanes past the half
                    # fall outside the descriptor).
                    rocdl.raw_ptr_buffer_store(
                        fx.Int32(0).ir_value(),
                        tk_clr_rsrc,
                        (tid * (TICKET_STRIDE * 4)).ir_value(),
                        soff0,
                        aux=ws_aux,
                    )
                # A non-last split has nothing left to do: end the wave here
                # (WG-uniform branch) instead of walking the fold and C
                # epilogue against zero-size descriptors. Past it, the
                # is_last selects always pick the last split's value; they
                # keep a non-last split safe if this exit is ever removed
                # (LLVM cannot see through the asm; SALU only).
                if arrived != SPLITS - 1:
                    _llvm.inline_asm(None, [], "s_endpgm", "", has_side_effects=True)
                ws_ld_rsrc = rocdl.get_buffer_rsrc(
                    rocdl.make_buffer_ptr(ws_base, num_records_bytes=SPLITS * WS_SLOT)
                )
                fold_rows = is_last.select(a_rows, fx.Int32(0))

                def fold_slab(qm, m):
                    if const_expr(not slab_live(qm, m)):
                        return
                    for q in ws_quads:
                        if const_expr(q // 2 == qm):
                            for n0 in range_constexpr(2):
                                own = Vec(frags_all[q][None, n0, m].load())
                                acc = None
                                for s in range_constexpr(SPLITS):
                                    part = Vec(
                                        rocdl.raw_ptr_buffer_load(
                                            T.vec(4, T.f32),
                                            ws_ld_rsrc,
                                            ws_offset(s, q, m, n0, True),
                                            soff0,
                                            aux=WS_AUX,
                                        )
                                    )
                                    mine = split_id == s
                                    part = Vec.from_elements(
                                        [
                                            mine.select(own[e], part[e])
                                            for e in range_constexpr(4)
                                        ],
                                        fx.Float32,
                                    )
                                    acc = part if s == 0 else acc + part
                                frags_all[q][None, n0, m].store(acc)

                def fold_slabs_below_m(qm):
                    for m in range_constexpr(4):
                        if qm * BLOCK_M + m * 32 + wave_m_s * 16 < fold_rows:
                            fold_slab(qm, m)

                for qm in range_constexpr(2):
                    live_m = [m for m in range(4) if slab_live(qm, m)]
                    if const_expr(not live_m):
                        continue
                    half_rows = min(m_live - qm * BLOCK_M, BLOCK_M)
                    # FOLD_BULK: when a row half's loads (own slot included)
                    # fit in flight together, one branch covers all its slabs
                    # if the half is wholly below M.
                    FOLD_BULK = (len(ws_quads) // 2) * 2 * len(live_m) * SPLITS <= 16
                    if const_expr(FOLD_BULK):
                        if qm * BLOCK_M + half_rows <= fold_rows:
                            for m in live_m:
                                fold_slab(qm, m)
                        else:
                            fold_slabs_below_m(qm)
                    else:
                        fold_slabs_below_m(qm)
                c_rows_live = is_last.select(a_rows, fx.Int32(0))
                C_out = rocdl.make_buffer_tensor(
                    C_2d,
                    num_records_bytes=is_last.select(
                        ((a_rows - 1) * N + b_rows) * 2, fx.Int32(0)
                    ),
                )

            # ---- epilogue store ----
            out_dtype = argC.dtype
            assert out_dtype in (fx.BFloat16, fx.Float16)
            # Mixed grids: a narrow tile stores only its left 128 columns.
            N_tail = N % TN != 0 or MIXED
            # In physical C, lane_id % 16 selects a row within the MFMA tile;
            # lane_group selects four consecutive columns in that row.
            pair_type = ir.Type.parse("!llvm.struct<(i32, i32)>")
            wave_n = wave_id % 4
            lane_group = lane_id // 16
            fragment_mode_0_repeat = TILE_N // 128

            c_stage_copy_atom = fx.make_copy_atom(fx.UniversalCopy128b(), out_dtype)
            # Non-temporal C stores (aux 2): nothing reads C back, and keeping it
            # out of L2 leaves room for A and B. nt beats sc1 and nt|sc1.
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
            c_pieces = fx.flat_divide(C_out, (1, 8))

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

            # DIRECT_C (half-N split-K, m_live <= 32: at most 32 live rows of
            # 128 columns): the last split stores its folded C straight from
            # registers, 16 bytes a lane, instead of staging it through LDS
            # behind two barriers. Same values and rounding as the staged
            # path. At 64 live rows the 32-byte row runs make staging faster.
            if const_expr(DIRECT_C):
                for qm in range_constexpr(2):
                    for row_repeat in range_constexpr(TILE_M // 64):
                        if const_expr(
                            qm * (BLOCK_M // C_ROWS_PER_TILE) + row_repeat
                            >= ceildiv(m_live, C_ROWS_PER_TILE)
                        ):
                            continue
                        if qm * BLOCK_M + row_repeat * 32 + wave_m_s * 16 < c_rows_live:
                            c_frag = (frag_C_tl, frag_C_bl)[qm]
                            acc_a = Vec(c_frag[None, 0, row_repeat].load())
                            acc_b = Vec(c_frag[None, 1, row_repeat].load())
                            packed_a = acc_a.to(out_dtype).bitcast(fx.Int32)
                            packed_b = acc_b.to(out_dtype).bitcast(fx.Int32)
                            swap0 = rocdl.permlane16_swap(
                                pair_type,
                                packed_a[0].ir_value(),
                                packed_b[0].ir_value(),
                                False,
                                False,
                            )
                            swap1 = rocdl.permlane16_swap(
                                pair_type,
                                packed_a[1].ir_value(),
                                packed_b[1].ir_value(),
                                False,
                                False,
                            )
                            packed = Vec.from_elements(
                                [
                                    fx.Int32(_llvm.extractvalue(T.i32, swap0, [0])),
                                    fx.Int32(_llvm.extractvalue(T.i32, swap1, [0])),
                                    fx.Int32(_llvm.extractvalue(T.i32, swap0, [1])),
                                    fx.Int32(_llvm.extractvalue(T.i32, swap1, [1])),
                                ],
                                fx.Int32,
                            )
                            c_row = (
                                qm * BLOCK_M
                                + row_repeat * 32
                                + wave_m * 16
                                + lane_id % 16
                            )
                            col = (
                                lane_group % 2 * 64 + wave_n * 16 + lane_group // 2 * 8
                            )
                            c_dst = c_pieces[0, None, c_row, col // 8]
                            staged = fx.make_fragment_like(c_dst)
                            staged.store(packed.bitcast(out_dtype))
                            pred = None
                            if const_expr(N_tail):
                                pred = fx.make_rmem_tensor(1, fx.Boolean)
                                pred[0] = col < c_cols_live
                            fx.copy(c_store_copy_atom, staged, c_dst, pred=pred)
                return

            # Before C overwrites the A/B tiles, every wave must be done
            # reading them, and the prefetch DMAs past K into them must land.
            # Split-K: already so at the ticket's barriers (vmcnt(0) before the
            # first, the loop's LDS reads consumed by its MFMAs).
            if const_expr(not SPLIT):
                rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
                fx.barrier()
            # Each wave store instruction writes two whole 512-byte rows:
            # lanes 0-31 one row, lanes 32-63 the next, each lane 8
            # contiguous 16-bit values. Wave w stores rows 4w..4w+3 of every
            # staged 32-row block. Narrow tiles: a row holds 128 columns, so
            # each store instruction writes four whole 256-byte rows.
            rows_per_store = 4 if NARROW else 2
            row_of_pair = lane_id // (64 // rows_per_store)
            lane_col = lane_id % (64 // rows_per_store) * 8
            rows_per_wave = C_ROWS_PER_TILE // 8

            def read_c_row(c_tile, pair):
                row_in_tile = (
                    wave_id * rows_per_wave + pair * rows_per_store + row_of_pair
                )
                c_src = c_stage_view(c_tile, row_in_tile, lane_col)
                staged = fx.make_fragment_like(c_src)
                fx.copy(c_stage_copy_atom, c_src, staged)
                return c_tile * C_ROWS_PER_TILE + row_in_tile, staged

            def write_c_row(c_row, staged):
                c_dst = c_pieces[0, None, c_row, lane_col // 8]
                pred = None
                if const_expr(N_tail):
                    # N % 8 == 0, so each 8-column piece is wholly in or out.
                    pred = fx.make_rmem_tensor(1, fx.Boolean)
                    pred[0] = lane_col < c_cols_live
                fx.copy(c_store_copy_atom, staged, c_dst, pred=pred)

            pairs_per_wave = rows_per_wave // rows_per_store

            def store_c_rows(c_tile):
                for pair in range_constexpr(pairs_per_wave):
                    write_c_row(*read_c_row(c_tile, pair))

            # Blocks past m_live hold padding rows only: they are neither staged
            # nor stored (their stores would all fall outside C's descriptor).
            c_blocks = ceildiv(m_live, C_ROWS_PER_TILE)
            # Split, narrow and the 32 / 64-row short tiles also skip, by a
            # branch on the WG-uniform live row count, blocks past M (a non-last
            # split: every block). 128-row short tiles
            # (every block below M except in the last M tile) stage and store
            # every block: without the branches the block reads are batched
            # ahead of the stores.
            SKIP_ROWS = v.skip_rows

            def store_c_blocks(lo, hi):
                if const_expr(TM == BLOCK_M):
                    # Every block's LDS read first (distinct registers, one
                    # wait), then the stores.
                    rows = [
                        read_c_row(c_tile, pair)
                        for c_tile in range(lo, min(hi, c_blocks))
                        for pair in range(pairs_per_wave)
                    ]
                    rocdl.sched_barrier(0)
                    for row in rows:
                        write_c_row(*row)
                    return
                for c_tile in range_constexpr(lo, min(hi, c_blocks)):
                    if const_expr(SKIP_ROWS):
                        if c_tile * C_ROWS_PER_TILE < c_rows_live:
                            store_c_rows(c_tile)
                    else:
                        store_c_rows(c_tile)

            # Staged in groups of 32-row blocks, each block in its own LDS tile:
            # group g is stored while group g + 1 is staged, so the store stream
            # starts after one group's staging instead of the whole tile's.
            # Full tiles: one block a group. Narrow and split tiles: one group
            # of all blocks, as on 64 KB of C the hand-offs cost more than the
            # overlap gains. 128-row short tiles: two groups of two.
            # The hand-off waits on LDS only: fx.barrier would also wait for the
            # earlier groups' global stores (vmcnt(0)).
            blocks_per_half = TILE_M // 2 // C_ROWS_PER_TILE
            if const_expr(TM == BLOCK_M):
                blocks_per_group = 2
            elif const_expr(NARROW or SPLIT):
                blocks_per_group = 2 * blocks_per_half
            else:
                blocks_per_group = 1
            # Each group: (quadrant_m, first row repeat, last row repeat + 1).
            if const_expr(blocks_per_group == 2 * blocks_per_half):
                c_groups = [
                    [
                        (qm, 0, blocks_per_half)
                        for qm in range(2)
                        if qm * blocks_per_half < c_blocks
                    ]
                ]
            else:
                c_groups = [
                    [(qm, lo, lo + blocks_per_group)]
                    for qm in range(2)
                    for lo in range(0, blocks_per_half, blocks_per_group)
                    if qm * blocks_per_half + lo < c_blocks
                ]
            quadrants_m = [(frag_C_tl, frag_C_tr), (frag_C_bl, frag_C_br)]

            def stage_c_group(g):
                for quadrant_m, rr_lo, rr_hi in c_groups[g]:
                    rr_hi = min(rr_hi, c_blocks - quadrant_m * blocks_per_half)
                    # The half-N body stages the left half only; the store's
                    # column predicate drops the right half's stale LDS bytes.
                    for quadrant_n in range_constexpr(1 if HALF_N else 2):
                        if const_expr(SKIP_ROWS):
                            if quadrant_m * BLOCK_M < c_rows_live:
                                stage_c_quadrant(
                                    quadrants_m[quadrant_m][quadrant_n],
                                    quadrant_m,
                                    quadrant_n,
                                    rr_lo,
                                    rr_hi,
                                )
                        else:
                            stage_c_quadrant(
                                quadrants_m[quadrant_m][quadrant_n],
                                quadrant_m,
                                quadrant_n,
                                rr_lo,
                                rr_hi,
                            )

            def store_c_group(g):
                for quadrant_m, rr_lo, rr_hi in c_groups[g]:
                    store_c_blocks(
                        quadrant_m * blocks_per_half + rr_lo,
                        quadrant_m * blocks_per_half + rr_hi,
                    )

            stage_c_group(0)
            # No C store is in flight yet, so the fence costs nothing here.
            fx.barrier()
            for g in range_constexpr(len(c_groups)):
                store_c_group(g)
                if const_expr(g + 1 < len(c_groups)):
                    stage_c_group(g + 1)
                    rocdl.sched_barrier(0)
                    rocdl.s_waitcnt(lgkmcnt=0)
                    rocdl.s_barrier()
                    rocdl.sched_barrier(0)

        # N <= 128 (the right B half of every tile is padding), narrow and
        # short tiles: the half-N body drops the B_r DMAs and the TR / BR
        # phases with their barriers.
        # TAIL_HN: when the last N tile holds at most 128 live columns
        # (N = 3392: 64), its WGs run the half-N body, chosen by a branch on
        # the WG-uniform live column count; every other WG runs the full
        # body. TAIL_NQ: at most 64 live columns, so the 64-column repeat
        # n0 = 1 is padding too (no MFMA, retire or drain for it).
        TAIL_HN = v.tail_hn
        TAIL_NQ = v.tail_nq
        if const_expr(MIXED):
            # Narrow tiles and the last N tile's full tiles (<= 128 live
            # columns) on the half-N body.
            if c_cols_live <= BLOCK_N:
                _body(True, N_REP)
            else:
                _body(False, N_REP)
        elif const_expr(TAIL_HN):
            if b_rows_left <= BLOCK_N:
                _body(True, 1 if TAIL_NQ else N_REP)
            else:
                _body(False, N_REP)
        else:
            _body(HALF_N_STATIC, N_REP)

        # Instruction fetch misses at every 4 KiB code boundary (an ATT trace
        # of 1024^3 stalls 640 cycles at 0x2000). A .p2align 12 behind an
        # s_endpgm no wave reaches raises .text to 4 KiB alignment, so the
        # kernel starts a page. LLVM's own s_endpgm follows, unreached.
        # DIRECT_C bodies return from their register C store; the padding
        # would add a join block (an exec restore) to that exit and is no
        # faster there.
        if const_expr(not DIRECT_C):
            rocdl.sched_barrier(0)
            _llvm.inline_asm(
                None, [], "s_endpgm\n.p2align 12", "", has_side_effects=True
            )

    value_attrs = {"llvm.passthrough": [["target-features", "-packed-fp32-ops"]]}
    preload_count = AITER_FLYDSL_KERNARG_PRELOAD_COUNT
    if not SPLIT:

        @flyc.kernel(known_block_size=[512, 1, 1])
        def gemm_kernel(
            argA: fx.Pointer,
            argB: fx.Pointer,
            argC: fx.Pointer,
            argScaleA: fx.Pointer,
            argScaleB: fx.Pointer,
            M: fx.Int32,
        ):
            gemm_body(argA, argB, argC, argScaleA, argScaleB, M)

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
            if const_expr(not MIXED):
                grid_x = ceildiv(M, TM) * ceildiv(N, TN)
            else:
                _, mx_f, mx_g = mixed_parts(ceildiv(M, TILE_M))
                grid_x = mx_f + mx_g
            gemm_kernel(A, B, C, scaleA, scaleB, M, value_attrs=value_attrs).launch(
                grid=(grid_x, 1, 1),
                block=(512, 1, 1),
                stream=stream,
            )

    else:
        # Split-K preloads A, B, ScaleA, ScaleB, Ws, Tk and M (13 SGPRs).
        # C, needed only by the last split's store, stays a kernarg load;
        # kernarg loads of Ws and Tk were each waited on right before the
        # partial stores and the ticket.
        preload_count = min(preload_count, 7)

        @flyc.kernel(known_block_size=[512, 1, 1])
        def gemm_kernel(
            argA: fx.Pointer,
            argB: fx.Pointer,
            argScaleA: fx.Pointer,
            argScaleB: fx.Pointer,
            argWs: fx.Pointer,
            argTk: fx.Pointer,
            M: fx.Int32,
            argC: fx.Pointer,
            argPar: fx.Int32,
        ):
            gemm_body(argA, argB, argC, argScaleA, argScaleB, M, argWs, argTk, argPar)

        @flyc.jit
        def launch_gemm(
            A: fx.Pointer,
            B: fx.Pointer,
            C: fx.Pointer,
            scaleA: fx.Pointer,
            scaleB: fx.Pointer,
            M: fx.Int32,
            Ws: fx.Pointer,
            Tk: fx.Pointer,
            Par: fx.Int32,
            stream: fx.Stream = fx.Stream(None),
        ):
            gemm_kernel(
                A, B, scaleA, scaleB, Ws, Tk, M, C, Par, value_attrs=value_attrs
            ).launch(
                grid=(ceildiv(M, TM) * ceildiv(N, TN) * SPLITS, 1, 1),
                block=(512, 1, 1),
                stream=stream,
            )

    # Pointer arguments and M preload into SGPRs at wave launch: no kernarg
    # s_load and lgkmcnt(0) round trip before the pid math and the first DMA.
    launch_gemm.compile_hints["llvm_options"] = {
        "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
        "amdgpu-kernarg-preload-count": preload_count,
    }
    return launch_gemm
