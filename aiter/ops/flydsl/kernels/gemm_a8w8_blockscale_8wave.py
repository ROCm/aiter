# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors
# ruff: noqa: B008
# The FlyDSL body uses a typed Stream default for its tracing semantics.
# Ported from pyhip a3a94c5a34fc525c118649418b76221cd6d91579, fixed to raw DMA.
"""gfx950 FP8 GEMM: C = A @ B.T, FP32 accumulation and BF16/FP16 output.

The blockscale contract is ScaleA[KB, M] and ScaleB[ceil(N/128), KB], KB=K/128.
The kernel uses a 256x256 WG tile, eight waves, and ping-pong padded LDS.
TILE_M=128 builds the same eight-wave pipeline over the top A half only (a
128x256 WG tile: half the MFMAs per workgroup and K tile, twice the workgroups);
TILE_M=TILE_N=128 keeps the top-left quadrant only (a 128x128 WG tile: a quarter
of the MFMAs, four times the workgroups) over a ring of four LDS tiles per
operand. TILE_M=192 keeps the top A half and the first 64-row slice of the
bottom one (a 192x256 WG tile: three quarters of the MFMAs per K tile). The
launch wrapper picks them for grids that leave compute units idle.
Optional preshuffle_b consumes aiter.shuffle_weight(B, layout=(16, 16)) directly;
B uses packed LDS tiles in that mode, while both scale layouts stay unchanged.
Only the half-M single-FIFO pipeline is supported: each wave's 64x32
quadrant is computed as two 32x32 M slices sharing A and partial registers.
Raw DMA loads A and B directly into LDS; tiled DMA is not supported.
A/B slice and chunk offsets are precomputed per lane. K offsets rebase the
DMA descriptors with shrinking byte bounds. A/B and ScaleA DMA use zero
soffset; ScaleB retains its scalar buffer loads.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import Float8E4M3FN, Float32, T
from flydsl.expr.typing import Vector as Vec

from aiter.ops.flydsl.gemm_tune.flydsl_gemm_a8w8_blockscale_common import (
    AB_SLOT_BYTES,
    ab_lds_slots,
    scale_a_block,
    scale_a_block_fits,
    scale_a_window,
)
from aiter.ops.flydsl.kernels.kernels_common import ceildiv


def _buffer_resource(tensor, num_records_bytes):
    buffer = rocdl.make_buffer_tensor(tensor, num_records_bytes=num_records_bytes)
    return rocdl.get_buffer_rsrc(fx.get_iter(buffer))


def _global_ptr(element_type, address):
    """Typed global pointer at an i64 base address (a launch argument)."""
    return fx.inttoptr(
        fx.PointerType.get(element_type.ir_type, address_space=fx.AddressSpace.Global),
        address,
    )


def _lds_byte_ptr(ptr, byte_offset):
    return fx.to_llvm_ptr(
        fx.add_offset(fx.recast_iter(fx.Uint8, ptr), fx.make_int_tuple(byte_offset))
    )


def compile_gemm_fp8_8wave(
    TILE_M,
    TILE_N,
    TILE_K,
    N,
    K,
    pid_swizzle=True,
    permlane_epilogue=True,
    preshuffle_b=False,
    scale_a_row_major=False,
    address_args=False,
    out_bf16=True,
    direct_store=False,
):
    """Compile the half-M single-FIFO blockscale kernel with raw A/B DMA.

    The launcher takes A [M, K], B [N, K], C [M, N], ScaleA and ScaleB, then M
    and the stream. With ``address_args`` the five are i64 base addresses
    (C is BF16 with ``out_bf16``, else FP16, row stride N) instead of tensors:
    every extent but M is a compile parameter, so such a launch passes no
    tensor layout.

    Scalar B scales, one-phase-ahead B_l reads, and four scalar FMAs per new
    MFMA retain the validated split pipeline. There are no s_setprio changes.
    preshuffle_b uses the FP8 (16, 16) weight shuffle, without gate/up interleave.
    Its coalesced raw B DMA retains the plain path's load count and scheduling.
    B scales use scalar buffer loads directly, without LDS staging.
    direct_store: the 256- and 192-row tiles store C from the accumulator
    fragments (16 rows per store), without the LDS-staged row store. For
    calls that store few rows or columns, where staging costs more than the
    row-contiguous stores save.
    scale_a_row_major reads ScaleA as [M, K/128] (the plain-B caller layout)
    instead of [K/128, M]: the prologue copies the WG's [TILE_M, K/128] scale
    block to LDS and the K loop issues no ScaleA load. The 128x128 tile keeps
    a block too large for LDS as two windows of K tiles: the K loop reads one
    and refills the other with loads that are contiguous within a row.
    """
    assert (TILE_M, TILE_N, TILE_K) in (
        (256, 256, 128),
        (192, 256, 128),
        (128, 256, 128),
        (128, 128, 128),
    )
    assert not (scale_a_row_major and preshuffle_b)
    # The kernel uses only the base of each matrix. As tensors, a launch also
    # fills their dynamic shapes and strides; as addresses it does not.
    if address_args:
        arg_type = fx.Int64

        def c_dtype(arg):
            return fx.BFloat16 if out_bf16 else fx.Float16

        def base_iter(arg, dtype):
            return _global_ptr(dtype, arg)

        def scale_b_resource(arg, num_records_bytes):
            return rocdl.get_buffer_rsrc(
                rocdl.make_buffer_ptr(
                    _global_ptr(fx.Float32, arg),
                    num_records_bytes=num_records_bytes,
                )
            )

    else:
        arg_type = fx.Tensor

        def c_dtype(arg):
            assert arg.dtype in (fx.BFloat16, fx.Float16)
            return arg.dtype

        def base_iter(arg, dtype):
            if dtype is element_type:
                return fx.recast_iter(element_type, fx.get_iter(arg))
            return fx.get_iter(arg)

        scale_b_resource = _buffer_resource
    if preshuffle_b:
        assert N % 16 == 0 and K % 256 == 0
    # One 128-row A half per WG (TILE_M=128) or two (top and bottom).
    HALF_M = TILE_M == 128
    # One 128-column B half per WG (TILE_N=128, the 128x128 tile) or two.
    HALF_N = TILE_N == 128
    # The top A half and one 64-row M slice of the bottom half.
    M192 = TILE_M == 192
    # LDS tiles per operand, and K tiles a speculative prefetch runs ahead:
    # a ping-pong pair, or a ring of four for the 128x128 tile, whose K tile
    # is two short phases (a load issued one K tile ahead would not land).
    LDS_SLOTS = 4 if HALF_N else 2
    BLOCK_M = 128
    BLOCK_N = 128
    BLOCK_K = TILE_K
    # BLOCK_M is split into two halves to reduce A VGPRs.
    M_SLICES = 2
    PHASE_M_REP = BLOCK_M // 32 // M_SLICES
    assert N % 8 == 0
    # Only descriptor-relative WG spans, including speculative prefetches,
    # must fit signed i32. Whole matrices may extend past 4 GiB.
    assert TILE_M * K + LDS_SLOTS * TILE_K < 2**31
    assert TILE_N * K + LDS_SLOTS * TILE_K * (16 if preshuffle_b else 1) < 2**31
    assert TILE_M * N * 2 < 2**31
    element_type = fx.Float8E4M3FN
    elements_per_128b = 16  # 128bit / fp8(8bit)
    scaleA_stride = K // 128
    scaleB_rows = TILE_N // 128
    scaleB_elems = scaleB_rows * scaleA_stride
    # 256-row and 192-row tiles: the C tile is staged in the A/B LDS tiles and
    # stored row by row. A staged row is padded by 16 bytes: the 16 rows of
    # one LDS write are then 4 dwords apart in the 64 LDS banks, not on the
    # same ones (unpadded rows measured 14 % slower than padded ones).
    ROW_STORE = permlane_epilogue and TILE_M > 128 and not direct_store
    RS_ROW_BYTES = 2 * TILE_N + 16
    # Row-major ScaleA whose whole block does not fit LDS: two windows
    # (TILE_N=128 only).
    SA_WINDOW = scale_a_row_major and not scale_a_block_fits(K, TILE_M, TILE_N)
    assert HALF_N or not SA_WINDOW

    @flyc.jit
    def get_pids_950(pid, M, GRID_MN, NUM_XCDS, GROUP_SIZE_M):
        num_pid_m = (M + TILE_M - 1) // TILE_M
        num_pid_n = ceildiv(N, TILE_N)
        if const_expr(NUM_XCDS != 1):
            pids_per_xcd = (GRID_MN + NUM_XCDS - 1) // NUM_XCDS
            tall_xcds = GRID_MN % NUM_XCDS
            tall_xcds = (tall_xcds == 0).select(NUM_XCDS, tall_xcds)
            xcd = pid % NUM_XCDS
            local_pid = pid // NUM_XCDS
            if xcd < tall_xcds:
                pid = xcd * pids_per_xcd + local_pid
            else:
                pid = (
                    tall_xcds * pids_per_xcd
                    + (xcd - tall_xcds) * (pids_per_xcd - 1)
                    + local_pid
                )
        if const_expr(GROUP_SIZE_M == 1):
            pid_m = pid // num_pid_n
            pid_n = pid % num_pid_n
        else:
            num_pid_in_group = GROUP_SIZE_M * num_pid_n
            group_id = pid // num_pid_in_group
            first_pid_m = group_id * GROUP_SIZE_M
            remaining_pid_m = num_pid_m - first_pid_m
            group_size_m = (remaining_pid_m < GROUP_SIZE_M).select(
                remaining_pid_m, GROUP_SIZE_M
            )
            pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
            pid_n = (pid % num_pid_in_group) // group_size_m
        return pid_m, pid_n

    # Pad each eight rows by 16 bytes and each sixteen rows by another 32.
    A_GROUP = 8 * BLOCK_K + 16
    a_lds_elems = (BLOCK_M // 16) * (2 * A_GROUP + 32)

    if scale_a_row_major:
        # The WG's whole ScaleA block [TILE_M rows, K/128] replaces the
        # ScaleA slots: the A/B tiles + about K/128 KiB of scales (half of it
        # with TILE_M=128). The launch path asks the same capacity rule
        # (scale_a_row_major) before it passes ScaleA row-major.
        assert a_lds_elems == AB_SLOT_BYTES
        if SA_WINDOW:
            # Two LDS windows of sa_win K tiles each, sa_win_elems dwords
            # apart: K tile k is column k % sa_win of window (k // sa_win) % 2.
            sa_win, scale_a_lds_stride, sa_win_elems = scale_a_window()
            scale_a_block_elems = 2 * sa_win_elems
            # A window is filled by 512-dword loads (one dword per lane) that
            # each start at a row: sa_load_rows whole rows and the head of
            # the next one. Load u starts at row u * sa_load_rows, the last
            # one (and any further one) at sa_last_row, so that it ends with
            # the tile's last row.
            sa_load_rows = 512 // scale_a_lds_stride
            sa_last_row = TILE_M - sa_load_rows
            sa_win_loads = ceildiv(sa_last_row, sa_load_rows) + 1
            assert sa_win_elems == sa_last_row * scale_a_lds_stride + 512
            # Whole loop iterations of four K tiles, and a power of two: the
            # K loop gets a tile's window and column by shift and mask.
            assert sa_win % 4 == 0 and sa_win & (sa_win - 1) == 0
            # The loads the K loop issues while it reads one window.
            assert sa_win_loads <= sa_win // 2
        else:
            scale_a_lds_stride, scale_a_block_elems = scale_a_block(K, TILE_M)
            assert scale_a_block_fits(K, TILE_M, TILE_N)
    # The LDS fields, in allocation order: the A and B tiles, then ScaleA.
    #   256x256  two tiles of each A half and each B half (8 x 16.5 KiB)
    #   192x256  the bottom A half is one 64-row slice: half a tile (7 tiles)
    #   128x256  no bottom A half (6 tiles)
    #   128x128  a ring of four top A tiles and four left B tiles (8 tiles)
    # ScaleB is wave-uniform and stays on the scalar global-memory path.
    if HALF_N:
        ab_names = [f"a_t{i}" for i in range(4)] + [f"b_l{i}" for i in range(4)]
    elif HALF_M:
        ab_names = ["a_t0", "a_t1", "b_l0", "b_l1", "b_r0", "b_r1"]
    else:
        ab_names = ["a_t0", "a_b0", "a_t1", "a_b1", "b_l0", "b_l1", "b_r0", "b_r1"]
    ab_elems = {
        name: a_lds_elems // 2 if M192 and name.startswith("a_b") else a_lds_elems
        for name in ab_names
    }
    assert sum(ab_elems.values()) == ab_lds_slots(TILE_M, TILE_N) * a_lds_elems
    lds_fields = {
        name: fx.Array[Float8E4M3FN, elems, 16] for name, elems in ab_elems.items()
    }
    if scale_a_row_major:
        # The WG's ScaleA block (or its two windows): about K/128 KiB for 256
        # rows.
        lds_fields["scale_a_blk"] = fx.Array[Float32, scale_a_block_elems, 4]
    else:
        # One 2 KiB ScaleA tile per A/B slot.
        for i in range(LDS_SLOTS):
            lds_fields[f"scale_a{i}"] = fx.Array[Float32, 512, 4]
    # fx.struct reads the class annotations; they are built here because the
    # field list depends on the tile and the ScaleA layout.
    LDS = fx.struct(type("LDS", (), {"__annotations__": lds_fields}))
    # The row store stages 32 C rows in each whole A/B tile.
    RS_FIELDS = tuple(name for name in ab_names if ab_elems[name] == a_lds_elems)
    assert not ROW_STORE or (
        32 * RS_ROW_BYTES <= a_lds_elems and 32 * len(RS_FIELDS) == TILE_M
    )

    @flyc.kernel(known_block_size=[512, 1, 1])
    def gemm_kernel(
        argA: arg_type,
        argB: arg_type,
        argC: arg_type,
        argScaleA: arg_type,
        argScaleB: arg_type,
        M: fx.Int32,
    ):
        tid = fx.thread_idx.x
        wave_id = tid // 64
        num_pid_n = ceildiv(N, TILE_N)
        if const_expr(pid_swizzle):
            # Match launch grid; the restricted target prevents OCKL inlining.
            grid_mn = ceildiv(M, TILE_M) * num_pid_n
            bid_x, bid_y = get_pids_950(fx.block_idx.x, M, grid_mn, 8, 4)
        else:
            bid_x = fx.block_idx.x // num_pid_n
            bid_y = fx.block_idx.x % num_pid_n

        # Rebase global pointers in i64 before building buffer descriptors.
        # All DMA/store offsets below are local to this WG; physical row
        # strides and the ScaleA/ScaleB descriptors remain unchanged.
        a_iter = fx.add_offset(
            base_iter(argA, element_type),
            fx.Int64(bid_x) * TILE_M * K,
        )
        b_iter = fx.add_offset(
            base_iter(argB, element_type),
            fx.Int64(bid_y) * TILE_N * K,
        )
        out_dtype = c_dtype(argC)
        c_iter = fx.add_offset(
            base_iter(argC, out_dtype),
            fx.Int64(bid_x) * TILE_M * N + fx.Int64(bid_y) * TILE_N,
        )
        a_rows_left = M - bid_x * TILE_M
        b_rows_left = N - bid_y * TILE_N
        a_rows = (a_rows_left < TILE_M).select(a_rows_left, TILE_M)
        b_rows = (b_rows_left < TILE_N).select(b_rows_left, TILE_N)
        # TILE_M=192: the view keeps both 128-row halves (the quadrant views
        # divide it); the descriptor below bounds the rows that exist.
        C_2d = fx.make_view(
            c_iter, fx.make_layout((256 if M192 else TILE_M, TILE_N), (N, 1))
        )

        a_num_bytes = a_rows * K
        b_num_bytes = b_rows * K

        def dma_resource(src_iter, num_bytes, byte_offset):
            base = fx.add_offset(
                fx.recast_iter(fx.Uint8, src_iter), fx.Int64(byte_offset)
            )
            # Keep the original end address, including empty tail halves.
            remaining = num_bytes - byte_offset
            remaining = (remaining > 0).select(remaining, fx.Int32(0))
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
        lds = fx.SharedAllocator().allocate(LDS).peek()

        # ScaleB still needs a global descriptor for the two scalar K-tile loads.
        scaleB_rsrc = scale_b_resource(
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
        ldsA_t_wr = [
            fx.make_view(getattr(lds, f"a_t{i}").ptr, _wr)
            for i in range_constexpr(LDS_SLOTS)
        ]
        if const_expr(not HALF_M):
            ldsA_b_wr = [
                fx.make_view(lds.a_b0.ptr, _wr),
                fx.make_view(lds.a_b1.ptr, _wr),
            ]
        ldsA_t_rd = [
            fx.make_view(getattr(lds, f"a_t{i}").ptr, _rd)
            for i in range_constexpr(LDS_SLOTS)
        ]
        if const_expr(M192):
            # The bottom slice's 64 rows [16 x 4] in half an A tile: a wave's
            # load is eight contiguous LDS rows, here the four rows of row
            # group w and then the four of group w + 8 (512 bytes on).
            _rd_b192 = fx.make_layout(
                ((2, 4, 2, 4), (32, BLOCK_K // 32)),
                (
                    (8 * BLOCK_K + 16, 2 * (8 * BLOCK_K + 16) + 32, 512, BLOCK_K),
                    (1, 32),
                ),
            )
            ldsA_b_rd = [
                fx.make_view(lds.a_b0.ptr, _rd_b192),
                fx.make_view(lds.a_b1.ptr, _rd_b192),
            ]
        elif const_expr(not HALF_M):
            ldsA_b_rd = [
                fx.make_view(lds.a_b0.ptr, _rd),
                fx.make_view(lds.a_b1.ptr, _rd),
            ]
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
        ldsB_l_wr = [
            fx.make_view(getattr(lds, f"b_l{i}").ptr, _wr)
            for i in range_constexpr(LDS_SLOTS)
        ]
        if const_expr(not HALF_N):
            ldsB_r_wr = [
                fx.make_view(lds.b_r0.ptr, _wr),
                fx.make_view(lds.b_r1.ptr, _wr),
            ]
        ldsB_l_rd = [
            fx.make_view(getattr(lds, f"b_l{i}").ptr, _b_rd)
            for i in range_constexpr(LDS_SLOTS)
        ]
        if const_expr(not HALF_N):
            ldsB_r_rd = [
                fx.make_view(lds.b_r0.ptr, _b_rd),
                fx.make_view(lds.b_r1.ptr, _b_rd),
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
        if const_expr(HALF_N):
            _s2r_Bl = [copy_b.partition_S(v) for v in ldsB_l_rd]
        else:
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
        # TILE_N=128: the second B register set, so that the B tile of K
        # tile k+1 is read while k's is still an MFMA operand.
        frag_B_r = thr_mma.make_fragment_A(ldsB_l_rd[1] if HALF_N else ldsB_r_rd[0])

        dest_frag_A_t = copy_a.retile(frag_A_t)
        dest_frag_B_l = copy_b.retile(frag_B_l)
        dest_frag_B_r = copy_b.retile(frag_B_r)

        # Four full accumulators survive both M slices; only the partial FIFO shrinks.
        bC_tl = fx.flat_divide(C, (BLOCK_M, BLOCK_N))[None, None, 0, 0]
        bC_tl = fx.composition(
            bC_tl, fx.make_ordered_layout((BLOCK_N, BLOCK_M), (1, 0))
        )

        frag_C_tl = thr_mma.make_fragment_C(bC_tl)
        if const_expr(not HALF_N):
            frag_C_tr = thr_mma.make_fragment_C(bC_tl)
        # frag_P VGPRs is half of frag_C_tl VGPRs.
        c_slice = fx.flat_divide(bC_tl, (BLOCK_N, BLOCK_M // M_SLICES))[
            None, None, 0, 0
        ]
        if const_expr(M192):
            # One M slice of the bottom half: half the accumulators.
            frag_C_bl = thr_mma.make_fragment_C(c_slice)
            frag_C_br = thr_mma.make_fragment_C(c_slice)
        elif const_expr(not HALF_M):
            frag_C_bl = thr_mma.make_fragment_C(bC_tl)
            frag_C_br = thr_mma.make_fragment_C(bC_tl)
        frag_P = thr_mma.make_fragment_C(c_slice)  # One 16-f32 FIFO.

        N_REP = BLOCK_N // 64
        ### Ascale layout: groups = K //128, [groups, M//256, 256m]
        ### Each K iteration needs 256 scales for its 256 rows (A top + A bottom).
        ### Each lane loads one dword. The 512 lanes load two copies of the same
        ### 256 A scales, so there are only 256 distinct scale values.
        scaleA_iter = base_iter(argScaleA, fx.Float32)
        scaleA_num_bytes = M * scaleA_stride * 4
        lane_id = tid % 64
        wave_m = wave_id // 4
        if const_expr(scale_a_row_major):
            scale_a_lds = []
        else:
            scale_a_lds = [
                fx.make_view(getattr(lds, f"scale_a{i}").ptr, fx.make_layout(512, 1))
                for i in range_constexpr(LDS_SLOTS)
            ]
        scale_lds_copy_atom = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32)
        scale_wave_dst_offset = rocdl.readfirstlane(T.i32, (tid * 4).ir_value())

        def _scale_dst_ptr(root_view, byte_offset):
            return _lds_byte_ptr(fx.get_iter(root_view), byte_offset)

        # TILE_M=192 keeps the 256-row tile's two 256-lane copies (the rows
        # past the tile are loaded and never read).
        scale_row = tid % (256 if M192 else TILE_M)
        scale_lane_src_offset = scale_row * 4
        scale_src_tile_base = bid_x * TILE_M * 4

        def async_copy_scale_a(lds_idx, ki):
            scale_dst = _scale_dst_ptr(scale_a_lds[lds_idx], scale_wave_dst_offset)
            rsrc = dma_resource(
                scaleA_iter, scaleA_num_bytes, scale_src_tile_base + ki * M * 4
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

        def stage_scale_a():
            # Copy the WG's [TILE_M rows, K/128] scale block to LDS once: every
            # load fills 512 consecutive LDS dwords (one per lane), read in
            # row order, so the global reads are contiguous within a row.
            # Padding dwords repeat the row's last scale; rows past M read 0.
            # Dwords past the block's last row (TILE_M=128) are never read.
            blk = fx.recast_iter(
                fx.Uint8,
                fx.get_iter(
                    fx.make_view(
                        lds.scale_a_blk.ptr, fx.make_layout(scale_a_block_elems, 1)
                    )
                ),
            )
            dst = fx.add_offset(blk, fx.make_int_tuple(scale_wave_dst_offset))
            for i in range_constexpr(scale_a_block_elems // 512):
                lds_dword = tid + i * 512
                blk_row = lds_dword // scale_a_lds_stride
                blk_col = lds_dword % scale_a_lds_stride
                blk_col = (blk_col < scaleA_stride).select(blk_col, scaleA_stride - 1)
                rsrc = dma_resource(
                    scaleA_iter,
                    scaleA_num_bytes,
                    bid_x * (TILE_M * scaleA_stride * 4),
                )
                rocdl.raw_ptr_buffer_load_lds(
                    rsrc,
                    _lds_byte_ptr(dst, i * 2048),
                    fx.Int32(4),
                    (blk_row * scaleA_stride + blk_col) * 4,
                    fx.Int32(0),
                    fx.Int32(0),
                    fx.Int32(0),
                )
                rocdl.sched_barrier(0)

        if const_expr(SA_WINDOW):
            # Per lane and the same for every window load / read: the source
            # dword of the lane within the load's rows (padding dwords repeat
            # the row's last scale), and the row part of the LDS dword its
            # wave reads. The K loop's LDS-read / load windows run while the
            # other wave group computes, and VALU there waits for it, so the
            # K loop derives nothing per lane in them.
            sa_lane_row = tid // scale_a_lds_stride
            sa_lane_col = tid % scale_a_lds_stride
            sa_lane_col = (sa_lane_col < sa_win).select(sa_lane_col, sa_win - 1)
            sa_src_lane = (sa_lane_row * scaleA_stride + sa_lane_col) * 4
            sa_rd_lane = (wave_m * 16 + lane_id % 16) * scale_a_lds_stride

        def scale_a_unit(lds_dword, row, col_base):
            # (descriptor, LDS pointer) of one 512-dword load of a ScaleA
            # window that starts at LDS dword lds_dword: `row` on, K tiles
            # col_base .. col_base + sa_win - 1, contiguous within a row.
            # Rows past M and K tiles past K read zero or another row's
            # scales; the K loop never uses them. The row and the K tile go
            # into the descriptor: scalars only.
            rsrc = dma_resource(
                scaleA_iter,
                scaleA_num_bytes,
                bid_x * (TILE_M * scaleA_stride * 4)
                + (row * scaleA_stride + col_base) * 4,
            )
            dst = _lds_byte_ptr(
                lds.scale_a_blk.ptr,
                fx.Int32(scale_wave_dst_offset)
                + (lds_dword + row * scale_a_lds_stride) * 4,
            )
            return rsrc, dst

        def load_scale_a_unit(unit):
            rsrc, dst = unit
            rocdl.raw_ptr_buffer_load_lds(
                rsrc,
                dst,
                fx.Int32(4),
                sa_src_lane,
                fx.Int32(0),
                fx.Int32(0),
                fx.Int32(0),
            )
            rocdl.sched_barrier(0)

        def stage_scale_a_window():
            # The first window, whole, as the block is staged.
            for i in range_constexpr(sa_win_loads):
                load_scale_a_unit(
                    scale_a_unit(0, min(i * sa_load_rows, sa_last_row), 0)
                )

        def scale_a_refill_unit(k, unit):
            # While the K loop reads K tile k's window: load `unit` (a
            # scalar) of the next window, into the other LDS window. Units
            # past the window's last one repeat it.
            row = unit * sa_load_rows
            row = (row < sa_last_row).select(row, sa_last_row)
            return scale_a_unit(
                (((k // sa_win) + 1) & 1) * sa_win_elems,
                row,
                k - k % sa_win + sa_win,
            )

        def scale_a_window_ptr(k):
            # Per lane: LDS address of K tile k's scale of the wave's first
            # row. Called in a compute phase (VALU).
            if const_expr(isinstance(k, int)):
                col = (k // sa_win % 2) * sa_win_elems + k % sa_win
            else:
                col = ((k // sa_win) & 1) * sa_win_elems + k % sa_win
            return fx.add_offset(lds.scale_a_blk.ptr, sa_rd_lane + col)

        def lds_rd_scale_a_window(ptr):
            # One K tile's scales of the wave's rows, M slice by M slice.
            scales = []
            for m0 in range_constexpr(M_SLICES * PHASE_M_REP):
                scale_src = fx.make_view(
                    fx.add_offset(ptr, m0 * 32 * scale_a_lds_stride),
                    fx.make_layout(1, 1),
                )
                scale_frag = fx.make_fragment_like(scale_src)
                fx.copy(scale_lds_copy_atom, scale_src, scale_frag)
                scales.append(Vec(scale_frag.load())[0])
            return scales

        def scale_a_of(scales, tile, m_slice):
            # The M slice's scales of the tile-th K tile in `scales`
            # (lds_rd_scale_a_window's of several K tiles).
            i = (tile * M_SLICES + m_slice) * PHASE_M_REP
            return Vec.from_elements(
                [Vec(scales)[i + m0] for m0 in range_constexpr(PHASE_M_REP)],
                fx.Float32,
            )

        def load_scale_b_inline(ki):
            addr = (bid_y * scaleB_elems + ki) * 4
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

        def load_scale_b_one(ki):
            # TILE_N=128 has one ScaleB row per WG. Inline s_buffer_load_dword
            # for the reason given below for load_scale_b_inline.
            addr = (bid_y * scaleB_elems + ki) * 4
            return fx.Float32(
                _llvm.inline_asm(
                    T.f32,
                    [scaleB_rsrc, addr.ir_value()],
                    "s_buffer_load_dword $0, $1, $2",
                    "=&s,s,s,~{memory}",
                    has_side_effects=True,
                )
            )

        from aiter.ops.flydsl.kernels import buffer_ops

        def load_scale_b_buffer(ki):
            offset = bid_y * scaleB_elems + ki
            scale_l = buffer_ops.buffer_load(
                scaleB_rsrc, offset, vec_width=1, is_scalar=True
            )
            scale_r = buffer_ops.buffer_load(
                scaleB_rsrc, offset + scaleA_stride, vec_width=1, is_scalar=True
            )
            return Vec.from_elements(
                [
                    fx.Int32(scale_l).bitcast(fx.Float32),
                    fx.Int32(scale_r).bitcast(fx.Float32),
                ],
                fx.Float32,
            )

        # Default use the s_buffer_load_dword inline version because of current LLVM version bug.
        # scalar buffer lowering pass: SITargetLowering::lowerSBuffer()  can't accept MachineMemOperand argument
        # LLVM can't know the buffer source location. So extra waitcnt would be added by LLVM later and perf drop greatly.
        # LLVM upstreaming version llvm.amdgcn.ptr.s.buffer.load can handle this.
        # WA: use the inline for now and avoid the performance drop caused by the current LLVM bug.

        load_scale_b = load_scale_b_inline

        def lds_rd_scale_a(buf, bottom, m_slice=0, ki=None):
            half_offset = bottom * BLOCK_M
            # The second 256-lane copy of the scales (TILE_M=128: the third).
            wave_copy_offset = wave_m * (2 * BLOCK_M)
            scales = []
            for m0 in range_constexpr(PHASE_M_REP):
                if const_expr(scale_a_row_major):
                    # Row-major block: dword (row, ki).
                    scale_base = lds.scale_a_blk.ptr
                    scale_offset = (
                        half_offset
                        + wave_m * 16
                        + lane_id % 16
                        + (m_slice * PHASE_M_REP + m0) * 32
                    ) * scale_a_lds_stride + ki
                else:
                    scale_base = getattr(lds, f"scale_a{buf}").ptr
                    scale_offset = (
                        wave_copy_offset
                        + half_offset
                        + wave_m * 16
                        + lane_id % 16
                        + (m_slice * PHASE_M_REP + m0) * 32
                    )
                scale_src = fx.make_view(
                    fx.add_offset(
                        scale_base,
                        scale_offset,
                    ),
                    fx.make_layout(1, 1),
                )
                scale_frag = fx.make_fragment_like(scale_src)
                fx.copy(scale_lds_copy_atom, scale_src, scale_frag)
                scales.append(Vec(scale_frag.load())[0])
            return Vec.from_elements(scales, fx.Float32)

        def do_gemm(
            frag_C,
            frag_B,
            frag_A,
            dq_scale_a,
            dq_scale_b,
            dq_m_slice,
        ):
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
            for m0 in range_constexpr(PHASE_M_REP):
                dq_scale = Vec(dq_scale_a)[m0] * dq_scale_b
                rocdl.sched_barrier(0)
                for n0 in range_constexpr(N_REP):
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

        def begin_compute_phase():
            rocdl.sched_barrier(0)
            rocdl.s_waitcnt(lgkmcnt=0)
            rocdl.s_barrier()
            rocdl.sched_barrier(0)

        def end_compute_phase():
            rocdl.sched_barrier(0)
            rocdl.s_barrier()
            rocdl.sched_barrier(0)

        if const_expr(not HALF_N):
            _s2r_Bl = [s2r_src0_B_l, s2r_src1_B_l]
            _s2r_Br = [s2r_src0_B_r, s2r_src1_B_r]

        def lds_rd_At(lds_idx, m_slice=0):
            src = copy_a.partition_S(_a_m_slice_view(ldsA_t_rd[lds_idx], m_slice))
            fx.copy(lds_copy_atom, src, dest_frag_A_t)

        def lds_rd_Ab(lds_idx, m_slice=0):
            if const_expr(M192):
                src = copy_a.partition_S(ldsA_b_rd[lds_idx])
            else:
                src = copy_a.partition_S(_a_m_slice_view(ldsA_b_rd[lds_idx], m_slice))
            fx.copy(lds_copy_atom, src, dest_frag_A_t)

        def lds_rd_Bl(lds_idx):
            fx.copy(lds_copy_atom, _s2r_Bl[lds_idx], dest_frag_B_l, pred=None)

        def lds_rd_Br(lds_idx):
            fx.copy(lds_copy_atom, _s2r_Br[lds_idx], dest_frag_B_r, pred=None)

        def lds_rd_Bl_alt(lds_idx):
            # TILE_N=128: the left B tile into the second B register set.
            fx.copy(lds_copy_atom, _s2r_Bl[lds_idx], dest_frag_B_r, pred=None)

        # Scalar LDS bases plus static chunk offsets avoid per-load address
        # VGPRs. A and unshuffled B share the grouped-row / dual-padding map.
        _elem_bytes = element_type.width // 8  # fp8 = 1

        def dma_dst_ptr(root_view, byte_offset):
            # Keep a typed byte pointer until the final raw-DMA boundary,
            # so subsequent static chunk offsets stay byte-addressed.
            return fx.add_offset(
                fx.recast_iter(fx.Uint8, fx.get_iter(root_view)),
                fx.make_int_tuple(byte_offset),
            )

        # pyhip g2s TV layout: 512 threads = 64 rows x 8 K groups; 1x16 FP8 per thread.
        _g2s_tile, _g2s_tv = fx.make_layout_tv(
            fx.make_layout((8 * 8, 8), (8, 1)),
            fx.make_layout((1, elements_per_128b), (1, 1)),
        )
        _copy_g2s = fx.make_tiled_copy(buffer_copy_atom, _g2s_tv, _g2s_tile).get_slice(
            tid
        )
        _dst_stride = _copy_g2s.partition_D(ldsA_t_wr[0]).stride[1].to_py_value()

        # Per-wave LDS base in the dual-padding layout; readfirstlane is called once.
        _a_wave_off_elems = wave_id % 2 * (8 * BLOCK_K + 16) + wave_id // 2 * (
            2 * (8 * BLOCK_K + 16) + 32
        )
        _a_wave_off_bytes = rocdl.readfirstlane(
            T.i32, (_a_wave_off_elems * _elem_bytes).ir_value()
        )
        _b_wave_off_bytes = _a_wave_off_bytes  # Unshuffled B uses the same layout as A.

        dma_aT_dst = [dma_dst_ptr(v, _a_wave_off_bytes) for v in ldsA_t_wr]
        if const_expr(not HALF_M):
            dma_aB_dst = [
                dma_dst_ptr(ldsA_b_wr[0], _a_wave_off_bytes),
                dma_dst_ptr(ldsA_b_wr[1], _a_wave_off_bytes),
            ]
        dma_bL_dst = [dma_dst_ptr(v, _b_wave_off_bytes) for v in ldsB_l_wr]
        if const_expr(not HALF_N):
            dma_bR_dst = [
                dma_dst_ptr(ldsB_r_wr[0], _b_wave_off_bytes),
                dma_dst_ptr(ldsB_r_wr[1], _b_wave_off_bytes),
            ]

        # Per-thread (row, k) source mapping, matching pyhip a_lane_row = tid//8.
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

        def raw_g2s(src_iter, num_bytes, dst_base, half, ki):
            byte_offset = fx.Int32(ki) * BLOCK_K * _elem_bytes
            rsrc = dma_resource(src_iter, num_bytes, byte_offset)
            for chunk in range_constexpr(BLOCK_M // 64):
                dest_lds_m0 = _lds_byte_ptr(
                    dst_base,
                    chunk * _dst_stride * _elem_bytes,
                )
                rocdl.raw_ptr_buffer_load_lds(
                    rsrc,
                    dest_lds_m0,
                    fx.Int32(16),
                    slice_chunk_src_offsets[half][chunk],
                    fx.Int32(0),
                    fx.Int32(0),
                    fx.Int32(0),
                )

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

            def preshuffle_g2s(root_view, quadrant, ki):
                byte_offset = fx.Int32(ki) * BLOCK_K * 16
                rsrc = dma_resource(b_iter, b_num_bytes, byte_offset)
                for chunk in range_constexpr(2):
                    dest_lds_m0 = _lds_byte_ptr(
                        fx.get_iter(root_view), lds_wave_offset + chunk * 8192
                    )
                    rocdl.raw_ptr_buffer_load_lds(
                        rsrc,
                        dest_lds_m0,
                        fx.Int32(16),
                        preshuffle_slice_chunk_src_offsets[quadrant][chunk],
                        fx.Int32(0),
                        fx.Int32(0),
                        fx.Int32(0),
                    )

        def async_copy_At(lds_idx, ki):
            raw_g2s(a_iter, a_num_bytes, dma_aT_dst[lds_idx], 0, ki)

        # TILE_M=192: the bottom slice's rows 128 + [0, 64) in one load; lane
        # row j of wave w takes row w + 8 * (j // 4) + 16 * (j % 4).
        b192_lane_src_offset = (
            BLOCK_M + a_lane_row // 8 + a_lane_row % 8 // 4 * 8 + a_lane_row % 4 * 16
        ) * K + a_lane_k

        def async_copy_Ab192(lds_idx, ki):
            rsrc = dma_resource(a_iter, a_num_bytes, fx.Int32(ki) * BLOCK_K)
            rocdl.raw_ptr_buffer_load_lds(
                rsrc,
                _lds_byte_ptr(dma_aB_dst[lds_idx], 0),
                fx.Int32(16),
                b192_lane_src_offset,
                fx.Int32(0),
                fx.Int32(0),
                fx.Int32(0),
            )

        def async_copy_Ab(lds_idx, ki):
            raw_g2s(
                a_iter,
                a_num_bytes,
                dma_aB_dst[lds_idx],
                1,
                ki,
            )

        def async_copy_Bl(lds_idx, ki):
            if const_expr(preshuffle_b):
                preshuffle_g2s(ldsB_l_rd[lds_idx], 0, ki)
            else:
                raw_g2s(b_iter, b_num_bytes, dma_bL_dst[lds_idx], 0, ki)

        def async_copy_Br(lds_idx, ki):
            if const_expr(preshuffle_b):
                preshuffle_g2s(ldsB_r_rd[lds_idx], 1, ki)
            else:
                raw_g2s(
                    b_iter,
                    b_num_bytes,
                    dma_bR_dst[lds_idx],
                    1,
                    ki,
                )

        vm_load_cnt_a = 2
        vm_load_cnt_b = 2
        vm_load_cnt_scale_a = 0 if scale_a_row_major else 1
        vm_load_cnt_a192 = 1  # the bottom slice of TILE_M=192

        def async_copy_quarter(lds_idx, ki, b):
            # TILE_N=128: the B tile (b), or the A tile and its ScaleA, of K
            # tile ki. The K loop issues A, B, A, B, ...; its vmcnt waits
            # count on that.
            if const_expr(b):
                async_copy_Bl(lds_idx=lds_idx, ki=ki)
            else:
                async_copy_At(lds_idx=lds_idx, ki=ki)
                if const_expr(not scale_a_row_major):
                    rocdl.sched_barrier(0)
                    async_copy_scale_a(lds_idx=lds_idx, ki=fx.Int32(ki))
            rocdl.sched_barrier(0)

        rocdl.sched_barrier(0)
        if const_expr(SA_WINDOW):
            # The first window, issued before every A/B load as the whole
            # block is: each wait that covers tile 0 covers it.
            stage_scale_a_window()
        elif const_expr(scale_a_row_major):
            # Issued before every A/B load: each wait that covers tile 0
            # covers the scale block.
            stage_scale_a()
        if const_expr(HALF_N):
            async_copy_quarter(0, 0, True)
            async_copy_quarter(0, 0, False)
        else:
            if const_expr(not scale_a_row_major):
                async_copy_scale_a(lds_idx=0, ki=fx.Int32(0))
            rocdl.sched_barrier(0)
            async_copy_Bl(lds_idx=0, ki=0)
            rocdl.sched_barrier(0)
            async_copy_At(lds_idx=0, ki=0)
            rocdl.sched_barrier(0)
            async_copy_Br(lds_idx=0, ki=0)
            rocdl.sched_barrier(0)
        if const_expr(M192):
            async_copy_Ab192(lds_idx=0, ki=0)
            rocdl.sched_barrier(0)
        elif const_expr(not HALF_M):
            async_copy_Ab(lds_idx=0, ki=0)
            rocdl.sched_barrier(0)
        # Offset the two groups of four waves by one stage. The lower group
        # closes this unmatched barrier after the final FIFO drain.
        if wave_id >= 4:
            rocdl.s_barrier()
        frag_C_tl.fill(0)
        if const_expr(not HALF_N):
            frag_C_tr.fill(0)
        if const_expr(not HALF_M):
            frag_C_bl.fill(0)
            frag_C_br.fill(0)

        vm_load_cnt_quarter = vm_load_cnt_a + vm_load_cnt_b + vm_load_cnt_scale_a
        # ScaleA, B_l and A_t of tile 0 are complete; B_r (and A_b) may be pending.
        if const_expr(HALF_N):
            # Tile 1 is issued first; pending at most: tile 1.
            rocdl.sched_barrier(0)
            async_copy_quarter(1, 1, True)
            async_copy_quarter(1, 1, False)
            vmcnt = vm_load_cnt_quarter
        elif const_expr(HALF_M):
            vmcnt = vm_load_cnt_b
        elif const_expr(M192):
            vmcnt = vm_load_cnt_b + vm_load_cnt_a192
        else:
            vmcnt = vm_load_cnt_a + vm_load_cnt_b
        rocdl.s_waitcnt(vmcnt=vmcnt)
        rocdl.s_barrier()

        rocdl.sched_barrier(0)
        if const_expr(HALF_N):
            # The ring's remaining tiles, up to where the K loop takes over
            # (A of tile 3, then B of tile 4). No wait: the barrier below
            # only puts tile 0's wait two barriers before its first read.
            async_copy_quarter(2, 2, True)
            async_copy_quarter(2, 2, False)
            async_copy_quarter(3, 3, True)
        elif const_expr(HALF_M):
            # Issue order of one tile's loads in the half-tile K loop:
            # B_l, B_r, A_t, ScaleA (its vmcnt waits count on it).
            async_copy_Bl(lds_idx=1, ki=1)
            rocdl.sched_barrier(0)
            async_copy_Br(lds_idx=1, ki=1)
            rocdl.sched_barrier(0)
            async_copy_At(lds_idx=1, ki=1)
            rocdl.sched_barrier(0)
            if const_expr(not scale_a_row_major):
                async_copy_scale_a(lds_idx=1, ki=fx.Int32(1))
                rocdl.sched_barrier(0)
        elif const_expr(M192):
            # Issue order of one tile's loads in the 192-row K loop:
            # B_l, B_r, A_b, A_t, ScaleA (its vmcnt waits count on it).
            async_copy_Bl(lds_idx=1, ki=1)
            rocdl.sched_barrier(0)
            async_copy_Br(lds_idx=1, ki=1)
            rocdl.sched_barrier(0)
            async_copy_Ab192(lds_idx=1, ki=1)
            rocdl.sched_barrier(0)
            async_copy_At(lds_idx=1, ki=1)
            rocdl.sched_barrier(0)
            if const_expr(not scale_a_row_major):
                async_copy_scale_a(lds_idx=1, ki=fx.Int32(1))
                rocdl.sched_barrier(0)
        else:
            if const_expr(not scale_a_row_major):
                async_copy_scale_a(lds_idx=1, ki=fx.Int32(1))
            rocdl.sched_barrier(0)
            async_copy_At(lds_idx=1, ki=1)
            rocdl.sched_barrier(0)
            async_copy_Bl(lds_idx=1, ki=1)
            rocdl.sched_barrier(0)
            async_copy_Br(lds_idx=1, ki=1)
            rocdl.sched_barrier(0)

        if const_expr(not HALF_N):
            vmcnt = vm_load_cnt_a + vm_load_cnt_b * 2 + vm_load_cnt_scale_a
            if const_expr(M192):
                vmcnt += vm_load_cnt_a192
            rocdl.s_waitcnt(vmcnt=vmcnt)
        rocdl.s_barrier()
        rocdl.sched_barrier(0)

        lds_rd_Bl(0)
        # ScaleA window mode: the scales of the ring turn's four K tiles,
        # carried by the K loop, which reads four K tiles' at once (see
        # quarter_tile). Tiles 0 and 1 here: two barriers behind the wait
        # that covers the first window, for both wave groups.
        sa_scales = (
            Vec.from_elements(
                (
                    lds_rd_scale_a_window(scale_a_window_ptr(0))
                    + lds_rd_scale_a_window(scale_a_window_ptr(1))
                )
                * 2,
                fx.Float32,
            )
            if SA_WINDOW
            else fx.Float32(0)
        )

        frag_P.fill(0)
        # Register fragments are promoted to loop-carried SSA automatically;
        # FP8 register storage uses the compiler's integer representation.
        # Initialize the pending P scales once, then let range carry updates.
        fifo_scale_a_1 = Vec.filled(PHASE_M_REP, 0.0, fx.Float32)
        fifo_scale_b_1 = fx.Float32(0)

        def quarter_tile(ki, k_mod, fifo_scale_a, fifo_scale_b, sa_scales=None):
            # TILE_N=128: one K128 tile k (k % 4 == k_mod) of the 128x128
            # WG tile, the TL phases only, on a ring of four LDS tiles (slot
            # = k % 4) and two B register sets (k % 2).
            # | MFMA Phase | DQ phase    | LDS read (slot)          | wait / AC (slot,tile)       |
            # |-------|-------------|--------------------------|-----------------------------|
            # | TL s0 | TL s1 (k-1) | A00, SA00 (k)            | vmcnt(10), A0, SA (k+3,k+3) |
            # | TL s1 | TL s0       | A01, SA01 (k), B0 (k+1)  | vmcnt(10), B0 (k,k+4)       |
            # The wave groups run one barrier apart, so a slot is rewritten
            # two barriers after its last read at the earliest and a vmcnt
            # wait covers the reads two barriers later on. Loads are issued
            # in the order A(k+3), B(k+4), A(k+4), B(k+5), ..., five phases
            # before the wait that their first read relies on.
            # ScaleA window mode (sa_scales: the scales of the ring turn's
            # four K tiles, returned updated): tile 0 issues the turn's two
            # window loads R after its TL s0 wait, ahead of A(k+3). The
            # three waits that leave A(k+3) pending with older loads (TL s1
            # of tile 0, both of tile 1) allow them too; tile 2's TL s0 wait
            # completes them. Two barriers on, before its TL s1, tile 2 reads
            # the scales of tiles 2, 3 and the next turn's 0, 1: no window
            # load is pending there, as the compiler requires of any LDS
            # read that it cannot tell from the load's target.
            slot = k_mod
            frag_B = frag_B_l if k_mod % 2 == 0 else frag_B_r
            lds_rd_At(slot, 0)
            if const_expr(not SA_WINDOW):
                scale_a_s0 = lds_rd_scale_a(slot, 0, 0, ki)
            elif const_expr(k_mod != 2):
                scale_a_s0 = scale_a_of(sa_scales, k_mod, 0)
            scale_b = load_scale_b_one(ki)
            # Pending at most: A(k+1), B(k+2), A(k+2), B(k+3), so B(k+1) is
            # complete for the read before TL s1.
            rocdl.s_waitcnt(
                vmcnt=2 * vm_load_cnt_quarter + (2 if SA_WINDOW and k_mod == 1 else 0)
            )
            if const_expr(SA_WINDOW and k_mod == 0):
                sa_unit = (ki % sa_win) >> 1
                load_scale_a_unit(scale_a_refill_unit(ki, sa_unit))
                load_scale_a_unit(scale_a_refill_unit(ki, sa_unit + 1))
            async_copy_quarter((k_mod + 3) % 4, ki + 3, False)

            begin_compute_phase()
            if const_expr(SA_WINDOW and k_mod == 2):
                # In a compute phase: VALU in the LDS-read / load window
                # waits for the other wave group's compute.
                sa_ptrs = [scale_a_window_ptr(ki + i) for i in range_constexpr(4)]
            do_gemm(frag_C_tl, frag_B, frag_A_t, fifo_scale_a, fifo_scale_b, 1)
            end_compute_phase()

            lds_rd_At(slot, 1)
            if const_expr(not SA_WINDOW):
                scale_a_s1 = lds_rd_scale_a(slot, 0, 1, ki)
            else:
                if const_expr(k_mod == 2):
                    sa_rd = [lds_rd_scale_a_window(sa_ptr) for sa_ptr in sa_ptrs]
                    sa_scales = Vec.from_elements(
                        sa_rd[2] + sa_rd[3] + sa_rd[0] + sa_rd[1], fx.Float32
                    )
                    scale_a_s0 = scale_a_of(sa_scales, k_mod, 0)
                scale_a_s1 = scale_a_of(sa_scales, k_mod, 1)
            if const_expr(k_mod % 2 == 0):
                lds_rd_Bl_alt((k_mod + 1) % 4)
            else:
                lds_rd_Bl((k_mod + 1) % 4)
            # Pending at most: B(k+2), A(k+2), B(k+3), A(k+3), so A(k+1) and
            # ScaleA(k+1) are complete for the reads before the next TL s0.
            rocdl.s_waitcnt(
                vmcnt=2 * vm_load_cnt_quarter + (2 if SA_WINDOW and k_mod < 2 else 0)
            )
            async_copy_quarter(slot, ki + 4, True)

            begin_compute_phase()
            do_gemm(frag_C_tl, frag_B, frag_A_t, scale_a_s0, scale_b, 0)
            end_compute_phase()
            if const_expr(SA_WINDOW):
                return scale_a_s1, scale_b, sa_scales
            return scale_a_s1, scale_b

        # TILE_N=128 unrolls the ring; K % 512 == 256 leaves two K tiles.
        quarter_tail = num_tiles % 4 if HALF_N else 0
        for kidx in range(0, num_tiles - quarter_tail, 4 if HALF_N else 2):
            fifo_scale_a_0 = Vec.filled(PHASE_M_REP, 0.0, fx.Float32)
            fifo_scale_b_0 = fx.Float32(0)
            kiter = fx.Int32(kidx)

            # one K128 tile k (repeat for both unroll_idx values).
            # Ahs = A[half h, M-slice s]; B0/B1 = left/right; SA = ScaleA.
            # t = tick (k%2), u = tock; operands use tile k unless noted.
            # Each DOT phase: 4 MFMA + 16 FMA retiring the previous frag_P.
            # LDS reads / AC below precede that phase's begin barrier.
            # | MFMA Phase | MFMA/DOT | DQ phase(VALU)   | LDS read (slot) | AC (slot,tile) / wait |
            # |-------|----------|-------------|-----------------|----------------------|
            # | TL s0 | A00*B0   | BR s1 (k-1) | A00, SA00 (t)   | A1 (u,k+1)           |
            # | TR s0 | A00*B1   | TL s0       | B1 (t)          | -                    |
            # | BL s0 | A10*B0   | TR s0       | A10, SA10 (t)   | B0 (t,k+2)           |
            # | BR s0 | A10*B1   | BL s0       | -               | B1 (t,k+2)           |
            # | TL s1 | A01*B0   | BR s0       | A01, SA01 (t)   | -                    |
            # | TR s1 | A01*B1   | TL s1       | -               | A0 (t,k+2)           |
            # | BL s1 | A11*B0   | TR s1       | A11, SA11 (t)   | vmcnt(6)             |
            # | BR s1 | A11*B1   | BL s1       | B0 (u,k+1)      | SA (t,k+2), before LR|
            # Every phase: LR/AC/wait -> lgkmcnt(0) -> s_barrier -> DOT -> s_barrier.
            # TL s0 also loads two ScaleB SGPRs (SMEM, not LDS/AC).
            # B0(k=0) is read in the prologue; the first DQ retires zero.
            # BR s1's pending partial is retired by the next TL s0, or the epilogue.

            for unroll_idx in range_constexpr(4 if HALF_N else 2):
                tick = unroll_idx
                tock = 1 - unroll_idx
                ki = kiter + unroll_idx
                if const_expr(HALF_N and SA_WINDOW):
                    fifo_scale_a_1, fifo_scale_b_1, sa_scales = quarter_tile(
                        ki, unroll_idx, fifo_scale_a_1, fifo_scale_b_1, sa_scales
                    )
                elif const_expr(HALF_N):
                    fifo_scale_a_1, fifo_scale_b_1 = quarter_tile(
                        ki, unroll_idx, fifo_scale_a_1, fifo_scale_b_1
                    )
                elif const_expr(HALF_M):
                    # TILE_M=128: the TL / TR phases of the table only (A0s
                    # is the whole A tile), in the same two-barrier phases.
                    # | MFMA Phase | DQ phase    | LDS read (slot) | AC (slot,tile) / wait   |
                    # |-------|-------------|-----------------|--------------------------|
                    # | TL s0 | TR s1 (k-1) | A00, SA00 (t)   | -                        |
                    # | TR s0 | TL s0       | B1 (t)          | B0 (t,k+2)               |
                    # | TL s1 | TR s0       | A01, SA01 (t)   | vmcnt(7), B1 (t,k+2)     |
                    # | TR s1 | TL s1       | B0 (u,k+1)      | vmcnt(4), A0, SA (t,k+2) |
                    # A slot is rewritten one phase after its last read at
                    # the earliest (the wave groups run one barrier apart),
                    # and a vmcnt wait covers the reads of the next phase on.
                    # B0(k=0) is read after the prologue's last barrier, as
                    # late as a TL s0 read: its slot is free from TR s0 on.
                    for m_slice in range_constexpr(2):
                        lds_rd_At(tick, m_slice)
                        mfma_scaleA = lds_rd_scale_a(tick, 0, m_slice, ki)
                        if const_expr(m_slice == 0):
                            mfma_scaleB = load_scale_b(ki=ki)
                        else:
                            # Pending at most: B_r, A_t, ScaleA of k+1 and
                            # B_l of k+2, so B_l(k+1) is complete for the
                            # next phase's read.
                            rocdl.s_waitcnt(
                                vmcnt=vm_load_cnt_a
                                + vm_load_cnt_b * 2
                                + vm_load_cnt_scale_a
                            )
                            async_copy_Br(lds_idx=tick, ki=ki + 2)
                        rocdl.sched_barrier(0)

                        begin_compute_phase()
                        fifo_scale_a_0, fifo_scale_b_0 = mfma_scaleA, mfma_scaleB[0]
                        do_gemm(
                            frag_C_tr,
                            frag_B_l,
                            frag_A_t,
                            fifo_scale_a_1,
                            fifo_scale_b_1,
                            1 - m_slice,
                        )
                        end_compute_phase()

                        if const_expr(m_slice == 0):
                            lds_rd_Br(tick)
                            async_copy_Bl(lds_idx=tick, ki=ki + 2)
                        else:
                            # Pending at most: B_l and B_r of k+2, so every
                            # load of tile k+1 is complete.
                            rocdl.s_waitcnt(vmcnt=vm_load_cnt_b * 2)
                            async_copy_At(lds_idx=tick, ki=ki + 2)
                            if const_expr(not scale_a_row_major):
                                async_copy_scale_a(lds_idx=tick, ki=ki + 2)
                            lds_rd_Bl(lds_idx=tock)

                        fifo_scale_a_1, fifo_scale_b_1 = mfma_scaleA, mfma_scaleB[1]
                        begin_compute_phase()
                        do_gemm(
                            frag_C_tl,
                            frag_B_r,
                            frag_A_t,
                            fifo_scale_a_0,
                            fifo_scale_b_0,
                            m_slice,
                        )
                        end_compute_phase()
                elif const_expr(M192):
                    # TILE_M=192: the table's phases without BL s1 / BR s1
                    # (A1 is the bottom half's one 64-row slice).
                    # | MFMA Phase | DQ phase    | LDS read (slot) | AC (slot,tile) / wait     |
                    # |-------|-------------|-----------------|---------------------------|
                    # | TL s0 | TR s1 (k-1) | A00, SA00 (t)   | -                         |
                    # | TR s0 | TL s0       | B1 (t)          | B0 (t,k+2)                |
                    # | BL s0 | TR s0       | A10, SA10 (t)   | B1 (t,k+2)                |
                    # | BR s0 | BL s0       | -               | A1 (t,k+2)                |
                    # | TL s1 | BR s0       | A01, SA01 (t)   | vmcnt(10 + SA)            |
                    # | TR s1 | TL s1       | B0 (u,k+1)      | vmcnt(5), A0, SA (t,k+2)  |
                    # As with TILE_M=128: a slot is rewritten one phase after
                    # its last read at the earliest, and a vmcnt wait covers
                    # the reads of the next phase on.
                    lds_rd_At(tick, 0)
                    mfma_scaleA = lds_rd_scale_a(tick, 0, 0, ki)
                    mfma_scaleB = load_scale_b(ki=ki)
                    rocdl.sched_barrier(0)

                    begin_compute_phase()
                    fifo_scale_a_0, fifo_scale_b_0 = mfma_scaleA, mfma_scaleB[0]
                    do_gemm(
                        frag_C_tr, frag_B_l, frag_A_t, fifo_scale_a_1, fifo_scale_b_1, 1
                    )
                    end_compute_phase()

                    lds_rd_Br(tick)
                    async_copy_Bl(lds_idx=tick, ki=ki + 2)

                    fifo_scale_a_1, fifo_scale_b_1 = mfma_scaleA, mfma_scaleB[1]
                    begin_compute_phase()
                    do_gemm(
                        frag_C_tl, frag_B_r, frag_A_t, fifo_scale_a_0, fifo_scale_b_0, 0
                    )
                    end_compute_phase()

                    lds_rd_Ab(lds_idx=tick)
                    mfma_scaleA = lds_rd_scale_a(tick, 1, 0, ki)
                    async_copy_Br(lds_idx=tick, ki=ki + 2)

                    fifo_scale_a_0, fifo_scale_b_0 = mfma_scaleA, mfma_scaleB[0]
                    begin_compute_phase()
                    do_gemm(
                        frag_C_tr, frag_B_l, frag_A_t, fifo_scale_a_1, fifo_scale_b_1, 0
                    )
                    end_compute_phase()

                    async_copy_Ab192(lds_idx=tick, ki=ki + 2)

                    fifo_scale_a_1, fifo_scale_b_1 = mfma_scaleA, mfma_scaleB[1]
                    begin_compute_phase()
                    do_gemm(
                        frag_C_bl, frag_B_r, frag_A_t, fifo_scale_a_0, fifo_scale_b_0, 0
                    )
                    end_compute_phase()

                    lds_rd_At(tick, 1)
                    mfma_scaleA = lds_rd_scale_a(tick, 0, 1, ki)
                    # Pending at most: B_r, A_b, A_t, ScaleA of k+1 and B_l,
                    # B_r, A_b of k+2, so B_l(k+1) is complete for the next
                    # phase's read.
                    rocdl.s_waitcnt(
                        vmcnt=vm_load_cnt_a
                        + vm_load_cnt_b * 3
                        + vm_load_cnt_a192 * 2
                        + vm_load_cnt_scale_a
                    )

                    fifo_scale_a_0, fifo_scale_b_0 = mfma_scaleA, mfma_scaleB[0]
                    begin_compute_phase()
                    do_gemm(
                        frag_C_br, frag_B_l, frag_A_t, fifo_scale_a_1, fifo_scale_b_1, 0
                    )
                    end_compute_phase()

                    # Pending at most: B_l, B_r and A_b of k+2, so every load
                    # of tile k+1 is complete.
                    rocdl.s_waitcnt(vmcnt=vm_load_cnt_b * 2 + vm_load_cnt_a192)
                    async_copy_At(lds_idx=tick, ki=ki + 2)
                    if const_expr(not scale_a_row_major):
                        async_copy_scale_a(lds_idx=tick, ki=ki + 2)
                    lds_rd_Bl(lds_idx=tock)

                    fifo_scale_a_1, fifo_scale_b_1 = mfma_scaleA, mfma_scaleB[1]
                    begin_compute_phase()
                    do_gemm(
                        frag_C_tl, frag_B_r, frag_A_t, fifo_scale_a_0, fifo_scale_b_0, 1
                    )
                    end_compute_phase()
                else:
                    for m_slice in range_constexpr(2):
                        lds_rd_At(tick, m_slice)
                        mfma_scaleA = lds_rd_scale_a(tick, 0, m_slice, ki)
                        if const_expr(m_slice == 0):
                            mfma_scaleB = load_scale_b(ki=ki)
                            async_copy_Ab(lds_idx=tock, ki=ki + 1)
                        rocdl.sched_barrier(0)

                        begin_compute_phase()
                        fifo_scale_a_0, fifo_scale_b_0 = mfma_scaleA, mfma_scaleB[0]
                        do_gemm(
                            frag_C_br,
                            frag_B_l,
                            frag_A_t,
                            fifo_scale_a_1,
                            fifo_scale_b_1,
                            1 - m_slice,
                        )
                        end_compute_phase()

                        if const_expr(m_slice == 0):
                            lds_rd_Br(tick)
                        else:
                            async_copy_At(lds_idx=tick, ki=ki + 2)

                        fifo_scale_a_1, fifo_scale_b_1 = mfma_scaleA, mfma_scaleB[1]
                        begin_compute_phase()
                        do_gemm(
                            frag_C_tl,
                            frag_B_r,
                            frag_A_t,
                            fifo_scale_a_0,
                            fifo_scale_b_0,
                            m_slice,
                        )
                        end_compute_phase()

                        lds_rd_Ab(lds_idx=tick, m_slice=m_slice)
                        mfma_scaleA = lds_rd_scale_a(tick, 1, m_slice, ki)
                        if const_expr(m_slice == 0):
                            # B survives in registers through slice1; its LDS
                            # slot is already free after slice0's reads.
                            async_copy_Bl(lds_idx=tick, ki=ki + 2)
                        else:
                            # Six k+2 A/B loads follow all k+1 loads; ScaleA(k+2)
                            # has not issued yet. W6 before BL[s1].begin lets
                            # L.BL[s1].end confirm every producer's completion.
                            rocdl.s_waitcnt(vmcnt=vm_load_cnt_a + vm_load_cnt_b * 2)

                        fifo_scale_a_0, fifo_scale_b_0 = mfma_scaleA, mfma_scaleB[0]
                        begin_compute_phase()
                        do_gemm(
                            frag_C_tr,
                            frag_B_l,
                            frag_A_t,
                            fifo_scale_a_1,
                            fifo_scale_b_1,
                            m_slice,
                        )
                        end_compute_phase()

                        if const_expr(m_slice == 0):
                            async_copy_Br(lds_idx=tick, ki=ki + 2)
                        else:
                            if const_expr(not scale_a_row_major):
                                async_copy_scale_a(lds_idx=tick, ki=ki + 2)
                            lds_rd_Bl(lds_idx=tock)

                        fifo_scale_a_1, fifo_scale_b_1 = mfma_scaleA, mfma_scaleB[1]
                        begin_compute_phase()
                        do_gemm(
                            frag_C_bl,
                            frag_B_r,
                            frag_A_t,
                            fifo_scale_a_0,
                            fifo_scale_b_0,
                            m_slice,
                        )
                        end_compute_phase()

        # The K tiles past the last whole ring turn; their prefetches are
        # past K (empty descriptors), as the loop's last ones are.
        for tail_idx in range_constexpr(quarter_tail):
            if const_expr(SA_WINDOW):
                fifo_scale_a_1, fifo_scale_b_1, sa_scales = quarter_tile(
                    fx.Int32(num_tiles - quarter_tail + tail_idx),
                    tail_idx,
                    fifo_scale_a_1,
                    fifo_scale_b_1,
                    sa_scales,
                )
            else:
                fifo_scale_a_1, fifo_scale_b_1 = quarter_tile(
                    fx.Int32(num_tiles - quarter_tail + tail_idx),
                    tail_idx,
                    fifo_scale_a_1,
                    fifo_scale_b_1,
                )

        c_store_rsrc = rocdl.get_buffer_rsrc(fx.get_iter(C))
        if const_expr(not HALF_N):
            bC_tr = fx.flat_divide(C, (BLOCK_M, BLOCK_N))[None, None, 0, 1]
        if const_expr(not HALF_M and not M192):
            bC_bl = fx.flat_divide(C, (BLOCK_M, BLOCK_N))[None, None, 1, 0]
            bC_br = fx.flat_divide(C, (BLOCK_M, BLOCK_N))[None, None, 1, 1]
        transposed_c_layout = fx.make_ordered_layout((BLOCK_N, BLOCK_M), (1, 0))
        if const_expr(not HALF_N):
            bC_tr = fx.composition(bC_tr, transposed_c_layout)
        if const_expr(not HALF_M and not M192):
            bC_bl = fx.composition(bC_bl, transposed_c_layout)
            bC_br = fx.composition(bC_br, transposed_c_layout)

        # Drain the final BR[s1] (TILE_M=128: TR[s1], TILE_N=128: TL[s1])
        # partial using the state retained by the loop.
        if const_expr(HALF_N):
            frag_C_last = frag_C_tl
        elif const_expr(HALF_M or M192):
            frag_C_last = frag_C_tr
        else:
            frag_C_last = frag_C_br
        for m0 in range_constexpr(PHASE_M_REP):
            for n0 in range_constexpr(N_REP):
                cs = frag_C_last[None, n0, (M_SLICES - 1) * PHASE_M_REP + m0]
                scale = Vec(fifo_scale_a_1)[m0] * fifo_scale_b_1
                scale_vec = Vec.filled(4, scale, fx.Float32)
                cs.store(fx.fma(frag_P[None, n0, m0].load(), scale_vec, cs.load()))
        if wave_id < 4:
            rocdl.s_barrier()

        # ---- epilogue store ----
        N_tail = N % TILE_N != 0
        if const_expr((permlane_epilogue or N_tail) and TILE_N % 128 == 0):
            # In physical C, lane_id % 16 selects a row within the MFMA tile;
            # lane_group selects four consecutive columns in that row.
            pair_type = ir.Type.parse("!llvm.struct<(i32, i32)>")
            lane_id = tid % 64
            wave_m = wave_id // 4
            wave_n = wave_id % 4
            lane_group = lane_id // 16
            fragment_mode_0_repeat = BLOCK_N // 64
            fragment_mode_1_repeat = BLOCK_M // 32
            if const_expr(ROW_STORE):
                # Each wave stages its converted C fragment in the A/B LDS
                # tiles, which are dead once no wave reads them and no load
                # into them is pending (the K loop's last prefetches), and
                # the tile is then stored in row-major order. LDS tile j
                # holds C rows [32 * j, 32 * j + 32) at RS_ROW_BYTES a row.
                rs_tiles = [
                    fx.recast_iter(
                        fx.Uint8,
                        fx.get_iter(
                            fx.make_view(
                                getattr(lds, name).ptr, fx.make_layout(a_lds_elems, 1)
                            )
                        ),
                    )
                    for name in RS_FIELDS
                ]
                rs_wr_lane = (wave_m * 16 + lane_id % 16) * RS_ROW_BYTES + (
                    lane_group % 2 * 64 + wave_n * 16 + lane_group // 2 * 8
                ) * 2
                rs_rd_lane = (wave_id * 2 + lane_id // 32) * RS_ROW_BYTES + (
                    lane_id % 32 * 16
                )
                rocdl.s_waitcnt(vmcnt=0)
                rocdl.s_barrier()

            def store_c_quadrant(c_frag, quadrant_m, quadrant_n):
                # TILE_M=192: the bottom quadrants hold one M slice.
                for row_repeat in range_constexpr(
                    fragment_mode_1_repeat // (2 if M192 and quadrant_m else 1)
                ):
                    for col_repeat in range_constexpr(0, fragment_mode_0_repeat, 2):
                        acc_a = Vec(c_frag[None, col_repeat, row_repeat].load())
                        acc_b = Vec(c_frag[None, col_repeat + 1, row_repeat].load())
                        # These 4-column slices share a row but are 64 columns apart.
                        # Round to the output dtype, then pack low/high 16-bit pairs.
                        if const_expr(out_dtype == fx.BFloat16):
                            d0_a = rocdl.cvt_pk_bf16_f32(acc_a[0], acc_a[1])
                            d1_a = rocdl.cvt_pk_bf16_f32(acc_a[2], acc_a[3])
                            d0_b = rocdl.cvt_pk_bf16_f32(acc_b[0], acc_b[1])
                            d1_b = rocdl.cvt_pk_bf16_f32(acc_b[2], acc_b[3])
                        else:
                            packed_a = acc_a.to(fx.Float16).bitcast(fx.Int32)
                            packed_b = acc_b.to(fx.Float16).bitcast(fx.Int32)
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
                        if const_expr(ROW_STORE):
                            # Raw llvm.store (ds_write_b128): fx.ptr_store has
                            # no 4 x i32 element type for a byte pointer.
                            _llvm.store(
                                packed.ir_value(),
                                _lds_byte_ptr(
                                    rs_tiles[quadrant_m * 4 + row_repeat],
                                    rs_wr_lane + (quadrant_n * (TILE_N // 2)) * 2,
                                ),
                                alignment=16,
                            )
                            continue
                        row = (
                            quadrant_m * BLOCK_M
                            + row_repeat * 32
                            + wave_m * 16
                            + lane_id % 16
                        )
                        # Groups 0/1/2/3 now start at columns 0/64/8/72,
                        # relative to the quadrant/repeat/wave N base.
                        col = (
                            quadrant_n * (TILE_N // 2)
                            + col_repeat * 64
                            + lane_group % 2 * 64
                            + wave_n * 16
                            + lane_group // 2 * 8
                        )
                        byte_offset = (row * N + col) * 2
                        if const_expr(N_tail):
                            # N % 8 == 0: each eight-element store is fully in or out.
                            byte_offset = (col < b_rows_left).select(
                                byte_offset, fx.Int32(0x7FFFFFFF)
                            )
                        # vector<4xi32> -> buffer_store_dwordx4:
                        # one 16-byte store per lane to C[row, col:col+8].
                        rocdl.raw_ptr_buffer_store(
                            packed.ir_value(),
                            c_store_rsrc,
                            byte_offset.ir_value(),
                            fx.Int32(0).ir_value(),
                            aux=ir.IntegerAttr.get(T.i32, 0),
                        )

            store_c_quadrant(frag_C_tl, 0, 0)
            if const_expr(not HALF_N):
                store_c_quadrant(frag_C_tr, 0, 1)
            if const_expr(not HALF_M):
                store_c_quadrant(frag_C_bl, 1, 0)
                store_c_quadrant(frag_C_br, 1, 1)
            if const_expr(ROW_STORE):
                # Store i of wave w: C rows 16 * i + 2 * w and the next one,
                # 16 bytes per lane, 1 KiB contiguous in a row-contiguous C
                # (the fragment order spreads a store over 16 rows). The M
                # tail is bounded by the descriptor, as above.
                rocdl.s_waitcnt(lgkmcnt=0)
                rocdl.s_barrier()
                for store_idx in range_constexpr(TILE_M // 16):
                    # Raw llvm.load (ds_read_b128), as the store above.
                    packed = _llvm.load(
                        T.vec(4, T.i32),
                        _lds_byte_ptr(
                            rs_tiles[store_idx // 2],
                            rs_rd_lane + store_idx % 2 * 16 * RS_ROW_BYTES,
                        ),
                        alignment=16,
                    )
                    row = store_idx * 16 + wave_id * 2 + lane_id // 32
                    col = lane_id % 32 * 8
                    byte_offset = (row * N + col) * 2
                    if const_expr(N_tail):
                        byte_offset = (col < b_rows_left).select(
                            byte_offset, fx.Int32(0x7FFFFFFF)
                        )
                    rocdl.raw_ptr_buffer_store(
                        packed,
                        c_store_rsrc,
                        byte_offset.ir_value(),
                        fx.Int32(0).ir_value(),
                        aux=ir.IntegerAttr.get(T.i32, 0),
                    )
        else:
            assert not M192
            assert (
                N % TILE_N == 0
            ), "N must be a multiple of TILE_N for permlane_epilogue=False, not supported for now"
            c_frag_out = fx.make_fragment_like(frag_C_tl, dtype=out_dtype)
            store_atom = fx.make_copy_atom(fx.rocdl.BufferCopy64b(), out_dtype)
            store_thr = fx.make_tiled_copy_C(store_atom, tiled_mma).get_slice(tid)

            def store_c_quadrant(c_frag, bC):
                c_frag_out.store(c_frag.load().to(out_dtype))
                fx.copy(
                    store_atom, store_thr.retile(c_frag_out), store_thr.partition_D(bC)
                )

            store_c_quadrant(frag_C_tl, bC_tl)
            if const_expr(not HALF_N):
                store_c_quadrant(frag_C_tr, bC_tr)
            if const_expr(not HALF_M):
                store_c_quadrant(frag_C_bl, bC_bl)
                store_c_quadrant(frag_C_br, bC_br)

    @flyc.jit
    def launch_gemm(
        A: arg_type,
        B: arg_type,
        C: arg_type,
        scaleA: arg_type,
        scaleB: arg_type,
        M: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        value_attrs = {"llvm.passthrough": [["target-features", "-packed-fp32-ops"]]}
        gemm_kernel(A, B, C, scaleA, scaleB, M, value_attrs=value_attrs).launch(
            grid=(ceildiv(M, TILE_M) * ceildiv(N, TILE_N), 1, 1),
            block=(512, 1, 1),
            stream=stream,
        )

    return launch_gemm
