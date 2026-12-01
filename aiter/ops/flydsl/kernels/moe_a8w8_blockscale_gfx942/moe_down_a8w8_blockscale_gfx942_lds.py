# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# ruff: noqa: B008, PIE808
# B008: the launchers take a typed fx.Stream default for FlyDSL's tracing; PIE808: the traced loops spell out
# their start.

"""gfx942 FP8 block-scale MoE Down (GEMM2, BN256) on a 4x2 wave grid, A and B staged through LDS.

out[token] += routing weight * (A2 row @ W2[expert]^T) for every route, added in BF16 with
global_atomic_pk_add_bf16 into out [tokens, H] (zeroed beforehand). A2 is the sorted-row FP8 output of
moe_gateup_a8w8_blockscale_gfx942_lds, [blocks * 256, I] with FP32 scales [I/128, blocks * 256]; W2 is aiter
shuffle_weight(16,16) of [E, H, I] with FP32 scales [E, H/128, I/128]. One workgroup takes a 256-row sorted block
and 256 hidden columns: 4 waves along M (64 rows) x 2 along N (128 columns). The K loop is the one of
moe_gateup_a8w8_blockscale_gfx942_lds with the operands swapped: A is read for the whole K block at stage 0
(frag_A), B streams one 64-row packet per stage (frag_B). Each wave transposes its tile through LDS so that one
atomic covers two rows x 128 contiguous bytes. With single_store, rows of tokens with one local route (route_counts
from compile_moe_route_counts) are plain stores: nothing else adds to them.

The workgroup picks its pipeline as the GateUp does: a route at the block's row 128 selects this 256-row pipeline
(BM256); a block without one (at most 128 routes) takes the BM128 pipeline of moe_bm128_a8w8_blockscale_gfx942, which
reads and adds the 16-row slices GateUp wrote.
"""

import functools
from types import SimpleNamespace

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from ..tensor_shim import _run_compiled, current_stream_arg, ptr_arg
from .helpers import (
    _buffer_load_dword,
    _buffer_load_dwordx4,
    _buffer_resource,
    pack_bf16x2_rne,
)
from .moe_bm128_a8w8_blockscale_gfx942 import LDS_DWORDS as BM128_LDS_DWORDS
from .moe_bm128_a8w8_blockscale_gfx942 import compile_moe_bm128
from .moe_gateup_a8w8_blockscale_gfx942_lds import (
    N_REP,
    NUM_PACKETS,
    OOB_OFFSET,
    PACKET_DWORDS,
    PACKET_ROWS,
    SMALL_M_ROWS,
    SORT_BLOCK_M,
    TILE_K,
    TOKEN_MASK,
    _lds_dwords,
)

TILE_N = 256
# Atomic epilogue transpose tile per wave: 16 rows x 32 dwords; a 34-dword pitch keeps writes and reads conflict free.
TRANSPOSE_PITCH = 34


def validate_parameters(
    tokens, hidden_dim, inter_dim, topk, num_experts, capacity=SORT_BLOCK_M
):
    """capacity: sorted rows of A2 (blocks * 256)."""
    if not 0 < tokens <= TOKEN_MASK:
        raise ValueError(f"tokens must be in [1, {TOKEN_MASK}]")
    if hidden_dim <= 0 or hidden_dim % TILE_N:
        raise ValueError("hidden_dim must be a positive multiple of 256")
    if inter_dim < TILE_K or inter_dim % TILE_K or inter_dim > 64 * TILE_K:
        raise ValueError("inter_dim must be a multiple of 128 in [128, 8192]")
    if not 0 < topk < 256 or num_experts <= 0:
        raise ValueError("require 0 < topk < 256 and num_experts > 0")
    # Descriptor byte counts and every offset must stay below OOB_OFFSET.
    extents = {
        "a2": capacity * inter_dim,
        "a2_scale": capacity * (inter_dim // TILE_K) * 4,
        "weight tile": TILE_N * inter_dim,
        "output": tokens * hidden_dim * 2,
    }
    over = [f"{name}={size:,}" for name, size in extents.items() if size >= OOB_OFFSET]
    if over:
        raise ValueError("buffer byte extents too large: " + ", ".join(over))


@functools.cache
def compile_moe_down_a8w8_blockscale_gfx942_lds(
    hidden_dim, inter_dim, topk, num_experts, single_store=False
):
    """single_store: rows of tokens whose route count (argRouteCounts) is 1 are plain stores instead of atomics."""
    validate_parameters(1, hidden_dim, inter_dim, topk, num_experts)
    bm128_task = compile_moe_bm128(
        "down", hidden_dim, inter_dim, topk, num_experts, single_store
    )
    H, K = hidden_dim, inter_dim
    num_k_tiles = K // TILE_K
    n_tiles = H // TILE_N
    b_tile_k_bytes = TILE_K * 16
    scale_rows_b = H // 128
    # 16-row M / N slices per wave.
    m_slices = 4
    n_slices = 8
    # 64-column groups of a wave: one LDS transpose each.
    col_groups = 2
    wave_bytes = n_slices * 32

    def frag_C_col(m_slice, n_slice):
        return m_slice * n_slices + n_slice

    def weight_group(packet, loader):
        """16-row group of the N tile held in LDS rows [16 loader, 16 loader + 16) of B packet `packet`.

        Waves read N slice s from packet s // 2, rows [32 wave_n + 16 (s % 2), +16): a wave's N slices are its
        contiguous columns.
        """
        return loader // 2 * 8 + packet * 2 + loader % 2

    @fx.struct
    class LDS:
        # A tile in dwords [0, 4 packets), B tile after it.
        ab: fx.Array[fx.Int32, 8 * PACKET_DWORDS, 16]

    B_BASE = 4 * PACKET_DWORDS
    assert BM128_LDS_DWORDS <= 8 * PACKET_DWORDS

    @flyc.kernel(known_block_size=[512, 1, 1])
    def down_kernel(
        argA: fx.Pointer,
        argB: fx.Pointer,
        argC: fx.Pointer,
        argScaleA: fx.Pointer,
        argScaleB: fx.Pointer,
        argSortedIds: fx.Pointer,
        argSortedWeights: fx.Pointer,
        argExpertIds: fx.Pointer,
        argNumValid: fx.Pointer,
        argRouteCounts: fx.Pointer,
        num_tokens: fx.Int32,
        num_blocks: fx.Int32,
    ):
        tid = fx.thread_idx.x
        lane_id = tid % 64
        wave_id = tid // 64
        # No fx op makes a value wave-uniform: readfirstlane keeps the wave indices in SGPRs, so the staggered
        # `if wave_group == ...` barriers branch on scalars. wave_group = wave_id // 4: waves 4-7 trail waves 0-3.
        wave_group = fx.Int32(rocdl.readfirstlane(T.i32, (tid // 256).ir_value()))
        wave_m = fx.Int32(rocdl.readfirstlane(T.i32, (wave_id // 2).ir_value()))
        wave_n = fx.Int32(rocdl.readfirstlane(T.i32, (wave_id % 2).ir_value()))
        pid = fx.Int32(fx.block_idx.x)

        def uniform(value):
            return fx.Int32(rocdl.readfirstlane(T.i32, value.ir_value()))

        valid_rows = uniform(_buffer_load_dword(_buffer_resource(argNumValid, 4), 0))
        valid_blocks = (valid_rows + (SORT_BLOCK_M - 1)) // SORT_BLOCK_M
        valid_blocks = (valid_blocks < num_blocks).select(valid_blocks, num_blocks)
        lds = fx.SharedAllocator().allocate(LDS).peek()
        num_tasks = valid_blocks * n_tiles
        # Hardware deals workgroups round-robin over 8 XCDs: give each XCD a contiguous task
        # range so the N tiles of a sorted block (same A rows) share one L2.
        xcd_tasks = (num_tasks + 7) >> 3
        xcd_slot = pid >> 3
        task = (pid & 7) * xcd_tasks + xcd_slot
        active = (xcd_slot < xcd_tasks) & (task < num_tasks)
        block = task // n_tiles
        n_tile = task - block * n_tiles
        sorted_rsrc = _buffer_resource(argSortedIds, num_blocks * (SORT_BLOCK_M * 4))

        def decode(fused):
            """(token, valid) of a sorted ID."""
            token = fused & TOKEN_MASK
            topk_slot = (fused >> 24) & 255
            return token, (token < num_tokens) & (topk_slot < topk)

        def run_task():
            """The task's 256 rows through LDS (BM256)."""
            weight_rsrc = _buffer_resource(
                argSortedWeights, num_blocks * (SORT_BLOCK_M * 4)
            )
            a2_rows = num_blocks * SORT_BLOCK_M
            expert = uniform(
                _buffer_load_dword(
                    _buffer_resource(argExpertIds, num_blocks * 4), block * 4
                )
            )

            def route_ids(rows):
                return [
                    _buffer_load_dword(sorted_rsrc, (block * SORT_BLOCK_M + row) * 4)
                    for row in rows
                ]

            # M slice j covers block rows slice_rows[j] + lane_id % 16, in LDS packet j.
            slice_rows = [
                j * PACKET_ROWS + wave_m * 16 for j in range_constexpr(m_slices)
            ]
            lane_rows = [
                slice_rows[j] + lane_id % 16 for j in range_constexpr(m_slices)
            ]

            ### Per-lane global and LDS offsets.
            # g2r mapping: 512 threads = 64 rows x 8 16-byte chunks per packet.
            a_lane_row = tid // 8
            a_lane_chunk = tid % 8
            # A2 row of sorted row r: block * 256 + r. Rows without a route read zero: their voffset points past
            # the descriptor.
            a_src_offsets, scaleA_src_offsets = [], []
            a_rows = [
                a_lane_row + packet * PACKET_ROWS
                for packet in range_constexpr(NUM_PACKETS)
            ]
            for row, fused in zip(a_rows, route_ids(a_rows)):
                _, a_valid = decode(fused)
                a_src_offsets.append(
                    a_valid.select(
                        (block * SORT_BLOCK_M + row) * K + a_lane_chunk * 16,
                        fx.Int32(OOB_OFFSET),
                    )
                )
            for row, fused in zip(lane_rows, route_ids(lane_rows)):
                _, scaleA_valid = decode(fused)
                scaleA_src_offsets.append(
                    scaleA_valid.select(
                        (block * SORT_BLOCK_M + row) * 4, fx.Int32(OOB_OFFSET)
                    )
                )

            a_rsrc = _buffer_resource(argA, a2_rows * K)
            scaleA_rsrc = _buffer_resource(argScaleA, a2_rows * (num_k_tiles * 4))
            b_rsrc = _buffer_resource(
                argB
                + (
                    fx.Int64(expert) * (H * K // 4)
                    + fx.Int64(n_tile) * (TILE_N * K // 4)
                ),
                TILE_N * K,
            )
            # A wave's columns lie in one 128-column scale group: ScaleB of K tile k in lane k, read with
            # readlane_scale_b.
            scale_group = n_tile * 2 + wave_n
            scale_b_offset = (
                (expert * scale_rows_b + scale_group) * num_k_tiles + lane_id
            ) * 4
            scaleB_lanes = _buffer_load_dword(
                _buffer_resource(
                    argScaleB, num_experts * scale_rows_b * (num_k_tiles * 4)
                ),
                (lane_id < num_k_tiles).select(scale_b_offset, fx.Int32(OOB_OFFSET)),
                dtype=fx.Float32,
            )

            loader = wave_id // 2
            b_src_offsets = [
                weight_group(packet, loader) * 16 * K
                + wave_id % 2 * 1024
                + lane_id * 16
                for packet in range_constexpr(NUM_PACKETS)
            ]
            ldsB_wr = _lds_dwords(
                loader * 16 + lane_id % 16, wave_id % 2 * 4 + lane_id // 16
            )
            ldsA_wr = _lds_dwords(a_lane_row, a_lane_chunk)
            # MFMA operand rows: lane_id % 16 selects the row, lane_id // 16 the 16-byte chunk of each 64-byte K
            # half. Per half_k (A) and (n0, half_k) (B) read address; the packet goes in the immediate offset.
            ldsA_rd = [
                _lds_dwords(wave_m * 16 + lane_id % 16, lane_id // 16 + half_k * 4)
                for half_k in range_constexpr(2)
            ]
            ldsB_rd = [
                [
                    _lds_dwords(
                        wave_n * 32 + n0 * 16 + lane_id % 16,
                        lane_id // 16 + half_k * 4,
                    )
                    for half_k in range_constexpr(2)
                ]
                for n0 in range_constexpr(N_REP)
            ]

            ### Register tensors.
            # b_prefetch_reg: the four B packets; a_prefetch_reg: two A slots (packet % 2). Both hold the next K
            # tile in VGPRs until its LDS packet is free.
            b_prefetch_reg = fx.make_rmem_tensor(
                fx.make_layout((4, NUM_PACKETS), (1, 4)), fx.Int32
            )
            a_prefetch_reg = fx.make_rmem_tensor(
                fx.make_layout((4, 2), (1, 4)), fx.Int32
            )
            # frag_A column m_slice * 2 + half_k: all A operands of a K tile, read in stage 0.
            frag_A = fx.make_rmem_tensor(fx.make_layout((4, 8), (1, 4)), fx.Int32)
            # mfma_scaleA column tick * 4 + m_slice (tick = K tile % 2).
            mfma_scaleA = fx.make_rmem_tensor(
                fx.make_layout((1, 8), (1, 1)), fx.Float32
            )
            # frag_C column frag_C_col(m_slice, n_slice): the wave's 64x128 C tile. frag_P column
            # m_slice % 2 * N_REP + n0: one 16-f32 FIFO of unscaled K128 partials. fifo_dq_scale column
            # m_slice % 2: ScaleA * ScaleB of its FIFO pair.
            frag_C = fx.make_rmem_tensor(fx.make_layout((4, 32), (1, 4)), fx.Float32)
            frag_P = fx.make_rmem_tensor(fx.make_layout((4, 4), (1, 4)), fx.Float32)
            fifo_dq_scale = fx.make_rmem_tensor(
                fx.make_layout((1, 2), (1, 1)), fx.Float32
            )

            def lds_view(dwords, count=4):
                return fx.make_view(lds.ab.ptr + dwords, fx.make_layout(count, 1))

            def load_A(packet, ki):
                a_prefetch_reg[None, packet % 2].store(
                    _buffer_load_dwordx4(a_rsrc, a_src_offsets[packet], ki * TILE_K)
                )

            def load_B(packet, ki):
                b_prefetch_reg[None, packet].store(
                    _buffer_load_dwordx4(
                        b_rsrc, b_src_offsets[packet], ki * b_tile_k_bytes
                    )
                )

            def load_scale_a(m_slice, ki):
                # ScaleA of the lane's row of M slice m_slice; the K-tile offset in soffset.
                return Vec.from_elements(
                    [
                        _buffer_load_dword(
                            scaleA_rsrc,
                            scaleA_src_offsets[m_slice],
                            ki * a2_rows * 4,
                            dtype=fx.Float32,
                        )
                    ],
                    fx.Float32,
                )

            def readlane_scale_b(ki):
                return fx.Float32(
                    rocdl.readlane(
                        T.f32, scaleB_lanes.ir_value(), fx.Int32(ki).ir_value()
                    )
                )

            def barrier():
                # A bare s_barrier between scheduling fences: the pipeline issues its own lgkmcnt/vmcnt waits,
                # and gpu.barrier() adds workgroup-scope memory fences that reschedule this pipeline.
                rocdl.sched_barrier(0)
                rocdl.s_barrier()
                rocdl.sched_barrier(0)

            def lds_wr_A(packet):
                lds_view(ldsA_wr + packet * PACKET_DWORDS).store(
                    a_prefetch_reg[None, packet % 2].load()
                )

            def lds_wr_B(packet):
                lds_view(ldsB_wr + (B_BASE + packet * PACKET_DWORDS)).store(
                    b_prefetch_reg[None, packet].load()
                )

            def lds_rd_A():
                # All four A M slices (one per packet) of the K tile.
                for m_slice in range_constexpr(m_slices):
                    for half_k in range_constexpr(2):
                        frag_A[None, m_slice * 2 + half_k].store(
                            lds_view(ldsA_rd[half_k] + m_slice * PACKET_DWORDS).load()
                        )

            def lds_rd_B(packet):
                # B packet p (N slices 2p, 2p + 1) as i64 MFMA operand words: frag_B[n0][half_k][word].
                return [
                    [
                        Vec(
                            lds_view(
                                ldsB_rd[n0][half_k] + (B_BASE + packet * PACKET_DWORDS)
                            ).load()
                        ).bitcast(fx.Int64)
                        for half_k in range_constexpr(2)
                    ]
                    for n0 in range_constexpr(N_REP)
                ]

            def begin_compute_phase():
                # The stage's ds_write/ds_read complete before the barrier; the compute phase runs at priority 3
                # against the other wave group's memory phase.
                rocdl.sched_barrier(0)
                rocdl.s_waitcnt(lgkmcnt=0)
                barrier()
                rocdl.s_setprio(3)

            def end_compute_phase():
                rocdl.s_setprio(0)
                barrier()

            def do_gemm(packet, frag_B, tick, ki):
                # One compute phase: the four A M slices against B packet p, 32 MFMA (m_slices x 4 K steps x
                # N_REP), A and B swapped (D[n][m]). frag_P alternates between the pairs of consecutive M slices;
                # each MFMA is followed by one FP32 FMA that retires one element of the previous M slice's pair
                # into frag_C (for M slice 0: M slice 3 of the previous stage). The last pair of the K loop is
                # drained in finish_k_loop.
                for m_slice in range_constexpr(m_slices):
                    if const_expr(m_slice == 0):
                        retire_m_slice = m_slices - 1
                        retire_packet = (packet - 1) % NUM_PACKETS
                    else:
                        retire_m_slice, retire_packet = m_slice - 1, packet
                    m0 = m_slice % 2
                    for k_step in range_constexpr(4):
                        half_k, word = divmod(k_step, 2)
                        for n0 in range_constexpr(N_REP):
                            p_col = m0 * N_REP + n0
                            mfma_idx = k_step * 2 + n0
                            a_value = Vec(
                                frag_A[None, m_slice * 2 + half_k].load()
                            ).bitcast(fx.Int64)[word]
                            b_value = frag_B[n0][half_k][word]
                            accumulator = (
                                Vec.filled(4, 0.0, fx.Float32)
                                if k_step == 0
                                else Vec(frag_P[None, p_col].load())
                            )
                            # Raw MFMA, not an MMA atom with fx.gemm: one instruction at a time on i64 words of
                            # the LDS fragments with A and B swapped (D[n][m]), each followed by one scale FMA
                            # under sched_barrier.
                            frag_P[None, p_col].store(
                                Vec(
                                    rocdl.mfma_f32_16x16x32_fp8_fp8(
                                        T.f32x4,
                                        [b_value, a_value, accumulator, 0, 0, 0],
                                    )
                                )
                            )
                            # Keep MFMA -> FMA order: the FMA's partial then has two MFMAs of XDL latency cover.
                            rocdl.sched_barrier(0)
                            if const_expr(mfma_idx == 0):
                                dq_scale_a = Vec(
                                    mfma_scaleA[None, tick * 4 + m_slice].load()
                                )[0]
                                dq_scale_b = readlane_scale_b(ki)
                                fifo_dq_scale[None, m0].store(
                                    Vec.from_elements(
                                        [dq_scale_a * dq_scale_b], fx.Float32
                                    )
                                )
                            # Retire one element of the previous pair under each MFMA.
                            retire_col = (1 - m0) * N_REP + mfma_idx // 4
                            sub_frag_C = frag_C[
                                None,
                                frag_C_col(
                                    retire_m_slice,
                                    retire_packet * N_REP + mfma_idx // 4,
                                ),
                            ]
                            elem = mfma_idx % 4
                            sub_frag_C[elem] = fx.fma(
                                Vec(frag_P[None, retire_col].load())[elem],
                                Vec(fifo_dq_scale[None, 1 - m0].load())[0],
                                sub_frag_C[elem],
                            )
                            rocdl.sched_barrier(0)

            def run_k_tile(tick, ki):
                # One K128 tile in four stages; stage p computes the A tile against B packet p. Each stage's
                # memory phase writes the packets loaded one stage earlier (pf1), reads its operands and issues
                # its loads; then its compute phase runs do_gemm. Written and loaded packets belong to tile
                # ki + 1, except B3 written in stage 0 (tile ki); SA is ScaleA, into slot tock = 1 - tick:
                # | Stage | ds_write | ds_read | load A | load B | load scale    |
                # |-------|----------|---------|--------|--------|---------------|
                # | 0     | B3 (ki)  | A0-3 B0 | A0     | B0     | SA0-3 (ki+1)  |
                # | 1     | B0 A0    | B1      | A1     | B1     | -             |
                # | 2     | B1 A1    | B2      | A2 A3  | B2     | -             |
                # | 3     | B2 A2 A3 | B3      | -      | B3     | -             |
                # The last tile re-fetches clamped tiles so it stays inside the loop body.
                ki_next = (ki + 1 < num_k_tiles).select(ki + 1, num_k_tiles - 1)
                tock = 1 - tick
                for packet in range_constexpr(NUM_PACKETS):
                    lds_wr_B((packet - 1) % NUM_PACKETS)
                    if const_expr(packet > 0):
                        lds_wr_A(packet - 1)
                        if const_expr(packet == NUM_PACKETS - 1):
                            lds_wr_A(NUM_PACKETS - 1)
                    rocdl.sched_barrier(0)
                    if const_expr(packet == 0):
                        lds_rd_A()
                    frag_B = lds_rd_B(packet)
                    rocdl.sched_barrier(0)
                    if const_expr(packet == 0):
                        for m_slice in range_constexpr(m_slices):
                            mfma_scaleA[None, tock * 4 + m_slice].store(
                                load_scale_a(m_slice, ki_next)
                            )
                    load_B(packet, ki_next)
                    if const_expr(packet < NUM_PACKETS - 1):
                        load_A(packet, ki_next)
                    if const_expr(packet == 2):
                        load_A(NUM_PACKETS - 1, ki_next)
                    begin_compute_phase()
                    do_gemm(packet, frag_B, tick, ki)
                    end_compute_phase()

            def finish_k_loop():
                # Drain the final FIFO pair: the partials of the last pair (M slice 3, B packet 3) have no later
                # MFMA shadow.
                dq_scale = Vec(fifo_dq_scale[None, 1].load())[0]
                for n0 in range_constexpr(N_REP):
                    sub_frag_C = frag_C[
                        None,
                        frag_C_col(m_slices - 1, (NUM_PACKETS - 1) * N_REP + n0),
                    ]
                    partial = Vec(frag_P[None, N_REP + n0].load())
                    for elem in range_constexpr(4):
                        sub_frag_C[elem] = fx.fma(
                            partial[elem], dq_scale, sub_frag_C[elem]
                        )
                # Pairs with wave_group 1's last K-loop barrier: after it no wave reads the A/B tiles any more.
                if wave_group == 0:
                    barrier()

            def weighted_words(m_slice, n_slice, weight):
                """BF16 of routing weight * the 4 consecutive columns this lane holds (row lane_id % 16)."""
                values = Vec(frag_C[None, frag_C_col(m_slice, n_slice)].load())
                return pack_bf16x2_rne(
                    [values[elem] * weight for elem in range_constexpr(4)]
                )

            ### Prologue: K tile 0 and its scales into LDS / registers.
            for packet in range_constexpr(NUM_PACKETS):
                load_B(packet, 0)
            for pair_begin in range_constexpr(0, NUM_PACKETS, 2):
                for packet in range_constexpr(pair_begin, pair_begin + 2):
                    load_A(packet, 0)
                for packet in range_constexpr(pair_begin, pair_begin + 2):
                    lds_wr_A(packet)
                rocdl.sched_barrier(0)
            for m_slice in range_constexpr(m_slices):
                mfma_scaleA[None, m_slice].store(load_scale_a(m_slice, 0))
            for packet in range_constexpr(NUM_PACKETS):
                lds_wr_B(packet)
            frag_C.fill(0)
            # The first stage retires these zeros as the "previous" pair.
            for p_col in range_constexpr(4):
                frag_P[None, p_col].store(Vec.filled(4, 0.0, fx.Float32))
            for m0 in range_constexpr(2):
                fifo_dq_scale[None, m0].store(Vec.filled(1, 0.0, fx.Float32))
            rocdl.s_waitcnt(lgkmcnt=0)
            barrier()
            # Waves 4-7 trail waves 0-3 by one barrier, so each group's memory phase overlaps the other group's
            # compute phase.
            if wave_group == 1:
                barrier()

            # Two K tiles per iteration alternate the ScaleA slots (tick / tock); an odd num_k_tiles peels tile 0.
            if const_expr(num_k_tiles % 2):
                run_k_tile(0, fx.Int32(0))
            for kidx in range(0, num_k_tiles // 2):
                ki = fx.Int32(kidx) * 2 + num_k_tiles % 2
                run_k_tile(num_k_tiles % 2, ki)
                run_k_tile(1 - num_k_tiles % 2, ki + 1)

            # Output rows are reloaded here (not kept through the K loop) so the loads overlap the drain.
            out_ids = route_ids(lane_rows)
            weights = [
                _buffer_load_dword(
                    weight_rsrc, (block * SORT_BLOCK_M + row) * 4, dtype=fx.Float32
                )
                for row in lane_rows
            ]
            token_offsets = []
            for fused in out_ids:
                out_token, out_valid = decode(fused)
                row_offset = out_token * (H * 2)
                if const_expr(single_store):
                    # Bit 0 marks the token's only local route: a plain store, no other route adds to it.
                    routes = _buffer_load_dword(
                        _buffer_resource(argRouteCounts, num_tokens * 4),
                        out_valid.select(out_token * 4, fx.Int32(OOB_OFFSET)),
                    )
                    row_offset = row_offset | (routes == 1).select(
                        fx.Int32(1), fx.Int32(0)
                    )
                token_offsets.append(out_valid.select(row_offset, fx.Int32(-1)))
            out_base = fx.Int64(fx.ptrtoint(argC)).ir_value()
            transpose = wave_id * (16 * TRANSPOSE_PITCH)
            write_base = transpose + lane_id % 16 * TRANSPOSE_PITCH + lane_id // 16 * 2
            read_base = transpose + lane_id // 32 * TRANSPOSE_PITCH + lane_id % 32
            column_base = n_tile * (TILE_N * 2) + wave_n * wave_bytes + lane_id % 32 * 4
            finish_k_loop()
            # LLVM does not count the asm atomics: retire every load first so no later vmcnt wait covers them.
            rocdl.s_waitcnt(vmcnt=0)
            for j in range_constexpr(m_slices):
                # Atomic i of a group covers rows 2i (lanes 0-31) and 2i + 1 (lanes 32-63) of slice j.
                row_offsets = [
                    fx.Int32(
                        rocdl.ds_bpermute(
                            T.i32,
                            ((lane_id // 32 + 2 * i) * 4).ir_value(),
                            token_offsets[j].ir_value(),
                        )
                    )
                    for i in range_constexpr(8)
                ]
                for c in range_constexpr(col_groups):
                    for n_local in range_constexpr(4):
                        lds_view(write_base + n_local * 8, 2).store(
                            Vec.from_elements(
                                weighted_words(j, c * 4 + n_local, weights[j]), fx.Int32
                            )
                        )
                    # One opaque copy of all 8 LDS reads: one wait, and LLVM cannot sink a read into its
                    # atomic's branch (which serializes 8 LDS round trips).
                    reads = [
                        Vec(lds_view(read_base + 2 * i * TRANSPOSE_PITCH, 1).load())[
                            0
                        ].ir_value()
                        for i in range_constexpr(8)
                    ]
                    copies = llvm.inline_asm(
                        ir.Type.parse("!llvm.struct<(" + ", ".join(["i32"] * 8) + ")>"),
                        reads,
                        "",
                        ",".join(["=v"] * 8 + [str(i) for i in range(8)]),
                        has_side_effects=True,
                    )
                    for i in range_constexpr(8):
                        value = fx.Int32(llvm.extractvalue(T.i32, copies, [i]))
                        row_offset = row_offsets[i]
                        if const_expr(single_store):
                            address = (
                                (row_offset & -2) + column_base + c * 128
                            ).ir_value()
                            if (row_offset >= 0) & ((row_offset & 1) == 1):
                                llvm.inline_asm(
                                    None,
                                    [address, value.ir_value(), out_base],
                                    "global_store_dword $0, $1, $2",
                                    "v,v,s",
                                    has_side_effects=True,
                                )
                            if (row_offset >= 0) & ((row_offset & 1) == 0):
                                llvm.inline_asm(
                                    None,
                                    [address, value.ir_value(), out_base],
                                    "global_atomic_pk_add_bf16 $0, $1, $2",
                                    "v,v,s",
                                    has_side_effects=True,
                                )
                        else:
                            if row_offset >= 0:
                                llvm.inline_asm(
                                    None,
                                    [
                                        (row_offset + column_base + c * 128).ir_value(),
                                        value.ir_value(),
                                        out_base,
                                    ],
                                    "global_atomic_pk_add_bf16 $0, $1, $2",
                                    "v,v,s",
                                    has_side_effects=True,
                                )

        if active:
            # Routes fill a block from row 0: no route at row 128 leaves rows 128..255 empty.
            _, has_row_128 = decode(
                uniform(
                    _buffer_load_dword(
                        sorted_rsrc, (block * SORT_BLOCK_M + SMALL_M_ROWS) * 4
                    )
                )
            )
            # Distinct last instructions: SimplifyCFG must not sink the pipelines' common tail into one block (phis of
            # the atomics' SGPR base miscompile).
            if has_row_128:
                run_task()
                llvm.inline_asm(None, [], "; bm256 task", "", has_side_effects=True)
            else:
                bm128_task(
                    SimpleNamespace(
                        argA=argA,
                        argB=argB,
                        argC=argC,
                        argScaleA=argScaleA,
                        argScaleB=argScaleB,
                        argSortedIds=argSortedIds,
                        argSortedWeights=argSortedWeights,
                        argExpertIds=argExpertIds,
                        argRouteCounts=argRouteCounts,
                        num_tokens=num_tokens,
                        num_blocks=num_blocks,
                        tid=tid,
                        block=block,
                        n_tile=n_tile,
                        lds=lds.ab.ptr,
                    )
                )
                llvm.inline_asm(None, [], "; bm128 task", "", has_side_effects=True)

    @flyc.jit
    def launch_down(
        argA: fx.Pointer,
        argB: fx.Pointer,
        argC: fx.Pointer,
        argScaleA: fx.Pointer,
        argScaleB: fx.Pointer,
        argSortedIds: fx.Pointer,
        argSortedWeights: fx.Pointer,
        argExpertIds: fx.Pointer,
        argNumValid: fx.Pointer,
        argRouteCounts: fx.Pointer,
        num_tokens: fx.Int32,
        num_blocks: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        grid_x = (num_blocks * n_tiles + 7) // 8 * 8
        down_kernel(
            argA,
            argB,
            argC,
            argScaleA,
            argScaleB,
            argSortedIds,
            argSortedWeights,
            argExpertIds,
            argNumValid,
            argRouteCounts,
            num_tokens,
            num_blocks,
            value_attrs={"llvm.passthrough": [["target-features", "-packed-fp32-ops"]]},
        ).launch(
            grid=(grid_x, 1, 1),
            block=(512, 1, 1),
            stream=stream,
        )

    launch_down.compile_hints["target_features"] = "-packed-fp32-ops"
    return launch_down


@functools.cache
def compile_moe_route_counts(topk):
    """counts[token] += 1 for every valid sorted ID (counts zeroed by the caller): local routes per token."""

    @flyc.kernel(known_block_size=[SORT_BLOCK_M, 1, 1])
    def count_kernel(
        argSortedIds: fx.Pointer,
        argNumValid: fx.Pointer,
        argCounts: fx.Pointer,
        num_tokens: fx.Int32,
        num_rows: fx.Int32,
    ):
        position = fx.Int32(fx.block_idx.x) * SORT_BLOCK_M + fx.thread_idx.x
        valid_rows = _buffer_load_dword(_buffer_resource(argNumValid, 4), 0)
        fused = _buffer_load_dword(
            _buffer_resource(argSortedIds, num_rows * 4), position * 4
        )
        token = fused & TOKEN_MASK
        topk_slot = (fused >> 24) & 255
        if (token < num_tokens) & (topk_slot < topk) & (position < valid_rows):
            llvm.inline_asm(
                None,
                [
                    (token * 4).ir_value(),
                    fx.Int32(1).ir_value(),
                    fx.Int64(fx.ptrtoint(argCounts)).ir_value(),
                ],
                "global_atomic_add $0, $1, $2",
                "v,v,s",
                has_side_effects=True,
            )

    @flyc.jit
    def launch_route_counts(
        argSortedIds: fx.Pointer,
        argNumValid: fx.Pointer,
        argCounts: fx.Pointer,
        num_tokens: fx.Int32,
        num_rows: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        count_kernel(argSortedIds, argNumValid, argCounts, num_tokens, num_rows).launch(
            grid=((num_rows + SORT_BLOCK_M - 1) // SORT_BLOCK_M, 1, 1),
            block=(SORT_BLOCK_M, 1, 1),
            stream=stream,
        )

    return launch_route_counts


def moe_route_counts(
    sorted_ids, num_valid_ids, expert_ids, counts, topk, block_m=SORT_BLOCK_M
):
    """counts [tokens] int32 = number of local routes of each token (refilled); block_m: rows per sorted block."""
    counts.zero_()
    _run_compiled(
        compile_moe_route_counts(topk),
        ptr_arg(sorted_ids, fx.Int32),
        ptr_arg(num_valid_ids, fx.Int32),
        ptr_arg(counts, fx.Int32),
        counts.numel(),
        expert_ids.numel() * block_m,
        current_stream_arg(counts.device),
        specialization_key=counts.device,
    )
    return counts


@functools.cache
def compile_moe_zero_rows(hidden_dim, bounded=False):
    """out[token] = 0 unless counts[token] == 1 (those rows are stored by the single_store Down kernel).

    bounded: only tokens below num_rows[0] (device int32, e.g. an EP receive count) are cleared.
    """
    H = hidden_dim
    chunks = H // 8
    # 4 tokens per wave, 16 per workgroup: one workgroup per token is dispatch bound (~23 us at 32K tokens).
    tokens_per_wave = 4

    @flyc.kernel(known_block_size=[256, 1, 1])
    def zero_kernel(
        argCounts: fx.Pointer,
        argC: fx.Pointer,
        argNumRows: fx.Pointer,
        num_tokens: fx.Int32,
    ):
        wave_id = fx.Int32(
            rocdl.readfirstlane(T.i32, (fx.thread_idx.x // 64).ir_value())
        )
        lane_id = fx.thread_idx.x % 64
        counts = fx.get_iter(
            fx.rocdl.make_buffer_tensor(
                fx.make_view(argCounts, fx.make_layout(1, 1)),
                max_size=False,
                num_records_bytes=num_tokens * 4,
            )
        )
        limit = num_tokens
        if const_expr(bounded):
            num_rows = fx.get_iter(
                fx.rocdl.make_buffer_tensor(
                    fx.make_view(argNumRows, fx.make_layout(1, 1)),
                    max_size=False,
                    num_records_bytes=4,
                )
            )
            limit = fx.Int32(rocdl.s_buffer_load(num_rows, fx.Int32(0)))
        c_store_rsrc = _buffer_resource(argC, num_tokens * (H * 2))
        for slot in range_constexpr(tokens_per_wave):
            token = (fx.Int32(fx.block_idx.x) * 4 + wave_id) * tokens_per_wave + slot
            # Past num_tokens the count reads 0 and the stores fall out of the descriptor.
            if (fx.Int32(rocdl.s_buffer_load(counts, token)) != 1) & (token < limit):
                for part in range_constexpr((chunks + 63) // 64):
                    chunk = lane_id + part * 64
                    rocdl.raw_ptr_buffer_store(
                        Vec.filled(4, 0, fx.Int32).ir_value(),
                        c_store_rsrc,
                        (chunk < chunks)
                        .select(chunk * 16, fx.Int32(OOB_OFFSET))
                        .ir_value(),
                        (token * (H * 2)).ir_value(),
                        aux=ir.IntegerAttr.get(T.i32, 0),
                    )

    @flyc.jit
    def launch_zero_rows(
        argCounts: fx.Pointer,
        argC: fx.Pointer,
        argNumRows: fx.Pointer,
        num_tokens: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        zero_kernel(argCounts, argC, argNumRows, num_tokens).launch(
            grid=(
                (num_tokens + 4 * tokens_per_wave - 1) // (4 * tokens_per_wave),
                1,
                1,
            ),
            block=(256, 1, 1),
            stream=stream,
        )

    return launch_zero_rows


def moe_zero_rows(out, counts, num_rows=None):
    """Zero the rows of out [tokens, H] whose token does not have exactly one local route.

    num_rows: optional device int32 tensor; rows from num_rows[0] on are left untouched.
    """
    _run_compiled(
        compile_moe_zero_rows(out.shape[1], num_rows is not None),
        ptr_arg(counts, fx.Int32),
        ptr_arg(out, fx.Int32),
        ptr_arg(counts if num_rows is None else num_rows, fx.Int32),
        out.shape[0],
        current_stream_arg(out.device),
        specialization_key=out.device,
    )
    return out


def moe_down_a8w8_blockscale_gfx942_lds(
    a2,
    w2,
    a2_scale_t,
    w2_scale,
    sorted_ids,
    sorted_weights,
    expert_ids,
    num_valid_ids,
    out,
    topk,
    zero_out=True,
    single_store=False,
    route_counts=None,
):
    """out [tokens, H] BF16 += routing weight * (a2 row @ w2[expert]^T) for every route, with BF16 atomics.

    a2 [blocks * 256, I] FP8 sorted-row (moe_gateup_a8w8_blockscale_gfx942_lds output) with a2_scale_t
    [I/128, blocks * 256]; w2 shuffle_weight(16,16) of [E, H, I] FP8, w2_scale [E, H/128, I/128], sorted_weights
    [blocks * 256] FP32 alongside sorted_ids. zero_out=False keeps out's contents. single_store=True stores the rows
    of single-route tokens instead (route_counts: precomputed moe_route_counts, else computed here) and zero_out
    then clears only the other rows. Of a block with no route at row 128 it reads rows 0..127 if the block
    continues the previous block's expert, else only its 16-row slices up to the last route.
    """
    tokens = out.shape[0]
    if single_store and route_counts is None:
        route_counts = torch.empty(tokens, device=out.device, dtype=torch.int32)
        moe_route_counts(sorted_ids, num_valid_ids, expert_ids, route_counts, topk)
    if zero_out:
        if single_store:
            moe_zero_rows(out, route_counts)
        else:
            out.zero_()
    inter_dim = a2.shape[1]
    num_experts, hidden_dim, _ = w2.shape
    num_blocks = expert_ids.numel()
    capacity = num_blocks * SORT_BLOCK_M
    validate_parameters(tokens, hidden_dim, inter_dim, topk, num_experts, capacity)
    assert (
        sorted_ids.numel() >= capacity
        and sorted_weights.numel() >= capacity
        and a2.shape[0] >= capacity
    )
    assert (
        not single_store
        or route_counts.shape == (tokens,)
        and route_counts.dtype == torch.int32
    )
    launch_down = compile_moe_down_a8w8_blockscale_gfx942_lds(
        hidden_dim, inter_dim, topk, num_experts, bool(single_store)
    )
    _run_compiled(
        launch_down,
        ptr_arg(a2, fx.Int32),
        ptr_arg(w2, fx.Int32),
        ptr_arg(out, fx.Int32),
        ptr_arg(a2_scale_t, fx.Float32),
        ptr_arg(w2_scale, fx.Float32),
        ptr_arg(sorted_ids, fx.Int32),
        ptr_arg(sorted_weights, fx.Float32),
        ptr_arg(expert_ids, fx.Int32),
        ptr_arg(num_valid_ids, fx.Int32),
        ptr_arg(route_counts if single_store else out, fx.Int32),
        tokens,
        num_blocks,
        current_stream_arg(out.device),
        specialization_key=out.device,
    )
    return out
