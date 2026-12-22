# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# ruff: noqa: B008, PIE808
# B008: the launchers take a typed fx.Stream default for FlyDSL's tracing; PIE808: the traced loops spell out
# their start.

"""gfx942 FP8 block-scale MoE GateUp on a 2x4 wave grid, A and B both staged through LDS.

For every sorted row, act(gate) * up (act: SiLU or GELU; gate and up from one FP8 GEMM) is quantized to FP8 per
(row, 128 columns) with FP32 scale amax / 240 and written at sorted row block * 256 + row of [blocks * 256, I]
(scales [I/128, blocks * 256]): the A2 of moe_down_a8w8_blockscale_gfx942_lds. B is aiter shuffle_weight(16,16) of
[E, 2I, K] (gate rows, then up rows); scales are FP32: A [K/128, tokens], B [E, 2I/128, K/128]. Sorted IDs are
(slot << 24) | token as from aiter moe_sorting(256); padding rows use an invalid token or slot, and blocks past
ceil(num_valid_ids[0] / 256) are never read, so sort buffers may keep spare capacity.

One workgroup runs one N tile (128 gate + 128 up columns) of one 256-row sorted block and picks its pipeline from
the block's row 128 (the sort packs a block's routes from row 0):
- a route at row 128: the 256-row pipeline of this file (BM256);
- no route at row 128 (at most 128 routes): the BM128 pipeline of moe_bm128_a8w8_blockscale_gfx942, which streams
  the weights straight into VGPRs and computes 16-row slices: those that hold routes, or rows 0..127 of a block
  that continues the previous block's expert.
Rows a pipeline does not compute are not written.

BM256: per K128 block, A rows
are gathered by sorted ID with eight lanes per row (128 B per row per load) into a 32 KiB LDS tile, and the B
packets gate0, gate1, up0, up1 (64 rows each) fill another 32 KiB. The pipeline follows the gfx942 FP8
block-scale GEMM 2x4-LDS pf1 pipeline (gemm_a8w8_blockscale_8wave_gfx942.py, whose names and load / LDS / MFMA
helpers this file uses): 2 waves along M (128 rows) x 4 along N (32 gate + 32 up columns); B is read for the whole
K block at stage 0 (frag_B), A streams one 64-row packet per stage (frag_A), and each packet of the next K block is
written to LDS one stage after its load. B rows are placed in LDS so that every wave's gate (and up) columns are
contiguous. The B scales of a K block (one gate, one up value) are scalar loads (s_buffer_load_dword) into SGPRs,
issued one K block ahead at the start of the previous block's last compute phase: the lgkmcnt(0) before the next
compute phase, a compute and a memory phase later, covers them, so they add no wait and hidden_dim has no bound of
their own. Row maxima meet in LDS across the waves along N, and the FP8 tile goes through LDS so that every
dwordx4 store writes 8 full rows x 128 B.
"""

import functools
from types import SimpleNamespace

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from aiter.aot.flydsl.aot_launch import aot_factory

from ....kernels_common import ceildiv
from ....tensor_shim import _run_compiled, current_stream_arg, ptr_arg
from .helpers import (
    ACTIVATION_MULS,
    _buffer_load_dword,
    _buffer_load_dwordx4,
    _buffer_ptr,
    _buffer_resource,
    _buffer_store,
    _readfirstlane,
    _s_buffer_load_f32,
)

SORT_BLOCK_M = 256
# A block with no route at this row holds at most this many routes.
SMALL_M_ROWS = 128
TILE_N = 128
TILE_K = 128
TOKEN_MASK = 0xFFFFFF
# Past every descriptor used here; stays out of range after adding a tile-local byte offset.
OOB_OFFSET = 0x7FFF0000
# A and B tiles are four LDS packets of 64 rows x 128 bytes; stage p of a K tile computes the streamed packet p.
PACKET_ROWS = 64
NUM_PACKETS = SORT_BLOCK_M // PACKET_ROWS
PACKET_DWORDS = PACKET_ROWS * TILE_K // 4
# Per packet, a wave repeats its 16x16 MFMA tile twice along M (32 rows apart) and twice along N.
PHASE_M_REP = 2
N_REP = 2
# Largest finite FP8 E4M3FNUZ (gfx942).
FP8_MAX = 240.0


def validate_parameters(tokens, inter_dim, hidden_dim, topk, num_experts):
    if not 0 < tokens <= TOKEN_MASK:
        raise ValueError(f"tokens must be in [1, {TOKEN_MASK}]")
    if inter_dim <= 0 or inter_dim % TILE_N:
        raise ValueError("inter_dim must be a positive multiple of 128")
    if hidden_dim < TILE_K or hidden_dim % TILE_K:
        raise ValueError("hidden_dim must be a positive multiple of 128")
    if not 0 < topk < 256 or num_experts <= 0:
        raise ValueError("require 0 < topk < 256 and num_experts > 0")
    # Descriptor byte counts and every voffset must stay below OOB_OFFSET. The output is sized by the sort
    # capacity, which the caller checks.
    extents = {
        "a": tokens * hidden_dim,
        "a_scale": tokens * (hidden_dim // TILE_K) * 4,
        "weight tile": (inter_dim + TILE_N) * hidden_dim,
    }
    over = [f"{name}={size:,}" for name, size in extents.items() if size >= OOB_OFFSET]
    if over:
        raise ValueError("buffer byte extents too large: " + ", ".join(over))


def _lds_dwords(row, dwordx4_chunk):
    # XOR swizzle of the 16-byte chunk keeps MFMA-pattern ds_read_b128 conflict free.
    return row * (TILE_K // 4) + ((row ^ dwordx4_chunk) & 7) * 4


@aot_factory("moe_gfx942_fp8_blockscale_gateup")
@functools.cache
def compile_moe_gateup_a8w8_blockscale_gfx942_lds(
    inter_dim, hidden_dim, topk, num_experts, activation="silu"
):
    # Imported here: the BM128 module takes this module's constants.
    from .moe_bm128_a8w8_blockscale_gfx942 import LDS_DWORDS as BM128_LDS_DWORDS
    from .moe_bm128_a8w8_blockscale_gfx942 import compile_moe_bm128

    validate_parameters(1, inter_dim, hidden_dim, topk, num_experts)
    if activation not in ACTIVATION_MULS:
        raise ValueError(f"activation must be one of {tuple(ACTIVATION_MULS)}")
    act_mul = ACTIVATION_MULS[activation]
    bm128_task = compile_moe_bm128(
        "gateup", inter_dim, hidden_dim, topk, num_experts, activation=activation
    )
    I, K = inter_dim, hidden_dim
    num_k_tiles = K // TILE_K
    n_tiles = I // TILE_N
    b_tile_k_bytes = TILE_K * 16
    scale_rows_b = 2 * I // 128
    # 16-row M / N slices per wave; N slices are gate first, then the matching up slices.
    m_slices = 8
    n_slices = 4
    gate_slices = 2
    side_rows = [0, I]

    def frag_C_col(m_slice, n_slice):
        return m_slice * n_slices + n_slice

    @fx.struct
    class LDS:
        # A tile in dwords [0, 4 packets), B tile after it.
        ab: fx.Array[fx.Int32, 8 * PACKET_DWORDS, 16]

    B_BASE = 4 * PACKET_DWORDS
    assert BM128_LDS_DWORDS <= 8 * PACKET_DWORDS
    # Per-row |x| maxima of each wave along N, 4 dwords per row after the FP8 tile (A area).
    ROW_MAX_BASE = B_BASE
    col_waves = 4

    @flyc.kernel(known_block_size=[512, 1, 1])
    def gateup_kernel(
        argA: fx.Pointer,
        argB: fx.Pointer,
        argC: fx.Pointer,
        argScaleC: fx.Pointer,
        argScaleA: fx.Pointer,
        argScaleB: fx.Pointer,
        argSortedIds: fx.Pointer,
        argExpertIds: fx.Pointer,
        argNumValid: fx.Pointer,
        num_tokens: fx.Int32,
        num_blocks: fx.Int32,
        bm128_k_pairs: fx.Int32,
    ):
        tid = fx.thread_idx.x
        lane_id = tid % 64
        wave_id = tid // 64
        # Wave indices in SGPRs (_readfirstlane): the staggered `if wave_m == ...` barriers branch on scalars.
        wave_m = _readfirstlane(tid // 256)
        wave_n = _readfirstlane(wave_id % 4)
        pid = fx.block_idx.x

        valid_rows = _readfirstlane(
            _buffer_load_dword(_buffer_resource(argNumValid, 4), 0)
        )
        valid_blocks = ceildiv(valid_rows, SORT_BLOCK_M)
        valid_blocks = fx.min(valid_blocks, num_blocks)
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
            expert_rsrc = _buffer_resource(argExpertIds, num_blocks * 4)

            def route_ids(block, rows):
                return [
                    _buffer_load_dword(sorted_rsrc, (block * SORT_BLOCK_M + row) * 4)
                    for row in rows
                ]

            # M slice j = packet * PHASE_M_REP + m0 covers block rows slice_rows[j] + lane_id % 16, in LDS packet
            # j // 2.
            slice_rows = [
                j // 2 * PACKET_ROWS + j % 2 * 32 + wave_m * 16
                for j in range_constexpr(m_slices)
            ]

            ### Per-lane global and LDS offsets.
            # g2r mapping: 512 threads = 64 rows x 8 16-byte chunks per packet.
            a_lane_row = tid // 8
            a_lane_chunk = tid % 8

            a_rsrc = _buffer_resource(argA, num_tokens * K)
            scaleA_rsrc = _buffer_resource(argScaleA, num_tokens * (num_k_tiles * 4))
            scaleB_ptr = _buffer_ptr(
                argScaleB, num_experts * scale_rows_b * (num_k_tiles * 4)
            )
            c_store_rsrc = _buffer_resource(argC, num_blocks * (SORT_BLOCK_M * I))
            scaleC_store_rsrc = _buffer_resource(
                argScaleC, num_blocks * (SORT_BLOCK_M * (I // 128) * 4)
            )

            # LDS rows [16 g, 16 g + 16) of B packet q hold this 16-row weight group of side q // 2, so
            # each wave's N slices are adjacent gate (and up) columns.
            loader = wave_id // 2
            weight_groups = [loader * 2 + q % 2 for q in range(4)]
            b_src_offsets = [
                (side_rows[q // 2] + weight_groups[q] * 16) * K
                + wave_id % 2 * 1024
                + lane_id * 16
                for q in range_constexpr(4)
            ]
            ldsB_wr = _lds_dwords(
                loader * 16 + lane_id % 16, wave_id % 2 * 4 + lane_id // 16
            )
            ldsA_wr = _lds_dwords(a_lane_row, a_lane_chunk)
            # MFMA operand rows: lane_id % 16 selects the row, lane_id // 16 the 16-byte chunk of each 64-byte K
            # half. Per (m0, half_k) read address; the packet goes in the immediate offset.
            ldsA_rd = [
                [
                    _lds_dwords(
                        m0 * 32 + wave_m * 16 + lane_id % 16,
                        lane_id // 16 + half_k * 4,
                    )
                    for half_k in range_constexpr(2)
                ]
                for m0 in range_constexpr(PHASE_M_REP)
            ]
            ldsB_rd = [
                _lds_dwords(wave_n * 16 + lane_id % 16, lane_id // 16 + half_k * 4)
                for half_k in range_constexpr(2)
            ]

            ### Register tensors.
            # a_prefetch_reg: the four A packets; b_prefetch_reg: two B slots (packet % 2). Both hold the next K
            # tile in VGPRs until its LDS packet is free.
            a_prefetch_reg = fx.make_rmem_tensor(
                fx.make_layout((4, NUM_PACKETS), (1, 4)), fx.Int32
            )
            b_prefetch_reg = fx.make_rmem_tensor(
                fx.make_layout((4, 2), (1, 4)), fx.Int32
            )
            # frag_B column n_slice * 2 + half_k (n_slice = quadrant_n * N_REP + n0): all B operands of a K tile,
            # read in stage 0.
            frag_B = fx.make_rmem_tensor(fx.make_layout((4, 8), (1, 4)), fx.Int32)
            # mfma_scaleA column packet % 2 * 2 + m0.
            mfma_scaleA = fx.make_rmem_tensor(
                fx.make_layout((1, 4), (1, 1)), fx.Float32
            )
            # frag_C column frag_C_col(m_slice, n_slice): the wave's 128x64 C tile. frag_P column m0 * N_REP + n0:
            # one 16-f32 FIFO of unscaled K128 partials. fifo_dq_scale column m0: ScaleA * ScaleB of FIFO pair m0.
            frag_C = fx.make_rmem_tensor(fx.make_layout((4, 32), (1, 4)), fx.Float32)
            frag_P = fx.make_rmem_tensor(fx.make_layout((4, 4), (1, 4)), fx.Float32)
            fifo_dq_scale = fx.make_rmem_tensor(
                fx.make_layout((1, 2), (1, 1)), fx.Float32
            )
            # scale_b_reg column quadrant_n (0 gate, 1 up): the ScaleB of the K tile in compute, wave-uniform (SGPRs).
            scale_b_reg = fx.make_rmem_tensor(
                fx.make_layout((1, 2), (1, 1)), fx.Float32
            )

            ### The task's expert, A rows and B tile.
            expert = _readfirstlane(_buffer_load_dword(expert_rsrc, block * 4))
            a_ids = route_ids(
                block,
                [
                    a_lane_row + packet * PACKET_ROWS
                    for packet in range_constexpr(NUM_PACKETS)
                ],
            )
            scaleA_ids = route_ids(
                block, [slice_rows[j] + tid % 16 for j in range_constexpr(m_slices)]
            )
            # Rows without a route read zero: their voffset points past the descriptor.
            a_src_offsets, scaleA_src_offsets = [], []
            for fused in a_ids:
                token, valid = decode(fused)
                a_src_offsets.append(
                    valid.select(token * K + a_lane_chunk * 16, fx.Int32(OOB_OFFSET))
                )
            for fused in scaleA_ids:
                token, valid = decode(fused)
                scaleA_src_offsets.append(valid.select(token * 4, fx.Int32(OOB_OFFSET)))
            # Dword index of the task's gate and up ScaleB rows: one value per K tile.
            scaleB_rows = [
                (expert * scale_rows_b + n_tile + side * (I // 128)) * num_k_tiles
                for side in range_constexpr(2)
            ]

            def load_scale_b(ki):
                """The gate and up ScaleB of K tile ki: one s_buffer_load_dword each, into SGPRs."""
                return [_s_buffer_load_f32(scaleB_ptr, row + ki) for row in scaleB_rows]

            def set_scale_b(values):
                for quadrant_n in range_constexpr(2):
                    scale_b_reg[None, quadrant_n].store(
                        Vec.from_elements([values[quadrant_n]], fx.Float32)
                    )

            # K tile 0's ScaleB; start_k_loop's lgkmcnt(0) waits for it.
            set_scale_b(load_scale_b(fx.Int32(0)))
            b_rsrc = _buffer_resource(
                argB
                + (
                    fx.Int64(expert) * (2 * I * K // 4)
                    + fx.Int64(n_tile) * (TILE_N * K // 4)
                ),
                (I + TILE_N) * K,
            )

            def lds_view(dwords, count=4):
                return fx.make_view(lds.ab.ptr + dwords, fx.make_layout(count, 1))

            def lds_wr_A(packet):
                lds_view(ldsA_wr + packet * PACKET_DWORDS).store(
                    a_prefetch_reg[None, packet].load()
                )

            def lds_wr_B(packet):
                lds_view(ldsB_wr + (B_BASE + packet * PACKET_DWORDS)).store(
                    b_prefetch_reg[None, packet % 2].load()
                )

            def lds_rd_B():
                # All four B slices (gate n_slice 0-1, up 2-3) of the K tile.
                for quadrant_n in range_constexpr(2):
                    for n0 in range_constexpr(N_REP):
                        n_slice = quadrant_n * N_REP + n0
                        for half_k in range_constexpr(2):
                            frag_B[None, n_slice * 2 + half_k].store(
                                lds_view(
                                    ldsB_rd[half_k] + (B_BASE + n_slice * PACKET_DWORDS)
                                ).load()
                            )

            def lds_rd_A(packet):
                # A packet p as i64 MFMA operand words: frag_A[m0][half_k][word].
                return [
                    [
                        Vec(
                            lds_view(
                                ldsA_rd[m0][half_k] + packet * PACKET_DWORDS
                            ).load()
                        ).bitcast(fx.Int64)
                        for half_k in range_constexpr(2)
                    ]
                    for m0 in range_constexpr(PHASE_M_REP)
                ]

            def load_A(packet, ki):
                a_prefetch_reg[None, packet].store(
                    _buffer_load_dwordx4(a_rsrc, a_src_offsets[packet], ki * TILE_K)
                )

            def load_B(packet, ki):
                b_prefetch_reg[None, packet % 2].store(
                    _buffer_load_dwordx4(
                        b_rsrc, b_src_offsets[packet], ki * b_tile_k_bytes
                    )
                )

            def load_scale_a(packet, m0, ki):
                # ScaleA of the lane's row of M slice packet * PHASE_M_REP + m0; the K-tile offset in soffset.
                return Vec.from_elements(
                    [
                        _buffer_load_dword(
                            scaleA_rsrc,
                            scaleA_src_offsets[packet * PHASE_M_REP + m0],
                            ki * num_tokens * 4,
                            dtype=fx.Float32,
                        )
                    ],
                    fx.Float32,
                )

            def barrier():
                # A bare s_barrier between scheduling fences: the pipeline issues its own lgkmcnt/vmcnt waits,
                # and gpu.barrier() adds workgroup-scope memory fences that reschedule this pipeline.
                rocdl.sched_barrier(0)
                rocdl.s_barrier()
                rocdl.sched_barrier(0)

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

            def do_gemm(packet, frag_A, under_first_mfma=None):
                # One compute phase: A packet p against the four B slices, 32 MFMA (2 quadrant_n x PHASE_M_REP x
                # 4 K steps x N_REP), A and B swapped (D[n][m]); quadrant_n 0 is gate, 1 is up. frag_P holds the
                # unscaled K128 partials of the pair (quadrant_n, m0); each MFMA is followed by one FP32 FMA that
                # retires one element of the previous pair into frag_C (for the first pair: the last pair of the
                # previous stage). The last pair of the K loop is drained in finish_k_loop. under_first_mfma() is
                # emitted after the first MFMA, which then starts the phase.
                for quadrant_n in range_constexpr(2):
                    previous_packet = (
                        (packet - 1) % NUM_PACKETS if quadrant_n == 0 else packet
                    )
                    for m0 in range_constexpr(PHASE_M_REP):
                        if const_expr(m0 == 0):
                            retire_m_slice = previous_packet * PHASE_M_REP + 1
                            retire_quadrant_n = 1 - quadrant_n
                        else:
                            retire_m_slice = packet * PHASE_M_REP
                            retire_quadrant_n = quadrant_n
                        for k_step in range_constexpr(4):
                            half_k, word = divmod(k_step, 2)
                            for n0 in range_constexpr(N_REP):
                                p_col = m0 * N_REP + n0
                                mfma_idx = k_step * 2 + n0
                                a_value = frag_A[m0][half_k][word]
                                b_value = Vec(
                                    frag_B[
                                        None, (quadrant_n * N_REP + n0) * 2 + half_k
                                    ].load()
                                ).bitcast(fx.Int64)[word]
                                accumulator = (
                                    Vec.filled(4, 0.0, fx.Float32)
                                    if k_step == 0
                                    else Vec(frag_P[None, p_col].load())
                                )
                                # Raw MFMA, not an MMA atom with fx.gemm: one instruction at a time on i64 words
                                # of the LDS fragments with A and B swapped (D[n][m]), each followed by one scale
                                # FMA under sched_barrier.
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
                                if const_expr(
                                    under_first_mfma is not None
                                    and quadrant_n == 0
                                    and m0 == 0
                                    and mfma_idx == 0
                                ):
                                    under_first_mfma()
                                if const_expr(mfma_idx == 0):
                                    dq_scale_a = Vec(
                                        mfma_scaleA[None, packet % 2 * 2 + m0].load()
                                    )[0]
                                    dq_scale_b = Vec(
                                        scale_b_reg[None, quadrant_n].load()
                                    )[0]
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
                                        retire_quadrant_n * N_REP + mfma_idx // 4,
                                    ),
                                ]
                                elem = mfma_idx % 4
                                sub_frag_C[elem] = fx.fma(
                                    Vec(frag_P[None, retire_col].load())[elem],
                                    Vec(fifo_dq_scale[None, 1 - m0].load())[0],
                                    sub_frag_C[elem],
                                )
                                rocdl.sched_barrier(0)

            def run_k_tile(ki):
                # One K128 tile in four stages; stage p computes A packet p against the B tile. Each stage's memory
                # phase writes the packets loaded one stage earlier (pf1), reads its operands and issues its loads;
                # then its compute phase runs do_gemm. Written and loaded packets belong to tile ki + 1, except
                # A3 written in stage 0 (tile ki); SA is the ScaleA of an A packet:
                # | Stage | ds_write | ds_read | load A | load B | load scale |
                # |-------|----------|---------|--------|--------|------------|
                # | 0     | A3 (ki)  | B0-3 A0 | A0     | B0     | SA1        |
                # | 1     | A0 B0    | A1      | A1     | B1     | SA2        |
                # | 2     | A1 B1    | A2      | A2     | B2 B3  | SA3        |
                # | 3     | A2 B2 B3 | A3      | A3     | -      | SA0 (ki+1) |
                # The ScaleB of tile ki + 1 is loaded under the first MFMA of stage 3: the next wait for it, the
                # lgkmcnt(0) before stage 0's compute phase, is a compute and a memory phase later.
                # The last tile re-fetches clamped tiles so it stays inside the loop body.
                # A select, not fx.min: the min changes this scheduler-tuned loop's ISA.
                ki_next = (ki + 1 < num_k_tiles).select(ki + 1, num_k_tiles - 1)
                next_scale_b = []

                def load_next_scale_b():
                    next_scale_b.extend(load_scale_b(ki_next))

                for packet in range_constexpr(NUM_PACKETS):
                    if const_expr(packet == 0):
                        lds_wr_A(NUM_PACKETS - 1)
                    else:
                        lds_wr_A(packet - 1)
                        lds_wr_B(packet - 1)
                        if const_expr(packet == NUM_PACKETS - 1):
                            lds_wr_B(NUM_PACKETS - 1)
                    rocdl.sched_barrier(0)
                    if const_expr(packet == 0):
                        lds_rd_B()
                    frag_A = lds_rd_A(packet)
                    rocdl.sched_barrier(0)
                    for m0 in range_constexpr(PHASE_M_REP):
                        if const_expr(packet < NUM_PACKETS - 1):
                            mfma_scaleA[None, (packet + 1) % 2 * 2 + m0].store(
                                load_scale_a(packet + 1, m0, ki)
                            )
                        else:
                            mfma_scaleA[None, m0].store(load_scale_a(0, m0, ki_next))
                    load_A(packet, ki_next)
                    if const_expr(packet < NUM_PACKETS - 1):
                        load_B(packet, ki_next)
                    if const_expr(packet == 2):
                        load_B(NUM_PACKETS - 1, ki_next)
                    begin_compute_phase()
                    do_gemm(
                        packet,
                        frag_A,
                        load_next_scale_b if packet == NUM_PACKETS - 1 else None,
                    )
                    end_compute_phase()
                set_scale_b(next_scale_b)

            def k_loop():
                # Two K tiles per iteration; an odd num_k_tiles peels tile 0.
                if const_expr(num_k_tiles % 2):
                    run_k_tile(fx.Int32(0))
                for kidx in range(0, num_k_tiles // 2):
                    ki = fx.Int32(kidx) * 2 + num_k_tiles % 2
                    run_k_tile(ki)
                    run_k_tile(ki + 1)

            def start_k_loop():
                frag_C.fill(0)
                # The first stage retires these zeros as the "previous" pair.
                for p_col in range_constexpr(4):
                    frag_P[None, p_col].store(Vec.filled(4, 0.0, fx.Float32))
                for m0 in range_constexpr(2):
                    fifo_dq_scale[None, m0].store(Vec.filled(1, 0.0, fx.Float32))
                rocdl.s_waitcnt(lgkmcnt=0)
                barrier()
                # Waves 4-7 trail waves 0-3 by one barrier, so each group's memory phase overlaps the other
                # group's compute phase.
                if wave_m == 1:
                    barrier()

            def finish_k_loop():
                # Drain the final FIFO pair: the partials of the last pair (packet 3, quadrant_n 1, m0 1) have no
                # later MFMA shadow.
                dq_scale = Vec(fifo_dq_scale[None, 1].load())[0]
                for n0 in range_constexpr(N_REP):
                    sub_frag_C = frag_C[None, frag_C_col(m_slices - 1, N_REP + n0)]
                    partial = Vec(frag_P[None, N_REP + n0].load())
                    for elem in range_constexpr(4):
                        sub_frag_C[elem] = fx.fma(
                            partial[elem], dq_scale, sub_frag_C[elem]
                        )
                # Waves 0-3 close the extra barrier waves 4-7 passed in start_k_loop.
                if wave_m == 0:
                    barrier()

            def row_max(row):
                wave_maxima = Vec(
                    lds_view(ROW_MAX_BASE + row * 4, col_waves).load()
                ).bitcast(fx.Float32)
                peak = wave_maxima[0]
                for wave_col in range_constexpr(1, col_waves):
                    peak = fx.maxnumf(peak, wave_maxima[wave_col])
                return peak

            def epilogue(block, n_tile):
                # Padding rows of the tile (zero A rows) are written too: FP8 zeros with scale 0.
                finish_k_loop()
                values = [
                    [
                        act_mul(
                            Vec(frag_C[None, frag_C_col(m_slice, gate)].load()),
                            Vec(
                                frag_C[
                                    None, frag_C_col(m_slice, gate_slices + gate)
                                ].load()
                            ),
                        )
                        for gate in range_constexpr(gate_slices)
                    ]
                    for m_slice in range_constexpr(m_slices)
                ]
                for m_slice in range_constexpr(m_slices):
                    peak = fx.Float32(0.0)
                    for gate_values in values[m_slice]:
                        for value in gate_values:
                            peak = fx.maxnumf(peak, fx.absf(value))
                    # Lanes l, l ^ 16, l ^ 32, l ^ 48 hold this wave's other columns of row l % 16. Raw
                    # ds_bpermute with the byte index from lane_id: fx's gpu.shuffle adds width / validity
                    # selects this exchange does not need.
                    for shift in (16, 32):
                        other = rocdl.ds_bpermute(
                            T.i32,
                            ((lane_id ^ shift) * 4).ir_value(),
                            peak.bitcast(fx.Int32).ir_value(),
                        )
                        peak = fx.maxnumf(peak, fx.Int32(other).bitcast(fx.Float32))
                    if lane_id < 16:
                        lds_view(
                            ROW_MAX_BASE + (slice_rows[m_slice] + lane_id) * 4 + wave_n,
                            1,
                        ).store(Vec.from_elements([peak.bitcast(fx.Int32)], fx.Int32))
                rocdl.s_waitcnt(lgkmcnt=0)
                barrier()
                for m_slice in range_constexpr(m_slices):
                    row = slice_rows[m_slice] + lane_id % 16
                    amax = row_max(row)
                    # |x| <= amax keeps x * 240 / amax within the FP8 range after rounding. Raw v_rcp_f32: fx
                    # has no reciprocal, and 1.0 / amax would expand to the IEEE division sequence.
                    inverse = (amax > 0.0).select(
                        fx.Float32(rocdl.rcp(T.f32, amax.ir_value())) * FP8_MAX,
                        fx.Float32(0.0),
                    )
                    for gate in range_constexpr(gate_slices):
                        q = [
                            values[m_slice][gate][elem] * inverse
                            for elem in range_constexpr(4)
                        ]
                        # Raw v_cvt_pk_fp8_f32: fx has no packed FP32 -> FP8 E4M3FNUZ conversion for gfx942.
                        low = rocdl.cvt_pk_fp8_f32(
                            T.i32, q[0], q[1], fx.Int32(0), False
                        )
                        word = fx.Int32(
                            rocdl.cvt_pk_fp8_f32(T.i32, q[2], q[3], low, True)
                        )
                        # 4 FP8 columns 4 g .. 4 g + 3 of the 16-column chunk; lane group g = lane_id // 16.
                        lds_view(
                            _lds_dwords(row, wave_n * gate_slices + gate)
                            + lane_id // 16,
                            1,
                        ).store(Vec.from_elements([word], fx.Int32))
                rocdl.s_waitcnt(lgkmcnt=0)
                barrier()
                for part in range_constexpr(SORT_BLOCK_M // 64):
                    out_row = part * 64 + tid // 8
                    _buffer_store(
                        Vec(lds_view(_lds_dwords(out_row, tid % 8)).load()),
                        c_store_rsrc,
                        (block * SORT_BLOCK_M + out_row) * I
                        + n_tile * TILE_N
                        + tid % 8 * 16,
                    )
                scale_row = tid % SORT_BLOCK_M
                scale_offset = (
                    (n_tile * num_blocks + block) * SORT_BLOCK_M + scale_row
                ) * 4
                _buffer_store(
                    row_max(scale_row) * (1.0 / FP8_MAX),
                    scaleC_store_rsrc,
                    (tid < SORT_BLOCK_M).select(scale_offset, fx.Int32(OOB_OFFSET)),
                )

            ### Prologue: K tile 0 and its scales into LDS / registers.
            for packet in range_constexpr(NUM_PACKETS):
                load_A(packet, 0)
            for pair_begin in range_constexpr(0, NUM_PACKETS, 2):
                for packet in range_constexpr(pair_begin, pair_begin + 2):
                    load_B(packet, 0)
                for packet in range_constexpr(pair_begin, pair_begin + 2):
                    lds_wr_B(packet)
                rocdl.sched_barrier(0)
            for m0 in range_constexpr(PHASE_M_REP):
                mfma_scaleA[None, m0].store(load_scale_a(0, m0, 0))
            for packet in range_constexpr(NUM_PACKETS):
                lds_wr_A(packet)
            start_k_loop()
            k_loop()
            epilogue(block, n_tile)

        if active:
            # Routes fill a block from row 0: no route at row 128 leaves rows 128..255 empty.
            _, has_row_128 = decode(
                _readfirstlane(
                    _buffer_load_dword(
                        sorted_rsrc, (block * SORT_BLOCK_M + SMALL_M_ROWS) * 4
                    )
                )
            )
            if has_row_128:
                run_task()
            else:
                bm128_task(
                    SimpleNamespace(
                        argA=argA,
                        argB=argB,
                        argC=argC,
                        argScaleC=argScaleC,
                        argScaleA=argScaleA,
                        argScaleB=argScaleB,
                        argSortedIds=argSortedIds,
                        argExpertIds=argExpertIds,
                        num_tokens=num_tokens,
                        num_blocks=num_blocks,
                        k_pairs=bm128_k_pairs,
                        tid=tid,
                        block=block,
                        n_tile=n_tile,
                        lds=lds.ab.ptr,
                    )
                )

    @flyc.jit
    def launch_gateup(
        argA: fx.Pointer,
        argB: fx.Pointer,
        argC: fx.Pointer,
        argScaleC: fx.Pointer,
        argScaleA: fx.Pointer,
        argScaleB: fx.Pointer,
        argSortedIds: fx.Pointer,
        argExpertIds: fx.Pointer,
        argNumValid: fx.Pointer,
        num_tokens: fx.Int32,
        num_blocks: fx.Int32,
        bm128_k_pairs: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        # A multiple of 8 workgroups: the kernel deals tasks to the 8 XCDs by pid & 7.
        grid_x = ceildiv(num_blocks * n_tiles, 8) * 8
        # Keep the dequant FMAs scalar: v_pk_fma_f32 pairs would break the one-FMA-per-MFMA interleave.
        gateup_kernel(
            argA,
            argB,
            argC,
            argScaleC,
            argScaleA,
            argScaleB,
            argSortedIds,
            argExpertIds,
            argNumValid,
            num_tokens,
            num_blocks,
            bm128_k_pairs,
            value_attrs={"llvm.passthrough": [["target-features", "-packed-fp32-ops"]]},
        ).launch(
            grid=(grid_x, 1, 1),
            block=(512, 1, 1),
            stream=stream,
        )

    return launch_gateup


def moe_gateup_a8w8_blockscale_gfx942_lds(
    a,
    w1,
    a_scale_t,
    w1_scale,
    sorted_ids,
    expert_ids,
    num_valid_ids,
    out,
    out_scale_t,
    topk,
    activation="silu",
):
    """a[T,K] fp8, w1[E,2I,K] fp8 shuffle_weight(16,16), a_scale_t[K/128,T], w1_scale[E,2I/128,K/128] fp32.

    sorted_ids[blocks*256] / expert_ids[blocks] / num_valid_ids[>=1] int32 as from aiter moe_sorting(256);
    out [blocks * 256, I] FP8 receives act(gate) * up of every sorted row, out_scale_t [I/128, blocks * 256] FP32
    its scales; activation: "silu" or "gelu" (erf form). A block with no route at row 128 gets rows 0..127 written
    if it continues the previous block's expert, else only its 16-row slices up to the last route.
    """
    tokens, hidden_dim = a.shape
    num_experts, two_inter, _ = w1.shape
    inter_dim = two_inter // 2
    num_blocks = expert_ids.numel()
    capacity = num_blocks * SORT_BLOCK_M
    assert out.shape == (capacity, inter_dim) and out.element_size() == 1
    assert (
        out_scale_t.shape == (inter_dim // 128, capacity)
        and out_scale_t.dtype == torch.float32
    )
    assert (
        capacity * inter_dim < OOB_OFFSET
    ), "FP8 output too large for one buffer descriptor"
    validate_parameters(tokens, inter_dim, hidden_dim, topk, num_experts)
    assert sorted_ids.numel() >= capacity
    _run_compiled(
        compile_moe_gateup_a8w8_blockscale_gfx942_lds.lazy(
            inter_dim, hidden_dim, topk, num_experts, activation
        ),
        ptr_arg(a, fx.Int32),
        ptr_arg(w1, fx.Int32),
        ptr_arg(out, fx.Int32),
        ptr_arg(out_scale_t, fx.Float32),
        ptr_arg(a_scale_t, fx.Float32),
        ptr_arg(w1_scale, fx.Float32),
        ptr_arg(sorted_ids, fx.Int32),
        ptr_arg(expert_ids, fx.Int32),
        ptr_arg(num_valid_ids, fx.Int32),
        tokens,
        num_blocks,
        # The BM128 K loop's trip count, as a runtime argument (compile_moe_bm128).
        hidden_dim // 256,
        current_stream_arg(a.device),
        specialization_key=a.device,
    )
    return out
