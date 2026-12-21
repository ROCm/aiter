# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# ruff: noqa: PIE808
# PIE808: the traced loops spell out their start.

"""BM128 pipeline of the gfx942 FP8 block-scale MoE GateUp / Down kernels: every sorted block with no route at row 128.

The kernels (moe_gateup_a8w8_blockscale_gfx942_lds, moe_down_a8w8_blockscale_gfx942_lds) run one workgroup per
(256-row sorted block, N tile). The sort packs a block's routes from row 0, so a block with no route at row 128 holds
at most 128 routes, usually far fewer (T tokens of a MiMo EP8 rank give T / 32 per expert). Its task is bound by the
weights: the N tile's weights are read once whatever the route count. Sustained, the GPU runs these tasks at its power
limit, where the layouts that spend fewer instructions per weight byte measured faster. This pipeline therefore
moves B as little as possible and computes 16-row slices instead of 128 rows. The 8 waves of the workgroup split the
work:

- Waves 0..3 compute. Each owns 4 x 16 weight rows of the N tile (GateUp: 2 x 16 gate rows and the matching up rows;
  Down: 64 rows). B is aiter shuffle_weight(16,16), so a 16 B load per lane is MFMA-ready: a wave streams its rows
  straight from global memory into VGPRs, one K block ahead, with no LDS copy and no barrier on the B path. One LDS
  read of an A slice feeds its 4 MFMA chains.
- Waves 4..7 feed A (GateUp: rows gathered by token; Down: the sorted FP8 rows GateUp wrote) and its scales into
  LDS, loaded two K blocks ahead into two tiles that the K blocks alternate: while the compute waves read one tile
  the feed waves write the next block's rows into the other, and one barrier per K block separates a tile's reads
  from its rewrite. The feed waves end after the K loop. (8 waves that all compute need A in 8 waves and run 8 loops:
  with one or two slices that took 8-11% longer in the MiMo-shape GateUp; a wave that only feeds costs nothing
  measurable, and without the A staging registers 8 slices x 4 weight groups fit a compute wave's VGPRs.)
- Block scales as in the BM256 pipeline: per K block the 4 chained MFMAs of a (slice, weight group) give a K128
  partial, retired as acc += partial * (scale_a[row] * scale_b). The two chains of a pair of weight groups
  alternate, and the pair before retires under them. Every element takes the BM256 pipeline's operations in its
  order, so GateUp writes the same bytes and Down adds the same values. The B scales of every K block sit in one
  VGPR read with v_readlane (GateUp: lane side * K/128 + k up to 32 K blocks; Down: up to 64). GateUp past 32 K
  blocks loads a K block's gate and up scales into SGPRs with scalar loads one block ahead, after the last LDS wait
  of the block before: with a scalar load pending, LLVM turns every lgkmcnt wait of the A reads into lgkmcnt(0).
  The VGPR table stays where it fits: on MI300X the scalar loads measured 0.1-0.2% slower on shapes that run BM128
  tasks only (a task's scale lines are cold), while the BM256 pipeline is faster with them.

The slices and the cache policy of the B loads follow the sort table:

- A block that is its expert's only one: nothing else reads its weights, so they are loaded non-temporal (with the
  default policy the MiMo-shape GateUp takes 5-20% longer and the Down 3-14%), and the task takes the fewest of 1 to
  8 slices that cover the block's routes (ballot of its sorted IDs): MFMAs, A traffic and stores follow the routes.
- A block that continues the previous block's expert (the last block of an expert with more than 256 routes): the
  expert's BM256 tasks read the same weights. The loads use the default policy and the task runs all 8 slices, which
  keeps it near the pace of those tasks so that the weights are fetched once (non-temporal loads, or the few slices
  of a short block, cost 2-5% on workloads whose time is set by the BM256 tasks).

GateUp writes act(gate) * up (SiLU or GELU) as FP8 per (row, 128 columns) for the rows of the task's slices only (Down,
on the same sort table, reads no other row). Down adds routing weight * row with BF16 atomics, or stores the rows of
single-route tokens (single_store).
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from ....kernels_common import ceildiv
from .helpers import (
    ACTIVATION_MULS,
    _buffer_load_dword,
    _buffer_load_dwordx4,
    _buffer_ptr,
    _buffer_resource,
    _buffer_store,
    _global_atomic_pk_add_bf16,
    _global_store_dword,
    _readfirstlane,
    _s_buffer_load_f32,
    pack_bf16x2_rne,
)
from .moe_gateup_a8w8_blockscale_gfx942_lds import (
    FP8_MAX,
    OOB_OFFSET,
    SMALL_M_ROWS,
    SORT_BLOCK_M,
    TILE_K,
    TOKEN_MASK,
    _lds_dwords,
)

WAVES = 8
# Waves 0..3 compute, waves 4..7 feed A.
COMPUTE_WAVES = 4
FEED_WAVES = WAVES - COMPUTE_WAVES
# 16-row weight groups of the N tile per compute wave, in two pairs.
GROUPS = 16 // COMPUTE_WAVES
assert GROUPS == 4
SLICE_ROWS = 16
SLICE_COUNTS = tuple(range(1, SMALL_M_ROWS // SLICE_ROWS + 1))
ROW_DWORDS = TILE_K // 4
# LDS of a task in dwords: two A tiles (the K blocks alternate; GateUp epilogue: the FP8 tile, then one row maximum per
# row and compute wave; Down epilogue: the per-wave transposes), then one A scale per row of each tile.
A_TILE_DWORDS = SMALL_M_ROWS * ROW_DWORDS
LDS_DWORDS = 2 * A_TILE_DWORDS + 2 * SMALL_M_ROWS
assert SMALL_M_ROWS * COMPUTE_WAVES <= A_TILE_DWORDS
# One K block of a 16-row weight group of shuffle_weight(16,16).
B_GROUP_K_BYTES = 16 * TILE_K
# Cache policy bits of the B loads: non-temporal where no other task reads the weights, else the default.
B_AUX_STREAM = 2
B_AUX_SHARED = 0
# Down epilogue transpose: per wave 16 rows x 16 dwords; an even pitch keeps the 8 B writes aligned.
TRANSPOSE_PITCH = 18


@functools.cache
def compile_moe_bm128(
    mode, n_dim, k_dim, topk, num_experts, single_store=False, activation="silu"
):
    """emit(ctx): the BM128 pipeline of the task (ctx.block, ctx.n_tile) of the GateUp ("gateup": n_dim = inter_dim,
    k_dim = hidden_dim) or Down ("down": n_dim = hidden_dim, k_dim = inter_dim) kernel; see the module doc.
    activation: the GateUp's act of act(gate) * up, "silu" or "gelu".

    ctx: the kernel's pointers (argA, argB, argC, argScaleA, argScaleB, argSortedIds, argExpertIds; GateUp: argScaleC;
    Down: argSortedWeights and, with single_store, argRouteCounts), num_tokens, num_blocks, k_pairs (k_dim // 256 as a
    runtime Int32: the K loop's trip count), tid (0..511), block, n_tile and lds, an Int32 pointer to LDS_DWORDS dwords
    of LDS.
    """
    assert mode in ("gateup", "down"), mode
    gateup = mode == "gateup"
    assert not (gateup and single_store)
    act_mul = ACTIVATION_MULS[activation]
    num_k_tiles = k_dim // TILE_K
    if gateup:
        I = n_dim
        tile_n = 128
        # The task's B descriptor starts at its gate rows and ends after its up rows.
        expert_rows, tile_rows = 2 * I, I + tile_n
        # A compute wave's weight groups as rows of the descriptor: its two gate groups, then the matching up groups.
        group_rows = [g % 2 * 16 + g // 2 * I for g in range(GROUPS)]
        sides = 2
    else:
        H = n_dim
        tile_n = 256
        expert_rows, tile_rows = H, tile_n
        group_rows = [g * 16 for g in range(GROUPS)]
        sides = 1
    scale_groups = expert_rows // 128
    # 16-row weight groups of a side (GateUp: gate or up; Down: all) per compute wave.
    side_groups = GROUPS // sides
    # The B scales of every K block (GateUp: gate and up) fit one VGPR; else (GateUp past 32 K blocks) scalar loads.
    scale_table = sides * num_k_tiles <= 64
    assert gateup or scale_table, "Down keeps one VGPR of B scales: k_dim <= 8192"

    @flyc.jit
    def emit(ctx):
        argA, argB, argC, argScaleA, argScaleB = (
            ctx.argA,
            ctx.argB,
            ctx.argC,
            ctx.argScaleA,
            ctx.argScaleB,
        )
        num_tokens, num_blocks, block, n_tile = (
            ctx.num_tokens,
            ctx.num_blocks,
            ctx.block,
            ctx.n_tile,
        )

        tid = ctx.tid
        lane_id = tid % 64
        wave_id = _readfirstlane(tid // 64)

        def decode(fused):
            """(token, valid) of a sorted ID."""
            token = fused & TOKEN_MASK
            topk_slot = (fused >> 24) & 255
            return token, (token < num_tokens) & (topk_slot < topk)

        row_base = block * SORT_BLOCK_M
        capacity = num_blocks * SORT_BLOCK_M
        sorted_rsrc = _buffer_resource(ctx.argSortedIds, capacity * 4)
        expert_rsrc = _buffer_resource(ctx.argExpertIds, num_blocks * 4)
        expert = _readfirstlane(_buffer_load_dword(expert_rsrc, block * 4))
        # An expert's blocks follow each other: a block that continues the previous block's expert shares its weights
        # with that expert's BM256 tasks. Block 0 loads nothing for its predecessor.
        shares_weights = (block > 0) & (
            _readfirstlane(_buffer_load_dword(expert_rsrc, (block - 1) * 4)) == expert
        )

        b_rsrc = _buffer_resource(
            argB
            + (
                fx.Int64(expert) * (expert_rows * k_dim // 4)
                + fx.Int64(n_tile) * (tile_n * k_dim // 4)
            ),
            tile_rows * k_dim,
        )
        # Lane l, load half_k of a group's K block: weight row l % 16, K 64 half_k + 16 (l // 16) + [0, 16).
        b_src_offset = lane_id * 16
        # The A reads take the same K: row lane_id % 16 of a slice, 16-byte chunk 4 half_k + lane_id // 16.
        ldsA_rd = [
            _lds_dwords(lane_id % 16, half_k * 4 + lane_id // 16)
            for half_k in range_constexpr(2)
        ]

        # GateUp: a [tokens, K] with a_scale_t [K/128, tokens]; Down: GateUp's sorted rows [capacity, K] and scales.
        a_rows_total = num_tokens if const_expr(gateup) else capacity
        a_rsrc = _buffer_resource(argA, a_rows_total * k_dim)
        scaleA_rsrc = _buffer_resource(argScaleA, a_rows_total * (num_k_tiles * 4))
        lds_scaleA_base = fx.recast_iter(fx.Float32, ctx.lds + 2 * A_TILE_DWORDS)
        row_max_base = fx.recast_iter(fx.Float32, ctx.lds + A_TILE_DWORDS)

        def lds_view(dwords, count=4):
            return fx.make_view(ctx.lds + dwords, fx.make_layout(count, 1))

        def lds_scaleA_view(index, count):
            return fx.make_view(lds_scaleA_base + index, fx.make_layout(count, 1))

        def row_max_view(index, count):
            return fx.make_view(row_max_base + index, fx.make_layout(count, 1))

        def barrier():
            # A bare s_barrier between scheduling fences, as in the BM256 pipelines: they issue their own
            # lgkmcnt / vmcnt waits, and gpu.barrier() adds workgroup-scope memory fences that reschedule them.
            rocdl.sched_barrier(0)
            rocdl.s_barrier()
            rocdl.sched_barrier(0)

        def block_soffset(ki, stride):
            # Past the last K block the load points out of every descriptor and moves no data.
            return (ki < num_k_tiles).select(ki * stride, fx.Int32(OOB_OFFSET))

        def k_loop(body):
            """body(K block, its position 0 / 1 in the loop's body of two blocks) for every K block. An odd K / 128
            runs its first block ahead of the loop, as position 1."""
            first_slot = num_k_tiles % 2
            if const_expr(first_slot):
                body(fx.Int32(0), 1)
            # A runtime trip count keeps the K loop a loop: with a constant one pass LLVM flattens it and the
            # straight-line code spills, and with any constant it restructures (peels) the loop.
            for kidx in range(0, ctx.k_pairs):
                for slot in range_constexpr(2):
                    body(fx.Int32(kidx) * 2 + (slot + first_slot), slot)

        def run(S, aux):
            """The task on S 16-row slices (16 S >= the rows the block uses), B loaded with cache policy aux."""
            if wave_id < COMPUTE_WAVES:
                compute(S, aux)
            else:
                feed(S)

        def feed(S):
            """Waves 4..7: the A rows and scales of S slices into the LDS tiles, loaded two K blocks ahead."""
            ftid = tid - COMPUTE_WAVES * 64
            # 8 threads (8 x 16 B) per row: 8 * FEED_WAVES rows per load.
            copy_block = 8 * FEED_WAVES
            copies = ceildiv(S * SLICE_ROWS, copy_block)
            copy_rows = [ftid // 8 + copy_block * c for c in range_constexpr(copies)]
            a_src_offsets = []
            for c in range_constexpr(copies):
                token, valid = decode(
                    _buffer_load_dword(sorted_rsrc, (row_base + copy_rows[c]) * 4)
                )
                a_row = token if const_expr(gateup) else row_base + copy_rows[c]
                a_src_offsets.append(
                    valid.select(a_row * k_dim + ftid % 8 * 16, fx.Int32(OOB_OFFSET))
                )
            # One A scale per thread and K block: row ftid % 128 (two threads load each one, so the K loop needs no
            # branch). Padding rows load zeros.
            scaleA_row = ftid % SMALL_M_ROWS
            scaleA_token, scaleA_valid = decode(
                _buffer_load_dword(sorted_rsrc, (row_base + scaleA_row) * 4)
            )
            scaleA_src_offset = scaleA_valid.select(
                (scaleA_token if gateup else row_base + scaleA_row) * 4,
                fx.Int32(OOB_OFFSET),
            )
            ldsA_wr = [
                _lds_dwords(copy_rows[c], ftid % 8) for c in range_constexpr(copies)
            ]
            # Staging slot and LDS tile `slot` hold K block k; slot is its position in the K loop's body of two blocks.
            a_prefetch_reg = fx.make_rmem_tensor(
                fx.make_layout((4, 2 * copies), (1, 4)), fx.Int32
            )
            scaleA_prefetch_reg = fx.make_rmem_tensor(
                fx.make_layout((1, 2), (1, 1)), fx.Float32
            )

            def load_A(ki, slot):
                soffset = block_soffset(ki, TILE_K)
                for c in range_constexpr(copies):
                    a_prefetch_reg[None, slot * copies + c].store(
                        _buffer_load_dwordx4(a_rsrc, a_src_offsets[c], soffset)
                    )
                soffset = block_soffset(ki, a_rows_total * 4)
                value = _buffer_load_dword(
                    scaleA_rsrc, scaleA_src_offset, soffset, dtype=fx.Float32
                )
                scaleA_prefetch_reg[None, slot].store(
                    Vec.from_elements([value], fx.Float32)
                )

            def lds_wr_A(slot):
                """The A rows and scale staged in slot `slot` into LDS tile `slot`."""
                for c in range_constexpr(copies):
                    lds_view(ldsA_wr[c] + slot * A_TILE_DWORDS).store(
                        a_prefetch_reg[None, slot * copies + c].load()
                    )
                lds_scaleA_view(slot * SMALL_M_ROWS + scaleA_row, 1).store(
                    scaleA_prefetch_reg[None, slot].load()
                )

            def feed_k_tile(ki, slot):
                # A of k + 2 into the staging slot A of k left, and A of k + 1 into the LDS tile the compute waves do
                # not read in block k.
                load_A(ki + 2, slot)
                lds_wr_A(1 - slot)
                # The compute waves' barrier of block k.
                rocdl.s_waitcnt(lgkmcnt=0)
                barrier()

            # Prologue in the K loop's VMEM order: a wait in the loop then holds for its first iteration and its back
            # edge alike.
            first_slot = num_k_tiles % 2
            load_A(fx.Int32(0), first_slot)
            rocdl.sched_barrier(0)
            load_A(fx.Int32(1), 1 - first_slot)
            rocdl.sched_barrier(0)
            lds_wr_A(first_slot)
            rocdl.s_waitcnt(lgkmcnt=0)
            barrier()
            k_loop(feed_k_tile)

        def compute(S, aux):
            """Waves 0..3: B of the wave's 4 weight groups straight into VGPRs, the A slices from LDS, MFMAs, dequant
            and the epilogue."""
            b_group_offsets = [
                (wave_id * (16 * side_groups) + group_rows[g]) * k_dim
                for g in range(GROUPS)
            ]
            if const_expr(scale_table):
                # The B scales of every K block of the wave in one VGPR, read with readlane_scale_b.
                if const_expr(gateup):
                    # Lane side * num_k_tiles + k: side 0 gate, 1 up.
                    scale_side = lane_id // num_k_tiles
                    scale_offset = (
                        (expert * scale_groups + n_tile + scale_side * (I // 128))
                        * num_k_tiles
                        + lane_id
                        - scale_side * num_k_tiles
                    ) * 4
                    scale_valid = lane_id < 2 * num_k_tiles
                else:
                    # A wave's rows lie in one 128-row scale group; the task's 256 rows span two.
                    scale_offset = (
                        (
                            expert * scale_groups
                            + n_tile * 2
                            + wave_id * (16 * GROUPS) // 128
                        )
                        * num_k_tiles
                        + lane_id
                    ) * 4
                    scale_valid = lane_id < num_k_tiles
                scaleB_lanes = _buffer_load_dword(
                    _buffer_resource(
                        argScaleB, num_experts * scale_groups * (num_k_tiles * 4)
                    ),
                    scale_valid.select(scale_offset, fx.Int32(OOB_OFFSET)),
                    dtype=fx.Float32,
                )

                def readlane_scale_b(side, ki):
                    # Raw readlane: no fx op reads one lane of a VGPR; the ScaleB of every K tile sits in one VGPR.
                    index = ki + side * num_k_tiles if const_expr(gateup) else ki
                    return fx.Float32(
                        rocdl.readlane(T.f32, scaleB_lanes.ir_value(), index.ir_value())
                    )

            else:
                # GateUp past 32 K blocks: the gate and up B scales of a K block in SGPRs, one s_buffer_load_dword
                # each, loaded one block ahead (run_k_tile). scale_b_reg column side: those of the K block in compute.
                scaleB_ptr = _buffer_ptr(
                    argScaleB, num_experts * scale_groups * (num_k_tiles * 4)
                )
                scaleB_rows = [
                    (expert * scale_groups + n_tile + side * (I // 128)) * num_k_tiles
                    for side in range_constexpr(sides)
                ]
                scale_b_reg = fx.make_rmem_tensor(
                    fx.make_layout((1, sides), (1, 1)), fx.Float32
                )

                def load_scale_b(ki):
                    return [
                        _s_buffer_load_f32(scaleB_ptr, row + ki) for row in scaleB_rows
                    ]

                def set_scale_b(values):
                    for side in range_constexpr(sides):
                        scale_b_reg[None, side].store(
                            Vec.from_elements([values[side]], fx.Float32)
                        )

                # Waited for after the barrier before the K loop.
                first_scale_b = load_scale_b(fx.Int32(0))

            # b_prefetch_reg column (slot * GROUPS + g) * 2 + half_k: weight group g of the K block in slot `slot`
            # (its position in the K loop's body of two blocks); B goes from these VGPRs straight into the MFMAs.
            b_prefetch_reg = fx.make_rmem_tensor(
                fx.make_layout((4, 4 * GROUPS), (1, 4)), fx.Int32
            )
            frag_C = fx.make_rmem_tensor(
                fx.make_layout((4, GROUPS * S), (1, 4)), fx.Float32
            )
            # A K block's MFMA chains of a slice: pair p holds weight groups 2 p, 2 p + 1 (GateUp: the gate pair, then
            # the up pair).
            frag_P = fx.make_rmem_tensor(
                fx.make_layout((4, GROUPS), (1, 4)), fx.Float32
            )
            fifo_dq_scale = fx.make_rmem_tensor(
                fx.make_layout((1, 2), (1, 1)), fx.Float32
            )

            def load_B(ki, slot):
                soffset = block_soffset(ki, B_GROUP_K_BYTES)
                for g in range_constexpr(GROUPS):
                    for half_k in range_constexpr(2):
                        b_prefetch_reg[None, (slot * GROUPS + g) * 2 + half_k].store(
                            _buffer_load_dwordx4(
                                b_rsrc,
                                b_src_offset + half_k * 1024,
                                b_group_offsets[g] + soffset,
                                aux=aux,
                            )
                        )

            def lds_rd_A(slot, s):
                """A of slice s in LDS tile `slot` as i64 MFMA operand words: frag_A[half_k][word]."""
                return [
                    Vec(
                        lds_view(
                            ldsA_rd[half_k]
                            + (slot * A_TILE_DWORDS + s * SLICE_ROWS * ROW_DWORDS)
                        ).load()
                    ).bitcast(fx.Int64)
                    for half_k in range_constexpr(2)
                ]

            def lds_rd_scale_a(slot, s):
                return Vec(
                    lds_scaleA_view(
                        slot * SMALL_M_ROWS + s * SLICE_ROWS + lane_id % 16, 1
                    ).load()
                )[0]

            def retire(s, pair, index):
                """frag_C += frag_P * fifo_dq_scale for element `index` (0..7) of a finished pair of chains."""
                group = pair * 2 + index // 4
                sub_frag_C = frag_C[None, s * GROUPS + group]
                sub_frag_C[index % 4] = fx.fma(
                    Vec(frag_P[None, group].load())[index % 4],
                    Vec(fifo_dq_scale[None, pair].load())[0],
                    sub_frag_C[index % 4],
                )

            def do_gemm(s, frag_A, frag_B, dq_scale_a, dq_scale_b, under_pair_1=None):
                # The MFMAs of slice s: two pairs of weight groups, 16 MFMA (2 pairs x 4 K steps x 2 groups), A and
                # B swapped (D[n][m]). Each MFMA is followed by one FP32 FMA that retires one element of the pair
                # before (for pair 0: the last pair of the slice, or K block, before). under_pair_1() is emitted
                # after the first MFMA of pair 1, past pair 0's scale (dq_scale_a's last use).
                for pair in range_constexpr(2):
                    old_slice = s if pair == 1 else (s - 1 if s > 0 else S - 1)
                    for k_step in range_constexpr(4):
                        half_k, word = divmod(k_step, 2)
                        for n0 in range_constexpr(2):
                            g = pair * 2 + n0
                            accumulator = (
                                Vec.filled(4, 0.0, fx.Float32)
                                if k_step == 0
                                else Vec(frag_P[None, g].load())
                            )
                            # Raw MFMA, not an MMA atom with fx.gemm: one instruction at a time on i64 words of the
                            # B registers and the LDS A fragment, A and B swapped (D[n][m]), each followed by one
                            # scale FMA under sched_barrier.
                            frag_P[None, g].store(
                                Vec(
                                    rocdl.mfma_f32_16x16x32_fp8_fp8(
                                        T.f32x4,
                                        [
                                            frag_B[g][half_k][word],
                                            frag_A[half_k][word],
                                            accumulator,
                                            0,
                                            0,
                                            0,
                                        ],
                                    )
                                )
                            )
                            # Keep MFMA -> FMA order: the retired partial has MFMAs of XDL latency cover.
                            rocdl.sched_barrier(0)
                            if const_expr(
                                under_pair_1 is not None
                                and pair == 1
                                and k_step == 0
                                and n0 == 0
                            ):
                                under_pair_1()
                            retire(old_slice, 1 - pair, k_step * 2 + n0)
                            rocdl.sched_barrier(0)
                    # This pair's scale, for its retirement under the next pair (its slot's last use is over).
                    fifo_dq_scale[None, pair].store(
                        Vec.from_elements(
                            [dq_scale_a * dq_scale_b[pair * sides // 2]], fx.Float32
                        )
                    )

            def run_k_tile(ki, slot):
                """K block ki: its MFMAs and dequant on LDS tile `slot`, and the B loads of the next block."""
                # B of the next K block goes first: no wait.
                load_B(ki + 1, 1 - slot)
                next_scale_b = []
                if const_expr(scale_table):
                    dq_scale_b = [
                        readlane_scale_b(side, ki) for side in range_constexpr(sides)
                    ]
                else:
                    dq_scale_b = [
                        Vec(scale_b_reg[None, side].load())[0]
                        for side in range_constexpr(sides)
                    ]

                    def load_next_scale_b():
                        # The next block's B scales, issued past the block's last LDS wait (the scale A of its last
                        # slice): with a scalar load pending, LLVM makes every lgkmcnt wait an lgkmcnt(0), which
                        # waits for it. The lgkmcnt(0) before the barrier waits for them.
                        next_scale_b.extend(
                            load_scale_b(fx.min(ki + 1, num_k_tiles - 1))
                        )

                frag_B = [
                    [
                        Vec(
                            b_prefetch_reg[
                                None, (slot * GROUPS + g) * 2 + half_k
                            ].load()
                        ).bitcast(fx.Int64)
                        for half_k in range_constexpr(2)
                    ]
                    for g in range_constexpr(GROUPS)
                ]
                frag_A = lds_rd_A(slot, 0)
                dq_scale_a = lds_rd_scale_a(slot, 0)
                for s in range_constexpr(S):
                    frag_A_next, dq_scale_a_next = None, None
                    if const_expr(s + 1 < S):
                        # Slice s + 1 is read before the MFMAs of slice s, which hide its LDS latency.
                        frag_A_next = lds_rd_A(slot, s + 1)
                        dq_scale_a_next = lds_rd_scale_a(slot, s + 1)
                    do_gemm(
                        s,
                        frag_A,
                        frag_B,
                        dq_scale_a,
                        dq_scale_b,
                        load_next_scale_b if not scale_table and s == S - 1 else None,
                    )
                    frag_A, dq_scale_a = frag_A_next, dq_scale_a_next
                # One barrier per K block: the feed waves have written tile 1 - slot and every compute wave is done
                # with tile slot, which the next block overwrites. The LDS reads must have returned by then:
                # instruction selection may move the MFMAs that consume them past the barrier.
                rocdl.s_waitcnt(lgkmcnt=0)
                barrier()
                if const_expr(not scale_table):
                    set_scale_b(next_scale_b)

            load_B(fx.Int32(0), num_k_tiles % 2)
            rocdl.sched_barrier(0)
            frag_C.fill(0)
            # The first pair retires these zeros as the "previous" one.
            for index in range_constexpr(GROUPS):
                frag_P[None, index].store(Vec.filled(4, 0.0, fx.Float32))
            for index in range_constexpr(2):
                fifo_dq_scale[None, index].store(Vec.filled(1, 0.0, fx.Float32))
            # The feed waves have written the first K block's tile.
            barrier()
            if const_expr(not scale_table):
                # The first K block's B scales are in. Through readfirstlane (convergent, so never sunk; it folds away
                # on SGPRs): s_buffer_load has no memory dependence, and LLVM would sink it past this wait into the K
                # loop's preheader, where, pending at the loop header, it would turn every lgkmcnt wait of the first
                # block's A reads into lgkmcnt(0) on each iteration (seen in the ISA without it).
                rocdl.s_waitcnt(lgkmcnt=0)
                set_scale_b(
                    [
                        fx.Float32(rocdl.readfirstlane(T.f32, value.ir_value()))
                        for value in first_scale_b
                    ]
                )
            k_loop(run_k_tile)
            # The last pair has no later MFMA shadow.
            for index in range_constexpr(8):
                retire(S - 1, 1, index)

            if const_expr(gateup):
                gateup_epilogue(S, frag_C, tid)
            else:
                down_epilogue(S, frag_C, tid)

        def gateup_epilogue(S, frag_C, tid):
            """FP8 per (row, 128 columns) of act(gate) * up, through LDS: every dwordx4 store writes 16 B of a row."""
            lane_id = tid % 64
            half = GROUPS // 2
            # values[s][sub]: the wave's 16-column subtile `sub` of slice s.
            values = [
                [
                    act_mul(
                        Vec(frag_C[None, s * GROUPS + sub].load()),
                        Vec(frag_C[None, s * GROUPS + half + sub].load()),
                    )
                    for sub in range_constexpr(half)
                ]
                for s in range_constexpr(S)
            ]
            for s in range_constexpr(S):
                peak = fx.Float32(0.0)
                for sub in range_constexpr(half):
                    for value in values[s][sub]:
                        peak = fx.maxnumf(peak, fx.absf(value))
                # Lanes l, l ^ 16, l ^ 32, l ^ 48 hold this wave's other columns of row l % 16; raw ds_bpermute as in
                # the BM256 GateUp epilogue.
                for shift in (16, 32):
                    other = rocdl.ds_bpermute(
                        T.i32,
                        ((lane_id ^ shift) * 4).ir_value(),
                        peak.bitcast(fx.Int32).ir_value(),
                    )
                    peak = fx.maxnumf(peak, fx.Int32(other).bitcast(fx.Float32))
                if lane_id < 16:
                    row_max_view(
                        (s * SLICE_ROWS + lane_id) * COMPUTE_WAVES + wave_id, 1
                    ).store(Vec.from_elements([peak], fx.Float32))
            rocdl.s_waitcnt(lgkmcnt=0)
            barrier()

            def row_amax(row):
                maxima = Vec(row_max_view(row * COMPUTE_WAVES, COMPUTE_WAVES).load())
                peak = maxima[0]
                for index in range_constexpr(1, COMPUTE_WAVES):
                    peak = fx.maxnumf(peak, maxima[index])
                return peak

            for s in range_constexpr(S):
                row = s * SLICE_ROWS + lane_id % 16
                amax = row_amax(row)
                # |x| <= amax keeps x * 240 / amax within the FP8 range after rounding. Raw v_rcp_f32 and
                # v_cvt_pk_fp8_f32 as in the BM256 GateUp epilogue.
                inverse = (amax > 0.0).select(
                    fx.Float32(rocdl.rcp(T.f32, amax.ir_value())) * FP8_MAX,
                    fx.Float32(0.0),
                )
                for sub in range_constexpr(half):
                    q = [values[s][sub][elem] * inverse for elem in range_constexpr(4)]
                    low = rocdl.cvt_pk_fp8_f32(T.i32, q[0], q[1], fx.Int32(0), False)
                    word = fx.Int32(rocdl.cvt_pk_fp8_f32(T.i32, q[2], q[3], low, True))
                    # The subtile is 16 B chunk wave_id * half + sub of the 128 B row; lane group g holds 4 g .. 4 g + 3.
                    lds_view(
                        _lds_dwords(row, wave_id * half + sub) + lane_id // 16, 1
                    ).store(Vec.from_elements([word], fx.Int32))
            rocdl.s_waitcnt(lgkmcnt=0)
            barrier()
            c_store_rsrc = _buffer_resource(argC, capacity * I)
            # 8 threads per row: 8 * COMPUTE_WAVES rows per store.
            store_rows = 8 * COMPUTE_WAVES
            for part in range_constexpr(ceildiv(S * SLICE_ROWS, store_rows)):
                out_row = part * store_rows + tid // 8
                offset = (row_base + out_row) * I + n_tile * tile_n + tid % 8 * 16
                if const_expr(S * SLICE_ROWS % store_rows != 0):
                    offset = (out_row < S * SLICE_ROWS).select(
                        offset, fx.Int32(OOB_OFFSET)
                    )
                _buffer_store(
                    Vec(lds_view(_lds_dwords(out_row, tid % 8)).load()),
                    c_store_rsrc,
                    offset,
                )
            scale_row = tid % SMALL_M_ROWS
            scale_offset = (n_tile * capacity + row_base + scale_row) * 4
            _buffer_store(
                row_amax(scale_row) * (1.0 / FP8_MAX),
                _buffer_resource(ctx.argScaleC, (I // 128) * capacity * 4),
                (tid < S * SLICE_ROWS).select(scale_offset, fx.Int32(OOB_OFFSET)),
            )

        def down_epilogue(S, frag_C, tid):
            """routing weight * row in BF16, through a per-wave LDS transpose per pair of weight groups: 4 rows x 64 B
            per store / atomic."""
            lane_id = tid % 64
            lane_rows = [s * SLICE_ROWS + lane_id % 16 for s in range_constexpr(S)]
            weight_rsrc = _buffer_resource(ctx.argSortedWeights, capacity * 4)
            weights = [
                _buffer_load_dword(weight_rsrc, (row_base + row) * 4, dtype=fx.Float32)
                for row in lane_rows
            ]
            token_offsets = []
            for row in lane_rows:
                token, valid = decode(
                    _buffer_load_dword(sorted_rsrc, (row_base + row) * 4)
                )
                row_offset = token * (H * 2)
                if const_expr(single_store):
                    # Bit 0 marks the token's only local route: a plain store, no other route adds to it.
                    routes = _buffer_load_dword(
                        _buffer_resource(ctx.argRouteCounts, num_tokens * 4),
                        valid.select(token * 4, fx.Int32(OOB_OFFSET)),
                    )
                    row_offset = row_offset | (routes == 1).select(
                        fx.Int32(1), fx.Int32(0)
                    )
                token_offsets.append(valid.select(row_offset, fx.Int32(-1)))
            transpose = wave_id * (16 * TRANSPOSE_PITCH)
            write_base = transpose + lane_id % 16 * TRANSPOSE_PITCH + lane_id // 16 * 2
            read_base = transpose + lane_id // 16 * TRANSPOSE_PITCH + lane_id % 16
            column = n_tile * (tile_n * 2) + wave_id * (32 * GROUPS) + lane_id % 16 * 4
            # Retire every load before the output, as in the BM256 Down epilogue.
            rocdl.s_waitcnt(vmcnt=0)
            for s in range_constexpr(S):
                row_offsets = None
                for pair in range_constexpr(GROUPS // 2):
                    for side in range_constexpr(2):
                        values = Vec(frag_C[None, s * GROUPS + pair * 2 + side].load())
                        words = pack_bf16x2_rne(
                            [values[elem] * weights[s] for elem in range_constexpr(4)]
                        )
                        lds_view(write_base + side * 8, 2).store(
                            Vec.from_elements(words, fx.Int32)
                        )
                    if const_expr(pair == 0):
                        # Store i covers rows 4 i .. 4 i + 3 of the slice (lane_id // 16), 64 B each.
                        row_offsets = [
                            fx.Int32(
                                rocdl.ds_bpermute(
                                    T.i32,
                                    ((4 * i + lane_id // 16) * 4).ir_value(),
                                    token_offsets[s].ir_value(),
                                )
                            )
                            for i in range_constexpr(4)
                        ]
                    reads = [
                        Vec(lds_view(read_base + 4 * i * TRANSPOSE_PITCH, 1).load())[0]
                        for i in range_constexpr(4)
                    ]
                    # One wait for the 4 reads, as in the BM256 Down epilogue.
                    rocdl.s_waitcnt(lgkmcnt=0)
                    pair_column = column + pair * 64
                    for i in range_constexpr(4):
                        value = reads[i]
                        row_offset = row_offsets[i]
                        if const_expr(single_store):
                            address = (row_offset & -2) + pair_column
                            if (row_offset >= 0) & ((row_offset & 1) == 1):
                                _global_store_dword(argC, address, value)
                            if (row_offset >= 0) & ((row_offset & 1) == 0):
                                _global_atomic_pk_add_bf16(argC, address, value)
                        else:
                            if row_offset >= 0:
                                _global_atomic_pk_add_bf16(
                                    argC, row_offset + pair_column, value
                                )

        def dispatch(index, used_rows):
            slices = SLICE_COUNTS[index]
            if const_expr(index == len(SLICE_COUNTS) - 1):
                run(slices, B_AUX_STREAM)
            else:
                if used_rows <= slices * SLICE_ROWS:
                    run(slices, B_AUX_STREAM)
                else:
                    dispatch(index + 1, used_rows)

        if shares_weights:
            run(SLICE_COUNTS[-1], B_AUX_SHARED)
        else:
            # Rows the block uses (its highest route + 1, at most 128), the same in every wave. Raw ballot: fx has
            # no wave vote.
            low_valid = decode(
                _buffer_load_dword(sorted_rsrc, (row_base + lane_id) * 4)
            )[1]
            high_valid = decode(
                _buffer_load_dword(sorted_rsrc, (row_base + 64 + lane_id) * 4)
            )[1]
            low_mask = fx.Int64(rocdl.ballot(fx.Int64.ir_type, low_valid.ir_value()))
            high_mask = fx.Int64(rocdl.ballot(fx.Int64.ir_type, high_valid.ir_value()))
            dispatch(
                0,
                (high_mask != fx.Int64(0)).select(
                    fx.Int64(128) - fx.ctlz(high_mask),
                    fx.Int64(64) - fx.ctlz(low_mask),
                ),
            )

    return emit
