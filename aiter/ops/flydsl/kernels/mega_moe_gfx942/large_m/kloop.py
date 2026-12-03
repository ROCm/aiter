# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The K loop of large_M's GEMM tasks (GateUp and Down): a block of 256 sorted rows times
256 W rows on a 2x4 wave grid, A and B staged through LDS.

Per K block of 128, A's rows (fp8, 128 B each) fill a 32 KiB LDS tile in four 64-row
packets, and B's 256 rows (a8w4's fd2 MXFP4, decoded to fp8 with each 32-K group's scale
folded in on the way into LDS) another 32 KiB. 2 waves along M (128 rows) x 4 along N (64
W rows: four 16-row N slices); B is read for the whole K block at stage 0 ("held"), A
streams one 64-row packet per stage, and each packet of the next K block is written to
LDS one stage after its load. The MFMAs of a pair (an M slice x two N slices) run into
partial accumulators, which the next pair's MFMAs retire into the accumulators times the
K block's A scale. The stages past a block's valid rows skip their MFMAs.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from ..hw import _sched_fence
from ..hw import _u as _uniform
from ..mem import _load_i32, _rsrc_of, raw_load
from .util import decode_fd2, load_fd2, mfma_fp8, set_priority

SORT_BLOCK_M = 256
TILE_K = 128
PACKET_ROWS = 64
PACKET_DWORDS = PACKET_ROWS * TILE_K // 4
# A sorted row's id: (slot << 24) | token.
TOKEN_MASK = 0xFFFFFF
# Past every descriptor used here; stays out of range after adding a tile-local byte offset.
OOB_OFFSET = 0x7FFF0000
# B's tile after A's in LDS (dwords).
B_BASE = 4 * PACKET_DWORDS
M_SLICES, N_SLICES = 8, 4  # 16-row M / N slices of a wave


@fx.struct
class SharedTiles:
    # A tile in dwords [0, 4 packets), B tile after it.
    ab: fx.Array[fx.Int32, 8 * PACKET_DWORDS, 16]


def lds_dwords(row, column):
    """Dword of 16 B column ``column`` of tile row ``row``: the XOR swizzle of the 16 B
    column keeps MFMA-pattern ds_read_b128 conflict free."""
    return row * (TILE_K // 4) + ((row ^ column) & 7) * 4


def lds_view(lds, dwords, count=4):
    return fx.make_view(lds.ab.ptr + dwords, fx.make_layout(count, 1))


def acc_index(m_slice, n_slice):
    return m_slice * N_SLICES + n_slice


def slice_rows(wave_m):
    """Block rows of M slice j of wave row ``wave_m`` (plus lane % 16): packet j // 2."""
    return [
        j // 2 * PACKET_ROWS + j % 2 * 32 + wave_m * 16
        for j in range_constexpr(M_SLICES)
    ]


def stage_pairs(stage):
    """(m_slice, [n_slice, n_slice]) of the four pairs of a stage, in issue order."""
    return [(stage * 2 + i % 2, [i // 2 * 2, i // 2 * 2 + 1]) for i in range(4)]


def threads(tid):
    """(lane, wave, group, wave_m, wave_n) of thread ``tid``: wave_m (= group, wave
    uniform) along M, wave_n along N."""
    lane = tid % 64
    wave = tid // 64
    group = _uniform(tid // 256)
    return lane, wave, group, group, _uniform(wave % 4)


def sorted_ids(p_sorted_ids, num_blocks, block, num_tokens, topk):
    """(route_ids, decode) of ``block``'s sorted IDs ((slot << 24) | token, padding
    rows an invalid token or slot): route_ids(rows) loads the IDs of the block's
    ``rows``, decode(id) -> (token, valid)."""
    rsrc = _rsrc_of(p_sorted_ids, num_blocks * (SORT_BLOCK_M * 4))

    def route_ids(rows):
        return [_load_i32(rsrc, (block * SORT_BLOCK_M + row) * 4) for row in rows]

    def decode(fused):
        token = fused & TOKEN_MASK
        slot = (fused >> 24) & 255
        return token, (token < num_tokens) & (slot < topk)

    return route_ids, decode


def lds_addresses(tid, lane, wave, wave_m, wave_n):
    """(b_write, a_write, a_read, b_read): this thread's LDS dwords of its B and A
    copies and of its MFMA operand reads (per distinct packet-relative row and half_k;
    the packet goes in the immediate offset). LDS rows [16 l, 16 l + 16) of B packet q
    hold loader l's (wave // 2) 16-row W group of it."""
    b_write = lds_dwords((wave // 2) * 16 + lane % 16, wave % 2 * 4 + lane // 16)
    a_write = lds_dwords(tid // 8, tid % 8)
    a_read = [
        [
            lds_dwords(r * 32 + wave_m * 16 + lane % 16, lane // 16 + h * 4)
            for h in range(2)
        ]
        for r in range(2)
    ]
    b_read = [lds_dwords(wave_n * 16 + lane % 16, lane // 16 + h * 4) for h in range(2)]
    return b_write, a_write, a_read, b_read


@flyc.jit
def k_loop(
    lds,
    K,
    group,
    addresses,
    a_packet,
    a_offsets,
    scale_a_rsrc,
    sa_offsets,
    rows_cap,
    b_packet,
    sb_rsrc,
    fd2_voffsets,
    w_soffsets,
    s_soffsets,
    b_parity,
    rows,
):
    """The K loop of one task; returns (accum, finish). ``group``: the thread's wave
    group (``threads``); ``addresses``: its ``lds_addresses``; ``a_packet`` /
    ``b_packet``: BufferTensor packets of A (16 B) and the fd2 W (8 B); ``a_offsets``:
    the byte voffsets of the four A rows this thread copies (out of range for padding
    rows); ``sa_offsets``: of the A scales [K/128, rows_cap] of its eight M slices'
    rows; ``sb_rsrc``: the fd2 scales of the task's W rows; ``fd2_voffsets``:
    ``util.fd2_lane_offsets``; ``w_soffsets`` / ``s_soffsets`` / ``b_parity``: the
    wave-uniform byte offsets of B packet q's 16-row group of W and of its scales, and
    the group's parity; ``rows``: the block's valid rows (wave uniform). ``accum`` [4,
    32] holds the f32 accumulators of M slice m and N slice n in column ``acc_index(m,
    n)`` (lane: row lane % 16, 4 consecutive columns from (lane // 16) * 4) once
    ``finish()`` ran."""
    KB = K // TILE_K
    b_write, a_write, a_read, b_read = addresses

    def read_a_slice(j, half_k):
        return lds_view(lds, a_read[j % 2][half_k] + j // 2 * PACKET_DWORDS).load()

    def read_b_slice(n_slice, half_k):
        return lds_view(lds, b_read[half_k] + (B_BASE + n_slice * PACKET_DWORDS)).load()

    def load_a(k_block, packet):
        return a_packet.load(
            voffset_bytes=a_offsets[packet], soffset_bytes=k_block * TILE_K
        )

    def load_b(k_block, packet):
        return load_fd2(
            b_packet,
            sb_rsrc,
            fd2_voffsets,
            (w_soffsets[packet], s_soffsets[packet]),
            k_block,
        )

    def load_scale_a(k_block, j):
        value = raw_load(T.f32, scale_a_rsrc, sa_offsets[j], k_block * rows_cap * 4)
        return Vec.from_elements([fx.Float32(value)], fx.Float32)

    def barrier():
        _sched_fence()
        gpu.barrier()
        _sched_fence()

    # The streamed operand (A) stages all four packets of the next block, the held one
    # (B) two slots.
    s_stage = fx.make_rmem_tensor(fx.make_layout((4, 4), (1, 4)), fx.Int32)
    h_stage = fx.make_rmem_tensor(fx.make_layout((4, 2), (1, 4)), fx.Int32)
    # held column slice * 2 + half_k for the four held slices of the current block.
    held = fx.make_rmem_tensor(fx.make_layout((4, 8), (1, 4)), fx.Int32)
    # scale_a column (stage parity) * 2 + slice-in-stage.
    scale_a = fx.make_rmem_tensor(fx.make_layout((1, 8), (1, 1)), fx.Float32)
    accum = fx.make_rmem_tensor(fx.make_layout((4, 32), (1, 4)), fx.Float32)
    partial = fx.make_rmem_tensor(fx.make_layout((4, 4), (1, 4)), fx.Float32)
    partial_scale = fx.make_rmem_tensor(fx.make_layout((1, 2), (1, 1)), fx.Float32)

    def load_s(k_block, packet):
        s_stage[None, packet].store(load_a(k_block, packet))

    def load_h(k_block, packet, slot):
        h_stage[None, slot].store(load_b(k_block, packet))

    def write_s(packet):
        lds_view(lds, a_write + packet * PACKET_DWORDS).store(
            s_stage[None, packet].load()
        )

    def write_h(packet, value, k_parity=0):
        """k_parity: parity of the K block of ``value`` (it picks the scale byte, with
        the 16-row group's parity)."""
        lds_view(lds, b_write + (B_BASE + packet * PACKET_DWORDS)).store(
            decode_fd2(value, (k_parity * 2 + b_parity[packet]) * 0x01010101)
        )

    def read_held():
        # The four N slices of B.
        for held_index in range_constexpr(4):
            for held_half in range_constexpr(2):
                value = read_b_slice(held_index, held_half)
                held[None, held_index * 2 + held_half].store(value)

    def held_word(index, half_k, word):
        return Vec(held[None, index * 2 + half_k].load()).bitcast(fx.Int64)[word]

    last_pair = stage_pairs(3)[3]

    def retire_element(pair, slot, index):
        """Element ``index`` (of 8) of ``pair``'s partials (slots 2 slot + {0, 1}, scale
        ``slot``) into accum."""
        target = accum[None, acc_index(pair[0], pair[1][index // 4])]
        element = index % 4
        target[element] = fx.fma(
            Vec(partial[None, slot * 2 + index // 4].load())[element],
            Vec(partial_scale[None, slot].load())[0],
            target[element],
        )

    def issue_pairs(stage, streamed, previous):
        """The MFMAs of a stage's four pairs, each retiring the pair before it."""
        for pair_id, (m_slice, n_pair) in enumerate(stage_pairs(stage)):
            # Every pair of a stage alternates partial slots: entries
            # pair_id % 2 * 2 + {0, 1}.
            base = pair_id % 2 * 2
            for k_step in range_constexpr(4):
                half_k, word = divmod(k_step, 2)
                for inner in range_constexpr(2):
                    mfma_index = k_step * 2 + inner
                    n_slice = n_pair[inner]
                    a_value = streamed[m_slice % 2][half_k][word]
                    b_value = held_word(n_slice, half_k, word)
                    mfma_fp8(partial[None, base + inner], b_value, a_value, k_step > 0)
                    # Keep MFMA -> FMA order: the FMA's partial then has two MFMAs of
                    # XDL latency cover.
                    _sched_fence()
                    if const_expr(mfma_index == 0):
                        a_scale = Vec(
                            scale_a[None, stage % 2 * 2 + m_slice % 2].load()
                        )[0]
                        partial_scale[None, pair_id % 2].store(
                            Vec.from_elements([a_scale], fx.Float32)
                        )
                    # Retire one element of the previous pair under each MFMA.
                    retire_element(previous, (pair_id + 1) % 2, mfma_index)
                    _sched_fence()
            previous = (m_slice, n_pair)

    def retire(pair, scale=None, active=None):
        """``pair`` (partial slots 2, 3, scale 1 unless ``scale``) into accum, in no MFMA
        shadow; with ``active``, only where it holds (the accumulators keep their values
        elsewhere)."""
        last_m, last_n = pair
        final_scale = Vec(partial_scale[None, 1].load())[0] if scale is None else scale
        for inner in range_constexpr(2):
            target = accum[None, acc_index(last_m, last_n[inner])]
            values = Vec(partial[None, 2 + inner].load())
            for element in range_constexpr(4):
                kept = target[element]
                added = fx.fma(values[element], final_scale, kept)
                target[element] = (
                    added if active is None else active.select(added, kept)
                )

    def retire_tail():
        """Past the valid rows no MFMA retires the last pair of the last stage with valid
        rows; retire it, then zero its slots, which the next pair retires as the skipped
        last pair."""
        if rows <= 3 * PACKET_ROWS:
            # Every candidate gets the FMAs: branches that differ only in the target
            # become a dynamic accum index (scratch) in LLVM. Stages 0 and 1 hold valid
            # rows when they lie below the tail, so they keep their values by a select: a
            # scale of 0 would still add a NaN or inf partial (of the tail's rows). Stage
            # 2 is the tail or holds only padding rows, so a scale of 0 does there.
            scale = Vec(partial_scale[None, 1].load())[0]
            for stage in range_constexpr(3):
                tail = (rows > stage * PACKET_ROWS) & (
                    rows <= (stage + 1) * PACKET_ROWS
                )
                if const_expr(stage < 2):
                    retire(stage_pairs(stage)[3], scale, active=tail)
                else:
                    retire(stage_pairs(stage)[3], tail.select(scale, 0.0))
            for inner in range_constexpr(2):
                partial[None, 2 + inner].store(Vec.filled(4, 0.0, fx.Float32))

    def run_k(parity, k_block):
        # The last block re-fetches clamped blocks so it stays inside the loop body.
        k_next = (k_block + 1 < KB).select(k_block + 1, KB - 1)
        retire_tail()
        previous = last_pair
        for stage in range_constexpr(4):
            # packet 3 is this K block's, the others K block k_next's (unused when
            # clamped)
            if const_expr(stage == 0):
                write_s(3)
            else:
                write_s(stage - 1)
                write_h(stage - 1, h_stage[None, (stage - 1) % 2].load(), 1 - parity)
                if const_expr(stage == 3):
                    write_h(3, h_stage[None, 1].load(), 1 - parity)
            _sched_fence()
            if const_expr(stage == 0):
                read_held()
            # Streamed A slices 2s, 2s+1 of this stage.
            streamed = [
                [
                    Vec(read_a_slice(stage * 2 + i, h)).bitcast(fx.Int64)
                    for h in range_constexpr(2)
                ]
                for i in range_constexpr(2)
            ]
            _sched_fence()
            for next_i in range_constexpr(2):
                if const_expr(stage < 3):
                    scale_a[None, (stage + 1) % 2 * 2 + next_i].store(
                        load_scale_a(k_block, (stage + 1) * 2 + next_i)
                    )
                else:
                    scale_a[None, next_i].store(load_scale_a(k_next, next_i))
            load_s(k_next, stage)
            if const_expr(stage < 3):
                load_h(k_next, stage, stage % 2)
            if const_expr(stage == 2):
                load_h(k_next, 3, 1)
            _sched_fence()
            rocdl.s_waitcnt(lgkmcnt=0)
            barrier()
            set_priority(3)
            if const_expr(stage > 0):
                # A packet ``stage`` holds block rows [64 stage, 64 stage + 64).
                if rows > stage * PACKET_ROWS:
                    issue_pairs(stage, streamed, previous)
            else:
                issue_pairs(stage, streamed, previous)
            previous = stage_pairs(stage)[3]
            set_priority(0)
            barrier()

    def finish():
        # The last pair has no later MFMA shadow.
        retire_tail()
        retire(last_pair)
        # Pairs with group 1's last K-loop barrier: after it no wave reads the A/B tiles
        # any more.
        if group == 0:
            barrier()

    # Prologue: K block 0 into LDS.
    for pro_packet in range_constexpr(4):
        load_s(0, pro_packet)
    for pair_begin in range_constexpr(0, 4, 2):
        for pro_packet in range_constexpr(pair_begin, pair_begin + 2):
            load_h(0, pro_packet, pro_packet % 2)
        for pro_packet in range_constexpr(pair_begin, pair_begin + 2):
            write_h(pro_packet, h_stage[None, pro_packet % 2].load())
        _sched_fence()
    for pro_slice in range_constexpr(2):
        scale_a[None, pro_slice].store(load_scale_a(0, pro_slice))
    for pro_packet in range_constexpr(4):
        write_s(pro_packet)
    accum.fill(0)
    # The first stage retires these zeros as the "previous" pair.
    for pro_index in range_constexpr(4):
        partial[None, pro_index].store(Vec.filled(4, 0.0, fx.Float32))
    for pro_index in range_constexpr(2):
        partial_scale[None, pro_index].store(Vec.filled(1, 0.0, fx.Float32))
    rocdl.s_waitcnt(lgkmcnt=0)
    barrier()
    # Waves 4-7 trail by one barrier so their memory phase overlaps waves 0-3 compute.
    if group == 1:
        barrier()
    if const_expr(KB % 2):
        run_k(0, fx.Int32(0))
    for k_pair in range(KB // 2):
        k_block = fx.Int32(k_pair) * 2 + KB % 2
        run_k(KB % 2, k_block)
        run_k(1 - KB % 2, k_block + 1)
    return accum, finish
