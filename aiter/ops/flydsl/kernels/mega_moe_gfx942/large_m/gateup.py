# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""large_M's GateUp task: 256 sorted rows x 128 gate + 128 up columns of one expert, with
SiLU(gate) * up (clamped by swiglu_limit) quantized to FP8 per (row, 128 columns), scale
max(amax, 2^-117) / 240, into a2 [blocks * 256, I] at the sorted row (scales [I/128,
blocks * 256]): Down's input.

A is the received fp8 rows, gathered by sorted ID ((slot << 24) | token; padding rows
hold an invalid token or slot), with scales [K/128, rows]; W is a8w4's fd2 w1 [E, 2I,
K/2] (gate rows, then up rows). The K loop is ``kloop.k_loop``'s, its B packets gate0,
gate1, up0, up1 (64 rows each), so that every wave's gate (and up) columns are
contiguous. Row maxima meet in LDS across the waves along N, and the FP8 tile goes
through LDS so that every dwordx4 store writes 8 full rows x 128 B; the stores are
written through (sc1), so other XCDs see them after a vmcnt wait.
"""

import functools
from types import SimpleNamespace

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from ..cvt import _abs_bits, _amax_floor
from ..hw import _sched_fence
from ..hw import _u as _uniform
from .kloop import (
    B_BASE,
    M_SLICES,
    N_SLICES,
    OOB_OFFSET,
    PACKET_ROWS,
    SORT_BLOCK_M,
    TOKEN_MASK,
    acc_index,
    k_loop,
    lds_addresses,
    lds_dwords,
    lds_view,
    slice_rows,
    threads,
)
from .util import (
    BufferTensor,
    _load_i32,
    _rsrc_of,
    buffer_store,
    fd2_channel_factors,
    fd2_lane_offsets,
)

TILE_N = 128
LOG2E = 1.4426950408889634
# Largest finite FP8 E4M3FNUZ (gfx942).
FP8_MAX = 240.0
# Cache bits of the output stores: sc1, written through to memory.
STORE_AUX = 16


@functools.cache
def gateup_task_emitter(
    inter_dim, hidden_dim, topk, e_local, swiglu_limit=0.0, wide=False
):
    """One GateUp task for use inside a kernel. Returns SimpleNamespace(n_tiles, emit);
    emit(lds, pA, pB, pC, pScaleC, pScaleA, pScaleB, pSortedIds, num_tokens, num_blocks,
    block, n_tile, expert, tid, epilog_hook, rows) runs N tile ``n_tile`` of ``block``
    (rows of ``expert``); ``lds``: a ``kloop.SharedTiles``; ``num_tokens``: the rows of
    A; ``epilog_hook()`` runs after the K loop; ``rows``: the block's valid rows (wave
    uniform), whose 64-row packets past them skip their MFMAs.
    swiglu_limit > 0: SiLU(min(gate, limit)) * clamp(up, -limit, limit), as
    DeepSeek-V4 and aiter's silu_clamped.
    wide: pA and pC (a2) of 2 GiB or more, read and written through a descriptor per
    block (from a 64-bit base); a block's sorted IDs are then its own rows."""
    I, K = inter_dim, hidden_dim
    KB = K // 128
    n_tiles = I // TILE_N
    gate_slices = N_SLICES // 2
    side_rows = [0, I]
    # Per-row |x| maxima of each wave along N, 4 dwords per row after the FP8 tile.
    ROW_MAX_BASE = B_BASE
    col_waves = 4

    @flyc.jit
    def emit_task(
        lds,
        pA,
        pB,
        pC,
        pScaleC,
        pScaleA,
        pScaleB,
        pSortedIds,
        num_tokens,
        num_blocks,
        block,
        n_tile,
        expert,
        tid,
        epilog_hook,
        rows,
    ):
        lane, wave, group, wave_m, wave_n = threads(tid)
        sorted_rsrc = _rsrc_of(pSortedIds, num_blocks * (SORT_BLOCK_M * 4))

        def route_ids(rows_):
            return [
                _load_i32(sorted_rsrc, (block * SORT_BLOCK_M + row) * 4)
                for row in rows_
            ]

        def decode(fused):
            """(token, valid) of a sorted ID."""
            token = fused & TOKEN_MASK
            slot = (fused >> 24) & 255
            return token, (token < num_tokens) & (slot < topk)

        # M slice j covers block rows m_rows[j] + lane % 16.
        m_rows = slice_rows(wave_m)
        copy_row, copy_col = tid // 8, tid % 8  # this thread's A copy (with + 64 p)
        if const_expr(wide):
            # A from the block's first row on (pA holds i32 words)
            a_row0 = block * SORT_BLOCK_M
            a_tensor = fx.rocdl.make_buffer_tensor(
                fx.make_view(pA + fx.Int64(a_row0) * (K // 4), fx.make_layout(1, 1)),
                max_size=False,
                num_records_bytes=SORT_BLOCK_M * K,
            )
        else:
            a_tensor = fx.rocdl.make_buffer_tensor(
                fx.make_view(pA, fx.make_layout(1, 1)),
                max_size=False,
                num_records_bytes=num_tokens * K,
            )
        a_packet = BufferTensor(
            fx.make_view(fx.get_iter(a_tensor), fx.make_layout(4, 1))
        )
        scale_a_rsrc = _rsrc_of(pScaleA, num_tokens * (KB * 4))
        if const_expr(wide):
            fp8_rsrc = _rsrc_of(
                pC + fx.Int64(block * SORT_BLOCK_M) * (I // 4), SORT_BLOCK_M * I
            )
        else:
            fp8_rsrc = _rsrc_of(pC, num_blocks * (SORT_BLOCK_M * I))
        fp8_scale_rsrc = _rsrc_of(pScaleC, num_blocks * (SORT_BLOCK_M * (I // 128) * 4))
        # B packet q: 16-row group loader * 2 + q % 2 of side q // 2 (gate, up); its
        # wave-uniform W offset and the scale dword of its 32-row pair (whose byte
        # (k % 2) * 2 + group % 2 the K loop picks)
        loader = wave // 2
        fd2_voffsets = fd2_lane_offsets(wave, lane)
        loader_s = _uniform(loader)
        w_soffsets = [
            (side_rows[q // 2] + (loader_s * 2 + q % 2) * 16) * (K // 2)
            for q in range_constexpr(4)
        ]
        s_soffsets = [
            (side_rows[q // 2] // 32 + loader_s) * K for q in range_constexpr(4)
        ]
        addresses = lds_addresses(tid, lane, wave, wave_m, wave_n)

        a_ids = route_ids([copy_row + p * PACKET_ROWS for p in range_constexpr(4)])
        sa_ids = route_ids([m_rows[j] + tid % 16 for j in range_constexpr(M_SLICES)])
        a_offsets, sa_offsets = [], []
        for fused in a_ids:
            token, valid = decode(fused)
            a_row = token - a_row0 if wide else token
            a_offsets.append(
                valid.select(a_row * K + copy_col * 16, fx.Int32(OOB_OFFSET))
            )
        for fused in sa_ids:
            token, valid = decode(fused)
            sa_offsets.append(valid.select(token * 4, fx.Int32(OOB_OFFSET)))
        w_dwords = 2 * I * K // 8
        b_tensor = fx.rocdl.make_buffer_tensor(
            fx.make_view(
                pB
                + (
                    fx.Int64(expert) * w_dwords
                    + fx.Int64(n_tile) * (TILE_N * w_dwords // (2 * I))
                ),
                fx.make_layout(1, 1),
            ),
            max_size=False,
            num_records_bytes=(I + TILE_N) * K // 2,
        )
        b_packet = BufferTensor(
            fx.make_view(fx.get_iter(b_tensor), fx.make_layout(2, 1))
        )
        # scale dwords from the task's first 32-row pair on
        sb_rsrc = _rsrc_of(
            pScaleB
            + (fx.Int64(expert) * (2 * I) + fx.Int64(n_tile) * TILE_N) // 32 * (K // 4),
            (I + TILE_N) * K // 32,
        )
        accum, finish = k_loop(
            lds,
            K,
            group,
            addresses,
            a_packet,
            a_offsets,
            scale_a_rsrc,
            sa_offsets,
            num_tokens,
            b_packet,
            sb_rsrc,
            fd2_voffsets,
            w_soffsets,
            s_soffsets,
            [q % 2 for q in range(4)],
            rows,
        )
        # after the K loop, which has no register left; N slice s is side s // 2,
        # 16-row group wave_n * 2 + s % 2
        factors = fd2_channel_factors(
            pScaleB,
            rows=e_local * 2 * I,
            K=K,
            first_columns=[
                expert * (2 * I)
                + side_rows[n_slice // gate_slices]
                + n_tile * TILE_N
                + (wave_n * 2 + n_slice % 2) * 16
                + lane // 16 * 4
                for n_slice in range_constexpr(N_SLICES)
            ],
        )
        epilog_hook()

        def barrier():
            _sched_fence()
            gpu.barrier()
            _sched_fence()

        def acc_values(m_slice, n_slice):
            values = Vec(accum[None, acc_index(m_slice, n_slice)].load())
            return [values[e] * factors[n_slice][e] for e in range_constexpr(4)]

        def silu_mul(gate_values, up_values):
            result = []
            for element in range_constexpr(4):
                gate = gate_values[element]
                up = up_values[element]
                if const_expr(swiglu_limit > 0):
                    # Selects, not minnumf / maxnumf, which would turn a NaN into the
                    # limit.
                    limit = fx.Float32(swiglu_limit)
                    gate = (gate > limit).select(limit, gate)
                    up = (up > limit).select(limit, (up < -limit).select(-limit, up))
                exponent = fx.exp2(gate * -LOG2E, fastmath="afn")
                with fx.fastmath("afn"):  # v_rcp_f32, not an IEEE division
                    inverse = fx.Float32(1.0) / (exponent + 1.0)
                result.append(gate * inverse * up)
            return result

        def row_max(row):
            """The row's amax bits, the max of the column waves' partials (``_abs_bits``
            maxima)."""
            partial = Vec(lds_view(lds, ROW_MAX_BASE + row * 4, col_waves).load())
            peak = fx.Int32(partial[0])
            for wave_col in range_constexpr(1, col_waves):
                peak = fx.max(peak, fx.Int32(partial[wave_col]))
            return peak

        # Padding rows (zero A rows) are written too: FP8 zeros with scale 0.
        finish()
        values = [
            [
                silu_mul(
                    acc_values(m_slice, gate), acc_values(m_slice, gate_slices + gate)
                )
                for gate in range_constexpr(gate_slices)
            ]
            for m_slice in range_constexpr(M_SLICES)
        ]
        for m_slice in range_constexpr(M_SLICES):
            peak = fx.Int32(0)
            for gate_values in values[m_slice]:
                for value in gate_values:
                    peak = fx.max(peak, _abs_bits(value))
            # Lanes l, l ^ 16, l ^ 32, l ^ 48 hold this wave's other columns of row
            # l % 16. shuffle_xor's ds_swizzle raises the task loop's scratch ops from 2
            # to 9, and an unmasked index (lane is opaque) keeps shuffle_idx's bounds
            # check: each costs ~1% at 64 tokens per rank.
            for shift in (16, 32):
                peak = fx.max(
                    peak, fx.Int32(fx.gpu.shuffle_idx(peak, (lane ^ shift) & 63, 64))
                )
            if lane < 16:
                lds_view(
                    lds, ROW_MAX_BASE + (m_rows[m_slice] + lane) * 4 + wave_n, 1
                ).store(Vec.from_elements([peak], fx.Int32))
        rocdl.s_waitcnt(lgkmcnt=0)
        barrier()
        for m_slice in range_constexpr(M_SLICES):
            row = m_rows[m_slice] + lane % 16
            amax_bits = row_max(row)
            # |x| <= amax keeps x * 240 / amax within the FP8 range after rounding.
            with fx.fastmath("afn"):  # v_rcp_f32, not an IEEE division
                reciprocal = fx.Float32(1.0) / _amax_floor(amax_bits)
            inverse = (amax_bits.bitcast(fx.Float32) > 0.0).select(
                reciprocal * FP8_MAX, fx.Float32(0.0)
            )
            for gate in range_constexpr(gate_slices):
                q = [
                    values[m_slice][gate][element] * inverse
                    for element in range_constexpr(4)
                ]
                # cvt_pk_fp8_f32 is unstable (not in fx.rocdl.__all__); the stable
                # conversion, Vector.to(fx.Float8E4M3FNUZ), does not lower on FlyDSL
                # 0.5.3 (arith.truncf has no LLVM translation).
                low = rocdl.cvt_pk_fp8_f32(T.i32, q[0], q[1], fx.Int32(0), False)
                word = fx.Int32(rocdl.cvt_pk_fp8_f32(T.i32, q[2], q[3], low, True))
                # 4 FP8 columns 4 g .. 4 g + 3 of the 16-column chunk; lane group
                # g = lane // 16.
                lds_view(
                    lds, lds_dwords(row, wave_n * gate_slices + gate) + lane // 16, 1
                ).store(Vec.from_elements([word], fx.Int32))
        rocdl.s_waitcnt(lgkmcnt=0)
        barrier()
        for part in range_constexpr(4):
            out_row = part * 64 + tid // 8
            buffer_store(
                Vec(lds_view(lds, lds_dwords(out_row, tid % 8)).load()).ir_value(),
                fp8_rsrc,
                (out_row if wide else block * SORT_BLOCK_M + out_row) * I
                + n_tile * TILE_N
                + tid % 8 * 16,
                aux=STORE_AUX,
            )
        scale_row = tid % SORT_BLOCK_M
        scale_bits = row_max(scale_row)
        scale_offset = ((n_tile * num_blocks + block) * SORT_BLOCK_M + scale_row) * 4
        buffer_store(
            (
                (scale_bits == 0).select(fx.Float32(0.0), _amax_floor(scale_bits))
                * (1.0 / FP8_MAX)
            ).ir_value(),
            fp8_scale_rsrc,
            (tid < SORT_BLOCK_M).select(scale_offset, fx.Int32(OOB_OFFSET)),
            aux=STORE_AUX,
        )

    return SimpleNamespace(n_tiles=n_tiles, emit=emit_task)
