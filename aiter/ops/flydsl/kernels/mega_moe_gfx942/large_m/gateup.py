# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""large_M's GateUp task: 256 sorted rows x 128 gate + 128 up columns of one expert;
SiLU(gate) * up (clamped by swiglu_limit) quantized to FP8 per (row, 128 columns) into
a2 [blocks * 256, I] (scales [I/128, blocks * 256]), written through (sc1) from LDS in
8 full rows x 128 B per dwordx4 store. B packets gate0, gate1, up0, up1 (64 rows each)
keep every wave's gate (and up) columns contiguous.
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
from ..mem import _rsrc_of, _store, raw_load, raw_store
from .kloop import (
    B_BASE,
    M_SLICES,
    N_SLICES,
    OOB_OFFSET,
    PACKET_ROWS,
    SORT_BLOCK_M,
    acc_index,
    k_loop,
    lds_addresses,
    lds_dwords,
    slice_rows,
    sorted_ids,
    threads,
)
from .util import (
    fd2_channel_factors,
    fd2_lane_offsets,
    fp8_channel_factors,
    fp8_lane_offset,
)

TILE_N = 128
LOG2E = 1.4426950408889634
# Largest finite FP8 E4M3FNUZ (gfx942).
FP8_MAX = 240.0
# Cache bits of the output stores: sc1, written through to memory.
STORE_AUX = 16


@functools.cache
def gateup_task_emitter(
    inter_dim,
    hidden_dim,
    topk,
    e_local,
    swiglu_limit=0.0,
    wide=False,
    a1_token=False,
    fp8w=False,
):
    """One GateUp task -> SimpleNamespace(n_tiles, emit); emit(lds, pA, pB, pC, pScaleC,
    pScaleA, pScaleB, pSortedIds, num_tokens, rows_cap, row0, n_tile, expert, tid,
    epilog_hook, rows) runs N tile ``n_tile`` of the 256-row block from sorted row
    ``row0`` on (of ``rows_cap``); ``rows``: the block's valid rows. swiglu_limit > 0:
    SiLU(min(gate, limit)) * clamp(up, -limit, limit). ``wide``: pA and pC (a2) of 2 GiB
    or more, from a 64-bit base per block (sorted IDs = rows). pScaleA: the A scales
    [K/128, rows], or with ``a1_token`` one per row [rows] (applied in the epilogue).
    ``fp8w``: pB fp8 in aiter's (16, 16) preshuffle, pScaleB its f32 per-channel scales
    [e_local, 2I].
    """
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
        rows_cap,
        row0,
        n_tile,
        expert,
        tid,
        epilog_hook,
        rows,
    ):
        lane, wave, group, wave_m, wave_n = threads(tid)
        route_ids, decode = sorted_ids(pSortedIds, rows_cap, row0, num_tokens, topk)
        # M slice j covers block rows m_rows[j] + lane % 16.
        m_rows = slice_rows(wave_m)
        copy_row, copy_col = tid // 8, tid % 8  # this thread's A copy (with + 64 p)
        if const_expr(wide):
            # A from the block's first row on (pA holds i32 words)
            a_row0 = row0
            a_rsrc = _rsrc_of(pA + fx.Int64(a_row0) * (K // 4), SORT_BLOCK_M * K)
        else:
            a_rsrc = _rsrc_of(pA, num_tokens * K)
        scale_a_rsrc = _rsrc_of(pScaleA, num_tokens * (4 if a1_token else KB * 4))
        if const_expr(wide):
            fp8_rsrc = _rsrc_of(pC + fx.Int64(row0) * (I // 4), SORT_BLOCK_M * I)
        else:
            fp8_rsrc = _rsrc_of(pC, rows_cap * I)
        fp8_scale_rsrc = _rsrc_of(pScaleC, rows_cap * ((I // 128) * 4))
        # B packet q: 16-row group loader * 2 + q % 2 of side q // 2 (gate, up): its
        # wave-uniform W offset and its 32-row pair's scale dword
        loader = wave // 2
        fd2_voffsets = (
            fp8_lane_offset(wave, lane) if fp8w else fd2_lane_offsets(wave, lane)
        )
        loader_s = _uniform(loader)
        w_bytes_per_row = K if fp8w else K // 2
        w_soffsets = [
            (side_rows[q // 2] + (loader_s * 2 + q % 2) * 16) * w_bytes_per_row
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
        w_dwords = 2 * I * w_bytes_per_row // 4
        b_rsrc = _rsrc_of(
            pB
            + (
                fx.Int64(expert) * w_dwords
                + fx.Int64(n_tile) * (TILE_N * w_dwords // (2 * I))
            ),
            (I + TILE_N) * w_bytes_per_row,
        )
        if const_expr(fp8w):
            sb_rsrc = b_rsrc  # unread
        else:
            # scale dwords from the task's first 32-row pair on
            sb_rsrc = _rsrc_of(
                pScaleB
                + (fx.Int64(expert) * (2 * I) + fx.Int64(n_tile) * TILE_N)
                // 32
                * (K // 4),
                (I + TILE_N) * K // 32,
            )
        accum, finish = k_loop(
            lds,
            K,
            group,
            addresses,
            a_rsrc,
            a_offsets,
            scale_a_rsrc,
            sa_offsets,
            num_tokens,
            b_rsrc,
            sb_rsrc,
            fd2_voffsets,
            w_soffsets,
            s_soffsets,
            [q % 2 for q in range(4)],
            rows,
            per_row=a1_token,
            fp8w=fp8w,
        )
        # the rows' A scales (one per token), with the channel factors
        row_scales = (
            [
                fx.Float32(raw_load(T.f32, scale_a_rsrc, sa_offsets[j]))
                for j in range(M_SLICES)
            ]
            if a1_token
            else None
        )
        # after the K loop, which has no register left; N slice s is side s // 2,
        # 16-row group wave_n * 2 + s % 2
        first_columns = [
            expert * (2 * I)
            + side_rows[n_slice // gate_slices]
            + n_tile * TILE_N
            + (wave_n * 2 + n_slice % 2) * 16
            + lane // 16 * 4
            for n_slice in range_constexpr(N_SLICES)
        ]
        if const_expr(fp8w):
            factors = fp8_channel_factors(
                pScaleB, rows=e_local * 2 * I, first_columns=first_columns
            )
        else:
            factors = fd2_channel_factors(
                pScaleB, rows=e_local * 2 * I, K=K, first_columns=first_columns
            )
        epilog_hook()

        def barrier():
            _sched_fence()
            gpu.barrier()
            _sched_fence()

        def acc_values(m_slice, n_slice):
            values = Vec(accum[None, acc_index(m_slice, n_slice)].load())
            if const_expr(a1_token):
                # the row scale times the channel factor first, as main's epilogue:
                # the accumulator times the factor alone can pass FP32's range
                return [
                    values[e] * (factors[n_slice][e] * row_scales[m_slice])
                    for e in range_constexpr(4)
                ]
            return [values[e] * factors[n_slice][e] for e in range_constexpr(4)]

        def silu_mul(gate_values, up_values):
            result = []
            for element in range_constexpr(4):
                gate = gate_values[element]
                up = up_values[element]
                if const_expr(swiglu_limit > 0):
                    # Selects: minnumf / maxnumf would turn a NaN into the limit.
                    limit = fx.Float32(swiglu_limit)
                    gate = (gate > limit).select(limit, gate)
                    up = (up > limit).select(limit, (up < -limit).select(-limit, up))
                exponent = fx.exp2(gate * -LOG2E, fastmath="afn")
                with fx.fastmath("afn"):  # v_rcp_f32, not an IEEE division
                    inverse = fx.Float32(1.0) / (exponent + 1.0)
                result.append(gate * inverse * up)
            return result

        def row_max(row):
            """The row's amax bits: the max of the column waves' partials."""
            at = ROW_MAX_BASE + row * 4
            partial = Vec((lds.ab.ptr + at).load(T.vec(col_waves, T.i32)))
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
                at = ROW_MAX_BASE + (m_rows[m_slice] + lane) * 4 + wave_n
                _store(lds.ab, at, peak)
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
                # 0.5.3 (arith.truncf has no LLVM translation). It does on 0.5.5;
                # moving to it waits for an ISA and numerics A/B, as in cvt.py.
                low = rocdl.cvt_pk_fp8_f32(T.i32, q[0], q[1], fx.Int32(0), False)
                word = fx.Int32(rocdl.cvt_pk_fp8_f32(T.i32, q[2], q[3], low, True))
                # FP8 columns 4 g .. 4 g + 3 of the 16-column chunk (g = lane // 16).
                at = lds_dwords(row, wave_n * gate_slices + gate) + lane // 16
                lds.ab[at] = word
        rocdl.s_waitcnt(lgkmcnt=0)
        barrier()
        for part in range_constexpr(4):
            out_row = part * 64 + tid // 8
            raw_store(
                Vec(
                    (lds.ab.ptr + lds_dwords(out_row, tid % 8)).load(T.i32x4)
                ).ir_value(),
                fp8_rsrc,
                (out_row if wide else row0 + out_row) * I
                + n_tile * TILE_N
                + tid % 8 * 16,
                aux=STORE_AUX,
            )
        scale_row = tid % SORT_BLOCK_M
        scale_bits = row_max(scale_row)
        scale_offset = (n_tile * rows_cap + row0 + scale_row) * 4
        raw_store(
            (
                (scale_bits == 0).select(fx.Float32(0.0), _amax_floor(scale_bits))
                * (1.0 / FP8_MAX)
            ).ir_value(),
            fp8_scale_rsrc,
            (tid < SORT_BLOCK_M).select(scale_offset, fx.Int32(OOB_OFFSET)),
            aux=STORE_AUX,
        )

    return SimpleNamespace(n_tiles=n_tiles, emit=emit_task)
