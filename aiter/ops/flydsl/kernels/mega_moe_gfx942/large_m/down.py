# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""large_M's Down task: 256 sorted rows of a2 x 256 hidden columns of one expert, every
route's row times its routing weight added into its token's row of the source rank's out
[Tcap, H] (BF16, zeroed beforehand) with global_atomic_pk_add_bf16.

A2 is fp8 [blocks * 256, I] in sorted-row order (scales [I/128, blocks * 256]), so a
block's rows are contiguous; W is a8w4's fd2 w2 [E, H, I/2]. The K loop is
``kloop.k_loop``'s; each wave transposes its tile through LDS so that one atomic covers
two rows x 128 contiguous bytes.
"""

import functools
from types import SimpleNamespace

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from ..hw import _u as _uniform
from .kloop import (
    M_SLICES,
    N_SLICES,
    OOB_OFFSET,
    PACKET_ROWS,
    SORT_BLOCK_M,
    TOKEN_MASK,
    acc_index,
    k_loop,
    lds_addresses,
    lds_view,
    slice_rows,
    threads,
)
from .util import (
    BufferTensor,
    _load_i32,
    _rsrc_of,
    buffer_load,
    fd2_channel_factors,
    fd2_lane_offsets,
    pack_bf16x2_rne,
)

TILE_N = 256
# Atomic epilogue transpose tile per wave: 16 rows x 32 dwords; a 34-dword pitch keeps
# writes and reads conflict free.
TRANSPOSE_PITCH = 34


@functools.cache
def down_task_emitter(
    hidden_dim, inter_dim, topk, e_local, remote_token_shift, wide=False
):
    """One Down task for use inside a kernel. Returns SimpleNamespace(n_tiles, emit);
    emit(lds, pA, pB, pOut, pScaleA, pScaleB, pSortedIds, pSortedWeights, num_tokens,
    num_blocks, block, n_tile, expert, tid, epilog_hook, rows) runs N tile ``n_tile`` of
    ``block`` (rows of ``expert``); ``lds``: a ``kloop.SharedTiles``. pOut is an int64
    table of the ranks' out bases; a sorted ID's token holds its source rank above bit
    remote_token_shift. ``epilog_hook()`` runs after the K loop; ``rows``: the block's
    valid rows (wave uniform), whose 64-row packets past them skip their MFMAs.
    wide: pA (a2) of 2 GiB or more, read through a descriptor per block (from a 64-bit
    base)."""
    assert remote_token_shift > 0
    H, K = hidden_dim, inter_dim
    KB = K // 128
    n_tiles = H // TILE_N
    # 64-column groups of a wave: one LDS transpose each.
    col_groups = N_SLICES // 4
    wave_bytes = N_SLICES * 32

    @flyc.jit
    def emit_task(
        lds,
        pA,
        pB,
        pOut,
        pScaleA,
        pScaleB,
        pSortedIds,
        pSortedWeights,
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
        weight_rsrc = _rsrc_of(pSortedWeights, num_blocks * (SORT_BLOCK_M * 4))
        a2_rows = num_blocks * SORT_BLOCK_M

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

        # M slice j covers block rows lane_rows[j].
        lane_rows = [row + lane % 16 for row in slice_rows(wave_m)]
        copy_row, copy_col = tid // 8, tid % 8  # this thread's A copy (with + 64 p)
        a_offsets, sa_offsets = [], []
        copy_rows = [copy_row + p * PACKET_ROWS for p in range_constexpr(4)]
        for row, fused in zip(copy_rows, route_ids(copy_rows)):
            _, a_valid = decode(fused)
            a_row = row if wide else block * SORT_BLOCK_M + row
            a_offsets.append(
                a_valid.select(a_row * K + copy_col * 16, fx.Int32(OOB_OFFSET))
            )
        for row, fused in zip(lane_rows, route_ids(lane_rows)):
            _, sa_valid = decode(fused)
            sa_row = block * SORT_BLOCK_M + row
            sa_offsets.append(sa_valid.select(sa_row * 4, fx.Int32(OOB_OFFSET)))

        if const_expr(wide):
            # a2 from the block's first row on (pA holds i32 words)
            a_tensor = fx.rocdl.make_buffer_tensor(
                fx.make_view(
                    pA + fx.Int64(block * SORT_BLOCK_M) * (K // 4), fx.make_layout(1, 1)
                ),
                max_size=False,
                num_records_bytes=SORT_BLOCK_M * K,
            )
        else:
            a_tensor = fx.rocdl.make_buffer_tensor(
                fx.make_view(pA, fx.make_layout(1, 1)),
                max_size=False,
                num_records_bytes=a2_rows * K,
            )
        a_packet = BufferTensor(
            fx.make_view(fx.get_iter(a_tensor), fx.make_layout(4, 1))
        )
        scale_a_rsrc = _rsrc_of(pScaleA, a2_rows * (KB * 4))
        w_dwords = H * K // 8
        b_tensor = fx.rocdl.make_buffer_tensor(
            fx.make_view(
                pB
                + (
                    fx.Int64(expert) * w_dwords
                    + fx.Int64(n_tile) * (TILE_N * w_dwords // H)
                ),
                fx.make_layout(1, 1),
            ),
            max_size=False,
            num_records_bytes=TILE_N * K // 2,
        )
        b_packet = BufferTensor(
            fx.make_view(fx.get_iter(b_tensor), fx.make_layout(2, 1))
        )
        # B packet q: 16-row group loader * 4 + q, so that wave n's N slices (packet q's
        # LDS rows [16 n, 16 n + 16)) are its contiguous columns; its wave-uniform W
        # offset and the scale dword of its 32-row pair
        loader = wave // 2
        fd2_voffsets = fd2_lane_offsets(wave, lane)
        loader_s = _uniform(loader)
        groups = [loader_s * 4 + q for q in range_constexpr(4)]
        w_soffsets = [g * 16 * (K // 2) for g in groups]
        # scale dwords from the task's first 32-row pair on
        sb_rsrc = _rsrc_of(
            pScaleB
            + (fx.Int64(expert) * H + fx.Int64(n_tile) * TILE_N) // 32 * (K // 4),
            TILE_N * K // 32,
        )
        s_soffsets = [g // 2 * K for g in groups]
        b_parity = [g % 2 for g in groups]
        addresses = lds_addresses(tid, lane, wave, wave_m, wave_n)
        accum, finish = k_loop(
            lds,
            K,
            group,
            addresses,
            a_packet,
            a_offsets,
            scale_a_rsrc,
            sa_offsets,
            a2_rows,
            b_packet,
            sb_rsrc,
            fd2_voffsets,
            w_soffsets,
            s_soffsets,
            b_parity,
            rows,
        )
        # after the K loop, which has no register left, and before the epilogue's asm
        # atomics, which LLVM's vmcnt waits do not count
        factors = fd2_channel_factors(
            pScaleB,
            rows=e_local * H,
            K=K,
            first_columns=[
                expert * H
                + n_tile * TILE_N
                + (wave_n * 4 + n_slice) * 16
                + lane // 16 * 4
                for n_slice in range_constexpr(N_SLICES)
            ],
        )
        epilog_hook()

        def weighted_words(m_slice, n_slice, weight):
            """BF16 of routing weight * the 4 consecutive columns this lane holds (row
            lane % 16)."""
            values = Vec(accum[None, acc_index(m_slice, n_slice)].load())
            return pack_bf16x2_rne(
                [
                    values[element] * (weight * factors[n_slice][element])
                    for element in range_constexpr(4)
                ]
            )

        # Output rows are reloaded here (not kept through the K loop) so the loads overlap
        # the drain.
        out_ids = route_ids(lane_rows)
        weights = [
            fx.Float32(
                buffer_load(T.f32, weight_rsrc, (block * SORT_BLOCK_M + row) * 4)
            )
            for row in lane_rows
        ]

        def table_base(table_rsrc, rank_offset):
            return (
                fx.Uint64(fx.Uint32(_load_i32(table_rsrc, rank_offset + 4))) << 32
            ) | fx.Uint64(fx.Uint32(_load_i32(table_rsrc, rank_offset)))

        token_offsets = []
        row_lo, row_hi = [], []
        for fused in out_ids:
            out_token, out_valid = decode(fused)
            # 64-bit base of the token's row in its rank's out; -1 offsets still mark
            # invalid rows.
            table_rsrc = _rsrc_of(pOut, 64 * 8)
            rank_offset = out_valid.select(
                (out_token >> remote_token_shift) * 8, fx.Int32(OOB_OFFSET)
            )
            base = table_base(table_rsrc, rank_offset)
            address = base + fx.Uint64(
                fx.Uint32((out_token & ((1 << remote_token_shift) - 1)) * (H * 2))
            )
            row_lo.append(fx.Int32(fx.Uint32(address)))
            row_hi.append(fx.Int32(fx.Uint32(address >> 32)))
            token_offsets.append(out_valid.select(fx.Int32(0), fx.Int32(-1)))
        transpose = wave * (16 * TRANSPOSE_PITCH)
        write_base = transpose + lane % 16 * TRANSPOSE_PITCH + lane // 16 * 2
        read_base = transpose + lane // 32 * TRANSPOSE_PITCH + lane % 32
        column_base = n_tile * (TILE_N * 2) + wave_n * wave_bytes + lane % 32 * 4
        finish()
        # LLVM does not count the asm atomics: retire every load first so no later vmcnt
        # wait covers them.
        rocdl.s_waitcnt(vmcnt=0)
        for j in range_constexpr(M_SLICES):
            # Atomic i of a group covers rows 2i (lanes 0-31) and 2i + 1 (lanes 32-63)
            # of slice j.
            row_offsets = [
                fx.Int32(fx.gpu.shuffle_idx(token_offsets[j], lane // 32 + 2 * i, 64))
                for i in range_constexpr(8)
            ]
            row_addresses = []
            for i in range_constexpr(8):
                source = lane // 32 + 2 * i
                lo = fx.Uint32(fx.gpu.shuffle_idx(row_lo[j], source, 64))
                hi = fx.Uint32(fx.gpu.shuffle_idx(row_hi[j], source, 64))
                row_addresses.append(
                    ((fx.Uint64(hi) << 32) | fx.Uint64(lo))
                    + fx.Uint64(fx.Uint32(column_base))
                )
            for c in range_constexpr(col_groups):
                for n_local in range_constexpr(4):
                    lds_view(lds, write_base + n_local * 8, 2).store(
                        Vec.from_elements(
                            weighted_words(j, c * 4 + n_local, weights[j]), fx.Int32
                        )
                    )
                # One opaque copy of all 8 LDS reads: one wait, and LLVM cannot sink a
                # read into its atomic's branch (which serializes 8 LDS round trips).
                # Raw asm: FlyDSL 0.5.3 has no stable opaque value; without it the
                # kernel has 125 more instructions (gfx942 compile-only probe).
                reads = [
                    Vec(lds_view(lds, read_base + 2 * i * TRANSPOSE_PITCH, 1).load())[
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
                    if row_offsets[i] >= 0:
                        # Raw asm: the rows are 64-bit addresses on 8 ranks, one per
                        # lane, so no wave-uniform buffer resource
                        # (fx.rocdl.BufferAtomicPkAdd) covers them, and fx.atomic_add on
                        # a <2 x bf16> pointer fails an alignment assertion in FlyDSL
                        # 0.5.3 (compile-only probe).
                        llvm.inline_asm(
                            None,
                            [
                                (row_addresses[i] + fx.Uint64(c * 128)).ir_value(),
                                value.ir_value(),
                            ],
                            "global_atomic_pk_add_bf16 $0, $1, off",
                            "v,v",
                            has_side_effects=True,
                        )

    return SimpleNamespace(n_tiles=n_tiles, emit=emit_task)
