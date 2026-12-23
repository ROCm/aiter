# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Bit-preserving APRE-to-compact handoff for a four-stage front/S1F rear.

The fixed launch configuration does not specialize on execution widths or
expert counts. All row bounds and route maps are consumed on the device.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr

from aiter.ops.flydsl.kernels.tensor_shim import (
    buf_copy_load as load,
    buf_copy_store as store,
    ptr_buf_tensor as view,
)


def build_s1f_rear_adapter(*, inter, experts, route_k, scale_rep):
    if inter % 128 or experts <= 0 or route_k <= 0 or scale_rep not in (1, 2, 4, 8, 16):
        raise ValueError("The S1F handoff requires whole K128 MX blocks")
    workers, threads, tile_rows = 512, 256, 16
    payload_vectors = inter // 32
    scale_words = inter // 128

    @flyc.kernel(
        name=f"uniq_to_s1f_handoff_i{inter}_e{experts}_k{route_k}_sr{scale_rep}",
        known_block_size=(threads, 1, 1),
    )
    def kernel(
        source: fx.Pointer, source_scales: fx.Pointer,
        inverse: fx.Pointer, routes: fx.Pointer, row_weights: fx.Pointer,
        starts: fx.Pointer, counts: fx.Pointer,
        destination: fx.Pointer, destination_scales: fx.Pointer,
        ep_rowmap: fx.Pointer, psum: fx.Pointer, rows: fx.Int32,
    ):
        tid, worker = fx.thread_idx.x, fx.block_idx.x
        inp = view(source, fx.Int32, unit_elems=4, unit_stride=1)
        out = view(destination, fx.Int32, unit_elems=4, unit_stride=1)
        inv, route, weights = view(inverse), view(routes), view(row_weights)
        rowmap = view(ep_rowmap, fx.Int32, unit_elems=2, unit_stride=1)
        if worker == 0:
            for part in range_constexpr((experts + threads - 1) // threads):
                expert = part * threads + tid
                if expert < experts:
                    end = load(view(starts), expert) + load(view(counts), expert)
                    store(view(psum), expert, end)
            if tid == 0:
                store(rowmap, rows * 2,
                      fx.Vector.from_elements([fx.Int32(-1), fx.Int32(0)], fx.Int32),
                      fx.Int32, 2)
        # The grouped GEMM skips every tile beyond the final expert's end.
        # Cover its last canonical M256 tile, including all invalid row slots,
        # without copying unused rows of the fixed-capacity allocation.
        padded_end = load(view(starts), experts - 1) + (
            (load(view(counts), experts - 1) + 255) // 256) * 256
        for tile in range(worker, (padded_end + tile_rows - 1) // tile_rows, workers):
            base = tile * tile_rows
            if tid < tile_rows:
                row = base + tid
                if row < rows:
                    source_row = load(inv, row)
                    slot, bits = fx.Int32(-1), fx.Int32(0)
                    if source_row >= 0:
                        for k in range_constexpr(route_k):
                            entry = source_row * route_k + k
                            if load(route, entry) == row:
                                slot = entry
                        bits = load(weights, row * 2 + 1)
                    store(rowmap, row * 2,
                          fx.Vector.from_elements([slot, bits], fx.Int32),
                          fx.Int32, 2)
            for part in range_constexpr((tile_rows * payload_vectors + threads - 1) // threads):
                unit = part * threads + tid
                if unit < tile_rows * payload_vectors:
                    row = base + unit // payload_vectors
                    column = unit % payload_vectors
                    if row < rows:
                        value = fx.Vector.filled(4, 0, fx.Int32)
                        if load(inv, row) >= 0:
                            # APRE is [M16, K32 slabs, row16, packed16B].
                            source_index = ((row // 16 * payload_vectors + column) * 16 + row % 16) * 4
                            value = load(inp, source_index, fx.Int32, 4)
                        store(out, (row * payload_vectors + column) * 4,
                              value, fx.Int32, 4)
            if const_expr(scale_rep != 8):
                for part in range_constexpr((tile_rows * scale_words + threads - 1) // threads):
                    unit = part * threads + tid
                    if unit < tile_rows * scale_words:
                        row = base + unit // scale_words
                        column = unit % scale_words
                        if row < rows:
                            source_index = ((row // 128 * scale_words + column) * 8 + row % 128 // 16) * 16 + row % 16
                            destination_index = ((row // (16 * scale_rep) * scale_words + column) * scale_rep + row % (16 * scale_rep) // 16) * 16 + row % 16
                            value = fx.Int32(0)
                            if load(inv, row) >= 0:
                                value = load(view(source_scales, fx.Int32), source_index)
                            store(view(destination_scales, fx.Int32), destination_index, value)

    @flyc.jit
    def launch(
        source: fx.Pointer, source_scales: fx.Pointer,
        inverse: fx.Pointer, routes: fx.Pointer, row_weights: fx.Pointer,
        starts: fx.Pointer, counts: fx.Pointer,
        destination: fx.Pointer, destination_scales: fx.Pointer,
        ep_rowmap: fx.Pointer, psum: fx.Pointer, rows: fx.Int32, stream: fx.Stream,
    ):
        kernel(
            source, source_scales, inverse, routes, row_weights, starts, counts,
            destination, destination_scales, ep_rowmap, psum, rows,
        ).launch(grid=(workers,), block=(threads,), stream=stream)

    return launch
