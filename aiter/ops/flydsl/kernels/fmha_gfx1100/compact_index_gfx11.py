# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Compact a block mask into the ordered 16-key steps of gfx1151 FMHA."""

from functools import lru_cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import range_constexpr

from ..tensor_shim import buf_copy_load, buf_copy_store, ptr_buf_tensor

# The low five bits hold a valid length in [1, 16]. The remaining bits
# address a physical 16-token tile, independent of the logical block size.
STEP = 16
ENCODING = 32


@lru_cache(maxsize=32)
def build_compact_index(nkeys, block):
    steps = block // STEP
    capacity = nkeys * steps
    groups = (nkeys + 31) // 32

    @flyc.kernel(known_block_size=[128, 1, 1])
    def kernel(
        Mask: fx.Pointer,
        Sizes: fx.Pointer,
        Indices: fx.Pointer,
        Counts: fx.Pointer,
        rows: fx.Int32,
    ):
        mask = ptr_buf_tensor(Mask, num_records_bytes=fx.Int64(rows) * nkeys * 4)
        sizes = ptr_buf_tensor(Sizes, num_records_bytes=fx.Int64(nkeys * 4))
        indices = ptr_buf_tensor(
            Indices, num_records_bytes=fx.Int64(rows) * capacity * 4
        )
        counts = ptr_buf_tensor(Counts, num_records_bytes=fx.Int64(rows) * 4)
        # One wave scans a row, preserving ascending key order across groups.
        row = fx.block_idx.x * 4 + fx.thread_idx.x // 32
        lane = fx.thread_idx.x % 32
        end = rows * capacity
        for group, state in range(0, groups, 1, init=[fx.Int32(0)]):
            key = fx.Int32(group) * 32 + lane
            # Out-of-range lanes read zero from the bounded size descriptor.
            selected = fx.Int32(buf_copy_load(mask, row * nkeys + key))
            size = fx.Int32(buf_copy_load(sizes, key))
            size = (size > block).select(fx.Int32(block), size)
            keep = (selected != 0) & (size > 0)
            valid = keep.select(size, fx.Int32(0))
            total = (valid + STEP - 1) // STEP
            # Each upper half adds the preceding half's subtotal to its offset.
            offset = fx.Int32(state[0])
            for bit in range_constexpr(5):
                width = 1 << bit
                other = total.shuffle_xor(width, 32)
                offset = offset + ((lane & width) != 0).select(other, fx.Int32(0))
                total = total + other
            for sub in range_constexpr(steps):
                remaining = valid - sub * STEP
                length = (remaining > STEP).select(fx.Int32(STEP), remaining)
                dst = (remaining > 0).select(row * capacity + offset + sub, end)
                buf_copy_store(indices, dst, (key * steps + sub) * ENCODING + length)
            result = yield [fx.Int32(state[0]) + total]

        count = fx.Int32(result)
        buf_copy_store(counts, (lane == 0).select(row, rows), count)
        # FMHA starts a prefetch before its loop even when the count is zero.
        empty = (lane == 0) & (count == 0)
        buf_copy_store(indices, empty.select(row * capacity, end), fx.Int32(0))

    @flyc.jit
    def launch(
        Mask: fx.Pointer,
        Sizes: fx.Pointer,
        Indices: fx.Pointer,
        Counts: fx.Pointer,
        rows: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(Mask, Sizes, Indices, Counts, rows).launch(
            grid=((rows + 3) // 4, 1, 1), block=(128, 1, 1), stream=stream
        )

    return launch
