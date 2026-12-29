# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The post-attention monokernel's INT8 quantize, in two kernels around an exchange.

The INT8 GEMM takes one scale per row of its A (``int8_rows``), from the row's largest
magnitude over all K. After attention a token's row is spread over the ranks, each holding
its own heads of it, so no rank can quantize its part alone, as it can in the MX formats,
whose scales cover 32 values of one head. Instead:

1. ``compile_row_maxima``: the largest magnitude of each row over this rank's heads, for
   every rank's tokens. The send gives every peer all of them.
2. ``compile_row_quantize``: waits on the device for every peer's maxima, and quantizes
   this rank's heads with the rows' scales over all ranks. As every rank reduces the same
   maxima, all quantize a row with the same scale, and the row's owner has it without
   receiving it.

The maxima of BF16 values are exact, so codes and scales are the ones the per-row quantize
of the output all-to-all's result gives.

The attention output is ``[W * rows, heads_local * 128]`` BF16 with rank p's tokens in rows
``[p * rows, (p + 1) * rows)``. A wave takes four rows: lane ``l`` row ``l // 16``'s
columns ``8 (l % 16) .. + 7`` of each head. A block's 16 rows are of one rank's tokens, as
``rows`` is a multiple of 256.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import range_constexpr

from .communication_ops_utils import _wait_all_slices
from .int8_rows import abs_max, lanes_max, pack_int8x8, row_scale
from .kernels_common import per_device_cache
from .tensor_shim import buf_copy_load, buf_copy_store, ptr_buf_tensor

WAVES = 4
ROWS_PER_WAVE = 4
BLOCK_ROWS = WAVES * ROWS_PER_WAVE
HEAD = 128
# The quantize's workgroups each wait for the flags once and then take blocks in turn, so
# the wait costs its few loads once per workgroup and not once per block.
WORKGROUPS_PER_CU = 4


def _check(world_size, rows, heads_local):
    if rows <= 0 or rows % 256:
        raise ValueError(f"rows must be a positive multiple of 256, got {rows}")
    if world_size < 2 or heads_local <= 0:
        raise ValueError(f"world_size {world_size}, heads_local {heads_local}")


def _attention_rows(attention, total_rows, heads_local, lane):
    """``load(row)``: the lane's 8 FP32 values of each head of a row."""
    units = heads_local * (HEAD // 8)
    x = ptr_buf_tensor(
        attention,
        fx.BFloat16,
        unit_elems=8,
        num_records_bytes=fx.Int64(total_rows) * (heads_local * HEAD * 2),
    )

    def load(row):
        loaded = [
            buf_copy_load(x, row * units + h * 16 + lane % 16, fx.BFloat16, 8)
            for h in range(heads_local)
        ]
        return [values.to(fx.Float32) for values in loaded]

    return load


@per_device_cache
def compile_row_maxima(*, world_size, rows, heads_local):
    """Launcher ``(attention, maxima, stream)``: FP32 ``maxima`` ``[W * rows]``, each row's
    largest magnitude over this rank's heads. Both are Int64 device addresses."""
    _check(world_size, rows, heads_local)
    total = world_size * rows

    @flyc.kernel(
        name=f"post_attention_row_maxima_m{total}_h{heads_local}",
        known_block_size=[WAVES * 64, 1, 1],
    )
    def kernel(attention: fx.Int64, maxima: fx.Int64):
        lane = fx.thread_idx.x % 64
        wave = fx.thread_idx.x // 64
        row = fx.Int32(fx.block_idx.x) * BLOCK_ROWS + wave * ROWS_PER_WAVE + lane // 16
        amax = fx.Float32(0.0)
        for values in _attention_rows(attention, total, heads_local, lane)(row):
            amax = abs_max(amax, values)
        amax = lanes_max(amax, 16)
        out = ptr_buf_tensor(maxima, fx.Float32, num_records_bytes=total * 4)
        index = (lane % 16 == 0).select(row, fx.Int32(total))
        buf_copy_store(out, index, amax, fx.Float32)

    @flyc.jit
    def launch(attention: fx.Int64, maxima: fx.Int64, stream: fx.Stream):
        kernel(attention, maxima).launch(
            grid=(total // BLOCK_ROWS, 1, 1), block=(WAVES * 64, 1, 1), stream=stream
        )

    return launch


@per_device_cache
def compile_row_quantize(
    *, rank, world_size, rows, heads_local, num_cu, spin_timeout_iters=0
):
    """Launcher ``(attention, maxima, flags, target, source, recv, scales, stream)``, every
    argument but ``target`` (Int32) and ``stream`` an Int64 device address.

    ``maxima``: every rank's row maxima, FP32 ``[W, W * rows]``. ``flags``: one Int32 per
    rank, which reaches ``target`` once that rank's maxima have landed. Chunk p, this
    rank's heads of rank p's tokens, INT8 ``[rows, heads_local * 128]``, goes to ``source``
    at ``p * chunk``, which the send copies to rank p; this rank's own goes straight to
    ``recv`` at ``rank * chunk``, its slice of the consumer GEMM's A. ``scales``: FP32
    ``[rows]``, the row scales of this rank's tokens.
    """
    _check(world_size, rows, heads_local)
    width = heads_local * HEAD
    chunk = rows * width
    total = world_size * rows
    blocks = total // BLOCK_ROWS
    grid = min(blocks, num_cu * WORKGROUPS_PER_CU)

    @flyc.kernel(
        name=f"post_attention_row_quantize_w{world_size}_r{rank}_m{rows}_h{heads_local}"
        + (f"_to{spin_timeout_iters}" if spin_timeout_iters else ""),
        known_block_size=[WAVES * 64, 1, 1],
    )
    def kernel(
        attention: fx.Int64,
        maxima: fx.Int64,
        flags: fx.Int64,
        target: fx.Int32,
        source: fx.Int64,
        recv: fx.Int64,
        scales: fx.Int64,
    ):
        lane = fx.thread_idx.x % 64
        wave = fx.thread_idx.x // 64
        _wait_all_slices(
            world_size, rank, flags, target, fx.Int32(wave), spin_timeout_iters
        )
        load = _attention_rows(attention, total, heads_local, lane)
        every = ptr_buf_tensor(
            maxima, fx.Float32, num_records_bytes=world_size * total * 4
        )
        row_scales = ptr_buf_tensor(scales, fx.Float32, num_records_bytes=rows * 4)
        for block in range(fx.Int32(fx.block_idx.x), fx.Int32(blocks), fx.Int32(grid)):
            first = fx.Int32(block) * BLOCK_ROWS
            p = first // rows
            own = p == fx.Int32(rank)
            row = first + wave * ROWS_PER_WAVE + lane // 16
            heads = load(row)
            amax = fx.Float32(0.0)
            for c in range_constexpr(world_size):
                amax = fx.max(amax, buf_copy_load(every, c * total + row, fx.Float32))
            scale, factor = row_scale(amax)
            codes = ptr_buf_tensor(
                own.select(
                    fx.Int64(recv) + fx.Int64(rank * chunk),
                    fx.Int64(source) + fx.Int64(p) * chunk,
                ),
                fx.Int32,
                unit_elems=2,
                num_records_bytes=chunk,
            )
            local = row % rows
            for h in range_constexpr(heads_local):
                unit = local * (width // 8) + h * 16 + lane % 16
                buf_copy_store(codes, unit, pack_int8x8(heads[h], factor), fx.Int32, 2)
            index = (own & (lane % 16 == 0)).select(local, fx.Int32(rows))
            buf_copy_store(row_scales, index, scale, fx.Float32)

    @flyc.jit
    def launch(
        attention: fx.Int64,
        maxima: fx.Int64,
        flags: fx.Int64,
        target: fx.Int32,
        source: fx.Int64,
        recv: fx.Int64,
        scales: fx.Int64,
        stream: fx.Stream,
    ):
        kernel(attention, maxima, flags, target, source, recv, scales).launch(
            grid=(grid, 1, 1), block=(WAVES * 64, 1, 1), stream=stream
        )

    return launch
