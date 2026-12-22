# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The post-attention monokernel's MXFP4 quantize: this rank's attention output as the
A4W4 consumer GEMM of every rank reads it.

The attention output, ``[W * rows, heads_local * 128]`` BF16 with rank p's tokens in rows
``[p * rows, (p + 1) * rows)``, becomes W chunks, chunk p holding rank p's rows. A chunk is
K-half-major (``compile_a4w4_host_4w(a_half_major=True)``) with one plane per head (a
128-wide K half): the codes' planes of ``rows * 64`` bytes, and the scales' of ``rows *
4``. So chunk p is slice ``rank`` of rank p's A, one contiguous copy for the codes and one
for the scales. Chunk p (p != rank) goes to the source buffer at ``p * chunk`` (``p *
chunk_scale`` for the scales), which the send copies to rank p; this rank's own chunk goes
straight to its slice of the receive buffer. Every code and scale is the one AITER's MXFP4
quantize gives for its row (``get_hip_quant(QuantType.per_1x32)``), as a 32-value group
lies within one head.

A wave quantizes four rows of one head: lane ``l`` row ``l // 16``'s columns ``8 (l % 16)
.. + 7``, so a group is a lane quad (``mxfp4_a_store.mxfp4_quad``). A block's 16 rows lie
in one chunk, as ``rows`` is a multiple of 256.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx

from .kernels_common import per_device_cache
from .mxfp4_a_store import mxfp4_quad
from .tensor_shim import buf_copy_load, buf_copy_store, ptr_buf_tensor

WAVES = 4
ROWS_PER_WAVE = 4
HEAD = 128  # a head's channels: one K half of the consumer
PLANE_ROW_WORDS = HEAD // 2 // 4  # a row's codes of one head, in 4-byte words
SCALE_PAIR_BYTES = 256  # a plane's scales of 64 rows: one dword per MFMA lane


def mxfp4_chunk_sizes(rows, heads_local):
    """The bytes of one rank's chunk: its codes and its scales."""
    width = heads_local * HEAD
    return rows * width // 2, rows * width // 32


@per_device_cache
def compile_mxfp4_half_major_quant(*, rank, world_size, rows, heads_local):
    """Launcher ``(attention, source_codes, source_scales, recv_codes, recv_scales,
    stream)``: Int64 device addresses of the attention output and of the codes and the
    scales of the source and the receive buffer of the call's parity."""
    if rows <= 0 or rows % 256:
        raise ValueError(f"rows must be a positive multiple of 256, got {rows}")
    if not 0 <= rank < world_size:
        raise ValueError(f"rank {rank} of world_size {world_size}")
    width = heads_local * HEAD
    chunk, chunk_scale = mxfp4_chunk_sizes(rows, heads_local)
    block_rows = WAVES * ROWS_PER_WAVE
    blocks = world_size * rows // block_rows

    @flyc.kernel(
        name=f"post_attention_mxfp4_quant_w{world_size}_r{rank}_m{rows}_h{heads_local}",
        known_block_size=[WAVES * 64, 1, 1],
    )
    def kernel(
        attention: fx.Int64,
        source_codes: fx.Int64,
        source_scales: fx.Int64,
        recv_codes: fx.Int64,
        recv_scales: fx.Int64,
    ):
        lane = fx.thread_idx.x % 64
        wave = fx.thread_idx.x // 64
        head = fx.Int32(fx.block_idx.y)
        first = fx.Int32(fx.block_idx.x) * block_rows
        p = first // rows
        own = p == fx.Int32(rank)
        codes = own.select(
            fx.Int64(recv_codes) + fx.Int64(rank * chunk),
            fx.Int64(source_codes) + fx.Int64(p) * chunk,
        )
        scales = own.select(
            fx.Int64(recv_scales) + fx.Int64(rank * chunk_scale),
            fx.Int64(source_scales) + fx.Int64(p) * chunk_scale,
        )
        x = ptr_buf_tensor(
            attention,
            fx.BFloat16,
            unit_elems=8,
            num_records_bytes=fx.Int64(world_size * rows * width * 2),
        )
        code_words = ptr_buf_tensor(codes, fx.Int32, num_records_bytes=chunk)
        scale_bytes = ptr_buf_tensor(scales, fx.Int8, num_records_bytes=chunk_scale)

        global_row = first + wave * ROWS_PER_WAVE + lane // 16
        row = global_row % rows
        unit = global_row * (width // 8) + head * (HEAD // 8) + lane % 16
        values = buf_copy_load(x, unit, fx.BFloat16, 8).to(fx.Float32)
        e8m0, word = mxfp4_quad([values[k] for k in range(8)])
        code_index = head * (rows * PLANE_ROW_WORDS) + row * PLANE_ROW_WORDS + lane % 16
        buf_copy_store(code_words, code_index, word, fx.Int32)
        block = (lane % 16) // 4  # the group's 32-column block within the head
        s_index = (
            head * (rows * 4)
            + (row // 64) * SCALE_PAIR_BYTES
            + (row % 16 + 16 * block) * 4
            + (row % 32) // 16
            + 2 * ((row % 64) // 32)
        )
        s_index = (lane % 4 == 0).select(s_index, fx.Int32(chunk_scale))
        buf_copy_store(scale_bytes, s_index, fx.Int8(e8m0), fx.Int8)

    @flyc.jit
    def launch(
        attention: fx.Int64,
        source_codes: fx.Int64,
        source_scales: fx.Int64,
        recv_codes: fx.Int64,
        recv_scales: fx.Int64,
        stream: fx.Stream,
    ):
        kernel(attention, source_codes, source_scales, recv_codes, recv_scales).launch(
            grid=(blocks, heads_local, 1), block=(WAVES * 64, 1, 1), stream=stream
        )

    return launch
