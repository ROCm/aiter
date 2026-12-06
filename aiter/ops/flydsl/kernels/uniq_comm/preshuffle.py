# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Receive-row gather with uniform descriptors and varying buffer offsets."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr

from aiter.ops.flydsl.kernels.tensor_shim import (
    buf_copy_load as load,
    buf_copy_store as store,
    buf_scalar_load,
    ptr_buf_tensor as view,
)


def build_flat_preshuffle(*, hidden, capacity, experts=64, scale_rep=8,
                         identity=False, workers=0):
    """Gather FP4 into the frozen GEMM's M16 payload and M16K4 scales.

    The source row varies across lanes. Keeping it in a descriptor base would
    serialize a wave into a descriptor waterfall. All resources here have a
    uniform base; lane-dependent row indices only enter the 32-bit offset.
    Both input and output payloads are below 4 GiB for the supported profile.
    """
    if hidden % 256 or capacity % (16 * scale_rep):
        raise ValueError("flat preshuffle requires K256 and M128 alignment")
    payload_vectors = hidden // 32
    payload_dwords = hidden // 8
    scale_dwords = hidden // 128
    blocks = capacity // 16 if not workers else workers

    @flyc.kernel(name="uniq_shared_preshuffle_flat" if identity else "uniq_input_preshuffle_flat",
                 known_block_size=(128, 1, 1))
    def kernel(payload: fx.Pointer, scales: fx.Pointer, output: fx.Pointer,
               output_scales: fx.Pointer, inverse: fx.Pointer, ends: fx.Pointer):
        tid = fx.thread_idx.x
        live = fx.Int32(capacity)
        if const_expr(not identity):
            live = fx.Int32(buf_scalar_load(view(ends), experts - 1))
        qb = view(payload, fx.Int32, unit_elems=4, unit_stride=1)
        sb = view(scales)
        ob = view(output, fx.Int32, unit_elems=4, unit_stride=1)
        os = view(output_scales)
        inv = view(inverse)
        step = workers if workers else capacity // 16
        for tile in range(fx.block_idx.x, (live + 15) // 16, step):
            row = tile * 16 + tid % 16
            source = fx.Int32(row)
            if const_expr(not identity):
                source = fx.Int32(load(inv, row))
            safe_source = fx.max(source, 0)
            payload_row = safe_source * payload_dwords
            scale_row = safe_source * scale_dwords
            for chunk in range_constexpr((payload_vectors * 16 + 127) // 128):
                vector = chunk * 128 + tid
                if vector < payload_vectors * 16:
                    value = load(qb, payload_row + (vector // 16) * 4, fx.Int32, 4)
                    value = (source >= 0).select(value, fx.Vector.filled(4, 0, fx.Int32))
                    store(ob, (tile * payload_vectors * 16 + vector) * 4,
                          value, fx.Int32, 4)
            # Scale storage groups eight M16 tiles; rows in a tile are the
            # innermost coordinate, matching quant_wmma_rep=8 in the GEMMs.
            group = row // (16 * scale_rep)
            within = row % (16 * scale_rep)
            scale_base = group * scale_dwords * (16 * scale_rep) + within
            for chunk in range_constexpr((scale_dwords * 16 + 127) // 128):
                vector = chunk * 128 + tid
                if vector < scale_dwords * 16:
                    k128 = vector // 16
                    value = load(sb, scale_row + k128)
                    value = (source >= 0).select(value, fx.Int32(0x7F7F7F7F))
                    store(os, scale_base + k128 * (16 * scale_rep), value)

    @flyc.jit
    def run(payload: fx.Pointer, scales: fx.Pointer, output: fx.Pointer,
            output_scales: fx.Pointer, inverse: fx.Pointer, ends: fx.Pointer,
            stream: fx.Stream):
        kernel(payload, scales, output, output_scales, inverse, ends).launch(
            grid=(blocks,), block=(128,), stream=stream)

    return run
