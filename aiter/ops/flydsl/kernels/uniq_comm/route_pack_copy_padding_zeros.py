# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Frozen helpers for the retained receive route+pack configuration.

Only the fixed public route_pack factory selects these helpers.
Function bodies retain the validated constexpr branches, memory
completion waits and publication protocol.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from aiter.ops.flydsl.kernels.tensor_shim import (
    buf_copy_store as store, ptr_buf_tensor as view,
)
from .route_pack_barriers import compiler_barrier
from .route_pack_output_scale_vectors import store_wave_scales


@flyc.jit
def fill_padding_stage(output: fx.Pointer, output_scales: fx.Pointer,
                         unused_staging: fx.Pointer, destination: fx.Int32,
                         hidden: fx.Constexpr[int], rows: fx.Constexpr[int],
                         threads: fx.Constexpr[int], pad: fx.Constexpr[int],
                         output_cpol: fx.Constexpr[int],
                         gvs_group: fx.Constexpr[int] = 0):
    tid, dest = fx.Uint32(fx.thread_idx.x), fx.Uint32(destination)
    vectors = hidden // 32
    out = view(output, fx.Int32, unit_elems=4, unit_stride=1)
    zero = fx.Vector.filled(4, 0, fx.Int32)
    for part in range_constexpr(rows * vectors // threads):
        word = (dest * vectors + part * threads + tid) * 4
        store(out, word, zero, fx.Int32, 4, cache_modifier=output_cpol)
        compiler_barrier()
    store_wave_scales(output_scales, unused_staging, destination, rows,
                      hidden, threads, pad, output_cpol, True)
