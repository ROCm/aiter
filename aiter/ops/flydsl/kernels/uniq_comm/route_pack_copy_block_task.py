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
from .route_pack_copy_blocks import copy_blocks


@flyc.jit
def block_step(payload: fx.Pointer, scales: fx.Pointer,
               output: fx.Pointer, output_scales: fx.Pointer,
               staging: fx.Pointer, sources: fx.Pointer,
               destination: fx.Int32, live_rows: fx.Int32, item: fx.Int32,
               hidden: fx.Constexpr[int], receive_rows: fx.Constexpr[int],
               rows: fx.Constexpr[int], threads: fx.Constexpr[int],
               pad: fx.Constexpr[int], group: fx.Constexpr[int],
               input_mode: fx.Constexpr[str], input_cpol: fx.Constexpr[int],
               output_cpol: fx.Constexpr[int], lds_only: fx.Constexpr[bool],
               scale_async: fx.Constexpr[bool], compact_scales: fx.Constexpr[bool],
               vector_scales: fx.Constexpr[bool], output_fence: fx.Constexpr[bool],
               stages: fx.Constexpr[int], unsigned: fx.Constexpr[bool],
               source_reuse: fx.Constexpr[bool], register_scales: fx.Constexpr[bool],
               bounded_gather_rows: fx.Constexpr[int], register_scale_warps: fx.Constexpr[int],
               output_banks: fx.Constexpr[int] = 1,
               output_bank_address: fx.Constexpr[bool] = False,
               q_then_s_input: fx.Constexpr[bool] = False):
    copy_blocks(payload, scales, output, output_scales, staging, sources + item * rows,
        destination + item * rows, live_rows - item * rows, hidden, receive_rows,
        rows, threads, pad, group, input_mode, input_cpol, output_cpol,
        lds_only, scale_async, compact_scales, vector_scales, output_fence,
        unsigned, source_reuse, fx.Int32(item + 1 == stages), register_scales,
        bounded_gather_rows, register_scale_warps, output_banks, output_bank_address, q_then_s_input)


@flyc.jit
def copy_block_task(payload: fx.Pointer, scales: fx.Pointer,
                    output: fx.Pointer, output_scales: fx.Pointer,
                    staging: fx.Pointer, sources: fx.Pointer,
                    destination: fx.Int32, live_rows: fx.Int32,
                    hidden: fx.Constexpr[int], receive_rows: fx.Constexpr[int],
                    rows: fx.Constexpr[int], threads: fx.Constexpr[int],
                    pad: fx.Constexpr[int], batch: fx.Constexpr[int],
                    group: fx.Constexpr[int], input_mode: fx.Constexpr[str],
                    input_cpol: fx.Constexpr[int], output_cpol: fx.Constexpr[int],
                    lds_only: fx.Constexpr[bool], scale_async: fx.Constexpr[bool],
                    compact_scales: fx.Constexpr[bool], vector_scales: fx.Constexpr[bool],
                    output_fence: fx.Constexpr[bool], unroll: fx.Constexpr[bool],
                    unsigned: fx.Constexpr[bool], source_reuse: fx.Constexpr[bool],
                    register_scales: fx.Constexpr[bool],
                    bounded_gather_rows: fx.Constexpr[int],
                    register_scale_warps: fx.Constexpr[int],
                    output_banks: fx.Constexpr[int] = 1,
                    output_bank_address: fx.Constexpr[bool] = False,
                    q_then_s_input: fx.Constexpr[bool] = False):
    stages = batch * 16 // rows
    if const_expr(unroll):
        for item in range_constexpr(stages):
            block_step(payload, scales, output, output_scales, staging, sources,
                destination, live_rows, fx.Int32(item), hidden, receive_rows, rows,
                threads, pad, group, input_mode, input_cpol, output_cpol, lds_only,
                scale_async, compact_scales, vector_scales, output_fence, stages,
                unsigned, source_reuse, register_scales, bounded_gather_rows, register_scale_warps,
                output_banks, output_bank_address, q_then_s_input)
    else:
        for item in range(fx.Int32(stages)):
            block_step(payload, scales, output, output_scales, staging, sources,
                destination, live_rows, item, hidden, receive_rows, rows,
                threads, pad, group, input_mode, input_cpol, output_cpol, lds_only,
                scale_async, compact_scales, vector_scales, output_fence, stages,
                unsigned, source_reuse, register_scales, bounded_gather_rows, register_scale_warps,
                output_banks, output_bank_address, q_then_s_input)
