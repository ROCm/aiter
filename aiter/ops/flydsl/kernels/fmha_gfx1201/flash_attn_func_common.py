# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Shared representation-independent helpers for gfx1201 flash attention."""

import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr


def kv_load_schedule(block_size, head_dim, block_n, vec_width):
    """Return cooperative-load geometry derived only from static tile sizes."""
    threads_per_row = head_dim // vec_width
    total_chunks = block_n * threads_per_row
    num_batches = (total_chunks + block_size - 1) // block_size
    needs_guard = num_batches * block_size != total_chunks
    return threads_per_row, num_batches, needs_guard


def flatten_scores(s_accs, *, num_s_accs):
    """Flatten WMMA score fragments in their logical column order."""
    scores = []
    for acc in range_constexpr(num_s_accs):
        for row in range_constexpr(8):
            scores.append(fx.Vector(s_accs[acc])[row])
    return scores


def mask_scores(
    scores,
    kv_block_start,
    klane,
    q_row_i32,
    seq_len_real,
    c_neg_inf,
    *,
    num_s_accs,
    causal,
):
    """Apply causal or real-sequence tail masking to flattened scores."""
    kv_start_i32 = fx.Int32(kv_block_start)
    klane_off_i32 = fx.Int32(klane) * 8
    if const_expr(not causal):
        remaining = fx.Int32(seq_len_real) - kv_start_i32 - klane_off_i32
    masked = []
    for acc in range_constexpr(num_s_accs):
        for row in range_constexpr(8):
            idx = acc * 8 + row
            # Each accumulator covers eight columns in a 16-column WMMA half.
            offset = acc * 16 + row
            if const_expr(causal):
                pred = kv_start_i32 + offset + klane_off_i32 > q_row_i32
            else:
                pred = remaining <= offset
            masked.append(pred.select(c_neg_inf, scores[idx]))
    return masked
