# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The complete Engram snapshot/cursor/compression/row-hash GPU boundary."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr, arith


@flyc.jit
def _lookback(
    compressed: fx.Pointer,
    input_ids: fx.Pointer,
    lookup: fx.Pointer,
    dead_mask: fx.Pointer,
    history: fx.Pointer,
    token: fx.Int32,
    local: fx.Int32,
    row: fx.Int32,
    live: fx.Int32,
    shift: fx.Constexpr[int],
    history_stride: fx.Int32,
    NGRAM: fx.Constexpr[int],
    COMPRESS: fx.Constexpr[bool],
    HAS_MASK: fx.Constexpr[bool],
):
    source = fx.Int64(-1)
    if live != 0:
        back = local - shift
        if back >= 0:
            if const_expr(COMPRESS):
                raw = fx.Int32(input_ids[token - shift])
                source = fx.Int64(lookup[raw])
                if const_expr(HAS_MASK):
                    if dead_mask[token - shift] != 0:
                        source = fx.Int64(-1)
            else:
                source = fx.Int64(compressed[token - shift])
        else:
            source = fx.Int64(history[row * history_stride + NGRAM - 1 + back])
    return source


@flyc.jit
def _fold32_remainder(value: fx.Int64, size: fx.Int64):
    # In this exact domain, 2**32 == 268 * size + factor, 0 <= factor < size.
    # Five folds cover even an unsigned 64-bit input. The signed non-negative
    # domain is smaller. The final bound is below 2**32 + size, so one size
    # subtraction is sufficient before the unsigned 32-bit remainder.
    result = fx.Int64(0)
    if (value >= 0) & (size >= 15966422) & (size <= 16025997):
        divisor = fx.Uint64(size)
        factor = fx.Uint64(4294967296) - divisor * 268
        reduced = fx.Uint64(value)
        for digit in range_constexpr(5):
            low = fx.Uint64(fx.Uint32(reduced))
            high = fx.Uint64(fx.Uint32(reduced >> 32))
            reduced = low + high * factor
        reduced = fx.Uint64(arith.select(
            reduced >= fx.Uint64(4294967296), reduced - divisor, reduced,
        ))
        result = fx.Int64(fx.Uint32(reduced) % fx.Uint32(size))
    else:
        # All other signed values and divisor sizes retain the original rule.
        result = value % size
    return result


@flyc.kernel
def engram_snapshot_kernel(
    compressed: fx.Pointer,
    input_ids: fx.Pointer,
    lookup: fx.Pointer,
    dead_mask: fx.Pointer,
    batch_ids: fx.Pointer,
    cu_seqlens: fx.Pointer,
    history: fx.Pointer,
    history_index: fx.Pointer,
    out: fx.Pointer,
    tokens: fx.Int32,
    padded_tokens: fx.Int32,
    history_stride: fx.Int32,
    cursor_positions: fx.Pointer,
    cursor_out: fx.Pointer,
    cursor_slot_stride: fx.Int32,
    cursor_row_stride: fx.Int32,
    live_count: fx.Pointer,
    multipliers: fx.Pointer,
    head_sizes: fx.Pointer,
    head_offsets: fx.Pointer,
    row_ids: fx.Pointer,
    multiplier_stride: fx.Int32,
    head_stride: fx.Int32,
    row_layer_stride: fx.Int32,
    row_token_stride: fx.Int32,
    NGRAM: fx.Constexpr[int],
    BLOCK: fx.Constexpr[int],
    STAGE_CURSOR: fx.Constexpr[bool],
    COUNTED: fx.Constexpr[bool],
    COMPRESS: fx.Constexpr[bool],
    HAS_MASK: fx.Constexpr[bool],
    LAYERS: fx.Constexpr[int],
    PAD: fx.Constexpr[int],
    NHEADS: fx.Constexpr[int],
    BLOCK_H: fx.Constexpr[int],
):
    """Keep main's 25 ordered runtime fields and ten specialization fields.

    A hashed program maps each token to BLOCK_H contiguous lanes. Head zero
    of layer zero writes the snapshot/cursor/compressed outputs; every live
    head hashes all lookbacks for its layer. Compression reads raw ids for
    each lookback, never another workgroup's newly written compressed output.
    """
    tid = fx.thread_idx.x
    layer = fx.block_idx.y
    if const_expr(LAYERS > 0):
        if const_expr(BLOCK_H % 4 == 0 and BLOCK % 8 == 0):
            group = tid // 32
            token_lane = (
                (group // (BLOCK_H // 4)) * 8
                + (tid % 32) // 4
            )
            head = (
                (group % (BLOCK_H // 4)) * 4
                + tid % 4
            )
        else:
            token_lane = tid // BLOCK_H
            head = tid % BLOCK_H
    else:
        token_lane = tid
        head = fx.Int32(0)
    token = fx.block_idx.x * BLOCK + token_lane
    count = tokens
    if const_expr(COUNTED):
        count = fx.Int32(live_count[0])
    live = fx.Int32(0)
    batch = fx.Int32(0)
    local = fx.Int32(0)
    row = fx.Int32(0)
    if token < count:
        live = fx.Int32(1)
        batch = fx.Int32(batch_ids[token])
        local = token - fx.Int32(cu_seqlens[batch])
        row = fx.Int32(history_index[batch])

    if (layer == 0) & (head == 0):
        if const_expr(COMPRESS):
            if live != 0:
                own = _lookback(
                    compressed, input_ids, lookup, dead_mask, history,
                    token, local, row, live, 0, history_stride,
                    NGRAM, COMPRESS, HAS_MASK,
                )
                compressed[token] = fx.Int32(own)
        if const_expr(STAGE_CURSOR):
            if live != 0:
                position = fx.Int64(cursor_positions[token - local])
                cursor_out[batch * cursor_slot_stride + local * cursor_row_stride] = (
                    position + fx.Int64(local) + 1
                )

    rolling = fx.Int64(0)
    blocked = fx.Int32(0)
    for shift in range_constexpr(NGRAM):
        source = _lookback(
            compressed, input_ids, lookup, dead_mask, history,
            token, local, row, live, shift, history_stride,
            NGRAM, COMPRESS, HAS_MASK,
        )
        if (layer == 0) & (head == 0):
            if token < padded_tokens:
                snapshot_value = fx.Int64(-2)
                if live != 0:
                    snapshot_value = source
                out[token * NGRAM + shift] = snapshot_value
            if const_expr(STAGE_CURSOR and shift < NGRAM - 1):
                if live != 0:
                    cursor_out[
                        batch * cursor_slot_stride + local * cursor_row_stride
                        + NGRAM - 1 - shift
                    ] = source
        if const_expr(LAYERS > 0):
            if (source == -1) | (blocked != 0):
                blocked = fx.Int32(1)
            value = source
            if blocked != 0:
                value = fx.Int64(PAD)
            multiplier = fx.Int64(multipliers[layer * multiplier_stride + shift])
            rolling = rolling ^ (value * multiplier)
            if const_expr(shift > 0):
                if (head < NHEADS) & (token < padded_tokens):
                    column = (shift - 1) * NHEADS + head
                    result = fx.Int64(-1)
                    if live != 0:
                        size = fx.Int64(head_sizes[layer * head_stride + column])
                        offset = fx.Int64(head_offsets[layer * head_stride + column])
                        result = _fold32_remainder(rolling, size) + offset
                    row_ids[
                        layer * row_layer_stride + token * row_token_stride + column
                    ] = result


def build_engram_snapshot(constants):
    """Build one specialization with the same ordered device argument list."""
    (ngram, block, stage_cursor, counted, compress, has_mask,
     layers, pad, nheads, block_h) = constants
    threads = block * block_h if layers else block
    if not 0 < threads <= 1024:
        raise ValueError("Invalid Engram snapshot thread geometry")

    @flyc.jit
    def launch(
        compressed: fx.Pointer,
        input_ids: fx.Pointer,
        lookup: fx.Pointer,
        dead_mask: fx.Pointer,
        batch_ids: fx.Pointer,
        cu_seqlens: fx.Pointer,
        history: fx.Pointer,
        history_index: fx.Pointer,
        out: fx.Pointer,
        tokens: fx.Int32,
        padded_tokens: fx.Int32,
        history_stride: fx.Int32,
        cursor_positions: fx.Pointer,
        cursor_out: fx.Pointer,
        cursor_slot_stride: fx.Int32,
        cursor_row_stride: fx.Int32,
        live_count: fx.Pointer,
        multipliers: fx.Pointer,
        head_sizes: fx.Pointer,
        head_offsets: fx.Pointer,
        row_ids: fx.Pointer,
        multiplier_stride: fx.Int32,
        head_stride: fx.Int32,
        row_layer_stride: fx.Int32,
        row_token_stride: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        engram_snapshot_kernel(
            compressed, input_ids, lookup, dead_mask, batch_ids, cu_seqlens,
            history, history_index, out, tokens, padded_tokens, history_stride,
            cursor_positions, cursor_out, cursor_slot_stride, cursor_row_stride,
            live_count, multipliers, head_sizes, head_offsets, row_ids,
            multiplier_stride, head_stride, row_layer_stride, row_token_stride,
            ngram, block, stage_cursor, counted, compress, has_mask,
            layers, pad, nheads, block_h,
        ).launch(
            grid=((padded_tokens + block - 1) // block, max(layers, 1)),
            block=(threads,), stream=stream,
        )

    return launch
