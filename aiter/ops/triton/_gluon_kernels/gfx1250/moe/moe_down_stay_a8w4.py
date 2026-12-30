# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Down projection of the experts for large prefill steps (gfx1250): 256 workgroups take tile
after tile and load the next tile while they compute the present one. Tiles, weight layout and
results are those of `_moe_gemm_a8w4_prefill`."""

import triton.experimental.gluon.language as gl
from triton.experimental import gluon
from triton.experimental.gluon.language.amd.gfx1250 import async_copy

from aiter.ops.triton._gluon_kernels.gfx1250.moe.moe_op_gemm_a8w4 import (
    _by_input_weights,
    _scales_landed,
    _uniform,
)

mover = gl.amd.gfx1250.tdm


@gluon.jit
def _nothing(x):
    return gl.inline_asm_elementwise("v_mov_b32_e32 $0, 0", "=v,s", [x], dtype=gl.int32, is_pure=False, pack=1)


@gluon.jit
def _claim(counters, num_warps: gl.constexpr):
    each: gl.constexpr = gl.BlockedLayout([1], [32], [num_warps], [0])
    lane = gl.arange(0, 32 * num_warps, layout=each)
    one = gl.full((32 * num_warps,), 1, gl.int32, layout=each)
    return gl.atomic_add(counters, one, mask=lane == 0, sem="relaxed", scope="gpu")


@gluon.jit
def _entry(Tiles, number, tiles_most, num_warps: gl.constexpr):
    each: gl.constexpr = gl.BlockedLayout([1], [32], [num_warps], [0])
    lane = gl.arange(0, 32 * num_warps, layout=each)
    return gl.amd.gfx1250.buffer_load(Tiles, number // 8, mask=(lane == 0) & (number >= 0) & (number // 8 < tiles_most))


@gluon.jit
def _shared_word(word, num_warps: gl.constexpr):
    each: gl.constexpr = gl.BlockedLayout([1], [32], [num_warps], [0])
    return _uniform(gl.max(word.slice(0, 1).load(layout=each), axis=0))


@gluon.jit
def _record(words, tables, slot, half, EXPERTS: gl.constexpr, BLOCK_M: gl.constexpr, num_warps: gl.constexpr):
    number = _shared_word(words.index(slot * 2), num_warps)
    entry = _shared_word(words.index(slot * 2 + 1), num_warps)
    going = (number >= 0) & (number // 8 < _shared_word(tables.index(EXPERTS), num_warps)) & (entry != -1)
    expt, row, rows, slice_n = 0, 0, 1, 0
    if going:
        expt = entry & 0xFFFF
        before = (entry >> 16) * BLOCK_M
        rows = _shared_word(tables.index(expt), num_warps) - before
        row = _shared_word(tables.index(expt + 32 * num_warps), num_warps) + before
        slice_n = half * 8 + number % 8
    return going, expt, row, rows, slice_n


@gluon.jit
def _ask(
    X, XScale, W, WScale, expt, row, rows, slice_n, step, on, x_to, xs_to, w_to, ws_to,
    K: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    X_LAYOUT: gl.constexpr,
    W_LAYOUT: gl.constexpr,
    WS_LAYOUT: gl.constexpr,
    XS_LOAD: gl.constexpr,
):
    SCALES: gl.constexpr = BLOCK_K // 32
    x_desc = mover.make_tensor_descriptor(
        base=X + row.to(gl.int64) * K + step * BLOCK_K,
        shape=(rows, BLOCK_K),
        strides=(K, 1),
        block_shape=(BLOCK_M, BLOCK_K),
        layout=X_LAYOUT,
    )
    k = step * BLOCK_K
    die = slice_n // 8 ^ k // 256 ^ k // 2048 ^ slice_n // 4 % 2 ^ expt // 4
    w_desc = mover.make_tensor_descriptor(
        base=W + expt.to(gl.int64) * 16777216 + (slice_n % 8 * 2097152 + k // 64 * 32768 + die % 2 * 16384),
        shape=(BLOCK_K // 64, 64, BLOCK_N // 2),
        strides=(32768, 256, 1),
        block_shape=(BLOCK_K // 64, 64, BLOCK_N // 2),
        layout=W_LAYOUT,
    )
    ws_desc = mover.make_tensor_descriptor(
        base=WScale + expt.to(gl.int64) * (256 * K) + (slice_n * (K * 16) + k * 16),
        shape=(BLOCK_K // 256, BLOCK_N * 8),
        strides=(BLOCK_N * 8, 1),
        block_shape=(BLOCK_K // 256, BLOCK_N * 8),
        layout=WS_LAYOUT,
    )
    mover.async_load(x_desc, None, x_to, pred=on)
    mover.async_load(w_desc, None, w_to, pred=on)
    mover.async_load(ws_desc, None, ws_to, pred=on)
    at = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, XS_LOAD))
    at = row + gl.minimum(at, rows - 1)
    column = gl.arange(0, SCALES, layout=gl.SliceLayout(0, XS_LOAD))
    ptr = XScale + at.to(gl.int64)[:, None] * (K // 32) + (step * SCALES + column)[None, :]
    ptr = gl.max_contiguous(gl.multiple_of(ptr, (1, SCALES)), (1, SCALES))
    async_copy.global_to_shared(xs_to, ptr)


@gluon.jit
def _landed(open_steps: gl.constexpr, any_scalar):
    _scales_landed(open_steps, any_scalar)
    mover.async_wait(open_steps * 3)


@gluon.jit
def _results(
    acc,
    Y,
    row,
    rows,
    slice_n,
    y_buffer,
    N: gl.constexpr,
    HIGH: gl.constexpr,
    PIECE: gl.constexpr,
    BLOCK_N: gl.constexpr,
):
    OUT: gl.constexpr = gl.BlockedLayout([1, 8], [1, 32], [gl.num_warps(), 1], [1, 0])
    in_m = gl.arange(0, PIECE, layout=gl.SliceLayout(1, OUT))
    in_n = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, OUT))
    to = Y + row.to(gl.int64) * N + slice_n * BLOCK_N
    in_m += gl.inline_asm_elementwise("v_mov_b32_e32 $0, 0", "=v,s", [rows], dtype=gl.int32, is_pure=False, pack=1)
    offs = in_m[:, None] * N + in_n[None, :]
    for i in gl.static_range(HIGH // PIECE):
        part = gl.amd.slice(acc, [PIECE, BLOCK_N], [i * PIECE, 0])
        y_buffer.store(part.to(gl.bfloat16))
        gl.amd.gfx1250.buffer_store(
            y_buffer.load(layout=OUT),
            to + i * PIECE * N,
            offs,
            mask=(in_m + i * PIECE < rows)[:, None] & (in_n < BLOCK_N)[None, :],
        )


@gluon.jit
def _read(
    x_buffer, xs_buffer, w_buffer, ws_buffer, place,
    HIGH: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    DOT_LAYOUT_X: gl.constexpr,
    DOT_LAYOUT_X_SCALES: gl.constexpr,
    DOT_LAYOUT_W: gl.constexpr,
    DOT_LAYOUT_W_SCALES: gl.constexpr,
):
    x = x_buffer.index(place).slice(0, HIGH).load(layout=DOT_LAYOUT_X)
    w, ws = _by_input_weights(
        w_buffer.index(place), ws_buffer.index(place), BLOCK_N, BLOCK_K, DOT_LAYOUT_W, DOT_LAYOUT_W_SCALES
    )
    xs = xs_buffer.index(place).slice(0, HIGH).load(layout=DOT_LAYOUT_X_SCALES)
    return x, xs, w, ws


@gluon.jit
def _tile(
    Y, X, XScale, W, WScale, Tiles, counters, half, expt, row, rows, slice_n, at,
    x_buffer, xs_buffer, w_buffer, ws_buffer, y_buffer, words, tables,
    HIGH: gl.constexpr,
    N: gl.constexpr,
    K: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    PIECE: gl.constexpr,
    AHEAD: gl.constexpr,
    CLAIM: gl.constexpr,
    EXPERTS: gl.constexpr,
    num_warps: gl.constexpr,
    WMMA_LAYOUT: gl.constexpr,
    DOT_LAYOUT_X: gl.constexpr,
    DOT_LAYOUT_X_SCALES: gl.constexpr,
    DOT_LAYOUT_W: gl.constexpr,
    DOT_LAYOUT_W_SCALES: gl.constexpr,
    X_LAYOUT: gl.constexpr,
    W_LAYOUT: gl.constexpr,
    WS_LAYOUT: gl.constexpr,
    XS_LOAD: gl.constexpr,
):
    STEPS: gl.constexpr = K // BLOCK_K
    EACH: gl.constexpr = gl.BlockedLayout([1], [32], [num_warps], [0])
    slot = at // STEPS % 2
    going = True
    number = gl.full((32 * num_warps,), 0, gl.int32, layout=EACH)
    entry = gl.full((32 * num_warps,), -1, gl.int32, layout=EACH)
    _landed(NUM_BUFFERS - 1, at)
    x, xs, w, ws = _read(
        x_buffer, xs_buffer, w_buffer, ws_buffer, at % NUM_BUFFERS, HIGH, BLOCK_N, BLOCK_K,
        DOT_LAYOUT_X, DOT_LAYOUT_X_SCALES, DOT_LAYOUT_W, DOT_LAYOUT_W_SCALES,
    )
    acc = gl.zeros((HIGH, BLOCK_N), dtype=gl.float32, layout=WMMA_LAYOUT)
    for k in range(STEPS - 1):
        if k == CLAIM:
            number = _claim(counters + half * 64, num_warps)
        if k == CLAIM + 2:
            entry = _entry(Tiles, number, _shared_word(tables.index(EXPERTS), num_warps), num_warps)
        if k == CLAIM + 4:
            words.index((1 - slot) * 2).store(number)
            words.index((1 - slot) * 2 + 1).store(entry)
        if k == STEPS - NUM_BUFFERS:
            going, expt, row, rows, slice_n = _record(words, tables, 1 - slot, half, EXPERTS, BLOCK_M, num_warps)
            if (not AHEAD) or (not going):
                _landed(0, at)
        acc = gl.amd.gfx1250.wmma_scaled(x, xs, "e4m3", w, ws, "e2m1", acc)
        free = (at + k) % NUM_BUFFERS
        if AHEAD or k < STEPS - NUM_BUFFERS:
            _ask(
                X, XScale, W, WScale, expt, row, rows, slice_n, (k + NUM_BUFFERS) % STEPS, going,
                x_buffer.index(free), xs_buffer.index(free), w_buffer.index(free), ws_buffer.index(free),
                K, BLOCK_M, BLOCK_N, BLOCK_K, X_LAYOUT, W_LAYOUT, WS_LAYOUT, XS_LOAD,
            )
        _landed(NUM_BUFFERS - 1, at)
        x, xs, w, ws = _read(
            x_buffer, xs_buffer, w_buffer, ws_buffer, (at + k + 1) % NUM_BUFFERS, HIGH, BLOCK_N, BLOCK_K,
            DOT_LAYOUT_X, DOT_LAYOUT_X_SCALES, DOT_LAYOUT_W, DOT_LAYOUT_W_SCALES,
        )
    acc = gl.amd.gfx1250.wmma_scaled(x, xs, "e4m3", w, ws, "e2m1", acc)
    if AHEAD:
        if going:
            free = (at + STEPS - 1) % NUM_BUFFERS
            _ask(
                X, XScale, W, WScale, expt, row, rows, slice_n, NUM_BUFFERS - 1, True,
                x_buffer.index(free), xs_buffer.index(free), w_buffer.index(free), ws_buffer.index(free),
                K, BLOCK_M, BLOCK_N, BLOCK_K, X_LAYOUT, W_LAYOUT, WS_LAYOUT, XS_LOAD,
            )
    _, _, to_row, to_rows, to_slice = _record(words, tables, slot, half, EXPERTS, BLOCK_M, num_warps)
    _results(acc, Y, to_row, to_rows, to_slice, y_buffer, N, HIGH, PIECE, BLOCK_N)
    if not AHEAD:
        if going:
            for i in gl.static_range(NUM_BUFFERS):
                free = (at + STEPS + i) % NUM_BUFFERS
                _ask(
                    X, XScale, W, WScale, expt, row, rows, slice_n, i, True,
                    x_buffer.index(free), xs_buffer.index(free), w_buffer.index(free), ws_buffer.index(free),
                    K, BLOCK_M, BLOCK_N, BLOCK_K, X_LAYOUT, W_LAYOUT, WS_LAYOUT, XS_LOAD,
                )
    return going, expt, row, rows, slice_n, at + STEPS


@gluon.jit(do_not_specialize=["tiles_most", "first_chiplet"])
def moe_down_stay(
    Y,
    X,
    XScale,
    W,
    WScale,
    Hist,
    Offs,
    Tiles,
    Counters,
    tiles_most,
    first_chiplet,
    N: gl.constexpr,
    K: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    PIECE: gl.constexpr,
    AHEAD: gl.constexpr,
    CLAIM: gl.constexpr,
    GROUPS: gl.constexpr,
    EXPERTS: gl.constexpr,
    HALVES: gl.constexpr,
    num_warps: gl.constexpr,
    WMMA_LAYOUT: gl.constexpr,
    DOT_LAYOUT_X: gl.constexpr,
    DOT_LAYOUT_W: gl.constexpr,
    DOT_LAYOUT_X_SCALES: gl.constexpr,
    DOT_LAYOUT_X_SCALES_HALF: gl.constexpr,
    DOT_LAYOUT_W_SCALES: gl.constexpr,
    SHARED_LAYOUT_X: gl.constexpr,
    SHARED_LAYOUT_X_SCALES: gl.constexpr,
    SHARED_LAYOUT_W_SCALES: gl.constexpr,
    X_SCALES_LOAD_LAYOUT: gl.constexpr,
):
    STEPS: gl.constexpr = K // BLOCK_K
    W_SHAPE: gl.constexpr = [BLOCK_K // 64, 64, BLOCK_N // 2]
    W_LAYOUT: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[BLOCK_N // 2, 16]], W_SHAPE, [2, 1, 0])
    Y_LAYOUT: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[BLOCK_N, 8]], [PIECE, BLOCK_N], [1, 0])
    WORDS: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    gl.static_assert(BLOCK_N == 512 and N == 16 * BLOCK_N and BLOCK_K == 256)
    x_buffer = gl.allocate_shared_memory(X.dtype.element_ty, [NUM_BUFFERS, BLOCK_M, BLOCK_K], SHARED_LAYOUT_X)
    w_buffer = gl.allocate_shared_memory(gl.uint8, [NUM_BUFFERS] + W_SHAPE, W_LAYOUT)
    ws_buffer = gl.allocate_shared_memory(
        gl.uint8, [NUM_BUFFERS, BLOCK_K // 256, BLOCK_N * 8], SHARED_LAYOUT_W_SCALES
    )
    xs_buffer = gl.allocate_shared_memory(
        gl.uint8, [NUM_BUFFERS, BLOCK_M, BLOCK_K // 32], SHARED_LAYOUT_X_SCALES
    )
    y_buffer = gl.allocate_shared_memory(gl.bfloat16, [PIECE, BLOCK_N], Y_LAYOUT)
    words = gl.allocate_shared_memory(gl.int32, [4, 32 * num_warps], WORDS)
    tables = gl.allocate_shared_memory(gl.int32, [64 * num_warps, 1], WORDS)
    table = tables.reinterpret(shape=[2, 32 * num_warps], layout=WORDS)
    EACH: gl.constexpr = gl.BlockedLayout([1], [32], [num_warps], [0])
    e = gl.arange(0, 32 * num_warps, layout=EACH)
    counters = Counters + e
    table.index(0).store(gl.amd.gfx1250.buffer_load(Hist, e, mask=e < EXPERTS, other=tiles_most))
    table.index(1).store(gl.amd.gfx1250.buffer_load(Offs, e, mask=e < EXPERTS, other=0))

    half = (gl.program_id(0) + first_chiplet) % 8 // 4
    number = _claim(counters + half * 64, num_warps)
    words.index(0).store(number)
    words.index(1).store(_entry(Tiles, number, tiles_most, num_warps))
    gl.barrier()
    going, expt, row, rows, slice_n = _record(words, tables, 0, half, EXPERTS, BLOCK_M, num_warps)
    if going:
        for i in gl.static_range(NUM_BUFFERS):
            _ask(
                X, XScale, W, WScale, expt, row, rows, slice_n, i, True,
                x_buffer.index(i), xs_buffer.index(i), w_buffer.index(i), ws_buffer.index(i),
                K, BLOCK_M, BLOCK_N, BLOCK_K, SHARED_LAYOUT_X, W_LAYOUT, SHARED_LAYOUT_W_SCALES, X_SCALES_LOAD_LAYOUT,
            )
        at = 0
        while going:
            if HALVES and rows <= BLOCK_M // 2:
                going, expt, row, rows, slice_n, at = _tile(
                    Y, X, XScale, W, WScale, Tiles, counters, half,
                    expt, row, rows, slice_n, at,
                    x_buffer, xs_buffer, w_buffer, ws_buffer, y_buffer, words, tables,
                    BLOCK_M // 2, N, K, BLOCK_M, BLOCK_N, BLOCK_K, NUM_BUFFERS, PIECE, AHEAD, CLAIM, EXPERTS, num_warps,
                    WMMA_LAYOUT, DOT_LAYOUT_X, DOT_LAYOUT_X_SCALES_HALF, DOT_LAYOUT_W, DOT_LAYOUT_W_SCALES,
                    SHARED_LAYOUT_X, W_LAYOUT, SHARED_LAYOUT_W_SCALES, X_SCALES_LOAD_LAYOUT,
                )
            else:
                going, expt, row, rows, slice_n, at = _tile(
                    Y, X, XScale, W, WScale, Tiles, counters, half,
                    expt, row, rows, slice_n, at,
                    x_buffer, xs_buffer, w_buffer, ws_buffer, y_buffer, words, tables,
                    BLOCK_M, N, K, BLOCK_M, BLOCK_N, BLOCK_K, NUM_BUFFERS, PIECE, AHEAD, CLAIM, EXPERTS, num_warps,
                    WMMA_LAYOUT, DOT_LAYOUT_X, DOT_LAYOUT_X_SCALES, DOT_LAYOUT_W, DOT_LAYOUT_W_SCALES,
                    SHARED_LAYOUT_X, W_LAYOUT, SHARED_LAYOUT_W_SCALES, X_SCALES_LOAD_LAYOUT,
                )
        _landed(0, at)
    last = (e == 0) & (_claim(counters + 128, num_warps) == GROUPS - 1)
    zero = gl.full((32 * num_warps,), 0, gl.int32, layout=EACH)
    for i in gl.static_range(3):
        gl.atomic_xchg(counters + 64 * i, zero, mask=last, sem="relaxed", scope="gpu")
