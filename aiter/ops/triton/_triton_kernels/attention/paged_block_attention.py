# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import triton
import triton.language as tl

from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

_paged_block_attention_kernel_repr = make_kernel_repr(
    "_paged_block_attention_kernel",
    [
        "BLOCK_ROWS",
        "GROUP",
        "HEAD_DIM",
        "PAGE_SIZE",
        "WINDOW",
        "BLOCK_M",
        "BLOCK_N",
        "NUM_SPLITS",
        "num_warps",
        "num_stages",
    ],
)


@triton.jit
def _accumulate(q, k, v, visible, peak, denom, acc, SCALE: tl.constexpr):
    """One online-softmax step. A row with no visible key keeps its state."""
    scores = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * SCALE
    scores = tl.where(visible, scores, float("-inf"))
    new_peak = tl.maximum(peak, tl.max(scores, 1))
    # -inf only while no key was visible; exp2(-inf - 0) is then 0, not NaN.
    base = tl.where(new_peak > float("-inf"), new_peak, 0.0)
    alpha = tl.exp2(peak - base)
    p = tl.exp2(scores - base[:, None])
    acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, out_dtype=tl.float32)
    denom = denom * alpha + tl.sum(p, 1)
    return new_peak, denom, acc


@triton.jit(repr=_paged_block_attention_kernel_repr)
def _paged_block_attention_kernel(
    q_ptr,  # [batch * BLOCK_ROWS, KV_HEADS * GROUP, HEAD_DIM]
    k_ptr,  # [batch * BLOCK_ROWS, KV_HEADS, HEAD_DIM], the block's own keys
    v_ptr,
    k_cache_ptr,  # [pages, PAGE_SIZE, KV_HEADS, HEAD_DIM]
    v_cache_ptr,
    prefix_lens_ptr,  # [batch]
    block_table_ptr,  # [batch, max_pages]
    out_ptr,  # NUM_SPLITS == 1: like q_ptr; else the partial sums
    peak_ptr,  # [batch, KV_HEADS, BLOCK_ROWS * GROUP, NUM_SPLITS]
    denom_ptr,
    q_stride_row,
    q_stride_head,
    k_stride_row,
    k_stride_head,
    v_stride_row,
    v_stride_head,
    k_cache_stride_page,
    v_cache_stride_page,
    prefix_stride,
    block_table_stride,
    SCALE: tl.constexpr,  # softmax scale * log2(e)
    BLOCK_ROWS: tl.constexpr,
    GROUP: tl.constexpr,
    KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    WINDOW: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_L: tl.constexpr,  # BLOCK_ROWS padded to a legal dot size
    NUM_SPLITS: tl.constexpr,
):
    batch = tl.program_id(0)
    M_TILES: tl.constexpr = BLOCK_ROWS * GROUP // BLOCK_M
    kv_head = tl.program_id(1) // M_TILES
    flat_row = (tl.program_id(1) % M_TILES) * BLOCK_M + tl.arange(0, BLOCK_M)
    split = tl.program_id(2)

    row = flat_row // GROUP
    q_row = (batch * BLOCK_ROWS + row).to(tl.int64)
    q_head = kv_head * GROUP + flat_row % GROUP
    dims = tl.arange(0, HEAD_DIM)
    q = tl.load(
        q_ptr
        + q_row[:, None] * q_stride_row
        + q_head[:, None] * q_stride_head
        + dims[None, :]
    )

    peak = tl.full([BLOCK_M], float("-inf"), tl.float32)
    denom = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)

    prefix = tl.load(prefix_lens_ptr + batch * prefix_stride).to(tl.int32)
    # Splits share the tiles of the union of the rows' windows. Tiles start at
    # multiples of BLOCK_N, so that a tile stays inside one page.
    first_tile = tl.maximum(prefix - WINDOW + 1, 0) // BLOCK_N
    num_tiles = tl.cdiv(prefix, BLOCK_N) - first_tile
    tile_begin = first_tile + num_tiles * split // NUM_SPLITS
    tile_end = first_tile + num_tiles * (split + 1) // NUM_SPLITS

    cols = tl.arange(0, BLOCK_N)
    table = block_table_ptr + batch.to(tl.int64) * block_table_stride
    head_offset = kv_head * HEAD_DIM
    for tile in range(tile_begin, tile_end):
        pos = tile * BLOCK_N + cols
        in_prefix = pos < prefix
        page = tl.load(table + tile * BLOCK_N // PAGE_SIZE).to(tl.int64)
        offset = (
            ((tile * BLOCK_N) % PAGE_SIZE + cols)[:, None] * (KV_HEADS * HEAD_DIM)
            + head_offset
            + dims[None, :]
        )
        # Keys after the prefix need no load mask: isible drops their scores.
        k = tl.load(k_cache_ptr + page * k_cache_stride_page + offset)
        v = tl.load(
            v_cache_ptr + page * v_cache_stride_page + offset, in_prefix[:, None], 0.0
        )
        visible = in_prefix[None, :] & (pos[None, :] > prefix + row[:, None] - WINDOW)
        peak, denom, acc = _accumulate(q, k, v, visible, peak, denom, acc, SCALE)

    # The block's own keys are visible to all its rows. Only one split adds them.
    if split == 0:
        local = tl.arange(0, BLOCK_L)
        in_block = local < BLOCK_ROWS
        local_row = (batch * BLOCK_ROWS + local).to(tl.int64)[:, None]
        k = tl.load(
            k_ptr + local_row * k_stride_row + kv_head * k_stride_head + dims[None, :],
            in_block[:, None],
            0.0,
        )
        v = tl.load(
            v_ptr + local_row * v_stride_row + kv_head * v_stride_head + dims[None, :],
            in_block[:, None],
            0.0,
        )
        peak, denom, acc = _accumulate(
            q, k, v, in_block[None, :], peak, denom, acc, SCALE
        )

    if NUM_SPLITS == 1:
        out = out_ptr + (q_row * (KV_HEADS * GROUP) + q_head)[:, None] * HEAD_DIM
        tl.store(
            out + dims[None, :], (acc / denom[:, None]).to(out_ptr.dtype.element_ty)
        )
    else:
        partial = (
            (batch * KV_HEADS + kv_head) * (BLOCK_ROWS * GROUP) + flat_row
        ) * NUM_SPLITS + split
        tl.store(peak_ptr + partial, peak)
        tl.store(denom_ptr + partial, denom)
        tl.store(
            out_ptr + partial.to(tl.int64)[:, None] * HEAD_DIM + dims[None, :],
            acc.to(out_ptr.dtype.element_ty),
        )


_paged_block_attention_reduce_kernel_repr = make_kernel_repr(
    "_paged_block_attention_reduce_kernel",
    ["BLOCK_ROWS", "GROUP", "HEAD_DIM", "NUM_SPLITS", "num_warps"],
)


@triton.jit(repr=_paged_block_attention_reduce_kernel_repr)
def _paged_block_attention_reduce_kernel(
    partial_ptr,  # [batch, KV_HEADS, BLOCK_ROWS * GROUP, NUM_SPLITS, HEAD_DIM]
    peak_ptr,
    denom_ptr,
    out_ptr,  # [batch * BLOCK_ROWS, KV_HEADS * GROUP, HEAD_DIM]
    BLOCK_ROWS: tl.constexpr,
    GROUP: tl.constexpr,
    KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    # One program merges one query head. `reduce_segments` of unified attention
    # cannot: it derives the live segments from the context length alone.
    flat = tl.program_id(0)
    flat_row = flat % (BLOCK_ROWS * GROUP)
    block = flat // (BLOCK_ROWS * GROUP)
    batch = block // KV_HEADS
    q_row = batch * BLOCK_ROWS + flat_row // GROUP
    q_head = (block % KV_HEADS) * GROUP + flat_row % GROUP

    splits = flat * NUM_SPLITS + tl.arange(0, NUM_SPLITS)
    dims = tl.arange(0, HEAD_DIM)
    acc = tl.load(
        partial_ptr + splits.to(tl.int64)[:, None] * HEAD_DIM + dims[None, :]
    ).to(tl.float32)
    peak = tl.load(peak_ptr + splits)
    denom = tl.load(denom_ptr + splits)

    # Split 0 holds the block's own keys, so the maximum is always finite.
    weight = tl.exp2(peak - tl.max(peak, 0))
    out = tl.sum(acc * weight[:, None], 0) / tl.sum(denom * weight, 0)
    tl.store(
        out_ptr + (q_row * (KV_HEADS * GROUP) + q_head).to(tl.int64) * HEAD_DIM + dims,
        out.to(out_ptr.dtype.element_ty),
    )
