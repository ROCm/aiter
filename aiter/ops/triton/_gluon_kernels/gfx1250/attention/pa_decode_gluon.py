# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Gluon gfx1250 paged attention decode kernel.

The wrapper ``aiter/ops/triton/gluon/pa_decode_gluon.py`` launches this kernel
on gfx1250. The kernel uses WMMA and TDM async loads with two or three LDS buffers.

Supports:
  - BF16/FP16 compute, FP8 compute, and BF16 compute with an FP8 KV cache
  - Per-tensor and per-token Q and KV scales
  - query_length 1-4 with causal masking, sliding window and attention sinks
  - KV_BLOCK_SIZE 16-1024, Q/K and V head sizes up to 256 (padded to pow2)
  - 5D K cache [num_blocks, num_kv_heads, head_size // x, kv_block_size, x]
  - 4D V cache [num_blocks, num_kv_heads, value_head_size, kv_block_size] or
    5D V cache [num_blocks, num_kv_heads, kv_block_size // x, value_head_size, x]
  - One-shot output, or split partials for the PS reduce kernel
  - Merge of up to 16 split partials in a workgroup cluster (CLUSTER > 1),
    without the reduce kernel
  - FP8 64-row programs with per-token KV scales in wave pairs (WAVE_PAIRS):
    each warp owns 32 rows and half of each tile's tokens
"""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

_pa_decode_gfx1250_repr = make_kernel_repr(
    "_pa_decode_gluon_gfx1250",
    [
        "BLOCK_M",
        "HEAD_SIZE_POW2",
        "VALUE_HEAD_SIZE_POW2",
        "KV_BLOCK_SIZE",
        "TILE_SIZE",
        "ONE_SHOT",
        # The cluster launch hook expects CLUSTER_<n> at the end of the name.
        "WAVE_PAIRS",
        "CLUSTER",
    ],
)


@gluon.jit
def _cluster_sync():
    """Make the global stores of this CTA visible to its cluster and wait for all CTAs.

    Gluon has no cluster barrier for clusters of independent CTAs, so this
    uses inline assembly. All waves wait for their stores and meet at the
    CTA barrier. Wave 0 (bits 25-29 of TTMP8) signals the cluster barrier.
    All waves wait for it, then invalidate the SE caches, so that loads get
    the stores of the other CTAs.
    """
    return gl.inline_asm_elementwise(
        "s_wait_storecnt 0x0\ns_wait_loadcnt 0x0\n"
        "s_barrier_signal -1\ns_barrier_wait -1\n"
        "s_bfe_u32 $0, ttmp8, 0x50019\ns_cmp_lg_u32 $0, 0\ns_cbranch_scc1 1\n"
        "s_barrier_signal -3\ns_barrier_wait -3\n"
        "global_inv scope:SCOPE_SE\ns_wait_loadcnt 0x0",
        "=s,~{scc},~{memory}",
        [],
        dtype=gl.int32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _max2_combine(a1, a2, b1, b2):
    return gl.maximum(a1, b1), gl.maximum(a2, b2)


@gluon.jit
def _warp_columns(x, BLOCK_M: gl.constexpr, TILE_SIZE: gl.constexpr):
    # Warp w owns the 16-column blocks w, w + 4, ...: [M, TILE] -> [M, TILE / 64, 4, 16].
    # Axis 2 is the warp. Reductions over axes 1 and 3 stay inside one warp.
    return gl.reshape(x, [BLOCK_M, TILE_SIZE // 64, 4, 16])


@gluon.jit
def _exchange_row_max(
    partial, stats_smem, BLOCK_M: gl.constexpr, ROW_LAYOUT: gl.constexpr
):
    # One LDS exchange gives each warp the partial maxima of all warps. The
    # exchange has its own LDS buffer: it does not share the convert_layout
    # scratch of P, so no barrier is needed between the two.
    # [M, 4] layout: rows as in ROW_LAYOUT, the 4 warp slots in registers.
    row_zeros = gl.zeros([BLOCK_M], dtype=gl.float32, layout=ROW_LAYOUT)
    row_pair = gl.join(row_zeros, row_zeros)
    ALL_WARPS: gl.constexpr = gl.reshape(
        gl.join(row_pair, row_pair), [BLOCK_M, 4]
    ).type.layout
    stats_smem.store(partial)
    row_max = gl.max(stats_smem.load(ALL_WARPS), axis=1)
    return gl.convert_layout(row_max, ROW_LAYOUT, assert_trivial=True)


@gluon.jit
def _exchange_row_max2(
    partial_a, partial_b, stats_smem, BLOCK_M: gl.constexpr, ROW_LAYOUT: gl.constexpr
):
    # As _exchange_row_max, for two values in the same LDS exchange.
    # [M, 4] layout: rows as in ROW_LAYOUT, the 4 warp slots in registers.
    row_zeros = gl.zeros([BLOCK_M], dtype=gl.float32, layout=ROW_LAYOUT)
    row_pair = gl.join(row_zeros, row_zeros)
    ALL_WARPS: gl.constexpr = gl.reshape(
        gl.join(row_pair, row_pair), [BLOCK_M, 4]
    ).type.layout
    zeros = gl.zeros([BLOCK_M, 4], dtype=gl.float32, layout=ALL_WARPS)
    PAIR: gl.constexpr = gl.join(zeros, zeros).type.layout
    stats_smem.store(gl.join(partial_a, partial_b))
    full_a, full_b = gl.split(stats_smem.load(PAIR))
    full_a = gl.convert_layout(full_a, ALL_WARPS, assert_trivial=True)
    full_b = gl.convert_layout(full_b, ALL_WARPS, assert_trivial=True)
    return (
        gl.convert_layout(gl.max(full_a, axis=1), ROW_LAYOUT, assert_trivial=True),
        gl.convert_layout(gl.max(full_b, axis=1), ROW_LAYOUT, assert_trivial=True),
    )


@gluon.jit
def _issue_tile_load(
    tile_idx,
    buf,
    k_desc,
    v_desc,
    k_smem,
    v_smem,
    block_tables_base,
    last_page,
    num_kv_heads,
    kv_head_idx,
    KV_BLOCK_SIZE: gl.constexpr,
    TILE_SIZE: gl.constexpr,
    K_X: gl.constexpr,
    V_X: gl.constexpr,
    VALUE_TRANSPOSED: gl.constexpr,
    KV_GATHER: gl.constexpr,
    ks_desc=None,
    vs_desc=None,
    ks_smem=None,
    vs_smem=None,
    SCALE_TDM: gl.constexpr = False,
):
    if KV_GATHER:
        # The tile is several whole pages: one TDM gather of page rows each.
        PAGES: gl.constexpr = TILE_SIZE // KV_BLOCK_SIZE
        ids_layout: gl.constexpr = gl.BlockedLayout([PAGES], [32], [4], [0])
        slots = tile_idx * PAGES + gl.arange(0, PAGES, layout=ids_layout)
        # Clamp to the last valid page so that padded tokens hold finite data.
        pages = gl.load(block_tables_base + gl.minimum(slots, last_page))
        rows = (pages * num_kv_heads + kv_head_idx).to(gl.int32)
        gl.amd.gfx1250.tdm.async_gather(k_desc, rows, k_smem.index(buf))
        gl.amd.gfx1250.tdm.async_gather(v_desc, rows, v_smem.index(buf))
        if SCALE_TDM:
            gl.amd.gfx1250.tdm.async_gather(ks_desc, rows, ks_smem.index(buf))
            gl.amd.gfx1250.tdm.async_gather(vs_desc, rows, vs_smem.index(buf))
    else:
        # The tile is inside one page. Tiles past the context are never issued.
        token = tile_idx * TILE_SIZE
        page = gl.load(block_tables_base + token // KV_BLOCK_SIZE)
        page_off = token % KV_BLOCK_SIZE
        row = (page * num_kv_heads + kv_head_idx).to(gl.int32)
        # All warps issue each TDM op of the tile.
        gl.amd.gfx1250.tdm.async_load(
            k_desc,
            [row, 0, (page_off * K_X).to(gl.int32)],
            k_smem.index(buf),
        )
        if VALUE_TRANSPOSED:
            gl.amd.gfx1250.tdm.async_load(
                v_desc,
                [row, (page_off // V_X).to(gl.int32), 0, 0],
                v_smem.index(buf),
            )
        else:
            gl.amd.gfx1250.tdm.async_load(
                v_desc,
                [row, 0, page_off.to(gl.int32)],
                v_smem.index(buf),
            )
        if SCALE_TDM:
            # Per-token scales of the tile: TILE_SIZE contiguous floats.
            gl.amd.gfx1250.tdm.async_load(
                ks_desc, [row, page_off.to(gl.int32)], ks_smem.index(buf)
            )
            gl.amd.gfx1250.tdm.async_load(
                vs_desc, [row, page_off.to(gl.int32)], vs_smem.index(buf)
            )


@gluon.jit
def _gather_kv_tile(
    tile_start,
    key_cache_ptr,
    value_cache_ptr,
    block_tables_base,
    last_page,
    context_length,
    num_kv_heads,
    kv_head_idx,
    stride_key_head,
    stride_value_head,
    head_size,
    value_head_size,
    HEAD_SIZE_POW2: gl.constexpr,
    VALUE_HEAD_SIZE_POW2: gl.constexpr,
    KV_BLOCK_SIZE: gl.constexpr,
    TILE_SIZE: gl.constexpr,
    K_X: gl.constexpr,
    V_X: gl.constexpr,
    VALUE_TRANSPOSED: gl.constexpr,
):
    # Tiles that span several small pages: gather K/V with vector loads.
    # Masked slots read zero, so padded tokens and head dims are finite.
    K_LOAD: gl.constexpr = gl.BlockedLayout([K_X, 1], [1, 32], [1, 4], [0, 1])
    k_d = gl.arange(0, HEAD_SIZE_POW2, layout=gl.SliceLayout(1, K_LOAD))
    k_t = tile_start + gl.arange(0, TILE_SIZE, layout=gl.SliceLayout(0, K_LOAD))
    k_page = gl.load(block_tables_base + gl.minimum(k_t // KV_BLOCK_SIZE, last_page))
    k_row = (k_page.to(gl.int64) * num_kv_heads + kv_head_idx) * stride_key_head
    k_offs = (
        k_row[None, :]
        + (k_d // K_X)[:, None] * (KV_BLOCK_SIZE * K_X)
        + (k_t % KV_BLOCK_SIZE)[None, :] * K_X
        + (k_d % K_X)[:, None]
    )
    k_mask = (k_d < head_size)[:, None] & (k_t < context_length)[None, :]
    k_tile = gl.load(key_cache_ptr + k_offs, mask=k_mask, other=0.0)

    V_VEC: gl.constexpr = V_X if VALUE_TRANSPOSED else 8
    V_LOAD: gl.constexpr = gl.BlockedLayout([V_VEC, 1], [1, 32], [1, 4], [0, 1])
    v_t = tile_start + gl.arange(0, TILE_SIZE, layout=gl.SliceLayout(1, V_LOAD))
    v_d = gl.arange(0, VALUE_HEAD_SIZE_POW2, layout=gl.SliceLayout(0, V_LOAD))
    v_page = gl.load(block_tables_base + gl.minimum(v_t // KV_BLOCK_SIZE, last_page))
    v_row = (v_page.to(gl.int64) * num_kv_heads + kv_head_idx) * stride_value_head
    v_in_page = v_t % KV_BLOCK_SIZE
    if VALUE_TRANSPOSED:
        v_offs = (
            v_row[:, None]
            + (v_in_page // V_X)[:, None] * (value_head_size * V_X)
            + v_d[None, :] * V_X
            + (v_in_page % V_X)[:, None]
        )
    else:
        v_offs = v_row[:, None] + v_d[None, :] * KV_BLOCK_SIZE + v_in_page[:, None]
    v_mask = (v_t < context_length)[:, None] & (v_d < value_head_size)[None, :]
    v_tile = gl.load(value_cache_ptr + v_offs, mask=v_mask, other=0.0)
    return k_tile, v_tile


@gluon.jit
def _load_scale_pages(
    tile_idx,
    block_tables_base,
    last_page,
    KV_QUANT_MODE: gl.constexpr,
    KV_BLOCK_SIZE: gl.constexpr,
    TILE_SIZE: gl.constexpr,
):
    # Block-table entries of a tile's tokens, for its per-token scales. They
    # are read one tile before the scales, so the scale loads do not wait.
    if KV_QUANT_MODE == 1:
        SCALE_LAYOUT: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
        cols = tile_idx * TILE_SIZE + gl.arange(0, TILE_SIZE, layout=SCALE_LAYOUT)
        return gl.load(block_tables_base + gl.minimum(cols // KV_BLOCK_SIZE, last_page))
    else:
        return 0


@gluon.jit
def _load_kv_scales(
    tile_idx,
    pages,
    context_length,
    key_scale,
    value_scale,
    kv_scale_stride_0,
    kv_scale_stride_1,
    kv_head_idx,
    KV_QUANT_MODE: gl.constexpr,
    KV_BLOCK_SIZE: gl.constexpr,
    TILE_SIZE: gl.constexpr,
):
    # Issue the coalesced per-token K/V scale loads of a tile. The caller
    # converts them to the score layout one tile later, when they have arrived.
    if KV_QUANT_MODE == 1:
        SCALE_LAYOUT: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
        cols = tile_idx * TILE_SIZE + gl.arange(0, TILE_SIZE, layout=SCALE_LAYOUT)
        col_valid = cols < context_length
        scale_offs = (
            pages.to(gl.int64) * kv_scale_stride_0
            + kv_head_idx * kv_scale_stride_1
            + cols % KV_BLOCK_SIZE
        )
        k_scales = gl.load(key_scale + scale_offs, mask=col_valid, other=0.0)
        v_scales = gl.load(value_scale + scale_offs, mask=col_valid, other=0.0)
        return k_scales, v_scales
    else:
        return 0.0, 0.0


@gluon.jit
def _read_tile_scales(
    ks_smem,
    vs_smem,
    buf,
    tile_idx,
    context_length,
    TILE_SIZE: gl.constexpr,
    QK_LAYOUT: gl.constexpr,
):
    # Read the per-token scales of a tile from LDS. Slots past the context can
    # hold any value: set them to zero.
    COL_LAYOUT: gl.constexpr = gl.SliceLayout(0, QK_LAYOUT)
    cols = tile_idx * TILE_SIZE + gl.arange(0, TILE_SIZE, layout=COL_LAYOUT)
    valid = cols < context_length
    k_scales = ks_smem.index(buf).reshape([TILE_SIZE]).load(COL_LAYOUT)
    v_scales = vs_smem.index(buf).reshape([TILE_SIZE]).load(COL_LAYOUT)
    return gl.where(valid, k_scales, 0.0), gl.where(valid, v_scales, 0.0)


@gluon.jit
def _scales_to_columns(
    k_scales,
    v_scales,
    scale_smem,
    KV_QUANT_MODE: gl.constexpr,
    QK_LAYOUT: gl.constexpr,
):
    # Convert loaded per-token scales to the column layout of the scores.
    # K and V are joined, so one LDS exchange moves both. The exchange has its
    # own LDS buffer, so it needs no barrier against the other exchanges.
    if KV_QUANT_MODE == 1:
        COL_LAYOUT: gl.constexpr = gl.SliceLayout(0, QK_LAYOUT)
        col_zeros = gl.zeros(k_scales.shape, dtype=gl.float32, layout=COL_LAYOUT)
        PAIR_LAYOUT: gl.constexpr = gl.join(col_zeros, col_zeros).type.layout
        pair = gl.join(k_scales.to(gl.float32), v_scales.to(gl.float32))
        scale_smem.store(pair)
        k_cols, v_cols = gl.split(scale_smem.load(PAIR_LAYOUT))
        # Same distribution as COL_LAYOUT: these conversions move no data.
        return (
            gl.convert_layout(k_cols, COL_LAYOUT, assert_trivial=True),
            gl.convert_layout(v_cols, COL_LAYOUT, assert_trivial=True),
        )
    else:
        return 0.0, 0.0


@gluon.jit
def _process_tile(
    tile_idx,
    buf,
    k_regs,
    v_regs,
    tile_k_scale,
    tile_v_scale,
    q_dot,
    m_i,
    l_acc,
    acc,
    k_smem,
    v_smem,
    stats_smem,
    block_tables_base,
    last_page,
    context_length,
    window_lo,
    qk_scale,
    row_valid,
    row_pos,
    per_token_q_scale,
    key_scale_value,
    value_scale_value,
    kv_head_idx,
    query_seq_len,
    COMPUTE_TYPE: gl.constexpr,
    BLOCK_M: gl.constexpr,
    HEAD_SIZE_POW2: gl.constexpr,
    VALUE_HEAD_SIZE_POW2: gl.constexpr,
    KV_BLOCK_SIZE: gl.constexpr,
    TILE_SIZE: gl.constexpr,
    K_X: gl.constexpr,
    V_X: gl.constexpr,
    VALUE_TRANSPOSED: gl.constexpr,
    QUERY_QUANT_MODE: gl.constexpr,
    KV_QUANT_MODE: gl.constexpr,
    IS_FP8: gl.constexpr,
    FP8_MAX_VALUE: gl.constexpr,
    IS_CAUSAL: gl.constexpr,
    SLIDING_WINDOW: gl.constexpr,
    MASK_V: gl.constexpr,
    USE_TDM: gl.constexpr,
    KV_GATHER: gl.constexpr,
    QK_LAYOUT: gl.constexpr,
    PV_LAYOUT: gl.constexpr,
    DOT_K_LAYOUT: gl.constexpr,
    DOT_P_LAYOUT: gl.constexpr,
    DOT_V_LAYOUT: gl.constexpr,
    DEFER_ROW_SUM: gl.constexpr,
):
    PAGES: gl.constexpr = TILE_SIZE // KV_BLOCK_SIZE if KV_GATHER else 1
    PAGE_TOKENS: gl.constexpr = TILE_SIZE // PAGES
    tile_start = tile_idx * TILE_SIZE
    cols = tile_start + gl.arange(0, TILE_SIZE, layout=gl.SliceLayout(0, QK_LAYOUT))
    col_valid = cols < context_length
    if USE_TDM:
        # LDS K: [P, D/x, PAGE_TOKENS * x] -> [TILE, D] -> [D, TILE]
        k_tile = (
            k_smem.index(buf)
            .reshape([PAGES, HEAD_SIZE_POW2 // K_X, PAGE_TOKENS, K_X])
            .permute([0, 2, 1, 3])
            .reshape([TILE_SIZE, HEAD_SIZE_POW2])
            .permute([1, 0])
            .load(DOT_K_LAYOUT)
        )
    else:
        k_tile = k_regs
    k_tile = k_tile.to(COMPUTE_TYPE)
    scores = gl.amd.gfx1250.wmma(
        q_dot,
        k_tile,
        gl.zeros([BLOCK_M, TILE_SIZE], dtype=gl.float32, layout=QK_LAYOUT),
    )

    if KV_QUANT_MODE == 1:
        # One multiply per score: fold qk_scale into the per-column K scale.
        scores = scores * (tile_k_scale * qk_scale)[None, :]
    else:
        scores = scores * qk_scale
    # The per-token Q scale is positive: it scales the row maximum and is
    # fused into the exponent, instead of multiplying every score.

    # Query row t sees keys [ctx - SW + t + 1, ctx - qlen + t].
    if SLIDING_WINDOW > 0:
        mask = row_valid[:, None] & col_valid[None, :]
        if IS_CAUSAL:
            causal_ext = query_seq_len - 1 - row_pos
            mask = mask & ((causal_ext[:, None] + cols[None, :]) < context_length)
        mask = mask & (cols[None, :] >= window_lo + row_pos[:, None])
        scores = gl.where(mask, scores, float("-inf"))
    else:
        # Interior tiles: every column is visible to every query row, and padded
        # rows (zero Q) stay finite and are never stored. Skip the mask there.
        if tile_start + TILE_SIZE + query_seq_len - 1 > context_length:
            mask = row_valid[:, None] & col_valid[None, :]
            if IS_CAUSAL:
                causal_ext = query_seq_len - 1 - row_pos
                mask = mask & ((causal_ext[:, None] + cols[None, :]) < context_length)
            scores = gl.where(mask, scores, float("-inf"))

    # Online softmax in the log2 domain.
    ROW_QK: gl.constexpr = gl.SliceLayout(1, QK_LAYOUT)
    if DEFER_ROW_SUM:
        # Warps split the columns: each warp reduces its own columns, then one
        # LDS exchange combines the warps (instead of a two-round gl.max).
        if KV_QUANT_MODE == 1 and IS_FP8:
            s4 = _warp_columns(scores, BLOCK_M, TILE_SIZE)
            v4 = _warp_columns(
                gl.zeros_like(scores) + tile_v_scale[None, :], BLOCK_M, TILE_SIZE
            )
            s3, v3 = gl.reduce((s4, v4), axis=3, combine_fn=_max2_combine)
            s2, v2 = gl.reduce((s3, v3), axis=1, combine_fn=_max2_combine)
            tile_max, v_scale_max = _exchange_row_max2(
                s2, v2, stats_smem, BLOCK_M, ROW_QK
            )
        else:
            s4 = _warp_columns(scores, BLOCK_M, TILE_SIZE)
            partial = gl.max(gl.max(s4, axis=3), axis=1)
            tile_max = _exchange_row_max(partial, stats_smem, BLOCK_M, ROW_QK)
    elif KV_QUANT_MODE == 1 and IS_FP8:
        # One reduction for the row max and the tile V scale max.
        tile_max, v_scale_max = gl.reduce(
            (scores, gl.zeros_like(scores) + tile_v_scale[None, :]),
            axis=1,
            combine_fn=_max2_combine,
        )
    else:
        tile_max = gl.max(scores, axis=1)
    if QUERY_QUANT_MODE == 1:
        tile_max = tile_max * per_token_q_scale
    m_new = gl.maximum(m_i, tile_max)
    m_safe = gl.where(m_new == float("-inf"), 0.0, m_new)
    alpha = gl.exp2(m_i - m_safe)
    if QUERY_QUANT_MODE == 1:
        p = gl.exp2(scores * per_token_q_scale[:, None] - m_safe[:, None])
    else:
        p = gl.exp2(scores - m_safe[:, None])
    if DEFER_ROW_SUM:
        # Warps split the tile: add p per column and sum the row once, after
        # the loop. This removes a cross-warp reduction from each tile.
        l_acc = l_acc * alpha[:, None] + p
    else:
        l_acc = l_acc * alpha + gl.sum(p, axis=1)

    probability_scale = 1.0
    if KV_QUANT_MODE == 0:
        if IS_FP8:
            p = p * float(FP8_MAX_VALUE)
            probability_scale = value_scale_value / float(FP8_MAX_VALUE)
        else:
            probability_scale = value_scale_value
    elif KV_QUANT_MODE == 1:
        if IS_FP8:
            # v_scale_max holds the same value in each row.
            p = (
                p
                * tile_v_scale[None, :]
                * (float(FP8_MAX_VALUE) / (v_scale_max + 1e-8))[:, None]
            )
            probability_scale = gl.convert_layout(
                v_scale_max / float(FP8_MAX_VALUE), gl.SliceLayout(1, PV_LAYOUT)
            )[:, None]
        else:
            p = p * tile_v_scale[None, :]

    if not USE_TDM:
        v_tile = v_regs
    else:
        if VALUE_TRANSPOSED:
            # LDS V: [TILE / x, Dv, x] -> [TILE, Dv]
            v_view = (
                v_smem.index(buf)
                .reshape([TILE_SIZE // V_X, VALUE_HEAD_SIZE_POW2, V_X])
                .permute([0, 2, 1])
                .reshape([TILE_SIZE, VALUE_HEAD_SIZE_POW2])
            )
        else:
            # LDS V: [P, Dv, PAGE_TOKENS] -> [TILE, Dv]
            v_view = (
                v_smem.index(buf)
                .reshape([PAGES, VALUE_HEAD_SIZE_POW2, PAGE_TOKENS])
                .permute([1, 0, 2])
                .reshape([VALUE_HEAD_SIZE_POW2, TILE_SIZE])
                .permute([1, 0])
            )
        v_tile = v_view.load(DOT_V_LAYOUT)
        if MASK_V:
            # Slots past the context can hold NaN, and 0 * NaN is NaN.
            v_rows = tile_start + gl.arange(
                0, TILE_SIZE, layout=gl.SliceLayout(1, DOT_V_LAYOUT)
            )
            v_tile = gl.where((v_rows < context_length)[:, None], v_tile, 0.0)
    v_tile = v_tile.to(COMPUTE_TYPE)

    p_dot = gl.convert_layout(p.to(COMPUTE_TYPE), DOT_P_LAYOUT)
    alpha_pv = gl.convert_layout(alpha, gl.SliceLayout(1, PV_LAYOUT))
    pv = gl.amd.gfx1250.wmma(
        p_dot,
        v_tile,
        gl.zeros([BLOCK_M, VALUE_HEAD_SIZE_POW2], dtype=gl.float32, layout=PV_LAYOUT),
    )
    if KV_QUANT_MODE >= 0:
        acc = acc * alpha_pv[:, None] + probability_scale * pv
    else:
        acc = acc * alpha_pv[:, None] + pv
    return m_new, l_acc, acc


@gluon.jit
def _process_pair_tile(
    tile_idx,
    buf,
    q_dot,
    q_scale,
    m_i,
    l_i,
    acc,
    v_factor,
    k_smem,
    v_smem,
    ks_smem,
    vs_smem,
    context_length,
    qk_scale,
    row_valid,
    row_pos,
    query_seq_len,
    HEAD_SIZE_POW2: gl.constexpr,
    VALUE_HEAD_SIZE_POW2: gl.constexpr,
    TILE_SIZE: gl.constexpr,
    K_X: gl.constexpr,
    V_X: gl.constexpr,
    FP8_MAX_VALUE: gl.constexpr,
    IS_CAUSAL: gl.constexpr,
    MASK_V: gl.constexpr,
    QK3: gl.constexpr,
    PV3: gl.constexpr,
    DOT_K3: gl.constexpr,
    DOT_P3: gl.constexpr,
    DOT_V3: gl.constexpr,
):
    # Wave pairs: axis 0 is the token half. Each half has its own softmax
    # state, so the row reductions stay inside a warp.
    HALF: gl.constexpr = TILE_SIZE // 2
    COL3: gl.constexpr = gl.SliceLayout(1, QK3)
    tile_start = tile_idx * TILE_SIZE

    if MASK_V:  # noqa: SIM102 (constexpr, then a runtime branch)
        if tile_start + TILE_SIZE > context_length:
            # Slots past the context can hold NaN, and 0 * NaN is NaN. Zero
            # them in LDS: a select on the FP8 operand costs many VGPRs.
            VB: gl.constexpr = gl.BlockedLayout(
                [1, 1, V_X], [1, 32, 1], [1, 4, 1], [2, 1, 0]
            )
            v_all = v_smem.index(buf).reshape(
                [TILE_SIZE // V_X, VALUE_HEAD_SIZE_POW2, V_X]
            )
            tok = (
                tile_start
                + gl.arange(
                    0, TILE_SIZE // V_X, layout=gl.SliceLayout(1, gl.SliceLayout(2, VB))
                )[:, None, None]
                * V_X
                + gl.arange(0, V_X, layout=gl.SliceLayout(0, gl.SliceLayout(1, VB)))[
                    None, None, :
                ]
            )
            v_all.store(gl.where(tok < context_length, v_all.load(VB), 0.0))

    # LDS K: [D/x, TILE * x] -> [2, D, HALF]
    k_tile = (
        k_smem.index(buf)
        .reshape([HEAD_SIZE_POW2 // K_X, 2, HALF, K_X])
        .permute([1, 0, 3, 2])
        .reshape([2, HEAD_SIZE_POW2, HALF])
        .load(DOT_K3)
    )
    scores = gl.amd.gfx1250.wmma(
        q_dot, k_tile, gl.zeros([2, q_dot.shape[1], HALF], gl.float32, QK3)
    )

    # Each lane reads the scales of its own token columns from LDS.
    cols = (
        tile_start
        + gl.arange(0, 2, layout=gl.SliceLayout(1, COL3))[:, None] * HALF
        + gl.arange(0, HALF, layout=gl.SliceLayout(0, COL3))[None, :]
    )
    col_valid = cols < context_length
    k_scales = gl.where(
        col_valid, ks_smem.index(buf).reshape([2, HALF]).load(COL3), 0.0
    )
    v_scales = gl.where(
        col_valid, vs_smem.index(buf).reshape([2, HALF]).load(COL3), 0.0
    )
    scores = scores * (k_scales * qk_scale)[:, None, :]
    if tile_start + TILE_SIZE + query_seq_len - 1 > context_length:
        mask = row_valid[:, :, None] & col_valid[:, None, :]
        if IS_CAUSAL:
            causal_ext = query_seq_len - 1 - row_pos
            mask = mask & ((causal_ext[:, :, None] + cols[:, None, :]) < context_length)
        scores = gl.where(mask, scores, float("-inf"))

    tile_max = gl.max(scores, axis=2) * q_scale
    m_new = gl.maximum(m_i, tile_max)
    m_safe = gl.where(m_new == float("-inf"), 0.0, m_new)
    alpha = gl.exp2(m_i - m_safe)
    p = gl.exp2(scores * q_scale[:, :, None] - m_safe[:, :, None])
    l_i = l_i * alpha + gl.sum(p, axis=2)

    # One V factor per half and tile. acc holds the output divided by it.
    # A half without valid tokens keeps the previous factor.
    v_max = gl.max(v_scales, axis=1)
    new_factor = gl.where(v_max > 0.0, v_max * (1.0 / FP8_MAX_VALUE), v_factor)
    p = p * (v_scales * (1.0 / new_factor)[:, None])[:, None, :]

    # LDS V: [TILE / x, Dv, x] -> [2, HALF, Dv]
    v_tile = (
        v_smem.index(buf)
        .reshape([2, HALF // V_X, VALUE_HEAD_SIZE_POW2, V_X])
        .permute([0, 1, 3, 2])
        .reshape([2, HALF, VALUE_HEAD_SIZE_POW2])
        .load(DOT_V3)
    )
    ratio = gl.convert_layout(
        v_factor / new_factor, gl.SliceLayout(1, gl.SliceLayout(2, QK3))
    )
    corr = gl.convert_layout(alpha * ratio[:, None], gl.SliceLayout(2, PV3))
    p_dot = gl.convert_layout(p.to(q_dot.dtype), DOT_P3)
    # Rescale acc first and pass it as the WMMA accumulator.
    acc = gl.amd.gfx1250.wmma(p_dot, v_tile, acc * corr[:, :, None])
    return m_new, l_i, acc, new_factor


@gluon.jit
def _merge_pairs(
    m_i,
    l_i,
    acc,
    v_factor,
    BLOCK_M: gl.constexpr,
    VALUE_HEAD_SIZE_POW2: gl.constexpr,
    ROW_LAYOUT: gl.constexpr,
    OUT_LAYOUT: gl.constexpr,
    PV3: gl.constexpr,
):
    # Merge the two token halves once. Both halves write (acc * factor, m, l)
    # to LDS, then the warps read their rows of both halves.
    factor = gl.convert_layout(v_factor, gl.SliceLayout(1, gl.SliceLayout(2, PV3)))
    flat: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0])
    acc_smem = gl.allocate_shared_memory(
        gl.float32,
        [2 * BLOCK_M, VALUE_HEAD_SIZE_POW2],
        flat,
        gl.reshape(acc * factor[:, None, None], [2 * BLOCK_M, VALUE_HEAD_SIZE_POW2]),
    )
    vec: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[0])
    m_smem = gl.allocate_shared_memory(
        gl.float32, [2 * BLOCK_M], vec, gl.reshape(m_i, [2 * BLOCK_M])
    )
    l_smem = gl.allocate_shared_memory(
        gl.float32, [2 * BLOCK_M], vec, gl.reshape(l_i, [2 * BLOCK_M])
    )
    m0 = m_smem.slice(0, BLOCK_M).load(ROW_LAYOUT)
    m1 = m_smem.slice(BLOCK_M, BLOCK_M).load(ROW_LAYOUT)
    m_all = gl.maximum(m0, m1)
    m_safe = gl.where(m_all == float("-inf"), 0.0, m_all)
    w0 = gl.exp2(m0 - m_safe)
    w1 = gl.exp2(m1 - m_safe)
    l_all = (
        l_smem.slice(0, BLOCK_M).load(ROW_LAYOUT) * w0
        + l_smem.slice(BLOCK_M, BLOCK_M).load(ROW_LAYOUT) * w1
    )
    OUT_ROW: gl.constexpr = gl.SliceLayout(1, OUT_LAYOUT)
    out = (
        acc_smem.slice(0, BLOCK_M).load(OUT_LAYOUT)
        * gl.convert_layout(w0, OUT_ROW)[:, None]
        + acc_smem.slice(BLOCK_M, BLOCK_M).load(OUT_LAYOUT)
        * gl.convert_layout(w1, OUT_ROW)[:, None]
    )
    return m_all, l_all, out


@gluon.jit(repr=_pa_decode_gfx1250_repr)
def _pa_decode_gluon_gfx1250(
    exp_sums_ptr,  # [num_seqs, num_kv_heads, max_parts, query_length * group_size]
    max_logits_ptr,  # [num_seqs, num_kv_heads, max_parts, query_length * group_size]
    output_ptr,  # one-shot: [bs, qlen, kv_heads, group, Dv]; else [bs, kv_heads, parts, qlen * group, Dv]
    query_ptr,  # [bs, qlen, kv_heads, group, D]
    key_cache_ptr,
    value_cache_ptr,
    block_tables_ptr,
    context_lengths_ptr,
    softmax_scale,
    query_scale,
    key_scale,
    value_scale,
    sinks_ptr,
    stride_max_logits_seq,
    stride_max_logits_head,
    stride_max_logits_part,
    stride_output_0,
    stride_output_1,
    stride_output_2,
    stride_output_3,
    stride_query_bs,
    stride_query_qlen,
    stride_query_kv_head,
    stride_query_group_size,
    stride_key_head,
    stride_value_head,
    stride_block_table_seq,
    stride_query_scale_bs,
    stride_query_scale_qlen,
    stride_query_scale_kv_head,
    kv_scale_stride_0,
    kv_scale_stride_1,
    num_blocks,
    num_kv_heads,
    query_seq_len,
    query_group_size,
    head_size,
    value_head_size,
    final_output_ptr,
    stride_final_0,
    stride_final_1,
    stride_final_2,
    stride_final_3,
    COMPUTE_TYPE: gl.constexpr,
    QUERY_SEQ_LEN_POW2: gl.constexpr,
    ONE_QUERY_GROUP_SIZE_POW2: gl.constexpr,
    HEAD_SIZE: gl.constexpr,
    HEAD_SIZE_POW2: gl.constexpr,
    VALUE_HEAD_SIZE: gl.constexpr,
    VALUE_HEAD_SIZE_POW2: gl.constexpr,
    KV_BLOCK_SIZE: gl.constexpr,
    K_X: gl.constexpr,
    V_X: gl.constexpr,
    QUERY_QUANT_MODE: gl.constexpr,
    KV_QUANT_MODE: gl.constexpr,
    VALUE_TRANSPOSED: gl.constexpr,
    IS_CAUSAL: gl.constexpr,
    FP8_MAX_VALUE: gl.constexpr,
    SLIDING_WINDOW: gl.constexpr,
    ONE_SHOT: gl.constexpr,
    IS_HEAD1: gl.constexpr,
    BLOCK_M: gl.constexpr,
    TILE_SIZE: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    CLUSTER: gl.constexpr,
    WAVE_PAIRS: gl.constexpr = False,
):
    NUM_WARPS: gl.constexpr = 4
    WARP_SIZE: gl.constexpr = 32
    LOG2E: gl.constexpr = 1.4426950408889634
    LN2: gl.constexpr = 0.6931471805599453
    IS_FP8: gl.constexpr = COMPUTE_TYPE.is_fp8()
    # TDM loads a page slice per tile, or gathers whole small pages. Small
    # pages with padded head sizes use a register gather.
    KV_GATHER: gl.constexpr = TILE_SIZE > KV_BLOCK_SIZE
    USE_TDM: gl.constexpr = not KV_GATHER or (
        HEAD_SIZE_POW2 == HEAD_SIZE and VALUE_HEAD_SIZE_POW2 == VALUE_HEAD_SIZE
    )
    PAGES: gl.constexpr = TILE_SIZE // KV_BLOCK_SIZE if KV_GATHER else 1
    OUTPUT_DTYPE: gl.constexpr = output_ptr.dtype.element_ty

    # FP8 WMMA is [16, 16, 64/128] with k_width 16; 16-bit WMMA is [16, 16, 32].
    if IS_FP8:
        WMMA_K_QK: gl.constexpr = 128 if HEAD_SIZE_POW2 > 64 else 64
        WMMA_K_PV: gl.constexpr = 128 if TILE_SIZE > 64 else 64
        K_WIDTH: gl.constexpr = 16
    else:
        WMMA_K_QK: gl.constexpr = 32
        WMMA_K_PV: gl.constexpr = 32
        K_WIDTH: gl.constexpr = 8

    # With 64+ rows, warps split rows and the softmax stays inside a warp.
    # Else warps split N: tokens for QK, value head for PV.
    if BLOCK_M >= 16 * NUM_WARPS:
        WARP_BASES: gl.constexpr = [[1, 0], [2, 0]]
        DEFER_ROW_SUM: gl.constexpr = False
    else:
        WARP_BASES: gl.constexpr = [[0, 1], [0, 2]]
        DEFER_ROW_SUM: gl.constexpr = True
    QK_LAYOUT: gl.constexpr = gl.amd.AMDWMMALayout(
        version=3,
        transposed=True,
        instr_shape=[16, 16, WMMA_K_QK],
        warp_bases=WARP_BASES,
    )
    PV_LAYOUT: gl.constexpr = gl.amd.AMDWMMALayout(
        version=3,
        transposed=True,
        instr_shape=[16, 16, WMMA_K_PV],
        warp_bases=WARP_BASES,
    )
    DOT_Q_LAYOUT: gl.constexpr = gl.DotOperandLayout(0, QK_LAYOUT, K_WIDTH)
    DOT_K_LAYOUT: gl.constexpr = gl.DotOperandLayout(1, QK_LAYOUT, K_WIDTH)
    DOT_P_LAYOUT: gl.constexpr = gl.DotOperandLayout(0, PV_LAYOUT, K_WIDTH)
    DOT_V_LAYOUT: gl.constexpr = gl.DotOperandLayout(1, PV_LAYOUT, K_WIDTH)
    Q_LANES_D: gl.constexpr = min(WARP_SIZE, HEAD_SIZE_POW2 // 8)
    Q_LAYOUT: gl.constexpr = gl.BlockedLayout(
        size_per_thread=[1, 8],
        threads_per_warp=[WARP_SIZE // Q_LANES_D, Q_LANES_D],
        warps_per_cta=[NUM_WARPS, 1],
        order=[1, 0],
    )
    ROW_QK: gl.constexpr = gl.SliceLayout(1, QK_LAYOUT)
    ROW_PV: gl.constexpr = gl.SliceLayout(1, PV_LAYOUT)
    if WAVE_PAIRS:
        # FP8 64-row programs in wave pairs, as FlyDSL: warp 2 g + p owns rows
        # [32 g, 32 g + 32) and tokens [64 p, 64 p + 64) of each tile. Each
        # K/V read from LDS feeds two WMMAs, and each lane reads 32 scales.
        gl.static_assert(IS_FP8 and KV_QUANT_MODE == 1 and BLOCK_M == 64)
        gl.static_assert(TILE_SIZE == 128 and TILE_SIZE <= KV_BLOCK_SIZE)
        gl.static_assert(VALUE_TRANSPOSED and SLIDING_WINDOW == 0)
        gl.static_assert(HEAD_SIZE == 128 and VALUE_HEAD_SIZE == 128)
        # Axis 0 is the token half. Registers: M tile + 1, then the N tiles.
        QK3: gl.constexpr = gl.amd.AMDWMMALayout(
            version=3,
            transposed=True,
            warp_bases=[[1, 0, 0], [0, 2, 0]],
            reg_bases=[[0, 1, 0], [0, 0, 1], [0, 0, 2]],
            instr_shape=[16, 16, 128],
            rank=3,
        )
        PV3: gl.constexpr = gl.amd.AMDWMMALayout(
            version=3,
            transposed=True,
            warp_bases=[[1, 0, 0], [0, 2, 0]],
            reg_bases=[[0, 1, 0], [0, 0, 1], [0, 0, 2], [0, 0, 4]],
            instr_shape=[16, 16, 64],
            rank=3,
        )
        DOT_Q3: gl.constexpr = gl.DotOperandLayout(0, QK3, K_WIDTH)
        DOT_K3: gl.constexpr = gl.DotOperandLayout(1, QK3, K_WIDTH)
        DOT_P3: gl.constexpr = gl.DotOperandLayout(0, PV3, K_WIDTH)
        DOT_V3: gl.constexpr = gl.DotOperandLayout(1, PV3, K_WIDTH)
        ROW3: gl.constexpr = gl.SliceLayout(2, QK3)

    K_SMEM_LAYOUT: gl.constexpr = gl.SwizzledSharedLayout(
        vec=1, per_phase=1, max_phase=1, order=[2, 1, 0]
    )
    V_SMEM_LAYOUT: gl.constexpr = gl.SwizzledSharedLayout(
        vec=1,
        per_phase=1,
        max_phase=1,
        order=[3, 2, 1, 0] if VALUE_TRANSPOSED else [2, 1, 0],
    )

    # ==================== Program IDs ====================
    if CLUSTER > 1:
        # The CLUSTER CTAs (splits) of a sequence are one workgroup cluster on x.
        sequence_idx = gl.program_id(0) // CLUSTER
    else:
        sequence_idx = gl.program_id(0)
    if IS_HEAD1:
        # One KV head: program_id(1) selects a group of query positions.
        kv_head_idx = 0
        query_begin = gl.program_id(1) * QUERY_SEQ_LEN_POW2
    else:
        kv_head_idx = gl.program_id(1)
        query_begin = 0
    if CLUSTER > 1:
        split_idx = gl.program_id(0) % CLUSTER
        num_splits = CLUSTER
    else:
        split_idx = gl.program_id(2)
        num_splits = gl.num_programs(2)
    query_end = gl.minimum(query_seq_len, query_begin + QUERY_SEQ_LEN_POW2)

    context_length = gl.load(context_lengths_ptr + sequence_idx)

    # ==================== Tiles of this split ====================
    if SLIDING_WINDOW > 0:
        window_lo = context_length - SLIDING_WINDOW + 1
    else:
        window_lo = context_length * 0
    tile_lo = gl.maximum(window_lo, 0) // TILE_SIZE
    tile_hi = gl.cdiv(context_length, TILE_SIZE)
    tiles_per_split = gl.cdiv(tile_hi - tile_lo, num_splits)
    split_tile_start = tile_lo + split_idx * tiles_per_split
    split_tile_end = gl.minimum(tile_hi, split_tile_start + tiles_per_split)
    num_tiles = split_tile_end - split_tile_start

    # ==================== Rows: (query position, group head) ====================
    rows = gl.arange(0, BLOCK_M, layout=ROW_QK)
    row_pos = query_begin + rows // ONE_QUERY_GROUP_SIZE_POW2
    row_head = rows % ONE_QUERY_GROUP_SIZE_POW2
    row_valid = (row_pos < query_end) & (row_head < query_group_size)
    out_row = row_pos * query_group_size + row_head

    # ==================== Q ====================
    q_rows = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, Q_LAYOUT))
    q_cols = gl.arange(0, HEAD_SIZE_POW2, layout=gl.SliceLayout(0, Q_LAYOUT))
    q_pos = query_begin + q_rows // ONE_QUERY_GROUP_SIZE_POW2
    q_head = q_rows % ONE_QUERY_GROUP_SIZE_POW2
    q_row_valid = (q_pos < query_end) & (q_head < query_group_size)
    q_offsets = (
        sequence_idx.to(gl.int64) * stride_query_bs
        + kv_head_idx * stride_query_kv_head
        + q_pos[:, None] * stride_query_qlen
        + q_head[:, None] * stride_query_group_size
        + q_cols[None, :]
    )
    if WAVE_PAIRS:
        # Load Q once for each token half, [2, M, D], so that it needs no
        # 2D -> 3D conversion.
        Q3_LAYOUT: gl.constexpr = gl.BlockedLayout(
            [1, 1, 16], [1, 4, 8], [2, 2, 1], [2, 1, 0]
        )
        q_half = gl.arange(0, 2, layout=gl.SliceLayout(1, gl.SliceLayout(2, Q3_LAYOUT)))
        q_rows3 = gl.arange(
            0, BLOCK_M, layout=gl.SliceLayout(0, gl.SliceLayout(2, Q3_LAYOUT))
        )
        q_cols3 = gl.arange(
            0, HEAD_SIZE_POW2, layout=gl.SliceLayout(0, gl.SliceLayout(1, Q3_LAYOUT))
        )
        q_pos3 = query_begin + q_rows3 // ONE_QUERY_GROUP_SIZE_POW2
        q_head3 = q_rows3 % ONE_QUERY_GROUP_SIZE_POW2
        q_ok3 = (q_pos3 < query_end) & (q_head3 < query_group_size)
        q = gl.load(
            query_ptr
            + sequence_idx.to(gl.int64) * stride_query_bs
            + kv_head_idx * stride_query_kv_head
            + (q_pos3 * stride_query_qlen + q_head3 * stride_query_group_size)[
                None, :, None
            ]
            + q_cols3[None, None, :]
            + 0 * q_half[:, None, None],
            mask=q_ok3[None, :, None],
            other=0.0,
        )
    else:
        q = gl.load(
            query_ptr + q_offsets,
            mask=q_row_valid[:, None] & (q_cols[None, :] < head_size),
            other=0.0,
        )

    qk_scale = softmax_scale * LOG2E
    if QUERY_QUANT_MODE == 0:
        qk_scale = qk_scale * gl.load(query_scale).to(gl.float32)
    key_scale_value = 1.0
    value_scale_value = 1.0
    if KV_QUANT_MODE == 0:
        key_scale_value = gl.load(key_scale).to(gl.float32)
        value_scale_value = gl.load(value_scale).to(gl.float32)
        qk_scale = qk_scale * key_scale_value
    per_token_q_scale = gl.full([BLOCK_M], 1.0, dtype=gl.float32, layout=ROW_QK)
    if QUERY_QUANT_MODE == 1:
        q_scale_offsets = (
            sequence_idx * stride_query_scale_bs
            + row_pos * stride_query_scale_qlen
            + kv_head_idx * stride_query_scale_kv_head
            + row_head
        )
        per_token_q_scale = gl.load(
            query_scale + q_scale_offsets, mask=row_valid, other=1.0
        ).to(gl.float32)

    m_i = gl.full([BLOCK_M], float("-inf"), dtype=gl.float32, layout=ROW_QK)
    if DEFER_ROW_SUM:
        # Per-column partial row sums; reduced once after the loop.
        l_acc = gl.zeros([BLOCK_M, TILE_SIZE], dtype=gl.float32, layout=QK_LAYOUT)
    else:
        l_acc = gl.full([BLOCK_M], 0.0, dtype=gl.float32, layout=ROW_QK)
    acc = gl.zeros([BLOCK_M, VALUE_HEAD_SIZE_POW2], dtype=gl.float32, layout=PV_LAYOUT)
    if WAVE_PAIRS:
        # State per (token half, row); the halves merge after the loop.
        m3 = gl.full([2, BLOCK_M], float("-inf"), gl.float32, ROW3)
        l3 = gl.zeros([2, BLOCK_M], gl.float32, ROW3)
        acc3 = gl.zeros([2, BLOCK_M, VALUE_HEAD_SIZE_POW2], gl.float32, PV3)
        v_factor3 = gl.full(
            [2], 1.0, gl.float32, gl.SliceLayout(1, gl.SliceLayout(1, QK3))
        )
        # Rows of both halves, computed in ROW3: no layout conversion.
        rows3 = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(0, ROW3))[None, :] + 0 * (
            gl.arange(0, 2, layout=gl.SliceLayout(1, ROW3))[:, None]
        )
        row_pos3 = query_begin + rows3 // ONE_QUERY_GROUP_SIZE_POW2
        row_head3 = rows3 % ONE_QUERY_GROUP_SIZE_POW2
        row_valid3 = (row_pos3 < query_end) & (row_head3 < query_group_size)
        q_scale3 = gl.full([2, BLOCK_M], 1.0, gl.float32, ROW3)
        if QUERY_QUANT_MODE == 1:
            q_scale3 = gl.load(
                query_scale
                + sequence_idx * stride_query_scale_bs
                + row_pos3 * stride_query_scale_qlen
                + kv_head_idx * stride_query_scale_kv_head
                + row_head3,
                mask=row_valid3,
                other=1.0,
            ).to(gl.float32)
    if DEFER_ROW_SUM:
        # Per-warp partial row maxima (and V scale maxima) for the exchange.
        if KV_QUANT_MODE == 1 and IS_FP8:
            stats_smem = gl.allocate_shared_memory(
                gl.float32,
                [BLOCK_M, NUM_WARPS, 2],
                gl.SwizzledSharedLayout(
                    vec=1, per_phase=1, max_phase=1, order=[2, 1, 0]
                ),
            )
        else:
            stats_smem = gl.allocate_shared_memory(
                gl.float32,
                [BLOCK_M, NUM_WARPS],
                gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[1, 0]),
            )
    else:
        stats_smem = None
    if KV_QUANT_MODE == 1 and not WAVE_PAIRS:
        # K and V per-token scales of one tile, for the layout exchange.
        scale_smem = gl.allocate_shared_memory(
            gl.float32,
            [TILE_SIZE, 2],
            gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[1, 0]),
        )
    else:
        scale_smem = None

    block_tables_base = (
        block_tables_ptr + sequence_idx.to(gl.int64) * stride_block_table_seq
    )
    last_page = gl.maximum(gl.cdiv(context_length, KV_BLOCK_SIZE) - 1, 0)

    if num_tiles > 0 and USE_TDM:
        # ==================== TDM descriptors ====================
        GATHER_LAYOUT: gl.constexpr = gl.SwizzledSharedLayout(
            vec=1, per_phase=1, max_phase=1, order=[1, 0]
        )
        if KV_GATHER:
            # One row per (page, kv head): [blocks * kv_heads, page * head size]
            k_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
                base=key_cache_ptr,
                shape=(num_blocks * num_kv_heads, KV_BLOCK_SIZE * HEAD_SIZE),
                strides=(stride_key_head, 1),
                block_shape=(PAGES, KV_BLOCK_SIZE * HEAD_SIZE),
                layout=GATHER_LAYOUT,
            )
            k_smem = gl.allocate_shared_memory(
                key_cache_ptr.dtype.element_ty,
                [NUM_BUFFERS, PAGES, KV_BLOCK_SIZE * HEAD_SIZE],
                GATHER_LAYOUT,
            )
            v_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
                base=value_cache_ptr,
                shape=(num_blocks * num_kv_heads, KV_BLOCK_SIZE * VALUE_HEAD_SIZE),
                strides=(stride_value_head, 1),
                block_shape=(PAGES, KV_BLOCK_SIZE * VALUE_HEAD_SIZE),
                layout=GATHER_LAYOUT,
            )
            v_smem = gl.allocate_shared_memory(
                value_cache_ptr.dtype.element_ty,
                [NUM_BUFFERS, PAGES, KV_BLOCK_SIZE * VALUE_HEAD_SIZE],
                GATHER_LAYOUT,
            )
        else:
            # K: [blocks * kv_heads, D / x, KV_BLOCK_SIZE * x]; padded D reads zeros.
            k_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
                base=key_cache_ptr,
                shape=(
                    num_blocks * num_kv_heads,
                    head_size // K_X,
                    KV_BLOCK_SIZE * K_X,
                ),
                strides=(stride_key_head, KV_BLOCK_SIZE * K_X, 1),
                block_shape=(1, HEAD_SIZE_POW2 // K_X, TILE_SIZE * K_X),
                layout=K_SMEM_LAYOUT,
            )
            k_smem = gl.allocate_shared_memory(
                key_cache_ptr.dtype.element_ty,
                [NUM_BUFFERS, 1, HEAD_SIZE_POW2 // K_X, TILE_SIZE * K_X],
                K_SMEM_LAYOUT,
            )
            if VALUE_TRANSPOSED:
                # V: [blocks * kv_heads, KV_BLOCK_SIZE / x, Dv, x]
                v_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
                    base=value_cache_ptr,
                    shape=(
                        num_blocks * num_kv_heads,
                        KV_BLOCK_SIZE // V_X,
                        value_head_size,
                        V_X,
                    ),
                    strides=(stride_value_head, value_head_size * V_X, V_X, 1),
                    block_shape=(1, TILE_SIZE // V_X, VALUE_HEAD_SIZE_POW2, V_X),
                    layout=V_SMEM_LAYOUT,
                )
                v_smem = gl.allocate_shared_memory(
                    value_cache_ptr.dtype.element_ty,
                    [NUM_BUFFERS, 1, TILE_SIZE // V_X, VALUE_HEAD_SIZE_POW2, V_X],
                    V_SMEM_LAYOUT,
                )
            else:
                # V: [blocks * kv_heads, Dv, KV_BLOCK_SIZE]
                v_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
                    base=value_cache_ptr,
                    shape=(num_blocks * num_kv_heads, value_head_size, KV_BLOCK_SIZE),
                    strides=(stride_value_head, KV_BLOCK_SIZE, 1),
                    block_shape=(1, VALUE_HEAD_SIZE_POW2, TILE_SIZE),
                    layout=V_SMEM_LAYOUT,
                )
                v_smem = gl.allocate_shared_memory(
                    value_cache_ptr.dtype.element_ty,
                    [NUM_BUFFERS, 1, VALUE_HEAD_SIZE_POW2, TILE_SIZE],
                    V_SMEM_LAYOUT,
                )

        # Per-token KV scales with warps on columns (up to 32 rows) or in wave
        # pairs: TDM loads into LDS next to K and V, which removes the register
        # path and its LDS exchange. With warps on rows only, the register path
        # is faster.
        SCALE_TDM: gl.constexpr = KV_QUANT_MODE == 1 and (DEFER_ROW_SUM or WAVE_PAIRS)
        SCALE_REG_MODE: gl.constexpr = -1 if SCALE_TDM else KV_QUANT_MODE
        ks_desc = k_desc
        vs_desc = v_desc
        ks_smem = k_smem
        vs_smem = v_smem
        if SCALE_TDM:
            SCALE_ROWS: gl.constexpr = PAGES if KV_GATHER else 1
            SCALE_COLS: gl.constexpr = KV_BLOCK_SIZE if KV_GATHER else TILE_SIZE
            SCALE_SMEM_LAYOUT: gl.constexpr = gl.SwizzledSharedLayout(
                vec=1, per_phase=1, max_phase=1, order=[1, 0]
            )
            # Rows are (page, KV head) as for K and V; columns are page tokens.
            ks_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
                base=key_scale,
                shape=(num_blocks * num_kv_heads, KV_BLOCK_SIZE),
                strides=(kv_scale_stride_1, 1),
                block_shape=(SCALE_ROWS, SCALE_COLS),
                layout=SCALE_SMEM_LAYOUT,
            )
            vs_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
                base=value_scale,
                shape=(num_blocks * num_kv_heads, KV_BLOCK_SIZE),
                strides=(kv_scale_stride_1, 1),
                block_shape=(SCALE_ROWS, SCALE_COLS),
                layout=SCALE_SMEM_LAYOUT,
            )
            ks_smem = gl.allocate_shared_memory(
                gl.float32, [NUM_BUFFERS, SCALE_ROWS, SCALE_COLS], SCALE_SMEM_LAYOUT
            )
            vs_smem = gl.allocate_shared_memory(
                gl.float32, [NUM_BUFFERS, SCALE_ROWS, SCALE_COLS], SCALE_SMEM_LAYOUT
            )

        # TDM ops each warp issues per tile: all warps issue K, V and the scales.
        TDM_OPS: gl.constexpr = 4 if SCALE_TDM else 2

        # ==================== Prologue: NUM_BUFFERS tiles in flight ====================
        for j in gl.static_range(NUM_BUFFERS):
            if j < num_tiles:
                _issue_tile_load(
                    split_tile_start + j, j, k_desc, v_desc, k_smem, v_smem,
                    block_tables_base, last_page, num_kv_heads, kv_head_idx,
                    KV_BLOCK_SIZE, TILE_SIZE, K_X, V_X, VALUE_TRANSPOSED, KV_GATHER,
                    ks_desc, vs_desc, ks_smem, vs_smem, SCALE_TDM,
                )  # fmt: skip
        # Q was loaded before the KV TDM loads: convert it now, so that its
        # load and the first KV loads are in flight together.
        if WAVE_PAIRS:
            # Both token halves use all rows of Q: [M, D] -> [2, M, D].
            q_dot = gl.convert_layout(q.to(COMPUTE_TYPE), DOT_Q3)
        else:
            q_dot = gl.convert_layout(q.to(COMPUTE_TYPE), DOT_Q_LAYOUT)
        # Per-token scales: page ids two tiles ahead, scale loads one tile
        # ahead, conversion when the tile is processed.
        scale_pages = _load_scale_pages(
            split_tile_start,
            block_tables_base,
            last_page,
            SCALE_REG_MODE,
            KV_BLOCK_SIZE,
            TILE_SIZE,
        )
        k_raw, v_raw = _load_kv_scales(
            split_tile_start,
            scale_pages,
            context_length,
            key_scale,
            value_scale,
            kv_scale_stride_0,
            kv_scale_stride_1,
            kv_head_idx,
            SCALE_REG_MODE,
            KV_BLOCK_SIZE,
            TILE_SIZE,
        )
        scale_pages = _load_scale_pages(
            split_tile_start + 1,
            block_tables_base,
            last_page,
            SCALE_REG_MODE,
            KV_BLOCK_SIZE,
            TILE_SIZE,
        )

        # ==================== Main loop: the next NUM_BUFFERS - 1 tiles are in flight ====================
        for i in range(num_tiles - (NUM_BUFFERS - 1)):
            tile_idx = split_tile_start + i
            k_scales, v_scales = _scales_to_columns(
                k_raw, v_raw, scale_smem, SCALE_REG_MODE, QK_LAYOUT
            )
            k_raw, v_raw = _load_kv_scales(
                tile_idx + 1,
                scale_pages,
                context_length,
                key_scale,
                value_scale,
                kv_scale_stride_0,
                kv_scale_stride_1,
                kv_head_idx,
                SCALE_REG_MODE,
                KV_BLOCK_SIZE,
                TILE_SIZE,
            )
            scale_pages = _load_scale_pages(
                tile_idx + 2,
                block_tables_base,
                last_page,
                SCALE_REG_MODE,
                KV_BLOCK_SIZE,
                TILE_SIZE,
            )
            gl.amd.gfx1250.tdm.async_wait(TDM_OPS * (NUM_BUFFERS - 1))
            if WAVE_PAIRS:
                m3, l3, acc3, v_factor3 = _process_pair_tile(
                    tile_idx, i % NUM_BUFFERS, q_dot, q_scale3, m3, l3, acc3,
                    v_factor3, k_smem, v_smem, ks_smem, vs_smem, context_length,
                    qk_scale, row_valid3, row_pos3, query_seq_len,
                    HEAD_SIZE_POW2, VALUE_HEAD_SIZE_POW2, TILE_SIZE, K_X, V_X,
                    FP8_MAX_VALUE, IS_CAUSAL, False,
                    QK3, PV3, DOT_K3, DOT_P3, DOT_V3,
                )  # fmt: skip
            else:
                if SCALE_TDM:
                    k_scales, v_scales = _read_tile_scales(
                        ks_smem,
                        vs_smem,
                        i % NUM_BUFFERS,
                        tile_idx,
                        context_length,
                        TILE_SIZE,
                        QK_LAYOUT,
                    )
                m_i, l_acc, acc = _process_tile(
                    tile_idx, i % NUM_BUFFERS, None, None, k_scales, v_scales, q_dot,
                    m_i, l_acc, acc, k_smem, v_smem, stats_smem, block_tables_base, last_page, context_length,
                    window_lo, qk_scale, row_valid, row_pos, per_token_q_scale,
                    key_scale_value, value_scale_value, kv_head_idx, query_seq_len,
                    COMPUTE_TYPE, BLOCK_M, HEAD_SIZE_POW2, VALUE_HEAD_SIZE_POW2,
                    KV_BLOCK_SIZE, TILE_SIZE, K_X, V_X, VALUE_TRANSPOSED,
                    QUERY_QUANT_MODE, KV_QUANT_MODE, IS_FP8, FP8_MAX_VALUE, IS_CAUSAL,
                    SLIDING_WINDOW, False, True, KV_GATHER,
                    QK_LAYOUT, PV_LAYOUT, DOT_K_LAYOUT, DOT_P_LAYOUT, DOT_V_LAYOUT,
                    DEFER_ROW_SUM,
                )  # fmt: skip
            if i + NUM_BUFFERS < num_tiles:
                _issue_tile_load(
                    tile_idx + NUM_BUFFERS, i % NUM_BUFFERS, k_desc, v_desc, k_smem,
                    v_smem, block_tables_base, last_page, num_kv_heads, kv_head_idx,
                    KV_BLOCK_SIZE, TILE_SIZE, K_X, V_X, VALUE_TRANSPOSED, KV_GATHER,
                    ks_desc, vs_desc, ks_smem, vs_smem, SCALE_TDM,
                )  # fmt: skip

        # ==================== Epilogue: the last NUM_BUFFERS - 1 tiles ====================
        for j in gl.static_range(NUM_BUFFERS - 1):
            i = num_tiles - (NUM_BUFFERS - 1) + j
            if i >= 0:
                k_scales, v_scales = _scales_to_columns(
                    k_raw, v_raw, scale_smem, SCALE_REG_MODE, QK_LAYOUT
                )
                k_raw, v_raw = _load_kv_scales(
                    split_tile_start + i + 1,
                    scale_pages,
                    context_length,
                    key_scale,
                    value_scale,
                    kv_scale_stride_0,
                    kv_scale_stride_1,
                    kv_head_idx,
                    SCALE_REG_MODE,
                    KV_BLOCK_SIZE,
                    TILE_SIZE,
                )
                scale_pages = _load_scale_pages(
                    split_tile_start + i + 2,
                    block_tables_base,
                    last_page,
                    SCALE_REG_MODE,
                    KV_BLOCK_SIZE,
                    TILE_SIZE,
                )
                gl.amd.gfx1250.tdm.async_wait(TDM_OPS * (NUM_BUFFERS - 2 - j))
                if WAVE_PAIRS:
                    # The last tile can hold slots past the context: mask V.
                    m3, l3, acc3, v_factor3 = _process_pair_tile(
                        split_tile_start + i, i % NUM_BUFFERS, q_dot, q_scale3, m3,
                        l3, acc3, v_factor3, k_smem, v_smem, ks_smem, vs_smem,
                        context_length, qk_scale, row_valid3, row_pos3,
                        query_seq_len, HEAD_SIZE_POW2, VALUE_HEAD_SIZE_POW2,
                        TILE_SIZE, K_X, V_X, FP8_MAX_VALUE, IS_CAUSAL,
                        j == NUM_BUFFERS - 2,
                        QK3, PV3, DOT_K3, DOT_P3, DOT_V3,
                    )  # fmt: skip
                else:
                    if SCALE_TDM:
                        k_scales, v_scales = _read_tile_scales(
                            ks_smem,
                            vs_smem,
                            i % NUM_BUFFERS,
                            split_tile_start + i,
                            context_length,
                            TILE_SIZE,
                            QK_LAYOUT,
                        )
                    # The last tile can hold slots past the context: mask V.
                    m_i, l_acc, acc = _process_tile(
                        split_tile_start + i, i % NUM_BUFFERS, None, None, k_scales,
                        v_scales, q_dot, m_i, l_acc, acc, k_smem, v_smem, stats_smem, block_tables_base, last_page, context_length,
                    window_lo, qk_scale, row_valid, row_pos, per_token_q_scale,
                    key_scale_value, value_scale_value, kv_head_idx, query_seq_len,
                    COMPUTE_TYPE, BLOCK_M, HEAD_SIZE_POW2, VALUE_HEAD_SIZE_POW2,
                    KV_BLOCK_SIZE, TILE_SIZE, K_X, V_X, VALUE_TRANSPOSED,
                    QUERY_QUANT_MODE, KV_QUANT_MODE, IS_FP8, FP8_MAX_VALUE, IS_CAUSAL,
                    SLIDING_WINDOW,
                        j == NUM_BUFFERS - 2, True, KV_GATHER,
                        QK_LAYOUT, PV_LAYOUT, DOT_K_LAYOUT, DOT_P_LAYOUT, DOT_V_LAYOUT,
                    DEFER_ROW_SUM,
                    )  # fmt: skip
    elif not USE_TDM and num_tiles > 0:
        q_dot = gl.convert_layout(q.to(COMPUTE_TYPE), DOT_Q_LAYOUT)
        # ==================== Small pages: register gather ====================
        # Issue the loads of tile i+1 before the math of tile i.
        k_next, v_next = _gather_kv_tile(
            split_tile_start * TILE_SIZE, key_cache_ptr, value_cache_ptr,
            block_tables_base, last_page, context_length, num_kv_heads,
            kv_head_idx, stride_key_head, stride_value_head, head_size,
            value_head_size, HEAD_SIZE_POW2, VALUE_HEAD_SIZE_POW2,
            KV_BLOCK_SIZE, TILE_SIZE, K_X, V_X, VALUE_TRANSPOSED,
        )  # fmt: skip
        scale_pages = _load_scale_pages(
            split_tile_start,
            block_tables_base,
            last_page,
            KV_QUANT_MODE,
            KV_BLOCK_SIZE,
            TILE_SIZE,
        )
        k_raw, v_raw = _load_kv_scales(
            split_tile_start,
            scale_pages,
            context_length,
            key_scale,
            value_scale,
            kv_scale_stride_0,
            kv_scale_stride_1,
            kv_head_idx,
            KV_QUANT_MODE,
            KV_BLOCK_SIZE,
            TILE_SIZE,
        )
        scale_pages = _load_scale_pages(
            split_tile_start + 1,
            block_tables_base,
            last_page,
            KV_QUANT_MODE,
            KV_BLOCK_SIZE,
            TILE_SIZE,
        )
        for i in range(num_tiles):
            tile_idx = split_tile_start + i
            k_cur = k_next
            v_cur = v_next
            k_scales, v_scales = _scales_to_columns(
                k_raw, v_raw, scale_smem, KV_QUANT_MODE, QK_LAYOUT
            )
            next_tile = gl.minimum(tile_idx + 1, split_tile_end - 1)
            k_next, v_next = _gather_kv_tile(
                next_tile * TILE_SIZE, key_cache_ptr, value_cache_ptr,
                block_tables_base, last_page, context_length, num_kv_heads,
                kv_head_idx, stride_key_head, stride_value_head, head_size,
                value_head_size, HEAD_SIZE_POW2, VALUE_HEAD_SIZE_POW2,
                KV_BLOCK_SIZE, TILE_SIZE, K_X, V_X, VALUE_TRANSPOSED,
            )  # fmt: skip
            k_raw, v_raw = _load_kv_scales(
                tile_idx + 1,
                scale_pages,
                context_length,
                key_scale,
                value_scale,
                kv_scale_stride_0,
                kv_scale_stride_1,
                kv_head_idx,
                KV_QUANT_MODE,
                KV_BLOCK_SIZE,
                TILE_SIZE,
            )
            scale_pages = _load_scale_pages(
                tile_idx + 2,
                block_tables_base,
                last_page,
                KV_QUANT_MODE,
                KV_BLOCK_SIZE,
                TILE_SIZE,
            )
            m_i, l_acc, acc = _process_tile(
                tile_idx, 0, gl.convert_layout(k_cur, DOT_K_LAYOUT),
                gl.convert_layout(v_cur, DOT_V_LAYOUT), k_scales, v_scales, q_dot,
                m_i, l_acc, acc, None, None, stats_smem, block_tables_base, last_page, context_length,
                window_lo, qk_scale, row_valid, row_pos, per_token_q_scale,
                key_scale_value, value_scale_value, kv_head_idx, query_seq_len,
                COMPUTE_TYPE, BLOCK_M, HEAD_SIZE_POW2, VALUE_HEAD_SIZE_POW2,
                KV_BLOCK_SIZE, TILE_SIZE, K_X, V_X, VALUE_TRANSPOSED,
                QUERY_QUANT_MODE, KV_QUANT_MODE, IS_FP8, FP8_MAX_VALUE, IS_CAUSAL,
                SLIDING_WINDOW, False, False, False,
                QK_LAYOUT, PV_LAYOUT, DOT_K_LAYOUT, DOT_P_LAYOUT, DOT_V_LAYOUT,
                DEFER_ROW_SUM,
            )  # fmt: skip

    if WAVE_PAIRS:
        m_i, l_acc, acc = _merge_pairs(
            m3, l3, acc3, v_factor3, BLOCK_M, VALUE_HEAD_SIZE_POW2, ROW_QK,
            PV_LAYOUT, PV3,
        )  # fmt: skip
    if DEFER_ROW_SUM:
        l_i = gl.sum(l_acc, axis=1)
    else:
        l_i = l_acc

    # ==================== Output ====================
    out_cols = gl.arange(0, VALUE_HEAD_SIZE_POW2, layout=gl.SliceLayout(0, PV_LAYOUT))
    out_pos = gl.convert_layout(row_pos, ROW_PV)
    out_head = gl.convert_layout(row_head, ROW_PV)
    out_mask = gl.convert_layout(row_valid, ROW_PV)[:, None] & (
        out_cols[None, :] < value_head_size
    )
    if ONE_SHOT:
        if sinks_ptr is not None:
            sinks = gl.load(
                sinks_ptr + kv_head_idx * query_group_size + row_head,
                mask=row_valid,
                other=float("-inf"),
            ).to(gl.float32)
            m_safe = gl.where(m_i == float("-inf"), 0.0, m_i)
            l_i = l_i + gl.exp2(sinks * LOG2E - m_safe)
        l_safe = gl.where(l_i > 0.0, l_i, 1.0)
        acc = acc * gl.convert_layout(1.0 / l_safe, ROW_PV)[:, None]
        out_offsets = (
            sequence_idx.to(gl.int64) * stride_output_0
            + out_pos[:, None] * stride_output_1
            + kv_head_idx * stride_output_2
            + out_head[:, None] * stride_output_3
            + out_cols[None, :]
        )
        gl.store(output_ptr + out_offsets, acc.to(OUTPUT_DTYPE), mask=out_mask)
    else:
        l_safe = gl.where(l_i > 0.0, l_i, 1.0)
        acc = acc * gl.convert_layout(1.0 / l_safe, ROW_PV)[:, None]
        out_offsets = (
            sequence_idx.to(gl.int64) * stride_output_0
            + kv_head_idx * stride_output_1
            + split_idx * stride_output_2
            + gl.convert_layout(out_row, ROW_PV)[:, None] * stride_output_3
            + out_cols[None, :]
        )
        gl.store(output_ptr + out_offsets, acc.to(OUTPUT_DTYPE), mask=out_mask)
        # The reduce kernel expects the max logit in natural-log units.
        ml_offsets = (
            sequence_idx * stride_max_logits_seq
            + kv_head_idx * stride_max_logits_head
            + split_idx * stride_max_logits_part
            + out_row
        )
        gl.store(max_logits_ptr + ml_offsets, m_i * LN2, mask=row_valid)
        gl.store(exp_sums_ptr + ml_offsets, l_i, mask=row_valid)
        if CLUSTER > 1:
            # Merge the partials in the cluster, not in a reduce kernel.
            # CTA p writes rows [p * MERGE_ROWS, (p + 1) * MERGE_ROWS).
            _cluster_sync()
            MERGE_ROWS: gl.constexpr = (BLOCK_M + CLUSTER - 1) // CLUSTER
            MERGE_TD: gl.constexpr = min(32, VALUE_HEAD_SIZE_POW2 // 8)
            # [merge rows, cluster partials, value columns]: one load for all
            # rows of this CTA, so they share one memory round trip.
            M3: gl.constexpr = gl.BlockedLayout(
                [1, 1, 8], [1, 32 // MERGE_TD, MERGE_TD], [1, NUM_WARPS, 1], [2, 1, 0]
            )
            MS: gl.constexpr = gl.SliceLayout(2, M3)
            MO: gl.constexpr = gl.SliceLayout(1, M3)
            m_rows = split_idx * MERGE_ROWS + gl.arange(
                0, MERGE_ROWS, layout=gl.SliceLayout(1, MS)
            )
            parts = gl.arange(0, CLUSTER, layout=gl.SliceLayout(0, MS))
            m_cols = gl.arange(
                0, VALUE_HEAD_SIZE_POW2, layout=gl.SliceLayout(0, gl.SliceLayout(1, M3))
            )
            m_pos = query_begin + m_rows // ONE_QUERY_GROUP_SIZE_POW2
            m_head = m_rows % ONE_QUERY_GROUP_SIZE_POW2
            m_ok = (
                (m_rows < BLOCK_M) & (m_pos < query_end) & (m_head < query_group_size)
            )
            m_orow = gl.where(m_ok, m_pos * query_group_size + m_head, 0)
            stat = (
                sequence_idx * stride_max_logits_seq
                + kv_head_idx * stride_max_logits_head
                + parts[None, :] * stride_max_logits_part
                + m_orow[:, None]
            )
            p_max = gl.load(max_logits_ptr + stat)
            p_sum = gl.load(exp_sums_ptr + stat)
            p_out = gl.load(
                output_ptr
                + sequence_idx.to(gl.int64) * stride_output_0
                + kv_head_idx * stride_output_1
                + parts[None, :, None] * stride_output_2
                + m_orow[:, None, None] * stride_output_3
                + m_cols[None, None, :],
                mask=(m_cols < value_head_size)[None, None, :],
                other=0.0,
            )
            g_max = gl.max(p_max, axis=1)
            g_max = gl.where(g_max == float("-inf"), 0.0, g_max)
            weight = gl.exp(p_max - g_max[:, None]) * p_sum
            denom = gl.sum(weight, axis=1)
            merged = gl.sum(p_out.to(gl.float32) * weight[:, :, None], axis=1)
            denom = gl.convert_layout(
                gl.where(denom > 0.0, denom, 1.0), gl.SliceLayout(1, MO)
            )
            merged = merged / denom[:, None]
            o_rows = split_idx * MERGE_ROWS + gl.arange(
                0, MERGE_ROWS, layout=gl.SliceLayout(1, MO)
            )
            o_cols = gl.arange(0, VALUE_HEAD_SIZE_POW2, layout=gl.SliceLayout(0, MO))
            o_pos = query_begin + o_rows // ONE_QUERY_GROUP_SIZE_POW2
            o_head = o_rows % ONE_QUERY_GROUP_SIZE_POW2
            o_ok = (
                (o_rows < BLOCK_M) & (o_pos < query_end) & (o_head < query_group_size)
            )
            gl.store(
                final_output_ptr
                + sequence_idx.to(gl.int64) * stride_final_0
                + o_pos[:, None] * stride_final_1
                + kv_head_idx * stride_final_2
                + o_head[:, None] * stride_final_3
                + o_cols[None, :],
                merged.to(final_output_ptr.dtype.element_ty),
                mask=o_ok[:, None] & (o_cols < value_head_size)[None, :],
            )
