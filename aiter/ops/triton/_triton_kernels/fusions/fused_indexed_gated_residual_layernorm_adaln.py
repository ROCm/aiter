# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
from bisect import bisect_right

import triton
import triton.language as tl

from aiter.ops.triton._triton_kernels.common.rmsnorm import _inverse_rms
from aiter.ops.triton._triton_kernels.fusions.indexed_table import (
    _gather_indexed_rows,
    _load_block_indices,
)
from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr
from aiter.ops.triton.utils.config_utils import (
    USE_LRU_CACHE,
    load_config_json,
    resolve_config_dir,
    select_leq_config,
)

_fused_indexed_gated_residual_layernorm_adaln_repr = make_kernel_repr(
    "_fused_indexed_gated_residual_layernorm_adaln_kernel",
    [
        "BLOCK_M",
        "BLOCK_N",
        "SINGLE_TILE",
        "HAS_GATE",
        "ROUND_INTERMEDIATE",
        "HAS_WEIGHT",
        "HAS_BIAS",
        "RMS_NORM",
        "BROADCAST_GATE",
        "num_warps",
        "waves_per_eu",
    ],
)


def _interval_starts(table: dict, axis: str) -> list[int]:
    """A GEQ bound starts an interval. A LEQ bound ends one."""
    starts = {0}
    for key in table:
        for part in key.split("."):
            if part.startswith(f"{axis}_LEQ_"):
                starts.add(int(part.rsplit("_", 1)[1]) + 1)
            elif part.startswith(f"{axis}_GEQ_"):
                starts.add(int(part.rsplit("_", 1)[1]))
    return sorted(starts)


@functools.lru_cache(maxsize=None if USE_LRU_CACHE else 0)
def _config_index(config_dir: str):
    """Keep the interval boundaries and cached decisions tied to one JSON table."""
    path = f"{config_dir}/DEFAULT.json"
    table = load_config_json(path)
    rows = _interval_starts(table, "M")
    widths = _interval_starts(table, "N")

    @functools.lru_cache(maxsize=1024 if USE_LRU_CACHE else 0)
    def select(row, width, residual_bits, broadcast_gate, rms_norm, round_intermediate):
        # The shared selector gives the same answer anywhere in an interval.
        return select_leq_config(
            table,
            axes=("N", "M", "RESBITS", "LAYERSCALE", "RMS", "ROUND"),
            N=widths[width - 1],
            M=rows[row - 1],
            RESBITS=residual_bits,
            LAYERSCALE=broadcast_gate,
            RMS=rms_norm,
            ROUND=round_intermediate,
        )

    # Repeated shapes skip both searches. A miss still shares the interval
    # decision with other shapes, even when the exact-shape cache churns.
    @functools.lru_cache(maxsize=1024 if USE_LRU_CACHE else 0)
    def lookup(M, N, residual_bits, broadcast_gate, rms_norm, round_intermediate):
        return select(
            bisect_right(rows, M),
            bisect_right(widths, N),
            residual_bits,
            broadcast_gate,
            rms_norm,
            round_intermediate,
        )

    return path, table, lookup


def _get_config(
    M: int,
    N: int,
    residual_bits: int,
    broadcast_gate: bool,
    rms_norm: bool,
    round_intermediate: bool,
) -> dict:
    """Select by width and row count, then by residual precision and mode.

    LAYERSCALE, RMS and ROUND are boolean axes. Unqualified buckets match
    both values, so a table can specialize just one mode at a given shape.
    """
    config_dir = resolve_config_dir(
        "fusions", "FUSED_INDEXED_GATED_RESIDUAL_LAYERNORM_ADALN"
    )
    path, table, lookup = _config_index(config_dir)
    if USE_LRU_CACHE and table is not load_config_json(path):
        _config_index.cache_clear()
        _, _, lookup = _config_index(config_dir)
    return lookup(
        M, N, residual_bits, broadcast_gate, rms_norm, round_intermediate
    ).copy()


@triton.jit
def _store_residual_tile(
    residual_ptr,
    x_ptr,
    gate_ptr,
    h_ptr,
    stride_residual_row,
    stride_x_row,
    stride_gate_row,
    stride_h_row,
    rows64,
    cols,
    row_mask,
    col_mask,
    idx,
    first,
    uniform,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_GATE: tl.constexpr,
    ROUND_INTERMEDIATE: tl.constexpr,
    BROADCAST_GATE: tl.constexpr,
):
    mask = row_mask[:, None] & col_mask[None, :]
    residual = tl.load(
        residual_ptr + rows64[:, None] * stride_residual_row + cols[None, :],
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    x = tl.load(
        x_ptr + rows64[:, None] * stride_x_row + cols[None, :],
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    if HAS_GATE:
        if BROADCAST_GATE:
            gate = tl.load(gate_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)[
                None, :
            ]
        else:
            gate = _gather_indexed_rows(
                gate_ptr,
                stride_gate_row,
                idx,
                first,
                uniform,
                cols,
                row_mask,
                col_mask,
                BLOCK_M,
                BLOCK_N,
            )
        x = gate * x
        if ROUND_INTERMEDIATE:
            # The eager `residual + gate[idx] * x` stores the product before
            # adding it. Reproduce that when bit-comparability matters more.
            x = x.to(h_ptr.dtype.element_ty).to(tl.float32)
    h = (residual + x).to(h_ptr.dtype.element_ty)
    tl.store(h_ptr + rows64[:, None] * stride_h_row + cols[None, :], h, mask=mask)
    return h


@triton.jit(repr=_fused_indexed_gated_residual_layernorm_adaln_repr)
def _fused_indexed_gated_residual_layernorm_adaln_kernel(
    out_ptr,
    h_ptr,
    residual_ptr,
    x_ptr,
    gate_ptr,
    shift_ptr,
    scale_ptr,
    w_ptr,
    b_ptr,
    idx_ptr,
    M,
    N,
    stride_residual_row,
    stride_x_row,
    stride_h_row,
    stride_out_row,
    stride_gate_row,
    stride_shift_row,
    stride_scale_row,
    eps,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SINGLE_TILE: tl.constexpr,
    HAS_GATE: tl.constexpr,
    ROUND_INTERMEDIATE: tl.constexpr,
    BROADCAST_GATE: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    RMS_NORM: tl.constexpr,
):
    """h[m]   = residual[m] + gate[idx[m]] * x[m]          (gate = 1 without HAS_GATE)
    out[m] = norm(h[m]) * (1 + scale[idx[m]]) + shift[idx[m]]

    With BROADCAST_GATE, all rows use the same gate vector and skip modulation.
    One program owns BLOCK_M rows. The first pass computes h tile by tile,
    stores it (rounded to the output dtype, as the unfused residual stream is)
    and accumulates the LayerNorm or RMSNorm statistics of the stored values. The second
    pass normalises and modulates h: from registers when the row is a single
    tile (SINGLE_TILE), otherwise re-read from h, which this program has just
    written and is still in cache.
    """
    row_block = tl.program_id(0)
    rows = row_block * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < M
    # M * N can exceed the int32 range for long sequences.
    rows64 = rows.to(tl.int64)

    if BROADCAST_GATE:
        idx, first, uniform = None, None, None
    else:
        idx, first, uniform = _load_block_indices(
            idx_ptr, row_block, rows, row_mask, BLOCK_M
        )

    cols = tl.arange(0, BLOCK_N)
    col_mask = cols < N
    h = _store_residual_tile(
        residual_ptr,
        x_ptr,
        gate_ptr,
        h_ptr,
        stride_residual_row,
        stride_x_row,
        stride_gate_row,
        stride_h_row,
        rows64,
        cols,
        row_mask,
        col_mask,
        idx,
        first,
        uniform,
        BLOCK_M,
        BLOCK_N,
        HAS_GATE,
        ROUND_INTERMEDIATE,
        BROADCAST_GATE,
    )
    h0 = h.to(tl.float32)
    if RMS_NORM:
        if SINGLE_TILE:
            rstd = _inverse_rms(h0, N, eps, False)
        else:
            m2 = tl.sum(h0 * h0, axis=1)
    else:
        # Mean and variance per column tile, merged with Chan's formula. The
        # statistics are of h - ref, the mean of the first tile, so a large mean
        # does not cost precision (as in fused_layernorm_indexed_adaln).
        count = tl.minimum(N, BLOCK_N).to(tl.float32)
        ref = tl.sum(tl.where(col_mask[None, :], h0, 0.0) / count, axis=1)
        d = tl.where(col_mask[None, :], h0 - ref[:, None], 0.0)
        mean = tl.sum(d, axis=1) / count
        centered = tl.where(col_mask[None, :], d - mean[:, None], 0.0)
        m2 = tl.sum(centered * centered, axis=1)

    if not SINGLE_TILE:
        for start in tl.range(BLOCK_N, N, BLOCK_N):
            cols = start + tl.arange(0, BLOCK_N)
            col_mask = cols < N
            h = _store_residual_tile(
                residual_ptr,
                x_ptr,
                gate_ptr,
                h_ptr,
                stride_residual_row,
                stride_x_row,
                stride_gate_row,
                stride_h_row,
                rows64,
                cols,
                row_mask,
                col_mask,
                idx,
                first,
                uniform,
                BLOCK_M,
                BLOCK_N,
                HAS_GATE,
                ROUND_INTERMEDIATE,
                BROADCAST_GATE,
            )
            if RMS_NORM:
                # Masked columns are zero in the stored residual tile.
                hf = h.to(tl.float32)
                m2 += tl.sum(hf * hf, axis=1)
            else:
                d = tl.where(col_mask[None, :], h.to(tl.float32) - ref[:, None], 0.0)
                n_tile = tl.minimum(N - start, BLOCK_N).to(tl.float32)
                tile_mean = tl.sum(d, axis=1) / n_tile
                centered = tl.where(col_mask[None, :], d - tile_mean[:, None], 0.0)
                tile_m2 = tl.sum(centered * centered, axis=1)
                total = count + n_tile
                delta = tile_mean - mean
                mean += delta * (n_tile / total)
                m2 += tile_m2 + delta * delta * (count * n_tile / total)
                count = total
    if not RMS_NORM or not SINGLE_TILE:
        rstd = tl.rsqrt(m2 / N + eps)

    for start in tl.range(0, N, BLOCK_N):
        cols = start + tl.arange(0, BLOCK_N)
        col_mask = cols < N
        mask = row_mask[:, None] & col_mask[None, :]
        if SINGLE_TILE:
            hf = h0
        else:
            hf = tl.load(
                h_ptr + rows64[:, None] * stride_h_row + cols[None, :],
                mask=mask,
                other=0.0,
            ).to(tl.float32)
        if RMS_NORM:
            normed = hf * rstd[:, None]
        else:
            normed = ((hf - ref[:, None]) - mean[:, None]) * rstd[:, None]
        if HAS_WEIGHT:
            w = tl.load(w_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
            normed = normed * w[None, :]
        if HAS_BIAS:
            b = tl.load(b_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
            normed = normed + b[None, :]
        if BROADCAST_GATE:
            out = normed
        else:
            scale = _gather_indexed_rows(
                scale_ptr,
                stride_scale_row,
                idx,
                first,
                uniform,
                cols,
                row_mask,
                col_mask,
                BLOCK_M,
                BLOCK_N,
            )
            shift = _gather_indexed_rows(
                shift_ptr,
                stride_shift_row,
                idx,
                first,
                uniform,
                cols,
                row_mask,
                col_mask,
                BLOCK_M,
                BLOCK_N,
            )
            out = normed * (1.0 + scale) + shift
        tl.store(
            out_ptr + rows64[:, None] * stride_out_row + cols[None, :],
            out.to(out_ptr.dtype.element_ty),
            mask=mask,
        )
