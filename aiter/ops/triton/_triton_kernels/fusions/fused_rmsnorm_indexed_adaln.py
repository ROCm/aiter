# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import triton
import triton.language as tl

from aiter.ops.triton._triton_kernels.fusions.indexed_table import (
    _gather_indexed_rows,
    _load_block_indices,
)
from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr
from aiter.ops.triton.utils.config_utils import load_config_json, resolve_config_dir

_fused_rmsnorm_indexed_adaln_repr = make_kernel_repr(
    "_fused_rmsnorm_indexed_adaln_kernel",
    [
        "BLOCK_M",
        "BLOCK_N",
        "ROUND_INTERMEDIATE",
        "IS_LAYERNORM",
        "HAS_WEIGHT",
        "SINGLE_TILE",
    ],
)

_fused_indexed_adaln_bwd_repr = make_kernel_repr(
    "_fused_indexed_adaln_bwd_kernel",
    ["BLOCK_M", "BLOCK_N", "IS_LAYERNORM", "HAS_WEIGHT", "NEED_DSCALE", "SINGLE_TILE"],
)


def _get_config(op: str) -> dict:
    """Tiles of one op: rmsnorm_fwd, layernorm_fwd, rmsnorm_bwd or layernorm_bwd."""
    config_dir = resolve_config_dir("fusions", "FUSED_INDEXED_ADALN")
    return dict(load_config_json(f"{config_dir}/DEFAULT.json", required=True)[op])


@triton.jit
def _adaln_tile_stats(
    x, mask2d, N, eps, IS_LAYERNORM: tl.constexpr, BLOCK_M: tl.constexpr
):
    """Mean (zero for RMSNorm) and 1 / std of rows that fit in one tile."""
    if IS_LAYERNORM:
        mean = tl.sum(x, axis=1) / N
        d = tl.where(mask2d, x - mean[:, None], 0.0)
        acc = tl.sum(d * d, axis=1)
    else:
        mean = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc = tl.sum(x * x, axis=1)
    # torch.nn.RMSNorm and LayerNorm reduce in fp32 for reduced-precision input;
    # match that rather than the storage dtype, or the norm drifts on long rows.
    return mean, tl.rsqrt(acc / N + eps)


@triton.jit
def _adaln_row_stats(
    x_ptr,
    row_off,
    row_mask,
    N,
    eps,
    IS_LAYERNORM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Mean (zero for RMSNorm) and 1 / std of BLOCK_M rows, over column tiles."""
    mean = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for start in tl.range(0, N, BLOCK_N):
        cols = start + tl.arange(0, BLOCK_N)
        col_mask = cols < N
        mask2d = row_mask[:, None] & col_mask[None, :]
        x = tl.load(
            x_ptr + row_off[:, None] + cols[None, :], mask=mask2d, other=0.0
        ).to(tl.float32)
        if IS_LAYERNORM:
            # Merge the mean and the sum of squared deviations of each tile
            # (Chan et al.), so that the variance needs no extra pass over x.
            n_a = start * 1.0
            n_b = tl.minimum(N * 1.0 - n_a, BLOCK_N * 1.0)
            tile_mean = tl.sum(x, axis=1) / n_b
            d = tl.where(mask2d, x - tile_mean[:, None], 0.0)
            delta = tile_mean - mean
            mean += delta * (n_b / (n_a + n_b))
            acc += tl.sum(d * d, axis=1) + delta * delta * (n_a * n_b / (n_a + n_b))
        else:
            acc += tl.sum(x * x, axis=1)
    rstd = tl.rsqrt(acc / N + eps)
    return mean, rstd


@triton.jit
def _adaln_fwd_tile(
    out_ptr,
    x,
    mean,
    rstd,
    w_ptr,
    shift_ptr,
    scale_ptr,
    idx,
    first,
    uniform,
    rows,
    cols,
    row_mask,
    col_mask,
    stride_out_row,
    stride_shift_row,
    stride_scale_row,
    ROUND_INTERMEDIATE: tl.constexpr,
    IS_LAYERNORM: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Normalise, modulate and store one [BLOCK_M, BLOCK_N] tile of x."""
    if IS_LAYERNORM:
        normed = (x - mean[:, None]) * rstd[:, None]
    else:
        normed = x * rstd[:, None]
    if HAS_WEIGHT:
        w = tl.load(w_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
        normed = normed * w[None, :]
    if ROUND_INTERMEDIATE:
        # The eager path stores the normalised activation before modulating
        # it, so it rounds here. Reproduce that when bit-comparability with
        # an unfused reference matters more than the extra precision.
        normed = normed.to(out_ptr.dtype.element_ty).to(tl.float32)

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

    modulated = normed * (1.0 + scale)
    if ROUND_INTERMEDIATE:
        modulated = modulated.to(out_ptr.dtype.element_ty).to(tl.float32)
    out = modulated + shift

    tl.store(
        out_ptr + rows[:, None] * stride_out_row + cols[None, :],
        out.to(out_ptr.dtype.element_ty),
        mask=row_mask[:, None] & col_mask[None, :],
    )


@triton.jit(repr=_fused_rmsnorm_indexed_adaln_repr)
def _fused_rmsnorm_indexed_adaln_kernel(
    out_ptr,
    x_ptr,
    w_ptr,
    shift_ptr,
    scale_ptr,
    idx_ptr,
    M,
    N,
    stride_x_row,
    stride_out_row,
    stride_shift_row,
    stride_scale_row,
    eps,
    ROUND_INTERMEDIATE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_LAYERNORM: tl.constexpr = False,
    HAS_WEIGHT: tl.constexpr = True,
    SINGLE_TILE: tl.constexpr = False,
):
    """out[m] = norm(x[m]) * (1 + scale[idx[m]]) + shift[idx[m]]

    norm is RMSNorm, or LayerNorm when IS_LAYERNORM. The weight is optional
    (HAS_WEIGHT); LayerNorm has no bias.

    One program owns BLOCK_M rows. When a row fits in one tile (SINGLE_TILE),
    the program loads it once. Otherwise it walks the row in BLOCK_N column
    tiles: once to accumulate the row statistics, once to normalise and
    modulate. The row is small enough to still be in cache on the second pass.
    """
    row_block = tl.program_id(0)
    rows = row_block * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < M

    idx, first, uniform = _load_block_indices(
        idx_ptr, row_block, rows, row_mask, BLOCK_M
    )

    if SINGLE_TILE:
        cols = tl.arange(0, BLOCK_N)
        col_mask = cols < N
        mask2d = row_mask[:, None] & col_mask[None, :]
        x = tl.load(
            x_ptr + rows[:, None] * stride_x_row + cols[None, :],
            mask=mask2d,
            other=0.0,
        ).to(tl.float32)
        mean, rstd = _adaln_tile_stats(x, mask2d, N, eps, IS_LAYERNORM, BLOCK_M)
        _adaln_fwd_tile(
            out_ptr,
            x,
            mean,
            rstd,
            w_ptr,
            shift_ptr,
            scale_ptr,
            idx,
            first,
            uniform,
            rows,
            cols,
            row_mask,
            col_mask,
            stride_out_row,
            stride_shift_row,
            stride_scale_row,
            ROUND_INTERMEDIATE,
            IS_LAYERNORM,
            HAS_WEIGHT,
            BLOCK_M,
            BLOCK_N,
        )
    else:
        mean, rstd = _adaln_row_stats(
            x_ptr,
            rows * stride_x_row,
            row_mask,
            N,
            eps,
            IS_LAYERNORM,
            BLOCK_M,
            BLOCK_N,
        )
        for start in tl.range(0, N, BLOCK_N):
            cols = start + tl.arange(0, BLOCK_N)
            col_mask = cols < N
            x = tl.load(
                x_ptr + rows[:, None] * stride_x_row + cols[None, :],
                mask=row_mask[:, None] & col_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            _adaln_fwd_tile(
                out_ptr,
                x,
                mean,
                rstd,
                w_ptr,
                shift_ptr,
                scale_ptr,
                idx,
                first,
                uniform,
                rows,
                cols,
                row_mask,
                col_mask,
                stride_out_row,
                stride_shift_row,
                stride_scale_row,
                ROUND_INTERMEDIATE,
                IS_LAYERNORM,
                HAS_WEIGHT,
                BLOCK_M,
                BLOCK_N,
            )


@triton.jit
def _adaln_bwd_terms(
    x_ptr,
    dy_ptr,
    w_ptr,
    scale_ptr,
    x_off,
    dy_off,
    mean,
    rstd,
    idx,
    first,
    uniform,
    cols,
    row_mask,
    col_mask,
    stride_scale_row,
    HAS_WEIGHT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """dy, xhat = (x - mean) * rstd and g = dy * (1 + scale) * w of one tile."""
    mask2d = row_mask[:, None] & col_mask[None, :]
    x = tl.load(x_ptr + x_off[:, None] + cols[None, :], mask=mask2d, other=0.0).to(
        tl.float32
    )
    dy = tl.load(dy_ptr + dy_off[:, None] + cols[None, :], mask=mask2d, other=0.0).to(
        tl.float32
    )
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
    xhat = tl.where(mask2d, (x - mean[:, None]) * rstd[:, None], 0.0)
    g = dy * (1.0 + scale)
    if HAS_WEIGHT:
        w = tl.load(w_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
        g = g * w[None, :]
    return dy, xhat, g


@triton.jit
def _adaln_bwd_store(
    dx_ptr,
    dscale_ptr,
    w_ptr,
    dy,
    xhat,
    g,
    rstd,
    c1,
    c2,
    rows64,
    cols,
    row_mask,
    col_mask,
    stride_dx_row,
    stride_dscale_row,
    IS_LAYERNORM: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    NEED_DSCALE: tl.constexpr,
):
    mask2d = row_mask[:, None] & col_mask[None, :]
    if IS_LAYERNORM:
        dx = (g - c2[:, None] - xhat * c1[:, None]) * rstd[:, None]
    else:
        dx = (g - xhat * c1[:, None]) * rstd[:, None]
    tl.store(
        dx_ptr + rows64[:, None] * stride_dx_row + cols[None, :],
        dx.to(dx_ptr.dtype.element_ty),
        mask=mask2d,
    )
    if NEED_DSCALE:
        normed = xhat
        if HAS_WEIGHT:
            w = tl.load(w_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
            normed = normed * w[None, :]
        tl.store(
            dscale_ptr + rows64[:, None] * stride_dscale_row + cols[None, :],
            (dy * normed).to(dscale_ptr.dtype.element_ty),
            mask=mask2d,
        )


@triton.jit(repr=_fused_indexed_adaln_bwd_repr)
def _fused_indexed_adaln_bwd_kernel(
    dx_ptr,
    dscale_ptr,
    dy_ptr,
    x_ptr,
    w_ptr,
    scale_ptr,
    idx_ptr,
    M,
    N,
    stride_x_row,
    stride_dy_row,
    stride_dx_row,
    stride_dscale_row,
    stride_scale_row,
    eps,
    IS_LAYERNORM: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    NEED_DSCALE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SINGLE_TILE: tl.constexpr,
):
    """Input gradient of out = norm(x) * (1 + scale[idx]) + shift[idx].

    With g = dy * (1 + scale[idx]) * w and xhat the normalised x:
    RMSNorm:   dx = rstd * (g - xhat * mean(g * xhat))
    LayerNorm: dx = rstd * (g - mean(g) - xhat * mean(g * xhat))

    The kernel computes the row statistics again from x. With NEED_DSCALE it
    also writes dy * norm(x), the per-row gradient of scale[idx]. When a row
    fits in one tile (SINGLE_TILE), the program loads it once.
    """
    row_block = tl.program_id(0)
    rows = row_block * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < M
    # M * N can exceed the int32 range for long sequences.
    rows64 = rows.to(tl.int64)
    x_off = rows64 * stride_x_row
    dy_off = rows64 * stride_dy_row

    idx, first, uniform = _load_block_indices(
        idx_ptr, row_block, rows, row_mask, BLOCK_M
    )

    if SINGLE_TILE:
        cols = tl.arange(0, BLOCK_N)
        col_mask = cols < N
        mask2d = row_mask[:, None] & col_mask[None, :]
        x = tl.load(x_ptr + x_off[:, None] + cols[None, :], mask=mask2d, other=0.0).to(
            tl.float32
        )
        mean, rstd = _adaln_tile_stats(x, mask2d, N, eps, IS_LAYERNORM, BLOCK_M)
        dy = tl.load(
            dy_ptr + dy_off[:, None] + cols[None, :], mask=mask2d, other=0.0
        ).to(tl.float32)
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
        xhat = tl.where(mask2d, (x - mean[:, None]) * rstd[:, None], 0.0)
        g = dy * (1.0 + scale)
        if HAS_WEIGHT:
            w = tl.load(w_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
            g = g * w[None, :]
        c1 = tl.sum(g * xhat, axis=1) / N
        c2 = tl.sum(g, axis=1) / N
        _adaln_bwd_store(
            dx_ptr,
            dscale_ptr,
            w_ptr,
            dy,
            xhat,
            g,
            rstd,
            c1,
            c2,
            rows64,
            cols,
            row_mask,
            col_mask,
            stride_dx_row,
            stride_dscale_row,
            IS_LAYERNORM,
            HAS_WEIGHT,
            NEED_DSCALE,
        )
    else:
        mean, rstd = _adaln_row_stats(
            x_ptr, x_off, row_mask, N, eps, IS_LAYERNORM, BLOCK_M, BLOCK_N
        )
        sum_gx = tl.zeros((BLOCK_M,), dtype=tl.float32)
        sum_g = tl.zeros((BLOCK_M,), dtype=tl.float32)
        for start in tl.range(0, N, BLOCK_N):
            cols = start + tl.arange(0, BLOCK_N)
            _, xhat, g = _adaln_bwd_terms(
                x_ptr,
                dy_ptr,
                w_ptr,
                scale_ptr,
                x_off,
                dy_off,
                mean,
                rstd,
                idx,
                first,
                uniform,
                cols,
                row_mask,
                cols < N,
                stride_scale_row,
                HAS_WEIGHT,
                BLOCK_M,
                BLOCK_N,
            )
            sum_gx += tl.sum(g * xhat, axis=1)
            sum_g += tl.sum(g, axis=1)
        c1 = sum_gx / N
        c2 = sum_g / N
        for start in tl.range(0, N, BLOCK_N):
            cols = start + tl.arange(0, BLOCK_N)
            col_mask = cols < N
            dy, xhat, g = _adaln_bwd_terms(
                x_ptr,
                dy_ptr,
                w_ptr,
                scale_ptr,
                x_off,
                dy_off,
                mean,
                rstd,
                idx,
                first,
                uniform,
                cols,
                row_mask,
                col_mask,
                stride_scale_row,
                HAS_WEIGHT,
                BLOCK_M,
                BLOCK_N,
            )
            _adaln_bwd_store(
                dx_ptr,
                dscale_ptr,
                w_ptr,
                dy,
                xhat,
                g,
                rstd,
                c1,
                c2,
                rows64,
                cols,
                row_mask,
                col_mask,
                stride_dx_row,
                stride_dscale_row,
                IS_LAYERNORM,
                HAS_WEIGHT,
                NEED_DSCALE,
            )
