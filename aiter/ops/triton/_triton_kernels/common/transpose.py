# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import triton
import triton.language as tl


@triton.jit
def _transpose_tile(
    IN_ptr,
    OUT_ptr,
    RES_ptr,
    M,
    N,
    stride_in_m,
    stride_in_n,
    stride_out_n,
    stride_out_m,
    stride_res_n,
    stride_res_m,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    INT64_OFFSETS: tl.constexpr,
):
    """One tile of a matrix transpose; grid axis 0 is the tile index.

    Reads a BLOCK_M x BLOCK_N tile from (M, N) input and writes the transposed
    tile to (N, M) output.
    With HAS_RESIDUAL, an (N, M) residual is added to the output; the add is in
    fp32 and rounds once.
    Without INT64_OFFSETS, the element offsets are int32; the caller must make
    sure that they fit.
    """
    pid = tl.program_id(0)
    num_n_blocks = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_n_blocks
    pid_n = pid % num_n_blocks

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    if INT64_OFFSETS:
        offs_m = tl.cast(offs_m, tl.int64)
        offs_n = tl.cast(offs_n, tl.int64)

    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)

    in_ptrs = IN_ptr + offs_m[:, None] * stride_in_m + offs_n[None, :] * stride_in_n
    vals = tl.load(in_ptrs, mask=mask)

    if HAS_RESIDUAL:
        res_ptrs = (
            RES_ptr + offs_n[None, :] * stride_res_n + offs_m[:, None] * stride_res_m
        )
        res = tl.load(res_ptrs, mask=mask)
        vals = (vals.to(tl.float32) + res.to(tl.float32)).to(vals.dtype)

    out_ptrs = OUT_ptr + offs_n[None, :] * stride_out_n + offs_m[:, None] * stride_out_m
    tl.store(out_ptrs, vals, mask=mask)
