# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Triton kernel that converts served MLA v4 KV rows into the unit-scale DMA layout."""

import triton
import triton.language as tl

from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

_to_dma_layout_repr = make_kernel_repr(
    "_to_dma_layout_kernel",
    ["BLOCK_ROWS", "NBLK", "BLK", "D_NOPE", "D_PADDED", "D_ROPE"],
)


@triton.jit(repr=_to_dma_layout_repr)
def _to_dma_layout_kernel(
    src_ptr,
    src_byte_ptr,
    rope_ptr,
    dst_ptr,
    n_rows,
    stride_src,
    stride_rope,
    BLOCK_ROWS: tl.constexpr,
    NBLK: tl.constexpr,
    BLK: tl.constexpr,
    D_NOPE: tl.constexpr,
    D_PADDED: tl.constexpr,
    D_ROPE: tl.constexpr,
):
    """Re-base each NoPE row to unit scale and fold fp8 RoPE into slots [448, 512)."""
    pid = tl.program_id(0).to(tl.int64)
    rows = pid * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS).to(tl.int64)
    row_ok = rows < n_rows
    for b in tl.range(0, NBLK):
        cols = b * BLK + tl.arange(0, BLK)
        q = tl.load(
            src_ptr + rows[:, None] * stride_src + cols[None, :],
            mask=row_ok[:, None],
            other=0.0,
        ).to(tl.float32)
        # E8M0 exponents share storage with the fp8 payload; read via uint8 view.
        e = tl.load(
            src_byte_ptr + rows * stride_src + D_NOPE + b, mask=row_ok, other=127
        )
        v = q * tl.exp2(e.to(tl.float32) - 127.0)[:, None]
        tl.store(
            dst_ptr + rows[:, None] * D_PADDED + cols[None, :],
            tl.clamp(v, -448.0, 448.0).to(tl.float8e4nv),
            mask=row_ok[:, None],
        )
    rc = tl.arange(0, D_ROPE)
    r = tl.load(
        rope_ptr + rows[:, None] * stride_rope + rc[None, :],
        mask=row_ok[:, None],
        other=0.0,
    ).to(tl.float32)
    tl.store(
        dst_ptr + rows[:, None] * D_PADDED + D_NOPE + rc[None, :],
        tl.clamp(r, -448.0, 448.0).to(tl.float8e4nv),
        mask=row_ok[:, None],
    )
