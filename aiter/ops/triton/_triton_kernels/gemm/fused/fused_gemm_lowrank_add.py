# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import triton
import triton.language as tl

from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr
from aiter.ops.triton.utils.gemm_config_utils import get_gemm_config

_lowrank_down_repr = make_kernel_repr(
    "_fused_gemm_lowrank_add_down_kernel",
    ["IS_MXFP8", "RANK", "BLOCK_SIZE_M", "BLOCK_SIZE_K"],
)
_lowrank_up_repr = make_kernel_repr(
    "_fused_gemm_lowrank_add_up_kernel",
    ["GROUPS", "RANK", "BLOCK_SIZE_M", "BLOCK_SIZE_N"],
)


@triton.jit(repr=_lowrank_down_repr)
def _fused_gemm_lowrank_add_down_kernel(
    x_ptr,
    x_scale_ptr,
    a_ptr,
    partial_ptr,
    M,
    K,
    SPLITK_SIZE,
    stride_xm,
    stride_sm,
    IS_MXFP8: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    """partial[split] = X[:, split] @ A[:, split]^T in fp32. K is a multiple of
    BLOCK_SIZE_K, so the columns need no mask."""
    split = tl.program_id(1)
    offs_m = tl.program_id(0) * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    m_mask = offs_m[:, None] < M
    # The offsets can be larger than 2^31, for example M * stride in a long prefill.
    offs_m = offs_m.to(tl.int64)
    offs_r = tl.arange(0, RANK).to(tl.int64)

    acc = tl.zeros((BLOCK_SIZE_M, RANK), dtype=tl.float32)
    for k in range(split * SPLITK_SIZE, (split + 1) * SPLITK_SIZE, BLOCK_SIZE_K):
        offs_k = k + tl.arange(0, BLOCK_SIZE_K)
        a = tl.load(a_ptr + offs_r[None, :] * K + offs_k[:, None])
        x = tl.load(
            x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :],
            mask=m_mask,
            other=0.0,
        )
        if IS_MXFP8:
            code = tl.load(
                x_scale_ptr + offs_m[:, None] * stride_sm + (offs_k // 32)[None, :],
                mask=m_mask,
                other=127,
            )
            scale = (code.to(tl.uint32) << 23).to(tl.float32, bitcast=True)
            x = (x.to(tl.float32) * scale).to(a.dtype)
        acc += tl.dot(x, a)

    tl.store(
        partial_ptr + (split * M + offs_m[:, None]) * RANK + offs_r[None, :],
        acc,
        mask=m_mask,
    )


@triton.jit(repr=_lowrank_up_repr)
def _fused_gemm_lowrank_add_up_kernel(
    partial_ptr,
    b_ptr,
    out_ptr,
    M,
    N,
    NUM_KSPLIT,
    scale,
    GROUPS: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
):
    """out += scale * (sum of the partials) @ B^T. Row m is in group m % GROUPS.
    Group g uses rows [g * N, (g + 1) * N) of B."""
    group = tl.program_id(1).to(tl.int64)
    offs_m = tl.program_id(0) * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_m = offs_m * GROUPS + group
    m_mask = offs_m[:, None] < M
    offs_n = tl.program_id(2) * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    n_mask = offs_n[None, :] < N
    offs_r = tl.arange(0, RANK)

    # Add the partials in split order, so that the result does not depend on
    # the order of the programs.
    t = tl.zeros((BLOCK_SIZE_M, RANK), dtype=tl.float32)
    for split in range(NUM_KSPLIT):
        t += tl.load(
            partial_ptr + (split * M + offs_m[:, None]) * RANK + offs_r[None, :],
            mask=m_mask,
            other=0.0,
        )

    b = tl.load(
        b_ptr + (group * N + offs_n[None, :]) * RANK + offs_r[:, None],
        mask=n_mask,
        other=0.0,
    )
    delta = tl.dot(t.to(b.dtype), b)

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    out = tl.load(out_ptrs, mask=m_mask & n_mask, other=0.0).to(tl.float32)
    out = (out + scale * delta).to(out_ptr.dtype.element_ty)
    tl.store(out_ptrs, out, mask=m_mask & n_mask)


# The rank that the shape-specific configs were tuned with.
_TUNED_RANK = 32


def _get_config(M: int, N: int, K: int, rank: int = _TUNED_RANK):
    """The tuned config. Above the tuned rank it gets smaller K blocks, because the
    down kernel holds BLOCK_SIZE_K * RANK values of A in LDS, for each stage."""
    config, tuned = get_gemm_config("FUSED-GEMM-LOWRANK_ADD", M, N, K)
    if rank > _TUNED_RANK:
        block_k = config["BLOCK_SIZE_K"] * _TUNED_RANK // rank
        config["BLOCK_SIZE_K"] = max(block_k, min(config["BLOCK_SIZE_K"], 64))
    return config, tuned
