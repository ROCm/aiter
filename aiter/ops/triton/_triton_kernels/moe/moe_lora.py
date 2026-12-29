# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import triton
import triton.language as tl

from aiter.ops.triton._triton_kernels.common.activation import _silu
from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

_moe_lora_expand_repr = make_kernel_repr(
    "_moe_lora_expand_kernel", ["N", "RANK", "BLOCK_M", "BLOCK_SIZE_N"]
)
_moe_lora_shrink_repr = make_kernel_repr(
    "_moe_lora_shrink_kernel", ["INTER", "RANK", "BLOCK_M", "BLOCK_SIZE_K"]
)


@triton.jit
def _load_routes(sorted_token_ids_ptr, block, M, TOPK, BLOCK_M: tl.constexpr):
    """Token, (token, slot) row and mask of each sorted row of a block. An id is
    slot << 24 | token, and the token of a padding row is M."""
    ids = tl.load(sorted_token_ids_ptr + block * BLOCK_M + tl.arange(0, BLOCK_M))
    token = ids & 0xFFFFFF
    # The row index times the row size can be larger than 2^31.
    # Slots from 128 up make the id negative, so mask off the sign extension.
    row = token.to(tl.int64) * TOPK + ((ids >> 24) & 0xFF)
    return token.to(tl.int64), row, token < M


@triton.jit(repr=_moe_lora_expand_repr)
def _moe_lora_expand_kernel(
    t_ptr,
    b_ptr,
    gate_up_ptr,
    sorted_token_ids_ptr,
    sorted_expert_ids_ptr,
    num_valid_ids_ptr,
    M,
    TOPK,
    N: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
):
    """gate_up[token, slot] += t[token] @ B[expert]^T. N is a multiple of
    BLOCK_SIZE_N, so the columns need no mask."""
    block = tl.program_id(0)
    if block * BLOCK_M >= tl.load(num_valid_ids_ptr):
        return
    expert = tl.load(sorted_expert_ids_ptr + block).to(tl.int64)
    token, row, live = _load_routes(sorted_token_ids_ptr, block, M, TOPK, BLOCK_M)
    offs_r = tl.arange(0, RANK)
    offs_n = tl.program_id(1) * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)

    t = tl.load(
        t_ptr + token[:, None] * RANK + offs_r[None, :], mask=live[:, None], other=0.0
    )
    b = tl.load(b_ptr + expert * N * RANK + offs_n[:, None] * RANK + offs_r[None, :])
    delta = tl.dot(t, tl.trans(b))

    ptrs = gate_up_ptr + row[:, None] * N + offs_n[None, :]
    gate_up = tl.load(ptrs, mask=live[:, None], other=0.0).to(tl.float32)
    tl.store(ptrs, (gate_up + delta).to(tl.bfloat16), mask=live[:, None])


@triton.jit(repr=_moe_lora_shrink_repr)
def _moe_lora_shrink_kernel(
    gate_up_ptr,
    a_ptr,
    u_ptr,
    sorted_token_ids_ptr,
    sorted_expert_ids_ptr,
    num_valid_ids_ptr,
    sorted_weights_ptr,
    M,
    TOPK,
    swiglu_limit,
    INTER: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    """u[token, slot] = weight * SwiGLU(gate_up[token, slot]) @ A[expert]^T. INTER is
    a multiple of BLOCK_SIZE_K, so the columns need no mask."""
    block = tl.program_id(0)
    if block * BLOCK_M >= tl.load(num_valid_ids_ptr):
        return
    expert = tl.load(sorted_expert_ids_ptr + block).to(tl.int64)
    _, row, live = _load_routes(sorted_token_ids_ptr, block, M, TOPK, BLOCK_M)
    offs_r = tl.arange(0, RANK)
    row_ptrs = gate_up_ptr + row[:, None] * (2 * INTER)

    acc = tl.zeros((BLOCK_M, RANK), dtype=tl.float32)
    for k in range(0, INTER, BLOCK_SIZE_K):
        offs_k = k + tl.arange(0, BLOCK_SIZE_K)
        # Gate and up alternate every 16 columns.
        gate_cols = (offs_k // 16) * 32 + offs_k % 16
        gate = tl.load(row_ptrs + gate_cols[None, :], mask=live[:, None], other=0.0)
        up = tl.load(row_ptrs + gate_cols[None, :] + 16, mask=live[:, None], other=0.0)
        gate = tl.minimum(gate.to(tl.float32), swiglu_limit)
        up = tl.minimum(tl.maximum(up.to(tl.float32), -swiglu_limit), swiglu_limit)
        a = tl.load(
            a_ptr + expert * RANK * INTER + offs_r[:, None] * INTER + offs_k[None, :]
        )
        acc += tl.dot((_silu(gate) * up).to(a.dtype), tl.trans(a))

    weight = tl.load(
        sorted_weights_ptr + block * BLOCK_M + tl.arange(0, BLOCK_M),
        mask=live,
        other=0.0,
    )
    tl.store(
        u_ptr + row[:, None] * RANK + offs_r[None, :],
        acc * weight[:, None],
        mask=live[:, None],
    )
