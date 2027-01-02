# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import triton
import triton.language as tl

from aiter.ops.triton._triton_kernels.common.pid_preprocessing import (
    pid_grid,
    remap_xcd,
)
from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr
from aiter.ops.triton.utils.gemm_config_utils import get_gemm_config

_gemm_a16w16_gated_repr = make_kernel_repr(
    "_gemm_a16_w16_gated_kernel",
    [
        "BLOCK_SIZE_M",
        "BLOCK_SIZE_N",
        "BLOCK_SIZE_K",
        "GROUP_SIZE_M",
        "EVEN_K",
        "cache_modifier",
        "activation",
        "use_activation",
        "ADD_BIAS",
        "GATE_FIRST",
    ],
)


@triton.heuristics(
    {
        "EVEN_K": lambda args: args["K"] % args["BLOCK_SIZE_K"] == 0,
    }
)
@triton.jit(repr=_gemm_a16w16_gated_repr)
def _gemm_a16_w16_gated_kernel(
    a_ptr,
    b_ptr,
    bias_ptr,
    c_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    # Meta-parameters
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    EVEN_K: tl.constexpr,
    cache_modifier: tl.constexpr,
    activation: tl.constexpr,
    use_activation: tl.constexpr,
    ADD_BIAS: tl.constexpr,
    GATE_FIRST: tl.constexpr,
):
    """Kernel for computing the matmul C = A x B.
    A has shape (M, K), B has shape (K, N) and C has shape (M, N)
    """

    tl.assume(stride_am > 0)
    tl.assume(stride_ak > 0)
    tl.assume(stride_bk > 0)
    tl.assume(stride_bn > 0)
    tl.assume(stride_cm > 0)
    tl.assume(stride_cn > 0)

    # -----------------------------------------------------------
    # Map program ids `pid` to the block of C it should compute.
    # This is done in a grouped ordering to promote L2 data reuse.
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)

    grid_mn = num_pid_m * num_pid_n
    remap_xcd(pid, grid_mn)

    pid_m, pid_n = pid_grid(pid, num_pid_m, num_pid_n, GROUP_SIZE_M=GROUP_SIZE_M)

    tl.assume(pid_m >= 0)
    tl.assume(pid_n >= 0)

    # Create pointers for first block of A and B input matrices
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    offs_am = (pid_m.to(tl.int64) * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
    a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)

    acc_dtype = tl.float32 if c_ptr.type.element_ty != tl.int8 else tl.int32

    """
    Our effective block size is actually BLOCK_N // 2.
    Per Triton program, we compute the matmul for TWO tiles of C of shape (BLOCK_M, BLOCK_N // 2) -
    one on the left side of C and one on the right side.
    """
    offs_bn0 = (
        pid_n.to(tl.int64) * (BLOCK_SIZE_N // 2) + tl.arange(0, BLOCK_SIZE_N // 2)
    ) % (N // 2)
    offs_bn1 = (
        (pid_n.to(tl.int64) * (BLOCK_SIZE_N // 2) + tl.arange(0, BLOCK_SIZE_N // 2))
        % (N // 2)
    ) + (N // 2)
    b0_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_bn0[None, :] * stride_bn)
    b1_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_bn1[None, :] * stride_bn)
    acc0 = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N // 2), dtype=acc_dtype)
    acc1 = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N // 2), dtype=acc_dtype)

    for k in tl.range(0, tl.cdiv(K, BLOCK_SIZE_K), num_stages=1):
        # Load the next block of A and B, generate a mask by checking the K dimension.
        # If it is out of bounds, set it to 0.
        if EVEN_K:
            a = tl.load(a_ptrs)
            b0 = tl.load(b0_ptrs, cache_modifier=cache_modifier)
            b1 = tl.load(b1_ptrs, cache_modifier=cache_modifier)
        else:
            a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_SIZE_K, other=0.0)
            b0 = tl.load(
                b0_ptrs,
                mask=offs_k[:, None] < K - k * BLOCK_SIZE_K,
                other=0.0,
                cache_modifier=cache_modifier,
            )
            b1 = tl.load(
                b1_ptrs,
                mask=offs_k[:, None] < K - k * BLOCK_SIZE_K,
                other=0.0,
                cache_modifier=cache_modifier,
            )

        acc0 = tl.dot(a, b0, acc=acc0)
        acc1 = tl.dot(a, b1, acc=acc1)

        # Advance the ptrs to the next K block.
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b0_ptrs += BLOCK_SIZE_K * stride_bk
        b1_ptrs += BLOCK_SIZE_K * stride_bk

    if ADD_BIAS:
        acc0 += tl.load(bias_ptr + offs_bn0).to(acc_dtype)[None, :]
        acc1 += tl.load(bias_ptr + offs_bn1).to(acc_dtype)[None, :]

    # GATE_FIRST: the first half of the N outputs is the gate (SwiGLU style).
    # Otherwise the second half is the gate (diffusers GEGLU style).
    if GATE_FIRST:
        gate = acc0
        value = acc1
    else:
        gate = acc1
        value = acc0
    if use_activation:
        gate = activation(gate)

    acc_gated = gate * value
    c = acc_gated.to(c_ptr.type.element_ty)

    # Write back the block of the output matrix C with masks.
    offs_cm = pid_m.to(tl.int64) * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = pid_n.to(tl.int64) * (BLOCK_SIZE_N // 2) + tl.arange(0, BLOCK_SIZE_N // 2)
    c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < (N // 2))
    tl.store(c_ptrs, c, mask=c_mask)


_packed_swiglu_repr = make_kernel_repr(
    "_gemm_a16_w16_packed_swiglu_kernel",
    [
        "BLOCK_SIZE_M",
        "BLOCK_SIZE_N",
        "BLOCK_SIZE_K",
        "GROUP_SIZE_M",
        "activation",
        "GATE_FIRST",
        "num_warps",
        "num_stages",
        "waves_per_eu",
        "matrix_instr_nonkdim",
    ],
)


@triton.jit(repr=_packed_swiglu_repr)
def _gemm_a16_w16_packed_swiglu_kernel(
    x,
    weight,
    bias,
    out,
    M,
    N,
    K,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    activation: tl.constexpr,
    GATE_FIRST: tl.constexpr,
):
    """Contiguous SwiGLU projections in either gate order with a full K tile at every step."""
    pid_m, pid_n = pid_grid(
        tl.program_id(0),
        tl.cdiv(M, BLOCK_SIZE_M),
        tl.cdiv(N, BLOCK_SIZE_N),
        GROUP_SIZE_M=GROUP_SIZE_M,
    )
    half: tl.constexpr = BLOCK_SIZE_N // 2
    rows = pid_m.to(tl.int64) * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    cols = tl.arange(0, BLOCK_SIZE_N)
    # Load corresponding columns from both halves into one dot accumulator.
    start = pid_n.to(tl.int64) * half
    bn = (start + cols % half) % (N // 2) + (cols // half) * (N // 2)
    rk = tl.arange(0, BLOCK_SIZE_K)
    xp = x + (rows % M)[:, None] * K + rk[None, :]
    wp = weight + bn[None, :] * K + rk[:, None]
    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), tl.float32)
    for _ in tl.range(0, K // BLOCK_SIZE_K, num_stages=2):
        acc = tl.dot(tl.load(xp), tl.load(wp), acc=acc)
        xp += BLOCK_SIZE_K
        wp += BLOCK_SIZE_K

    if bias is not None:
        acc += tl.load(bias + bn).to(tl.float32)[None, :]
    value, gate = tl.split(
        tl.permute(tl.reshape(acc, (BLOCK_SIZE_M, 2, half)), (0, 2, 1))
    )
    if GATE_FIRST:
        value, gate = gate, value
    col = start + tl.arange(0, half)
    ptr = out + rows[:, None] * (N // 2) + col[None, :]
    mask = (rows[:, None] < M) & (col[None, :] < N // 2)
    tl.store(ptr, value * activation(gate), mask=mask)


def _get_config(
    M: int,
    N: int,
    K: int,
):

    return get_gemm_config(
        "GEMM-A16W16-gated", M, N, K, bounds=(64, 128, 256, 512, 2048)
    )
