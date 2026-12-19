# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import triton
import triton.language as tl

from aiter.ops.triton._triton_kernels.common.pid_preprocessing import pid_grid
from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr
from aiter.ops.triton.utils.gemm_config_utils import get_gemm_config

_gemm_a16w8_repr = make_kernel_repr(
    "_gemm_a16w8_kernel",
    [
        "BLOCK_SIZE_M",
        "BLOCK_SIZE_N",
        "BLOCK_SIZE_K",
        "GROUP_SIZE_M",
        "num_warps",
        "num_stages",
        "waves_per_eu",
        "matrix_instr_nonkdim",
        "cache_modifier",
        "NUM_KSPLIT",
        "SPLITK_BLOCK_SIZE",
        "EVEN_K",
        "EVEN_SPLITK",
        "PER_CHANNEL",
        "GROUP_K",
        "ADD_BIAS",
        "SKIP_REDUCE",
    ],
)


@triton.heuristics(
    {
        "EVEN_K": lambda args: args["K"] % args["BLOCK_SIZE_K"] == 0,
        "EVEN_SPLITK": lambda args: args["NUM_KSPLIT"] * args["SPLITK_BLOCK_SIZE"]
        == args["K"],
    }
)
@triton.jit(repr=_gemm_a16w8_repr)
def _gemm_a16w8_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    b_scale_ptr,
    bias_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_ck,
    stride_cm,
    stride_cn,
    stride_bscale_k,
    stride_bscale_n,
    GROUP_K: tl.constexpr,
    PER_CHANNEL: tl.constexpr,
    ADD_BIAS: tl.constexpr,
    SKIP_REDUCE: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    NUM_KSPLIT: tl.constexpr,
    SPLITK_BLOCK_SIZE: tl.constexpr,
    EVEN_K: tl.constexpr,
    EVEN_SPLITK: tl.constexpr,
    num_warps: tl.constexpr,
    num_stages: tl.constexpr,
    waves_per_eu: tl.constexpr,
    matrix_instr_nonkdim: tl.constexpr,
    cache_modifier: tl.constexpr,
):
    """
    Note: this is a Triton jitted function and not meant to be called directly.
    Call ``gemm_a16w8`` in ``aiter.ops.triton.gemm.basic.gemm_a16w8`` instead.

    Computes weight-only 8-bit quantized matmul C = A @ dequant(B) (+ bias):
    - A: (M, K) in bf16 or fp16
    - B: (K, N) in int8 (or fp8)
    - B_scale: (1, N) for per-channel (PER_CHANNEL=True) or (K // GROUP_K, N) for groupwise-K
    - C: (M, N) when NUM_KSPLIT == 1, else (NUM_KSPLIT, M, N) in fp32
    """
    tl.assume(stride_am > 0)
    tl.assume(stride_ak > 0)
    tl.assume(stride_bk > 0)
    tl.assume(stride_bn > 0)
    tl.assume(stride_ck >= 0)
    tl.assume(stride_cm > 0)
    tl.assume(stride_cn > 0)
    tl.assume(stride_bscale_k >= 0)
    tl.assume(stride_bscale_n > 0)

    pid_unified = tl.program_id(axis=0)
    pid_k = pid_unified % NUM_KSPLIT
    pid = pid_unified // NUM_KSPLIT
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)

    if NUM_KSPLIT == 1:
        pid_m, pid_n = pid_grid(pid, num_pid_m, num_pid_n, GROUP_SIZE_M=GROUP_SIZE_M)
    else:
        pid_m = pid // num_pid_n
        pid_n = pid % num_pid_n

    tl.assume(pid_m >= 0)
    tl.assume(pid_n >= 0)
    tl.assume(pid_k >= 0)

    if (pid_k * SPLITK_BLOCK_SIZE) < K:
        num_k_iter = tl.cdiv(SPLITK_BLOCK_SIZE, BLOCK_SIZE_K)

        offs_k = tl.arange(0, BLOCK_SIZE_K)
        offs_k_split = (pid_k * SPLITK_BLOCK_SIZE + offs_k).to(tl.int64)
        offs_am = ((pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M).to(tl.int64)
        offs_bn = ((pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N).to(tl.int64)

        a_ptrs = a_ptr + (
            offs_am[:, None] * stride_am + offs_k_split[None, :] * stride_ak
        )
        b_ptrs = b_ptr + (
            offs_k_split[:, None] * stride_bk + offs_bn[None, :] * stride_bn
        )

        a_dtype = a_ptr.type.element_ty
        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

        k_start = pid_k * num_k_iter
        k_end = (pid_k + 1) * num_k_iter
        if not EVEN_SPLITK:
            k_end = tl.minimum(k_end, tl.cdiv(K, BLOCK_SIZE_K))

        if PER_CHANNEL:
            for k in range(k_start, k_end):
                if EVEN_K:
                    a = tl.load(a_ptrs)
                    b = tl.load(b_ptrs, cache_modifier=cache_modifier)
                else:
                    k_mask = offs_k < K - k * BLOCK_SIZE_K
                    a = tl.load(a_ptrs, mask=k_mask[None, :], other=0.0)
                    b = tl.load(
                        b_ptrs,
                        mask=k_mask[:, None],
                        other=0,
                        cache_modifier=cache_modifier,
                    )
                accumulator += tl.dot(a, b.to(a_dtype))
                a_ptrs += tl.cast(BLOCK_SIZE_K, tl.int64) * stride_ak
                b_ptrs += tl.cast(BLOCK_SIZE_K, tl.int64) * stride_bk
            b_scale = tl.load(b_scale_ptr + offs_bn * stride_bscale_n).to(tl.float32)
            accumulator = accumulator * b_scale[None, :]
        else:
            if GROUP_K >= BLOCK_SIZE_K and GROUP_K % BLOCK_SIZE_K == 0:
                for k in range(k_start, k_end):
                    if EVEN_K:
                        a = tl.load(a_ptrs)
                        b = tl.load(b_ptrs, cache_modifier=cache_modifier)
                    else:
                        k_mask = offs_k < K - k * BLOCK_SIZE_K
                        a = tl.load(a_ptrs, mask=k_mask[None, :], other=0.0)
                        b = tl.load(
                            b_ptrs,
                            mask=k_mask[:, None],
                            other=0,
                            cache_modifier=cache_modifier,
                        )
                    k_group = tl.cast((k * BLOCK_SIZE_K) // GROUP_K, tl.int64)
                    b_scale = tl.load(
                        b_scale_ptr
                        + k_group * stride_bscale_k
                        + offs_bn * stride_bscale_n
                    ).to(tl.float32)
                    accumulator += tl.dot(a, b.to(a_dtype)) * b_scale[None, :]
                    a_ptrs += tl.cast(BLOCK_SIZE_K, tl.int64) * stride_ak
                    b_ptrs += tl.cast(BLOCK_SIZE_K, tl.int64) * stride_bk
            else:
                for k in range(k_start, k_end):
                    k_offs = k * BLOCK_SIZE_K + offs_k
                    if EVEN_K:
                        a = tl.load(a_ptrs)
                        b = tl.load(b_ptrs, cache_modifier=cache_modifier)
                        k_group = (k_offs // GROUP_K).to(tl.int64)
                        b_scale = tl.load(
                            b_scale_ptr
                            + k_group[:, None] * stride_bscale_k
                            + offs_bn[None, :] * stride_bscale_n
                        )
                    else:
                        k_mask = k_offs < K
                        a = tl.load(a_ptrs, mask=k_mask[None, :], other=0.0)
                        b = tl.load(
                            b_ptrs,
                            mask=k_mask[:, None],
                            other=0,
                            cache_modifier=cache_modifier,
                        )
                        k_group = (tl.minimum(k_offs, K - 1) // GROUP_K).to(tl.int64)
                        b_scale = tl.load(
                            b_scale_ptr
                            + k_group[:, None] * stride_bscale_k
                            + offs_bn[None, :] * stride_bscale_n,
                            mask=k_mask[:, None],
                            other=0.0,
                        )
                    # Apply group scales in FP32 to prevent intermediate overflow
                    # when dequantized weights exceed FP16 range.
                    b_deq = b.to(tl.float32) * b_scale.to(tl.float32)
                    accumulator += tl.dot(a.to(tl.float32), b_deq)
                    a_ptrs += tl.cast(BLOCK_SIZE_K, tl.int64) * stride_ak
                    b_ptrs += tl.cast(BLOCK_SIZE_K, tl.int64) * stride_bk

        if ADD_BIAS and (NUM_KSPLIT == 1 or (SKIP_REDUCE and pid_k == 0)):
            bias = tl.load(bias_ptr + offs_bn).to(tl.float32)
            accumulator = accumulator + bias[None, :]

        c = accumulator.to(c_ptr.type.element_ty)

        offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
        offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)
        c_ptrs = (
            c_ptr
            + stride_cm * offs_cm[:, None]
            + stride_cn * offs_cn[None, :]
            + pid_k.to(tl.int64) * stride_ck
        )
        c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
        tl.store(c_ptrs, c, mask=c_mask)


def _get_config(M: int, N: int, K: int):
    return get_gemm_config("GEMM-A16W8", M, N, K)
