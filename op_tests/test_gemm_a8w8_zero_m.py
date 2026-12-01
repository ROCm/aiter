# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# Regression test for #8984: the a8w8 GEMM entry points must treat M=0 as a
# no-op, answered before the tuned-config lookup and the kernel launch, not
# after. Every assertion below uses placeholder tensors that never reach a
# backend for M=0, so it needs no particular GPU architecture beyond a
# CUDA/HIP device.

import torch

from aiter.ops.gemm_op_a8w8 import (
    gemm_a8w8_ASM,
    gemm_a8w8_CK,
    gemm_a8w8_blockscale,
    gemm_a8w8_blockscale_abpreshuffle,
    gemm_a8w8_blockscale_bpreshuffle,
    gemm_a8w8_bpreshuffle,
    gemm_a8w8_mxfp8,
)
from aiter.utility import dtypes

N, K = 256, 512


def _check(out: torch.Tensor, n: int = N, dtype=dtypes.bf16) -> None:
    assert out.shape == (0, n)
    assert out.dtype == dtype


def test_gemm_a8w8_asm_returns_empty_result_for_m_zero():
    XQ = torch.zeros((0, K), dtype=torch.int8, device="cuda")
    WQ = torch.zeros((N, K), dtype=torch.int8, device="cuda")
    x_scale = torch.zeros((0, 1), dtype=torch.float32, device="cuda")
    w_scale = torch.zeros((N, 1), dtype=torch.float32, device="cuda")
    bias = torch.zeros((N,), dtype=torch.float32, device="cuda")
    _check(gemm_a8w8_ASM(XQ, WQ, x_scale, w_scale, bias))


def test_gemm_a8w8_ck_returns_empty_result_for_m_zero():
    XQ = torch.zeros((0, K), dtype=torch.int8, device="cuda")
    WQ = torch.zeros((N, K), dtype=torch.int8, device="cuda")
    x_scale = torch.zeros((0, 1), dtype=torch.float32, device="cuda")
    w_scale = torch.zeros((N, 1), dtype=torch.float32, device="cuda")
    _check(gemm_a8w8_CK(XQ, WQ, x_scale, w_scale))


def test_gemm_a8w8_bpreshuffle_returns_empty_result_for_m_zero():
    XQ = torch.zeros((0, K), dtype=dtypes.fp8, device="cuda")
    WQ = torch.zeros((N, K), dtype=dtypes.fp8, device="cuda")
    x_scale = torch.zeros((0, 1), dtype=torch.float32, device="cuda")
    w_scale = torch.zeros((N, 1), dtype=torch.float32, device="cuda")
    _check(gemm_a8w8_bpreshuffle(XQ, WQ, x_scale, w_scale))


def test_gemm_a8w8_blockscale_returns_empty_result_for_m_zero():
    XQ = torch.zeros((0, K), dtype=dtypes.fp8, device="cuda")
    WQ = torch.zeros((N, K), dtype=dtypes.fp8, device="cuda")
    x_scale = torch.zeros((0, 1), dtype=torch.float32, device="cuda")
    w_scale = torch.zeros((N, 1), dtype=torch.float32, device="cuda")
    _check(gemm_a8w8_blockscale(XQ, WQ, x_scale, w_scale))


def test_gemm_a8w8_blockscale_bpreshuffle_returns_empty_result_for_m_zero():
    XQ = torch.zeros((0, K), dtype=dtypes.fp8, device="cuda")
    WQ = torch.zeros((N, K), dtype=dtypes.fp8, device="cuda")
    x_scale = torch.zeros((0, 1), dtype=torch.float32, device="cuda")
    w_scale = torch.zeros((N, 1), dtype=torch.float32, device="cuda")
    _check(gemm_a8w8_blockscale_bpreshuffle(XQ, WQ, x_scale, w_scale))


def test_gemm_a8w8_blockscale_abpreshuffle_returns_empty_result_for_m_zero():
    # m is read from x_scale.shape[0]; A-preshuffle pads A to m + (m & 1)
    # rows, which is 0 for m=0.
    XQ = torch.zeros((0, K), dtype=dtypes.fp8, device="cuda")
    WQ = torch.zeros((N, K), dtype=dtypes.fp8, device="cuda")
    x_scale = torch.zeros((0, K // 32), dtype=torch.float32, device="cuda")
    w_scale = torch.zeros((N, K // 32), dtype=torch.float32, device="cuda")
    _check(gemm_a8w8_blockscale_abpreshuffle(XQ, WQ, x_scale, w_scale))


def test_gemm_a8w8_mxfp8_returns_empty_result_for_m_zero():
    A = torch.zeros((0, K), dtype=dtypes.fp8, device="cuda")
    B = torch.zeros((N, K), dtype=dtypes.fp8, device="cuda")
    scale_a = torch.zeros((0, K // 32), dtype=torch.uint8, device="cuda")
    scale_b = torch.zeros((N, K // 32), dtype=torch.uint8, device="cuda")
    _check(gemm_a8w8_mxfp8(A, B, scale_a, scale_b))
