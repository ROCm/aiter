# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# Regression test for #8984: batched GEMM entry points must treat a zero
# batch or a zero row count as a no-op, answered before the tuned-config
# lookup and the kernel launch, not after.

import torch

from aiter.ops.batched_gemm_op_a8w8 import (
    batched_gemm_a8w8_CK,
    batched_gemm_a8w8_mxscale,
    batched_gemm_a8w8_mxscale_bpreshuffle,
)
from aiter.ops.batched_gemm_op_bf16 import batched_gemm_bf16_CK
from aiter.utility import dtypes

M, N, K = 4, 256, 512


def test_batched_gemm_bf16_returns_empty_result_for_batch_zero():
    XQ = torch.zeros((0, M, K), dtype=dtypes.bf16, device="cuda")
    WQ = torch.zeros((0, N, K), dtype=dtypes.bf16, device="cuda")
    out = batched_gemm_bf16_CK(XQ, WQ)
    assert out.shape == (0, M, N)
    assert out.dtype == dtypes.bf16


def test_batched_gemm_bf16_returns_empty_result_for_m_zero():
    B = 4
    XQ = torch.zeros((B, 0, K), dtype=dtypes.bf16, device="cuda")
    WQ = torch.zeros((B, N, K), dtype=dtypes.bf16, device="cuda")
    out = batched_gemm_bf16_CK(XQ, WQ)
    assert out.shape == (B, 0, N)
    assert out.dtype == dtypes.bf16


def test_batched_gemm_a8w8_returns_empty_result_for_batch_zero():
    XQ = torch.zeros((0, M, K), dtype=torch.int8, device="cuda")
    WQ = torch.zeros((0, N, K), dtype=torch.int8, device="cuda")
    x_scale = torch.zeros((0, M, 1), dtype=torch.float32, device="cuda")
    w_scale = torch.zeros((0, N, 1), dtype=torch.float32, device="cuda")
    out = batched_gemm_a8w8_CK(XQ, WQ, x_scale, w_scale)
    assert out.shape == (0, M, N)
    assert out.dtype == dtypes.bf16


def test_batched_gemm_a8w8_mxscale_returns_empty_result_for_m_zero():
    G = 4
    x = torch.zeros((0, G, K), dtype=dtypes.fp8, device="cuda")
    wo_a = torch.zeros((G, N, K), dtype=dtypes.fp8, device="cuda")
    x_scale = torch.zeros((0, G, K // 32), dtype=torch.uint8, device="cuda")
    w_scale = torch.zeros((G, N // 32, K // 32), dtype=torch.uint8, device="cuda")
    out = batched_gemm_a8w8_mxscale(x, wo_a, x_scale, w_scale)
    assert out.shape == (0, G, N)
    assert out.dtype == dtypes.bf16


def test_batched_gemm_a8w8_mxscale_bpreshuffle_returns_empty_result_for_m_zero():
    G = 4
    x = torch.zeros((0, G, K), dtype=dtypes.fp8, device="cuda")
    wo_a = torch.zeros((G, N, K), dtype=dtypes.fp8, device="cuda")
    x_scale = torch.zeros((0, G, K // 32), dtype=torch.uint8, device="cuda")
    w_scale = torch.zeros((G, N // 32, K // 32), dtype=torch.uint8, device="cuda")
    out = batched_gemm_a8w8_mxscale_bpreshuffle(x, wo_a, x_scale, w_scale)
    assert out.shape == (0, G, N)
    assert out.dtype == dtypes.bf16
