# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch
import torch.nn.functional as F
import triton

from aiter.ops.triton.gemm.basic.gemm_a16w8 import gemm_a16w8
from aiter.ops.triton.utils.types import get_fp8_dtypes, str_to_torch_dtype


def quantize_weight_fp8(
    weight: torch.Tensor, fp8_dtype: torch.dtype, group_size: int | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric FP8 weight quantization (per-channel or groupwise-K)."""
    N, K = weight.shape
    w_fp32 = weight.to(torch.float32)
    fp8_max = torch.finfo(fp8_dtype).max
    if group_size is None:
        max_abs = w_fp32.abs().amax(dim=1)
        scale = (max_abs / fp8_max).clamp(min=1e-12)
        q = (w_fp32 / scale[:, None]).clamp(-fp8_max, fp8_max).to(fp8_dtype)
        return q, scale.to(torch.float32)
    assert K % group_size == 0
    num_groups = K // group_size
    w_g = w_fp32.view(N, num_groups, group_size)
    max_abs = w_g.abs().amax(dim=2)
    scale = (max_abs / fp8_max).clamp(min=1e-12)
    q = (w_g / scale[:, :, None]).clamp(-fp8_max, fp8_max).to(fp8_dtype).view(N, K)
    return q, scale.to(torch.float32)


def quantize_weight_int8(
    weight: torch.Tensor, group_size: int | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric INT8 weight quantization (per-channel when group_size is None, else groupwise-K)."""
    N, K = weight.shape
    w_fp32 = weight.to(torch.float32)
    if group_size is None:
        max_abs = w_fp32.abs().amax(dim=1)
        scale = (max_abs / 127.0).clamp(min=1e-12)
        q = torch.round(w_fp32 / scale[:, None]).clamp(-127, 127).to(torch.int8)
        return q, scale.to(torch.float32)
    assert K % group_size == 0
    num_groups = K // group_size
    w_g = w_fp32.view(N, num_groups, group_size)
    max_abs = w_g.abs().amax(dim=2)
    scale = (max_abs / 127.0).clamp(min=1e-12)
    q = torch.round(w_g / scale[:, :, None]).clamp(-127, 127).to(torch.int8).view(N, K)
    return q, scale.to(torch.float32)


def run_torch(
    x: torch.Tensor,
    w_q: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    _, K = w_q.shape
    if w_scale.ndim == 1:
        w_deq = w_q.to(torch.float32) * w_scale[:, None].to(torch.float32)
    elif w_scale.shape[1] == 1:
        w_deq = w_q.to(torch.float32) * w_scale.to(torch.float32)
    else:
        group_size = K // w_scale.shape[1]
        w_deq = w_q.to(torch.float32) * w_scale.to(torch.float32).repeat_interleave(
            group_size, dim=1
        )
    out = F.linear(
        x.to(torch.float32),
        w_deq,
        bias.to(torch.float32) if bias is not None else None,
    )
    return out.to(dtype)


def generate_inputs(
    M: int,
    N: int,
    K: int,
    dtype: torch.dtype = torch.bfloat16,
    group_size: int | None = None,
    with_bias: bool = False,
    col_major_w: bool = True,
):
    torch.manual_seed(0)
    x = torch.randn((M, K), dtype=dtype, device="cuda") / 4.0
    w_ref = torch.randn((N, K), dtype=dtype, device="cuda") / 4.0
    w_q, w_scale = quantize_weight_int8(w_ref, group_size=group_size)
    if col_major_w:
        w_q = w_q.T.contiguous().T
    bias = torch.randn((N,), dtype=dtype, device="cuda") / 4.0 if with_bias else None
    return x, w_q, w_scale, bias


@pytest.mark.parametrize("dtype_str", ["bf16", "fp16"])
@pytest.mark.parametrize(
    "M, N, K",
    [
        (1, 1024, 2048),
        (4, 2048, 2048),
        (4, 4096, 4096),
        (8, 3072, 1024),
        (13, 300, 192),
        (32, 1024, 512),
        (128, 2048, 1024),
    ],
)
@pytest.mark.parametrize("with_bias", [False, True])
def test_gemm_a16w8_per_channel(dtype_str, M, N, K, with_bias):
    dtype = str_to_torch_dtype[dtype_str]
    x, w_q, w_scale, bias = generate_inputs(
        M, N, K, dtype=dtype, group_size=None, with_bias=with_bias
    )
    ref = run_torch(x, w_q, w_scale, bias=bias, dtype=dtype)
    out = gemm_a16w8(x, w_q, w_scale, bias=bias, dtype=dtype)
    triton.testing.assert_close(out, ref, atol=5e-2, rtol=5e-2)


@pytest.mark.parametrize("group_size", [16, 32, 64, 128])
@pytest.mark.parametrize(
    "M, N, K",
    [
        (1, 1024, 512),
        (4, 4096, 2048),
        (16, 1536, 1024),
        (64, 1024, 512),
    ],
)
def test_gemm_a16w8_groupwise(group_size, M, N, K):
    dtype = torch.bfloat16
    x, w_q, w_scale, bias = generate_inputs(
        M, N, K, dtype=dtype, group_size=group_size, with_bias=True
    )
    ref = run_torch(x, w_q, w_scale, bias=bias, dtype=dtype)
    out = gemm_a16w8(x, w_q, w_scale, bias=bias, dtype=dtype)
    triton.testing.assert_close(out, ref, atol=5e-2, rtol=5e-2)


@pytest.mark.parametrize("group_size", [None, 64])
@pytest.mark.parametrize("with_bias", [False, True])
def test_gemm_a16w8_splitk_and_skip_reduce(group_size, with_bias):
    M, N, K = 4, 2048, 2048
    dtype = torch.bfloat16
    x, w_q, w_scale, bias = generate_inputs(
        M, N, K, dtype=dtype, group_size=group_size, with_bias=with_bias
    )
    ref = run_torch(x, w_q, w_scale, bias=bias, dtype=dtype)
    cfg = {
        "BLOCK_SIZE_M": 16,
        "BLOCK_SIZE_N": 64,
        "BLOCK_SIZE_K": 64,
        "GROUP_SIZE_M": 1,
        "num_warps": 4,
        "num_stages": 2,
        "waves_per_eu": 2,
        "matrix_instr_nonkdim": 16,
        "cache_modifier": None,
        "NUM_KSPLIT": 4,
    }
    out = gemm_a16w8(x, w_q, w_scale, bias=bias, dtype=dtype, config=cfg)
    triton.testing.assert_close(out, ref, atol=5e-2, rtol=5e-2)

    out_pp = gemm_a16w8(
        x, w_q, w_scale, bias=bias, dtype=dtype, config=cfg, skip_reduce=True
    )
    assert out_pp.dim() == 3 and out_pp.shape[0] == 4
    assert out_pp.dtype == torch.float32
    triton.testing.assert_close(
        out_pp.sum(dim=0).to(dtype), ref, atol=5e-2, rtol=5e-2
    )


def test_gemm_a16w8_unaligned_group_k():
    """GROUP_K=96 is larger than BLOCK_SIZE_K=64 but not a multiple of it."""
    M, N, K, group_size = 16, 256, 192, 96
    dtype = torch.bfloat16
    x, w_q, w_scale, bias = generate_inputs(
        M, N, K, dtype=dtype, group_size=group_size, with_bias=True
    )
    ref = run_torch(x, w_q, w_scale, bias=bias, dtype=dtype)
    cfg = {
        "BLOCK_SIZE_M": 16,
        "BLOCK_SIZE_N": 64,
        "BLOCK_SIZE_K": 64,
        "GROUP_SIZE_M": 1,
        "num_warps": 4,
        "num_stages": 2,
        "waves_per_eu": 2,
        "matrix_instr_nonkdim": 16,
        "cache_modifier": None,
        "NUM_KSPLIT": 1,
    }
    out = gemm_a16w8(x, w_q, w_scale, bias=bias, dtype=dtype, config=cfg)
    triton.testing.assert_close(out, ref, atol=5e-2, rtol=5e-2)


def test_gemm_a16w8_fp16_large_scale_no_overflow():
    """Applying group scales in FP32 avoids FP16 overflow when w * scale > 65504."""
    M, N, K, group_size = 16, 64, 64, 16
    dtype = torch.float16
    x = torch.full((M, K), 1.0 / 1024.0, dtype=dtype, device="cuda")
    w_q = torch.full((N, K), 127, dtype=torch.int8, device="cuda")
    w_scale = torch.full(
        (N, K // group_size), 1024.0, dtype=torch.float32, device="cuda"
    )
    ref = run_torch(x, w_q, w_scale, dtype=dtype)
    cfg = {
        "BLOCK_SIZE_M": 16,
        "BLOCK_SIZE_N": 64,
        "BLOCK_SIZE_K": 64,
        "GROUP_SIZE_M": 1,
        "num_warps": 4,
        "num_stages": 2,
        "waves_per_eu": 2,
        "matrix_instr_nonkdim": 16,
        "cache_modifier": None,
        "NUM_KSPLIT": 1,
    }
    out = gemm_a16w8(x, w_q, w_scale, dtype=dtype, config=cfg)
    assert torch.isfinite(out).all()
    triton.testing.assert_close(out, ref, atol=1e-1, rtol=1e-2)


@pytest.mark.parametrize("num_ksplit", [1, 4])
def test_gemm_a16w8_strided_bias(num_ksplit):
    M, N, K = 8, 256, 512
    dtype = torch.bfloat16
    x, w_q, w_scale, _ = generate_inputs(M, N, K, dtype=dtype, group_size=64)
    bias_storage = torch.randn((N * 2,), dtype=dtype, device="cuda") / 4.0
    bias = bias_storage[::2]
    assert not bias.is_contiguous()
    ref = run_torch(x, w_q, w_scale, bias=bias, dtype=dtype)
    cfg = {
        "BLOCK_SIZE_M": 16,
        "BLOCK_SIZE_N": 64,
        "BLOCK_SIZE_K": 64,
        "GROUP_SIZE_M": 1,
        "num_warps": 4,
        "num_stages": 2,
        "waves_per_eu": 2,
        "matrix_instr_nonkdim": 16,
        "cache_modifier": None,
        "NUM_KSPLIT": num_ksplit,
    }
    out = gemm_a16w8(x, w_q, w_scale, bias=bias, dtype=dtype, config=cfg)
    triton.testing.assert_close(out, ref, atol=5e-2, rtol=5e-2)


@pytest.mark.parametrize("dtype_str", ["bf16", "fp16"])
@pytest.mark.parametrize("group_size", [None, 64])
def test_gemm_a16w8_fp8_weights(dtype_str, group_size):
    _, e4m3_dtype = get_fp8_dtypes()
    M, N, K = 16, 512, 512
    dtype = str_to_torch_dtype[dtype_str]
    torch.manual_seed(0)
    x = torch.randn((M, K), dtype=dtype, device="cuda") / 4.0
    w_ref = torch.randn((N, K), dtype=dtype, device="cuda") / 4.0
    w_q, w_scale = quantize_weight_fp8(w_ref, e4m3_dtype, group_size=group_size)
    bias = torch.randn((N,), dtype=dtype, device="cuda") / 4.0
    ref = run_torch(x, w_q, w_scale, bias=bias, dtype=dtype)
    out = gemm_a16w8(x, w_q, w_scale, bias=bias, dtype=dtype)
    triton.testing.assert_close(out, ref, atol=5e-2, rtol=5e-2)


def test_gemm_a16w8_preallocated_and_empty_m():
    dtype = torch.bfloat16
    x, w_q, w_scale, _ = generate_inputs(4, 512, 256, dtype=dtype, col_major_w=False)
    ref = run_torch(x, w_q, w_scale, dtype=dtype)
    y = torch.empty((4, 512), dtype=dtype, device="cuda")
    out = gemm_a16w8(x, w_q, w_scale, dtype=dtype, y=y)
    assert out.data_ptr() == y.data_ptr()
    triton.testing.assert_close(out, ref, atol=5e-2, rtol=5e-2)

    x_empty = torch.empty((0, 256), dtype=dtype, device="cuda")
    out_empty = gemm_a16w8(x_empty, w_q, w_scale, dtype=dtype)
    assert out_empty.shape == (0, 512)
    assert out_empty.dtype == dtype

    splitk_cfg = {
        "BLOCK_SIZE_M": 16,
        "BLOCK_SIZE_N": 64,
        "BLOCK_SIZE_K": 64,
        "GROUP_SIZE_M": 1,
        "num_warps": 4,
        "num_stages": 2,
        "waves_per_eu": 2,
        "matrix_instr_nonkdim": 16,
        "cache_modifier": None,
        "NUM_KSPLIT": 4,
    }
    x_empty_k = torch.empty((0, 2048), dtype=dtype, device="cuda")
    _, w_k, s_k, _ = generate_inputs(1, 512, 2048, dtype=dtype, col_major_w=False)
    out_empty_pp = gemm_a16w8(
        x_empty_k, w_k, s_k, dtype=dtype, config=splitk_cfg, skip_reduce=True
    )
    assert out_empty_pp.shape == (4, 0, 512)
    assert out_empty_pp.dtype == torch.float32


def test_gemm_a16w8_invalid_inputs():
    x = torch.randn((4, 256), dtype=torch.bfloat16, device="cuda")
    w_bad_k = torch.randint(-127, 127, (512, 128), dtype=torch.int8, device="cuda")
    s = torch.ones((512,), dtype=torch.float32, device="cuda")
    with pytest.raises(AssertionError):
        gemm_a16w8(x, w_bad_k, s)

    w = torch.randint(-127, 127, (512, 256), dtype=torch.int8, device="cuda")
    s_bad_g = torch.ones((512, 3), dtype=torch.float32, device="cuda")
    with pytest.raises(AssertionError):
        gemm_a16w8(x, w, s_bad_g)

    y_bad_shape = torch.empty((1, 512), dtype=torch.bfloat16, device="cuda")
    with pytest.raises(AssertionError):
        gemm_a16w8(x, w, s, y=y_bad_shape)

    y_bad_device = torch.empty((4, 512), dtype=torch.bfloat16, device="cpu")
    with pytest.raises(AssertionError):
        gemm_a16w8(x, w, s, y=y_bad_device)
