# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import torch
import triton
from triton.language import TRITON_MAX_TENSOR_NUMEL

from aiter.jit.utils.chip_info import get_gfx_runtime_for_device
from aiter.ops.triton._triton_kernels.common.splitk_reduce import (
    _gemm_splitk_reduce_kernel,
)
from aiter.ops.triton._triton_kernels.gemm.batched.batched_gemm_bf16 import (
    _batched_gemm_bf16_kernel,
)
from aiter.ops.triton.utils._triton.arch_info import get_arch
from aiter.ops.triton.utils.gemm_config_utils import (
    compute_splitk_params,
    get_gemm_config,
)


def _validate_config(config, n, k, width):
    for key in ("BLOCK_SIZE_N", "NUM_KSPLIT", "num_warps", "reduce_num_warps"):
        value = config.get(key)
        if type(value) is not int or value <= 0 or value & (value - 1):
            raise ValueError(f"{key} must be a positive power of two")
    # gfx942 has 64 lanes per wave and at most 1024 threads per workgroup.
    if max(config["num_warps"], config["reduce_num_warps"]) > 16:
        raise ValueError("Expected at most 16 waves per workgroup")
    block_n, splits = config["BLOCK_SIZE_N"], config["NUM_KSPLIT"]
    if n % block_n or k % splits:
        raise ValueError("BLOCK_SIZE_N and NUM_KSPLIT must divide N and K")
    split_k = compute_splitk_params({"NUM_KSPLIT": splits}, k)["SPLITK_BLOCK_SIZE"]
    block_k = triton.next_power_of_2(split_k)
    block_width = triton.next_power_of_2(width)
    if max(block_n * block_k, splits * block_width) > TRITON_MAX_TENSOR_NUMEL:
        raise ValueError("GEMV or reduction tile exceeds the Triton tensor limit")
    return split_k, block_k, block_width


def fused_grouped_gemv_fp8(
    x: torch.Tensor, weight: torch.Tensor, *, config: dict | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project one token by group, round to BF16 and quantize the full row.

    On gfx942, x [1, G, K] and weight [G, N, K] must be contiguous BF16
    tensors on the same GPU. N must be divisible by BLOCK_SIZE_N and K by
    NUM_KSPLIT. Use config to override the launch parameters for tuning.
    Return E4M3FNUZ values [1, G * N] and one FP32 scale [1, 1].
    """
    if x.ndim != 3 or x.shape[0] != 1 or weight.ndim != 3:
        raise ValueError("Expected x [1, G, K] and weight [G, N, K]")
    m, groups, k = x.shape
    n = weight.shape[1]
    if min(groups, n, k) <= 0 or weight.shape[0] != groups or weight.shape[2] != k:
        raise ValueError("Expected positive dimensions and matching G and K")
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise TypeError("Expected BF16 inputs")
    if not x.is_contiguous() or not weight.is_contiguous():
        raise ValueError("Expected contiguous inputs")
    if not x.is_cuda or x.device != weight.device:
        raise ValueError("Expected inputs on the same GPU")

    width = groups * n
    with torch.cuda.device(x.device):
        # get_arch() caches the target for the config loader across devices.
        if get_arch() != "gfx942" or get_gfx_runtime_for_device(x.device) != "gfx942":
            raise ValueError("Expected gfx942 for both the input GPU and Triton target")
        if config is None:
            config, _ = get_gemm_config("FUSED-GROUPED-GEMV-FP8", m, n, k, B=groups)
        split_k, block_k, block_width = _validate_config(config, n, k, width)
        block_n = config["BLOCK_SIZE_N"]
        splits = config["NUM_KSPLIT"]

        partial = torch.empty((splits, m, width), dtype=torch.float32, device=x.device)
        out = torch.empty((m, width), dtype=torch.float8_e4m3fnuz, device=x.device)
        scale = torch.empty((m, 1), dtype=torch.float32, device=x.device)
        # View groups as batches. The split-K planes stay contiguous across groups.
        a = x.transpose(0, 1)
        b = weight.transpose(1, 2)
        _batched_gemm_bf16_kernel[(groups, splits * (n // block_n))](
            a,
            b,
            partial,
            None,
            m,
            n,
            k,
            *a.stride(),
            *b.stride(),
            stride_cb=n,
            stride_cm=n,
            stride_cn=1,
            stride_ck=width,
            stride_biasb=n,
            HAS_BIAS=False,
            BLOCK_SIZE_M=m,
            BLOCK_SIZE_N=block_n,
            BLOCK_SIZE_K=block_k,
            GROUP_SIZE_M=m,
            NUM_KSPLIT=splits,
            SPLITK_BLOCK_SIZE=split_k,
            cache_modifier=None,
            num_warps=config["num_warps"],
            num_stages=config["num_stages"],
            waves_per_eu=config["waves_per_eu"],
        )
        # A single tile covers all groups so the output has one scale per token.
        _gemm_splitk_reduce_kernel[(1, 1)](
            partial,
            out,
            None,
            m,
            width,
            *partial.stride(),
            *out.stride(),
            BLOCK_SIZE_M=m,
            BLOCK_SIZE_N=block_width,
            ACTUAL_KSPLIT=splits,
            MAX_KSPLIT=splits,
            ADD_BIAS=False,
            activation="",
            use_activation=False,
            KERNEL_NAME="_grouped_gemv_fp8_reduce_kernel",
            scale_ptr=scale,
            FP8_MAX=torch.finfo(out.dtype).max,
            num_warps=config["reduce_num_warps"],
        )
    return out, scale
