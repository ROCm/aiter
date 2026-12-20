# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import torch
from triton.language import TRITON_MAX_TENSOR_NUMEL

from aiter.ops.triton._triton_kernels.common.splitk_reduce import (
    _gemm_splitk_reduce_kernel,
)
from aiter.ops.triton._triton_kernels.gemm.fused.fused_grouped_gemv_fp8 import (
    _grouped_gemv_kernel,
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
    # Both kernels load their entire tile at once.
    if max(block_n * (k // splits), splits * width) > TRITON_MAX_TENSOR_NUMEL:
        raise ValueError("GEMV or reduction tile exceeds the Triton tensor limit")


def fused_grouped_gemv_fp8(
    x: torch.Tensor, weight: torch.Tensor, *, config: dict | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project one token by group, round to BF16 and quantize the full row.

    On gfx942, x [1, 2, 4096] and weight [2, 1024, 4096] must be contiguous
    BF16 tensors on the same GPU. Use config to override the launch for tuning.
    Return FP8 E4M3FNUZ values [1, 2048] and one FP32 scale [1, 1].
    """
    if x.shape != (1, 2, 4096) or weight.shape != (2, 1024, 4096):
        raise ValueError("Expected x [1, 2, 4096] and weight [2, 1024, 4096]")
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise TypeError("Expected BF16 inputs")
    if not x.is_contiguous() or not weight.is_contiguous():
        raise ValueError("Expected contiguous inputs")
    if not x.is_cuda or x.device != weight.device:
        raise ValueError("Expected inputs on the same GPU")

    m, groups, k = x.shape
    n = weight.shape[1]
    width = groups * n
    with torch.cuda.device(x.device):
        # get_arch() caches the target for the config loader across devices.
        props = torch.cuda.get_device_properties(x.device)
        arch = getattr(props, "gcnArchName", "").partition(":")[0]
        if arch != "gfx942" or get_arch() != arch:
            raise ValueError("Expected gfx942 for both the input GPU and Triton target")
        if config is None:
            config, _ = get_gemm_config("FUSED-GROUPED-GEMV-FP8", m, n, k, B=groups)
        _validate_config(config, n, k, width)
        block_n = config["BLOCK_SIZE_N"]
        splits = config["NUM_KSPLIT"]
        split_k = compute_splitk_params({"NUM_KSPLIT": splits}, k)["SPLITK_BLOCK_SIZE"]

        partial = torch.empty((splits, m, width), dtype=torch.float32, device=x.device)
        out = torch.empty((m, width), dtype=torch.float8_e4m3fnuz, device=x.device)
        scale = torch.empty((m, 1), dtype=torch.float32, device=x.device)
        _grouped_gemv_kernel[(n // block_n, groups, splits)](
            x,
            weight,
            partial,
            groups,
            n,
            k,
            block_n,
            split_k,
            num_warps=config["num_warps"],
        )
        # A single tile covers both groups so the output has one scale per token.
        _gemm_splitk_reduce_kernel[(1, 1)](
            partial,
            out,
            None,
            m,
            width,
            *partial.stride(),
            *out.stride(),
            BLOCK_SIZE_M=m,
            BLOCK_SIZE_N=width,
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
