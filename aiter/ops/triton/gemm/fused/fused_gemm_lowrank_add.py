# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import torch
import triton

from aiter.jit.utils.torch_guard import torch_compile_guard
from aiter.ops.triton._triton_kernels.gemm.fused.fused_gemm_lowrank_add import (
    _fused_gemm_lowrank_add_down_kernel,
    _fused_gemm_lowrank_add_up_kernel,
    _get_config,
)
from aiter.ops.triton.utils._triton.arch_info import get_arch
from aiter.ops.triton.utils.common_utils import deserialize_str, serialize_dict
from aiter.ops.triton.utils.logger import AiterTritonLogger

_LOGGER = AiterTritonLogger()

# A Triton dot needs a power of two that is not less than 16.
_RANKS = (16, 32, 64, 128)
_K_ALIGN = 64


def _num_ksplit(K: int, block_k: int, min_split: int) -> int:
    """Largest number of equal splits of K with at least min_split columns each.
    A split has whole K blocks. A K below min_split is not split."""
    assert K % block_k == 0, f"BLOCK_SIZE_K={block_k} does not divide K={K}"
    blocks = K // block_k
    min_blocks = max(min(min_split // block_k, blocks), 1)
    return max(n for n in range(1, blocks // min_blocks + 1) if blocks % n == 0)


def fused_gemm_lowrank_add_supported(
    rank: int, K: int, x_dtype: torch.dtype
) -> tuple[bool, str]:
    """
    Whether fused_gemm_lowrank_add can run on this GPU for this rank, K and dtype of
    x. FP8 E4M3 means MXFP8. The second value is the reason if it cannot.
    """
    if rank not in _RANKS:
        return False, f"the rank must be one of {_RANKS}, got {rank}"
    if K == 0 or K % _K_ALIGN:
        return False, f"K must be a multiple of {_K_ALIGN}, got {K}"
    if x_dtype not in (torch.bfloat16, torch.float8_e4m3fn):
        return False, f"x must be bf16 or MXFP8, got {x_dtype}"
    if get_arch() != "gfx950":
        return False, f"it runs on gfx950 only, not on {get_arch()}"
    return True, ""


@torch_compile_guard(mutates_args=["out"], gen_fake=lambda *args, **kwargs: None)
def fused_gemm_lowrank_add_(
    x: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    scale: float,
    x_scale: torch.Tensor | None = None,
    groups: int = 1,
    config: str | None = None,
) -> None:
    """Launch the two kernels of fused_gemm_lowrank_add, which checks the inputs."""
    _LOGGER.info(
        "FUSED_GEMM_LOWRANK_ADD: x=%s a=%s b=%s groups=%d mxfp8=%s",
        tuple(x.shape),
        tuple(a.shape),
        tuple(b.shape),
        groups,
        x_scale is not None,
    )
    M, K = x.shape
    N, rank = out.shape[1], a.shape[0]
    config = deserialize_str(config) if config else _get_config(M, N, K, rank)[0]
    block_m = config.pop("BLOCK_SIZE_M")
    block_n = config.pop("BLOCK_SIZE_N")
    block_k = config.pop("BLOCK_SIZE_K")
    num_ksplit = _num_ksplit(K, block_k, config.pop("MIN_SPLITK_BLOCK_SIZE"))

    partial = torch.empty((num_ksplit, M, rank), dtype=torch.float32, device=x.device)
    _fused_gemm_lowrank_add_down_kernel[(triton.cdiv(M, block_m), num_ksplit)](
        x,
        None if x_scale is None else x_scale.view(torch.uint8),
        a,
        partial,
        M,
        K,
        K // num_ksplit,
        x.stride(0),
        0 if x_scale is None else x_scale.stride(0),
        IS_MXFP8=x_scale is not None,
        RANK=rank,
        BLOCK_SIZE_M=block_m,
        BLOCK_SIZE_K=block_k,
        **config,
    )
    grid = (triton.cdiv(M // groups, block_m), groups, triton.cdiv(N, block_n))
    _fused_gemm_lowrank_add_up_kernel[grid](
        partial,
        b,
        out,
        M,
        N,
        num_ksplit,
        scale,
        GROUPS=groups,
        RANK=rank,
        BLOCK_SIZE_M=block_m,
        BLOCK_SIZE_N=block_n,
        **config,
    )


def fused_gemm_lowrank_add(
    x: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    scale: float,
    x_scale: torch.Tensor | None = None,
    groups: int = 1,
    config: dict | None = None,
) -> torch.Tensor:
    """
    Computes out += scale * (X @ A^T) @ B^T in place, in two launches.

    A LoRA adapter uses this to add its delta to the output of the base GEMM. It
    reads the same input as the base GEMM, which can be BF16 or MXFP8.

    Args:
        x (torch.Tensor): Input with shape (M, K). BF16, or FP8 E4M3 with x_scale.
            The rows can have a stride.
        a (torch.Tensor): BF16 factor with shape (R, K).
        b (torch.Tensor): BF16 factor with shape (groups * N, R).
        out (torch.Tensor): BF16 or FP32 tensor with shape (M, N). Changed in place.
        scale (float): Multiplier of the product.
        x_scale (Optional[torch.Tensor]): E8M0 scales of x with shape (M, K // 32),
            as float8_e8m0fnu or as uint8 codes. One scale is for 32 columns.
        groups (int): Row m of x is in group m % groups. Group g uses rows
            [g * N, (g + 1) * N) of b. All groups use the same a.
        config (Optional[dict]): Used instead of the tuned config.

    Returns:
        torch.Tensor: out.

    Limits: gfx950 only. R is 16, 32, 64 or 128. K is a multiple of 64. M is a
    multiple of groups. a, b and out are contiguous. X @ A^T is accumulated in
    FP32 and rounded to BF16 before the second product. Code 0 in x_scale is read
    as 0, not as 2^-127, and code 255 as inf, not as NaN. Other inputs raise
    ValueError and out does not change. b and out must not overlap; this is not
    checked.
    """
    if any(t.dim() != 2 for t in (x, a, b, out)):
        raise ValueError("x, a, b and out must have two dimensions")
    (M, K), (rank, _), N = x.shape, a.shape, out.shape[1]
    ok, reason = fused_gemm_lowrank_add_supported(rank, K, x.dtype)
    if not ok:
        raise ValueError(reason)
    if groups < 1 or M % groups:
        raise ValueError(f"M={M} must be a multiple of groups={groups}")
    if a.shape[1] != K or b.shape != (groups * N, rank) or out.shape[0] != M:
        raise ValueError(
            f"shapes do not match: x={tuple(x.shape)} a={tuple(a.shape)} "
            f"b={tuple(b.shape)} out={tuple(out.shape)} groups={groups}"
        )
    x_dtype = torch.bfloat16 if x_scale is None else torch.float8_e4m3fn
    if x.dtype != x_dtype or a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16:
        raise ValueError(
            f"x must be {x_dtype} and a and b must be bf16, got "
            f"{x.dtype}, {a.dtype} and {b.dtype}"
        )
    if out.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"out must be bf16 or fp32, got {out.dtype}")
    if x_scale is not None and (
        x_scale.dtype not in (torch.float8_e8m0fnu, torch.uint8)
        or x_scale.shape != (M, K // 32)
        or x_scale.stride(1) != 1
    ):
        raise ValueError(
            f"x_scale must be E8M0 with shape {(M, K // 32)} and unit column "
            f"stride, got {x_scale.dtype} {tuple(x_scale.shape)}"
        )
    if x.stride(1) != 1 or not all(t.is_contiguous() for t in (a, b, out)):
        raise ValueError(
            "x must have unit column stride, and a, b and out must be contiguous"
        )
    tensors = (x, a, b, out) if x_scale is None else (x, a, b, out, x_scale)
    if x.device.type != "cuda" or any(t.device != x.device for t in tensors):
        raise ValueError("all tensors must be on the same GPU")

    if out.numel():
        config_str = None if config is None else serialize_dict(config)
        fused_gemm_lowrank_add_(x, a, b, out, float(scale), x_scale, groups, config_str)
    return out
