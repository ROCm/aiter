# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import math

import flydsl.expr as fx
import torch

from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.jit.utils.torch_guard import torch_compile_guard

from .kernels.muse_residual_gate import (
    _TDM_BLOCK_SIZE,
    _TDM_SMALL_BLOCK_SIZE,
    _VMEM_BLOCK_SIZE,
    _launch_tdm,
    _launch_vmem,
)
from .kernels.tensor_shim import _run_compiled, current_stream_arg, ptr_arg


def _muse_residual_gate_fake(stream, branch, *args, **kwargs):
    return torch.empty_like(stream), torch.empty_like(branch)


@torch_compile_guard(mutates_args=[], gen_fake=_muse_residual_gate_fake)
def flydsl_muse_residual_gate_rmsnorm(
    stream: torch.Tensor,
    branch: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    pre_weight: torch.Tensor,
    *,
    post_weight: torch.Tensor | None = None,
    post_eps: float = 1e-8,
    pre_eps: float = 1e-5,
    backend: str = "tdm",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse the Muse block boundary on gfx1250.

    Inputs are contiguous on the same device. The FP32 residual stream and raw
    BF16 branch have matching ``[..., 8192]`` shapes. ``alpha`` and ``beta`` are
    FP32 and the effective RMSNorm weights are BF16 vectors of width 8192.
    A supplied ``post_weight`` scales the branch in BF16 before its post-norm.
    The post-norm rounds to BF16 before the FP32 residual gate. The outputs are
    the FP32 residual and its BF16 pre-normalized activation.

    ``tdm`` uses 128-byte-aligned activation rows. ``vmem`` uses vector memory
    instructions and also accepts contiguous views with unaligned bases.
    Warm up the selected backend and shape before capturing a GPU graph.
    """
    if stream.ndim == 0 or stream.shape != branch.shape or stream.shape[-1] != 8192:
        raise ValueError("stream and branch must have matching [..., 8192] shapes")
    if backend not in ("tdm", "vmem"):
        raise ValueError("backend must be 'tdm' or 'vmem'")
    if any(not math.isfinite(eps) or eps <= 0 for eps in (post_eps, pre_eps)):
        raise ValueError("RMSNorm epsilons must be finite and positive")
    hidden = stream.shape[-1]
    weighted_post = post_weight is not None
    if post_weight is None:
        post_weight = pre_weight
    coefficients = (alpha, beta, pre_weight, post_weight)
    if any(t.shape != (hidden,) for t in coefficients):
        raise ValueError("coefficients and effective weights must have shape [8192]")
    if any(t.dtype != torch.float32 for t in (stream, alpha, beta)):
        raise TypeError("stream, alpha and beta must be FP32")
    if any(t.dtype != torch.bfloat16 for t in (branch, pre_weight, post_weight)):
        raise TypeError("branch and effective weights must be BF16")
    inputs = (stream, branch, *coefficients)
    if not stream.is_cuda or any(t.device != stream.device for t in inputs):
        raise ValueError("all inputs must be on the same ROCm device")
    if not all(t.is_contiguous() for t in inputs):
        raise ValueError("all inputs must be contiguous")

    residual, normalized = _muse_residual_gate_fake(stream, branch)
    n_rows = stream.numel() // hidden
    if n_rows == 0:
        return residual, normalized
    if n_rows > torch.iinfo(torch.int32).max:
        raise ValueError("stream has too many rows for the launch grid")
    if get_gfx_runtime() != "gfx1250":
        raise ValueError("the Muse fused residual gate requires gfx1250")

    coeff_ptrs = (
        ptr_arg(alpha, fx.Float32),
        ptr_arg(beta, fx.Float32),
        ptr_arg(pre_weight, fx.BFloat16),
        ptr_arg(post_weight, fx.BFloat16),
    )
    specialization = (stream.device.index, hidden, post_eps, pre_eps, weighted_post)
    with torch.cuda.device(stream.device):
        gpu_stream = current_stream_arg(stream.device)
        if backend == "tdm":
            if any(t.data_ptr() % 128 for t in (stream, branch)):
                raise ValueError("the TDM backend requires 128-byte-aligned inputs")
            # More lanes per row reduce latency when there are few workgroups.
            block_size = _TDM_SMALL_BLOCK_SIZE if n_rows <= 64 else _TDM_BLOCK_SIZE
            _run_compiled(
                _launch_tdm,
                stream.view(n_rows, hidden),
                branch.view(n_rows, hidden),
                *coeff_ptrs,
                residual.view(n_rows, hidden),
                normalized.view(n_rows, hidden),
                n_rows,
                hidden,
                block_size,
                post_eps,
                pre_eps,
                weighted_post,
                gpu_stream,
                # The row count is a launch argument: one launcher per block size.
                specialization_key=(*specialization, block_size),
            )
        else:
            streaming = n_rows >= 1024
            _run_compiled(
                _launch_vmem,
                ptr_arg(stream, fx.Float32),
                ptr_arg(branch, fx.BFloat16),
                *coeff_ptrs,
                ptr_arg(residual, fx.Float32),
                ptr_arg(normalized, fx.BFloat16),
                n_rows,
                hidden,
                _VMEM_BLOCK_SIZE,
                post_eps,
                pre_eps,
                weighted_post,
                streaming,
                gpu_stream,
                specialization_key=(*specialization, streaming),
            )
    return residual, normalized
