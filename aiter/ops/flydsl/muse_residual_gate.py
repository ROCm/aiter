# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import math
from functools import cache

import flydsl.expr as fx
import torch

from aiter.jit.utils.torch_guard import torch_compile_guard

from .kernels.muse_residual_gate import (
    _TDM_BLOCK_SIZE,
    _TDM_PREFETCH_BLOCK_SIZE,
    _TDM_SMALL_BLOCK_SIZE,
    _VMEM_BLOCK_SIZE,
    _VMEM_BLOCK_SIZE_GFX950,
    _VMEM_ROWS_PER_BLOCK_GFX950,
    _VMEM_WAVE_SIZE_GFX950,
    _VMEM_WAVES_PER_ROW_GFX950,
    _launch_tdm,
    _launch_vmem,
)
from .kernels.tensor_shim import (
    _run_compiled,
    current_stream_arg,
    device_arch,
    on_device,
    ptr_arg,
)

MUSE_RESIDUAL_GATE_ARCHS = ("gfx950", "gfx1250")


@cache
def _cu_count(index: int) -> int:
    return torch.cuda.get_device_properties(index).multi_processor_count


def _tdm_config(n_rows: int, device: torch.device) -> tuple[int, bool, bool]:
    """Pick (block size, coefficient prefetch, LDS reload) for the TDM kernel.

    Each row holds 48 KiB of LDS, so a CU fits at most 6 rows. Block 128 uses
    178 VGPRs and fits 5. Block 64 that re-reads the row from LDS fits 6, but
    each wave of workgroups runs slower. Use it only where it saves a wave.
    gfx1250 sweeps (CUDA Graph) back every threshold below.
    """
    # More lanes per row reduce latency when there are few workgroups.
    # Heuristic 64-row threshold, not from a recorded sweep.
    if n_rows <= 64:
        return _TDM_SMALL_BLOCK_SIZE, False, False
    # Up to 1,024 rows every workgroup is resident at once and latency
    # dominates, so prefetch the coefficients. Above that, the extra VGPRs push
    # rows into a second wave of workgroups (1,025 rows +11%). vs. block 128
    # without prefetch: 256 rows -11 to -14%, 512 -3 to -6%, 768 -6 to -9%,
    # 1,024 -9 to -11%.
    if n_rows <= 256:
        return _TDM_SMALL_BLOCK_SIZE, True, False
    if n_rows <= 1024:
        return _TDM_PREFETCH_BLOCK_SIZE, True, False
    index = device.index if device.index is not None else torch.cuda.current_device()
    cus = _cu_count(index)
    # 256 CUs: 1,281-1,536 rows (one wave instead of two) -15 to -17%, and
    # 2,561-3,072 rows (two instead of three) -5 to -6%. Past three waves the
    # slower waves cost more than the saved one (8,192 rows +6%).
    if n_rows <= 12 * cus and -(-n_rows // (6 * cus)) < -(-n_rows // (5 * cus)):
        return _TDM_PREFETCH_BLOCK_SIZE, False, True
    return _TDM_BLOCK_SIZE, False, False


def _muse_residual_gate_fake(stream, branch, *args, **kwargs):
    return torch.empty_like(stream), torch.empty_like(branch)


@torch_compile_guard(
    mutates_args=["residual_bf16_out"], gen_fake=_muse_residual_gate_fake
)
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
    residual_bf16_out: torch.Tensor | None = None,
    backend: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse the Muse block boundary on gfx950 and gfx1250.

    Inputs are contiguous on the same device. The FP32 residual stream and raw
    BF16 branch have matching ``[..., 8192]`` shapes. ``alpha`` and ``beta`` are
    FP32 and the effective RMSNorm weights are BF16 vectors of width 8192.
    A supplied ``post_weight`` scales the branch in BF16 before its post-norm.
    The post-norm rounds to BF16 before the FP32 residual gate. The outputs are
    the FP32 residual and its BF16 pre-normalized activation.

    ``residual_bf16_out``, when given, also receives the FP32 residual rounded
    to BF16 (round to nearest even, as ``residual.to(torch.bfloat16)``), in
    place. It is a contiguous BF16 tensor shaped like ``stream``, for example
    rows of a speculative drafter's hidden-state buffer, and must not overlap
    the inputs or outputs. This replaces a separate cast kernel that would
    re-read the FP32 residual.

    By default, gfx950 uses ``vmem`` and gfx1250 uses ``tdm``. ``tdm`` needs
    128-byte-aligned activation rows. ``vmem`` also accepts unaligned views.
    Warm up the selected backend and shape before capturing a GPU graph.
    """
    if stream.ndim == 0 or stream.shape != branch.shape or stream.shape[-1] != 8192:
        raise ValueError("stream and branch must have matching [..., 8192] shapes")
    if backend not in (None, "tdm", "vmem"):
        raise ValueError("backend must be None, 'tdm', or 'vmem'")
    if not (
        math.isfinite(post_eps)
        and post_eps > 0
        and math.isfinite(pre_eps)
        and pre_eps > 0
    ):
        raise ValueError("RMSNorm epsilons must be finite and positive")
    # Plain comparisons, not generator expressions: this wrapper is on the
    # per-layer eager path, where its host time is comparable to the kernel.
    hidden = stream.shape[-1]
    weighted_post = post_weight is not None
    if post_weight is None:
        post_weight = pre_weight
    shape = (hidden,)
    if not (
        alpha.shape == shape
        and beta.shape == shape
        and pre_weight.shape == shape
        and post_weight.shape == shape
    ):
        raise ValueError("coefficients and effective weights must have shape [8192]")
    f32, bf16 = torch.float32, torch.bfloat16
    if not (stream.dtype == f32 and alpha.dtype == f32 and beta.dtype == f32):
        raise TypeError("stream, alpha and beta must be FP32")
    if not (
        branch.dtype == bf16 and pre_weight.dtype == bf16 and post_weight.dtype == bf16
    ):
        raise TypeError("branch and effective weights must be BF16")
    device = stream.device
    if not (
        stream.is_cuda
        and branch.device == device
        and alpha.device == device
        and beta.device == device
        and pre_weight.device == device
        and post_weight.device == device
    ):
        raise ValueError("all inputs must be on the same ROCm device")
    if not (
        stream.is_contiguous()
        and branch.is_contiguous()
        and alpha.is_contiguous()
        and beta.is_contiguous()
        and pre_weight.is_contiguous()
        and post_weight.is_contiguous()
    ):
        raise ValueError("all inputs must be contiguous")
    write_bf16 = residual_bf16_out is not None
    if write_bf16:
        if not (
            residual_bf16_out.dtype == bf16
            and residual_bf16_out.shape == stream.shape
            and residual_bf16_out.device == device
            and residual_bf16_out.is_contiguous()
        ):
            raise ValueError(
                "residual_bf16_out must be a contiguous BF16 tensor shaped like "
                "stream on its device"
            )
        # Each lane stores four BF16 values at once.
        if residual_bf16_out.data_ptr() % 8:
            raise ValueError("residual_bf16_out must be 8-byte aligned")

    residual, normalized = _muse_residual_gate_fake(stream, branch)
    n_rows = stream.numel() // hidden
    if n_rows == 0:
        return residual, normalized
    if n_rows > torch.iinfo(torch.int32).max:
        raise ValueError("stream has too many rows for the launch grid")
    arch = device_arch(device)
    if arch not in MUSE_RESIDUAL_GATE_ARCHS:
        raise ValueError("the Muse fused residual gate requires gfx950 or gfx1250")
    if backend is None:
        backend = "tdm" if arch == "gfx1250" else "vmem"
    if backend == "tdm" and arch != "gfx1250":
        raise ValueError("the TDM backend requires gfx1250")

    coeff_ptrs = (
        ptr_arg(alpha, fx.Float32),
        ptr_arg(beta, fx.Float32),
        ptr_arg(pre_weight, fx.BFloat16),
        ptr_arg(post_weight, fx.BFloat16),
    )
    # Without the BF16 copy the kernel gets an unused pointer and never reads it.
    residual_bf16_ptr = ptr_arg(
        residual_bf16_out if write_bf16 else normalized, fx.BFloat16
    )
    specialization = (
        device.index,
        hidden,
        post_eps,
        pre_eps,
        weighted_post,
        write_bf16,
    )
    with on_device(device):
        gpu_stream = current_stream_arg(device)
        if backend == "tdm":
            if stream.data_ptr() % 128 or branch.data_ptr() % 128:
                raise ValueError("the TDM backend requires 128-byte-aligned inputs")
            block_size, prefetch_coeff, reload = _tdm_config(n_rows, device)
            _run_compiled(
                _launch_tdm,
                stream.view(n_rows, hidden),
                branch.view(n_rows, hidden),
                *coeff_ptrs,
                residual.view(n_rows, hidden),
                normalized.view(n_rows, hidden),
                residual_bf16_ptr,
                n_rows,
                hidden,
                block_size,
                post_eps,
                pre_eps,
                weighted_post,
                prefetch_coeff,
                reload,
                gpu_stream,
                write_bf16,
                # The row count is a launch argument: one launcher per config.
                specialization_key=(
                    *specialization,
                    block_size,
                    prefetch_coeff,
                    reload,
                ),
            )
        else:
            # Heuristic 1,024-row threshold, not from a recorded sweep.
            streaming = n_rows >= 1024
            gfx950_tiled = (
                arch == "gfx950"
                and streaming
                and n_rows % _VMEM_ROWS_PER_BLOCK_GFX950 == 0
                and stream.data_ptr() % 16 == 0
                and branch.data_ptr() % 16 == 0
            )
            block_size = _VMEM_BLOCK_SIZE
            if gfx950_tiled:
                block_size = _VMEM_WAVE_SIZE_GFX950 * _VMEM_WAVES_PER_ROW_GFX950
            elif arch == "gfx950":
                block_size = _VMEM_BLOCK_SIZE_GFX950
            _run_compiled(
                _launch_vmem,
                ptr_arg(stream, fx.Float32),
                ptr_arg(branch, fx.BFloat16),
                *coeff_ptrs,
                ptr_arg(residual, fx.Float32),
                ptr_arg(normalized, fx.BFloat16),
                residual_bf16_ptr,
                n_rows,
                hidden,
                block_size,
                post_eps,
                pre_eps,
                weighted_post,
                streaming,
                gpu_stream,
                gfx950_tiled,
                write_bf16,
                specialization_key=(
                    *specialization,
                    block_size,
                    streaming,
                    gfx950_tiled,
                ),
            )
    return residual, normalized
