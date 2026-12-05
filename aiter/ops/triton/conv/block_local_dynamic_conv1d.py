# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import torch
import triton

from aiter.jit.utils.torch_guard import torch_compile_guard
from aiter.ops.triton._triton_kernels.conv.block_local_dynamic_conv1d import (
    _block_local_dynamic_conv1d_kernel,
)
from aiter.ops.triton.utils._triton.arch_info import get_arch
from aiter.ops.triton.utils.conv_config_utils import get_conv_config

__all__ = ["block_local_dynamic_conv1d"]

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16)
_KERNEL_SIZE = 2
_CONFIG_NAME = "BLOCK-LOCAL-DYNAMIC-CONV1D"


def _validate_inputs(
    x: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    block_size: int,
    group_size: int,
) -> None:
    if x.ndim != 2:
        raise ValueError(f"x must be 2D, got shape {tuple(x.shape)}")
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")

    rows, channels = x.shape
    if rows % block_size:
        raise ValueError(f"rows={rows} must be divisible by block_size={block_size}")
    if channels % group_size:
        raise ValueError(
            f"channels={channels} must be divisible by group_size={group_size}"
        )

    expected_base = (_KERNEL_SIZE, channels)
    if tuple(base.shape) != expected_base:
        raise ValueError(f"base shape must be {expected_base}, got {tuple(base.shape)}")
    expected_delta = (rows, _KERNEL_SIZE, channels // group_size)
    if tuple(delta.shape) != expected_delta:
        raise ValueError(
            f"delta shape must be {expected_delta}, got {tuple(delta.shape)}"
        )

    if x.dtype not in _SUPPORTED_DTYPES:
        raise ValueError(f"x dtype must be float16 or bfloat16, got {x.dtype}")
    if delta.dtype != x.dtype or base.dtype != x.dtype:
        raise ValueError(
            "x, delta, and base must have the same dtype, got "
            f"{x.dtype}, {delta.dtype}, and {base.dtype}"
        )
    if delta.device != x.device or base.device != x.device:
        raise ValueError(
            "x, delta, and base must be on the same device, got "
            f"{x.device}, {delta.device}, and {base.device}"
        )
    if x.device.type != "cuda":
        raise ValueError(
            "block-local dynamic convolution requires a ROCm accelerator, "
            f"got {x.device}"
        )
    if get_arch() != "gfx950":
        raise ValueError("block-local dynamic convolution supports gfx950 only")

    if x.stride(1) != 1 or x.stride(0) < channels:
        raise ValueError(
            "x must be channel-contiguous with a nonoverlapping row stride, "
            f"got {x.stride()}"
        )
    groups = channels // group_size
    if (
        delta.stride(2) != 1
        or delta.stride(1) < groups
        or delta.stride(0) < delta.stride(1) + groups
    ):
        raise ValueError(
            "delta must be group-contiguous with nonoverlapping strides, "
            f"got {delta.stride()}"
        )
    if not base.is_contiguous():
        raise ValueError(f"base must be contiguous, got strides {base.stride()}")


def _fake_block_local_dynamic_conv1d(
    x: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    block_size: int,
    group_size: int,
) -> torch.Tensor:
    _validate_inputs(x, delta, base, block_size, group_size)
    return torch.empty(x.shape, dtype=x.dtype, device=x.device)


@torch_compile_guard(mutates_args=[], gen_fake=_fake_block_local_dynamic_conv1d)
def block_local_dynamic_conv1d(
    x: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    block_size: int,
    group_size: int,
) -> torch.Tensor:
    """Apply a grouped dynamic two-tap convolution inside fixed row blocks.

    Args:
        x: Input with shape ``[rows, channels]``. The channel stride must be
            one. The row stride must be at least ``channels``.
        delta: Dynamic weights with shape
            ``[rows, 2, channels // group_size]``. The group stride must be
            one. The tap stride must be at least ``channels // group_size``.
            The row stride must be at least the tap stride plus that group
            count.
        base: Contiguous fixed weights with shape ``[2, channels]``.
        block_size: Positive block size. ``rows`` must be divisible by it.
        group_size: Positive group size. ``channels`` must be divisible by it.

    Returns:
        A contiguous tensor with the shape, dtype, and device of ``x``.

    The op supports float16 and bfloat16 on gfx950 ROCm devices. All inputs
    must have the same dtype and device. The kernel size is exactly two.
    Accumulation uses FP32. State does not cross a row-block boundary.
    A zero-sized output returns a typed contiguous empty tensor without a
    kernel launch.
    Unlike stateful ``causal_conv1d``, this op uses row-dynamic weights and
    does not read or write state.
    """
    _validate_inputs(x, delta, base, block_size, group_size)
    output = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    rows, channels = x.shape
    if output.numel() == 0:
        return output

    config = get_conv_config(_CONFIG_NAME).copy()
    kernel_block_size = config.pop("BLOCK_SIZE")
    grid = (rows, triton.cdiv(channels, kernel_block_size))
    with torch.cuda.device(x.device):
        _block_local_dynamic_conv1d_kernel[grid](
            x,
            delta,
            base,
            output,
            x.stride(0),
            delta.stride(0),
            delta.stride(1),
            base.stride(0),
            output.stride(0),
            channels=channels,
            row_block_size=block_size,
            group_size=group_size,
            BLOCK_SIZE=kernel_block_size,
            **config,
        )
    return output
