# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""
Replaces the eager two-kernel x * gate.sigmoid() (one sigmoid pass writing
a temporary, one multiply pass reading it back) with a single pass
"""

import torch
import triton

from aiter.ops.triton._triton_kernels.fusions.fused_sigmoid_mul import (
    _fused_sigmoid_mul_kernel,
    _get_config,
)
from aiter.ops.triton.utils._triton.arch_info import get_arch
from aiter.ops.triton.utils.config_utils import load_config_json, resolve_config_dir
from aiter.ops.triton.utils.logger import AiterTritonLogger

_LOGGER = AiterTritonLogger()

__all__ = ["fused_sigmoid_mul"]

# Both archs run the gfx1250 Gluon kernel and read its config tree.
_GLUON_SUPPORTED_ARCHS = ("gfx1250", "gfx1250-strict")


def _is_row_strided_2d(t: torch.Tensor) -> bool:
    return t.dim() == 2 and t.stride(1) == 1 and t.stride(0) >= t.shape[1]


def fused_sigmoid_mul(
    x: torch.Tensor,
    gate: torch.Tensor,
    out: torch.Tensor | None = None,
    *,
    rms_group_size: int = 0,
    rms_eps: float = 0.0,
    round_sigmoid: bool = False,
) -> torch.Tensor:
    """``out = x * sigmoid(gate)`` in one pass; writes into x when out is None.

    x, gate and out are contiguous, or 2-D views with a dense last dimension.
    With rms_group_size, apply weightless RMSNorm to each group of x first and
    round it to x.dtype. This mode takes 2-D tensors and groups that divide
    both the row and tile widths. round_sigmoid rounds the gate before the
    product, as in the eager expression.
    """
    _LOGGER.info("FUSED_SIGMOID_MUL: x=%s dtype=%s", tuple(x.shape), x.dtype)

    assert x.is_cuda, "x must be a CUDA tensor"
    assert gate.device == x.device, "x and gate must be on the same device"
    assert x.dtype in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ), f"unsupported dtype: {x.dtype}"
    assert x.shape == gate.shape, f"shape mismatch: {x.shape} vs {gate.shape}"
    assert x.dtype == gate.dtype, f"dtype mismatch: {x.dtype} vs {gate.dtype}"

    if out is None:
        out = x
    else:
        assert out.shape == x.shape, f"out shape mismatch: {out.shape} vs {x.shape}"
        assert out.dtype == x.dtype, f"out dtype mismatch: {out.dtype} vs {x.dtype}"
        assert out.device == x.device, "out must be on the same device as x"

    if (
        not rms_group_size
        and x.is_contiguous()
        and gate.is_contiguous()
        and out.is_contiguous()
    ):
        # Any contiguous shape runs as one row of x.numel() elements.
        x, gate, out_2d = (t.view(1, -1) for t in (x, gate, out))
        config = _get_config()
    else:
        assert all(
            _is_row_strided_2d(t) for t in (x, gate, out)
        ), "x, gate and out must be contiguous, or 2-D with a dense last dimension"
        out_2d = out
        if (
            rms_group_size == 64
            and round_sigmoid
            and x.dtype == torch.bfloat16
            and x.shape[1] == 2048
            and not torch.compiler.is_compiling()
            and get_arch() in _GLUON_SUPPORTED_ARCHS
        ):
            path = resolve_config_dir(
                "fusions", "FUSED_SIGMOID_MUL", backend="gluon", arch="gfx1250"
            )
            tdm = dict(load_config_json(f"{path}/DEFAULT.json", required=True))
            if x.shape[0] >= tdm.pop("MIN_ROWS") and all(
                t.data_ptr() % 16 == 0 and t.stride(0) % 8 == 0 for t in (x, gate, out)
            ):
                from aiter.ops.triton._gluon_kernels.gfx1250.fusions.fused_sigmoid_mul import (
                    _rms_sigmoid_mul_gfx1250,
                )

                grid = (triton.cdiv(x.shape[0], tdm["BLOCK_ROWS"]),)
                _rms_sigmoid_mul_gfx1250[grid](
                    x,
                    gate,
                    out,
                    x.shape[0],
                    x.stride(0),
                    gate.stride(0),
                    out.stride(0),
                    rms_eps,
                    BLOCK_COLS=x.shape[1],
                    **tdm,
                )
                return out
        config = _get_config("strided")

    M, N = x.shape
    BLOCK_SIZE_M = config.pop("BLOCK_SIZE_M")
    BLOCK_SIZE_N = config.pop("BLOCK_SIZE_N")
    if rms_group_size and (
        rms_group_size < 0
        or N % rms_group_size != 0
        or BLOCK_SIZE_N % rms_group_size != 0
    ):
        raise ValueError("rms_group_size must divide the row and tile widths")
    if M == 0 or N == 0:
        return out

    grid = (triton.cdiv(N, BLOCK_SIZE_N), triton.cdiv(M, BLOCK_SIZE_M))
    _fused_sigmoid_mul_kernel[grid](
        x,
        gate,
        out_2d,
        M,
        N,
        x.stride(0),
        gate.stride(0),
        out_2d.stride(0),
        rms_eps,
        BLOCK_SIZE_M=BLOCK_SIZE_M,
        BLOCK_SIZE_N=BLOCK_SIZE_N,
        NEED_MASK=(M % BLOCK_SIZE_M != 0) or (N % BLOCK_SIZE_N != 0),
        RMS_GROUP_SIZE=rms_group_size,
        ROUND_SIGMOID=round_sigmoid,
        **config,
    )
    return out
