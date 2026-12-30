# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import torch
import triton

from aiter.jit.utils.chip_info import get_gfx_runtime_device
from aiter.ops.triton._triton_kernels.quant.quant_fp8_per_tensor_segment import (
    _segment_fp8_cast_kernel,
    _segment_fp8_scale_kernel,
    _segment_tile_amax_kernel,
)
from aiter.ops.triton.utils.config_utils import load_config_json, resolve_config_dir
from aiter.ops.triton.utils.logger import AiterTritonLogger

__all__ = ["quant_fp8_per_tensor_segment_m"]

_LOGGER = AiterTritonLogger()

# The byte of +inf: the infinity of e5m2, and the NaN of e4m3, which has no infinity.
_FP8_INF = {torch.float8_e4m3fn: 0x7F, torch.float8_e5m2: 0x7C}

# The kernels hold a tile of block_size x 128 values in registers. Larger tiles spill,
# and from 2048 rows they do not compile in a usable time.
_MAX_BLOCK_SIZE = 256


def _get_config(device: torch.device) -> dict:
    # The arch of the input's GPU. arch_info.get_arch() is that of the process.
    cfg_dir = resolve_config_dir(
        "quant",
        "FP8-PER-TENSOR-SEGMENT",
        backend="triton",
        arch=get_gfx_runtime_device(device.index),
    )
    return load_config_json(f"{cfg_dir}/DEFAULT.json")


def _check(x, seg_indptr, tile_seg_indptr, block_size, quant_dtype) -> None:
    if x.ndim != 2 or not x.is_contiguous() or x.device.type != "cuda":
        raise ValueError("x must be a contiguous 2-D tensor on a GPU")
    if x.shape[1] == 0:
        raise ValueError("x must have at least one column")
    if x.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"x must be bfloat16 or float32, got {x.dtype}")
    if quant_dtype not in _FP8_INF:
        raise ValueError(f"quant_dtype must be one of {tuple(_FP8_INF)}")
    if not 0 < block_size <= _MAX_BLOCK_SIZE or block_size & (block_size - 1):
        raise ValueError(
            f"block_size must be a power of two up to {_MAX_BLOCK_SIZE}, "
            f"got {block_size}"
        )
    if x.shape[0] + block_size > 2**31 - 1:
        raise ValueError("the row numbers must fit in int32")
    for name, t in (("seg_indptr", seg_indptr), ("tile_seg_indptr", tile_seg_indptr)):
        if (
            t.dtype != torch.int32
            or t.ndim != 1
            or t.numel() < 2
            or t.shape != seg_indptr.shape
            or not t.is_contiguous()
            or t.device != x.device
        ):
            raise ValueError(
                f"{name} must be a contiguous int32 tensor with shape "
                "(number of segments + 1,) on the device of x"
            )


def quant_fp8_per_tensor_segment_m(
    x: torch.Tensor,
    seg_indptr: torch.Tensor,
    tile_seg_indptr: torch.Tensor,
    block_size: int = 32,
    epsilon: float = 0.0,
    force_pow_2_scales: bool = False,
    quant_dtype: torch.dtype = torch.float8_e4m3fn,
    transpose: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Quantizes each segment of rows to FP8 with one scale for the segment. A grouped
    GEMM uses this for the rows of its groups. The number of launches does not depend
    on the number of segments.

    The scale of a segment is fp8_max / max(amax, epsilon). It is 1 if that maximum is
    0 or inf. amax ignores NaN, and a NaN in x stays NaN. An infinity in x stays an
    infinity in e5m2 and becomes NaN in e4m3.

    Args:
        x (torch.Tensor): BF16 or FP32 tensor with shape (M, K), contiguous.
        seg_indptr (torch.Tensor): int32 (S + 1,), row offsets of the S segments, from
            0 to M. A segment can be empty.
        tile_seg_indptr (torch.Tensor): int32 (S + 1,), cumulative sum of
            ceil(rows / block_size) of the segments, from 0.
        block_size (int): Rows in one tile, a power of two from 1 to 256.
        epsilon (float): Lower limit of amax in the scale.
        force_pow_2_scales (bool): Round each scale down to a power of two.
        quant_dtype (torch.dtype): torch.float8_e4m3fn or torch.float8_e5m2.
        transpose (bool): Also write the transpose of each segment.

    Returns:
        x_fp8 (torch.Tensor): (M, K) quant_dtype.
        x_fp8_t (torch.Tensor | None): (M * K,) quant_dtype, None without transpose.
            The transpose of segment s is
            x_fp8_t[K * start : K * end].view(K, end - start).
        amax (torch.Tensor): (S,) FP32, largest absolute value. 0 for an empty segment.
        scale (torch.Tensor): (S,) FP32, x_fp8 = x * scale.
        scale_inv (torch.Tensor): (S,) FP32, 1 / scale.

    Limits: gfx950 only. The kernels do not check the values of seg_indptr and
    tile_seg_indptr. Other wrong inputs raise ValueError.
    """
    _check(x, seg_indptr, tile_seg_indptr, block_size, quant_dtype)
    M, K = x.shape
    segments = seg_indptr.numel() - 1
    _LOGGER.info("QUANT_FP8_PER_TENSOR_SEGMENT_M: x=%s segments=%d", (M, K), segments)
    config = _get_config(x.device)

    # Each segment adds at most one tile that is not full.
    max_tiles = triton.cdiv(M, block_size) + segments
    tile_amax = torch.empty(max_tiles, dtype=torch.float32, device=x.device)
    amax, scale, scale_inv = torch.empty(
        (3, segments), dtype=torch.float32, device=x.device
    ).unbind()
    x_fp8 = torch.empty((M, K), dtype=quant_dtype, device=x.device)
    x_fp8_t = None
    if transpose:
        x_fp8_t = torch.empty(M * K, dtype=quant_dtype, device=x.device)

    # Triton launches on the current device.
    with torch.cuda.device(x.device):
        if M:
            _segment_tile_amax_kernel[(max_tiles,)](
                x,
                seg_indptr,
                tile_seg_indptr,
                tile_amax,
                segments,
                K,
                BLOCK_SIZE_M=block_size,
                **config["amax"],
            )
        _segment_fp8_scale_kernel[(segments,)](
            tile_seg_indptr,
            tile_amax,
            amax,
            scale,
            scale_inv,
            float(torch.finfo(quant_dtype).max),
            float(epsilon),
            FORCE_POW_2=force_pow_2_scales,
            **config["scale"],
        )
        if M:
            _segment_fp8_cast_kernel[(max_tiles,)](
                x,
                seg_indptr,
                tile_seg_indptr,
                scale,
                x_fp8,
                x_fp8_t if transpose else x_fp8,
                segments,
                K,
                FP8_INF=_FP8_INF[quant_dtype],
                TRANSPOSE=transpose,
                BLOCK_SIZE_M=block_size,
                **config["cast"],
            )
    return x_fp8, x_fp8_t, amax, scale, scale_inv
