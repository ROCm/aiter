# SPDX-License-Identifier: MIT
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
"""Direct FP32 FMA convolution for contiguous NCDHW activations on gfx1151."""

import functools
import json
from pathlib import Path

import torch

from aiter.aot.flydsl.aot_launch import aot_factory
from aiter.aot.flydsl.call_warm_up import replayed_entry
from aiter.jit.utils.chip_info import get_gfx_runtime


@functools.lru_cache(maxsize=1)
def _tiles():
    path = Path(__file__).parent / "configs/gfx1151/conv3d_fp32.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _config(n, c, co, oh, ow, stride, single):
    # Only single-frame 3x3x3 causal calls use the measured rows.
    key = f"{n}x{c}x{co}x{oh}x{ow}x{stride}"
    entry = _tiles().get(key) if single else None
    if entry is not None:
        nx, nk, threads, lanes = (entry[k] for k in ("nx", "nk", "threads", "lanes"))
        if (
            all(type(v) is int for v in (nx, nk, threads, lanes))
            and nx in (4, 8, 16)
            and nk in (4, 8, 16)
            and nx * nk <= 64
            and threads in (64, 128, 256)
            and lanes in (8, 16, 32)
            and ow % nx == 0
            and co % nk == 0
        ):
            return nx, nk, threads, lanes
        raise ValueError(f"Invalid Conv3d tile for {key}")
    nx = min(8, ow & -ow)
    nk = min(8, co & -co)
    return nx, nk, 128, 16


@aot_factory("conv3d_fp32_gfx1151")
@functools.lru_cache(maxsize=128)
def _launcher(device, shape, tile):
    from .kernels.conv.conv3d_fp32_gfx1151 import build

    return build(*shape, *tile)


def _exact_shape(signature, arch, cu_num):
    # The replay already includes the exact shape. There is no token axis.
    return ()


@replayed_entry(
    "conv3d_fp32_gfx1151",
    archs=("gfx1151",),
    variants="aiter.ops.flydsl.conv3d_fp32:_exact_shape",
)
def conv3d_fp32(x, weight, bias, stride=(1, 1, 1), *, causal_keyframe=False):
    """Compute FP32 3x3x3 cross-correlation with bias on gfx1151.

    Inputs are dense NCDHW, OIDHW and O. Apply spatial padding before calling.
    Temporal padding is zero unless causal_keyframe=True, which requires D=1
    and implies exactly two leading zero planes. Only the last filter plane
    contributes in that case. Inference only, groups=1 and dilation=1.
    """
    if not x.is_cuda or get_gfx_runtime() != "gfx1151":
        raise ValueError("conv3d_fp32 requires gfx1151")
    if x.ndim != 5 or weight.ndim != 5 or bias is None:
        raise ValueError("Expected NCDHW input, OIDHW filter and bias")
    for t in (x, weight, bias):
        if t.device != x.device or t.dtype != torch.float32 or not t.is_contiguous():
            raise ValueError("Expected contiguous FP32 tensors on one device")
        if torch.is_grad_enabled() and t.requires_grad:
            raise ValueError("conv3d_fp32 is inference only")
    if (
        not isinstance(stride, (list, tuple))
        or len(stride) != 3
        or any(type(s) is not int or s not in (1, 2) for s in stride)
    ):
        raise ValueError("Expected three strides of 1 or 2")
    st, sh, sw = stride
    n, c, d, h, w = x.shape
    co = weight.size(0)
    if weight.shape != (co, c, 3, 3, 3) or bias.shape != (co,):
        raise ValueError("Expected [O, C, 3, 3, 3] filter and [O] bias")
    if type(causal_keyframe) is not bool or (causal_keyframe and d != 1):
        raise ValueError("Only a single frame can omit temporal padding")
    od = 1 if causal_keyframe else (d - 3) // st + 1
    oh, ow = (h - 3) // sh + 1, (w - 3) // sw + 1
    if min(n, co, c, od, oh, ow) <= 0:
        raise ValueError("Empty input or output")
    if n * od > 65535 or max(x.numel(), weight.numel(), n * co * od * oh * ow) >= 2**29:
        raise ValueError("Conv3d shape exceeds grid or signed 32-bit byte limits")
    from flydsl import expr as fx

    from .kernels.tensor_shim import _run_compiled, ptr_arg

    shape = (n, c, d, h, w, co, 3, 3, 3, st, sh, sw, causal_keyframe)
    tile = _config(n, c, co, oh, ow, sw, causal_keyframe and sh == sw)
    _, nk, threads, lane_limit = tile
    if co > 65535 * nk * (threads // lane_limit):
        raise ValueError("Conv3d output channels exceed the grid limit")
    with torch.cuda.device(x.device):
        y = x.new_empty((n, co, od, oh, ow))
        stream = torch.cuda.current_stream(x.device)
        _run_compiled(
            _launcher.lazy(x.device, shape, tile),
            *(ptr_arg(t, fx.Float32) for t in (x, weight, bias, y)),
            stream,
        )
        for t in (x, weight, bias):
            t.record_stream(stream)
    return y
