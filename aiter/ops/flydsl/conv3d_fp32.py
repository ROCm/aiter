# SPDX-License-Identifier: MIT
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
"""FP32 convolution for dense NCDHW and NDHWC activations on supported GPUs."""

import functools
import json
from pathlib import Path

import torch

from aiter.aot.flydsl.aot_launch import aot_factory
from aiter.aot.flydsl.call_warm_up import replayed_entry
from aiter.jit.utils.chip_info import get_gfx_runtime

SUPPORTED_GFX = ("gfx1100", "gfx1150", "gfx1151", "gfx1201")


@functools.cache
def _tiles(arch):
    path = Path(__file__).parent / "configs" / arch / "conv3d_fp32.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _config(arch, shape, co, stride, oh, ow, single):
    n, c, d, h, w = shape
    st, sh, sw = stride
    if single and d == 1:
        # Temporal stride has no effect on a single output plane.
        key = f"{n}x{c}x{co}x{oh}x{ow}x{sw}" if sh == sw else None
    else:
        key = f"full_{n}x{c}x{d}x{h}x{w}x{co}x{st}x{sh}x{sw}"
    entry = _tiles(arch).get(key)
    if entry is not None:
        nx, nk, threads, lanes = (entry[k] for k in ("nx", "nk", "threads", "lanes"))
        unroll_filter = entry.get("unroll_filter", False)
        ny = entry.get("ny", 1)
        algorithm = entry.get("algorithm", "direct")
        group = entry.get("channel_group", 1)
        if (
            type(unroll_filter) is bool
            and all(type(v) is int for v in (nx, ny, nk, threads, lanes, group))
            and nx in (1, 2, 4, 8, 16)
            and nk in (1, 2, 4, 8, 16)
            and nx * ny * nk <= 64
            and threads in (32, 64, 128, 256)
            and lanes in (8, 16, 32)
            and ow % nx == 0
            and co % nk == 0
        ):
            tile = (nx, nk, threads, lanes, unroll_filter)
            if ny == 1 and algorithm == "direct" and group == 1:
                return tile
            # Two-row tiles consume all nine spatial taps in one iteration.
            # A channel group visits adjacent output blocks before moving on.
            blocks = co // nk
            waves = threads // lanes
            if (
                ny == 2
                and oh % ny == 0
                and unroll_filter
                and not single
                and n == 1
                and d == 3
                and st == sh == sw == 1
                and algorithm in ("direct", "winograd")
                and (algorithm == "direct" or (nx % 2 == 0 and nx * ny * nk <= 32))
                and group > 0
                and blocks % (waves * group) == 0
                and (
                    group == 1 or (oh // ny * (ow // nx) + lanes - 1) // lanes <= 65535
                )
            ):
                return (*tile, ny, algorithm == "winograd", group)
        raise ValueError(f"Invalid Conv3d tile for {key}")
    nx = min(8, ow & -ow)
    nk = min(8, co & -co)
    return nx, nk, 128, 16, False


# Exact full-convolution overrides for batch one and unit strides.
# The vertical tiles use temporal Winograd. Other tiles use direct FMA.
_WINOGRAD_GFX = ("gfx1100", "gfx1150", "gfx1151", "gfx1201")
_WINOGRAD = ((6, 4, 384, 384, False), 32, 3)
_WINOGRAD_SMALL = ((6, 4, 128, 128, False), 16, 3)

# (arch, C, D, H, W, O, weight_last) -> (strip tile, channel split, output depth tile).
_NDHWC_FULL_TILES = {
    ("gfx1100", 12, 3, 74, 130, 160, False): ((8, 8, 128, 32, False), 4, 1),
    ("gfx1100", 512, 3, 11, 18, 512, True): ((16, 4, 256, 32, True), 32, 1),
    **{
        (arch, 128, 5, 38, 66, 128, weight_last): (
            _WINOGRAD_SMALL if arch == "gfx1150" else _WINOGRAD
        )
        for arch in _WINOGRAD_GFX
        for weight_last in (False, True)
    },
    **{
        (arch, 256, 5, 20, 34, 512, weight_last): _WINOGRAD
        for arch in _WINOGRAD_GFX
        for weight_last in (False, True)
        if not (arch == "gfx1150" and weight_last)
    },
}


def _full_tile(arch, c, d, h, w, co, weight_last, device):
    key = (arch, c, d, h, w, co, weight_last)
    # At this shape only the 12-CU part benefits from the smaller tile.
    if (
        key == ("gfx1150", 256, 5, 20, 34, 512, True)
        and torch.cuda.get_device_properties(device).multi_processor_count == 12
    ):
        return _WINOGRAD_SMALL
    return _NDHWC_FULL_TILES.get(key)


def _ndhwc_config(arch, c, co, ow, sw, single, weight_last):
    """Return the strip tile and the number of lanes reducing input channels."""
    # For RGB, a block shares a spatial strip across output channels.
    if c == 3 and ow % 16 == 0 and co % 2 == 0:
        return (16, 2, 64, 1, single), 1
    if single and c % 32 == 0 and co % 64 == 0 and ow % 16 == 0:
        # One wave reuses an OIDHW filter row across 32 pixels. Use two
        # adjacent strips per channel tile and loop over the filter rows.
        if sw == 1 and not weight_last:
            if ow % 32 == 0:
                threads = 128 if arch == "gfx1100" and ow % 64 == 0 else 256
                return (32, 4, threads, 64, False), 32
            if arch == "gfx1201" and ow == 16:
                return (16, 8, 256, 64, False), 16
            return (16, 4, 64, 32, True), 16
        # A narrow downsample has fewer strips to distribute across waves.
        if sw == 2 and ow == 16:
            if arch == "gfx1150" and weight_last:
                return (8, 8, 64, 32, False), 16
            if arch != "gfx1150" and not weight_last:
                if arch == "gfx1201":
                    return (16, 8, 512, 32, False), 16
                return (16, 8, 256, 64, False), 16
        return (16, 8, 64, 32, False), 32
    # For full convolutions keep the grid within the smallest channel
    # capacity below. Channels-last weights allow a full wave to read
    # adjacent input channels from both tensors.
    if (
        not single
        and sw == 1
        and c % 32 == 0
        and co % 8 == 0
        and ow % 16 == 0
        and co <= 65535 * 4
    ):
        if ow % 32 == 0:
            if arch == "gfx1201":
                if weight_last:
                    return (16, 8, 64, 32, True), 32
                # Three wave pairs cover three groups of output channels.
                return (16, 8, 192, 64, True), 16
            if arch == "gfx1100" and not weight_last:
                return (16, 4, 32, 32, True), 32
            if not weight_last:
                return (32, 4, 256, 64, False), 32
            if arch == "gfx1151" and co >= 256:
                return (16, 8, 256, 64, True), 32
            return (16, 8, 64, 32, arch != "gfx1150"), 32
        # A 16-pixel output row has only one full strip.
        if ow == 16:
            if arch == "gfx1151":
                if weight_last:
                    return (16, 4, 256, 64, True), 32
                return (8, 8, 32, 32, True), 8
            if not weight_last and arch in ("gfx1100", "gfx1201"):
                threads = 256 if arch == "gfx1100" else 128
                return (16, 8, threads, 64, True), 16
        nk = 8 if arch == "gfx1201" else 4
        return (16, nk, 64, 32, True), 32 if weight_last else 16
    nx = 1 if c % 2 else min(8, ow & -ow)
    unroll = single and sw == 1 and c % 2 == 0
    nk = min(4 if unroll else 8, co & -co)
    return (nx, nk, 64, 32, unroll), min(16, c & -c)


@aot_factory("conv3d_fp32")
@functools.lru_cache(maxsize=128)
def _launcher(device, shape, tile, channels_last, weight_last, split, depth_tile):
    from .kernels.conv.conv3d_fp32 import build

    return build(
        *shape, *tile[:5], channels_last, weight_last, split, depth_tile, *tile[5:]
    )


def _exact_shape(signature, arch, cu_num):
    # The replay already includes the exact shape. There is no token axis.
    return ()


@replayed_entry(
    "conv3d_fp32",
    archs=SUPPORTED_GFX,
    variants="aiter.ops.flydsl.conv3d_fp32:_exact_shape",
)
def conv3d_fp32(
    x, weight, bias, stride=(1, 1, 1), *, causal_keyframe=False, ndhwc=False
):
    """Compute FP32 3x3x3 cross-correlation with bias on supported GPUs.

    By default, x and y have PyTorch NCDHW shape. A non-default dense
    channels_last_3d input retains that memory format. Set ndhwc=True for
    explicit contiguous [N, D, H, W, C] input and output. When both formats
    are contiguous the default is NCDHW. Weights always have OIDHW shape,
    with either contiguous or channels_last_3d storage for NDHWC activations.
    Selected full convolutions use FP32 Winograd transforms over space
    (NCDHW) or time (NDHWC).
    Bias is contiguous. Apply spatial padding before calling.
    With causal_keyframe=True, supply the one or two available input planes
    in chronological order. The missing leading planes are implicitly zero,
    and the result has one time plane. Otherwise supply all temporal padding.
    Inference only, groups=1 and dilation=1.
    """
    arch = get_gfx_runtime()
    if not x.is_cuda or arch not in SUPPORTED_GFX:
        raise ValueError(f"conv3d_fp32 requires one of {SUPPORTED_GFX}")
    if x.ndim != 5 or weight.ndim != 5 or bias is None:
        raise ValueError("Expected 5D input, OIDHW filter and bias")
    if type(ndhwc) is not bool:
        raise ValueError("ndhwc must be a bool")
    channels_last = ndhwc or not x.is_contiguous()
    if ndhwc:
        if not x.is_contiguous():
            raise ValueError("Expected contiguous NDHWC input")
    elif channels_last and not x.is_contiguous(memory_format=torch.channels_last_3d):
        raise ValueError("Expected contiguous or channels_last_3d input")
    weight_last = not weight.is_contiguous()
    if weight_last and not (
        channels_last and weight.is_contiguous(memory_format=torch.channels_last_3d)
    ):
        raise ValueError("Unsupported Conv3d weight layout")
    if not bias.is_contiguous():
        raise ValueError("Expected a contiguous bias")
    for t in (x, weight, bias):
        if t.device != x.device or t.dtype != torch.float32:
            raise ValueError("Expected FP32 tensors on one device")
        if torch.is_grad_enabled() and t.requires_grad:
            raise ValueError("conv3d_fp32 is inference only")
    if (
        not isinstance(stride, (list, tuple))
        or len(stride) != 3
        or any(type(s) is not int or s not in (1, 2) for s in stride)
    ):
        raise ValueError("Expected three strides of 1 or 2")
    st, sh, sw = stride
    if ndhwc:
        n, d, h, w, c = x.shape
    else:
        n, c, d, h, w = x.shape
    co = weight.size(0)
    if weight.shape != (co, c, 3, 3, 3) or bias.shape != (co,):
        raise ValueError("Expected [O, C, 3, 3, 3] filter and [O] bias")
    if type(causal_keyframe) is not bool or (causal_keyframe and d not in (1, 2)):
        raise ValueError("causal_keyframe requires one or two input planes")
    od = 1 if causal_keyframe else (d - 3) // st + 1
    oh, ow = (h - 3) // sh + 1, (w - 3) // sw + 1
    if min(n, co, c, od, oh, ow) <= 0:
        raise ValueError("Empty input or output")
    if n * od > 65535 or max(x.numel(), weight.numel(), n * co * od * oh * ow) >= 2**29:
        raise ValueError("Conv3d shape exceeds grid or signed 32-bit byte limits")
    from flydsl import expr as fx

    from .kernels.tensor_shim import _run_compiled, ptr_arg

    shape = (n, c, d, h, w, co, 3, 3, 3, st, sh, sw, causal_keyframe)
    depth_tile = 1
    override = None
    if channels_last and n == 1 and (st, sh, sw) == (1, 1, 1) and not causal_keyframe:
        override = _full_tile(arch, c, d, h, w, co, weight_last, x.device)
    if override is not None:
        tile, split, depth_tile = override
    elif channels_last:
        tile, split = _ndhwc_config(arch, c, co, ow, sw, causal_keyframe, weight_last)
    else:
        split = 1
        tile = _config(arch, x.shape, co, stride, oh, ow, causal_keyframe)
    _, nk, threads, lane_limit, _ = tile[:5]
    if co > 65535 * nk * (threads // lane_limit):
        raise ValueError("Conv3d output channels exceed the grid limit")
    with torch.cuda.device(x.device):
        if channels_last:
            y = x.new_empty((n, od, oh, ow, co))
            if not ndhwc:
                y = y.movedim(-1, 1)
        else:
            y = x.new_empty((n, co, od, oh, ow))
        stream = torch.cuda.current_stream(x.device)
        _run_compiled(
            _launcher.lazy(
                x.device, shape, tile, channels_last, weight_last, split, depth_tile
            ),
            *(ptr_arg(t, fx.Float32) for t in (x, weight, bias, y)),
            stream,
        )
        for t in (x, weight, bias):
            t.record_stream(stream)
    return y
