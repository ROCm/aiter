# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import torch
import triton

from aiter.ops.triton._triton_kernels.attention.window_partition_3d import (
    _window_partition_3d_kernel,
)
from aiter.ops.triton.utils._triton import arch_info
from aiter.ops.triton.utils.config_utils import load_config_json, resolve_config_dir


def _pack_config(q, shape, window, shift, slots):
    # Never apply a process-wide tuning table to a different GPU architecture.
    props = torch.cuda.get_device_properties(q.device)
    if getattr(props, "gcnArchName", "").split(":")[0] != arch_info.get_arch():
        return {}
    folder = resolve_config_dir("attention", "window_partition_3d")
    table = load_config_json(f"{folder}/DEFAULT.json", required=False)
    if not table:
        return {}
    b, t, h, w = shape
    heads, dim = q.shape[-2:]
    wt, wh, ww = window
    st, sh, sw = shift
    key = (
        f"B{b}_T{t}_H{h}_W{w}_HEADS{heads}_D{dim}_G{slots}"
        f"_WIN{wt}x{wh}x{ww}_S{st}x{sh}x{sw}"
    )
    return table.get(key, {})


def _geometry(shape, window, shift):
    if len(shape) != 4 or len(window) != 3 or len(shift) != 3:
        raise ValueError("Expected BTHW shape and three window and shift values")
    if any(type(x) is not int or not 0 < x < 2**31 for x in (*shape, *window)):
        raise ValueError("Shape and window sizes must be positive int32 values")
    if any(type(s) is not int or not 0 <= s < w for s, w in zip(shift, window)):
        raise ValueError("Each shift must be smaller than its window size")
    b, t, h, w = shape
    if b * t * h * w >= 2**31:
        raise ValueError("Packed sequence offsets must fit int32")
    return tuple(
        triton.cdiv(n + s, size) for n, s, size in zip(shape[1:], shift, window)
    )


def _tokens(x, shape, ref):
    if (
        x.shape != shape
        or x.device != ref.device
        or x.dtype != ref.dtype
        or not x.is_cuda
        or x.dtype not in (torch.float16, torch.bfloat16)
        or x.stride(-1) != 1
        or min(x.shape[-2:]) == 0
    ):
        raise ValueError(
            "Expected matching GPU FP16 or BF16 tensors with contiguous head dimensions"
        )
    return x.view(-1, *x.shape[-2:])


def _grid(rows, width):
    # One program per token. Bound the row size and the HIP work-item count.
    if width > 16384 or rows >= 2**24:
        raise ValueError("Expected at most 16384 channels and fewer than 2**24 tokens")
    return (rows,), triton.next_power_of_2(width)


def _max_lengths(shape, window, shift, groups):
    t, h, w = shape[1:]
    wt, wh, ww = window
    st, sh, sw = shift

    def longest(n, size, s):
        return max(min(n, size - s), min(n - (size - s), size))

    area = longest(h, wh, sh) * longest(w, ww, sw)
    max_q = area * longest(t, wt, st)
    # After the clipped first window, the second is at least as long as all later ones.
    first = min(t, wt - st) * area + groups
    if t <= wt - st:
        return max_q, first
    length = min(wt, t - (wt - st))
    second = length * area + (2 if st and t > wt else 1) * groups
    return max_q, max(first, second)


def window_partition_3d(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    window: tuple[int, int, int],
    shift: tuple[int, int, int] = (0, 0, 0),
    global_k: torch.Tensor | None = None,
    global_v: torch.Tensor | None = None,
):
    """Pack FP16 or BF16 [B,T,H,W,heads,D] tensors into clipped windows.

    Window and shift use T,H,W order. A positive shift starts the first
    window before zero. Windows do not wrap. Optional global K and V have
    shape [B,ceil(T/window_t),G,heads,D]. Each window takes the G keys and
    values of each unshifted time block it overlaps. Token axes must flatten
    as a view. The last axis must be contiguous. The input must have fewer
    than 2**24 query tokens and at most 16384 channels per token. Packed KV
    lengths must fit int32. This operator is for forward inference only.

    Return packed Q, K, V in [tokens,heads,D] order, int32 cumulative Q and
    KV lengths, and the largest Q and KV lengths for varlen attention.
    """
    if q.ndim != 6:
        raise ValueError("Expected Q with shape [B,T,H,W,heads,D]")
    shape = q.shape[:4]
    nt, nh, nw = _geometry(shape, window, shift)
    b, t, h, w = shape
    heads, dim = q.shape[-2:]
    blocks = triton.cdiv(t, window[0])
    q, k, v = [_tokens(x, q.shape, q) for x in (q, k, v)]
    if (global_k is None) != (global_v is None):
        raise ValueError("Global K and V must be given together")
    slots = 0
    if global_k is not None:
        if global_k.ndim != 5 or global_k.shape[2] == 0:
            raise ValueError(
                "Expected global K with shape [B,blocks,G,heads,D] and G > 0"
            )
        slots = global_k.shape[2]
        gshape = (b, blocks, slots, heads, dim)
        global_k = _tokens(global_k, gshape, q)
        global_v = _tokens(global_v, gshape, q)

    # Each internal shifted boundary adds one overlap with an unshifted block.
    overlaps = blocks + (nt - 1 if shift[0] else 0)
    rows = b * t * h * w
    kv_rows = rows + b * overlaps * nh * nw * slots
    if kv_rows >= 2**31:
        raise ValueError("Packed KV offsets must fit int32")
    windows = b * nt * nh * nw
    grid, tile = _grid(rows, heads * dim)
    qp = torch.empty_like(q, memory_format=torch.contiguous_format)
    kp = torch.empty((kv_rows, heads, dim), dtype=q.dtype, device=q.device)
    vp = torch.empty_like(kp)
    cu_q = torch.empty(windows + 1, dtype=torch.int32, device=q.device)
    cu_k = torch.empty_like(cu_q)
    inputs = (q, k, v, global_k, global_v)
    strides = tuple(x.stride(i) if x is not None else 0 for i in (0, 1) for x in inputs)
    with torch.cuda.device(q.device):
        _window_partition_3d_kernel[grid](
            *inputs,
            qp,
            kp,
            vp,
            cu_q,
            cu_k,
            t,
            h,
            w,
            *window,
            *shift,
            slots,
            heads * dim,
            dim,
            *strides,
            rows,
            kv_rows,
            windows,
            False,
            tile,
            **_pack_config(q, shape, window, shift, slots),
        )
    max_q, max_k = _max_lengths(shape, window, shift, slots)
    return qp, kp, vp, cu_q, cu_k, max_q, max_k


def window_restore_3d(
    packed: torch.Tensor,
    shape: tuple[int, int, int, int],
    window: tuple[int, int, int],
    shift: tuple[int, int, int] = (0, 0, 0),
) -> torch.Tensor:
    """Restore packed attention output [tokens,heads,D] to [B,T,H,W,heads,D].

    Use the original B,T,H,W shape, window and shift from window_partition_3d.
    The same size and stride limits apply. This operator is for forward inference only.
    """
    _geometry(shape, window, shift)
    b, t, h, w = shape
    rows = b * t * h * w
    if packed.ndim != 3 or packed.shape[0] != rows:
        raise ValueError("Expected one packed output per query")
    packed = _tokens(packed, packed.shape, packed)
    heads, dim = packed.shape[-2:]
    grid, tile = _grid(rows, heads * dim)
    out = torch.empty((*shape, heads, dim), device=packed.device, dtype=packed.dtype)
    with torch.cuda.device(packed.device):
        _window_partition_3d_kernel[grid](
            out,
            None,
            None,
            None,
            None,
            packed,
            None,
            None,
            None,
            None,
            t,
            h,
            w,
            *window,
            *shift,
            0,
            heads * dim,
            dim,
            packed.stride(0),
            0,
            0,
            0,
            0,
            packed.stride(1),
            0,
            0,
            0,
            0,
            rows,
            0,
            0,
            True,
            tile,
        )
    return out
