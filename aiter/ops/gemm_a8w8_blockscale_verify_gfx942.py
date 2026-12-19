# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Optional

import torch
from torch import Tensor

from ..jit.core import compile_ops

MD_NAME = "module_gemm_a8w8_blockscale_verify_gfx942"

MIN_M, MAX_M = 33, 192  # row tiles of 32: at least two, at most six


@compile_ops("module_gemm_a8w8_blockscale_verify_gfx942", develop=True)
def gemm_a8w8_blockscale_verify_gfx942_out(
    out: Tensor,
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    workspace: Tensor,
    counters: Tensor,
    splits: int,
    grid: int,
) -> None: ...


# the stream-K tile counters (left zero by every call) and partials, one pair per device: a captured graph keeps
# their addresses, so they only grow outside a capture
_stream_k: dict = {}


def stream_k_workspace(device: torch.device, grid: int, m: int, n: int) -> tuple[Tensor, Tensor]:
    """The stream-K workspace and counters of ``device`` for ``grid`` workgroups at M = ``m`` and N = ``n``;
    call it once with the largest grid and M before a CUDA graph capture."""
    dev = device.index if device.index is not None else torch.cuda.current_device()
    floats = grid * 2 * 32 * ((m + 31) // 32) * 128
    cur = _stream_k.get(dev)
    if cur is None or cur[0].numel() < floats or cur[1].numel() < n // 128:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "gemm_a8w8_blockscale_verify_gfx942: the stream-K workspace would grow during a graph capture; "
                "size it with stream_k_workspace() before the capture"
            )
        floats = max(floats, cur[0].numel() if cur else 0)
        ncnt = max(n // 128, cur[1].numel() if cur else 0, 1 << 10)
        _stream_k[dev] = (
            torch.empty(floats, dtype=torch.float32, device=device),
            torch.zeros(ncnt, dtype=torch.int32, device=device),
        )
    return _stream_k[dev]


def gemm_a8w8_blockscale_verify_gfx942(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    dtype: torch.dtype = torch.bfloat16,
    splits: int = 0,
    grid: int = 0,
    out: Optional[Tensor] = None,
) -> Tensor:
    """gfx942: (XQ * x_scale) @ (WQ * w_scale)^T in BF16 for 33 <= M <= 192, FP8 XQ [M, K] and WQ [N, K] (rows
    with any stride), 1 x 128 activation scales ``x_scale`` [M, K/128] and 128 x 128 weight scales
    ``w_scale`` [N/128, K/128].

    One workgroup per 128-row block of WQ holds every row of XQ, so each weight byte is read once. ``splits`` 0:
    stream-K over ``grid`` workgroups (default one per CU), the tiles shared by several workgroups summed in K
    order by the last of them, with the device's persistent workspace (``stream_k_workspace``: stream-K calls
    on a device must not overlap); ``splits`` > 1: that many K splits and a reduce kernel; 1: one pass. The
    result is bitwise repeatable in every mode."""
    assert dtype == torch.bfloat16, "BF16 out only"
    m, n = XQ.shape[0], WQ.shape[0]
    if x_scale.stride(1) != 1:
        x_scale = x_scale.contiguous()
    if out is None:
        out = torch.empty(m, n, dtype=dtype, device=XQ.device)
    if splits == 0:
        cus = torch.cuda.get_device_properties(XQ.device).multi_processor_count
        g = min(grid or cus, (n // 128) * (XQ.shape[1] // 128))
        workspace, counters = stream_k_workspace(XQ.device, g, m, n)
    else:
        kb = XQ.shape[1] // 128
        kps = -(-kb // splits)
        s = -(-kb // kps)
        g = 0
        workspace = torch.empty(s * m * n if s > 1 else 0, dtype=torch.float32, device=XQ.device)
        counters = torch.empty(0, dtype=torch.int32, device=XQ.device)
    gemm_a8w8_blockscale_verify_gfx942_out(out, XQ, WQ, x_scale, w_scale, workspace, counters, splits, g)
    return out
