# SPDX-License-Identifier: MIT
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["ROWS"])
def _scatter_routes(C, S, R, Out, T, ROWS, BLOCK: tl.constexpr):
    route = tl.program_id(0)
    token = route // 6
    row = tl.load(R + route)
    if (row >= 0) & (row < ROWS):
        part = tl.program_id(1)
        x = part * BLOCK + tl.arange(0, BLOCK)
        v = tl.load(C + token * 1280 + x)
        tl.store(Out + row * 1280 + x, v)
        if part == 0:
            k = tl.arange(0, 64)
            scales = tl.load(S + token * 40 + k, k < 40, 0)
            tl.store(T + (row // 16) * 640 + k * 16 + row % 16, scales, k < 40)


def materialize(c, s, r, m):
    if not (
        r.dim() == 2
        and 0 < r.shape[0] <= 96
        and r.shape[1] == 6
        and r.dtype == torch.int32
        and c.is_cuda
        and c.device == s.device == r.device
        and c.is_contiguous()
        and s.is_contiguous()
        and r.is_contiguous()
        and c.shape == (r.shape[0], 5120)
        and s.shape == (r.shape[0], 160)
        and c.dtype in (torch.float8_e4m3fn, torch.uint8)
        and s.dtype in (torch.float8_e8m0fnu, torch.uint8)
        and 0 < m <= 8192
        and m % 16 == 0
    ):
        raise ValueError("unsupported C16 scatter geometry")
    n = r.shape[0]
    # A discarded row has no reader in the gather. The activation and MX
    # scale reduction operate within one row (32 columns); padding cannot
    # affect another row's codes or scale. Avoid two graph-wide fills.
    o = torch.empty((1, m, 5120), device=c.device, dtype=torch.uint8)
    t = torch.empty((1, m, 160), device=c.device, dtype=torch.uint8)
    _scatter_routes[(n * 6, 5)](
        c.view(torch.int32),
        s.view(torch.int32),
        r,
        o.view(torch.int32),
        t.view(torch.int32),
        m,
        256,
        num_warps=2,
    )
    return o, t


@triton.jit(do_not_specialize=["M", "ROWS"])
def _weighted_gather(X, R, W, Y, M, ROWS, BLOCK: tl.constexpr):
    t = tl.program_id(0)
    if t < M:
        col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        acc = tl.full((BLOCK,), 0.0, tl.float32)
        for j in tl.static_range(6):
            r = tl.load(R + t * 6 + j)
            valid = (r >= 0) & (r < ROWS)
            w = tl.load(W + t * 6 + j, valid, 0.0).to(tl.float32)
            a = tl.load(X + tl.maximum(0, r) * 5120 + col, valid, 0.0).to(tl.float32)
            acc = acc + w * a
        tl.store(Y + t * 5120 + col, acc.to(tl.bfloat16))


def vhalf(grouped, routes, weights, out):
    n = routes.shape[0] if routes.dim() == 2 else 0
    rows, tail = divmod(grouped.numel(), 5120)
    if not (
        grouped.is_cuda
        and grouped.device == routes.device == weights.device == out.device
        and routes.dtype == torch.int32
        and weights.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and out.shape == (n, 5120)
        and not tail
        and routes.is_contiguous()
        and weights.is_contiguous()
        and grouped.is_contiguous()
        and out.is_contiguous()
        and out.dtype == grouped.dtype == torch.bfloat16
        and routes.shape == weights.shape == (n, 6)
        and 0 < n <= 96
        and 0 < rows <= 8192
    ):
        raise ValueError("unsupported C16 reduction geometry")
    _weighted_gather[(n, 10)](
        grouped, routes, weights, out, n, rows, 512, num_warps=2, enable_fp_fusion=False
    )
    return out
