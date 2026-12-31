# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import triton
import triton.language as tl

from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr


@triton.jit
def _window_axis(x, length: tl.constexpr, size: tl.constexpr, shift: tl.constexpr):
    index = (x + shift) // size
    left = index * size - shift
    start = tl.maximum(left, 0)
    end = tl.minimum(left + size, length)
    return index, start, end - start


@triton.jit(
    repr=make_kernel_repr(
        "window_partition_3d",
        ["RESTORE", "BLOCK", "G", "D", "num_warps", "waves_per_eu"],
    )
)
def _window_partition_3d_kernel(
    Q,
    K,
    V,
    GK,
    GV,
    QP,
    KP,
    VP,
    CU_Q,
    CU_K,
    T: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    WT: tl.constexpr,
    WH: tl.constexpr,
    WW: tl.constexpr,
    ST: tl.constexpr,
    SH: tl.constexpr,
    SW: tl.constexpr,
    G: tl.constexpr,
    WIDTH: tl.constexpr,
    D: tl.constexpr,
    Q_STRIDE: tl.constexpr,
    K_STRIDE: tl.constexpr,
    V_STRIDE: tl.constexpr,
    GK_STRIDE: tl.constexpr,
    GV_STRIDE: tl.constexpr,
    Q_HEAD: tl.constexpr,
    K_HEAD: tl.constexpr,
    V_HEAD: tl.constexpr,
    GK_HEAD: tl.constexpr,
    GV_HEAD: tl.constexpr,
    TOTAL_Q: tl.constexpr,
    TOTAL_K: tl.constexpr,
    WINDOWS: tl.constexpr,
    RESTORE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    mask = col < WIDTH
    b = row // (T * H * W)
    t = row // (H * W) % T
    y = row // W % H
    x = row % W
    it, t0, dt = _window_axis(t, T, WT, ST)
    iy, y0, dy = _window_axis(y, H, WH, SH)
    ix, x0, dx = _window_axis(x, W, WW, SW)

    # Count valid tokens in earlier slabs, strips and windows. No padded grid or index table.
    start = (b * T + t0) * H * W + dt * (y0 * W + dy * x0)
    offset = ((t - t0) * dy + y - y0) * dx + x - x0
    packed = start + offset
    channel = col % D
    head = col // D
    if RESTORE:
        value = tl.load(QP + packed * Q_STRIDE + head * Q_HEAD + channel, mask, 0)
        tl.store(Q + row * WIDTH + col, value, mask)
    else:
        NT: tl.constexpr = tl.cdiv(T + ST, WT)
        NH: tl.constexpr = tl.cdiv(H + SH, WH)
        NW: tl.constexpr = tl.cdiv(W + SW, WW)
        NG: tl.constexpr = tl.cdiv(T, WT)
        spatial = iy * NW + ix
        first = t0 // WT
        groups = (t0 + dt - 1) // WT - first + 1
        if ST == 0:
            prior = b * NG + it
        else:
            # The first shifted interval overlaps one group and each interior interval overlaps two.
            prior = b * (NG + NT - 1) + tl.maximum(2 * it - 1, 0)
        k_start = start + (prior * NH * NW + spatial * groups) * G
        q = tl.load(Q + row * Q_STRIDE + head * Q_HEAD + channel, mask, 0)
        k = tl.load(K + row * K_STRIDE + head * K_HEAD + channel, mask, 0)
        v = tl.load(V + row * V_STRIDE + head * V_HEAD + channel, mask, 0)
        tl.store(QP + packed * WIDTH + col, q, mask)
        kv = (k_start + offset) * WIDTH + col
        tl.store(KP + kv, k, mask)
        tl.store(VP + kv, v, mask)
        if offset == 0:
            window = (b * NT + it) * NH * NW + spatial
            tl.store(CU_Q + window, start)
            tl.store(CU_K + window, k_start)
            if window == 0:
                tl.store(CU_Q + WINDOWS, TOTAL_Q)
                tl.store(CU_K + WINDOWS, TOTAL_K)
            if G > 0:
                for i in range(groups * G):
                    src = (b * NG + first) * G + i
                    dest = (k_start + dt * dy * dx + i) * WIDTH + col
                    gk = tl.load(
                        GK + src * GK_STRIDE + head * GK_HEAD + channel, mask, 0
                    )
                    gv = tl.load(
                        GV + src * GV_STRIDE + head * GV_HEAD + channel, mask, 0
                    )
                    tl.store(KP + dest, gk, mask)
                    tl.store(VP + dest, gv, mask)
