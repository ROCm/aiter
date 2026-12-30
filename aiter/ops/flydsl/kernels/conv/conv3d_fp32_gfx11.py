# SPDX-License-Identifier: MIT
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
"""Direct FP32 FMA convolution. One lane owns a horizontal strip and several channels."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import gpu, range_constexpr


def build(
    batch,
    c,
    d,
    h,
    w,
    cout,
    kt,
    kh,
    kw,
    st,
    sh,
    sw,
    single,
    nx,
    nk,
    threads,
    lane_limit,
    unroll_filter,
):
    # W layout is OIDHW. For a causal keyframe all but its last time slice
    # multiply padding zeros, so skip them without materializing a copy.
    active = 1 if single else kt
    od = (d - active) // st + 1
    oh = (h - kh) // sh + 1
    ow = (w - kw) // sw + 1
    assert ow % nx == cout % nk == 0
    strips = ow // nx
    spatial = oh * strips
    area = h * w
    pitch = d * area
    kernel_size = kt * kh * kw
    first_t = kt - active
    nloads = (nx - 1) * sw + kw
    # The unrolled tiles share a filter across a wave. Mask the final
    # spatial group instead of reducing the number of lanes per filter.
    lanes = lane_limit if unroll_filter else min(lane_limit, spatial & -spatial)
    filter_rows = active * kh if unroll_filter else 1
    # HIP requires grid.x * block.x < 2**32. On very large, poorly
    # divisible planes, use the whole block for spatial strips instead.
    if ((spatial + lanes - 1) // lanes) * threads >= 2**32:
        lanes = threads
    rows = threads // lanes
    blocks = (cout // nk + rows - 1) // rows

    @flyc.kernel
    def kernel(x: fx.Tensor, weight: fx.Tensor, bias: fx.Tensor, y: fx.Tensor):
        tid = fx.Int32(gpu.thread_id("x"))
        m = fx.Int32(gpu.block_id("x")) * lanes + tid % lanes
        k = (fx.Int32(gpu.block_id("y")) * rows + tid // lanes) * nk
        nt = fx.Int32(gpu.block_id("z"))
        valid = k < cout
        if fx.const_expr(spatial % lanes != 0):
            valid = valid & (m < spatial)
        if valid:
            base = (
                (nt // od) * c * pitch
                + (nt % od) * st * area
                + (m // strips) * sh * w
                + (m % strips) * nx * sw
            )
            zero = [fx.Float32(0.0) for _ in range_constexpr(nx * nk)]
            for it, acc in range(
                fx.Int32(0),
                fx.Int32(c * active * kh // filter_rows),
                fx.Int32(1),
                init=zero,
            ):
                result = list(acc)
                for row in range_constexpr(filter_rows):
                    if fx.const_expr(unroll_filter):
                        ch = it
                        t = row // kh
                        r = row % kh
                    else:
                        ch = it // (active * kh)
                        t = (it // kh) % active
                        r = it % kh
                    xi = base + ch * pitch + t * area + r * w
                    wi = (
                        k * c * kernel_size
                        + ch * kernel_size
                        + ((t + first_t) * kh + r) * kw
                    )
                    vals = [x[xi + j] for j in range_constexpr(nloads)]
                    for col in range_constexpr(kw):
                        for q in range_constexpr(nk):
                            wf = weight[wi + q * c * kernel_size + col]
                            for j in range_constexpr(nx):
                                result[q * nx + j] = fx.fma(
                                    vals[j * sw + col], wf, result[q * nx + j]
                                )
                final = yield result
            if fx.const_expr(nx * nk == 1):
                final = [final]
            dst = ((nt // od) * cout * od + nt % od + k * od) * oh * ow + m * nx
            for q in range_constexpr(nk):
                b = bias[k + q]
                for j in range_constexpr(nx):
                    y[dst + q * od * oh * ow + j] = final[q * nx + j] + b

    @flyc.jit
    def launch(
        x: fx.Pointer,
        weight: fx.Pointer,
        bias: fx.Pointer,
        y: fx.Pointer,
        stream: fx.Stream,
    ):
        src = fx.Tensor(fx.make_view(x, fx.make_layout(batch * c * pitch, 1)))
        filt = fx.Tensor(
            fx.make_view(weight, fx.make_layout(cout * c * kernel_size, 1))
        )
        offset = fx.Tensor(fx.make_view(bias, fx.make_layout(cout, 1)))
        out = fx.Tensor(fx.make_view(y, fx.make_layout(batch * cout * od * oh * ow, 1)))
        kernel(src, filt, offset, out).launch(
            grid=((spatial + lanes - 1) // lanes, blocks, batch * od),
            block=(threads, 1, 1),
            stream=stream,
        )

    return launch
