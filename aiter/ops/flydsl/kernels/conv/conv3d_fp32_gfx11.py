# SPDX-License-Identifier: MIT
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
"""Direct FP32 FMA convolution. Lanes can cooperate on a strip of output pixels."""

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
    channels_last=False,
    weight_last=False,
):
    # For a causal keyframe all but the last time slice of the filter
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
    # Dense element strides are constants for each compiled specialization.
    x_channel, x_pixel = (1, c) if channels_last else (pitch, 1)
    w_channel, w_tap = (1, c) if weight_last else (kernel_size, 1)
    y_channel, y_pixel = (1, cout) if channels_last else (od * oh * ow, 1)
    first_t = kt - active
    nloads = (nx - 1) * sw + kw
    # The unrolled tiles share a filter across a wave. Mask the final
    # spatial group instead of reducing the number of lanes per filter.
    # NDHWC assigns adjacent input channels to a power-of-two subgroup.
    # Every lane in a subgroup has the same spatial and output bounds.
    split = min(16, c & -c) if channels_last else 1
    reductions = split.bit_length() - 1
    lanes = lane_limit // split
    if not (channels_last or unroll_filter):
        lanes = min(lanes, spatial & -spatial)
    filter_rows = active * kh if unroll_filter else 1
    # HIP requires grid.x * block.x < 2**32. On very large, poorly
    # divisible planes, use the whole block for spatial strips instead.
    if ((spatial + lanes - 1) // lanes) * threads >= 2**32:
        lanes = threads // split
    rows = threads // (lanes * split)
    blocks = (cout // nk + rows - 1) // rows

    @flyc.kernel
    def kernel(x: fx.Tensor, weight: fx.Tensor, bias: fx.Tensor, y: fx.Tensor):
        tid = fx.Int32(gpu.thread_id("x"))
        m = fx.Int32(gpu.block_id("x")) * lanes + (tid // split) % lanes
        k = (fx.Int32(gpu.block_id("y")) * rows + tid // (lanes * split)) * nk
        nt = fx.Int32(gpu.block_id("z"))
        valid = k < cout
        if fx.const_expr(spatial % lanes != 0):
            valid = valid & (m < spatial)
        if valid:
            base = (
                (nt // od) * c * pitch
                + (nt % od) * st * area * x_pixel
                + (m // strips) * sh * w * x_pixel
                + (m % strips) * nx * sw * x_pixel
            )
            zero = [fx.Float32(0.0) for _ in range_constexpr(nx * nk)]
            for it, acc in range(
                fx.Int32(0),
                fx.Int32(c * active * kh // (filter_rows * split)),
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
                    if fx.const_expr(split > 1):
                        ch = fx.Int32(ch) * split + tid % split
                    xi = base + ch * x_channel + t * area * x_pixel + r * w * x_pixel
                    wi = (
                        k * c * kernel_size
                        + ch * w_channel
                        + ((t + first_t) * kh + r) * kw * w_tap
                    )
                    vals = [x[xi + j * x_pixel] for j in range_constexpr(nloads)]
                    for col in range_constexpr(kw):
                        for q in range_constexpr(nk):
                            wf = weight[wi + q * c * kernel_size + col * w_tap]
                            for j in range_constexpr(nx):
                                result[q * nx + j] = fx.fma(
                                    vals[j * sw + col], wf, result[q * nx + j]
                                )
                final = yield result
            if fx.const_expr(nx * nk == 1):
                final = [final]
            for step in range_constexpr(reductions):
                final = [
                    final[j] + final[j].shuffle_xor(fx.Int32(1 << step), fx.Int32(32))
                    for j in range_constexpr(nx * nk)
                ]
            if fx.const_expr(channels_last):
                dst = (nt * oh * ow + m * nx) * cout + k
            else:
                dst = ((nt // od) * cout * od + nt % od + k * od) * oh * ow + m * nx
            if tid % split == 0:
                for q in range_constexpr(nk):
                    b = bias[k + q]
                    for j in range_constexpr(nx):
                        y[dst + q * y_channel + j * y_pixel] = final[q * nx + j] + b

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
