# SPDX-License-Identifier: MIT
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
"""FP32 convolution with optional spatial or temporal Winograd transforms."""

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
    split=1,
    depth_tile=1,
    ny=1,
    spatial_winograd=False,
    channel_group=1,
):
    # For a short causal prefix, only the last d filter planes contribute.
    active = d if single else kt
    od = (d - active) // st + 1
    oh = (h - kh) // sh + 1
    ow = (w - kw) // sw + 1
    # The two vertical strip tiles reuse a temporal F(3, 3) transform.
    temporal = (
        channels_last
        and depth_tile == 3
        and (nx, nk, threads, split) in ((6, 4, 384, 32), (6, 4, 128, 16))
    )
    if temporal:
        assert batch == 1 and threads == lane_limit
        assert (st, sh, sw) == (1, 1, 1) and (kt, kh, kw) == (3, 3, 3)
        assert oh % nx == cout % nk == c % (2 * split) == 0
        strips = oh // nx
        spatial = ow * strips
    else:
        assert ow % nx == cout % nk == 0
        strips = ow // nx
        spatial = (oh // ny) * strips
    minor = ow if temporal else strips
    x_row = nx * w if temporal else ny * w
    x_step = 1 if temporal else nx
    y_step = ow if temporal else 1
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
    assert 1 <= split <= lane_limit and split & (split - 1) == 0 and c % split == 0
    reductions = split.bit_length() - 1
    lanes = lane_limit // split
    if not (channels_last or unroll_filter):
        lanes = min(lanes, spatial & -spatial)
    # NDHWC unrolls one 3x3 plane at a time to limit register pressure.
    filter_rows = (kh if channels_last else active * kh) if unroll_filter else 1
    # HIP requires grid.x * block.x < 2**32. On very large, poorly
    # divisible planes, use the whole block for spatial strips instead.
    if ((spatial + lanes - 1) // lanes) * threads >= 2**32:
        lanes = threads // split
    rows = threads // (lanes * split)
    blocks = (cout // nk + rows - 1) // rows

    # Three adjacent output times reuse five input planes and all three
    # filter planes. Otherwise the loop visits one temporal tap at a time.
    assert depth_tile == 1 or (
        channels_last
        and not single
        and st == 1
        and od == depth_tile == 3
        and not unroll_filter
    )
    input_planes = active + depth_tile - 1 if depth_tile > 1 else 1
    taps = active if depth_tile > 1 else 1
    if ny == 2:
        assert not channels_last and unroll_filter and split == depth_tile == 1
        assert batch == 1 and not single and d == kt == kh == kw == 3
        assert sh == sw == st == 1 and oh % ny == 0
        filter_rows = kh
    outputs = nx * nk * depth_tile * ny
    count = nx * nk * 5 if temporal else outputs
    if spatial_winograd:
        # Sixteen products for each 2x2 output tile in F(2, 3) x F(2, 3).
        assert ny == 2 and nx % 2 == 0
        count = 4 * outputs
    chunk = 2 * split
    if temporal:
        # Only complete blocks can use barriers. Stage two channel slices at a time.
        assert rows == 1 and spatial % lanes == 0 and nk * 9 * chunk % threads == 0

    shared_size = chunk * nk * 45 if temporal else 1

    @fx.struct
    class Storage:
        data: fx.Array[fx.Float32, shared_size, 16]

    # For one-wave blocks, visit adjacent time tiles before advancing channels.
    time_first = channels_last and threads == 32
    time_tiles = batch * (od // depth_tile)
    y_blocks, z_blocks = (time_tiles, blocks) if time_first else (blocks, time_tiles)

    groups = (spatial + lanes - 1) // lanes
    grid = (blocks, time_tiles, groups) if temporal else (groups, y_blocks, z_blocks)

    if channel_group > 1:
        assert time_tiles == 1 and blocks % channel_group == 0
        grid = (channel_group, groups, blocks // channel_group)

    @flyc.kernel
    def kernel(x: fx.Tensor, weight: fx.Tensor, bias: fx.Tensor, y: fx.Tensor):
        if fx.const_expr(temporal):
            sm = fx.SharedAllocator().allocate(Storage).peek().data.ptr
        else:
            # The direct path needs a defined placeholder for FlyDSL control flow.
            sm = fx.Int32(0)
        tid = fx.Int32(gpu.thread_id("x"))
        if fx.const_expr(temporal):
            m = fx.Int32(gpu.block_id("z")) * lanes + (tid // split) % lanes
            kb = fx.Int32(gpu.block_id("x"))
            nt = fx.Int32(gpu.block_id("y"))
        elif fx.const_expr(channel_group > 1):
            m = fx.Int32(gpu.block_id("y")) * lanes + tid % lanes
            kb = fx.Int32(gpu.block_id("z")) * channel_group + fx.Int32(
                gpu.block_id("x")
            )
            nt = fx.Int32(0)
        else:
            m = fx.Int32(gpu.block_id("x")) * lanes + (tid // split) % lanes
            if fx.const_expr(time_first):
                kb = fx.Int32(gpu.block_id("z"))
                nt = fx.Int32(gpu.block_id("y"))
            else:
                kb = fx.Int32(gpu.block_id("y"))
                nt = fx.Int32(gpu.block_id("z"))
        nt = nt * depth_tile
        k = (kb * rows + tid // (lanes * split)) * nk
        valid = k < cout
        if fx.const_expr(spatial % lanes != 0):
            valid = valid & (m < spatial)
        # Every block is full in the temporal specialization.
        if fx.const_expr(temporal):
            sm[tid] = fx.Float32(0.0)
            valid = True
        if valid:
            base = (
                (nt // od) * c * pitch
                + (nt % od) * st * area * x_pixel
                + (m // minor) * sh * x_row * x_pixel
                + (m % minor) * sw * x_step * x_pixel
            )
            zero = [fx.Float32(0.0) for _ in range_constexpr(count)]
            for it, acc in range(
                fx.Int32(0),
                fx.Int32(c * active * kh // (taps * filter_rows * split)),
                fx.Int32(1),
                init=zero,
            ):
                result = list(acc)
                if fx.const_expr(temporal):
                    # Evaluate each length-three filter at 0, 1, -1, 2 and infinity.
                    # The inverse transform below scales each product.
                    # Three filter columns per slice, two slices per LDS fill.
                    section = fx.Int32(it) // 6
                    if fx.Int32(it) % 6 == 0:
                        gpu.barrier()
                        for slot in range_constexpr(nk * 9 * chunk // threads):
                            off = tid + slot * threads
                            out_ch = k + off // (9 * chunk)
                            in_ch = section * chunk + off % chunk
                            if fx.const_expr(weight_last):
                                start = (out_ch * 27 + (off // chunk) % 9) * c + in_ch
                            else:
                                start = (
                                    out_ch * c * 27 + in_ch * 27 + (off // chunk) % 9
                                )
                            a = weight[start]
                            b1 = weight[start + 9 * w_tap]
                            g = weight[start + 18 * w_tap]
                            plane = nk * 9 * chunk
                            sm[off] = a
                            sm[off + plane] = (a + g) + b1
                            sm[off + 2 * plane] = (a + g) - b1
                            sm[off + 3 * plane] = fx.fma(
                                fx.Float32(4.0), g, a + (b1 + b1)
                            )
                            sm[off + 4 * plane] = g
                        gpu.barrier()
                if fx.const_expr(ny == 2):
                    # Unit strides and a single output plane let us flatten
                    # input channels and time into one reduction dimension.
                    xi = base + it * area
                    wi = k * c * kernel_size + it * 9
                    if fx.const_expr(spatial_winograd):
                        # Transform each input column, then each row. Two
                        # adjacent tiles share the middle input columns.
                        vals = []
                        vu = []
                        for j in range_constexpr(nloads):
                            v0 = x[xi + j]
                            v1 = x[xi + w + j]
                            v2 = x[xi + 2 * w + j]
                            v3 = x[xi + 3 * w + j]
                            vu.append(v0 - v2)
                            vu.append(v1 + v2)
                            vu.append(v2 - v1)
                            vu.append(v1 - v3)
                        for j in range_constexpr(nx // 2):
                            for z in range_constexpr(4):
                                v0 = vu[8 * j + z]
                                v1 = vu[8 * j + 4 + z]
                                v2 = vu[8 * j + 8 + z]
                                v3 = vu[8 * j + 12 + z]
                                vals.append(v0 - v2)
                                vals.append(v1 + v2)
                                vals.append(v2 - v1)
                                vals.append(v1 - v3)
                        # Transform filters in registers. Fold the two
                        # factors of 1/2 into the inverse transform.
                        for q in range_constexpr(nk):
                            wu = []
                            for col in range_constexpr(3):
                                start = wi + q * c * kernel_size + col
                                w0 = weight[start]
                                w1 = weight[start + 3]
                                w2 = weight[start + 6]
                                wu.append(w0)
                                wu.append((w0 + w2) + w1)
                                wu.append((w0 + w2) - w1)
                                wu.append(w2)
                            for z in range_constexpr(4):
                                w0 = wu[z]
                                w1 = wu[4 + z]
                                w2 = wu[8 + z]
                                coeff = [w0, (w0 + w2) + w1, (w0 + w2) - w1, w2]
                                for bidx in range_constexpr(4):
                                    for j in range_constexpr(nx // 2):
                                        pos = ((j * nk + q) * 4 + z) * 4 + bidx
                                        result[pos] = fx.fma(
                                            vals[j * 16 + z * 4 + bidx],
                                            coeff[bidx],
                                            result[pos],
                                        )
                    else:
                        vals = [
                            x[xi + rr * w + j]
                            for rr in range_constexpr(ny + 2)
                            for j in range_constexpr(nloads)
                        ]
                        for f in range_constexpr(9):
                            for q in range_constexpr(nk):
                                wf = weight[wi + q * c * kernel_size + f]
                                for sy in range_constexpr(ny):
                                    for j in range_constexpr(nx):
                                        pos = (sy * nk + q) * nx + j
                                        result[pos] = fx.fma(
                                            vals[(sy + f // 3) * nloads + j + f % 3],
                                            wf,
                                            result[pos],
                                        )
                else:
                    for row in range_constexpr(filter_rows):
                        if fx.const_expr(depth_tile > 1):
                            ch = it // kh
                            t = 0
                            r = it % kh
                        elif fx.const_expr(
                            unroll_filter and channels_last and active > 1
                        ):
                            ch = it // active
                            t = it % active
                            r = row
                        elif fx.const_expr(unroll_filter):
                            ch = it
                            t = row // kh
                            r = row % kh
                        else:
                            ch = it // (active * kh)
                            t = (it // kh) % active
                            r = it % kh
                        if fx.const_expr(split > 1):
                            ch = fx.Int32(ch) * split + tid % split
                        if fx.const_expr(temporal):
                            xi = (
                                base + ch * x_channel + t * area * x_pixel + r * x_pixel
                            )
                            vals = []
                            for j in range_constexpr(nloads):
                                a0 = x[xi + j * w * x_pixel]
                                a1 = x[xi + (area + j * w) * x_pixel]
                                a2 = x[xi + (2 * area + j * w) * x_pixel]
                                a3 = x[xi + (3 * area + j * w) * x_pixel]
                                a4 = x[xi + (4 * area + j * w) * x_pixel]
                                v0 = a3 - a1
                                v1 = a2 - a0
                                v2 = a3 - a2
                                vals.append(fx.fma(fx.Float32(-2.0), v1, v0))
                                vals.append(fx.fma(fx.Float32(-2.0), a1, v2))
                                vals.append(fx.fma(fx.Float32(2.0), a1 - a2, v2))
                                vals.append(v0)
                                vals.append(fx.fma(fx.Float32(-2.0), v0, a4 - a2))
                            for col in range_constexpr(kw):
                                for z in range_constexpr(5):
                                    for j in range_constexpr(nx):
                                        for q in range_constexpr(nk):
                                            addr = (
                                                q * 9 + col * 3 + fx.Int32(r)
                                            ) * chunk + ch % chunk
                                            wf = sm[addr + z * nk * 9 * chunk]
                                            pos = (z * nx + j) * nk + q
                                            result[pos] = fx.fma(
                                                vals[(j + col) * 5 + z], wf, result[pos]
                                            )
                        else:
                            xi = (
                                base
                                + ch * x_channel
                                + t * area * x_pixel
                                + r * w * x_pixel
                            )
                            wi = (
                                k * c * kernel_size
                                + ch * w_channel
                                + ((t + first_t) * kh + r) * kw * w_tap
                            )
                            vals = [
                                x[xi + plane * area * x_pixel + j * x_pixel]
                                for plane in range_constexpr(input_planes)
                                for j in range_constexpr(nloads)
                            ]
                            for tap in range_constexpr(taps):
                                for col in range_constexpr(kw):
                                    for q in range_constexpr(nk):
                                        wf = weight[
                                            wi
                                            + q * c * kernel_size
                                            + (tap * kh * kw + col) * w_tap
                                        ]
                                        for z in range_constexpr(depth_tile):
                                            for j in range_constexpr(nx):
                                                pos = (z * nk + q) * nx + j
                                                result[pos] = fx.fma(
                                                    vals[
                                                        (z + tap) * nloads
                                                        + j * sw
                                                        + col
                                                    ],
                                                    wf,
                                                    result[pos],
                                                )
                final = yield result
            if fx.const_expr(count == 1):
                final = [final]
            if fx.const_expr(temporal):
                # Convert five products to three time planes before the wave reduction.
                tmp = []
                for idx in range_constexpr(nx * nk):
                    v = (idx % nx) * nk + idx // nx
                    a = final[v] * fx.Float32(0.5)
                    b1 = final[v + nk * nx] * fx.Float32(-0.5)
                    g = final[v + 2 * nk * nx] * fx.Float32(-0.16666666666666666)
                    e = final[v + 3 * nk * nx] * fx.Float32(0.16666666666666666)
                    tail = final[v + 4 * nk * nx]
                    tmp.append((a + b1) + (g + e))
                    tmp.append((b1 - g) + (e + e))
                    tmp.append((b1 + g) + (fx.Float32(4.0) * e + tail))
                final = [
                    tmp[j * 3 + z]
                    for z in range_constexpr(3)
                    for j in range_constexpr(nx * nk)
                ]
            if fx.const_expr(spatial_winograd):
                # Invert width first, then height. Each transformed tile
                # produces two rows of two outputs per channel.
                tmp = []
                for j in range_constexpr(nx * nk * 2):
                    p1 = final[j * 4 + 1]
                    p2 = final[j * 4 + 2]
                    tmp.append(fx.fma(p1 + p2, fx.Float32(0.5), final[j * 4]))
                    tmp.append(
                        fx.fma(
                            p1 - p2, fx.Float32(0.5), fx.Float32(0.0) - final[j * 4 + 3]
                        )
                    )
                buf = []
                for q in range_constexpr(nk):
                    for j in range_constexpr(nx):
                        off = ((j // 2) * nk + q) * 8 + j % 2
                        p1 = tmp[off + 2]
                        p2 = tmp[off + 4]
                        buf.append(fx.fma(p1 + p2, fx.Float32(0.5), tmp[off]))
                        buf.append(
                            fx.fma(
                                p1 - p2, fx.Float32(0.5), fx.Float32(0.0) - tmp[off + 6]
                            )
                        )
                final = [
                    buf[2 * j + r]
                    for r in range_constexpr(ny)
                    for j in range_constexpr(nx * nk)
                ]
            for step in range_constexpr(reductions):
                final = [
                    final[j] + final[j].shuffle_xor(fx.Int32(1 << step), fx.Int32(32))
                    for j in range_constexpr(outputs)
                ]
            if fx.const_expr(temporal):
                dst = (nt * oh * ow + m % ow + (m // ow) * nx * ow) * cout + k
            elif fx.const_expr(channels_last):
                dst = (nt * oh * ow + m * nx) * cout + k
            elif fx.const_expr(ny == 2):
                dst = k * oh * ow + m * nx + (m // strips) * ow
            else:
                dst = ((nt // od) * cout * od + nt % od + k * od) * oh * ow + m * nx
            if tid % split == 0:
                for q in range_constexpr(nk):
                    b = bias[k + q]
                    for z in range_constexpr(depth_tile * ny):
                        for j in range_constexpr(nx):
                            pos = (z * nk + q) * nx + j
                            y[
                                dst
                                + z * (ow if ny == 2 else oh * ow * cout)
                                + q * y_channel
                                + j * y_step * y_pixel
                            ] = (final[pos] + b)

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
            grid=grid,
            block=(threads, 1, 1),
            stream=stream,
        )

    return launch
