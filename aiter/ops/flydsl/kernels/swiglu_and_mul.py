# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Fused interleaved SwiGLU and split-row SiLU-mul kernels (FlyDSL).

Split rows store all gates before all up values. They use unit-slope SiLU,
no up offset, and an optional clamp before activation.

Input (from cktile split_k with a16w4 interleave preshuffle): each row has
inter_dim*2 bf16 columns laid out as
    [gate_b0(NLANE), up_b0(NLANE), gate_b1(NLANE), up_b1(NLANE), ...]
i.e. shape (N0, 2, NLANE) with N0 = inter_dim // NLANE, NLANE = 16.

Per output element:
    out = clamp(gate, max=limit) * sigmoid(alpha * clamp(gate, max=limit))
          * (clamp(up, -limit, limit) + 1)

The interleave is just a layout: gate = x[:, 0, :] and up = x[:, 1, :] are both
(N0, NLANE) views with stride (2*NLANE, 1); the output is the contiguous
(N0, NLANE) with stride (NLANE, 1). A single TV-tiled copy partitions all three,
so each thread loads V contiguous gate + up elems, applies swiglu in f32, and
stores V bf16 -- vectorized 128b loads/stores instead of per-dword scalar work.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, ptrtoint, range_constexpr
from flydsl.expr.typing import T

from aiter.aot.flydsl.aot_launch import aot_factory

from .act import clamp_gate_up, sigmoid_f32

NLANE = 16
ALPHA = 1.702
LIMIT = 7.0
V = 8  # bf16 per 128b buffer copy


def _split_silu(gate, up, limit):
    """Follow the dense clamp and activation-before-multiply source order."""
    from flydsl._mlir.dialects import rocdl

    gates = fx.Vector(fx.memref_load_vec(gate)).to(fx.Float32)
    ups = fx.Vector(fx.memref_load_vec(up)).to(fx.Float32)
    result = []
    for index in range_constexpr(V):
        if const_expr(limit > 0.0):
            bound = fx.Float32(limit)
            value = fx.minnumf(bound, gates[index]).to(fx.BFloat16).to(fx.Float32)
            # The dense HIP clamp uses med3; a min/max chain changes NaN handling.
            linear = fx.Float32(
                rocdl.fmed3(
                    T.f32, (-bound).ir_value(), ups[index].ir_value(), bound.ir_value()
                )
            )
        else:
            # HAS_LIMIT=false in HIP does not clamp, including NaN gate/up inputs.
            value, linear = gates[index], ups[index]
        # Typed division changes the native approximate rcp. Backend exp lowering
        # and native fast-math can still differ at a BF16 rounding midpoint.
        reciprocal = fx.Float32(
            rocdl.rcp(T.f32, (fx.Float32(1.0) + fx.exp(-value)).ir_value())
        )
        result.append(((value * reciprocal) * linear).to(fx.BFloat16))
    return fx.Vector.from_elements(result, fx.BFloat16)


@aot_factory("moe_swiglu_and_mul")
@functools.cache
def build_swiglu_and_mul_module(
    inter_dim: int, *, silu_limit: float | None = None, pack: int = 1, device=None
):
    """Build interleaved SwiGLU or, with silu_limit, split-row SiLU-mul.

    inter_dim is the output column count; input has inter_dim*2 columns.
    device separates cached handles for callers that launch on multiple GPUs.
    """
    split = silu_limit is not None
    lanes = V if split else NLANE
    assert inter_dim % lanes == 0
    N0 = inter_dim // lanes
    stride = lanes if split else 2 * lanes
    up_bytes = 2 * (inter_dim if split else lanes)
    row_in = inter_dim * 2  # input elems per row
    NT = lanes // V  # threads per block-row
    # inter_dim is compile-time, so size the tile to N0: one M-tile when it fits,
    # else 128 block-rows per tile with the ragged remainder dropped by the V#
    # descriptor (out-of-row loads read 0, their stores are OOB-dropped).
    BM = N0 if split and N0 <= 512 else min(N0, 256 // NT)
    assert pack == 1 or (split and pack == 4 and N0 == BM and BM * pack <= 512)
    THREADS = BM * NT * pack
    GY = (N0 + BM - 1) // BM
    input_rows = 2 * pack if pack > 1 else 1
    gate_bytes = row_in * 2 * pack if pack > 1 or not split else up_bytes

    @flyc.kernel
    def swiglu_and_mul_kernel(x: fx.Pointer, out: fx.Pointer, num_rows: fx.Int32):
        row = fx.Int64(gpu.block_id("x")) * pack
        tile = gpu.block_id("y")
        tid = gpu.thread_id("x")

        def _view(base_i64, strides, nbytes, vectors):
            pt = fx.PointerType.get(
                fx.BFloat16.ir_type, address_space=fx.AddressSpace.Global, alignment=2
            )
            view = fx.make_view(
                fx.inttoptr(pt, base_i64), fx.make_layout((vectors, lanes), strides)
            )
            return fx.rocdl.make_buffer_tensor(view, num_records_bytes=fx.Int64(nbytes))

        # Fold the per-row byte offset into each base ptr (i32-safe voffsets).
        xrow = fx.Int64(ptrtoint(x)) + row * fx.Int64(row_in * 2)
        orow = fx.Int64(ptrtoint(out)) + row * fx.Int64(inter_dim * 2)
        gate = _view(xrow, (stride, 1), gate_bytes, N0 * input_rows)
        up = _view(
            xrow + fx.Int64(up_bytes),
            (stride, 1),
            row_in * 2 * pack - up_bytes,
            N0 * input_rows,
        )
        ybuf = _view(orow, (lanes, 1), inter_dim * 2 * pack, N0 * pack)

        copy = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.BFloat16)

        def _part(buf, count, index, source):
            tile_mn, tv = fx.make_layout_tv(
                fx.make_layout((count, NT), (NT, 1)), fx.make_layout((1, V), (V, 1))
            )
            thr = fx.make_tiled_copy(copy, tv, tile_mn).get_slice(index)
            fn = thr.partition_S if source else thr.partition_D
            return fn(fx.slice(fx.zipped_divide(buf, tile_mn), (None, (tile, 0))))

        index = tid + (tid // BM) * BM if const_expr(pack > 1) else tid
        p_gate = _part(gate, BM * input_rows, index, True)
        p_up = _part(up, BM * input_rows, index, True)
        p_out = _part(ybuf, BM * pack, tid, False)
        gf, uf = fx.make_fragment_like(p_gate), fx.make_fragment_like(p_up)
        fx.copy(copy, p_gate, gf)
        fx.copy(copy, p_up, uf)

        if const_expr(split):
            result = _split_silu(gf, uf, silu_limit)
        else:
            neg_limit, one = fx.Float32(-LIMIT), fx.Float32(1.0)
            gv = fx.Vector(fx.memref_load_vec(gf)).extf(T.vec(V, T.f32))
            uv = fx.Vector(fx.memref_load_vec(uf)).extf(T.vec(V, T.f32))
            outs = []
            for idx in range_constexpr(V):
                gate_val, up_val = clamp_gate_up(gv[idx], uv[idx], neg_limit)
                sig = sigmoid_f32(gate_val, alpha=ALPHA)
                outs.append((gate_val * sig * (up_val + one)).to(fx.BFloat16))
            result = fx.Vector.from_elements(outs, fx.BFloat16)
        of = fx.make_fragment_like(p_out)
        fx.memref_store_vec(result, of)
        fx.copy(copy, of, p_out)

    @flyc.jit
    def launch_swiglu_and_mul(
        x: fx.Pointer, out: fx.Pointer, num_rows: fx.Int32, stream: fx.Stream
    ):
        swiglu_and_mul_kernel(x, out, num_rows).launch(
            grid=(fx.Int64(num_rows) // pack, GY, 1),
            block=(THREADS, 1, 1),
            stream=stream,
        )

    return launch_swiglu_and_mul
