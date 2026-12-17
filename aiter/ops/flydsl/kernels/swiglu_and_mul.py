# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Fused swiglu_and_mul kernel for interleaved (N0, 2, NLANE) layout (FlyDSL).

Input (from cktile split_k with a16w4 interleave preshuffle): each row has
inter_dim*2 bf16 or f32 (in_dtype) columns laid out as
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
An f32 input (the split-K partials summed in f32) is read as f32, 4 per 128b load,
and rounded to bf16 once, at the output.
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
# in_dtype -> (element type, bytes per element) of the input
IN_DTYPES = {"bf16": (fx.BFloat16, 2), "f32": (fx.Float32, 4)}


@aot_factory("moe_swiglu_and_mul")
@functools.cache
def build_swiglu_and_mul_module(inter_dim: int, in_dtype: str = "bf16"):
    """Return a JIT launcher for fused swiglu_and_mul on interleaved input.

    inter_dim is the output column count; input has inter_dim*2 columns of
    in_dtype ("bf16" or "f32"); the output is bf16.
    """
    assert inter_dim % NLANE == 0
    in_elem, in_bytes = IN_DTYPES[in_dtype]
    V = 16 // in_bytes  # input elems per 128b buffer copy
    N0 = inter_dim // NLANE
    row_in = inter_dim * 2  # input elems per row
    NT = NLANE // V  # threads per block-row
    # inter_dim is compile-time, so size the tile to N0: one M-tile when it fits,
    # else 128 block-rows per tile with the ragged remainder dropped by the V#
    # descriptor (out-of-row loads read 0, their stores are OOB-dropped).
    BM = min(N0, 128)
    THREADS = BM * NT
    GY = (N0 + BM - 1) // BM

    @flyc.kernel
    def swiglu_and_mul_kernel(x: fx.Pointer, out: fx.Pointer, num_rows: fx.Int32):
        row = fx.Int64(gpu.block_id("x"))
        tile = gpu.block_id("y")
        tid = gpu.thread_id("x")

        def _view(base_i64, strides, nbytes, elem=fx.BFloat16, align=2):
            # (N0, NLANE) V# buffer tensor of elem
            pt = fx.PointerType.get(
                elem.ir_type, address_space=fx.AddressSpace.Global, alignment=align
            )
            view = fx.make_view(
                fx.inttoptr(pt, base_i64), fx.make_layout((N0, NLANE), strides)
            )
            return fx.rocdl.make_buffer_tensor(view, num_records_bytes=fx.Int64(nbytes))

        # Fold the per-row byte offset into each base ptr (i32-safe voffsets).
        xrow = fx.Int64(ptrtoint(x)) + row * fx.Int64(row_in * in_bytes)
        orow = fx.Int64(ptrtoint(out)) + row * fx.Int64(inter_dim * 2)
        gate = _view(xrow, (2 * NLANE, 1), row_in * in_bytes, in_elem, in_bytes)
        up = _view(
            xrow + fx.Int64(NLANE * in_bytes),
            (2 * NLANE, 1),
            row_in * in_bytes - NLANE * in_bytes,
            in_elem,
            in_bytes,
        )
        ybuf = _view(orow, (NLANE, 1), inter_dim * 2)

        copy = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), in_elem)
        tile_mn, tv = fx.make_layout_tv(
            fx.make_layout((BM, NT), (NT, 1)), fx.make_layout((1, V), (V, 1))
        )
        thr = fx.make_tiled_copy(copy, tv, tile_mn).get_slice(tid)
        if const_expr(in_dtype == "bf16"):
            out_copy, out_thr = copy, thr
        else:
            # V bf16 outputs per thread: 64b stores for the 4 f32 inputs.
            out_copy = fx.make_copy_atom(fx.rocdl.BufferCopy64b(), fx.BFloat16)
            out_thr = fx.make_tiled_copy(out_copy, tv, tile_mn).get_slice(tid)

        def _part(buf, fn):
            return fn(fx.slice(fx.zipped_divide(buf, tile_mn), (None, (tile, 0))))

        p_gate = _part(gate, thr.partition_S)
        p_up = _part(up, thr.partition_S)
        p_out = _part(ybuf, out_thr.partition_D)
        gf, uf = fx.make_fragment_like(p_gate), fx.make_fragment_like(p_up)
        fx.copy(copy, p_gate, gf)
        fx.copy(copy, p_up, uf)

        f32 = T.f32
        neg_limit, one = fx.Float32(-LIMIT), fx.Float32(1.0)

        def _load_f32(frag):
            v = fx.Vector(fx.memref_load_vec(frag))
            if const_expr(in_dtype == "bf16"):
                v = v.extf(T.vec(V, f32))
            return v

        gv = _load_f32(gf)
        uv = _load_f32(uf)
        outs = []
        for i in range_constexpr(V):
            g, u = clamp_gate_up(gv[i], uv[i], neg_limit)
            sig = sigmoid_f32(g, alpha=ALPHA)
            outs.append((g * sig * (u + one)).to(fx.BFloat16))
        of = fx.make_fragment_like(p_out)
        fx.memref_store_vec(fx.Vector.from_elements(outs, fx.BFloat16), of)
        fx.copy(out_copy, of, p_out)

    @flyc.jit
    def launch_swiglu_and_mul(
        x: fx.Pointer, out: fx.Pointer, num_rows: fx.Int32, stream: fx.Stream
    ):
        swiglu_and_mul_kernel(x, out, num_rows).launch(
            grid=(fx.Int64(num_rows), GY, 1), block=(THREADS, 1, 1), stream=stream
        )

    return launch_swiglu_and_mul
