# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""LayerNorm, per-channel affine and MXFP6 or INT8 quantize in one pass.

For each row ``x`` of a BF16 [rows, D] stream:

    y = bf16(((x - mean(x)) * rsqrt(var(x) + eps)) * mul + add)
    A = quant_mxfp6_gemm(y)                               stored (the next GEMM's A)

or, for the INT8 GEMM, ``y`` as INT8 with one FP32 scale per row (``int8_rows``).

``mul`` and ``add`` are FP32 per-channel vectors: a LayerNorm's weight and bias (``mul =
w``, ``add = b``) or AdaLN modulation (``1 + scale`` and ``shift``, with ``add_one``). The
variance is the biased one, as ``F.layer_norm`` computes it.

One wave per row: lane ``l`` holds columns ``512 c + 8 l .. + 7`` of chunk ``c``, so a
32-column MXFP6 group is a lane quad and ``mxfp6_a_store.StoreAMxfp6`` stores A bit for
bit as ``quant_mxfp6_gemm`` does from the same BF16 values, and an INT8 row's largest
magnitude is one reduction over the wave.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr

from aiter.ops.flydsl.kernels.int8_rows import StoreRowInt8
from aiter.ops.flydsl.kernels.mxfp6_a_store import StoreAMxfp6
from aiter.ops.flydsl.kernels.tensor_shim import buf_copy_load, ptr_buf_tensor

WAVES = 4
CHUNK = 512  # columns per chunk: 64 lanes x 8


def compile_norm_quant(D: int, eps: float, add_one: bool = False, int8: bool = False):
    """Launcher ``(x, mul, add, a_packed, a_scales, rows, stream)``; every argument but
    ``rows`` and ``stream`` is an Int64 device address. ``x`` is BF16 [rows, D], the vectors
    FP32 [D], A and its scales sized as ``quant_mxfp6_gemm`` sizes them; the kernel writes no
    guard tile or padding row, which no A6W6 GEMM reads. ``add_one``: the multiplier is
    ``1 + mul`` (AdaLN's ``1 + scale``, taken as Wan computes it, in FP32). ``int8``: A is
    the INT8 GEMM's instead, INT8 [rows, D] and FP32 row scales [rows]."""
    if D % CHUNK:
        raise ValueError(f"D must be a multiple of {CHUNK}, got {D}")
    CHUNKS = D // CHUNK
    UNITS = D // 8  # 8-element units per row

    @flyc.kernel(
        name=f"flydsl_norm_quant_d{D}"
        + ("_p1" if add_one else "")
        + ("_int8" if int8 else ""),
        known_block_size=[WAVES * 64, 1, 1],
    )
    def kernel(
        x: fx.Int64,
        mul: fx.Int64,
        add: fx.Int64,
        a_packed: fx.Int64,
        a_scales: fx.Int64,
        rows: fx.Int32,
    ):
        lane = fx.thread_idx.x % 64
        wave = fx.thread_idx.x // 64
        row = fx.Int32(fx.block_idx.x) * WAVES + fx.Int32(wave)
        xb = ptr_buf_tensor(
            x, fx.BFloat16, unit_elems=8, num_records_bytes=fx.Int64(rows) * (D * 2)
        )
        vec = [
            ptr_buf_tensor(
                p, fx.Float32, unit_elems=4, num_records_bytes=fx.Int64(D * 4)
            )
            for p in (mul, add)
        ]
        if const_expr(not int8):
            store_a = StoreAMxfp6(a_packed, a_scales, rows, D, lane)
        base = (row < rows).select(row * UNITS, fx.Int32(0))

        def channel(v, c):
            lo = buf_copy_load(vec[v], c * 128 + lane * 2, fx.Float32, 4)
            hi = buf_copy_load(vec[v], c * 128 + lane * 2 + 1, fx.Float32, 4)
            return [lo[k] for k in range(4)] + [hi[k] for k in range(4)]

        kept = [
            buf_copy_load(xb, base + c * 64 + lane, fx.BFloat16, 8)
            for c in range(CHUNKS)
        ]
        total = fx.Float32(0.0)
        for c in range_constexpr(CHUNKS):
            xf = kept[c].to(fx.Float32)
            for k in range_constexpr(8):
                total = total + xf[k]
        for off in (32, 16, 8, 4, 2, 1):
            total = total + fx.gpu.shuffle_xor(total, off, 64)
        mean = total * fx.Float32(1.0 / D)
        sq = fx.Float32(0.0)
        for c in range_constexpr(CHUNKS):
            xf = kept[c].to(fx.Float32)
            for k in range_constexpr(8):
                dv = xf[k] - mean
                sq = sq + dv * dv
        for off in (32, 16, 8, 4, 2, 1):
            sq = sq + fx.gpu.shuffle_xor(sq, off, 64)
        rstd = fx.math.rsqrt(sq * fx.Float32(1.0 / D) + fx.Float32(eps))
        chunks = []  # an INT8 row is stored once its scale is known
        for c in range_constexpr(CHUNKS):
            m, a = channel(0, c), channel(1, c)
            if const_expr(add_one):
                m = [fx.Float32(1.0) + v for v in m]
            xf = kept[c].to(fx.Float32)
            y = (
                fx.Vector.from_elements(
                    [(xf[k] - mean) * rstd * m[k] + a[k] for k in range(8)],
                    fx.Float32,
                )
                .to(fx.BFloat16)
                .to(fx.Float32)
            )
            if const_expr(int8):
                chunks.append(y)
            else:
                store_a.store_row([y[k] for k in range(8)], row, c * CHUNK + lane * 8)
        if const_expr(int8):
            StoreRowInt8(a_packed, a_scales, rows, D, lane).store(chunks, row)

    @flyc.jit
    def launch(
        x: fx.Int64,
        mul: fx.Int64,
        add: fx.Int64,
        a_packed: fx.Int64,
        a_scales: fx.Int64,
        rows: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(x, mul, add, a_packed, a_scales, rows).launch(
            grid=((rows + WAVES - 1) // WAVES, 1, 1),
            block=(WAVES * 64, 1, 1),
            stream=stream,
        )

    return launch
