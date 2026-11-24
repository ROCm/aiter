# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Gated residual, LayerNorm, per-channel affine and MXFP6 quantize in one pass.

For each row of a [rows, D] stream (Wan's DiT blocks: after the self-attention output
projection, the cross-attention output projection and the FFN):

    r = bf16(res + x * gate)                              stored (the new residual)
    y = bf16(((r - mean(r)) * rsqrt(var(r) + eps)) * mul + add)
    A = quant_mxfp6_gemm(y)                               stored (the next GEMM's A)

``gate``, ``mul`` and ``add`` are FP32 per-channel vectors: a LayerNorm's weight and bias
(``mul = w``, ``add = b``) or AdaLN modulation (``mul = 1 + scale``, ``add = shift``);
a plain residual add uses ``gate = 1``. The variance is the biased one, as
``F.layer_norm`` computes it.

One wave per row: lane ``l`` holds columns ``512 c + 8 l .. + 7`` of chunk ``c``, so a
32-column MXFP6 group is a lane quad and ``mxfp6_a_store.StoreAMxfp6`` stores A bit for
bit as ``quant_mxfp6_gemm`` does from the same BF16 values.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import range_constexpr

from aiter.ops.flydsl.kernels.mxfp6_a_store import StoreAMxfp6
from aiter.ops.flydsl.kernels.tensor_shim import buf_copy_load, buf_copy_store, ptr_buf_tensor

WAVES = 4
CHUNK = 512  # columns per chunk: 64 lanes x 8


def compile_residual_norm_quant(D: int, eps: float):
    """Launcher ``(x, res, gate, mul, add, res_out, a_packed, a_scales, rows, stream)``;
    every argument but ``rows`` and ``stream`` is an Int64 device address. ``x``,
    ``res`` and ``res_out`` are BF16 [rows, D] (``res_out`` may be ``res``), the vectors
    FP32 [D], A and its scales sized and zeroed as ``quant_mxfp6_gemm`` sizes them."""
    if D % CHUNK:
        raise ValueError(f"D must be a multiple of {CHUNK}, got {D}")
    CHUNKS = D // CHUNK
    UNITS = D // 8  # 8-element units per row

    @flyc.kernel(name=f"flydsl_residual_norm_quant_d{D}", known_block_size=[WAVES * 64, 1, 1])
    def kernel(
        x: fx.Int64,
        res: fx.Int64,
        gate: fx.Int64,
        mul: fx.Int64,
        add: fx.Int64,
        res_out: fx.Int64,
        a_packed: fx.Int64,
        a_scales: fx.Int64,
        rows: fx.Int32,
    ):
        lane = fx.thread_idx.x % 64
        wave = fx.thread_idx.x // 64
        row = fx.Int32(fx.block_idx.x) * WAVES + fx.Int32(wave)
        nbytes = fx.Int64(rows) * (D * 2)
        xb = ptr_buf_tensor(x, fx.BFloat16, unit_elems=8, num_records_bytes=nbytes)
        rb = ptr_buf_tensor(res, fx.BFloat16, unit_elems=8, num_records_bytes=nbytes)
        ob = ptr_buf_tensor(res_out, fx.BFloat16, unit_elems=8, num_records_bytes=nbytes)
        vec = [ptr_buf_tensor(p, fx.Float32, unit_elems=4, num_records_bytes=fx.Int64(D * 4)) for p in (gate, mul, add)]
        store_a = StoreAMxfp6(a_packed, a_scales, rows, D, lane)
        valid = row < rows
        base = valid.select(row * UNITS, fx.Int32(0))

        def channel(v, c):
            lo = buf_copy_load(vec[v], c * 128 + lane * 2, fx.Float32, 4)
            hi = buf_copy_load(vec[v], c * 128 + lane * 2 + 1, fx.Float32, 4)
            return [lo[k] for k in range(4)] + [hi[k] for k in range(4)]

        vals = []
        total = fx.Float32(0.0)
        for c in range_constexpr(CHUNKS):
            unit = base + c * 64 + lane
            xv = buf_copy_load(xb, unit, fx.BFloat16, 8).to(fx.Float32)
            rv = buf_copy_load(rb, unit, fx.BFloat16, 8).to(fx.Float32)
            g = channel(0, c)
            r = fx.Vector.from_elements([rv[k] + xv[k] * g[k] for k in range(8)], fx.Float32).to(fx.BFloat16)
            out_unit = valid.select(unit, fx.Int32(0x7FFFFFFF // 16))
            buf_copy_store(ob, out_unit, r, fx.BFloat16, 8)
            rf = r.to(fx.Float32)
            chunk = [rf[k] for k in range(8)]
            vals.append(chunk)
            for k in range_constexpr(8):
                total = total + chunk[k]
        for off in (32, 16, 8, 4, 2, 1):
            total = total + total.shuffle_xor(off, 64)
        mean = total * fx.Float32(1.0 / D)
        sq = fx.Float32(0.0)
        for chunk in vals:
            for k in range_constexpr(8):
                dv = chunk[k] - mean
                sq = sq + dv * dv
        for off in (32, 16, 8, 4, 2, 1):
            sq = sq + sq.shuffle_xor(off, 64)
        rstd = fx.math.rsqrt(sq * fx.Float32(1.0 / D) + fx.Float32(eps))
        for c, chunk in enumerate(vals):
            m, a = channel(1, c), channel(2, c)
            y = fx.Vector.from_elements(
                [(chunk[k] - mean) * rstd * m[k] + a[k] for k in range(8)], fx.Float32
            ).to(fx.BFloat16).to(fx.Float32)
            store_a.store_row([y[k] for k in range(8)], row, c * CHUNK + lane * 8)

    @flyc.jit
    def launch(
        x: fx.Int64,
        res: fx.Int64,
        gate: fx.Int64,
        mul: fx.Int64,
        add: fx.Int64,
        res_out: fx.Int64,
        a_packed: fx.Int64,
        a_scales: fx.Int64,
        rows: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(x, res, gate, mul, add, res_out, a_packed, a_scales, rows).launch(
            grid=((rows + WAVES - 1) // WAVES, 1, 1), block=(WAVES * 64, 1, 1), stream=stream
        )

    return launch
