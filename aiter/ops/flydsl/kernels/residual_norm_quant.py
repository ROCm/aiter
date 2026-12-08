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
from flydsl.expr import const_expr, range_constexpr

from aiter.ops.flydsl.kernels.mxfp6_a_store import StoreAMxfp6
from aiter.ops.flydsl.kernels.tensor_shim import (
    buf_copy_load,
    buf_copy_store,
    ptr_buf_tensor,
)

WAVES = 4
CHUNK = 512  # columns per chunk: 64 lanes x 8


def compile_residual_norm_quant(
    D: int,
    eps: float,
    rows_per_wave: int = 1,
    residual: bool = True,
    add_one: bool = False,
):
    """Launcher ``(x, res, gate, mul, add, res_out, a_packed, a_scales, rows, stream)``;
    every argument but ``rows`` and ``stream`` is an Int64 device address. ``x``,
    ``res`` and ``res_out`` are BF16 [rows, D] (``res_out`` may be ``res``), the vectors
    FP32 [D], A and its scales sized and zeroed as ``quant_mxfp6_gemm`` sizes them.

    A wave takes ``rows_per_wave`` rows, so each chunk of the three vectors is loaded once
    for all of them (one row per wave reads more vector bytes than row bytes); the rows
    stay in registers as BF16, which is what the residual is.

    ``residual=False``: ``r = res`` (no ``x``, ``gate`` or ``res_out`` access): LayerNorm,
    affine and MXFP6 A of the stream as it is. ``add_one``: the multiplier is ``1 + mul``
    (AdaLN's ``1 + scale``, taken as Wan computes it, in FP32)."""
    if D % CHUNK:
        raise ValueError(f"D must be a multiple of {CHUNK}, got {D}")
    CHUNKS = D // CHUNK
    UNITS = D // 8  # 8-element units per row
    R = rows_per_wave

    @flyc.kernel(
        name=f"flydsl_residual_norm_quant_d{D}_r{R}"
        + ("" if residual else "_nores")
        + ("_p1" if add_one else ""),
        known_block_size=[WAVES * 64, 1, 1],
    )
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
        row0 = (fx.Int32(fx.block_idx.x) * WAVES + fx.Int32(wave)) * R
        nbytes = fx.Int64(rows) * (D * 2)
        xb = ptr_buf_tensor(x, fx.BFloat16, unit_elems=8, num_records_bytes=nbytes)
        rb = ptr_buf_tensor(res, fx.BFloat16, unit_elems=8, num_records_bytes=nbytes)
        ob = ptr_buf_tensor(
            res_out, fx.BFloat16, unit_elems=8, num_records_bytes=nbytes
        )
        vec = [
            ptr_buf_tensor(
                p, fx.Float32, unit_elems=4, num_records_bytes=fx.Int64(D * 4)
            )
            for p in (gate, mul, add)
        ]
        store_a = StoreAMxfp6(a_packed, a_scales, rows, D, lane)
        rws = [row0 + i for i in range(R)]
        valid = [rw < rows for rw in rws]
        base = [valid[i].select(rws[i] * UNITS, fx.Int32(0)) for i in range(R)]

        def channel(v, c):
            lo = buf_copy_load(vec[v], c * 128 + lane * 2, fx.Float32, 4)
            hi = buf_copy_load(vec[v], c * 128 + lane * 2 + 1, fx.Float32, 4)
            return [lo[k] for k in range(4)] + [hi[k] for k in range(4)]

        kept = [[] for _ in range(R)]
        totals = [fx.Float32(0.0) for _ in range(R)]
        # Every load before the first store: res_out may alias res, so the compiler cannot
        # hoist a later chunk's load above an earlier chunk's store by itself.
        loaded = [
            [
                (
                    (
                        buf_copy_load(xb, base[i] + c * 64 + lane, fx.BFloat16, 8)
                        if residual
                        else None
                    ),
                    buf_copy_load(rb, base[i] + c * 64 + lane, fx.BFloat16, 8),
                )
                for c in range(CHUNKS)
            ]
            for i in range(R)
        ]
        gates = [channel(0, c) for c in range(CHUNKS)] if residual else None
        for c in range_constexpr(CHUNKS):
            for i in range_constexpr(R):
                if const_expr(residual):
                    g = gates[c]
                    unit = base[i] + c * 64 + lane
                    xv = loaded[i][c][0].to(fx.Float32)
                    rv = loaded[i][c][1].to(fx.Float32)
                    r = fx.Vector.from_elements(
                        [rv[k] + xv[k] * g[k] for k in range(8)], fx.Float32
                    ).to(fx.BFloat16)
                    buf_copy_store(
                        ob,
                        valid[i].select(unit, fx.Int32(0x7FFFFFFF // 16)),
                        r,
                        fx.BFloat16,
                        8,
                    )
                else:
                    r = loaded[i][c][1]
                kept[i].append(r)
                rf = r.to(fx.Float32)
                for k in range_constexpr(8):
                    totals[i] = totals[i] + rf[k]
        means, rstds = [], []
        for i in range_constexpr(R):
            total = totals[i]
            for off in (32, 16, 8, 4, 2, 1):
                total = total + total.shuffle_xor(off, 64)
            mean = total * fx.Float32(1.0 / D)
            sq = fx.Float32(0.0)
            for r in kept[i]:
                rf = r.to(fx.Float32)
                for k in range_constexpr(8):
                    dv = rf[k] - mean
                    sq = sq + dv * dv
            for off in (32, 16, 8, 4, 2, 1):
                sq = sq + sq.shuffle_xor(off, 64)
            means.append(mean)
            rstds.append(fx.math.rsqrt(sq * fx.Float32(1.0 / D) + fx.Float32(eps)))
        for c in range_constexpr(CHUNKS):
            m, a = channel(1, c), channel(2, c)
            if const_expr(add_one):
                m = [fx.Float32(1.0) + x for x in m]
            for i in range_constexpr(R):
                rf = kept[i][c].to(fx.Float32)
                y = (
                    fx.Vector.from_elements(
                        [(rf[k] - means[i]) * rstds[i] * m[k] + a[k] for k in range(8)],
                        fx.Float32,
                    )
                    .to(fx.BFloat16)
                    .to(fx.Float32)
                )
                store_a.store_row(
                    [y[k] for k in range(8)], rws[i], c * CHUNK + lane * 8
                )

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
            grid=((rows + WAVES * R - 1) // (WAVES * R), 1, 1),
            block=(WAVES * 64, 1, 1),
            stream=stream,
        )

    return launch
