# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""LayerNorm, per-channel affine and MXFP6 quantize in one pass.

For each row ``x`` of a BF16 [rows, D] stream:

    y = bf16(((x - mean(x)) * rsqrt(var(x) + eps)) * mul + add)
    A = quant_mxfp6_gemm(y)                               stored (the next GEMM's A)

``mul`` and ``add`` are FP32 per-channel vectors: a LayerNorm's weight and bias (``mul =
w``, ``add = b``) or AdaLN modulation (``1 + scale`` and ``shift``, with ``add_one``). The
variance is the biased one, as ``F.layer_norm`` computes it.

One wave per row: lane ``l`` holds columns ``512 c + 8 l .. + 7`` of chunk ``c``, so a
32-column MXFP6 group is a lane quad and ``mxfp6_a_store.StoreAMxfp6`` stores A bit for
bit as ``quant_mxfp6_gemm`` does from the same BF16 values.

``compile_norm_quant_fp8`` writes per-token FP8 (E4M3) instead: row-major codes and one FP32
scale a row, ``max |y| / 448`` (``1 / 448`` for a row of zeros), the A operand of the a8w8
GEMMs. Its rows come in two segments, each with its own ``mul`` and ``add``: the text and the
image tokens of a joint block, which their GEMM takes as one tensor.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr

from aiter.ops.flydsl.kernels.communication_ops_utils import _to_ptr_global
from aiter.ops.flydsl.kernels.mxfp6_a_store import StoreAMxfp6
from aiter.ops.flydsl.kernels.quant_utils import emit_f32_to_fp8
from aiter.ops.flydsl.kernels.tensor_shim import (
    buf_copy_load,
    buf_copy_store,
    ptr_buf_tensor,
)

WAVES = 4
CHUNK = 512  # columns per chunk: 64 lanes x 8
FP8_MAX = 448.0


def _row_stats(kept, D, eps):
    """Mean and ``rsqrt(var + eps)`` of the row whose BF16 columns the wave's lanes keep."""
    total = fx.Float32(0.0)
    for part in kept:
        xf = part.to(fx.Float32)
        for k in range_constexpr(8):
            total = total + xf[k]
    for off in (32, 16, 8, 4, 2, 1):
        total = total + fx.gpu.shuffle_xor(total, off, 64)
    mean = total * fx.Float32(1.0 / D)
    sq = fx.Float32(0.0)
    for part in kept:
        xf = part.to(fx.Float32)
        for k in range_constexpr(8):
            dv = xf[k] - mean
            sq = sq + dv * dv
    for off in (32, 16, 8, 4, 2, 1):
        sq = sq + fx.gpu.shuffle_xor(sq, off, 64)
    return mean, fx.math.rsqrt(sq * fx.Float32(1.0 / D) + fx.Float32(eps))


def compile_norm_quant(D: int, eps: float, add_one: bool = False):
    """Launcher ``(x, mul, add, a_packed, a_scales, rows, stream)``; every argument but
    ``rows`` and ``stream`` is an Int64 device address. ``x`` is BF16 [rows, D], the vectors
    FP32 [D], A and its scales sized as ``quant_mxfp6_gemm`` sizes them; the kernel writes no
    guard tile or padding row, which no A6W6 GEMM reads. ``add_one``: the multiplier is
    ``1 + mul`` (AdaLN's ``1 + scale``, taken as Wan computes it, in FP32)."""
    if D % CHUNK:
        raise ValueError(f"D must be a multiple of {CHUNK}, got {D}")
    CHUNKS = D // CHUNK
    UNITS = D // 8  # 8-element units per row

    @flyc.kernel(
        name=f"flydsl_norm_quant_d{D}" + ("_p1" if add_one else ""),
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
        mean, rstd = _row_stats(kept, D, eps)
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
            store_a.store_row([y[k] for k in range(8)], row, c * CHUNK + lane * 8)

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


def compile_norm_quant_fp8(
    D: int, eps: float, add_one: bool = False, bf16_vectors: bool = False
):
    """Launcher ``(x0, mul0, add0, x1, mul1, add1, codes, scales, rows0, rows, stream)``;
    every argument but the row counts and ``stream`` is an Int64 device address. Rows
    ``[0, rows0)`` of the output come from ``x0`` with ``mul0`` and ``add0``, rows
    ``[rows0, rows)`` from the rows of ``x1`` with theirs; ``rows0`` may be 0. ``x`` is BF16
    ``[.., D]``, the vectors FP32 ``[D]``, or BF16 with ``bf16_vectors``, ``codes`` FP8
    ``[rows, D]`` and ``scales`` FP32 ``[rows]``. A row whose ``y`` is all zeros gets the
    scale ``1 / 448``. ``add_one`` as in ``compile_norm_quant``. gfx950 only,
    ``0 <= rows0 <= rows`` and ``rows * D`` below 4 GiB:
    ``aiter.ops.flydsl.norm_quant_fp8`` checks these and the tensors."""
    if D % CHUNK:
        raise ValueError(f"D must be a multiple of {CHUNK}, got {D}")
    CHUNKS = D // CHUNK

    @flyc.kernel(
        name=f"flydsl_norm_quant_fp8_d{D}"
        + ("_p1" if add_one else "")
        + ("_vbf16" if bf16_vectors else ""),
        known_block_size=[WAVES * 64, 1, 1],
    )
    def kernel(
        x0: fx.Int64,
        mul0: fx.Int64,
        add0: fx.Int64,
        x1: fx.Int64,
        mul1: fx.Int64,
        add1: fx.Int64,
        codes: fx.Int64,
        scales: fx.Int64,
        rows0: fx.Int32,
        rows: fx.Int32,
    ):
        lane = fx.thread_idx.x % 64
        wave = fx.thread_idx.x // 64
        row = fx.Int32(fx.block_idx.x) * WAVES + fx.Int32(wave)
        inside = row < rows
        row = inside.select(row, fx.Int32(0))
        first = row < rows0
        source = first.select(row, row - rows0)
        x = first.select(x0, x1) + fx.Int64(source) * (D * 2)
        vectors = (first.select(mul0, mul1), first.select(add0, add1))

        # Pointers, not buffers: each wave picks its segment's tensors.
        def load(address, elem, count, offset):
            pointer = _to_ptr_global(address + fx.Int64(offset), elem, 4)
            return fx.generic_load(pointer, count=count)

        def channel(v, c):
            """The lane's 8 values of a per-channel vector in chunk ``c``."""
            if const_expr(bf16_vectors):
                at = (c * CHUNK + lane * 8) * 2
                v8 = load(vectors[v], fx.BFloat16, 8, at).to(fx.Float32)
                return [v8[k] for k in range(8)]
            at = (c * CHUNK + lane * 8) * 4
            lo, hi = (load(vectors[v], fx.Float32, 4, at + o) for o in (0, 16))
            return [lo[k] for k in range(4)] + [hi[k] for k in range(4)]

        kept = [
            load(x, fx.BFloat16, 8, (c * CHUNK + lane * 8) * 2) for c in range(CHUNKS)
        ]
        mean, rstd = _row_stats(kept, D, eps)
        amax = fx.Float32(0.0)
        out = []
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
            for k in range_constexpr(8):
                amax = fx.max(amax, fx.max(y[k], -y[k]))
            out.append(y)
        for off in (32, 16, 8, 4, 2, 1):
            amax = fx.max(amax, fx.gpu.shuffle_xor(amax, off, 64))
        amax = (amax == 0.0).select(fx.Float32(1.0), amax)
        scale = amax * fx.Float32(1.0 / FP8_MAX)
        inverse = fx.Float32(FP8_MAX) / amax
        words = ptr_buf_tensor(
            codes,
            fx.Int32,
            unit_elems=2,
            num_records_bytes=fx.Int64(rows) * D,
        )
        past = fx.Int32(rows * (D // 8))
        for c in range_constexpr(CHUNKS):
            q = [out[c][k] * inverse for k in range(8)]
            pair = [
                emit_f32_to_fp8(q[k], q[k + 1])
                | (emit_f32_to_fp8(q[k + 2], q[k + 3]) << 16)
                for k in (0, 4)
            ]
            at = row * (D // 8) + c * (CHUNK // 8) + lane
            buf_copy_store(
                words,
                inside.select(at, past),
                fx.Vector.from_elements(pair, fx.Int32),
                fx.Int32,
                2,
            )
        table = ptr_buf_tensor(scales, fx.Float32, num_records_bytes=fx.Int64(rows) * 4)
        store = inside & (lane == 0)
        buf_copy_store(table, store.select(row, rows), scale, fx.Float32)

    @flyc.jit
    def launch(
        x0: fx.Int64,
        mul0: fx.Int64,
        add0: fx.Int64,
        x1: fx.Int64,
        mul1: fx.Int64,
        add1: fx.Int64,
        codes: fx.Int64,
        scales: fx.Int64,
        rows0: fx.Int32,
        rows: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(x0, mul0, add0, x1, mul1, add1, codes, scales, rows0, rows).launch(
            grid=((rows + WAVES - 1) // WAVES, 1, 1),
            block=(WAVES * 64, 1, 1),
            stream=stream,
        )

    return launch
