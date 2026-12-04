# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The shared expert's MXFP8 gate/up epilogue (fp32 SwiGLU + MXFP8 quant) and down GEMM on the 4-wave LDS-pipelined
kernels (``mxfp8/shared_dense_4wave.py``), which ``gemm12_a4w4_shared_a8w8`` runs inside its launch.

Ported from amd-kernels' ``moe/mxfp4_h6144_i768_e128_top4/shared_dense.py`` (Apache-2.0, "Copyright contributors to
the amd-kernels project"); the standalone shared-expert host is not kept."""

import functools

import flydsl.expr as fx
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels import buffer_ops

from .mxfp8.shared_dense_4wave import (
    StoreSwigluQ,
    _acc_read,
    _scale_off,
    compile_mxfp8_gemm_4w,
)
from .shared_quant import _e8m0_fp8, _fp8


def _raw(x):
    """The IR value of ``x`` for LLVM intrinsics."""
    return x.ir_value() if hasattr(x, "ir_value") else x


def _swiglu(g, u):
    """SwiGLU-OAI in fp32: g <= 7, -7 <= u <= 7, g * sigmoid(1.702 g) * (u + 1), the sigmoid by exp2 + rcp."""
    g = (g < fx.Float32(7)).select(g, fx.Float32(7))
    u = (u < fx.Float32(7)).select(u, fx.Float32(7))
    u = (u > fx.Float32(-7)).select(u, fx.Float32(-7))
    t = (g * fx.Float32(1.702)) * fx.Float32(-1.4426950408889634)
    e = fx.Float32(fx.rocdl.exp2(T.f32, _raw(t)))
    r = fx.Float32(fx.rocdl.rcp(T.f32, _raw(fx.Float32(1) + e)))
    return (g * r) * (u + fx.Float32(1))


class StoreSharedFp32(StoreSwigluQ):
    """``StoreSwigluQ`` with the SwiGLU on the fp32 accumulators (no bf16 rounding), ``shared_quant``'s MXFP8 rule."""

    def _read_acts(self, cg, cu, ti):
        values = []
        for j in range_constexpr(self.n_b):
            g = cg[self.c_idx_fn(ti, j)]
            u = cu[self.c_idx_fn(ti, j)]
            values.extend(
                [
                    _swiglu(fx.Float32(_acc_read(g, k)), fx.Float32(_acc_read(u, k)))
                    for k in range_constexpr(4)
                ]
            )
        return values

    def _quant_store(self, values, base_row, base_col, ti):
        row = base_row + ti * 16 + self.r
        for h in range_constexpr(self.n_b // 2):
            v = values[h * 8 : h * 8 + 8]
            amax = fx.math.absf(v[0])
            for j in range_constexpr(1, 8):
                z = fx.math.absf(v[j])
                amax = (amax > z).select(amax, z)
            for sh in range_constexpr(2):
                z = amax.shuffle_xor(16 << sh, 64)
                amax = (amax > z).select(amax, z)
            e = _e8m0_fp8(amax)
            scale = (e << 23).bitcast(fx.Float32)
            col = base_col + 32 * h + self.qg * 4
            for j in range_constexpr(2):
                pk = _fp8(fx.Int32(0), v[j * 4], v[j * 4 + 1], scale, False)
                pk = _fp8(pk, v[j * 4 + 2], v[j * 4 + 3], scale, True)
                buffer_ops.buffer_store(
                    pk, self.q_rsrc, (row * self.out_n + col + j * 16) // 4
                )
            buffer_ops.buffer_store(
                e.to(fx.Int8),
                self.s_rsrc,
                _scale_off(row, base_col // 32 + h, self.scale_k1),
                offset_is_bytes=True,
                mask=self.qg == 0,
            )


@functools.cache
def _gemm2(tiles=(4, 4), *, nt=False):
    return compile_mxfp8_gemm_4w(K=768, tiles=tiles, store_nt=nt)
