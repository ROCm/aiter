# SPDX-License-Identifier: MIT
# Copyright (c) 2025 FlyDSL Project Contributors
# Modifications Copyright (C) 2026 Advanced Micro Devices, Inc.
# Adapted from aiter/ops/flydsl/kernels/fmha_gfx950/op_gemm.py.

"""The two GEMMs on BF16 MFMAs: QK^T (bf16 Q x K dequantized from e4m3) and PV (bf16 P x V dequantized from e4m3).

e4m3 -> bf16 is exact (``v_cvt_scalef32_pk_bf16_fp8`` with a unit scale); the per-tensor descales act on the fp32
logits and the fp32 output.
"""

import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.utils.arith import _to_raw as as_mlir_value

from .pipeline import (
    DualwaveFp8KernelContext,
    _anchor_v_o,
)

MFMA_MASK = 0x008
# Operand reads issued ahead of their MFMA: deeper costs registers (spills) and gains nothing measurable.
LOOK = 2
DS_READ_MASK = 0x100


def _cat(a, b, n):
    return Vec(a).shuffle(Vec(b), list(range(2 * n)))


def fp8x8_to_bf16x8(w0, w1):
    """Two dwords of e4m3 (bytes in order) -> eight bf16 as four dwords (byte k -> bf16 k), exact."""
    one = as_mlir_value(fx.Float32(1.0).ir_value())
    parts = []
    for w in (w0, w1):
        wd = as_mlir_value(fx.Int32(w).ir_value())
        for hi in (False, True):
            parts.append(
                Vec(rocdl.cvt_scalef32_pk_bf16_fp8(T.vec(2, T.bf16), wd, one, hi))
            )
    return (
        _cat(_cat(parts[0], parts[1], 2), _cat(parts[2], parts[3], 2), 4)
        .bitcast(fx.Int32)
        .ir_value()
    )


def mfma_bf16(a_i32x4, b_i32x4, c_v16):
    return rocdl.mfma_f32_32x32x16_bf16(
        T.vec(16, T.f32),
        [
            as_mlir_value(Vec(a_i32x4).bitcast(fx.BFloat16).ir_value()),
            as_mlir_value(Vec(b_i32x4).bitcast(fx.BFloat16).ir_value()),
            as_mlir_value(c_v16),
            0,
            0,
            0,
        ],
    )


class DualwaveFp8GemmHelper(DualwaveFp8KernelContext):
    def __init__(self, ctx):
        super().__init__(ctx)

    def load_q_bf16(self):
        """This lane's bf16 Q operands: per 64-dim half ``ws`` and 8-dim step ``s``, dims
        ``ws*64 + (lane // 32)*32 + 8s .. +8`` of query row ``q_row`` (the K operand's dim order).
        """
        d_base = self.lane_div_32 * 32
        ops = []
        for ws in range_constexpr(self.traits.HEAD_DIM // 64):
            row = []
            for s in range_constexpr(4):
                byte = (
                    self.global_idx_q(self.ctx_ref.q_row, ws * 64 + d_base + 8 * s) * 2
                )
                row.append(self.buffer_load_128(byte))
            ops.append(row)
        return ops

    def _pipelined(self, reads, steps, look, chunks=()):
        """Operand read i + look is issued before MFMA i; MFMA i waits for read i only (LDS reads complete in
        order). ``chunks`` (VALU closures, in order) are spread evenly between the MFMAs.
        """
        n = len(reads)
        vals = [None] * n
        after = [[] for _ in range(n)]
        for c in range(len(chunks)):
            after[c * n // len(chunks)].append(chunks[c])
        for i in range_constexpr(min(look, n)):
            vals[i] = reads[i]()
        for i in range_constexpr(n):
            if const_expr(i + look < n):
                vals[i + look] = reads[i + look]()
            rocdl.s_waitcnt(lgkmcnt=min(n - 1, i + look) - i)
            rocdl.sched_barrier(0)
            steps[i](vals[i])
            for c in after[i]:
                c()

    def _qk_ops(self, base, stager, q_ops, v_s, reads, steps):
        for ws in range_constexpr(self.traits.HEAD_DIM // 64):
            for s in range_constexpr(4):
                for strip in range_constexpr(2):
                    reads.append(lambda i=8 * strip + 4 * ws + s: stager.read(base, i))

                    def step(k_op, strip=strip, q=q_ops[ws][s]):
                        v_s[strip] = mfma_bf16(k_op, q, v_s[strip])

                    steps.append(step)

    def _pv_ops(self, base, stager, p_ops, v_o, reads, steps):
        for j in range_constexpr(4):
            for dc in range_constexpr(self.traits.D_CHUNKS):
                reads.append(lambda i=4 * j + dc: stager.read(base, i))

                def step(v_op, dc=dc, j=j):
                    v_o[dc] = mfma_bf16(v_op, p_ops[j], v_o[dc])

                steps.append(step)

    def stream(self, p_ops, stager, v_tile, k_tile, q_ops, v_o, chunks=(), look=LOOK):
        """O += P V of tile ``v_tile`` and S^T of tile ``k_tile`` (either may be None), one pipelined MFMA stream
        with the VALU ``chunks`` spread between the MFMAs."""
        pr, ps, qr, qs = [], [], [], []
        v_s = [self.c_zero_v16f32, self.c_zero_v16f32]
        if v_tile is not None:
            v_o = list(_anchor_v_o(self.traits, v_o))
            self._pv_ops(stager.v_base(v_tile), stager, p_ops, v_o, pr, ps)
        if k_tile is not None:
            self._qk_ops(stager.k_base(k_tile), stager, q_ops, v_s, qr, qs)
        # PV first: P(t-1) and the softmax input die before the S(t+1) accumulators are live (registers)
        reads, steps = pr + qr, ps + qs
        self._pipelined(reads, steps, look, chunks)
        return v_o, (v_s[0], v_s[1])
