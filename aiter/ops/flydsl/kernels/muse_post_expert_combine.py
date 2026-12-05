# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Fused input-scaled RMSNorm and routing reduction for Muse Spark."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import math as fmath

from .muse_residual_gate import _tdm_move_row

_TOP_K = 8
_WAVE_SIZE = 32
_BLOCK_SIZE = _TOP_K * _WAVE_SIZE
_VECTOR_WIDTH = 8


@flyc.kernel
def _muse_post_expert_combine(
    slots: fx.Tensor,
    scores: fx.Pointer,
    gamma: fx.Pointer,
    output: fx.Tensor,
    width: fx.Constexpr[int],
    eps: fx.Constexpr[float],
):
    @fx.struct
    class Scratch:
        rows: fx.Array[fx.BFloat16, _TOP_K * width, 16]
        inverse_rms: fx.Array[fx.Float32, _TOP_K, 16]

    allocator = fx.SharedAllocator()
    state = allocator.allocate(Scratch).peek()
    shared, inv = state.rows.ptr, state.inverse_rms.ptr
    token, tid = fx.block_idx.x, fx.thread_idx.x
    slot, lane = tid // _WAVE_SIZE, tid % _WAVE_SIZE
    scores = scores + fx.Int64(token) * _TOP_K
    bf16_vector = fx.Vector.make_type(_VECTOR_WIDTH, fx.BFloat16)

    _tdm_move_row(slots, shared, token, _TOP_K * width, _TOP_K, False)
    fx.rocdl.s_wait_tensorcnt(0)
    fx.barrier()

    # One wave scales and reduces each expert slot. The scaled values stay in LDS.
    sumsq = fx.Float32(0.0)
    for chunk in fx.range_constexpr(width // (_WAVE_SIZE * _VECTOR_WIDTH)):
        col = (lane + chunk * _WAVE_SIZE) * _VECTOR_WIDTH
        ptr = shared + slot * width + col
        value = fx.ptr_load(ptr, bf16_vector).to(fx.Float32)
        weight = fx.ptr_load(gamma + col, bf16_vector).to(fx.Float32)
        bf16 = (value * weight).to(fx.BFloat16)
        fx.ptr_store(bf16.ir_value(), ptr)
        scaled = bf16.to(fx.Float32)
        sumsq = sumsq + (scaled * scaled).reduce(fx.ReductionOp.ADD)

    for offset in fx.range_constexpr(5):
        sumsq = sumsq + sumsq.shuffle_xor((_WAVE_SIZE // 2) >> offset, _WAVE_SIZE)
    inverse = fmath.rsqrt(sumsq * (1.0 / width) + eps)
    if lane == 0:
        fx.ptr_store(inverse.ir_value(), inv + slot)
    fx.barrier()

    # Preserve the FP32 route weighting and normalization through the final sum.
    for chunk in fx.range_constexpr(width // (_BLOCK_SIZE * _VECTOR_WIDTH)):
        col = (tid + chunk * _BLOCK_SIZE) * _VECTOR_WIDTH
        acc = fx.Vector.from_elements([fx.Float32(0.0)] * _VECTOR_WIDTH, fx.Float32)
        for expert in fx.range_constexpr(_TOP_K):
            val = fx.ptr_load(shared + expert * width + col, bf16_vector).to(fx.Float32)
            score = fx.ptr_load(scores + expert, fx.Float32.ir_type)
            rrms = fx.ptr_load(inv + expert, fx.Float32.ir_type)
            acc = acc + (val * fx.Float32(score)) * fx.Float32(rrms)
        # A thread owns all reads and the output store for these columns.
        fx.ptr_store(acc.to(fx.BFloat16).ir_value(), shared + col)
    fx.barrier()
    _tdm_move_row(output, shared, token, width, _TOP_K, True)
    fx.rocdl.s_wait_tensorcnt(0)


@flyc.jit
def _launch_post_expert_combine(
    slots: fx.Tensor,
    scores: fx.Pointer,
    gamma: fx.Pointer,
    output: fx.Tensor,
    tokens: fx.Int32,
    width: fx.Constexpr[int],
    eps: fx.Constexpr[float],
    stream: fx.Stream,
):
    _muse_post_expert_combine(slots, scores, gamma, output, width, eps).launch(
        grid=(tokens, 1, 1), block=(_BLOCK_SIZE, 1, 1), stream=stream
    )
