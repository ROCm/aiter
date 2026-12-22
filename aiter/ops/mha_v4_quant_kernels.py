# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Triton kernels of MHA v4's per-tensor and per-channel quantization."""

import triton
import triton.language as tl

from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

_mha_v4_per_tensor_amax_repr = make_kernel_repr(
    "mha_v4_per_tensor_amax_kernel",
    [
        "BLOCK_SIZE",
    ],
)


@triton.jit(repr=_mha_v4_per_tensor_amax_repr)
def mha_v4_per_tensor_amax_kernel(
    input_ptr,
    partial_ptr,
    numel,
    BLOCK_SIZE: tl.constexpr,
):
    block = tl.program_id(0).to(tl.int64)
    offsets = block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    values = tl.load(input_ptr + offsets, mask=offsets < numel, other=0.0).to(
        tl.float32
    )
    tl.store(partial_ptr + block, tl.max(tl.abs(values), axis=0))


_mha_v4_per_tensor_scale_repr = make_kernel_repr(
    "mha_v4_per_tensor_scale_kernel",
    [
        "BLOCK_SIZE",
    ],
)


@triton.jit(repr=_mha_v4_per_tensor_scale_repr)
def mha_v4_per_tensor_scale_kernel(
    partial_ptr,
    scale_ptr,
    num_partials,
    dtype_max: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.arange(0, BLOCK_SIZE)
    partial = tl.load(partial_ptr + offsets, mask=offsets < num_partials, other=0.0)
    maximum = tl.max(partial, axis=0)
    scale = maximum / dtype_max
    scale = tl.where(scale > 0.0, scale, 1.0)
    tl.store(scale_ptr, scale)


_mha_v4_per_tensor_quant_repr = make_kernel_repr(
    "mha_v4_per_tensor_quant_kernel",
    [
        "IS_INT8",
        "BLOCK_SIZE",
    ],
)


@triton.jit(repr=_mha_v4_per_tensor_quant_repr)
def mha_v4_per_tensor_quant_kernel(
    input_ptr,
    output_ptr,
    scale_ptr,
    numel,
    IS_INT8: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    block = tl.program_id(0).to(tl.int64)
    offsets = block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < numel
    values = tl.load(input_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    scale = tl.load(scale_ptr)
    if IS_INT8:
        quantized = values / scale
        quantized = tl.inline_asm_elementwise(
            "v_rndne_f32 $0, $1",
            "=v,v",
            args=[quantized],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
        quantized = tl.maximum(tl.minimum(quantized, 127.0), -128.0)
    else:
        quantized = values * (1.0 / scale)
    tl.store(output_ptr + offsets, quantized, mask=mask)


_mha_v4_v_amax_partial_repr = make_kernel_repr(
    "mha_v4_v_amax_partial_kernel",
    [
        "D",
        "BLOCK_K",
    ],
)


@triton.jit(repr=_mha_v4_v_amax_partial_repr)
def mha_v4_v_amax_partial_kernel(
    V_Input,
    Partial_Max,
    stride_vb,
    stride_vs,
    stride_vh,
    stride_vd,
    SEQLEN_K,
    K_HEAD,
    NUM_SEQ_BLKS,
    D: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    seq_blk = pid % NUM_SEQ_BLKS
    bh = pid // NUM_SEQ_BLKS
    off_h = bh % K_HEAD
    off_b = bh // K_HEAD
    offs_k = seq_blk * BLOCK_K + tl.arange(0, BLOCK_K)
    offs_d = tl.arange(0, D)
    offsets = (
        off_b * stride_vb
        + offs_k[:, None] * stride_vs
        + off_h * stride_vh
        + offs_d[None, :] * stride_vd
    )
    values = tl.load(
        V_Input + offsets,
        mask=offs_k[:, None] < SEQLEN_K,
        other=0.0,
    ).to(tl.float32)
    partial = tl.max(tl.abs(values), axis=0)
    out = (bh * NUM_SEQ_BLKS + seq_blk) * D + offs_d
    tl.store(Partial_Max + out, partial)


_mha_v4_v_amax_finalize_repr = make_kernel_repr(
    "mha_v4_v_amax_finalize_kernel",
    [
        "D",
        "BLOCK_N",
        "BLOCK_D",
    ],
)


@triton.jit(repr=_mha_v4_v_amax_finalize_repr)
def mha_v4_v_amax_finalize_kernel(
    Partial_Max,
    V_Scale,
    NUM_SEQ_BLKS,
    D: tl.constexpr,
    FP8_MAX: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_d = tl.program_id(0)
    bh = tl.program_id(1)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    offsets = (bh * NUM_SEQ_BLKS + offs_n[:, None]) * D + offs_d[None, :]
    partial = tl.load(
        Partial_Max + offsets,
        mask=(offs_n[:, None] < NUM_SEQ_BLKS) & (offs_d[None, :] < D),
        other=0.0,
    )
    # An all-zero channel would otherwise give scale 0, and dividing by it turns the whole
    # channel into NaN rather than zero. Sequence-parallel head padding produces exactly that.
    scale = tl.maximum(tl.max(partial, axis=0), 1e-12) * (1.0 / FP8_MAX)
    tl.store(V_Scale + bh * D + offs_d, scale, mask=offs_d < D)
