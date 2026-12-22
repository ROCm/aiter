# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""QKV GEMM with RoPE, FP8 Q quant and FP8 K/V cache write in the epilogue.

The main loop is the one of _gemm_a16_w16_kernel with NUM_KSPLIT 1. A tile of
BLOCK_SIZE_N columns loads whole rotation pairs (d, d + HEAD_SIZE // 2); only the
weight rows that the tile loads are permuted. Each rounding of the unfused chain
stays: the accumulator rounds to bf16, the rotation runs in fp32 on the fp32 table
and rounds to bf16, and Q, K and V convert to FP8 with RNE after a clamp to the
FP8 range.
"""

import triton
import triton.language as tl
from triton.language.extra.hip import libdevice

from aiter.ops.triton._triton_kernels.common.pid_preprocessing import (
    pid_grid,
    remap_xcd,
)
from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

_fused_gemm_a16w16_rope_cache_repr = make_kernel_repr(
    "_fused_gemm_a16w16_rope_cache_kernel",
    [
        "NUM_Q_HEADS",
        "NUM_KV_HEADS",
        "HEAD_SIZE",
        "BLOCK_SIZE_M",
        "BLOCK_SIZE_N",
        "BLOCK_SIZE_K",
        "GROUP_SIZE_M",
        "EVEN_K",
        "EVEN_M",
        "cache_modifier",
    ],
)


@triton.jit
def _fp8_sat(x, dst_ty: tl.constexpr, FP8_MAX: tl.constexpr):
    return tl.clamp(x, -FP8_MAX, FP8_MAX).to(dst_ty)


@triton.jit
def _cache_row_offsets(
    slot_ptr, offs_m, n_slots, block_size, stride_cache_block, stride_cache_page
):
    # Rows at or past n_slots and padding slots (below 0) write nothing.
    in_range = offs_m < n_slots
    slot = tl.load(slot_ptr + offs_m, mask=in_range, other=-1)
    slot_ok = in_range & (slot >= 0)
    slot = tl.where(slot_ok, slot, 0)
    blk = slot // block_size
    off = slot % block_size
    return blk * stride_cache_block + off * stride_cache_page, slot_ok


@triton.heuristics(
    {
        "EVEN_K": lambda args: args["K"] % args["BLOCK_SIZE_K"] == 0,
        "EVEN_M": lambda args: args["M"] % args["BLOCK_SIZE_M"] == 0,
    }
)
@triton.jit(
    repr=_fused_gemm_a16w16_rope_cache_repr,
    do_not_specialize=["M", "n_slots"],
)
def _fused_gemm_a16w16_rope_cache_kernel(
    a_ptr,
    b_ptr,
    bias_ptr,
    pos_ptr,
    cos_sin_ptr,
    slot_ptr,
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    q_scale_ptr,
    k_scale_ptr,
    v_scale_ptr,
    M,
    N,
    K,
    n_slots,
    block_size,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_qm,
    stride_cs,
    stride_cache_block,
    stride_cache_page,
    stride_cache_head,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    FP8_MAX: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    EVEN_K: tl.constexpr,
    EVEN_M: tl.constexpr,
    cache_modifier: tl.constexpr,
    NUM_XCDS: tl.constexpr,
):
    """A (M, K) is the activation, B (K, N) the transposed QKV weight."""

    tl.assume(stride_am >= 0)
    tl.assume(stride_ak > 0)
    tl.assume(stride_bk > 0)
    tl.assume(stride_bn > 0)
    tl.assume(stride_qm > 0)
    tl.assume(stride_cs >= 0)

    ROT: tl.constexpr = HEAD_SIZE // 2
    HALF: tl.constexpr = BLOCK_SIZE_N // 2

    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    pid = remap_xcd(pid, num_pid_m * num_pid_n, NUM_XCDS=NUM_XCDS)
    pid_m, pid_n = pid_grid(pid, num_pid_m, num_pid_n, GROUP_SIZE_M=GROUP_SIZE_M)
    tl.assume(pid_m >= 0)
    tl.assume(pid_n >= 0)

    # Column j is element j // HALF of rotation pair pid_n * HALF + j % HALF.
    # With BLOCK_SIZE_N == HEAD_SIZE this is the identity.
    offs_j = tl.arange(0, BLOCK_SIZE_N)
    pair_j = pid_n * HALF + offs_j % HALF
    offs_bn = (pair_j // ROT) * HEAD_SIZE + pair_j % ROT + (offs_j // HALF) * ROT

    offs_k = tl.arange(0, BLOCK_SIZE_K)
    if EVEN_M:
        offs_am = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    else:
        offs_am = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
    a_ptrs = a_ptr + (
        offs_am[:, None].to(tl.int64) * stride_am + offs_k[None, :] * stride_ak
    )
    b_ptrs = b_ptr + (
        offs_k[:, None] * stride_bk + offs_bn[None, :].to(tl.int64) * stride_bn
    )

    # The bias starts the accumulator, as in _gemm_a16_w16_kernel.
    accumulator = tl.load(bias_ptr + offs_bn).to(dtype=tl.float32)
    accumulator = tl.broadcast_to(accumulator[None, :], (BLOCK_SIZE_M, BLOCK_SIZE_N))

    num_k_iter = tl.cdiv(K, BLOCK_SIZE_K)
    for k in range(num_k_iter):
        if EVEN_K:
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs, cache_modifier=cache_modifier)
        else:
            a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_SIZE_K, other=0.0)
            b = tl.load(
                b_ptrs,
                mask=offs_k[:, None] < K - k * BLOCK_SIZE_K,
                other=0.0,
                cache_modifier=cache_modifier,
            )
        accumulator = tl.dot(a, b, acc=accumulator)
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    # Round to bf16 as the GEMM store does.
    acc_bf16 = accumulator.to(tl.bfloat16)
    acc_pairs = tl.permute(tl.reshape(acc_bf16, (BLOCK_SIZE_M, 2, HALF)), (0, 2, 1))
    x1_bf16, x2_bf16 = tl.split(acc_pairs)
    x1 = x1_bf16.to(tl.float32)
    x2 = x2_bf16.to(tl.float32)

    offs_h = tl.arange(0, HALF)
    pair_h = pid_n * HALF + offs_h
    head_h = pair_h // ROT
    dim_h = pair_h % ROT
    first_head = (pid_n * HALF) // ROT
    offs_m = pid_m.to(tl.int64) * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    row_ok = offs_m < M

    if first_head < NUM_Q_HEADS + NUM_KV_HEADS:
        # Q or K heads: NeoX rotation on the fp32 table.
        pos = tl.load(pos_ptr + offs_m, mask=row_ok, other=0)
        cs_ptrs = cos_sin_ptr + pos[:, None] * stride_cs + dim_h[None, :]
        cos = tl.load(cs_ptrs, mask=row_ok[:, None], other=0.0)
        sin = tl.load(cs_ptrs + ROT, mask=row_ok[:, None], other=0.0)
        o1 = x1 * cos - x2 * sin
        o2 = x2 * cos + x1 * sin
        r1 = o1.to(tl.bfloat16).to(tl.float32)
        r2 = o2.to(tl.bfloat16).to(tl.float32)
        if first_head < NUM_Q_HEADS:
            q_scale = tl.load(q_scale_ptr)
            q_cols = head_h * HEAD_SIZE + dim_h
            q_ptrs = q_ptr + offs_m[:, None] * stride_qm + q_cols[None, :]
            # Multiply by the hardware reciprocal, as AITER's static quant does.
            q1 = _fp8_sat(
                libdevice.fast_dividef(r1, q_scale), q_ptr.dtype.element_ty, FP8_MAX
            )
            q2 = _fp8_sat(
                libdevice.fast_dividef(r2, q_scale), q_ptr.dtype.element_ty, FP8_MAX
            )
            tl.store(q_ptrs, q1, mask=row_ok[:, None])
            tl.store(q_ptrs + ROT, q2, mask=row_ok[:, None])
        else:
            k_scale = tl.load(k_scale_ptr)
            row_off, slot_ok = _cache_row_offsets(
                slot_ptr,
                offs_m,
                n_slots,
                block_size,
                stride_cache_block,
                stride_cache_page,
            )
            k_cols = (head_h - NUM_Q_HEADS) * stride_cache_head + dim_h
            k_ptrs = k_cache_ptr + row_off[:, None] + k_cols[None, :]
            k1 = _fp8_sat(tl.div_rn(r1, k_scale), k_cache_ptr.dtype.element_ty, FP8_MAX)
            k2 = _fp8_sat(tl.div_rn(r2, k_scale), k_cache_ptr.dtype.element_ty, FP8_MAX)
            tl.store(k_ptrs, k1, mask=slot_ok[:, None])
            tl.store(k_ptrs + ROT, k2, mask=slot_ok[:, None])
    else:
        v_scale = tl.load(v_scale_ptr)
        row_off, slot_ok = _cache_row_offsets(
            slot_ptr,
            offs_m,
            n_slots,
            block_size,
            stride_cache_block,
            stride_cache_page,
        )
        v_cols = (head_h - NUM_Q_HEADS - NUM_KV_HEADS) * stride_cache_head + dim_h
        v_ptrs = v_cache_ptr + row_off[:, None] + v_cols[None, :]
        v1 = _fp8_sat(tl.div_rn(x1, v_scale), v_cache_ptr.dtype.element_ty, FP8_MAX)
        v2 = _fp8_sat(tl.div_rn(x2, v_scale), v_cache_ptr.dtype.element_ty, FP8_MAX)
        tl.store(v_ptrs, v1, mask=slot_ok[:, None])
        tl.store(v_ptrs + ROT, v2, mask=slot_ok[:, None])
