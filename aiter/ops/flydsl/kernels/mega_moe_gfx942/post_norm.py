# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The post-GEMM2 RMSNorm's combine: out[t] = sum_k w[t, k] * rms_norm(g * y[t, k]) over
the valid routes of token t, y the bf16 route rows GEMM2 stored (``route_out``), g the
bf16 norm weight (1 + weight when zero-centered), as MegaMoEV2's post_gemm2_rmsnorm
(Muse Spark's post-expert norm). Rows of invalid routes are never written: they are
skipped, not multiplied by 0 (their bytes may hold a NaN)."""

import triton
import triton.language as tl


@triton.jit
def _post_norm_combine_kernel(
    rows,
    weights,
    ids,
    gain,
    out,
    experts,
    eps,
    H: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
    ZERO_CENTERED: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < H
    g = tl.load(gain + cols, mask=mask, other=0.0).to(tl.float32)
    if ZERO_CENTERED:
        g = g + 1.0
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for k in tl.static_range(TOPK):
        route = token * TOPK + k
        expert = tl.load(ids + route)
        if (expert >= 0) & (expert < experts):
            row = tl.load(rows + route * H + cols, mask=mask, other=0.0)
            y = row.to(tl.float32) * g
            inv_rms = tl.rsqrt(tl.sum(y * y, axis=0) / H + eps)
            acc += tl.load(weights + route) * (y * inv_rms)
    tl.store(out + token * H + cols, acc.to(tl.bfloat16), mask=mask)


def post_norm_combine(rows, weights, ids, gain, eps, zero_centered, experts, out):
    """rows bf16 [T * topk, H], weights f32 [T, topk], ids int32 [T, topk], gain bf16
    [H] -> out bf16 [T, H] (on the current stream)."""
    T, topk = ids.shape
    H = out.shape[1]
    if T:
        _post_norm_combine_kernel[(T,)](
            rows,
            weights,
            ids,
            gain,
            out,
            experts,
            float(eps),
            H=H,
            TOPK=topk,
            BLOCK=triton.next_power_of_2(H),
            ZERO_CENTERED=bool(zero_centered),
            num_warps=8,
        )
    return out
