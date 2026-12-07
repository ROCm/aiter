# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Gluon grouped row-reduce for the gfx1250 MoE scatter-combine (replaces the Triton ``_reduce_grouped``).

One workgroup per group sums the ``K*B`` rows ``indx[g, :]`` straight into
registers (16-byte loads that bypass the caches, all rows in flight, summed in
row order in fp32) into ``out[g, :N]``, with optional external residual fold-in.
"""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl


@gluon.jit
def reduce_grouped_gluon(
    X,  # [B, M, N] contiguous
    Out,  # [num_groups, N]
    InIndx,  # [num_groups, K] int
    Residual,  # [num_groups, N] external residual to fold in (dummy ptr if unused)
    stride_xm,
    stride_om,
    stride_on,
    stride_res_m,
    stride_res_n,
    M,
    N: gl.constexpr,
    NPAD: gl.constexpr,  # next_pow2(N)
    B: gl.constexpr,
    K: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    HAS_EXT_RESIDUAL: gl.constexpr,
    N_SPLIT: gl.constexpr = 1,  # workgroups per group, each owning NPAD // N_SPLIT columns (same sum order)
):
    group = gl.program_id(0) // N_SPLIT
    NCHUNK: gl.constexpr = NPAD // N_SPLIT

    # 8 contiguous elements (16 B) per lane, repeated across the padded row: each wave load covers 512 contiguous bytes.
    VEC: gl.constexpr = max(1, min(8, NCHUNK // (NUM_WARPS * 32)))
    BLKN: gl.constexpr = gl.BlockedLayout([1, VEC], [1, 32], [1, NUM_WARPS], [1, 0])
    offs_n = (gl.program_id(0) % N_SPLIT) * NCHUNK + gl.arange(
        0, NCHUNK, layout=gl.SliceLayout(0, BLKN)
    )[None, :]
    n_mask = offs_n < N

    # Same accumulation order as before (k outer, b inner, from zero); the compiler keeps all row loads in flight.
    acc = gl.zeros([1, NCHUNK], dtype=gl.float32, layout=BLKN)
    for i in gl.static_range(K):
        idx_i = gl.load(InIndx + group * K + i)
        for b in gl.static_range(B):
            # 64-bit scalar row base, so the 32-bit buffer offsets stay within one row for any X size.
            x_row = X + (b * M + idx_i).to(gl.int64) * stride_xm
            x = gl.amd.gfx1250.buffer_load(
                x_row, offs_n, mask=n_mask, other=0.0, cache=".cv"
            )
            acc += x.to(gl.float32)

    o_offs = group * stride_om + offs_n * stride_on

    # Fold in the external residual before writeback (matches the Triton HAS_EXT_RESIDUAL path).
    if HAS_EXT_RESIDUAL:
        r_offs = group * stride_res_m + offs_n * stride_res_n
        res = gl.amd.gfx1250.buffer_load(
            Residual, r_offs, mask=n_mask, other=0.0, cache=".cv"
        )
        acc += res.to(gl.float32)

    gl.amd.gfx1250.buffer_store(acc.to(Out.dtype.element_ty), Out, o_offs, mask=n_mask)


def reduce_grouped_gluon_num_warps(npad: int) -> int:
    """Pick the largest wave count W in {8,4,2,1} with ``npad % (W*32) == 0``."""
    for w in (8, 4, 2, 1):
        if npad % (w * 32) == 0:
            return w
    return 1
