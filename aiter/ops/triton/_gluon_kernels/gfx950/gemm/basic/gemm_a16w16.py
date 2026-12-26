# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Gluon BF16/FP16 GEMM kernel for gfx950, for small M."""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from aiter.ops.triton._triton_kernels.common.pid_preprocessing import (
    pid_grid,
    remap_xcd,
)
from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

# K stripes that one compute_bound MFMA tile holds.
_NUM_STRIPES = 4
# Lanes of a wave: the bandwidth_bound kernel gives each lane one K slice.
_NUM_LANES = 64
STRIPES = gl.constexpr(_NUM_STRIPES)
LANES = gl.constexpr(_NUM_LANES)
# The kernel unrolls its K loop: the number of K steps has this limit.
_MAX_K_STEPS = 64


def get_config_limit(config, N, K):
    """Returns why the kernel cannot run this config for (N, K), or None."""
    block_m, block_n, block_k = (
        config[key] for key in ("BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K")
    )
    num_warps = config["num_warps"]
    if config["kernel_type"] == "compute_bound":
        if block_m not in (4, 8) or block_n % block_m:
            return "compute_bound: BLOCK_SIZE_M must be 4 or 8 and divide BLOCK_SIZE_N"
        if block_k % (32 if block_m == 4 else 16):
            return "compute_bound: BLOCK_SIZE_K must be a multiple of the MFMA K"
        k_step = num_warps * _NUM_STRIPES * block_k
    elif config["kernel_type"] == "bandwidth_bound":
        if block_k % 8 or block_n % num_warps:
            return "bandwidth_bound: 8 must divide BLOCK_SIZE_K, num_warps BLOCK_SIZE_N"
        k_step = _NUM_LANES * block_k
    else:
        return "kernel_type must be bandwidth_bound or compute_bound"
    if K % k_step or N % block_n:
        return "the K step must divide K and BLOCK_SIZE_N must divide N"
    if not 1 <= config["NUM_BUFFERS"] <= K // k_step <= _MAX_K_STEPS:
        return "NUM_BUFFERS and the number of K steps are out of range"
    return None


_gemm_a16w16_repr = make_kernel_repr(
    "_gemm_a16w16_gfx950_kernel",
    [
        "BLOCK_SIZE_M",
        "BLOCK_SIZE_N",
        "BLOCK_SIZE_K",
        "NUM_BUFFERS",
        "USE_MFMA",
        "ADD_BIAS",
    ],
)


@gluon.jit
def _tile_indices(
    D0: gl.constexpr, D1: gl.constexpr, D2: gl.constexpr, L: gl.constexpr
):
    i = gl.arange(0, D0, gl.SliceLayout(1, gl.SliceLayout(2, L)))[:, None, None]
    j = gl.arange(0, D1, gl.SliceLayout(0, gl.SliceLayout(2, L)))[None, :, None]
    k = gl.arange(0, D2, gl.SliceLayout(0, gl.SliceLayout(1, L)))[None, None, :]
    return (i, j, k)


@gluon.jit
def _operand_offsets(
    row, split, stripe, k, K: gl.constexpr, G: gl.constexpr, BK: gl.constexpr
):
    # The stripes of a split interleave in 8-element packs.
    return row * K + split * G * BK + k // 8 * (G * 8) + stripe * 8 + k % 8


@gluon.jit
def _load_operands(a_ptr, b_ptr, offs_a, offs_b, mask_a, k0: gl.constexpr):
    # Each lane reads 8 contiguous elements of A and of B with one load.
    offs_a = gl.max_contiguous(gl.multiple_of(offs_a + k0, (1, 1, 8)), (1, 1, 8))
    offs_b = gl.max_contiguous(gl.multiple_of(offs_b + k0, (1, 8, 1)), (1, 8, 1))
    return (
        gl.amd.cdna4.buffer_load(a_ptr, offs_a, mask_a),
        gl.amd.cdna4.buffer_load(b_ptr, offs_b),
    )


@gluon.jit
def _stripe_diagonal(acc, W: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr):
    # Keep the products of an A stripe with the same B stripe. Add the stripes.
    evens, odds = gl.split(acc.reshape(W, BM, 4, BN, 2, 2))
    c0, c2 = gl.split(evens)
    c1, c3 = gl.split(odds)
    layout: gl.constexpr = gl.SliceLayout(
        0, gl.SliceLayout(1, gl.SliceLayout(3, c0.type.layout))
    )
    stripe = gl.arange(0, 4, layout)[None, None, :, None]
    diagonal = gl.where(
        stripe < 2, gl.where(stripe == 0, c0, c1), gl.where(stripe == 2, c2, c3)
    )
    return gl.sum(diagonal, 2)


@gluon.jit(repr=_gemm_a16w16_repr, do_not_specialize=["M", "N"])
def _gemm_a16w16_kernel(
    a_ptr,
    b_ptr,
    bias_ptr,
    c_ptr,
    M,
    N,
    stride_cm,
    stride_cn,
    K: gl.constexpr,
    BLOCK_SIZE_M: gl.constexpr,
    BLOCK_SIZE_N: gl.constexpr,
    BLOCK_SIZE_K: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    NUM_XCDS: gl.constexpr,
    USE_MFMA: gl.constexpr,
    ADD_BIAS: gl.constexpr,
):
    """
    Note: this is a Gluon jited function. Call gemm_a16w16.

    Computes C = A x B^T (+ bias) in one launch, for small M.

    Key parameters:
    - A: Matrix A with shape (M, K), row-major and contiguous.
    - B: Matrix B with shape (N, K), row-major and contiguous.
    - C: Matrix C with shape (M, N).
    - BLOCK_SIZE_K: K extent of one dot product.
    - NUM_BUFFERS: K steps that the kernel loads ahead, into registers.
    - USE_MFMA: False gives each lane one K slice, with FMA instructions.
      True gives each wave an MFMA tile that holds STRIPES K stripes.
    """
    BM: gl.constexpr = BLOCK_SIZE_M
    BN: gl.constexpr = BLOCK_SIZE_N
    BK: gl.constexpr = BLOCK_SIZE_K
    G: gl.constexpr = STRIPES if USE_MFMA else 1
    SPLITS: gl.constexpr = NUM_WARPS if USE_MFMA else LANES
    STEP: gl.constexpr = SPLITS * G * BK
    STEPS: gl.constexpr = K // STEP
    gl.static_assert(K % STEP == 0 and BK % 8 == 0)
    gl.static_assert(NUM_BUFFERS >= 1)
    gl.static_assert(NUM_BUFFERS <= STEPS)

    if USE_MFMA:
        INSTR: gl.constexpr = G * BM
        layout: gl.constexpr = gl.amd.AMDMFMALayout(
            version=4,
            instr_shape=[INSTR, INSTR, 32 if INSTR == 16 else 16],
            transposed=BM > 4,
            warps_per_cta=[NUM_WARPS, 1, 1],
        )
    else:
        layout: gl.constexpr = gl.BlockedLayout(
            [1, 1, 1], [LANES, 1, 1], [1, 1, NUM_WARPS], [0, 2, 1]
        )
    k_width: gl.constexpr = 8 if USE_MFMA else 0
    layout_a: gl.constexpr = gl.DotOperandLayout(0, layout, k_width)
    layout_b: gl.constexpr = gl.DotOperandLayout(1, layout, k_width)

    pid = gl.program_id(0)
    num_pid_m = gl.cdiv(M, BM)
    num_pid_n = N // BN
    # The workgroups of one XCD read neighbor rows of B.
    pid = remap_xcd(pid, num_pid_m * num_pid_n, NUM_XCDS)
    pid_m, pid_n = pid_grid(pid, num_pid_m, num_pid_n)
    row0 = pid_m * BM
    col0 = pid_n * BN

    split_a, row_a, k_a = _tile_indices(SPLITS, G * BM, BK, layout_a)
    split_b, k_b, col_b = _tile_indices(SPLITS, BK, G * BN, layout_b)
    row = row_a // G
    # A row after the last row reads as zero. The store masks it. All M of a
    # config bucket run this one kernel: there is no variant for an even M.
    mask_a = row0 + row < M
    offs_a = _operand_offsets(row, split_a, row_a % G, k_a, K, G, BK)
    offs_b = _operand_offsets(col_b // G, split_b, col_b % G, k_b, K, G, BK)
    a_ptr += row0 * K
    b_ptr += col0 * K

    acc = gl.zeros((SPLITS, G * BM, G * BN), gl.float32, layout)
    queue = ()
    for step in gl.static_range(NUM_BUFFERS):
        queue += (_load_operands(a_ptr, b_ptr, offs_a, offs_b, mask_a, step * STEP),)
    for step in gl.static_range(STEPS):
        a, b = queue[0]
        queue = queue[1:]
        if step + NUM_BUFFERS < STEPS:
            queue += (
                _load_operands(
                    a_ptr,
                    b_ptr,
                    offs_a,
                    offs_b,
                    mask_a,
                    (step + NUM_BUFFERS) * STEP,
                ),
            )
        if USE_MFMA:
            acc = gl.amd.cdna4.mfma(a, b, acc)
        else:
            acc = gl.dot_fma(a, b, acc)

    if not USE_MFMA:
        partial = acc
    elif BM > 4:
        partial = _stripe_diagonal(acc, NUM_WARPS, BM, BN)
    else:
        partial = _stripe_diagonal(acc.permute(0, 2, 1), NUM_WARPS, BN, BM).permute(
            0, 2, 1
        )
    c = gl.sum(partial, 0)

    c_layout: gl.constexpr = c.type.layout
    offs_cm = gl.arange(0, BM, gl.SliceLayout(1, c_layout))
    offs_cn = gl.arange(0, BN, gl.SliceLayout(0, c_layout))
    if ADD_BIAS:
        bias = gl.amd.cdna4.buffer_load(bias_ptr + col0, offs_cn)
        c = c + bias[None, :].to(gl.float32)
    c = c.to(c_ptr.type.element_ty)
    c_ptr += row0 * stride_cm + col0 * stride_cn
    c_offs = offs_cm[:, None] * stride_cm + offs_cn[None, :] * stride_cn
    gl.amd.cdna4.buffer_store(c, c_ptr, c_offs, row0 + offs_cm[:, None] < M)
