# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Triton kernel for mHC (manifold-constrained Hyper Connection) operations."""

import triton
import triton.language as tl

from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr


@triton.jit
def _mhc_apply_pre_mix_tile(
    x_ptr,
    out_ptr,
    pre_mix_2d,  # (BLOCK_M, N_POW2) fp32, caller-supplied
    rm,
    rc,
    i_n,
    M,
    C: tl.constexpr,
    n: tl.constexpr,
    stride_xm,
    stride_xk,
    stride_om,
    stride_oc,
):
    """Compute one (M-tile, C-tile) of the pre-stream apply step:

        out[rm, rc] = sum_{i in [0, n)} pre_mix_2d[rm, i] * x[rm, i*C + rc]

    `pre_mix_2d` must already be padded to width `N_POW2` along the n-axis
    (entries with `i_n >= n` masked to 0 by the caller).
    """
    x_tile = tl.load(
        x_ptr
        + rm[:, None, None] * stride_xm
        + (i_n[None, :, None] * C + rc[None, None, :]) * stride_xk,
        mask=(rm[:, None, None] < M)
        & (i_n[None, :, None] < n)
        & (rc[None, None, :] < C),
        other=0.0,
    ).to(tl.float32)
    li_acc = tl.sum(pre_mix_2d[:, :, None] * x_tile, axis=1)
    tl.store(
        out_ptr + rm[:, None] * stride_om + rc[None, :] * stride_oc,
        li_acc.to(out_ptr.dtype.element_ty),
        mask=(rm[:, None] < M) & (rc[None, :] < C),
    )


_mhc_asymmetric_sinkhorn_kernel_repr = make_kernel_repr(
    "_mhc_asymmetric_sinkhorn_kernel",
    ["n", "N_POW2_RES", "NUM_SINKHORN_ITERS"],
)


@triton.jit(repr=_mhc_asymmetric_sinkhorn_kernel_repr)
def _mhc_asymmetric_sinkhorn_kernel(
    logits_ptr,
    out_ptr,
    M,
    stride_logits_m,
    stride_logits_n,
    stride_out_m,
    stride_out_n,
    n: tl.constexpr,
    N_POW2_RES: tl.constexpr,
    NUM_SINKHORN_ITERS: tl.constexpr,
    eps: tl.constexpr,
):
    """TileKernels-compatible asymmetric exp-domain Sinkhorn."""
    pid_m = tl.program_id(0)
    rn = tl.arange(0, N_POW2_RES)
    values = tl.load(
        logits_ptr + pid_m * stride_logits_m + rn * stride_logits_n,
        mask=rn < n * n,
        other=0.0,
    )
    if NUM_SINKHORN_ITERS > 0:
        A = tl.reshape(values, (n, n))
        row_max = tl.max(A, axis=1)
        P = tl.exp(A - row_max[:, None])
        row_sum = tl.sum(P, axis=1)
        P = P / row_sum[:, None] + eps
        col_sum = tl.sum(P, axis=0)
        P = P / (col_sum[None, :] + eps)
        for _ in range(NUM_SINKHORN_ITERS - 1):
            row_sum = tl.sum(P, axis=1)
            P = P / (row_sum[:, None] + eps)
            col_sum = tl.sum(P, axis=0)
            P = P / (col_sum[None, :] + eps)
        values = tl.reshape(P, (N_POW2_RES,))
    tl.store(
        out_ptr + pid_m * stride_out_m + rn * stride_out_n,
        values,
        mask=(pid_m < M) & (rn < n * n),
    )


_mhc_head_kernel_repr = make_kernel_repr(
    "_mhc_head_kernel",
    ["BLOCK_M", "BLOCK_K", "BLOCK_C", "N_TILE"],
)


@triton.jit(repr=_mhc_head_kernel_repr)
def _mhc_head_kernel(
    x_ptr,
    fn_ptr,
    scale_ptr,
    base_ptr,
    out_ptr,
    M: tl.constexpr,
    K: tl.constexpr,
    n: tl.constexpr,
    C: tl.constexpr,
    eps: tl.constexpr,
    pre_eps: tl.constexpr,
    stride_xm,
    stride_xk,
    stride_fn_n,
    stride_fn_k,
    stride_om,
    stride_oc,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_C: tl.constexpr,
    N_TILE: tl.constexpr,
):
    """Fused normalized head projection, sigmoid, and stream contraction.

    ``N_TILE`` is padded to at least 16 because ``tl.dot`` requires an output
    N dimension of at least 16. Lanes beyond the logical stream count ``n``
    are masked to zero before the contraction.
    """
    pid_m = tl.program_id(0)
    rm = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    rn = tl.arange(0, N_TILE)
    acc = tl.zeros((BLOCK_M, N_TILE), dtype=tl.float32)
    acc_sq = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        rk = k + tl.arange(0, BLOCK_K)
        x = tl.load(
            x_ptr + rm[:, None] * stride_xm + rk[None, :] * stride_xk,
            mask=(rm[:, None] < M) & (rk[None, :] < K),
            other=0.0,
        )
        fn = tl.load(
            fn_ptr + rn[None, :] * stride_fn_n + rk[:, None] * stride_fn_k,
            mask=(rn[None, :] < n) & (rk[:, None] < K),
            other=0.0,
        ).to(x_ptr.dtype.element_ty)
        acc = tl.dot(x, fn, acc=acc)
        x_f32 = x.to(tl.float32)
        acc_sq += tl.sum(x_f32 * x_f32, axis=1)
    rsigma = tl.math.rsqrt(acc_sq / K + eps)
    scale = tl.load(scale_ptr).to(tl.float32)
    base = tl.load(base_ptr + rn, mask=rn < n, other=0.0).to(tl.float32)
    mix = tl.where(
        rn[None, :] < n,
        tl.sigmoid(acc * rsigma[:, None] * scale + base[None, :]) + pre_eps,
        0.0,
    )
    for c0 in range(0, C, BLOCK_C):
        rc = c0 + tl.arange(0, BLOCK_C)
        _mhc_apply_pre_mix_tile(
            x_ptr,
            out_ptr,
            mix,
            rm,
            rc,
            rn,
            M,
            C,
            n,
            stride_xm,
            stride_xk,
            stride_om,
            stride_oc,
        )


_mhc_fused_kernel_repr = make_kernel_repr(
    "_mhc_fused_kernel",
    [
        "n",
        "n_squared",
        "C",
        "BLOCK_M",
        "BLOCK_N",
        "BLOCK_K",
        "BLOCK_C",
        "N_POW2",
        "NUM_SINKHORN_ITERS",
        "ALPHAS_ARE_POINTER",
    ],
)


@triton.jit(repr=_mhc_fused_kernel_repr)
def _mhc_fused_kernel(
    x_ptr,
    phi_ptr,  # Unified phi: (K, n + n + n_res), layout [pre | post | res]
    alpha_pre,
    alpha_post,
    alpha_res,
    alpha_ptr,
    bias_ptr,
    out_ptr,  # Shrunk output: (M, n + n_squared), layout [post | res]
    layer_input_ptr,  # (M, C); written directly via the inline apply step
    M: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    n: tl.constexpr,
    n_squared: tl.constexpr,
    C: tl.constexpr,
    eps: tl.constexpr,
    hc_pre_eps: tl.constexpr,
    hc_post_mult_value: tl.constexpr,
    stride_xm,
    stride_xk,
    stride_phi_k,  # Stride for K dimension
    stride_phi_n,  # Stride for N dimension (total_cols)
    stride_out_m,  # Stride for M dimension
    stride_out_n,  # Stride for N dimension (post + res)
    stride_li_m,  # Stride for M dimension of layer_input
    stride_li_c,  # Stride for C dimension of layer_input
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_C: tl.constexpr,
    N_POW2: tl.constexpr,
    NUM_SINKHORN_ITERS: tl.constexpr,
    ALPHAS_ARE_POINTER: tl.constexpr,
):
    """
    Fused kernel for mHC equations 14-18 + the apply step (non-split-K path).

    Computes three separate outputs:
    - H^pre: (M, n) - sigmoid activation (Eq 17). The pre-stream program runs
      the inline 3D-broadcast apply directly to `layer_input_ptr`, producing
      ``layer_input[m, c] = sum_i (sigmoid(H_pre[m, i]) + hc_pre_eps) * x[m, i*C + c]``.
    - H^post: (M, n) with hc_post_mult_value * sigmoid activation (Eq 18)
    - H^res: (M, n, n) doubly-stochastic Sinkhorn-Knopp output when
      NUM_SINKHORN_ITERS > 0 (Eq 19), or raw logits when 0.

    Post and res streams write to a unified `(M, n + n_squared)` tensor following
    `[post | res]`. phi/bias indexing follows `[pre | post | res]` layout. When
    NUM_SINKHORN_ITERS > 0, the res branch reshapes its `(BLOCK_M, BLOCK_N)`
    tile to `(BLOCK_M, n, n)` and runs log-domain Sinkhorn-Knopp inline before
    the store; this requires `BLOCK_N == n_squared` (enforced by the wrapper).

    Grid structure:
    - The grid is organized per-stream so each program processes exactly one stream
    - pid_n maps to: [0, n_blocks_pre) = pre, [n_blocks_pre, n_blocks_pre+post) = post, rest = res
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    # int64: rm is the row/token index; rm * stride_xm (= hc_mult*dim) overflows
    # int32 when num_tokens * stride_xm >= 2**31 (e.g. dim=4096,hc=4 -> >=131072
    # tokens), causing OOB memory access on long-sequence prefill.
    rm = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)

    n_blocks_pre = tl.cdiv(n, BLOCK_N)
    n_blocks_post = n_blocks_pre

    # Determine stream type from pid_n, each program processes exactly one stream
    is_pre_program = pid_n < n_blocks_pre
    is_post_program = (pid_n >= n_blocks_pre) & (pid_n < n_blocks_pre + n_blocks_post)
    is_res_program = ~is_pre_program & ~is_post_program
    is_post_i32 = is_post_program.to(tl.int32)
    is_res_i32 = is_res_program.to(tl.int32)

    stream_offset = is_post_i32 * n_blocks_pre + is_res_i32 * (
        n_blocks_pre + n_blocks_post
    )
    local_pid_n = pid_n - stream_offset

    rn_local = local_pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    n_out = n + (n_squared - n) * is_res_i32

    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    acc_sq = tl.zeros([BLOCK_M], dtype=tl.float32)

    # Compute phi column offset in unified tensor layout: [pre: 0..n-1, post: n..2n-1, res: 2n..2n+n_res-1]
    # phi/bias indexing keeps the original [pre | post | res] layout
    phi_col_start = tl.where(is_pre_program, 0, tl.where(is_post_program, n, 2 * n))
    rn_global = rn_local + phi_col_start

    # Unified phi tensor - strides are the same for all streams
    for k in range(0, K, BLOCK_K):
        rk = k + tl.arange(0, BLOCK_K)

        x_tile = tl.load(
            x_ptr + rm[:, None] * stride_xm + rk[None, :] * stride_xk,
            mask=(rm[:, None] < M) & (rk[None, :] < K),
            other=0.0,
        )

        phi_col_offset = phi_col_start + rn_local
        phi_tile = tl.load(
            phi_ptr
            + rk[:, None] * stride_phi_k
            + phi_col_offset[None, :] * stride_phi_n,
            mask=(rk[:, None] < K) & (rn_local[None, :] < n_out),
            other=0.0,
        ).to(x_ptr.dtype.element_ty)

        acc = tl.dot(x_tile, phi_tile, acc=acc)
        x_tile_f32 = x_tile.to(tl.float32)
        acc_sq += tl.sum(x_tile_f32 * x_tile_f32, axis=1)

    rms = tl.sqrt(acc_sq / K + eps)
    rsigma = 1.0 / rms

    bias = tl.load(bias_ptr + rn_global, mask=rn_global < N, other=0.0).to(tl.float32)
    if ALPHAS_ARE_POINTER:
        alpha_val = tl.load(alpha_ptr + is_post_i32 + is_res_i32 * 2).to(tl.float32)
    else:
        alpha_val = tl.where(
            is_pre_program, alpha_pre, tl.where(is_post_program, alpha_post, alpha_res)
        )

    out = rsigma[:, None] * alpha_val * acc + bias[None, :]

    if is_pre_program:
        pre_mix = tl.sigmoid(out) + hc_pre_eps  # (BLOCK_M, BLOCK_N)
        # Run the apply step inline via a 3D-broadcast reduction
        i_n = tl.arange(0, N_POW2)
        pre_mix_2d = tl.sum(
            tl.where(
                rn_local[None, None, :] == i_n[None, :, None],
                pre_mix[:, None, :],
                0.0,
            ),
            axis=2,
        )  # (BLOCK_M, N_POW2)
        for c0 in range(0, C, BLOCK_C):
            rc = c0 + tl.arange(0, BLOCK_C)
            _mhc_apply_pre_mix_tile(
                x_ptr,
                layer_input_ptr,
                pre_mix_2d,
                rm,
                rc,
                i_n,
                M,
                C,
                n,
                stride_xm,
                stride_xk,
                stride_li_m,
                stride_li_c,
            )
    else:
        # Post or Res branch.
        if is_post_program:
            out_activated = tl.sigmoid(out) * hc_post_mult_value
            out_col_start = 0
        else:
            # Res branch: log-domain Sinkhorn-Knopp on (BLOCK_M, n, n) sub-tile,
            # or raw logits when NUM_SINKHORN_ITERS == 0. Requires BLOCK_N == n_squared.
            if NUM_SINKHORN_ITERS > 0:
                LOG2_E: tl.constexpr = 1.4426950408889634

                log2_A = tl.reshape(out, (BLOCK_M, n, n)) * LOG2_E

                log2_u = tl.zeros((BLOCK_M, n), dtype=tl.float32)
                log2_v = tl.zeros((BLOCK_M, n), dtype=tl.float32)

                for _ in range(NUM_SINKHORN_ITERS):
                    scaled_row = log2_A + log2_v[:, None, :]
                    row_max = tl.max(scaled_row, axis=2)
                    exp_shifted = tl.exp2(scaled_row - row_max[:, :, None])
                    row_sum_exp = tl.sum(exp_shifted, axis=2)
                    log2_row_sums = row_max + tl.log2(row_sum_exp)
                    log2_u = -log2_row_sums

                    scaled_col = log2_A + log2_u[:, :, None]
                    col_max = tl.max(scaled_col, axis=1)
                    exp_shifted = tl.exp2(scaled_col - col_max[:, None, :])
                    col_sum_exp = tl.sum(exp_shifted, axis=1)
                    log2_col_sums = col_max + tl.log2(col_sum_exp)
                    log2_v = -log2_col_sums

                log2_P = log2_A + log2_u[:, :, None] + log2_v[:, None, :]
                P = tl.exp2(log2_P)
                out_activated = tl.reshape(P, (BLOCK_M, n_squared))
            else:
                out_activated = out
            out_col_start = n
        out_col_offset = out_col_start + rn_local
        tl.store(
            out_ptr
            + rm[:, None] * stride_out_m
            + out_col_offset[None, :] * stride_out_n,
            out_activated,
            mask=(rm[:, None] < M) & (rn_local[None, :] < n_out),
        )


_mhc_fused_split_kernel_repr = make_kernel_repr(
    "_mhc_fused_split_kernel",
    [
        "n",
        "n_squared",
        "BLOCK_M",
        "BLOCK_K",
        "N_TOTAL_POW2",
        "SPLITK_BLOCK_SIZE",
        "FP32_PHI",
    ],
)


@triton.jit(repr=_mhc_fused_split_kernel_repr)
def _mhc_fused_split_kernel(
    x_ptr,
    phi_ptr,  # Unified phi: (K, n + n + n_squared)
    acc_ptr,  # Single unified output: (NUM_KSPLIT, M, n + n + n_squared)
    acc_sq_ptr,
    M: tl.constexpr,  # Row count, or None to read it from num_rows
    K: tl.constexpr,
    N: tl.constexpr,  # = 2*n + n_squared (logical width of unified phi)
    n: tl.constexpr,
    n_squared: tl.constexpr,
    stride_xm,
    stride_xk,
    stride_phi_k,  # Stride for K dimension
    stride_phi_n,  # Stride for N dimension (total_cols)
    stride_acc_k,  # Stride for NUM_KSPLIT dimension
    stride_acc_m,  # Stride for M dimension
    stride_acc_n,  # Stride for N dimension (total_cols)
    stride_acc_sq_k,
    stride_acc_sq_m,
    BLOCK_M: tl.constexpr,
    N_TOTAL_POW2: tl.constexpr,  # = next_pow2(N), full N-tile per program
    BLOCK_K: tl.constexpr,
    SPLITK_BLOCK_SIZE: tl.constexpr,
    FP32_PHI: tl.constexpr = False,
    num_rows=None,
):
    """
    Split-K kernel for mHC - computes partial results for equations 14-15.

    Each program owns the *full* (BLOCK_M, N_TOTAL_POW2) tile for one
    `(pid_m, pid_k)` pair: load each x-tile once, dot it against the unified
    phi covering all 3 streams in a single MFMA, and write the entire output
    row in one store. Compared to the old per-stream layout this drops the 3x
    redundant x re-read and lifts MFMA utilization (the pre/post partial
    columns are now subsumed by the same dot as the res columns).

    Writes all streams to unified contiguous tensor: (NUM_KSPLIT, M, N_total)
    Memory layout: [pre_0..pre_{n-1}, post_0..post_{n-1}, res_0..res_{n_squared-1}]

    Grid structure: (M_blocks, NUM_KSPLIT).

    ``FP32_PHI`` keeps fp32 ``phi`` in fp32 and does not round it to x's dtype.
    ``num_rows`` is a run-time row count: a new one does not compile again.
    """
    if num_rows is None:
        rows: tl.constexpr = M
    else:
        rows = num_rows

    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)

    rm = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    rn = tl.arange(0, N_TOTAL_POW2)

    split_k_start = pid_k * SPLITK_BLOCK_SIZE
    split_k_end = tl.minimum(split_k_start + SPLITK_BLOCK_SIZE, K)

    if split_k_start >= K:
        return

    acc = tl.zeros([BLOCK_M, N_TOTAL_POW2], dtype=tl.float32)
    acc_sq = tl.zeros([BLOCK_M], dtype=tl.float32)

    k_span = split_k_end - split_k_start
    num_k_iter = tl.cdiv(k_span, BLOCK_K)

    for k_idx in range(num_k_iter):
        k = split_k_start + k_idx * BLOCK_K
        rk = k + tl.arange(0, BLOCK_K)

        x_tile = tl.load(
            x_ptr + rm[:, None] * stride_xm + rk[None, :] * stride_xk,
            mask=(rm[:, None] < rows) & (rk[None, :] < split_k_end),
            other=0.0,
        )
        phi_tile = tl.load(
            phi_ptr + rk[:, None] * stride_phi_k + rn[None, :] * stride_phi_n,
            mask=(rk[:, None] < split_k_end) & (rn[None, :] < N),
            other=0.0,
        )

        if FP32_PHI:
            acc = tl.dot(
                x_tile.to(tl.float32), phi_tile, acc=acc, input_precision="ieee"
            )
        else:
            acc = tl.dot(x_tile, phi_tile.to(x_ptr.dtype.element_ty), acc=acc)
        x_tile_f32 = x_tile.to(tl.float32)
        acc_sq += tl.sum(x_tile_f32 * x_tile_f32, axis=1)

    tl.store(
        acc_ptr
        + pid_k * stride_acc_k
        + rm[:, None] * stride_acc_m
        + rn[None, :] * stride_acc_n,
        acc,
        mask=(rm[:, None] < rows) & (rn[None, :] < N),
    )
    tl.store(
        acc_sq_ptr + pid_k * stride_acc_sq_k + rm * stride_acc_sq_m,
        acc_sq,
        mask=rm < rows,
    )


@triton.jit
def _mhc_reduce_apply_res_block(
    acc_res,  # (BLOCK_M, N_POW2_RES) fp32, already reduced over ks
    rsigma,  # (BLOCK_M,) fp32
    rm,
    rn_res_local,
    rn_res_global,
    alpha_res,
    bias_ptr,
    out_ptr,
    M,
    n: tl.constexpr,
    n_squared: tl.constexpr,
    N_POW2_RES: tl.constexpr,
    stride_out_m,
    stride_out_n,
    BLOCK_M: tl.constexpr,
    NUM_SINKHORN_ITERS: tl.constexpr,
):
    """Compute h_res = rsigma * alpha_res * acc_res + bias_res, optionally run
    log-domain Sinkhorn-Knopp, and store to ``out[:, n:n+n_squared]``.

    Shared between the merged-CTA path (`RES_PID_C == 0`, fused with post on the
    same `for-ks` loop) and the split-CTA path (`RES_PID_C != 0`).
    """
    bias_res = tl.load(
        bias_ptr + rn_res_global,
        mask=rn_res_local < n_squared,
        other=0.0,
    ).to(tl.float32)
    h_res = rsigma[:, None] * alpha_res * acc_res + bias_res[None, :]

    if NUM_SINKHORN_ITERS > 0:
        LOG2_E: tl.constexpr = 1.4426950408889634

        log2_A = tl.reshape(h_res, (BLOCK_M, n, n)) * LOG2_E
        log2_u = tl.zeros((BLOCK_M, n), dtype=tl.float32)
        log2_v = tl.zeros((BLOCK_M, n), dtype=tl.float32)

        for _ in range(NUM_SINKHORN_ITERS):
            scaled_row = log2_A + log2_v[:, None, :]
            row_max = tl.max(scaled_row, axis=2)
            exp_shifted = tl.exp2(scaled_row - row_max[:, :, None])
            row_sum_exp = tl.sum(exp_shifted, axis=2)
            log2_row_sums = row_max + tl.log2(row_sum_exp)
            log2_u = -log2_row_sums

            scaled_col = log2_A + log2_u[:, :, None]
            col_max = tl.max(scaled_col, axis=1)
            exp_shifted = tl.exp2(scaled_col - col_max[:, None, :])
            col_sum_exp = tl.sum(exp_shifted, axis=1)
            log2_col_sums = col_max + tl.log2(col_sum_exp)
            log2_v = -log2_col_sums

        log2_P = log2_A + log2_u[:, :, None] + log2_v[:, None, :]
        P = tl.exp2(log2_P)
        out_res = tl.reshape(P, (BLOCK_M, n_squared))
    else:
        out_res = h_res

    tl.store(
        out_ptr
        + rm[:, None] * stride_out_m
        + (n + rn_res_local[None, :]) * stride_out_n,
        out_res,
        mask=(rm[:, None] < M) & (rn_res_local[None, :] < n_squared),
    )


@triton.jit
def _mhc_save_projection(
    acc_ptr,
    pre_mix_2d,  # (BLOCK_M, N_POW2) fp32
    rsigma,  # (BLOCK_M,) fp32
    rm,
    pre_ptr,
    mixes_ptr,
    rsigma_ptr,
    M,
    n: tl.constexpr,
    n_squared: tl.constexpr,
    stride_acc_k,
    stride_acc_m,
    stride_acc_n,
    BLOCK_M: tl.constexpr,
    N_POW2: tl.constexpr,
    N_TOTAL_POW2: tl.constexpr,
    ACTUAL_KSPLIT: tl.constexpr,
):
    """Store what the backward needs: the pre-mix, rsigma and rsigma * acc."""
    N: tl.constexpr = 2 * n + n_squared
    m_mask = rm < M
    rn_pre = tl.arange(0, N_POW2)
    tl.store(
        pre_ptr + rm[:, None] * n + rn_pre[None, :],
        pre_mix_2d,
        mask=m_mask[:, None] & (rn_pre[None, :] < n),
    )
    tl.store(rsigma_ptr + rm, rsigma, mask=m_mask)

    rn = tl.arange(0, N_TOTAL_POW2)
    mask = m_mask[:, None] & (rn[None, :] < N)
    acc = tl.zeros([BLOCK_M, N_TOTAL_POW2], dtype=tl.float32)
    for ks in range(ACTUAL_KSPLIT):
        acc += tl.load(
            acc_ptr
            + ks * stride_acc_k
            + rm[:, None] * stride_acc_m
            + rn[None, :] * stride_acc_n,
            mask=mask,
            other=0.0,
        )
    tl.store(
        mixes_ptr + rm[:, None] * N + rn[None, :], acc * rsigma[:, None], mask=mask
    )


_mhc_reduce_apply_kernel_repr = make_kernel_repr(
    "_mhc_reduce_apply_kernel",
    [
        "n",
        "n_squared",
        "C",
        "BLOCK_M",
        "BLOCK_C",
        "N_POW2",
        "N_POW2_RES",
        "ACTUAL_KSPLIT",
        "NUM_SINKHORN_ITERS",
        "RES_PID_C",
        "ALPHAS_ARE_POINTER",
        "SAVE_PROJECTION",
        "EXTERNAL_PRE_MIX",
        "HAS_OUTPUTS",
    ],
)


@triton.jit(repr=_mhc_reduce_apply_kernel_repr)
def _mhc_reduce_apply_kernel(
    acc_ptr,  # Unified split-K partials: (NUM_KSPLIT, M, n + n + n_squared), layout [pre | post | res]
    acc_sq_ptr,  # Sum-of-squares partials: (NUM_KSPLIT, M)
    alpha_pre,
    alpha_post,
    alpha_res,
    alpha_ptr,
    bias_ptr,  # (n + n + n_squared,) fp32
    x_ptr,  # (M, n*C)
    out_ptr,  # Unified output: (M, n + n_squared), layout [post | res]
    layer_input_ptr,  # (M, C) in x.dtype
    M,
    K: tl.constexpr,
    n: tl.constexpr,
    n_squared: tl.constexpr,
    C: tl.constexpr,
    eps: tl.constexpr,
    hc_pre_eps: tl.constexpr,
    hc_post_mult_value: tl.constexpr,
    stride_acc_k,
    stride_acc_m,
    stride_acc_n,
    stride_acc_sq_k,
    stride_acc_sq_m,
    stride_xm,
    stride_xk,
    stride_out_m,
    stride_out_n,
    stride_li_m,
    stride_li_c,
    BLOCK_M: tl.constexpr,
    BLOCK_C: tl.constexpr,
    N_POW2: tl.constexpr,
    N_POW2_RES: tl.constexpr,
    ACTUAL_KSPLIT: tl.constexpr,
    NUM_SINKHORN_ITERS: tl.constexpr,
    RES_PID_C: tl.constexpr,
    ALPHAS_ARE_POINTER: tl.constexpr,
    SAVE_PROJECTION: tl.constexpr = False,
    EXTERNAL_PRE_MIX: tl.constexpr = False,
    HAS_OUTPUTS: tl.constexpr = True,
    N_TOTAL_POW2: tl.constexpr = None,  # SAVE_PROJECTION: = next_pow2(N)
    pre_mix_ptr=None,  # EXTERNAL_PRE_MIX: (M, n) fp32
    pre_ptr=None,  # SAVE_PROJECTION: (M, n) fp32, written: the pre-mix of x
    mixes_ptr=None,  # SAVE_PROJECTION: (M, n + n + n_squared) fp32, written: rsigma * acc
    rsigma_ptr=None,  # SAVE_PROJECTION: (M,) fp32, written
):
    """
    Reduce-and-apply kernel for the split-K mHC pipeline (Eq 15-19 + apply).

    Grid: ``(cdiv(M, BLOCK_M), cdiv(C, BLOCK_C))``.

    Each program reads its M-slice of split-K partials once and computes:

    - All pids: pre stream (RMS + bias + alpha + sigmoid + hc_pre_eps) and
      the apply step ``layer_input[m, c] = sum_i pre_mix[m, i] * x[m, i*C + c]``
      restricted to this pid's BLOCK_C slice of the hidden dimension.
    - ``pid_c == 0``: post stream (``hc_post_mult_value * sigmoid``), writes to
      ``out[:, :n]``.
    - ``pid_c == RES_PID_C``: res stream (in-kernel log-domain Sinkhorn-Knopp
      when ``NUM_SINKHORN_ITERS > 0``, else raw logits), writes to
      ``out[:, n:n+n_squared]``.

    Sinkhorn requires ``n_squared is`` a power of two; the wrapper enforces
     this when ``NUM_SINKHORN_ITERS > 0``.

    Training modes, all off by default:

    - ``SAVE_PROJECTION``: ``pid_c == 0`` also stores what the backward needs.
    - ``EXTERNAL_PRE_MIX``: the apply step uses ``pre_mix_ptr``, not the pre
      stream of this x.
    - ``HAS_OUTPUTS = False``: only the saved projection is written, with a
      grid of one C-tile.
    """
    pid_m = tl.program_id(0)
    pid_c = tl.program_id(1)
    if ALPHAS_ARE_POINTER:
        alpha_pre_val = tl.load(alpha_ptr)
        alpha_post_val = tl.load(alpha_ptr + 1)
        alpha_res_val = tl.load(alpha_ptr + 2)
    else:
        alpha_pre_val = alpha_pre
        alpha_post_val = alpha_post
        alpha_res_val = alpha_res

    rm = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    rc = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    rn_pre = tl.arange(0, N_POW2)

    # --- 1) Reduce split-K partials: PRE columns + acc_sq ---
    acc_pre = tl.zeros([BLOCK_M, N_POW2], dtype=tl.float32)
    acc_sq = tl.zeros([BLOCK_M], dtype=tl.float32)
    for ks in range(ACTUAL_KSPLIT):
        acc_pre += tl.load(
            acc_ptr
            + ks * stride_acc_k
            + rm[:, None] * stride_acc_m
            + rn_pre[None, :] * stride_acc_n,
            mask=(rm[:, None] < M) & (rn_pre[None, :] < n),
            other=0.0,
        )
        acc_sq += tl.load(
            acc_sq_ptr + ks * stride_acc_sq_k + rm * stride_acc_sq_m,
            mask=rm < M,
            other=0.0,
        )

    # --- 2) RMS normalization (Eq 15) ---
    rms = tl.sqrt(acc_sq / K + eps)
    rsigma = 1.0 / rms

    # --- 3) Pre stream: bias + alpha + sigmoid + hc_pre_eps (Eq 16-17) ---
    bias_pre = tl.load(bias_ptr + rn_pre, mask=rn_pre < n, other=0.0).to(tl.float32)
    h_pre = rsigma[:, None] * alpha_pre_val * acc_pre + bias_pre[None, :]
    pre_mix_2d = tl.sigmoid(h_pre) + hc_pre_eps

    if SAVE_PROJECTION:  # noqa: SIM102
        if pid_c == 0:
            _mhc_save_projection(
                acc_ptr,
                pre_mix_2d,
                rsigma,
                rm,
                pre_ptr,
                mixes_ptr,
                rsigma_ptr,
                M,
                n,
                n_squared,
                stride_acc_k,
                stride_acc_m,
                stride_acc_n,
                BLOCK_M,
                N_POW2,
                N_TOTAL_POW2,
                ACTUAL_KSPLIT,
            )
    if EXTERNAL_PRE_MIX:
        pre_mix_2d = tl.load(
            pre_mix_ptr + rm[:, None] * n + rn_pre[None, :],
            mask=(rm[:, None] < M) & (rn_pre[None, :] < n),
            other=0.0,
        )

    # --- 4) Apply step for this pid's BLOCK_C slice ---
    if HAS_OUTPUTS:
        _mhc_apply_pre_mix_tile(
            x_ptr,
            layer_input_ptr,
            pre_mix_2d,
            rm,
            rc,
            rn_pre,
            M,
            C,
            n,
            stride_xm,
            stride_xk,
            stride_li_m,
            stride_li_c,
        )

    # --- 5) Post stream on pid_c == 0; Res stream on pid_c == RES_PID_C ---
    # Two compile-time layouts:
    #   RES_PID_C == 0 (single C-tile, shared CTA): one for-ks loop loads both
    #     post and res partials, then post and res are computed back-to-back.
    #   RES_PID_C != 0 (multi C-tile, separate CTAs): each CTA runs its own
    #     for-ks loop. The res body is factored into _mhc_reduce_apply_res_block
    #     to avoid duplication with the shared-CTA branch.
    if not HAS_OUTPUTS:
        pass
    elif RES_PID_C == 0:
        if pid_c == 0:
            rn_post_local = tl.arange(0, N_POW2)
            rn_post_global = n + rn_post_local
            rn_res_local = tl.arange(0, N_POW2_RES)
            rn_res_global = 2 * n + rn_res_local

            acc_post = tl.zeros([BLOCK_M, N_POW2], dtype=tl.float32)
            acc_res = tl.zeros([BLOCK_M, N_POW2_RES], dtype=tl.float32)
            for ks in range(ACTUAL_KSPLIT):
                acc_post += tl.load(
                    acc_ptr
                    + ks * stride_acc_k
                    + rm[:, None] * stride_acc_m
                    + rn_post_global[None, :] * stride_acc_n,
                    mask=(rm[:, None] < M) & (rn_post_local[None, :] < n),
                    other=0.0,
                )
                acc_res += tl.load(
                    acc_ptr
                    + ks * stride_acc_k
                    + rm[:, None] * stride_acc_m
                    + rn_res_global[None, :] * stride_acc_n,
                    mask=(rm[:, None] < M) & (rn_res_local[None, :] < n_squared),
                    other=0.0,
                )

            bias_post = tl.load(
                bias_ptr + rn_post_global,
                mask=rn_post_local < n,
                other=0.0,
            ).to(tl.float32)
            h_post = rsigma[:, None] * alpha_post_val * acc_post + bias_post[None, :]
            out_post = tl.sigmoid(h_post) * hc_post_mult_value
            tl.store(
                out_ptr
                + rm[:, None] * stride_out_m
                + rn_post_local[None, :] * stride_out_n,
                out_post,
                mask=(rm[:, None] < M) & (rn_post_local[None, :] < n),
            )

            _mhc_reduce_apply_res_block(
                acc_res,
                rsigma,
                rm,
                rn_res_local,
                rn_res_global,
                alpha_res_val,
                bias_ptr,
                out_ptr,
                M,
                n,
                n_squared,
                N_POW2_RES,
                stride_out_m,
                stride_out_n,
                BLOCK_M,
                NUM_SINKHORN_ITERS,
            )
    else:
        if pid_c == 0:
            rn_post_local = tl.arange(0, N_POW2)
            rn_post_global = n + rn_post_local
            acc_post = tl.zeros([BLOCK_M, N_POW2], dtype=tl.float32)
            for ks in range(ACTUAL_KSPLIT):
                acc_post += tl.load(
                    acc_ptr
                    + ks * stride_acc_k
                    + rm[:, None] * stride_acc_m
                    + rn_post_global[None, :] * stride_acc_n,
                    mask=(rm[:, None] < M) & (rn_post_local[None, :] < n),
                    other=0.0,
                )
            bias_post = tl.load(
                bias_ptr + rn_post_global,
                mask=rn_post_local < n,
                other=0.0,
            ).to(tl.float32)
            h_post = rsigma[:, None] * alpha_post_val * acc_post + bias_post[None, :]
            out_post = tl.sigmoid(h_post) * hc_post_mult_value
            tl.store(
                out_ptr
                + rm[:, None] * stride_out_m
                + rn_post_local[None, :] * stride_out_n,
                out_post,
                mask=(rm[:, None] < M) & (rn_post_local[None, :] < n),
            )

        if pid_c == RES_PID_C:
            rn_res_local = tl.arange(0, N_POW2_RES)
            rn_res_global = 2 * n + rn_res_local
            acc_res = tl.zeros([BLOCK_M, N_POW2_RES], dtype=tl.float32)
            for ks in range(ACTUAL_KSPLIT):
                acc_res += tl.load(
                    acc_ptr
                    + ks * stride_acc_k
                    + rm[:, None] * stride_acc_m
                    + rn_res_global[None, :] * stride_acc_n,
                    mask=(rm[:, None] < M) & (rn_res_local[None, :] < n_squared),
                    other=0.0,
                )
            _mhc_reduce_apply_res_block(
                acc_res,
                rsigma,
                rm,
                rn_res_local,
                rn_res_global,
                alpha_res_val,
                bias_ptr,
                out_ptr,
                M,
                n,
                n_squared,
                N_POW2_RES,
                stride_out_m,
                stride_out_n,
                BLOCK_M,
                NUM_SINKHORN_ITERS,
            )


_mhc_post_kernel_repr = make_kernel_repr(
    "_mhc_post_kernel",
    [
        "n",
        "BLOCK_M",
        "BLOCK_C",
    ],
)


@triton.jit(repr=_mhc_post_kernel_repr)
def _mhc_post_kernel(
    out_ptr,  # (M, n, C)  bf16 / fp16
    x_ptr,  # (M, C)     bf16 / fp16  (layer_input from mhc())
    residual_ptr,  # (M, n, C)  bf16 / fp16
    post_mix_ptr,  # (M, n)     fp32  (mhc()'s h_post)
    comb_mix_ptr,  # (M, n, n)  fp32  [src, dst]  (mhc()'s h_res)
    M,
    C,
    stride_x_m,
    stride_x_c,
    stride_res_m,
    stride_res_n,
    stride_res_c,
    stride_out_m,
    stride_out_n,
    stride_out_c,
    stride_post_m,
    stride_post_n,
    stride_comb_m,
    stride_comb_src,
    stride_comb_dst,
    n: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Fused mhc_post kernel: compute one M-tile across all `n` output
    streams and the full hidden dim.

        out[m, j, c] = post_mix[m, j] * x[m, c]
                     + sum_h comb_mix[m, h, j] * residual[m, h, c]

    Grid: ``(cdiv(M, BLOCK_M),)``. Each program loads ``post_mix``
    (BLOCK_M, n) and ``comb_mix`` (BLOCK_M, n, n) once and reuses them
    across the persistent loop over ``BLOCK_C``-sized C-tiles. The
    ``n``-source-head contraction inside each C-tile is unrolled via
    ``tl.static_range``: each iteration loads a 2-D ``residual`` slice and
    a 1-D ``comb_mix`` row and accumulates ``comb_h * res_h`` into
    ``out_tile``. This avoids materializing a (BLOCK_M, n, n, BLOCK_C)
    outer-product intermediate. Requires ``n`` to be a power of 2 so
    ``tl.arange(0, n)`` compiles.
    """
    pid_m = tl.program_id(0)

    rm = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    i_n = tl.arange(0, n)

    m_mask = rm < M

    post_mix_tile = tl.load(
        post_mix_ptr + rm[:, None] * stride_post_m + i_n[None, :] * stride_post_n,
        mask=m_mask[:, None],
        other=0.0,
    )

    # Pre-load each row of the per-token (n_src, n_dst) comb_mix matrix into
    # a tuple of 2-D tiles. Each ``comb_rows[h]`` has shape (BLOCK_M, n_dst)
    # and lives in registers across the C-loop, eliminating per-C-tile
    # reloads of the small per-token coefficients.
    comb_rows = ()
    for h in tl.static_range(n):
        comb_rows = comb_rows + (
            tl.load(
                comb_mix_ptr
                + rm[:, None] * stride_comb_m
                + h * stride_comb_src
                + i_n[None, :] * stride_comb_dst,
                mask=m_mask[:, None],
                other=0.0,
            ),
        )

    for c_start in range(0, C, BLOCK_C):
        rc = c_start + tl.arange(0, BLOCK_C)
        c_mask = rc < C

        # ``x`` and ``residual`` are bf16 / fp16 in production. Keeping them
        # in their native dtype halves on-chip footprint vs an upfront fp32
        # promotion; mixed-dtype multiply with fp32 ``post_mix`` / ``comb``
        # is auto-promoted by Triton with an fp32 accumulator.
        x_tile = tl.load(
            x_ptr + rm[:, None] * stride_x_m + rc[None, :] * stride_x_c,
            mask=m_mask[:, None] & c_mask[None, :],
            other=0.0,
            cache_modifier=".cg",
        )

        out_tile = post_mix_tile[:, :, None] * x_tile[:, None, :].to(tl.float32)

        for h in tl.static_range(n):
            res_h = tl.load(
                residual_ptr
                + rm[:, None] * stride_res_m
                + h * stride_res_n
                + rc[None, :] * stride_res_c,
                mask=m_mask[:, None] & c_mask[None, :],
                other=0.0,
                cache_modifier=".cg",
            )
            comb_h = comb_rows[h]  # (BLOCK_M, n_dst), pre-loaded 2-D tile
            out_tile += comb_h[:, :, None] * res_h[:, None, :].to(tl.float32)

        tl.store(
            out_ptr
            + rm[:, None, None] * stride_out_m
            + i_n[None, :, None] * stride_out_n
            + rc[None, None, :] * stride_out_c,
            out_tile.to(out_ptr.dtype.element_ty),
            mask=m_mask[:, None, None] & c_mask[None, None, :],
            cache_modifier=".cs",
        )


_mhc_post_pre_split_kernel_repr = make_kernel_repr(
    "_mhc_post_pre_split_kernel",
    [
        "n",
        "C",
        "stride_phi_k",
        "stride_phi_n",
        "BLOCK_M",
        "BLOCK_C",
        "N_TOTAL_POW2",
    ],
)


@triton.jit(repr=_mhc_post_pre_split_kernel_repr)
def _mhc_post_pre_split_kernel(
    # mhc_post inputs
    layer_input_ptr,  # (M, C)        x.dtype  - attn/ffn output
    residual_in_ptr,  # (M, n, C)     x.dtype  - prev-layer multi-stream residual
    post_mix_ptr,  # (M, n)        fp32     - h_post from preceding mhc_pre
    comb_mix_ptr,  # (M, n, n)     fp32     - h_res from preceding mhc_pre
    # mhc_post output (also the next mhc_pre's flattened x input)
    residual_out_ptr,  # (M, n, C)     x.dtype  - new residual; consumed by next layer's hc_post
    # next mhc_pre's split-K partials
    phi_ptr,  # (n*C, N=2n+n^2) x.dtype  - projection matrix, cols [pre|post|res]
    acc_ptr,  # (NUM_KSPLIT=cdiv(C, BLOCK_C), M, N) fp32 - GEMM partials
    acc_sq_ptr,  # (NUM_KSPLIT, M) fp32 - sum-of-squares partials
    M,
    N: tl.constexpr,  # = 2*n + n_squared
    n: tl.constexpr,
    C: tl.constexpr,
    stride_x_m,
    stride_x_c,
    stride_resin_m,
    stride_resin_n,
    stride_resin_c,
    stride_post_m,
    stride_post_n,
    stride_comb_m,
    stride_comb_src,
    stride_comb_dst,
    stride_resout_m,
    stride_resout_n,
    stride_resout_c,
    stride_phi_k: tl.constexpr,
    stride_phi_n: tl.constexpr,
    stride_acc_k,
    stride_acc_m,
    stride_acc_n,
    stride_acc_sq_k,
    stride_acc_sq_m,
    BLOCK_M: tl.constexpr,
    BLOCK_C: tl.constexpr,
    N_TOTAL_POW2: tl.constexpr,
):
    """Fused mhc_post + (next) mhc_pre split-K kernel.

    Per (M-tile, C-tile) -- n streams unrolled via tl.static_range -- this CTA:
      1. Computes the new mHC residual stream (mhc_post step):
             residual_out[m, j, c] = post_mix[m, j] * layer_input[m, c]
                                   + sum_h comb_mix[m, h, j] * residual_in[m, h, c]
      2. With that residual tile still live in registers, contributes the next
         mhc_pre's split-K GEMM partials over the same C-tile, treating the
         residual as the next pre's flattened x = (M, n*C):
             acc[pid_c, m, :N]    += sum_j x_j(:, c_block:+BLOCK_C)
                                          @ phi[j*C+c_block:+BLOCK_C, :N]
             acc_sq[pid_c, m]     += sum_j ||x_j(:, c_block:+BLOCK_C)||^2
         where ``x_j`` is the j-th stream of residual_out (= the "h" index of
         the flattened pre input ``x[m, h*C+c]``).

    The C-tile axis IS the pre's split-K axis: each CTA owns one of
    ``cdiv(C, BLOCK_C)`` non-overlapping K-splits of the next-pre GEMM. The
    remaining apply / RMS / Sinkhorn work is finished by a separate launch
    of ``_mhc_reduce_apply_kernel``, which re-reads ``residual_out`` as its
    ``x`` operand for the apply-pre step.

    The post output (``residual_out``) is still written to HBM because the
    next layer's ``hc_post`` consumes it as its own ``residual_in``. The
    HBM saving vs the unfused chain comes from not re-reading it as the
    next-pre's GEMM operand.

    Grid: ``(cdiv(M, BLOCK_M), cdiv(C, BLOCK_C))``.
    """
    pid_m = tl.program_id(0)
    pid_c = tl.program_id(1)

    rm = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    rc = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    rn = tl.arange(0, N_TOTAL_POW2)
    i_n = tl.arange(0, n)

    m_mask = rm < M
    c_mask = rc < C

    out_dtype = residual_out_ptr.dtype.element_ty

    # --- 1) Load small post-step operands once. ---
    post_mix_tile = tl.load(
        post_mix_ptr + rm[:, None] * stride_post_m + i_n[None, :] * stride_post_n,
        mask=m_mask[:, None],
        other=0.0,
    )  # (BLOCK_M, n) fp32

    # comb_mix as a single (BLOCK_M, n_src, n_dst) 3D tile.
    comb_3d = tl.load(
        comb_mix_ptr
        + rm[:, None, None] * stride_comb_m
        + i_n[None, :, None] * stride_comb_src
        + i_n[None, None, :] * stride_comb_dst,
        mask=m_mask[:, None, None],
        other=0.0,
    )  # (BLOCK_M, n_src, n_dst) fp32

    x_tile = tl.load(
        layer_input_ptr + rm[:, None] * stride_x_m + rc[None, :] * stride_x_c,
        mask=m_mask[:, None] & c_mask[None, :],
        other=0.0,
        cache_modifier=".cg",
    )  # (BLOCK_M, BLOCK_C) x.dtype

    # All n source streams of residual_in as one (BLOCK_M, n_src, BLOCK_C) tile.
    res_3d = tl.load(
        residual_in_ptr
        + rm[:, None, None] * stride_resin_m
        + i_n[None, :, None] * stride_resin_n
        + rc[None, None, :] * stride_resin_c,
        mask=m_mask[:, None, None] & c_mask[None, None, :],
        other=0.0,
        cache_modifier=".cg",
    )  # (BLOCK_M, n_src, BLOCK_C) x.dtype

    # --- 2) Post step: build (BLOCK_M, n_dst, BLOCK_C) residual_out via tl.sum.
    # Conceptually: out[m, j, c] = post[m, j] * x[m, c]
    #                            + sum_h_src comb[m, h_src, j] * res[m, h_src, c].
    # The 4D outer product `comb[:, :, :, None] * res[:, :, None, :]` of shape
    # (BLOCK_M, n_src, n_dst, BLOCK_C) is folded into tl.sum(axis=1); Triton
    # fuses the broadcast + sum into a register-resident reduction without
    # materializing the full 4D intermediate. Measured ~25-40% faster than the
    # manual static_range(n) per-h load+accumulate at M ∈ {1..256}, hc=4,
    # C=4096.
    out_tile = post_mix_tile[:, :, None] * x_tile[:, None, :].to(tl.float32)
    out_tile += tl.sum(
        comb_3d[:, :, :, None] * res_3d[:, :, None, :].to(tl.float32),
        axis=1,
    )

    # Store residual_out for next layer's hc_post (separate from the dot below).
    tl.store(
        residual_out_ptr
        + rm[:, None, None] * stride_resout_m
        + i_n[None, :, None] * stride_resout_n
        + rc[None, None, :] * stride_resout_c,
        out_tile.to(out_dtype),
        mask=m_mask[:, None, None] & c_mask[None, None, :],
        cache_modifier=".cs",
    )

    # --- 3) Next-pre split-K partial GEMM + sqrsum, sharing out_tile in registers. ---
    # Reshape (BLOCK_M, n, BLOCK_C) -> (BLOCK_M, n*BLOCK_C) as the next pre's
    # flattened x for this K-split. The matching phi rows are (n, BLOCK_C, N)
    # tiled at offsets ``h*C + c`` for h in [0, n), c in [c_block, c_block+BLOCK_C);
    # we 3D-load and reshape to (n*BLOCK_C, N_TOTAL_POW2) so a single tl.dot
    # handles all n streams' contribution to this K-split.
    out_flat = tl.reshape(out_tile, [BLOCK_M, n * BLOCK_C])
    out_flat_cast = out_flat.to(out_dtype)

    k_offset_2d = i_n[:, None] * C + rc[None, :]  # (n, BLOCK_C)
    phi_3d = tl.load(
        phi_ptr
        + k_offset_2d[:, :, None] * stride_phi_k
        + rn[None, None, :] * stride_phi_n,
        mask=c_mask[None, :, None] & (rn[None, None, :] < N),
        other=0.0,
    ).to(
        out_dtype
    )  # (n, BLOCK_C, N_TOTAL_POW2) phi.dtype
    phi_flat = tl.reshape(phi_3d, [n * BLOCK_C, N_TOTAL_POW2])

    acc_gemm = tl.dot(out_flat_cast, phi_flat)
    acc_sq = tl.sum(out_flat * out_flat, axis=1)

    # --- 4) Write split-K partials for the reduce-apply kernel. ---
    tl.store(
        acc_ptr
        + pid_c * stride_acc_k
        + rm[:, None] * stride_acc_m
        + rn[None, :] * stride_acc_n,
        acc_gemm,
        mask=m_mask[:, None] & (rn[None, :] < N),
    )
    tl.store(
        acc_sq_ptr + pid_c * stride_acc_sq_k + rm * stride_acc_sq_m,
        acc_sq,
        mask=m_mask,
    )


@triton.jit
def _mhc_post_pre_reduce_apply_res_block(
    acc_res,  # (BLOCK_M, N_POW2_RES) fp32, already reduced over ks
    rsigma,  # (BLOCK_M,) fp32
    rm,
    rn_res_local,
    rn_res_global,
    alpha_res,
    bias_ptr,
    h_res_ptr,
    M,
    n: tl.constexpr,
    n_squared: tl.constexpr,
    N_POW2_RES: tl.constexpr,
    stride_hr_m,
    stride_hr_n,
    BLOCK_M: tl.constexpr,
    NUM_SINKHORN_ITERS: tl.constexpr,
    ASYMMETRIC_EXP_DOMAIN: tl.constexpr,
    hc_sinkhorn_eps: tl.constexpr,
):
    """Compute h_res = rsigma * alpha_res * acc_res + bias_res, optionally run
    Sinkhorn-Knopp, and store to ``h_res_ptr`` (flattened (M, n²)).

    Called from the dedicated res-stream CTA in
    ``_mhc_post_pre_reduce_apply_kernel``.

    Sinkhorn variant selected by ``ASYMMETRIC_EXP_DOMAIN``:
      False (default) -> canonical log-domain Sinkhorn-Knopp: symmetric row/col
          normalization, no eps perturbation.
      True            -> HIP-compatible exp-domain Sinkhorn
          (``mhc_kernels.cu:493-507``): first iter is asymmetric
          (softmax(row) + eps, then div(col + eps)); remaining
          ``NUM_SINKHORN_ITERS - 1`` iters are symmetric div(row + eps) /
          div(col + eps). ``hc_sinkhorn_eps`` is unused when False.
    """
    bias_res = tl.load(
        bias_ptr + rn_res_global,
        mask=rn_res_local < n_squared,
        other=0.0,
    ).to(tl.float32)
    h_res = rsigma[:, None] * alpha_res * acc_res + bias_res[None, :]

    if NUM_SINKHORN_ITERS > 0:
        if ASYMMETRIC_EXP_DOMAIN:
            # Asymmetric first iter + (NUM_SINKHORN_ITERS - 1) symmetric iters,
            # mirroring HIP exactly.
            A = tl.reshape(h_res, (BLOCK_M, n, n))
            row_max = tl.max(A, axis=2)
            P = tl.exp(A - row_max[:, :, None])
            row_sum = tl.sum(P, axis=2)
            P = P / row_sum[:, :, None] + hc_sinkhorn_eps
            col_sum = tl.sum(P, axis=1)
            P = P / (col_sum[:, None, :] + hc_sinkhorn_eps)
            for _ in range(NUM_SINKHORN_ITERS - 1):
                row_sum = tl.sum(P, axis=2)
                P = P / (row_sum[:, :, None] + hc_sinkhorn_eps)
                col_sum = tl.sum(P, axis=1)
                P = P / (col_sum[:, None, :] + hc_sinkhorn_eps)
            out_res = tl.reshape(P, (BLOCK_M, n_squared))
        else:
            LOG2_E: tl.constexpr = 1.4426950408889634

            log2_A = tl.reshape(h_res, (BLOCK_M, n, n)) * LOG2_E
            log2_u = tl.zeros((BLOCK_M, n), dtype=tl.float32)
            log2_v = tl.zeros((BLOCK_M, n), dtype=tl.float32)

            for _ in range(NUM_SINKHORN_ITERS):
                scaled_row = log2_A + log2_v[:, None, :]
                row_max = tl.max(scaled_row, axis=2)
                exp_shifted = tl.exp2(scaled_row - row_max[:, :, None])
                row_sum_exp = tl.sum(exp_shifted, axis=2)
                log2_row_sums = row_max + tl.log2(row_sum_exp)
                log2_u = -log2_row_sums

                scaled_col = log2_A + log2_u[:, :, None]
                col_max = tl.max(scaled_col, axis=1)
                exp_shifted = tl.exp2(scaled_col - col_max[:, None, :])
                col_sum_exp = tl.sum(exp_shifted, axis=1)
                log2_col_sums = col_max + tl.log2(col_sum_exp)
                log2_v = -log2_col_sums

            log2_P = log2_A + log2_u[:, :, None] + log2_v[:, None, :]
            P = tl.exp2(log2_P)
            out_res = tl.reshape(P, (BLOCK_M, n_squared))
    else:
        out_res = h_res

    tl.store(
        h_res_ptr + rm[:, None] * stride_hr_m + rn_res_local[None, :] * stride_hr_n,
        out_res,
        mask=(rm[:, None] < M) & (rn_res_local[None, :] < n_squared),
    )


_mhc_post_pre_reduce_apply_kernel_repr = make_kernel_repr(
    "_mhc_post_pre_reduce_apply_kernel",
    [
        "n",
        "n_squared",
        "C",
        "BLOCK_M",
        "BLOCK_C",
        "N_POW2",
        "N_POW2_RES",
        "ACTUAL_KSPLIT",
        "KSPLIT_POW2",
        "BLOCK_M_POST_RES",
        "NUM_SINKHORN_ITERS",
        "ASYMMETRIC_EXP_DOMAIN",
    ],
)


@triton.jit(repr=_mhc_post_pre_reduce_apply_kernel_repr)
def _mhc_post_pre_reduce_apply_kernel(
    acc_ptr,  # Unified split-K partials: (NUM_KSPLIT, M, n + n + n_squared), layout [pre | post | res]
    acc_sq_ptr,  # Sum-of-squares partials: (NUM_KSPLIT, M)
    alpha_ptr,  # (3,) fp32 -- [alpha_pre, alpha_post, alpha_res]
    bias_ptr,  # (n + n + n_squared,) fp32
    x_ptr,  # (M, n*C)
    h_post_ptr,  # (M, n) -- written by the post CTA
    h_res_ptr,  # (M, n*n) -- written by the res CTA (flat n_squared view)
    layer_input_ptr,  # (M, C) in x.dtype
    M,
    K: tl.constexpr,
    n: tl.constexpr,
    n_squared: tl.constexpr,
    C: tl.constexpr,
    eps: tl.constexpr,
    hc_pre_eps: tl.constexpr,
    hc_post_mult_value: tl.constexpr,
    stride_acc_k,
    stride_acc_m,
    stride_acc_n,
    stride_acc_sq_k,
    stride_acc_sq_m,
    stride_xm,
    stride_xk,
    stride_hp_m,
    stride_hp_n,
    stride_hr_m,
    stride_hr_n,
    stride_li_m,
    stride_li_c,
    BLOCK_M: tl.constexpr,
    BLOCK_C: tl.constexpr,
    N_POW2: tl.constexpr,
    N_POW2_RES: tl.constexpr,
    ACTUAL_KSPLIT: tl.constexpr,
    KSPLIT_POW2: tl.constexpr,
    BLOCK_M_POST_RES: tl.constexpr,
    NUM_SINKHORN_ITERS: tl.constexpr,
    ASYMMETRIC_EXP_DOMAIN: tl.constexpr,
    hc_sinkhorn_eps: tl.constexpr,
):
    """
    Reduce-and-apply kernel for the split-K mHC pipeline (Eq 15-19 + apply).

    Grid: ``(cdiv(M, BLOCK_M), cdiv(C, BLOCK_C) + 2)``. For each ``pid_m``:

    - ``pid_c <  NUM_C_BLOCKS``  : pre reduce + RMS + apply-pre on this BLOCK_C
                                   slice. Writes ``layer_input[:, rc]``.
    - ``pid_c == NUM_C_BLOCKS``  : post stream only (``hc_post_mult_value *
                                   sigmoid``). Writes ``out[:, :n]``.
    - ``pid_c == NUM_C_BLOCKS+1``: res stream + log-domain Sinkhorn (when
                                   NUM_SINKHORN_ITERS > 0). Writes
                                   ``out[:, n:n+n_squared]``.

    The three branches share only ``rsigma`` (which each CTA recomputes from
    ``acc_sq``). Compared to the earlier layout where the post and res CTAs
    were piggybacked onto ``pid_c == 0`` / ``pid_c == RES_PID_C`` and did
    apply-pre work on top, these dedicated CTAs do **only** their stream's
    activation -- so the 20-iter Sinkhorn on the res CTA runs in parallel with
    apply-pre on the other ``NUM_C_BLOCKS`` CTAs rather than serializing
    behind it.

    Sinkhorn requires ``n_squared`` to be a power of two; the wrapper enforces
    this when ``NUM_SINKHORN_ITERS > 0``.
    """
    # pid_m = tl.program_id(0)
    # pid_c = tl.program_id(1)
    pid = tl.program_id(0)

    NUM_C_BLOCKS = tl.cdiv(C, BLOCK_C)
    NUM_M_BLOCKS = tl.cdiv(M, BLOCK_M)
    NUM_M_BLOCKS_POST_RES = tl.cdiv(M, BLOCK_M_POST_RES)

    K_INV: tl.constexpr = 1.0 / K
    # POST_PID == NUM_C_BLOCKS, RES_PID == NUM_C_BLOCKS + 1 (inlined below to
    # sidestep Triton's constexpr-arithmetic restriction on `: tl.constexpr =`
    # binding sites).

    ks_offs = tl.arange(0, KSPLIT_POW2)
    if KSPLIT_POW2 != ACTUAL_KSPLIT:
        ks_mask = ks_offs < ACTUAL_KSPLIT
    else:
        ks_mask = tl.full((1,), 1, dtype=tl.int1)

    if pid < NUM_M_BLOCKS * NUM_C_BLOCKS:
        # ---- Apply-pre branch ----
        pid_m = pid // NUM_C_BLOCKS
        pid_c = pid % NUM_C_BLOCKS
        rc = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        m_offs = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        m_mask = m_offs < M
        acc_sq = tl.load(
            acc_sq_ptr
            + ks_offs[:, None] * stride_acc_sq_k
            + m_offs[None, :] * stride_acc_sq_m,
            mask=ks_mask[:, None] & m_mask[None, :],
            other=0.0,
        )
        acc_sq = tl.sum(acc_sq, 0)
        rsigma = tl.math.rsqrt((acc_sq * K_INV) + eps)

        rn_pre = tl.arange(0, N_POW2)

        acc_pre = tl.load(
            acc_ptr
            + ks_offs[:, None, None] * stride_acc_k
            + m_offs[None, :, None] * stride_acc_m
            + rn_pre[None, None, :] * stride_acc_n,
            mask=ks_mask[:, None, None]
            & m_mask[None, :, None]
            & (rn_pre[None, None, :] < n),
            other=0.0,
        )
        acc_pre = tl.sum(acc_pre, 0)

        alpha_pre = tl.load(alpha_ptr + 0)
        bias_pre = tl.load(bias_ptr + rn_pre, mask=rn_pre < n, other=0.0).to(tl.float32)
        h_pre = rsigma[:, None] * alpha_pre * acc_pre + bias_pre[None, :]
        pre_mix_2d = tl.sigmoid(h_pre) + hc_pre_eps

        _mhc_apply_pre_mix_tile(
            x_ptr,
            layer_input_ptr,
            pre_mix_2d,
            m_offs,
            rc,
            rn_pre,
            M,
            C,
            n,
            stride_xm,
            stride_xk,
            stride_li_m,
            stride_li_c,
        )
    elif pid < NUM_M_BLOCKS * NUM_C_BLOCKS + NUM_M_BLOCKS_POST_RES:
        pid = pid - NUM_M_BLOCKS * NUM_C_BLOCKS
        m_offs_post_res = pid * BLOCK_M_POST_RES + tl.arange(0, BLOCK_M_POST_RES)
        m_mask_post_res = m_offs_post_res < M
        acc_sq_post_res = tl.load(
            acc_sq_ptr
            + ks_offs[:, None] * stride_acc_sq_k
            + m_offs_post_res[None, :] * stride_acc_sq_m,
            mask=ks_mask[:, None] & m_mask_post_res[None, :],
            other=0.0,
        )
        acc_sq_post_res = tl.sum(acc_sq_post_res, 0)
        rsigma_post_res = tl.math.rsqrt((acc_sq_post_res * K_INV) + eps)
        # ---- Post stream branch (pid_c == NUM_C_BLOCKS) ----
        rn_post_local = tl.arange(0, N_POW2)
        rn_post_global = n + rn_post_local

        acc_post = tl.load(
            acc_ptr
            + ks_offs[:, None, None] * stride_acc_k
            + m_offs_post_res[None, :, None] * stride_acc_m
            + rn_post_global[None, None, :] * stride_acc_n,
            mask=ks_mask[:, None, None]
            & m_mask_post_res[None, :, None]
            & (rn_post_local[None, None, :] < n),
            other=0.0,
        )
        acc_post = tl.sum(acc_post, 0)

        alpha_post = tl.load(alpha_ptr + 1)
        bias_post = tl.load(
            bias_ptr + rn_post_global, mask=rn_post_local < n, other=0.0
        ).to(tl.float32)
        h_post = rsigma_post_res[:, None] * alpha_post * acc_post + bias_post[None, :]
        out_post = tl.sigmoid(h_post) * hc_post_mult_value
        tl.store(
            h_post_ptr
            + m_offs_post_res[:, None] * stride_hp_m
            + rn_post_local[None, :] * stride_hp_n,
            out_post,
            mask=m_mask_post_res[:, None] & (rn_post_local[None, :] < n),
        )
    else:
        pid = pid - NUM_M_BLOCKS * NUM_C_BLOCKS - NUM_M_BLOCKS_POST_RES
        m_offs_post_res = pid * BLOCK_M_POST_RES + tl.arange(0, BLOCK_M_POST_RES)
        m_mask_post_res = m_offs_post_res < M
        acc_sq_post_res = tl.load(
            acc_sq_ptr
            + ks_offs[:, None] * stride_acc_sq_k
            + m_offs_post_res[None, :] * stride_acc_sq_m,
            mask=ks_mask[:, None] & m_mask_post_res[None, :],
            other=0.0,
        )
        acc_sq_post_res = tl.sum(acc_sq_post_res, 0)
        rsigma_post_res = tl.math.rsqrt((acc_sq_post_res * K_INV) + eps)
        # ---- Res stream + Sinkhorn branch (pid_c == NUM_C_BLOCKS + 1) ----
        rn_res_local = tl.arange(0, N_POW2_RES)
        rn_res_global = 2 * n + rn_res_local

        acc_res = tl.load(
            acc_ptr
            + ks_offs[:, None, None] * stride_acc_k
            + m_offs_post_res[None, :, None] * stride_acc_m
            + rn_res_global[None, None, :] * stride_acc_n,
            mask=ks_mask[:, None, None]
            & m_mask_post_res[None, :, None]
            & (rn_res_local[None, None, :] < n_squared),
            other=0.0,
        )
        acc_res = tl.sum(acc_res, 0)
        alpha_res = tl.load(alpha_ptr + 2)

        _mhc_post_pre_reduce_apply_res_block(
            acc_res,
            rsigma_post_res,
            m_offs_post_res,
            rn_res_local,
            rn_res_global,
            alpha_res,
            bias_ptr,
            h_res_ptr,
            M,
            n,
            n_squared,
            N_POW2_RES,
            stride_hr_m,
            stride_hr_n,
            BLOCK_M_POST_RES,
            NUM_SINKHORN_ITERS,
            ASYMMETRIC_EXP_DOMAIN,
            hc_sinkhorn_eps,
        )


# ---- DSv4 training: the backward kernels ----


@triton.jit
def _mhc_dsv4_stream(rn, n: tl.constexpr):
    """Stream of each mix column, layout [pre | post | comb]: 0, 1 or 2."""
    return tl.where(rn < n, 0, tl.where(rn < 2 * n, 1, 2))


@triton.jit
def _mhc_asymmetric_sinkhorn_grad(logits, grad, NUM_ITERS: tl.constexpr, eps):
    """Gradient of ``_mhc_asymmetric_sinkhorn_kernel`` for (BLOCK_M, n, n) logits.

    Each normalization's input is computed again from the softmax, so that the
    program keeps one tile and not one per step.
    """
    soft = tl.exp(logits - tl.max(logits, axis=2)[:, :, None])
    soft = soft / tl.sum(soft, axis=2)[:, :, None]
    # Even steps normalize the columns and odd steps the rows.
    for back in range(2 * NUM_ITERS - 1):
        step = 2 * NUM_ITERS - 2 - back
        comb = soft + eps
        for t in range(step):
            if t % 2 == 0:
                comb = comb / (tl.sum(comb, axis=1)[:, None, :] + eps)
            else:
                comb = comb / (tl.sum(comb, axis=2)[:, :, None] + eps)
        if step % 2 == 0:
            col = tl.sum(comb, axis=1)[:, None, :] + eps
            grad = grad / col - tl.sum(grad * comb, axis=1)[:, None, :] / (col * col)
        else:
            row = tl.sum(comb, axis=2)[:, :, None] + eps
            grad = grad / row - tl.sum(grad * comb, axis=2)[:, :, None] / (row * row)
    return soft * (grad - tl.sum(grad * soft, axis=2)[:, :, None])


_mhc_dsv4_mix_bwd_kernel_repr = make_kernel_repr(
    "_mhc_dsv4_mix_bwd_kernel", ["n", "BLOCK_M", "NUM_SINKHORN_ITERS"]
)


@triton.jit(repr=_mhc_dsv4_mix_bwd_kernel_repr)
def _mhc_dsv4_mix_bwd_kernel(
    mixes_ptr,  # (M, N) fp32
    scale_ptr,  # (3,) fp32
    base_ptr,  # (N,) fp32
    dpre_ptr,  # (M, n) fp32
    dpost_ptr,  # (M, n) fp32
    dcomb_ptr,  # (M, n, n) fp32
    dlogits_ptr,  # (M, N) fp32, written
    M,
    post_mult,
    sinkhorn_eps,
    stride_dpre_m,
    stride_dpre_n,
    stride_dpost_m,
    stride_dpost_n,
    stride_dcomb_m,
    stride_dcomb_src,
    stride_dcomb_dst,
    n: tl.constexpr,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    NUM_SINKHORN_ITERS: tl.constexpr,
):
    """Gradient of the logits from the gradients of the pre, post and comb mixes."""
    rm = (tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    i_n = tl.arange(0, n)
    m_mask = rm < M
    grad_ptrs = (
        dpre_ptr + rm[:, None] * stride_dpre_m + i_n[None, :] * stride_dpre_n,
        dpost_ptr + rm[:, None] * stride_dpost_m + i_n[None, :] * stride_dpost_n,
    )
    for s in tl.static_range(2):
        cols = rm[:, None] * N + s * n + i_n[None, :]
        z = tl.load(mixes_ptr + cols, mask=m_mask[:, None], other=0.0)
        z = z * tl.load(scale_ptr + s) + tl.load(base_ptr + s * n + i_n)[None, :]
        act = tl.sigmoid(z)
        grad = tl.load(grad_ptrs[s], mask=m_mask[:, None], other=0.0)
        if s == 1:
            grad = grad * post_mult
        tl.store(dlogits_ptr + cols, grad * act * (1 - act), mask=m_mask[:, None])

    ij = i_n[:, None] * n + i_n[None, :]
    mask = m_mask[:, None, None]
    cols = rm[:, None, None] * N + 2 * n + ij[None, :, :]
    grad = tl.load(
        dcomb_ptr
        + rm[:, None, None] * stride_dcomb_m
        + i_n[None, :, None] * stride_dcomb_src
        + i_n[None, None, :] * stride_dcomb_dst,
        mask=mask,
        other=0.0,
    )
    if NUM_SINKHORN_ITERS > 0:
        z = tl.load(mixes_ptr + cols, mask=mask, other=0.0) * tl.load(scale_ptr + 2)
        z = z + tl.load(base_ptr + 2 * n + ij)[None, :, :]
        grad = _mhc_asymmetric_sinkhorn_grad(z, grad, NUM_SINKHORN_ITERS, sinkhorn_eps)
    tl.store(dlogits_ptr + cols, grad, mask=mask)


_mhc_dsv4_pre_bwd_kernel_repr = make_kernel_repr(
    "_mhc_dsv4_pre_bwd_kernel",
    ["n", "C", "BLOCK_M", "BLOCK_C", "SPLIT_C", "FP32_PHI"],
)


@triton.jit(repr=_mhc_dsv4_pre_bwd_kernel_repr)
def _mhc_dsv4_pre_bwd_kernel(
    x_ptr,  # (M, n, C)
    fn_ptr,  # (N, n * C) fp32
    scale_ptr,  # (3,) fp32
    pre_ptr,  # (M, n) fp32: the pre-mix that made layer_input
    mixes_ptr,  # (M, N) fp32
    rsigma_ptr,  # (M,) fp32
    dlogits_ptr,  # (M, N) fp32
    dlayer_ptr,  # (M, C)
    dx_ptr,  # (M, n, C), written
    M,
    stride_dlayer_m,
    stride_dlayer_c,
    C: tl.constexpr,
    n: tl.constexpr,
    N: tl.constexpr,
    N_POW2: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_C: tl.constexpr,
    SPLIT_C: tl.constexpr,
    FP32_PHI: tl.constexpr,
):
    """Gradient of the residual, rounded once."""
    rm = (tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    split = tl.program_id(1)
    rn = tl.arange(0, N_POW2)
    m_mask = rm < M
    n_mask = rn < N
    mix_ptrs = rm[:, None] * N + rn[None, :]
    mix_mask = m_mask[:, None] & n_mask[None, :]
    dmix = tl.load(dlogits_ptr + mix_ptrs, mask=mix_mask, other=0.0)
    dmix = dmix * tl.load(scale_ptr + _mhc_dsv4_stream(rn, n))[None, :]
    mixes = tl.load(mixes_ptr + mix_ptrs, mask=mix_mask, other=0.0)
    rsigma = tl.load(rsigma_ptr + rm, mask=m_mask, other=0.0)
    # mixes = (x @ fn.T) * rsigma, and d(rsigma)/dx = -rsigma^3 * x / (n * C).
    radial = rsigma * rsigma / (n * C) * tl.sum(dmix * mixes, axis=1)
    dproj = dmix * rsigma[:, None]
    c_start = split * SPLIT_C
    for c0 in range(c_start, tl.minimum(c_start + SPLIT_C, C), BLOCK_C):
        rc = c0 + tl.arange(0, BLOCK_C)
        c_mask = rc < C
        tile_mask = m_mask[:, None] & c_mask[None, :]
        dlayer = tl.load(
            dlayer_ptr + rm[:, None] * stride_dlayer_m + rc[None, :] * stride_dlayer_c,
            mask=tile_mask,
            other=0.0,
        ).to(tl.float32)
        for h in tl.static_range(n):
            rk = h * C + rc
            x_offs = rm[:, None] * (n * C) + rk[None, :]
            x = tl.load(x_ptr + x_offs, mask=tile_mask, other=0.0).to(tl.float32)
            fn = tl.load(
                fn_ptr + rn[:, None] * (n * C) + rk[None, :],
                mask=n_mask[:, None] & c_mask[None, :],
                other=0.0,
            )
            if not FP32_PHI:
                fn = fn.to(x_ptr.dtype.element_ty).to(tl.float32)
            pre_h = tl.load(pre_ptr + rm * n + h, mask=m_mask, other=0.0)
            dx = (
                tl.dot(dproj, fn, input_precision="ieee")
                - radial[:, None] * x
                + pre_h[:, None] * dlayer
            )
            tl.store(dx_ptr + x_offs, dx.to(dx_ptr.dtype.element_ty), mask=tile_mask)


_mhc_dsv4_fn_grad_kernel_repr = make_kernel_repr(
    "_mhc_dsv4_fn_grad_kernel", ["n", "K", "BLOCK_M", "BLOCK_K"]
)


@triton.jit(repr=_mhc_dsv4_fn_grad_kernel_repr)
def _mhc_dsv4_fn_grad_kernel(
    x_ptr,  # (M, K)
    scale_ptr,  # (3,) fp32
    rsigma_ptr,  # (M,) fp32
    dlogits_ptr,  # (M, N) fp32
    dfn_ptr,  # (N, K) fp32, written
    M,
    K: tl.constexpr,
    n: tl.constexpr,
    N: tl.constexpr,
    N_POW2: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Gradient of fn. One program sums a column tile over all the rows, in order."""
    rk = tl.program_id(0) * BLOCK_K + tl.arange(0, BLOCK_K)
    rn = tl.arange(0, N_POW2)
    n_mask = rn < N
    k_mask = rk < K
    scale = tl.load(scale_ptr + _mhc_dsv4_stream(rn, n))
    dfn = tl.zeros([N_POW2, BLOCK_K], dtype=tl.float32)
    for m0 in range(0, M, BLOCK_M):
        rm = (m0 + tl.arange(0, BLOCK_M)).to(tl.int64)
        m_mask = rm < M
        dlogits = tl.load(
            dlogits_ptr + rm[None, :] * N + rn[:, None],
            mask=m_mask[None, :] & n_mask[:, None],
            other=0.0,
        )
        rsigma = tl.load(rsigma_ptr + rm, mask=m_mask, other=0.0)
        x = tl.load(
            x_ptr + rm[:, None] * K + rk[None, :],
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        dproj = dlogits * scale[:, None] * rsigma[None, :]
        dfn = tl.dot(dproj, x, acc=dfn, input_precision="ieee")
    tl.store(
        dfn_ptr + rn[:, None] * K + rk[None, :],
        dfn,
        mask=n_mask[:, None] & k_mask[None, :],
    )


_mhc_dsv4_scale_base_grad_kernel_repr = make_kernel_repr(
    "_mhc_dsv4_scale_base_grad_kernel", ["n", "BLOCK_M"]
)


@triton.jit(repr=_mhc_dsv4_scale_base_grad_kernel_repr)
def _mhc_dsv4_scale_base_grad_kernel(
    mixes_ptr,  # (M, N) fp32
    dlogits_ptr,  # (M, N) fp32
    dscale_ptr,  # (3,) fp32, written
    dbase_ptr,  # (N,) fp32, written
    M,
    n: tl.constexpr,
    N: tl.constexpr,
    N_POW2: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Gradients of scale and base. One program sums all the rows, in order."""
    rn = tl.arange(0, N_POW2)
    dbase = tl.zeros([N_POW2], dtype=tl.float32)
    dscale = tl.zeros([N_POW2], dtype=tl.float32)
    for m0 in range(0, M, BLOCK_M):
        rm = (m0 + tl.arange(0, BLOCK_M)).to(tl.int64)
        offs = rm[:, None] * N + rn[None, :]
        mask = (rm[:, None] < M) & (rn[None, :] < N)
        dlogits = tl.load(dlogits_ptr + offs, mask=mask, other=0.0)
        mixes = tl.load(mixes_ptr + offs, mask=mask, other=0.0)
        dbase += tl.sum(dlogits, axis=0)
        dscale += tl.sum(dlogits * mixes, axis=0)
    tl.store(dbase_ptr + rn, dbase, mask=rn < N)
    stream = _mhc_dsv4_stream(rn, n)
    for s in tl.static_range(3):
        tl.store(dscale_ptr + s, tl.sum(tl.where(stream == s, dscale, 0.0), axis=0))


_mhc_dsv4_post_bwd_kernel_repr = make_kernel_repr(
    "_mhc_dsv4_post_bwd_kernel", ["n", "C", "BLOCK_C", "ONLY_DPOST"]
)


@triton.jit(repr=_mhc_dsv4_post_bwd_kernel_repr)
def _mhc_dsv4_post_bwd_kernel(
    x_ptr,  # (M, C)
    res_ptr,  # (M, n, C)
    post_ptr,  # (M, n)
    comb_ptr,  # (M, n, n)  [src, dst]
    dout_ptr,  # (M, n, C)
    dx_ptr,  # (M, C), written
    dres_ptr,  # (M, n, C), written
    dpost_ptr,  # (M, n), written
    dcomb_ptr,  # (M, n, n), written
    stride_x_m,
    stride_x_c,
    stride_res_m,
    stride_res_n,
    stride_res_c,
    stride_post_m,
    stride_post_n,
    stride_comb_m,
    stride_comb_src,
    stride_comb_dst,
    stride_dout_m,
    stride_dout_n,
    stride_dout_c,
    C: tl.constexpr,
    n: tl.constexpr,
    BLOCK_C: tl.constexpr,
    ONLY_DPOST: tl.constexpr = False,
):
    """Backward of ``_mhc_post_kernel``, one row a program.

    The inputs have strides and the outputs are contiguous. ``ONLY_DPOST`` writes
    only ``dpost[j] = sum_c dout[j, c] * x[c]``. The pre step uses it for
    ``d(pre)[j] = sum_c residual[j, c] * d(layer_input)[c]``.
    """
    row = tl.program_id(0).to(tl.int64)
    i_n = tl.arange(0, n)
    dpost = tl.zeros([n], dtype=tl.float32)
    if not ONLY_DPOST:
        post = tl.load(post_ptr + row * stride_post_m + i_n * stride_post_n)
        dcomb = tl.zeros([n, n], dtype=tl.float32)
    for c0 in range(0, C, BLOCK_C):
        rc = c0 + tl.arange(0, BLOCK_C)
        c_mask = rc < C
        dout = tl.load(
            dout_ptr
            + row * stride_dout_m
            + i_n[:, None] * stride_dout_n
            + rc[None, :] * stride_dout_c,
            mask=c_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        x = tl.load(
            x_ptr + row * stride_x_m + rc * stride_x_c, mask=c_mask, other=0.0
        ).to(tl.float32)
        dpost += tl.sum(dout * x[None, :], axis=1)
        if not ONLY_DPOST:
            dx = tl.sum(post[:, None] * dout, axis=0)
            tl.store(dx_ptr + row * C + rc, dx.to(dx_ptr.dtype.element_ty), mask=c_mask)
            for h in tl.static_range(n):
                res_h = tl.load(
                    res_ptr + row * stride_res_m + h * stride_res_n + rc * stride_res_c,
                    mask=c_mask,
                    other=0.0,
                ).to(tl.float32)
                dcomb_h = tl.sum(dout * res_h[None, :], axis=1)
                dcomb += tl.where(i_n[:, None] == h, dcomb_h[None, :], 0.0)
                comb_h = tl.load(
                    comb_ptr
                    + row * stride_comb_m
                    + h * stride_comb_src
                    + i_n * stride_comb_dst
                )
                dres = tl.sum(comb_h[:, None] * dout, axis=0)
                tl.store(
                    dres_ptr + (row * n + h) * C + rc,
                    dres.to(dres_ptr.dtype.element_ty),
                    mask=c_mask,
                )
    tl.store(dpost_ptr + row * n + i_n, dpost)
    if not ONLY_DPOST:
        tl.store(dcomb_ptr + (row * n + i_n[:, None]) * n + i_n[None, :], dcomb)
