# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.


import functools

import torch
import triton

from aiter.ops.triton._triton_kernels.fusions import (
    _mhc_asymmetric_sinkhorn_kernel,
    _mhc_dsv4_fn_grad_kernel,
    _mhc_dsv4_mix_bwd_kernel,
    _mhc_dsv4_post_bwd_kernel,
    _mhc_dsv4_pre_bwd_kernel,
    _mhc_dsv4_scale_base_grad_kernel,
    _mhc_fused_kernel,
    _mhc_fused_split_kernel,
    _mhc_head_kernel,
    _mhc_post_kernel,
    _mhc_post_pre_reduce_apply_kernel,
    _mhc_post_pre_split_kernel,
    _mhc_reduce_apply_kernel,
)
from aiter.ops.triton.utils._triton import arch_info
from aiter.ops.triton.utils._triton.arch_info import get_arch
from aiter.ops.triton.utils.logger import AiterTritonLogger
from aiter.ops.triton.utils.mhc_config_utils import (
    get_mhc_config,
    get_mhc_post_config,
    get_mhc_post_pre_gluon_gfx1250_config,
)
from aiter.ops.triton.utils.tuned_config_utils import get_tuned_kernel_config

_SINKHORN_FALLBACK = triton.Config({}, num_warps=1, num_stages=1)
_HEAD_FALLBACK = triton.Config(
    {"BLOCK_M": 16, "BLOCK_K": 64, "BLOCK_C": 128}, num_warps=4, num_stages=1
)

_DSV4_SPLIT_FALLBACK = triton.Config(
    {"BLOCK_M": 32, "BLOCK_K": 64, "NUM_KSPLIT": 5}, num_warps=2, num_stages=2
)
_DSV4_APPLY_FALLBACK = triton.Config(
    {"BLOCK_M": 32, "BLOCK_C": 64}, num_warps=4, num_stages=1
)
_DSV4_PRE_BWD_FALLBACK = triton.Config(
    {"BLOCK_M": 32, "BLOCK_C": 64, "NUM_CSPLIT": 5}, num_warps=2, num_stages=2
)
_DSV4_MIX_BWD_FALLBACK = triton.Config({"BLOCK_M": 16}, num_warps=4, num_stages=2)
_DSV4_FN_GRAD_FALLBACK = triton.Config(
    {"BLOCK_M": 64, "BLOCK_K": 64}, num_warps=4, num_stages=2
)
_DSV4_SCALE_BASE_GRAD_FALLBACK = triton.Config(
    {"BLOCK_M": 64}, num_warps=4, num_stages=2
)
_DSV4_POST_BWD_FALLBACK = triton.Config({"BLOCK_C": 512}, num_warps=1, num_stages=2)

DEVICE_ARCH = arch_info.get_arch()

_LOGGER = AiterTritonLogger()

# mhc_head_dsv4's backward recomputes the formula with PyTorch until it has a
# Triton kernel. mhc_pre_dsv4 and mhc_post_dsv4 have backward kernels.
MHC_DSV4_BACKWARD_FALLBACK = "pytorch_recompute"


def _validate_dot_config(config: dict, *, name: str) -> None:
    """Reject explicit Triton launch tiles that cannot form legal dot operands."""
    for key in ("BLOCK_M", "BLOCK_K"):
        if key in config:
            value = config[key]
            if value < 16 or value & (value - 1):
                raise ValueError(f"{name} {key} must be a power of two >= 16")
    if "BLOCK_N" in config:
        value = config["BLOCK_N"]
        if value < 16 or value & (value - 1):
            raise ValueError(f"{name} BLOCK_N must be a power of two >= 16")
    if "BLOCK_C" in config:
        value = config["BLOCK_C"]
        if value < 1 or value & (value - 1):
            raise ValueError(f"{name} BLOCK_C must be a positive power of two")
    if config.get("NUM_KSPLIT", 1) < 1:
        raise ValueError(f"{name} NUM_KSPLIT must be >= 1")


def _mhc_split_k(
    x: torch.Tensor,
    phi: torch.Tensor,
    stride_phi: tuple[int, int],  # (K, N)
    alphas: tuple[float, float, float] | torch.Tensor,
    bias: torch.Tensor,
    n: int,
    out: torch.Tensor | None,
    layer_input: torch.Tensor | None,
    *,
    eps: float,
    hc_pre_eps: float,
    hc_post_mult_value: float,
    sinkhorn_iters: int,
    num_ksplit: int,
    split_tile: dict,
    apply_tile: dict,
    saved: tuple[torch.Tensor, ...] | None = None,
    pre_mix: torch.Tensor | None = None,
    fp32_phi: bool = False,
) -> None:
    """Split-K path of ``mhc``: the split GEMM kernel, then a (M, C)-parallel
    kernel that fuses RMS reduce, all 3 stream activations and the apply step.

    ``saved`` is ``(pre, mixes, rsigma)``, written for a backward. With it, a new
    row count does not compile again, and ``out`` and ``layer_input`` can be
    ``None`` when only ``saved`` is needed. ``pre_mix`` replaces the pre stream
    of ``x`` in the apply step.
    """
    M, K = x.shape
    C = K // n
    N_total = n * n + 2 * n
    N_TOTAL_POW2 = max(16, triton.next_power_of_2(N_total))
    training = saved is not None
    has_outputs = layer_input is not None
    BLOCK_C = apply_tile["BLOCK_C"]
    splitk_block_size = triton.cdiv(K, num_ksplit)
    actual_ksplit = triton.cdiv(K, splitk_block_size)

    f32 = {"dtype": torch.float32, "device": x.device}
    if training:
        # The splits of a row are adjacent: only 64-bit row offsets grow with M.
        acc_partial = torch.empty((M, num_ksplit, N_total), **f32).transpose(0, 1)
        acc_sq_partial = torch.empty((M, num_ksplit), **f32).transpose(0, 1)
    else:
        acc_partial = torch.empty((num_ksplit, M, N_total), **f32)
        acc_sq_partial = torch.empty((num_ksplit, M), **f32)

    grid_split = (triton.cdiv(M, split_tile["BLOCK_M"]), num_ksplit)
    _mhc_fused_split_kernel[grid_split](
        x,
        phi,
        acc_partial,
        acc_sq_partial,
        M=None if training else M,
        K=K,
        N=N_total,
        n=n,
        n_squared=n * n,
        stride_xm=x.stride(0),
        stride_xk=x.stride(1),
        stride_phi_k=stride_phi[0],
        stride_phi_n=stride_phi[1],
        stride_acc_k=acc_partial.stride(0),
        stride_acc_m=acc_partial.stride(1),
        stride_acc_n=acc_partial.stride(2),
        stride_acc_sq_k=acc_sq_partial.stride(0),
        stride_acc_sq_m=acc_sq_partial.stride(1),
        N_TOTAL_POW2=N_TOTAL_POW2,
        SPLITK_BLOCK_SIZE=splitk_block_size,
        FP32_PHI=fp32_phi,
        num_rows=M if training else None,
        **split_tile,
    )

    alphas_are_pointer = isinstance(alphas, torch.Tensor)
    alpha_pre, alpha_post, alpha_res = (0.0,) * 3 if alphas_are_pointer else alphas
    pre, mixes, rsigma = saved if training else (None,) * 3
    num_c_blocks = triton.cdiv(C, BLOCK_C)
    grid_reduce_apply = (
        triton.cdiv(M, apply_tile["BLOCK_M"]),
        num_c_blocks if has_outputs else 1,
    )
    _mhc_reduce_apply_kernel[grid_reduce_apply](
        acc_partial,
        acc_sq_partial,
        alpha_pre,
        alpha_post,
        alpha_res,
        alphas if alphas_are_pointer else bias,
        bias,
        x,
        out,
        layer_input,
        M=M,
        K=K,
        n=n,
        n_squared=n * n,
        C=C,
        eps=eps,
        hc_pre_eps=hc_pre_eps,
        hc_post_mult_value=hc_post_mult_value,
        stride_acc_k=acc_partial.stride(0),
        stride_acc_m=acc_partial.stride(1),
        stride_acc_n=acc_partial.stride(2),
        stride_acc_sq_k=acc_sq_partial.stride(0),
        stride_acc_sq_m=acc_sq_partial.stride(1),
        stride_xm=x.stride(0),
        stride_xk=x.stride(1),
        stride_out_m=out.stride(0) if has_outputs else 0,
        stride_out_n=out.stride(1) if has_outputs else 0,
        stride_li_m=layer_input.stride(0) if has_outputs else 0,
        stride_li_c=layer_input.stride(1) if has_outputs else 0,
        N_POW2=triton.next_power_of_2(n),
        N_POW2_RES=triton.next_power_of_2(n * n),
        ACTUAL_KSPLIT=actual_ksplit,
        NUM_SINKHORN_ITERS=sinkhorn_iters,
        # h_post is written by C-tile 0 and h_res by C-tile 1, if there is one.
        RES_PID_C=0 if num_c_blocks == 1 else 1,
        ALPHAS_ARE_POINTER=alphas_are_pointer,
        SAVE_PROJECTION=training,
        EXTERNAL_PRE_MIX=pre_mix is not None,
        HAS_OUTPUTS=has_outputs,
        N_TOTAL_POW2=N_TOTAL_POW2 if training else None,
        pre_mix_ptr=pre_mix,
        pre_ptr=pre,
        mixes_ptr=mixes,
        rsigma_ptr=rsigma,
        **apply_tile,
    )


def mhc(
    x: torch.Tensor,
    phi: torch.Tensor,  # Unified phi: (K, n + n + n_squared)
    alpha_pre: float,
    alpha_post: float,
    alpha_res: float,
    bias: torch.Tensor,
    n: int,
    eps: float = 1e-6,
    hc_pre_eps: float = 0.0,
    hc_post_mult_value: float = 2.0,
    sinkhorn_iters: int = 20,
    config: dict | None = None,
    post_res_dtype: torch.dtype | None = None,
    alphas: torch.Tensor | None = None,
    phi_transposed: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused mHC layer in one Triton launch (or a split-K + reduce-apply
    launch pair when ``NUM_KSPLIT > 1``).

    Pipeline (per M-tile, ``alphas = (alpha_pre, alpha_post, alpha_res)``):

        r = ||x||_2 / sqrt(n*C)                              # RMS-norm
        H = ((x @ phi) * alphas) / r + bias                  # 3-stream projection

                       [ H_pre ]            [ H_post ]            [ H_res ]
                          (n)                   (n)                 (n*n)
                           |                    |                     |
                           v                    v                     v
                  sigmoid + hc_pre_eps   hc_post * sigmoid        log-domain
                                                                  Sinkhorn-Knopp
                                                                  (sk_iters=0: raw)
                           |                    |                     |
                           v                    |                     |
                  layer_input[m, c]             |                     |
                    = sum_i pre_mix_i           |                     |
                        * x[m, i, c]            |                     |
                           |                    |                     |
                           v                    v                     v
                      layer_input             h_post                h_res
                        (M, C)              (M, n, 1)             (M, n, n)

    All outputs in ``x.dtype``. ``x`` and ``phi`` are bf16 / fp16; ``bias`` is fp32.

    Execution paths (chosen by ``NUM_KSPLIT``):
      - ``== 1``: ``_mhc_fused_kernel`` runs the full pipeline inline.
      - ``>  1``: ``_mhc_fused_split_kernel`` writes per-K projection partials,
                  then ``_mhc_reduce_apply_kernel`` does reduce + activations
                  + apply.

    Args:
        x:                  (M, n*C) bf16 / fp16 input.
        phi:                (K, N=n+n+n*n), or (N, K) when
                            ``phi_transposed=True``. FP32 checkpoint storage is
                            cast tile-wise to ``x.dtype`` inside Triton.
        alpha_pre/post/res: per-stream scaling factors.
        bias:               (N,) fp32.
        n:                  stream / manifold dimension.
        eps:                RMS-norm epsilon (default 1e-6).
        hc_pre_eps:         added to ``sigmoid(H_pre)`` (default 0.0).
        hc_post_mult_value: multiplier on ``sigmoid(H_post)`` (default 2.0).
        sinkhorn_iters:     log-domain SK iterations on H_res; ``0`` skips SK
                            (default 20).
        config:             optional config dict; loaded from per-arch tuned
                            configs when ``None``.
        alphas:             optional (3,) FP32 device tensor replacing the
                            three scalar alpha arguments without host sync.
        phi_transposed:     interpret phi as checkpoint layout (N, K).

    Returns ``(h_post, h_res, layer_input)``:
        h_post      : (M, n, 1)  hc_post_mult_value * sigmoid(H_post)
        h_res       : (M, n, n)  Sinkhorn output (raw logits if sk_iters == 0)
        layer_input : (M, C)     sum_i (sigmoid(H_pre[m,i]) + hc_pre_eps) * x[m,i,c]

    ``post_res_dtype`` optionally overrides the storage dtype for ``h_post``
    and ``h_res``; the legacy default remains ``x.dtype``.

    Reference: arXiv:2512.24880.
    """
    M, K = x.shape
    C = K // n  # Derive C from K and n
    if phi_transposed:
        total_phi_cols, K_phi = phi.shape
        stride_phi_k, stride_phi_n = phi.stride(1), phi.stride(0)
    else:
        K_phi, total_phi_cols = phi.shape
        stride_phi_k, stride_phi_n = phi.stride(0), phi.stride(1)

    n_squared = n * n
    N_POW2 = triton.next_power_of_2(n)
    N_POW2_RES = triton.next_power_of_2(n_squared)
    N_TOTAL_POW2 = max(16, triton.next_power_of_2(n_squared + 2 * n))

    if config is None:
        config, _ = get_mhc_config("MHC_FUSED", M, C, mode="sinkhorn")
    else:
        _validate_dot_config(config, name="mhc")
    config = dict(config)  # Always copy to avoid mutating LRU cache

    num_ksplit = config.pop("NUM_KSPLIT", 1)
    BLOCK_M = max(16, config.pop("BLOCK_M", 64 if M >= 64 else 32))
    BLOCK_N = triton.next_power_of_2(config.pop("BLOCK_N", n_squared))

    n_blocks_res = triton.cdiv(n_squared, BLOCK_N)

    N_total = n_squared + 2 * n

    BLOCK_K = config.pop("BLOCK_K", 64)
    # Ensure BLOCK_K doesn't exceed K dimension
    BLOCK_K = max(16, min(BLOCK_K, triton.next_power_of_2(K)))
    BLOCK_C = config.pop("BLOCK_C", min(64, triton.next_power_of_2(C)))

    # Pin h_post to pid_c == 0 and h_res (with the sinkhorn loop) to pid_c == 1
    # in `_mhc_reduce_apply_kernel`. When only one C-tile per M-tile exists,
    # fall back to pid_c == 0 doing both. Resolved at compile time via constexpr.
    NUM_C_BLOCKS = triton.cdiv(C, BLOCK_C)
    RES_PID_C = 0 if NUM_C_BLOCKS == 1 else 1

    _LOGGER.info(
        "MHC: x=%s phi=%s alpha_pre=%f alpha_post=%f alpha_res=%f hc_pre_eps=%f hc_post_mult_value=%f sinkhorn_iters=%d num_ksplit=%d BLOCK_M=%d BLOCK_N=%d BLOCK_K=%d BLOCK_C=%d N_TOTAL_POW2=%d RES_PID_C=%d",
        tuple(x.shape),
        tuple(phi.shape),
        alpha_pre,
        alpha_post,
        alpha_res,
        hc_pre_eps,
        hc_post_mult_value,
        sinkhorn_iters,
        num_ksplit,
        BLOCK_M,
        BLOCK_N,
        BLOCK_K,
        BLOCK_C,
        N_TOTAL_POW2,
        RES_PID_C,
    )

    assert K == K_phi, f"Dimension mismatch: x has K={K}, but phi has K={K_phi}"
    assert (
        total_phi_cols == N_total
    ), f"phi shape mismatch: expected (K, {N_total}), got ({K_phi}, {total_phi_cols})"

    assert (
        bias.shape[0] == N_total
    ), f"Bias shape mismatch: expected ({N_total},), got {bias.shape}"
    assert num_ksplit >= 1, f"num_ksplit must be >= 1, got {num_ksplit}"
    assert sinkhorn_iters >= 0, f"sinkhorn_iters must be >= 0, got {sinkhorn_iters}"

    assert (
        x.device == phi.device == bias.device
    ), "All tensors must be on the same device"
    assert x.device.type == "cuda", "mHC kernel requires CUDA device"
    if alphas is not None:
        assert alphas.shape == (3,), f"alphas must have shape (3,), got {alphas.shape}"
        assert alphas.dtype == torch.float32, "alphas must be float32"
        assert alphas.device == x.device, "alphas must be on the input device"
    alpha_ptr = alphas if alphas is not None else bias
    # Pre-stream programs assume one program owns all H^pre cols for its row block.
    assert (
        BLOCK_N >= n
    ), f"BLOCK_N ({BLOCK_N}) must be >= n ({n}) for the apply-pre fusion"
    # In-kernel SK requires a single program to own the full (n, n) res tile and
    # reshapes its res sub-tile to (BLOCK_M, n, n); both kernels need
    # n_squared to be a power of 2 (i.e. N_POW2_RES == n_squared) for the reshape
    # to compile, and the non-split-K kernel additionally needs BLOCK_N == n_squared.
    if sinkhorn_iters > 0:
        assert BLOCK_N == n_squared, (
            f"sinkhorn_iters>0 requires BLOCK_N ({BLOCK_N}) == n_squared "
            f"({n_squared}); for non-power-of-2 n, run with sinkhorn_iters=0."
        )
        assert N_POW2_RES == n_squared, (
            f"sinkhorn_iters>0 requires n_squared ({n_squared}) to be a power of 2; "
            f"got N_POW2_RES={N_POW2_RES}. For non-power-of-2 n, run with "
            f"sinkhorn_iters=0."
        )

    N = N_total

    N_out_post_res = n + n_squared
    out = torch.empty(
        M,
        N_out_post_res,
        dtype=post_res_dtype or x.dtype,
        device=x.device,
    )
    layer_input = torch.empty(M, C, dtype=x.dtype, device=x.device)

    # Stream-aware grid for the non-split-K fused kernel: one program per stream per M-tile
    n_blocks_pre = triton.cdiv(n, BLOCK_N)
    n_blocks_post = triton.cdiv(n, BLOCK_N)
    total_n_blocks = n_blocks_pre + n_blocks_post + n_blocks_res

    if num_ksplit > 1:
        _mhc_split_k(
            x,
            phi,
            (stride_phi_k, stride_phi_n),
            alphas if alphas is not None else (alpha_pre, alpha_post, alpha_res),
            bias,
            n,
            out,
            layer_input,
            eps=eps,
            hc_pre_eps=hc_pre_eps,
            hc_post_mult_value=hc_post_mult_value,
            sinkhorn_iters=sinkhorn_iters,
            num_ksplit=num_ksplit,
            split_tile={"BLOCK_M": BLOCK_M, "BLOCK_K": BLOCK_K, **config},
            apply_tile={"BLOCK_M": BLOCK_M, "BLOCK_C": BLOCK_C, **config},
        )
    else:
        grid = (triton.cdiv(M, BLOCK_M), total_n_blocks)
        _mhc_fused_kernel[grid](
            x,
            phi,
            alpha_pre,
            alpha_post,
            alpha_res,
            alpha_ptr,
            bias,
            out,
            layer_input,
            M=M,
            K=K,
            N=N,
            n=n,
            n_squared=n_squared,
            C=C,
            eps=eps,
            hc_pre_eps=hc_pre_eps,
            hc_post_mult_value=hc_post_mult_value,
            stride_xm=x.stride(0),
            stride_xk=x.stride(1),
            stride_phi_k=stride_phi_k,
            stride_phi_n=stride_phi_n,
            stride_out_m=out.stride(0),
            stride_out_n=out.stride(1),
            stride_li_m=layer_input.stride(0),
            stride_li_c=layer_input.stride(1),
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
            BLOCK_C=BLOCK_C,
            N_POW2=N_POW2,
            NUM_SINKHORN_ITERS=sinkhorn_iters,
            ALPHAS_ARE_POINTER=alphas is not None,
            **config,
        )

    # `out` layout is [post + res]: out[:, :n] is H^post, out[:, n:] is H^res
    h_post = out[:, :n].unsqueeze(-1)  # (M, n, 1)
    h_res = out[:, n:].view(M, n, n)  # (M, n, n)
    return h_post, h_res, layer_input


def mhc_post(
    out: torch.Tensor | None,
    layer_input: torch.Tensor,  # (M, C)  bf16 / fp16
    residual: torch.Tensor,  # (M, n, C)  bf16 / fp16
    post_mix: torch.Tensor,  # (M, n) or (M, n, 1)  fp32
    comb_mix: torch.Tensor,  # (M, n, n)  fp32 [src, dst]
    config: dict | None = None,
) -> torch.Tensor:
    """Fused mHC post step in one Triton launch.

    Computes the updated multi-stream residual by mixing the transformer
    output ``layer_input`` with the previous-layer residual streams:

        out[m, j, c] = post_mix[m, j] * layer_input[m, c]
                     + sum_h comb_mix[m, h, j] * residual[m, h, c]

    Pipeline (per (M-tile, C-tile), with ``n`` iterated inside):

                  layer_input            residual              post_mix       comb_mix
                    (M, C)              (M, n, C)              (M, n)        (M, n, n)
                       \\                  |                   /              /
                        \\                 |                  /              /
                         v                 v                 v              v
                              elementwise mix per dst stream j in [0, n)
                                  acc_j = post_mix[:, j] * layer_input
                                        + sum_h comb_mix[:, h, j] * residual[:, h, :]
                                                   |
                                                   v
                                              out[:, j, :]
                                                (M, n, C)

    All tensors live on the same CUDA device. ``layer_input`` and ``residual``
    are bf16 / fp16; ``post_mix`` and ``comb_mix`` are fp32. ``post_mix`` may be
    passed as ``(M, n, 1)`` (the layout produced by ``mhc()``) and is squeezed
    internally.

    Args:
        out:         optional pre-allocated output of shape ``(M, n, C)`` and
                     dtype ``layer_input.dtype``. Allocated if ``None``.
        layer_input: (M, C) bf16 / fp16 - mhc()'s ``layer_input`` output, i.e.
                     the transformer block input fed back into the residual.
        residual:    (M, n, C) bf16 / fp16 - the previous-layer multi-stream
                     residual ``x_l``.
        post_mix:    (M, n) or (M, n, 1) fp32 - mhc()'s ``h_post``.
        comb_mix:    (M, n, n) fp32 - mhc()'s ``h_res``; ``[m, h, j]`` is the
                     coefficient on residual stream ``h`` for output stream ``j``.
        config:      optional config dict ``{BLOCK_M, BLOCK_C, num_warps,
                     num_stages, waves_per_eu}``. Loaded from per-arch tuned
                     configs when ``None``.

    Returns the updated ``(M, n, C)`` multi-stream residual ``x_{l+1}``.

    Reference: arXiv:2512.24880.
    """
    M, n, C = residual.shape
    assert layer_input.shape == (
        M,
        C,
    ), f"layer_input shape mismatch: expected ({M}, {C}), got {layer_input.shape}"

    if post_mix.ndim == 3:
        post_mix = post_mix.squeeze(-1)
    assert post_mix.shape == (
        M,
        n,
    ), f"post_mix shape mismatch: expected ({M}, {n}), got {post_mix.shape}"
    assert comb_mix.shape == (
        M,
        n,
        n,
    ), f"comb_mix shape mismatch: expected ({M}, {n}, {n}), got {comb_mix.shape}"
    assert (
        layer_input.device == residual.device == post_mix.device == comb_mix.device
    ), "All tensors must be on the same device"
    assert layer_input.device.type == "cuda", "mHC post kernel requires CUDA device"

    if config is None:
        config = get_mhc_post_config(M, C)
    config = dict(config)  # Always copy to avoid mutating LRU cache

    BLOCK_M = config.pop("BLOCK_M", 64 if M >= 64 else 32)
    BLOCK_C = config.pop("BLOCK_C", min(256, triton.next_power_of_2(C)))
    BLOCK_C = min(BLOCK_C, triton.next_power_of_2(C))

    _LOGGER.info(
        "MHC_POST: layer_input=%s residual=%s post_mix=%s comb_mix=%s BLOCK_M=%d BLOCK_C=%d",
        tuple(layer_input.shape),
        tuple(residual.shape),
        tuple(post_mix.shape),
        tuple(comb_mix.shape),
        BLOCK_M,
        BLOCK_C,
    )

    if out is None:
        out = torch.empty(M, n, C, dtype=layer_input.dtype, device=layer_input.device)
    else:
        assert out.shape == (
            M,
            n,
            C,
        ), f"out shape mismatch: expected ({M}, {n}, {C}), got {out.shape}"

    grid = (triton.cdiv(M, BLOCK_M),)
    _mhc_post_kernel[grid](
        out,
        layer_input,
        residual,
        post_mix,
        comb_mix,
        M=M,
        C=C,
        stride_x_m=layer_input.stride(0),
        stride_x_c=layer_input.stride(1),
        stride_res_m=residual.stride(0),
        stride_res_n=residual.stride(1),
        stride_res_c=residual.stride(2),
        stride_out_m=out.stride(0),
        stride_out_n=out.stride(1),
        stride_out_c=out.stride(2),
        stride_post_m=post_mix.stride(0),
        stride_post_n=post_mix.stride(1),
        stride_comb_m=comb_mix.stride(0),
        stride_comb_src=comb_mix.stride(1),
        stride_comb_dst=comb_mix.stride(2),
        n=n,
        BLOCK_M=BLOCK_M,
        BLOCK_C=BLOCK_C,
        **config,
    )

    return out


# ---- gfx1250: Gluon split kernel + Gluon reduce/apply (TDM + WMMA) ----
#
# On gfx1250, mhc_post_pre runs two Gluon launches
# (_gluon_kernels/gfx1250/fusions/mhc.py) -- the post + split-K pre
# GEMM/sqrsum, then the pre reduce/apply (RMS, sigmoid, Sinkhorn, apply-pre,
# optional fused RMSNorm) -- matching the two launches of aiter.mhc_fused_post_pre
# (HIP gemm_sqrsum + mhc_pre_big_fuse[_rmsnorm]). It also accepts the HIP-side
# layouts ATOM uses: mhc_shuffle_fn weights and the shuffled residual. Other archs,
# and inputs the Gluon kernels do not cover, use the Triton path.


def _gluon_ra_norm_rows(M: int, C: int) -> int:
    """Rows per CTA of the fused-RMSNorm reduce/apply: 2 (as the HIP kernel:
    longer shuffled-residual runs, half the per-row overhead) only when it does
    not add rows to the busiest CU; on a tie, only for <= 2 rows per CU or
    C >= 7168 (measured on gfx1250: M=512 wins, M=768 and small M lose)."""
    from aiter.jit.utils.chip_info import get_cu_num

    cu = get_cu_num()
    per_cu_1 = triton.cdiv(M, cu)
    per_cu_2 = 2 * triton.cdiv(triton.cdiv(M, 2), cu)
    if per_cu_2 < per_cu_1 or (per_cu_2 == per_cu_1 and (per_cu_1 <= 2 or C >= 7168)):
        return 2
    return 1


def _mhc_post_pre_gluon_supported(
    layer_input,
    residual_in,
    phi,
    alphas,
    bias,
    n,
    sinkhorn_iters,
    asymmetric_exp_domain,
    residual_out,
    layer_input_out,
    norm_weight,
    w_preshuffle_bf16,
    h_post=None,
    h_res=None,
) -> bool:
    if get_arch() not in ("gfx1250", "gfx1250-strict"):
        return False
    C = layer_input.size(1)
    K = n * C
    # phi is (K, N) and C-contiguous: phi = fn.T for the HIP-layout fn (N, K),
    # either fp32 or (w_preshuffle_bf16) the int32 mhc_shuffle_fn output.
    phi_dtype = torch.int32 if w_preshuffle_bf16 else torch.float32
    return (
        n == 4  # one warp per stream
        and phi.dtype == phi_dtype
        and phi.stride(0) == 1
        and phi.stride(1) == K
        # the reduce/apply implements the exp-domain Sinkhorn with >= 1 iteration
        and asymmetric_exp_domain
        and sinkhorn_iters > 0
        and layer_input.dtype == torch.bfloat16
        and residual_in.dtype == torch.bfloat16
        and alphas.dtype == torch.float32
        and bias.dtype == torch.float32
        # the reduce/apply column granule (RA_CHUNK in _mhc_post_pre_gluon_gfx1250)
        and C % 256 == 0
        and layer_input.stride(1) == 1
        and residual_in.is_contiguous()
        and (residual_out is None or residual_out.is_contiguous())
        and (layer_input_out is None or layer_input_out.is_contiguous())
        and (layer_input_out is None or layer_input_out.dtype == torch.bfloat16)
        and (h_post is None or h_post.is_contiguous())
        and (h_res is None or h_res.is_contiguous())
        and (
            norm_weight is None
            or (
                norm_weight.dtype == torch.bfloat16
                and norm_weight.is_contiguous()
                and norm_weight.numel() == C
            )
        )
    )


@functools.lru_cache(maxsize=16)
def _gluon_post_pre_layouts(
    n: int,
    block_m: int,
    ks: int,
    n_pad: int,
    num_stages: int,
    w_preshuffled: bool,
    num_warps: int,
):
    from aiter.ops.triton._gluon_kernels.gfx1250.fusions.mhc import (
        create_layouts,
    )

    return create_layouts(n, block_m, ks, n_pad, num_stages, w_preshuffled, num_warps)


@functools.lru_cache(maxsize=16)
def _gluon_reduce_apply_layouts(n: int, rows: int, num_warps: int, split_k: int):
    from aiter.ops.triton._gluon_kernels.gfx1250.fusions.mhc import (
        create_reduce_apply_layouts,
    )

    return create_reduce_apply_layouts(n, rows, num_warps, split_k)


def _gluon_split_num_stages(
    config: dict, grid: int, k_loop: int, w_preshuffled: bool, cu_num: int
) -> int:
    """Ring depth of the gfx1250 Gluon split kernel.

    A deeper ring hides more of the per-stage TDM wait. Use it only when the grid
    runs in one round at SPLIT_MAX_CTAS_PER_CU workgroups per CU and the loop has a
    stage to fill. With 64-wide k-steps one workgroup fits per CU at either depth
    (BLOCK_M=32: 165 KB at 2 stages, 240 KB at 3, of 320 KB). Measured with packed
    (bf16 hi/lo) weights only.
    """
    base = config["SPLIT_NUM_STAGES"]
    deep = config.get("SPLIT_DEEP_NUM_STAGES", base)
    max_ctas = config.get("SPLIT_MAX_CTAS_PER_CU", 0)
    if w_preshuffled and k_loop >= deep and grid <= max_ctas * cu_num:
        return deep
    return base


def _mhc_post_pre_gluon_split_k(
    M: int, C: int, res_shuffled: bool, ks: int, config: dict, cu_num: int
) -> int:
    """K-splits for the Gluon split kernel: the tuned HIP decode policy, capped so
    the grid runs in one round at SPLIT_MAX_CTAS_PER_CU workgroups per CU (the HIP
    policy assumes the 32-wide k-step footprint), then reduced until C splits into
    ks-wide k-steps. M=512/C=7168: 28 x 4 k-steps (448 workgroups, two rounds)
    -> 16 x 7 (256), split kernel 11.48 -> 9.99 us."""
    from aiter.ops.mhc import get_mhc_fused_post_pre_config

    split_k = get_mhc_fused_post_pre_config(
        M, C, w_preshuffle_bf16=True, res_preshuffle=res_shuffled
    )[0]
    max_ctas = config.get("SPLIT_MAX_CTAS_PER_CU", 0)
    if max_ctas:
        m_blocks = triton.cdiv(M, config["SPLIT_BLOCK_M"])
        split_k = min(split_k, max(1, max_ctas * cu_num // m_blocks))
    # Small-M buckets cap the splits further (fewer, longer K-splits measured
    # faster there).
    split_k = min(split_k, config.get("SPLIT_K_MAX", split_k))
    while C % (split_k * ks) != 0:
        split_k -= 1
    return split_k


def mhc_post_pre_gfx1250_supported(
    layer_input: torch.Tensor,
    residual_in: torch.Tensor,
    phi: torch.Tensor,
    alphas: torch.Tensor,
    bias: torch.Tensor,
    n: int,
    sinkhorn_iters: int = 20,
    asymmetric_exp_domain: bool = True,
    norm_weight: torch.Tensor | None = None,
    w_preshuffle_bf16: bool = False,
) -> bool:
    """Whether ``mhc_post_pre`` runs the gfx1250 Gluon kernels for these inputs
    (and therefore accepts ``norm_weight`` / ``w_preshuffle_bf16`` /
    ``res_preshuffle``). Callers holding HIP-layout state use it to choose
    between ``mhc_post_pre`` and ``aiter.mhc_fused_post_pre``."""
    return _mhc_post_pre_gluon_supported(
        layer_input,
        residual_in,
        phi,
        alphas,
        bias,
        n,
        sinkhorn_iters,
        asymmetric_exp_domain,
        None,
        None,
        norm_weight,
        w_preshuffle_bf16,
    )


def _mhc_post_pre_gluon_gfx1250(
    layer_input: torch.Tensor,
    residual_in: torch.Tensor,
    post_mix: torch.Tensor,
    comb_mix: torch.Tensor,
    phi: torch.Tensor,
    alphas: torch.Tensor,
    bias: torch.Tensor,
    n: int,
    eps: float,
    hc_pre_eps: float,
    hc_post_mult_value: float,
    sinkhorn_iters: int,
    hc_sinkhorn_eps: float,
    norm_weight: torch.Tensor | None,
    norm_eps: float,
    res_preshuffle: bool,
    h_post: torch.Tensor | None = None,
    h_res: torch.Tensor | None = None,
    layer_input_out: torch.Tensor | None = None,
    residual_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """gfx1250 mhc_post_pre: Gluon split kernel + Gluon reduce/apply, the two
    launches of the HIP ``mhc_fused_post_pre`` (``gemm_sqrsum`` +
    ``mhc_pre_big_fuse`` / ``_rmsnorm``), filling the same intermediate buffers.

    The kernels write straight into the given outputs (any float dtype for
    ``h_post`` / ``h_res``); missing ones are created here. Returns
    ``(h_post (M, n, 1), h_res (M, n, n), layer_input_out (M, C), residual_out)``.
    The tunable launch parameters come from
    ``get_mhc_post_pre_gluon_gfx1250_config(M)``.
    """
    from aiter.jit.utils.chip_info import get_cu_num
    from aiter.ops.mhc import MHC_RES_KS_GLUON, mhc_res_shuffle_enabled
    from aiter.ops.triton._gluon_kernels.gfx1250.fusions.mhc import (
        _mhc_post_pre_gemm_sqrsum_gfx1250_kernel,
        _mhc_pre_reduce_apply_gfx1250_kernel,
    )

    # Layout constants of the Gluon kernels (not tunable).
    # k-step width; also the block of the shuffled residual this path reads and
    # writes (shuffle it with ks=MHC_RES_KS_GLUON; HIP keeps MHC_RES_KS)
    KS = MHC_RES_KS_GLUON
    N_PAD = 32  # gemm_out row width: N = 2n + n^2 padded to the WMMA N tile
    RA_CHUNK = 256  # reduce/apply column granule (8 bf16 x 32 lanes)

    M, C = layer_input.shape
    N_total = 2 * n + n * n
    assert N_total <= N_PAD
    device = layer_input.device
    if h_post is None:
        h_post = torch.empty(M, n, 1, dtype=torch.float32, device=device)
    if h_res is None:
        h_res = torch.empty(M, n, n, dtype=torch.float32, device=device)
    if layer_input_out is None:
        layer_input_out = torch.empty(M, C, dtype=torch.bfloat16, device=device)
    if residual_out is None:
        residual_out = torch.empty_like(residual_in)
    # Like aiter.mhc_fused_post_pre: the residual is shuffled only where the
    # shuffled layout is in use (mhc_res_repeat / mhc_res_shuffle apply the same
    # per-M check), otherwise the caller already holds the plain layout.
    res_shuffled = bool(res_preshuffle) and mhc_res_shuffle_enabled(M)
    config = get_mhc_post_pre_gluon_gfx1250_config(M)
    split_k = _mhc_post_pre_gluon_split_k(M, C, res_shuffled, KS, config, get_cu_num())
    assert C % (split_k * KS) == 0, (C, split_k, KS)

    # (split_k, M, N) fp32 split-K partials in 32-padded rows (the split kernel
    # writes all N_PAD columns).
    gemm_out_pad = torch.empty(split_k, M, N_PAD, dtype=torch.float32, device=device)
    gemm_out = gemm_out_pad[:, :, :N_total]
    gemm_out_sqrsum = torch.empty(split_k, M, dtype=torch.float32, device=device)

    # ---- launch 1: post + split-K pre GEMM/sqrsum (HIP gemm_sqrsum) ----
    # C-contiguous phi -> the (N, n*C) fn layout, no copy: fp32, or the int32
    # mhc_shuffle_fn output.
    fn = phi.T
    w_preshuffled = fn.dtype == torch.int32
    block_m = config["SPLIT_BLOCK_M"]
    k_loop = C // (split_k * KS)
    num_stages = _gluon_split_num_stages(
        config, triton.cdiv(M, block_m) * split_k, k_loop, w_preshuffled, get_cu_num()
    )
    split_warps = config["SPLIT_NUM_WARPS"]
    wmma, op_a, op_b, smem_x, smem_res, smem_fn, smem_nres, smem_red, smem_red2 = (
        _gluon_post_pre_layouts(
            n, block_m, KS, N_PAD, num_stages, w_preshuffled, split_warps
        )
    )
    _mhc_post_pre_gemm_sqrsum_gfx1250_kernel[(triton.cdiv(M, block_m), split_k)](
        gemm_out,
        gemm_out_sqrsum,
        residual_out,
        layer_input,
        residual_in,
        # packed: the int32 storage holds bf16 [16 hi][16 lo] blocks per row
        fn.view(torch.bfloat16) if w_preshuffled else fn,
        post_mix.reshape(M, n).contiguous(),
        comb_mix.contiguous(),
        M,
        layer_input.stride(0),
        gemm_out.stride(1),
        C=C,
        HC=n,
        N_OUT=N_total,
        N_PAD=N_PAD,
        BLOCK_M=block_m,
        KS=KS,
        K_LOOP=k_loop,
        SPLIT_K=split_k,
        NUM_STAGES=num_stages,
        RES_SHUFFLED=res_shuffled,
        W_PRESHUFFLED=w_preshuffled,
        WMMA=wmma,
        OP_A=op_a,
        OP_B=op_b,
        SMEM_X=smem_x,
        SMEM_RES=smem_res,
        SMEM_FN=smem_fn,
        SMEM_NRES=smem_nres,
        SMEM_RED=smem_red,
        SMEM_RED2=smem_red2,
        num_warps=split_warps,
        enable_fp_fusion=True,
    )

    # ---- launch 2: pre reduce/apply (HIP mhc_pre_big_fuse / _rmsnorm) ----
    fuse_norm = norm_weight is not None
    if fuse_norm:
        # The RMSNorm needs whole rows: 1 or 2 rows per CTA over all of C, with
        # RA_NORM_NUM_WARPS apply warps (+ a post/Sinkhorn worker warp); the
        # last TDM chunk runs past C and is zero-filled.
        rows, ra_warps, k_blocks = (
            _gluon_ra_norm_rows(M, C),
            config["RA_NORM_NUM_WARPS"],
            1,
        )
        # RA_NORM_NUM_WARPS is the fewest apply warps: raise it until the row fits
        # the fused RMSNorm's 4 chunks (8 bf16 x 32 lanes per warp and chunk).
        while triton.cdiv(C, 256 * ra_warps) > 4:
            ra_warps *= 2
    else:
        # RA_ROWS rows per CTA; split C across CTAs until the grid reaches
        # RA_CTAS_PER_CU CTAs per CU.
        rows, ra_warps = config["RA_ROWS"], config["RA_NUM_WARPS"]
        n_col = C // RA_CHUNK
        m_blocks = triton.cdiv(M, rows)
        target = config["RA_CTAS_PER_CU"] * get_cu_num()
        k_blocks = max(
            [
                k
                for k in range(1, n_col + 1)
                if n_col % k == 0 and m_blocks * k <= target
            ]
            or [1]
        )
    chunk, apply_l, red4, red16, sk, smem_mix, ra_smem_res = (
        _gluon_reduce_apply_layouts(n, rows, ra_warps, split_k)
    )
    assert not fuse_norm or triton.cdiv(C, chunk) <= 4, (
        f"RA_NORM_NUM_WARPS={ra_warps}: the fused RMSNorm keeps up to 4 chunks "
        f"of {chunk} columns, C={C} needs {triton.cdiv(C, chunk)}"
    )
    c_cta = C // k_blocks
    _mhc_pre_reduce_apply_gfx1250_kernel[(triton.cdiv(M, rows), k_blocks)](
        h_post,
        h_res,
        layer_input_out,
        gemm_out,
        gemm_out_sqrsum,
        alphas,
        bias,
        residual_out,
        # unused unless FUSE_RMSNORM
        norm_weight if fuse_norm else layer_input_out,
        M,
        gemm_out.stride(1),
        eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        norm_eps,
        hc_post_mult_value,
        C=C,
        HC=n,
        S=split_k,
        ROWS=rows,
        C_CTA=c_cta,
        CHUNK=chunk,
        N_CHUNKS=triton.cdiv(c_cta, chunk),
        SINKHORN_REPEAT=sinkhorn_iters,
        RES_SHUFFLED=res_shuffled,
        RES_KS=KS,
        FUSE_RMSNORM=fuse_norm,
        APPLY=apply_l,
        RED4=red4,
        RED16=red16,
        SK=sk,
        SMEM_MIX=smem_mix,
        SMEM_RES=ra_smem_res,
        num_warps=ra_warps,
        enable_fp_fusion=True,
    )
    if h_post.ndim == 2:
        h_post = h_post.unsqueeze(-1)
    return h_post, h_res, layer_input_out, residual_out


def mhc_post_pre(
    layer_input: torch.Tensor,  # (M, C)        bf16 / fp16
    residual_in: torch.Tensor,  # (M, n, C)     bf16 / fp16
    post_mix: torch.Tensor,  # (M, n) or (M, n, 1) fp32
    comb_mix: torch.Tensor,  # (M, n, n)     fp32
    phi: torch.Tensor,  # (n*C, N=n+n+n*n) bf16 / fp16
    alphas: torch.Tensor,  # (3,) fp32 — [alpha_pre, alpha_post, alpha_res]
    bias: torch.Tensor,  # (N,) fp32
    n: int,
    eps: float = 1e-6,
    hc_pre_eps: float = 1e-6,
    hc_post_mult_value: float = 2.0,
    sinkhorn_iters: int = 20,
    asymmetric_exp_domain: bool = False,
    hc_sinkhorn_eps: float = 1e-6,
    residual_out: torch.Tensor | None = None,
    h_post: torch.Tensor | None = None,
    h_res: torch.Tensor | None = None,
    layer_input_out: torch.Tensor | None = None,
    acc_partial: torch.Tensor | None = None,
    acc_sq_partial: torch.Tensor | None = None,
    config: dict | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    w_preshuffle_bf16: bool = False,
    res_preshuffle: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused mhc_post + (next) mhc_pre across two Triton launches.

    Launch 1 (``_mhc_post_pre_split_kernel``): per (M-tile, C-tile), one CTA
    does the mhc_post elementwise mix AND contributes one split-K K-slice of
    the next mhc_pre GEMM + sqrsum, sharing the post-output residual tile in
    registers between the two operations.

    Launch 2 (``_mhc_reduce_apply_kernel``, reused as-is): finalizes RMS-norm
    + bias + alpha + sigmoid (pre/post) + log-domain Sinkhorn (res) + the
    apply-pre fold ``layer_input_out[m, c] = sum_i pre_mix[m, i] *
    residual_out[m, i, c]``.

    The C-tile axis of the split kernel IS the pre's split-K axis (one CTA
    per K-split chunk of size ``n * BLOCK_C`` in the flattened pre input).

    gfx1250: when the inputs fit (n=4, bf16, ``asymmetric_exp_domain=True``,
    ``sinkhorn_iters > 0``, C % 256 == 0 (% 1024 with ``norm_weight``),
    contiguous, and a C-contiguous ``phi`` -- ``phi.stride() == (1, n*C)``,
    i.e. ``fn.T`` of the HIP-layout ``fn``), both launches are Gluon TDM/WMMA
    kernels: the post + split-K pre GEMM/sqrsum, then the pre reduce/apply
    (the counterpart of HIP ``mhc_pre_big_fuse`` / ``_rmsnorm``). ``config``
    is ignored there, and ``h_post`` / ``h_res`` default to fp32 instead of
    ``layer_input.dtype``. ``norm_weight``, ``w_preshuffle_bf16`` and
    ``res_preshuffle`` are only supported on that path.

    Pipeline:
        residual_out[m, j, c] = post_mix[m, j] * layer_input[m, c]
                              + sum_h comb_mix[m, h, j] * residual_in[m, h, c]
        h_post                = hc_post_mult_value * sigmoid(...)        # of next pre
        h_res                 = Sinkhorn(...)                            # of next pre
        layer_input_out[m, c] = sum_i (sigmoid(H^pre[m, i]) + hc_pre_eps)
                                    * residual_out[m, i, c]

    Args:
        layer_input:        (M, C) bf16 / fp16, attn/ffn output (the post step's ``x``)
        residual_in:        (M, n, C) bf16 / fp16, prev-layer multi-stream residual
        post_mix:           (M, n) or (M, n, 1) fp32, from preceding mhc_pre
        comb_mix:           (M, n, n) fp32, from preceding mhc_pre; [src, dst]
        phi:                (n*C, N) bf16 / fp16 / fp32, next pre's projection
                            matrix; N-contiguous or C-contiguous (``fn.T``)
        alphas:             (3,) fp32 — ``[alpha_pre, alpha_post, alpha_res]``.
                            Loaded by the kernel via tl.load; pass the
                            ``hc_scale`` parameter tensor unchanged.
        bias:               (N,) fp32, next pre's bias
        n:                  stream / manifold dimension
        eps:                RMS-norm epsilon (default 1e-6)
        hc_pre_eps:         added to sigmoid(H^pre) (default 0.0)
        hc_post_mult_value: multiplier on sigmoid(H^post) (default 2.0)
        sinkhorn_iters:     SK iterations on next pre's H^res (default 20).
        asymmetric_exp_domain: when True, runs HIP-compatible exp-domain
                            Sinkhorn (``mhc_kernels.cu:493-507``): first iter
                            ``softmax(row) + eps`` then ``div(col + eps)``,
                            followed by ``sinkhorn_iters - 1`` symmetric
                            ``div(row+eps), div(col+eps)`` iters. Default
                            False (canonical log-domain Sinkhorn-Knopp).
        hc_sinkhorn_eps:    eps used during asymmetric-exp-domain Sinkhorn;
                            ignored when ``asymmetric_exp_domain`` is False
                            (default 1e-6).
        residual_out:       optional pre-allocated (M, n, C) output of dtype
                            ``layer_input.dtype``. Allocated if None.
        h_post:             optional pre-allocated post-stream output. Accepts
                            either (M, n) or (M, n, 1). Any float dtype — the
                            kernel implicit-casts on store. Allocated as
                            (M, n, 1) in ``layer_input.dtype`` if None.
        h_res:              optional pre-allocated res-stream output of shape
                            (M, n, n). Any float dtype. Allocated as
                            (M, n, n) in ``layer_input.dtype`` if None.
        layer_input_out:    optional pre-allocated (M, C) output of dtype
                            ``layer_input.dtype``. Allocated if None.
        config:             optional config dict; loaded from
                            get_mhc_config("MHC_FUSED", M, C, mode="sinkhorn")
                            when None. NUM_KSPLIT is ignored — the split kernel's
                            grid uses ``cdiv(C, BLOCK_C)`` K-splits.
        norm_weight:        optional (C,) bf16: fuse the next sub-layer's
                            RMSNorm into ``layer_input_out`` (``norm_eps``), as
                            HIP ``mhc_pre_big_fuse_rmsnorm`` does. gfx1250 only.
        w_preshuffle_bf16:  ``phi`` is ``mhc_shuffle_fn(fn).T`` (int32 (K, N)
                            view of the packed bf16 hi/lo weights) instead of
                            fp32. gfx1250 only.
        res_preshuffle:     ``residual_in`` / ``residual_out`` use the shuffled
                            layout of ``mhc_res_shuffle`` (applied for the M
                            where ``mhc_res_shuffle_enabled(M)``, plain
                            otherwise -- the same per-M rule as
                            ``aiter.mhc_fused_post_pre``). gfx1250 only.

    Returns ``(h_post, h_res, layer_input_out, residual_out)``:
        h_post:          (M, n, 1)  hc_post_mult_value * sigmoid(H^post)
        h_res:           (M, n, n)  Sinkhorn output (raw logits if sk_iters == 0)
        layer_input_out: (M, C)     sum_i (sigmoid(H^pre[m, i]) + hc_pre_eps)
                                          * residual_out[m, i, c]
        residual_out:    (M, n, C)  new mHC residual stream (must be kept;
                                    consumed by the next layer's hc_post)

    Reference: arXiv:2512.24880.
    """
    M, C = layer_input.shape
    M_res, n_res, C_res = residual_in.shape
    assert (M, n, C) == (
        M_res,
        n_res,
        C_res,
    ), f"shape mismatch: layer_input=({M},{C}), residual_in=({M_res},{n_res},{C_res}), n={n}"

    K_phi, N_phi = phi.shape
    n_squared = n * n
    N_total = 2 * n + n_squared
    K = n * C
    assert K_phi == K, f"phi K mismatch: expected {K}, got {K_phi}"
    assert N_phi == N_total, f"phi N mismatch: expected {N_total}, got {N_phi}"

    if post_mix.ndim == 3:
        post_mix = post_mix.squeeze(-1)
    assert post_mix.shape == (
        M,
        n,
    ), f"post_mix shape mismatch: expected ({M}, {n}), got {tuple(post_mix.shape)}"
    assert comb_mix.shape == (
        M,
        n,
        n,
    ), f"comb_mix shape mismatch: expected ({M}, {n}, {n}), got {tuple(comb_mix.shape)}"
    assert (
        bias.shape[0] == N_total
    ), f"bias shape mismatch: expected ({N_total},), got {tuple(bias.shape)}"
    assert (
        layer_input.device
        == residual_in.device
        == phi.device
        == bias.device
        == post_mix.device
        == comb_mix.device
    ), "All tensors must be on the same device"
    assert layer_input.device.type == "cuda", "mHC kernel requires CUDA device"
    assert sinkhorn_iters >= 0, f"sinkhorn_iters must be >= 0, got {sinkhorn_iters}"

    device = layer_input.device
    dtype = layer_input.dtype

    if _mhc_post_pre_gluon_supported(
        layer_input,
        residual_in,
        phi,
        alphas,
        bias,
        n,
        sinkhorn_iters,
        asymmetric_exp_domain,
        residual_out,
        layer_input_out,
        norm_weight,
        w_preshuffle_bf16,
        h_post,
        h_res,
    ):
        return _mhc_post_pre_gluon_gfx1250(
            layer_input,
            residual_in,
            post_mix,
            comb_mix,
            phi,
            alphas,
            bias,
            n,
            eps,
            hc_pre_eps,
            hc_post_mult_value,
            sinkhorn_iters,
            hc_sinkhorn_eps,
            norm_weight,
            norm_eps,
            res_preshuffle,
            h_post,
            h_res,
            layer_input_out,
            residual_out,
        )
    if norm_weight is not None or w_preshuffle_bf16 or res_preshuffle:
        raise NotImplementedError(
            "mhc_post_pre: norm_weight / w_preshuffle_bf16 / res_preshuffle are only "
            "implemented by the gfx1250 Gluon path, whose requirements these inputs "
            "do not meet (see _mhc_post_pre_gluon_supported)"
        )

    N_POW2 = triton.next_power_of_2(n)
    N_POW2_RES = triton.next_power_of_2(n_squared)
    N_TOTAL_POW2 = triton.next_power_of_2(N_total)

    if sinkhorn_iters > 0:
        assert N_POW2_RES == n_squared, (
            f"sinkhorn_iters>0 requires n_squared ({n_squared}) to be a power of 2; "
            f"got N_POW2_RES={N_POW2_RES}. For non-power-of-2 n, run with "
            f"sinkhorn_iters=0."
        )

    # Reuse MHC_FUSED tuning. Two block-sizes serve distinct roles here:
    #   - BLOCK_K  : per-CTA K-axis width in the post_pre split kernel; one
    #                CTA covers BLOCK_K K-elements of the next-pre GEMM,
    #                equivalent to BLOCK_K/n contiguous C-elements per stream.
    #                NUM_KSPLIT = cdiv(K, BLOCK_K).
    #   - BLOCK_C  : C-axis tile for _mhc_reduce_apply_kernel only (apply-pre
    #                output parallelism). Independent of BLOCK_K.
    if config is None:
        config, _ = get_mhc_config("MHC_FUSED", M, C, mode="sinkhorn")
    config = dict(config)
    BLOCK_M = config.pop("BLOCK_M", 64 if M >= 64 else 32)
    if DEVICE_ARCH in ("gfx942",):
        BLOCK_M = 16
    BLOCK_K = config.pop("BLOCK_K", min(512, triton.next_power_of_2(K)))
    BLOCK_K = min(BLOCK_K, triton.next_power_of_2(K))
    BLOCK_C = config.pop("BLOCK_C", min(128, triton.next_power_of_2(C)))
    BLOCK_C = min(BLOCK_C, triton.next_power_of_2(C))
    # Knobs irrelevant to mhc_post_pre.
    config.pop("BLOCK_N", None)
    config.pop("NUM_KSPLIT", None)

    assert BLOCK_K % n == 0, (
        f"BLOCK_K ({BLOCK_K}) must be divisible by n ({n}) — each CTA owns "
        f"n contiguous BLOCK_K/n-wide C-slices of the next-pre GEMM"
    )
    # Per-CTA C-slice width (constexpr inside the split kernel).
    BLOCK_C_SPLIT = BLOCK_K // n
    NUM_KSPLIT = triton.cdiv(C, BLOCK_C_SPLIT)  # == cdiv(K, BLOCK_K)
    KSPLIT_POW2 = triton.next_power_of_2(NUM_KSPLIT)

    # `_mhc_reduce_apply_kernel` uses a (num_M_tiles, NUM_C_BLOCKS + 2) grid.
    NUM_C_BLOCKS = triton.cdiv(C, BLOCK_C)

    _LOGGER.info(
        "MHC_POST_PRE: layer_input=%s residual_in=%s phi=%s alphas=%s@%s hc_pre_eps=%f hc_post_mult_value=%f sinkhorn_iters=%d BLOCK_M=%d BLOCK_K=%d BLOCK_C_SPLIT=%d BLOCK_C=%d NUM_KSPLIT=%d NUM_C_BLOCKS=%d N_TOTAL_POW2=%d",
        tuple(layer_input.shape),
        tuple(residual_in.shape),
        tuple(phi.shape),
        tuple(alphas.shape),
        alphas.dtype,
        hc_pre_eps,
        hc_post_mult_value,
        sinkhorn_iters,
        BLOCK_M,
        BLOCK_K,
        BLOCK_C_SPLIT,
        BLOCK_C,
        NUM_KSPLIT,
        NUM_C_BLOCKS,
        N_TOTAL_POW2,
    )
    assert alphas.shape == (
        3,
    ), f"alphas shape mismatch: expected (3,), got {tuple(alphas.shape)}"

    if residual_out is None:
        residual_out = torch.empty(M, n, C, dtype=dtype, device=device)
    else:
        assert residual_out.shape == (
            M,
            n,
            C,
        ), f"residual_out shape mismatch: expected ({M}, {n}, {C}), got {tuple(residual_out.shape)}"
        assert (
            residual_out.dtype == dtype
        ), f"residual_out dtype mismatch: expected {dtype}, got {residual_out.dtype}"

    # Split-K reduce-apply scratch. Write-before-read within this call (the
    # split kernel writes every entry the reduce kernel reads, masked the same
    # way), so callers may pass persistent buffers — keeping `.data_ptr()`
    # stable lets CUDAGraph capture/replay work without surprise re-allocation.
    if acc_partial is None:
        acc_partial = torch.empty(
            (NUM_KSPLIT, M, N_total), dtype=torch.float32, device=device
        )
    else:
        assert acc_partial.shape == (NUM_KSPLIT, M, N_total), (
            f"acc_partial shape mismatch: expected ({NUM_KSPLIT}, {M}, {N_total}), "
            f"got {tuple(acc_partial.shape)}"
        )
        assert (
            acc_partial.dtype == torch.float32
        ), f"acc_partial dtype mismatch: expected float32, got {acc_partial.dtype}"
    if acc_sq_partial is None:
        acc_sq_partial = torch.empty(
            (NUM_KSPLIT, M), dtype=torch.float32, device=device
        )
    else:
        assert acc_sq_partial.shape == (NUM_KSPLIT, M), (
            f"acc_sq_partial shape mismatch: expected ({NUM_KSPLIT}, {M}), "
            f"got {tuple(acc_sq_partial.shape)}"
        )
        assert acc_sq_partial.dtype == torch.float32, (
            f"acc_sq_partial dtype mismatch: expected float32, "
            f"got {acc_sq_partial.dtype}"
        )

    # --- Launch 1: fused post + partial pre GEMM/sqrsum, one CTA per (M-tile, C-tile).
    grid_split = (triton.cdiv(M, BLOCK_M), NUM_KSPLIT)
    _mhc_post_pre_split_kernel[grid_split](
        layer_input,
        residual_in,
        post_mix,
        comb_mix,
        residual_out,
        phi,
        acc_partial,
        acc_sq_partial,
        M=M,
        N=N_total,
        n=n,
        C=C,
        stride_x_m=layer_input.stride(0),
        stride_x_c=layer_input.stride(1),
        stride_resin_m=residual_in.stride(0),
        stride_resin_n=residual_in.stride(1),
        stride_resin_c=residual_in.stride(2),
        stride_post_m=post_mix.stride(0),
        stride_post_n=post_mix.stride(1),
        stride_comb_m=comb_mix.stride(0),
        stride_comb_src=comb_mix.stride(1),
        stride_comb_dst=comb_mix.stride(2),
        stride_resout_m=residual_out.stride(0),
        stride_resout_n=residual_out.stride(1),
        stride_resout_c=residual_out.stride(2),
        stride_phi_k=phi.stride(0),
        stride_phi_n=phi.stride(1),
        stride_acc_k=acc_partial.stride(0),
        stride_acc_m=acc_partial.stride(1),
        stride_acc_n=acc_partial.stride(2),
        stride_acc_sq_k=acc_sq_partial.stride(0),
        stride_acc_sq_m=acc_sq_partial.stride(1),
        BLOCK_M=BLOCK_M,
        BLOCK_C=BLOCK_C_SPLIT,
        N_TOTAL_POW2=N_TOTAL_POW2,
        **config,
    )

    # --- Launch 2: reduce-apply kernel writes h_post and h_res directly.
    # Allocate any caller-omitted outputs in `layer_input.dtype`. Callers can
    # pre-allocate them in any float dtype (e.g. fp32) to skip a downstream
    # cast — the kernel implicit-casts at the store.
    if h_post is None:
        h_post = torch.empty(M, n, 1, dtype=dtype, device=device)
    else:
        if h_post.ndim == 2:
            assert h_post.shape == (
                M,
                n,
            ), f"h_post 2D shape mismatch: expected ({M}, {n}), got {tuple(h_post.shape)}"
        else:
            assert h_post.shape == (
                M,
                n,
                1,
            ), f"h_post 3D shape mismatch: expected ({M}, {n}, 1), got {tuple(h_post.shape)}"
    if h_res is None:
        h_res = torch.empty(M, n, n, dtype=dtype, device=device)
    else:
        assert h_res.shape == (
            M,
            n,
            n,
        ), f"h_res shape mismatch: expected ({M}, {n}, {n}), got {tuple(h_res.shape)}"
    if layer_input_out is None:
        layer_input_out = torch.empty(M, C, dtype=dtype, device=device)
    else:
        assert layer_input_out.shape == (M, C), (
            f"layer_input_out shape mismatch: expected ({M}, {C}), "
            f"got {tuple(layer_input_out.shape)}"
        )

    # 2D (M, n) view for the kernel — h_post.ndim is 2 or 3, both OK after view.
    h_post_2d = h_post.view(M, n)
    # 2D (M, n*n) view for the kernel — h_res is contiguous (M, n, n).
    h_res_2d = h_res.view(M, n_squared)

    # residual_out (M, n, C) is contiguous after `torch.empty`; flatten gives
    # the (M, n*C) layout the reduce-apply kernel expects as ``x``.
    x_flat = residual_out.view(M, n * C)

    # Grid: NUM_C_BLOCKS apply-pre CTAs + 2 dedicated CTAs for post & res.
    BLOCK_M_POST_RES = 1
    grid_reduce_apply = (
        triton.cdiv(M, BLOCK_M) * NUM_C_BLOCKS + triton.cdiv(M, BLOCK_M_POST_RES) * 2,
    )
    _mhc_post_pre_reduce_apply_kernel[grid_reduce_apply](
        acc_partial,
        acc_sq_partial,
        alphas,
        bias,
        x_flat,
        h_post_2d,
        h_res_2d,
        layer_input_out,
        M=M,
        K=K,
        n=n,
        n_squared=n_squared,
        C=C,
        eps=eps,
        hc_pre_eps=hc_pre_eps,
        hc_post_mult_value=hc_post_mult_value,
        stride_acc_k=acc_partial.stride(0),
        stride_acc_m=acc_partial.stride(1),
        stride_acc_n=acc_partial.stride(2),
        stride_acc_sq_k=acc_sq_partial.stride(0),
        stride_acc_sq_m=acc_sq_partial.stride(1),
        stride_xm=x_flat.stride(0),
        stride_xk=x_flat.stride(1),
        stride_hp_m=h_post_2d.stride(0),
        stride_hp_n=h_post_2d.stride(1),
        stride_hr_m=h_res_2d.stride(0),
        stride_hr_n=h_res_2d.stride(1),
        stride_li_m=layer_input_out.stride(0),
        stride_li_c=layer_input_out.stride(1),
        BLOCK_M=BLOCK_M,
        BLOCK_C=BLOCK_C,
        N_POW2=N_POW2,
        N_POW2_RES=N_POW2_RES,
        ACTUAL_KSPLIT=NUM_KSPLIT,
        KSPLIT_POW2=KSPLIT_POW2,
        BLOCK_M_POST_RES=BLOCK_M_POST_RES,
        NUM_SINKHORN_ITERS=sinkhorn_iters,
        ASYMMETRIC_EXP_DOMAIN=asymmetric_exp_domain,
        hc_sinkhorn_eps=hc_sinkhorn_eps,
        **config,
    )

    # Reshape h_post to (M, n, 1) on return for compatibility with downstream
    # callers that expect the trailing singleton (e.g. HIP mhc_post).
    if h_post.ndim == 2:
        h_post = h_post.unsqueeze(-1)
    return h_post, h_res, layer_input_out, residual_out


def _mhc_head_dsv4_torch(
    residual: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    eps: float,
    pre_eps: float,
) -> torch.Tensor:
    """Differentiable correctness fallback used only by DSV4 backward."""
    M, n, C = residual.shape
    x = residual.float().reshape(M, n * C)
    rms = torch.sqrt(torch.mean(x.square(), dim=-1, keepdim=True) + eps)
    phi = fn.T.to(residual.dtype)
    logits = ((x / rms) @ phi.float()) * scale.reshape(1) + base.float()
    mix = torch.sigmoid(logits) + pre_eps
    out = torch.einsum("mn,mnc->mc", mix, residual.float())
    return out.to(residual.dtype)


def _validate_dsv4_parameters(
    residual: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    *,
    head: bool,
) -> tuple[int, int, int]:
    if residual.ndim != 3:
        raise ValueError(
            f"residual must have shape [M,n,C], got {tuple(residual.shape)}"
        )
    M, n, C = residual.shape
    rows = n if head else 2 * n + n * n
    if fn.shape != (rows, n * C):
        raise ValueError(f"fn must have shape ({rows}, {n * C}), got {tuple(fn.shape)}")
    scale_size = 1 if head else 3
    if scale.shape != (scale_size,):
        raise ValueError(
            f"scale must have shape ({scale_size},), got {tuple(scale.shape)}"
        )
    if base.shape != (rows,):
        raise ValueError(f"base must have shape ({rows},), got {tuple(base.shape)}")
    if residual.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("residual must be float16 or bfloat16")
    if (
        fn.dtype != torch.float32
        or scale.dtype != torch.float32
        or base.dtype != torch.float32
    ):
        raise TypeError("fn, scale, and base must be float32")
    if not (residual.device == fn.device == scale.device == base.device):
        raise ValueError("residual, fn, scale, and base must be on the same device")
    if not residual.is_contiguous() or not fn.is_contiguous():
        raise ValueError(
            "residual and fn must be contiguous for CUDA-graph-safe execution"
        )
    if not scale.is_contiguous() or not base.is_contiguous():
        raise ValueError(
            "scale and base must be contiguous for CUDA-graph-safe execution"
        )
    if residual.device.type != "cuda":
        raise ValueError("DSV4 MHC Triton forward requires a CUDA device")
    if not head and n * n != triton.next_power_of_2(n * n):
        raise ValueError("DSV4 Sinkhorn requires n*n to be a power of two")
    return M, n, C


def _mhc_dsv4_sinkhorn(
    raw_comb: torch.Tensor, sinkhorn_iters: int, sinkhorn_eps: float
) -> torch.Tensor:
    """Doubly stochastic ``[M,n,n]`` mix of the ``[M,n,n]`` logits."""
    M, n, _ = raw_comb.shape
    raw_comb_flat = raw_comb.view(M, n * n)
    comb = torch.empty((M, n, n), dtype=raw_comb.dtype, device=raw_comb.device)
    comb_flat = comb.view(M, n * n)
    sink_cfg = get_tuned_kernel_config(
        "fusions", "MHC_DSV4", "_mhc_asymmetric_sinkhorn_kernel", _SINKHORN_FALLBACK
    )
    _mhc_asymmetric_sinkhorn_kernel[(M,)](
        raw_comb_flat,
        comb_flat,
        M=M,
        stride_logits_m=raw_comb_flat.stride(0),
        stride_logits_n=raw_comb_flat.stride(1),
        stride_out_m=comb_flat.stride(0),
        stride_out_n=comb_flat.stride(1),
        n=n,
        N_POW2_RES=triton.next_power_of_2(n * n),
        NUM_SINKHORN_ITERS=sinkhorn_iters,
        eps=sinkhorn_eps,
        num_warps=sink_cfg.num_warps,
    )
    return comb


def _mhc_dsv4_config(
    kernel_name: str, fallback: triton.Config, config: dict | None = None
) -> dict:
    """Launch arguments of a DSV4 kernel: its tuned entry, then ``config``."""
    cfg = get_tuned_kernel_config(
        "fusions", "MHC_DSV4", kernel_name, fallback, warn_on_miss=False
    )
    return {
        **cfg.kwargs,
        "num_warps": cfg.num_warps,
        "num_stages": cfg.num_stages,
        **(config or {}),
    }


def _mhc_pre_dsv4_project(
    residual: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    params: tuple,
    out: torch.Tensor | None = None,
    layer_input: torch.Tensor | None = None,
    pre_mix: torch.Tensor | None = None,
    config: dict | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(pre, mixes, rsigma)`` of ``residual`` for the backward.

    With ``pre_mix``, it also writes ``[post | comb logits]`` to ``out`` and the
    contracted streams to ``layer_input``, and ``fn`` stays in FP32.
    """
    M, n, C = residual.shape
    N = fn.shape[0]
    eps, pre_eps, _, post_multiplier, _ = params
    kw = {"dtype": torch.float32, "device": residual.device}
    saved = tuple(torch.empty(shape, **kw) for shape in ((M, n), (M, N), (M,)))
    if M == 0:
        return saved

    config = config or {}
    _validate_dot_config(config, name="mhc_pre_dsv4")
    # config has the keys of mhc()'s config. Each kernel gets the ones that it reads.
    not_split, not_apply = ("BLOCK_N", "BLOCK_C"), ("BLOCK_N", "BLOCK_K", "NUM_KSPLIT")
    split_tile = _mhc_dsv4_config(
        "_mhc_fused_split_kernel",
        _DSV4_SPLIT_FALLBACK,
        {k: v for k, v in config.items() if k not in not_split},
    )
    apply_tile = _mhc_dsv4_config(
        "_mhc_reduce_apply_kernel",
        _DSV4_APPLY_FALLBACK,
        {k: v for k, v in config.items() if k not in not_apply},
    )
    split_tile["BLOCK_K"] = max(
        16, min(split_tile["BLOCK_K"], triton.next_power_of_2(n * C))
    )
    apply_tile["BLOCK_C"] = min(apply_tile["BLOCK_C"], triton.next_power_of_2(C))
    _mhc_split_k(
        residual.view(M, n * C),
        fn,
        (fn.stride(1), fn.stride(0)),
        scale,
        base,
        n,
        out,
        layer_input,
        eps=eps,
        hc_pre_eps=pre_eps,
        hc_post_mult_value=post_multiplier,
        sinkhorn_iters=0,
        num_ksplit=split_tile.pop("NUM_KSPLIT"),
        split_tile=split_tile,
        apply_tile=apply_tile,
        saved=saved,
        pre_mix=pre_mix,
        fp32_phi=pre_mix is not None,
    )
    return saved


def _mhc_dsv4_post_bwd(
    inputs: tuple, grad_out: torch.Tensor, grads: tuple, only_dpost: bool = False
) -> None:
    """Launch the backward of the post step on strided inputs, contiguous ``grads``."""
    layer_input, residual, post_mix, comb_mix = inputs
    M, n, C = grad_out.shape
    tile = _mhc_dsv4_config("_mhc_dsv4_post_bwd_kernel", _DSV4_POST_BWD_FALLBACK)
    tile["BLOCK_C"] = min(tile["BLOCK_C"], triton.next_power_of_2(C))
    res_strides, post_strides, comb_strides = (
        (0, 0, 0) if t is None else t.stride() for t in (residual, post_mix, comb_mix)
    )
    _mhc_dsv4_post_bwd_kernel[(M,)](
        *inputs,
        grad_out,
        *grads,
        *layer_input.stride(),
        *res_strides,
        *post_strides[:2],
        *comb_strides,
        *grad_out.stride(),
        C=C,
        n=n,
        ONLY_DPOST=only_dpost,
        **tile,
    )


def _mhc_dsv4_dpre(residual: torch.Tensor, grad_layer: torch.Tensor) -> torch.Tensor:
    """Gradient ``[M,n]`` of the pre-mix: ``sum_c residual[m,h,c] * grad_layer[m,c]``."""
    dpre = torch.empty(residual.shape[:2], dtype=torch.float32, device=residual.device)
    if residual.shape[0] > 0:
        # The post step's d(post_mix) is the same contraction.
        inputs = (grad_layer, None, None, None)
        _mhc_dsv4_post_bwd(inputs, residual, (None, None, dpre, None), only_dpost=True)
    return dpre


def _mhc_pre_dsv4_forward(
    residual: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    eps: float,
    pre_eps: float,
    sinkhorn_eps: float,
    post_multiplier: float,
    sinkhorn_iters: int,
    config: dict | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    M, n, C = _validate_dsv4_parameters(residual, fn, scale, base, head=False)
    if M == 0:
        return (
            torch.empty((0, n, 1), dtype=torch.float32, device=residual.device),
            torch.empty((0, n, n), dtype=torch.float32, device=residual.device),
            torch.empty((0, C), dtype=residual.dtype, device=residual.device),
        )
    x = residual.view(M, n * C)
    post, raw_comb, layer_input = mhc(
        x,
        fn,
        0.0,
        0.0,
        0.0,
        base,
        n,
        eps=eps,
        hc_pre_eps=pre_eps,
        hc_post_mult_value=post_multiplier,
        sinkhorn_iters=0,
        config=config,
        post_res_dtype=torch.float32,
        alphas=scale,
        phi_transposed=True,
    )
    comb = _mhc_dsv4_sinkhorn(raw_comb, sinkhorn_iters, sinkhorn_eps)
    return post, comb, layer_input


class _MHCPreDSV4(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        residual,
        fn,
        scale,
        base,
        pre_mix,
        eps,
        pre_eps,
        sinkhorn_eps,
        post_multiplier,
        sinkhorn_iters,
        config,
    ):
        ctx.params = (eps, pre_eps, sinkhorn_eps, post_multiplier, sinkhorn_iters)
        if pre_mix is None:
            ctx.save_for_backward(residual, fn, scale, base)
            return _mhc_pre_dsv4_forward(residual, fn, scale, base, *ctx.params, config)
        M, n, C = _validate_dsv4_parameters(residual, fn, scale, base, head=False)
        if (
            pre_mix.shape != (M, n)
            or pre_mix.dtype != torch.float32
            or pre_mix.device != residual.device
            or not pre_mix.is_contiguous()
        ):
            raise ValueError(
                f"pre_mix must be a contiguous float32 [{M},{n}] on the residual's "
                f"device, got {pre_mix.dtype} {tuple(pre_mix.shape)}"
            )
        layer_input = torch.empty((M, C), dtype=residual.dtype, device=residual.device)
        out = torch.empty((M, n + n * n), dtype=torch.float32, device=residual.device)
        saved = _mhc_pre_dsv4_project(
            residual, fn, scale, base, ctx.params, out, layer_input, pre_mix, config
        )
        post, comb = out[:, :n].unsqueeze(-1), out[:, n:].view(M, n, n)
        if M > 0:
            comb = _mhc_dsv4_sinkhorn(comb, sinkhorn_iters, sinkhorn_eps)
        pre, mixes, rsigma = saved
        ctx.save_for_backward(residual, fn, scale, base, pre_mix, mixes, rsigma)
        return post, comb, layer_input, pre

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_post, grad_comb, grad_layer, grad_pre=None):
        residual, fn, scale, base, *carried = ctx.saved_tensors
        M, n, C = residual.shape
        N = fn.shape[0]
        N_POW2 = max(16, triton.next_power_of_2(N))
        _, _, sinkhorn_eps, post_multiplier, sinkhorn_iters = ctx.params
        _, need_fn, need_scale, need_base, need_pre_mix, *_ = ctx.needs_input_grad
        dfn = dscale = dbase = dpre_mix = None
        if carried:
            pre_mix, mixes, rsigma = carried
            if need_pre_mix:
                dpre_mix = _mhc_dsv4_dpre(residual, grad_layer)
        else:
            pre_mix, mixes, rsigma = _mhc_pre_dsv4_project(
                residual, fn, scale, base, ctx.params
            )
            grad_pre = _mhc_dsv4_dpre(residual, grad_layer)

        dlogits = torch.empty((M, N), dtype=torch.float32, device=residual.device)
        dresidual = torch.empty_like(residual)
        if M > 0:
            tile = _mhc_dsv4_config("_mhc_dsv4_mix_bwd_kernel", _DSV4_MIX_BWD_FALLBACK)
            _mhc_dsv4_mix_bwd_kernel[(triton.cdiv(M, tile["BLOCK_M"]),)](
                mixes,
                scale,
                base,
                grad_pre,
                grad_post,
                grad_comb,
                dlogits,
                M,
                post_multiplier,
                sinkhorn_eps,
                *grad_pre.stride(),
                *grad_post.stride()[:2],
                *grad_comb.stride(),
                n=n,
                N=N,
                NUM_SINKHORN_ITERS=sinkhorn_iters,
                **tile,
            )

            tile = _mhc_dsv4_config("_mhc_dsv4_pre_bwd_kernel", _DSV4_PRE_BWD_FALLBACK)
            BLOCK_C = max(16, min(tile.pop("BLOCK_C"), triton.next_power_of_2(C)))
            SPLIT_C = triton.cdiv(C, tile.pop("NUM_CSPLIT") * BLOCK_C) * BLOCK_C
            grid = (triton.cdiv(M, tile["BLOCK_M"]), triton.cdiv(C, SPLIT_C))
            _mhc_dsv4_pre_bwd_kernel[grid](
                residual,
                fn,
                scale,
                pre_mix,
                mixes,
                rsigma,
                dlogits,
                grad_layer,
                dresidual,
                M,
                *grad_layer.stride(),
                C=C,
                n=n,
                N=N,
                N_POW2=N_POW2,
                BLOCK_C=BLOCK_C,
                SPLIT_C=SPLIT_C,
                FP32_PHI=bool(carried),
                **tile,
            )

        # Sums over the rows, only for the parameters that are trained. Without
        # rows, the kernels write zeros.
        if need_fn:
            dfn = torch.empty_like(fn)
            tile = _mhc_dsv4_config("_mhc_dsv4_fn_grad_kernel", _DSV4_FN_GRAD_FALLBACK)
            _mhc_dsv4_fn_grad_kernel[(triton.cdiv(n * C, tile["BLOCK_K"]),)](
                residual,
                scale,
                rsigma,
                dlogits,
                dfn,
                M,
                K=n * C,
                n=n,
                N=N,
                N_POW2=N_POW2,
                **tile,
            )
        if need_scale or need_base:
            dscale, dbase = torch.empty_like(scale), torch.empty_like(base)
            tile = _mhc_dsv4_config(
                "_mhc_dsv4_scale_base_grad_kernel", _DSV4_SCALE_BASE_GRAD_FALLBACK
            )
            _mhc_dsv4_scale_base_grad_kernel[(1,)](
                mixes, dlogits, dscale, dbase, M, n=n, N=N, N_POW2=N_POW2, **tile
            )
        no_grads = (None,) * 6
        return (dresidual, dfn, dscale, dbase, dpre_mix, *no_grads)


def mhc_pre_dsv4(
    residual: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    *,
    rms_eps: float = 1e-6,
    hc_pre_eps: float = 1e-6,
    hc_sinkhorn_eps: float = 1e-6,
    hc_post_mult_value: float = 2.0,
    sinkhorn_repeat: int = 20,
    config: dict | None = None,
    pre_mix: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    """Run DSV4 MHC pre-processing with Triton forward and backward kernels.

    ``residual`` is ``[M,n,C]`` in fp16/bf16; ``fn`` is
    ``[2n+n²,n*C]`` FP32; ``scale`` is ``[3]`` FP32; and ``base`` is
    ``[2n+n²]`` FP32. Returns ``(post_mix, comb_mix, layer_input)`` with
    shapes ``[M,n,1]``, ``[M,n,n]``, and ``[M,C]``. The mixes are FP32.

    ``pre_mix`` (DSV4.1) is the ``[M,n]`` FP32 pre-mix of the sublayer before.
    With it, ``layer_input`` is ``sum_i pre_mix[:,i] * residual[:,i]``, the
    projection uses ``fn`` in FP32 instead of rounding it to the residual's
    dtype, and the pre-mix of this residual is returned as a fourth output,
    ``[M,n]`` FP32, for the next sublayer.

    ``config`` overrides the tile of the forward projection, with the keys that
    ``mhc`` takes. Backward is not differentiable again.
    """
    if sinkhorn_repeat < 0:
        raise ValueError("sinkhorn_repeat must be non-negative")
    return _MHCPreDSV4.apply(
        residual,
        fn,
        scale,
        base,
        pre_mix,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        int(sinkhorn_repeat),
        config,
    )


class _MHCPostDSV4(torch.autograd.Function):
    @staticmethod
    def forward(ctx, layer_input, residual, post_mix, comb_mix, config):
        ctx.save_for_backward(layer_input, residual, post_mix, comb_mix)
        return mhc_post(None, layer_input, residual, post_mix, comb_mix, config)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_out):
        inputs = ctx.saved_tensors
        grads = tuple(
            torch.empty(t.shape, dtype=t.dtype, device=t.device) for t in inputs
        )
        _mhc_dsv4_post_bwd(inputs, grad_out, grads)
        return (*grads, None)


def mhc_post_dsv4(
    layer_input: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    comb_mix: torch.Tensor,
    *,
    config: dict | None = None,
) -> torch.Tensor:
    """Apply DSV4 post mixing with Triton forward and backward kernels.

    Shapes are ``layer_input=[M,C]``, ``residual=[M,n,C]``,
    ``post_mix=[M,n,1]`` (or ``[M,n]``), and ``comb_mix=[M,n,n]``.
    """
    if residual.shape[0] == 0:
        return torch.empty_like(residual)
    return _MHCPostDSV4.apply(layer_input, residual, post_mix, comb_mix, config)


def _mhc_head_dsv4_forward(
    residual: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    eps: float,
    pre_eps: float,
    config: dict | None,
) -> torch.Tensor:
    M, n, C = _validate_dsv4_parameters(residual, fn, scale, base, head=True)
    if M == 0:
        return torch.empty((0, C), dtype=residual.dtype, device=residual.device)
    x = residual.view(M, n * C)
    extra = {} if config is None else dict(config)
    _validate_dot_config(extra, name="mhc_head_dsv4")
    head_cfg = get_tuned_kernel_config(
        "fusions", "MHC_DSV4", "_mhc_head_kernel", _HEAD_FALLBACK
    )
    BLOCK_M = max(16, extra.pop("BLOCK_M", head_cfg.kwargs.get("BLOCK_M", 16)))
    BLOCK_K = extra.pop(
        "BLOCK_K",
        head_cfg.kwargs.get("BLOCK_K", min(64, triton.next_power_of_2(n * C))),
    )
    BLOCK_K = max(16, min(BLOCK_K, triton.next_power_of_2(n * C)))
    BLOCK_C = extra.pop(
        "BLOCK_C", head_cfg.kwargs.get("BLOCK_C", min(128, triton.next_power_of_2(C)))
    )
    out = torch.empty(M, C, dtype=residual.dtype, device=residual.device)
    _mhc_head_kernel[(triton.cdiv(M, BLOCK_M),)](
        x,
        fn,
        scale,
        base,
        out,
        M=M,
        K=n * C,
        n=n,
        C=C,
        eps=eps,
        pre_eps=pre_eps,
        stride_xm=x.stride(0),
        stride_xk=x.stride(1),
        stride_fn_n=fn.stride(0),
        stride_fn_k=fn.stride(1),
        stride_om=out.stride(0),
        stride_oc=out.stride(1),
        BLOCK_M=BLOCK_M,
        BLOCK_K=BLOCK_K,
        BLOCK_C=BLOCK_C,
        N_TILE=max(16, triton.next_power_of_2(n)),
        num_warps=head_cfg.num_warps,
        num_stages=head_cfg.num_stages,
        **extra,
    )
    return out


class _MHCHeadDSV4(torch.autograd.Function):
    @staticmethod
    def forward(ctx, residual, fn, scale, base, eps, pre_eps, config):
        ctx.save_for_backward(residual, fn, scale, base)
        ctx.params = (eps, pre_eps)
        return _mhc_head_dsv4_forward(residual, fn, scale, base, eps, pre_eps, config)

    @staticmethod
    def backward(ctx, grad_out):
        inputs = tuple(t.detach().requires_grad_(True) for t in ctx.saved_tensors)
        with torch.enable_grad():
            out = _mhc_head_dsv4_torch(*inputs, *ctx.params)
        grads = torch.autograd.grad(out, inputs, grad_out)
        return (*grads, None, None, None)


def mhc_head_dsv4(
    residual: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    *,
    rms_eps: float = 1e-6,
    hc_pre_eps: float = 1e-6,
    config: dict | None = None,
) -> torch.Tensor:
    """Contract DSV4 residual heads using a fused pure-Triton forward.

    ``residual`` is ``[M,n,C]`` fp16/bf16, ``fn`` is ``[n,n*C]`` FP32,
    ``scale`` is ``[1]`` FP32, and ``base`` is ``[n]`` FP32. Returns
    ``[M,C]`` in ``residual.dtype``. Backward uses PyTorch recomputation.
    """
    return _MHCHeadDSV4.apply(residual, fn, scale, base, rms_eps, hc_pre_eps, config)
