# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx1250 (WMMA) backend for the FlyDSL a8w8 bpreshuffle GEMM."""

from __future__ import annotations

import re

import torch
from torch import Tensor

from aiter.jit.utils.chip_info import get_gfx_runtime

from .mxfp8_bpreshuffle_gemm_gfx1250 import BLOCK_K as SCALE_BLOCK_SIZE
from .mxfp8_bpreshuffle_gemm_gfx1250 import (
    cluster_m_grid_ok,
    fused_splitk_ok,
    fused_splitk_partial_shape,
    gemm_a8w8_launcher,
    lean_stripe_fits,
    resolve_cluster_m,
    run_n_sweep,
    splitk_reduce_launcher,
    sweep_tensors_supported,
)

# Lazily bound flydsl symbols (kept out of import path when flydsl is absent).
_run_compiled = None
_ptr_arg = None
_fx = None

_WMMA_K = 128
_SUPPORTED_NUM_BUFFERS = (2, 3, 4)
_OUT_DTYPE_NAME = {torch.bfloat16: "bf16", torch.float16: "f16"}
_MAX_SPLIT_K = 8


# Keep the three original 256-row configurations first to preserve their tuner IDs.
K512_SWEEPS = {
    f"flydsl_bpreshuffle_wmma_t{tile_m}x128x512_mw{waves}_nw1_nb2_sk1_cm1_cn1_ps{sweep}": (
        tile_m,
        waves,
        sweep,
    )
    for tile_m, waves in (
        (256, 4),
        (16, 1),
        (32, 1),
        (32, 2),
        (64, 2),
        (64, 4),
        (128, 2),
        (128, 4),
        (256, 8),
    )
    for sweep in (16, 32, 48, 1, 2, 3, 4, 6, 8, 12, 24)
}


def k512_sweep_shape(m: int, n: int, k: int, sweep: int) -> bool:
    return (
        m > 0
        and n in (16384, 24576)
        and k == 512
        and sweep > 0
        and n % (128 * sweep) == 0
    )


def _lazy_import():
    global _run_compiled, _ptr_arg, _fx
    if _run_compiled is not None:
        return
    import flydsl.expr as fx_mod

    from .kernels.tensor_shim import _run_compiled as run_compiled
    from .kernels.tensor_shim import ptr_arg

    _run_compiled = run_compiled
    _ptr_arg = ptr_arg
    _fx = fx_mod


def _as_1d_fp32(scale: Tensor, length: int, name: str) -> Tensor:
    flat = scale.reshape(-1)
    if flat.numel() != length:
        raise RuntimeError(
            f"[FlyDSL gfx1250] {name} must have {length} elements, "
            f"got {tuple(scale.shape)}"
        )
    if flat.dtype != torch.float32:
        flat = flat.to(torch.float32)
    return flat.contiguous()


def run_preshuffle_gemm_a8_gfx1250(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    Out: Tensor,
    tile_m: int,
    tile_n: int,
    tile_k: int,
    *,
    num_buffers: int = 2,
    m_warp: int = 2,
    n_warp: int = 2,
    cluster_m: int = 1,
    cluster_n: int = 1,
    split_k: int = 1,
    fused_splitk: bool = False,
    partials: Tensor | None = None,
) -> Tensor:
    """Run the gfx1250 WMMA a8w8 bpreshuffle (ptpc) GEMM; writes into ``Out``.

    XQ: (M, K) FP8 E4M3. WQ: (N, K) FP8 E4M3, 16x16 ``shuffle_weight``.
    x_scale: per-token fp32 ``(M,)`` or ``(M, 1)``. w_scale: per-channel fp32
    ``(N,)`` or ``(N, 1)``. ``Out``: (M, N) bf16/f16.

    ``partials``, for ``split_k > 1`` and a dense ``Out`` only: a contiguous fp32
    ``(split_k, M, N)`` buffer that receives the split-K partials, which are then
    left unreduced -- ``Out`` is not written. ``reduce_splitk_partials_gfx1250``
    (or a consumer that sums them the same way) finishes the GEMM. A launch with
    ``partials`` runs unfused, whatever ``fused_splitk`` says.
    """
    _lazy_import()

    if XQ.dim() != 2 or WQ.dim() != 2:
        raise RuntimeError(
            f"[FlyDSL gfx1250] A/B must be 2-D, got {tuple(XQ.shape)}, {tuple(WQ.shape)}"
        )
    if XQ.element_size() != 1 or WQ.element_size() != 1:
        raise RuntimeError("[FlyDSL gfx1250] A/B must be 1-byte fp8 storage")

    dev = XQ.device
    if dev.type != "cuda" or any(
        t.device != dev
        for t in (WQ, x_scale, w_scale, Out) + (() if partials is None else (partials,))
    ):
        raise ValueError(
            "[FlyDSL gfx1250] inputs, scales, output and partials must be on the same GPU"
        )

    M, K = XQ.shape
    N = WQ.shape[0]
    if K != WQ.shape[1]:
        raise RuntimeError(f"[FlyDSL gfx1250] K mismatch: A.K={K} vs B.K={WQ.shape[1]}")
    if Out.shape != (M, N):
        raise ValueError(
            f"[FlyDSL gfx1250] expected Out ({M}, {N}), got {tuple(Out.shape)}"
        )
    xq_s0, xq_s1 = XQ.stride()
    lda = K if M == 1 else xq_s0
    if xq_s1 != 1 or not K <= lda < 1 << 31:
        raise ValueError(
            "[FlyDSL gfx1250] XQ needs non-overlapping contiguous rows and an "
            f"int32 row stride, got strides={(xq_s0, xq_s1)} for {M}x{K}"
        )
    wq_s0, wq_s1 = WQ.stride()
    if wq_s1 != 1 or (N > 1 and wq_s0 != K):
        raise ValueError(
            "[FlyDSL gfx1250] WQ must be contiguous, got "
            f"strides={(wq_s0, wq_s1)} for {N}x{K}"
        )
    if N % tile_n != 0:
        raise RuntimeError(f"[FlyDSL gfx1250] N={N} not a multiple of tile_n={tile_n}")
    if K % _WMMA_K != 0 or K % tile_k != 0:
        raise RuntimeError(
            f"[FlyDSL gfx1250] K={K} must be a multiple of WMMA_K={_WMMA_K} and "
            f"tile_k={tile_k}"
        )

    out_dtype = _OUT_DTYPE_NAME.get(Out.dtype)
    if out_dtype is None:
        raise RuntimeError(
            f"[FlyDSL gfx1250] unsupported out dtype {Out.dtype}; expected bf16/fp16"
        )

    split_k = max(1, int(split_k))
    cluster_m = max(1, int(cluster_m))
    cluster_n = max(1, int(cluster_n))
    if N % (tile_n * cluster_n) != 0:
        raise RuntimeError(
            f"[FlyDSL gfx1250] N={N} must be a multiple of "
            f"tile_n*cluster_n={tile_n}*{cluster_n}={tile_n * cluster_n}"
        )

    if split_k > _MAX_SPLIT_K:
        raise RuntimeError(
            f"[FlyDSL gfx1250] split_k={split_k} exceeds the "
            f"supported maximum of {_MAX_SPLIT_K}"
        )

    # Validate (tuned names always pass); fail loudly rather than silently clamp.
    nb = int(num_buffers)
    if nb not in _SUPPORTED_NUM_BUFFERS:
        raise RuntimeError(
            f"[FlyDSL gfx1250] num_buffers must be one of {_SUPPORTED_NUM_BUFFERS}, "
            f"got {nb}"
        )
    if K % (split_k * tile_k) != 0:
        raise RuntimeError(
            f"[FlyDSL gfx1250] K={K} must be divisible by split_k*tile_k="
            f"{split_k}*{tile_k}={split_k * tile_k}"
        )
    num_k_tiles = (K // split_k) // tile_k
    # K=128 with two buffers uses only the prologue and drain. Keep all
    # other configurations at their existing minimum.
    min_k_tiles = 1 if nb == 2 and K == tile_k == 128 else nb
    if num_k_tiles < min_k_tiles:
        raise RuntimeError(
            f"[FlyDSL gfx1250] {nb}-buffer pipeline needs >= {min_k_tiles} K-tiles per "
            f"split-k chunk, got {num_k_tiles} (K={K}, split_k={split_k}, tile_k={tile_k})"
        )
    out_s0, out_s1 = Out.stride()
    ldc = N if M == 1 else out_s0
    if out_s1 != 1 or not N <= ldc < 1 << 31:
        raise ValueError(
            "[FlyDSL gfx1250] Out needs non-overlapping contiguous rows and an "
            f"int32 row stride, got strides={(out_s0, out_s1)} for {M}x{N}"
        )
    # A padded row stride is reduced row-by-row, so each row start must keep
    # the 16B alignment the vectorised copy needs.
    if split_k > 1 and ldc != N and (ldc & 7 or N & 7):
        raise RuntimeError(
            f"[FlyDSL gfx1250] split_k>1 with padded Out rows needs N and "
            f"stride(0) to be multiples of 8, got N={N}, "
            f"stride(0)={ldc}"
        )

    sa = _as_1d_fp32(x_scale, M, "x_scale")
    sb = _as_1d_fp32(w_scale, N, "w_scale")

    defer_reduce = partials is not None
    fused = (
        bool(fused_splitk)
        and not defer_reduce
        and fused_splitk_ok(
            tile_m, tile_n, m_warp, n_warp, cluster_m, cluster_n, split_k
        )
        and lean_stripe_fits(tile_m, split_k, ldc)
    )
    if fused and not cluster_m_grid_ok(M, tile_m, cluster_m):
        raise RuntimeError(
            f"[FlyDSL gfx1250] fused split-K needs ceil(M/tile_m) to be a multiple "
            f"of cluster_m={cluster_m}, got M={M}, tile_m={tile_m}"
        )
    if defer_reduce:
        if split_k == 1 or ldc != N:
            raise RuntimeError(
                "[FlyDSL gfx1250] partials needs split_k > 1 and a dense Out, got "
                f"split_k={split_k}, stride(0)={ldc} for N={N}"
            )
        if (
            partials.dtype != torch.float32
            or partials.shape != (split_k, M, N)
            or not partials.is_contiguous()
        ):
            raise RuntimeError(
                "[FlyDSL gfx1250] partials must be a contiguous float32 "
                f"({split_k}, {M}, {N}) tensor, got {partials.dtype} "
                f"{tuple(partials.shape)} strides={tuple(partials.stride())}"
            )
    elif fused:
        partials = torch.empty(
            fused_splitk_partial_shape(M, N, tile_m, tile_n, split_k),
            dtype=torch.float32,
            device=Out.device,
        )
    elif split_k > 1:
        partials = torch.empty(
            (split_k, M, ldc), dtype=torch.float32, device=Out.device
        )
    gemm_out = Out if partials is None else partials
    out_is_f16 = 1 if out_dtype == "f16" else 0

    gemm_spec = (
        tile_m,
        tile_n,
        tile_k,
        m_warp,
        n_warp,
        out_is_f16,
        nb,
        cluster_m * cluster_n * (split_k if fused else 1) > 1,  # use_cluster
        cluster_n,
        False,  # is_mxscale
        SCALE_BLOCK_SIZE,
        split_k,
        fused,
        False,  # batched
        0,  # preload_ks
        False,  # a_preshuffle
        False,  # a_scale_preshuffled
        False,  # b_scale_32x32
        False,  # k_tail
    )
    stream = _fx.Stream(torch.cuda.current_stream(device=XQ.device))
    _run_compiled(
        gemm_a8w8_launcher.lazy(),
        _ptr_arg(gemm_out),
        _ptr_arg(XQ),
        _ptr_arg(WQ),
        _ptr_arg(sa),
        _ptr_arg(sb),
        M,
        stream,
        N,
        K,
        0,
        lda,
        ldc,
        _ptr_arg(Out),
        cluster_m,
        *gemm_spec[:15],
        1,  # batch (runtime)
        *gemm_spec[15:],
        _ptr_arg(Out),  # arg_scale_out
        specialization_key=(XQ.device, *gemm_spec),
    )
    if partials is not None and not fused and not defer_reduce:
        _launch_splitk_reduce(partials, Out, out_dtype, stream)
    return Out


def _launch_splitk_reduce(partials: Tensor, Out: Tensor, out_dtype: str, stream):
    """Sum the fp32 ``(split_k, M, ldc)`` partials into ``Out`` in split order."""
    split_k, M, ldc = partials.shape
    N = Out.shape[1]
    dense = ldc == N
    _run_compiled(
        splitk_reduce_launcher.lazy(split_k, out_dtype, "f32"),
        _ptr_arg(partials),
        _ptr_arg(Out),
        M * N if dense else N,
        1 if dense else M,
        ldc,
        M * ldc * partials.element_size(),
        stream,
    )


def reduce_splitk_partials_gfx1250(partials: Tensor, Out: Tensor) -> Tensor:
    """Finish a GEMM run with ``partials=``: reduce its contiguous fp32
    ``(split_k, M, N)`` partials into the dense ``(M, N)`` bf16/f16 ``Out`` with
    the same kernel the GEMM would have launched."""
    _lazy_import()
    if Out.device.type != "cuda" or partials.device != Out.device:
        raise ValueError("[FlyDSL gfx1250] partials and Out must be on the same GPU")
    out_dtype = _OUT_DTYPE_NAME.get(Out.dtype)
    if (
        out_dtype is None
        or partials.dim() != 3
        or partials.dtype != torch.float32
        or not partials.is_contiguous()
        or partials.shape[1:] != Out.shape
        or not Out.is_contiguous()
    ):
        raise RuntimeError(
            "[FlyDSL gfx1250] reduce needs contiguous float32 (split_k, M, N) "
            f"partials and a dense bf16/f16 (M, N) Out, got {partials.dtype} "
            f"{tuple(partials.shape)} and {Out.dtype} {tuple(Out.shape)}"
        )
    stream = _fx.Stream(torch.cuda.current_stream(device=Out.device))
    _launch_splitk_reduce(partials, Out, out_dtype, stream)
    return Out


# flydsl_bpreshuffle_wmma_t{tm}x{tn}x{tk}_mw{mw}_nw{nw}_nb{nb}_sk{sk}_cm{cm}_cn{cn}
_KERNEL_NAME_RE = re.compile(
    r"^flydsl_bpreshuffle_wmma_"
    r"t(?P<tile_m>\d+)x(?P<tile_n>\d+)x(?P<tile_k>\d+)_"
    r"mw(?P<m_warp>\d+)_nw(?P<n_warp>\d+)_"
    r"nb(?P<num_buffers>\d+)_sk(?P<split_k>\d+)_"
    r"cm(?P<cluster_m>\d+)_cn(?P<cluster_n>\d+)(?P<fused_splitk>_fsk)?$"
)


def parse_wmma_kernel_name(name: str):
    """Parse a flydsl_bpreshuffle_wmma_ kernelName into its config dict, or None."""
    m = _KERNEL_NAME_RE.fullmatch(name)
    if m is None:
        return None
    cfg = {k: int(v) for k, v in m.groupdict().items() if k != "fused_splitk"}
    cfg["fused_splitk"] = m["fused_splitk"] is not None
    return cfg


def run_gemm_a8w8_bpreshuffle_gfx1250(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    Out: Tensor,
    kernel_name: str,
    partials: Tensor | None = None,
) -> Tensor:
    """Dispatch entry: decode a tuned wmma kernelName and run the kernel.
    ``partials``: see ``run_preshuffle_gemm_a8_gfx1250``."""
    if kernel_name in K512_SWEEPS:
        if partials is not None:
            raise RuntimeError("[FlyDSL gfx1250] partials needs split_k > 1")
        tile_m, waves, sweep = K512_SWEEPS[kernel_name]
        if XQ.dim() != 2 or WQ.dim() != 2:
            raise ValueError(f"Invalid shape for {kernel_name}")
        m, k = XQ.shape
        n = WQ.shape[0]
        if (
            not k512_sweep_shape(m, n, k, sweep)
            or WQ.shape != (n, k)
            or Out.shape != (m, n)
        ):
            raise ValueError(f"Invalid shape for {kernel_name}")
        tensors = (Out, XQ, WQ, x_scale, w_scale)
        if not XQ.is_cuda or any(t.device != XQ.device for t in tensors):
            raise ValueError(
                "K512 PTPC inputs, scales and output must be on the same GPU"
            )
        # The tuned row is shared by different output dtypes and strides.
        if (
            get_gfx_runtime() == "gfx1250"
            and XQ.dtype == WQ.dtype == torch.float8_e4m3fn
            and Out.dtype == torch.bfloat16
            and x_scale.dtype == w_scale.dtype == torch.float32
            and x_scale.numel() == m
            and w_scale.numel() == n
            and sweep_tensors_supported(tensors)
        ):
            return run_n_sweep(
                tensors, tile_m=tile_m, m_warp=waves, sweep=sweep, scale_mode="ptpc"
            )
        from .gemm_tune.flydsl_gemm_a8w8_bpreshuffle_wmma_common import (
            default_kernel_name,
        )

        # Preserve the standard PTPC choice for tensors the sweep cannot handle.
        kernel_name = default_kernel_name(m, n, k)
        if kernel_name is None:
            raise ValueError(f"No generic PTPC kernel for M={m}, N={n}, K={k}")
    cfg = parse_wmma_kernel_name(kernel_name)
    if cfg is None:
        raise ValueError(f"[FlyDSL gfx1250] unrecognised kernelName: {kernel_name!r}")
    cluster_m = cfg["cluster_m"]
    if cfg["fused_splitk"] and XQ.dim() == 2:
        cluster_m = (
            resolve_cluster_m(XQ.shape[0], cfg["tile_m"], cluster_m) or cluster_m
        )
    return run_preshuffle_gemm_a8_gfx1250(
        XQ,
        WQ,
        x_scale,
        w_scale,
        Out,
        cfg["tile_m"],
        cfg["tile_n"],
        cfg["tile_k"],
        num_buffers=cfg["num_buffers"],
        split_k=cfg["split_k"],
        cluster_m=cluster_m,
        cluster_n=cfg["cluster_n"],
        m_warp=cfg["m_warp"],
        n_warp=cfg["n_warp"],
        fused_splitk=cfg["fused_splitk"],
        partials=partials,
    )
