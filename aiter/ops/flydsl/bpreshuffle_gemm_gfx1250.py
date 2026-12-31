# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx1250 (WMMA) backend for the FlyDSL a8w8 bpreshuffle GEMM."""

from __future__ import annotations

import re

import torch
from torch import Tensor

from ...utility.graph_alloc import capture_scoped_cache, persistent_alloc
from .mxfp8_bpreshuffle_gemm_gfx1250 import BLOCK_K as SCALE_BLOCK_SIZE
from .mxfp8_bpreshuffle_gemm_gfx1250 import (
    _gemm_a8w8_compute_bound_launcher,
    check_persistent_n_tiles,
    compute_kernel_k_pair,
    compute_kernel_k_tiles_class,
    gemm_a8w8_launcher,
    resolve_cluster_m,
    splitk_reduce_launcher,
)

# Lazily bound flydsl symbols (kept out of import path when flydsl is absent).
_run_compiled = None
_ptr_arg = None
_fx = None

_WMMA_K = 128
_SUPPORTED_NUM_BUFFERS = (2, 3, 4)
_OUT_DTYPE_NAME = {torch.bfloat16: "bf16", torch.float16: "f16"}
_MAX_SPLIT_K = 8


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
    partials: Tensor | None = None,
) -> Tensor:
    """Run the gfx1250 WMMA a8w8 bpreshuffle (ptpc) GEMM; writes into ``Out``.

    XQ: (M, K) FP8 E4M3. WQ: (N, K) FP8 E4M3, 16x16 ``shuffle_weight``.
    x_scale: per-token fp32 ``(M,)`` or ``(M, 1)``. w_scale: per-channel fp32
    ``(N,)`` or ``(N, 1)``. ``Out``: (M, N) bf16/f16.

    ``partials``, for ``split_k > 1`` and a dense ``Out`` only: a contiguous fp32
    ``(split_k, M, N)`` buffer that receives the split-K partials, which are then
    left unreduced -- ``Out`` is not written. ``reduce_splitk_partials_gfx1250``
    (or a consumer that sums them the same way) finishes the GEMM.
    """
    _lazy_import()

    if XQ.dim() != 2 or WQ.dim() != 2:
        raise RuntimeError(
            f"[FlyDSL gfx1250] A/B must be 2-D, got {tuple(XQ.shape)}, {tuple(WQ.shape)}"
        )
    if XQ.element_size() != 1 or WQ.element_size() != 1:
        raise RuntimeError("[FlyDSL gfx1250] A/B must be 1-byte fp8 storage")

    M, K = XQ.shape
    N = WQ.shape[0]
    if K != WQ.shape[1]:
        raise RuntimeError(f"[FlyDSL gfx1250] K mismatch: A.K={K} vs B.K={WQ.shape[1]}")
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
    if split_k > 1:
        if Out.stride(1) != 1:
            raise RuntimeError(
                "[FlyDSL gfx1250] split_k>1 needs contiguous Out rows, got "
                f"strides={tuple(Out.stride())} for {M}x{N}"
            )
        # A padded row stride is reduced row-by-row, so each row start must keep
        # the 16B alignment the vectorised copy needs.
        if Out.stride(0) != N and (Out.stride(0) & 7 or N & 7):
            raise RuntimeError(
                f"[FlyDSL gfx1250] split_k>1 with padded Out rows needs N and "
                f"stride(0) to be multiples of 8, got N={N}, "
                f"stride(0)={Out.stride(0)}"
            )

    sa = _as_1d_fp32(x_scale, M, "x_scale")
    sb = _as_1d_fp32(w_scale, N, "w_scale")

    lda = XQ.stride(0)
    ldc = Out.stride(0)
    defer_reduce = partials is not None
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
        cluster_m,
        cluster_n,
        False,  # is_mxscale
        SCALE_BLOCK_SIZE,
        split_k,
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
        *gemm_spec[:14],
        1,  # batch (runtime)
        *gemm_spec[14:],
        _ptr_arg(Out),  # arg_scale_out
        specialization_key=gemm_spec,
    )
    if partials is not None and not defer_reduce:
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
    r"cm(?P<cluster_m>\d+)_cn(?P<cluster_n>\d+)$"
)


def parse_wmma_kernel_name(name: str):
    """Parse a flydsl_bpreshuffle_wmma_ kernelName into its config dict, or None."""
    m = _KERNEL_NAME_RE.fullmatch(name)
    return {k: int(v) for k, v in m.groupdict().items()} if m else None


# flydsl_bpreshuffle_compute_wmma_t{tm}x{tn}x{tk}_mw{mw}_nw{nw}_nb{nb}_sk1_cm{cm}_cn{cn}
# and an optional _ps{ps}: the compute-bound mxfp8_128 kernel in its ptpc mode (split_k 1
# only), a workgroup computing ps N tiles one after the other.
_COMPUTE_KERNEL_NAME_RE = re.compile(
    r"^flydsl_bpreshuffle_compute_wmma_"
    r"t(?P<tile_m>\d+)x(?P<tile_n>\d+)x(?P<tile_k>\d+)_"
    r"mw(?P<m_warp>\d+)_nw(?P<n_warp>\d+)_"
    r"nb(?P<num_buffers>\d+)_sk1_"
    r"cm(?P<cluster_m>\d+)_cn(?P<cluster_n>\d+)(?:_ps(?P<persistent_n_tiles>\d+))?$"
)
# (tile_m, tile_n, tile_k, m_warp, n_warp, num_buffers) the compute-bound kernel builds.
_COMPUTE_PROFILES = (
    (256, 256, 128, 2, 2, 4),
    (256, 256, 128, 2, 2, 2),
    (128, 128, 128, 2, 2, 4),
    (128, 256, 128, 2, 2, 4),
    (128, 256, 128, 2, 2, 3),
)


def parse_compute_wmma_kernel_name(name: str):
    """Parse a flydsl_bpreshuffle_compute_wmma_ kernelName, or None."""
    m = _COMPUTE_KERNEL_NAME_RE.fullmatch(name)
    return {k: int(v or 1) for k, v in m.groupdict().items()} if m else None


@capture_scoped_cache
def _unit_e8m0_keyed(device: torch.device, stream_id: int, size: int) -> Tensor:
    with persistent_alloc(device):
        return torch.full((size,), 127, dtype=torch.uint8, device=device)


def _unit_e8m0(device: torch.device, numel: int) -> Tensor:
    """At least ``numel`` e8m0 bytes of 127 (2^0): any prefix is an all-ones block
    scale. Rounded up so that one buffer serves every M <= 16384 at K <= 8192."""
    size = max(1 << 20, 1 << max(numel - 1, 1).bit_length())
    stream = torch.cuda.current_stream(device)
    return _unit_e8m0_keyed(device, stream.cuda_stream, size)


def run_compute_ptpc_gemm_a8_gfx1250(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    Out: Tensor,
    tile_m: int,
    tile_n: int,
    tile_k: int,
    *,
    num_buffers: int,
    m_warp: int = 2,
    n_warp: int = 2,
    cluster_m: int = 1,
    cluster_n: int = 1,
    persistent_n_tiles: int = 1,
) -> Tensor:
    """``run_preshuffle_gemm_a8_gfx1250`` on the compute-bound 256x256 / 128x256
    kernel (split_k 1); writes into ``Out``.

    The kernel's block-128 K loop runs on unit e8m0 scales, so every scaled WMMA
    multiplies by exactly 1, and its epilogue applies ``w_scale`` then ``x_scale``
    as the ptpc kernel does: per K block of 128 the accumulation order is the same,
    so the output is bitwise that of a split_k 1 ptpc kernel. ``cluster_m`` is
    fitted to M (``resolve_cluster_m``); ``cluster_n * persistent_n_tiles`` must divide
    N / tile_n.
    """
    _lazy_import()

    if XQ.dim() != 2 or WQ.dim() != 2:
        raise RuntimeError(
            f"[FlyDSL gfx1250] A/B must be 2-D, got {tuple(XQ.shape)}, {tuple(WQ.shape)}"
        )
    if XQ.dtype != torch.float8_e4m3fn or WQ.dtype != XQ.dtype:
        raise ValueError("The compute-bound PTPC path needs E4M3 FP8 operands")
    if any(t.device != XQ.device for t in (WQ, x_scale, w_scale, Out)):
        raise ValueError("PTPC inputs, scales and output must share a device")
    if not WQ.is_contiguous() or WQ.data_ptr() % 16:
        raise ValueError("Preshuffled weights must be contiguous and 16-byte aligned")
    M, K = XQ.shape
    N = WQ.shape[0]
    if K != WQ.shape[1]:
        raise RuntimeError(f"[FlyDSL gfx1250] K mismatch: A.K={K} vs B.K={WQ.shape[1]}")
    nb = int(num_buffers)
    profile = (tile_m, tile_n, tile_k, m_warp, n_warp, nb)
    if profile not in _COMPUTE_PROFILES:
        raise RuntimeError(f"[FlyDSL gfx1250 compute] no kernel for profile {profile}")
    num_k_tiles = K // tile_k
    if (
        K % tile_k
        or K < 512
        or num_k_tiles < nb
        or num_k_tiles % compute_kernel_k_pair(nb, tile_n, tile_m)
    ):
        raise RuntimeError(
            f"[FlyDSL gfx1250 compute] K={K} needs >= 512, whole tile_k={tile_k} "
            f"K-pairs and >= {nb} K-tiles"
        )
    if (
        not 1 <= cluster_n < 16
        or N % (tile_n * cluster_n)
        or cluster_m * cluster_n > 16
    ):
        raise RuntimeError(
            f"[FlyDSL gfx1250 compute] N={N} must be a multiple of tile_n*cluster_n="
            f"{tile_n}*{cluster_n}, and cluster_m*cluster_n <= 16 (cluster_m="
            f"{cluster_m})"
        )
    check_persistent_n_tiles(persistent_n_tiles, N, tile_n, cluster_n, 1, True)
    out_dtype = _OUT_DTYPE_NAME.get(Out.dtype)
    if out_dtype is None:
        raise RuntimeError(
            f"[FlyDSL gfx1250] unsupported out dtype {Out.dtype}; expected bf16/fp16"
        )
    # The TDM moves whole 16-byte rows of A and C.
    if (
        tuple(Out.shape) != (M, N)
        or XQ.stride(1) != 1
        or Out.stride(1) != 1
        or XQ.stride(0) % 16
        or Out.stride(0) % 8
        or XQ.data_ptr() % 16
        or Out.data_ptr() % 16
    ):
        raise RuntimeError(
            f"[FlyDSL gfx1250 compute] needs a ({M}, {N}) Out and 16-byte aligned "
            f"unit-stride rows, got XQ strides {tuple(XQ.stride())}, Out "
            f"{tuple(Out.shape)} strides {tuple(Out.stride())}"
        )
    sa = _as_1d_fp32(x_scale, M, "x_scale")
    sb = _as_1d_fp32(w_scale, N, "w_scale")
    if M == 0:
        return Out
    cluster_m = resolve_cluster_m(M, tile_m, cluster_m)
    if cluster_m is None:
        raise ValueError("No cluster geometry tiles this M")

    k_blocks = K // SCALE_BLOCK_SIZE
    # A reads (K/128, M), B (N/128, K/128): one buffer serves both. Every byte is the
    # same, so A's rows may start on cache lines whatever M is.
    a_stride = (M + 127) // 128 * 128
    unit = _unit_e8m0(
        XQ.device, max(k_blocks * a_stride, (N // SCALE_BLOCK_SIZE) * k_blocks)
    )
    specialization = (
        tile_m,
        tile_n,
        tile_k,
        m_warp,
        n_warp,
        1 if out_dtype == "f16" else 0,
        nb,
        cluster_m * cluster_n > 1,  # use_cluster
        cluster_n,
        SCALE_BLOCK_SIZE,
        1,  # split_k
        False,  # a_preshuffle
        persistent_n_tiles,
        False,  # fused_splitk
        False,  # a_scale_preshuffled
        compute_kernel_k_tiles_class(num_k_tiles),
        False,  # b_scale_32x32
        False,  # batched
    )
    # Keep the launch and cache key in the same order as the MXFP8 wrapper.
    tail = (
        False,  # fuse_quant_out
        32,  # m_run_cap
        False,  # c_vmem_store
        0,  # xcd_swizzle
        False,  # rotate_n
        False,  # n_major
        False,  # fuse_act_mul
        0.0,  # act_limit
        False,  # l2_prefetch
        True,  # ptpc
    )
    stream = _fx.Stream(torch.cuda.current_stream(device=XQ.device))
    _run_compiled(
        _gemm_a8w8_compute_bound_launcher.lazy(),
        _ptr_arg(Out),
        _ptr_arg(XQ),
        _ptr_arg(WQ),
        _ptr_arg(unit),  # A and B block scales
        _ptr_arg(sb),
        M,
        stream,
        N,
        K,
        a_stride,  # stride_ascale_k
        XQ.stride(0),
        Out.stride(0),
        _ptr_arg(sa),
        cluster_m,
        *specialization,
        1,  # batch
        *tail,
        specialization_key=specialization + tail,
    )
    return Out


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
    cfg = parse_wmma_kernel_name(kernel_name)
    if cfg is None:
        compute = parse_compute_wmma_kernel_name(kernel_name)
        if compute is None:
            raise ValueError(
                f"[FlyDSL gfx1250] unrecognised kernelName: {kernel_name!r}"
            )
        if partials is not None:
            raise RuntimeError(
                f"[FlyDSL gfx1250] partials needs split_k > 1, got {kernel_name!r}"
            )
        return run_compute_ptpc_gemm_a8_gfx1250(
            XQ, WQ, x_scale, w_scale, Out, **compute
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
        cluster_m=cfg["cluster_m"],
        cluster_n=cfg["cluster_n"],
        m_warp=cfg["m_warp"],
        n_warp=cfg["n_warp"],
        partials=partials,
    )
