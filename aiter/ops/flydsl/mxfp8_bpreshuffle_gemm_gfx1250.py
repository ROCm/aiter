# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx1250 FlyDSL backend for mxfp8_128 / mxfp8_32 bpreshuffle GEMM.

mxfp8_128: fp8 e4m3 activations/weights with fp8_e8m0 block scales over a
128-element block (distinct from the fp32-scale blockscale GEMM).

mxfp8_32: A scales are row-major ``(M, K//32)`` by default, optionally
32x4 shuffled; B scales are 32x4 shuffled ``(N, K//32)``, or row-major
``(N//32, K//32)`` with ``w_scale_32x32``.
"""

from __future__ import annotations

import functools
import re

import torch
from torch import Tensor

from aiter.aot.flydsl.aot_launch import aot_factory

from .kernels.gemm_common_gfx1250 import (
    L2_PREFETCH_LEAD,
    cluster_dims_valid,
    compute_kernel_k_pair,
    compute_l2_prefetch_cfg_valid,
    shared_buffer_limit,
)

_run_compiled = None
_ptr_arg = None
_fx = None

BLOCK_K = 128
MX32_BLOCK_K = 32
_BLOCK_N = 128
WMMA_NAME_PREFIX = "flydsl_mxfp8_128_bpreshuffle_wmma"
COMPUTE_WMMA_NAME_PREFIX = "flydsl_mxfp8_128_bpreshuffle_compute_wmma"
MX32_WMMA_NAME_PREFIX = "flydsl_mxfp8_32_bpreshuffle_wmma"
MX32_COMPUTE_WMMA_NAME_PREFIX = "flydsl_mxfp8_32_bpreshuffle_compute_wmma"
_SUPPORTED_NUM_BUFFERS = (2, 3, 4)
_OUT_DTYPE_NAME = {torch.bfloat16: "bf16", torch.float16: "f16"}
_MAX_SPLIT_K = 8


def _fused_splitk_ok(tile_m, cluster_m, cluster_n, split_k, compute_bound) -> bool:
    """Whether this launch can run the clustered fused split-K epilogue."""
    return bool(
        compute_bound
        and split_k > 1
        and tile_m % split_k == 0
        and cluster_m * cluster_n * split_k <= 16
    )


# AOT launcher factories, shared with the plain bpreshuffle and the batched
# wrappers. The kernel launchers take their Constexprs as launch arguments, so
# a factory takes none and every launch passes them in specialization_key. A
# factory imports its kernel module, so a launch served from the AOT cache
# (``factory.lazy()``) never does.
@aot_factory("gemm_a8w8_gfx1250")
@functools.cache
def gemm_a8w8_launcher():
    from .kernels.gemm_a8w8_gfx1250 import launch_gemm_a8w8

    return launch_gemm_a8w8


@aot_factory("shared_gate_up_gfx1250")
@functools.cache
def _shared_gate_up_launcher():
    from .kernels.gemm_a8w8_gfx1250 import launch_shared_gate_up

    return launch_shared_gate_up


@aot_factory("gemm_a8w8_256x256_gfx1250")
@functools.cache
def _gemm_a8w8_compute_bound_launcher():
    from .kernels.gemm_a8w8_256x256_gfx1250 import launch_gemm_a8w8_256x256

    return launch_gemm_a8w8_256x256


@aot_factory("gemm_a8w8_splitk_reduce_gfx1250")
@functools.cache
def splitk_reduce_launcher(split_k: int, out_dtype_str: str, partial_dtype_str: str):
    from .kernels.gemm_a8w8_splitk_reduce_gfx1250 import (
        compile_gemm_a8w8_splitk_reduce,
    )

    return compile_gemm_a8w8_splitk_reduce(
        split_k=split_k,
        out_dtype_str=out_dtype_str,
        partial_dtype_str=partial_dtype_str,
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


def _require_e8m0_scale(scale: Tensor, shape: tuple[int, int], name: str) -> Tensor:

    from aiter.utility import dtypes

    if tuple(scale.shape) != shape:
        raise RuntimeError(
            f"[FlyDSL gfx1250 mxfp8] {name} must have shape {shape}, "
            f"got {tuple(scale.shape)}"
        )
    if scale.dtype != dtypes.fp8_e8m0:
        raise RuntimeError(
            f"[FlyDSL gfx1250 mxfp8] {name} must be fp8_e8m0, got {scale.dtype}"
        )
    return scale


def check_persistent_n_tiles(
    persistent_n_tiles: int,
    N: int,
    tile_n: int,
    cluster_n: int,
    split_k: int,
    compute_bound: bool,
) -> None:
    """Validate a persistent (multi-tile-per-CTA) config against the shape."""
    if persistent_n_tiles < 1:
        raise RuntimeError(
            f"[FlyDSL gfx1250 mxfp8] persistent_n_tiles must be >= 1, "
            f"got {persistent_n_tiles}"
        )
    if persistent_n_tiles == 1:
        return
    if not compute_bound:
        raise RuntimeError(
            "[FlyDSL gfx1250 mxfp8] persistent_n_tiles>1 is compute-bound only"
        )
    if split_k != 1:
        raise RuntimeError(
            "[FlyDSL gfx1250 mxfp8] persistent_n_tiles>1 requires split_k=1"
        )
    n_tiles = N // tile_n
    if n_tiles % persistent_n_tiles or (n_tiles // persistent_n_tiles) % cluster_n:
        raise RuntimeError(
            f"[FlyDSL gfx1250 mxfp8] persistent_n_tiles={persistent_n_tiles} needs "
            f"N/tile_n={n_tiles} divisible by it and the quotient a multiple "
            f"of cluster_n={cluster_n}"
        )


def _can_store_c_vmem(
    data_ptr: int, ldc: int, wave_rows: int, element_size: int
) -> bool:
    # Vector stores require 16-byte base and row alignment; the buffer descriptor
    # holds a u32 byte count.
    row_bytes = ldc * element_size
    return (
        data_ptr % 16 == 0 and row_bytes % 16 == 0 and wave_rows * row_bytes < 1 << 32
    )


def _run_mxfp8_bpreshuffle_gemm_a8_gfx1250(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    Out: Tensor,
    tile_m: int,
    tile_n: int,
    tile_k: int,
    *,
    kernel_name: str,
    num_buffers: int = 2,
    m_warp: int = 2,
    n_warp: int = 2,
    cluster_m: int = 1,
    cluster_n: int = 1,
    split_k: int = 1,
    x_scale_transposed: bool = True,
    a_preshuffle: bool = False,
    a_scale_preshuffled: bool = False,
    persistent_n_tiles: int = 1,
    fused_splitk: bool = True,
    scale_block: int = BLOCK_K,
    w_scale_32x32: bool = False,
    batch: int = 1,
    y_scale_out: Tensor | None = None,
    m_run_cap: int = 32,
    c_vmem_store: bool = False,
    xcd_swizzle: int = 0,
    rotate_n: bool = False,
    n_major: bool = False,
    l2_prefetch: bool = False,
) -> Tensor:
    """Run the gfx1250 WMMA mxfp8_128 / mxfp8_32 bpreshuffle GEMM.

    XQ: ``(M, K)`` FP8 E4M3. WQ: ``(N, K)`` FP8 E4M3, already 16x16
    preshuffled. Out: ``(M, N)`` bf16/f16.

    ``scale_block=128``: x_scale ``(M, K//128)`` fp8_e8m0; when
    ``x_scale_transposed=True`` the backing storage is interpreted as
    ``(K//128, M)`` without copying. w_scale ``(N//128, K//128)`` fp8_e8m0
    dense row-major.

    ``scale_block=32``: x_scale ``(M, K//32)`` row-major by default, or
    ``(ceil(M/32)*32, K//32)`` in 32x4 shuffled storage when
    ``a_scale_preshuffled=True``. w_scale ``(N, K//32)`` is 32x4 shuffled, or
    ``(N//32, K//32)`` row-major with ``w_scale_32x32``. Both scales are fp8_e8m0.

    ``batch > 1`` (compute mxfp8_32, split_k 1): the operands are batch 0 of
    ``[M, batch, K]`` XQ / x_scale, ``[batch, N, K]`` WQ / w_scale and
    ``[M, batch, N]`` Out.

    ``y_scale_out`` (compute mxfp8_32, split_k 1, no persistent tiles): the
    epilogue quantizes C to group-32 MXFP8 instead of writing bf16. Out is then
    the e4m3 C and ``y_scale_out`` its row-major ``[M, Out.stride(0) // 32]``
    e8m0 scale.

    ``m_run_cap`` (compute kernels, kernelName ``_mr<n>``): the most M tiles
    one launch-grid row spans; 32 by default.

    ``c_vmem_store`` (kernelName ``_cv``; compute, nb2, ``_ps``, batch 1): the
    persistent C store goes through VMEM instead of TDM.

    ``xcd_swizzle`` (kernelName ``_xcd<n>``; compute, split_k 1, batch 1):
    remap launch tiles onto XCDs in contiguous blocks. ``n==1`` is that order
    only; ``n>=cluster_m`` (multiple of ``cluster_m``) also M-major-groups by
    ``n``.

    ``rotate_n`` (kernelName ``_rn``; compute, ``_ps``, batch 1): each cluster
    row starts its persistent N strip at a different tile.

    ``n_major`` (kernelName ``_nm``; compute, split_k 1, batch 1,
    non-persistent): remap launch clusters to traverse N before M while
    preserving each workgroup's intra-cluster position.

    ``l2_prefetch`` (kernelName ``_l2pf``; compute, non-persistent, split_k 1,
    mxfp8_32 with 32x32 ``w_scale``, no A preshuffle, ``tile_m < 256``, no
    ``_nm``): enable opt-in GL2 prefetching when runtime gating permits.
    """
    compute_bound = is_compute_wmma_kernel_name(kernel_name)
    fuse_quant = y_scale_out is not None
    # Constexpr launch arguments: the AOT cache compares them by value, where
    # False and 0 differ.
    a_preshuffle = bool(a_preshuffle)
    a_scale_preshuffled = bool(a_scale_preshuffled)
    w_scale_32x32 = bool(w_scale_32x32)
    persistent_n_tiles = int(persistent_n_tiles)
    m_run_cap = int(m_run_cap)
    c_vmem_store = bool(c_vmem_store)
    xcd_swizzle = int(xcd_swizzle)
    rotate_n = bool(rotate_n)
    n_major = bool(n_major)
    l2_prefetch = bool(l2_prefetch)
    if m_run_cap < 1 or m_run_cap & (m_run_cap - 1):
        raise RuntimeError(
            f"[FlyDSL gfx1250 mxfp8] m_run_cap (_mr) must be a power of two, "
            f"got {m_run_cap}"
        )
    if m_run_cap != 32 and not compute_bound:
        raise RuntimeError(
            "[FlyDSL gfx1250 mxfp8] m_run_cap (_mr) needs a compute-bound kernel"
        )
    if c_vmem_store and not (
        compute_bound
        and int(num_buffers) == 2
        and persistent_n_tiles > 1
        and int(split_k) == 1
        and batch == 1
        and tile_n // n_warp == 128
    ):
        raise RuntimeError(
            "[FlyDSL gfx1250 mxfp8] c_vmem_store (_cv) needs a compute-bound nb2 "
            "persistent (_ps) split_k=1 batch-1 kernel with warp_tile_n=128"
        )
    if xcd_swizzle and not (
        compute_bound
        and int(split_k) == 1
        and batch == 1
        and (
            xcd_swizzle == 1
            or (xcd_swizzle >= int(cluster_m) and xcd_swizzle % int(cluster_m) == 0)
        )
    ):
        raise RuntimeError(
            "[FlyDSL gfx1250 mxfp8] xcd_swizzle (_xcd) needs a compute-bound "
            f"split_k=1 batch-1 kernel and either 1 or a multiple of "
            f"cluster_m={cluster_m}"
        )
    if rotate_n and not (
        compute_bound
        and int(num_buffers) in (2, 4)
        and persistent_n_tiles > 1
        and int(split_k) == 1
        and batch == 1
    ):
        raise RuntimeError(
            "[FlyDSL gfx1250 mxfp8] rotate_n (_rn) needs a compute-bound nb2/nb4 "
            "persistent (_ps) split_k=1 batch-1 kernel"
        )
    if n_major and not (
        compute_bound and int(split_k) == 1 and batch == 1 and persistent_n_tiles == 1
    ):
        raise RuntimeError(
            "[FlyDSL gfx1250 mxfp8] n_major (_nm) needs a compute-bound "
            "split_k=1 batch-1 non-persistent kernel"
        )
    if l2_prefetch and not (
        compute_bound
        and compute_l2_prefetch_cfg_valid(
            tile_m,
            w_scale_32x32=w_scale_32x32,
            a_preshuffle=a_preshuffle,
            persistent_n_tiles=persistent_n_tiles,
            split_k=split_k,
            n_major=n_major,
        )
    ):
        raise RuntimeError(
            "[FlyDSL gfx1250 mxfp8] l2_prefetch (_l2pf) needs a compute-bound "
            "non-persistent split_k=1 mxfp8_32 kernel with 32x32 w_scale, "
            "no A preshuffle, tile_m<256 and no n_major"
        )
    mx32 = scale_block == MX32_BLOCK_K
    if not mx32 and scale_block != BLOCK_K:
        raise RuntimeError(
            f"[FlyDSL gfx1250 mxfp8] scale_block must be {BLOCK_K} or "
            f"{MX32_BLOCK_K}, got {scale_block}"
        )
    if a_scale_preshuffled and not mx32:
        raise RuntimeError("a_scale_preshuffled is supported only for mxfp8_32")
    if w_scale_32x32 and not mx32:
        raise RuntimeError("w_scale_32x32 is supported only for mxfp8_32")
    if batch > 1 and not (
        compute_bound
        and mx32
        and int(split_k) == 1
        and not a_preshuffle
        and not a_scale_preshuffled
    ):
        raise RuntimeError(
            "[FlyDSL gfx1250 mxfp8] batch > 1 needs a compute mxfp8_32 kernel "
            "with split_k=1 and row-major A and A scale"
        )
    if fuse_quant and not (
        compute_bound
        and mx32
        and int(split_k) == 1
        and int(persistent_n_tiles) == 1
        and not a_preshuffle
        and not a_scale_preshuffled
    ):
        raise RuntimeError(
            "[FlyDSL gfx1250 mxfp8] y_scale_out needs a compute mxfp8_32 kernel "
            "with split_k=1, no persistent tiles and row-major A and A scale"
        )

    if XQ.dim() != 2 or WQ.dim() != 2:
        raise RuntimeError(
            "[FlyDSL gfx1250 mxfp8] A/B must be 2-D, got "
            f"{tuple(XQ.shape)}, {tuple(WQ.shape)}"
        )
    if XQ.element_size() != 1 or WQ.element_size() != 1:
        raise RuntimeError("[FlyDSL gfx1250 mxfp8] A/B must be 1-byte fp8 storage")

    a_rows, K = XQ.shape
    M = Out.shape[0] if a_preshuffle else a_rows
    N = WQ.shape[0]
    if Out.shape != (M, N) or Out.device != XQ.device:
        raise ValueError(
            f"[FlyDSL gfx1250 mxfp8] expected Out ({M}, {N}) on {XQ.device}, "
            f"got {tuple(Out.shape)} on {Out.device}"
        )
    # A one-row view may have an arbitrary unused row stride.
    ldc = N if M == batch == 1 and not fuse_quant else Out.stride(0)
    if Out.stride(1) != 1 or not N <= ldc < 1 << 31:
        raise ValueError(
            f"[FlyDSL gfx1250 mxfp8] Out needs non-overlapping contiguous rows "
            f"and an int32 row stride, got strides={Out.stride()}"
        )
    if K != WQ.shape[1]:
        raise RuntimeError(
            f"[FlyDSL gfx1250 mxfp8] K mismatch: A.K={K} vs B.K={WQ.shape[1]}"
        )
    split_k = int(split_k)
    cluster_m = int(cluster_m)
    cluster_n = int(cluster_n)
    if split_k < 1:
        raise RuntimeError("split_k must be positive")
    if not cluster_dims_valid(cluster_m, cluster_n):
        raise RuntimeError(
            f"[FlyDSL gfx1250 mxfp8] cluster dimensions must be 1..15 with "
            f"cluster_m*cluster_n <= 16, got {cluster_m}x{cluster_n}"
        )
    if min(M, N, K, tile_m, tile_n, tile_k) < 1:
        raise RuntimeError("GEMM dimensions and tiles must be positive")

    if N % _BLOCK_N != 0 or K % BLOCK_K != 0:
        raise RuntimeError(
            f"[FlyDSL gfx1250 mxfp8] N/K must be multiples of "
            f"{_BLOCK_N}/{BLOCK_K}, got N={N}, K={K}"
        )
    if not n_grid_ok(
        N,
        tile_n,
        cluster_n,
        split_k,
        persistent_n_tiles,
        compute_bound and w_scale_32x32,
    ):
        raise RuntimeError(
            f"[FlyDSL gfx1250 mxfp8] N={N} must be a multiple of "
            f"tile_n*cluster_n={tile_n}*{cluster_n}={tile_n * cluster_n}"
        )
    if not cluster_m_grid_ok(M, tile_m, cluster_m):
        raise RuntimeError(
            f"[FlyDSL gfx1250 mxfp8] M={M} gives "
            f"ceil(M/tile_m)={(M + tile_m - 1) // tile_m} M-tiles, which is not a "
            f"multiple of cluster_m={cluster_m}; grid.x would be padded with "
            f"workgroups that own no M row and deadlock the cluster"
        )
    if K % tile_k != 0:
        raise RuntimeError(
            f"[FlyDSL gfx1250 mxfp8] K={K} not a multiple of tile_k={tile_k}"
        )

    out_dtype = "bf16" if fuse_quant else _OUT_DTYPE_NAME.get(Out.dtype)
    if fuse_quant and (
        Out.element_size() != 1
        or ldc % 32
        or y_scale_out.element_size() != 1
        or not y_scale_out.is_contiguous()
        or y_scale_out.numel() != M * (ldc // 32)
        or y_scale_out.data_ptr() % 8
    ):
        raise RuntimeError(
            "[FlyDSL gfx1250 mxfp8] the fused-quant Out must be 1-byte e4m3 "
            "with unit column stride and a row stride divisible by 32, and "
            f"y_scale_out {M * (ldc // 32)} contiguous 8-byte-aligned e8m0 "
            f"bytes; got Out {tuple(Out.shape)} {Out.dtype} "
            f"stride={tuple(Out.stride())}, y_scale_out "
            f"{tuple(y_scale_out.shape)} {y_scale_out.dtype}"
        )
    if out_dtype is None:
        raise RuntimeError(
            f"[FlyDSL gfx1250 mxfp8] unsupported out dtype {Out.dtype}; "
            "expected bf16/fp16"
        )

    if split_k > _MAX_SPLIT_K:
        raise RuntimeError(
            f"[FlyDSL gfx1250 mxfp8] split_k={split_k} exceeds the "
            f"supported maximum of {_MAX_SPLIT_K}"
        )

    nb = int(num_buffers)
    if nb not in _SUPPORTED_NUM_BUFFERS:
        raise RuntimeError(
            f"[FlyDSL gfx1250 mxfp8] num_buffers must be one of "
            f"{_SUPPORTED_NUM_BUFFERS}, got {nb}"
        )
    if K % (split_k * tile_k) != 0:
        raise RuntimeError(
            f"[FlyDSL gfx1250 mxfp8] K={K} must be divisible by "
            f"split_k*tile_k={split_k}*{tile_k}={split_k * tile_k}"
        )
    num_k_tiles = (K // split_k) // tile_k
    # Generic K=128 with two buffers uses only the prologue and drain.
    # Other configurations, including compute-bound kernels, keep their limits.
    min_k_tiles = 1 if not compute_bound and nb == 2 and K == tile_k == 128 else nb
    if num_k_tiles < min_k_tiles:
        raise RuntimeError(
            f"[FlyDSL gfx1250 mxfp8] {nb}-buffer pipeline needs >= {min_k_tiles} "
            f"K-tiles per split-k chunk, got {num_k_tiles}"
        )
    if compute_bound:
        k_pair = compute_kernel_k_pair(nb, tile_n, tile_m)
        if K // split_k < 512 or num_k_tiles % k_pair != 0:
            raise RuntimeError(
                f"[FlyDSL gfx1250 mxfp8 compute] each split needs at least "
                f"512 K elements and a whole K-pair; got K={K}, split_k={split_k}, "
                f"tile_k={tile_k}, K-pair={k_pair}"
            )
        k_tiles_class = compute_kernel_k_tiles_class(num_k_tiles)
        sa_panel_one = (
            not mx32
            or a_scale_preshuffled
            or (nb == 2 and (k_tiles_class == 0 or (k_tiles_class == 1 and rotate_n)))
            or (nb == 4 and (k_pair != 1 or k_tiles_class == 0))
        )
        if c_vmem_store and not sa_panel_one:
            raise RuntimeError(
                "[FlyDSL gfx1250 mxfp8] c_vmem_store (_cv) needs single-stage A-scale "
                f"relocation (got K={K}, k_tiles_class={k_tiles_class}, rotate_n={rotate_n})"
            )
        if rotate_n and not sa_panel_one:
            raise RuntimeError(
                "[FlyDSL gfx1250 mxfp8] rotate_n (_rn) needs single-stage A-scale "
                f"relocation (got nb={nb}, K={K}, k_tiles_class={k_tiles_class})"
            )
    # Both tuned and fallback kernels can request _cv. Use TDM for other layouts.
    if c_vmem_store:
        c_vmem_store = _can_store_c_vmem(
            Out.data_ptr(), ldc, tile_m // m_warp, Out.element_size()
        )
    # The row-wise split-K reduction uses 16-byte vector copies.
    if split_k > 1 and ldc != N and (ldc & 7 or N & 7):
        raise RuntimeError(
            f"[FlyDSL gfx1250 mxfp8] split_k>1 with padded Out rows needs "
            f"N and stride(0) to be multiples of 8, got N={N}, "
            f"stride(0)={ldc}"
        )

    check_persistent_n_tiles(
        persistent_n_tiles, N, tile_n, cluster_n, split_k, compute_bound
    )

    if mx32 and tile_n % 32 != 0:
        raise RuntimeError(
            f"[FlyDSL gfx1250 mxfp8_32] tile_n={tile_n} must be a multiple of 32 "
            "(one WMMA scale lane group per 32 columns)"
        )

    if a_preshuffle and a_rows != M + (M & 1):
        raise RuntimeError(
            f"[FlyDSL gfx1250 mxfp8] a_preshuffle needs A padded to an even "
            f"row count: Out gives M={M}, so A must have {M + (M & 1)} rows, got "
            f"{a_rows}.  The last A row pair is read whole, so an odd-M A buffer "
            "would be a short read; pad A (not x_scale, not Out) before shuffling."
        )

    if mx32:
        k_blocks = K // MX32_BLOCK_K
        a_rows = ((M + 31) // 32) * 32 if a_scale_preshuffled else M
        a_scale = _require_e8m0_scale(x_scale, (a_rows, k_blocks), "x_scale")
        b_rows = N // 32 if w_scale_32x32 else N
        b_scale = _require_e8m0_scale(w_scale, (b_rows, k_blocks), "w_scale")
        a_dense = (
            a_scale.is_contiguous()
            if batch == 1
            else a_scale.stride() == (batch * k_blocks, 1)
        )
        if not (a_dense and b_scale.is_contiguous()):
            raise RuntimeError(
                "[FlyDSL gfx1250 mxfp8_32] x_scale/w_scale must be contiguous"
            )
        stride_ascale_k = batch * k_blocks
    else:
        if not x_scale_transposed:
            raise RuntimeError(
                "[FlyDSL gfx1250 mxfp8] x_scale_transposed=False is not "
                "supported by the dedicated mxfp8_128 kernel (A-scale must be "
                "M-contiguous)"
            )
        k_blocks = K // BLOCK_K
        a_scale = _require_e8m0_scale(x_scale, (M, k_blocks), "x_scale")
        b_scale = _require_e8m0_scale(w_scale, (N // _BLOCK_N, k_blocks), "w_scale")
        stride_ascale_k = a_scale.stride(1) if a_scale.stride(0) == 1 else M

    if batch > 1 and (XQ.stride() != (batch * K, 1) or Out.stride() != (batch * N, 1)):
        raise RuntimeError(
            f"[FlyDSL gfx1250 mxfp8] batch > 1 needs XQ strides ({batch * K}, 1) "
            f"and Out strides ({batch * N}, 1), got {tuple(XQ.stride())} and "
            f"{tuple(Out.stride())}"
        )

    lda = XQ.stride(0)
    _lazy_import()
    torch_stream = torch.cuda.current_stream(device=XQ.device)
    stream = _fx.Stream(torch_stream)
    fused = bool(fused_splitk) and _fused_splitk_ok(
        tile_m, cluster_m, cluster_n, split_k, compute_bound
    )
    if fused:
        # One contiguous plane per split of an output tile, holding only the
        # peer rows -- the local stripe never leaves LDS.  Round M up for the
        # last tile; the output store's M bound masks its spare rows.
        partial_shape = (
            ((M + tile_m - 1) // tile_m) * (N // tile_n),
            split_k,
            tile_m - tile_m // split_k if split_k == 2 else tile_m,
            tile_n,
        )
    elif split_k > 1:
        partial_shape = (split_k, M, ldc)
    else:
        partial_shape = None
    partials = (
        None
        if partial_shape is None
        else torch.empty(partial_shape, dtype=torch.float32, device=Out.device)
    )
    gemm_out = Out if partials is None else partials
    out_is_f16 = 1 if out_dtype == "f16" else 0

    launch_args = (
        _ptr_arg(gemm_out),
        _ptr_arg(XQ),
        _ptr_arg(WQ),
        _ptr_arg(a_scale),
        _ptr_arg(b_scale),
        M,
        stream,
        N,
        K,
        stride_ascale_k,
        lda,
        ldc,
        tile_m,
        tile_n,
        tile_k,
        m_warp,
        n_warp,
        out_is_f16,
        nb,
        cluster_m,
        cluster_n,
        True,
    )
    # Dispatch through the cached CompiledFunction of each constexpr set: calling
    # the JitFunction re-derives its specialization on the host every launch.
    runtime_args, constexpr_args = launch_args[:12], launch_args[12:]
    if compute_bound:
        # A launch of one workgroup is no cluster: it runs the plain kernel.
        use_cluster = cluster_m * cluster_n * (split_k if fused else 1) > 1
        # Specialize two short-K cases in the existing constexpr cache key.
        if (
            w_scale_32x32
            and tile_m == tile_n == 256
            and nb == 4
            and batch == split_k == persistent_n_tiles == 1
            and not (a_preshuffle or a_scale_preshuffled or out_is_f16 or fuse_quant)
            and 8 < num_k_tiles <= 16
            and ((M + tile_m - 1) // tile_m) * (N // tile_n) >= 256
        ):
            k_tiles_class = -1
        elif (
            w_scale_32x32
            and tile_m == tile_n == tile_k == 128
            and nb == 4
            and cluster_n == 2
            and batch == split_k == persistent_n_tiles == 1
            and not (a_preshuffle or a_scale_preshuffled or out_is_f16)
            and not (n_major or xcd_swizzle)
            and num_k_tiles == 16
        ):
            k_tiles_class = -2
        specialization = (*constexpr_args[:7], use_cluster, constexpr_args[8]) + (
            scale_block,
            split_k,
            a_preshuffle,
            persistent_n_tiles,
            fused,
            a_scale_preshuffled,
            k_tiles_class,
            w_scale_32x32,
            batch > 1,
        )
        # Disable prefetch when fallback drops cluster_m below 2 or K is too
        # short to have in-bounds lookahead targets.
        l2_prefetch = (
            l2_prefetch
            and cluster_m >= 2
            and num_k_tiles > k_pair * nb + L2_PREFETCH_LEAD
            # Per-lane prefetch byte offsets are multiplied in i32 before
            # zero extension; keep a full tile within 32-bit unsigned range.
            and tile_n * K < 1 << 32
            and (batch == 1 or (tile_m - 1) * lda < 1 << 32)
        )
        tail = (
            fuse_quant,
            m_run_cap,
            c_vmem_store,
            xcd_swizzle,
            rotate_n,
            n_major,
            False,  # fuse_act_mul
            0.0,  # act_limit
            l2_prefetch,
        )
        _run_compiled(
            _gemm_a8w8_compute_bound_launcher.lazy(),
            *runtime_args,
            _ptr_arg(y_scale_out) if fuse_quant else _ptr_arg(Out),
            cluster_m,
            *specialization,
            batch,
            *tail,
            specialization_key=specialization + tail,
        )
    else:
        specialization = constexpr_args + (
            scale_block,
            split_k,
            False,  # batched
            0,  # preload_ks
            a_preshuffle,
            a_scale_preshuffled,
            w_scale_32x32,
        )
        _run_compiled(
            gemm_a8w8_launcher.lazy(),
            *launch_args,
            scale_block,
            split_k,
            False,  # batched
            0,  # preload_ks
            1,  # batch (runtime)
            a_preshuffle,
            a_scale_preshuffled,
            w_scale_32x32,  # b_scale_32x32
            False,  # k_tail
            _ptr_arg(Out),  # arg_scale_out
            specialization_key=specialization,
        )
    if partials is not None and not fused:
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
    return Out


BASE_NAME_SUFFIX_RE = (
    r"t(?P<tile_m>\d+)x(?P<tile_n>\d+)x(?P<tile_k>\d+)_"
    r"mw(?P<m_warp>\d+)_nw(?P<n_warp>\d+)_"
    r"nb(?P<num_buffers>\d+)_sk(?P<split_k>\d+)_"
    r"cm(?P<cluster_m>\d+)_cn(?P<cluster_n>\d+)"
)
NAME_SUFFIX_RE = (
    BASE_NAME_SUFFIX_RE + r"(?P<fused_splitk>_fsk)?"
    r"(?P<a_preshuffle>_apre)?"
    r"(?:_ps(?P<persistent_n_tiles>\d+))?"
    r"(?:_mr(?P<m_run_cap>\d+))?"
    r"(?:_xcd(?P<xcd_swizzle>\d+))?"
    r"(?P<c_vmem_store>_cv)?"
    r"(?P<rotate_n>_rn)?"
    r"(?P<n_major>_nm)?"
)
_COMPUTE_L2PF_RE = r"(?P<l2_prefetch>_l2pf)?"
_MX32_ASPRE_RE = r"(?P<a_scale_preshuffled>_aspre)?"
_KERNEL_NAME_RE = re.compile(rf"^{re.escape(WMMA_NAME_PREFIX)}_{NAME_SUFFIX_RE}")
_COMPUTE_KERNEL_NAME_RE = re.compile(
    rf"^{re.escape(COMPUTE_WMMA_NAME_PREFIX)}_{NAME_SUFFIX_RE}{_COMPUTE_L2PF_RE}"
)
# ``_l2pf`` is compute-bound only (before ``_aspre`` on mxfp8_32).
_MX32_KERNEL_NAME_RE = re.compile(
    rf"^{re.escape(MX32_WMMA_NAME_PREFIX)}_{NAME_SUFFIX_RE}{_MX32_ASPRE_RE}"
)
_MX32_COMPUTE_KERNEL_NAME_RE = re.compile(
    rf"^{re.escape(MX32_COMPUTE_WMMA_NAME_PREFIX)}_{NAME_SUFFIX_RE}"
    rf"{_COMPUTE_L2PF_RE}{_MX32_ASPRE_RE}"
)


def _parse_name(match):
    if match is None:
        return None
    groups = match.groupdict()
    a_preshuffle = groups.pop("a_preshuffle", None) is not None
    a_scale_preshuffled = groups.pop("a_scale_preshuffled", None) is not None
    fused_splitk = groups.pop("fused_splitk", None) is not None
    c_vmem_store = groups.pop("c_vmem_store", None) is not None
    rotate_n = groups.pop("rotate_n", None) is not None
    n_major = groups.pop("n_major", None) is not None
    l2_prefetch = groups.pop("l2_prefetch", None) is not None
    persistent_n_tiles = groups.pop("persistent_n_tiles", None)
    m_run_cap = groups.pop("m_run_cap", None)
    xcd_swizzle = groups.pop("xcd_swizzle", None)
    cfg = {key: int(value) for key, value in groups.items()}
    cfg["a_preshuffle"] = a_preshuffle
    cfg["a_scale_preshuffled"] = a_scale_preshuffled
    cfg["fused_splitk"] = fused_splitk
    cfg["persistent_n_tiles"] = int(persistent_n_tiles) if persistent_n_tiles else 1
    cfg["m_run_cap"] = int(m_run_cap) if m_run_cap else 32
    cfg["xcd_swizzle"] = int(xcd_swizzle) if xcd_swizzle else 0
    cfg["c_vmem_store"] = c_vmem_store
    cfg["rotate_n"] = rotate_n
    cfg["n_major"] = n_major
    cfg["l2_prefetch"] = l2_prefetch
    return cfg


def parse_wmma_kernel_name(name: str):
    """Parse a generic or compute-bound mxfp8_128 kernelName."""
    return _parse_name(
        _COMPUTE_KERNEL_NAME_RE.fullmatch(name) or _KERNEL_NAME_RE.fullmatch(name)
    )


def parse_mxfp8_32_wmma_kernel_name(name: str):
    """Parse a generic or compute-bound mxfp8_32 kernelName."""
    return _parse_name(
        _MX32_COMPUTE_KERNEL_NAME_RE.fullmatch(name)
        or _MX32_KERNEL_NAME_RE.fullmatch(name)
    )


def compute_kernel_k_tiles_class(num_k_tiles: int) -> int:
    """K-loop length bucket of the compute-bound kernel: 0 for <= 16 K-tiles
    per split, 1 for <= 64, 2 above."""
    return 0 if num_k_tiles <= 16 else (1 if num_k_tiles <= 64 else 2)


def cluster_m_grid_ok(M: int, tile_m: int, cluster_m: int) -> bool:
    """Whether ``M`` fills every cluster row of the launch grid."""
    if M <= 0 or tile_m <= 0 or cluster_m < 1:
        return False
    m_blocks = (M + tile_m - 1) // tile_m
    return m_blocks % cluster_m == 0


def cluster_n_pads(
    N: int,
    tile_n: int,
    cluster_n: int,
    split_k: int,
    persistent_n_tiles: int,
    can_pad: bool,
) -> bool:
    """Whether grid.y is padded to whole cluster columns; padded workgroups
    multicast their A, load zero B and store nothing (TDM clamps)."""
    return (
        can_pad
        and split_k == 1
        and persistent_n_tiles == 1
        and cluster_n > 1
        and N % tile_n == 0
    )


def n_grid_ok(
    N: int,
    tile_n: int,
    cluster_n: int,
    split_k: int = 1,
    persistent_n_tiles: int = 1,
    can_pad: bool = False,
) -> bool:
    """Whether ``N`` is a multiple of ``tile_n * cluster_n`` or ``grid.y`` can be
    padded to whole cluster columns (see ``cluster_n_pads``)."""
    return N % (tile_n * cluster_n) == 0 or cluster_n_pads(
        N, tile_n, cluster_n, split_k, persistent_n_tiles, can_pad
    )


@functools.lru_cache(maxsize=1024)
def resolve_cluster_m(M: int, tile_m: int, cluster_m: int) -> int | None:
    """The tuned cluster_m if it tiles M, else the largest power of two that does."""
    for cm in range(max(1, int(cluster_m)), 0, -1):
        if (cm == cluster_m or not cm & (cm - 1)) and cluster_m_grid_ok(M, tile_m, cm):
            return cm
    return None


@functools.lru_cache(maxsize=1024)
def is_compute_wmma_kernel_name(name: str) -> bool:
    """Return whether ``name`` selects the compute-bound implementation."""
    return (
        _COMPUTE_KERNEL_NAME_RE.fullmatch(name) is not None
        or _MX32_COMPUTE_KERNEL_NAME_RE.fullmatch(name) is not None
    )


@functools.lru_cache(maxsize=1024)
def _resolved_wmma_config(
    kernel_name: str, true_m: int, allow_cluster_m_fallback: bool, mx32: bool
) -> tuple[tuple[str, int | bool], ...]:
    """Parsed kernelName with its cluster_m fitted to M, cached off the hot path."""
    parse = parse_mxfp8_32_wmma_kernel_name if mx32 else parse_wmma_kernel_name
    cfg = parse(kernel_name)
    tag = "mxfp8_32" if mx32 else "mxfp8_128"
    if cfg is None:
        raise ValueError(
            f"[FlyDSL gfx1250 {tag}] unrecognised kernelName: {kernel_name!r}"
        )
    if allow_cluster_m_fallback:
        cfg["cluster_m"] = (
            resolve_cluster_m(true_m, cfg["tile_m"], cfg["cluster_m"])
            or cfg["cluster_m"]
        )
    return tuple(cfg.items())


def run_gemm_a8w8_mxfp8_128_bpreshuffle_gfx1250(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    Out: Tensor,
    kernel_name: str,
    a_is_preshuffled: bool = False,
    allow_cluster_m_fallback: bool = True,
) -> Tensor:
    """Decode a tuned kernelName and dispatch its internal implementation."""
    # Out always carries true M; a preshuffled XQ may include one pad row.
    cfg = dict(
        _resolved_wmma_config(
            kernel_name, Out.shape[0], allow_cluster_m_fallback, False
        )
    )
    if cfg["a_preshuffle"] and not a_is_preshuffled:
        raise ValueError(
            f"[FlyDSL gfx1250 mxfp8_128] kernelName {kernel_name!r} selects "
            "a_preshuffle, but the caller did not declare a preshuffled A. The "
            "tuned-config dispatch forwards the model's row-major activation, so "
            "this kernel would read it as (2, 128)-tiled and return wrong results. "
            "Feed it shuffle_mxfp8fp4_a(A) and pass a_is_preshuffled=True, or "
            "call gemm_a8w8_blockscale_abpreshuffle, to opt in."
        )
    return _run_mxfp8_bpreshuffle_gemm_a8_gfx1250(
        XQ,
        WQ,
        x_scale,
        w_scale,
        Out,
        cfg["tile_m"],
        cfg["tile_n"],
        cfg["tile_k"],
        kernel_name=kernel_name,
        num_buffers=cfg["num_buffers"],
        split_k=cfg["split_k"],
        cluster_m=cfg["cluster_m"],
        cluster_n=cfg["cluster_n"],
        m_warp=cfg["m_warp"],
        n_warp=cfg["n_warp"],
        x_scale_transposed=True,
        a_preshuffle=cfg["a_preshuffle"],
        fused_splitk=cfg["fused_splitk"],
        persistent_n_tiles=cfg["persistent_n_tiles"],
        m_run_cap=cfg["m_run_cap"],
        c_vmem_store=cfg["c_vmem_store"],
        xcd_swizzle=cfg["xcd_swizzle"],
        rotate_n=cfg["rotate_n"],
        n_major=cfg["n_major"],
        l2_prefetch=cfg["l2_prefetch"],
    )


def run_gemm_a8w8_mxfp8_32_bpreshuffle_gfx1250(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    Out: Tensor,
    kernel_name: str,
    a_scale_preshuffled: bool = False,
    w_scale_32x32: bool = False,
    batch: int = 1,
    y_scale_out: Tensor | None = None,
) -> Tensor:
    """Decode a tuned mxfp8_32 kernelName and run it.

    x_scale is row-major by default, or 32x4 shuffled with
    ``a_scale_preshuffled=True`` and an ``_aspre`` kernelName suffix.
    w_scale is 32x4 shuffled, or row-major 32x32 blocks with
    ``w_scale_32x32``; WQ is 16x16 preshuffled. ``batch`` and
    ``y_scale_out``: see ``_run_mxfp8_bpreshuffle_gemm_a8_gfx1250``.
    """
    cfg = dict(_resolved_wmma_config(kernel_name, Out.shape[0], True, True))
    if cfg["a_preshuffle"]:
        raise ValueError(
            f"[FlyDSL gfx1250 mxfp8_32] a_preshuffle is not supported: {kernel_name!r}"
        )
    if cfg["a_scale_preshuffled"] != a_scale_preshuffled:
        raise ValueError("a_scale_preshuffled must match the kernelName _aspre suffix")
    return _run_mxfp8_bpreshuffle_gemm_a8_gfx1250(
        XQ,
        WQ,
        x_scale,
        w_scale,
        Out,
        cfg["tile_m"],
        cfg["tile_n"],
        cfg["tile_k"],
        kernel_name=kernel_name,
        num_buffers=cfg["num_buffers"],
        split_k=cfg["split_k"],
        cluster_m=cfg["cluster_m"],
        cluster_n=cfg["cluster_n"],
        m_warp=cfg["m_warp"],
        n_warp=cfg["n_warp"],
        fused_splitk=cfg["fused_splitk"],
        persistent_n_tiles=cfg["persistent_n_tiles"],
        m_run_cap=cfg["m_run_cap"],
        c_vmem_store=cfg["c_vmem_store"],
        xcd_swizzle=cfg["xcd_swizzle"],
        rotate_n=cfg["rotate_n"],
        n_major=cfg["n_major"],
        l2_prefetch=cfg["l2_prefetch"],
        scale_block=MX32_BLOCK_K,
        a_scale_preshuffled=a_scale_preshuffled,
        w_scale_32x32=w_scale_32x32,
        batch=batch,
        y_scale_out=y_scale_out,
    )


def prepare_shared_gate_up_gfx1250(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    Out: Tensor,
    tile: tuple[int, int, int, int],
    *,
    y_scale_out: Tensor,
):
    """Validate fixed gate/up buffers once. Resolve pointers on each launch."""
    device = XQ.device
    m, k = XQ.shape
    n = WQ.shape[0]
    tm, tn, tk, nb = tile
    if (
        min(m, n, k, tm, tn, tk) <= 0
        or tn % 64
        or n % tn
        or k % tk
        or k % 32
        or nb not in _SUPPORTED_NUM_BUFFERS
        or nb > shared_buffer_limit(k, tk, inline=False)
        or WQ.shape != (n, k)
        or Out.shape != (m, n // 2)
        or y_scale_out.shape != (m, n // 64)
        or y_scale_out.element_size() != 1
        or y_scale_out.data_ptr() % 8
        or not XQ.is_cuda
        or any(t.dtype != torch.float8_e4m3fn for t in (XQ, WQ, Out))
        or any(
            t.device != device or not t.is_contiguous()
            for t in (XQ, WQ, x_scale, w_scale, Out, y_scale_out)
        )
    ):
        raise ValueError("invalid shared gate/up tile or prepared buffers")
    k_blocks = k // MX32_BLOCK_K
    _require_e8m0_scale(x_scale, (m, k_blocks), "x_scale")
    b_scale_32x32 = w_scale.shape != (n, k_blocks)
    _require_e8m0_scale(w_scale, (n // 32 if b_scale_32x32 else n, k_blocks), "w_scale")
    _lazy_import()
    # Four waves, no cluster, MXFP8 inputs.
    spec = (tm, tn, tk, 2, 2, 0, nb, 1, 1, True, b_scale_32x32)
    launcher = _shared_gate_up_launcher.lazy()
    lda, ldc = XQ.stride(0), Out.stride(0)

    def launch(stream, act, limit, beta, linear_beta):
        _run_compiled(
            launcher,
            _ptr_arg(Out),
            _ptr_arg(XQ),
            _ptr_arg(WQ),
            _ptr_arg(x_scale),
            _ptr_arg(w_scale),
            m,
            stream,
            n,
            k,
            k_blocks,
            lda,
            ldc,
            *spec,
            _ptr_arg(y_scale_out),
            act,
            limit,
            beta,
            linear_beta,
            specialization_key=spec + (act, device),
        )

    return launch
