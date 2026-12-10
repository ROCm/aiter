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

from .aot_launch import aot_factory

_run_compiled = None
_ptr_arg = None
_data_ptr = None
_fx = None

BLOCK_K = 128
MX32_BLOCK_K = 32
_BLOCK_N = 128
WMMA_NAME_PREFIX = "flydsl_mxfp8_128_bpreshuffle_wmma"
SWEEP_WMMA_NAME_PREFIX = "flydsl_mxfp8_128_bpreshuffle_sweep_wmma"
K128_SWEEP_NAME = SWEEP_WMMA_NAME_PREFIX + "_t512x128x128_mw8_nw1_nb2_sk1_cm1_cn1_ps12"
_K128_GENERIC_NAME = WMMA_NAME_PREFIX + "_t256x128x128_mw4_nw1_nb2_sk1_cm1_cn1"
_K128_LEGACY_SUFFIXES = (
    "_t512x128x128_mw8_nw1_nb2_sk1_cm1_cn1_ps12",
    "_t256x128x128_mw8_nw1_nb3_sk1_cm1_cn1_ps24",
)
_K128_LEGACY_NAMES = {
    WMMA_NAME_PREFIX + s: K128_SWEEP_NAME for s in _K128_LEGACY_SUFFIXES
}
_K128_LEGACY_NAMES.update(
    {
        WMMA_NAME_PREFIX + s.replace("_ps", "_apre_ps"): _K128_GENERIC_NAME + "_apre"
        for s in _K128_LEGACY_SUFFIXES
    }
)
COMPUTE_WMMA_NAME_PREFIX = "flydsl_mxfp8_128_bpreshuffle_compute_wmma"
MX32_WMMA_NAME_PREFIX = "flydsl_mxfp8_32_bpreshuffle_wmma"
MX32_COMPUTE_WMMA_NAME_PREFIX = "flydsl_mxfp8_32_bpreshuffle_compute_wmma"
_SUPPORTED_NUM_BUFFERS = (2, 3, 4)
_OUT_DTYPE_NAME = {torch.bfloat16: "bf16", torch.float16: "f16"}
_MAX_SPLIT_K = 8
MAX_GENERIC_SPLIT_K = 16  # the 16-workgroup cluster limit
# UNROLL and MAX_PARTIAL_VECTORS of splitk_fused_epilogue_gfx1250, kept here so the
# tuners can import this module without FlyDSL.
_FUSED_UNROLL = 32
_FUSED_MAX_PARTIAL_VECTORS = 128


def fused_splitk_ok(
    tile_m, tile_n, m_warp, n_warp, cluster_m, cluster_n, split_k
) -> bool:
    """Whether the row-stripe epilogue fits the K splits of a tile (fused split-K).

    The epilogue wraps peer stripes with ``& (split_k - 1)``, so only 2/4/8 splits qualify,
    and it stores whole passes of ``rows_per_iter * unroll`` rows, so a stripe taller than
    one row pass must be a whole number of passes. Its load batch is sized per 128
    threads, so at least four waves are needed.
    """
    waves, lanes_per_row = m_warp * n_warp, tile_n // 4
    if waves < 4:
        return False
    rows_per_iter, reduce_m = waves * 32 // lanes_per_row, tile_m // split_k
    partial_vectors = _FUSED_MAX_PARTIAL_VECTORS // (waves * 32 // 128)
    unroll = max(
        1,
        min(
            _FUSED_UNROLL, partial_vectors // split_k, reduce_m // max(1, rows_per_iter)
        ),
    )
    # The TDM stores of the peer rows (and of the reduced rows past split_k 2)
    # cut their rows evenly over the waves.
    tdm_rows = (tile_m - reduce_m, *(() if split_k == 2 else (reduce_m,)))
    return bool(
        split_k in (2, 4, 8)
        and tile_m % split_k == 0
        and cluster_m * cluster_n * split_k <= 16
        and waves * 32 % lanes_per_row == 0
        and (reduce_m < rows_per_iter or reduce_m % (rows_per_iter * unroll) == 0)
        and all(rows % waves == 0 for rows in tdm_rows)
    )


def rank0_splitk_ok(M, N, tile_m, cluster_m, cluster_n, split_k) -> bool:
    """Whether split 0 of a tile can sum the K splits of a generic launch.

    The FP32 scratch (split_k padded outputs) is read through a buffer descriptor, so
    it must stay under 4 GiB.
    """
    scratch_bytes = split_k * (-(-M // tile_m) * tile_m) * N * 4
    return bool(
        2 <= split_k <= MAX_GENERIC_SPLIT_K
        and cluster_m * cluster_n * split_k <= 16
        and scratch_bytes < 1 << 32
    )


def reg_splitk_ok(
    tile_m, tile_n, m_warp, n_warp, cluster_m, cluster_n, split_k
) -> bool:
    """Whether the register split-K epilogue fits a tile (``_rsk``).

    The cluster is the K splits of one tile, so it holds no M or N cluster, and
    every split owns an equal share of each wave's accumulator fragments.
    """
    if min(tile_m, tile_n, m_warp, n_warp) < 1:
        return False
    frags = (tile_m // m_warp // 16) * (tile_n // n_warp // 16)
    return bool(
        2 <= split_k <= MAX_GENERIC_SPLIT_K
        and cluster_m == 1
        and cluster_n == 1
        and frags > 0
        and frags % split_k == 0
    )


def reg_splitk_partial_shape(M, N, tile_m, tile_n, split_k):
    """FP32 scratch of the register split-K epilogue: per output tile, one plane per
    split holding the (split_k - 1) / split_k of the tile's fragments it does not own.
    """
    return (
        ((M + tile_m - 1) // tile_m) * (N // tile_n),
        split_k,
        tile_m * tile_n * (split_k - 1) // split_k,
    )


def fused_splitk_partial_shape(M, N, tile_m, tile_n, split_k):
    """FP32 scratch of the fused epilogue: one plane per split of an output tile.

    A plane holds only the peer rows, so ``split_k == 2`` stores half a tile.
    """
    return (
        ((M + tile_m - 1) // tile_m) * (N // tile_n),
        split_k,
        tile_m - tile_m // split_k if split_k == 2 else tile_m,
        tile_n,
    )


@functools.cache
def _k128_sweep_launcher():
    from .kernels.gemm_a8w8_k128_sweep_gfx1250 import launch_k128_sweep

    return launch_k128_sweep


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
    global _run_compiled, _ptr_arg, _data_ptr, _fx
    if _run_compiled is not None:
        return
    import flydsl.expr as fx_mod

    from .kernels.tensor_shim import _run_compiled as run_compiled
    from .kernels.tensor_shim import data_ptr, ptr_arg

    _run_compiled = run_compiled
    _ptr_arg = ptr_arg
    _data_ptr = data_ptr
    _fx = fx_mod


def _data_ptr_of(tensor: Tensor) -> int:
    """The tensor's address; a FakeTensor (AOT replay, address 0) gives its storage
    offset, enough for an alignment check since base allocations are aligned."""
    from .kernels.tensor_shim import data_ptr

    return data_ptr(tensor) or tensor.storage_offset() * tensor.element_size()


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
    persistent_n_tiles: int, split_k: int, compute_bound: bool
) -> None:
    """Validate a persistent (multi-tile-per-CTA) config; an N that is not a whole
    number of persistent groups is served with bounded_n."""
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
    c_pad: int = -1,
    quad_early: bool = False,
    no_loop_cbar: bool = False,
    y_scale_out: Tensor | None = None,
    reg_splitk: bool = False,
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
    """
    compute_bound = is_compute_wmma_kernel_name(kernel_name)
    if compute_bound and c_pad >= 0:
        raise ValueError("c_pad applies to the generic kernel only")
    if compute_bound and quad_early:
        raise ValueError(
            "quad_early applies to the generic mxscale quadrant kernel only"
        )
    # Without the loop barrier, multicast loads could overwrite a peer's live buffer.
    if no_loop_cbar and (compute_bound or cluster_m * cluster_n > 1):
        raise ValueError(
            "no_loop_cbar applies to the generic kernel with a 1x1 cluster"
        )
    reg_splitk = bool(reg_splitk)
    if reg_splitk and (
        compute_bound
        or fused_splitk
        or not reg_splitk_ok(
            tile_m, tile_n, m_warp, n_warp, cluster_m, cluster_n, int(split_k)
        )
    ):
        raise ValueError(
            "[FlyDSL gfx1250 mxfp8] _rsk (register split-K) needs the generic kernel, "
            "no _fsk, cluster_m = cluster_n = 1, split_k in 2..16 and split_k dividing "
            f"the per-wave fragment count; got tile {tile_m}x{tile_n}, waves "
            f"{m_warp}x{n_warp}, cluster {cluster_m}x{cluster_n}, split_k {split_k}"
        )
    fuse_quant = y_scale_out is not None
    # Constexpr launch arguments: the AOT cache compares them by value, where
    # False and 0 differ.
    a_preshuffle = bool(a_preshuffle)
    a_scale_preshuffled = bool(a_scale_preshuffled)
    w_scale_32x32 = bool(w_scale_32x32)
    persistent_n_tiles = int(persistent_n_tiles)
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
    if K != WQ.shape[1]:
        raise RuntimeError(
            f"[FlyDSL gfx1250 mxfp8] K mismatch: A.K={K} vs B.K={WQ.shape[1]}"
        )
    split_k = int(split_k)
    cluster_m = int(cluster_m)
    cluster_n = int(cluster_n)
    if split_k < 1 or not (1 <= cluster_m < 16 and 1 <= cluster_n < 16):
        raise RuntimeError(
            "split_k must be positive and cluster dimensions must be 1..15"
        )
    if min(M, N, K, tile_m, tile_n, tile_k) < 1:
        raise RuntimeError("GEMM dimensions and tiles must be positive")

    if N % _BLOCK_N != 0 or K % BLOCK_K != 0:
        raise RuntimeError(
            f"[FlyDSL gfx1250 mxfp8] N/K must be multiples of "
            f"{_BLOCK_N}/{BLOCK_K}, got N={N}, K={K}"
        )
    if cluster_m * cluster_n > 16:
        raise RuntimeError(
            f"[FlyDSL gfx1250 mxfp8] a gfx1250 cluster holds at most 16 "
            f"workgroups, got {cluster_m}x{cluster_n}"
        )
    # A compute kernel serves an N that ends inside its last group of
    # tile_n * cluster_n * persistent_n_tiles columns (bounded_n).
    bounded_n = compute_bound and N % (tile_n * cluster_n * persistent_n_tiles) != 0
    if bounded_n and (
        int(split_k) != 1
        or batch > 1
        or fuse_quant
        or N % (MX32_BLOCK_K if w_scale_32x32 else BLOCK_K)
        or (mx32 and not w_scale_32x32)
    ):
        raise RuntimeError(
            "[FlyDSL gfx1250 mxfp8] a partial N tile needs split_k=1, no batch, no "
            "fused quant and a 128x128 or 32x32 weight scale whose block divides N"
        )
    if not compute_bound and N % (tile_n * cluster_n) != 0:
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
    if fuse_quant:
        ldc_q = Out.stride(0)
        if (
            Out.element_size() != 1
            or Out.stride(1) != 1
            or ldc_q % 32
            or y_scale_out.element_size() != 1
            or not y_scale_out.is_contiguous()
            or y_scale_out.numel() != M * (ldc_q // 32)
            or y_scale_out.data_ptr() % 8
        ):
            raise RuntimeError(
                "[FlyDSL gfx1250 mxfp8] the fused-quant Out must be 1-byte e4m3 "
                "with unit column stride and a row stride divisible by 32, and "
                f"y_scale_out {M * (ldc_q // 32)} contiguous 8-byte-aligned e8m0 "
                f"bytes; got Out {tuple(Out.shape)} {Out.dtype} "
                f"stride={tuple(Out.stride())}, y_scale_out "
                f"{tuple(y_scale_out.shape)} {y_scale_out.dtype}"
            )
    if out_dtype is None:
        raise RuntimeError(
            f"[FlyDSL gfx1250 mxfp8] unsupported out dtype {Out.dtype}; "
            "expected bf16/fp16"
        )

    max_split_k = _MAX_SPLIT_K if compute_bound else MAX_GENERIC_SPLIT_K
    if split_k > max_split_k:
        raise RuntimeError(
            f"[FlyDSL gfx1250 mxfp8] split_k={split_k} exceeds the "
            f"supported maximum of {max_split_k}"
        )
    # Fused split-K: row-stripe where it fits, else rank0 (generic kernel), else unfused.
    row_stripe = fused_splitk and fused_splitk_ok(
        tile_m, tile_n, m_warp, n_warp, cluster_m, cluster_n, split_k
    )
    rank0 = bool(
        fused_splitk
        and not row_stripe
        and not compute_bound
        and rank0_splitk_ok(M, N, tile_m, cluster_m, cluster_n, split_k)
    )
    fused = row_stripe or rank0

    nb = int(num_buffers)
    if nb not in _SUPPORTED_NUM_BUFFERS:
        raise RuntimeError(
            f"[FlyDSL gfx1250 mxfp8] num_buffers must be one of "
            f"{_SUPPORTED_NUM_BUFFERS}, got {nb}"
        )
    k_unit = tile_k if rank0 else split_k * tile_k
    if K % k_unit != 0:
        raise RuntimeError(
            f"[FlyDSL gfx1250 mxfp8] K={K} must be divisible by {k_unit} "
            f"(tile_k={tile_k}, split_k={split_k})"
        )
    num_k_tiles = (K // tile_k) // split_k
    # Generic K=128 with two buffers uses only the prologue and drain.
    # Other configurations, including compute-bound kernels, keep their limits.
    min_k_tiles = 1 if not compute_bound and nb == 2 and K == tile_k == 128 else nb
    if num_k_tiles < min_k_tiles:
        raise RuntimeError(
            f"[FlyDSL gfx1250 mxfp8] {nb}-buffer pipeline needs >= {min_k_tiles} "
            f"K-tiles per split-k chunk, got {num_k_tiles}"
        )
    if compute_bound:
        k_pair = compute_kernel_k_pair(nb, tile_n)
        if K // split_k < 512 or num_k_tiles % k_pair != 0:
            raise RuntimeError(
                f"[FlyDSL gfx1250 mxfp8 compute] each split needs at least "
                f"512 K elements and a whole K-pair; got K={K}, split_k={split_k}, "
                f"tile_k={tile_k}, K-pair={k_pair}"
            )
    if split_k > 1:
        if Out.stride(1) != 1:
            raise RuntimeError(
                "[FlyDSL gfx1250 mxfp8] split_k>1 needs contiguous Out rows, "
                f"got strides={tuple(Out.stride())} for {M}x{N}"
            )
        # A padded row stride is reduced row-by-row, so each row start must keep
        # the 16B alignment the vectorised copy needs.
        if Out.stride(0) != N and (Out.stride(0) & 7 or N & 7):
            raise RuntimeError(
                f"[FlyDSL gfx1250 mxfp8] split_k>1 with padded Out rows needs "
                f"N and stride(0) to be multiples of 8, got N={N}, "
                f"stride(0)={Out.stride(0)}"
            )
        # The register split-K epilogue stores 8-element (16-byte) row pieces.
        if reg_splitk and (Out.stride(0) & 7 or _data_ptr_of(Out) & 15):
            raise RuntimeError(
                "[FlyDSL gfx1250 mxfp8] _rsk needs 16-byte aligned Out rows: a "
                f"stride(0) multiple of 8 and a 16-byte aligned base, got "
                f"stride(0)={Out.stride(0)}"
            )

    check_persistent_n_tiles(persistent_n_tiles, split_k, compute_bound)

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
    ldc = Out.stride(0)
    _lazy_import()
    torch_stream = torch.cuda.current_stream(device=XQ.device)
    stream = _fx.Stream(torch_stream)
    if reg_splitk:
        partial_shape = reg_splitk_partial_shape(M, N, tile_m, tile_n, split_k)
    elif rank0:
        partial_shape = (
            ((M + tile_m - 1) // tile_m) * (N // tile_n),
            split_k,
            tile_m,
            tile_n,
        )
    elif fused:
        partial_shape = fused_splitk_partial_shape(M, N, tile_m, tile_n, split_k)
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
    # A launch of one workgroup is no cluster: it runs the plain kernel.
    use_cluster = cluster_m * cluster_n * (split_k if fused or reg_splitk else 1) > 1
    constexpr_args = (*constexpr_args[:7], use_cluster, *constexpr_args[8:])
    if compute_bound:
        # A block128 A-scale row off a 4-byte boundary (16 when a K step loads one
        # row) stalls its load: take the variant that loads from aligned addresses.
        a_scale_unaligned = not mx32 and bool(
            (_data_ptr(a_scale) | stride_ascale_k) & (15 if k_pair == 1 else 3)
        )
        specialization = constexpr_args + (
            scale_block,
            split_k,
            a_preshuffle,
            persistent_n_tiles,
            fused,
            a_scale_preshuffled,
            compute_kernel_k_tiles_class(num_k_tiles),
            w_scale_32x32,
            batch > 1,
        )
        _run_compiled(
            _gemm_a8w8_compute_bound_launcher.lazy(),
            *runtime_args,
            _ptr_arg(y_scale_out) if fuse_quant else _ptr_arg(Out),
            cluster_m,
            *specialization,
            batch,
            fuse_quant,
            bounded_n,
            a_scale_unaligned,
            specialization_key=specialization
            + (fuse_quant, bounded_n, a_scale_unaligned),
        )
    else:
        specialization = constexpr_args + (
            scale_block,
            split_k,
            fused,
            False,  # batched
            0,  # preload_ks
            a_preshuffle,
            a_scale_preshuffled,
            w_scale_32x32,
        )
        _run_compiled(
            gemm_a8w8_launcher.lazy(),
            *runtime_args,
            _ptr_arg(Out),
            cluster_m,
            *specialization[:15],
            1,  # batch (runtime)
            *specialization[15:],  # a_preshuffle, a_scale_preshuffled, b_scale_32x32
            False,  # k_tail
            _ptr_arg(Out),  # arg_scale_out
            False,  # fuse_quant_out
            c_pad,
            quad_early,
            no_loop_cbar,
            rank0,
            # reg_splitk after the SiTU constexprs at their defaults; other launches
            # keep their argument list (and so their AOT keys).
            *((False, 1.0, 0.0, True, True) if reg_splitk else ()),
            specialization_key=(specialization, c_pad, quad_early, no_loop_cbar)
            + ((True,) if reg_splitk else ()),
        )
    if partials is not None and not fused and not reg_splitk:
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
    BASE_NAME_SUFFIX_RE + r"(?:_cp(?P<c_pad>\d+))?"
    r"(?P<quad_early>_qe)?"
    r"(?P<no_loop_cbar>_nlb)?"
    r"(?P<fused_splitk>_fsk)?"
    r"(?P<reg_splitk>_rsk)?"
    r"(?P<a_preshuffle>_apre)?"
    r"(?:_ps(?P<persistent_n_tiles>\d+))?"
)
MX32_NAME_SUFFIX_RE = NAME_SUFFIX_RE + r"(?P<a_scale_preshuffled>_aspre)?"
_KERNEL_NAME_RE = re.compile(rf"^{re.escape(WMMA_NAME_PREFIX)}_{NAME_SUFFIX_RE}")
_COMPUTE_KERNEL_NAME_RE = re.compile(
    rf"^{re.escape(COMPUTE_WMMA_NAME_PREFIX)}_{NAME_SUFFIX_RE}"
)
_SWEEP_KERNEL_NAME_RE = re.compile(
    rf"^{re.escape(SWEEP_WMMA_NAME_PREFIX)}_{NAME_SUFFIX_RE}"
)
_MX32_KERNEL_NAME_RE = re.compile(
    rf"^{re.escape(MX32_WMMA_NAME_PREFIX)}_{MX32_NAME_SUFFIX_RE}"
)
_MX32_COMPUTE_KERNEL_NAME_RE = re.compile(
    rf"^{re.escape(MX32_COMPUTE_WMMA_NAME_PREFIX)}_{MX32_NAME_SUFFIX_RE}"
)


def _parse_name(match):
    if match is None:
        return None
    groups = match.groupdict()
    a_preshuffle = groups.pop("a_preshuffle", None) is not None
    a_scale_preshuffled = groups.pop("a_scale_preshuffled", None) is not None
    c_pad = groups.pop("c_pad", None)
    quad_early = groups.pop("quad_early", None) is not None
    no_loop_cbar = groups.pop("no_loop_cbar", None) is not None
    fused_splitk = groups.pop("fused_splitk", None) is not None
    reg_splitk = groups.pop("reg_splitk", None) is not None
    persistent_n_tiles = groups.pop("persistent_n_tiles", None)
    cfg = {key: int(value) for key, value in groups.items()}
    cfg["a_preshuffle"] = a_preshuffle
    cfg["a_scale_preshuffled"] = a_scale_preshuffled
    cfg["fused_splitk"] = fused_splitk
    cfg["reg_splitk"] = reg_splitk
    cfg["persistent_n_tiles"] = int(persistent_n_tiles) if persistent_n_tiles else 1
    cfg["c_pad"] = int(c_pad) if c_pad is not None else -1
    cfg["quad_early"] = quad_early
    cfg["no_loop_cbar"] = no_loop_cbar
    return cfg


def parse_wmma_kernel_name(name: str):
    """Parse a generic, compute-bound or K128 sweep kernelName."""
    name = _K128_LEGACY_NAMES.get(name, name)
    return _parse_name(
        _COMPUTE_KERNEL_NAME_RE.fullmatch(name)
        or _SWEEP_KERNEL_NAME_RE.fullmatch(name)
        or _KERNEL_NAME_RE.fullmatch(name)
    )


def is_k128_sweep_kernel_name(name: str) -> bool:
    return (
        _SWEEP_KERNEL_NAME_RE.fullmatch(_K128_LEGACY_NAMES.get(name, name)) is not None
    )


def k128_sweep_tile_supported(
    tile_m: int, m_warp: int, persistent_n_tiles: int
) -> bool:
    return (
        m_warp in (1, 2, 4, 8)
        and 16 * m_warp <= tile_m <= 64 * m_warp
        and tile_m % (16 * m_warp) == 0
        and 1 <= persistent_n_tiles <= 12
    )


def parse_mxfp8_32_wmma_kernel_name(name: str):
    """Parse a generic or compute-bound mxfp8_32 kernelName."""
    return _parse_name(
        _MX32_COMPUTE_KERNEL_NAME_RE.fullmatch(name)
        or _MX32_KERNEL_NAME_RE.fullmatch(name)
    )


def compute_kernel_k_pair(num_buffers: int, tile_n: int) -> int:
    """K-tiles the compute-bound kernel stages per TDM super."""
    return 1 if num_buffers == 4 and tile_n == 256 else 2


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


def resolve_cluster_m(M: int, tile_m: int, cluster_m: int) -> int | None:
    """The tuned cluster_m if it tiles M, else the largest power of two that does."""
    for cm in range(max(1, int(cluster_m)), 0, -1):
        if (cm == cluster_m or not cm & (cm - 1)) and cluster_m_grid_ok(M, tile_m, cm):
            return cm
    return None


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


def _try_run_k128_sweep(
    XQ: Tensor, WQ: Tensor, x_scale: Tensor, w_scale: Tensor, Out: Tensor, cfg: dict
) -> bool:
    """Launch the dense BF16 path when the operand layout fits the sweep."""
    from aiter.utility import dtypes

    from .kernels.tensor_shim import (
        _run_compiled,
        current_stream_arg,
        data_ptr,
        ptr_arg,
    )

    m, k = XQ.shape
    n = WQ.shape[0]
    if (
        min(m, n) <= 0
        or k != BLOCK_K
        or n % _BLOCK_N
        or WQ.shape[1] != k
        or XQ.dtype != dtypes.fp8
        or WQ.dtype != dtypes.fp8
        or Out.dtype != torch.bfloat16
        or x_scale.shape != (m, 1)
        or w_scale.shape != (n // _BLOCK_N, 1)
        or x_scale.dtype != dtypes.fp8_e8m0
        or w_scale.dtype != dtypes.fp8_e8m0
    ):
        return False

    tensors = (Out, XQ, WQ, x_scale, w_scale)
    for tensor in tensors:
        # FakeTensor pointers are zero during AOT replay. Their base allocations
        # are aligned, so the storage offset supplies the alignment check.
        address = data_ptr(tensor) or tensor.storage_offset() * tensor.element_size()
        if not tensor.is_contiguous() or address % 16:
            return False

    tile_m = cfg["tile_m"]
    spec = (n, tile_m, cfg["m_warp"], cfg["persistent_n_tiles"], m % tile_m == 0)
    _run_compiled(
        _k128_sweep_launcher(),
        *(ptr_arg(tensor) for tensor in tensors),
        m,
        current_stream_arg(XQ.device),
        *spec,
        specialization_key=(XQ.device, *spec),
    )
    return True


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
    # Out carries true M even when the tuned row was found at a padded M.
    sweep = is_k128_sweep_kernel_name(kernel_name)
    if sweep:
        if XQ.ndim != 2 or WQ.ndim != 2 or Out.ndim != 2:
            raise ValueError("K128 sweep expects X[M,K], W[N,K] and Out[M,N]")
        m = Out.shape[0] if a_is_preshuffled else XQ.shape[0]
        if Out.shape != (m, WQ.shape[0]):
            raise ValueError("K128 sweep output shape does not match the operands")
        if XQ.device.type != "cuda" or any(
            t.device != XQ.device for t in (WQ, x_scale, w_scale, Out)
        ):
            raise ValueError("K128 sweep operands must be on the same GPU")

    cfg = dict(
        _resolved_wmma_config(
            kernel_name, Out.shape[0], allow_cluster_m_fallback and not sweep, False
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
    if sweep:
        if (
            not k128_sweep_tile_supported(
                cfg["tile_m"], cfg["m_warp"], cfg["persistent_n_tiles"]
            )
            or (cfg["tile_n"], cfg["tile_k"], cfg["num_buffers"])
            != (_BLOCK_N, BLOCK_K, 2)
            or (cfg["n_warp"], cfg["split_k"], cfg["cluster_m"], cfg["cluster_n"])
            != (1, 1, 1, 1)
            or cfg["fused_splitk"]
            or cfg["reg_splitk"]
            or cfg["c_pad"] >= 0
            or cfg["quad_early"]
            or cfg["no_loop_cbar"]
        ):
            raise ValueError(f"[FlyDSL gfx1250] unsupported K128 sweep: {kernel_name}")

        if not a_is_preshuffled and _try_run_k128_sweep(
            XQ, WQ, x_scale, w_scale, Out, cfg
        ):
            return Out
        # A row also serves valid FP16, A-preshuffled and strided-output calls.
        kernel_name = _K128_GENERIC_NAME + ("_apre" if a_is_preshuffled else "")
        cfg = dict(
            _resolved_wmma_config(
                kernel_name, Out.shape[0], allow_cluster_m_fallback, False
            )
        )
    # The 2-D kernel takes row pitches for A and C, and no stride for the
    # preshuffled weight or its scales. Reject views it cannot address.
    if Out.ndim == 2 and (
        Out.stride(1) != 1 or (Out.size(0) > 1 and Out.stride(0) < Out.size(1))
    ):
        raise ValueError("gfx1250 MXFP8 output needs non-overlapping, contiguous rows")
    if XQ.ndim == 2 and XQ.stride(1) != 1:
        raise ValueError("gfx1250 MXFP8 A needs contiguous rows")
    if not WQ.is_contiguous() or not w_scale.is_contiguous():
        raise ValueError("gfx1250 MXFP8 preshuffled weight and w_scale must be dense")
    if not x_scale.is_contiguous() and x_scale.stride(0) != 1:
        raise ValueError("gfx1250 MXFP8 x_scale must use M-contiguous storage")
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
        c_pad=cfg["c_pad"],
        quad_early=cfg["quad_early"],
        no_loop_cbar=cfg["no_loop_cbar"],
        reg_splitk=cfg["reg_splitk"],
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
        c_pad=cfg["c_pad"],
        quad_early=cfg["quad_early"],
        no_loop_cbar=cfg["no_loop_cbar"],
        reg_splitk=cfg["reg_splitk"],
        scale_block=MX32_BLOCK_K,
        a_scale_preshuffled=a_scale_preshuffled,
        w_scale_32x32=w_scale_32x32,
        batch=batch,
        y_scale_out=y_scale_out,
    )


SITU_QUANT_GROUP = 128


def situ_quant_config(kernel_name: str) -> dict:
    """The generic mxfp8_128 kernelName ``kernel_name`` as a fused gate_up +
    SiTUv2 + per-1x128 quant launch (``run_gemm_a8w8_mxfp8_128_situ_quant_gfx1250``).

    The fused epilogue pairs the gate and up tiles of one 128-column group in
    one cluster, so the row must be a generic kernel with ``tile_n == 128``; an
    odd ``cluster_n`` is doubled (a pair needs both tiles), and split-K always
    runs fused in the cluster. Raises ValueError for a row it cannot serve.
    """
    if is_compute_wmma_kernel_name(kernel_name) or is_k128_sweep_kernel_name(
        kernel_name
    ):
        raise ValueError(f"situ quant needs a generic mxfp8_128 kernel: {kernel_name}")
    cfg = parse_wmma_kernel_name(kernel_name)
    if cfg is None:
        raise ValueError(f"unrecognised kernelName: {kernel_name!r}")
    if cfg["tile_n"] != SITU_QUANT_GROUP or cfg["a_preshuffle"]:
        raise ValueError(
            f"situ quant needs tile_n {SITU_QUANT_GROUP} and a row-major A: {kernel_name}"
        )
    if cfg["cluster_n"] % 2:
        cfg["cluster_n"] *= 2
    cfg["fused_splitk"] = cfg["split_k"] > 1
    # A pair is a cluster, which needs the loop barrier.
    cfg["no_loop_cbar"] = False
    if (
        cfg["split_k"] not in (1, 2)
        or cfg["tile_m"] % (2 * cfg["split_k"])
        or cfg["cluster_m"] * cfg["cluster_n"] * cfg["split_k"] > 16
    ):
        raise ValueError(
            f"situ quant needs split_k 1 or 2 dividing tile_m / 2 and a cluster "
            f"of at most 16 workgroups: {kernel_name}"
        )
    return cfg


def situ_quant_plain_kernel_name(kernel_name: str) -> str:
    """The bf16 GEMM kernelName whose output the fused launch of ``kernel_name``
    quantizes bit for bit: the same tile with its cluster_n doubled when odd
    and split-K fused (the fused launch's K sums are those of this GEMM)."""
    c = situ_quant_config(kernel_name)
    return (
        f"{WMMA_NAME_PREFIX}_t{c['tile_m']}x{c['tile_n']}x{c['tile_k']}"
        f"_mw{c['m_warp']}_nw{c['n_warp']}_nb{c['num_buffers']}_sk{c['split_k']}"
        f"_cm{c['cluster_m']}_cn{c['cluster_n']}"
        + (f"_cp{c['c_pad']}" if c["c_pad"] >= 0 else "")
        + ("_qe" if c["quad_early"] else "")
        + ("_fsk" if c["fused_splitk"] else "")
    )


def run_situ_e8m0_quant_gfx1250(
    x: Tensor,
    beta: float,
    linear_beta: float | None,
    scale_transposed: bool = True,
) -> tuple[Tensor, Tensor]:
    """SiTUv2-and-mul + per-1x128 E8M0 FP8 quant of a bf16 ``[M, 2 d]`` x (gate,
    up) as a standalone FlyDSL kernel; the bytes of ATOM's Triton
    ``situ_and_mul_fp8_e8m0_quant``. Returns (e4m3 ``[M, d]``, ``(d // 128) * M``
    E8M0 bytes, ``[d // 128, M]`` when ``scale_transposed`` else ``[M, d // 128]``)."""
    import flydsl.expr as fx_mod

    from .kernels.situ_e8m0_quant_gfx1250 import launch_situ_e8m0_quant
    from .kernels.tensor_shim import _run_compiled as run_compiled
    from .kernels.tensor_shim import ptr_arg

    m, two_d = x.shape
    d = two_d // 2
    if x.dtype != torch.bfloat16 or not x.is_contiguous() or d % SITU_QUANT_GROUP:
        raise ValueError("situ quant: x must be contiguous bf16 [M, 2 d], d % 128 == 0")
    out = torch.empty((m, d), dtype=torch.float8_e4m3fn, device=x.device)
    scale = torch.empty(
        ((d // SITU_QUANT_GROUP) * m,), dtype=torch.uint8, device=x.device
    )
    lb = float(linear_beta) if linear_beta is not None else 0.0
    if m:
        run_compiled(
            launch_situ_e8m0_quant,
            ptr_arg(x),
            ptr_arg(out),
            ptr_arg(scale),
            m,
            d,
            fx_mod.Stream(torch.cuda.current_stream(device=x.device)),
            float(beta),
            lb,
            bool(scale_transposed),
            specialization_key=(x.device, float(beta), lb, bool(scale_transposed)),
        )
    return out, scale


def run_gemm_a8w8_mxfp8_128_situ_quant_gfx1250(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    out: Tensor,
    out_scale: Tensor,
    kernel_name: str,
    *,
    beta: float,
    linear_beta: float | None,
    scale_transposed: bool = True,
) -> Tensor:
    """gate_up GEMM, SiTUv2-and-mul and per-1x128 E8M0 FP8 quant in one launch.

    XQ ``[M, K]`` e4m3 with x_scale ``(M, K // 128)`` E8M0 (column-major bytes,
    as ``per_group_quant_hip(transpose_scale=True)`` writes them); WQ ``[N, K]``
    e4m3, 16x16-preshuffled, rows ``[gate; up]``; w_scale ``(N // 128, K // 128)``
    E8M0. Writes ``out`` e4m3 ``[M, N // 2]`` (unit column stride) and
    ``out_scale``, ``(N // 256) * M`` E8M0 bytes: ``[N // 256, M]`` when
    ``scale_transposed`` (the layout the next blockscale GEMM reads), else
    ``[M, N // 256]``. The bytes equal those of ATOM's
    ``situ_and_mul_fp8_e8m0_quant`` applied to the bf16 output of the same GEMM
    configuration run without the fusion. Returns ``out``.
    """
    cfg = situ_quant_config(kernel_name)
    if XQ.dim() != 2 or WQ.dim() != 2 or XQ.element_size() != 1:
        raise RuntimeError("situ quant: A/B must be 2-D fp8")
    M, K = XQ.shape
    N = WQ.shape[0]
    tile_m, tile_n, tile_k = cfg["tile_m"], cfg["tile_n"], cfg["tile_k"]
    split_k, nb = cfg["split_k"], cfg["num_buffers"]
    if WQ.shape[1] != K or K % BLOCK_K or N % (2 * SITU_QUANT_GROUP):
        raise RuntimeError(
            f"situ quant: K={K} must match and be a multiple of {BLOCK_K}, "
            f"N={N} a multiple of {2 * SITU_QUANT_GROUP}"
        )
    pairs = N // (2 * tile_n)
    if pairs % (cfg["cluster_n"] // 2):
        raise RuntimeError(
            f"situ quant: {pairs} gate/up tile pairs do not fill clusters of "
            f"{cfg['cluster_n']} N tiles"
        )
    if K % (tile_k * split_k) or K // (tile_k * split_k) < nb:
        raise RuntimeError(
            f"situ quant: K={K} needs >= {nb} tiles of {tile_k} per split of {split_k}"
        )
    a_scale = _require_e8m0_scale(x_scale, (M, K // BLOCK_K), "x_scale")
    b_scale = _require_e8m0_scale(w_scale, (N // _BLOCK_N, K // BLOCK_K), "w_scale")
    if not (WQ.is_contiguous() and b_scale.is_contiguous() and XQ.stride(1) == 1):
        raise RuntimeError("situ quant: WQ / w_scale must be dense, A rows contiguous")
    groups = N // (2 * SITU_QUANT_GROUP)
    if (
        tuple(out.shape) != (M, N // 2)
        or out.element_size() != 1
        or out.stride(1) != 1
        or out.stride(0) % 8
        or out_scale.numel() != groups * M
        or out_scale.element_size() != 1
        or not out_scale.is_contiguous()
    ):
        raise RuntimeError(
            f"situ quant: out must be 1-byte [{M}, {N // 2}] with 8-byte aligned rows "
            f"and out_scale {groups * M} contiguous bytes"
        )
    cluster_m = resolve_cluster_m(M, tile_m, cfg["cluster_m"])
    if cluster_m is None:
        raise RuntimeError(f"situ quant: no cluster_m tiles M={M} with tile_m {tile_m}")
    stride_ascale_k = a_scale.stride(1) if a_scale.stride(0) == 1 else M
    parts = 2 * split_k
    gx = (M + tile_m - 1) // tile_m
    scratch = torch.empty(
        (gx * pairs, parts, tile_m - tile_m // parts, tile_n),
        dtype=torch.float32,
        device=out.device,
    )
    _lazy_import()
    stream = _fx.Stream(torch.cuda.current_stream(device=XQ.device))
    lbeta = float(linear_beta) if linear_beta is not None else 0.0
    if linear_beta is not None and lbeta <= 0:
        raise ValueError(f"situ quant: linear_beta must be positive, got {linear_beta}")
    specialization = (
        tile_m,
        tile_n,
        tile_k,
        cfg["m_warp"],
        cfg["n_warp"],
        0,  # out_is_f16
        nb,
        True,  # use_cluster: a pair is always a cluster
        cfg["cluster_n"],
        True,  # is_mxscale
        BLOCK_K,
        split_k,
        cfg["fused_splitk"],
        False,  # batched
        0,  # preload_ks
        False,  # a_preshuffle
        False,  # a_scale_preshuffled
        False,  # b_scale_32x32
    )
    situ = (True, float(beta), lbeta, bool(scale_transposed))
    _run_compiled(
        gemm_a8w8_launcher.lazy(),
        _ptr_arg(scratch),
        _ptr_arg(XQ),
        _ptr_arg(WQ),
        _ptr_arg(a_scale),
        _ptr_arg(b_scale),
        M,
        stream,
        N,
        K,
        stride_ascale_k,
        XQ.stride(0),
        out.stride(0),
        _ptr_arg(out),
        cluster_m,
        *specialization[:15],
        1,  # batch
        *specialization[15:],
        False,  # k_tail
        _ptr_arg(out_scale),
        False,  # fuse_quant_out
        cfg["c_pad"],
        cfg["quad_early"],
        cfg["no_loop_cbar"],
        False,  # rank0_splitk
        *situ,
        specialization_key=(
            specialization,
            cfg["c_pad"],
            cfg["quad_early"],
            cfg["no_loop_cbar"],
            situ,
        ),
    )
    return out
