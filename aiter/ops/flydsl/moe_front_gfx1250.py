# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Single-launch BF16 router GEMM and biased sigmoid top-k for M3.1 EP decode."""

from __future__ import annotations

import functools

import torch

from aiter.aot.flydsl.aot_launch import aot_factory
from aiter.aot.flydsl.call_warm_up import replayed_entry
from aiter.jit.utils.chip_info import (
    get_cu_num,
    get_gfx_runtime,
    get_gfx_runtime_device,
)
from aiter.ops.flydsl.kernels.tensor_shim import (
    _run_compiled,
    current_stream_arg,
    ptr_arg,
)

ROUTER_EXPERTS = 128
_K = 6144
_TILE = 16
_SPLIT_K = 8
# The tuned 64 and 128 token buckets use full and half tiles respectively.
# Both use the same eight BF16 WMMA chains and FP32 split reduction.
_GEMMS = frozenset(
    "flydsl_hgemm_abf16_wbf16_bf16_t16x16x256x4_ks8_w1x1x1_"
    f"bias0_ktail0_gm0_p{policy}_gfx1250"
    for policy in ("ft", "ht")
)


def router_split_k(m: int, n: int, k: int, dtype: str, otype: str) -> int | None:
    """Return the supported split, or None to keep tgemm.mm + topk_gating.

    The rounding of a different GEMM can change which experts win. Only
    substitute tuned kernels whose split reduction we reproduce.
    """
    if (
        not 48 <= m <= 120
        or (n, k) != (ROUTER_EXPERTS, _K)
        or str(dtype) != str(torch.bfloat16)
        or str(otype) != str(torch.bfloat16)
        or get_gfx_runtime() != "gfx1250"
    ):
        return None
    return _tuned_split(m, get_cu_num())


@functools.lru_cache(maxsize=256)
def _tuned_split(m, cu_num):
    from aiter.tuned_gemm import get_GEMM_A16W16_config

    config = get_GEMM_A16W16_config(
        M=m,
        N=ROUTER_EXPERTS,
        K=_K,
        bias=False,
        dtype=str(torch.bfloat16),
        otype=str(torch.bfloat16),
        scaleAB=False,
        bpreshuffle=False,
        gfx="gfx1250",
        cu_num=cu_num,
    )
    if (
        config
        and config.get("libtype") == "flydsl"
        and config.get("kernelName") in _GEMMS
    ):
        return _SPLIT_K
    return None


@aot_factory("moe_router_topk_gfx1250")
@functools.lru_cache(maxsize=256)
def _router_launcher(
    device, k, split_k, topk, renorm, scale, bias, prefetch, counts, chains
):
    # The device is part of the in-process key even on the JIT path.
    from aiter.ops.flydsl.kernels.moe_router_topk_gfx1250 import (
        build_moe_router_topk_module,
    )

    return build_moe_router_topk_module(
        K=k,
        split_k=split_k,
        topk=topk,
        need_renorm=renorm,
        routed_scaling_factor=scale,
        has_bias=bias,
        prefetch=prefetch,
        with_counts=counts,
        chains=chains,
    )


def router_group_counts_shape(m: int) -> tuple[int, int]:
    """Two groups of eight rows per 16-row tile, including tail padding."""
    return 2 * ((m + _TILE - 1) // _TILE), ROUTER_EXPERTS


@replayed_entry(
    "moe_router_topk_gfx1250",
    tokens=("x", "topk_weights", "topk_ids"),
    opaque_when_set=("group_counts",),
    archs=("gfx1250",),
)
def flydsl_moe_router_topk(
    x: torch.Tensor,
    w: torch.Tensor,
    correction_bias: torch.Tensor | None,
    topk: int,
    split_k: int,
    *,
    need_renorm: bool = True,
    routed_scaling_factor: float = 1.0,
    num_valid_rows: torch.Tensor | None = None,
    topk_weights: torch.Tensor | None = None,
    topk_ids: torch.Tensor | None = None,
    group_counts: torch.Tensor | None = None,
    prefetch: int = 8,
    chains: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return float32 weights and int32 ids, both [M, topk].

    Call router_split_k before dispatch. Pass scale 1 when MegaMoE.forward
    applies the routed scale. Rows outside num_valid_rows get (0, -1).
    Optional int32 group_counts records routes to each expert per eight rows.
    """
    if x.ndim != 2 or x.dtype != torch.bfloat16 or not x.is_cuda:
        raise ValueError("x must be a 2D BF16 GPU tensor")
    m, k = x.shape
    dev = x.device
    if get_gfx_runtime_device(dev.index) != "gfx1250":
        raise ValueError("the M3.1 router requires gfx1250")
    if k != _K or split_k != _SPLIT_K or not 1 <= topk <= 4:
        raise ValueError("expected K=6144, split_k=8 and topk in [1, 4]")
    if chains not in (1, 2, 4) or not 1 <= prefetch <= k // (split_k * 32):
        raise ValueError("expected chains in (1, 2, 4) and prefetch in [1, 24]")
    if x.stride(1) != 1 or x.stride(0) % 8 or x.stride(0) < k:
        raise ValueError("x needs contiguous rows and a pitch divisible by 8")
    if m * x.stride(0) >= 2**31:
        raise ValueError("x exceeds the router's 32-bit buffer offsets")
    if x.storage_offset() % 2 or w.storage_offset() % 2:
        raise ValueError("router fragment loads require dword-aligned BF16 inputs")

    def check(name, t, dtype, shape):
        if (
            t.device != dev
            or t.dtype != dtype
            or t.shape != shape
            or not t.is_contiguous()
        ):
            raise ValueError(f"{name} must be contiguous {dtype} {shape} on {dev}")

    check("w", w, torch.bfloat16, (ROUTER_EXPERTS, k))
    if correction_bias is not None:
        check("correction_bias", correction_bias, torch.float32, (ROUTER_EXPERTS,))
    if num_valid_rows is not None:
        if num_valid_rows.numel() != 1:
            raise ValueError("num_valid_rows must have one element")
        check("num_valid_rows", num_valid_rows, torch.int32, num_valid_rows.shape)
    if group_counts is not None:
        check("group_counts", group_counts, torch.int32, router_group_counts_shape(m))
    if topk_weights is None:
        topk_weights = torch.empty((m, topk), dtype=torch.float32, device=dev)
    if topk_ids is None:
        topk_ids = torch.empty((m, topk), dtype=torch.int32, device=dev)
    check("topk_weights", topk_weights, torch.float32, (m, topk))
    check("topk_ids", topk_ids, torch.int32, (m, topk))
    if not m:
        return topk_weights, topk_ids

    tiles = (m + _TILE - 1) // _TILE
    ws = torch.empty(
        tiles * split_k * _TILE * ROUTER_EXPERTS, dtype=torch.float32, device=dev
    )
    with torch.cuda.device(dev):
        launch = _router_launcher.lazy(
            dev,
            k,
            split_k,
            topk,
            need_renorm,
            float(routed_scaling_factor),
            correction_bias is not None,
            prefetch,
            group_counts is not None,
            chains,
        )
        _run_compiled(
            launch,
            ptr_arg(x),
            ptr_arg(w),
            ptr_arg(correction_bias if correction_bias is not None else ws),
            ptr_arg(num_valid_rows if num_valid_rows is not None else ws),
            ptr_arg(ws),
            ptr_arg(topk_weights),
            ptr_arg(topk_ids),
            ptr_arg(group_counts if group_counts is not None else ws),
            m,
            x.stride(0),
            int(num_valid_rows is not None),
            current_stream_arg(),
        )
    return topk_weights, topk_ids


__all__ = ["flydsl_moe_router_topk", "router_group_counts_shape", "router_split_k"]
