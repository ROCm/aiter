# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Derived-weight cache of the decode-shape (8-128 row) MoE chain: E128 top-4, H6144 / I768 (MiniMax-M3.1 at
TP4), gfx950.

This half holds what the router entry (``aiter.fused_moe.moe_route_quant``) needs: the cached line-layout copy of
the fp32 gate. The expert chain's whole-graph ``fused_moe`` entry lands here in the follow-up.
"""

import torch

_DERIVED: dict = {}


def _derived(kind: str, src: torch.Tensor, build):
    try:
        version = src._version
    except RuntimeError:  # inference tensors have no version counter
        version = -1
    key = (
        kind,
        src.data_ptr(),
        tuple(src.shape),
        tuple(src.stride()),
        src.device,
        version,
    )
    hit = _DERIVED.get(key)
    if hit is None:
        # keep the source alive with its layout: while the entry exists its storage address cannot be
        # recycled by another tensor (same shape and version counter would alias the key)
        hit = _DERIVED[key] = (build(src), src)
    return hit[0]


def router_lines(router_weight: torch.Tensor) -> torch.Tensor:
    """The line-layout copy of the fp32 gate the 1-32 row router kernels read (cached)."""
    from aiter.ops.flydsl.kernels.mega_moe_tp.decode_router_gemm import (
        router_line_layout,
    )

    return _derived("lines", router_weight, router_line_layout)


def clear_derived_weight_cache() -> None:
    """Forget the re-laid scales (call after weights are replaced in place)."""
    _DERIVED.clear()
