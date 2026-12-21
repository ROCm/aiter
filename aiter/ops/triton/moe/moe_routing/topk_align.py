# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import torch
import triton

from aiter.ops.triton._triton_kernels.moe.moe_routing.topk_align import (
    _topk_hist_init_kernel,
    _topk_hist_kernel,
    _topk_prefix_kernel,
    _topk_scatter_kernel,
)
from aiter.ops.triton.moe.moe_routing.routing import ExptData, RoutingData
from aiter.ops.triton.utils._triton.arch_info import get_arch
from aiter.ops.triton.utils.moe_config_utils import get_moe_dispatch
from aiter.utility.graph_alloc import persistent_alloc

_TOPK_ALIGN_SCRATCH = {}


def _max_tiles(route_count: int, num_experts: int, block_m: int) -> int:
    if route_count <= num_experts:
        return route_count
    return triton.cdiv(max(route_count - num_experts + 1, 0), block_m) + num_experts - 1


def _route_capacity(route_count: int) -> int:
    return 1 if route_count <= 1 else 1 << (route_count - 1).bit_length()


def get_topk_align_config():
    arch = get_arch()
    dispatch = get_moe_dispatch("MOE-TOPK-ALIGN", arch, "triton")
    if "any" not in dispatch:
        raise NotImplementedError(
            f"MOE-TOPK-ALIGN config is not available for arch={arch!r}"
        )
    return dict(dispatch["any"])


def _scratch(device, route_count: int, num_experts: int, block_m: int):
    stream = torch.cuda.current_stream(device)
    route_capacity = _route_capacity(route_count)
    key = (device, stream.cuda_stream, route_capacity, num_experts, block_m)
    scratch = _TOPK_ALIGN_SCRATCH.get(key)
    if scratch is not None:
        return scratch

    max_blocks = _max_tiles(route_capacity, num_experts, block_m)
    with persistent_alloc(device):
        scratch = {
            "hist": torch.empty(num_experts, dtype=torch.int32, device=device),
            "raw_offsets": torch.empty(
                num_experts + 1, dtype=torch.int32, device=device
            ),
            "tile_offsets": torch.empty(
                num_experts + 1, dtype=torch.int32, device=device
            ),
            "cursor": torch.empty(num_experts, dtype=torch.int32, device=device),
            "total_blocks": torch.empty(1, dtype=torch.int32, device=device),
            "block_pid_map": torch.empty(max_blocks, dtype=torch.int32, device=device),
            "sorted_routes": torch.empty(
                route_capacity, dtype=torch.int32, device=device
            ),
            "sorted_weights": torch.empty(
                route_capacity, dtype=torch.float32, device=device
            ),
            "inverse": torch.empty(route_capacity, dtype=torch.int32, device=device),
        }
    _TOPK_ALIGN_SCRATCH[key] = scratch
    return scratch


def align_topk_ids(
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    num_experts: int,
    block_m: int,
):
    """Group selected routes by expert and build tiled routing metadata.

    Args:
        topk_ids: Contiguous int32 expert IDs in ``[0, num_experts)`` with
            shape ``[tokens, topk]``.
        topk_weights: Contiguous route weights with the same shape and device
            as ``topk_ids``. The scatter kernel stores the weights as float32.
        num_experts: Number of experts in the routing domain.
        block_m: Positive number of rows per expert tile.

    Returns:
        ``(routing_data, sorted_routes, inverse, sorted_weights)`` where the
        returned tensors are exact-shape views into per-stream persistent scratch.

    Limits:
        Requires a ``MOE-TOPK-ALIGN`` config for the running device. Later calls
        in the same stream and route-capacity bucket overwrite the returned
        scratch views, so callers must consume them before issuing another
        overlapping ``align_topk_ids(...)`` in that bucket. Unlike the logits
        routing path's bitmatrix representation, this helper preserves every
        caller-provided route explicitly, including repeated expert IDs within
        a single token's top-k list.
    """
    if topk_ids.ndim != 2:
        raise ValueError("topk_ids must be two-dimensional")
    if topk_weights.shape != topk_ids.shape:
        raise ValueError("topk input shapes must match")
    if topk_weights.device != topk_ids.device:
        raise ValueError("topk inputs must use the same device")
    if num_experts <= 0:
        raise ValueError("num_experts must be positive")
    if block_m <= 0:
        raise ValueError("block_m must be positive")
    if topk_ids.dtype != torch.int32 or not topk_ids.is_contiguous():
        raise ValueError("topk_ids must be contiguous int32")
    if not topk_weights.is_contiguous():
        raise ValueError("topk_weights must be contiguous")
    tokens, topk = topk_ids.shape
    route_count = tokens * topk
    device = topk_ids.device
    cfg = get_topk_align_config()

    scratch = _scratch(device, route_count, num_experts, block_m)
    hist = scratch["hist"]
    raw_offsets = scratch["raw_offsets"]
    tile_offsets = scratch["tile_offsets"]
    cursor = scratch["cursor"]
    total_blocks = scratch["total_blocks"]
    max_blocks = _max_tiles(route_count, num_experts, block_m)
    block_pid_map = scratch["block_pid_map"][:max_blocks]
    sorted_routes = scratch["sorted_routes"][:route_count]
    sorted_weights = scratch["sorted_weights"][:route_count]
    inverse = scratch["inverse"][:route_count]
    block = cfg["route_block"]
    num_warps = cfg["num_warps"]
    block_e = triton.next_power_of_2(num_experts)
    _topk_hist_init_kernel[(1,)](
        hist, NUM_EXPERTS=num_experts, BLOCK_E=block_e, num_warps=num_warps
    )
    _topk_hist_kernel[(triton.cdiv(route_count, block),)](
        topk_ids,
        hist,
        route_count,
        BLOCK=block,
        num_warps=num_warps,
    )
    _topk_prefix_kernel[(1,)](
        hist,
        raw_offsets,
        tile_offsets,
        cursor,
        total_blocks,
        block_pid_map,
        BLOCK_M=block_m,
        NUM_EXPERTS=num_experts,
        MAX_BLOCKS=max_blocks,
        BLOCK_E=block_e,
        BLOCK_B=triton.next_power_of_2(max_blocks),
        num_warps=num_warps,
    )
    _topk_scatter_kernel[(triton.cdiv(route_count, block),)](
        topk_ids,
        topk_weights,
        cursor,
        raw_offsets,
        tile_offsets,
        block_pid_map,
        sorted_routes,
        sorted_weights,
        inverse,
        route_count,
        BLOCK_M=block_m,
        BLOCK=block,
        num_warps=num_warps,
    )

    routing_data = RoutingData(
        block_m=block_m,
        gate_scal=sorted_weights,
        expt_hist=hist,
        n_expts_tot=num_experts,
        n_expts_act=topk,
        expt_data=ExptData(hist, raw_offsets, tile_offsets, block_pid_map),
        topk_ids=topk_ids,
    )
    return routing_data, sorted_routes, inverse, sorted_weights
