# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Retained single-launch receive routing and canonical FP4 APRE packing.

The E64/topk8 EP4 T>=4096/H7168 specialization preserves the independently
accepted namedinput_async_i20_b8p2_liveprefix_m32 implementation. Its copied
helpers live beside this module; production imports do not load the isolated
experimental package. The caller checks cooperative residency before use and
owns persistent, initially-zeroed state for serial eager/graph replays.
"""

from .route_pack_cooperative import build_route_cooperative

ROUTE_PACK_NAME = "namedinput_async_i20_b8p2_liveprefix_m32"


def supports_route_pack(*, world, tokens, hidden, experts, route_k, capacity):
    """Keep canonical M256 padding and the model's dimension/capacity ABI."""
    return (
        (world, hidden, experts, route_k) in ((4, 7168, 64, 8), (4, 5120, 96, 6))
        and tokens >= 4096
        and capacity == (world * tokens * route_k + experts * 255 + 255) // 256 * 256
    )


def build_route_pack(*, rank, world, tokens, hidden, experts, route_k, capacity):
    """Build the retained cooperative launch without reading device metadata."""
    dimensions = (rank, world, tokens, hidden, experts, route_k, capacity)
    if any(type(value) is not int for value in dimensions):
        raise TypeError("Retained route+pack dimensions must be integers")
    if not 0 <= rank < world or not supports_route_pack(
        world=world,
        tokens=tokens,
        hidden=hidden,
        experts=experts,
        route_k=route_k,
        capacity=capacity,
    ):
        raise ValueError("Unsupported EP4 retained route+pack profile")
    result = build_route_cooperative(
        rank=rank,
        world=world,
        tokens=tokens,
        hidden=hidden,
        experts=experts,
        route_k=route_k,
        capacity=capacity,
    )
    result["configuration"] = ROUTE_PACK_NAME
    return result
