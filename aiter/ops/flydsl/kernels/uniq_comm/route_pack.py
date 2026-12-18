# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Accepted EP4 receive routing and canonical FP4 APRE packing.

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
        and capacity >= (world * tokens * route_k + experts * 255 + 255) // 256 * 256
    )


def build_route_pack(*, rank, world, tokens, hidden, experts, route_k, capacity,
                     token_capacity=None, token_counts=None, runtime_extent=False,
                     profile_tokens=None):
    """Build the accepted split or cooperative launch without reading device metadata."""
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
    from .ep4_quant_route_config import route_profile
    if profile_tokens is not None and (type(profile_tokens) is not int
                                      or not 4096 <= profile_tokens <= tokens):
        raise ValueError("Route profile must be a retained representative within its execution bound")
    profile = route_profile(tokens if profile_tokens is None else profile_tokens,
                            hidden, experts, route_k)
    if profile is not None and profile[0] == "split":
        from .route_pack_ep4_split import build_route_split
        result = build_route_split(rank=rank, world=world, tokens=tokens, hidden=hidden,
                                   experts=experts, route_k=route_k, capacity=capacity,
                                   workers=profile[1], token_capacity=token_capacity,
                                   token_counts=token_counts, runtime_extent=runtime_extent)
        result["configuration"] = f"split_w{profile[1]}_b4_c64_m32"
        return result
    options = {}
    if profile is not None and profile[0] == "cooperative":
        options = dict(workers=profile[1], output_banks=profile[2],
                       output_lds_lookahead=profile[3])
    result = build_route_cooperative(
        rank=rank,
        world=world,
        tokens=tokens,
        hidden=hidden,
        experts=experts,
        route_k=route_k,
        capacity=capacity,
        token_capacity=token_capacity, token_counts=token_counts, runtime_extent=runtime_extent,
        **options,
    )
    result["configuration"] = (
        f"cooperative_w{profile[1]}_b{profile[2]}p{profile[3]}_c64_m32"
        if options else ROUTE_PACK_NAME)
    return result
