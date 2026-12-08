# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Retained single-launch receive routing and canonical FP4 APRE packing.

The E64/topk8 EP4 T8192/H7168 specialization preserves the independently
accepted namedinput_async_i20_b8p2_liveprefix_m32 implementation. Its copied
helpers live beside this module; production imports do not load the isolated
experimental package. The caller checks cooperative residency before use and
owns persistent, initially-zeroed state for serial eager/graph replays.
"""

from .route_pack_cooperative import build_route_cooperative


ROUTE_PACK_NAME = "namedinput_async_i20_b8p2_liveprefix_m32"

# Keep the complete retained option set explicit. In particular, the early
# histogram gate only permits private prefix work: consumers still acquire
# complete bucket shards before resolving sources. ASYNC input, LDS readers,
# canonical padding and final DEV publication keep their original waits.
_RETAINED_OPTIONS = dict(
    workers=512, threads=512, pack_batch=16, output_group=1,
    prefix_mode="wg", wave_barrier=True, compact_bucket=False,
    copy_mode="blocks", copy_rows=32, input_mode="async",
    input_cpol=20, output_cpol=17, producer_chunks=64,
    bucket_in_registers=True, vector_inverse=True, count_vector=8,
    count_prefetch=1, lds_only_barriers=True, output_fence=True,
    early_prefix=False, prefix_register_scan=True,
    block_unroll_stages=False, block_unsigned_output=True,
    block_reuse_at_source=True, source_lifting=True,
    producer_histogram_groups=8, output_banks=8,
    histogram_transposed=False, overlap_prefix=False, expert_ranges=True,
    source_radix=8, vector_scales=True, output_bank_address=True,
    output_lds_lookahead=2, replicated_prefix=True,
    replicated_prefix_prefetch=8, payload_scale_mode=7,
    atomic_bucket_shards=4, atomic_bucket_publisher_only=True,
    atomic_bucket_dev_ack=True, async_input_grouped_rows=2,
    producer_deferred_slots=True, async_named_groups=True,
    replicated_prefix_scan_mode=2, deferred_histogram_early=True,
    async_named_live_prefix=True, async_named_zero_padding=True,
    compile_waves_per_eu=8,
)


def supports_route_pack(*, world, tokens, hidden, experts, route_k, capacity):
    """Keep the accepted specialization's original dimension/capacity ABI."""
    return (world, tokens, hidden, experts, route_k, capacity) == (
        4, 8192, 7168, 64, 8, 278528,
    )


def build_route_pack(*, rank, world, tokens, hidden, experts, route_k, capacity):
    """Build the retained cooperative launch without reading device metadata."""
    dimensions = (rank, world, tokens, hidden, experts, route_k, capacity)
    if any(type(value) is not int for value in dimensions):
        raise TypeError("Retained route+pack dimensions must be integers")
    if not 0 <= rank < world or not supports_route_pack(
            world=world, tokens=tokens, hidden=hidden, experts=experts,
            route_k=route_k, capacity=capacity):
        raise ValueError("Retained route+pack is validated for EP4/T8192/H7168/E64/topk8")
    result = build_route_cooperative(
        rank=rank, world=world, tokens=tokens, hidden=hidden,
        experts=experts, route_k=route_k, capacity=capacity, **_RETAINED_OPTIONS,
    )
    result["configuration"] = ROUTE_PACK_NAME
    return result
