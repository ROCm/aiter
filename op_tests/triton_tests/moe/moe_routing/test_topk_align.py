# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aiter.jit.utils.chip_info import get_gfx
from aiter.ops.triton.moe.moe_routing import topk_align

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is None
    or get_gfx() != "gfx1201",
    reason="gfx1201 selected large-M BF16 G1U1 route alignment coverage",
)


def _max_tiles(route_count: int, num_experts: int, block_m: int) -> int:
    if route_count <= num_experts:
        return route_count
    return (
        (max(route_count - num_experts + 1, 0) + block_m - 1) // block_m
        + num_experts
        - 1
    )


def _reference_offsets(hist: torch.Tensor, block_m: int):
    raw_offsets = torch.empty(hist.numel() + 1, dtype=torch.int32, device=hist.device)
    raw_offsets[0] = 0
    raw_offsets[1:] = torch.cumsum(hist, dim=0)

    tile_counts = torch.div(hist + block_m - 1, block_m, rounding_mode="floor")
    tile_offsets = torch.empty(hist.numel() + 1, dtype=torch.int32, device=hist.device)
    tile_offsets[0] = 0
    tile_offsets[1:] = torch.cumsum(tile_counts, dim=0)
    return raw_offsets, tile_offsets


def _assert_align_result_matches_reference(
    topk_ids, topk_weights, result, *, num_experts, block_m
):
    routing_data, gather, inverse, sorted_weights = result
    flat_ids = topk_ids.flatten()
    flat_weights = topk_weights.flatten()
    route_count = flat_ids.numel()
    hist = torch.bincount(flat_ids.long(), minlength=num_experts).to(torch.int32)
    raw_offsets, tile_offsets = _reference_offsets(hist, block_m)

    # Invert the reference tile offsets to get the expert and local tile index.
    tile_ids = torch.arange(
        _max_tiles(route_count, num_experts, block_m),
        dtype=torch.int32,
        device=topk_ids.device,
    )
    tile_experts = torch.searchsorted(tile_offsets[1:], tile_ids, right=True)
    local_tiles = tile_ids - tile_offsets[tile_experts]
    block_pid_map = torch.where(
        tile_experts < num_experts, (local_tiles << 16) | tile_experts.int(), -1
    )

    torch.testing.assert_close(routing_data.expt_data.hist, hist, rtol=0, atol=0)
    torch.testing.assert_close(
        routing_data.expt_data.token_offs_raw, raw_offsets, rtol=0, atol=0
    )
    torch.testing.assert_close(
        routing_data.expt_data.token_offs_pad, tile_offsets, rtol=0, atol=0
    )
    torch.testing.assert_close(
        routing_data.expt_data.block_pid_map, block_pid_map, rtol=0, atol=0
    )

    route_arange = torch.arange(route_count, device=topk_ids.device, dtype=torch.int32)
    torch.testing.assert_close(torch.sort(gather).values, route_arange, rtol=0, atol=0)
    torch.testing.assert_close(gather[inverse.long()], route_arange, rtol=0, atol=0)
    torch.testing.assert_close(
        sorted_weights, flat_weights[gather.long()], rtol=0, atol=0
    )

    experts = torch.arange(num_experts, dtype=topk_ids.dtype, device=topk_ids.device)
    sorted_experts = experts.repeat_interleave(hist.long(), output_size=route_count)
    torch.testing.assert_close(flat_ids[gather.long()], sorted_experts, rtol=0, atol=0)


def _assert_align_matches_reference(topk_ids, topk_weights, *, num_experts, block_m):
    result = topk_align.align_topk_ids(
        topk_ids,
        topk_weights,
        num_experts=num_experts,
        block_m=block_m,
    )
    _assert_align_result_matches_reference(
        topk_ids,
        topk_weights,
        result,
        num_experts=num_experts,
        block_m=block_m,
    )


def test_align_topk_ids_metadata_with_empty_and_uneven_experts():
    topk_ids = torch.tensor(
        [
            [0, 3, 3],
            [3, 7, 7],
            [7, 7, 7],
            [5, 5, 0],
        ],
        dtype=torch.int32,
        device="cuda",
    )
    topk_weights = torch.arange(
        topk_ids.numel(), dtype=torch.float32, device="cuda"
    ).reshape_as(topk_ids)

    _assert_align_matches_reference(topk_ids, topk_weights, num_experts=8, block_m=4)


def test_align_topk_ids_all_routes_target_one_expert():
    topk_ids = torch.zeros((1025, 8), dtype=torch.int32, device="cuda")
    topk_weights = torch.rand((1025, 8), dtype=torch.float32, device="cuda")

    _assert_align_matches_reference(
        topk_ids,
        topk_weights,
        num_experts=256,
        block_m=topk_align.get_topk_align_config()["block_m"],
    )


def test_align_topk_ids_alternating_m():
    torch.manual_seed(2026)
    block_m = topk_align.get_topk_align_config()["block_m"]
    # Reuse a bucket, cross into a larger one, then return to the first bucket.
    for tokens, active_experts in ((1152, 256), (2048, 16), (2049, 256), (1152, 16)):
        ids = torch.randint(
            0, active_experts, (tokens, 8), dtype=torch.int32, device="cuda"
        )
        weights = torch.rand((tokens, 8), dtype=torch.float32, device="cuda")
        _assert_align_matches_reference(ids, weights, num_experts=256, block_m=block_m)


def test_align_topk_ids_keeps_results_separate_across_streams():
    ids_a = torch.tensor([[0, 1, 1, 7], [7, 7, 3, 3]], dtype=torch.int32, device="cuda")
    ids_b = 7 - ids_a
    weights_a = torch.ones_like(ids_a, dtype=torch.float32)
    weights_b = 2 * weights_a
    stream = torch.cuda.Stream()

    result_a = topk_align.align_topk_ids(ids_a, weights_a, num_experts=8, block_m=4)
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        result_b = topk_align.align_topk_ids(ids_b, weights_b, num_experts=8, block_m=4)
    torch.cuda.current_stream().wait_stream(stream)

    _assert_align_result_matches_reference(
        ids_a, weights_a, result_a, num_experts=8, block_m=4
    )
    _assert_align_result_matches_reference(
        ids_b, weights_b, result_b, num_experts=8, block_m=4
    )
