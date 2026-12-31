# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""contiguous_psum_remap of the gfx1250 grouped MoE against a torch reference: expert
starts and ends of the tile-aligned layout, the routes' rows, the row -> token map and
the expert map, for expert counts on both sides of a workgroup's lanes, for routes that
end inside a lane's share, with dropped routes and with an unwritten tail."""

import pytest
import torch

from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl import grouped_moe_gfx1250 as grouped

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_gfx_runtime() != "gfx1250",
    reason="gfx1250 only",
)


def _routing(numel, experts, seed):
    """(counts, masked rows, expert and slot of every route, rows an expert may have):
    skewed, so that one expert owns many tiles and some own none."""
    g = torch.Generator().manual_seed(seed)
    weight = torch.rand(experts, generator=g) ** 4 + 1e-6
    weight[-1] = weight.sum() / 8
    expert = torch.multinomial(weight, numel, replacement=True, generator=g)
    order = expert.argsort(stable=True)
    counts = torch.bincount(expert, minlength=experts)
    slot = torch.empty_like(expert)
    before = torch.cumsum(counts, 0) - counts
    slot[order] = torch.arange(numel) - before[expert[order]]
    max_m = int(counts.max()) + 3
    return counts, expert * max_m + slot, expert, slot, max_m


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("tile_m,fine", [(16, 16), (64, 64), (128, 64)])
@pytest.mark.parametrize(
    "numel,experts",
    [(1, 1), (11, 513), (2047, 64), (2048, 512), (2049, 513), (11275, 513)]
    + [(33000, 896), (45056, 2048), (180224, 513)],
)
def test_layout(numel, experts, tile_m, fine, packed):
    counts, masked, expert, slot, max_m = _routing(numel, experts, numel)
    aligned = -(-counts // tile_m) * tile_m
    starts = torch.cumsum(aligned, 0) - aligned
    valid = numel - numel // 5
    dropped = torch.zeros(numel, dtype=torch.bool)
    dropped[7::101] = True
    masked[dropped] = -1
    token = torch.full((int(aligned.sum()),), -1)
    for limit in (None, valid):
        kept = ~dropped & (torch.arange(numel) < (numel if limit is None else limit))
        want = torch.where(kept, starts[expert] + slot, masked)
        want_token = token.clone()
        want_token[want[kept]] = torch.arange(numel)[kept] // 11
        rows = masked.int().cuda()
        got_token = token.int().cuda()
        got_starts, psum, total, tiles = grouped.contiguous_psum_remap(
            counts.int().cuda(),
            rows,
            experts,
            max_m,
            tile_m,
            expert_tile_m=fine,
            packed_expert_map=packed,
            num_valid_routes=(
                None if limit is None else torch.tensor([limit], device="cuda")
            ),
            row_to_token=got_token,
            topk=11,
        )
        assert torch.equal(got_starts.cpu().long(), starts)
        assert torch.equal(psum.cpu().long(), starts + counts)
        assert int(total) == max(int(aligned.sum()), tile_m)
        assert torch.equal(rows.cpu().long(), want)
        assert torch.equal(got_token.cpu().long(), want_token)
        owner = torch.repeat_interleave(torch.arange(experts), aligned // fine)
        if packed:
            nth = torch.arange(owner.numel()) - (starts // fine)[owner]
            ends = (starts + counts)[owner]
            owner = ends << 32 | owner | (nth > 0).long() << 31
        assert torch.equal(tiles[: owner.numel()].cpu().long(), owner)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
