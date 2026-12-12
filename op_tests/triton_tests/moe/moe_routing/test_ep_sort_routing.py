# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Unit tests for ep_sort_routing, the expert-parallel sort.

Inference engines mark padded rows (e.g. CUDA-graph padding) with expert id -1.
Such ids, and ids past the expert table, must never count as a local expert:
the tests check every output against a torch reference that treats them as
padding, on the ranks that own the first and last experts.
"""

import pytest
import torch
import triton

from aiter.ops.triton.moe.moe_routing.routing import (
    _compute_expt_data_internal,
    compute_expt_data_torch,
    ep_sort_routing,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

# (n_expts_tot, n_ranks, topk): DeepSeek-like 256 experts, and a smaller layout.
SHAPES = [(256, 8, 8), (128, 4, 4)]
PADDING_ID = -1
BAD_IDS = [
    pytest.param(PADDING_ID, id="id_neg1"),
    pytest.param("too_large", id="id_past_table"),
]


def _expert_map(n_expts_tot, n_ranks, rank, placement):
    n_local = n_expts_tot // n_ranks
    if placement == "linear":
        owned = torch.arange(rank * n_local, (rank + 1) * n_local, device="cuda")
    else:  # round_robin
        owned = torch.arange(rank, n_expts_tot, n_ranks, device="cuda")
    emap = torch.full((n_expts_tot,), -1, dtype=torch.int32, device="cuda")
    emap[owned] = torch.arange(n_local, dtype=torch.int32, device="cuda")
    return emap, n_local


def _block_m(n_gates, n_expts_tot):
    return max(16, min(triton.next_power_of_2(max(1, n_gates // n_expts_tot)), 128))


def _routes(n_tokens, n_expts_tot, topk, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    logits = torch.randn(
        n_tokens, n_expts_tot, dtype=torch.float32, device="cuda", generator=g
    )
    w, ids = torch.topk(logits.softmax(-1), topk, dim=-1)
    return ids.to(torch.int32).contiguous(), w.contiguous()


def _run(ids, w, emap, n_local, block_m, num_local_tokens=None):
    n_tokens, topk = ids.shape
    n_gates = n_tokens * topk
    bufs = _compute_expt_data_internal(n_local, n_gates, block_m, ids.device)
    hist, topk_indx, gate_indx, gate_scal, gate_valid, _ = ep_sort_routing(
        w, ids, emap, n_local, num_local_tokens, n_tokens, topk, n_gates, bufs
    )
    return hist, topk_indx, gate_indx, gate_scal, gate_valid, bufs[:3]


def _check(out, ids, w, emap, n_local, block_m, num_local_tokens=None):
    """Compare ep_sort_routing against a torch reference that treats every id
    outside [0, n_expts_tot) as padding, never as a real expert."""
    hist, topk_indx, gate_indx, gate_scal, gate_valid, (offs_raw, offs_pad, pid_map) = (
        out
    )
    n_tokens, topk = ids.shape
    n_gates = n_tokens * topk
    flat = ids.reshape(-1).long()
    in_range = (flat >= 0) & (flat < emap.numel())
    local = torch.where(in_range, emap[flat.clamp(0, emap.numel() - 1)].long(), -1)
    valid = local >= 0
    if num_local_tokens is not None:
        valid &= torch.arange(n_gates, device=ids.device) // topk < int(
            num_local_tokens
        )
    ref_hist = torch.bincount(local[valid], minlength=n_local).int()
    ref = compute_expt_data_torch(ref_hist, n_local, n_gates, block_m)

    assert torch.equal(gate_valid.bool(), valid), "gate_valid mismatch"
    assert torch.equal(hist[:n_local], ref_hist), "hist mismatch"
    assert torch.equal(offs_raw, ref.token_offs_raw), "token_offs_raw mismatch"
    assert torch.equal(offs_pad, ref.token_offs_pad), "token_offs_pad mismatch"
    assert torch.equal(pid_map, ref.block_pid_map), "block_pid_map mismatch"

    # Every valid gate owns one sorted row inside its expert's slice, and the
    # two index maps are inverse on those rows.
    gates = valid.nonzero().flatten()
    n_valid = gates.numel()
    pos = gate_indx.long()[gates]
    assert torch.equal(pos.sort().values, torch.arange(n_valid, device=ids.device))
    assert torch.equal(topk_indx.long()[pos], gates)
    expert_of_pos = torch.searchsorted(ref.token_offs_raw[1:].long(), pos, right=True)
    assert torch.equal(expert_of_pos, local[gates])
    assert torch.equal(gate_scal[pos], w.reshape(-1)[gates])


@pytest.mark.parametrize("n_expts_tot, n_ranks, topk", SHAPES)
@pytest.mark.parametrize("n_tokens", [1, 4, 63, 512])
@pytest.mark.parametrize(
    "rank",
    [
        pytest.param(0, id="rank_first"),
        pytest.param(1, id="rank1"),
        pytest.param(-1, id="rank_last"),
    ],
)
@pytest.mark.parametrize("bad_id", BAD_IDS)
def test_ep_sort_routing_all_padding(
    n_expts_tot, n_ranks, topk, n_tokens, rank, bad_id
):
    """No gate is real: nothing is valid and no matmul tile is scheduled, on
    every rank -- including the one that owns expert 0 (or the last expert)."""
    emap, n_local = _expert_map(n_expts_tot, n_ranks, rank % n_ranks, "linear")
    fill = PADDING_ID if bad_id == PADDING_ID else n_expts_tot + 3
    ids = torch.full((n_tokens, topk), fill, dtype=torch.int32, device="cuda")
    w = torch.rand(n_tokens, topk, dtype=torch.float32, device="cuda")
    block_m = _block_m(ids.numel(), n_expts_tot)
    out = _run(ids, w, emap, n_local, block_m)
    _check(out, ids, w, emap, n_local, block_m)
    assert not out[4].any()
    assert out[5][1][-1].item() == 0, "a tile was scheduled for padding"


@pytest.mark.parametrize("n_expts_tot, n_ranks, topk", SHAPES)
@pytest.mark.parametrize("n_tokens", [1, 7, 33, 256, 4096])
@pytest.mark.parametrize("rank", [0, 3])
@pytest.mark.parametrize("placement", ["linear", "round_robin"])
@pytest.mark.parametrize("local_tokens", [None, "half"])
def test_ep_sort_routing_mixed(
    n_expts_tot, n_ranks, topk, n_tokens, rank, placement, local_tokens
):
    """Real routes mixed with padding rows, single padded slots and ids past
    the expert table, optionally with num_local_tokens masking the tail rows."""
    emap, n_local = _expert_map(n_expts_tot, n_ranks, rank, placement)
    ids, w = _routes(n_tokens, n_expts_tot, topk, seed=n_tokens + rank)
    g = torch.Generator(device="cuda").manual_seed(1)
    slot = torch.rand(ids.shape, dtype=torch.float32, device="cuda", generator=g)
    ids[slot < 0.2] = PADDING_ID
    ids[(slot >= 0.2) & (slot < 0.25)] = n_expts_tot
    ids[n_tokens // 2 :: 3] = PADDING_ID  # whole padding rows
    nlt = None
    if local_tokens == "half":
        nlt = torch.tensor([max(1, n_tokens // 2)], dtype=torch.int32, device="cuda")
    block_m = _block_m(ids.numel(), n_expts_tot)
    _check(
        _run(ids, w, emap, n_local, block_m, nlt), ids, w, emap, n_local, block_m, nlt
    )


@pytest.mark.parametrize("rank", [0, 5])
@pytest.mark.parametrize("n_tokens", [8, 40])
def test_ep_sort_routing_cuda_graph_replay(rank, n_tokens):
    """One captured sort replayed over changing contents: real, all padding,
    mixed, real again. The histogram/ticket scratch must come back zeroed
    after every replay, so each replay and a final eager call stay exact."""
    n_expts_tot, n_ranks, topk = 256, 8, 8
    emap, n_local = _expert_map(n_expts_tot, n_ranks, rank, "linear")
    block_m = _block_m(n_tokens * topk, n_expts_tot)
    ids = torch.empty(n_tokens, topk, dtype=torch.int32, device="cuda")
    w = torch.empty(n_tokens, topk, dtype=torch.float32, device="cuda")

    def load(kind, seed):
        new_ids, new_w = _routes(n_tokens, n_expts_tot, topk, seed)
        if kind == "padding":
            new_ids.fill_(PADDING_ID)
        elif kind == "mixed":
            new_ids[n_tokens // 2 :] = PADDING_ID
            new_ids[0, 0] = PADDING_ID
        ids.copy_(new_ids)
        w.copy_(new_w)

    load("real", 0)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        _run(ids, w, emap, n_local, block_m)  # compile + allocate the scratch
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = _run(ids, w, emap, n_local, block_m)

    for i, kind in enumerate(["real", "padding", "mixed", "real", "padding", "mixed"]):
        load(kind, seed=10 + i)
        graph.replay()
        torch.cuda.synchronize()
        _check(out, ids, w, emap, n_local, block_m)

    load("mixed", seed=99)
    _check(_run(ids, w, emap, n_local, block_m), ids, w, emap, n_local, block_m)
