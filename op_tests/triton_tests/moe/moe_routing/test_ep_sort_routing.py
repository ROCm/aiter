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

PADDING_ID = -1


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


@pytest.mark.parametrize(
    "rank, fill",
    [
        pytest.param(0, PADDING_ID, id="negative_on_first_owner"),
        pytest.param(7, 259, id="past_table_on_last_owner"),
    ],
)
def test_ep_sort_routing_all_padding(rank, fill):
    """Clamping an invalid id would select an expert owned by this rank."""
    n_expts_tot, n_ranks, topk, n_tokens = 256, 8, 8, 1
    emap, n_local = _expert_map(n_expts_tot, n_ranks, rank, "linear")
    ids = torch.full((n_tokens, topk), fill, dtype=torch.int32, device="cuda")
    w = torch.rand(n_tokens, topk, dtype=torch.float32, device="cuda")
    block_m = _block_m(ids.numel(), n_expts_tot)
    out = _run(ids, w, emap, n_local, block_m)
    _check(out, ids, w, emap, n_local, block_m)
    assert not out[4].any()
    assert out[5][1][-1].item() == 0, "a tile was scheduled for padding"


@pytest.mark.parametrize(
    "rank, placement, local_tokens",
    [
        (0, "linear", None),
        (7, "round_robin", None),
        (0, "linear", 16),
    ],
)
def test_ep_sort_routing_mixed(rank, placement, local_tokens):
    """Mix valid and invalid slots, optionally masking a valid tail route."""
    n_expts_tot, n_ranks, topk, n_tokens = 256, 8, 8, 33
    emap, n_local = _expert_map(n_expts_tot, n_ranks, rank, placement)
    ids, w = _routes(n_tokens, n_expts_tot, topk, seed=n_tokens + rank)
    ids[0, 0] = PADDING_ID
    ids[0, 1] = n_expts_tot
    ids[0, 2] = 0
    ids[0, 3] = n_expts_tot - 1
    ids[1] = PADDING_ID
    ids[-1, 0] = 0
    nlt = None
    if local_tokens is not None:
        nlt = torch.tensor([local_tokens], dtype=torch.int32, device="cuda")
    block_m = _block_m(ids.numel(), n_expts_tot)
    _check(
        _run(ids, w, emap, n_local, block_m, nlt), ids, w, emap, n_local, block_m, nlt
    )
