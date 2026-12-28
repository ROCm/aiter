"""Unit tests for ep_sort_routing (expert-parallel sort), triton and gluon backends."""

import pytest
import torch
import triton

from aiter.ops.triton.moe.moe_routing.routing import (
    EpScatterGeometry,
    _compute_expt_data_internal,
    compute_expt_data_torch,
    ep_sort_routing,
)
from aiter.ops.triton.utils._triton.arch_info import get_arch

_ARCHS = {
    "triton": ("gfx950", "gfx1250", "gfx1250-strict"),
    "gluon": ("gfx1250", "gfx1250-strict"),
}


def _skip_unsupported(backend):
    if get_arch() not in _ARCHS[backend]:
        pytest.skip(f"ep_sort_routing backend {backend} is not tested on {get_arch()}")


def generate_ep_sort_routing_inputs(
    n_tokens,
    n_expts_tot,
    n_expts_act,
    ep,
    rank=0,
    n_pad_rows=0,
    with_geometry=False,
    skew=False,
    seed=0,
):
    """Inputs of ep_sort_routing for one rank, in its argument order.

    The ids are the global top-k of random logits. ``n_pad_rows`` rows at the
    end are dead (``num_local_tokens``). ``skew`` sends most gates to 4 experts.
    """
    gen = torch.Generator(device="cuda").manual_seed(seed)
    logits = torch.randn(
        (n_tokens, n_expts_tot), dtype=torch.float32, device="cuda", generator=gen
    )
    if skew:
        logits[:, :4] += 4.0
    vals, ids = torch.topk(logits, n_expts_act, dim=-1)
    dispatch_weights = torch.softmax(vals, dim=-1)
    dispatch_ids = ids.to(torch.int32)
    n_local = n_expts_tot // ep
    # One entry longer than the global count, as the callers pass it.
    expert_map = torch.full((n_expts_tot + 1,), -1, dtype=torch.int32, device="cuda")
    expert_map[rank * n_local : (rank + 1) * n_local] = torch.arange(
        n_local, dtype=torch.int32, device="cuda"
    )
    num_local_tokens = torch.tensor(
        [n_tokens - n_pad_rows], dtype=torch.int32, device="cuda"
    )
    n_gates = n_tokens * n_expts_act
    tokens_per_expt = max(1, n_gates // n_expts_tot)
    block_m = max(16, min(triton.next_power_of_2(tokens_per_expt), 128))
    expt_data_bufs = _compute_expt_data_internal(
        n_local, n_gates, block_m, dispatch_ids.device
    )
    geometry = None
    if with_geometry:
        max_tok = max(1, n_tokens // 4)
        geometry = EpScatterGeometry(
            src_token_map=torch.randperm(n_tokens, device="cuda", generator=gen).to(
                torch.int32
            ),
            max_tokens_per_rank=max_tok,
            peer_rows=max_tok * n_expts_act,
        )
    return (
        dispatch_weights,
        dispatch_ids,
        expert_map,
        n_local,
        num_local_tokens,
        n_tokens,
        n_expts_act,
        n_gates,
        expt_data_bufs,
        geometry,
    )


def ep_sort_routing_torch(
    dispatch_weights,
    dispatch_ids,
    expert_map,
    num_local_experts,
    num_local_tokens,
    topk,
    n_gates,
    block_m,
    max_n_tiles,
    geometry,
):
    """Stable reference: the live gates sorted by local expert, then by gate index."""
    n_bins = triton.next_power_of_2(num_local_experts + 1)
    ids = dispatch_ids.reshape(-1).long().clamp(0, expert_map.numel() - 1)
    local = expert_map[ids].long()
    live = (local >= 0) & (local < num_local_experts)
    if num_local_tokens is not None:
        rows = torch.arange(n_gates, device="cuda") // topk
        live &= rows < num_local_tokens.long()
    expt = torch.where(live, local, num_local_experts)
    hist = torch.bincount(expt[live], minlength=n_bins).to(torch.int32)
    n_live = int(live.sum())
    gather = torch.argsort(expt, stable=True)[:n_live]
    scatter = torch.zeros(n_gates, dtype=torch.int32, device="cuda")
    scatter[gather] = torch.arange(n_live, dtype=torch.int32, device="cuda")
    expt_data = compute_expt_data_torch(
        hist[:num_local_experts], num_local_experts, n_gates, block_m
    )
    block_pid_map = torch.full((max_n_tiles,), -1, dtype=torch.int32, device="cuda")
    block_pid_map[: expt_data.block_pid_map.numel()] = expt_data.block_pid_map
    dst_row = None
    if geometry is not None:
        enc = geometry.src_token_map[gather // topk].long()
        origin_pe = enc // geometry.max_tokens_per_rank
        origin_lid = enc - origin_pe * geometry.max_tokens_per_rank
        dst_row = torch.full((n_gates,), -1, dtype=torch.int32, device="cuda")
        dst_row[:n_live] = (
            origin_pe * geometry.peer_rows + origin_lid * topk + gather % topk
        ).to(torch.int32)
    return {
        "gate_valid": live.to(torch.int32),
        "hist": hist,
        "expt": expt,
        "gather": gather.to(torch.int32),
        "scatter": scatter,
        "gate_scal": dispatch_weights.reshape(-1).float()[gather],
        "token_offs_raw": expt_data.token_offs_raw,
        "token_offs_pad": expt_data.token_offs_pad,
        "block_pid_map": block_pid_map,
        "dst_row": dst_row,
        "n_live": n_live,
    }


def _check(inputs, backend):
    w, ids, emap, n_local, nlt, m, topk, n_gates, bufs, geometry = inputs
    hist, gather, scatter, gate_scal, gate_valid, dst_row = ep_sort_routing(
        w, ids, emap, n_local, nlt, m, topk, n_gates, bufs, geometry, backend=backend
    )
    ref = ep_sort_routing_torch(
        w,
        ids,
        emap,
        n_local,
        nlt,
        topk,
        n_gates,
        1 << bufs[5],
        bufs[2].numel(),
        geometry,
    )
    n_live = ref["n_live"]
    exact = {"rtol": 0, "atol": 0}
    torch.testing.assert_close(gate_valid, ref["gate_valid"], **exact)
    torch.testing.assert_close(hist, ref["hist"], **exact)
    torch.testing.assert_close(bufs[0], ref["token_offs_raw"], **exact)
    torch.testing.assert_close(bufs[1], ref["token_offs_pad"], **exact)
    torch.testing.assert_close(bufs[2], ref["block_pid_map"], **exact)

    # Order-free checks: these hold for both backends.
    live = gate_valid.bool()
    live_idx = live.nonzero().squeeze(1)
    torch.testing.assert_close(
        gather[scatter[live_idx].long()], live_idx.to(torch.int32), **exact
    )
    torch.testing.assert_close(
        ref["expt"][gather[:n_live].long()], ref["expt"][ref["gather"].long()], **exact
    )
    assert bool((scatter[~live] == 0).all()), "a dead gate must scatter to row 0"
    torch.testing.assert_close(
        gate_scal[scatter[live_idx].long()],
        w.reshape(-1).float()[live_idx],
        **exact,
    )
    if geometry is None:
        assert dst_row is None
    else:
        torch.testing.assert_close(
            dst_row[scatter[live_idx].long()],
            ref["dst_row"][ref["scatter"][live_idx].long()],
            **exact,
        )
        torch.testing.assert_close(dst_row[n_live:], ref["dst_row"][n_live:], **exact)

    if backend == "gluon":
        # The gluon kernel is stable: ascending gate index inside an expert.
        torch.testing.assert_close(gather[:n_live], ref["gather"], **exact)
        torch.testing.assert_close(scatter, ref["scatter"], **exact)
        torch.testing.assert_close(gate_scal[:n_live], ref["gate_scal"], **exact)


@pytest.mark.parametrize("backend", ["triton", "gluon"])
@pytest.mark.parametrize("n_tokens", [1, 7, 64, 1000, 4096])
@pytest.mark.parametrize(
    "n_expts_tot, n_expts_act, ep", [(256, 8, 8), (128, 4, 4), (256, 8, 1)]
)
@pytest.mark.parametrize("last_rank", [False, True])
@pytest.mark.parametrize("pad_rows", [False, True])
@pytest.mark.parametrize("with_geometry", [False, True])
def test_ep_sort_routing(
    backend, n_tokens, n_expts_tot, n_expts_act, ep, last_rank, pad_rows, with_geometry
):
    _skip_unsupported(backend)
    inputs = generate_ep_sort_routing_inputs(
        n_tokens,
        n_expts_tot,
        n_expts_act,
        ep,
        rank=ep - 1 if last_rank else 0,
        n_pad_rows=n_tokens // 3 if pad_rows else 0,
        with_geometry=with_geometry,
        seed=n_tokens,
    )
    _check(inputs, backend)


@pytest.mark.parametrize("backend", ["triton", "gluon"])
@pytest.mark.parametrize("n_tokens", [100, 4096])
def test_ep_sort_routing_skewed(backend, n_tokens):
    _skip_unsupported(backend)
    inputs = generate_ep_sort_routing_inputs(
        n_tokens, 256, 8, 8, skew=True, with_geometry=True, seed=1
    )
    _check(inputs, backend)


@pytest.mark.parametrize("backend", ["triton", "gluon"])
def test_ep_sort_routing_no_row_mask_bad_ids(backend):
    """Ids out of [0, E_map) are clamped the same way by both backends."""
    _skip_unsupported(backend)
    inputs = list(generate_ep_sort_routing_inputs(64, 256, 8, 8, seed=2))
    ids = inputs[1].clone()
    ids[0, 0] = -1
    ids[1, 0] = 9999
    inputs[1] = ids
    inputs[4] = None
    _check(tuple(inputs), backend)


def test_ep_sort_routing_gluon_many_experts():
    """512 local experts (hist has 1024 bins): gluon and the auto backend are correct."""
    _skip_unsupported("gluon")
    inputs = generate_ep_sort_routing_inputs(1000, 512, 8, 1, n_pad_rows=10, seed=3)
    _check(inputs, "gluon")
    _check(generate_ep_sort_routing_inputs(1000, 512, 8, 1, seed=3), None)
