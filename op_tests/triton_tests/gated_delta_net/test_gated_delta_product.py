# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Unit tests of the gated DeltaProduct prefill against an FP64 recurrence."""

import itertools

import pytest
import torch

import aiter.ops.triton.gated_delta_net.gated_delta_product as gdp
from aiter.ops.triton.gated_delta_net import (
    build_gated_delta_product_prefill_plan,
    gated_delta_product_prefill,
    gated_delta_product_prefill_supported,
)

K_DIM, V_DIM = 128, 64
SUPPORTED, REASON = gated_delta_product_prefill_supported(3, K_DIM, V_DIM)
needs_kernels = pytest.mark.skipif(not SUPPORTED, reason=REASON)


def make_inputs(num_tokens, num_updates=3, num_heads=20, num_states=1, seed=0):
    """Random inputs. The heads are different: some keep the state for thousands of
    tokens, some lose it in one chunk, and one decays by more than e^80 in a chunk."""
    generator = torch.Generator("cuda").manual_seed(seed)

    def normal(*shape, dtype=torch.bfloat16):
        return torch.randn(shape, dtype=dtype, device="cuda", generator=generator)

    head = torch.arange(num_heads, dtype=torch.float32, device="cuda")
    rate = -(10.0 ** (head % 5 - 5))
    rate[-1] = -6.0 * num_updates
    g = rate * normal(num_tokens, num_heads, dtype=torch.float32).abs()
    beta = normal(num_tokens, num_updates, num_heads, dtype=torch.float32)
    beta = (beta + 2.0 - 3.0 * (head % 4)).sigmoid()
    return {
        "q": normal(num_tokens, num_heads, K_DIM),
        "k": normal(num_tokens, num_updates, num_heads, K_DIM),
        "v": normal(num_tokens, num_updates, num_heads, V_DIM),
        "g": g,
        "beta": beta,
        "states": normal(num_states, num_heads, V_DIM, K_DIM, dtype=torch.float32),
    }


def reference(q, k, v, g, beta, state, snapshot=None):
    """One sequence in FP64, one update after the other."""
    q, k, v, g, beta, state = (x.double() for x in (q, k, v, g, beta, state))
    q, k = (x / (x.square().sum(-1, keepdim=True) + 1e-6).sqrt() for x in (q, k))
    decay, outputs, saved = g.exp()[..., None, None], [], None
    for t in range(q.shape[0] + 1):
        if t == snapshot:
            saved = state
        if t == q.shape[0]:
            break
        state = state * decay[t]
        for n in range(k.shape[1]):
            key = k[t, n][:, :, None]
            residual = v[t, n][:, :, None] - state @ key
            state = state + beta[t, n][:, None, None] * residual @ key.mT
        outputs.append((state @ q[t][:, :, None])[..., 0])
    o = torch.stack(outputs) * K_DIM**-0.5 if outputs else v[:, 0]
    return o, state, saved


def error(actual, expected):
    """The largest relative error of a head. The head is dimension -3."""
    difference = torch.linalg.vector_norm(actual.double() - expected, dim=(-2, -1))
    return (difference / torch.linalg.vector_norm(expected, dim=(-2, -1))).max().item()


def check(seq_lens, num_updates=3, num_heads=20, prefix_lens=None, snapshot_lens=None):
    """Outputs, final states and snapshots of a batch against the reference."""
    num_seqs = len(seq_lens)
    x = make_inputs(sum(seq_lens), num_updates, num_heads, 2 * num_seqs + 1)
    before = x["states"].clone()
    order = torch.randperm(2 * num_seqs + 1, dtype=torch.int32, device="cuda")
    live, saved = order[:num_seqs], order[num_seqs : 2 * num_seqs]
    o = gated_delta_product_prefill(
        **x,
        state_indices=live,
        plan=build_gated_delta_product_prefill_plan(
            seq_lens, num_updates, "cuda", prefix_lens, snapshot_lens
        ),
        snapshot_indices=saved,
    )
    snapshot_lens = snapshot_lens or [None] * num_seqs
    touched = {order[-1].item(): before[order[-1]]}
    ends = itertools.accumulate(seq_lens)
    for i, (length, end) in enumerate(zip(seq_lens, ends)):
        rows = [x[name][end - length : end] for name in ("q", "k", "v", "g", "beta")]
        expected = reference(*rows, before[live[i]], snapshot_lens[i])
        if length:
            actual = o[end - length : end].transpose(0, 1)
            assert error(actual, expected[0].transpose(0, 1)) < 4e-3
        assert error(x["states"][live[i]], expected[1]) < 5e-5
        if snapshot_lens[i] is not None:
            assert error(x["states"][saved[i]], expected[2]) < 5e-5
        else:
            touched[saved[i].item()] = before[saved[i]]
    for index, state in touched.items():
        assert torch.equal(x["states"][index], state)


@needs_kernels
@pytest.mark.parametrize(
    "seq_lens, prefix_lens, snapshot_lens",
    [
        ([16384], [0], [None]),  # One long prompt.
        ([13187], [32768], [13120]),  # The last chunk of a prompt, with a snapshot.
        ([3001], [16384], [None]),  # A later chunk.
        ([1500], [1000], [77]),  # A prefix and a snapshot that are not aligned.
        ([1344, 1500, 700], [0, 8192, 5], [1300, None, 0]),
        ([1, 0, 21, 22, 43, 64, 65, 255, 256, 257], None, None),
        ([40] * 12, [0, 2048] * 6, [40, 32, None, 0] * 3),
        ([0, 5], [100, 0], [0, 5]),
    ],
)
def test_matches_fp64(seq_lens, prefix_lens, snapshot_lens):
    check(seq_lens, prefix_lens=prefix_lens, snapshot_lens=snapshot_lens)


@needs_kernels
@pytest.mark.parametrize("num_updates", [1, 2, 4])
@pytest.mark.parametrize("num_heads", [1, 5])
def test_updates_and_heads(num_updates, num_heads):
    check([1100, 63], num_updates, num_heads, snapshot_lens=[1024, 33])


@needs_kernels
def test_bits_do_not_change_with_the_batch():
    seq_lens = [300, 1500, 64]
    x = make_inputs(sum(seq_lens), num_states=3)
    states = x.pop("states")

    def run(lengths, start, first_state):
        rows = {name: t[start : start + sum(lengths)] for name, t in x.items()}
        pool = states[first_state : first_state + len(lengths)].clone()
        indices = torch.arange(len(lengths), dtype=torch.int32, device="cuda")
        plan = build_gated_delta_product_prefill_plan(lengths, 3, "cuda")
        return (
            gated_delta_product_prefill(
                **rows, states=pool, state_indices=indices, plan=plan
            ),
            pool,
        )

    o, final = run(seq_lens, 0, 0)
    alone, final_alone = run([1500], 300, 1)
    assert torch.equal(o[300:1800], alone)
    assert torch.equal(final[1:2], final_alone)
    # The tokens after a token do not change its output.
    assert torch.equal(run([700], 300, 1)[0], alone[:700])


@needs_kernels
def test_padding_and_strided_rows():
    seq_lens = [90, 300, 1100]
    x = make_inputs(sum(seq_lens), num_states=3)
    before = x["states"].clone()
    plan = build_gated_delta_product_prefill_plan(seq_lens, 3, "cuda")
    indices = torch.tensor([2, -1, 0], dtype=torch.int32, device="cuda")
    o = gated_delta_product_prefill(**x, state_indices=indices, plan=plan)
    assert not o[90:390].any()
    assert torch.equal(x["states"][1], before[1])
    assert o[:90].any() and o[390:].any()

    # The inputs of a model are often columns of one wide tensor.
    wide = {}
    for name in ("q", "k", "v", "g", "beta"):
        flat = x[name].flatten(1)
        row = flat.new_full((flat.shape[0], flat.shape[1] + 32), float("nan"))
        row[:, 16:-16] = flat
        wide[name] = row[:, 16:-16].unflatten(1, x[name].shape[1:])
    states = before.clone()
    table = torch.stack([indices, indices], dim=1)
    again = gated_delta_product_prefill(
        **wide, states=states, state_indices=table[:, 1], plan=plan
    )
    assert torch.equal(o, again)
    assert torch.equal(x["states"], states)


@needs_kernels
def test_gate_and_norm():
    x = make_inputs(1100)
    states = x.pop("states")
    plan = build_gated_delta_product_prefill_plan([1100], 3, "cuda")
    indices = torch.zeros(1, dtype=torch.int32, device="cuda")
    gate, weight = (
        make_inputs(1100, num_heads=20, seed=1)["v"][:, 0],
        x["v"][0, 0].flatten(),
    )

    def run(**options):
        return gated_delta_product_prefill(
            **x, states=states.clone(), state_indices=indices, plan=plan, **options
        )

    plain, _, _ = reference(*x.values(), states[0])
    gated = plain * torch.nn.functional.silu(gate.double())
    norm = (gated.square().mean(-1, keepdim=True) + 1e-5).rsqrt()
    normed = gated * norm * weight.double().view(20, V_DIM)
    for actual, expected in (
        (run(gate=gate), gated),
        (run(gate=gate, norm_weight=weight, norm_eps=1e-5), normed),
    ):
        assert error(actual.transpose(0, 1), expected.transpose(0, 1)) < 4e-3


@needs_kernels
def test_continues_in_two_calls():
    x = make_inputs(4096 + 1187)
    one, two = x["states"].clone(), x.pop("states")
    indices = torch.zeros(1, dtype=torch.int32, device="cuda")
    plan = build_gated_delta_product_prefill_plan([4096 + 1187], 3, "cuda")
    o = gated_delta_product_prefill(**x, states=one, state_indices=indices, plan=plan)
    parts = []
    for start, length in ((0, 4096), (4096, 1187)):
        rows = {name: t[start : start + length] for name, t in x.items()}
        plan = build_gated_delta_product_prefill_plan([length], 3, "cuda", [start])
        parts.append(
            gated_delta_product_prefill(
                **rows, states=two, state_indices=indices, plan=plan
            )
        )
    assert error(torch.cat(parts).transpose(0, 1), o.double().transpose(0, 1)) < 4e-3
    assert error(two[0], one[0].double()) < 5e-5


def test_refuses_what_it_does_not_support(monkeypatch):
    if SUPPORTED:
        x = make_inputs(8)
        plan = build_gated_delta_product_prefill_plan([8], 3, "cuda")
        indices = torch.zeros(1, dtype=torch.int32, device="cuda")
        for change in (
            {"q": x["q"].float()},
            {"v": x["v"][..., :32]},
            {"g": x["g"][:4]},
            {"state_indices": indices.long()},
            {"plan": build_gated_delta_product_prefill_plan([7], 3, "cuda")},
        ):
            with pytest.raises(ValueError):
                gated_delta_product_prefill(
                    **{**x, "state_indices": indices, "plan": plan, **change}
                )
        assert not gated_delta_product_prefill_supported(5, K_DIM, V_DIM)[0]
        assert not gated_delta_product_prefill_supported(3, 96, V_DIM)[0]
    monkeypatch.setattr(gdp, "get_arch", lambda: "gfx942")
    supported, reason = gated_delta_product_prefill_supported(3, K_DIM, V_DIM)
    assert not supported and "gfx942" in reason
