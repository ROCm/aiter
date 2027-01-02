# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Unit tests of the gated DeltaProduct decode against an FP64 calculation."""

import itertools

import pytest
import torch
import torch.nn.functional as F

from aiter.ops.triton.gated_delta_net import (
    gated_delta_product_decode,
    gated_delta_product_decode_supported,
)
from aiter.ops.triton.utils._triton import arch_info

K_DIM, V_DIM = 128, 64
LOWER_BOUND = -2.0  # The decay of many tokens has this limit.
SUPPORTED, REASON = gated_delta_product_decode_supported(3, 1, K_DIM, V_DIM)
needs_kernel = pytest.mark.skipif(not SUPPORTED, reason=REASON)


@pytest.fixture(autouse=True)
def nan_in_new_tensors():
    """An output that the kernel does not write must not look like a zero."""
    torch.use_deterministic_algorithms(True)
    yield
    torch.use_deterministic_algorithms(False)


def make_inputs(
    num_seqs,
    window=1,
    num_updates=3,
    num_heads=20,
    layout="qkv",
    num_slots=None,
    lengths=None,
    seed=0,
):
    """Random inputs. Each window starts from a different number of accepted tokens."""
    generator = torch.Generator("cuda").manual_seed(seed)

    def normal(*shape, dtype=torch.bfloat16):
        return torch.randn(shape, dtype=dtype, device="cuda", generator=generator)

    num_slots = num_slots or num_seqs * window + 3
    channels = num_heads * (K_DIM + num_updates * (K_DIM + V_DIM))
    # The channels of a token are adjacent in one layout, the tokens in the other.
    conv_states = normal(num_slots, channels, window + 2)
    if layout == "qkv":
        conv_states = conv_states.mT.contiguous().mT
    lengths = lengths or [window] * num_seqs
    slots = torch.randperm(num_slots, device="cuda", generator=generator)
    num_tokens = sum(lengths)
    return {
        "qkv": normal(num_tokens, channels),
        "decay_logits": normal(num_tokens, num_heads) * 2,
        "update_logits": normal(num_tokens, num_heads * num_updates) * 4,
        "a_log": normal(num_heads, dtype=torch.float32) * 2 - 1,
        "dt_bias": normal(num_heads, dtype=torch.float32),
        "conv_states": conv_states,
        "conv_weight": normal(channels, 4),
        "states": normal(num_slots, num_heads, V_DIM, K_DIM, dtype=torch.float32),
        "state_indices": slots[: num_seqs * window].int().view(num_seqs, window),
        "cu_seqlens": torch.tensor(
            [0, *itertools.accumulate(lengths)], dtype=torch.int32, device="cuda"
        ),
        "num_accepted_tokens": torch.arange(
            num_seqs, dtype=torch.int32, device="cuda"
        ).remainder(window)
        + 1,
    }


def split(x, layout, num_heads):
    """q [T, H, K], k [T, N, H, K] and v [T, N, H, V] of channels [T, C]."""
    q_dim = num_heads * K_DIM
    num_updates = (x.shape[1] - q_dim) // (num_heads * (K_DIM + V_DIM))
    sizes = [q_dim, num_updates * q_dim, num_updates * num_heads * V_DIM]
    if layout == "qkv":
        q, k, v = x.split(sizes, 1)
        k, v = (y.unflatten(1, (num_heads, num_updates, -1)) for y in (k, v))
        k, v = k.transpose(1, 2), v.transpose(1, 2)
    else:
        v, k, q = x.split(sizes[::-1], 1)
        k, v = (y.unflatten(1, (num_updates, num_heads, -1)) for y in (k, v))
    return q.unflatten(1, (num_heads, -1)), k, v


def reference(x, layout="qkv", decay_lower_bound=LOWER_BOUND):
    """Outputs, states and convolution states in FP64, one token after the other."""
    wide = {name: y.double() for name, y in x.items() if y.is_floating_point()}
    states, conv_states = wide["states"], wide["conv_states"]
    num_tokens, num_heads = wide["decay_logits"].shape
    g = F.softplus(wide["decay_logits"] + wide["dt_bias"]) * -wide["a_log"].exp()
    decay = g.clamp_min(decay_lower_bound).exp()
    beta = wide["update_logits"].sigmoid()
    if layout == "qkv":
        beta = beta.unflatten(1, (num_heads, -1)).mT
    else:
        beta = beta.unflatten(1, (-1, num_heads))
    o = states.new_zeros(num_tokens, num_heads, V_DIM)
    starts = x["cu_seqlens"].tolist()
    accepted = x["num_accepted_tokens"].tolist()
    for i, slots in enumerate(x["state_indices"].tolist()):
        start, end, first = starts[i], starts[i + 1], accepted[i] - 1
        if start == end or min(slots[0], slots[first]) < 0:
            continue
        conv_state = conv_states[slots[0]]
        tokens = torch.cat(
            [conv_state[:, first : first + 3].mT, wide["qkv"][start:end]]
        )
        conv_state[:, : end - start + 2] = tokens[1:].mT
        windows = tokens.unfold(0, 4, 1)
        q, k, v = split(
            F.silu((windows * wide["conv_weight"]).sum(-1)), layout, num_heads
        )
        q, k = (y / (y.square().sum(-1, keepdim=True) + 1e-6).sqrt() for y in (q, k))
        state = states[slots[first]]
        for t in range(end - start):
            state = state * decay[start + t][:, None, None]
            for n in range(k.shape[1]):
                key = k[t, n][:, :, None]
                rest = v[t, n][:, :, None] - state @ key
                state = state + beta[start + t, n][:, None, None] * rest @ key.mT
            o[start + t] = (state @ q[t][:, :, None])[..., 0] * K_DIM**-0.5
            if slots[t] >= 0:
                states[slots[t]] = state
    return o, states, conv_states


def assert_near(actual, expected, limit):
    """Compare the vectors of the last dimension. A zero vector must be exact."""
    error = torch.linalg.vector_norm(actual.double() - expected, dim=-1)
    norm = torch.linalg.vector_norm(expected, dim=-1)
    assert (error <= limit * norm).all(), (error / norm).nan_to_num().max().item()


def check(x, layout="qkv"):
    """Outputs and both pools, also the slots that no sequence uses."""
    o, states, conv_states = reference(x, layout)
    actual = gated_delta_product_decode(
        **x, layout=layout, decay_lower_bound=LOWER_BOUND
    )
    assert_near(actual, o, 4e-3)  # bf16 outputs.
    assert_near(x["states"].flatten(2), states.flatten(2), 5e-5)
    assert torch.equal(x["conv_states"].double(), conv_states)
    return actual


@needs_kernel
@pytest.mark.parametrize("layout", ["qkv", "vkq"])
@pytest.mark.parametrize(
    "num_seqs, window, lengths",
    [
        (1, 1, None),
        (70, 1, None),
        (5, 2, None),
        (4, 3, [3, 1, 2, 3]),
        (9, 4, None),
        (6, 4, [4, 1, 0, 3, 2, 4]),
        (9, 8, None),
    ],
)
def test_matches_fp64(num_seqs, window, lengths, layout):
    check(make_inputs(num_seqs, window, layout=layout, lengths=lengths), layout)


@needs_kernel
@pytest.mark.parametrize("num_updates", [1, 2, 4])
@pytest.mark.parametrize("num_heads, window", [(1, 1), (5, 1), (5, 4)])
def test_updates_and_heads(num_updates, num_heads, window):
    check(make_inputs(3, window, num_updates, num_heads))


@needs_kernel
@pytest.mark.parametrize("window", [1, 4])
def test_updates_that_cancel(window):
    """The second update writes a large value. The third removes it along almost the
    opposite key. If the convolution rounds to bf16, the error of the state is more than
    1 %."""
    x = make_inputs(4, window)

    def keys(name, dim):
        y = x[name].narrow(dim, 20 * K_DIM, 60 * K_DIM)
        return y.unflatten(dim, (20, 3, K_DIM))

    for y in (keys("qkv", 1), keys("conv_states", 1)):
        y *= 0.03  # SiLU is almost linear for small keys.
        y[:, :, 2] = -y[:, :, 1]
    weight = keys("conv_weight", 0)
    weight[:, 2] = weight[:, 1]
    x["qkv"][:, 80 * K_DIM :].unflatten(1, (20, 3, V_DIM))[:, :, 1] *= 20
    x["update_logits"].fill_(12.0)
    x["states"] *= 0.01
    check(x)


@needs_kernel
def test_padding_and_strided_rows():
    x = make_inputs(6, 2, lengths=[2, 2, 1, 2, 2, 2])
    before = {name: x[name].clone() for name in ("states", "conv_states")}
    x["state_indices"][1, 0] = -1  # No sequence.
    x["state_indices"][5, 1] = -1  # The sequence starts from this state.
    x["state_indices"][0, 1] = -1  # No slot for the state after the second token.
    o = check(x)
    rows = o.flatten(1).any(1).tolist()
    assert rows == [True] * 2 + [False] * 2 + [True] * 5 + [False] * 2

    # The inputs of a model are often columns of one wide tensor, and the slots of a
    # pool can have other data between them. Rows after the last sequence are padding.
    def embed(y, rows=0):
        wide = y.new_full((y.shape[0] + rows, y[0].numel() + 32), float("nan"))
        wide[: y.shape[0], 16:-16] = y.flatten(1)
        return wide[:, 16:-16].unflatten(1, y.shape[1:])

    for name in ("qkv", "decay_logits", "update_logits"):
        x[name] = embed(x[name], rows=5)
    for name, y in before.items():
        x[name] = embed(y)
    table = torch.full((6, 3), 99, dtype=torch.int32, device="cuda")
    table[:, 1:] = x["state_indices"]
    x["state_indices"] = table[:, 1:]
    again = gated_delta_product_decode(**x, decay_lower_bound=LOWER_BOUND)
    assert torch.equal(again[:11], o)
    assert not again[11:].any()


@needs_kernel
def test_defaults():
    """One token for each sequence, and no bound of the decay."""
    x = make_inputs(3)
    o, states, _ = reference(x, decay_lower_bound=-float("inf"))
    del x["cu_seqlens"], x["num_accepted_tokens"]
    x["state_indices"] = x["state_indices"][:, 0]
    assert_near(gated_delta_product_decode(**x), o, 4e-3)
    assert_near(x["states"].flatten(2), states.flatten(2), 5e-5)


@needs_kernel
@pytest.mark.parametrize("gated, normed", [(True, False), (False, True), (True, True)])
def test_gate_norm_and_scale(gated, normed):
    x = make_inputs(5, 4, lengths=[4, 2, 0, 3, 1])
    options = {"scale": 0.5, "norm_eps": 0.1}
    expected, _, _ = reference(x)
    expected = expected * K_DIM**0.5 * options["scale"]
    if gated:
        gate = make_inputs(10, seed=1)["qkv"][:, : 20 * V_DIM]
        options["gate"] = gate.unflatten(1, (20, V_DIM))
        expected = expected * F.silu(options["gate"].double())
    if normed:
        weight = make_inputs(1, seed=2)["qkv"][0, : 20 * V_DIM].contiguous()
        options["norm_weight"] = weight
        norm = (expected.square().mean(-1, keepdim=True) + options["norm_eps"]).rsqrt()
        expected = expected * norm * weight.double().view(20, V_DIM)
    o = gated_delta_product_decode(**x, decay_lower_bound=LOWER_BOUND, **options)
    assert_near(o, expected, 4e-3)


def test_refuses_what_it_does_not_support(monkeypatch):
    if SUPPORTED:
        x = make_inputs(3, 4)
        weights = x["conv_weight"].flatten()
        for change in (
            {"qkv": x["qkv"].float()},
            {"update_logits": x["update_logits"][:, :40]},
            {"conv_states": x["conv_states"][:, :, :5]},
            {"conv_weight": x["conv_weight"].float()},
            {"conv_weight": torch.cat([weights[:1], weights])[1:].view(-1, 4)},
            {"state_indices": x["state_indices"].long()},
            {"cu_seqlens": x["cu_seqlens"][1:]},
            {"cu_seqlens": None, "state_indices": x["state_indices"][:2]},
            {"layout": "kqv"},
        ):
            with pytest.raises(ValueError):
                gated_delta_product_decode(**{**x, **change})
        assert not gated_delta_product_decode_supported(5, 1, K_DIM, V_DIM)[0]
        assert not gated_delta_product_decode_supported(3, 9, K_DIM, V_DIM)[0]
        assert not gated_delta_product_decode_supported(3, 1, 96, V_DIM)[0]
    monkeypatch.setattr(arch_info, "get_arch", lambda: "gfx942")
    supported, reason = gated_delta_product_decode_supported(3, 1, K_DIM, V_DIM)
    assert not supported and "gfx942" in reason
