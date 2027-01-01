# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL prefill causal convolution (width 4) with split q, k, v and SiLU for rows with
contiguous channels, against torch and bit by bit against the Triton tile kernel."""

import argparse
import itertools
import random

import pandas as pd
import torch

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.causal_conv1d_split_qkv_gfx1250 import (
    MIN_TOKENS,
    causal_conv1d_split_qkv,
    preload_causal_conv1d_split_qkv,
    takes_causal_conv1d_split_qkv,
)
from aiter.ops.triton.gated_delta_net import causal_conv1d_split_qkv_triton_tile_fn
from aiter.test_common import benchmark, checkAllclose, run_perftest

torch.set_default_device("cuda")

SUPPORTED_GFX = ["gfx1250"]
CHANNELS = 128  # of a head
WIDTH = 4
PAD = -1


def make_case(tokens, seqs, k_dim, mode="long", seed=0):
    """The arguments of a call. *short*: most sequences have 1 to 5 tokens. *mixed*: also
    padded sequences, states by channel, and gaps between the rows and the slots."""
    r = random.Random(seed)
    torch.manual_seed(seed)
    if mode == "long":
        cuts = sorted(r.sample(range(1, tokens), seqs - 1))
    else:
        cuts = itertools.accumulate(r.randint(1, 5) for _ in range(seqs - 1))
    starts = torch.tensor([0, *cuts, tokens], dtype=torch.int32)
    channels, gap = 3 * k_dim, 64 if mode == "mixed" else 0
    x = torch.randn(tokens, channels + gap, dtype=torch.bfloat16)[:, :channels].t()
    weight = torch.randn(channels, WIDTH, dtype=torch.bfloat16) * 0.5
    if mode == "mixed":
        states = torch.randn(seqs + 3, channels + gap, 3, dtype=torch.bfloat16)
        states = states[:, :channels]
    else:
        states = torch.randn(seqs + 3, 3, channels, dtype=torch.bfloat16).transpose(
            1, 2
        )
    slots = torch.randperm(seqs + 3)[:seqs].int()
    if mode == "mixed":
        slots[1::3] = PAD
    has_state = torch.rand(seqs) < 0.7
    return x, weight, None, states, starts, k_dim, k_dim, slots, has_state, "silu", PAD


def run_torch(x, weight, _, states, starts, k_dim, v_dim, slots, has_state, *rest):
    """Reference in f32: q, k and v as [3, tokens, k_dim], and the new states."""
    x, first, end = x.t().float(), starts[:-1].long(), starts[1:].long()
    old = states[slots.clamp_min(0).long()].float() * has_state[:, None, None]
    seq = torch.repeat_interleave(torch.arange(len(slots)), end - first)
    y = 0
    for tap in range(WIDTH):
        at = torch.arange(len(x)) + tap - 3
        before = at - first[seq]  # below zero: a row of the old state
        row = old[seq, :, (before + 3).clamp(0, 2)]
        row = torch.where(before[:, None] < 0, row, x[at.clamp_min(0)])
        y = y + weight[:, tap].float() * row
    out = torch.nn.functional.silu(y).view(-1, 3, k_dim).transpose(0, 1)
    new = states.float()
    used = slots != PAD
    for i in range(3):
        at = end + i - 3
        before = at - first
        row = old[torch.arange(len(slots)), :, (before + 3).clamp(0, 2)]
        row = torch.where(before[:, None] < 0, row, x[at.clamp_min(0)])
        new[slots[used].long(), :, i] = row[used]
    return out, new


def run(fn, case):
    """Result of *fn* as [3, tokens, k_dim], and the new states, as a copy."""
    case = list(case)
    states = case[3]
    case[3] = torch.empty_strided(states.shape, states.stride(), dtype=states.dtype)
    case[3].copy_(states)
    out = torch.stack(fn(*case))
    # No kernel writes the rows of a padded sequence.
    slots, lengths = case[7], case[4].diff().long()
    return out[:, torch.repeat_interleave(slots != PAD, lengths)], case[3]


def same(a, b):
    """Whether two results have the same bits."""
    return all(
        torch.equal(x.view(torch.int16), y.view(torch.int16)) for x, y in zip(a, b)
    )


@benchmark()
def test_causal_conv1d_split_qkv(tokens, seqs, k_dim, mode):
    case = make_case(tokens, seqs, k_dim, mode, seed=tokens + seqs)
    assert takes_causal_conv1d_split_qkv(*case)
    got = run(causal_conv1d_split_qkv, case)
    want = run_torch(*case)
    lengths = case[4].diff().long()
    want = want[0][:, torch.repeat_interleave(case[7] != PAD, lengths)], want[1]
    err = 0
    for name, a, b in zip(("q, k, v", "states"), want, got):
        # Rounding to bf16, and that of a sum near zero.
        wrong = checkAllclose(a, b.float(), rtol=2**-7, atol=1e-5, msg=name)
        assert wrong == 0, f"{name}: {wrong:.2%} of elements differ"
        err = max(err, wrong)
    assert same(got, run(causal_conv1d_split_qkv_triton_tile_fn, case)), "bits"

    _, us = run_perftest(causal_conv1d_split_qkv, *case)
    _, triton_us = run_perftest(causal_conv1d_split_qkv_triton_tile_fn, *case)
    nbytes = 2 * case[0].numel() * case[0].element_size()
    return {
        "gfx": get_gfx_runtime(),
        "triton us": triton_us,
        "flydsl us": us,
        "flydsl TB/s": nbytes / us / 1e6,
        "flydsl err": err,
    }


def check_graph(k_dim):
    """After the preload the first launch can be in a graph capture, and replays in any
    order have the bits of a direct call. Before any other test."""
    preload_causal_conv1d_split_qkv(k_dim)
    least, graphs = MIN_TOKENS[k_dim], []
    for tokens, seqs in ((least, 1), (least, 90), (4096, 17), (8192, 48), (8192, 260)):
        case = make_case(tokens, seqs, k_dim, seed=tokens + seqs)
        before, graph = case[3].clone(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = causal_conv1d_split_qkv(*case)
        case[3].copy_(before)
        graphs.append((graph, case, before, result))
    direct = [run(causal_conv1d_split_qkv, case) for _, case, _, _ in graphs]
    for i in random.Random(0).choices(range(len(graphs)), k=30):
        graph, case, before, result = graphs[i]
        case[3].copy_(before)
        for x in result:
            x.fill_(3)
        graph.replay()
        assert same((torch.stack(result), case[3]), direct[i]), f"replay of graph {i}"


def check_gate(k_dim=3072, tokens=1600, seqs=5):
    """What the kernel must not get is refused."""
    names = ["x", "weight", "bias", "states", "starts", "k_dim", "v_dim", "slots"]
    names += ["has_state", "act", "pad"]
    case = dict(zip(names, make_case(tokens, seqs, k_dim)))

    def takes(**new):
        return takes_causal_conv1d_split_qkv(*{**case, **new}.values())

    def shifted(t):
        """The same shape and strides, one element behind an aligned address."""
        shape = t.shape, t.stride()
        size = 1 + sum((n - 1) * by for n, by in zip(*shape))
        return torch.empty(size + 1, dtype=t.dtype).as_strided(*shape, 1)

    x, weight, states, starts = (case[n] for n in ("x", "weight", "states", "starts"))
    slots, has_state = case["slots"], case["has_state"]
    assert takes() and takes(slots=None, has_state=None)
    assert not takes(bias=weight[:, 0]) and not takes(act=None) and not takes(pad=None)
    assert not takes(x=x.float()) and not takes(states=states.float())
    assert not takes(x=x.contiguous()), "contiguous tokens"
    for name in ("x", "weight", "states"):
        assert not takes(**{name: shifted(case[name])}), f"{name} not aligned"
    assert not takes(starts=starts.long()) and not takes(slots=slots.long())
    assert not takes(slots=slots[1:]) and not takes(has_state=has_state[1:])
    assert not takes(starts=starts[:1]), "no sequence"
    assert not takes(k_dim=k_dim // 2) and not takes(v_dim=k_dim // 2)
    assert not takes(states=states[:1].expand_as(states)), "one place for all slots"
    inside = x.t()[: 3 * len(states)].view(len(states), 3, 3 * k_dim)
    assert not takes(states=inside.transpose(1, 2)), "states in the rows"
    if torch.cuda.device_count() > 1:
        there = {
            n: v.to("cuda:1") if torch.is_tensor(v) else v for n, v in case.items()
        }
        assert not takes(**there) and not takes(x=x.to("cuda:1"))
    few = make_case(MIN_TOKENS[k_dim] - 1, seqs, k_dim)
    assert not takes_causal_conv1d_split_qkv(*few)
    got, want = run(causal_conv1d_split_qkv, few), run_torch(*few)
    for a, b in zip(want, got):
        assert checkAllclose(a, b.float(), rtol=2**-7, atol=1e-5) == 0, "few tokens"


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "FlyDSL causal conv1d split qkv unsupported on %s; skipping",
            get_gfx_runtime(),
        )
        return

    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="config input of test",
    )
    parser.add_argument(
        "-s",
        "--shape",
        type=dtypes.str2tuple,
        nargs="*",
        default=[
            *((1472, 1), (1754, 90), (2380, 9), (2381, 9), (4096, 17), (6121, 3)),
            *((8192, 1), (8192, 48), (8192, 300), (21761, 85)),
        ],
        help="tokens,sequences",
    )
    parser.add_argument("--heads", type=int, nargs="*", default=[24, 12])
    parser.add_argument(
        "--modes", type=str, nargs="*", default=["long", "short", "mixed"]
    )
    args = parser.parse_args()

    for heads in args.heads:
        check_graph(heads * CHANNELS)
    check_gate()

    df = pd.DataFrame(
        [
            test_causal_conv1d_split_qkv(tokens, seqs, heads * CHANNELS, mode)
            for heads, mode, (tokens, seqs) in itertools.product(
                args.heads, args.modes, args.shape
            )
            if tokens >= MIN_TOKENS[heads * CHANNELS]
        ]
    )
    aiter.logger.info(
        "FlyDSL causal conv1d split qkv summary (markdown):\n%s",
        df.to_markdown(index=False),
    )


if __name__ == "__main__":
    main()
