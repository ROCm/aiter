# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL MQA logits of a prefill over contiguous MXFP4 keys against torch, and bit by
bit against the Triton kernel."""

import argparse
import itertools
import os
import sys
from typing import NamedTuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import torch

import aiter
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl import mxfp4_mqa_logits_gfx1250 as flydsl_mqa
from aiter.ops.triton.attention import mqa_logits_mxfp4 as triton_mqa
from aiter.test_common import benchmark, checkAllclose, run_perftest
from op_tests.test_flydsl_mxfp4_paged_mqa_logits import (
    DIM,
    HEADS,
    UNTOUCHED,
    decode_mxfp4,
    random_bytes,
    same_bits,
)

torch.set_default_device("cuda")

SUPPORTED_GFX = ["gfx1250"]
KINDS = ["one", "grow", "prompts"]


class Case(NamedTuple):
    q: torch.Tensor
    q_scale: torch.Tensor
    kv: torch.Tensor
    kv_scale: torch.Tensor
    weights: torch.Tensor
    starts: torch.Tensor
    ends: torch.Tensor


def make_windows(rows, keys, kind):
    """First key and end of the keys that each row sees."""
    row = torch.arange(rows)
    if kind == "one":  # the last rows of a prompt, every fourth of them on this rank
        ends = keys - row.flip(0) // 4
        return torch.zeros(rows).int(), ends.clamp(min=1).int()
    if kind == "grow":
        return torch.zeros(rows).int(), ((row + 1) * keys // rows).int()
    # Prompts of all lengths behind each other. Some of their rows see nothing.
    prompt = (row * 7 // rows).long()
    edges = (torch.rand(8).sort().values * (keys + 1)).long().clamp(max=keys)
    edges[0], edges[-1] = 0, keys
    starts, ends = edges[prompt], edges[prompt + 1]
    ends = starts + ((ends - starts) * torch.rand(rows)).ceil().long()
    ends = torch.where(torch.rand(rows) < 0.1, starts, ends)
    return starts.int(), ends.int()


def make_case(rows, keys, kind="one", spare=0):
    """A call as the indexer makes it. *spare*: more bytes from row to row, in 16."""
    torch.manual_seed(rows * 31 + keys)
    row_bytes = HEADS * DIM // 2 + 16 * spare
    whole = (keys + 3) // 4 * 4  # the kernel reads the keys in groups of 4
    q = random_bytes(rows, row_bytes)
    weights = torch.randn(rows, HEADS + spare)
    return Case(
        q.as_strided((rows, HEADS, DIM // 2), (row_bytes, DIM // 2, 1)),
        random_bytes(rows, HEADS, 4, low=112, high=126),
        random_bytes(whole, DIM // 2)[:keys],
        random_bytes(whole, 4, low=112, high=126)[:keys],
        weights[:, :HEADS],
        *make_windows(rows, keys, kind),
    )


def make_out(case, spare=0):
    keys = len(case.kv)
    width = (keys + 3) // 4 * 4 + 4 * spare
    return torch.full((len(case.q), width), UNTOUCHED)[:, :keys]


def longest(case):
    return int((case.ends - case.starts).max())


def seen(case):
    """The keys inside the window of each row. The other logits are not specified."""
    key = torch.arange(len(case.kv))
    return (key >= case.starts[:, None]) & (key < case.ends[:, None])


def ref_logits(case):
    """The logits of the keys that each row sees, zeros elsewhere."""
    keys = decode_mxfp4(case.kv, case.kv_scale)
    logits = []
    for q, scale, weights in zip(case.q, case.q_scale, case.weights):
        dots = decode_mxfp4(q, scale) @ keys.T
        logits.append((dots.relu() * weights[:, None]).sum(0).float())
    return torch.stack(logits).where(seen(case), 0)


def flydsl(case, out, max_window):
    return flydsl_mqa.mxfp4_mqa_logits(*case, False, out, max_window)


def triton(case, out, max_window):
    return triton_mqa.mxfp4_mqa_logits(*case, False, out, max_window)


@benchmark()
def test_mxfp4_mqa_logits(rows, keys, kind):
    case = make_case(rows, keys, kind)
    ref, inside = ref_logits(case), seen(case)
    pairs = int(inside.sum())
    ret = {"gfx": get_gfx_runtime()}
    for name, logits in {"flydsl": flydsl, "triton": triton}.items():
        out = make_out(case)
        _, us = run_perftest(logits, case, out, longest(case))
        out = out.where(inside, 0)
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = 2 * pairs * HEADS * DIM / us / 1e6
        ret[f"{name} TB/s"] = 4 * pairs / us / 1e6  # of the logits
        ret[f"{name} err"] = checkAllclose(ref, out, rtol=1e-3, atol=1e-3, msg=name)
        assert ret[f"{name} err"] < 0.01
    return ret


def check(case, spare=0, max_window=None, prompts=None):
    """The same bits as the Triton kernel in every window."""
    out, ref = make_out(case, spare), make_out(case)
    call = *case, False, out, max_window, prompts
    assert flydsl_mqa.plan_mxfp4_mqa_logits(*call) is not None
    flydsl_mqa.mxfp4_mqa_logits(*call)
    triton(case, ref, max_window)
    inside = seen(case)
    assert same_bits(out.where(inside, 0), ref.where(inside, 0))


def test_graph():
    """The first launch of the process inside a graph, replayed with other windows."""
    flydsl_mqa.preload_mxfp4_mqa_logits()
    graphs = []
    for rows, keys in ((33, 700), (300, 17280), (4200, 3000)):
        case = make_case(rows, keys)
        out, graph = make_out(case), torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            flydsl(case, out, None)
        graphs.append((graph, case, out))
    for (graph, case, out), kind in itertools.product(graphs, reversed(KINDS)):
        for old, new in zip(case[-2:], make_windows(len(case.q), len(case.kv), kind)):
            old.copy_(new)
        graph.replay()
        ref, inside = make_out(case), seen(case)
        triton(case, ref, None)
        assert same_bits(out.where(inside, 0), ref.where(inside, 0))


def test_shapes():
    """The edges of a block of rows, a page and a tile of keys, and of the ways to cut
    the windows."""
    shapes = [(r, k) for r in (32, 33, 39, 40, 41) for k in (1, 3, 64, 65, 256, 257)]
    shapes += [(r, 3000) for r in (256, 257, 1023, 1025, 4096, 4097, 8200)]
    shapes += [(r, 30000) for r in (47, 128, 700, 2049)]
    for i, (rows, keys) in enumerate(shapes):
        for kind in KINDS:
            case = make_case(rows, keys, kind, spare=i % 3)
            # The bound of the caller may be too large.
            check(case, i % 2, (None, longest(case), 4 * longest(case))[i % 3])
        check(make_case(rows, keys), prompts=1)


def test_refused():
    """What the kernel cannot do goes to the Triton kernel."""
    case = make_case(40, 3000)
    out = make_out(case)
    plan = flydsl_mqa.plan_mxfp4_mqa_logits
    assert plan(*case, False, out) is not None
    odd = torch.empty(case.q.numel() + 1, dtype=torch.uint8)[1:].view(case.q.shape)
    refused = [
        (case._replace(q=odd.copy_(case.q)), False, out),
        (case._replace(starts=case.starts.long()), False, out),
        (case._replace(ends=case.ends[:39]), False, out),
        (Case(*(t[:31] for t in case[:2]), *case[2:4], *(t[:31] for t in case[4:])),)
        + (False, out[:31]),
        (case, True, out),
        (case, False, out[:, :2999]),
        (case, False, out[:1].expand(40, 3000)),
        (case, False, out.new_empty(40, 6000)[:, ::2]),
    ]
    for call, clean, to in refused:
        assert plan(*call, clean, to) is None
    ref, inside = make_out(case), seen(case)
    triton(case, ref, None)
    flydsl(refused[0][0], out, None)
    assert same_bits(out.where(inside, 0), ref.where(inside, 0))


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning("no MXFP4 MQA kernel for %s", get_gfx_runtime())
        return
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="config input of test",
    )
    parser.add_argument(
        "-s",
        "--shapes",
        nargs="*",
        default=["33x4096", "240x17280", "1000x36480", "3679x17280", "8192x4608"],
        help="rows x keys",
    )
    args = parser.parse_args()
    test_graph()
    test_shapes()
    test_refused()
    df = [
        test_mxfp4_mqa_logits(*map(int, s.split("x")), kind)
        for s, kind in itertools.product(args.shapes, KINDS)
    ]
    aiter.logger.info(
        "mxfp4_mqa_logits summary (markdown):\n%s",
        pd.DataFrame(df).to_markdown(index=False),
    )


if __name__ == "__main__":
    main()
