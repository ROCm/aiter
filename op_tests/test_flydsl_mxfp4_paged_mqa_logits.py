# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL MQA logits over paged MXFP4 keys against torch, and bit by bit against the
Triton kernel."""

import argparse
import itertools
from typing import NamedTuple

import pandas as pd
import torch

import aiter
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl import mxfp4_paged_mqa_logits_gfx1250 as flydsl_mqa
from aiter.ops.triton.attention import mqa_logits_mxfp4 as triton_mqa
from aiter.test_common import benchmark, checkAllclose, run_perftest

torch.set_default_device("cuda")

SUPPORTED_GFX = ["gfx1250"]
HEADS, DIM, PAGE = 32, 128, 64
FP4 = [0, 0.5, 1, 1.5, 2, 3, 4, 6]
UNTOUCHED = -900.0


class Case(NamedTuple):
    q: torch.Tensor
    q_scale: torch.Tensor
    cache: torch.Tensor
    weights: torch.Tensor
    lengths: torch.Tensor
    tables: torch.Tensor
    width: int


def random_bytes(*shape, low=0, high=256):
    return torch.randint(low, high, shape, dtype=torch.uint8)


def make_lengths(requests, rows, width, kind):
    """Keys that each row sees. The rows of a request are tokens that follow each other."""
    if kind == "even":
        last = torch.full((requests,), width)
    elif kind == "short":  # a few pages in a wide table
        last = torch.randint(1, 800, (requests,)).clamp(max=width)
    else:  # one long request, many short ones, some without keys
        last = (width * torch.rand(requests) ** 3 * (torch.rand(requests) < 0.9)).long()
        last[requests // 2] = width
    return (last[:, None] - torch.arange(rows).flip(0)).clamp(min=0).reshape(-1).int()


def make_case(requests, rows, width, kind="even", spare=0):
    """A call as the indexer makes it. *spare*: more bytes from row to row, in 16."""
    torch.manual_seed(requests * 31 + rows * 7 + width)
    pages = -(-width // PAGE)
    blocks = requests * pages + 5
    q = random_bytes(requests, rows * HEADS * DIM // 2 + 16 * spare)
    q = q.as_strided(
        (requests, rows, HEADS, DIM // 2), (q.stride(0), HEADS * DIM // 2, DIM // 2, 1)
    )
    cache = random_bytes(blocks, PAGE, 1, DIM // 2 + 4)
    # The scales of a page stand behind all its values.
    cache.view(blocks, -1)[:, PAGE * DIM // 2 :].random_(112, 126)
    return Case(
        q,
        random_bytes(requests, rows, HEADS, 4, low=112, high=126),
        cache,
        torch.randn(requests * rows, HEADS),
        make_lengths(requests, rows, width, kind),
        torch.randperm(blocks)[: requests * pages].view(requests, pages).int(),
        width,
    )


def make_out(case, spare=0):
    rows = case.q.shape[0] * case.q.shape[1]
    width = (case.width + 3) // 4 * 4 + 4 * spare
    return torch.full((rows, width), UNTOUCHED)[:, : case.width]


def decode_mxfp4(values, scales):
    """fp64 of [..., 64] bytes with two values each, the lower half first, and [..., 4]
    exponents of two for 32 values each."""
    fp4 = torch.tensor(FP4 + [-v for v in FP4], dtype=torch.float64)
    values = torch.stack([values & 15, values >> 4], -1).flatten(-2)
    return fp4[values.long()] * torch.exp2(scales.double() - 127).repeat_interleave(
        32, -1
    )


def ref_logits(case, out):
    """The logits of the keys that each row sees over a copy of *out*."""
    out = out.clone()
    rows = case.q.shape[1]
    for i, request in enumerate(case.q):
        lengths = case.lengths[i * rows :][:rows].tolist()
        used = -(-max(lengths) // PAGE)
        page = case.cache.view(len(case.cache), -1)[case.tables[i, :used].long()]
        values, scales = page.split([PAGE * DIM // 2, PAGE * 4], 1)
        keys = decode_mxfp4(values.reshape(-1, DIM // 2), scales.reshape(-1, 4))
        dots = decode_mxfp4(request, case.q_scale[i]) @ keys.T
        weights = case.weights[i * rows :][:rows]
        logits = (dots.relu() * weights[..., None]).sum(1).float()
        for r, length in enumerate(lengths):
            out[i * rows + r, :length] = logits[r, :length]
    return out


def flydsl(case, out, **uneven):
    return flydsl_mqa.mxfp4_paged_mqa_logits(*case, out=out, **uneven)


def triton(case, out):
    return triton_mqa.mxfp4_paged_mqa_logits(*case, out=out)


def same_bits(a, b):
    return torch.equal(
        a.contiguous().view(torch.int32), b.contiguous().view(torch.int32)
    )


@benchmark()
def test_mxfp4_paged_mqa_logits(requests, rows, width, kind):
    case = make_case(requests, rows, width, kind)
    ref = ref_logits(case, make_out(case))
    keys = int(case.lengths.sum())
    ret = {"gfx": get_gfx_runtime()}
    for name, logits in {"flydsl": flydsl, "triton": triton}.items():
        out = make_out(case)
        _, us = run_perftest(logits, case, out)
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = 2 * keys * HEADS * DIM / us / 1e6
        ret[f"{name} TB/s"] = keys / rows * (DIM // 2 + 4) / us / 1e6
        ret[f"{name} err"] = checkAllclose(ref, out, rtol=1e-3, atol=1e-3, msg=name)
        assert ret[f"{name} err"] < 0.01
    return ret


def check(case, spare=0, **uneven):
    """The same bits as the Triton kernel, also of what nobody writes."""
    out, ref = make_out(case, spare), make_out(case, spare)
    assert flydsl_mqa.plan_mxfp4_paged_mqa_logits(*case, out, **uneven) is not None
    flydsl(case, out, **uneven)
    triton(case, ref)
    assert same_bits(out, ref)


def test_graph():
    """The first launches of the process inside a graph, replayed with other lengths."""
    flydsl_mqa.preload_mxfp4_paged_mqa_logits(rows=(1, 4), uneven=False)
    graphs = []
    for requests, rows, width in ((5, 1, 700), (5, 4, 5000), (40, 4, 17280)):
        case = make_case(requests, rows, width)
        out, graph = make_out(case), torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            flydsl(case, out)
        graphs.append((graph, case, out))
    kinds = ("uneven", "short", "even")
    for (graph, case, out), kind in itertools.product(graphs, kinds):
        case.lengths.copy_(make_lengths(*case.q.shape[:2], case.width, kind))
        out.fill_(UNTOUCHED)
        graph.replay()
        ref = make_out(case)
        triton(case, ref)
        assert same_bits(out, ref)


def test_shapes():
    """All numbers of rows, both ways to share out the pages, and the edges of a page."""
    shapes = [(3, r, w) for r in range(1, 9) for w in (1, 63, 64, 65, 3000)]
    shapes += [(17, r, 40000) for r in range(1, 9)]
    shapes += [(n, 3, 17000) for n in (32, 33, 64, 65, 128, 129, 257)]
    for i, (requests, rows, width) in enumerate(shapes):
        for kind in ("even", "uneven", "short"):
            check(make_case(requests, rows, width, kind, spare=i % 3), spare=i % 2)
        case = make_case(requests, rows, width)
        check(case._replace(lengths=case.lengths[rows - 1 :: rows].clone()))


def test_uneven():
    """Requests with different numbers of rows, whose rows share the loads of the keys."""
    shapes = [(40, 5, 20000), (70, 8, 17280), (128, 2, 17280)]
    for (requests, most, width), kind in itertools.product(shapes, ("uneven", "short")):
        rows = torch.randint(1, most + 1, (requests,))
        rows[:2] = most
        starts = torch.nn.functional.pad(rows.cumsum(0), (1, 0)).int()
        request = torch.arange(requests).repeat_interleave(rows)
        full = make_case(requests, most, width, kind)
        at = request * most + torch.arange(len(request)) - starts[request.long()]
        case = Case(
            full.q.flatten(0, 1)[at][:, None],
            full.q_scale.flatten(0, 1)[at][:, None],
            full.cache,
            full.weights[at],
            full.lengths[at],
            full.tables[request],
            width,
        )
        check(case, starts=starts, rows_per_request=most)


def test_refused():
    """What the kernels cannot do goes to the Triton kernel."""
    case = make_case(4, 2, 3000)
    out = make_out(case)
    plan = flydsl_mqa.plan_mxfp4_paged_mqa_logits
    assert plan(*case, out) is not None
    odd = torch.empty(case.q.numel() + 1, dtype=torch.uint8)[1:].view(case.q.shape)
    refused = [
        (case._replace(q=odd.copy_(case.q)), out),
        (case._replace(q=case.q[:0]), out),
        (case._replace(lengths=case.lengths.long()), out),
        (case._replace(tables=case.tables[:3]), out),
        (case, out[:, :2999]),
        (case, out[:7]),
        (case, case.weights.new_empty(8, 6000)[:, ::2]),
        (case, out[:1].expand(8, 3000)),
    ]
    for call, to in refused:
        assert plan(*call, to) is None
    ref = make_out(case)
    triton(case, ref)
    flydsl(refused[0][0], out)
    assert same_bits(out, ref)


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning("no MXFP4 paged MQA kernel for %s", get_gfx_runtime())
        return
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="config input of test",
    )
    parser.add_argument(
        "-s",
        "--shapes",
        nargs="*",
        default=["1x1x17280", "16x4x17280", "48x5x36480", "48x4x6400", "100x7x30000"],
        help="requests x rows of a request x logits of a row",
    )
    args = parser.parse_args()
    test_graph()
    test_shapes()
    test_uneven()
    test_refused()
    df = [
        test_mxfp4_paged_mqa_logits(*map(int, s.split("x")), kind)
        for s, kind in itertools.product(args.shapes, ("even", "uneven"))
    ]
    aiter.logger.info(
        "mxfp4_paged_mqa_logits summary (markdown):\n%s",
        pd.DataFrame(df).to_markdown(index=False),
    )


if __name__ == "__main__":
    main()
