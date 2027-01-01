# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL top-2,048 of every row of the DSA decode scores against a torch reference."""

import argparse
import itertools

import pandas as pd
import torch

import aiter
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl import topk_decode_gfx1250 as flydsl_topk
from aiter.test_common import benchmark, run_perftest

torch.set_default_device("cuda")

SUPPORTED_GFX = ["gfx1250"]
K = flydsl_topk.TOPK
NAN_KEY, NO_SCORE = 1 << 40, -(1 << 50)
KINDS = ["random", "ties", "relu", "special", "nan", "negative", "rising", "bits"]


def make_scores(rows, width, kind="random"):
    """Scores as a slice of a wider tensor, whose rows start at multiples of 16 bytes."""
    gen = torch.Generator("cuda").manual_seed(rows + width)
    wide = torch.randn(rows + 1, (width + 3) // 4 * 4 + 8, generator=gen)
    x = wide[:rows, 4 : width + 4]
    p = torch.rand(rows, width, generator=gen)
    if kind == "ties":
        x.copy_((x * 8).round() / 8)
    elif kind == "relu":
        # Fewer positive scores than places, so the first zeros fill the rows.
        x.copy_(torch.where(p < K / (2 * width), x.abs(), 0.0))
    elif kind == "special":
        x[(p > 0.4) & (p < 0.45)] = -torch.inf
        x[p < 0.001] = torch.nan
        x[p > 0.999] = torch.inf
    elif kind == "nan":
        x[p < 1.5 * K / width] = torch.nan
    elif kind == "negative":
        x.copy_(-x.abs() - 1)
    elif kind == "rising":
        # Later scores are larger, so the lists of the kernel fill up again and again.
        x += torch.arange(width)
    elif kind == "bits":
        bits = torch.randint(-(1 << 31), 1 << 31, (rows, width), generator=gen)
        x.copy_(bits.int().view(torch.float32))
    return x


def make_lengths(rows, width, next_n=1):
    """Lengths of the requests, with an empty one, a full one and one of K scores."""
    requests = -(-rows // next_n)
    lengths = (width * (0.75 + 0.3 * torch.rand(requests))).int()
    lengths[requests // 2] = 0
    lengths[requests // 3] = K
    lengths[0] = width
    return lengths


def row_lengths(lengths, rows, width, next_n):
    row = torch.arange(rows)
    ends = lengths[row // next_n] - next_n + row % next_n + 1
    return ends.clamp(0, width)


def ref_topk(x, ends):
    """(ids, bits of the scores) of the K largest scores of each row, ids ascending."""
    width = x.shape[1]
    bits = x.contiguous().view(torch.int32)
    keys = torch.where(bits < 0, -(bits.long() & 0x7FFFFFFF) - 1, bits.long())
    keys = keys.masked_fill(torch.isnan(x), NAN_KEY)
    keys = keys.masked_fill(torch.arange(width) >= ends[:, None], NO_SCORE)
    keys = torch.nn.functional.pad(keys, (0, max(0, K - width)), value=NO_SCORE)
    ids = keys.sort(dim=1, descending=True, stable=True).indices[:, :K]
    ids = ids.masked_fill(ids >= ends[:, None], 1 << 40).sort(1).values
    found = ids < 1 << 40
    low = torch.tensor(-torch.inf).view(torch.int32)
    values = torch.where(found, bits.gather(1, ids.clamp(max=width - 1)), low)
    return torch.where(found, ids, -1).int(), values


def check(ref, ids, values):
    assert torch.equal(ids, ref[0])
    if values is not None:
        assert torch.equal(values.contiguous().view(torch.int32), ref[1])


def flydsl(x, next_n, lengths, ids, values):
    return flydsl_topk.topk_decode(x, next_n, lengths, ids, values)


def radix(x, next_n, lengths, ids, values):
    rows = x.shape[0]
    aiter.top_k_per_row_decode(
        x, next_n, lengths, ids, rows, x.stride(0), 1, K, True, values
    )
    return ids


@benchmark()
def test_topk_decode(rows, width):
    x = make_scores(rows, width)
    lengths = make_lengths(rows, width)
    ref = ref_topk(x, row_lengths(lengths, rows, width, 1))
    ret = {"gfx": get_gfx_runtime()}
    for name, topk in {"flydsl": flydsl, "radix": radix}.items():
        ids = torch.full((rows, K), -7, dtype=torch.int32)
        values = torch.full((rows, K), -7.0)
        _, us = run_perftest(topk, x, 1, lengths, ids, values)
        check(ref, ids, values)
        ret[f"{name} us"] = us
        ret[f"{name} TB/s"] = 4 * rows * width / us / 1e6
    return ret


def run(x, next_n, lengths, with_values=True):
    """Launch into the middle of larger outputs and compare all of them."""
    rows, width = x.shape
    ids = torch.full((rows + 2, K + 8), -7, dtype=torch.int32)
    values = torch.full((rows + 2, K + 8), -7.0) if with_values else None
    inner = [None if t is None else t[1:-1, 4 : K + 4] for t in (ids, values)]
    flydsl(x, next_n, lengths, *inner)
    check(ref_topk(x, row_lengths(lengths, rows, width, next_n)), *inner)
    for wide, t in zip((ids, values), inner):
        if t is not None:
            t.fill_(-7)
            assert (wide == -7).all()


def test_graph():
    """The first launches of the process, of every width class, inside a graph."""
    flydsl_topk.preload_topk_decode()
    graphs = []
    for pages in (1, 2, 4, 8, 16):
        x = make_scores(3, pages * 32768 - 1)
        lengths = make_lengths(3, x.shape[1])
        ids = torch.empty((3, K), dtype=torch.int32)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            flydsl(x, 1, lengths, ids, None)
        graphs.append((graph, x, lengths, ids))
    for graph, x, lengths, ids in reversed(graphs):
        x.copy_(x.flip(1))
        graph.replay()
        check(ref_topk(x, row_lengths(lengths, 3, x.shape[1], 1)), ids, None)


def test_scores():
    """Ties, zeros, NaN, infinities, rows that fill the lists and any bit pattern."""
    for kind, (rows, width) in itertools.product(KINDS, ((61, 17280), (9, 40000))):
        x = make_scores(rows, width, kind)
        run(x, 1, make_lengths(rows, width))
        run(x, 3, make_lengths(rows, width, 3), with_values=False)


def test_widths():
    """The ends of what each path takes, and the widths where the bitmap grows."""
    edges = (K, 6144, 16384, 32768, 65536, 131072, 262144)
    widths = [w + d for w in edges for d in (-1, 0, 1)] + [1, flydsl_topk.MAX_WIDTH]
    for width in widths:
        for rows in (1, 5):
            x = make_scores(rows, width)
            run(x, 1, torch.full((rows,), width, dtype=torch.int32))


def test_refused():
    """What the kernel cannot do is refused, and no rows are no launch."""
    x = make_scores(4, 5000)
    lengths = make_lengths(4, 5000)
    ids = torch.empty((4, K), dtype=torch.int32)
    takes = flydsl_topk.takes_topk_decode
    assert takes(x, 1, lengths, ids)
    refused = [
        (x[:, 1:], 1, lengths, ids),
        (x.double(), 1, lengths, ids),
        (x, 0, lengths, ids),
        (x, 1, lengths[:3], ids),
        (x, 1, lengths.long(), ids),
        (x, 1, lengths, ids[:3]),
        (x, 1, lengths, ids, K // 2),
        (x, 1, lengths, x.view(torch.int32)[:, :K]),
        (x.expand(4, 5000)[:1].expand(4, 5000), 1, lengths, ids),
        (x[:0], 1, lengths, ids),
    ]
    for args in refused:
        assert not takes(*args)
    ids.fill_(-7)
    flydsl(x[:0], 1, lengths, ids, None)
    assert (ids == -7).all()


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning("topk_decode: no kernel for %s", get_gfx_runtime())
        return
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="config input of test",
    )
    parser.add_argument(
        "-s",
        "--shapes",
        nargs="*",
        default=["1x17280", "96x17280", "240x36480", "512x17280", "1024x17280"],
        help="rows x scores per row",
    )
    args = parser.parse_args()
    test_graph()
    test_scores()
    test_widths()
    test_refused()
    df = [test_topk_decode(*map(int, s.split("x"))) for s in args.shapes]
    aiter.logger.info(
        "topk_decode summary (markdown):\n%s", pd.DataFrame(df).to_markdown(index=False)
    )


if __name__ == "__main__":
    main()
