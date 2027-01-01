# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL top-2,048 of every row of the DSA prefill scores, as ids and as records for
the merge of the DCP ranks, against a torch reference."""

import argparse
import itertools

import pandas as pd
import torch

import aiter
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl import topk_prefill_gfx1250 as flydsl_topk
from aiter.test_common import benchmark, run_perftest

torch.set_default_device("cuda")

SUPPORTED_GFX = ["gfx1250"]
K = flydsl_topk.TOPK
RANK, WORLD = 1, 4
# Record of an empty slot, a NaN or an infinity.
NO_RECORD = torch.iinfo(torch.int64).min
# Order key of a place without a score, below the key of a NaN.
NO_SCORE, NAN_KEY = -(1 << 33), -(1 << 32)
KINDS = ["random", "ties", "zeros", "special", "few", "negative", "bits"]


def make_scores(rows, width, kind="random"):
    """Scores whose rows start at odd addresses, as in a slice of a wider tensor."""
    gen = torch.Generator("cuda").manual_seed(rows + width)
    wide = torch.randn(rows + 1, width + 37, generator=gen)
    x = wide[:rows, 5 : width + 5]
    p = torch.rand(rows, width, generator=gen)
    if kind == "ties":
        x.copy_((x * 8).round() / 8)
    elif kind == "zeros":
        # Fewer positive scores than places, so zeros of both signs fill the rows.
        x.copy_(torch.where(p < K / (2 * width), x.abs(), 0.0 * x))
    elif kind == "special":
        x[p < 0.06] = -torch.inf
        x[p < 0.01] = torch.nan
        x[p > 0.999] = torch.inf
    elif kind == "few":
        x[p > K / (2 * width)] = -torch.inf
        x[p > 0.8] = torch.nan
    elif kind == "negative":
        x.copy_(-x.abs() - 1)
    elif kind == "bits":
        bits = torch.randint(-(1 << 31), 1 << 31, (rows, width), generator=gen)
        x.copy_(bits.int().view(torch.float32))
    return x


def make_rows(rows, width, windows=False):
    """First score of each row and the one behind its last."""
    ends = (width - torch.arange(rows).flip(0) // WORLD).clamp(min=1).int()
    starts = torch.zeros_like(ends)
    if windows:
        gen = torch.Generator("cuda").manual_seed(rows)
        ends = (torch.rand(rows, generator=gen) * width).int()
        starts = (torch.rand(rows, generator=gen) * 0.5 * ends).int()
        starts[::7] = ends[::7]
    return starts, ends


def order_keys(x):
    """Integers in the order of the scores: -0 == +0, NaN lowest."""
    bits = x.contiguous().view(torch.int32).long()
    keys = torch.where(bits < 0, -(bits & 0x7FFFFFFF), bits)
    return keys.masked_fill(torch.isnan(x), NAN_KEY)


def ref_topk(x, starts, ends):
    """Order keys of the K largest scores of each row, largest first."""
    at = torch.arange(x.shape[1])
    outside = (at < starts[:, None]) | (at >= ends[:, None])
    keys = order_keys(x).masked_fill(outside, NO_SCORE)
    return torch.nn.functional.pad(keys, (0, K), value=NO_SCORE).topk(K).values


def keys_of(x, starts, ends, ids):
    """Order keys behind *ids*, largest first. An id stands once and inside its row."""
    cols = ids.long() + starts[:, None]
    assert ((ids >= -1) & ((ids < 0) | (cols < ends[:, None]))).all()
    ranked = ids.sort(1).values
    assert ((ranked[:, 1:] != ranked[:, :-1]) | (ranked[:, 1:] < 0)).all()
    keys = order_keys(x).gather(1, cols.clamp(0, x.shape[1] - 1))
    return keys.masked_fill(ids < 0, NO_SCORE).sort(1, descending=True).values


def check(x, starts, ends, out):
    """Raise unless *out* holds the K largest scores of each row."""
    ref = ref_topk(x, starts, ends)
    if out.dtype == torch.int32 and out.dim() == 2:
        assert torch.equal(keys_of(x, starts, ends, out), ref)
        return
    if out.dim() == 3:
        out = (out[0].long() << 32) | (out[1].long() & 0xFFFFFFFF)
    # An infinity takes a place, but leaves no record.
    finite = (ref > order_keys(x.new_tensor(-torch.inf))) & (
        ref < order_keys(x.new_tensor(torch.inf))
    )
    ref = ref.masked_fill(~finite, NO_SCORE).sort(1, descending=True).values
    empty = out == NO_RECORD
    low = 0xFFFFFFFF - (out & 0xFFFFFFFF)
    assert (empty | (low % WORLD == RANK)).all()
    ids = torch.where(empty, -1, low // WORLD)
    assert torch.equal(keys_of(x, starts, ends, ids), ref)
    # The high word orders as the score does: -1 is the largest negative one.
    cols = (ids + starts[:, None]).clamp(0, x.shape[1] - 1)
    keys = order_keys(x).gather(1, cols)
    assert (empty | (out >> 32 == keys - (keys < 0).long())).all()


def radix(x, starts, ends, ids):
    aiter.top_k_per_row_prefill(x, starts, ends, ids, None, len(x), x.stride(0), 1)
    return ids


def flydsl(x, starts, ends, ids=None, output="indices"):
    if output == "indices":
        return flydsl_topk.topk_prefill(x, starts, ends, ids)
    planar = output == "planar"
    return flydsl_topk.topk_prefill_pack(x, starts, ends, RANK, WORLD, planar=planar)


@benchmark()
def test_topk_prefill(rows, width, output):
    x = torch.randn(rows, width)
    starts, ends = make_rows(rows, width)
    ret = {"gfx": get_gfx_runtime()}
    candidates = {"flydsl": flydsl}
    if output == "indices":
        candidates["radix"] = radix
    for name, topk in candidates.items():
        kwargs = {"output": output} if name == "flydsl" else {}
        ids = torch.full((rows, K), -7, dtype=torch.int32)
        out, us = run_perftest(topk, x, starts, ends, ids, **kwargs)
        check(x, starts, ends, out)
        ret[f"{name} us"] = us
        ret[f"{name} TB/s"] = x.nbytes / us / 1e6
    return ret


def test_scores():
    """Ties, zeros of both signs, NaN, infinities, few scores and any bit pattern, on
    both group sizes and with rows that start anywhere."""
    choose = flydsl_topk._waves
    try:
        for kind, width, waves in itertools.product(KINDS, (9000, 17280), (4, 8)):
            flydsl_topk._waves = lambda *_, waves=waves: waves
            x = make_scores(61, width, kind)
            for windows in (False, True):
                starts, ends = make_rows(61, width, windows)
                for output in flydsl_topk.OUTPUTS:
                    ids = torch.empty((61, K), dtype=torch.int32)
                    check(x, starts, ends, flydsl(x, starts, ends, ids, output))
    finally:
        flydsl_topk._waves = choose


def test_widths():
    """Rows shorter and longer than the output, and the ends of a block of loads."""
    for rows, width in itertools.product(
        (1, 5, 700), (1, 2047, 2048, 2049, 4097, 8191)
    ):
        x = make_scores(rows, width)
        starts, ends = make_rows(rows, width)
        for output in flydsl_topk.OUTPUTS:
            ids = torch.empty((rows, K), dtype=torch.int32)
            check(x, starts, ends, flydsl(x, starts, ends, ids, output))


def test_graph():
    """The first launches of the process, of every output and group size, in a graph."""
    flydsl_topk.preload_topk_prefill()
    graphs = []
    for output, rows in itertools.product(flydsl_topk.OUTPUTS, (3, 500)):
        x = make_scores(rows, 5000)
        starts, ends = make_rows(rows, 5000)
        ids = torch.empty((rows, K), dtype=torch.int32)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = flydsl(x, starts, ends, ids, output)
        graphs.append((graph, x, starts, ends, out))
    for graph, x, starts, ends, out in reversed(graphs):
        x.copy_(x.flip(1))
        graph.replay()
        check(x, starts, ends, out)


def test_refused():
    """What the kernel cannot do is refused."""
    x = make_scores(4, 5000)
    starts, ends = make_rows(4, 5000)
    ids = torch.empty((4, K), dtype=torch.int32)
    takes = flydsl_topk.takes_topk_prefill
    assert takes(x, starts, ends, ids)
    assert not takes(x.half(), starts, ends, ids)
    assert not takes(x[:, ::2], starts, ends, ids)
    assert not takes(x[:1].expand(4, 5000), starts, ends, ids)
    assert not takes(x[:0], starts[:0], ends[:0], ids[:0])
    assert not takes(x, starts[:3], ends, ids)
    assert not takes(x, starts, ends.long(), ids)
    assert not takes(x, starts, ends, ids[:3])
    assert not takes(x, starts, ends, ids, K // 2)
    assert not takes(x, starts, ends, x.view(torch.int32)[:, :K])
    packs = flydsl_topk.takes_topk_prefill_pack
    assert packs(x, starts, ends, K, RANK, WORLD)
    assert not packs(x, starts, ends, K, WORLD, WORLD)
    assert not packs(x, starts, ends, K, 0, 1)
    assert not packs(x, starts, ends, K, RANK, WORLD, 2)
    assert not packs(x, None, ends, K, RANK, WORLD)


def test_nothing_outside():
    """Every id of a row is written, and nothing beside it."""
    for rows, width in ((1, 1000), (3, 30000), (500, 5000)):
        x = make_scores(rows, width)
        starts, ends = make_rows(rows, width)
        wide = torch.full((rows + 2, K + 8), -7, dtype=torch.int32)
        ids = wide[1:-1, 4 : K + 4]
        check(x, starts, ends, flydsl(x, starts, ends, ids))
        ids.fill_(-7)
        assert (wide == -7).all()


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning("topk_prefill: no kernel for %s", get_gfx_runtime())
        return
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="config input of test",
    )
    parser.add_argument(
        "-s",
        "--shapes",
        nargs="*",
        default=[
            "5x17280",
            "240x17280",
            "1754x36480",
            "3679x36480",
            "7770x17280",
            "8192x4608",
        ],
        help="rows x scores per row",
    )
    parser.add_argument(
        "-o", "--outputs", nargs="*", default=list(flydsl_topk.OUTPUTS), help="outputs"
    )
    args = parser.parse_args()
    test_graph()
    test_scores()
    test_widths()
    test_nothing_outside()
    test_refused()
    shapes = [tuple(map(int, s.split("x"))) for s in args.shapes]
    df = [
        test_topk_prefill(rows, width, output)
        for (rows, width), output in itertools.product(shapes, args.outputs)
    ]
    aiter.logger.info(
        "topk_prefill summary (markdown):\n%s",
        pd.DataFrame(df).to_markdown(index=False),
    )


if __name__ == "__main__":
    main()
