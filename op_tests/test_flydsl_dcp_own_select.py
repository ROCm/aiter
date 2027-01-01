# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL choice of the winners among one DCP rank's candidates against a torch
reference."""

import argparse
import itertools

import pandas as pd
import torch

import aiter
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl import dcp_own_select_gfx1250 as flydsl_own
from aiter.test_common import benchmark, run_perftest

torch.set_default_device("cuda")

SUPPORTED_GFX = ["gfx1250"]
K = flydsl_own.TOPK
RANKS = flydsl_own.RANKS
EMPTY = torch.iinfo(torch.int32).min
KINDS = ["random", "ties", "one_key", "zeros", "around_0", "few", "none", "bits"]


def make_keys(rows, ranks, kind="random"):
    """Keys of the scores of all ranks, in rows with a gap between them."""
    shape = (ranks, rows, K)
    gen = torch.Generator("cuda").manual_seed(rows + ranks)
    x = torch.randn(shape, generator=gen)
    p = torch.rand(shape, generator=gen)
    if kind == "random":
        x = x.abs()
    elif kind == "ties":
        x = (x * 8).round() / 8
    elif kind == "one_key":
        x = torch.full_like(x, -0.75)
    elif kind == "zeros":
        x = torch.where(p < 0.5 / ranks, x.abs(), 0.0)
    bits = (x + 0.0).view(torch.int32)
    keys = bits ^ ((bits >> 31) & 0x7FFFFFFF)
    if kind == "bits":
        keys = torch.randint(EMPTY, -EMPTY, shape, generator=gen).int()
    elif kind == "few":
        # Rows of about 0 to 1.3 times as many keys as places.
        share = torch.rand(rows, 1, generator=gen) * 1.3 / ranks
        keys = torch.where(p < share, keys, EMPTY)
    elif kind == "none":
        keys = torch.full_like(keys, EMPTY)
    wide = torch.full((ranks, rows, K + 12), -EMPTY - 1, dtype=torch.int32)
    wide[..., 4:-8] = keys
    return wide[..., 4:-8]


def make_ids(rows):
    """~id of one rank's candidates, in rows with a gap between them."""
    ids = torch.randint(0, 1 << 31, (rows, K + 4)).int()
    return ~ids[:, :K]


def ref_ids(keys, ids, rank):
    """The ids of the winners of *rank* at their places, -1 at the others."""
    ranks, rows, _ = keys.shape
    flat = keys.transpose(0, 1).reshape(rows, ranks * K).long()
    order = flat.argsort(dim=1, descending=True, stable=True)[:, :K]
    wins = torch.zeros_like(flat, dtype=torch.bool).scatter_(1, order, True)
    wins = (wins & (flat != EMPTY)).view(rows, ranks, K)[:, rank]
    return torch.where(wins, ~ids, -1)


def flydsl(keys, ids, out, rank):
    return flydsl_own.dcp_own_select(keys, ids, out, rank)


@benchmark()
def test_dcp_own_select(rows, ranks, kind):
    keys, ids = make_keys(rows, ranks, kind), make_ids(rows)
    out = torch.full((rows, K), -7, dtype=torch.int32)
    _, us = run_perftest(flydsl, keys, ids, out, 1)
    assert torch.equal(out, ref_ids(keys, ids, 1))
    return {
        "gfx": get_gfx_runtime(),
        "flydsl us": us,
        "flydsl TB/s": (keys.nbytes + ids.nbytes) / us / 1e6,
    }


def test_graph():
    """The first launches of the process, of every number of ranks, inside a graph."""
    flydsl_own.preload_dcp_own_select()
    graphs = []
    for ranks in RANKS:
        keys, ids = make_keys(5, ranks), make_ids(5)
        out = torch.empty((5, K), dtype=torch.int32)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            flydsl(keys, ids, out, 2)
        graphs.append((graph, keys, ids, out))
    for graph, keys, ids, out in reversed(graphs):
        keys.copy_(keys.flip(1))
        graph.replay()
        assert torch.equal(out, ref_ids(keys, ids, 2))


def test_keys():
    """Every way through the kernel, with few rows and with several per compute unit."""
    for kind, ranks, rows in itertools.product(KINDS, RANKS, (1, 61, 1500)):
        keys, ids = make_keys(rows, ranks, kind), make_ids(rows)
        wide = torch.full((rows + 2, K + 8), -7, dtype=torch.int32)
        out = wide[1:-1, 4 : K + 4]
        for rank in (0, ranks // 2, ranks - 1):
            flydsl(keys, ids, out, rank)
            assert torch.equal(out, ref_ids(keys, ids, rank))
        out.fill_(-7)
        assert (wide == -7).all()


def test_refused():
    """What the kernel cannot do is refused."""
    keys, ids = make_keys(4, 4), make_ids(4)
    out = torch.empty((4, K + 4), dtype=torch.int32)
    takes = flydsl_own.takes_dcp_own_select
    assert takes(keys, ids, out[:, :K], 3)
    refused = [
        (keys[:3], ids, out[:, :K], 0),
        (keys, ids, out[:, :K], 4),
        (keys, ids, out[:, :K], -1),
        (keys.float(), ids, out[:, :K], 0),
        (keys[..., : K - 4], ids, out[:, :K], 0),
        (keys, ids[:3], out[:, :K], 0),
        (keys, ids, out[:, 1 : K + 1], 0),
        (keys, ids, ids, 0),
        (keys, ids, keys[1], 0),
        (keys[:1].expand(4, 4, K), ids, out[:, :K], 0),
        (keys[:, :0], ids[:0], out[:0, :K], 0),
    ]
    for args in refused:
        assert not takes(*args)


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning("dcp_own_select: no kernel for %s", get_gfx_runtime())
        return
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="config input of test",
    )
    parser.add_argument(
        "-r", "--rows", type=int, nargs="*", default=[3, 240, 1754, 3679, 8192]
    )
    parser.add_argument("-w", "--ranks", type=int, nargs="*", default=[4])
    parser.add_argument("-k", "--kinds", nargs="*", default=["random", "ties"])
    args = parser.parse_args()
    test_graph()
    test_keys()
    test_refused()
    df = [
        test_dcp_own_select(*case)
        for case in itertools.product(args.rows, args.ranks, args.kinds)
    ]
    aiter.logger.info(
        "dcp_own_select summary (markdown):\n%s",
        pd.DataFrame(df).to_markdown(index=False),
    )


if __name__ == "__main__":
    main()
