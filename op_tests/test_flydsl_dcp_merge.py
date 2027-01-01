# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL merge of the top-2,048 candidates of all DCP ranks against a torch reference."""

import argparse
import itertools

import pandas as pd
import torch

import aiter
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl import dcp_merge_gfx1250 as flydsl_merge
from aiter.test_common import benchmark, run_perftest

torch.set_default_device("cuda")

SUPPORTED_GFX = ["gfx1250"]
K = flydsl_merge.TOPK
RANKS = flydsl_merge.RANKS
NO_RECORD = torch.iinfo(torch.int64).min
KINDS = ["random", "ties", "one_key", "zeros", "around_0", "few", "none", "bits"]


def make_records(rows, ranks, kind="random"):
    """Records as topk_prefill_pack writes them, in rows with a gap between them."""
    n = ranks * K
    gen = torch.Generator("cuda").manual_seed(rows + ranks)
    x = torch.randn(rows, n, generator=gen)
    p = torch.rand(rows, n, generator=gen)
    ids = p.argsort(1)
    if kind == "random":
        x = x.abs()
    elif kind == "ties":
        x = (x * 8).round() / 8
    elif kind == "one_key":
        x = torch.full_like(x, -0.75)
    elif kind == "zeros":
        x = torch.where(p < 0.5 / ranks, x.abs(), 0.0)
    bits = (x + 0.0).view(torch.int32)
    if kind == "bits":
        bits = torch.randint(2 - (1 << 31), 1 << 31, (rows, n), generator=gen).int()
    keys = (bits ^ ((bits >> 31) & 0x7FFFFFFF)).long()
    records = (keys << 32) | (0xFFFFFFFF - ids)
    if kind == "few":
        # Rows of about 0 to 1.3 times as many records as places.
        share = torch.rand(rows, 1, generator=gen) * 1.3 / ranks
        records = torch.where(p < share, records, NO_RECORD)
    elif kind == "none":
        records = torch.full_like(records, NO_RECORD)
    wide = torch.full((rows, n + 34), 1 << 62, dtype=torch.int64)
    wide[:, 16:-18] = records
    return wide[:, 16:-18]


def ref_ids(records):
    """Ids of the K largest records of each row in ascending order, -1 if one is missing."""
    best = records.topk(K, 1).values
    ids = 0xFFFFFFFF - (best & 0xFFFFFFFF)
    return ids.masked_fill(best == NO_RECORD, -1).int().sort(1).values


def check(records, ids):
    assert torch.equal(ids.sort(1).values, ref_ids(records))


def flydsl(records, ids):
    return flydsl_merge.dcp_merge(records, ids)


@benchmark()
def test_dcp_merge(rows, ranks, kind):
    records = make_records(rows, ranks, kind)
    ids = torch.full((rows, K), -7, dtype=torch.int32)
    _, us = run_perftest(flydsl, records, ids)
    check(records, ids)
    return {
        "gfx": get_gfx_runtime(),
        "flydsl us": us,
        "flydsl TB/s": records.nbytes / us / 1e6,
    }


def test_graph():
    """The first launches of the process, of every number of ranks, inside a graph."""
    flydsl_merge.preload_dcp_merge()
    graphs = []
    for ranks in RANKS:
        records = make_records(5, ranks)
        ids = torch.empty((5, K), dtype=torch.int32)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            flydsl(records, ids)
        graphs.append((graph, records, ids))
    for graph, records, ids in reversed(graphs):
        records.copy_(records.flip(0))
        graph.replay()
        check(records, ids)


def test_records():
    """Every way through the kernel, with few rows and with several per compute unit."""
    for kind, ranks, rows in itertools.product(KINDS, RANKS, (1, 61, 1500)):
        records = make_records(rows, ranks, kind)
        wide = torch.full((rows + 2, K + 8), -7, dtype=torch.int32)
        ids = wide[1:-1, 4 : K + 4]
        flydsl(records, ids)
        check(records, ids)
        ids.fill_(-7)
        assert (wide == -7).all()


def test_refused():
    """What the kernel cannot do is refused."""
    records = make_records(4, 4)
    ids = torch.empty((4, K + 4), dtype=torch.int32)
    takes = flydsl_merge.takes_dcp_merge
    assert takes(records, ids[:, :K])
    refused = [
        (records[:, : 3 * K], ids[:, :K]),
        (records[:, 1 : K + 1], ids[:, :K]),
        (records.double(), ids[:, :K]),
        (records, ids[:, 1 : K + 1]),
        (records, ids[:3, :K]),
        (records, ids[:, : K - 4]),
        (records, records.view(torch.int32)[:, :K]),
        (records[:1].expand(4, 4 * K), ids[:, :K]),
        (records[:0], ids[:0, :K]),
    ]
    for args in refused:
        assert not takes(*args)


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning("dcp_merge: no kernel for %s", get_gfx_runtime())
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
    test_records()
    test_refused()
    df = [
        test_dcp_merge(*case)
        for case in itertools.product(args.rows, args.ranks, args.kinds)
    ]
    aiter.logger.info(
        "dcp_merge summary (markdown):\n%s", pd.DataFrame(df).to_markdown(index=False)
    )


if __name__ == "__main__":
    main()
