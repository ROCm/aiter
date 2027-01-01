# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL sparse MLA decode with decode context parallelism: the best 2,048 keys over the
score lists of all ranks, and the attention over those that this rank has."""

import argparse
import itertools
import math
import random

import pandas as pd
import torch

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.sparse_mla_decode_gfx1250 import (
    MAX_ROWS,
    preload_sparse_mla_decode,
    sparse_mla_decode,
    takes_sparse_mla_decode,
)
from aiter.test_common import benchmark, checkAllclose, run_perftest
from op_tests.triton_tests.attention.test_sparse_mla_k3_640 import (
    NOPE,
    REC,
    rand_rows,
    ref_attn,
    ref_pack,
    ref_unpack,
)

torch.set_default_device("cuda")

SUPPORTED_GFX = ["gfx1250"]
HEADS, BEST = 96, 2048
SCALE = 192**-0.5
# Rows of a request: a token and its drafts.
PER_REQUEST = 3


def pack(q):
    """Records [rows, heads, 640] of bf16 queries [ranks, rows, heads / ranks, 576]."""
    return ref_pack(q.transpose(0, 1).flatten(1, 2))


def make_case(rows, ranks, mode, rank, page=256, seed=0):
    """The arguments of a call. A rank has 3,000 tokens of each request, or with *uneven*
    0 to 6,000. *special*: equal scores, -inf with a key, NaN, tokens without a page, a
    row without a request, and requests with less than 2,048 tokens."""
    g = torch.Generator("cuda").manual_seed(seed)
    r = random.Random(seed)
    requests = -(-rows // PER_REQUEST)
    length = {
        "even": lambda: 3000,
        "uneven": lambda: int(6000 * r.random() ** 3),
        "special": lambda: r.choice((0, 40, 500, 512, 1500, 4000)),
    }[mode]
    tokens = torch.tensor([length() for _ in range(requests)])
    request = torch.arange(rows, dtype=torch.int32) // PER_REQUEST
    tokens_of = tokens[request.long()][:, None]

    scores = torch.randn(ranks, rows, BEST, generator=g) * 3
    if mode == "special":
        # Never -0.0, which is below +0.0 for the kernel and equal to it for torch.
        scores[:, 1::3] = scores[:, 1::3].round() + 0.0
        scores[:, 2::3, ::5] = -math.inf
        scores[rank, ::4, 7] = math.nan
        scores[(rank + 1) % ranks, ::4, ::9] = math.nan
    wide = max(int(tokens.max()), BEST)
    order = torch.rand(rows, wide, generator=g)
    order[torch.arange(wide) >= tokens_of] = 2.0
    own_ids = order.argsort(dim=1)[:, :BEST].int()
    empty = torch.arange(BEST) >= tokens_of
    own_ids[empty] = -1
    scores[:, empty] = -math.inf

    blocks = wide // page + 1
    pages = torch.randperm(requests * blocks, generator=g).int().view(requests, blocks)
    pitch, slots = page + 32, requests * blocks * (page + 32) - 32
    if mode == "special":
        pages[:, 1::4] = -1
        request[-1] = requests if rows > 1 else 0
    records = ref_pack(rand_rows(1 << 14, seed=seed))
    kv = records[torch.randint(len(records), (slots,), generator=g)]
    q = rand_rows(ranks, rows, HEADS // ranks, seed=seed + 1)
    return q, kv, scores, own_ids, request, pages, rank, page, pitch, SCALE


def one_hot(q):
    """Queries that read one dimension of K each. Such scores are exact, so the logsumexp
    shows every key that is missing or too much."""
    ranks, rows, heads, dim = q.shape
    at = (torch.arange(ranks * heads) * 5 % dim).view(ranks, 1, heads, 1)
    return torch.zeros_like(q).scatter_(3, at.expand(-1, rows, -1, -1), 4.0)


def run_torch(q, kv, scores, own_ids, request, pages, rank, page, pitch, scale, drop):
    """Reference: (output, logsumexp, size of the terms of the scores)."""
    rows = scores.shape[1]
    key = scores.transpose(0, 1).flatten(1).double()
    # NaN is the smallest score.
    key = torch.where(key == -math.inf, -1e300, key)
    key = torch.where(key.isnan(), -math.inf, key)
    best = key.sort(dim=1, descending=True, stable=True).indices[:, :BEST]
    wins = torch.zeros_like(key, dtype=torch.bool).scatter_(1, best, True)
    wins = wins[:, rank * BEST : (rank + 1) * BEST] & (own_ids >= 0)
    known = (request >= 0) & (request < len(pages))
    token = own_ids.clamp_min(0).long()
    block = token // page
    inside = block < pages.shape[1]
    at = pages[torch.where(known, request, 0).long()]
    at = at.gather(1, torch.where(inside, block, 0)).long()
    slot = at * pitch + token % page
    inside &= (at >= 0) & (slot < len(kv))
    wins &= known[:, None]
    if drop:
        wins &= inside
    slot = torch.where(inside, slot, 0)[wins]
    if len(slot) == 0:
        none = torch.zeros(rows, HEADS)
        return torch.zeros(rows, HEADS, NOPE), none - math.inf, none
    starts = torch.nn.functional.pad(wins.sum(1).cumsum(0), (1, 0))
    used, at = slot.unique(return_inverse=True)
    q, kv = ref_unpack(pack(q)), ref_unpack(kv[used])
    return ref_attn(q, kv, starts, at, scale, with_lse=True)


def check(got, want, name):
    """Largest share of wrong values. The probabilities and the output are bf16, and the
    rounding of a score grows with its terms. The rest is exact."""
    (out, lse), (want, want_lse, terms) = got, want
    keys = want_lse > -math.inf
    assert (lse[~keys] == -math.inf).all() and (out[~keys] == 0).all(), name
    out, err = out.to(dtypes.fp32), 0
    most = (1e-2 + 2e-4 * terms) * want.abs().amax(-1).clamp_min(1e-3)
    most = most[..., None]
    most_lse = (1e-5 + 1e-4 * terms)[keys]
    for part, a, b in (
        ("out", want / most, out / most),
        ("lse", want_lse[keys] / most_lse, lse[keys] / most_lse),
    ):
        wrong = checkAllclose(a, b, rtol=0, atol=1, msg=f"{name} {part}")
        assert wrong == 0, f"{name} {part}: {wrong:.2%} of elements differ"
        err = max(err, wrong)
    return err


def same(a, b):
    """Whether two results have the same bits."""
    return torch.equal(a[0].view(torch.int16), b[0].view(torch.int16)) and torch.equal(
        a[1].view(torch.int32), b[1].view(torch.int32)
    )


@benchmark()
def test_sparse_mla_decode(rows, ranks, mode):
    err = 0
    for rank, drop in ((0, False), (ranks - 1, True)):
        case = make_case(rows, ranks, mode, rank, seed=rows + rank)
        assert takes_sparse_mla_decode(*case)
        q, kv, scores, *rest = case
        for name, x in (("random", q), ("one-hot", one_hot(q))):
            case = x, kv, scores, *rest
            got = sparse_mla_decode(*case, drop=drop)
            name = f"rank {rank}, {name} queries"
            err = max(err, check(got, run_torch(*case, drop), name))
            # Packed queries come with the scores [rows, ranks x 2048].
            case = pack(x), kv, scores.transpose(0, 1).flatten(1), *rest
            if mode != "special":  # there a NaN has another meaning
                got_packed = sparse_mla_decode(*case, drop=drop)
                assert same(got, got_packed), f"{name}, packed"

    # Scores of a usual size: no row needs its second pass.
    q, *rest = make_case(rows, ranks, "even", 0, seed=rows)
    case = q * 0.1, *rest
    (out, lse), us = run_perftest(sparse_mla_decode, *case)
    keys = BEST / ranks  # mean number of a row
    q, _, scores, own_ids, *_ = case
    nbytes = q.nbytes + scores.nbytes + own_ids.nbytes + rows * keys * REC
    nbytes += out.nbytes + lse.nbytes
    return {
        "gfx": get_gfx_runtime(),
        "flydsl us": us,
        "flydsl TFLOPS": 2 * rows * HEADS * keys * (2 * NOPE + 64) / us / 1e6,
        "flydsl TB/s": nbytes / us / 1e6,
        "flydsl err": err,
    }


def check_overflow(ranks):
    """A row whose sum over the first maximum gets too large is done again with its true
    maximum. The random queries of the other tests have such rows."""
    case = make_case(100, ranks, "even", 1, seed=5)
    got = sparse_mla_decode(*case)
    check(got, run_torch(*case, False), "overflow")
    once = sparse_mla_decode(*case, sum_limit=math.inf)
    assert not same(once, got), "no row had a second pass"


def check_graph(ranks):
    """After the preload the first launch of every kernel can be in a graph capture, and
    replays in any order have the bits of a direct call. Before any other test."""
    preload_sparse_mla_decode(ranks)
    preload_sparse_mla_decode(ranks, packed=True)
    graphs = []
    for rows, packed in itertools.product((1, 85, 86, MAX_ROWS), (False, True)):
        q, kv, scores, *rest = make_case(rows, ranks, "uneven", 1, seed=rows)
        case = q, kv, scores, *rest
        if packed:
            case = pack(q), kv, scores.transpose(0, 1).flatten(1), *rest
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = sparse_mla_decode(*case)
        graphs.append((graph, case, result))
    direct = [sparse_mla_decode(*case) for _, case, _ in graphs]
    for i in random.Random(0).choices(range(len(graphs)), k=40):
        graph, _, result = graphs[i]
        for x in result:
            x.fill_(3)
        graph.replay()
        assert same(result, direct[i]), f"replay of graph {i}"


def check_gate(rows=6, ranks=4):
    """What the kernel must not get is refused, also by a direct call."""
    names = ["q", "kv", "scores", "own_ids", "request", "pages"]
    names += ["rank", "page", "pitch", "scale"]
    case = dict(zip(names, make_case(rows, ranks, "even", 1)))

    def takes(**new):
        return takes_sparse_mla_decode(*{**case, **new}.values())

    q, kv, scores, ids = (case[n] for n in ("q", "kv", "scores", "own_ids"))
    pages, page, pitch = case["pages"], case["page"], case["pitch"]
    assert takes() and takes(q=pack(q), scores=scores.transpose(0, 1).flatten(1))
    assert not takes(q=q.float()) and not takes(scores=scores.double())
    assert not takes(q=pack(q)), "packed queries with scores by ranks"
    odd = torch.empty(kv.numel() + 1, dtype=kv.dtype)[1:].view_as(kv)
    assert not takes(kv=odd)
    odd = torch.empty(q.numel() + 1, dtype=q.dtype)[1:].view_as(q)
    assert not takes(q=odd)
    assert not takes(q=q[:, :0], scores=scores[:, :0], own_ids=ids[:0])
    assert not takes(q=q[:2], scores=scores[:2]), "two ranks"
    assert not takes(scores=scores[:, :, ::2]) and not takes(own_ids=ids[1:])
    assert not takes(rank=ranks) and not takes(rank=-1) and not takes(page=1)
    assert not takes(page=pitch + 1) and not takes(kv=kv[: page - 1])
    assert not takes(pages=pages.expand(2, *pages.shape)[0].t()), "strided table"
    assert not takes(scale=0.0) and not takes(scale=math.nan)
    many = MAX_ROWS + 1
    big = q[:, :1].expand(ranks, many, *q.shape[2:]).contiguous()
    big = big, scores[:, :1].expand(ranks, many, BEST).contiguous()
    more = {n: case[n][:1].expand(many, *case[n].shape[1:]) for n in names[3:5]}
    more = {n: x.contiguous() for n, x in more.items()}
    assert not takes(q=big[0], scores=big[1], **more), "too many rows"
    if torch.cuda.device_count() > 1:
        assert not takes(q=q.to("cuda:1"))
        there = {n: x.to("cuda:1") if n in names[:6] else x for n, x in case.items()}
        assert not takes(**there), "not the current device"
    try:
        sparse_mla_decode(*{**case, "rank": ranks}.values())
    except ValueError:
        pass
    else:
        raise AssertionError("a direct call with a wrong rank was launched")
    none = {"q": q[:, :0], "scores": scores[:, :0], "own_ids": ids[:0]}
    out, lse = sparse_mla_decode(*{**case, **none}.values())
    assert out.shape == (0, HEADS, NOPE) and lse.shape == (0, HEADS)


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "FlyDSL sparse MLA decode unsupported on %s; skipping", get_gfx_runtime()
        )
        return

    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="config input of test",
    )
    parser.add_argument(
        "-r",
        "--rows",
        type=int,
        nargs="*",
        default=[1, 6, 24, 85, 86, 155, 240, 256, 257, 512],
        help="query rows; up to 85 a row is the work of three blocks",
    )
    parser.add_argument("-w", "--ranks", type=int, nargs="*", default=[4, 8])
    parser.add_argument(
        "--modes", type=str, nargs="*", default=["even", "uneven", "special"]
    )
    args = parser.parse_args()

    for ranks in args.ranks:
        check_graph(ranks)
        check_overflow(ranks)
    check_gate()

    df = pd.DataFrame(
        [
            test_sparse_mla_decode(rows, ranks, mode)
            for ranks, mode, rows in itertools.product(
                args.ranks, args.modes, args.rows
            )
        ]
    )
    aiter.logger.info(
        "FlyDSL sparse MLA decode summary (markdown):\n%s", df.to_markdown(index=False)
    )


if __name__ == "__main__":
    main()
