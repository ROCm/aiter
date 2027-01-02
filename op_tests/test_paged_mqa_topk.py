# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Index of sparse attention on gfx942 against paged_mqa_logits and a full sort."""

import sys

import torch
from aiter.ops.asm.paged_mqa_topk import (
    paged_mqa_topk,
    paged_mqa_topk_supports,
    paged_mqa_topk_workspace,
)
from aiter.paged_mqa_logits import paged_mqa_logits

HEADS, DIM, K, BLOCK, CANDIDATES = 32, 128, 512, 8, 2048
KERNELS = ((32, ""), (64, "select"), (64, "within"))
KINDS = ("random", "tied", "all_tied", "levels", "ramp", "mixed_sign")
INF = float("inf")


def generator(seed):
    return torch.Generator(device="cuda").manual_seed(seed)


def make_lens(rows, keys, seed):
    if keys >= 0:
        return torch.full((rows,), keys, dtype=torch.int32, device="cuda")
    lens = torch.randint(1, 1 - keys, (rows,), device="cuda", generator=generator(seed))
    lens[0] = min(5, -keys)
    lens[-1] = -keys
    if rows > 2:
        lens[1] = 0
    return lens.int()


def make_inputs(rows, lens, page, kind, seed):
    gen = generator(seed)
    width = int(lens.max())
    pages = -(-width // page)
    q = torch.randn(rows, 1, HEADS, DIM, device="cuda", generator=gen) * 24
    w = torch.randn(rows, HEADS, device="cuda", generator=gen)
    if kind != "mixed_sign":
        w = w.abs()
    table = torch.randperm(rows * pages + 7, device="cuda", generator=gen)
    table = table[: rows * pages].view(rows, pages).int()
    cache = torch.zeros(
        rows * pages + 7, page, 1, DIM + 4, dtype=torch.uint8, device="cuda"
    )
    keys = torch.randn(rows * pages, page * DIM, device="cuda", generator=gen) * 24
    pos = torch.arange(pages * page, device="cuda").expand(rows, -1)
    draw = torch.rand(rows, pages * page, device="cuda", generator=gen)
    newest = pos == lens[:, None] - 1
    if kind in ("random", "mixed_sign"):
        scale = 0.01 + 0.03 * draw
    else:
        keys = torch.full_like(keys, 16.0)
        q = q.abs()
        scale = torch.full_like(draw, 0.02)
        if kind == "tied":
            other = (pos == lens[:, None] // 3) | (pos == lens[:, None] // 2)
            scale = torch.where(newest, 0.03, torch.where(other, 0.025, scale))
        elif kind == "levels":
            scale = 0.02 + 0.005 * (draw * 5).floor()
        elif kind == "ramp":
            scale = 0.001 + 0.03 * pos / (pages * page)
    flat = cache.view(rows * pages + 7, page * (DIM + 4))
    body = keys.to(torch.float8_e4m3fnuz).view(torch.uint8)
    tail = scale.float().contiguous().view(torch.uint8).view(rows * pages, page * 4)
    flat[table.flatten().long()] = torch.cat([body, tail], 1)
    return q.to(torch.float8_e4m3fnuz), cache, w, table


def padded(rows):
    out = torch.full((len(rows), CANDIDATES), -1, dtype=torch.int32, device="cuda")
    for r, x in enumerate(rows):
        out[r, : len(x)] = x
    return out


def check(scores, lens, table, page, got):
    topk, slots, indptr, count = got
    rows, width = scores.shape
    want = torch.minimum(lens, torch.tensor(K, device="cuda")).long()
    valid = torch.arange(K, device="cuda") < want[:, None]
    if not torch.equal(count.long(), want):
        return "count"
    if int(indptr[0]) or not torch.equal(indptr[1:].long(), want.cumsum(0)):
        return "indptr"
    idx = topk.long()
    inside = (idx >= 0) & (idx < lens[:, None])
    if not torch.equal(inside, valid) or not bool((idx[~valid] == -1).all()):
        return "range"
    page_of = table.long().gather(1, idx.clamp(min=0) // page)
    slot = page_of * page + idx % page
    if not torch.equal(slots[: int(want.sum())].long(), slot[valid]):
        return "slots"
    filler = -1 - torch.arange(K, device="cuda").expand(rows, -1)
    order = torch.where(valid, idx, filler).sort(1).values
    if bool((order[:, 1:] == order[:, :-1]).any()):
        return "repeated key"
    mine = torch.where(valid, scores.gather(1, idx.clamp(min=0)), -INF)
    best = scores.topk(min(K, width), 1).values
    best = torch.nn.functional.pad(best, (0, K - best.shape[1]), value=-INF)
    if not torch.equal(mine.sort(1, descending=True).values, best):
        return "not the highest scores"
    last = torch.where(valid, mine, INF).amin(1, keepdim=True)
    more = (scores == last).sum(1) > (mine == last).sum(1)
    above = mine > last
    if bool((above[:, 1:] & ~above[:, :-1])[more].any()):
        return "a tied key before a higher one"
    return ""


def block_scores(scores, lens):
    width = -(-scores.shape[1] // BLOCK) * BLOCK
    x = torch.nn.functional.pad(scores, (0, width - scores.shape[1]), value=-INF)
    return x.view(len(x), -1, BLOCK).amax(2), (lens.long() + BLOCK - 1) // BLOCK


def check_blocks(scores, lens, blocks):
    best, count = block_scores(scores, lens)
    for r, n in enumerate(count.tolist()):
        m = min(n, CANDIDATES)
        x, rest = blocks[r, :m].long(), blocks[r, m:]
        if not bool(((x >= 0) & (x < n)).all()) or not bool((rest == -1).all()):
            return "block range"
        if not n:
            continue
        if len(x.unique()) != m or not bool((x == n - 1).any()):
            return "blocks repeated, or not the newest"
        pinned = best[r, :n].clone()
        pinned[n - 1] = INF
        want = best[r, pinned.topk(m).indices]
        if not torch.equal(best[r, x].sort().values, want.sort().values):
            return "not the highest blocks"
    return ""


def reference(q, cache, w, lens, table, width):
    out = torch.full((len(lens), width), -INF, device="cuda")
    page = cache.shape[1]
    return paged_mqa_logits(q, cache, w, out, lens, table, width, True, page)


def run(page, mode, rows, keys, kind, seed):
    lens = make_lens(rows, keys, seed)
    width = int(lens.max())
    q, cache, w, table = make_inputs(rows, lens, page, kind, seed)
    scores = reference(q, cache, w, lens, table, width)
    topk = torch.full((rows + 1, K), -7, dtype=torch.int32, device="cuda")
    blocks = None
    if mode == "select":
        blocks = torch.full((rows + 1, CANDIDATES), -7, dtype=torch.int32).cuda()
    elif mode == "within":
        gen = generator(seed + 1)
        counts = ((lens.long() + BLOCK - 1) // BLOCK).tolist()
        rolls = [torch.randperm(n, device="cuda", generator=gen) for n in counts]
        blocks = padded([x[:CANDIDATES] for x in rolls])
        key_block = torch.arange(width, device="cuda") // BLOCK
        listed = torch.zeros(rows, key_block[-1] + 2, dtype=torch.bool, device="cuda")
        listed.scatter_(1, torch.where(blocks < 0, key_block[-1] + 1, blocks), True)
        scores = torch.where(listed[:, key_block], scores, -INF)
    work = paged_mqa_topk_workspace(rows, q.device)
    args = (q, cache, w, lens, table, width, topk[:rows], work)
    some = None if blocks is None else blocks[:rows]
    got = paged_mqa_topk(*args, some, mode == "select")
    used = int(got[1][-1])
    first = [x.clone() for x in (topk[:rows], got[0][:used], *got[1:])]
    why = check(scores, lens, table, page, first)
    if not why and mode == "select":
        why = check_blocks(scores, lens, blocks[:rows])
        if not why and not bool((blocks[rows] == -7).all()):
            why = "candidates written past the last row"
    if not why and not bool((topk[rows] == -7).all()):
        why = "topk written past the last row"
    if not why:
        slots, *rest = paged_mqa_topk(*args, some, mode == "select")
        again = (topk[:rows], slots[:used], *rest)
        if not all(torch.equal(a, b) for a, b in zip(first, again)):
            why = "the second call differs"
    return why


SHAPES = (
    *((1, n) for n in (1, 7, 511, 512, 513, 1025, 4097, 16385, 65537, 131080)),
    *((4, 1025), (4, 4097), (4, 16385), (4, 65537), (3, -20000), (16, 600)),
    *((16, 4097), (16, 16385), (16, -30000), (64, 1025), (64, 4097), (64, -9000)),
    *((256, 1025), (256, -4097)),
)


def test_values():
    fails = cells = 0
    for page, mode in KERNELS:
        for i, (rows, keys) in enumerate(SHAPES):
            for j, kind in enumerate(KINDS):
                cells += 1
                why = run(page, mode, rows, keys, kind, 100 * i + j)
                if why:
                    fails += 1
                    print(f"FAIL page={page} {mode} {rows}x{keys} {kind}: {why}")
    print(f"values: {cells} cells, {len(KINDS)} kinds of input, fails={fails}")
    return fails


def test_graph():
    fails = 0
    for page, mode in KERNELS:
        rows, width = 4, 5000
        lens = make_lens(rows, width, 0)
        q, cache, w, table = make_inputs(rows, lens, page, "random", 0)
        work = paged_mqa_topk_workspace(rows, q.device)
        topk = torch.empty(rows, K, dtype=torch.int32, device="cuda")
        blocks = None
        if mode:
            blocks = padded([torch.arange(width // BLOCK, device="cuda")] * rows)
        args = (q, cache, w, lens, table, width, topk, work, blocks, mode == "select")
        paged_mqa_topk(*args)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            got = paged_mqa_topk(*args)
        for seed in (1, 2):
            q.copy_(make_inputs(rows, lens, page, "random", seed)[0])
            lens.copy_(torch.tensor([width, 700, 3, width - seed]))
            if mode == "within":
                n = [-(-x // BLOCK) for x in lens.tolist()]
                blocks.copy_(padded([torch.arange(x, device="cuda") for x in n]))
            graph.replay()
            scores = reference(q, cache, w, lens, table, width)
            why = check(scores, lens, table, page, (topk, *got))
            if why:
                fails += 1
                print(f"FAIL graph page={page} {mode} seed={seed}: {why}")
    print(f"graph: fails={fails}")
    return fails


def test_guards():
    lens = make_lens(2, 1000, 0)
    q, cache, w, table = make_inputs(2, lens, 32, "random", 0)
    topk = torch.empty(2, K, dtype=torch.int32, device="cuda")
    work = paged_mqa_topk_workspace(2, q.device)
    good = [q, cache, w, lens, table, 1000, topk, work]

    def refused(i, value):
        try:
            paged_mqa_topk(*good[:i], value, *good[i + 1 :])
        except ValueError:
            return True
        return False

    checks = {
        "rows": not paged_mqa_topk_supports(257, 32, 32, 512, 1000),
        "heads": not paged_mqa_topk_supports(1, 64, 32, 512, 1000),
        "page": not paged_mqa_topk_supports(1, 32, 16, 512, 1000),
        "k": not paged_mqa_topk_supports(1, 32, 32, 1024, 1000),
        "length": not paged_mqa_topk_supports(1, 32, 32, 512, 131081),
        "candidates": not paged_mqa_topk_supports(1, 32, 32, 512, 1000, "select"),
        "q": refused(0, q[:, :, :16]),
        "cache page": refused(1, cache[:, :16]),
        "weights": refused(2, w.half()),
        "lens": refused(3, lens.long()),
        "table": refused(4, table[:, :-1]),
        "topk": refused(6, topk[:, :256]),
        "workspace": refused(7, work[:-257]),
    }
    bad = [name for name, ok in checks.items() if not ok]
    print(f"guards: {len(checks)} checks, failed: {bad or 'none'}")
    return len(bad)


if __name__ == "__main__":
    if not paged_mqa_topk_supports(1, 32, 32, 512, 1000):
        print("skip: no kernel for this device")
        sys.exit(0)
    failed = test_values() + test_graph() + test_guards()
    print("PASS" if not failed else f"FAILED {failed}")
    sys.exit(bool(failed))
