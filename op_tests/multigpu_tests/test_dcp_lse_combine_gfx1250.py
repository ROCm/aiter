# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""gfx1250 DCP LSE combine, plain and of projected outputs, against a float64
reference and the mailbox combine.

Rows of requests of uneven size, a third of them without keys on a rank, NaN and
+inf in the LSE, NaN in outputs without weight. The first launch of every engine is a
graph capture, and the row count changes from call to call. Then calls that must be
refused, a rank whose setup fails, and a peer that never comes. Timing: a CUDA graph of
CALLS calls replayed REPLAYS times; median per rank, slowest rank reported.
"""

import argparse
import os
import random
import statistics
import tempfile
from contextlib import nullcontext
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import aiter
from aiter.jit.utils.chip_info import get_gfx
from aiter.ops.flydsl.dcp_mailbox import CombineWorkspace, dcp_lse_combine
from aiter.ops.flydsl.dcp_mailbox.combine_gfx1250 import DcpLseCombine
from aiter.ops.flydsl.dcp_mailbox.project_combine_gfx1250 import DcpProjectCombine
from aiter.ops.flydsl.ipc_heap import IpcHeap
from aiter.ops.flydsl.kernels.dcp_mailbox.project_combine_gfx1250 import DIM, LATENT

CALLS = 8
REPLAYS = 20


class Combine(DcpLseCombine):
    """The op with what the tests have to know of it."""

    ROWS = (1, 2, 7, 21, 22, 96, 240, 511, 512)
    heads_first = True  # also for results with the heads in dim 0

    def __init__(self, group, heads, latent, max_rows, **kwargs):
        super().__init__(group, "cuda", heads, latent, max_rows, **kwargs)
        self.latent = latent  # values of a head and row before the op

    def exact(self, out):
        """What is combined and how far off it may be, in float64."""
        out = out.double()
        return out, torch.zeros_like(out)

    def mailbox(self, old, out, lse, keys, starts, res):
        """The same with the mailbox combine *old*."""
        mask = {"seq_lens": keys, "query_start_loc": starts}
        dcp_lse_combine(old, out, lse, res=res, **mask)


class Project(DcpProjectCombine):
    """The same for the combine of projected outputs, with the same arguments."""

    ROWS = (1, 31, 33, 96, 240, 1023, 1754, 4097, 8192)
    heads_first = False

    def __init__(self, group, heads, _, max_rows, **kwargs):
        super().__init__(group, "cuda", heads, max_rows, **kwargs)
        self.latent = LATENT
        g = torch.Generator(device="cuda").manual_seed(5)
        shape = (group.world_size * heads, LATENT, DIM)
        w_uv = torch.randn(shape, device="cuda", generator=g) * LATENT**-0.5
        self.w_uv = w_uv.bfloat16()

    def __call__(self, out, lse, keys, starts, res=None):
        res = None if res is None else res.flatten(1)
        res = super().__call__(out, self.w_uv, lse, keys, starts, res)
        return res.unflatten(1, (self.heads, DIM))

    def exact(self, out):
        product = partial(torch.einsum, "rhl,hld->rhd")
        out, w_uv = out.double(), self.w_uv.double()
        exact, terms = product(out, w_uv), product(out.abs(), w_uv.abs())
        # The peers send bf16 of a sum in fp32.
        return exact, exact.abs() * 2**-8 + terms * 2**-20

    def mailbox(self, old, out, lse, keys, starts, res):
        latent = dcp_lse_combine(old, out, lse, seq_lens=keys, query_start_loc=starts)
        w_uv = self.w_uv[self.rank * self.heads :][: self.heads]
        torch.bmm(latent.transpose(0, 1), w_uv, out=res.transpose(0, 1))


def make_inputs(rows, requests, heads, dim, rank, seed):
    """*requests* cut *rows* at the same places on every rank, some have no row."""
    shared, own = random.Random(seed), random.Random(seed * 31 + rank + 1)
    cuts = sorted(shared.randrange(rows + 1) for _ in range(requests - 1))
    starts = [0, *cuts, rows]
    keys = [own.choice((0, 900, 3000)) for _ in range(requests)]
    if requests > 2:
        keys[shared.randrange(requests)] = 0
    g = torch.Generator(device="cuda").manual_seed(seed * 101 + rank)
    out = torch.randn((rows, heads, dim), device="cuda", generator=g) * 0.3
    lse = torch.randn((rows, heads), device="cuda", generator=g) * 3 + 9
    lse[torch.rand((rows, heads), device="cuda", generator=g) < 0.02] = float("nan")
    lse[torch.rand((rows, heads), device="cuda", generator=g) < 0.02] = float("inf")
    keys, starts = [
        torch.tensor(v, dtype=torch.int32, device="cuda") for v in (keys, starts)
    ]
    out[~has_weight(lse, keys, starts)] = float("nan")
    return out.bfloat16(), lse, keys, starts


def has_weight(lse, keys, starts):
    request = torch.repeat_interleave(
        torch.arange(len(keys), device="cuda"), starts.diff()
    )
    return (keys[request] > 0)[:, None] & (lse < float("inf"))


def reference(op, out, lse, keys, starts):
    """(weighted sum of this rank's heads, how far off a value may be) in float64."""
    lse = lse.double().masked_fill(~has_weight(lse, keys, starts), float("-inf"))

    def mine(t):
        """This rank's heads of every rank."""
        ranks = [torch.empty_like(t) for _ in range(op.world_size)]
        dist.all_gather(ranks, t.contiguous())
        return torch.stack([t.chunk(op.world_size, 1)[op.rank] for t in ranks])

    weights = mine(lse).softmax(0).nan_to_num(0.0)[..., None]
    terms, slack = [
        torch.where(weights == 0, 0.0, mine(t) * weights) for t in op.exact(out)
    ]
    return terms.sum(0), terms.abs().sum(0) * 2**-8 + slack.sum(0) + 1e-30


def wrong_values(got, ref, slack):
    return int((~((got.double() - ref).abs() <= slack)).sum())


def new_res(rows, heads, dim, heads_first):
    shape = (heads, rows, dim) if heads_first else (rows, heads, dim)
    res = torch.full(shape, 7.0, device="cuda", dtype=torch.bfloat16)
    return res.transpose(0, 1) if heads_first else res


def capture(fn):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    return graph


def test_exact(op, all_rows):
    """Wrong values per row count, eager and from a graph."""
    heads = op.world_size * op.heads
    cases = [
        (rows, make_inputs(rows, n, heads, op.latent, op.rank, rows * 7 + n))
        for rows in all_rows
        for n in sorted({1, max(rows // 6, 1), rows + 2})
    ]
    random.Random(1).shuffle(cases)
    results = [
        new_res(rows, op.heads, op.dim, op.heads_first and i % 2)
        for i, (rows, _) in enumerate(cases)
    ]
    graph = capture(lambda: [op(*x, res) for (_, x), res in zip(cases, results)])
    graph.replay()
    wrong = dict.fromkeys(all_rows, 0)
    for (rows, x), res in zip(cases, results):
        ref = reference(op, *x)
        wrong[rows] += wrong_values(res, *ref) + wrong_values(op(*x), *ref)
    return wrong


def test_views(op):
    """Inputs with the heads in dim 0, and no mask if every rank has all keys."""
    heads = op.world_size * op.heads
    out, lse, keys, starts = make_inputs(40, 3, heads, op.latent, op.rank, 6)
    out = out.nan_to_num()
    want = op(out, lse, torch.ones_like(keys), starts)
    turned = [t.transpose(0, 1).contiguous().transpose(0, 1) for t in (out, lse)]
    assert torch.equal(op(*turned, None, None), want)


def test_heads_first(op):
    """Results with the heads in dim 0, in a new tensor and in a given one."""
    x = make_inputs(40, 3, op.world_size * op.heads, op.latent, op.rank, 6)
    want = op(*x).transpose(0, 1).contiguous()
    for res in (None, torch.empty_like(want)):
        assert torch.equal(op(*x, res, heads_first=True), want)


def test_refused(op):
    heads = op.world_size * op.heads
    out, lse, keys, starts = make_inputs(3, 2, heads, op.latent, op.rank, 5)
    odd = torch.empty(out.numel() + 1, device="cuda", dtype=out.dtype)[1:]
    wide = torch.empty(
        (op.max_rows + 1, *out.shape[1:]), device="cuda", dtype=out.dtype
    )
    overlapping = out.flatten()[: 3 * op.heads * op.dim].view(3, op.heads, op.dim)
    for bad in (
        (odd.view_as(out), lse, keys, starts),
        (out.float(), lse, keys, starts),
        (out, lse.double(), keys, starts),
        (out, lse, keys.long(), starts),
        (out, lse, keys, starts[1:]),
        (out[:, ::2], lse, keys, starts),
        (wide, wide[..., 0].float(), keys, starts),
        (out, lse, keys, starts, torch.empty_like(out)),
        (out, lse, keys, starts, overlapping),
        (out, lse, keys, starts, overlapping[:1].clone().expand(3, -1, -1)),
    ):
        try:
            op(*bad)
        except ValueError:
            continue
        raise AssertionError("a call that must be refused was launched")
    assert op(out[:0], lse[:0], keys, starts).shape == (0, op.heads, op.dim)


def test_failed_setup(kind, group, heads, latent):
    """Rank 1 cannot map its peers: every rank must raise, none may wait."""
    broken = patch.object(IpcHeap, "open_mem_handle", side_effect=OSError("no handle"))
    with broken if group.rank_in_group == 1 else nullcontext():
        try:
            kind(group, heads, latent, 8)
        except RuntimeError as error:
            assert "handshake failed" in str(error)
        else:
            raise AssertionError("a failed setup must raise on every rank")


def test_missing_peer(kind, group, heads, latent):
    op = kind(group, heads, latent, 8, wait_trips=20000)
    x = make_inputs(3, 1, op.world_size * heads, op.latent, op.rank, 9)
    if op.rank == 0:
        op(*x)
        torch.cuda.synchronize()
        try:
            op.check()
        except RuntimeError as error:
            assert "gave up waiting" in str(error)
        else:
            raise AssertionError("a missing peer must raise")
    op.close()


def time_us(fn, group):
    graph = capture(lambda: [fn() for _ in range(CALLS)])
    graph.replay()
    torch.cuda.synchronize()
    us = []
    for _ in range(REPLAYS):
        start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        dist.barrier(group=group.cpu_group)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        us.append(start.elapsed_time(end) * 1000 / CALLS)
    return statistics.median(us)


def test_times(op, group, all_rows):
    old = CombineWorkspace(
        group, torch.device("cuda"), op.heads, op.latent, op.max_rows
    )
    heads, times = op.world_size * op.heads, {}
    for rows in all_rows:
        x = make_inputs(rows, max(rows // 6, 1), heads, op.latent, op.rank, rows)
        res = new_res(rows, op.heads, op.dim, False)
        op.mailbox(old, *x, res)
        times[rows] = {
            "combine us": time_us(partial(op, *x, res), group),
            "mailbox us": time_us(partial(op.mailbox, old, *x, res), group),
        }
    old.close()
    return times


def test_op(kind, group, args):
    """The table of one op, on rank 0."""
    all_rows, heads = args.rows or kind.ROWS, args.heads // args.tp
    op = kind(group, heads, args.dim, max(all_rows))
    op.preload()
    dist.barrier(group=group.cpu_group)
    wrong = test_exact(op, all_rows)
    test_refused(op)
    (test_views if kind is Project else test_heads_first)(op)
    times = {} if args.no_timing else test_times(op, group, all_rows)
    op.close()
    test_failed_setup(kind, group, heads, args.dim)
    test_missing_peer(kind, group, heads, args.dim)
    ranks = [None] * args.tp
    dist.all_gather_object(ranks, (wrong, times), group=group.cpu_group)
    if group.rank_in_group:
        return
    table = [
        {"rows": rows, "wrong values": sum(w[rows] for w, _ in ranks)}
        | {k: max(t[rows][k] for _, t in ranks) for k in times.get(rows, ())}
        for rows in all_rows
    ]
    aiter.logger.info(
        "gfx1250 %s, %d ranks (markdown):\n%s",
        kind.__mro__[1].__name__,
        args.tp,
        pd.DataFrame(table).to_markdown(index=False, floatfmt=".4g"),
    )
    assert not any(row["wrong values"] for row in table)


def worker(rank, args, store):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl", init_method=f"file://{store}", world_size=args.tp, rank=rank
    )
    group = SimpleNamespace(
        cpu_group=dist.new_group(backend="gloo"), rank_in_group=rank, world_size=args.tp
    )
    for kind in (Combine, Project):
        test_op(kind, group, args)
    dist.destroy_process_group()


def main():
    if get_gfx() != "gfx1250":
        aiter.logger.warning("the DCP LSE combine needs gfx1250; skipping")
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-t", "--tp", type=int, default=4)
    parser.add_argument("--heads", type=int, default=96, help="of all ranks")
    parser.add_argument("--dim", type=int, default=512, help="of the plain combine")
    parser.add_argument("-m", "--rows", type=int, nargs="*", help="for both ops")
    parser.add_argument("--no-timing", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        store = os.path.join(tmp, "store")
        mp.spawn(worker, args=(args, store), nprocs=args.tp, join=True)


if __name__ == "__main__":
    main()
