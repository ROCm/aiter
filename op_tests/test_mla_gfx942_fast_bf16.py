# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""AITER_MLA_DECODE_GFX942_FAST with a bf16 KV cache: routing, error, CUDA graphs."""

import itertools
import math

import torch

import aiter
from aiter import mla_fast_bf16 as fast
from aiter.jit.utils.chip_info import get_gfx_runtime

torch.set_default_device("cuda")

NHEAD, DIM, V_DIM, NUM_KV = 16, 576, 512, 1 << 19
SM_SCALE = 1.0 / math.sqrt(192)


def indptrs(kv_lens, qlen=1):
    batch = len(kv_lens)
    return (
        torch.arange(batch + 1).int() * qlen,
        torch.tensor([0] + kv_lens).cumsum(0).int(),
        torch.ones(batch, dtype=torch.int),
    )


def random_inputs(kv_lens, qlen=1):
    q = (torch.randn((len(kv_lens) * qlen, NHEAD, DIM)) * 0.5).to(torch.bfloat16)
    return q, torch.randint(0, NUM_KV, (sum(kv_lens),)).int()


class Decode:
    def __init__(self):
        self.kv = (torch.randn((NUM_KV, DIM)) * 0.5).to(torch.bfloat16)
        self.calls = self.plans = 0

    def __call__(
        self, q, ptrs, kv_indices, qlen=1, sm_scale=SM_SCALE, out=None, **kwargs
    ):
        if out is None:
            shape = (q.shape[0], NHEAD, V_DIM)
            out = torch.full(shape, math.nan, dtype=torch.bfloat16)
        qo_indptr, kv_indptr, last_page_lens = ptrs
        aiter.mla.mla_decode_fwd(
            q,
            self.kv.view(-1, 1, 1, DIM),
            out,
            qo_indptr,
            kv_indptr,
            kv_indices,
            last_page_lens,
            qlen,
            sm_scale=sm_scale,
            **kwargs,
        )
        return out

    def eager(self, on, q, kv_lens, kv_indices, qlen=1, sm_scale=SM_SCALE, **kwargs):
        fast.set_enabled(on)
        self.calls = self.plans = 0
        ptrs = indptrs(kv_lens, qlen)
        with fast.planned(ptrs[1], kv_indices):
            out = self(q, ptrs, kv_indices, qlen, sm_scale, **kwargs)
        return out

    def errors(self, q, kv_lens, kv_indices, sm_scale, out):
        worst, total, start = 0.0, 0.0, 0
        for b, length in enumerate(kv_lens):
            kv = self.kv[kv_indices[start : start + length].long()].double()
            p = torch.softmax(q[b].double() @ kv.T * sm_scale, dim=-1)
            err = (out[b].double() - p @ kv[:, :V_DIM]).abs()
            worst, total = max(worst, float(err.max())), total + float(err.mean())
            start += length
        return worst, total / len(kv_lens)

    def check_error(self, name, q, kv_lens, kv_indices, sm_scale, outs):
        assert bool(torch.isfinite(outs[1]).all()), f"{name}: non-finite output"
        off, on = (self.errors(q, kv_lens, kv_indices, sm_scale, o) for o in outs)
        aiter.logger.info(
            "%s: vs fp64 max %.4e -> %.4e mean %.4e -> %.4e",
            name,
            off[0],
            on[0],
            off[1],
            on[1],
        )
        assert on[0] <= 1.02 * off[0], f"{name}: larger max error than the default"
        assert on[1] <= 1.01 * off[1], f"{name}: larger mean error than the default"


def check_routes_and_error(decode):
    cases = [
        [8192] * 64,
        [8191] * 64,
        [8184] * 64,
        [8177] * 64,
        [2049] * 80,
        [8192] * 80,
        [8192] * 112,
        [60000] + [16] * 63,
        [1] * 64,
        [48] * 64,
        torch.randint(1, 9000, (64,)).tolist(),
        torch.randint(3000, 9000, (33,)).tolist() + [1] * 31,
        torch.randint(3000, 9000, (112,)).tolist(),
        *([4096] * batch for batch in (32, 40, 48, 56, 63, 65, 79, 81, 96, 111, 113)),
        [2048] * 128,
    ]
    for kv_lens, qlen, sm_scale in itertools.product(cases, (1, 2), (SM_SCALE, 0.5)):
        batch = len(kv_lens)
        q, kv_indices = random_inputs(kv_lens, qlen)
        outs = []
        for on in (False, True):
            outs.append(decode.eager(on, q, kv_lens, kv_indices, qlen, sm_scale))
            plans = int(on and batch in (64, 80, 112))
            runs = (decode.calls, decode.plans)
            assert runs == (plans * (qlen == 1), plans), (batch, qlen, on, runs)
        name = f"batch {batch} kv {kv_lens[:2]} qlen {qlen} scale {sm_scale:.3f}"
        if decode.calls:
            decode.check_error(name, q, kv_lens, kv_indices, sm_scale, outs)
        else:
            assert torch.equal(outs[0], outs[1]), name


def check_eager_default(decode):
    kv_lens = [300] * 64
    q, kv_indices = random_inputs(kv_lens)
    off = decode.eager(False, q, kv_lens, kv_indices)
    fast.set_enabled(True)
    decode.calls = 0
    on = decode(q, indptrs(kv_lens), kv_indices)
    assert decode.calls == 0 and torch.equal(on, off), "eager call without a plan"


def persistent_metadata(ptrs):
    qo_indptr, kv_indptr, last_page_lens = ptrs
    batch, bf16 = kv_indptr.numel() - 1, torch.bfloat16
    info = aiter.get_mla_metadata_info_v1(
        batch, 1, NHEAD, bf16, bf16, is_sparse=False, fast_mode=True, num_kv_splits=16
    )
    meta = [torch.empty(shape, dtype=dtype) for shape, dtype in info]
    aiter.get_mla_metadata_v1(
        qo_indptr,
        kv_indptr,
        last_page_lens,
        NHEAD,
        1,
        False,
        meta[0],
        meta[2],
        meta[1],
        meta[3],
        meta[4],
        meta[5],
        kv_granularity=16,
        max_seqlen_qo=1,
        uni_seqlen_qo=1,
        fast_mode=True,
        max_split_per_batch=16,
        dtype_q=bf16,
        dtype_kv=bf16,
    )
    return {
        "num_kv_splits": 16,
        "reduce_partial_map": meta[5],
        "reduce_final_map": meta[4],
        "reduce_indptr": meta[3],
        "work_info_set": meta[2],
        "work_indptr": meta[1],
        "work_meta_data": meta[0],
    }


def check_other_calls(decode):
    kv_lens = torch.randint(100, 4000, (64,)).tolist()
    q, kv_indices = random_inputs(kv_lens)
    metadata = persistent_metadata(indptrs(kv_lens))
    for kwargs in (metadata, {"return_lse": True}, {"return_logits": True}):
        names = max(kwargs)
        off, on = (
            decode.eager(x, q, kv_lens, kv_indices, **kwargs) for x in (False, True)
        )
        assert decode.calls == 0, f"call with {names} took the fast kernel"
        assert torch.equal(on, off), f"call with {names} changed"


def check_wrong_device(decode):
    kv_lens = [300] * 64
    q, kv_indices = random_inputs(kv_lens)
    qo_indptr, kv_indptr, _ = indptrs(kv_lens)
    args = {
        "kv": decode.kv,
        "o": torch.zeros((64, NHEAD, V_DIM), dtype=torch.bfloat16),
        "qo_indptr": qo_indptr,
        "kv_indptr": kv_indptr,
        "kv_indices": kv_indices,
    }
    fast.set_enabled(True)
    with fast.planned(kv_indptr, kv_indices):
        assert fast.decode(q, *args.values(), 1, SM_SCALE), "covered call"
        for name in ("kv", "o", "kv_indptr", "kv_indices"):
            moved = {**args, name: args[name].cpu()}
            decode.calls = 0
            taken = fast.decode(q, *moved.values(), 1, SM_SCALE)
            assert not taken and decode.calls == 0, f"{name} on the CPU"
    decode.plans = 0
    with fast.planned(kv_indptr, kv_indices.cpu()):
        assert decode.plans == 0, "plan with kv_indices on the CPU"


def check_empty_requests(decode):
    lens = torch.randint(1, 9000, (40,)).tolist()
    for kv_lens in (
        lens + [0] * 24,
        [0] * 3 + lens[:20] + [0] * 21 + lens[20:],
        [0] * 64,
    ):
        q, kv_indices = random_inputs(kv_lens)
        if not kv_indices.numel():
            kv_indices = torch.zeros(16, dtype=torch.int)
        out = decode.eager(True, q, kv_lens, kv_indices)
        assert decode.calls == 1, decode.calls
        full = torch.tensor(kv_lens) > 0
        zero = torch.count_nonzero(out[~full].view(torch.int16)) == 0
        assert bool(zero), "a request without tokens has to give zeros"
        if bool(full.any()):
            some = [n for n in kv_lens if n]
            off = decode.eager(False, q[full], some, kv_indices)
            outs = (off, out[full])
            decode.check_error("empty", q[full], some, kv_indices, SM_SCALE, outs)


def capture(graph):
    return torch.cuda.graph(graph, stream=torch.cuda.current_stream())


def check_first_use_in_capture(decode):
    kv_lens = [300] * 64
    q, kv_indices = random_inputs(kv_lens)
    off, ptrs = decode.eager(False, q, kv_lens, kv_indices), indptrs(kv_lens)
    fast.set_enabled(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        for warmed in (False, True):
            if warmed:
                decode(q, ptrs, kv_indices)
            decode.calls = 0
            graph, out = torch.cuda.CUDAGraph(), torch.empty_like(off)
            with capture(graph):
                decode(q, ptrs, kv_indices, out=out)
            assert decode.calls == int(warmed), (warmed, decode.calls)
            graph.replay()
            want = decode.eager(warmed, q, kv_lens, kv_indices)
            assert torch.equal(out, want), f"replay != eager, warmed {warmed}"
            fast.set_enabled(True)


def check_graph(decode):
    lens = [[1] * 64, *(torch.randint(1, 4000, (64,)).tolist() for _ in range(3))]
    lens.append([n + 1 for n in lens[-1]])
    lens.append(lens[1][:40] + [1] * 24)
    inputs = [random_inputs(n) for n in lens]
    fast.set_enabled(True)
    q = inputs[0][0].clone()
    rows = [torch.zeros(64 * 4001, dtype=torch.int) for _ in "ab"]
    ptrs = [indptrs(lens[0]), indptrs(lens[0])]
    layers = [(0, 0), (1, 0), (0, 0), (0, 1)]
    outs = torch.empty((len(layers), 64, NHEAD, V_DIM), dtype=torch.bfloat16)
    graphs = []
    for _ in range(2):
        decode.calls = decode.plans = 0
        graphs.append(torch.cuda.CUDAGraph())
        with capture(graphs[-1]):
            for out, (p, r) in zip(outs, layers):
                decode(q, ptrs[p], rows[r], out=out)
        assert (decode.calls, decode.plans) == (4, 3), (decode.calls, decode.plans)
    for graph, (kv_lens, (new_q, new_indices)) in itertools.product(
        graphs, zip(lens, inputs)
    ):
        q.copy_(new_q)
        both, new_rows = (kv_lens, kv_lens[::-1]), (new_indices, new_indices.flip(0))
        for dst, src in zip(rows, new_rows):
            dst[: src.numel()].copy_(src)
        for ptr, n in zip(ptrs, both):
            ptr[1].copy_(indptrs(n)[1])
        outs.fill_(math.nan)
        graph.replay()
        for layer, (p, r) in enumerate(layers):
            eager = decode.eager(True, new_q, both[p], new_rows[r])
            assert decode.calls == 1, decode.calls
            assert torch.equal(outs[layer], eager), f"layer {layer}: replay != eager"
    aiter.logger.info("graph replay: one plan per batch, same bits as eager")


def rewrite_rows(kv_indptr, kv_indices, new):
    kv_indices.copy_(new)


def rewrite_both(kv_indptr, kv_indices, new):
    kv_indptr[1:] = torch.cumsum(kv_indptr.diff(), dim=0)
    kv_indices.data.copy_(new)


def check_rewrite_between_calls(decode):
    kv_lens = torch.randint(1, 2049, (64,)).tolist()
    q, first = random_inputs(kv_lens)
    rows = [first, first.flip(0), torch.cat((first[-777:], first[:-777]))]
    want = [[decode.eager(on, q, kv_lens, r) for r in rows] for on in (False, True)]
    fast.set_enabled(True)
    for rewrite in (None, rewrite_rows, rewrite_both):
        ptrs, kv_indices = indptrs(kv_lens), first.clone()
        outs = torch.empty((3, *want[0][0].shape), dtype=torch.bfloat16)
        decode.calls = decode.plans = 0
        graph = torch.cuda.CUDAGraph()
        with capture(graph):
            for layer, out in enumerate(outs):
                if rewrite:
                    rewrite(ptrs[1], kv_indices, rows[layer])
                decode(q, ptrs, kv_indices, out=out)
        for _ in range(2):
            outs.fill_(math.nan)
            graph.replay()
            for layer, out in enumerate(outs):
                on = not (rewrite and layer)
                expected = want[on][layer if rewrite else 0]
                assert torch.equal(out, expected), f"layer {layer}: {rewrite}"
        calls = 1 if rewrite else 3
        assert (decode.calls, decode.plans) == (calls, 1), (rewrite, decode.calls)
    ptrs, kv_indices = indptrs(kv_lens), first.clone()
    graph = torch.cuda.CUDAGraph()
    with fast.planned(ptrs[1], kv_indices), capture(graph):
        decode(q, ptrs, kv_indices, out=outs[0])
    kv_indices.copy_(rows[1])
    graph.replay()
    assert torch.equal(outs[0], want[1][1]), "capture inside planned: stale rows"
    with torch.inference_mode():
        ptrs, kv_indices = indptrs(kv_lens), first.clone()
        decode.calls = 0
        with capture(torch.cuda.CUDAGraph()):
            decode(q, ptrs, kv_indices, out=outs[0])
        with fast.planned(ptrs[1], kv_indices):
            decode(q, ptrs, kv_indices, out=outs[0])
        assert decode.calls == 0, "tensors without a version took the fast kernel"


def check_graphs_in_turn(decode, replays=200):
    fast.set_enabled(True)
    graphs = []
    for batch in (63, 64, 65, 80, 96, 112, 128):
        kv_lens = torch.randint(1, 4000, (batch,)).tolist()
        q, kv_indices = random_inputs(kv_lens)
        inputs, ptrs = [q, -q, q.flip(0)], indptrs(kv_lens)
        want = [decode.eager(True, x, kv_lens, kv_indices) for x in inputs]
        qs, outs = [q.clone(), q.clone()], [torch.empty_like(want[0]) for _ in "ab"]
        graph = torch.cuda.CUDAGraph()
        decode.calls = decode.plans = 0
        with capture(graph):
            for x, out in zip(qs, outs):
                decode(x, ptrs, kv_indices, out=out)
        expected = (2, 1) if batch in (64, 80, 112) else (0, 0)
        assert (decode.calls, decode.plans) == expected, (batch, decode.calls)
        graphs.append((graph, qs, outs, inputs, want, ptrs, kv_indices))
    wrong = torch.zeros((), dtype=torch.int64)
    for pick in torch.randint(0, 3 * len(graphs), (replays,)).tolist():
        graph, qs, outs, inputs, want = graphs[pick // 3][:5]
        order = (pick % 3, (pick + 1) % 3)
        for x, i in zip(qs, order):
            x.copy_(inputs[i])
        graph.replay()
        for out, i in zip(outs, order):
            wrong += (out.view(torch.int16) != want[i].view(torch.int16)).sum()
    assert int(wrong) == 0, f"{int(wrong)} values differ over {replays} replays"
    aiter.logger.info("graphs in turn, %s replays: same bits as eager", replays)


def main():
    if get_gfx_runtime() != "gfx942":
        aiter.logger.info("skipped: gfx942 only")
        return
    torch.manual_seed(0)
    decode = Decode()
    launch, plan, was_on = fast.launch, fast.plan, fast.enabled()

    def counted_launch(*args):
        decode.calls += 1
        return launch(*args)

    def counted_plan(*args):
        decode.plans += 1
        return plan(*args)

    fast.launch, fast.plan = counted_launch, counted_plan
    try:
        check_first_use_in_capture(decode)
        with torch.cuda.stream(torch.cuda.Stream()):
            check_eager_default(decode)
            check_other_calls(decode)
            check_graph(decode)
            check_rewrite_between_calls(decode)
            check_graphs_in_turn(decode)
            check_routes_and_error(decode)
            check_empty_requests(decode)
            check_wrong_device(decode)
    finally:
        fast.launch, fast.plan = launch, plan
        fast.set_enabled(was_on)
    aiter.logger.info("gfx942 fast bf16 MLA decode: all checks pass")


if __name__ == "__main__":
    main()
