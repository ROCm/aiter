# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Four ranks (TP4, gfx950): the fused four-GPU scorer + top-16
(``aiter.ops.flydsl.minimax_m3_index_split4_topk``) against what the decode
attention selects itself from the one-GPU scorer's scores
(``sparse_pa_nvfp4_decode(index_score=...)``): the ids bit for bit, and the
attention output on the fused ids bit for bit equal to the selecting attention's.
Eager, repeated (two inputs alternating: the MARKER reset), in replayed CUDA
graphs with changed lengths and queries, across the int32 call-epoch wrap, on
two streams and two host threads; plus the gates (rows, request and score
bounds, kill switch, capture without buffers / without the top-16 buffer).

``--perf``: per layer over 8 layers of distinct caches (cold, one CUDA graph a
arm), every request at the full context, score bound 1536 blocks, S = 8:
(a) one-GPU scorer + attention(index_score=), (b) split4 scorer +
attention(index_score=), (c) fused split4 top-16 + attention(topk_idx), and the
indexers alone.

    python3 op_tests/multigpu_tests/test_minimax_m3_index_split4_topk.py [--perf]
"""

import argparse
import os
import sys
import threading
from multiprocessing import Pool, set_start_method

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_minimax_m3_index_split4 as T

from aiter.dist.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    ensure_model_parallel_initialized,
    get_tp_group,
    init_distributed_environment,
)
from aiter.dist.utils import (
    get_distributed_init_method,
    get_ip,
    get_open_port,
)

set_start_method("spawn", force=True)

WORLD = 4
BLK = 128
S = 8
TOPK = 16
SM = 128**-0.5
ATT_PAGE = 2 * 9216  # one kv head: K [8192 B data | 1024 B scales], then V


def _attn_inputs(pages_n, rows, device, seed):
    """A NVFP4 attention cache (random codes, finite e4m3 scales) and bf16 q."""
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    kv = torch.randint(
        0, 256, (pages_n, ATT_PAGE), dtype=torch.uint8, device=device, generator=g
    )
    for lo in (8192, 9216 + 8192):
        kv[:, lo : lo + 1024] = torch.randint(
            0x28, 0x40, (pages_n, 1024), dtype=torch.uint8, device=device, generator=g
        )
    q = torch.randn(rows, 16, 128, device=device, generator=g).bfloat16()
    return kv, q


def _attend(att, table, seq, ids, scores=None, max_seq=None, pins=(0, 0), splits=4):
    """The decode attention: selecting from ``scores`` into ``ids`` when given,
    else reading ``ids``."""
    from aiter.ops.flydsl import sparse_pa_nvfp4_decode

    kv, q = att
    out = torch.empty_like(q)
    kw = {}
    if scores is not None:
        kw = {
            "index_score": scores,
            "index_max_seq_len": max_seq,
            "init_blocks": pins[0],
            "local_blocks": pins[1],
        }
    sparse_pa_nvfp4_decode(
        q, kv, ids, table, seq, SM, out, query_len=S, splits=splits, **kw
    )
    return out


def _fused(pages, table, seq, iq_head, nb, ids, pins, min_reqs=1):
    from aiter.ops.flydsl import minimax_m3_index_split4_topk

    data, scale = T._views(pages)
    return minimax_m3_index_split4_topk(
        iq_head,
        data,
        scale,
        table,
        seq,
        S,
        1,
        SM,
        nb,
        ids,
        init_blocks=pins[0],
        local_blocks=pins[1],
        min_reqs=min_reqs,
    )


def _expect(pages, table, seq, iq_head, nb, att, max_seq, pins):
    """The consumer's ids: the one-GPU scorer, then the attention selecting from
    its scores (it stores the ids it selects); and the attention's output on
    those ids, read from ``topk_idx`` as the fused route's caller does. (The
    output of the selecting launch itself is not the reference: on one GPU of
    the test node it differed from the ids path's in some calls, with the same
    ids, both before and after this change.)"""
    scores = T._reference(pages, table, seq, iq_head, S, nb)
    ids = torch.full((1, iq_head.shape[0], TOPK), -7, dtype=torch.int32)
    ids = ids.to(iq_head.device)
    _attend(att, table, seq, ids, scores, max_seq, pins)
    out = _attend(att, table, seq, ids.clone())
    return ids, out


def _bad_ids(ref, got):
    """Rows whose 16 ids differ."""
    return int((ref[0] != got[0, : ref.shape[1]]).any(1).sum())


def _marker_bad(M, buf):
    """Words of the top-16 receive buffer not MARKER between calls."""
    return int((buf.mark != M.K.MARKER).sum())


def rank_main(rank, init_method, cases):
    torch.cuda.set_device(rank)
    init_distributed_environment(
        world_size=WORLD, rank=rank, distributed_init_method=init_method
    )
    ensure_model_parallel_initialized(WORLD, 1)
    tp = get_tp_group()
    device = torch.device("cuda", rank)
    from aiter.ops.flydsl import minimax_m3_index_split4 as M

    report = []
    for batch, ctx, mb, pins, kind in cases:
        seed = 2000 + batch * 10 + ctx % 997
        pages, table, seq, iq, nb = T._case(batch, S, ctx, seed, device, mb)
        if kind == "tied":
            pages[:, :8192] = 0  # every K zero: every score ties, the exact path
        if batch > 3:
            seq[3] = 1000  # 8 live blocks: fewer than 16
        iq_b = (torch.randn_like(iq, dtype=torch.float32) * 3).to(iq.dtype)
        heads = [x[:, rank : rank + 1].contiguous() for x in (iq, iq_b)]
        rows = batch * S
        att = _attn_inputs(pages.shape[0], rows, device, seed + 1)
        max_seq = int(seq.max())
        refs = [_expect(pages, table, seq, h, nb, att, max_seq, pins) for h in heads]
        torch.cuda.synchronize()
        dist.barrier(group=tp.cpu_group)
        buf = M.buffers_for(rank, S, nb)
        fresh = buf is None or buf.mark is False
        c0 = buf.calls() if buf is not None else 0
        ids_bad = out_bad = took_bad = 0
        # eager, repeated, the two inputs alternating (a missed MARKER reset lets a
        # selector read the other input's scores)
        for i in range(4):
            ids = torch.full((1, rows, TOPK), -7, dtype=torch.int32, device=device)
            took = _fused(pages, table, seq, heads[i % 2], nb, ids, pins)
            torch.cuda.synchronize()
            took_bad += not took
            ref_ids, ref_out = refs[i % 2]
            ids_bad += _bad_ids(ref_ids, ids)
            out_bad += not torch.equal(_attend(att, table, seq, ids), ref_out)
        buf = M.buffers_for(rank, S, nb)
        warm = 0
        if fresh:
            warm = M.topk_warm_up_calls(S)
            if c0 == 0:  # the scorer buffers came with this case: their warm-up
                warm += 2
        route_bad = int(buf.calls() != c0 + warm + 4)
        mark_bad = _marker_bad(M, buf)
        # graph replay: lengths shrink and the query changes between replays
        ids_g = torch.full((1, rows, TOPK), -7, dtype=torch.int32, device=device)
        q_g = heads[0].clone()
        gph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gph):
            took = _fused(pages, table, seq, q_g, nb, ids_g, pins)
        took_bad += not took
        graph_bad = 0
        for i in range(3):
            if i:
                seq.copy_(torch.clamp(seq - 37 * i, min=1))
                q_g.copy_(heads[i % 2])
            c1 = buf.calls()
            gph.replay()
            torch.cuda.synchronize()
            route_bad += buf.calls() != c1 + 1
            ref_ids, ref_out = _expect(pages, table, seq, q_g, nb, att, max_seq, pins)
            graph_bad += _bad_ids(ref_ids, ids_g)
            out_bad += not torch.equal(_attend(att, table, seq, ids_g), ref_out)
        mark_bad += _marker_bad(M, buf)
        del gph
        report.append(
            (
                batch,
                f"{ctx}/{nb}/{kind}",
                pins,
                took_bad,
                ids_bad,
                graph_bad,
                out_bad,
                route_bad,
                mark_bad,
            )
        )
        dist.barrier(group=tp.cpu_group)

    extra = {}
    # inputs for the checks below: 16 requests, 50K, bound 600
    pages, table, seq, iq, nb = T._case(16, S, 50000, 21, device, mb=600)
    q_h = iq[:, rank : rank + 1].contiguous()
    att = _attn_inputs(pages.shape[0], 16 * S, device, 22)
    pins = (0, 1)
    ref_ids, _ = _expect(pages, table, seq, q_h, nb, att, int(seq.max()), pins)
    torch.cuda.synchronize()
    dist.barrier(group=tp.cpu_group)

    def new_ids(rows=16 * S):
        return torch.full((1, rows, TOPK), -7, dtype=torch.int32, device=device)

    # two streams, back to back, no host sync
    first = _fused(pages, table, seq, q_h, nb, new_ids(), pins)  # makes the buffers
    torch.cuda.synchronize()
    buf = M.buffers_for(rank, S, nb)
    c0 = buf.calls()
    outs = [new_ids(), new_ids()]
    for st, o in zip([torch.cuda.Stream(device), torch.cuda.Stream(device)], outs):
        with torch.cuda.stream(st):
            _fused(pages, table, seq, q_h, nb, o, pins)
    torch.cuda.synchronize()
    extra["first_not_taken"] = int(not first)
    extra["streams_mismatch"] = sum(_bad_ids(ref_ids, o) for o in outs)
    extra["streams_route_bad"] = int(buf.calls() != c0 + 2)
    # the int32 call epoch across its wrap
    dist.barrier(group=tp.cpu_group)
    buf.set_epoch(2**31 - 3)
    torch.cuda.synchronize()
    dist.barrier(group=tp.cpu_group)
    wrap_bad = 0
    for _ in range(5):
        o = new_ids()
        _fused(pages, table, seq, q_h, nb, o, pins)
        torch.cuda.synchronize()
        wrap_bad += _bad_ids(ref_ids, o)
    extra["wrap_mismatch"] = wrap_bad
    extra["wrap_route_bad"] = int(buf.calls() != -(2**31) + 2)
    # two host threads on their own streams (the host lock)
    nper = 4
    touts = [[new_ids() for _ in range(nper)] for _ in range(2)]
    torch.cuda.synchronize()
    dist.barrier(group=tp.cpu_group)
    c0 = buf.calls()

    def caller(k):
        torch.cuda.set_device(device)
        st = torch.cuda.Stream(device)
        with torch.cuda.stream(st):
            for o in touts[k]:
                _fused(pages, table, seq, q_h, nb, o, pins)
        st.synchronize()

    threads = [threading.Thread(target=caller, args=(k,)) for k in range(2)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    torch.cuda.synchronize()
    extra["threads_mismatch"] = sum(_bad_ids(ref_ids, o) for ts in touts for o in ts)
    extra["threads_route_bad"] = int(buf.calls() != c0 + 2 * nper)
    extra["marker_bad"] = _marker_bad(M, buf)
    # the gates: none of these launches
    dist.barrier(group=tp.cpu_group)
    c0 = buf.calls()
    gate_bad = 0
    p17, t17, s17, q17, nb17 = T._case(17, S, 5000, 23, device, mb=600)
    q17 = q17[:, rank : rank + 1].contiguous()
    gate_bad += _fused(p17, t17, s17, q17, nb17, new_ids(17 * S), pins)  # 136 rows
    p8, t8, s8, q8, nb8 = T._case(8, S, 5000, 24, device, mb=600)
    q8 = q8[:, rank : rank + 1].contiguous()
    # the default bound, TK_MAX_ROWS // S = 16 requests
    gate_bad += _fused(p8, t8, s8, q8, nb8, new_ids(8 * S), pins, None)
    os.environ["AITER_MINIMAX_M3_INDEX_SPLIT4"] = "0"
    gate_bad += _fused(pages, table, seq, q_h, nb, new_ids(), pins)
    del os.environ["AITER_MINIMAX_M3_INDEX_SPLIT4"]
    t400 = table[:, :400].contiguous()
    s400 = torch.clamp(seq, max=400 * BLK)
    gate_bad += _fused(pages, t400, s400, q_h, 400, new_ids(), pins)  # bound < 512
    torch.cuda.synchronize()
    gate_bad += buf.calls() != c0
    for bad in (
        {"min_reqs": 0},
        {"min_reqs": True},
        {"ids": new_ids()[:, :, :8]},
        {"ids": new_ids().to(torch.int64)},
        {"pins": (-1, 0)},
    ):
        try:
            _fused(
                pages,
                table,
                seq,
                q_h,
                nb,
                bad.get("ids", new_ids()),
                bad.get("pins", pins),
                bad.get("min_reqs", 1),
            )
            gate_bad += 1
        except ValueError:
            pass
    extra["gate_bad"] = int(gate_bad)
    # the default bound takes 16 requests
    o = new_ids()
    default_bad = int(not _fused(pages, table, seq, q_h, nb, o, pins, None))
    torch.cuda.synchronize()
    default_bad += _bad_ids(ref_ids, o)
    extra["default_min_reqs_bad"] = default_bad
    # fused and unfused calls interleaved on one buffer set (shared counter, flags
    # and index-q mailbox)
    ref_sc = T._reference(pages, table, seq, q_h, S, nb)
    live = T._live(seq, S, nb)
    torch.cuda.synchronize()
    dist.barrier(group=tp.cpu_group)
    c0 = buf.calls()
    mixed_bad = 0
    for i in range(6):
        if i % 3 == 1:
            o = torch.full_like(ref_sc, float("nan"))
            T._score(pages, table, seq, q_h, S, nb, o, min_reqs=1)
            torch.cuda.synchronize()
            mixed_bad += T._mismatch(ref_sc, o, live)
        else:
            o = new_ids()
            mixed_bad += not _fused(pages, table, seq, q_h, nb, o, pins)
            torch.cuda.synchronize()
            mixed_bad += _bad_ids(ref_ids, o)
    mixed_bad += buf.calls() != c0 + 6
    mixed_bad += _marker_bad(M, buf)
    extra["mixed_bad"] = int(mixed_bad)
    # a fused setup that fails after its launches (injected on every rank) retires
    # the shape class's buffer set: the fused call declines, the unfused route
    # falls back to the one-GPU scorer, and a graph captured on the set before
    # still replays on the retained buffers
    mb_f = 900
    wide = torch.zeros((table.shape[0], mb_f), dtype=torch.int32, device=device)
    wide[:, : table.shape[1]] = table
    ref_f = T._reference(pages, wide, seq, q_h, S, mb_f)
    live_f = T._live(seq, S, mb_f)
    o_g = torch.full_like(ref_f, float("nan"))
    T._score(pages, wide, seq, q_h, S, mb_f, o_g, min_reqs=1)  # makes the set
    torch.cuda.synchronize()
    b_f = M.buffers_for(rank, S, mb_f)
    gph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gph):
        T._score(pages, wide, seq, q_h, S, mb_f, o_g, min_reqs=1)
    dist.barrier(group=tp.cpu_group)
    M._TEST_FAIL_TOPK_WARM_UP = True
    retire_bad = int(bool(_fused(pages, wide, seq, q_h, mb_f, new_ids(), pins)))
    M._TEST_FAIL_TOPK_WARM_UP = False
    retire_bad += M.buffers_for(rank, S, mb_f) is not None
    retire_bad += not (b_f.retired and b_f.mark is None and b_f in M._RETIRED)
    c_f = b_f.calls()
    o = torch.full_like(ref_f, float("nan"))
    T._score(pages, wide, seq, q_h, S, mb_f, o, min_reqs=1)  # the one-GPU scorer
    torch.cuda.synchronize()
    retire_bad += T._mismatch(ref_f, o, live_f)
    retire_bad += b_f.calls() != c_f
    retire_bad += bool(_fused(pages, wide, seq, q_h, mb_f, new_ids(), pins))
    o_g.fill_(float("nan"))
    dist.barrier(group=tp.cpu_group)
    gph.replay()
    torch.cuda.synchronize()
    retire_bad += T._mismatch(ref_f, o_g, live_f)
    retire_bad += b_f.calls() != c_f + 1
    del gph
    extra["retire_bad"] = int(retire_bad)
    # a capture whose shape class has the scorer's buffers but no top-16 buffer yet,
    # and one without any buffers, both decline (False) and launch nothing
    capture_bad = 0
    for mb_new, make_scorer_buffers in ((700, True), (800, False)):
        wide = torch.zeros((table.shape[0], mb_new), dtype=torch.int32, device=device)
        wide[:, : table.shape[1]] = table
        if make_scorer_buffers:
            o = torch.full((1, 16 * S, mb_new), float("nan"), device=device)
            T._score(pages, wide, seq, q_h, S, mb_new, o, min_reqs=1)
        torch.cuda.synchronize()
        dist.barrier(group=tp.cpu_group)
        b = M.buffers_for(rank, S, mb_new)
        capture_bad += (b is not None) != make_scorer_buffers
        calls_before = sum(x.calls() for x in M._BUFFERS.values() if x)
        ids_c = new_ids()
        gph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gph):
            ids_c.fill_(-5)  # the graph is not empty
            took = _fused(pages, wide, seq, q_h, mb_new, ids_c, pins)
        capture_bad += bool(took)
        gph.replay()
        torch.cuda.synchronize()
        del gph
        b = M.buffers_for(rank, S, mb_new)
        capture_bad += (b is not None) != make_scorer_buffers
        capture_bad += b is not None and b.mark is not False
        capture_bad += calls_before != sum(x.calls() for x in M._BUFFERS.values() if x)
        # an eager call then makes the top-16 buffer and takes the route
        if make_scorer_buffers:
            ids_e = new_ids()
            capture_bad += not _fused(pages, wide, seq, q_h, mb_new, ids_e, pins)
            torch.cuda.synchronize()
            capture_bad += _bad_ids(ref_ids, ids_e)
    extra["capture_bad"] = int(capture_bad)
    dist.barrier(group=tp.cpu_group)
    destroy_model_parallel()
    destroy_distributed_environment()
    return rank, report, extra


# ---------------------------------------------------------------------------
# --perf
# ---------------------------------------------------------------------------
PERF_MB = 1536  # score bound: a 196K model length in blocks, as a server passes
PERF_PINS = (0, 1)


def _timed(g, tp, iters=50):
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()
    dist.barrier(group=tp.cpu_group)
    a, b = torch.cuda.Event(True), torch.cuda.Event(True)
    a.record()
    for _ in range(iters):
        g.replay()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) * 1000 / iters


def _perf_batch(rank, tp, dev, batch, ctx, L):
    """One request count of ``--perf``: (ids mismatches, us per layer per arm)."""
    from aiter.ops.flydsl import minimax_m3_index_score_work_map

    rows = batch * S
    layers = []
    for layer in range(L):
        pages, table, seq, iq, nb = T._case(
            batch, S, ctx, 7000 + 100 * layer + batch, dev, mb=PERF_MB
        )
        seq.fill_(ctx)
        att = _attn_inputs(pages.shape[0], rows, dev, 9000 + layer)
        layers.append((pages, table, seq, iq[:, rank : rank + 1].contiguous(), att))
    nb = PERF_MB
    wm = minimax_m3_index_score_work_map(layers[0][2], nb, S, 1, nvfp4=True)
    sc = [torch.empty((1, rows, nb), device=dev) for _ in range(L)]
    ids = [
        torch.full((1, rows, TOPK), -7, dtype=torch.int32, device=dev) for _ in range(L)
    ]
    outs = [torch.empty_like(x[4][1]) for x in layers]

    def attend(layer, k, use_scores):
        from aiter.ops.flydsl import sparse_pa_nvfp4_decode

        _, table, seq, _, (kv, q) = layer
        kw = {}
        if use_scores:
            kw = {
                "index_score": sc[k],
                "index_max_seq_len": ctx,
                "init_blocks": PERF_PINS[0],
                "local_blocks": PERF_PINS[1],
            }
        sparse_pa_nvfp4_decode(
            q, kv, ids[k], table, seq, SM, outs[k], query_len=S, **kw
        )

    def arm_one_gpu(attn=True):
        for k, x in enumerate(layers):
            T._score(x[0], x[1], x[2], x[3], S, nb, sc[k], wm, split4=False)
            if attn:
                attend(x, k, True)

    def arm_split4(attn=True):
        for k, x in enumerate(layers):
            T._score(x[0], x[1], x[2], x[3], S, nb, sc[k], min_reqs=1)
            if attn:
                attend(x, k, True)

    def arm_fused(attn=True):
        for k, x in enumerate(layers):
            took = _fused(x[0], x[1], x[2], x[3], nb, ids[k], PERF_PINS)
            assert took
            if attn:
                attend(x, k, False)

    # eager first (buffers, compiles, workspaces), checking the three agree
    bad = 0
    arm_one_gpu()
    torch.cuda.synchronize()
    ids_a = [i.clone() for i in ids]
    arm_split4()
    torch.cuda.synchronize()
    bad += sum(_bad_ids(a, b) for a, b in zip(ids_a, ids))
    arm_fused()
    torch.cuda.synchronize()
    bad += sum(_bad_ids(a, b) for a, b in zip(ids_a, ids))
    arms = (
        ("a_1gpu+attn", lambda: arm_one_gpu(True)),
        ("b_split4+attn", lambda: arm_split4(True)),
        ("c_fused+attn", lambda: arm_fused(True)),
        ("1gpu_scorer", lambda: arm_one_gpu(False)),
        ("split4_scorer", lambda: arm_split4(False)),
        ("fused_top16", lambda: arm_fused(False)),
    )
    graphs = []
    for name, fn in arms:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        graphs.append((name, g))
    times = {name: _timed(g, tp) / L for name, g in graphs}
    # a second pass, best of two (the first arms warm the clocks)
    for name, g in graphs:
        times[name] = min(times[name], _timed(g, tp) / L)
    return bad, {k: round(v, 1) for k, v in times.items()}


def perf_main(rank, init_method, reqs, ctx, L):
    torch.cuda.set_device(rank)
    init_distributed_environment(
        world_size=WORLD, rank=rank, distributed_init_method=init_method
    )
    ensure_model_parallel_initialized(WORLD, 1)
    tp = get_tp_group()
    dev = torch.device("cuda", rank)
    res = []
    for batch in reqs:
        bad, times = _perf_batch(rank, tp, dev, batch, ctx, L)
        res.append((batch, bad, times))
        torch.cuda.empty_cache()
    dist.barrier(group=tp.cpu_group)
    destroy_model_parallel()
    destroy_distributed_environment()
    return rank, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--perf", action="store_true")
    ap.add_argument("--perf-only", action="store_true")
    ap.add_argument("--reqs", default="4,8,16")
    ap.add_argument("--ctx", type=int, default=142000)
    ap.add_argument("--layers", type=int, default=8)
    args = ap.parse_args()
    if torch.cuda.device_count() < WORLD:
        print(f"skip: needs {WORLD} GPUs")
        return
    from aiter.jit.utils.chip_info import get_gfx_runtime

    if get_gfx_runtime() != "gfx950":
        print("skip: gfx950 only")
        return
    ok = True
    if not args.perf_only:
        cases = [
            # (requests, context, score bound or None, (init, local) pins, kind)
            (8, 142000, 1536, (0, 1), "random"),
            (16, 142000, 1536, (0, 0), "random"),
            (16, 64000, 1536, (1, 2), "random"),
            (16, 3000, 1536, (0, 1), "random"),  # short contexts, a long bound
            (8, 3000, 600, (0, 0), "random"),
            (1, 142000, 1536, (0, 1), "random"),
            (4, 300000, 2400, (0, 1), "random"),  # > 1792 live blocks: window loop
            (16, 20000, 600, (0, 1), "tied"),  # every score equal: the exact path
        ]
        init_method = get_distributed_init_method(get_ip(), get_open_port())
        with Pool(WORLD) as pool:
            results = pool.starmap(
                rank_main, [(r, init_method, cases) for r in range(WORLD)]
            )
        for rank, report, extra in sorted(results):
            for row in report:
                batch, ctx, pins, took, ids, graph, out, route, mark = row
                print(
                    f"rank {rank} B={batch} S={S} ctx={ctx} pins={pins} "
                    f"not_taken={took} ids_mismatch={ids} graph_mismatch={graph} "
                    f"attn_out_mismatch={out} route_mismatch={route} "
                    f"marker_left={mark}"
                )
                ok &= not any((took, ids, graph, out, route, mark))
            print(f"rank {rank} {extra}")
            ok &= not any(extra.values())
    if args.perf or args.perf_only:
        reqs = [int(x) for x in args.reqs.split(",")]
        init_method = get_distributed_init_method(get_ip(), get_open_port())
        with Pool(WORLD) as pool:
            out = pool.starmap(
                perf_main,
                [(r, init_method, reqs, args.ctx, args.layers) for r in range(WORLD)],
            )
        print(
            f"perf: ctx {args.ctx}, bound {PERF_MB} blocks, S={S}, pins {PERF_PINS}, "
            f"{args.layers} layers of distinct caches, us per layer (graph replay)"
        )
        for r, res in sorted(out):
            for batch, bad, times in res:
                print(f"rank {r} B={batch} ids_mismatch={bad} {times}")
                ok &= bad == 0
    assert ok, "fused split4 top-16 differs from the attention's selection"
    print("PASS")


if __name__ == "__main__":
    main()
