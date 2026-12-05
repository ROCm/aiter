# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Four ranks (TP4, gfx950): ``minimax_m3_index_split4_topk`` (fused four-GPU
scorer + top-16) against the ids ``sparse_pa_nvfp4_decode(index_score=...)``
selects from the one-GPU scorer's scores, bit for bit: eager (two inputs
alternating), graph replay, the MARKER buffer clean after calls, the gates.

``--perf``: us per layer, 8 layers of distinct caches, every request at the full
context, bound 1536 blocks: (a) one-GPU scorer + attention(index_score=),
(b) split4 scorer + attention(index_score=), (c) fused + attention(topk_idx).

    python3 op_tests/multigpu_tests/test_minimax_m3_index_split4_topk.py [--perf]
"""

import argparse
import os
import sys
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
from aiter.dist.utils import get_distributed_init_method, get_ip, get_open_port

set_start_method("spawn", force=True)

WORLD, S, TOPK, SM = 4, 8, 16, 128**-0.5


def _attn(pages_n, rows, device, seed):
    """An NVFP4 attention cache (one kv head, finite scales) and bf16 q."""
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    kv = torch.randint(0, 256, (pages_n, 18432), dtype=torch.uint8, device=device)
    for lo in (8192, 17408):
        kv[:, lo : lo + 1024] = torch.randint(
            0x28, 0x40, (pages_n, 1024), dtype=torch.uint8, device=device, generator=g
        )
    return kv, torch.randn(rows, 16, 128, device=device, generator=g).bfloat16()


def _attend(att, table, seq, ids, scores=None, max_seq=None, pins=(0, 0)):
    """The decode attention; with ``scores`` it selects into ``ids``."""
    from aiter.ops.flydsl import sparse_pa_nvfp4_decode

    kw = {}
    if scores is not None:
        kw = {
            "index_score": scores,
            "index_max_seq_len": max_seq,
            "init_blocks": pins[0],
            "local_blocks": pins[1],
        }
    kv, q = att
    sparse_pa_nvfp4_decode(q, kv, ids, table, seq, SM, None, query_len=S, **kw)


def _fused(pages, table, seq, iq_head, nb, ids, pins, min_reqs=1):
    from aiter.ops.flydsl import minimax_m3_index_split4_topk

    data, scale = T._views(pages)
    return minimax_m3_index_split4_topk(
        iq_head, data, scale, table, seq, S, 1, SM, nb, ids,
        init_blocks=pins[0], local_blocks=pins[1], min_reqs=min_reqs,
    )  # fmt: skip


def _new_ids(rows, device):
    return torch.full((1, rows, TOPK), -7, dtype=torch.int32, device=device)


def _expect(pages, table, seq, iq_head, nb, att, pins):
    """The attention's own selection from the one-GPU scorer's scores."""
    ids = _new_ids(iq_head.shape[0], iq_head.device)
    scores = T._reference(pages, table, seq, iq_head, S, nb)
    _attend(att, table, seq, ids, scores, int(seq.max()), pins)
    return ids


def _bad(ref, got):
    return int((ref != got).any(-1).sum())


def rank_main(rank, init_method, cases):
    torch.cuda.set_device(rank)
    init_distributed_environment(
        world_size=WORLD, rank=rank, distributed_init_method=init_method
    )
    ensure_model_parallel_initialized(WORLD, 1)
    tp = get_tp_group()
    dev = torch.device("cuda", rank)
    from aiter.ops.flydsl import minimax_m3_index_split4 as M

    report = []
    for batch, ctx, mb, pins, kind in cases:
        pages, table, seq, iq, nb = T._case(batch, S, ctx, 2000 + ctx % 997, dev, mb)
        if kind == "tied":
            pages[:, :8192] = 0  # every score equal: the exact path
        if batch > 3:
            seq[3] = 1000  # 8 live blocks, fewer than 16
        iq_b = (torch.randn_like(iq, dtype=torch.float32) * 3).to(iq.dtype)
        heads = [x[:, rank : rank + 1].contiguous() for x in (iq, iq_b)]
        rows = batch * S
        att = _attn(pages.shape[0], rows, dev, ctx)
        refs = [_expect(pages, table, seq, h, nb, att, pins) for h in heads]
        bad = 0
        # eager, the two inputs alternating (a missed MARKER reset shows)
        for i in range(4):
            ids = _new_ids(rows, dev)
            bad += not _fused(pages, table, seq, heads[i % 2], nb, ids, pins)
            torch.cuda.synchronize()
            bad += _bad(refs[i % 2], ids)
        # graph replay: shorter lengths and the other query on the second replay
        ids, q_g = _new_ids(rows, dev), heads[0].clone()
        gph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gph):
            bad += not _fused(pages, table, seq, q_g, nb, ids, pins)
        for i in range(2):
            if i:
                seq.copy_(torch.clamp(seq - 37, min=1))
                q_g.copy_(heads[1])
            gph.replay()
            torch.cuda.synchronize()
            bad += _bad(_expect(pages, table, seq, q_g, nb, att, pins), ids)
        del gph
        buf = M.buffers_for(rank, S, nb)
        mark = torch.as_tensor(
            M._DevicePointer(buf.mark_ptrs[rank], 128 * buf.width * 4), device=dev
        ).view(torch.int32)
        marker = int((mark != M.K.MARKER).sum())
        report.append((batch, f"{ctx}/{nb}/{kind}", pins, bad, marker))
        dist.barrier(group=tp.cpu_group)

    # gates on the last case's buffers: none of these launches
    pins = (0, 1)
    c0 = buf.calls()
    gate = 0
    for b, mr in ((8, None), (17, 1)):  # the default bound (16 requests), 136 rows
        p_, t_, s_, q_, nb_ = T._case(b, S, 5000, 30 + b, dev, mb=600)
        q_ = q_[:, rank : rank + 1].contiguous()
        gate += _fused(p_, t_, s_, q_, nb_, _new_ids(b * S, dev), pins, mr)
    torch.cuda.synchronize()
    gate += buf.calls() != c0
    # the default bound takes 16 requests
    p_, t_, s_, q_, nb_ = T._case(16, S, 5000, 40, dev, mb=600)
    q_ = q_[:, rank : rank + 1].contiguous()
    ids = _new_ids(16 * S, dev)
    gate += not _fused(p_, t_, s_, q_, nb_, ids, pins, None)
    torch.cuda.synchronize()
    gate += _bad(
        _expect(p_, t_, s_, q_, nb_, _attn(p_.shape[0], 16 * S, dev, 1), pins), ids
    )
    dist.barrier(group=tp.cpu_group)
    destroy_model_parallel()
    destroy_distributed_environment()
    return rank, report, int(gate)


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


def _perf_batch(rank, tp, dev, batch, ctx, L, nb=1536, pins=(0, 1)):
    from aiter.ops.flydsl import minimax_m3_index_score_work_map

    rows, layers = batch * S, []
    for k in range(L):
        pages, table, seq, iq, _ = T._case(batch, S, ctx, 7000 + 100 * k, dev, mb=nb)
        seq.fill_(ctx)
        q = iq[:, rank : rank + 1].contiguous()
        sc = torch.empty((1, rows, nb), device=dev)
        layers.append((pages, table, seq, q, _attn(pages.shape[0], rows, dev, k), sc))
    wm = minimax_m3_index_score_work_map(layers[0][2], nb, S, 1, nvfp4=True)
    ids = [_new_ids(rows, dev) for _ in range(L)]

    def arm(kind, attn=True):
        for k, (p, t, s, q, att, sc) in enumerate(layers):
            if kind == "fused":
                assert _fused(p, t, s, q, nb, ids[k], pins)
            else:
                one = kind == "1gpu"
                T._score(p, t, s, q, S, nb, sc, wm if one else None, split4=not one,
                         min_reqs=1)  # fmt: skip
            if attn:
                fused = kind == "fused"
                _attend(att, t, s, ids[k], None if fused else sc, ctx, pins)

    bad, first = 0, None
    for kind in ("1gpu", "split4", "fused"):
        arm(kind)
        torch.cuda.synchronize()
        got = [i.clone() for i in ids]
        first = first or got
        bad += sum(_bad(a, b) for a, b in zip(first, got))
    times = {}
    for name, kind, attn in (
        ("a_1gpu+attn", "1gpu", True),
        ("b_split4+attn", "split4", True),
        ("c_fused+attn", "fused", True),
        ("fused_alone", "fused", False),
    ):
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            arm(kind, attn)
        times[name] = round(min(_timed(g, tp), _timed(g, tp)) / L, 1)
    return bad, times


def perf_main(rank, init_method, reqs, ctx, L):
    torch.cuda.set_device(rank)
    init_distributed_environment(
        world_size=WORLD, rank=rank, distributed_init_method=init_method
    )
    ensure_model_parallel_initialized(WORLD, 1)
    tp, dev = get_tp_group(), torch.device("cuda", rank)
    res = []
    for batch in reqs:
        res.append((batch, *_perf_batch(rank, tp, dev, batch, ctx, L)))
        torch.cuda.empty_cache()
    dist.barrier(group=tp.cpu_group)
    destroy_model_parallel()
    destroy_distributed_environment()
    return rank, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--perf", action="store_true")
    ap.add_argument("--reqs", default="4,8,16")
    args = ap.parse_args()
    if torch.cuda.device_count() < WORLD:
        print(f"skip: needs {WORLD} GPUs")
        return
    from aiter.jit.utils.chip_info import get_gfx_runtime

    if get_gfx_runtime() != "gfx950":
        print("skip: gfx950 only")
        return
    cases = [  # (requests, context, score bound, (init, local) pins, kind)
        (16, 142000, 1536, (0, 1), "random"),
        (16, 3000, 600, (1, 2), "random"),  # short, ragged, rows < 16 live blocks
        (4, 300000, 2400, (0, 1), "random"),  # > 1792 live blocks: window loop
        (16, 20000, 600, (0, 1), "tied"),
    ]
    ok = True
    init = get_distributed_init_method(get_ip(), get_open_port())
    with Pool(WORLD) as pool:
        out = pool.starmap(rank_main, [(r, init, cases) for r in range(WORLD)])
    for rank, report, gate in sorted(out):
        for batch, ctx, pins, bad, marker in report:
            print(f"rank {rank} B={batch} ctx={ctx} pins={pins} ids_bad={bad} "
                  f"marker_left={marker}")  # fmt: skip
            ok &= bad == 0 and marker == 0
        print(f"rank {rank} gates_bad={gate}")
        ok &= gate == 0
    if args.perf:
        reqs = [int(x) for x in args.reqs.split(",")]
        init = get_distributed_init_method(get_ip(), get_open_port())
        with Pool(WORLD) as pool:
            out = pool.starmap(
                perf_main, [(r, init, reqs, 142000, 8) for r in range(WORLD)]
            )
        print("perf: 142K, bound 1536, S=8, 8 cold layers, us per layer")
        for rank, res in sorted(out):
            for batch, bad, times in res:
                print(f"rank {rank} B={batch} ids_bad={bad} {times}")
                ok &= bad == 0
    assert ok, "fused split4 top-16 differs from the attention's selection"
    print("PASS")


if __name__ == "__main__":
    main()
