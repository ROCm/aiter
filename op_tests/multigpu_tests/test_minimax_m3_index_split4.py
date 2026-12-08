# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Four ranks (TP4, gfx950): ``minimax_m3_index_score_nvfp4_flydsl`` on the four-GPU
route (``aiter.ops.flydsl.minimax_m3_index_split4``) against the one-GPU scorer,
bit for bit on every live block, eager and in a replayed CUDA graph; plus the
route's gates (kill switch, request bound, capture without buffers). The fused
top-16 (``minimax_m3_index_split4_topk``): its ids bit for bit those
``sparse_pa_nvfp4_decode(index_score=...)`` selects from the one-GPU scores
(eager, graph replay, MARKER buffer clean, gates); ``--perf`` also times one-GPU
or split4 scorer + attention(index_score=) against fused + attention(topk_idx).

    python3 op_tests/multigpu_tests/test_minimax_m3_index_split4.py [--perf]
"""

import argparse
from multiprocessing import Pool, set_start_method

import torch
import torch.distributed as dist

from aiter.dist.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    ensure_model_parallel_initialized,
    get_tp_group,
    init_distributed_environment,
)
from aiter.dist.utils import get_distributed_init_method, get_ip, get_open_port

set_start_method("spawn", force=True)

WORLD = 4
BLK = 128
PAGE = 9216  # NVFP4 index page: 128 x 64 B e2m1 codes, then 128 x 8 B e4m3 scales
WARM = 4  # calls of a buffer setup: both push variants, both fused pin variants


def _views(pages):
    off = pages.storage_offset()
    n, st = pages.shape[0], pages.stride(0)
    data = pages.as_strided((n, BLK, 64), (st, 64, 1), off)
    scale = pages.as_strided((n, BLK, 8), (st, 8, 1), off + 8192)
    return data, scale


# e4m3 scale bytes of the edge case: zero, every subnormal, the largest finite
# (0x7E = 448: e2m1 6 x 448 saturates to 448 in the e4m3 table), and normal ones
EDGE_SCALES = [0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x7E, 0x38, 0x30, 0x40]


def _case(batch, S, ctx, seed, device, mb=None, edge=False, longer=None):
    """The same inputs on every rank (one generator seed): pages, table, lengths
    and every rank's index-q rows; this rank takes head ``rank``. ``mb``: a score
    bound (block-table width) wider than the context; ``edge``: scale bytes from
    EDGE_SCALES; ``longer`` (0 / 1): every request ``ctx - longer * BLK`` tokens
    but the first, ``ctx`` (a per-rank run count, rank 0 one more with 1)."""
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    blocks = -(-ctx // BLK)
    nb = max(blocks, mb or 0)
    pages_n = batch * blocks + 3
    pages = torch.randint(
        0, 256, (pages_n, PAGE), dtype=torch.uint8, device=device, generator=g
    )
    # non-negative finite e4m3 group scales
    if edge:
        pick = torch.randint(
            0, len(EDGE_SCALES), (pages_n, 1024), device=device, generator=g
        )
        pages[:, 8192:] = torch.tensor(EDGE_SCALES, dtype=torch.uint8, device=device)[
            pick
        ]
    else:
        pages[:, 8192:] = torch.randint(
            0x28, 0x40, (pages_n, 1024), dtype=torch.uint8, device=device, generator=g
        )
    used = torch.randperm(pages_n, device=device, generator=g)[: batch * blocks]
    table = torch.zeros((batch, nb), dtype=torch.int32, device=device)
    table[:, :blocks] = used.to(torch.int32).view(batch, blocks)
    # ragged lengths, including requests shorter than the draft and one block
    lens = torch.randint(1, ctx + 1, (batch,), device=device, generator=g)
    lens[0] = ctx
    if batch > 2:
        lens[1] = 1
        lens[2] = min(BLK * 64 + 3, ctx)  # a chunk edge
    if longer is not None:
        lens.fill_(ctx - longer * BLK)
        lens[0] = ctx
    seq = lens.to(torch.int32)
    iq = (torch.randn(batch * S, WORLD, 128, device=device, generator=g) * 2).to(
        torch.float8_e4m3fn
    )
    return pages, table, seq, iq, nb


def _live(seq, S, width):
    rows = seq.numel() * S
    r = torch.arange(rows, device=seq.device)
    vis = seq.repeat_interleave(S) - S + r % S + 1
    nlive = (vis.clamp(min=0) + BLK - 1) // BLK
    return torch.arange(width, device=seq.device)[None, :] < nlive[:, None]


def _score(
    pages, table, seq, iq_head, S, nb, out, work_map=None, split4=True, min_reqs=None
):
    from aiter.ops.flydsl import minimax_m3_index_score_nvfp4_flydsl

    data, scale = _views(pages)
    return minimax_m3_index_score_nvfp4_flydsl(
        iq_head,
        data,
        scale,
        table,
        seq,
        S,
        1,
        128**-0.5,
        nb,
        out=out,
        work_map=work_map,
        split4=split4,
        split4_min_reqs=min_reqs,
    )


def _reference(pages, table, seq, iq_head, S, nb):
    """The one-GPU scorer (``split4`` off: the default)."""
    out = torch.full((1, iq_head.shape[0], nb), float("nan"), device=iq_head.device)
    _score(pages, table, seq, iq_head, S, nb, out, split4=False)
    return out


def _mismatch(ref, got, live):
    a = ref[0].view(torch.int32)[live]
    b = got[0].view(torch.int32)[live]
    return int((a != b).sum())


def _calls(M, rank, S, nb):
    """Calls made on the split4 buffers of this shape class (0 without them)."""
    buf = M.buffers_for(rank, S, nb)
    return buf.calls() if buf else 0


def rank_main(rank, init_method, cases, perf):
    torch.cuda.set_device(rank)
    init_distributed_environment(
        world_size=WORLD, rank=rank, distributed_init_method=init_method
    )
    ensure_model_parallel_initialized(WORLD, 1)
    tp = get_tp_group()
    device = torch.device("cuda", rank)
    from aiter.ops.flydsl import minimax_m3_index_split4 as M

    report = []
    for batch, S, ctx, mb, edge, *longer in cases:
        longer = longer[0] if longer else None
        pages, table, seq, iq, nb = _case(
            batch, S, ctx, 1000 + batch * 10 + S, device, mb, edge, longer
        )
        iq_head = iq[:, rank : rank + 1].contiguous()
        ref = _reference(pages, table, seq, iq_head, S, nb)
        live = _live(seq, S, nb)
        takes = M.split4_takes(batch, S, 1, True, nb)
        step = 1 if takes else 0  # split4 calls each scorer call must make
        route_bad = 0
        # eager (makes the buffers on the first call of a shape class)
        c0 = _calls(M, rank, S, nb)
        warm = WARM if takes and M.buffers_for(rank, S, nb) is None else 0
        out = torch.full_like(ref, float("nan"))
        _score(pages, table, seq, iq_head, S, nb, out)
        torch.cuda.synchronize()
        eager_bad = _mismatch(ref, out, live)
        route_bad += _calls(M, rank, S, nb) != c0 + warm + step
        c0 += warm
        # the feature-contiguous score layout (alloc_score's other layout)
        feat = torch.full((nb, batch * S, 1), float("nan"), device=device)
        feat = feat.permute(2, 1, 0)
        _score(pages, table, seq, iq_head, S, nb, feat)
        torch.cuda.synchronize()
        eager_bad += _mismatch(ref, feat, live)
        route_bad += _calls(M, rank, S, nb) != c0 + 2 * step
        # the default (no opt-in) never takes the route
        _reference(pages, table, seq, iq_head, S, nb)
        torch.cuda.synchronize()
        route_bad += _calls(M, rank, S, nb) != c0 + 2 * step
        # graph replay, the lengths changed between replays (shorter, same table)
        out_g = torch.full_like(ref, float("nan"))
        gph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gph):
            _score(pages, table, seq, iq_head, S, nb, out_g)
        graph_bad = 0
        for i in range(3):
            if i:
                seq.copy_(torch.clamp(seq - 37 * i, min=1))
            c0 = _calls(M, rank, S, nb)
            gph.replay()
            torch.cuda.synchronize()
            route_bad += _calls(M, rank, S, nb) != c0 + step
            ref_s = _reference(pages, table, seq, iq_head, S, nb)
            graph_bad += _mismatch(ref_s, out_g, _live(seq, S, nb))
        us = None
        if perf:
            from aiter.test_common import run_perftest

            dist.barrier(group=tp.cpu_group)
            _, us = run_perftest(gph.replay)
            # the one-GPU scorer on the same inputs (the base), captured with the
            # route off; the work map is built outside the capture, as a caller does
            from aiter.ops.flydsl import minimax_m3_index_score_work_map

            wm = minimax_m3_index_score_work_map(seq, nb, S, 1, nvfp4=True)
            out_b = torch.full_like(ref, float("nan"))
            _score(pages, table, seq, iq_head, S, nb, out_b, wm, split4=False)
            torch.cuda.synchronize()
            base = torch.cuda.CUDAGraph()
            with torch.cuda.graph(base):
                _score(pages, table, seq, iq_head, S, nb, out_b, wm, split4=False)
            dist.barrier(group=tp.cpu_group)
            _, base_us = run_perftest(base.replay)
            us = (base_us, us)
            del base
        report.append(
            (
                batch,
                S,
                f"{ctx}/{nb}{'/edge' if edge else ''}",
                takes,
                eager_bad,
                graph_bad,
                route_bad,
                us,
            )
        )
        del gph
    extra = {}
    # two streams, back to back, no host sync: the second call waits for the first
    a = _case(32, 8, 50000, 11, device, mb=600)
    b = _case(32, 8, 50000, 12, device, mb=600)
    ins = [
        (x[0], x[1], x[2], x[3][:, rank : rank + 1].contiguous(), x[4]) for x in (a, b)
    ]
    refs = [_reference(p_, t_, s_, q_, 8, n_) for p_, t_, s_, q_, n_ in ins]
    outs = [torch.full_like(r, float("nan")) for r in refs]
    torch.cuda.synchronize()
    dist.barrier(group=tp.cpu_group)
    c0 = _calls(M, rank, 8, ins[0][4])
    if M.buffers_for(rank, 8, ins[0][4]) is None:
        c0 += WARM
    streams = [torch.cuda.Stream(device), torch.cuda.Stream(device)]
    for st, (p_, t_, s_, q_, n_), o in zip(streams, ins, outs):
        with torch.cuda.stream(st):
            _score(p_, t_, s_, q_, 8, n_, o)
    torch.cuda.synchronize()
    extra["streams_mismatch"] = sum(
        _mismatch(r, o, _live(x[2], 8, x[4])) for r, o, x in zip(refs, outs, ins)
    )
    extra["streams_route_bad"] = int(_calls(M, rank, 8, ins[0][4]) != c0 + 2)
    # the int32 call epoch across its wrap (2^31 - 3 .. -2^31 + 2)
    p_, t_, s_, q_, n_ = ins[0]
    buf = M.buffers_for(rank, 8, n_)
    torch.cuda.synchronize()
    dist.barrier(group=tp.cpu_group)
    buf.set_epoch(2**31 - 3)
    torch.cuda.synchronize()
    dist.barrier(group=tp.cpu_group)
    wrap_bad = 0
    for _ in range(5):
        o = torch.full_like(refs[0], float("nan"))
        _score(p_, t_, s_, q_, 8, n_, o)
        torch.cuda.synchronize()
        wrap_bad += _mismatch(refs[0], o, _live(s_, 8, n_))
    extra["wrap_mismatch"] = wrap_bad
    extra["wrap_route_bad"] = int(buf.calls() != -(2**31) + 2)
    # two host threads (as TBO / DBO micro-batches), each on its own stream, making
    # the same calls concurrently: identical inputs, so how the ranks pair the two
    # threads' calls cannot change a result; checks the host lock (no interleaving
    # on the counter, flags, index-q mailbox or score buffer)
    import threading

    nper = 4
    touts = [
        [torch.full_like(refs[0], float("nan")) for _ in range(nper)] for _ in range(2)
    ]
    torch.cuda.synchronize()
    dist.barrier(group=tp.cpu_group)
    c0 = buf.calls()

    def caller(k):
        torch.cuda.set_device(device)
        st = torch.cuda.Stream(device)
        with torch.cuda.stream(st):
            for o in touts[k]:
                _score(p_, t_, s_, q_, 8, n_, o)
        st.synchronize()

    threads = [threading.Thread(target=caller, args=(k,)) for k in range(2)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    torch.cuda.synchronize()
    extra["threads_mismatch"] = sum(
        _mismatch(refs[0], o, _live(s_, 8, n_)) for ts in touts for o in ts
    )
    extra["threads_route_bad"] = int(buf.calls() != c0 + 2 * nper)
    # a caller's lower request bound (split4_min_reqs): 16 requests take the route
    # with it, and keep the one-GPU scorer without it (the default bound, 32)
    pages, table, seq, iq, nb = _case(16, 8, 50000, 13, device, mb=600)
    iq_head = iq[:, rank : rank + 1].contiguous()
    ref = _reference(pages, table, seq, iq_head, 8, nb)
    live = _live(seq, 8, nb)
    torch.cuda.synchronize()
    dist.barrier(group=tp.cpu_group)
    c0 = buf.calls()
    o16 = torch.full_like(ref, float("nan"))
    _score(pages, table, seq, iq_head, 8, nb, o16, min_reqs=16)
    torch.cuda.synchronize()
    min_bad = _mismatch(ref, o16, live)
    min_route_bad = int(buf.calls() != c0 + 1)
    _score(pages, table, seq, iq_head, 8, nb, o16)
    _score(pages, table, seq, iq_head, 8, nb, o16, min_reqs=17)
    torch.cuda.synchronize()
    min_route_bad += int(buf.calls() != c0 + 1)
    gph = torch.cuda.CUDAGraph()
    o16.fill_(float("nan"))
    with torch.cuda.graph(gph):
        _score(pages, table, seq, iq_head, 8, nb, o16, min_reqs=16)
    gph.replay()
    torch.cuda.synchronize()
    min_bad += _mismatch(ref, o16, live)
    min_route_bad += int(buf.calls() != c0 + 2)
    del gph
    for bad_value in (0, True, 16.0):
        try:
            _score(pages, table, seq, iq_head, 8, nb, o16, min_reqs=bad_value)
            min_route_bad += 1
        except ValueError:
            pass
    extra["min_reqs_mismatch"] = min_bad
    extra["min_reqs_route_bad"] = min_route_bad
    # a capture with no buffers for its shape class keeps the one-GPU scorer
    pages, table, seq, iq, nb = _case(32, 8, 3000, 7, device)
    iq_head = iq[:, rank : rank + 1].contiguous()
    mb = 900  # a score width no case above used
    wide = torch.zeros((table.shape[0], mb), dtype=torch.int32, device=device)
    wide[:, : table.shape[1]] = table
    table = wide
    assert M.buffers_for(rank, 8, mb) is None
    out_c = torch.full((1, 256, mb), float("nan"), device=device)
    from aiter.ops.flydsl import minimax_m3_index_score_work_map

    wm = minimax_m3_index_score_work_map(seq, mb, 8, 1, nvfp4=True)
    _reference(pages, table, seq, iq_head, 8, mb)  # compiles the one-GPU scorer
    torch.cuda.synchronize()
    gph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gph):
        _score(pages, table, seq, iq_head, 8, mb, out_c, wm)
    c_before = sum(b.calls() for b in M._BUFFERS.values() if b)
    gph.replay()
    torch.cuda.synchronize()
    assert M.buffers_for(rank, 8, mb) is None, "a capture must not make the buffers"
    assert c_before == sum(b.calls() for b in M._BUFFERS.values() if b)
    ref = _reference(pages, table, seq, iq_head, 8, mb)
    capture_bad = _mismatch(ref, out_c, _live(seq, 8, mb))
    dist.barrier(group=tp.cpu_group)
    destroy_model_parallel()
    destroy_distributed_environment()
    return rank, report, capture_bad, extra


# the fused top-16 (``minimax_m3_index_split4_topk``): S, ids per row, sm_scale
FS, TOPK, SM = 8, 16, 128**-0.5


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
    sparse_pa_nvfp4_decode(q, kv, ids, table, seq, SM, None, query_len=FS, **kw)


def _fused(pages, table, seq, iq_head, nb, ids, pins, min_reqs=1):
    from aiter.ops.flydsl import minimax_m3_index_split4_topk

    data, scale = _views(pages)
    return minimax_m3_index_split4_topk(
        iq_head, data, scale, table, seq, FS, 1, SM, nb, ids,
        init_blocks=pins[0], local_blocks=pins[1], min_reqs=min_reqs,
    )  # fmt: skip


def _new_ids(rows, device):
    return torch.full((1, rows, TOPK), -7, dtype=torch.int32, device=device)


def _expect(pages, table, seq, iq_head, nb, att, pins):
    """The attention's own selection from the one-GPU scorer's scores."""
    ids = _new_ids(iq_head.shape[0], iq_head.device)
    scores = _reference(pages, table, seq, iq_head, FS, nb)
    _attend(att, table, seq, ids, scores, int(seq.max()), pins)
    return ids


def _bad(ref, got):
    """Rows whose 16 ids differ; ids are block indices (< 2^24), exact in fp32."""
    from aiter import dtypes
    from aiter.test_common import checkAllclose

    checkAllclose(ref.to(dtypes.fp32), got.to(dtypes.fp32), rtol=0, atol=0)
    return int((ref != got).any(-1).sum())


def topk_rank_main(rank, init_method, cases):
    torch.cuda.set_device(rank)
    init_distributed_environment(
        world_size=WORLD, rank=rank, distributed_init_method=init_method
    )
    ensure_model_parallel_initialized(WORLD, 1)
    tp = get_tp_group()
    dev = torch.device("cuda", rank)
    from aiter.ops.flydsl import minimax_m3_index_split4 as M

    report = []
    for batch, ctx, mb, pins, kind, *longer in cases:
        longer = longer[0] if longer else None
        pages, table, seq, iq, nb = _case(
            batch, FS, ctx, 2000 + ctx % 997, dev, mb, longer=longer
        )
        if kind == "tied":
            pages[:, :8192] = 0  # every score equal: the exact path
        if batch > 3 and longer is None:
            seq[3] = 1000  # 8 live blocks, fewer than 16
        iq_b = (torch.randn_like(iq, dtype=torch.float32) * 3).to(iq.dtype)
        heads = [x[:, rank : rank + 1].contiguous() for x in (iq, iq_b)]
        rows = batch * FS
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
        buf = M.buffers_for(rank, FS, nb)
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
        p_, t_, s_, q_, nb_ = _case(b, FS, 5000, 30 + b, dev, mb=600)
        q_ = q_[:, rank : rank + 1].contiguous()
        gate += _fused(p_, t_, s_, q_, nb_, _new_ids(b * FS, dev), pins, mr)
    torch.cuda.synchronize()
    gate += buf.calls() != c0
    # the default bound takes 16 requests
    p_, t_, s_, q_, nb_ = _case(16, FS, 5000, 40, dev, mb=600)
    q_ = q_[:, rank : rank + 1].contiguous()
    ids = _new_ids(16 * FS, dev)
    gate += not _fused(p_, t_, s_, q_, nb_, ids, pins, None)
    torch.cuda.synchronize()
    ref_ids = _expect(p_, t_, s_, q_, nb_, _attn(p_.shape[0], 16 * FS, dev, 1), pins)
    gate += _bad(ref_ids, ids)
    # fused and unfused calls on the one buffer set: alternating, across the int32
    # epoch wrap, then on two streams without a host sync
    ref_sc, live = _reference(p_, t_, s_, q_, FS, nb_), _live(s_, FS, nb_)
    outs = []

    def mixed(n, streams=(None,)):
        for i in range(n):
            with torch.cuda.stream(
                streams[i % len(streams)] or torch.cuda.current_stream()
            ):
                if i % 2:
                    outs.append(torch.full_like(ref_sc, float("nan")))
                    _score(p_, t_, s_, q_, FS, nb_, outs[-1], min_reqs=1)
                else:
                    outs.append(_new_ids(16 * FS, dev))
                    assert _fused(p_, t_, s_, q_, nb_, outs[-1], pins)
        torch.cuda.synchronize()

    mixed_bad, two = 0, (torch.cuda.Stream(dev), torch.cuda.Stream(dev))
    for epoch, streams in ((None, (None,)), (2**31 - 3, (None,)), (None, two)):
        dist.barrier(group=tp.cpu_group)
        if epoch is not None:
            buf.set_epoch(epoch)
            torch.cuda.synchronize()
            dist.barrier(group=tp.cpu_group)
        c0, outs[:] = buf.calls(), []
        mixed(6, streams)
        mixed_bad += (buf.calls() - c0) & 0xFFFFFFFF != 6
        for i, o in enumerate(outs):
            mixed_bad += _mismatch(ref_sc, o, live) if i % 2 else _bad(ref_ids, o)
    mark = torch.as_tensor(
        M._DevicePointer(buf.mark_ptrs[rank], 128 * buf.width * 4), device=dev
    ).view(torch.int32)
    mixed_bad += int((mark != M.K.MARKER).sum())
    gate += mixed_bad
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

    rows, layers = batch * FS, []
    for k in range(L):
        pages, table, seq, iq, _ = _case(batch, FS, ctx, 7000 + 100 * k, dev, mb=nb)
        seq.fill_(ctx)
        q = iq[:, rank : rank + 1].contiguous()
        sc = torch.empty((1, rows, nb), device=dev)
        layers.append((pages, table, seq, q, _attn(pages.shape[0], rows, dev, k), sc))
    wm = minimax_m3_index_score_work_map(layers[0][2], nb, FS, 1, nvfp4=True)
    ids = [_new_ids(rows, dev) for _ in range(L)]

    def arm(kind, attn=True):
        for k, (p, t, s, q, att, sc) in enumerate(layers):
            if kind == "fused":
                assert _fused(p, t, s, q, nb, ids[k], pins)
            else:
                one = kind == "1gpu"
                _score(p, t, s, q, FS, nb, sc, wm if one else None, split4=not one,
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


def topk_perf_main(rank, init_method, reqs, ctx, L):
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
    args = ap.parse_args()
    if torch.cuda.device_count() < WORLD:
        print(f"skip: needs {WORLD} GPUs")
        return
    from aiter.jit.utils.chip_info import get_gfx_runtime

    if get_gfx_runtime() != "gfx950":
        print("skip: gfx950 only")
        return
    # (requests, rows a request, context): below the bound and S 4 (one-GPU scorer),
    # the small (<= 32) and wide kernels, the unit / half / run splits, the max
    cases = [
        # (requests, rows a request, context, score bound or None, edge scales)
        (16, 8, 142000, None, False),  # below the request bound
        (17, 4, 60000, None, False),  # S 4
        (32, 8, 3000, None, False),  # below the score bound
        (32, 8, 3000, 600, False),  # short contexts under a long bound: unit split
        (32, 8, 142000, None, False),
        (33, 8, 100000, None, False),  # the wide kernel
        (40, 8, 70000, None, True),  # zero / subnormal / saturating scales
        (64, 8, 142000, None, False),
        (256, 8, 9000, 600, False),  # the most requests
        # runs per rank at both sides of the unit / half / whole boundaries
        # (52 / 53, 200 / 201): every request k 64-block chunks, the first one
        # block longer with longer=1 (rank 0 one run more than the others)
        (52, 8, 64 * BLK, 600, False, 0),  # 52 runs: units
        (52, 8, 64 * BLK + BLK, 600, False, 1),  # 53 on rank 0: half runs
        (40, 8, 5 * 64 * BLK, 600, False, 0),  # 200 runs: half runs
        (40, 8, 5 * 64 * BLK + BLK, 600, False, 1),  # 201 on rank 0: whole runs
    ]
    init_method = get_distributed_init_method(get_ip(), get_open_port())
    with Pool(WORLD) as pool:
        results = pool.starmap(
            rank_main, [(r, init_method, cases, args.perf) for r in range(WORLD)]
        )
    ok = True
    for rank, report, capture_bad, extra in sorted(results):
        for batch, S, ctx, takes, eager_bad, graph_bad, route_bad, us in report:
            line = (
                f"rank {rank} B={batch} S={S} ctx={ctx} split4={takes} "
                f"eager_mismatch={eager_bad} graph_mismatch={graph_bad} "
                f"route_mismatch={route_bad}"
            )
            if us is not None:
                line += f" one_gpu_us={us[0]:.2f} split4_us={us[1]:.2f}"
            print(line)
            ok &= eager_bad == 0 and graph_bad == 0 and route_bad == 0
        print(f"rank {rank} capture-without-buffers mismatch={capture_bad}")
        print(f"rank {rank} {extra}")
        ok &= capture_bad == 0 and not any(extra.values())
    cases = [  # fused top-16: (requests, context, bound, (init, local) pins, kind)
        (16, 142000, 1536, (0, 1), "random"),
        (16, 3000, 600, (1, 2), "random"),  # short, ragged, rows < 16 live blocks
        (4, 300000, 2400, (0, 1), "random"),  # > 1792 live blocks: window loop
        # runs per rank at both sides of the unit / half / whole boundaries, rank 0
        # one run more with longer=1 (ranks in different modes in one call)
        (13, 4 * 64 * BLK, 600, (0, 1), "random", 0),  # 52 runs: units
        (13, 4 * 64 * BLK + BLK, 600, (0, 1), "random", 1),  # 53 on rank 0: half
        (8, 25 * 64 * BLK, 1664, (0, 1), "random", 0),  # 200 runs: half runs
        (8, 25 * 64 * BLK + BLK, 1664, (0, 1), "random", 1),  # 201 on rank 0: whole
        # last: the gates below reuse this case's (600-wide) buffers
        (16, 20000, 600, (0, 1), "tied"),
    ]
    init_method = get_distributed_init_method(get_ip(), get_open_port())
    with Pool(WORLD) as pool:
        out = pool.starmap(
            topk_rank_main, [(r, init_method, cases) for r in range(WORLD)]
        )
    for rank, report, gate in sorted(out):
        for batch, ctx, pins, bad, marker in report:
            print(f"rank {rank} top16 B={batch} ctx={ctx} pins={pins} ids_bad={bad} "
                  f"marker_left={marker}")  # fmt: skip
            ok &= bad == 0 and marker == 0
        print(f"rank {rank} top16 gates_bad={gate}")
        ok &= gate == 0
    if args.perf:
        init_method = get_distributed_init_method(get_ip(), get_open_port())
        with Pool(WORLD) as pool:
            out = pool.starmap(
                topk_perf_main,
                [(r, init_method, [4, 8, 16], 142000, 8) for r in range(WORLD)],
            )
        print("top16 perf: 142K, bound 1536, S=8, 8 cold layers, us per layer")
        for rank, res in sorted(out):
            for batch, bad, times in res:
                print(f"rank {rank} B={batch} ids_bad={bad} {times}")
                ok &= bad == 0
    assert ok, "split4 differs from the one-GPU scorer / the attention's selection"
    print("PASS")


if __name__ == "__main__":
    main()
