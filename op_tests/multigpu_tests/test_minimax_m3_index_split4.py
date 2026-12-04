# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Four ranks (TP4, gfx950): ``minimax_m3_index_score_nvfp4_flydsl`` on the four-GPU
route (``aiter.ops.flydsl.minimax_m3_index_split4``) against the one-GPU scorer,
bit for bit on every live block, eager and in a replayed CUDA graph; plus the
route's gates (kill switch, request bound, capture without buffers).

    python3 op_tests/multigpu_tests/test_minimax_m3_index_split4.py [--perf]
"""

import argparse
import os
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


def _views(pages):
    off = pages.storage_offset()
    n, st = pages.shape[0], pages.stride(0)
    data = pages.as_strided((n, BLK, 64), (st, 64, 1), off)
    scale = pages.as_strided((n, BLK, 8), (st, 8, 1), off + 8192)
    return data, scale


def _case(batch, S, ctx, seed, device):
    """The same inputs on every rank (one generator seed): pages, table, lengths
    and every rank's index-q rows; this rank takes head ``rank``."""
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    nb = -(-ctx // BLK)
    pages_n = batch * nb + 3
    pages = torch.randint(
        0, 256, (pages_n, PAGE), dtype=torch.uint8, device=device, generator=g
    )
    # non-negative finite e4m3 group scales
    pages[:, 8192:] = torch.randint(
        0x28, 0x40, (pages_n, 1024), dtype=torch.uint8, device=device, generator=g
    )
    table = torch.randperm(pages_n, device=device, generator=g)[: batch * nb]
    table = table.to(torch.int32).view(batch, nb).contiguous()
    # ragged lengths, including requests shorter than the draft and one block
    lens = torch.randint(1, ctx + 1, (batch,), device=device, generator=g)
    lens[0] = ctx
    if batch > 2:
        lens[1] = 1
        lens[2] = min(BLK * 64 + 3, ctx)  # a chunk edge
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


def _score(pages, table, seq, iq_head, S, nb, out, work_map=None):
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
    )


def _reference(pages, table, seq, iq_head, S, nb):
    os.environ["AITER_MINIMAX_M3_INDEX_SPLIT4"] = "0"
    try:
        out = torch.full((1, iq_head.shape[0], nb), float("nan"), device=iq_head.device)
        _score(pages, table, seq, iq_head, S, nb, out)
    finally:
        os.environ["AITER_MINIMAX_M3_INDEX_SPLIT4"] = "1"
    return out


def _mismatch(ref, got, live):
    a = ref[0].view(torch.int32)[live]
    b = got[0].view(torch.int32)[live]
    return int((a != b).sum())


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
    for batch, S, ctx in cases:
        pages, table, seq, iq, nb = _case(batch, S, ctx, 1000 + batch * 10 + S, device)
        iq_head = iq[:, rank : rank + 1].contiguous()
        ref = _reference(pages, table, seq, iq_head, S, nb)
        live = _live(seq, S, nb)
        takes = M.split4_takes(batch, S, 1, True)
        # eager (makes the buffers on the first call of a shape class)
        out = torch.full_like(ref, float("nan"))
        _score(pages, table, seq, iq_head, S, nb, out)
        torch.cuda.synchronize()
        eager_bad = _mismatch(ref, out, live)
        # graph replay, the lengths changed between replays (shorter, same table)
        out_g = torch.full_like(ref, float("nan"))
        gph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gph):
            _score(pages, table, seq, iq_head, S, nb, out_g)
        graph_bad = 0
        for step in range(3):
            if step:
                seq.copy_(torch.clamp(seq - 37 * step, min=1))
            gph.replay()
            torch.cuda.synchronize()
            ref_s = _reference(pages, table, seq, iq_head, S, nb)
            graph_bad += _mismatch(ref_s, out_g, _live(seq, S, nb))
        us = None
        if perf:
            from aiter.test_common import run_perftest

            dist.barrier(group=tp.cpu_group)
            _, us = run_perftest(gph.replay)
        report.append((batch, S, ctx, takes, eager_bad, graph_bad, us))
        del gph
    # a capture with no buffers for its shape class keeps the one-GPU scorer
    pages, table, seq, iq, nb = _case(16, 4, 3000, 7, device)
    iq_head = iq[:, rank : rank + 1].contiguous()
    mb = 900  # a score width no case above used
    wide = torch.zeros((table.shape[0], mb), dtype=torch.int32, device=device)
    wide[:, : table.shape[1]] = table
    table = wide
    width_key = (rank, 4, -(-mb // 64) * 64)
    assert width_key not in M._BUFFERS
    out_c = torch.full((1, 64, mb), float("nan"), device=device)
    from aiter.ops.flydsl import minimax_m3_index_score_work_map

    wm = minimax_m3_index_score_work_map(seq, mb, 4, 1, nvfp4=True)
    _reference(pages, table, seq, iq_head, 4, mb)  # compiles the one-GPU scorer
    torch.cuda.synchronize()
    gph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gph):
        _score(pages, table, seq, iq_head, 4, mb, out_c, wm)
    gph.replay()
    torch.cuda.synchronize()
    assert width_key not in M._BUFFERS, "a capture must not make the buffers"
    ref = _reference(pages, table, seq, iq_head, 4, mb)
    capture_bad = _mismatch(ref, out_c, _live(seq, 4, mb))
    dist.barrier(group=tp.cpu_group)
    destroy_model_parallel()
    destroy_distributed_environment()
    return rank, report, capture_bad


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
    # (requests, rows a request, context): below the bound (one-GPU scorer), the
    # small (<= 32) and wide kernels, the unit / run splits, S 4 and 8, the max
    cases = [
        (8, 8, 20000),
        (16, 8, 3000),
        (16, 8, 142000),
        (17, 4, 60000),
        (32, 8, 142000),
        (33, 8, 100000),
        (64, 8, 142000),
        (256, 4, 9000),
    ]
    init_method = get_distributed_init_method(get_ip(), get_open_port())
    with Pool(WORLD) as pool:
        results = pool.starmap(
            rank_main, [(r, init_method, cases, args.perf) for r in range(WORLD)]
        )
    ok = True
    for rank, report, capture_bad in sorted(results):
        for batch, S, ctx, takes, eager_bad, graph_bad, us in report:
            line = (
                f"rank {rank} B={batch} S={S} ctx={ctx} split4={takes} "
                f"eager_mismatch={eager_bad} graph_mismatch={graph_bad}"
            )
            if us is not None:
                line += f" us={us:.2f}"
            print(line)
            ok &= eager_bad == 0 and graph_bad == 0
        print(f"rank {rank} capture-without-buffers mismatch={capture_bad}")
        ok &= capture_bad == 0
    assert ok, "split4 scores differ from the one-GPU scorer"
    print("PASS")


if __name__ == "__main__":
    main()
