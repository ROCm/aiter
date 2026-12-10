# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Correctness of ``FlyQuickRsAg``: the Lamport row-block reduce-scatter and
all-gather (``aiter/ops/flydsl/quick_rs_ag.py``).

Every case runs on every rank of a spawn, and each rank grades its own output:

* ``rs`` -- ``reduce_scatter`` against the fp32 sum of every rank's input in
  rank order. ``FP`` must equal it rounded once to bf16, bit for bit; INT8,
  INT6 and INT4 must stay within sglang ``QuickRsAg``'s test tolerances (relative L2).
* ``rs_int`` -- ``FP`` on integer-valued data must equal the torch sum.
* ``ag`` -- ``all_gather``: ``FP`` must equal ``torch.cat`` of the shards bit
  for bit; INT8, INT6 and INT4 within the tolerances. Every rank must hold the same
  bits.
* ``stacked`` -- ``all_gather`` of an ``(n, S, H)`` block into
  ``(n, W*S, H)``, segment-major, graded as ``ag``.
* ``halo`` -- ``reduce_scatter`` with halo rows: every halo row must equal its
  owner's row bit for bit, at every level.
* ``raw`` -- ``all_gather(level=RAW)`` of int32 data a third of whose
  dwords, and every seventh row, are all ones (the inbox sentinel), and a
  stacked uint8 gather mostly of ``0xFF``: bit for bit, on every rank.
* ``staged`` -- the same calls with this rank's own addresses and strides:
  even ranks pass a misaligned input (and to the reduce-scatter an output
  that overlaps it), odd ranks strided ones. Each must equal the plain call
  bit for bit, and no rank may refuse alone.
* ``nan`` -- ``rs``, ``ag`` and ``halo`` on inputs with a NaN in every scale
  group, and with dwords of two NaNs ``0xFFFF`` (the inbox sentinel) that
  only one rank has.
  Where the reference is finite, the answer must pass as ``rs`` and ``ag``
  do: a NaN costs only its own value, not its group's. ``FP`` must keep every
  NaN. Halo rows must still equal their owner's bit for bit.
* ``refused`` -- an engine whose ``max_bytes`` only rank 0 gets wrong: every
  rank must raise, none hang.
* ``seq`` -- reduce-scatters and all-gathers back to back in a mixed order
  (two of a kind in a row included, and RAW gathers between them) with no
  synchronization between them and
  rank 0 late on every call, each on a fresh input and into its own output.
  A slot overwritten while a peer still reads it shows as a wrong answer.
* ``stress`` (extended) -- ``--stress-iters`` calls per level drawn at
  random from rs, halo rs, ag, stacked ag and RAW ag, the same draw on every
  rank, on a small and a prefill shape. A GEMM on a side stream keeps
  competing for CUs, and a random rank is late on a random call. Each output
  must equal, bit for bit, the one the same call gave before the stress
  started. A hang shows as a traceback dump and the spawn timeout.
* ``large`` (extended; TP4 and TP8) -- a stacked RAW
  gather of two segments whose output is just under 4 GiB, with a partial
  last tile. A lane past the input must not store anywhere, however far its
  source's segment is; a 32-bit offset that wraps lands in the output.

A plain run runs every case but the extended ones. ``--extended`` adds them;
``--stress`` and ``--large`` run only the case they name.

Shapes: an odd number of rows per rank, so the last tile is partial, at
hiddens of whole and partial scale groups, and a prefill shape.
"""

import argparse
import os
from multiprocessing import get_context

import torch

from aiter.dist.utils import get_distributed_init_method, get_ip, get_open_port

# Relative L2 bounds of sglang's QuickRsAg tests, per level.
TOLERANCE = {"FP": 0.0, "INT8": 0.03, "INT6": 0.08, "INT4": 0.3}
LEVELS = ("FP", "INT8", "INT6", "INT4", "RAW")
# (rows per rank, hidden)
SHAPES = ((37, 960), (37, 2048), (512, 4608))
HALO_ROWS = 5
# Segments of the stacked all-gather.
STACK_N = 3
SEQ_ITERS = 20
SEQ_PATTERN = ("rs", "rs", "ag", "ag", "raw", "ag", "rs", "raw", "raw", "ag")
LATE_CYCLES = 200_000
SPAWN_TIMEOUT_S = 1200
# stress: input sets per op, the side GEMM's size and period, and how often
# a rank logs progress.
STRESS_SETS = 4
# Calls per level and shape: 160k per rank over four levels and two shapes.
STRESS_ITERS = 20_000
STRESS_GEMM = 4096
STRESS_GEMM_EVERY = 16
STRESS_LOG_EVERY = 2000
STRESS_SHAPES = ((37, 2048), (512, 4608))
# large: segments per rank, and the bytes past whole tiles of a rank's block.
LARGE_N = 2
LARGE_TAIL = 32


def _inputs(tp, rows, hidden, seed, device, integer=False):
    """Every rank's input, the same on every rank."""
    out = []
    for r in range(tp):
        g = torch.Generator().manual_seed(seed * 131 + r)
        if integer:
            x = torch.randint(-8, 9, (rows, hidden), generator=g).to(torch.float32)
        else:
            x = torch.randn((rows, hidden), generator=g)
        out.append(x.to(torch.bfloat16).to(device))
    return out


def _raw_inputs(tp, rows, cols, seed, device, dtype):
    """Every rank's ``[rows, cols]`` *dtype* input, all ones (the inbox
    sentinel) in about a third of its elements and in every seventh row."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    info = torch.iinfo(dtype)
    xs = []
    for _ in range(tp):
        x = torch.randint(info.min, info.max, (rows, cols), generator=g, dtype=dtype)
        ones = torch.rand((rows, cols), generator=g) < 0.33
        x[ones] = -1 if info.min < 0 else info.max
        x[::7] = -1 if info.min < 0 else info.max
        xs.append(x.to(device))
    return xs


def _rank_local(t, rank):
    """A copy of *t* whose address or strides are this rank's own: misaligned
    on even ranks, transposed storage on odd ones."""
    if rank % 2 == 0:
        buf = torch.empty(t.numel() + 8, dtype=t.dtype, device=t.device)
        out = buf[1 : 1 + t.numel()].view(t.shape)
    else:
        out = torch.empty(t.shape[::-1], dtype=t.dtype, device=t.device).t()
    out.copy_(t)
    return out


def _with_nans(x, r):
    """Rank *r*'s *x* with a NaN first in every scale group, and every 97th
    dword, from a rank's own offset, all ones: two NaNs ``0xFFFF``, the inbox
    sentinel, where the other ranks have numbers."""
    y = x.clone()
    y.view(-1)[::16] = float("nan")
    y.view(torch.int32).view(-1)[1 + r :: 97] = -1
    return y


def _matches_but_nans(out, ref, level, tol):
    """``(ok, err)`` of *out* against *ref* where *ref* is finite, graded as
    ``rs`` and ``ag`` are; ``FP`` must also be NaN wherever *ref* is."""
    fin = torch.isfinite(ref)
    err = _rel_l2(out[fin], ref[fin])
    if level == "FP":
        ok = torch.equal(out[fin], ref[fin].to(torch.bfloat16))
        return bool(ok and torch.isnan(out[~fin]).all()), err
    return err <= tol, err


def _halo_rows_match(alls, rows, h):
    """Whether every rank's *h* halo rows equal, bit for bit, the same rows
    on their owner. *alls* is every rank's halo reduce-scatter of
    *rows*-row blocks."""
    bits = [a.view(torch.int16) for a in alls]
    ok = True
    for r, o in enumerate(bits):
        if r == 0:
            # rows [rows, rows + h): the first h rows rank 1 owns.
            ok &= torch.equal(o[rows:rows + h], bits[1][h:2 * h])
        else:
            prev = bits[r - 1]
            prev_own_tail = prev[rows - h:rows] if r == 1 else prev[rows:rows + h]
            ok &= torch.equal(o[:h], prev_own_tail)
    return bool(ok)


def _sum_rank_order(xs):
    acc = xs[0].float()
    for x in xs[1:]:
        acc = acc + x.float()
    return acc


def _rel_l2(out, ref):
    ref = ref.float()
    return float((out.float() - ref).norm() / ref.norm().clamp_min(1e-30))


def _large_pattern(seg_bytes, i, r, device):
    """Segment *i* of rank *r* in the large case: bytes that are never 0, the
    value a dropped lane would store."""
    x = torch.arange(seg_bytes, dtype=torch.int32, device=device)
    return ((x * 7 + 13 * i + 29 * r) % 255 + 1).to(torch.uint8)


def _large_stacked(m, group, *, rank, tp, device):
    """The ``large`` case: whether every rank's segments land where they
    belong, with nothing else written."""
    from aiter.ops.flydsl.collectives_shared_policy import MAX_PAYLOAD_BYTES
    from aiter.ops.flydsl.kernels.comm.quick_rs_ag_mesh import chunk_bytes

    # A block B whose output W*B fits under 4 GiB while the parked offset of
    # the last source's dropped lanes, W*B + (W-1)*B/2, does not.
    chunk = chunk_bytes(tp, 256)
    block = int(2**32 / (tp + 1.25)) // chunk * chunk + LARGE_TAIL
    assert (tp + (tp - 1) / LARGE_N) * block >= 2**32 > tp * block
    seg = block // LARGE_N
    shard = torch.stack(
        [_large_pattern(seg, i, rank, device) for i in range(LARGE_N)]
    ).view(LARGE_N, 1, seg)
    with m.FlyQuickRsAg(group, MAX_PAYLOAD_BYTES, device=device) as eng:
        out = eng.all_gather(shard, level=m.RAW)
        torch.cuda.synchronize()
    ok = all(
        torch.equal(out[i, r], _large_pattern(seg, i, r, device))
        for i in range(LARGE_N)
        for r in range(tp)
    )
    return dict(case="large", level="RAW", shape=(LARGE_N, seg), err=0.0, ok=ok)


def _stress(eng, m, *, rank, tp, iters, rows, hidden, device, seed, log):
    """Bit mismatches of *iters* random calls against each call's first
    output; see ``stress`` in the module docstring."""
    import random

    lo, hi = rank * rows, (rank + 1) * rows
    h = min(HALO_ROWS, rows)
    xs = [_inputs(tp, rows * tp, hidden, seed + i, device) for i in range(STRESS_SETS)]
    raws = [
        _raw_inputs(tp, rows * tp, hidden // 2, seed + 100 + i, device, torch.int32)
        for i in range(STRESS_SETS)
    ]
    calls = {
        "rs": [lambda o, x=x: eng.reduce_scatter(x[rank], o) for x in xs],
        "halo": [lambda o, x=x: eng.reduce_scatter(x[rank], o, halo_rows=h) for x in xs],
        "ag": [lambda o, x=x: eng.all_gather(x[rank][lo:hi].contiguous(), o) for x in xs],
        "stacked": [
            lambda o, i=i: eng.all_gather(
                torch.stack(
                    [xs[(i + j) % STRESS_SETS][rank][lo:hi] for j in range(STACK_N)]
                ).contiguous(),
                o,
            )
            for i in range(STRESS_SETS)
        ],
        "raw": [
            lambda o, x=x: eng.all_gather(x[rank][lo:hi].contiguous(), o, level=m.RAW)
            for x in raws
        ],
    }
    shapes = {
        "rs": ((rows, hidden), torch.bfloat16),
        "halo": ((rows + h, hidden), torch.bfloat16),
        "ag": ((rows * tp, hidden), torch.bfloat16),
        "stacked": ((STACK_N, rows * tp, hidden), torch.bfloat16),
        "raw": ((rows * tp, hidden // 2), torch.int32),
    }
    outs = {k: torch.empty(sh, dtype=dt, device=device) for k, (sh, dt) in shapes.items()}
    # Each call's answer, unstressed.
    refs = {k: [] for k in calls}
    for k, fns in calls.items():
        for fn in fns:
            refs[k].append(fn(torch.empty_like(outs[k])))
    torch.cuda.synchronize()

    side = torch.cuda.Stream(device)
    a = torch.randn((STRESS_GEMM, STRESS_GEMM), device=device, dtype=torch.bfloat16)
    c = torch.empty_like(a)
    errs = torch.zeros((), dtype=torch.int64, device=device)
    rng = random.Random(seed)
    ops = sorted(calls)
    for it in range(iters):
        op, i = rng.choice(ops), rng.randrange(STRESS_SETS)
        late, cycles = rng.randrange(tp), rng.choice((0, 0, 20_000, 200_000))
        if it % STRESS_GEMM_EVERY == 0:
            with torch.cuda.stream(side):
                torch.mm(a, a, out=c)
        if rank == late and cycles:
            torch.cuda._sleep(cycles)
        out = calls[op][i](outs[op])
        errs += (out.view(torch.uint8) != refs[op][i].view(torch.uint8)).sum()
        if (it + 1) % STRESS_LOG_EVERY == 0:
            torch.cuda.synchronize()
            log(f"stress {rows}x{hidden} {it + 1}/{iters}, {int(errs)} bad bytes")
    torch.cuda.synchronize()
    return int(errs)


def _worker(*, rank, tp, init_method, cases):
    import torch.distributed as dist

    from aiter.ops.flydsl import quick_rs_ag as m

    import faulthandler
    import sys

    faulthandler.enable()
    faulthandler.dump_traceback_later(int(os.environ.get("RSAG_DUMP_S", "240")), repeat=True)

    def _log(msg):
        print(f"[rank{rank}] {msg}", file=sys.stderr, flush=True)

    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    dist.init_process_group(
        backend="nccl",
        init_method=init_method,
        world_size=tp,
        rank=rank,
        device_id=device,
    )
    gloo = dist.new_group(backend="gloo")
    level_of = {"FP": m.FP, "INT8": m.INT8, "INT6": m.INT6, "INT4": m.INT4}
    # RAW is a per-call all-gather level: it runs on the first engine.
    eng_levels = [lv for lv in cases["levels"] if lv != "RAW"] or ["FP"]
    rows_out = []

    def _same_on_all_ranks(t):
        got = [torch.empty_like(t) for _ in range(tp)]
        dist.all_gather(got, t.contiguous())
        return all(torch.equal(got[0], g) for g in got[1:])

    _log("init done")
    try:
        # The large case builds its own engine.
        engines = {}
        if cases["regular"] or cases["stress"]:
            engines = {
                name: m.FlyQuickRsAg(gloo, 1 << 30, level=level_of[name], device=device)
                for name in eng_levels
            }
            _log("engines built")
        if cases["large"] and tp > 2:
            _log("large")
            rows_out.append(_large_stacked(m, gloo, rank=rank, tp=tp, device=device))
        if cases["regular"]:
            _log("refused")
            try:
                m.FlyQuickRsAg(gloo, 0 if rank == 0 else 1 << 20, device=device)
                ok = False
            except (ValueError, RuntimeError) as e:
                ok = ("max_bytes" if rank == 0 else "peer ranks") in str(e)
            rows_out.append(dict(case="refused", level="-", shape=(0, 0), err=0.0, ok=ok))
        if "RAW" in cases["levels"] and cases["regular"]:
            eng = next(iter(engines.values()))
            for rows, hidden in cases["shapes"]:
                _log(f"RAW {rows}x{hidden}")
                lo, hi = rank * rows, (rank + 1) * rows
                # As many bytes per row as the bf16 cases.
                xs = _raw_inputs(tp, rows * tp, hidden // 2, rows + hidden, device, torch.int32)
                out = eng.all_gather(xs[rank][lo:hi].contiguous(), level=m.RAW)
                torch.cuda.synchronize()
                want = torch.cat([x[r * rows:(r + 1) * rows] for r, x in enumerate(xs)])
                ok = _same_on_all_ranks(out) and torch.equal(out, want)
                rows_out.append(dict(case="raw", level="RAW", shape=(rows, hidden), err=0.0, ok=ok))
                # Stacked bytes.
                sets = [
                    _raw_inputs(tp, rows * tp, 2 * hidden, 9000 + rows + i, device, torch.uint8)
                    for i in range(STACK_N)
                ]
                mine = torch.stack([sets[i][rank][lo:hi] for i in range(STACK_N)]).contiguous()
                out = eng.all_gather(mine, level=m.RAW)
                torch.cuda.synchronize()
                want = torch.stack(
                    [
                        torch.cat([sets[i][r][r * rows:(r + 1) * rows] for r in range(tp)])
                        for i in range(STACK_N)
                    ]
                )
                ok = _same_on_all_ranks(out) and torch.equal(out, want)
                rows_out.append(
                    dict(case="raw_stacked", level="RAW", shape=(rows, hidden), err=0.0, ok=ok)
                )

        stress_runs = engines.items() if cases["stress"] else ()
        for name, eng in stress_runs:
            for rows, hidden in STRESS_SHAPES:
                _log(f"stress {name} {rows}x{hidden}")
                bad = _stress(
                    eng, m, rank=rank, tp=tp, iters=cases["stress"], rows=rows,
                    hidden=hidden, device=device, seed=rows + hidden, log=_log,
                )
                rows_out.append(
                    dict(case="stress", level=name, shape=(rows, hidden), err=float(bad),
                         ok=bad == 0)
                )
        for name, eng in engines.items() if cases["regular"] else ():
            tol = TOLERANCE[name]
            for rows, hidden in cases["shapes"]:
                _log(f"{name} {rows}x{hidden}")
                full_rows = rows * tp
                xs = _inputs(tp, full_rows, hidden, rows + hidden, device)
                ref = _sum_rank_order(xs)
                lo, hi = rank * rows, (rank + 1) * rows

                # rs
                out = eng.reduce_scatter(xs[rank])
                torch.cuda.synchronize()
                want = ref[lo:hi]
                if name == "FP":
                    ok = torch.equal(out, want.to(torch.bfloat16))
                    err = _rel_l2(out, want)
                else:
                    err = _rel_l2(out, want)
                    ok = err <= tol
                rows_out.append(dict(case="rs", level=name, shape=(rows, hidden), err=err, ok=ok))

                # rs_int
                if name == "FP":
                    xi = _inputs(tp, full_rows, hidden, 7, device, integer=True)
                    out = eng.reduce_scatter(xi[rank])
                    torch.cuda.synchronize()
                    want = sum(x.float() for x in xi)[lo:hi].to(torch.bfloat16)
                    rows_out.append(
                        dict(case="rs_int", level=name, shape=(rows, hidden), err=0.0,
                             ok=torch.equal(out, want))
                    )

                # ag
                shard = xs[rank][lo:hi].contiguous()
                out = eng.all_gather(shard)
                torch.cuda.synchronize()
                want = torch.cat([x[r * rows:(r + 1) * rows] for r, x in enumerate(xs)])
                same = _same_on_all_ranks(out)
                if name == "FP":
                    ok = torch.equal(out, want)
                    err = _rel_l2(out, want)
                else:
                    err = _rel_l2(out, want)
                    ok = err <= tol
                rows_out.append(
                    dict(case="ag", level=name, shape=(rows, hidden), err=err, ok=ok and same)
                )

                # stacked: n segments per rank, gathered segment-major.
                # Rank r's segment i is rows [r*rows, (r+1)*rows) of input set i.
                sets = [_inputs(tp, full_rows, hidden, 5000 + rows + i, device) for i in range(STACK_N)]
                mine = torch.stack([sets[i][rank][lo:hi] for i in range(STACK_N)]).contiguous()
                out = eng.all_gather(mine)
                torch.cuda.synchronize()
                want = torch.stack(
                    [
                        torch.cat([sets[i][r][r * rows:(r + 1) * rows] for r in range(tp)])
                        for i in range(STACK_N)
                    ]
                )
                same = _same_on_all_ranks(out)
                if name == "FP":
                    ok = torch.equal(out, want)
                    err = _rel_l2(out, want)
                else:
                    err = _rel_l2(out, want)
                    ok = err <= tol
                rows_out.append(
                    dict(case="stacked", level=name, shape=(rows, hidden), err=err, ok=ok and same)
                )

                # halo
                h = min(HALO_ROWS, rows)
                out_h = eng.reduce_scatter(xs[rank], halo_rows=h)
                out_n = eng.reduce_scatter(xs[rank])
                torch.cuda.synchronize()
                alls = [torch.empty_like(out_h) for _ in range(tp)]
                dist.all_gather(alls, out_h)
                ok = _halo_rows_match(alls, rows, h)
                # The block itself must still be within tolerance.
                own = out_h[h:] if rank else out_h[:rows]
                err = _rel_l2(own, ref[lo:hi])
                if name == "FP":
                    ok &= torch.equal(own, out_n)
                else:
                    ok &= err <= tol
                rows_out.append(dict(case="halo", level=name, shape=(rows, hidden), err=err, ok=bool(ok)))

                # nan
                xn = [_with_nans(x, r) for r, x in enumerate(xs)]
                out = eng.reduce_scatter(xn[rank])
                ag = eng.all_gather(xn[rank][lo:hi].contiguous())
                out_h = eng.reduce_scatter(xn[rank], halo_rows=h)
                torch.cuda.synchronize()
                ok_rs, err_rs = _matches_but_nans(out, _sum_rank_order(xn)[lo:hi], name, tol)
                want = torch.cat([x[r * rows:(r + 1) * rows] for r, x in enumerate(xn)])
                ok_ag, err_ag = _matches_but_nans(ag, want, name, tol)
                # Collectives first: a rank must not skip one another enters.
                same = _same_on_all_ranks(ag.view(torch.uint8))
                alls = [torch.empty_like(out_h) for _ in range(tp)]
                dist.all_gather(alls, out_h)
                halo_ok = _halo_rows_match(alls, rows, h)
                ok = ok_rs and ok_ag and same and halo_ok
                if not ok:
                    _log(f"nan {name} {rows}x{hidden}: rs {ok_rs} ag {ok_ag} same {same} halo {halo_ok}")
                rows_out.append(
                    dict(case="nan", level=name, shape=(rows, hidden), err=max(err_rs, err_ag), ok=ok)
                )

                # staged
                out_s = _rank_local(torch.empty_like(xs[rank][:rows]), rank + 1)
                eng.reduce_scatter(_rank_local(xs[rank], rank), out_s)
                # Even ranks: an output that overlaps the input the kernel reads.
                over = xs[rank].clone()
                out_o = over[:rows] if rank % 2 == 0 else torch.empty_like(over[:rows])
                eng.reduce_scatter(over, out_o)
                rs_plain = eng.reduce_scatter(xs[rank])
                shard = xs[rank][lo:hi].contiguous()
                ag_s = eng.all_gather(_rank_local(shard, rank))
                ag_plain = eng.all_gather(shard)
                torch.cuda.synchronize()
                ok = (
                    torch.equal(out_s, rs_plain)
                    and torch.equal(out_o, rs_plain)
                    and torch.equal(ag_s, ag_plain)
                )
                rows_out.append(dict(case="staged", level=name, shape=(rows, hidden), err=0.0, ok=ok))

            # seq: back to back, rank 0 late on every call.
            rows, hidden = cases["shapes"][-1]
            full_rows = rows * tp
            outs, wants, raws = [], [], []
            for it in range(SEQ_ITERS):
                for j, op in enumerate(SEQ_PATTERN):
                    seed = 1000 + it * 17 + j
                    lo, hi = rank * rows, (rank + 1) * rows
                    if op == "raw":
                        xr = _raw_inputs(tp, full_rows, hidden // 2, seed, device, torch.int32)
                    else:
                        xs = _inputs(tp, full_rows, hidden, seed, device)
                    if rank == 0:
                        torch.cuda._sleep(LATE_CYCLES)
                    if op == "raw":
                        raws.append(
                            (
                                eng.all_gather(xr[rank][lo:hi].contiguous(), level=m.RAW),
                                torch.cat([x[r * rows:(r + 1) * rows] for r, x in enumerate(xr)]),
                            )
                        )
                    elif op == "rs":
                        outs.append(eng.reduce_scatter(xs[rank]))
                        wants.append(_sum_rank_order(xs)[lo:hi])
                    else:
                        outs.append(eng.all_gather(xs[rank][lo:hi].contiguous()))
                        wants.append(
                            torch.cat([x[r * rows:(r + 1) * rows] for r, x in enumerate(xs)])
                        )
            torch.cuda.synchronize()
            worst = max(_rel_l2(o, w) for o, w in zip(outs, wants))
            if name == "FP":
                ok = all(
                    torch.equal(o, w.to(torch.bfloat16)) for o, w in zip(outs, wants)
                )
            else:
                ok = worst <= tol
            ok = ok and all(torch.equal(o, w) for o, w in raws)
            rows_out.append(dict(case="seq", level=name, shape=(rows, hidden), err=worst, ok=ok))
        for eng in engines.values():
            eng.close()
    finally:
        dist.destroy_process_group()
    return rows_out


def _spawn(tp, cases):
    init_method = get_distributed_init_method(get_ip(), get_open_port())
    pool = get_context("spawn").Pool(processes=tp)
    try:
        futs = [
            pool.apply_async(
                _worker, kwds=dict(rank=r, tp=tp, init_method=init_method, cases=cases)
            )
            for r in range(tp)
        ]
        return [f.get(timeout=SPAWN_TIMEOUT_S) for f in futs]
    finally:
        pool.terminate()
        pool.join()


def main():
    from aiter.ops.flydsl.quick_rs_ag import FlyQuickRsAg

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tp", type=int, nargs="+", default=[2, 4, 8])
    ap.add_argument("--level", nargs="+", default=list(LEVELS), choices=LEVELS)
    ap.add_argument(
        "--extended", action="store_true", help="add the stress and large cases to the run"
    )
    ap.add_argument("--stress", action="store_true", help="run the stress case only")
    ap.add_argument(
        "--large", action="store_true", help="run the ~4 GiB stacked gather only (TP4, TP8)"
    )
    ap.add_argument(
        "--stress-iters",
        type=int,
        default=STRESS_ITERS,
        help="calls per level and shape of the stress case",
    )
    args = ap.parse_args()
    # --stress and --large pick their cases alone; --extended adds both.
    regular = not (args.stress or args.large)
    stress = args.stress or args.extended
    large = args.large or args.extended
    ngpu = torch.cuda.device_count()
    failed = 0
    for tp in args.tp:
        if tp > ngpu:
            print(f"skip tp={tp}: {ngpu} GPUs")
            continue
        if not FlyQuickRsAg.supported(tp):
            print(f"skip tp={tp}: quick RS/AG needs gfx950 over xGMI")
            continue
        if not (regular or stress) and tp == 2:
            print("skip tp=2: the large case needs TP4 or TP8")
            continue
        per_rank = _spawn(
            tp,
            dict(
                levels=args.level,
                shapes=SHAPES,
                regular=regular,
                stress=args.stress_iters if stress else 0,
                large=large,
            ),
        )
        print(f"\n### tp={tp}\n")
        print("| case | level | rows/rank x hidden | worst rel L2 | ok (all ranks) |")
        print("|---|---|---|---|---|")
        for i, row in enumerate(per_rank[0]):
            ok = all(r[i]["ok"] for r in per_rank)
            err = max(r[i]["err"] for r in per_rank)
            failed += not ok
            shape = f"{row['shape'][0]}x{row['shape'][1]}"
            print(f"| {row['case']} | {row['level']} | {shape} | {err:.4g} | {'yes' if ok else '**NO**'} |")
    print(f"\n{failed} failed")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
