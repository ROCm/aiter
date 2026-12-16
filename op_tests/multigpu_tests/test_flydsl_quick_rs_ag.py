# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Correctness and timing of ``FlyQuickRsAg``: the Lamport row-block
reduce-scatter and all-gather (``aiter/ops/flydsl/quick_rs_ag.py``).

``--scenario`` selects what a run does: ``verify`` (the default) checks the
kernels, and ``bench`` times them against the stock collectives.

**verify**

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
* ``gridcap`` -- the calls of ``seq`` (rs, halo rs, ag, stacked ag, RAW ag)
  on an engine of one block (``grid_cap=1``), which runs every tile of a call,
  hundreds of Lamport rounds, in that block: the pipelined reduce-scatter at
  every TP, with partial and whole last tiles, and the inbox regions wrapping
  many times in one launch. A different rank is late on each round, with no
  synchronization between calls. Every output must equal, bit for bit, the
  same call on the default engine: the wire bits do not depend on which
  block runs a tile.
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

**bench** times ``FlyQuickRsAg`` against the stock collectives on the same
inputs (``--operation``):

* ``rs``: reduce-scatter of a ``[T, H]`` bf16 partial into ``[T/W, H]``.
* ``ag``: all-gather of a ``[T/W, H]`` block into ``[T, H]``.
* ``rs_ag``: a reduce-scatter and then an all-gather of its result, the pair
  a sequence-parallel layer runs. Its reference is the all-reduce of the same
  ``[T, H]``, the lower bound for the pair.

Candidates:

* ``rccl``: ``dist.reduce_scatter_tensor`` / ``all_gather_into_tensor``.
* ``car``: aiter's HIP ``CustomAllreduce`` reduce-scatter and all-gather
  (``custom_reduce_scatter`` / ``custom_all_gather``), the kernels production
  dispatch picks over RCCL where its size gates accept the payload. It is
  captured under ``graph_capture()``, as production captures it. Absent from a
  row where a gate declines the payload, and with ``--no-car``.
* ``fly_<level>``: ``FlyQuickRsAg`` at each level of ``--level``. ``RAW``
  is an all-gather level only: it gathers the bf16 shard's bytes.
* ``fly_ar_<codec>`` (``rs_ag`` only): ``FlyQuickAllReduce`` mesh, Lamport.

With ``--eager``, each candidate is also timed as eager calls, the way an
eager sequence-parallel layer calls it: per round, an aligning call and then
``EAGER_CALLS`` back-to-back calls between two HIP events, host overhead
included. Reported as ``<name> eager us``, same median and maximum.

Busbw (the ``GB/s`` columns) is ``(W-1)/W * S / t`` for ``rs`` and ``ag``,
where ``S`` is the full tensor's bytes; the pair moves twice that.
"""

import argparse
import itertools
import os
import statistics
import sys
from multiprocessing import get_context

# The repo root for ``aiter``, this directory for ``flydsl_collectives_bench``.
_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
for _path in (_REPO_ROOT, _HERE):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import flydsl_collectives_bench as fab  # noqa: E402
import torch  # noqa: E402

import aiter  # noqa: E402
from aiter import dtypes  # noqa: E402
from aiter.dist.parallel_state import (  # noqa: E402
    destroy_distributed_environment,
    destroy_model_parallel,
    ensure_model_parallel_initialized,
    get_tp_group,
    init_distributed_environment,
    set_custom_all_reduce,
)
from aiter.dist.utils import (  # noqa: E402
    get_distributed_init_method,
    get_ip,
    get_open_port,
)

# Relative L2 bounds of sglang's QuickRsAg tests, per level.
TOLERANCE = {"FP": 0.0, "INT8": 0.03, "INT6": 0.08, "INT4": 0.3}
LEVELS = ("FP", "INT8", "INT6", "INT4", "RAW")
# (rows per rank, hidden)
SHAPES = ((37, 960), (37, 2048), (512, 4608))
HALO_ROWS = 5
# Segments of the stacked all-gather.
STACK_N = 3
SEQ_ITERS = 20
# gridcap: a partial last tile at every TP, and a whole one (but with a halo).
GRIDCAP_SHAPES = (SHAPES[0], SHAPES[-1])
GRIDCAP_ROUNDS = 2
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

OPERATIONS = ("rs", "ag", "rs_ag")
VERIFY_TPS = [2, 4, 8]
BENCH_TPS = [8]
AR_CODEC = {"FP": "fp16", "INT6": "int6", "INT4": "int4"}
# bench (tokens, hidden)
BENCH_SHAPES = (
    (64, 4608),
    (512, 4608),
    (2048, 4608),
    (4096, 4608),
    (8192, 4608),
    (16384, 4608),
    (1640, 2560),
    (4096, 2560),
    (16384, 2560),
)
BENCH_SPAWN_TIMEOUT_S = 3600
# Back-to-back eager calls per timed sample (``--eager``).
EAGER_CALLS = 100


def _inputs(tp, rows, hidden, seed, device, integer=False):
    """Every rank's input, the same on every rank."""
    out = []
    for r in range(tp):
        g = torch.Generator(device=device).manual_seed(seed * 131 + r)
        if integer:
            x = torch.randint(-8, 9, (rows, hidden), generator=g, device=device)
        else:
            x = torch.randn((rows, hidden), generator=g, device=device)
        out.append(x.to(torch.bfloat16))
    return out


def _raw_inputs(tp, rows, cols, seed, device, dtype):
    """Every rank's ``[rows, cols]`` *dtype* input, all ones (the inbox
    sentinel) in about a third of its elements and in every seventh row."""
    g = torch.Generator(device=device).manual_seed(seed)
    info = torch.iinfo(dtype)
    xs = []
    for _ in range(tp):
        x = torch.randint(
            info.min, info.max, (rows, cols), generator=g, dtype=dtype, device=device
        )
        ones = torch.rand((rows, cols), generator=g, device=device) < 0.33
        x[ones] = -1 if info.min < 0 else info.max
        x[::7] = -1 if info.min < 0 else info.max
        xs.append(x)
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
            ok &= torch.equal(o[rows : rows + h], bits[1][h : 2 * h])
        else:
            prev = bits[r - 1]
            prev_own_tail = prev[rows - h : rows] if r == 1 else prev[rows : rows + h]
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


def _grid_cap(eng, m, group, *, level, rank, tp, device):
    """Bit mismatches, per shape of ``GRIDCAP_SHAPES``, of the ``gridcap``
    case's calls on a one-block engine against the same calls on *eng*."""
    bad = []
    with m.FlyQuickRsAg(
        group, eng.max_bytes, level=level, device=device, grid_cap=1
    ) as one:
        assert one.grid == 1
        for rows, hidden in GRIDCAP_SHAPES:
            lo, hi = rank * rows, (rank + 1) * rows
            h = min(HALO_ROWS, rows)
            outs = ([], [])
            for rnd in range(GRIDCAP_ROUNDS):
                seed = 3000 + rows + hidden + rnd
                xs = _inputs(tp, rows * tp, hidden, seed, device)
                xr = _raw_inputs(tp, rows * tp, hidden // 2, seed, device, torch.int32)
                shard = xs[rank][lo:hi].contiguous()
                stk = torch.stack([xs[(rank + j) % tp][lo:hi] for j in range(STACK_N)])
                raw = xr[rank][lo:hi].contiguous()
                for e, (engine, got) in enumerate(zip((eng, one), outs)):
                    late = rank == (rnd + e) % tp
                    calls = (
                        (engine.reduce_scatter, (xs[rank],), {}),
                        (engine.reduce_scatter, (xs[rank],), {"halo_rows": h}),
                        (engine.all_gather, (shard,), {}),
                        (engine.all_gather, (stk,), {}),
                        (engine.all_gather, (raw,), {"level": m.RAW}),
                    )
                    for fn, args, kw in calls:
                        if late:
                            torch.cuda._sleep(LATE_CYCLES)
                        got.append(fn(*args, **kw))
            torch.cuda.synchronize()
            bad.append(
                sum(
                    int((a.view(torch.uint8) != b.view(torch.uint8)).sum())
                    for a, b in zip(*outs)
                )
            )
    return bad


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
        "halo": [
            lambda o, x=x: eng.reduce_scatter(x[rank], o, halo_rows=h) for x in xs
        ],
        "ag": [
            lambda o, x=x: eng.all_gather(x[rank][lo:hi].contiguous(), o) for x in xs
        ],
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
    outs = {
        k: torch.empty(sh, dtype=dt, device=device) for k, (sh, dt) in shapes.items()
    }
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


def _verify_worker(*, rank, tp, init_method, cases):
    import torch.distributed as dist

    from aiter.ops.flydsl import quick_rs_ag as m

    import faulthandler
    import sys

    faulthandler.enable()
    faulthandler.dump_traceback_later(
        int(os.environ.get("RSAG_DUMP_S", "240")), repeat=True
    )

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
            rows_out.append(
                dict(case="refused", level="-", shape=(0, 0), err=0.0, ok=ok)
            )
        if "RAW" in cases["levels"] and cases["regular"]:
            eng = next(iter(engines.values()))
            for rows, hidden in cases["shapes"]:
                _log(f"RAW {rows}x{hidden}")
                lo, hi = rank * rows, (rank + 1) * rows
                # As many bytes per row as the bf16 cases.
                xs = _raw_inputs(
                    tp, rows * tp, hidden // 2, rows + hidden, device, torch.int32
                )
                out = eng.all_gather(xs[rank][lo:hi].contiguous(), level=m.RAW)
                torch.cuda.synchronize()
                want = torch.cat(
                    [x[r * rows : (r + 1) * rows] for r, x in enumerate(xs)]
                )
                ok = _same_on_all_ranks(out) and torch.equal(out, want)
                rows_out.append(
                    dict(case="raw", level="RAW", shape=(rows, hidden), err=0.0, ok=ok)
                )
                # Stacked bytes.
                sets = [
                    _raw_inputs(
                        tp, rows * tp, 2 * hidden, 9000 + rows + i, device, torch.uint8
                    )
                    for i in range(STACK_N)
                ]
                mine = torch.stack(
                    [sets[i][rank][lo:hi] for i in range(STACK_N)]
                ).contiguous()
                out = eng.all_gather(mine, level=m.RAW)
                torch.cuda.synchronize()
                want = torch.stack(
                    [
                        torch.cat(
                            [sets[i][r][r * rows : (r + 1) * rows] for r in range(tp)]
                        )
                        for i in range(STACK_N)
                    ]
                )
                ok = _same_on_all_ranks(out) and torch.equal(out, want)
                rows_out.append(
                    dict(
                        case="raw_stacked",
                        level="RAW",
                        shape=(rows, hidden),
                        err=0.0,
                        ok=ok,
                    )
                )

        stress_runs = engines.items() if cases["stress"] else ()
        for name, eng in stress_runs:
            for rows, hidden in STRESS_SHAPES:
                _log(f"stress {name} {rows}x{hidden}")
                bad = _stress(
                    eng,
                    m,
                    rank=rank,
                    tp=tp,
                    iters=cases["stress"],
                    rows=rows,
                    hidden=hidden,
                    device=device,
                    seed=rows + hidden,
                    log=_log,
                )
                rows_out.append(
                    dict(
                        case="stress",
                        level=name,
                        shape=(rows, hidden),
                        err=float(bad),
                        ok=bad == 0,
                    )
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
                rows_out.append(
                    dict(case="rs", level=name, shape=(rows, hidden), err=err, ok=ok)
                )

                # rs_int
                if name == "FP":
                    xi = _inputs(tp, full_rows, hidden, 7, device, integer=True)
                    out = eng.reduce_scatter(xi[rank])
                    torch.cuda.synchronize()
                    want = sum(x.float() for x in xi)[lo:hi].to(torch.bfloat16)
                    rows_out.append(
                        dict(
                            case="rs_int",
                            level=name,
                            shape=(rows, hidden),
                            err=0.0,
                            ok=torch.equal(out, want),
                        )
                    )

                # ag
                shard = xs[rank][lo:hi].contiguous()
                out = eng.all_gather(shard)
                torch.cuda.synchronize()
                want = torch.cat(
                    [x[r * rows : (r + 1) * rows] for r, x in enumerate(xs)]
                )
                same = _same_on_all_ranks(out)
                if name == "FP":
                    ok = torch.equal(out, want)
                    err = _rel_l2(out, want)
                else:
                    err = _rel_l2(out, want)
                    ok = err <= tol
                rows_out.append(
                    dict(
                        case="ag",
                        level=name,
                        shape=(rows, hidden),
                        err=err,
                        ok=ok and same,
                    )
                )

                # stacked: n segments per rank, gathered segment-major.
                # Rank r's segment i is rows [r*rows, (r+1)*rows) of input set i.
                sets = [
                    _inputs(tp, full_rows, hidden, 5000 + rows + i, device)
                    for i in range(STACK_N)
                ]
                mine = torch.stack(
                    [sets[i][rank][lo:hi] for i in range(STACK_N)]
                ).contiguous()
                out = eng.all_gather(mine)
                torch.cuda.synchronize()
                want = torch.stack(
                    [
                        torch.cat(
                            [sets[i][r][r * rows : (r + 1) * rows] for r in range(tp)]
                        )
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
                    dict(
                        case="stacked",
                        level=name,
                        shape=(rows, hidden),
                        err=err,
                        ok=ok and same,
                    )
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
                rows_out.append(
                    dict(
                        case="halo",
                        level=name,
                        shape=(rows, hidden),
                        err=err,
                        ok=bool(ok),
                    )
                )

                # nan
                xn = [_with_nans(x, r) for r, x in enumerate(xs)]
                out = eng.reduce_scatter(xn[rank])
                ag = eng.all_gather(xn[rank][lo:hi].contiguous())
                out_h = eng.reduce_scatter(xn[rank], halo_rows=h)
                torch.cuda.synchronize()
                ok_rs, err_rs = _matches_but_nans(
                    out, _sum_rank_order(xn)[lo:hi], name, tol
                )
                want = torch.cat(
                    [x[r * rows : (r + 1) * rows] for r, x in enumerate(xn)]
                )
                ok_ag, err_ag = _matches_but_nans(ag, want, name, tol)
                # Collectives first: a rank must not skip one another enters.
                same = _same_on_all_ranks(ag.view(torch.uint8))
                alls = [torch.empty_like(out_h) for _ in range(tp)]
                dist.all_gather(alls, out_h)
                halo_ok = _halo_rows_match(alls, rows, h)
                ok = ok_rs and ok_ag and same and halo_ok
                if not ok:
                    _log(
                        f"nan {name} {rows}x{hidden}: rs {ok_rs} ag {ok_ag} same {same} halo {halo_ok}"
                    )
                rows_out.append(
                    dict(
                        case="nan",
                        level=name,
                        shape=(rows, hidden),
                        err=max(err_rs, err_ag),
                        ok=ok,
                    )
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
                rows_out.append(
                    dict(
                        case="staged", level=name, shape=(rows, hidden), err=0.0, ok=ok
                    )
                )

            # seq: back to back, rank 0 late on every call.
            rows, hidden = cases["shapes"][-1]
            full_rows = rows * tp
            outs, wants, raws = [], [], []
            for it in range(SEQ_ITERS):
                for j, op in enumerate(SEQ_PATTERN):
                    seed = 1000 + it * 17 + j
                    lo, hi = rank * rows, (rank + 1) * rows
                    if op == "raw":
                        xr = _raw_inputs(
                            tp, full_rows, hidden // 2, seed, device, torch.int32
                        )
                    else:
                        xs = _inputs(tp, full_rows, hidden, seed, device)
                    if rank == 0:
                        torch.cuda._sleep(LATE_CYCLES)
                    if op == "raw":
                        raws.append(
                            (
                                eng.all_gather(
                                    xr[rank][lo:hi].contiguous(), level=m.RAW
                                ),
                                torch.cat(
                                    [
                                        x[r * rows : (r + 1) * rows]
                                        for r, x in enumerate(xr)
                                    ]
                                ),
                            )
                        )
                    elif op == "rs":
                        outs.append(eng.reduce_scatter(xs[rank]))
                        wants.append(_sum_rank_order(xs)[lo:hi])
                    else:
                        outs.append(eng.all_gather(xs[rank][lo:hi].contiguous()))
                        wants.append(
                            torch.cat(
                                [x[r * rows : (r + 1) * rows] for r, x in enumerate(xs)]
                            )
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
            rows_out.append(
                dict(case="seq", level=name, shape=(rows, hidden), err=worst, ok=ok)
            )

            # gridcap: the same calls on one block, bit for bit.
            _log(f"gridcap {name}")
            bad = _grid_cap(
                eng, m, gloo, level=level_of[name], rank=rank, tp=tp, device=device
            )
            for (rows, hidden), b in zip(GRIDCAP_SHAPES, bad):
                rows_out.append(
                    {
                        "case": "gridcap",
                        "level": name,
                        "shape": (rows, hidden),
                        "err": float(b),
                        "ok": b == 0,
                    }
                )
        for eng in engines.values():
            eng.close()
    finally:
        dist.destroy_process_group()
    return rows_out


def _time_eager(thunks, group, *, rounds, calls=EAGER_CALLS):
    """Microseconds per eager call of each thunk on this rank: per round, in
    rotated order, a barrier, one aligning call, then *calls* calls between
    two events; the median of the rounds."""
    import torch.distributed as dist

    names = list(thunks)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples = {n: [] for n in names}
    for r in range(rounds):
        k = r % len(names)
        for name in names[k:] + names[:k]:
            fn = thunks[name]
            torch.cuda.synchronize()
            dist.barrier(group=group)
            fn()
            start.record()
            for _ in range(calls):
                fn()
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end) * 1e3 / calls)
    return {n: statistics.median(v) for n, v in samples.items()}


def _car_ag(ca, shard, last):
    """``CustomAllreduce``'s all-gather of *shard*, as production calls it. Its
    result is a new tensor each call; ``last["car"]["out"]`` is the latest."""
    holder = last["car"] = {}

    def thunk():
        holder["out"] = ca.custom_all_gather(shard)

    return thunk


def _car_pair(ca, full, mid, last):
    """``CustomAllreduce``'s reduce-scatter of *full* into *mid*, then its
    all-gather of *mid*, as ``_car_ag``."""
    holder = last["car"] = {}

    def thunk():
        ca.custom_reduce_scatter(full, mid, 0)
        holder["out"] = ca.custom_all_gather(mid)

    return thunk


def _bench_worker(
    *, rank, tp, init_method, shapes, operations, levels, reps, rounds, eager, car
):
    import torch.distributed as dist

    from aiter.ops.flydsl import quick_rs_ag as m
    from aiter.ops.flydsl.quick_allreduce import FlyQuickAllReduce

    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    # Join a TP group as production does, with ``CustomAllreduce`` built for
    # the ``car`` candidate. This test builds its own FlyDSL engines, so the
    # dispatcher must not build more.
    os.environ["AITER_FLY_AR"] = "0"
    os.environ["AITER_QUICK_REDUCE_QUANTIZATION"] = "NONE"
    os.environ.pop("AITER_FLY_RS_AG", None)
    set_custom_all_reduce(car)
    init_distributed_environment(
        world_size=tp, rank=rank, distributed_init_method=init_method
    )
    ensure_model_parallel_initialized(tp, 1)
    tp_group = get_tp_group()
    gloo = tp_group.cpu_group
    ca = tp_group.device_communicator.ca_comm if car else None
    if ca is not None and ca.disabled:
        ca = None
    level_of = {"FP": m.FP, "INT8": m.INT8, "INT6": m.INT6, "INT4": m.INT4}
    max_bytes = max(t * h for t, h in shapes) * 2
    rsag = {
        lv: m.FlyQuickRsAg(gloo, max_bytes, level=level_of[lv], device=device)
        for lv in levels
        if lv != "RAW"
    }
    # RAW is a per-call all-gather level: it runs on the first engine (or one
    # of its own when it is the only level).
    raw_eng = None
    if "RAW" in levels:
        raw_eng = next(iter(rsag.values()), None) or m.FlyQuickRsAg(
            gloo, max_bytes, level=m.FP, device=device
        )
    ar = {}
    if "rs_ag" in operations:
        for lv in levels:
            codec = AR_CODEC.get(lv)
            if codec is None or codec in ar:
                continue
            ar[codec] = FlyQuickAllReduce(
                group=gloo,
                device=device,
                rank=rank,
                world_size=tp,
                algorithm="mesh",
                rs_codec=codec,
                ag_codec=codec,
                handshake="lamport",
                min_bytes=0,
            )

    rows = []
    for op, (tokens, hidden) in itertools.product(operations, shapes):
        if tokens % tp:
            continue
        s = tokens // tp
        g = torch.Generator(device="cpu").manual_seed(tokens * 7 + hidden + rank)
        full = torch.randn((tokens, hidden), generator=g).to(torch.bfloat16).to(device)
        # The fp32 sum of every rank's partial, for grading.
        total = full.float().clone()
        dist.all_reduce(total)
        shard = full[rank * s : (rank + 1) * s].contiguous()
        if op == "ag":
            ref = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
            dist.all_gather_into_tensor(ref, shard)
        elif op == "rs":
            ref = total[rank * s : (rank + 1) * s]
        else:
            ref = total

        thunks, outs, last = {}, {}, {}
        if op == "rs":
            o = torch.empty((s, hidden), dtype=torch.bfloat16, device=device)
            thunks["rccl"] = lambda o=o: dist.reduce_scatter_tensor(o, full)
            outs["rccl"] = o
            if ca is not None and ca.should_custom_rs(full, 0):
                o = torch.empty((s, hidden), dtype=torch.bfloat16, device=device)
                thunks["car"] = lambda o=o: ca.custom_reduce_scatter(full, o, 0)
                outs["car"] = o
            for lv, eng in rsag.items():
                o = torch.empty((s, hidden), dtype=torch.bfloat16, device=device)
                thunks[f"fly_{lv}"] = lambda o=o, eng=eng: eng.reduce_scatter(full, o)
                outs[f"fly_{lv}"] = o
        elif op == "ag":
            o = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
            thunks["rccl"] = lambda o=o: dist.all_gather_into_tensor(o, shard)
            outs["rccl"] = o
            if ca is not None and ca.should_custom_ag(shard):
                # custom_all_gather returns a new tensor each call; keep the
                # last one, which is where the graph's replay writes.
                thunks["car"] = _car_ag(ca, shard, last)
            for lv, eng in rsag.items():
                o = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
                thunks[f"fly_{lv}"] = lambda o=o, eng=eng: eng.all_gather(shard, o)
                outs[f"fly_{lv}"] = o
            if raw_eng is not None:
                o = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
                thunks["fly_RAW"] = lambda o=o: raw_eng.all_gather(
                    shard, o, level=m.RAW
                )
                outs["fly_RAW"] = o
        else:
            mid = torch.empty((s, hidden), dtype=torch.bfloat16, device=device)
            o = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)

            def _rccl_pair(o=o, mid=mid):
                dist.reduce_scatter_tensor(mid, full)
                dist.all_gather_into_tensor(o, mid)

            thunks["rccl"] = _rccl_pair
            outs["rccl"] = o
            if (
                ca is not None
                and ca.should_custom_rs(full, 0)
                and ca.should_custom_ag(mid)
            ):
                thunks["car"] = _car_pair(ca, full, mid, last)
            for lv, eng in rsag.items():
                mid = torch.empty((s, hidden), dtype=torch.bfloat16, device=device)
                o = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)

                def _fly_pair(o=o, mid=mid, eng=eng):
                    eng.reduce_scatter(full, mid)
                    eng.all_gather(mid, o)

                thunks[f"fly_{lv}"] = _fly_pair
                outs[f"fly_{lv}"] = o
            for codec, eng in ar.items():
                o = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
                thunks[f"fly_ar_{codec}"] = lambda o=o, eng=eng: eng.allreduce(full, o)
                outs[f"fly_ar_{codec}"] = o

        # ``graph_capture()`` is a collective when CustomAllreduce is built, so
        # every rank captures the same candidates in the same order.
        graphs = {n: fab.capture(fn) for n, fn in thunks.items()}
        for name, holder in last.items():
            outs[name] = holder["out"]
        us = fab.time_graphs(graphs, gloo, reps=reps, rounds=rounds)
        for name, gr in graphs.items():
            fab.graded_replay(gr, outs[name], gloo)
        res = {
            name: {"us": us[name], "sqnr_db": fab.sqnr_db(outs[name], ref)}
            for name in graphs
        }
        if eager:
            for name, e_us in _time_eager(thunks, gloo, rounds=rounds).items():
                res[name]["eager_us"] = e_us
        rows.append(dict(op=op, tokens=tokens, hidden=hidden, res=res))
        del graphs
    engines = list(rsag.values()) + list(ar.values())
    if raw_eng is not None and raw_eng not in engines:
        engines.append(raw_eng)
    torch.cuda.synchronize()
    dist.barrier(group=gloo)
    for eng in engines:
        eng.close()
    destroy_model_parallel()
    destroy_distributed_environment()
    return rows


def _bench_rows(per_rank, tp, gfx):
    """The bench rows of every rank's results: the slowest rank's time and the
    worst SQNR of each candidate, its busbw, and its speed-up over RCCL."""
    rows = []
    for i, row in enumerate(per_rank[0]):
        full_bytes = row["tokens"] * row["hidden"] * 2
        moved = (tp - 1) / tp * full_bytes * (2 if row["op"] == "rs_ag" else 1)
        out = {
            "operation": row["op"],
            "gfx": gfx,
            "tp": tp,
            "tokens": row["tokens"],
            "hidden": row["hidden"],
            "KiB": full_bytes / 1024,
        }
        base = car_us = None
        for name in row["res"]:
            got = fab.collapse([r[i]["res"][name] for r in per_rank])
            del got["variant"]
            for field, v in got.items():
                out[f"{name} {field}"] = v
            out[f"{name} GB/s"] = moved / got["us"] / 1e3
            if "eager_us" in row["res"][name]:
                out[f"{name} eager us"] = max(
                    r[i]["res"][name]["eager_us"] for r in per_rank
                )
            if name == "rccl":
                base = got["us"]
            else:
                out[f"{name} vs rccl"] = fab.speedup(base, got["us"])
            if name == "car":
                car_us = got["us"]
            elif car_us is not None and name != "rccl":
                out[f"{name} vs car"] = fab.speedup(car_us, got["us"])
        rows.append(out)
    return rows


def _bench(args, tps, link):
    from aiter.jit.utils.chip_info import get_gfx

    from aiter.ops.flydsl.quick_rs_ag import FlyQuickRsAg

    operations = args.operation or list(OPERATIONS)
    shapes = BENCH_SHAPES if args.mnk is None else tuple(tuple(x) for x in args.mnk)
    rows = []
    for tp in tps:
        if not FlyQuickRsAg.supported(tp):
            print(f"skip tp={tp}: quick RS/AG needs gfx950 over xGMI")
            continue
        per_rank = _spawn(
            tp,
            _bench_worker,
            BENCH_SPAWN_TIMEOUT_S,
            shapes=shapes,
            operations=operations,
            levels=args.level,
            reps=args.reps,
            rounds=args.rounds,
            eager=args.eager,
            car=not args.no_car,
        )
        rows += _bench_rows(per_rank, tp, get_gfx())
    tables = []
    for op in operations:
        op_rows = [r for r in rows if r["operation"] == op]
        names = [
            c[: -len(" us")]
            for c in (op_rows[0] if op_rows else ())
            if c.endswith(" us") and not c.endswith((" spread us", " eager us"))
        ]
        tables += fab.bench_tables(
            op_rows,
            candidates=names,
            title=f"FlyQuickRsAg {op}",
            geomean=[f"{n} vs rccl" for n in names if n != "rccl"]
            + [
                f"{n} vs car"
                for n in names
                if "car" in names and n not in ("rccl", "car")
            ],
        )
    for title, df in tables:
        aiter.logger.info("%s (markdown):\n%s", title, fab.to_markdown(df))
    header = fab.provenance(
        args,
        link,
        [
            "- rccl: `reduce_scatter_tensor` / `all_gather_into_tensor`; rs_ag "
            "adds `fly_ar_<codec>`, the Lamport mesh all-reduce, as the lower bound",
            "- car: aiter `CustomAllreduce` `custom_reduce_scatter` / "
            "`custom_all_gather`, as production dispatch calls them; absent "
            "where its size gates decline the payload",
            "- `X vs rccl` is `rccl us / X us` (`X vs car` likewise): above 1.0 "
            "the candidate is faster",
        ],
    )
    fab.write_outputs(args, "FlyQuickRsAg bench", header, tables, rows)


def _spawn(tp, worker, timeout_s, **kw):
    init_method = get_distributed_init_method(get_ip(), get_open_port())
    pool = get_context("spawn").Pool(processes=tp)
    try:
        futs = [
            pool.apply_async(
                worker, kwds=dict(rank=r, tp=tp, init_method=init_method, **kw)
            )
            for r in range(tp)
        ]
        return [f.get(timeout=timeout_s) for f in futs]
    finally:
        pool.terminate()
        pool.join()


def _verify(args, tps):
    from aiter.ops.flydsl.quick_rs_ag import FlyQuickRsAg

    # --stress and --large pick their cases alone; --extended adds both.
    regular = not (args.stress or args.large)
    stress = args.stress or args.extended
    large = args.large or args.extended
    failed = 0
    for tp in tps:
        if not FlyQuickRsAg.supported(tp):
            print(f"skip tp={tp}: quick RS/AG needs gfx950 over xGMI")
            continue
        if not (regular or stress) and tp == 2:
            print("skip tp=2: the large case needs TP4 or TP8")
            continue
        per_rank = _spawn(
            tp,
            _verify_worker,
            SPAWN_TIMEOUT_S,
            cases=dict(
                levels=args.level,
                shapes=SHAPES,
                regular=regular,
                stress=(args.stress_iters or STRESS_ITERS) if stress else 0,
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
            print(
                f"| {row['case']} | {row['level']} | {shape} | {err:.4g} | {'yes' if ok else '**NO**'} |"
            )
    print(f"\n{failed} failed")
    raise SystemExit(1 if failed else 0)


def main():
    from aiter.ops.flydsl.collectives_shared_policy import detect_link
    from aiter.ops.flydsl.comm_collectives_host_shared import SUPPORTED_WORLDS

    ap = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter, description=__doc__
    )
    ap.add_argument(
        "--tp",
        type=int,
        nargs="+",
        default=None,
        help=f"World sizes. Default {VERIFY_TPS} for verify, {BENCH_TPS} for bench.",
    )
    ap.add_argument("--level", nargs="+", default=list(LEVELS), choices=LEVELS)
    ap.add_argument(
        "-s",
        "--mnk",
        type=dtypes.str2tuple,
        nargs="*",
        default=None,
        help="bench: (tokens, hidden) pairs. Default: BENCH_SHAPES.\n"
        "    e.g.: -s 4096,4608 2048,2560",
    )
    ap.add_argument(
        "--operation",
        nargs="+",
        default=None,
        choices=OPERATIONS,
        help="bench: the operations to time. Default every one.",
    )
    ap.add_argument("--eager", action="store_true", help="bench: also time eager calls")
    ap.add_argument(
        "--no-car",
        action="store_true",
        help="bench: leave out the CustomAllreduce reduce-scatter and all-gather\n"
        "(and the IPC pools it allocates).",
    )
    ap.add_argument(
        "--extended",
        action="store_true",
        help="verify: add the stress and large cases to the run",
    )
    ap.add_argument(
        "--stress", action="store_true", help="verify: run the stress case only"
    )
    ap.add_argument(
        "--large",
        action="store_true",
        help="verify: run the ~4 GiB stacked gather only (TP4, TP8)",
    )
    ap.add_argument(
        "--stress-iters",
        type=int,
        default=None,
        help=f"verify: calls per level and shape of the stress case. Default {STRESS_ITERS}.",
    )
    fab.add_bench_args(ap, candidates=False, baselines=False)
    args = ap.parse_args()
    fab.check_bench_args(ap, args)
    bench = args.scenario == "bench"
    only = (
        (
            ("-s/--mnk", args.mnk),
            ("--operation", args.operation),
            ("--eager", args.eager),
            ("--no-car", args.no_car),
        )
        if not bench
        else (
            ("--extended", args.extended),
            ("--stress", args.stress),
            ("--large", args.large),
            ("--stress-iters", args.stress_iters),
        )
    )
    for flag, val in only:
        if val not in (None, False):
            ap.error(f"{flag} is not an option of --scenario {args.scenario}")

    tps = fab.select_world_sizes(
        args.tp or (BENCH_TPS if bench else VERIFY_TPS),
        explicit=bool(args.tp),
        n_gpu=fab.gpu_count(),
        supported=SUPPORTED_WORLDS,
    )
    if bench:
        _bench(args, tps, detect_link())
    else:
        _verify(args, tps)


if __name__ == "__main__":
    main()
