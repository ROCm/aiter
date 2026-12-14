"""ws8-stall experiment: per-op latency time series at TP 2/4/8 (diagnostic only).

Rounds of fresh process groups (ws 2, 4, 8 by default, like the multi-GPU tests,
which spawn new ranks per world size). In each group every rank loops over three
host-synchronized ops for a fixed time:
  local  x.add_(1) on the rank's own GPU: no cross-GPU dependency. Slow here
         means this rank's queues are stalled (eviction, time slicing).
  car    tensor_model_parallel_all_reduce of --nbytes (8 KB: the lamport
         one-shot path that ran at ~54 ms/op in slow CI jobs).
  rccl   dist.all_reduce of the same size on the device group.

Prints with UTC wall-clock times so lines line up with monitor.py:
  [probe] ... INIT    spawn -> distributed init -> first op, slowest rank
  [probe] ... BUCKET  one line per second: per op kind, the worst rank's p50 and
                      max in us; SLOW when any p50 exceeds --slow-us; for SLOW
                      buckets the ranks (= GPUs) whose local op was slow
  [probe] ... SUMMARY slow buckets per world size
Always exits 0 unless a rank fails or hangs (it is a measurement, not a test).
"""

import argparse
import datetime as dt
import os
import statistics
import time
from multiprocessing import get_context

KINDS = ("local", "car", "rccl")


def utc(t=None):
    t = time.time() if t is None else t
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%H:%M:%S.%f")[:-3]


def log(kind, msg, t=None):
    print(f"[probe] {utc(t)} {kind} {msg}", flush=True)


def worker(ws, rank, init_method, seconds, nbytes):
    t_spawn = time.time()
    import torch
    import torch.distributed as dist

    from aiter.dist.communication_op import tensor_model_parallel_all_reduce
    from aiter.dist.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
        ensure_model_parallel_initialized,
        get_tp_group,
        init_distributed_environment,
        set_custom_all_reduce,
    )

    torch.cuda.set_device(rank)
    set_custom_all_reduce(True)
    init_distributed_environment(
        world_size=ws, rank=rank, distributed_init_method=init_method
    )
    ensure_model_parallel_initialized(ws, 1)
    grp = get_tp_group()
    t_init = time.time()

    n = nbytes // 2
    x = torch.ones(n, dtype=torch.bfloat16, device="cuda")
    y = torch.ones(n, dtype=torch.bfloat16, device="cuda")
    z = torch.zeros(n, dtype=torch.bfloat16, device="cuda")
    ops = {
        "local": lambda: z.add_(1),
        "car": lambda: tensor_model_parallel_all_reduce(x),
        "rccl": lambda: dist.all_reduce(y, group=grp.device_group),
    }
    for fn in ops.values():
        fn()
    torch.cuda.synchronize()
    t_first = time.time()

    stop = torch.zeros(1, dtype=torch.int32)
    grp.barrier()
    start = time.time()
    samples = {k: {} for k in KINDS}
    it = 0
    while True:
        for k, fn in ops.items():
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            us = (time.perf_counter() - t0) * 1e6
            samples[k].setdefault(int(time.time() - start), []).append(us)
        it += 1
        if it % 10 == 0:  # rank 0 decides, so every rank runs the same op count
            if rank == 0:
                stop[0] = int(time.time() - start >= seconds)
            dist.broadcast(stop, src=0, group=grp.cpu_group)
            if stop[0]:
                break
    torch.cuda.synchronize()
    grp.barrier()
    destroy_model_parallel()
    destroy_distributed_environment()

    stats = {
        k: {b: (statistics.median(v), max(v), len(v)) for b, v in samples[k].items()}
        for k in KINDS
    }
    return {
        "rank": rank,
        "t_spawn": t_spawn,
        "t_init": t_init,
        "t_first": t_first,
        "start": start,
        "iters": it,
        "stats": stats,
    }


def run_world(ws, rnd, seconds, nbytes, slow_us):
    from aiter.dist.utils import get_distributed_init_method, get_ip, get_open_port

    init_method = get_distributed_init_method(get_ip(), get_open_port())
    t_launch = time.time()
    log("WORLD", f"round {rnd} ws{ws} launching {ws} ranks")
    with get_context("spawn").Pool(processes=ws) as pool:
        jobs = [
            pool.apply_async(worker, (ws, r, init_method, seconds, nbytes))
            for r in range(ws)
        ]
        res = [j.get(timeout=seconds * 20 + 900) for j in jobs]
    res.sort(key=lambda r: r["rank"])

    spawn = max(r["t_spawn"] for r in res) - t_launch
    init = max(r["t_init"] - r["t_spawn"] for r in res)
    first = max(r["t_first"] - r["t_init"] for r in res)
    log("INIT", f"round {rnd} ws{ws} spawn {spawn:.1f}s init {init:.1f}s "
        f"first-op {first:.1f}s iters {res[0]['iters']}")

    start = res[0]["start"]
    buckets = sorted({b for r in res for b in r["stats"]["car"]})
    slow = 0
    for b in buckets:
        parts, is_slow, slow_local = [], False, []
        for k in KINDS:
            cells = [(r["stats"][k][b], r["rank"]) for r in res if b in r["stats"][k]]
            if not cells:  # ops of ~1 s leave some seconds without a sample
                parts.append(f"{k} -")
                continue
            (p50, _, _), worst = max(cells, key=lambda c: c[0][0])
            mx = max(c[0][1] for c in cells)
            nops = min(c[0][2] for c in cells)
            parts.append(f"{k} p50 {p50:.0f} max {mx:.0f} (r{worst}, n{nops})")
            is_slow |= p50 > slow_us
            if k == "local":
                slow_local = [c[1] for c in cells if c[0][0] > slow_us]
        tag = "SLOW" if is_slow else "ok"
        extra = f" local-slow ranks {slow_local}" if slow_local else ""
        log("BUCKET", f"round {rnd} ws{ws} t+{b:02d}s {tag} | " + " | ".join(parts) + extra,
            t=start + b)
        slow += is_slow
    return slow, len(buckets)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rounds", type=int, default=int(os.environ.get("WS8_PROBE_ROUNDS", 4)))
    ap.add_argument("--ws", type=int, nargs="*", default=[2, 4, 8])
    ap.add_argument("--seconds", type=float, default=10, help="per world below ws8")
    ap.add_argument("--seconds8", type=float, default=float(os.environ.get("WS8_PROBE_SECONDS8", 30)),
                    help="per ws8 world")
    ap.add_argument("--nbytes", type=int, default=8192)
    ap.add_argument("--slow-us", type=float, default=1000)
    args = ap.parse_args()

    import torch

    # build the JIT modules in this process first, so no rank times a build
    from aiter.ops import custom_all_reduce, quick_all_reduce
    custom_all_reduce.meta_size()
    quick_all_reduce.qr_max_size()

    ngpus = torch.cuda.device_count()
    totals = {}
    for rnd in range(1, args.rounds + 1):
        for ws in args.ws:
            if ws > ngpus:
                log("SKIP", f"ws{ws} needs {ws} GPUs, have {ngpus}")
                continue
            s, n = run_world(ws, rnd, args.seconds8 if ws == 8 else args.seconds,
                             args.nbytes, args.slow_us)
            a, b = totals.get(ws, (0, 0))
            totals[ws] = (a + s, b + n)
    log("SUMMARY", "slow buckets " + ", ".join(
        f"ws{ws} {s}/{n}" for ws, (s, n) in sorted(totals.items())))


if __name__ == "__main__":
    main()
