"""ws8-stall experiment: per-op latency and KFD queue evictions per world (diagnostic).

Each round runs fresh process groups ("worlds"), like the multi-GPU tests, which
spawn new ranks per world size. A world spec is  <ws>[@<gpus>][+<variant>]:
  4@4-7       ranks on GPUs 4..7 (default: GPUs 0..ws-1)
  4@0,1,4,5   ranks on GPUs 0, 1, 4, 5
  8+nothp     transparent huge pages off for the ranks (prctl PR_SET_THP_DISABLE)
  8+bind0     the ranks' host memory bound to NUMA node 0 (set_mempolicy MPOL_BIND)
The world order rotates every round, so drift in node state hits every spec alike,
and every world measures for the same --seconds.

In each world every rank loops over three host-synchronized ops:
  local  z.add_(1) on the rank's own GPU: no cross-GPU dependency
  car    tensor_model_parallel_all_reduce of --nbytes (8 KB: the lamport path)
  rccl   dist.all_reduce of the same size on the device group
and reads its own KFD SMI events on its GPU (queue eviction with the trigger,
restore, unmap from GPU, migration), which needs no privileges.

Output, with UTC times that line up with monitor.py:
  [probe] ... WORLD   round R w=<spec> launch
  [probe] ... INIT    spawn -> distributed init -> first op, slowest rank
  [probe] ... BUCKET  per second: per op kind the worst rank's p50/max (us); SLOW
                      when any p50 exceeds --slow-us; local-slow ranks
  [probe] ... KFD     evictions by trigger, evicted ms per rank, unmap and
                      migration triggers, summed over the world's ranks
  [probe] ... SUMMARY per spec: slow seconds and evicted ms/s per rank
Exits 0 unless a rank fails or hangs (it is a measurement, not a test).
"""

import argparse
import ctypes
import datetime as dt
import fcntl
import glob
import os
import select
import statistics
import struct
import threading
import time
from multiprocessing import get_context

KINDS = ("local", "car", "rccl")
DEFAULT_WORLDS = "2 4 4@4-7 4@0,1,4,5 8 8+nothp 8+bind0"

# KFD SMI events (include/uapi/linux/kfd_ioctl.h)
AMDKFD_IOC_SMI_EVENTS = 0xC0084B1F  # _IOWR('K', 0x1F, struct {u32 gpuid; u32 anon_fd;})
EV_MIGRATE_START, EV_QUEUE_EVICTION, EV_QUEUE_RESTORE, EV_UNMAP_FROM_GPU = 5, 9, 10, 11
EVICT_TRIGGER = {0: "svm", 1: "userptr", 2: "ttm", 3: "suspend", 4: "criu_ckpt",
                 5: "criu_restore"}
UNMAP_TRIGGER = {0: "mmu_notify", 1: "mmu_notify_migrate", 2: "unmap_from_cpu"}
MIGRATE_TRIGGER = {0: "prefetch", 1: "pagefault_gpu", 2: "pagefault_cpu",
                   3: "ttm_eviction"}


def utc(t=None):
    t = time.time() if t is None else t
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%H:%M:%S.%f")[:-3]


def log(kind, msg, t=None):
    print(f"[probe] {utc(t)} {kind} {msg}", flush=True)


def parse_spec(spec):
    variant = ""
    if "+" in spec:
        spec, variant = spec.split("+", 1)
    gpus = None
    if "@" in spec:
        spec, g = spec.split("@", 1)
        gpus = []
        for part in g.split(","):
            a, _, b = part.partition("-")
            gpus += list(range(int(a), int(b or a) + 1))
    ws = int(spec)
    gpus = gpus or list(range(ws))
    assert len(gpus) == ws, f"world spec needs {ws} GPUs, got {gpus}"
    assert variant in ("", "nothp", "bind0"), f"unknown variant {variant}"
    return ws, gpus, variant


def apply_variant(variant):
    """Set before torch is imported, so every later allocation follows it."""
    if not variant:
        return "none"
    libc = ctypes.CDLL(None, use_errno=True)
    if variant == "nothp":
        rc = libc.prctl(41, 1, 0, 0, 0)  # PR_SET_THP_DISABLE
    else:  # bind0
        mask = ctypes.c_ulong(1)
        rc = libc.syscall(238, 2, ctypes.byref(mask), 64)  # set_mempolicy(MPOL_BIND, {0})
    return f"{variant} ok" if rc == 0 else f"{variant} errno {ctypes.get_errno()}"


def visible_gpus():
    """(HIP index, KFD gpu_id) of each GPU this process sees as cuda:0, cuda:1, ...

    Resolves ROCR_VISIBLE_DEVICES (indices or GPU-<unique_id> UUIDs, as gpuq sets
    them) and then HIP_VISIBLE_DEVICES, so spec index i means "the i-th visible GPU".
    """
    topo = []  # (kfd node, gpu_id, uuid) in node order = physical GPU order
    for n in glob.glob("/sys/class/kfd/kfd/topology/nodes/*"):
        try:
            gid = int(open(n + "/gpu_id").read())
            props = dict(l.split()[:2] for l in open(n + "/properties") if l.strip())
        except (OSError, ValueError):
            continue
        if gid:
            uuid = "GPU-%016x" % int(props.get("unique_id", 0))
            topo.append((int(os.path.basename(n)), gid, uuid))
    topo.sort()
    rocr = [t[1] for t in topo]
    if os.environ.get("ROCR_VISIBLE_DEVICES"):
        by_uuid = {t[2].lower(): t[1] for t in topo}
        rocr = [rocr[int(e)] if e.isdigit() else by_uuid[e.lower()]
                for e in os.environ["ROCR_VISIBLE_DEVICES"].split(",")]
    hip = os.environ.get("HIP_VISIBLE_DEVICES") or os.environ.get("CUDA_VISIBLE_DEVICES")
    idx = [int(e) for e in hip.split(",")] if hip else list(range(len(rocr)))
    return [(i, rocr[i]) for i in idx]


class KfdEvents:
    """This process's KFD SMI events on one GPU: eviction/restore, unmap, migration."""

    def __init__(self, gid):
        self.err, self.fd, self.lines, self.stop = None, None, [], False
        try:
            kfd = os.open("/dev/kfd", os.O_RDWR | os.O_CLOEXEC)
            buf = bytearray(struct.pack("II", gid, 0))
            fcntl.ioctl(kfd, AMDKFD_IOC_SMI_EVENTS, buf, True)
            self.fd = struct.unpack("II", buf)[1]
            mask = sum(1 << (e - 1) for e in (EV_MIGRATE_START, EV_QUEUE_EVICTION,
                                               EV_QUEUE_RESTORE, EV_UNMAP_FROM_GPU))
            os.write(self.fd, struct.pack("Q", mask))
        except OSError as e:
            self.err, self.fd = f"{type(e).__name__}: {e}", None
            return
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self):
        pending = b""
        while not self.stop:
            if not select.select([self.fd], [], [], 0.2)[0]:
                continue
            pending += os.read(self.fd, 65536)
            *done, pending = pending.split(b"\n")
            self.lines += [d.decode(errors="replace") for d in done if d.strip()]

    def summary(self):
        if self.fd is None:
            return {"err": self.err}
        self.stop = True
        self.thread.join(timeout=2)
        out = {"evict": {}, "unmap": {}, "migrate": {}, "evicted_ms": 0.0,
               "max_ms": 0.0, "raw": self.lines[:2], "n": len(self.lines)}

        def count(d, table, tok):
            name = table.get(int(tok), tok) if tok.isdigit() else tok
            d[name] = d.get(name, 0) + 1

        t_evict = None
        for line in self.lines:
            tok = line.split()
            try:
                ev, ns = int(tok[0], 16), int(tok[1])
            except (ValueError, IndexError):
                continue
            if ev == EV_QUEUE_EVICTION:
                count(out["evict"], EVICT_TRIGGER, tok[-1])
                t_evict = ns if t_evict is None else t_evict
            elif ev == EV_QUEUE_RESTORE and t_evict is not None:
                ms = (ns - t_evict) / 1e6
                out["evicted_ms"] += ms
                out["max_ms"] = max(out["max_ms"], ms)
                t_evict = None
            elif ev == EV_UNMAP_FROM_GPU:
                count(out["unmap"], UNMAP_TRIGGER, tok[-1])
            elif ev == EV_MIGRATE_START:
                count(out["migrate"], MIGRATE_TRIGGER, tok[-1])
        return out


def worker(ws, gpus, variant, rank, init_method, seconds, nbytes):
    t_spawn = time.time()
    variant_rc = apply_variant(variant)
    vis = visible_gpus()
    mine = [vis[g] for g in gpus]  # rank r -> cuda:r
    os.environ["HIP_VISIBLE_DEVICES"] = ",".join(str(h) for h, _ in mine)
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["HIP_VISIBLE_DEVICES"]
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

    kfd = KfdEvents(mine[rank][1])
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
    t_end = time.time()
    destroy_model_parallel()
    destroy_distributed_environment()

    stats = {
        k: {b: (statistics.median(v), max(v), len(v)) for b, v in samples[k].items()}
        for k in KINDS
    }
    return {
        "rank": rank,
        "variant_rc": variant_rc,
        "t_spawn": t_spawn,
        "t_init": t_init,
        "t_first": t_first,
        "start": start,
        "t_end": t_end,
        "iters": it,
        "stats": stats,
        "kfd": kfd.summary(),
    }


def merge_counts(dicts):
    out = {}
    for d in dicts:
        for k, v in d.items():
            out[k] = out.get(k, 0) + v
    return " ".join(f"{k}={v}" for k, v in sorted(out.items())) or "-"


def run_world(spec, rnd, seconds, nbytes, slow_us):
    from aiter.dist.utils import get_distributed_init_method, get_ip, get_open_port

    ws, gpus, variant = parse_spec(spec)
    init_method = get_distributed_init_method(get_ip(), get_open_port())
    t_launch = time.time()
    log("WORLD", f"round {rnd} w={spec} launch: gpus {gpus} variant {variant or 'none'}")
    with get_context("spawn").Pool(processes=ws) as pool:
        jobs = [
            pool.apply_async(worker, (ws, gpus, variant, r, init_method, seconds, nbytes))
            for r in range(ws)
        ]
        res = [j.get(timeout=seconds * 20 + 900) for j in jobs]
    res.sort(key=lambda r: r["rank"])

    spawn = max(r["t_spawn"] for r in res) - t_launch
    init = max(r["t_init"] - r["t_spawn"] for r in res)
    first = max(r["t_first"] - r["t_init"] for r in res)
    rcs = sorted({r["variant_rc"] for r in res})
    log("INIT", f"round {rnd} w={spec} spawn {spawn:.1f}s init {init:.1f}s "
        f"first-op {first:.1f}s iters {res[0]['iters']} variant {rcs}")

    start = res[0]["start"]
    buckets = sorted({b for r in res for k in KINDS for b in r["stats"][k]})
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
        log("BUCKET", f"round {rnd} w={spec} t+{b:02d}s {tag} | " + " | ".join(parts)
            + extra, t=start + b)
        slow += is_slow

    kfd = [r["kfd"] for r in res]
    ok = [k for k in kfd if "err" not in k]
    errs = sorted({k["err"] for k in kfd if "err" in k})
    span = max(r["t_end"] for r in res) - min(r["t_spawn"] for r in res)
    rate = None
    if ok:
        ev_ms = [k["evicted_ms"] for k in ok]
        rate = sum(ev_ms) / len(ok) / span
        log("KFD", f"round {rnd} w={spec} evicted {rate:.1f} ms/s per rank over "
            f"{span:.0f} s (sum {sum(ev_ms):.0f} ms, worst rank {max(ev_ms):.0f} ms, "
            f"longest {max(k['max_ms'] for k in ok):.0f} ms)"
            f" | evict {merge_counts(k['evict'] for k in ok)}"
            f" | unmap {merge_counts(k['unmap'] for k in ok)}"
            f" | migrate {merge_counts(k['migrate'] for k in ok)}"
            f" | events {sum(k['n'] for k in ok)} e.g. {next((k['raw'] for k in ok if k['raw']), [])}")
    if errs:
        log("KFD", f"round {rnd} w={spec} SMI events unavailable on "
            f"{len(kfd) - len(ok)}/{len(kfd)} ranks: {errs}")
    return slow, len(buckets), rate


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rounds", type=int, default=int(os.environ.get("WS8_PROBE_ROUNDS", 3)))
    ap.add_argument("--worlds", default=os.environ.get("WS8_PROBE_WORLDS", DEFAULT_WORLDS),
                    help="space-separated world specs <ws>[@gpus][+nothp|+bind0]")
    # the same for every world: in CI the evictions start ~40 s after a world's
    # launch, so shorter worlds would look healthy just because they end sooner
    ap.add_argument("--seconds", type=float,
                    default=float(os.environ.get("WS8_PROBE_SECONDS", 40)),
                    help="measured time per world (after ~10-25 s of init)")
    ap.add_argument("--nbytes", type=int, default=8192)
    ap.add_argument("--slow-us", type=float, default=1000)
    args = ap.parse_args()

    import torch

    # build the JIT modules in this process first, so no rank times a build
    from aiter.ops import custom_all_reduce, quick_all_reduce
    custom_all_reduce.meta_size()
    quick_all_reduce.qr_max_size()

    status = open("/proc/self/status").read()
    thp = status.split("THP_enabled:")[1].split()[0] if "THP_enabled:" in status else "?"
    log("SETUP", f"THP_enabled={thp} (0: THP off for the probe and its ranks, as with "
        f"AITER_TEST_NO_THP=1 in aiter_test.sh; then +nothp changes nothing)")
    specs = args.worlds.split()
    for spec in specs:
        parse_spec(spec)  # fail fast on a typo
    ngpus = torch.cuda.device_count()
    totals = {}
    for rnd in range(1, args.rounds + 1):
        r = (rnd - 1) % len(specs)
        for spec in specs[r:] + specs[:r]:
            ws, gpus, _ = parse_spec(spec)
            if max(gpus) >= ngpus:  # spec indices count visible GPUs
                log("SKIP", f"w={spec} needs GPU {max(gpus)}, have {ngpus}")
                continue
            s, n, rate = run_world(spec, rnd, args.seconds, args.nbytes, args.slow_us)
            t = totals.setdefault(spec, [0, 0, []])
            t[0], t[1] = t[0] + s, t[1] + n
            if rate is not None:
                t[2].append(rate)
    log("SUMMARY", " | ".join(
        f"w={spec} slow {s}/{n}"
        + (f" evicted {statistics.mean(e):.1f} ms/s per rank" if e else "")
        for spec, (s, n, e) in totals.items()))


if __name__ == "__main__":
    main()
