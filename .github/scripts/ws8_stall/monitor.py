"""Background GPU/node monitor for the ws8-stall experiment (diagnostic only).

Every line starts with "[gpumon] <UTC HH:MM:SS.mmm>". Logged:
  NODE    once at start: kernel, amdgpu driver and parameters, NUMA/THP/compaction
          settings, memory, CPU affinity, NUMA node of each GPU, KFD processes
  EVICT   a KFD process's user queues were evicted (sysfs evicted_ms grew), with
          the GPUs that process owns queues on
  QUEUES  the processes owning user queues on some GPU changed (one rank per GPU
          is expected; more means another process shares that GPU)
  HB      every --heartbeat s: per-GPU busy %/SCLK, node pressure (PSI avg10),
          KFD process count, and the nonzero deltas of the page-migration /
          compaction / reclaim counters that can invalidate GPU-mapped memory

Reads /sys and /proc only; needs no privileges and changes nothing. KFD sysfs is
node-global, so processes of other containers on the node show up too (host PIDs).
"""

import argparse
import datetime as dt
import glob
import os
import re
import time

VMSTAT_KEYS = (
    "pgmigrate_success", "pgmigrate_fail", "numa_pages_migrated", "numa_hint_faults",
    "compact_stall", "compact_success", "compact_daemon_wake",
    "compact_daemon_migrate_scanned", "compact_migrate_scanned", "compact_isolated",
    "thp_collapse_alloc", "thp_fault_alloc", "thp_fault_fallback", "thp_split_page",
    "thp_migration_success", "thp_migration_split", "pgscan_kswapd", "pgscan_direct", "allocstall_normal",
    "allocstall_movable", "pswpout", "workingset_refault_anon",
)


def now():
    return dt.datetime.now(dt.timezone.utc).strftime("%H:%M:%S.%f")[:-3]


def log(kind, msg):
    print(f"[gpumon] {now()} {kind} {msg}", flush=True)


def read(path, default=None):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return default


def kfd_gpus():
    """gpu_id -> (kfd node index, drm render minor), ordered by node index."""
    out = {}
    for n in glob.glob("/sys/class/kfd/kfd/topology/nodes/*"):
        gid = read(n + "/gpu_id", "0")
        if gid and gid != "0":
            m = re.search(r"drm_render_minor (\d+)", read(n + "/properties", ""))
            out[gid] = (int(os.path.basename(n)), int(m.group(1)) if m else None)
    return dict(sorted(out.items(), key=lambda kv: kv[1][0]))


def drm_device(minor):
    d = f"/sys/class/drm/renderD{minor}/device"
    return os.path.realpath(d) if minor is not None and os.path.exists(d) else None


def current_sclk(dev):
    for line in (read(dev + "/pp_dpm_sclk", "") or "").splitlines():
        if line.endswith("*"):
            return line.split(":", 1)[1].strip(" *")
    return "?"


def vmstat():
    out = {}
    for line in (read("/proc/vmstat", "") or "").splitlines():
        k, _, v = line.partition(" ")
        if k in VMSTAT_KEYS:
            out[k] = int(v)
    return out


def free_huge():
    """Free memory per NUMA node in blocks of >= 2 MB (order >= 9), in GB."""
    out = {}
    for line in (read("/proc/buddyinfo", "") or "").splitlines():
        f = line.replace(",", "").split()
        if len(f) < 15:
            continue
        pages = sum(int(c) << o for o, c in enumerate(f[4:]) if o >= 9)
        out[f[1]] = out.get(f[1], 0) + pages * 4096 / 2**30
    return " ".join(f"n{k}={v:.0f}G" for k, v in sorted(out.items()))


def psi():
    parts = []
    for res in ("cpu", "memory", "io"):
        m = re.search(r"some avg10=([\d.]+)", read(f"/proc/pressure/{res}", "") or "")
        parts.append(f"{res}={m.group(1) if m else '?'}")
    return " ".join(parts)


def node_state(gpus, dev, label):
    log("NODE", f"kernel={os.uname().release} amdgpu={read('/sys/module/amdgpu/version', '?')}")
    params = " ".join(
        f"{p}={read(f'/sys/module/amdgpu/parameters/{p}', '?')}"
        for p in ("sched_policy", "hws_max_conc_proc", "mes", "noretry", "cwsr_enable",
                  "queue_preemption_timeout_ms", "no_queue_eviction_on_vm_fault"))
    log("NODE", f"amdgpu params: {params}")
    thp = read("/sys/kernel/mm/transparent_hugepage/enabled", "?")
    thp_defrag = read("/sys/kernel/mm/transparent_hugepage/defrag", "?")
    log("NODE", f"numa_balancing={read('/proc/sys/kernel/numa_balancing', '?')} "
                f"thp=[{thp}] thp_defrag=[{thp_defrag}] "
                f"compaction_proactiveness={read('/proc/sys/vm/compaction_proactiveness', '?')} "
                f"zone_reclaim_mode={read('/proc/sys/vm/zone_reclaim_mode', '?')} "
                f"swappiness={read('/proc/sys/vm/swappiness', '?')}")
    vm = " ".join(f"{k}={read('/proc/sys/vm/' + k, '?')}"
                  for k in ("compact_unevictable_allowed", "extfrag_threshold",
                            "min_free_kbytes", "watermark_scale_factor",
                            "watermark_boost_factor"))
    khp = " ".join(f"{k}={read('/sys/kernel/mm/transparent_hugepage/khugepaged/' + k, '?')}"
                   for k in ("defrag", "scan_sleep_millisecs", "alloc_sleep_millisecs",
                             "pages_to_scan", "max_ptes_none"))
    log("NODE", f"vm {vm} | khugepaged {khp}")
    mem = {}
    for line in (read("/proc/meminfo", "") or "").splitlines():
        k, _, v = line.partition(":")
        if k in ("MemTotal", "MemFree", "MemAvailable", "Cached", "AnonHugePages", "Shmem",
                 "SwapTotal"):
            mem[k] = v.strip()
    log("NODE", "meminfo " + " ".join(f"{k}={v}" for k, v in mem.items()))
    nodes = " ".join(f"{os.path.basename(n)}:{read(n + '/cpulist', '?')}"
                     for n in sorted(glob.glob("/sys/devices/system/node/node[0-9]*")))
    aff = sorted(os.sched_getaffinity(0))
    log("NODE", f"numa cpus {nodes}; this container may use {len(aff)} cpus "
                f"({aff[0]}-{aff[-1]} span)" if aff else "")
    log("NODE", "gpus " + " ".join(
        f"{label[g]}=kfd{gpus[g][0]}/{os.path.basename(dev[g] or '?')}"
        f"/numa{read((dev[g] or '') + '/numa_node', '?')}" for g in gpus))
    log("NODE", f"kfd processes at start: {len(glob.glob('/sys/class/kfd/kfd/proc/*'))}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", type=float, default=0.5)
    ap.add_argument("--heartbeat", type=float, default=10.0)
    args = ap.parse_args()

    gpus = kfd_gpus()
    dev = {g: drm_device(gpus[g][1]) for g in gpus}
    label = {g: f"g{i}" for i, g in enumerate(gpus)}
    node_state(gpus, dev, label)

    prev_ev, prev_owners, prev_vm, last_hb = {}, None, vmstat(), 0.0
    while True:
        ev, owners = {}, {g: set() for g in gpus}
        for f in glob.glob("/sys/class/kfd/kfd/proc/*/stats_*/evicted_ms"):
            p = f.split("/")
            v = read(f)
            if v and v.isdigit():
                ev[(p[6], p[7][len("stats_"):])] = int(v)
        for f in glob.glob("/sys/class/kfd/kfd/proc/*/queues/*/gpuid"):
            g = read(f)
            if g in owners:
                owners[g].add(f.split("/")[6])

        # an eviction quiesces every queue of the process: report it once per pid
        hit = {}
        for (pid, g), v in ev.items():
            d = v - prev_ev.get((pid, g), v)
            if d > 0:
                hit[pid] = max(hit.get(pid, 0), d)
        for pid, d in sorted(hit.items()):
            on = ",".join(label[g] for g in gpus if pid in owners[g]) or "-"
            log("EVICT", f"pid {pid} +{d} ms (queues on {on})")
        prev_ev = ev

        snap = {g: tuple(sorted(s)) for g, s in owners.items()}
        if snap != prev_owners:
            log("QUEUES", " ".join(f"{label[g]}:{len(snap[g])}" for g in gpus) + "  " +
                " ".join(f"{label[g]}={','.join(snap[g])}" for g in gpus if snap[g]))
            prev_owners = snap

        t = time.monotonic()
        if t - last_hb >= args.heartbeat:
            vm = vmstat()
            dvm = " ".join(f"{k}+{vm[k] - prev_vm.get(k, vm[k])}" for k in vm
                           if vm[k] - prev_vm.get(k, vm[k]) > 0)
            prev_vm = vm
            gpu = " ".join(
                f"{label[g]}:{read(dev[g] + '/gpu_busy_percent', '?')}%/{current_sclk(dev[g])}"
                if dev[g] else f"{label[g]}:?" for g in gpus)
            nproc = len(glob.glob("/sys/class/kfd/kfd/proc/*"))
            log("HB", f"{gpu} | psi {psi()} | kfd_procs={nproc} | free>=2M {free_huge()}"
                      f" | vm {dvm or '-'}")
            last_hb = t
        time.sleep(args.period)


if __name__ == "__main__":
    main()
