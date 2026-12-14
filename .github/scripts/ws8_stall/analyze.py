"""Analyze a ws8-stall experiment job log (monitor.py + probe.py output).

    gh api repos/ROCm/aiter/actions/jobs/<job_id>/logs > job.log
    python3 analyze.py [-v] job.log [job2.log ...]

For each log: node state, test times, then per probe world spec (e.g. 8, 4@4-7,
8+nothp) the slow fraction, the eviction load seen by the monitor and by the
ranks themselves (with the KFD trigger), and the slow windows. -v adds the
monitor heartbeats around each slow window.
"""

import re
import sys
from collections import defaultdict

LINE = re.compile(r"^(?:\S+Z )?\[(gpumon|probe)\] (\d\d):(\d\d):(\d\d)\.(\d+) (\S+) (.*)$")
GH_TS = re.compile(r"^\S+Z ")
# new format "round R w=<spec>", old format "round R ws<N>"
WORLD = re.compile(r"round (\d+) (?:w=(\S+)|ws(\d+))")


def secs(h, m, s, ms):
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000


def hms(t):
    t %= 86400
    return f"{int(t // 3600):02d}:{int(t % 3600 // 60):02d}:{t % 60:06.3f}"


def world_of(rest):
    m = WORLD.match(rest)
    if not m:
        return None
    spec = m.group(2) or m.group(3)
    return int(m.group(1)), spec, int(re.match(r"\d+", spec).group())


def parse(path):
    ev, other = [], []
    for raw in open(path, errors="replace"):
        line = raw.rstrip("\n")
        m = LINE.match(line)
        if m:
            src, h, mi, s, ms, kind, rest = m.groups()
            ev.append((secs(h, mi, s, ms), src, kind, rest))
        else:
            other.append(GH_TS.sub("", line))
    # times are UTC time of day; unwrap a job that crosses midnight
    day, last = 0, None
    for i, e in enumerate(ev):
        if last is not None and e[0] + day < last - 43200:
            day += 86400
        last = e[0] + day
        ev[i] = (last,) + e[1:]
    return ev, other


def events_in(ev, t0, t1, src="gpumon", kinds=None):
    return [e for e in ev if e[1] == src and t0 <= e[0] <= t1 and (not kinds or e[2] in kinds)]


def evict_summary(evs):
    n, ms, gpus = 0, 0, defaultdict(int)
    for _, _, _, rest in evs:
        m = re.match(r"pid (\d+) \+(\d+) ms \(queues on (\S+)\)", rest)
        if m:
            n += 1
            ms += int(m.group(2))
            for g in m.group(3).split(","):
                gpus[g] += int(m.group(2))
    return n, ms, dict(gpus)


def extra_owners(evs):
    out = []
    for t, _, _, rest in evs:
        counts = re.findall(r"(g\d+):(\d+)", rest.split("  ")[0])
        multi = [f"{g}:{c}" for g, c in counts if int(c) > 1]
        if multi:
            out.append(f"{hms(t)} {' '.join(multi)}")
    return out


def worlds(ev):
    """One record per probe world: launch, results time, buckets, INIT and KFD lines."""
    out, cur = [], {}
    for t, src, kind, rest in ev:
        if src != "probe":
            continue
        w = world_of(rest)
        if not w:
            continue
        rnd, spec, ws = w
        if kind == "WORLD":
            # a second probe run in the job restarts at round 1: a new record
            cur[(rnd, spec)] = {"round": rnd, "spec": spec, "ws": ws, "launch": t,
                                "done": None, "init": "", "kfd": [], "buckets": []}
            out.append(cur[(rnd, spec)])
            continue
        r = cur.get((rnd, spec))
        if r is None:
            continue
        if kind == "INIT":
            r["done"], r["init"] = t, rest
        elif kind == "KFD":
            r["kfd"].append(WORLD.sub("", rest, count=1).strip())
        elif kind == "BUCKET":
            m = re.search(r"t\+(\d+)s (\S+) \| (.*)$", rest)
            if m:
                r["buckets"].append((t, m.group(2) == "SLOW", m.group(3)))
    return [r for r in out if r["done"] is not None]


def slow_runs(w):
    runs, cur = [], None
    for t, slow, detail in w["buckets"]:
        if slow and cur and t - cur["end"] <= 1.5:
            cur["end"] = t
            cur["details"].append(detail)
        elif slow:
            cur = {"w": w, "start": t, "end": t, "details": [detail]}
            runs.append(cur)
        else:
            cur = None
    return runs


def p50(kind, details):
    vals = [float(m.group(1)) for d in details
            for m in [re.search(rf"{kind} p50 (\d+)", d)] if m]
    return max(vals) if vals else float("nan")


def report(path, verbose):
    ev, other = parse(path)
    print(f"===== {path}")
    for t, src, kind, rest in ev:
        if kind == "NODE":
            print(f"  NODE {rest}")
    tests = [l for l in other if "Time elapsed of" in l]
    if tests:
        print("  tests:")
        for l in tests:
            print("    " + l.split("Time elapsed of ", 1)[1])
    for t, src, kind, rest in ev:
        if src == "probe" and kind in ("SETUP", "SUMMARY", "SKIP"):
            print(f"  {hms(t)} {kind} {rest}")

    ws_list = worlds(ev)
    if not ws_list:
        print("  no probe output found")
        return

    print("\n  worlds in run order (mon = evicted ms/s per rank seen by the monitor from"
          " launch to results; self = the ranks' own KFD events):")
    per_spec = defaultdict(lambda: {"slow": 0, "n": 0, "rank_s": 0.0, "mon_ms": 0,
                                    "self": [], "trig": defaultdict(int)})
    for w in ws_list:
        dur = w["done"] - w["launch"]
        _, ms, _ = evict_summary(events_in(ev, w["launch"], w["done"], kinds=("EVICT",)))
        slow = sum(s for _, s, _ in w["buckets"])
        self_rate = next((float(m.group(1)) for k in w["kfd"]
                          for m in [re.match(r"evicted ([\d.]+) ms/s", k)] if m), None)
        trig = next((m.group(1) for k in w["kfd"]
                     for m in [re.search(r"\| evict ([^|]*)\|", k)] if m), "").strip()
        init = re.search(r"init ([\d.]+)s first-op ([\d.]+)s", w["init"])
        a = per_spec[w["spec"]]
        a["slow"] += slow
        a["n"] += len(w["buckets"])
        a["rank_s"] += dur * w["ws"]
        a["mon_ms"] += ms
        if self_rate is not None:
            a["self"].append(self_rate)
        for kv in trig.split():
            k, _, v = kv.partition("=")
            if v.isdigit():
                a["trig"][k] += int(v)
        first_slow = next((t - w["launch"] for t, sl, _ in w["buckets"] if sl), None)
        meas = w["buckets"][0][0] - w["launch"] if w["buckets"] else 0
        bins = [0] * (int(dur // 5) + 1)
        for t, _, _, rest in events_in(ev, w["launch"], w["done"], kinds=("EVICT",)):
            m = re.match(r"pid \d+ \+(\d+) ms", rest)
            if m:
                bins[int((t - w["launch"]) // 5)] += int(m.group(1))
        print(f"    {hms(w['launch'])} r{w['round']} {w['spec']:<10} {dur:4.0f} s"
              f"  init {init.group(1) if init else '?':>5}+{init.group(2) if init else '?':<5}"
              f" slow {slow:2d}/{len(w['buckets']):<3d} mon {ms / dur / w['ws']:6.1f}"
              f"  self {'-' if self_rate is None else f'{self_rate:6.1f}'}"
              f"  car p50 {p50('car', [d for _, _, d in w['buckets']]):>7.0f} us"
              f"  evict [{trig or '-'}]")
        print(f"        measuring from +{meas:.0f} s, first slow second "
              f"{'-' if first_slow is None else f'+{first_slow:.0f} s'}; evicted ms per rank"
              f" per 5 s from launch: " + " ".join(str(b // w["ws"]) for b in bins))

    print("\n  per spec:")
    print(f"    {'spec':<10} {'slow s':>9} {'mon ms/s/rank':>14} {'self ms/s/rank':>15}"
          "  eviction triggers")
    for spec, a in per_spec.items():
        selfr = f"{sum(a['self']) / len(a['self']):.1f}" if a["self"] else "-"
        trig = " ".join(f"{k}={v}" for k, v in sorted(a["trig"].items())) or "-"
        print(f"    {spec:<10} {a['slow']:>4}/{a['n']:<4} "
              f"{a['mon_ms'] / max(a['rank_s'], 1):>14.1f} {selfr:>15}  {trig}")

    kfd = [(w, k) for w in ws_list for k in w["kfd"]]
    if kfd:
        print("\n  KFD lines (first per spec; -v for all):")
        seen = set()
        for w, k in kfd:
            key = (w["spec"], "unavailable" in k)
            if key in seen and not verbose:
                continue
            seen.add(key)
            print(f"    r{w['round']} {w['spec']}: {k}")

    runs = [r for w in ws_list for r in slow_runs(w)]
    slow_t = sum(r["end"] - r["start"] + 1 for r in runs)
    print(f"\n  slow windows: {len(runs)} ({slow_t:.0f} s of probe time)")
    for r in runs:
        t0, t1 = r["start"], r["end"] + 1
        n, ms, gpus = evict_summary(events_in(ev, t0 - 2, t1 + 2, kinds=("EVICT",)))
        owners = extra_owners(events_in(ev, t0 - 60, t1, kinds=("QUEUES",)))
        local_slow = sorted({x for d in r["details"]
                             for x in re.findall(r"local-slow ranks \[([^\]]*)\]", d)})
        g = " ".join(f"{k}:{v}" for k, v in sorted(gpus.items())) or "-"
        print(f"  - {hms(t0)} {r['w']['spec']:<10} r{r['w']['round']} {t1 - t0:3.0f} s"
              f"  car {p50('car', r['details']):>7.0f} rccl {p50('rccl', r['details']):>7.0f} us"
              f"  evict {n} ({ms} ms) by GPU {g}"
              + (f"  local-slow {local_slow}" if local_slow else "")
              + (f"  >1 owner {owners[-2:]}" if owners else ""))
        if verbose:
            for t, _, _, rest in events_in(ev, t0 - 10, t1 + 10, kinds=("HB",)):
                print(f"      HB {hms(t)} {rest.split('|', 1)[1].strip()}")

    all_owners = extra_owners(events_in(ev, 0, 1e9, kinds=("QUEUES",)))
    print(f"\n  any GPU with >1 queue owner during the job: {len(all_owners)} snapshots"
          + (f", e.g. {all_owners[:3]}" if all_owners else ""))
    print("\n  reading:")
    print("   * compare the eviction onset (s after launch) across specs: a fixed delay")
    print("     independent of the spec points to a node-wide timer (e.g. compaction")
    print("     deferral) rather than to the world size or placement")
    print("   * 8 slow, 4@4-7 and 4@0,1,4,5 healthy -> world size itself (eviction fan-out")
    print("     over IPC-shared buffers); 4@0,1,4,5 slow too -> spanning both NUMA nodes;")
    print("     4@4-7 slow -> the GPUs on the container's far NUMA node")
    print("   * 8+nothp or 8+bind0 healthy while 8 is slow -> that is the trigger and the")
    print("     mitigation (THP collapse/split, or host pages on the far NUMA node)")
    print("   * eviction trigger: userptr/svm = MMU notifier on host memory (migration,")
    print("     compaction, THP); ttm = VRAM/GTT pressure; unmap mmu_notify_migrate = migration")
    print("   * >1 queue owner and no evictions -> GPU shared with another process")


def main():
    args = sys.argv[1:]
    verbose = "-v" in args
    for p in [a for a in args if a != "-v"]:
        report(p, verbose)


if __name__ == "__main__":
    main()
