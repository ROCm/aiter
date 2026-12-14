"""Analyze a ws8-stall experiment job log (monitor.py + probe.py output).

    gh api repos/ROCm/aiter/actions/jobs/<job_id>/logs > job.log
    python3 analyze.py job.log [job2.log ...]

For each log: node state, test times, the probe's slow windows, and for each
window the monitor events inside it (evictions, extra queue owners, node
pressure, page-migration counters), contrasted with the probe's healthy time.
"""

import re
import sys
from collections import defaultdict

LINE = re.compile(r"^(?:\S+Z )?\[(gpumon|probe)\] (\d\d):(\d\d):(\d\d)\.(\d+) (\S+) (.*)$")
GH_TS = re.compile(r"^\S+Z ")


def secs(h, m, s, ms):
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000


def hms(t):
    t %= 86400
    return f"{int(t // 3600):02d}:{int(t % 3600 // 60):02d}:{t % 60:06.3f}"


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
    return ev, other


def windows(ev):
    """Probe buckets grouped into (ws, round) worlds and runs of SLOW seconds."""
    worlds = defaultdict(list)
    for t, src, kind, rest in ev:
        if src == "probe" and kind == "BUCKET":
            m = re.match(r"round (\d+) ws(\d+) t\+(\d+)s (\S+) \| (.*)$", rest)
            if m:
                worlds[(int(m.group(2)), int(m.group(1)))].append(
                    (t, m.group(4) == "SLOW", m.group(5)))
    runs = []
    for (ws, rnd), bs in sorted(worlds.items(), key=lambda kv: kv[1][0][0]):
        cur = None
        for t, slow, detail in bs:
            if slow and cur and t - cur["end"] <= 1.5:
                cur["end"] = t
                cur["details"].append(detail)
            elif slow:
                cur = {"ws": ws, "round": rnd, "start": t, "end": t, "details": [detail]}
                runs.append(cur)
            else:
                cur = None
    return worlds, runs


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


def report(path):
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
        if src == "probe" and kind in ("SUMMARY", "INIT"):
            print(f"  {hms(t)} {kind} {rest}")

    # eviction load per probe world: evicted ms per second per rank
    starts = [(t, rest) for t, src, kind, rest in ev if src == "probe" and kind == "WORLD"]
    inits = [(t, rest) for t, src, kind, rest in ev if src == "probe" and kind == "INIT"]
    if starts:
        print("\n  evictions per probe world (WORLD launch -> results):")
        per_ws = defaultdict(lambda: [0.0, 0, 0])
        for t0, rest in starts:
            m = re.match(r"round (\d+) ws(\d+)", rest)
            t1 = next((t for t, r in inits if t > t0), None)
            if not m or t1 is None:
                continue
            ws = int(m.group(2))
            n, ms, _ = evict_summary(events_in(ev, t0, t1, kinds=("EVICT",)))
            print(f"    {hms(t0)} round {m.group(1)} ws{ws}: {t1 - t0:4.0f} s, "
                  f"{n:4d} evictions, {ms / (t1 - t0) / ws:6.1f} evicted ms/s per rank")
            a = per_ws[ws]
            a[0], a[1], a[2] = a[0] + (t1 - t0) * ws, a[1] + n, a[2] + ms
        print("    overall: " + ", ".join(f"ws{ws} {ms / max(rs, 1):.1f} ms/s per rank "
                                         f"({n} evictions)"
                                         for ws, (rs, n, ms) in sorted(per_ws.items())))

    worlds, runs = windows(ev)
    if not worlds:
        print("  no probe output found")
        return
    slow_t = sum(r["end"] - r["start"] + 1 for r in runs)
    print(f"\n  slow windows: {len(runs)} ({slow_t:.0f} s of probe time)")
    for r in runs:
        t0, t1 = r["start"], r["end"] + 1
        n, ms, gpus = evict_summary(events_in(ev, t0 - 2, t1 + 2, kinds=("EVICT",)))
        owners = extra_owners(events_in(ev, t0 - 60, t1, kinds=("QUEUES",)))
        hbs = events_in(ev, t0 - 10, t1 + 10, kinds=("HB",))
        local_slow = sorted({x for d in r["details"]
                             for x in re.findall(r"local-slow ranks \[([^\]]*)\]", d)})
        car = max(float(re.search(r"car p50 (\d+)", d).group(1)) for d in r["details"])
        rccl = max(float(re.search(r"rccl p50 (\d+)", d).group(1)) for d in r["details"])
        print(f"  - {hms(t0)}..{hms(t1)} ws{r['ws']} round {r['round']} "
              f"({t1 - t0:.0f} s): worst p50 car {car:.0f} us, rccl {rccl:.0f} us; "
              f"local-op slow ranks: {local_slow or 'none'}")
        print(f"      evictions in window: {n} events, {ms} ms total, by GPU {gpus or '-'}")
        print(f"      >1 queue owner on a GPU (last 60 s): {owners[-3:] or 'none'}")
        for t, _, _, rest in hbs:
            print(f"      HB {hms(t)} {rest.split('|', 1)[1].strip()}")

    # contrast: eviction rate while the probe's ws8 worlds were healthy vs slow
    ok_t, ok_n, ok_ms = 0.0, 0, 0
    for (ws, rnd), bs in worlds.items():
        for t, slow, _ in bs:
            if not slow:
                n, ms, _ = evict_summary(events_in(ev, t, t + 1, kinds=("EVICT",)))
                ok_t, ok_n, ok_ms = ok_t + 1, ok_n + n, ok_ms + ms
    sl_n = sl_ms = 0
    for r in runs:
        n, ms, _ = evict_summary(events_in(ev, r["start"], r["end"] + 1, kinds=("EVICT",)))
        sl_n, sl_ms = sl_n + n, sl_ms + ms
    print(f"\n  evictions per probe-second: healthy {ok_n / max(ok_t, 1):.2f} "
          f"({ok_ms / max(ok_t, 1):.1f} ms/s), slow {sl_n / max(slow_t, 1):.2f} "
          f"({sl_ms / max(slow_t, 1):.1f} ms/s)")
    all_owners = extra_owners(events_in(ev, 0, 1e9, kinds=("QUEUES",)))
    print(f"  any GPU with >1 queue owner during the job: {len(all_owners)} snapshots"
          + (f", e.g. {all_owners[:3]}" if all_owners else ""))
    print("\n  reading:")
    print("   * slow windows with evictions at ~their rate -> KFD eviction (look at vm deltas")
    print("     for the trigger: pgmigrate/compact/thp_collapse/numa)")
    print("   * slow windows with >1 queue owner and no evictions -> GPU shared with another")
    print("     process (time slicing)")
    print("   * local-op slow on some ranks -> those GPUs' queues stalled; car/rccl slow but")
    print("     local fast everywhere -> the cross-GPU path (link/fabric) is slow")
    print("   * no slow windows -> this job landed on a healthy node; rerun")


def main():
    for p in sys.argv[1:]:
        report(p)


if __name__ == "__main__":
    main()
