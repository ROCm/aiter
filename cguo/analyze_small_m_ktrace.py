#!/usr/bin/env python3
"""Phase breakdown of the MegaMoE small_m single kernel from FlyDSL ktrace marks.

Input: the per-rank pickles written by the worktree's test hook (_ktrace_dump).
Timestamps are 10 ns ticks of each GPU's own clock, so everything is taken
relative to the launch's first record on that rank.
"""
import glob
import pickle
import statistics as st
import sys
from collections import defaultdict

TICK_US = 0.01
MARK, PUSH, POP = 0, 1, 2


def load(path):
    d = pickle.load(open(path, "rb"))
    by_id = {v: k for k, v in d["names"].items()}
    launches = defaultdict(lambda: defaultdict(list))  # dispatch -> (block, wave) -> records
    for disp, block, wave, eid, kind, ts, payload, xcc in d["records"]:
        launches[disp][(block, wave)].append((ts, kind, by_id.get(eid), payload))
    order = sorted(launches, key=lambda k: min(r[0] for w in launches[k].values() for r in w))
    return d, [launches[k] for k in order]


def cta_view(waves):
    """Per CTA (wave 0 of the block): mark times and unit ranges, in ticks."""
    ctas = {}
    for (block, wave), recs in waves.items():
        if wave != 0:
            continue
        recs.sort(key=lambda r: r[0])
        marks, g1, g2, stack = {}, [], [], []
        ticket = None
        pending_go = None
        for ts, kind, name, payload in recs:
            if kind == MARK:
                if name == "g2_go":
                    pending_go = ts
                elif name == "c1_ticket":
                    marks[name] = ts
                    ticket = payload
                else:
                    marks.setdefault(name, ts)
            elif kind == PUSH:
                stack.append((name, ts))
                pending_go = None
            elif kind == POP and stack:
                name0, t_start = stack.pop()
                if name0 == "g1_unit":
                    g1.append((t_start, ts))
                elif name0 == "g2_unit":
                    g2.append((t_start, pending_go if pending_go is not None else t_start, ts))
        ctas[block] = {"m": marks, "g1": g1, "g2": g2, "ticket": ticket}
    return ctas


def analyse_launch(waves, producers):
    t0 = min(r[0] for w in waves.values() for r in w)
    t_end = max(r[0] for w in waves.values() for r in w)
    ctas = cta_view(waves)
    us = lambda t: (t - t0) * TICK_US  # noqa: E731
    n = len(ctas)
    grid = max(ctas) + 1
    out = {"dur": us(t_end), "ctas": n}

    def col(name, blocks=None):
        return [us(c["m"][name]) for b, c in ctas.items() if name in c["m"] and (blocks is None or b in blocks)]

    prod = set(range(1, producers + 1))
    ms = {}
    ms["entry_last"] = max(col("p0_entry"))
    d1 = col("d1_sends_drained", prod)
    ms["send_drained_med"] = st.median(d1)
    ms["send_drained_max"] = max(d1)
    ms["producer_done_max"] = max(col("p1_sent", prod))
    fl = col("p2a_flags")
    ms["flags_min"], ms["flags_med"], ms["flags_max"] = min(fl), st.median(fl), max(fl)
    pl = col("p2_plan")
    ms["plan_med"], ms["plan_max"] = st.median(pl), max(pl)
    g1s = [us(a) for c in ctas.values() for a, _ in c["g1"]]
    g1e = [us(b) for c in ctas.values() for _, b in c["g1"]]
    ms["g1_first_start"], ms["g1_last_end"] = min(g1s), max(g1e)
    ms["g1_units"] = len(g1s)
    ms["g1_done_med"] = st.median(col("p3_g1_done"))
    g2go = [us(g) for c in ctas.values() for _, g, _ in c["g2"]]
    g2e = [us(e) for c in ctas.values() for _, _, e in c["g2"]]
    ms["g2_first_go"], ms["g2_last_end"] = min(g2go), max(g2e)
    ms["g2_units"] = len(g2go)
    ms["g2_done_med"] = st.median(col("p5_g2_done"))
    ms["stores_drained_max"] = max(col("c0_stores_drained"))
    ms["ticket_max"] = max(col("c1_ticket"))
    c2 = col("c2_flags")
    ms["peer_flags_min"], ms["peer_flags_med"], ms["peer_flags_max"] = min(c2), st.median(c2), max(c2)
    ms["reducers"] = len(c2)
    ms["reduced_max"] = max(col("c3_reduced"))
    ms["end"] = us(t_end)
    out["milestones"] = ms

    # CTA-time accounting: mean time per CTA in each state; the states partition [t0, t_end].
    acc = defaultdict(float)
    for b, c in ctas.items():
        m = c["m"]
        g = lambda k: m[k]  # noqa: E731
        acc["00 launch -> CTA entry"] += g("p0_entry") - t0
        if "d1_sends_drained" in m and b in prod:
            acc["01 producer: quant + send rows + route atomics (until drained)"] += g("d1_sends_drained") - g("p0_entry")
            acc["02 producer: done-flag publish"] += g("p1_sent") - g("d1_sends_drained")
        else:
            acc["03 non-producer: entry"] += g("p1_sent") - g("p0_entry")
        acc["04 wait for all ranks' done flags"] += g("p2a_flags") - g("p1_sent")
        acc["05 build plan in LDS"] += g("p2_plan") - g("p2a_flags")
        in_g1 = sum(e - s for s, e in c["g1"])
        acc["06 GEMM1 units (compute + SiLU + quant + store)"] += in_g1
        acc["07 GEMM1 loop overhead (work fetch, sync)"] += g("p3_g1_done") - g("p2_plan") - in_g1
        acc["08 wait owner's plan word (PLAN_NV)"] += g("p4_plan_nv") - g("p3_g1_done")
        g2_wait = sum(go - s for s, go, _ in c["g2"])
        g2_run = sum(e - go for _, go, e in c["g2"])
        acc["09 GEMM2 units: wait for m-tile's GEMM1 output"] += g2_wait
        acc["10 GEMM2 units (compute + P2P scatter issue)"] += g2_run
        acc["11 GEMM2 loop overhead (work fetch, steal, sync)"] += g("p5_g2_done") - g("p4_plan_nv") - g2_wait - g2_run
        acc["12 drain own P2P stores"] += g("c0_stores_drained") - g("p5_g2_done")
        acc["13 combine ticket"] += g("c1_ticket") - g("c0_stores_drained")
        if "c2_flags" in m:
            acc["14 reducer: wait for all ranks' GEMM2-done flags"] += g("c2_flags") - g("c1_ticket")
            acc["15 reducer: reduce top-k rows + store output"] += g("c3_reduced") - g("c2_flags")
            acc["16 reducer: tail"] += g("p9_end") - g("c3_reduced")
        else:
            acc["17 non-reducer / last-CTA publish: tail"] += g("p9_end") - g("c1_ticket")
        acc["18 CTA finished, kernel still running"] += t_end - g("p9_end")
    out["acc"] = {k: v * TICK_US / n for k, v in acc.items()}
    out["grid"] = grid
    return out


def main():
    paths = sorted(glob.glob(sys.argv[1] + "/ktrace_bs*_rank*.pkl"))
    producers = int(sys.argv[2]) if len(sys.argv) > 2 else 224
    skip = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    results = []
    for p in paths:
        d, launches = load(p)
        per = [analyse_launch(w, producers) for w in launches]
        results.append((d, per))
        durs = " ".join(f"{x['dur']:.1f}" for x in per)
        print(f"rank {d['rank']}: launches={len(per)} grid={per[0]['grid']} kernel span per launch (us): {durs}"
              f" | event-timed us/call per trial: {' '.join(f'{t:.1f}' for t in d['times_us'])}")
    steady = [x for _, per in results for x in per[skip:]]
    print(f"\n== steady launches used: {len(steady)} (skipping the first {skip} of each replay), mean over ranks x launches")
    print(f"kernel span (first record -> last record): mean {st.mean(x['dur'] for x in steady):.1f} us, "
          f"min {min(x['dur'] for x in steady):.1f}, max {max(x['dur'] for x in steady):.1f}")
    print("\n-- wall-clock milestones, us from the launch's first record")
    for k in steady[0]["milestones"]:
        vals = [x["milestones"][k] for x in steady]
        print(f"  {k:22s} mean {st.mean(vals):8.1f}   min {min(vals):8.1f}   max {max(vals):8.1f}")
    print("\n-- CTA-time accounting: mean us per CTA in each state (sums to the kernel span)")
    keys = sorted({k for x in steady for k in x["acc"]})
    total = 0.0
    for k in keys:
        v = st.mean(x["acc"].get(k, 0.0) for x in steady)
        total += v
        print(f"  {k:62s} {v:7.1f}")
    print(f"  {'SUM':62s} {total:7.1f}")


if __name__ == "__main__":
    main()
