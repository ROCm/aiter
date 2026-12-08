"""Acceptance report for ab_ua_qwen38_commits.sh: ratio = new/base median fly time per row.
Usage: ab_ua_qwen38_commits_report.py <outdir> [--rerun-tag rr]
Class = `family`; heldout/gaps/main membership from the sweep's own point builders."""

import csv
import glob
import math
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
import sweep_ua_qwen38_generalization as S

out = sys.argv[1]
rerun = (
    sys.argv[sys.argv.index("--rerun-tag") + 1] if "--rerun-tag" in sys.argv else None
)
setof = {}
for name, fn in (
    ("main", S.build_main_points),
    ("heldout", S.build_heldout_points),
    ("gaps", S.build_gaps_points),
):
    for p in fn():
        setof[p[1]] = name


def load(arm, tag):
    d = {}
    for path in glob.glob(f"{out}/{arm}/{tag}[0-9A-Z]*/*.csv"):
        if path.endswith("all.csv"):
            continue
        with open(path) as fh:
            for r in csv.DictReader(fh):
                d.setdefault((r["config"], r["page"], r["scenario"]), []).append(r)
    return d


def med(rows, col):
    xs = [float(r[col]) for r in rows if r[col] not in ("", None)]
    return statistics.median(xs) if xs else None


def table(tag):
    b, n = load("base", tag), load("new", tag)
    res = {}
    for k in b:
        if k in n:
            rb, rn = med(b[k], "fly_med_us"), med(n[k], "fly_med_us")
            gb, gn = med(b[k], "gl_med_us"), med(n[k], "gl_med_us")
            bad = [
                r
                for r in b[k] + n[k]
                if r["fly_correct"] == "False" or r["fly_status"] == "error"
            ]
            res[k] = {
                "base": rb,
                "new": rn,
                "ratio": rn / rb if rb and rn else None,
                "gb": gb,
                "gn": gn,
                "nrep": len(b[k]),
                "bad": len(bad),
                "fam": b[k][0]["family"],
                "set": setof.get(k[2], "?"),
            }
    return res


T = table("r")
print(f"rows={len(T)} incorrect/error rows={sum(v['bad'] > 0 for v in T.values())}")
for k, v in T.items():
    if v["bad"]:
        print("INCORRECT", k)
print("\n| set | class | n | median ratio |\n|---|---|---|---|")
verdict = True
for s in ("heldout", "gaps", "main"):
    fams = sorted({v["fam"] for v in T.values() if v["set"] == s})
    for f in fams + ["ALL"]:
        xs = [
            v["ratio"]
            for v in T.values()
            if v["set"] == s and (f == "ALL" or v["fam"] == f) and v["ratio"]
        ]
        m = statistics.median(xs)
        gm = math.exp(sum(map(math.log, xs)) / len(xs))
        flag = ""
        if s != "main" and f != "ALL" and m > 1.01:
            flag = " FAIL(>1.01)"
            verdict = False
        print(f"| {s} | {f} | {len(xs)} | {m:.4f} (geomean {gm:.4f}){flag} |")
allr = [v["ratio"] for v in T.values() if v["ratio"]]
print(
    f"\noverall geomean (all sets) {math.exp(sum(map(math.log, allr))/len(allr)):.4f}"
)
for s in ("heldout", "gaps", "main"):
    xs = [v["ratio"] for v in T.values() if v["set"] == s and v["ratio"]]
    print(f"{s} geomean {math.exp(sum(map(math.log, xs))/len(xs)):.4f}")
worst = sorted(((v["ratio"], k) for k, v in T.items() if v["ratio"]), reverse=True)
R = table(rerun) if rerun else {}
print(
    "\nworst 10:\n| ratio | row | set | base us | new us | rerun ratio |\n|---|---|---|---|---|---|"
)
for r, k in worst[:10]:
    rr = R.get(k, {}).get("ratio")
    print(
        f"| {r:.4f} | {' '.join(k)} | {T[k]['set']} | {T[k]['base']:.1f} | {T[k]['new']:.1f} | {'' if rr is None else f'{rr:.4f}'} |"
    )
over = [k for r, k in worst if r > 1.05]
print(f"\nrows >1.05: {len(over)}")
for k in over:
    rr = R.get(k, {}).get("ratio")
    print(" ", " ".join(k), f"{T[k]['ratio']:.4f}", "rerun:", rr)
    if rr is None or rr > 1.05:
        pass
# gluon margin: rows where base beat gluon (base fly < gluon) but new does not
lost = [
    k
    for k, v in T.items()
    if v["base"]
    and v["gb"]
    and v["new"]
    and v["gn"]
    and v["base"] < v["gb"]
    and v["new"] >= v["gn"]
]
nb = sum(1 for v in T.values() if v["base"] and v["gb"] and v["base"] < v["gb"])
print(
    f"\ngluon: base beats gluon on {nb} rows; new fails to beat gluon on {len(lost)} of them"
)
for k in lost:
    v = T[k]
    print(
        "  ",
        " ".join(k),
        f"base {v['base']:.1f} gl {v['gb']:.1f} new {v['new']:.1f} gl {v['gn']:.1f}",
    )
