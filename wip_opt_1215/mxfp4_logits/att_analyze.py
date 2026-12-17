"""Detailed ATT trace analyzer for gfx1250 MXFP4 MQA logits kernels."""

import glob
import json
import os
import statistics as st
import sys
from collections import Counter, defaultdict


def union_intervals(iv):
    if not iv:
        return 0
    iv = sorted(iv)
    tot = 0
    cs, ce = iv[0]
    for s, e in iv[1:]:
        if s > ce:
            tot += ce - cs
            cs, ce = s, e
        else:
            ce = max(ce, e)
    return tot + ce - cs


def classify_op(op: str) -> str:
    if op.startswith("v_wmma_scale"):
        return "WMMA_FP4"
    if op.startswith("v_wmma"):
        return "WMMA_FP16"
    if op.startswith("tensor_load") or op.startswith("tensor_store"):
        return "TDM"
    if op.startswith("ds_"):
        return "LDS"
    if op.startswith("buffer_store") or op.startswith("global_store"):
        return "GSTORE"
    if op.startswith("buffer_load") or op.startswith("global_load") or op.startswith("flat_load"):
        return "GLOAD"
    if op.startswith("s_wait"):
        return "S_WAIT"
    if op.startswith("s_barrier"):
        return "BARRIER"
    if op.startswith("s_"):
        return "SALU"
    if op.startswith("v_dual_"):
        return "VOPD"
    if op.startswith("v_"):
        return "VALU"
    return "OTHER"


def analyze_dir(ui_dir: str):
    code_path = os.path.join(ui_dir, "code.json")
    if not os.path.exists(code_path):
        cands = glob.glob(os.path.join(ui_dir, "**", "code.json"), recursive=True)
        if not cands:
            print(f"No code.json found under {ui_dir}")
            return
        ui_dir = os.path.dirname(cands[0])
        code_path = cands[0]

    code = json.load(open(code_path))["code"]
    isa = [c[0] for c in code]
    ops = [s.split()[0] if s else "" for s in isa]
    is_wmma = [op.startswith("v_wmma") for op in ops]
    is_fp4_wmma = [op.startswith("v_wmma_scale") for op in ops]

    waves = []
    for f in sorted(glob.glob(os.path.join(ui_dir, "se*_wv*.json"))):
        w = json.load(open(f))["wave"]
        # entries: (time, type, stall, duration, code_idx)
        ins = w["instructions"]
        if ins:
            waves.append(dict(f=os.path.basename(f), b=w["begin"], e=w["end"], simd=w["simd"], slot=w["slot"], ins=ins))

    if not waves:
        print(f"No waves in {ui_dir}")
        return

    # Find main loop back-edge containing FP4 WMMAs
    edges = Counter()
    for w in waves:
        ins = w["ins"]
        for k in range(len(ins) - 1):
            a, b = ins[k][4], ins[k + 1][4]
            if b < a:
                edges[(a, b)] += 1

    loop = None
    for (a, b), n in edges.most_common():
        if sum(is_fp4_wmma[b : a + 1]) > 0:
            loop = (b, a, n)
            break
    if loop is None:
        fp4_idxs = [i for i, f in enumerate(is_fp4_wmma) if f]
        if not fp4_idxs:
            print(f"No FP4 WMMA instructions in {ui_dir}")
            return
        loop = (min(fp4_idxs), max(fp4_idxs), 0)

    head, tail, _ = loop
    has_loop = loop[2] > 0
    body_fp4 = sum(is_fp4_wmma[head : tail + 1])
    body_fp16 = sum(1 for i in range(head, tail + 1) if ops[i].startswith("v_wmma") and not ops[i].startswith("v_wmma_scale"))
    body_cat = Counter(classify_op(ops[i]) for i in range(head, tail + 1))

    # Measure WMMA spacing & instruction issue-to-issue gaps inside main loop
    fp4_gaps = []
    wmma_gaps = []
    cat_issue_cyc = defaultdict(int)
    cat_stall_cyc = defaultdict(int)
    cat_count = defaultdict(int)
    idx_stall = defaultdict(int)
    idx_gap = defaultdict(int)
    idx_cnt = defaultdict(int)

    rows = []
    per_simd = defaultdict(lambda: [0, 0, [], []])  # fp4_cnt, fp16_cnt, life_iv, loop_iv
    for w in waves:
        ins = w["ins"]
        in_loop = [k for k, rec in enumerate(ins) if head <= rec[4] <= tail]
        if not in_loop:
            continue
        k0, k1 = in_loop[0], in_loop[-1]
        t_loop0, t_loop1 = ins[k0][0], ins[min(k1 + 1, len(ins) - 1)][0]
        iters = sum(1 for k in range(k0, k1) if (ins[k][4], ins[k + 1][4]) == (tail, head)) + 1

        # FP4 spacing
        t_fp4 = [ins[k][0] for k in range(k0, k1 + 1) if is_fp4_wmma[ins[k][4]]]
        fp4_gaps += [b - a for a, b in zip(t_fp4, t_fp4[1:]) if b > a]
        t_allw = [ins[k][0] for k in range(k0, k1 + 1) if is_wmma[ins[k][4]]]
        wmma_gaps += [b - a for a, b in zip(t_allw, t_allw[1:]) if b > a]

        # Cycle attribution inside loop (issue gap between consecutive instructions in this wave)
        for k in range(k0, min(k1 + 1, len(ins) - 1)):
            t, _ty, stall, dur, ci = ins[k]
            dt = max(0, ins[k + 1][0] - t)
            cat = classify_op(ops[ci])
            cat_issue_cyc[cat] += dt
            cat_stall_cyc[cat] += stall
            cat_count[cat] += 1
            idx_stall[ci] += stall
            idx_gap[ci] += dt
            idx_cnt[ci] += 1

        n_fp4_all = sum(1 for rec in ins if is_fp4_wmma[rec[4]])
        n_fp16_all = sum(1 for rec in ins if is_wmma[rec[4]] and not is_fp4_wmma[rec[4]])
        per_simd[w["simd"]][0] += n_fp4_all
        per_simd[w["simd"]][1] += n_fp16_all
        per_simd[w["simd"]][2].append((w["b"], w["e"]))
        per_simd[w["simd"]][3].append((t_loop0, t_loop1))

        rows.append(
            dict(
                total=w["e"] - w["b"],
                pro=t_loop0 - w["b"],
                loop=t_loop1 - t_loop0,
                epi=w["e"] - t_loop1,
                iters=iters,
                n_fp4=n_fp4_all,
                n_fp16=n_fp16_all,
            )
        )

    med = lambda k: st.median(r[k] for r in rows)
    print(f"\n=== ATT REPORT: {ui_dir} ===")
    print(f"Waves: {len(rows)} | Loop instrs: {tail - head + 1} | Static body: {dict(body_cat)}")
    fp4_names = Counter(ops[i] for i in range(head, tail + 1) if is_fp4_wmma[i])
    fp16_names = Counter(ops[i] for i in range(head, tail + 1) if is_wmma[i] and not is_fp4_wmma[i])
    print(f"  WMMA types in loop: FP4={dict(fp4_names)} FP16={dict(fp16_names)}")
    print(f"  FP4 WMMA spacing (top 5): {Counter(fp4_gaps).most_common(5)}")
    print(f"  All WMMA spacing (top 5): {Counter(wmma_gaps).most_common(5)}")
    print(
        f"  Wave split (median cyc): total={med('total'):.0f} | pro={med('pro'):.0f} ({100*med('pro')/med('total'):.1f}%) "
        f"| loop={med('loop'):.0f} ({100*med('loop')/med('total'):.1f}%) "
        f"| epi={med('epi'):.0f} ({100*med('epi')/med('total'):.1f}%) | iters={med('iters'):.0f} "
        f"| cyc/iter={med('loop')/med('iters'):.1f}"
    )

    # Note: 16x16x128 FP4 = 65536 FLOPs. At 19700 TFLOPS / 256 CUs / 4 SIMDs / ~2.3 GHz ~= 8192? Let's check both 4 cyc and 8 cyc!
    # Actually 19.7e15 / (256 * 4 * 2.4e9) = 8015 -> wait: 16x16x128 FP4 = 65536 FLOPs / 8 cyc = 8192 FLOP/cyc/SIMD (or 4 cyc = 16384)!
    # Let's infer FP4 peak cycle cost directly from machine peak: 19700 TF / 1024 SIMDs = 19.24 TF/SIMD -> at ~2.35 GHz, 8192 FLOP/cyc/SIMD -> 16x16x128 = 8 cyc (or 4 cyc at 1.2 GHz? Wait - MI455X clock!).
    # Report raw FP4 WMMAs per 1000 SIMD cycles directly (clock-independent)!
    for simd, (n4, n16, life, lp) in sorted(per_simd.items()):
        busy = union_intervals(life)
        lp_busy = union_intervals(lp)
        conc = sum(e - b for b, e in life) / max(busy, 1)
        print(
            f"  SIMD{simd}: avg_waves={conc:.2f} | total_busy={busy} cyc | "
            f"FP4_wmma={n4} ({n4*8/max(busy,1)*100:.1f}%@8c, {n4*4/max(busy,1)*100:.1f}%@4c) | "
            f"FP16_wmma={n16} | cyc/FP4_wmma={busy/max(n4,1):.2f} (loop={lp_busy/max(n4,1):.2f})"
        )

    tot_gap = sum(cat_issue_cyc.values()) or 1
    tot_stl = sum(cat_stall_cyc.values()) or 1
    print("  Loop cycle breakdown by op class (issue-gap % / stall % / count):")
    for cat, cyc in sorted(cat_issue_cyc.items(), key=lambda x: -x[1]):
        print(
            f"    {cat:10s}: {100*cyc/tot_gap:5.1f}% gap | {100*cat_stall_cyc[cat]/tot_stl:5.1f}% stall "
            f"| cnt={cat_count[cat]:7d} | avg_gap={cyc/max(cat_count[cat],1):5.1f}c avg_stl={cat_stall_cyc[cat]/max(cat_count[cat],1):5.1f}c"
        )

    print("  Top 15 hottest loop instructions (by total issue-gap cycles):")
    for ci, cyc in sorted(idx_gap.items(), key=lambda x: -x[1])[:15]:
        print(
            f"    [{ci:4d}] {100*cyc/tot_gap:5.1f}% gap (avg {cyc/idx_cnt[ci]:5.1f}c, stl {idx_stall[ci]/idx_cnt[ci]:5.1f}c, n={idx_cnt[ci]:5d}) : {isa[ci]}"
        )


if __name__ == "__main__":
    for d in sys.argv[1:]:
        analyze_dir(d)
