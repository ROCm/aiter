"""Analyze rocprofv3 ATT output directory: wall cycles by dispatch, source line, and instruction category."""
import collections
import glob
import json
import os
import sys


def analyze_dir(att_dir):
    disps = sorted(glob.glob(os.path.join(att_dir, "ui_output_agent_*_dispatch_*")))
    if not disps:
        print(f"No ui_output dispatches in {att_dir}")
        return
    print(f"=== ATT {att_dir} ({len(disps)} dispatches) ===")
    for d in disps:
        code_path = os.path.join(d, "code.json")
        if not os.path.exists(code_path):
            continue
        code = json.load(open(code_path))["code"]
        wvs = sorted(glob.glob(os.path.join(d, "se*_wv*.json")))
        if not wvs:
            continue
        # Sample first wave
        w = json.load(open(wvs[0]))["wave"]
        ins = w["instructions"]
        tot = w["end"] - w["begin"]
        if tot <= 0 or not ins:
            continue
        # Guess kernel name from first source loc
        src_files = collections.Counter()
        by_op = collections.Counter()
        by_line = collections.Counter()
        by_line_op = collections.Counter()
        for a, b in zip(ins, ins[1:] + [[w["end"], 0, 0, 0, ins[-1][4]]]):
            dt = b[0] - a[0]
            c = code[a[4]] if a[4] < len(code) else ["?", "", "", "?"]
            op = c[0].split()[0] if c[0] else "?"
            loc = c[3] if len(c) > 3 and c[3] else "?"
            if ":" in loc:
                fn, ln = loc.rsplit(":", 1)
                src_files[os.path.basename(fn)] += dt
            else:
                ln = loc
            by_op[op] += dt
            by_line[ln] += dt
            by_line_op[(ln, op, c[0][:56])] += dt
        top_src = src_files.most_common(1)[0][0] if src_files else "?"
        if "topk" not in top_src and tot < 3000:
            continue
        print(f"\nDispatch {os.path.basename(d)} ({len(wvs)} waves, src={top_src}): {tot} cyc ({tot/2130:.2f} us @2.13GHz)")
        print("  Top lines:", "  ".join(f"L{k}:{100*v/tot:.1f}%" for k, v in by_line.most_common(10)))
        print("  Top ops:  ", "  ".join(f"{k}:{100*v/tot:.1f}%" for k, v in by_op.most_common(10)))
        for (ln, op, txt), v in by_line_op.most_common(12):
            print(f"    {100*v/tot:5.1f}% ({v:6d} cyc) L{ln:>4s}  {txt}")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        analyze_dir(p)
