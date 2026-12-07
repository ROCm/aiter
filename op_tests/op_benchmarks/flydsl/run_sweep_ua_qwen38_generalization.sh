#!/usr/bin/env bash
# Submit one gpuq job per (head config, page size) pair, wait, then merge.
# Usage: run from the worktree root: [SCENARIOS=a,b] [CONFIGS="h8k2 ..."] [SCENARIO_SET=main|heldout|gaps|all] [PAGES="16 64"] op_tests/op_benchmarks/flydsl/run_sweep_ua_qwen38_generalization.sh <outdir>
set -u
OUT=${1:?usage: $0 <outdir>}
DUR=${DUR:-45m}
SCENARIO_SET=${SCENARIO_SET:-main}
SCENARIOS=${SCENARIOS:-all}  # comma-separated scenario names
CONFIGS=${CONFIGS:-"h24k4 h12k2 h6k1 h3k1 h16k1 h8k1 h8k2"}  # space-separated
PAGES=${PAGES:-"16 64"}  # space-separated, e.g. "16 32 64"
TMO=${TMO:-2640}  # seconds, just under DUR so timeout fires before the lease ends
SCRIPT=op_tests/op_benchmarks/flydsl/sweep_ua_qwen38_generalization.py
mkdir -p "$OUT"
for X in $CONFIGS; do
  for P in $PAGES; do
    gpuq --num-gpus=1 --time=$DUR env ENABLE_CK=0 FLYDSL_RUNTIME_ENABLE_CACHE=0 PYTHONPATH=$PWD \
      timeout $TMO python3 $SCRIPT --configs $X --pages $P --scenario-set $SCENARIO_SET --scenarios $SCENARIOS --out "$OUT/${X}_p${P}.csv" \
      > "$OUT/${X}_p${P}.log" 2>&1 &
  done
done
wait
python3 $SCRIPT --merge "$OUT"
