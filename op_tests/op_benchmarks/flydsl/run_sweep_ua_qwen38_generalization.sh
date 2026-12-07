#!/usr/bin/env bash
# Submit one gpuq job per (head config, page size) pair, wait, then merge.
# Phase 1 (no lease): compile every FlyDSL variant into a fresh per-run cache under offlease --compile-only.
# Phase 2: each leased job gets its own copy of that cache and fails (exit 3) if it had to compile anything.
# Usage: run from the worktree root: [SCENARIOS=a,b] [CONFIGS="h8k2 ..."] [SCENARIO_SET=main|heldout|gaps|all] [PAGES="16 64"] op_tests/op_benchmarks/flydsl/run_sweep_ua_qwen38_generalization.sh <outdir>
# Env vars that change the traced kernel (AITER_UA_*) must be set for this script: phase 1 inherits them, and they
# are part of the cache key. PRECOMPILE=0 restores the old way (compile inside each lease, cache off).
set -u
OUT=${1:?usage: $0 <outdir>}
DUR=${DUR:-1m}
SCENARIO_SET=${SCENARIO_SET:-main}
SCENARIOS=${SCENARIOS:-all}  # comma-separated scenario names
CONFIGS=${CONFIGS:-"h24k4 h12k2 h6k1 h3k1 h16k1 h8k1 h8k2"}  # space-separated
PAGES=${PAGES:-"16 64"}  # space-separated, e.g. "16 32 64"
TMO=${TMO:-55}  # seconds, just under DUR so timeout fires before the lease ends
PRECOMPILE=${PRECOMPILE:-1}
SCRIPT=${SCRIPT:-op_tests/op_benchmarks/flydsl/sweep_ua_qwen38_generalization.py}
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
CSV_LIST=${CONFIGS// /,}
PAGE_LIST=${PAGES// /,}

if [ "$PRECOMPILE" = 1 ]; then
  # Fresh dir per run: never validate source edits against a stale cache.
  CACHE=$OUT/flydsl_cache
  rm -rf "$CACHE"; mkdir -p "$CACHE"
  t0=$(date +%s)
  env ENABLE_CK=0 PYTHONPATH=$PWD FLYDSL_RUNTIME_CACHE_DIR="$CACHE" FLYDSL_RUNTIME_ENABLE_CACHE=1 \
    ~/tools/offlease/offlease --compile-only python3 $SCRIPT --precompile --configs "${CSV_LIST}" \
    --pages "${PAGE_LIST}" --scenario-set $SCENARIO_SET --scenarios $SCENARIOS > "$OUT/precompile.log" 2>&1
  rc=$?
  echo "precompile rc=$rc wall=$(( $(date +%s) - t0 ))s" | tee -a "$OUT/precompile.log"
  [ $rc -eq 0 ] || { echo "precompile failed, see $OUT/precompile.log" >&2; exit $rc; }
fi

for X in $CONFIGS; do
  for P in $PAGES; do
    if [ "$PRECOMPILE" = 1 ]; then
      # Private copy per job: no writer can touch the shared cache, and no cross-job lock traffic.
      # The job fails if it compiles or adds an entry (--expect-cached).
      gpuq --num-gpus=1 --time=$DUR env ENABLE_CK=0 PYTHONPATH=$PWD FLYDSL_RUNTIME_ENABLE_CACHE=1 \
        FLYDSL_RUNTIME_CACHE_DIR="$OUT/cache_${X}_p${P}" \
        bash -c 'cp -r "$1" "$FLYDSL_RUNTIME_CACHE_DIR" && shift && exec "$@"' _ "$CACHE" \
        timeout $TMO python3 $SCRIPT --expect-cached --configs $X --pages $P --scenario-set $SCENARIO_SET --scenarios $SCENARIOS --out "$OUT/${X}_p${P}.csv" \
        > "$OUT/${X}_p${P}.log" 2>&1 &
    else
      gpuq --num-gpus=1 --time=$DUR env ENABLE_CK=0 FLYDSL_RUNTIME_ENABLE_CACHE=0 PYTHONPATH=$PWD \
        timeout $TMO python3 $SCRIPT --configs $X --pages $P --scenario-set $SCENARIO_SET --scenarios $SCENARIOS --out "$OUT/${X}_p${P}.csv" \
        > "$OUT/${X}_p${P}.log" 2>&1 &
    fi
  done
done
wait
python3 $SCRIPT --merge "$OUT"
