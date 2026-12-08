#!/usr/bin/env bash
# Stage 4 host-vs-tile A/B: shared sharded precompile, merged per-arm cache, leased jobs with --expect-cached.
# Usage (from the worktree root): ab_ua_qwen38_host_tile.sh <precompile|run> <outdir>
#   precompile: per arm, one offlease --compile-only job per (config,page) shard, each into its own dir
#               $OUT/shards/<arm>/<cfg>_p<page>; then merge into $OUT/cache_<arm> (cp -a --update=none; keys are
#               content hashes, so duplicates across shards are identical). Counts offlease exit 86.
#   run:        REPEATS x (config,page) gpuq jobs, each timing every arm in one process (--arms) on shared inputs and
#               reference: private copy of $OUT/cache_both, --expect-cached (CACHE MISS + exit 3 on any compile or
#               new entry), results in $OUT/<arm>/r<k>/, logs in $OUT/r<k>/.
# Env: CONFIGS PAGES SCENARIO_SET SCENARIOS ARMS REPEATS DUR TMO MAXJOBS (shards in flight). AITER_UA_SPLIT_POLICY is set
# per arm here, so do not set it yourself. Rebuild after any source edit.
set -u
MODE=${1:?usage: $0 <precompile|run> <outdir>}
OUT=${2:?usage: $0 <precompile|run> <outdir>}
CONFIGS=${CONFIGS:-"h24k4 h12k2 h6k1 h3k1 h16k1 h8k1 h8k2"}
PAGES=${PAGES:-"16 64"}
SCENARIO_SET=${SCENARIO_SET:-main}
SCENARIOS=${SCENARIOS:-all}
ARMS=${ARMS:-"host tile"}
REPEATS=${REPEATS:-3}
DUR=${DUR:-1m}
TMO=${TMO:-55}
MAXJOBS=${MAXJOBS:-12}
SCRIPT=op_tests/op_benchmarks/flydsl/sweep_ua_qwen38_generalization.py
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
COMMON="--scenario-set $SCENARIO_SET --scenarios $SCENARIOS"
# Precompile the union (all) so any SCENARIO_SET at run time hits the cache.
PRECOMMON="--scenario-set all --scenarios all"

if [ "$MODE" = precompile ]; then
  t0=$(date +%s)
  rm -rf "$OUT/shards" "$OUT"/cache_*
  # Per-shard dirs: no concurrent writers on one cache, merge is a plain copy.
  for arm in $ARMS; do
    for X in $CONFIGS; do for P in $PAGES; do
      while [ "$(jobs -rp | wc -l)" -ge "$MAXJOBS" ]; do sleep 1; done
      d=$OUT/shards/$arm/${X}_p$P; mkdir -p "$d"
      ( env ENABLE_CK=0 PYTHONPATH=$PWD AITER_UA_SPLIT_POLICY=$arm FLYDSL_RUNTIME_CACHE_DIR="$d/cache" \
          FLYDSL_RUNTIME_ENABLE_CACHE=1 ~/tools/offlease/offlease --compile-only python3 $SCRIPT --precompile \
          --configs $X --pages $P $PRECOMMON > "$d/precompile.log" 2>&1
        echo $? > "$d/rc" ) &
    done; done
  done
  wait
  n=0; bad=0; n86=0
  for f in "$OUT"/shards/*/*/rc; do
    n=$((n+1)); rc=$(cat "$f")
    [ "$rc" = 0 ] || { bad=$((bad+1)); echo "shard $(dirname "$f") rc=$rc"; }
    [ "$rc" = 86 ] && n86=$((n86+1))
  done
  echo "shards=$n failed=$bad rc86=$n86 compile_wall=$(( $(date +%s) - t0 ))s"
  [ "$bad" = 0 ] || exit 1
  for arm in $ARMS; do
    mkdir -p "$OUT/cache_$arm"
    for d in "$OUT"/shards/$arm/*/cache; do cp -a --update=none "$d"/. "$OUT/cache_$arm"/; done
    echo "merged $arm: $(rg --files "$OUT/cache_$arm" | rg -c '\.pkl$') pkl"
  done
  # Run jobs time both arms in one process: one cache holding both. Names are content hashes that encode the
  # policy (split_tile is in the kernel key), so a same-name file with different bytes is a bug.
  mkdir -p "$OUT/cache_both"
  for arm in $ARMS; do cp -a --update=none "$OUT/cache_$arm"/. "$OUT/cache_both"/; done
  for arm in $ARMS; do
    (cd "$OUT/cache_$arm" && for f in $(rg --files); do cmp -s "$f" "$OUT/cache_both/$f" || echo "COLLISION $arm $f"; done)
  done
  echo "cache_both: $(rg --files "$OUT/cache_both" | rg -c '\.pkl$') pkl"
  exit 0
fi

ARMLIST=${ARMS// /,}
for k in $(seq 1 "$REPEATS"); do
  for arm in $ARMS; do mkdir -p "$OUT/$arm/r$k"; done
  for X in $CONFIGS; do for P in $PAGES; do
    # One lease per (config,page,repeat): inputs and reference are built once and both arms are timed on them,
    # the arm order alternating per scenario and flipped by repeat parity. The policy is switched in-process.
    r=$OUT/r$k
    mkdir -p "$r"
    gpuq --num-gpus=1 --time=$DUR env ENABLE_CK=0 PYTHONPATH=$PWD \
      FLYDSL_RUNTIME_ENABLE_CACHE=1 FLYDSL_RUNTIME_CACHE_DIR="$r/cache_${X}_p$P" \
      bash -c 'cp -r "$1" "$FLYDSL_RUNTIME_CACHE_DIR" && shift && exec "$@"' _ "$OUT/cache_both" \
      timeout $TMO python3 $SCRIPT --expect-cached --configs $X --pages $P $COMMON --arms "$ARMLIST" --repeat $k \
      --out "$OUT/{arm}/r$k/${X}_p$P.csv" > "$r/${X}_p$P.log" 2>&1 &
  done; done
  wait  # one repeat at a time so repeats are not queued behind each other
done
echo "cache misses (jobs with CACHE MISS):"
rg -c 'CACHE MISS' "$OUT"/r*/*.log || echo "none"
for arm in $ARMS; do for k in $(seq 1 "$REPEATS"); do python3 $SCRIPT --merge "$OUT/$arm/r$k"; done; done
