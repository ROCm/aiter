#!/usr/bin/env bash
# Two-source-tree A/B (base commit snapshot vs the checked-out tree): each arm is its own python process with
# PYTHONPATH pinned to its tree, so the arms never share imports. Run from the new tree's root.
# Usage: ab_ua_qwen38_commits.sh <precompile|run> <outdir>
#   precompile: per arm, one offlease --compile-only job per (config,page) shard into $OUT/shards/<arm>/<cfg>_p<page>,
#               merged into $OUT/cache_<arm>.
#   run:        REPEATS x (config,page) gpuq jobs; each job runs both arms back to back in one lease (arm order flips
#               with repeat parity) on a private copy of each arm's cache with --expect-cached. Results in
#               $OUT/<arm>/r<k>/<cfg>_p<page>.csv, logs in $OUT/r<k>/, per-job lease wall in $OUT/r<k>/*.wall.
# Env: BASE_TREE (snapshot root, required), CONFIGS PAGES SCENARIO_SET SCENARIOS REPEATS FIRST_REPEAT TAG DUR (seconds, e.g.
#      60, or with s/m suffix) TMO MAXJOBS. DUR overrides the per-(config,page) LEASE table; unlisted fall back to 60s.
#      TAG names the out subdir suffix for reruns (default r).
set -u
MODE=${1:?usage: $0 <precompile|run> <outdir>}
OUT=${2:?usage: $0 <precompile|run> <outdir>}
BASE_TREE=${BASE_TREE:?set BASE_TREE to the base snapshot root}
NEW_TREE=$PWD
CONFIGS=${CONFIGS:-"h24k4 h12k2 h6k1 h3k1 h16k1 h8k1 h8k2"}
PAGES=${PAGES:-"16 64"}
SCENARIO_SET=${SCENARIO_SET:-all}
SCENARIOS=${SCENARIOS:-all}
REPEATS=${REPEATS:-3}
FIRST_REPEAT=${FIRST_REPEAT:-1}
TAG=${TAG:-r}
MAXJOBS=${MAXJOBS:-12}
# Lease --time per (config,page), seconds: 1.3 x measured both-arm total, ceil to 5 s.
# Re-derived from repeat-1 measured walls (45-67 s): ceil-to-5s(1.1 x max wall).
declare -A LEASE=(
  [h24k4_p16]=75 [h24k4_p64]=70 [h12k2_p16]=65 [h12k2_p64]=60 [h6k1_p16]=55 [h6k1_p64]=55 [h3k1_p16]=50 [h3k1_p64]=50
  [h16k1_p16]=70 [h16k1_p64]=65 [h8k1_p16]=60 [h8k1_p64]=55 [h8k2_p16]=60 [h8k2_p64]=55)
DUR=${DUR:-}
TMO=${TMO:-}
SCRIPT=op_tests/op_benchmarks/flydsl/sweep_ua_qwen38_generalization.py
declare -A TREE=([base]=$BASE_TREE [new]=$NEW_TREE)
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
COMMON="--scenario-set $SCENARIO_SET --scenarios $SCENARIOS"
PRECOMMON="--scenario-set all --scenarios all"
export BASE_TREE NEW_TREE SCRIPT COMMON TAG

if [ "$MODE" = precompile ]; then
  t0=$(date +%s)
  rm -rf "$OUT/shards" "$OUT"/cache_*
  for arm in base new; do
    for X in $CONFIGS; do for P in $PAGES; do
      while [ "$(jobs -rp | wc -l)" -ge "$MAXJOBS" ]; do sleep 1; done
      d=$OUT/shards/$arm/${X}_p$P; mkdir -p "$d"
      ( cd /tmp && env ENABLE_CK=0 PYTHONPATH=${TREE[$arm]} FLYDSL_RUNTIME_CACHE_DIR="$d/cache" \
          FLYDSL_RUNTIME_ENABLE_CACHE=1 ~/tools/offlease/offlease --compile-only python3 ${TREE[$arm]}/$SCRIPT --precompile \
          --configs $X --pages $P $PRECOMMON > "$d/precompile.log" 2>&1
        echo $? > "$d/rc" ) &
    done; done
  done
  wait
  n=0; bad=0
  for f in "$OUT"/shards/*/*/rc; do
    n=$((n+1)); rc=$(cat "$f")
    [ "$rc" = 0 ] || { bad=$((bad+1)); echo "shard $(dirname "$f") rc=$rc"; }
  done
  echo "shards=$n failed=$bad compile_wall=$(( $(date +%s) - t0 ))s"
  [ "$bad" = 0 ] || exit 1
  for arm in base new; do
    mkdir -p "$OUT/cache_$arm"
    for d in "$OUT"/shards/$arm/*/cache; do cp -a --update=none "$d"/. "$OUT/cache_$arm"/; done
    echo "merged $arm: $(rg --files "$OUT/cache_$arm" | rg -c '\.pkl$') pkl"
  done
  exit 0
fi

for k in $(seq "$FIRST_REPEAT" $((FIRST_REPEAT + REPEATS - 1))); do
  if [ $((k % 2)) = 1 ]; then ORDER="base new"; else ORDER="new base"; fi
  for arm in base new; do mkdir -p "$OUT/$arm/$TAG$k"; done
  r=$OUT/$TAG$k; mkdir -p "$r"
  for X in $CONFIGS; do for P in $PAGES; do
    lease=${LEASE[${X}_p$P]:-60}
    jdur=${DUR:-${lease}s}; case $jdur in *[sm]) ;; *) jdur=${jdur}s;; esac
    jtmo=${TMO:-$(( 2 * ${jdur%[sm]} > 60 ? 2 * ${jdur%[sm]} : 60 ))}
    gpuq --num-gpus=1 --time=$jdur env ENABLE_CK=0 FLYDSL_RUNTIME_ENABLE_CACHE=1 \
      bash -c '
        t0=$(date +%s.%N); X=$1; P=$2; k=$3; OUT=$4; r=$5; jtmo=$6; order=$7; shift 7
        for arm in $order; do
          if [ $arm = base ]; then T=$BASE_TREE; else T=$NEW_TREE; fi
          c=$r/cache_${arm}_${X}_p$P; cp -r "$OUT/cache_$arm" "$c"
          cd /tmp && env PYTHONPATH=$T FLYDSL_RUNTIME_CACHE_DIR=$c timeout $jtmo python3 $T/$SCRIPT --expect-cached \
            --configs $X --pages $P $COMMON --repeat $k --out "$OUT/$arm/$TAG$k/${X}_p$P.csv" \
            > "$r/${X}_p${P}_$arm.log" 2>&1
          echo "$arm rc=$?" >> "$r/${X}_p$P.rc"
          rm -rf "$c"
        done
        echo "$(echo "$(date +%s.%N) - $t0" | bc)" > "$r/${X}_p$P.wall"
      ' _ $X $P $k "$OUT" "$r" $jtmo "$ORDER" > "$r/${X}_p$P.job.log" 2>&1 &
  done; done
  wait
done
