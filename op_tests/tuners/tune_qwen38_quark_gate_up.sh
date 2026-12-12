#!/usr/bin/env bash
# SPDX-License-Identifier: MIT

set -euo pipefail

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    cat <<'EOF'
Usage: tune_qwen38_quark_gate_up.sh [RESULTS_DIR] [TUNER_OPTIONS...]

Tune the fused Qwen3.8-27B Quark gate/up GEMM at M=1,2,4,8, N=34816,
K=5120. Use --search pruned to rank shape-aware strategies and tune LDS
layouts and cache modifiers on the finalists.

Reuse RESULTS_DIR to resume from mlp_gate_up.csv, or use --continue-from
PREVIOUS_CSV to import trials from the same kernel revision. The default
directory is ./qwen38-quark-gate-up-word-major-tuning.
Use --max-trials to bound new trials per run
or --space to change a search axis. Use --slow-cutoff and --trial-timeout to
limit slow trials. Use --build-workers (default 8) and --build-batch-size
(default 32) to control the CPU build batches. Set AITER_TUNING_PYTHON
to select Python.
EOF
    exit 0
fi

results_dir="qwen38-quark-gate-up-word-major-tuning"
if [[ $# -gt 0 && $1 != -* ]]; then
    results_dir=$1
    shift
fi
mkdir -p -- "$results_dir"
results_dir=$(cd -- "$results_dir" && pwd -P)
repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)

config_dir="$results_dir/configs/gfx1151/gemm/gemm_mxfp4_w4a16"
PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}" \
    exec "${AITER_TUNING_PYTHON:-python3}" -m op_tests.tuners.tune_mxfp4_w4a16 \
    "$@" --m 1,2,4,8 --n 34816 --k 5120 \
    --csv "$results_dir/mlp_gate_up.csv" \
    --output "$config_dir/GEMM-MXFP4-W4A16-N=34816-K=5120.json"
