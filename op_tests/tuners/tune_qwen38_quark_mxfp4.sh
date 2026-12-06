#!/usr/bin/env bash
# SPDX-License-Identifier: MIT

set -euo pipefail

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    cat <<'EOF'
Usage: tune_qwen38_quark_mxfp4.sh [RESULTS_DIR] [TUNER_OPTIONS...]

Sweep all six Qwen3.8-27B Quark MXFP4 projection shapes at powers of two from
M=1 through M=8192. Reuse RESULTS_DIR to resume CSVs from the same kernel
revision. The default directory is ./qwen38-quark-mxfp4-word-major-tuning.
Winner JSON files go under its configs/gfx1151/gemm/gemm_mxfp4_w4a16/ directory.

Tuner options include --m to override the range, --device, --space, and
--max-trials to limit new trials per projection in this invocation.
Use --build-workers (default 8) and --build-batch-size (default 32)
to control the CPU build batches.
Set AITER_TUNING_PYTHON to use a specific Python interpreter.
EOF
    exit 0
fi

results_dir="qwen38-quark-mxfp4-word-major-tuning"
if [[ $# -gt 0 && $1 != -* ]]; then
    results_dir=$1
    shift
fi
mkdir -p -- "$results_dir"
results_dir=$(cd -- "$results_dir" && pwd -P)
repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)

config_dir="$results_dir/configs/gfx1151/gemm/gemm_mxfp4_w4a16"
exit_status=0
while read -r name n k; do
    printf '\nTuning %s (N=%s, K=%s)\n' "$name" "$n" "$k"
    if PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}" \
        "${AITER_TUNING_PYTHON:-python3}" -m op_tests.tuners.tune_mxfp4_w4a16 \
        --search pruned --cache-finalists 2 --m 1,2,4,8,16,32,64,128,256,512,1024,2048,4096,8192 "$@" --n "$n" --k "$k" \
        --csv "$results_dir/$name.csv" \
        --output "$config_dir/GEMM-MXFP4-W4A16-N=$n-K=$k.json"; then
        continue
    else
        status=$?
        if ((status >= 128)); then
            exit "$status"
        fi
        printf 'Tuning failed for %s (exit %s).\n' "$name" "$status" >&2
        exit_status=1
    fi
done <<'EOF'
mlp_gate_up 34816 5120
mlp_down 5120 17408
gdn_qkvz 16384 5120
gdn_ba 96 5120
attention_qkv 14336 5120
attention_out 5120 6144
EOF
exit "$exit_status"
