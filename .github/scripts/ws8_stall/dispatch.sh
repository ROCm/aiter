#!/usr/bin/env bash
# Run the ws8-stall experiment on the CI 8-GPU runners, one job at a time, and
# analyze each job log. Runs on your machine with an authenticated `gh`.
#
#   .github/scripts/ws8_stall/dispatch.sh [runs=2] [outdir=ws8_stall_runs]
#   .github/scripts/ws8_stall/dispatch.sh fetch <run_id>... [-- outdir]   # re-analyze runs
#
# Env overrides: WS8_REF (branch to test), WS8_RUNNER, WS8_TESTS.
# The workflow passes only the test list through, so the probe runs with the
# defaults in probe.py (3 rounds of DEFAULT_WORLDS, 40 s each, ~25 min); change them on
# the branch and push to vary the experiment.
# One job at a time on purpose: aiter-revert-fast keeps one running and one
# pending run per (ref, runner), so a third concurrent dispatch would cancel the
# pending one, and the runner pool is shared with main and PR CI.
set -euo pipefail

REPO=ROCm/aiter
WF=aiter-revert-fast.yml
REF=${WS8_REF:-users/vpietila/ci-ws8-stall-probe}
RUNNER=${WS8_RUNNER:-linux-aiter-do-mi350x-8}
TESTS=${WS8_TESTS:-".github/scripts/ws8_stall/probe.py"}
here=$(cd "$(dirname "$0")" && pwd)

fetch() {  # <run_id> <outdir>: download the job log and analyze it
    local id=$1 out=$2 job
    job=$(gh run view "$id" -R "$REPO" --json jobs \
        --jq '.jobs[] | select(.name | startswith("Focused validation")) | .databaseId')
    gh api "repos/$REPO/actions/jobs/$job/logs" > "$out/run_${id}.log"
    python3 "$here/analyze.py" "$out/run_${id}.log" | tee "$out/run_${id}.txt"
}

if [[ "${1:-}" == "fetch" ]]; then
    shift
    ids=() out=ws8_stall_runs
    while [[ $# -gt 0 ]]; do
        if [[ "$1" == "--" ]]; then out=$2; break; fi
        ids+=("$1"); shift
    done
    mkdir -p "$out"
    for id in "${ids[@]}"; do fetch "$id" "$out"; done
    exit 0
fi

runs=${1:-2}
out=${2:-ws8_stall_runs}
me=$(gh api user --jq .login)
mkdir -p "$out"

latest() {
    gh run list -R "$REPO" --workflow "$WF" --event workflow_dispatch --user "$me" -L 1 \
        --json databaseId --jq '.[0].databaseId // 0'
}

for i in $(seq 1 "$runs"); do
    before=$(latest)
    gh workflow run "$WF" -R "$REPO" --ref main \
        -f ref="$REF" -f runner="$RUNNER" -f test_files="$TESTS"
    id=$before
    for _ in $(seq 1 60); do
        sleep 5
        id=$(latest)
        [[ "$id" != "$before" ]] && break
    done
    if [[ "$id" == "$before" ]]; then
        echo "dispatch $i: the new run did not show up; stopping" >&2
        exit 1
    fi
    echo "run $i/$runs: https://github.com/$REPO/actions/runs/$id"
    gh run watch "$id" -R "$REPO" --interval 60 > /dev/null || true
    gh run view "$id" -R "$REPO" --json conclusion --jq '"  conclusion: " + .conclusion'
    fetch "$id" "$out"
done
