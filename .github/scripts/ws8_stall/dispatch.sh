#!/usr/bin/env bash
# Run the ws8-stall experiment on the CI 8-GPU runners, one job at a time, and
# analyze each job log. Runs on your machine with an authenticated `gh`.
#
#   .github/scripts/ws8_stall/dispatch.sh [runs=3] [outdir=ws8_stall_runs]
#
# Env overrides: WS8_REF (branch to test), WS8_RUNNER, WS8_TESTS.
# One job at a time on purpose: aiter-revert-fast keeps one running and one
# pending run per (ref, runner), so a third concurrent dispatch would cancel the
# pending one, and the runner pool is shared with main and PR CI.
set -euo pipefail

REPO=ROCm/aiter
WF=aiter-revert-fast.yml
REF=${WS8_REF:-users/vpietila/ci-ws8-stall-probe}
RUNNER=${WS8_RUNNER:-linux-aiter-do-mi350x-8}
TESTS=${WS8_TESTS:-".github/scripts/ws8_stall/probe.py op_tests/multigpu_tests/test_ar_add_lamport.py op_tests/multigpu_tests/test_custom_allreduce_lamport.py op_tests/multigpu_tests/test_custom_allreduce.py .github/scripts/ws8_stall/probe.py"}
runs=${1:-3}
out=${2:-ws8_stall_runs}
here=$(cd "$(dirname "$0")" && pwd)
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
    job=$(gh run view "$id" -R "$REPO" --json jobs \
        --jq '.jobs[] | select(.name | startswith("Focused validation")) | .databaseId')
    gh api "repos/$REPO/actions/jobs/$job/logs" > "$out/run_${id}.log"
    python3 "$here/analyze.py" "$out/run_${id}.log" | tee "$out/run_${id}.txt"
done
