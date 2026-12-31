#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# find-run runs on the Actions host. The other commands run inside aiter_test.
set -euo pipefail

find_run() {
    local run source=${FLYDSL_EXPERIMENT:-}
    if [[ "$source" == cold ]]; then
        return 0
    fi
    if [[ -n "$source" ]]; then
        # A rerun can lose its artifacts. Pin a separate successful dispatch.
        [[ "$source" =~ ^[1-9][0-9]+$ && "$source" != "$GITHUB_RUN_ID" ]] || return 1
        run=$(gh api "repos/$GITHUB_REPOSITORY/actions/runs/$source" \
            --jq '[.path, .event, .head_branch, .head_sha, .conclusion] | join(" ")')
        if [[ "$run" != ".github/workflows/aiter-test.yaml workflow_dispatch $GITHUB_REF_NAME $GITHUB_SHA success" ]]; then
            echo "::error::FlyDSL producer does not match this experiment" >&2
            return 1
        fi
        echo "run=$source" >> "$GITHUB_OUTPUT"
        return 0
    fi

    run=$(gh api "repos/$GITHUB_REPOSITORY/actions/workflows/aiter-test.yaml/runs?branch=main&event=schedule&status=success&per_page=1" \
        --jq '.workflow_runs[0].id // empty')
    echo "run=$run" >> "$GITHUB_OUTPUT"
}

restore() {
    # Only activate a complete archive. A failed extraction leaves a cold cache.
    local stage
    stage=$(mktemp -d /tmp/flydsl-stage.XXXXXXXX)
    tar -xf - -C "$stage"
    mv -T "$stage" "$cache"
    find "$cache" -type f -name '*.o' > /tmp/restored-objects
}

pack() {
    # stdout is the archive. Never carry failed replays, locks or logs forward.
    cd "$cache"
    find . -type f \( -name '*.o' -o -name '*.json' -o -name '*.pkl' \
        -o -name '*.done' -o -name fingerprint.manifest \) -print0 |
        tar --null -T - -cf -
}

measure() {
    python3 - <<'PY'
import os
from pathlib import Path


def lines(name):
    path = Path("/tmp") / name
    return path.read_text().splitlines() if path.exists() else []


restored = set(lines("restored-objects"))
loads = lines("loaded-objects")
unique = set(loads)
hits = sum(path in restored for path in loads)
print(
    f"FlyDSL restored={len(restored)} loads={len(loads)} hits={hits} "
    f"unique={len(unique)} reused={len(unique & restored)}"
)
source = os.environ.get("FLYDSL_EXPERIMENT")
if source and (not loads or (source == "cold" and restored) or (source != "cold" and not hits)):
    raise SystemExit("FlyDSL experiment failed: expected cold loads or confirmed warm hits")
PY
}

cache=/tmp/ci-flydsl
case "${1:-}" in
    find-run) find_run ;;
    restore) restore ;;
    pack) pack ;;
    measure) measure ;;
    *) echo "Usage: $0 {find-run|restore|pack|measure}" >&2; exit 2 ;;
esac
