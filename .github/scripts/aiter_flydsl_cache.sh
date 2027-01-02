#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# find-run runs on the Actions host. The other commands run inside aiter_test.
set -euo pipefail

find_run() {
    local run
    run=$(gh api "repos/$GITHUB_REPOSITORY/actions/workflows/aiter-test.yaml/runs?branch=main&event=schedule&status=success&per_page=1" \
        --jq '.workflow_runs[0].id // empty')
    echo "run=$run" >> "$GITHUB_OUTPUT"
}

restore() {
    # A selected test can move to any shard. Combine all parts for this GPU
    # in stable order, keeping the first copy of each content-addressed path.
    local stage part name total i
    local -a parts=(/tmp/flydsl-input/flydsl-v1-*/cache.tar)
    total=${#parts[@]}
    stage=$(mktemp -d /tmp/flydsl-stage.XXXXXXXX)
    for ((i=0; i<total; i++)); do
        name="${FLYDSL_SNAPSHOT%-*-*}-$total-$i"
        part="/tmp/flydsl-input/$name/cache.tar"
        if [[ ! -s "$part" ]]; then
            echo "::warning::Incomplete FlyDSL snapshot (missing $name)" >&2
            return 1
        fi
        tar --skip-old-files -xf "$part" -C "$stage"
    done
    mv -T "$stage" "$cache"
    echo "Restored $total FlyDSL shards"
}

pack() {
    # stdout is the archive. Never carry failed replays, locks or logs forward.
    cd "$cache"
    find . -type f \( -name '*.o' -o -name '*.json' -o -name '*.pkl' \
        -o -name '*.done' -o -name fingerprint.manifest \) -print0 |
        tar --null -T - -cf -
}

cache=/tmp/ci-flydsl
case "${1:-}" in
    find-run) find_run ;;
    restore) restore ;;
    pack) pack ;;
    *) echo "Usage: $0 {find-run|restore|pack}" >&2; exit 2 ;;
esac
