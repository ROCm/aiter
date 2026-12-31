#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# find-run and select run on the Actions host. The other commands run inside aiter_test.
set -euo pipefail

find_run() {
    local run source=${FLYDSL_EXPERIMENT:-}
    if [[ "$source" == cold ]]; then
        return 0
    fi
    if [[ -n "$source" ]]; then
        # Only the previous full-suite experiment may seed this benchmark.
        [[ "$source" == 52910290798 && "$source" != "$GITHUB_RUN_ID" ]] || return 1
        run=$(gh api "repos/$GITHUB_REPOSITORY/actions/runs/$source" \
            --jq '[.path, .event, .head_branch, .head_sha, .conclusion] | join(" ")')
        if [[ "$run" != ".github/workflows/aiter-test.yaml workflow_dispatch $GITHUB_REF_NAME 1ba22d220a7181a9ddda4aca9cb0882c3466c681 success" ]]; then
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

select_tests() {
    # Use the merge commit's main parent and the selector's own PR file list.
    git -C selector-pr diff --name-only HEAD^2 HEAD > changed_aiter_files.list
    cp -r selector-pr/.github/aiter-test-selection .github/
    cp selector-pr/.github/scripts/{select_aiter_tests.py,split_tests.sh} .github/scripts/
    python3 .github/scripts/select_aiter_tests.py --changed-files changed_aiter_files.list
    bash .github/scripts/split_tests.sh --shards 8 --test-type aiter --select-file selected_aiter_tests.list
    sha256sum aiter_shard_*.list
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
            echo "::error::Incomplete FlyDSL snapshot (missing $name)" >&2
            return 1
        fi
        tar --skip-old-files -xf "$part" -C "$stage"
        if [[ "$name" == "$FLYDSL_SNAPSHOT" ]]; then
            tar -tf "$part" | sed -n "s|^\./\(.*\.o\)$|$cache/\1|p" > /tmp/local-objects
        fi
    done
    find "$stage" -type f -name '*.o' -printf "$cache/%P\n" > /tmp/restored-objects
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
remote = restored - set(lines("local-objects"))
print(f"FlyDSL cross-shard-only loads={sum(path in remote for path in loads)}")
print(
    f"FlyDSL restored={len(restored)} loads={len(loads)} hits={hits} "
    f"unique={len(unique)} reused={len(unique & restored)}"
)
source = os.environ.get("FLYDSL_EXPERIMENT")
if source and ((source == "cold" and restored) or (source != "cold" and (not restored or (loads and not hits)))):
    raise SystemExit("FlyDSL experiment failed: expected cold loads or confirmed warm hits")
PY
}

cache=/tmp/ci-flydsl
case "${1:-}" in
    find-run) find_run ;;
    select) select_tests ;;
    restore) restore ;;
    pack) pack ;;
    measure) measure ;;
    *) echo "Usage: $0 {find-run|select|restore|pack|measure}" >&2; exit 2 ;;
esac
