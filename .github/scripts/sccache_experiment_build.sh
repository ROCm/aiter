#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
set -euo pipefail
restore=0
src="$GITHUB_WORKSPACE"
use=1
case "$MODE" in
  seed) src="$src/seed-source" ;;
  baseline) use=0 ;;
  warm)
    restore=$(($(date +%s) - RESTORE_START))
    test -n "$(find "$CACHE/cache" -type f -print -quit)"
    ;;
  *) exit 2 ;;
esac
image=$(docker image inspect --format '{{.Id}}' "$DOCKER_IMAGE")
echo "image=$image" >> "$GITHUB_OUTPUT"
echo "restore=$restore" >> "$GITHUB_OUTPUT"
start=$(date +%s)
# Fresh container filesystem for each build. Only the cache crosses jobs.
docker run --rm --pull=never --network=host \
  -e MODE -e GPU_ARCHS -e MAX_JOBS -e PREBUILD_KERNELS=1 \
  -e AITER_USE_SCCACHE="$use" -e SCCACHE_CACHE_SIZE=20G \
  -e AITER_SCCACHE_ROOT=/tmp/aiter-sccache -e SCCACHE_DIR=/transfer/cache \
  -e OWNER="$(id -u):$(id -g)" -v "$CACHE:/transfer" \
  -v "$src:/source:ro" -w /workspace "$image" bash -lc '
    set -euo pipefail
    cp -a /source/. /workspace/
    git config --global --add safe.directory /workspace
    bash .github/scripts/aiter_wheel_build_deps.sh
    if [[ "$MODE" != baseline ]]; then
      cleanup() {
        if [[ -n "${SCCACHE:-}" ]]; then
          "$SCCACHE" --show-stats || true
          "$SCCACHE" --stop-server || true
        fi
        du -sh /transfer/cache || true
        chown -R "$OWNER" /transfer
      }
      trap cleanup EXIT
      . .github/scripts/sccache_prebuild_experiment_env.sh
      test "$AITER_USE_SCCACHE" = 1
      "$SCCACHE" --zero-stats
    fi
    echo "mode=$MODE archs=$GPU_ARCHS revision=$(git rev-parse HEAD)"
    t=$(date +%s)
    python setup.py bdist_wheel
    echo "wheel_seconds=$(($(date +%s) - t))"
    ls -lh dist/*.whl
    find aiter/jit/build -name "*.cuda.o" -type f -size +0c > /tmp/objects
    test -s /tmp/objects
    echo "objects=$(wc -l < /tmp/objects)"
    if [[ "$MODE" != baseline ]]; then
      "$SCCACHE" --show-stats --stats-format=json
    fi
  ' 2>&1 | tee experiment.log
seconds=$(($(date +%s) - start))
echo "seconds=$seconds" >> "$GITHUB_OUTPUT"
{
  echo "$MODE ($GPU_ARCHS) build ${seconds}s, cache restore ${restore}s, image $image"
  grep -E "^(objects=|wheel_seconds=|Compile requests |Cache (hits|misses) |Compilation failures |Cache (read|write) errors )" experiment.log
} | tee -a "$GITHUB_STEP_SUMMARY"
