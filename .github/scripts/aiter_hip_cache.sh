#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Container-local only. Never start sccache during codegen or input hashing.
set -euo pipefail
root=/tmp/aiter-hip-cache
case "$1" in
  prepare)
    [[ "$(uname -m)" == x86_64 ]]
    mkdir "$root"
    mkdir "$root/bin" "$root/cache"
    archive=sccache-v0.23.0-x86_64-unknown-linux-musl.tar.gz
    curl -fsSL --retry 2 --max-time 90 -o "$root/$archive" \
      "https://github.com/mozilla/sccache/releases/download/v0.23.0/$archive"
    echo "14a7dbbc66390341a5107c442d01e2c79b384d9730eaa5e480c7fbb75133fecb  $root/$archive" | sha256sum -c -
    tar -xzf "$root/$archive" -C "$root" --strip-components=1 "${archive%.tar.gz}/sccache"
    install -m 755 .github/scripts/aiter_cached_clang.sh "$root/bin/clang++"
    ;;
  build)
    shift
    real="${HIP_CLANG_PATH:-${ROCM_PATH:-/opt/rocm}/lib/llvm/bin}/clang++"
    export SCCACHE="$root/sccache" SCCACHE_DIR="$root/cache" SCCACHE_CACHE_SIZE=2G
    export SCCACHE_DIRECT=false
    if [[ ! -x "$real" ]] || ! "$SCCACHE" --start-server; then
      echo "::warning::HIP cache unavailable, using standard hipcc"
      exec "$@"
    fi
    export AITER_REAL_CLANG="$real" AITER_CACHE_ROOT="$root"
    # Only this prebuild sees the wrapper. hipcc still drives every HIP compile.
    status=0
    HIP_CLANG_PATH="$root/bin" "$@" || status=$?
    "$SCCACHE" --show-stats || true
    if "$SCCACHE" --stop-server && [[ "$status" == 0 && ! -e "$root/fallback" ]] &&
       [[ -n "$(find "$root/cache" -type f -size +0c -print -quit)" ]]; then
      touch "$root/complete"
    fi
    exit "$status"
    ;;
  *) exit 2 ;;
esac
