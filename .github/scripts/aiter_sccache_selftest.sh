#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Exercise two live wheel-build servers on the same host without ROCm.
set -euo pipefail

env_script=$(realpath "$(dirname "$0")/aiter_sccache_env.sh")
work=$(mktemp -d)
sockets=()
cleanup() {
  for socket in "${sockets[@]}"; do
    SCCACHE_SERVER_UDS="$socket" "$SCCACHE" --stop-server >/dev/null 2>&1 || true
    rm -f -- "$socket" "$socket.lock"
    rmdir "${socket%/*}" || true
  done
  rm -rf -- "$work"
}
trap cleanup EXIT
cd "$work"
unset SCCACHE_SERVER_UDS SCCACHE_DIR AITER_SCCACHE_CONFIG_ONLY
export AITER_USE_SCCACHE=1 AITER_SCCACHE_ROOT="$work/config"
export AITER_SCCACHE_VERSION=v0.23.0
AITER_SCCACHE_CONFIG_ONLY=1 source "$env_script"
[[ ! -e "$AITER_SCCACHE_ROOT" && -z "${SCCACHE_SERVER_UDS+x}" ]]

# Pin and verify the Linux x86_64 release used on the hosted CI runner.
archive="sccache-${AITER_SCCACHE_VERSION}-x86_64-unknown-linux-musl"
curl -fsSL --retry 3 --max-time 60 -o release.tgz \
  "https://github.com/mozilla/sccache/releases/download/${AITER_SCCACHE_VERSION}/${archive}.tar.gz"
echo "14a7dbbc66390341a5107c442d01e2c79b384d9730eaa5e480c7fbb75133fecb  release.tgz" | sha256sum -c -
tar -xzf release.tgz "$archive/sccache"

start_build() {
  export AITER_SCCACHE_ROOT="$work/$1" SCCACHE_SERVER_PORT=0
  unset SCCACHE_SERVER_UDS SCCACHE_DIR
  AITER_SCCACHE_CONFIG_ONLY=1 source "$env_script"
  mkdir -p "$(dirname "$SCCACHE")"
  ln -s "$work/$archive/sccache" "$SCCACHE"
  source "$env_script"
  [[ -z "${SCCACHE_SERVER_PORT+x}" && -S "$SCCACHE_SERVER_UDS" ]]
  sockets+=("$SCCACHE_SERVER_UDS")
  cd "$AITER_SCCACHE_ROOT"
  echo "int value(void) { return $1; }" > test.c
  "$SCCACHE" gcc -c test.c -o test.o
  test -s test.o
}

start_build 1
first=$SCCACHE_SERVER_UDS
start_build 2
[[ "$first" != "$SCCACHE_SERVER_UDS" && -S "$first" ]]
SCCACHE_SERVER_UDS="$first" "$SCCACHE" --stop-server > first.stats
grep -E '^Compile requests +1$' first.stats
mv test.o original.o
"$SCCACHE" gcc -c test.c -o test.o
cmp original.o test.o
"$SCCACHE" --show-stats > stats
grep -E '^Compile requests +2$' stats
grep -E '^Cache hits +1$' stats
