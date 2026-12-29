#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Exercise hipcc's compiler hook without a ROCm installation.
set -euo pipefail
wrapper="$(dirname "$(realpath "$0")")/aiter_cached_clang.sh"
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
cd "$tmp"
export AITER_REAL_CLANG="$tmp/clang++" SCCACHE="$tmp/sccache" AITER_CACHE_ROOT="$tmp"
cat > clang++ <<'EOF'
#!/usr/bin/env bash
set -eu
if [[ "$1" == --version ]]; then echo clang; exit 0; fi
[[ "$*" == "-c -x hip input.cu -o test.cuda.o --offload-arch=gfx942 --offload-arch=gfx950" ]]
case "${REAL_MODE:-}" in
  fail) exit 42 ;;
  empty) exit 0 ;;
  *) echo original > test.cuda.o ;;
esac
EOF
cat > sccache <<'EOF'
#!/usr/bin/env bash
set -eu
[[ "$1" == "$AITER_REAL_CLANG" ]]
case "$CACHE_MODE" in
  hit) echo cached > test.cuda.o ;;
  fail) exit 2 ;;
  empty) exit 0 ;;
esac
EOF
chmod +x clang++ sccache
compile() {
  bash "$wrapper" -c -x hip input.cu -o test.cuda.o --offload-arch=gfx942 --offload-arch=gfx950
}
[[ "$(bash "$wrapper" --version)" == clang ]]
export CACHE_MODE=hit
compile
[[ "$(cat test.cuda.o)" == cached && ! -e fallback ]]
for mode in empty fail; do
  export CACHE_MODE="$mode"
  echo stale > test.cuda.o
  compile
  [[ "$(cat test.cuda.o)" == original && -f fallback ]]
done
export REAL_MODE=fail
rc=0
compile || rc=$?
[[ "$rc" == 42 ]]
export REAL_MODE=empty
if compile; then exit 1; fi
echo "HIP compiler wrapper self-test passed"
