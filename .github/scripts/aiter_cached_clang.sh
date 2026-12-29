#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# hipcc already selected the language, device targets and toolchain flags.
set -eu
compile=0
out=
previous=
for arg in "$@"; do
  if [[ "$previous" == -o ]]; then out="$arg"; fi
  if [[ "$arg" == -c ]]; then compile=1; fi
  previous="$arg"
done
if [[ "$compile" != 1 || "$out" != *.cuda.o ]]; then
  exec "$AITER_REAL_CLANG" "$@"
fi

# A stale object must never mask a successful exit with missing output.
rm -f -- "$out"
if "$SCCACHE" "$AITER_REAL_CLANG" "$@" && [[ -f "$out" && -s "$out" ]]; then
  exit 0
fi
echo "Warning: sccache failed or missing $PWD/$out, retrying original clang" >&2
touch "$AITER_CACHE_ROOT/fallback"
rm -f -- "$out"
"$AITER_REAL_CLANG" "$@"
if [[ ! -f "$out" || ! -s "$out" ]]; then
  echo "HIP compile produced no object: $PWD/$out" >&2
  exit 1
fi
