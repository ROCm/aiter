#!/usr/bin/env bash
set -euo pipefail
source_dir=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$source_dir/../../.." && pwd)
run=$(mktemp -d)
echo "Smoke test workspace: $run"
bash "$source_dir/build.sh" "$run"
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export AITER_WHISPER_JIT_CACHE="$run/cache"
export AITER_WHISPER_JIT_HELPER="$source_dir/compile.py"
export TRITON_CACHE_DIR="$run/triton-cache"

"$run/smoke" > "$run/cold.log" 2>&1 || { cat "$run/cold.log"; exit 1; }
AITER_WHISPER_PYTHON="$run/no-such-python" \
  "$run/smoke" > "$run/warm.log" 2>&1 || { cat "$run/warm.log"; exit 1; }
test "$(grep -c 'AITER Triton compiler invoked' "$run/cold.log")" -eq 1
for log in cold warm; do
  test "$(grep -c 'passed, max abs error' "$run/$log.log")" -eq 3
done
cat "$run/cold.log" "$run/warm.log"
