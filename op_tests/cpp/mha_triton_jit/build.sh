#!/usr/bin/env bash
set -euo pipefail
source_dir=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$source_dir/../../.." && pwd)
rocm=${ROCM_PATH:-/opt/rocm}
output=${1:-"$PWD/mha-triton-jit-build"}
mkdir -p "$output"

"$rocm/bin/hipcc" -std=c++17 -O2 -fPIC -shared -I"$repo/csrc/include" \
  "$repo/csrc/cpp_itfs/mha_triton_jit.cpp" -o "$output/libaiter_whisper_jit.so"
cp "$repo/csrc/include/mha_triton_jit.h" "$output/aiter_whisper_jit.h"
"$rocm/bin/hipcc" -std=c++17 -O2 -I"$repo/csrc/include" "$source_dir/smoke.cpp" \
  -L"$output" -laiter_whisper_jit -Wl,-rpath,'$ORIGIN' -o "$output/smoke"
