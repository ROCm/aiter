#!/bin/bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
#
# Builds the FlashKDA prefill library from the sources here: ./build.sh [OUT.so]
# ROCM_PATH is a ROCm tree whose clang knows gfx1250, by default /opt/rocm.
#
# Every file is built once for each kind of plan that uses it (KIND in kda_hip.h). The
# kernels prefetch their own code, and a prefetch past the end of a kernel is a memory
# fault. So each file is built until the prefetch ends inside its shortest kernel.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
out=$(realpath -m "${1:-$src/libkda_prefill.so}")
rocm=${ROCM_PATH:-/opt/rocm}
cc=$rocm/llvm/bin/clang++
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
flags=(-x hip --rocm-path="$rocm" --offload-arch=gfx1250 -O3 -std=c++20 -ffp-contract=off)
flags+=(-fno-offload-lto -mllvm -amdgpu-kernarg-preload-count=16)
flags+=(-Wno-deprecated-declarations -Wno-int-to-pointer-cast -Wno-unused-value)

one() {
    local name=$1 kind=$2 base=$tmp/$1$2 code=0 end=1 pages=1 lines=1 room try
    for try in 1 2 3 4; do
        "$cc" "${flags[@]}" -DKIND="$kind" -DPF1="$pages" -DPFT="$lines" \
            --cuda-device-only -S "$src/$name.hip" -o "$base.s"
        code=$(grep codeLenInByte "$base.s" | grep -oE '[0-9]+$' | sort -n | head -1)
        [ "$try" -gt 1 ] && [ "$end" -le "$code" ] && break
        # The prefetch starts up to 640 bytes into the kernel: whole pages, then lines.
        room=$((code - 640))
        pages=$((room / 4096))
        lines=$(((room % 4096) / 128))
        [ "$lines" -gt 32 ] && lines=32
        [ "$lines" = 0 ] && lines=32 && pages=$((pages - 1))
        end=$((640 + pages * 4096 + lines * 128))
    done
    echo "$name kind $kind: shortest kernel $code bytes, prefetch ends at $end"
    [ "$end" -le "$code" ] || return 1
    "$cc" "${flags[@]}" -DKIND="$kind" -DPF1="$pages" -DPFT="$lines" \
        -fPIC -c "$src/$name.hip" -o "$base.o"
}

jobs=()
for job in "kda_chain 0" "kda_chain 1" "kda_chain 2" "kda_chain 3" \
    "kda_scan 0" "kda_scan 2" "kda_output 0" "kda_output 1" "kda_output 2"; do
    read -r name kind <<<"$job"
    one "$name" "$kind" &
    jobs+=($!)
done
for job in "${jobs[@]}"; do wait "$job"; done
"$cc" -shared -fno-offload-lto --rocm-path="$rocm" --hip-link --offload-arch=gfx1250 \
    "$tmp"/kda_*.o -o "$out"
echo "$out"
