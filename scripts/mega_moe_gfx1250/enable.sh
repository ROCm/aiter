#!/usr/bin/env bash
# Source before importing AITER. The EP4 CSV keys are receive bounds, rounded
# up to a power of two. TPR 6144 and 16384 use 32768 and 65536 respectively.
_mega_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
_mega_configs="$(cd -- "$_mega_dir/../../aiter/configs" && pwd -P)"
_mega_tables="${AITER_CONFIG_GROUPED_FMOE:-}"
if [[ -z "$_mega_tables" ]]; then
    _mega_tables="$_mega_configs/tuned_grouped_fmoe.csv"
    for _mega_file in "$_mega_configs"/model_configs/*tuned_grouped_fmoe*.csv; do
        if [[ -f "$_mega_file" && "$_mega_file" != *untuned* ]]; then
            _mega_tables+=":$_mega_file"
        fi
    done
fi
export AITER_CONFIG_GROUPED_FMOE="$_mega_dir/dsv41_flash_ep4_e128.csv:$_mega_tables"
unset _mega_dir _mega_configs _mega_tables _mega_file

export AITER_MEGAKERNEL=0
export AITER_MEGA_S1F=1
export AITER_MEGA_PLAN_PREFETCH=0
export AITER_S1F_MAX_RECV=0
export AITER_S1F_M256_NUM_BUFFERS=4
export AITER_FLYDSL_PERSISTENT_WORKERS1=256
export AITER_FLYDSL_PERSISTENT_WORKERS2=256
export AITER_FLYDSL_A2_PRESHUFFLE=1
export AITER_EP_GEMM2_OVERLAP=1
export AITER_EP_GEMM2_MIX=1
export AITER_MOE_LOC=0
export MEGA_DISPATCH_WIRE=fp4
