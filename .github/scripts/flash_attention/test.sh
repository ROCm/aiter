#!/usr/bin/env bash
# Run the Flash Attention Triton tests of aiter CI. CI and a local container run the same lines.
#
# Usage: test.sh <v2-pr | v2-pr-rdna3 | v2-full | v3-pr | v3-full>
#   Run it in a container that has flash-attention at /flash-attention.
#
# Each pytest line is its own process. A failure or abort does not stop the next line, and the
# script fails if a line fails. Skip a known failure with a --deselect line under its test.
# A --deselect ID is relative to pytest's rootdir: tests/ for v2 (tests/pyproject.toml).
set -euo pipefail
cd /flash-attention || exit 2
export FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE
# These tests run the default, which is autotune off. Stop if autotune is on.
python -c "from aiter.ops.triton._triton_kernels.attention.dao_ai.utils import AUTOTUNE; assert AUTOTUNE == 'off', 'autotune is on: unset FLASH_ATTENTION_TRITON_AMD_AUTOTUNE'"
V2=tests/test_flash_attn_triton_amd.py
V3=hopper/test_flash_attn_triton_amd.py
status=0
# Triton 3.9: these fault or hang in bwd_kernel_fused_causal (LLVM miscompile, fix pending in
# https://github.com/llvm/llvm-project/pull/226689). All are dropout 0.17, causal, mha, in pairs
# over kvpacked: d 96 and 111 without alibi, d 128 with and without, d 160 and 192 with alibi.
# An abort ends the whole pytest line.
OUTPUT_KNOWN_FAIL=(
    --deselect "test_flash_attn_triton_amd.py::test_flash_attn_output[0.0-0.17-2048-2048-96-True-False-False-False-mha-dtype0-True]"
    --deselect "test_flash_attn_triton_amd.py::test_flash_attn_output[0.0-0.17-2048-2048-96-True-False-False-False-mha-dtype0-False]"
    --deselect "test_flash_attn_triton_amd.py::test_flash_attn_output[0.0-0.17-2048-2048-111-True-False-False-False-mha-dtype0-True]"
    --deselect "test_flash_attn_triton_amd.py::test_flash_attn_output[0.0-0.17-2048-2048-111-True-False-False-False-mha-dtype0-False]"
    --deselect "test_flash_attn_triton_amd.py::test_flash_attn_output[0.0-0.17-2048-2048-128-True-False-False-False-mha-dtype0-True]"
    --deselect "test_flash_attn_triton_amd.py::test_flash_attn_output[0.0-0.17-2048-2048-128-True-False-False-False-mha-dtype0-False]"
    --deselect "test_flash_attn_triton_amd.py::test_flash_attn_output[0.0-0.17-2048-2048-128-True-False-True-False-mha-dtype0-True]"
    --deselect "test_flash_attn_triton_amd.py::test_flash_attn_output[0.0-0.17-2048-2048-128-True-False-True-False-mha-dtype0-False]"
    --deselect "test_flash_attn_triton_amd.py::test_flash_attn_output[0.0-0.17-2048-2048-160-True-False-True-False-mha-dtype0-True]"
    --deselect "test_flash_attn_triton_amd.py::test_flash_attn_output[0.0-0.17-2048-2048-160-True-False-True-False-mha-dtype0-False]"
    --deselect "test_flash_attn_triton_amd.py::test_flash_attn_output[0.0-0.17-2048-2048-192-True-False-True-False-mha-dtype0-True]"
    --deselect "test_flash_attn_triton_amd.py::test_flash_attn_output[0.0-0.17-2048-2048-192-True-False-True-False-mha-dtype0-False]"
)
VARLEN_KNOWN_FAIL=(--deselect "test_flash_attn_triton_amd.py::test_flash_attn_varlen_output[0.0-0.17-1024-1024-32-True-False-True-False-mha-dtype0-False]")
# The full suite hits the same miscompile at every seqlen and head dim, with and without alibi,
# and a fault poisons the rest of its line, so it leaves out the whole family by pattern
# (qkvpacked tests have no mha_type: all are mha).
FULL_KNOWN_FAIL="0.17 and (True-False-True-False or True-False-False-False)"
FULL_MHA_KNOWN_FAIL="-mha- and $FULL_KNOWN_FAIL"

case "${1:-}" in
v2-pr)
    pytest -v --reruns 2 --timeout=120 $V2::test_flash_attn_output -k 2048-2048 "${OUTPUT_KNOWN_FAIL[@]}" || status=1
    pytest -v --reruns 2 --timeout=120 $V2::test_flash_attn_varlen_output -k 1024-1024 "${VARLEN_KNOWN_FAIL[@]}" || status=1
    pytest -v --reruns 2 --timeout=120 $V2::test_flash_attn_kvcache -k 16-20000 || status=1
    ;;
v2-pr-rdna3)
    # Triton 3.9 fails these mha cases on RDNA3 (gfx1100), some by crashing the process: no
    # dropout with causal and head dim 32-64, dropout with causal, no alibi and head dim 32, and
    # dropout with head dim 96-128. Param ids are
    # softcap-dropout-seqlen_q-seqlen_k-d-causal-local-alibi-...-mha_type-dtype-kvpacked.
    RDNA3_KNOWN_FAIL="-mha- and (0.0-2048-2048-32-True- or 0.0-2048-2048-59-True- or 0.0-2048-2048-64-True- or 0.17-2048-2048-32-True-False-False- or 0.17-2048-2048-96- or 0.17-2048-2048-111- or 0.17-2048-2048-128-)"
    pytest -v --reruns 2 --timeout=120 $V2::test_flash_attn_output -k "2048-2048 and not ($RDNA3_KNOWN_FAIL)" || status=1
    ;;
v2-full)
    pytest -v --reruns 2 --timeout=120 $V2::test_flash_attn_qkvpacked -k "not ($FULL_KNOWN_FAIL)" || status=1
    pytest -v --reruns 2 --timeout=120 $V2::test_flash_attn_varlen_qkvpacked -k "not ($FULL_KNOWN_FAIL)" || status=1
    pytest -v --reruns 2 --timeout=120 $V2::test_flash_attn_output -k "not ($FULL_MHA_KNOWN_FAIL)" || status=1
    pytest -v --reruns 2 --timeout=120 $V2::test_flash_attn_varlen_output -k "not ($FULL_MHA_KNOWN_FAIL)" || status=1
    pytest -v --reruns 2 --timeout=120 $V2::test_flash_attn_causal || status=1
    pytest -v --reruns 2 --timeout=120 $V2::test_flash_attn_varlen_causal || status=1
    pytest -v --reruns 2 --timeout=120 $V2::test_flash_attn_splitkv || status=1
    pytest -v --reruns 2 --timeout=120 $V2::test_flash_attn_kvcache || status=1
    pytest -v --reruns 2 --timeout=120 $V2::test_flash_attn_race_condition || status=1
    pytest -v --reruns 2 --timeout=120 $V2::test_flash_attn_bwd_overflow || status=1
    pytest -v --reruns 2 --timeout=120 $V2::test_flash_attn_bwd_transpose || status=1
    pytest -v --reruns 2 --timeout=120 $V2::test_flash_attn_bwd_varlen_overflow || status=1
    pytest -v --reruns 2 --timeout=120 $V2::test_flash_attn_deterministic || status=1
    pytest -v --reruns 2 --timeout=120 $V2::test_flash_attn_varlen_deterministic || status=1
    ;;
v3-pr)
    export PYTHONPATH=/flash-attention/hopper:${PYTHONPATH:-}
    pytest -v --reruns 2 --timeout=120 $V3::test_flash_attn_output -k 4096-4096 || status=1
    pytest -v --reruns 2 --timeout=120 $V3::test_flash_attn_varlen_output -k 1024-1024 || status=1
    pytest -v --reruns 2 --timeout=120 $V3::test_flash_attn_kvcache -k 16-20000 || status=1
    ;;
v3-full)
    export PYTHONPATH=/flash-attention/hopper:${PYTHONPATH:-}
    pytest -v --reruns 2 --timeout=120 $V3::test_flash_attn_output || status=1
    pytest -v --reruns 2 --timeout=120 $V3::test_flash_attn_varlen_output || status=1
    pytest -v --reruns 2 --timeout=120 $V3::test_flash_attn_kvcache || status=1
    pytest -v --reruns 2 --timeout=120 $V3::test_flash_attn_cluster || status=1
    pytest -v --reruns 2 --timeout=120 $V3::test_flash_attn_race_condition || status=1
    pytest -v --reruns 2 --timeout=120 $V3::test_flash_attn_combine || status=1
    pytest -v --reruns 2 --timeout=120 $V3::test_flash3_bw_compatibility || status=1
    ;;
*)
    echo "usage: $0 <v2-pr | v2-pr-rdna3 | v2-full | v3-pr | v3-full>" >&2
    exit 2
    ;;
esac
exit $status
