#!/usr/bin/env bash
set -euo pipefail

MULTIGPU=${MULTIGPU:-FALSE}
SHARD_TOTAL=${SHARD_TOTAL:-5}
SHARD_IDX=${SHARD_IDX:-0}
export CLANG_TOOLCHAIN_PROGRAM_TIMEOUT="${CLANG_TOOLCHAIN_PROGRAM_TIMEOUT:-300}"

# FlyDSL AOT cache: re-trace every entry a test loads from disk and compare it
# byte for byte with the cached object, so an input missing from a cache key
# fails here rather than loading a stale kernel in production. A failure to
# load an entry also fails. A launch with no prebuilt entry builds it (a failed
# build fails too), so a test shape nothing built before its launch is not
# re-traced here.
#
# The wheel prebuilds the MoE tables only. The FlyDSL kernels of a tuned GEMM
# shape are built here, on the runner's device, the first time a test looks
# the shape up (aiter/aot/flydsl/aot_warm_up.py; on unless
# AITER_FLYDSL_AOT_WARM_UP=0, which this script must not set): the launch
# that follows loads those entries from disk, and so re-traces and compares
# them like any other.
export AITER_FLYDSL_AOT_CACHE="${AITER_FLYDSL_AOT_CACHE:-verify}"
if [[ "${AITER_FLYDSL_AOT_WARM_UP:-}" == "0" ]]; then
    echo "::warning::AITER_FLYDSL_AOT_WARM_UP=0: tuned GEMM shapes are not warmed up," \
        "every FlyDSL GEMM kernel is built at its first launch"
fi

# Avoid per-invocation hipcc native arch probing (can timeout under heavy JIT
# parallelism) by resolving the current GPU arch once for this job.
if [[ -z "${GPU_ARCHS:-}" ]]; then
    detected_arch=$(rocminfo 2>/dev/null | grep -m1 -oE 'gfx[0-9a-z]+' || true)
    if [[ "$detected_arch" =~ ^gfx[0-9a-z]+$ ]]; then
        export GPU_ARCHS="$detected_arch"
    fi
fi

# The multi-GPU ops map their peers' buffers with hipIpc (e.g. MegaMoeTP's
# SymmetricArena), which in a container on the host network needs the legacy IPC
# mode. Without it the peer mappings are not reliable: MegaMoE TP reads wrong data
# (ar big-M) or faults on a write to a read-only page.
if [[ "$MULTIGPU" == "TRUE" ]]; then
    export HSA_ENABLE_IPC_MODE_LEGACY="${HSA_ENABLE_IPC_MODE_LEGACY:-1}"
    echo "Using HSA_ENABLE_IPC_MODE_LEGACY=${HSA_ENABLE_IPC_MODE_LEGACY}" | tee -a latest_test.log
fi

files=()
failedFiles=()

testFailed=false

if [[ "$MULTIGPU" == "TRUE" ]]; then
    # Recursively find all files under op_tests/multigpu_tests
    mapfile -t files < <(find op_tests/multigpu_tests -type f -name "*.py" | sort)
else
    if [[ -z "${AITER_TEST:-}" ]]; then
        echo "AITER_TEST is not set"
        # Run the operator tests and the focused regression/unit-test suite.
        mapfile -t files < <(
            {
                find op_tests -maxdepth 1 -type f -name "test_*.py"
                find tests -maxdepth 1 -type f -name "test_*.py"
            } | LC_ALL=C sort
        )
    else
        # If AITER_TEST contains multiple files separated by whitespace, convert to an array
        read -r -a files <<< "$AITER_TEST"
    fi
fi

skip_tests=(
    "op_tests/multigpu_tests/bench_mega_moe_gfx942.py"
    "op_tests/multigpu_tests/bench_attention_a2a.py"
    "op_tests/multigpu_tests/test_megamoe_internode.py"
    "op_tests/multigpu_tests/test_wide_ep_moe.py"
    "op_tests/multigpu_tests/test_dispatch_combine.py"
    "op_tests/multigpu_tests/test_communication.py"
    "op_tests/multigpu_tests/test_mori_all2all.py"
    # runs as its own CI step before this suite ("Mori smoke test" in aiter-test.yaml)
    "op_tests/multigpu_tests/test_mori_smoke.py"
    "op_tests/multigpu_tests/test_fused_ar_rms.py"
    "op_tests/multigpu_tests/triton_test/test_reduce_scatter_all_gather.py"
    "op_tests/multigpu_tests/triton_test/test_fused_rs_rmsnorm_quant_ag.py"
    "op_tests/multigpu_tests/flydsl_allreduce_bench.py"
    "op_tests/multigpu_tests/bench_fused_ar_rms_gemma.py"
    # Correctness tests of process-group and capture control logic: each scenario needs a
    # fresh process group, so they start many (capture_registration 29, graph_buffer_reuse
    # 9, reuse_identical_rank_groups 15, init_dist_env 5). Run them locally when changing
    # aiter/dist/ or the custom all-reduce capture path, e.g.
    # python3 op_tests/multigpu_tests/test_custom_allreduce_capture_registration.py
    "op_tests/multigpu_tests/test_custom_allreduce_capture_registration.py"
    "op_tests/multigpu_tests/test_custom_allreduce_graph_buffer_reuse.py"
    "op_tests/multigpu_tests/test_reuse_identical_rank_groups.py"
    "op_tests/multigpu_tests/test_init_dist_env.py"
    # The big-M cases time out on the CI runner (watchdog error code 1, then memory
    # faults at exit) but pass on local MI355 nodes, also in a container set up like the
    # CI one. Skipped until that is resolved; run it locally with the command in the
    # test_mega_moe_tp.py case below.
    "op_tests/multigpu_tests/test_mega_moe_tp.py"
    # the rank harness the monokernel tests import, not a test
    "op_tests/multigpu_tests/monokernel_rank_harness.py"
)
# Every other multi-GPU test runs at its defaults: one world size, one dtype, one process
# group per file (aiter.test_common.add_multigpu_args). Do not pass --full or a list of
# world sizes from this script; the job runs the files one after another under a
# 120-minute step timeout. The PR author runs --full and pastes its result in the PR
# description.

# When AITER_TEST is set, files are already the exact list for this shard (from artifact).
# Multi-GPU tests should always run all files without sharding.
# Otherwise, apply modulo to split "all files" into shards by index.
if [[ -n "${AITER_TEST:-}" ]] || [[ "$MULTIGPU" == "TRUE" ]]; then
    sharded_files=("${files[@]}")
else
    sharded_files=()
    for idx in "${!files[@]}"; do
        if (( idx % SHARD_TOTAL == SHARD_IDX )); then
            sharded_files+=("${files[$idx]}")
        fi
    done
fi

echo "Running ${sharded_files[@]} in shard $SHARD_IDX of $SHARD_TOTAL."
echo "Using CLANG_TOOLCHAIN_PROGRAM_TIMEOUT=${CLANG_TOOLCHAIN_PROGRAM_TIMEOUT}" | tee -a latest_test.log
echo "Using GPU_ARCHS=${GPU_ARCHS:-native}" | tee -a latest_test.log

for file in "${sharded_files[@]}"; do
    # Print a clear separator and test file name for readability
    {
        echo
        echo "============================================================"
        echo "Running test: $file (shard: $SHARD_IDX/$SHARD_TOTAL)"
        echo "============================================================"
        echo
    } | tee -a latest_test.log
    if [[ " ${skip_tests[@]} " =~ " $file " ]]; then
        {
            echo "Skipping test: $file"
            echo "============================================================"
            echo
        } | tee -a latest_test.log
        continue
    fi
    # Persistent MLA op-tests always pass work_meta_data; disable the decode
    # batch gate so they exercise the persistent kernel at every batch size.
    test_cmd=(timeout 60m python3 "$file")
    case "$file" in
        op_tests/test_flydsl_moe_a16wfp4.py|op_tests/test_flydsl_mxfp4_moe_past_4gib.py|op_tests/test_flydsl_mxmoe_gemm1_bf16q.py)
            test_cmd=(timeout 60m python3 -m pytest -q "$file")
            ;;
        op_tests/test_gemm_a8w8.py)
            # This suite checks correctness across thousands of tuned shapes.
            # Check every shape once; the suite also times one shape per CSV
            # kernel configuration. Dedicated runs can retain 100 iterations.
            test_cmd=(timeout 60m env "AITER_GEMM_TEST_ITERS=${AITER_GEMM_TEST_ITERS:-1}" python3 "$file")
            ;;
        op_tests/test_gemm_group32_interface.py)
            # pytest-style with no __main__, so direct execution would only
            # import it. Run it under pytest on a gfx950 GPU (the live one, not
            # the GPU_ARCHS build list), where its cases were checked, and say
            # so when skipping it elsewhere. A probe that fails fails the file:
            # it must not fall back to an import that runs no case.
            test_cmd=(
                timeout 60m
                bash -c '
                    set -euo pipefail
                    test_file=$1
                    arch=$(python3 -c \
                        "from aiter.jit.utils.chip_info import get_gfx_runtime; print(get_gfx_runtime())")
                    if [[ -z "$arch" ]]; then
                        echo "$test_file: the GPU arch probe printed nothing"
                        exit 1
                    fi
                    if [[ "$arch" != "gfx950" ]]; then
                        echo "Skipping $test_file: requires gfx950, got $arch"
                        exit 0
                    fi
                    exec python3 -m pytest -q "$test_file"
                '
                _ "$file"
            )
            ;;
        tests/test_*.py)
            # The focused regression suite is pytest-style with no runnable
            # __main__, so `python3 "$file"` would exit 0 without executing a
            # case. Dispatch it through pytest, which exits non-zero (5) when
            # no tests are collected, so an empty run cannot report success.
            test_cmd=(timeout 60m python3 -m pytest -q "$file")
            ;;
        op_tests/test_fhmoe.py|op_tests/tuning_tests/test_fhmoe_tuner.py|op_tests/test_graph_alloc.py|op_tests/test_hipb_grouped_gemm.py|op_tests/flydsl_tests/test_gemm2_valid_token_count.py|op_tests/flydsl_tests/test_iod_layout.py|op_tests/test_mha_varlen_batch_invariance.py|op_tests/test_mla_sparse_prefill_v41_asm.py|op_tests/test_moe_scatter_reduce.py|op_tests/test_moe_stage_api.py)
            # These files contain pytest-style test functions and intentionally
            # have no script entry point; direct execution would only import them.
            test_cmd=(timeout 60m python3 -m pytest -q "$file")
            ;;
        op_tests/cpp/test_pa_decode_gluon_aot.py)
            # Compile the Gluon PA AOT path (D256 and padded D192) and check its
            # width guards; the 144-case accuracy sweep stays a manual run.
            test_cmd=(timeout 60m python3 -m pytest -q -k "not normal_accuracy" "$file")
            ;;
        op_tests/test_moe_cktile_stage1_splitk.py)
            # The standalone benchmark omits selector and expected-error tests.
            # Use pytest to run these alongside the numerical regression cases.
            test_cmd=(timeout 60m python3 -m pytest -q "$file")
            ;;
        op_tests/test_mla_v4_nm.py)
            # The test cases are pytest functions; the script entry point is an
            # opt-in perf sweep that exits 0 without running anything by default.
            test_cmd=(timeout 60m python3 -m pytest -q "$file")
            ;;
        op_tests/test_mla_nvfp4.py|op_tests/test_mla_nvfp4_decode_prep.py)
            # The test cases are pytest functions; test_mla_nvfp4.py has no script
            # entry point and the decode prep's is a benchmark. Both skip off gfx1250.
            test_cmd=(timeout 60m python3 -m pytest -q "$file")
            ;;
        op_tests/multigpu_tests/bench_mega_moe.py)
            {
                echo "Running MegaMoE fused-scatter accuracy on 8 GPUs when supported"
            } | tee -a latest_test.log
            test_cmd=(
                timeout 60m
                bash -c '
                    set -euo pipefail
                    test_file=$1
                    arch=$(python3 -c \
                        "from aiter.jit.utils.chip_info import get_gfx; print(get_gfx())")
                    if [[ "$arch" != "gfx1250" ]]; then
                        echo "Skipping $test_file: requires gfx1250, got $arch"
                        exit 0
                    fi
                    exec env MORI_SHMEM_HEAP_SIZE=40G \
                        torchrun --standalone --nproc_per_node=8 "$test_file" \
                        --stage1_fused false --stage2_fused true \
                        --layers 2 --acc_verify 1
                '
                _ "$file"
            )
            ;;
        op_tests/multigpu_tests/test_comm_fused_moe.py)
            {
                echo "Running comm-fused MoE production validation on 8 GPUs when supported"
            } | tee -a latest_test.log
            test_cmd=(
                timeout 60m
                torchrun
                --standalone
                --nproc_per_node=8
                "$file"
            )
            ;;
        op_tests/multigpu_tests/test_mega_moe_tp.py)
            {
                echo "Running MegaMoE TP (MiniMax-M3) on 8 GPUs (4 when fewer) when supported"
            } | tee -a latest_test.log
            # One pass, both comm modes: a large batch in each comm format, few-token
            # batches under CUDA graph replay and at m=0, the big-M kernel and the fused
            # tail. The full sweep (--models m3 glm5, every case) runs by hand.
            test_cmd=(
                timeout 60m
                bash -c '
                    set -euo pipefail
                    test_file=$1
                    arch=$(python3 -c \
                        "from aiter.jit.utils.chip_info import get_gfx; print(get_gfx())")
                    ngpu=$(python3 -c "import torch; print(torch.cuda.device_count())")
                    if [[ "$arch" != "gfx950" || "$ngpu" -lt 4 ]]; then
                        echo "Skipping $test_file: requires 4 gfx950 GPUs, got $ngpu x $arch"
                        exit 0
                    fi
                    tp=$(( ngpu >= 8 ? 8 : 4 ))
                    exec torchrun --standalone --nproc_per_node="$tp" "$test_file" \
                        --models m3 --tokens 2048 --routes random --seeds 0 \
                        --cases "cuda graph" "m=0" "big-M" "fused tail"
                '
                _ "$file"
            )
            ;;
        op_tests/multigpu_tests/test_mega_moe_v2.py)
            {
                echo "Running MegaMoE V2 CI suite (DeepSeek-V4-Pro, V4.1-Flash EP8 A8W4 / A4W4 and draft, Muse Spark EP8 A4W4) on 8 GPUs when supported"
            } | tee -a latest_test.log
            # One process (--suite ci): DEP8 decode steps of each production
            # instance against the fp32 reference, uniform and skewed routing
            # (V4-Pro concurrency 128 / 4096, V4.1-Flash 128 / 1024: the small-
            # and large-input routes, V4.1-Flash A8W4 also with shared_in), layer
            # rebinding and CUDA graph replay on V4-Pro, the draft MoE's BF16
            # return, and Muse Spark's post-GEMM2 RMSNorm on the large-input
            # route. --suite routes / size / norm are the full runs (every route
            # and capacity, shared_in, edges, the norm), by hand. Needs an 8-XCD
            # gfx950 and mori.
            test_cmd=(
                timeout 60m
                bash -c '
                    set -euo pipefail
                    test_file=$1
                    arch=$(python3 -c \
                        "from aiter.jit.utils.chip_info import get_gfx; print(get_gfx())")
                    ngpu=$(python3 -c "import torch; print(torch.cuda.device_count())")
                    if [[ "$arch" != "gfx950" || "$ngpu" -lt 8 ]]; then
                        echo "Skipping $test_file: requires 8 gfx950 GPUs, got $ngpu x $arch"
                        exit 0
                    fi
                    if ! python3 -c "import mori" 2>/dev/null; then
                        echo "Skipping $test_file: mori is not installed"
                        exit 0
                    fi
                    exec torchrun --standalone --nproc_per_node=8 "$test_file" --suite ci
                '
                _ "$file"
            )
            ;;
        op_tests/multigpu_tests/test_mega_moe_gfx942_fp8.py)
            {
                echo "Running MegaMoEGfx942Fp8 (Qwen3 / Qwen3.5 / Qwen3-Next fp8 block-scale, EP8) on 8 GPUs when supported"
            } | tee -a latest_test.log
            # One EP8 process over the six models: accuracy vs fp32 and the stock route, routing distributions, edge
            # ranks / masked and repeated slots, tiny weight scales, binding refusals, streams, epoch wrap, layer
            # rebinding and a multi-layer CUDA graph; timing at one batch. EP4 / EP2, 512 tokens and the full timing
            # matrix run by hand (commands in the test docstring). Needs 8 gfx942 GPUs with 8 XCDs and mori.
            test_cmd=(
                timeout 60m
                bash -c '
                    set -euo pipefail
                    test_file=$1
                    arch=$(python3 -c \
                        "from aiter.jit.utils.chip_info import get_gfx_runtime; print(get_gfx_runtime())")
                    ngpu=$(python3 -c "import torch; print(torch.cuda.device_count())")
                    if [[ "$arch" != "gfx942" || "$ngpu" -lt 8 ]]; then
                        echo "Skipping $test_file: requires 8 gfx942 GPUs, got $ngpu x $arch"
                        exit 0
                    fi
                    if ! python3 -c "import mori" 2>/dev/null; then
                        echo "Skipping $test_file: mori is not installed"
                        exit 0
                    fi
                    exec torchrun --standalone --nproc_per_node=8 "$test_file" \
                        --alt-steps 120 --time-bs 64 --time-dists uniform
                '
                _ "$file"
            )
            ;;
        op_tests/multigpu_tests/test_custom_allreduce.py|op_tests/multigpu_tests/test_custom_allgatherv.py)
            {
                echo "Running $file at its default group size, then at 6 ranks when available"
            } | tee -a latest_test.log
            # 6 ranks has no gather / scatter kernels (NCCL fallback) and a
            # one-stage all-reduce whose 512 threads do not split evenly.
            test_cmd=(
                timeout 60m
                bash -c '
                    set -euo pipefail
                    test_file=$1
                    python3 "$test_file"
                    ngpu=$(python3 -c "import torch; print(torch.cuda.device_count())")
                    if [[ "$ngpu" -lt 6 ]]; then
                        echo "Skipping the 6-rank pass of $test_file: $ngpu GPUs"
                        exit 0
                    fi
                    case "$test_file" in
                        *test_custom_allreduce.py) exec python3 "$test_file" -t 6 --regression ;;
                        *) exec python3 "$test_file" -t 6 ;;
                    esac
                '
                _ "$file"
            )
            ;;
        op_tests/test_mla_persistent.py)
            {
                echo "Using AITER_MLA_DECODE_PERSISTENT_MAX_BATCH=0 for $file"
            } | tee -a latest_test.log
            test_cmd=(env AITER_MLA_DECODE_PERSISTENT_MAX_BATCH=0 timeout 60m python3 "$file")
            ;;
        op_tests/test_mla_persistent_round_robin.py)
            test_cmd=(
                env AITER_MLA_DECODE_PERSISTENT_MAX_BATCH=0 timeout 60m
                bash -ec '
                    python3 "$1" --folded-fp8-regression
                    exec python3 "$1"
                '
                _ "$file"
            )
            ;;
        op_tests/test_flydsl_pa_decode.py|op_tests/flydsl_tests/test_flydsl_allreduce_policy.py|op_tests/flydsl_tests/test_flydsl_allreduce_rank_agreement.py|op_tests/flydsl_tests/test_flydsl_quick_allreduce_codec.py|op_tests/flydsl_tests/test_flydsl_gemm_a16w16_ring.py|op_tests/flydsl_tests/test_flydsl_gemm_a16w16_cat_x_ring.py)
            test_cmd=(timeout 60m python3 -m pytest -q "$file")
            ;;
        op_tests/test_f4gemm.py)
            test_cmd=(timeout 60m python3 "$file" --mode func)
            ;;
        op_tests/test_gemm_a6w6.py)
            {
                echo "Running tuned dispatch plus every compatible A6W6 ASM kernel"
            } | tee -a latest_test.log
            test_cmd=(
                timeout 60m
                bash -c '
                    set -euo pipefail
                    test_file=$1
                    python3 "$test_file" --all-kernels -mnk 257,513,129
                    python3 "$test_file"
                '
                _ "$file"
            )
            ;;
        op_tests/test_gemm_a6w4.py|op_tests/test_gemm_a4w6.py)
            {
                echo "Running tuned dispatch, independent Wan references, and every mixed ASM kernel on fully padded M/N/K tails"
            } | tee -a latest_test.log
            test_cmd=(timeout 60m python3 "$file")
            ;;
        op_tests/test_moe_2stage.py)
            if [[ "${AITER_MOE_2STAGE_FULL_MATRIX:-false}" == "true" ]]; then
                {
                    echo "Running $file with the FULL MoE CI profile (nightly/on-demand): entire dtype/quant/token/activation sweep"
                } | tee -a latest_test.log
                test_cmd=(timeout 75m env AITER_MOE_2STAGE_CI_PROFILE=full python3 "$file")
            else
                {
                    echo "Running $file with the standard MoE CI profile: representative token sweep, every tuned CSV kernel validated once"
                } | tee -a latest_test.log
                test_cmd=(timeout 60m env AITER_MOE_2STAGE_CI_PROFILE=standard python3 "$file")
            fi
            ;;
    esac
    tee_targets=("latest_test.log")
    if [[ "$file" == "op_tests/test_moe_2stage.py" && "${AITER_MOE_2STAGE_FULL_MATRIX:-false}" == "true" ]]; then
        : > full_matrix.log
        tee_targets+=("full_matrix.log")
    fi
    # Capture start time (nanoseconds since epoch)
    start_time_ns=$(date +%s%N)
    if ! "${test_cmd[@]}" 2>&1 | tee -a "${tee_targets[@]}"; then
        status="❌ Test failed"
        testFailed=true
        failedFiles+=("$file")
    elif [[ "$file" == "op_tests/test_moe_2stage.py" && "${AITER_MOE_2STAGE_FULL_MATRIX:-false}" == "true" ]] \
         && ! python3 .github/scripts/check_moe_2stage_nonstrict_gate.py \
             --log full_matrix.log \
             --allowlist .github/scripts/moe_2stage_known_nonstrict_failures.csv; then
        status="❌ Test failed (unexpected non-strict accuracy failures not in known allowlist)"
        testFailed=true
        failedFiles+=("$file (non-strict accuracy gate)")
    else
        status="✅ Test passed"
    fi
    # Capture end time (nanoseconds since epoch)
    end_time_ns=$(date +%s%N)
    elapsed_ns=$((end_time_ns - start_time_ns))
    # Convert to seconds with 3 decimals
    elapsed_s=$(awk "BEGIN{printf \"%.3f\", ${elapsed_ns}/1000000000}")

    {
        echo
        echo "--------------------"
        echo "${status}: $file"
        echo "⏱ Time elapsed of $file: ${elapsed_s} seconds"
        echo "--------------------"
        echo
    } | tee -a latest_test.log
done

# Extra parameterized invocations for MLA bh16 gluon (bh16bn64 + bh16bn128, gfx950-only gates).
# Run only in whichever shard actually owns test_mla.py — the shard layout can shift as tests
# are added/removed, so we can't hardcode SHARD_IDX.
mla_in_shard=false
for f in "${sharded_files[@]}"; do
    if [[ "$f" == "op_tests/test_mla.py" ]]; then
        mla_in_shard=true
        break
    fi
done
if [[ "$mla_in_shard" == "true" && "$MULTIGPU" != "TRUE" ]]; then
    # Non-causal fp8 decode with qlen > 1 runs mla_a8w8_qh128_m32x4_n16x2_msk0 (gfx950 only).
    mla_arch=$(python3 -c \
        "from aiter.jit.utils.chip_info import get_gfx_runtime; print(get_gfx_runtime())")
    if [[ "$mla_arch" == "gfx950" ]]; then
        mla_msk0_args="-c 21 8192 -b 1 4 -n 128,2 128,4 -d fp8 -kvd fp8 --no-causal"
    fi
    # FP8 decode with non-unit q/kv scales, one shape per non-persistent FP8 kernel
    # (8,1 16,1 16,2 16,4 128,1). gfx950 skips 16,4 until #9526 is fixed.
    mla_fp8_scale_args="-c 512 -b 8 -n 8,1 16,1 16,2 16,4 128,1 -d fp8 -kvd fp8"
    if [[ "$mla_arch" == "gfx950" ]]; then
        mla_fp8_scale_args="-c 512 -b 8 -n 8,1 16,1 16,2 128,1 -d fp8 -kvd fp8"
    fi
    for args in \
        "-c 49152 -b 1 -n 16,1 -kvd bf16" \
        "-c 98304 -b 1 -n 16,1 -kvd fp8" \
        "-c 10000 100000 -b 1 3 4 -n 12,1 16,1 -kvd bf16 -lse" \
        "-c 1 21 63 64 65 256 -b 1 -n 16,1 -kvd bf16 -lse" \
        "-c 16384 -b 4 -n 16,8 16,17 -kvd bf16" \
        "-c 260 388 -b 1 2 -n 16,8 -kvd bf16" \
        "$mla_fp8_scale_args" \
        ${mla_msk0_args:+"$mla_msk0_args"}; do
        echo "=== extra: test_mla.py $args ===" | tee -a latest_test.log
        if ! timeout 10m python3 op_tests/test_mla.py $args 2>&1 | tee -a latest_test.log; then
            testFailed=true
            failedFiles+=("test_mla.py $args")
        fi
    done
    # fp8 softmax P underflow on the gfx942 objects that scale P before the fp8 cast:
    # mla_a8w8_qh16_qseqlen1_gqaratio16 and the two page-size-64 QH64 v3_ps objects.
    if [[ "$mla_arch" == "gfx942" ]]; then
        for args in \
            "test_mla.py --softmax-underflow -n 16,1" \
            "test_mla_persistent.py --softmax-underflow -n 64,1 -blk 64" \
            "test_mla_persistent.py --softmax-underflow -n 64,1 -blk 64 -lse"; do
            echo "=== extra: $args ===" | tee -a latest_test.log
            if ! timeout 10m python3 op_tests/$args 2>&1 | tee -a latest_test.log; then
                testFailed=true
                failedFiles+=("$args")
            fi
        done
    fi
fi

if [ "$testFailed" = true ]; then
    {
        echo "Failed test files (shard $SHARD_IDX):"
        for f in "${failedFiles[@]}"; do
            echo "  $f"
        done
    } | tee -a latest_test.log
    exit 1
else
    echo "All tests passed in shard $SHARD_IDX." | tee -a latest_test.log
    exit 0
fi
