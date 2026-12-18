# DeepSeek-V4.1-Flash prefill MoE: E2E handoff (SILOTIGER-1891)

**Goal:** compare the original serving image with `ds41-moe-prefill-e2e` on
4 × MI355X (gfx950, 256 CUs each), TP4, using the full DeepSeek-V4.1-Flash-1017
checkpoint. Confirm correctness and dispatch first, then measure serving latency.
The branch contains the AITER kernels, tuning rows, SGLang companion patch,
Dockerfile and preflight. **Use the branch tip.** The original handoff at
`d648d6e74b` predates three-stage weight prefetch and 128-row MXFP8 V2 replay.
No separate SGLang branch or external tuning CSV is needed.

## 1. Build the candidate and check dispatch

From a clone of the supplied AITER branch, run the following on the test host.
The Dockerfile targets the original w48b-compatible image (ROCm 7.2.4,
PyTorch 2.11.0+rocm7.2, FlyDSL 0.4.0), not stock upstream SGLang.

If you received `ds41-moe-prefill-e2e.bundle` instead of a remote branch,
place it in the root of an existing AITER clone containing base commit
`285579b6211b0da30f35b91a890c29c823597cd1`. From that root run
`git fetch ./ds41-moe-prefill-e2e.bundle ds41-moe-prefill-e2e:ds41-moe-prefill-e2e`
before the commands below. Confirm the fetched tip matches the SHA supplied
with the handoff. Older bundles do not include the latest kernels.

```bash
set -euo pipefail
git switch ds41-moe-prefill-e2e
git rev-parse HEAD
export BASE_IMAGE=amdsiloai/sglang:v0.5.23-rocm724-mi35x-20261116-53095-53097-53098-a7444-7949-8550-8650-8658-8673
export TEST_IMAGE=ds41-moe:$(git rev-parse --short HEAD)
git archive HEAD docs/dsv41_moe aiter/fused_moe.py aiter/ops/flydsl \
    aiter/configs/model_configs/dsv41_fp8_tuned_fmoe.csv | \
  docker build -f docs/dsv41_moe/Dockerfile --build-arg BASE_IMAGE="$BASE_IMAGE" \
    -t "$TEST_IMAGE" -

docker run --rm --device /dev/kfd --device /dev/dri --group-add video \
  -e HIP_VISIBLE_DEVICES=0 --entrypoint python "$TEST_IMAGE" /opt/dsv41_moe/preflight.py
```

Expect `1024 rows` with `t64x128x256` / `t64x256x128` and `S1 M=32/64`,
`128 rows` with `t32x128x256` / `t32x256x128` and `S1 M=32`, then `PASS`.
This checks the installed sources,
hardware, SGLang hook and merged AITER dispatch metadata. It does **not** run
the checkpoint or prove the server selected those kernels. Check the trace below.

The build copies only the AITER MoE Python files and model CSV. It removes the
duplicate 1024 entry from the image's older `dsv41_attlas1120_tuned_fmoe.csv`
without dropping the 512/2048 entries. It applies the runtime portions of
`docs/dsv41_moe/sglang.patch` to the image's runner and small routing sort.
The patch also includes optional SGLang tests. If `git apply --check` fails,
check the base image; do not force the patch or replace the entire AITER tree.
Do not bind-mount old source trees over `/sgl-workspace/aiter` or
`/sgl-workspace/sglang` in the candidate container.

## 2. Run the same serving workload twice

Use the existing TP4 DSpark launcher, once per image and concurrency. Keep
the same GPU set, checkpoint, tokenizer, prompts, seed, clock policy, graph
settings and all non-MoE flags. Start a fresh worker for each run; allow JIT
and graph capture to finish. **Do not simulate uniform routing.**

| Run | Image | `AITER_MOE_SKIP_INTER_PAD` | `AITER_MOE_PREFILL_BM64` |
|---|---|---:|---:|
| Baseline | `$BASE_IMAGE` (unmodified) | 0 | 0 |
| Candidate | `$TEST_IMAGE` | 1 | 1 |

Pass the switches **inside the server container** before startup. The candidate
image already sets both to 1. If the launcher hardcodes values, override them
last. Set `AITER_DEVB_FUSED_S12=0` on both for a controlled two-stage comparison.
For a separate comparison to production defaults, retain the original production
baseline and record any change in fusion. Turning both switches off on the
candidate is **not** a full rollback: the replay CSV and SGLang scatter remain.

Keep `SGLANG_USE_AITER=1`, `SGLANG_USE_AITER_MOE_GU_ITLV=1`, `SGLANG_MOE_PADDING=1`,
`SGLANG_AITER_MOE_SORTING_DISPATCH_POLICY=2`, `AITER_BF16_FP8_MOE_BOUND=0`,
`AITER_FLYDSL_STAGE2_FP8=1`, `AITER_FLYDSL_FORCE_REDUCE=0`,
`AITER_DEVB_S1FP8_EXACT=1` and `AITER_DEVB_S1FP8_EXACT_KEYS=32/2/1,32/3/4,64/3/1`
on both. Leave `AITER_CONFIG_FMOE`, `AITER_CONFIG_FMOE_STAGE2_FP8` and
`AITER_CONFIG_FMOE_SWIGLU_LIMIT` unset. Do not force a block size.

Key flags from the original server command (retain the rest of the launcher):

```text
--tp 4 --fp8-gemm-backend aiter --enforce-shared-experts-fusion
--enable-decoder-swa-bounded-replay --enable-amd-monokernel --disable-radix-cache
--chunked-prefill-size 16384 --max-prefill-tokens 16384
--cuda-graph-backend-prefill breakable --cuda-graph-max-bs-decode 256
--speculative-algorithm DSPARK --speculative-dspark-block-size 5
```

The **request** length is 1024; do not change the 16384 scheduler limit. Use
the SGLang `random` dataset with the same ShareGPT source, 1024 input and
1024 output tokens, range ratio 1.0, temperature 0 and unlimited request rate.

| Concurrency | Prompts | Seed | Warmup requests |
|---:|---:|---:|---:|
| 4 | 32 | 1 | 4 |
| 32 | 128 | 4 | 32 |

### With your own launcher

After the server is ready, run this client inside its container, with the model
mounted at `/model` and a writable results volume at `/work`. Use a new results
directory for each image/run. For c32 change the first line to `c=32; n=128; seed=4`.

```bash
c=4; n=32; seed=1
bench() {
  python -m sglang.benchmark.serving --backend sglang --host 127.0.0.1 --port 30000 \
    --model /model --tokenizer /model --dataset-name random \
    --random-input-len 1024 --random-output-len 1024 --random-range-ratio 1.0 \
    --request-rate inf --temperature 0 --max-concurrency "$c" --num-prompts "$n" \
    --seed "$seed" --warmup-requests "$c" --disable-tqdm "$@"
}
bench --output-file "/work/warm_c${c}.jsonl"
bench --output-file "/work/timing_c${c}.jsonl"
```

For a third, profiled pass set `SGLANG_TORCH_PROFILER_DIR=/work/traces`
on the server before launch and use your launcher's profiler setup. The SGLang client
accepts `--profile --profile-output-dir /work/traces`; this image also requires
the server's `--admin-api-key` for profiling. Do not share the key with results.

### With the original capture harness instead

If using the original `capture/plain_sglang` scripts, set `MODEL_DIR` to the
full checkpoint and run this from the capture package root. The scripts are
optional; they are not part of the AITER branch. Use a separate output directory
per run. The launcher defaults to **no** speculative decoding unless `SPEC=dspark`.

```bash
point() {
  local arm=$1 image=$2 enabled=$3 c=$4
  export IMAGE="$image" NAME="ds41-${arm}-c${c}" SPEC=dspark
  export WORK="$PWD/results/${arm}-c${c}"
  export EXTRA_ENV="-e AITER_DEVB_FUSED_S12=0 -e AITER_MOE_SKIP_INTER_PAD=$enabled -e AITER_MOE_PREFILL_BM64=$enabled"
  bash capture/plain_sglang/start_server.sh
  PROFILE=0 TAG=timing bash capture/plain_sglang/capture_point.sh "$c"
  WARM=0 PROFILE=1 TAG=trace bash capture/plain_sglang/capture_point.sh "$c"
  docker stop "$NAME"
}
for c in 4 32; do
  point baseline "$BASE_IMAGE" 0 "$c"
  point candidate "$TEST_IMAGE" 1 "$c"
done
```

## 3. Verify the candidate and report results

1. Compare deterministic responses or the team's accuracy suite on both images.
   Report mismatches, failed requests or non-finite outputs before claiming a win.
2. In a **separate profiled pass**, inspect rank 2, steady
   `step[EXTEND bs=1 toks=1024]` steps. Exclude warmup, decode and draft/verify.
   Expect 20 calls of each GEMM per such step (20 full layers + 20 replay layers).
   The 128-row replay bound is per request, not per batch.

| Candidate kernel | Required name fragments | Isolated median, µs/call |
|---|---|---:|
| 1024 stage 1 | `t64x128x256` and `m32tail_xcd64m_omit128_bpf33` | 146.00 |
| 1024 stage 2 | `imax640_kv576_bm64_bn256_bk128` | 83.28 |
| 128 stage 1 | `t32x128x256` and `fp8qx_sort_async_gui_xcd4_v2out_dmaw_padskip_omit128` | 66.20 |
| 128 stage 2 | `imax640_kv576_bm32_bn256_bk128` and `weighted_s8` | 36.94 |

These are pooled medians from two runs of five cold calls per route on one
MI355X (107 routing captures, synthetic weights). We used the last 128 rows
of each capture for replay. Including helper kernels, the original BM32
control with no padding declared and the candidate measured 295.72 → 262.62 µs
at 1024 rows and 134.40 → 117.68 µs at 128 rows. Final BF16 outputs matched
bitwise on all 107 routes at both sizes.

**Operator projection, not serving latency:** 20 calls of each size give
8.60 → 7.61 ms (−11.58%), using the unrounded whole-operator medians.
This excludes the router, TP collectives and host gaps.

The 1024-row stage 1 keeps a 64-row sort stride but computes only 32 rows
when the upper half is padding. Workgroups are remapped across XCDs in bands
of 64 M tiles. The 128-row sort reuses quantization workgroups to scatter
routes; `_moe_sorting_small_kernel_sorted` alone does not distinguish versions.

**128-row replay:** with the candidate settings, stage 1 writes sorted MXFP8
directly for V2 stage 2. Expect nine 128-column gate/up tiles (2 × 576)
instead of ten (2 × 640) and no separate intermediate quantization launch.
Stage 2 applies route weights before packing its FP8 output with one scale
per eight values, preserving the previous reduction's rounding. Set
`AITER_MOE_PREFILL_V2_128=0` before startup to restore the BF16 intermediate
and separate quantization for comparison. This does not change 1024 rows.

In a separate V2-only comparison with padding skip enabled in both runs,
128-row operator time fell from 129.84 to 119.06 µs (−8.3%). We used
16 repetitions per route per variant. Final BF16 outputs matched bitwise
on all 107 routes, including graph replay.

**Stage-1 partial M:** `AITER_MOE_PREFILL_S1_PARTIAL_M=1` (default) enables
the 32-row shortcut on the 1024-row BM64 register-B path. Set `0` before
worker startup or graph capture to force full BM64 tiles. Sort stride, XCD
mapping, B prefetch and stage 2 stay fixed. The 128-row replay always computes
full BM32 tiles. The cooperative LDS A+B experiment ignores this switch.

**Stage-1 B prefetch:** the BM64 register-B path defaults to three stages
for both bodies (`_bpf33` in the profiler). Each stage holds one K256 weight
tile and its A/B scales in registers. Activation data remains double-buffered
in LDS. To override the depths before launch or graph capture, set
`AITER_MOE_PREFILL_S1_B_PF=4,3` (M32 first, M64 second; each accepts 2–4).
Use `2,2` for the original schedule or `3,3` for the medians above. The setting
does not affect the 128-row replay, stage 2 or the LDS A+B experiment.

**Optional 1024-row stage-1 experiment:** set `AITER_MOE_PREFILL_S1_LDS_AB=1`
in addition to the candidate flags above, before launching the worker. Expect
`t64x256x128` and `wm2wn4_pf2_ldsab` instead of `m32tail_xcd64m`. Eight waves
split M/N/K as 2/4/1 and double-buffer both operands in LDS. Both M groups
participate even for partially filled blocks. The last N tile masks 128 padded
gate/up columns. Stage 2, the BM64 sort stride and 128-row replay are unchanged.
Leave this switch unset for the reference timings above. For a standalone
comparison of full and partial tiles, the six BM64 register-B schedules
and LDS A+B against PyTorch,
run `python op_tests/flydsl_tests/test_moe_stage1_lds_ab.py`.

**If the expected stage-1 symbol is absent**, verify the running image, process environment,
and actual MoE row count. The 1024 CSV row is intentionally BM32 for the shared
513–1024 bucket. The override needs exactly 1024 rows, BF16 input without
precomputed scales, interleaved FP4 weights, 385 expert slots, top-7 including
the shared expert, and a 576-column TP shard zero-padded to 640. Check for
expert parallelism, custom configs, or prequantized token-parallel input.
Never force 64 padding columns on a model with 640 real columns.

**Return:** image IDs, branch SHA, launch overrides, correctness results,
unprofiled TTFT p50/p95 and throughput, rank-2 traces, matching step counts,
median GPU time per kernel and median prefill time per chunk at each concurrency.
Repeat noisy points and report run-to-run variation. Roll back by restarting
with the original image and its previous settings.