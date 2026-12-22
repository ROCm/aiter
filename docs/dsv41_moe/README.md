# DeepSeek-V4.1-Flash prefill MoE: E2E handoff (SILOTIGER-1891)

**Goal:** compare the original serving image with `ds41-moe-prefill-streaming` on
4 × MI355X (gfx950, 256 CUs each), TP4, using the full DeepSeek-V4.1-Flash-1017
checkpoint. Confirm correctness and dispatch first, then measure serving latency.
This ports `ds41-moe-prefill-e2e` through `5b8b7bccb0` onto
`jakki-amd:k3-stage2-streaming-loads` at
`e720e8dc6e6d477f8358d65faeb2f0b287c7c42d`. It includes both prefill
optimizations and the large-buffer FP8 streaming reduction. Use the included
SGLang companion patch, Dockerfile and preflight together.

**No AITER tuning flags are required** for the eligible 128-, 1024- and
16384-row A8W4 paths. The patched runner supplies the FP8 activation type
and the logical padding. AITER defaults to padding skip, exact stage-1
rounding and FP8 route output for these pairs only. Explicit settings in
the image or launcher still take precedence.

## 1. Build the candidate and check dispatch

From a clone of the supplied AITER branch, run the following on the test host.
The Dockerfile targets the w48b-compatible SGLang image (ROCm 7.2.4,
PyTorch 2.11.0+rocm7.2). Use Docker BuildKit with named build contexts.
The new AITER base requires **FlyDSL 0.5.0**. Do not copy just the two MoE
wrappers into the older FlyDSL 0.4.0 installation: the registry, JIT,
presort and reduction interfaces changed together.

```bash
set -euo pipefail
git switch ds41-moe-prefill-streaming
git submodule update --init 3rdparty/composable_kernel
git rev-parse HEAD
export BASE_IMAGE=amdsiloai/sglang:v0.5.23-rocm724-mi35x-20261116-53095-53097-53098-a7444-7949-8550-8650-8658-8673
export TEST_IMAGE=ds41-moe-streaming:$(git rev-parse --short HEAD)
git archive HEAD docs/dsv41_moe aiter csrc hsa gradlib 3rdparty/ck_helper | \
  docker build --build-context ck=./3rdparty/composable_kernel \
    -f docs/dsv41_moe/Dockerfile --build-arg BASE_IMAGE="$BASE_IMAGE" \
    -t "$TEST_IMAGE" -

docker run --rm --device /dev/kfd --device /dev/dri --group-add video \
  -e HIP_VISIBLE_DEVICES=0 --entrypoint python "$TEST_IMAGE" /opt/dsv41_moe/preflight.py
```

Expect `1024 rows` and `16384 rows` with `t64x128x256` / `t64x256x128`
and `S1 M=32/64`, `128 rows` with `t32x128x256` / `t32x256x128` and
`S1 M=32`, then `PASS`.
Preflight initializes SGLang's in-tree tables as the worker does, checks the
resolved AITER pair, and prints the FP8 streaming policy. It does **not** run
the checkpoint or prove the server selected those kernels. Check the trace below.

The build places this branch's AITER sources under `/opt/ds41-aiter` and
FlyDSL under `/opt/ds41-python`, ahead of the image's older packages. It
does not merge the image's older config directory. It applies the runtime portions of
`docs/dsv41_moe/sglang.patch` to the image's runner and small routing sort.
The patch also includes optional SGLang tests. If `git apply --check` fails,
check the base image; do not force the patch.
Do not bind-mount old source trees over `/opt/ds41-aiter` or
`/sgl-workspace/sglang` in the candidate container.

## 2. Run the same serving workload twice

Use the existing TP4 DSpark launcher, once per image and concurrency. Keep
the same GPU set, checkpoint, tokenizer, prompts, seed, clock policy, graph
settings and all non-MoE flags. Start a fresh worker for each run; allow JIT
and graph capture to finish. **Do not simulate uniform routing.**

Use `$BASE_IMAGE` unmodified for the baseline and `$TEST_IMAGE` with the
default prefill settings for the candidate. For a controlled two-stage
comparison, set `AITER_DEVB_FUSED_S12=0` inside both server containers before startup.
For a separate comparison to production defaults, retain the original production
baseline and record any change in fusion. Disabling the prefill paths on the
candidate is **not** a full rollback: the replay CSV and SGLang scatter remain.
The base image and candidate also use different AITER and FlyDSL revisions;
this comparison measures the whole software stack, not just one kernel.

For comparison with the original production recipe only, pin
`SGLANG_USE_AITER=1`, `SGLANG_USE_AITER_MOE_GU_ITLV=1`, `SGLANG_MOE_PADDING=1`,
`SGLANG_AITER_MOE_SORTING_DISPATCH_POLICY=2`, `AITER_BF16_FP8_MOE_BOUND=0`,
`AITER_FLYDSL_STAGE2_FP8=1`, `AITER_FLYDSL_FORCE_REDUCE=0`,
`AITER_DEVB_S1FP8_EXACT=1` and `AITER_DEVB_S1FP8_EXACT_KEYS=32/2/1,32/3/4,64/3/1`
on both. Leave `AITER_CONFIG_FMOE`, `AITER_CONFIG_FMOE_STAGE2_FP8` and
`AITER_CONFIG_FMOE_SWIGLU_LIMIT` unset. Do not force a block size.

**Streaming comparison:** run both images with
`AITER_FLYDSL_STAGE2_FP8_REDUCE_STREAMING=0` for a controlled comparison,
then with `=1` for the production recipe. Restart workers between settings.
On the candidate, `1` enables non-temporal FP8 route loads on both V2 and
legacy reductions **only above** `AITER_FLYDSL_STAGE2_FP8_REDUCE_STREAMING_MIN_MIB`
(default 192 MiB). If the flag is unset outside Docker, V2 retains Jakki's
automatic threshold and legacy reductions use ordinary loads.

Verify the final `moe_reduction_fp8_...` symbol, not the GEMM name. At the
default threshold 128/1024 rows have no `_nt` suffix. A separate large-row
probe with 16384 or 32768 rows should end in `_nt` with streaming on and
not with it off. The scale-8 route buffer for these large TP4
shapes uses 630/1260 MiB respectively. The 32768-row probe is outside the
16384-token serving limit below; use a standalone operator replay for it.

**1024-row prefill:** BM64/PF3 is the default for the matching tuned pair.
Set `AITER_MOE_PREFILL_BM64=0` before worker startup to keep BM32 at 1024
rows without affecting 128 or 16K.

**16K prefill:** enabled by default. It replaces
only the untuned fallback for exactly 16,384 rows. It keeps the legacy
weighted scale-8 reduction and uses BM64/PF3 with V2 output. Expect
`m32tail_xcd64m_omit128_bpf33` and `kv576_bm64_bn256_bk128` with
`weighted_s8`. Existing tuned pairs and shorter chunks sharing the same
bucket do not select this override. Set `AITER_MOE_PREFILL_16K=0` before
worker startup to restore the previous 16K dispatch.

Before comparing serving results, check the legacy BN128 FP8 scale fix on
both images: `python -m pytest -q op_tests/test_fhmoe.py -k test_dsv4_fhmoe_fp8_route_out_matches_fp32`.
Confirm that both regression cases actually run.

**SGLang tuning tables:** leave in-tree tuning enabled. SGLang may set
`AITER_CONFIG_FMOE` to a merged file under `sglang_aiter_intree_*`. This
branch checks the actual kernel pair, so unchanged DSv4.1 rows still qualify.
If dispatch differs, try `export SGLANG_AITER_INTREE_GEMM_TUNE=0` before
server startup (Docker: `-e SGLANG_AITER_INTREE_GEMM_TUNE=0`) as a diagnostic
only. This also disables unrelated SGLang tuning; use the same setting on
both arms.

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
  export WORK="$PWD/results/${arm}-stream${streaming}-c${c}"
  # The original launcher hardcodes padding skip, so override it for the control.
  export EXTRA_ENV="-e AITER_DEVB_FUSED_S12=0 -e AITER_MOE_SKIP_INTER_PAD=$enabled -e AITER_FLYDSL_STAGE2_FP8_REDUCE_STREAMING=$streaming"
  bash capture/plain_sglang/start_server.sh
  PROFILE=0 TAG=timing bash capture/plain_sglang/capture_point.sh "$c"
  WARM=0 PROFILE=1 TAG=trace bash capture/plain_sglang/capture_point.sh "$c"
  docker stop "$NAME"
}
for streaming in 0 1; do
  for c in 4 32; do
    point baseline "$BASE_IMAGE" 0 "$c"
    point candidate "$TEST_IMAGE" 1 "$c"
  done
done
```

## 3. Verify the candidate and report results

1. Compare deterministic responses or the team's accuracy suite on both images.
   Report mismatches, failed requests or non-finite outputs before claiming a win.
2. In a **separate profiled pass**, inspect rank 2, steady
   `step[EXTEND bs=1 toks=1024]` steps. Exclude warmup, decode and draft/verify.
   Expect 20 calls of each GEMM per such step (20 full layers + 20 replay layers).
   The 128-row replay bound is per request, not per batch.

| Candidate kernel | Required name fragments | Prior branch median, µs/call |
|---|---|---:|
| 1024 stage 1 | `t64x128x256` and `m32tail_xcd64m_omit128_bpf33` | 146.00 |
| 1024 stage 2 | `imax640_kv576_bm64_bn256_bk128` | 83.28 |
| 128 stage 1 | `t32x128x256` and `fp8qx_sort_async_gui_xcd4_v2out_dmaw_padskip_omit128` | 66.20 |
| 128 stage 2 | `imax640_kv576_bm32_bn256_bk128` and `weighted_s8` | 36.94 |

**Historical reference only:** timings here and below are from `5b8b7bccb0`
with FlyDSL 0.4.0, not a speedup claim for this port. These are pooled
medians from two runs of five cold calls per route on one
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
the 32-row shortcut on the 1024- and 16384-row BM64 register-B paths. Set `0` before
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