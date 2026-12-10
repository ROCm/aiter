# Tuning Tests

Minimal test suite for validating the aiter tuning infrastructure.

## Structure

| File | Level | GPU | What it tests |
|------|-------|-----|---------------|
| `test_csv_validation.py` | 0 | No | Tuned CSV integrity: duplicates (all families), invalid times, errRatio, git conflicts |
| `test_tuner_infra.py` | 1 | No | `base_tuner` utilities: CSV I/O, merge, dedup, calculate, post_process topk, update_config_files |
| `test_arch_resolution.py` | 1 | No | GPU SKU resolution: `get_device_name` (MI300X/MI300A/MI308X), `_get_pci_chip_id`, `gfx_from_cu_num`, `get_build_targets` CU-count handling, `normalize_fp8_dtype` |
| `test_mha_fwd_dispatch.py` | 1 | No (Triton cases skip) | MHA forward tuned-row lookup: exact key, bad rows skipped, unservable rows fall back to auto-select, dispatch records what it ran |
| `test_mha_tuner_logic.py` | 1 | No (Triton cases skip) | MHA forward tuner: the chunked reference, the candidate field per arch, the tolerance, stale Triton rows skipped or retuned, the per-shape winner and table write, the selection hooks |
| `test_compare_logic.py` | 1 | No | Compare/update_improved: `_build_compare_update_plan`, `_merge_compare_filtered_results`, auto-select removal, stale rows retuned |
| `test_mp_tuner_logic.py` | 1 | No | `mp_tuner` polling: timeout, AcceleratorError, KeyError, pool restart, resubmitting a faulted group's remaining candidates, fault detection by type or failing synchronize |
| `test_mp_tuner_fault.py` | 2 | Yes | `mp_tuner` when a candidate faults, kills its worker, or fails preparing inputs: only that candidate fails, for untyped and `return_status` callers |
| `test_dispatch_verification.py` | 1 | No | `dispatch_verification` against a stub family: verified, wrong selection, mismatch (parent-side error limit), wrong output, unchecked, other-GPU rows; the probe request (family, at least 2 iterations); `TunerCommon.run_config` against the config file's row, the `RUN_CONFIG_RESULT` line, exit code 1 on a failed row, unchecked-row warning, model_configs merge |
| `test_block_race.py` | 1 | No | Interleaved elimination race: incumbent protection, resume, tie-breaking, from synthetic latencies |
| `test_a16w16_tuner_contract.py` | 1 | No (two tests use a GPU when present) | A16W16 tuning contract: both wrappers exit non-zero on a failed tune, `selection_of` equals what a tuned row names for every shipped row, the probe child records the dispatch and the serving path does not, the OPUS tuner keeps the 0.05 `errRatio` |
| `test_mx_gemm_tuner_contract.py` | 1 | No | MX GEMM tuner (`a8w8_mxfp8_bpreshuffle` and `a8w8_blockscale_mxscale_bpreshuffle`): `expected_selection` per table, the probe records the same selection for every row of the shipped CSVs, `--run_config` of a mixed gfx950 and gfx1250 table, `--compare` merges the model files of its own table, `selection_probe` on stubbed runners |
| `test_online_tune.py` | 1 | No | `AITER_ONLINE_TUNE` decision logic, `mp_lock` synchronization, MainFunc CSV write, cfg_2stages reload |
| `test_fmoe_winner_replay.py` | 1 | No | `FmoeTuner.post_process` winner on hand-made results: filters, stage pairing, ties, power ranking, fairness costs, FLAT head-to-head (timing replaced) |
| `test_fmoe_tune_dispatch.py` | 1 | No | `FmoeTuner.tune()` generator dispatch, opus/FlyDSL shape filters, grouped and MXFP4 candidate selection, `result_to_csv` |
| `test_fmoe_e2e_tune.py` | 1 | No | FlyDSL gfx942 `--e2e_tune` on stubbed timings: configs tried per shape, a failed config never wins, the winner must beat the baseline, whole-MoE TFLOPS and bandwidth, existing rows kept unless replaced |
| `test_fmoe_calculate.py` | 1 | No | `FmoeTuner.calculate` TFLOPS and bandwidth: first GEMM for stage1, second GEMM for stage2, whole MoE for any other stage, `(0, 0)` for an invalid time |
| `test_fmoe_tag_rows.py` | 1 | No | `FmoeTuner` tuned rows by `_tag`: which rows a run with or without `--swiglu_limit` keeps, replaces and skips |
| `test_fmoe_ck_swiglu_limit.py` | 1 | No | `--swiglu_limit` in the CK two-stage candidates: stage-1 kwargs, torch reference and compare of both stages, only for FP8 `per_1x128`, `per_Token` and `per_Tensor` |
| `test_fmoe_aiter_import.py` | 1 | No | fmoe tuner modules that read `aiter.<name>` have a module-level `import aiter`; `aiter` is also a Python builtin, so ruff and the import do not catch a missing one |
| `test_fmoe_candidate_snapshot.py` | 1 | Yes (no kernel timing) | Reads the real GPU architecture and compares candidates against the matching architecture entry in a snapshot taken on the refactor-branch commit that adds the test (`AITER_FMOE_CANDIDATE_SNAPSHOT`). Record each entry on a node of that architecture; skipped without the snapshot. |
| `test_fmoe_task_record.py` | 1 | No | The snapshot's task record on hand-made tasks: a different tolerance, compare function, kernel function or kwargs gives a different record; guarded ops by the op they wrap; `MOVED` renames only a function's location |
| `test_tune_pipeline.py` | 2 | Yes | End-to-end: run each tuner on small shapes (mp=1 + mp=default), verify output CSV; `--compare --update_improved`; `AITER_ONLINE_TUNE` e2e |
| `test_acceptance.py` | 1 | No | `aiter.utility.acceptance`: the per-element bound. Correct emulated kernels pass. The six must-catch faults (zeroed row, dropped K slice, block x1.5, 2% scale error, bf16 accumulator over K, one element x1.1) are rejected at count 0. The limit of a nonzero count. NaN and inf. The verdict fields and the `err_ratio` mapping. The `acceptance_check` command. The FlyDSL declarations: an unmeasured kernel raises, and every FlyDSL policy is in a table |
| `test_asm_splitk_guard.py` | 1 | No | `GemmTuner.asm_gemm_all_solutions` SplitK semaphore grid guard |
| `test_run_config.py` | 2 | Yes | Run --run_config on the existing tuned CSVs (configs + model_configs). `test_csrc_bf16` runs a fixed-seed sample of 3 rows per backend. `TUNE_TEST_FULL=1` runs every row. The sample helper has CPU tests. |

## CI coverage

Fast deterministic tuning validation is part of the normal pull-request test
sharding through `.github/scripts/split_tests.sh`. That gate includes CSV
validation, shape-collision checks, the mixed-MXFP tuner unit tests, the
compare logic, the dispatch verification, the one-GPU `mp_tuner` fault and
worker-death tests, the fused-MoE winner replay, the fused-MoE tune-dispatch
locks, the FlyDSL gfx942 e2e tune selection, the fused-MoE TFLOPS and
bandwidth estimate, the fused-MoE `--swiglu_limit` rows and CK candidates, the
`aiter` import check of the fused-MoE tuner modules, and the fused-MoE snapshot
task record.

The full Level 0+1 workflow repeats the broader CPU suite on its daily/manual
schedule. GPU tuner-pipeline and all-shape `--run_config` validation remain
scheduled/manual because they require gfx950 and have substantially longer
runtime budgets.

## Tuner family coverage

| Family | Tuner script | Tuned CSVs validated | run_config | pipeline |
|--------|-------------|---------------------|------------|----------|
| `a8w8` | `csrc/ck_gemm_a8w8/gemm_a8w8_tune.py` | `a8w8_tuned_gemm.csv` | ✓ | ✓ (int8+fp8) |
| `a8w8_bpreshuffle` | `csrc/ck_gemm_a8w8_bpreshuffle/gemm_a8w8_bpreshuffle_tune.py` | `a8w8_bpreshuffle_tuned_gemm*.csv` | ✓ | ✓ (int8+fp8) |
| `a8w8_blockscale` | `csrc/ck_gemm_a8w8_blockscale/gemm_a8w8_blockscale_tune.py` | `a8w8_blockscale_tuned_gemm*.csv` | ✓ | ✓ + shape_grouped |
| `a8w8_blockscale_bpreshuffle` | same + `--preshuffle` | `a8w8_blockscale_bpreshuffle_tuned_gemm*.csv` | ✓ | — |
| `a4w4_blockscale` | `csrc/ck_gemm_a4w4_blockscale/gemm_a4w4_blockscale_tune.py` | `a4w4_blockscale_tuned_gemm*.csv` | ✓ | — |
| `batched_a8w8` | `csrc/ck_batched_gemm_a8w8/batched_gemm_a8w8_tune.py` | `a8w8_tuned_batched_gemm.csv` | ✓ | ✓ |
| `batched_bf16` | `csrc/ck_batched_gemm_bf16/batched_gemm_bf16_tune.py` | `bf16_tuned_batched_gemm.csv` | ✓ | ✓ + shape_grouped |
| `fmoe` | `csrc/ck_gemm_moe_2stages_codegen/gemm_moe_tune.py` | `tuned_fmoe.csv` + model_configs | ✓ | ✓ (bf16/fp8/int8/gelu) |
| `fhmoe` | `op_tests/tuners/tune_fhmoe.py` | `tuned_fhmoe.csv` | — | ✓ (HY4 MXFP8/FP8) |
| `gradlib_bf16` | `gradlib/gradlib/gemm_tuner.py` | `bf16_tuned_gemm.csv` | ✓ | ✓ (hipBLASLt/ASM/FlyDSL) |
| `gdn_k5_opt` | `csrc/gdn_k5/chunk_gdn_h_opt_tune.py` | `model_configs/*_chunk_gdn_h_opt_tuned.csv` | ✓ | ✓ (shape-only varlen smoke) |
| `mha_fwd` | `op_tests/tuners/tune_mha_fwd.py` | `tuned_mha_fwd.csv` | skipped until the CSV has rows for the GPU | ✓ (one varlen shape, CK and Triton) |

Mixed-MXFP coverage is provided by
`csrc/gemm_a6w4/gemm_a6w4_tune.py` and
`csrc/gemm_a4w6/gemm_a4w6_tune.py`. Both families have static CSV validation,
runtime-config validation, and single-/multi-GPU pipeline smoke tests.

## Config resolution

`test_run_config` resolves tuned config files through `AITER_CONFIGS` in `aiter/jit/core.py` — the same path used by production operators at runtime. This validates that:

1. The `AITER_CONFIG_*` env var names and default file paths in `core.py` are correct
2. Model-specific configs under `aiter/configs/model_configs/` are properly discovered and merged
3. The merged config works with every tuned shape

If `AITER_CONFIGS` is unavailable (e.g. aiter not installed), the test falls back to filesystem scanning of `aiter/configs/` and `aiter/configs/model_configs/`.

## Running

```bash
# Level 0+1 only (no GPU, <10s)
python3 -m unittest op_tests.tuning_tests.test_csv_validation \
  op_tests.tuning_tests.test_tuner_infra \
  op_tests.tuning_tests.test_mp_tuner_logic \
  op_tests.tuning_tests.test_arch_resolution \
  op_tests.tuning_tests.test_mixed_mxfp_tuning \
  op_tests.tuning_tests.test_fmoe_winner_replay \
  op_tests.tuning_tests.test_fmoe_tune_dispatch \
  op_tests.tuning_tests.test_fmoe_e2e_tune \
  op_tests.tuning_tests.test_fmoe_calculate \
  op_tests.tuning_tests.test_fmoe_tag_rows \
  op_tests.tuning_tests.test_fmoe_task_record \
  op_tests.tuning_tests.test_fmoe_ck_swiglu_limit \
  op_tests.tuning_tests.test_fmoe_aiter_import \
  op_tests.tuning_tests.test_mx_gemm_tuner_contract \
  op_tests.tuning_tests.test_online_tune -v
python3 -m pytest op_tests/tuning_tests/test_fhmoe_tuner.py -v

# Level 2: pipeline smoke (~10min)
python3 -m unittest op_tests.tuning_tests.test_tune_pipeline -v

# Level 2: run_config validation (~20min, all tuned CSVs)
python3 -m unittest op_tests.tuning_tests.test_run_config -v

# Everything else
python3 -m pytest op_tests/tuning_tests -v
```

### Tuning HY4 heterogeneous MoE

```bash
python op_tests/tuners/tune_fhmoe.py \
  -i aiter/configs/tuned_fhmoe.csv \
  -o aiter/configs/tuned_fhmoe.csv \
  --tokens 1,2,4,8,16,32,64,128,256,512,1024,2048,4096,8192,16384,32768 \
  --profile /tmp/hy4_fhmoe_profile.csv
```

Add `--quick` for the bounded pair-beam search used by tuning pipeline smoke
tests. Quick mode intentionally excludes nonzero XCD-swizzle candidates and
does not prove the production optimum. Without it, the tuner evaluates the full
valid stage-1 x stage-2 product; the default all-bucket sweep can take hours, so
exhaustive tuning should normally target selected `--tokens`. The tuner
optimizes the isolated FHMoE call; only commit changed rows after a matched
serving-level A/B test because full-model scheduling can favor a different
kernel.

For a floor bucket that serves larger runtime shapes, keep the CSV key in
`--tokens` and provide the representative runtime M separately. For example:

```bash
python op_tests/tuners/tune_fhmoe.py \
  -i aiter/configs/tuned_fhmoe.csv \
  -o aiter/configs/tuned_fhmoe.csv \
  --tokens 32768 \
  --benchmark-token 38836
```

`--benchmark-token` requires exactly one `--tokens` bucket, must be positive
and no greater than 38836, and must resolve to the selected bucket. HY4 uses
the global power-of-two tiers below 32768 and the 32768 row through its safety
limit. Larger values are rejected until reduce output supports addressing
beyond 4 GiB.

Candidate error checks are baseline-relative regression guards, not independent
oracles. Before updating each CSV row, the final selected full-M output is also
checked against an independent FP32 reference for representative token rows
covering every routed expert for M>=32 (and every expert reachable by smaller
buckets) plus the shared expert. Use
`--sampled-reference-tolerance` to adjust that final acceptance threshold.
`--tolerance` controls baseline-relative candidate accuracy, while
`--stability-tolerance` independently bounds repeat-output relative L2
(default `8e-3`); it is not a timing-jitter threshold.

Profile CSV columns are
`token,runtime_token,stage,kernel,ms,error`. Rows are committed incrementally
and replaced by `(token, runtime_token)`, so interrupted or resumed runs retain
completed measurements. Each token's profile rows are committed before its
tuned output row, so a profile-write failure leaves that token uncommitted and
safe to retry. Legacy five-column profiles are migrated with `runtime_token=token`.

When input and output are different files, resume from the partial output, not
the original input, and select only unfinished buckets:

```bash
python op_tests/tuners/tune_fhmoe.py \
  -i /tmp/partial_tuned_fhmoe.csv \
  -o /tmp/partial_tuned_fhmoe.csv \
  --tokens <remaining-comma-separated-buckets> \
  --profile /tmp/hy4_fhmoe_profile.csv
```

### Running individual tuner tests

The MXMOE CPU tests use a scoped host environment and run without visible GPUs:

```bash
HIP_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES='' \
python3 -m pytest -q op_tests/tuning_tests/test_mxfp4_flydsl_tuning.py \
  op_tests/tuning_tests/test_mxfp4_cpu_test_isolation.py \
  op_tests/tuning_tests/test_mxfp4_moe_aux_codegen.py \
  op_tests/tuning_tests/test_public_a8w4_csv_lookup.py
```

Collection imports no aiter GPU modules for these tests. Execution
uses the installed aiter host extension for enum types and the installed Python
dependencies (torch, Triton, FlyDSL). The scoped environment supplies gfx950
metadata, permits older system Triton only for these host checks, and rejects
GPU initialization and extension builds. It restores environment overrides and
the incoming default device on exit. Actual GPU CLI validation continues to use
the real device detection, packages and compiled kernels.
If torch changes its private default-device storage, the tests try the public
query with GPU initialization blocked. If that query cannot read the setting
safely, the tests report an unsupported environment before changing any device
setting or environment variable.

Most tuners in `test_tune_pipeline.py` have `_mp1` (single GPU) and
`_mp_default` (all GPUs) variants. FHMoE is gfx950-only and defines `_mp1`
because its tuner intentionally runs on one GPU.

```bash
# Run a specific tuner (both mp1 and mp_default)
python3 -m pytest op_tests/tuning_tests/test_tune_pipeline.py -k "gradlib_bf16" -v

# Run only the single-GPU variant
python3 -m pytest op_tests/tuning_tests/test_tune_pipeline.py -k "gradlib_bf16_mp1" -v

# Run only the multi-GPU variant
python3 -m pytest op_tests/tuning_tests/test_tune_pipeline.py -k "gradlib_bf16_mp_default" -v

# Run a specific tuner with unittest
python3 -m unittest op_tests.tuning_tests.test_tune_pipeline.TestTunePipeline.test_a8w8_blockscale_mp1 -v
```

## Reproducing with custom config

Use `TUNE_TEST_FAMILY` to run `--run_config` for a specific family. Config is resolved via `AITER_CONFIGS` automatically:

```bash
# Use production config resolution (recommended)
TUNE_TEST_FAMILY=a8w8_blockscale \
python3 -m unittest op_tests.tuning_tests.test_run_config.TestRunConfigCustom -v

# blockscale with preshuffle (--preshuffle is auto-applied)
TUNE_TEST_FAMILY=a8w8_blockscale_bpreshuffle \
python3 -m unittest op_tests.tuning_tests.test_run_config.TestRunConfigCustom -v
```

Optionally set `TUNE_TEST_CONFIG` to override with explicit CSV paths:

```bash
# Single config (relative path from aiter root)
TUNE_TEST_FAMILY=a8w8_blockscale \
TUNE_TEST_CONFIG="aiter/configs/a8w8_blockscale_tuned_gemm.csv" \
python3 -m unittest op_tests.tuning_tests.test_run_config.TestRunConfigCustom -v

# Merge multiple configs (pathsep separated, same as AITER_CONFIG_* env)
TUNE_TEST_FAMILY=a8w8_blockscale \
TUNE_TEST_CONFIG="aiter/configs/a8w8_blockscale_tuned_gemm.csv:aiter/configs/model_configs/a8w8_blockscale_tuned_gemm_ds_v3.csv" \
python3 -m unittest op_tests.tuning_tests.test_run_config.TestRunConfigCustom -v
```

Available families include `a8w8`, `a8w8_bpreshuffle`,
`a8w8_blockscale`, `a8w8_blockscale_bpreshuffle`, `a4w4_blockscale`,
`a6w4_asm`, `a4w6_asm`, `batched_a8w8`, `batched_bf16`,
`fmoe`, `gradlib_bf16`, and `gdn_k5_opt`.

The test checks both **exit code** and **per-shape status** — shapes with `ERROR` (kernel crash) or `MISMATCH` (accuracy exceeded errRatio) will fail the test.
