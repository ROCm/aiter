# GEMM A16W16 (BF16) Tune

Multi-backend bf16 GEMM tuner. Searches across asm, opus, flydsl, triton, skinny, and torch backends by default. hipblaslt can be included with `--with-hipblaslt`.

For hipblaslt-only tuning, use `gradlib/gradlib/gemm_tuner.py` instead.

1. Install aiter:
`cd $aiter_path`
`python3 setup.py develop`

2. Add GEMM shapes in `aiter/configs/bf16_untuned_gemm.csv`
    |**M**|**N**|**K**|**bias**|**dtype**|**outdtype**|**scaleAB**|**bpreshuffle**|
    |-----|-----|-----|--------|---------|------------|-----------|---------------|
    |1    |7168 |2048 |False   |torch.bfloat16|torch.bfloat16|False  |False          |

   Or capture shapes automatically by running your workload with `AITER_TUNE_GEMM=1`.

3. Start tuning:

There are two entry points:

- **`gemm_a16w16_tune.py`** — runs the tuner directly. Use this when tuning
  non-hipblaslt backends only (asm, opus, flydsl, triton, skinny, torch).
- **`gemm_tuner.py`** — runs the tuner inside a subprocess with automatic
  retry on GPU crashes (SIGABRT, SIGSEGV). Use this when `--with-hipblaslt`
  is enabled, because hipblaslt is a third-party library whose GPU faults
  cannot be fixed locally. The subprocess wrapper catches these crashes and
  retries automatically (up to 30 times).

```bash
# Tune non-hipblaslt backends (default, no subprocess wrapper needed):
python3 csrc/gemm_a16w16/gemm_a16w16_tune.py \
  --input_file aiter/configs/bf16_untuned_gemm.csv

# Tune all backends including hipblaslt (use subprocess wrapper):
python3 csrc/gemm_a16w16/gemm_tuner.py \
  --input_file aiter/configs/bf16_untuned_gemm.csv \
  --with-hipblaslt

# Tune a specific backend only:
python3 csrc/gemm_a16w16/gemm_a16w16_tune.py \
  --input_file aiter/configs/bf16_untuned_gemm.csv \
  --libtype asm
```

Both scripts exit 0 when the tune or the check passes and non-zero when it fails.
`operators-tuning` runs `gemm_tuner.py`, so use it to tune and to verify.

To verify tuned rows, run them through the op in a fresh process:

```bash
python3 csrc/gemm_a16w16/gemm_tuner.py --run_config aiter/configs/bf16_tuned_gemm.csv
```

Each row must run correctly, and `gemm_a16w16` must pick the backend and kernel the row names.
The last line of the output is `RUN_CONFIG_RESULT {json}` with `counts` per status and a `failures` list.
A failed row has the status `wrong_selection`, `mismatch`, `stale` or `failed`, and the exit code is 1.
`--errRatio` sets the error limit, as for tuning. A row's own `err_ratio` plus 0.05 raises it for that row.

Results are written to `aiter/configs/bf16_tuned_gemm.csv`:
    |**gfx**|**cu_num**|**M**|**N**|**K**|**bias**|**dtype**|**outdtype**|**scaleAB**|**bpreshuffle**|**libtype**|**solidx**|**splitK**|**us**|**kernelName**|**err_ratio**|**tflops**|**bw**|
    |-------|----------|-----|-----|-----|--------|---------|------------|-----------|---------------|-----------|----------|----------|------|--------------|-------------|----------|------|
    |gfx942 |304       |1    |7168 |2048 |False   |torch.bfloat16|torch.bfloat16|False|False       |asm        |1         |1         |12.5  |bf16gemm_...  |0.001        |2.35      |34.1  |

4. Build tuned kernels and test:
```bash
python3 op_tests/test_gemm.py
```
If you have built kernels before tuning, add `AITER_REBUILD=1` to rebuild with new configs.

## Tuner-Specific Options

### `--libtype`
- **Type**: Comma-separated string
- **Default**: `all`
- **Choices**: `all`, `asm`, `hipblaslt`, `triton`, `flydsl`, `torch`, `skinny`, `opus`
- **Description**: Choose which backends to tune. hipblaslt requires **both** `--libtype all` (or `--libtype hipblaslt`) **and** `--with-hipblaslt` to run.

**Example**:
```bash
# tune asm and opus only
--libtype asm,opus

# tune all backends including hipblaslt
--with-hipblaslt

# tune hipblaslt only
--libtype hipblaslt --with-hipblaslt
```

### `--select`
- **Choices**: `latency` (default), `power` (experimental; `efficiency` and `power_efficiency` are aliases)
- **Not set by** `AITER_SELECT`: that variable only picks which tables runtime dispatch loads (see below).
- **Description**: Rank kernels that pass `errRatio`. `latency` keeps the lowest `us`. `power` ranks by package energy (`us * PPT watts`) and writes `watts` and `tflops_per_w`. This applies to every backend that uses the shared tuner, including asm, opus, flydsl, triton, skinny, torch, and hipblaslt. Runtime dispatch is unchanged: the one CSV row per shape is the kernel that runs. A batch that records no finite watts is left as a latency result and is not labeled `select=power`. `--compare --update_improved` compares latency only and cannot be combined with `--select power`.

Power mode is experimental. It minimizes `us * package watts` among kernels that pass `errRatio` and adds no latency or throughput bound, so a slower kernel can win when it uses less energy. The score is an isolated replay of each kernel under the clock, power cap, and thermal state in effect during the tune. The winner can change in another model, under another power-management setting, or next to other kernels. Latency remains the default.

PPT is the whole package (`power1_input`). Keep that GPU otherwise idle, and pass `--shape_grouped` so every candidate for a shape is measured on the same GPU. The sample window defaults to 0.4s (`AITER_POWER_WINDOW_S`) and runs only on the accurate pass, on the inputs the kernel was timed with. The tuner captures the kernel call into a CUDA graph (about 1 ms of GPU work per replay) and replays it for the window, so the GPU runs the kernel back to back with no host launch gaps. That keeps short kernels and kernels with host-side launch work (for example split-K) from reading low. Capture fails only for a call that synchronizes with the host (for example `.item()` or a copy to the CPU); CPU-side work in the call runs once while capturing and is not part of the replay. A call that fails capture is logged once and launched eagerly instead. Then, when its host launch takes longer than its GPU time, the tuner counts the launches in the window and, from the timed `us`, scales the reading back to the power while the kernel runs, over the between-launch level (~300 W on MI355X, overridable with `AITER_POWER_IDLE_W`). An eager window that kept the GPU under 20% busy is too diluted to scale; that candidate is left unmeasured (`watts` empty) and ranks behind measured candidates. Each row records how its watts were sampled in `power_sample` (`graph` or `eager`). Eager readings come out lower than a graph replay of the same kernel, so within a shape every graph-sampled candidate ranks ahead of every eager-sampled one, and eager candidates are ranked by energy among themselves. `AITER_POWER_GRAPH=0` is a temporary rollback switch that uses eager launches for every candidate while graph sampling is new; it will be removed once graph sampling is validated on more GPUs. With `--select power`, hipblaslt times every heuristic on that pass instead of only the 20 fastest. `AITER_POWER_PATH` overrides the hwmon file. In a multi-process tune the path must contain `{device}` (the HIP ordinal); a single file is rejected unless `--mp 1`.

Every row a power tune writes records the conditions its watts came from: `select=power`, `perf_level` (DPM performance level), `power_cap_w`, and `sclk_max_mhz` (top of the overdrive SCLK range). A value is `mixed` when the tuning GPUs differ and `unknown` when sysfs does not expose it. A perf-determinism clock clamp may not appear in `sclk_max_mhz`; `perf_level` records that mode.

#### Where power rows are stored and how they load

Power rows are kept apart from latency rows, because the default config load merges tables by shape key:

- **Default output.** When `-o` is a shipped table under `aiter/configs/` (including `model_configs/`), a power tune writes to `aiter/configs/power_configs/<same file name>` instead. An `-o` outside the shipped tables is written as given.
- **`AITER_SELECT=power`, no `AITER_CONFIG_*` set.** The latency tables load and merge as usual. Then every shape that has a row in `power_configs/` uses that power row, and every other shape keeps its latency row. No source file is rewritten for this overlay. Without `AITER_SELECT=power`, `power_configs/` is ignored.
- **One model's table.** To load exactly one model's power table, point that op's variable at it, for example `AITER_CONFIG_FMOE=/path/model_power_tuned_fmoe.csv`. That skips both the `model_configs/` scan and the `power_configs/` overlay, so no other model's rows are merged in. Shapes not in that file have no tuned row unless the canonical table is also listed (separated by `:`), and listed tables are merged by shape again.
- **Conflicting rows.** If a merge finds a power row and a latency row for the same shape, or power rows for one shape tuned under different `perf_level`, `power_cap_w`, or `sclk_max_mhz`, it raises without rewriting any file. Power rows for one shape tuned under the same conditions auto-resolve by lowest package energy (`us * watts`).
- **CK and other compiled tables.** Families whose tuned CSV is compiled into the JIT module read the table at build time. Changing `AITER_SELECT` for them needs `AITER_REBUILD=1`.

```bash
python3 csrc/gemm_a16w16/gemm_tuner.py \
  --input_file aiter/configs/bf16_untuned_gemm.csv \
  --with-hipblaslt \
  --select power \
  --shape_grouped
```

### `--with-hipblaslt`
- **Type**: Flag
- **Default**: disabled
- **Description**: Enable hipblaslt backend (imports from gradlib). This is a **gate switch** — hipblaslt is never run without it, regardless of `--libtype`. With the default `--libtype all`, adding `--with-hipblaslt` is sufficient to include hipblaslt alongside all other backends. When using this flag, it is recommended to run via `gemm_tuner.py` (the subprocess wrapper) so that GPU-level crashes from hipblaslt are retried automatically.

### `--indtype` / `--outdtype`
- **Choices**: `f32`, `f16`, `bf16`, `fp8`
- **Description**: Override input/output dtype for all shapes.

### `--all_bias`
- **Type**: Flag
- **Description**: Tune for both bias and non-bias cases regardless of what was used to collect the shapes.

## Common Options

### `--run_config [TUNED_CSV]`
Run production-operator benchmark only (no tuning).
```bash
# Benchmark tuned kernels:
python3 csrc/gemm_a16w16/gemm_a16w16_tune.py \
  --run_config aiter/configs/bf16_tuned_gemm.csv

# Benchmark default kernels:
python3 csrc/gemm_a16w16/gemm_a16w16_tune.py \
  -i aiter/configs/bf16_untuned_gemm.csv --run_config
```

### `--compare` / `--update_improved`
Run pre-tune and post-tune benchmark, print comparison. With `--update_improved`, update the tuned CSV for shapes improved by at least `--min_improvement_pct` (default 3%).
The post-tune check runs each shape in a fresh process, with the candidate table and copies of the `model_configs` tables. The source tables never change during the check. The command exits 1 when a post-tune check fails.

### `--mp`
Number of GPUs to use for parallel tuning. Default: all available.

### `--errRatio`
Tolerable error ratio threshold (default 0.05).

### `-o2, --profile_file`
Save all candidate results (not just the best) to this file.

### `-v, --verbose`
Enable detailed logging output.
