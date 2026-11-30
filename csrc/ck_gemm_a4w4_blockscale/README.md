# CK GEMM A4W4 Blockscale Tune

1. Install aiter:
`cd $aiter_path`
`python3 setup.py develop`

2. Add GEMM shapes in `aiter/configs/a4w4_blockscale_untuned_gemm.csv`
    |**M**|**N**|**K**|
    |-----|-----|-----|
    |128  |1536 |7168 |

3. Start tuning:
Run the following cmd to start tuning, please wait a few minutes as it will build gemm_a4w4_blockscale_tune via jit:
`GEMM_A4W4_BLOCKWISE_HIP_CLANG_PATH=/work/llvm-project/build/bin/ python3 csrc/ck_gemm_a4w4_blockscale/gemm_a4w4_blockscale_tune.py -i aiter/configs/a4w4_blockscale_untuned_gemm.csv -o aiter/configs/a4w4_blockscale_tuned_gemm.csv`
You can find the results of the tuning in `aiter/configs/a4w4_blockscale_tuned_gemm.csv`, like this:
    |**gfx**  |**cu_num**|**M**|**N**|**K**|**kernelId**|**splitK**|**us**|**kernelName**|**tflops**|**bw**|**errRatio**|
    |---------|----------|-----|-----|-----|------------|----------|------|--------------|----------|------|------------|
    |gfx942   |80        |128  |1536 |7168 |23          |0         |32.99 |xxxxxxxx      |125.4     |89.5  |0.01        |

    `gfx` identifies the GPU architecture (e.g. `gfx942`, `gfx950`). `cu_num` is the number of compute units and distinguishes partitioned or binned variants of the same architecture (e.g. MI308X vs MI300X both use `gfx942`).

4. Build tuned kernels and test:
Test the performance, modify the test instance in `op_tests/test_gemm_a4w4_blockscale.py` and run it, please wait a few minutes as it will build gemm_a4w4_blockscale tuned kernels in `aiter/configs/a4w4_blockscale_tuned_gemm.csv` via jit:
`GEMM_A4W4_BLOCKWISE_HIP_CLANG_PATH=/work/llvm-project/build/bin/ python3 op_tests/test_gemm_a4w4_blockscale.py`
If you have built gemm_a4w4 kernels before tuning new GEMM shapes, please add `AITER_REBUILD=1` before your test cmd, such as `AITER_REBUILD=1 python3 op_tests/test_gemm_a4w4_blockscale.py`. It will rebuild kernels from `AITER_CONFIG_GEMM_A4W4`, the default one will be results merged from `aiter/configs/a4w4_blockscale_tuned_gemm.csv` and tuned fmoe csv under `aiter/configs/model_configs/xx_a4w4_blockscale_tuned_gemm_xx.csv`, the merged result is store in `/tmp/aiter_configs/a4w4_blockscale_tuned_gemm.csv`

## More Options

### Triton / FlyDSL preshuffle candidates (gfx950)

Add `--backends ck,asm,triton,flydsl -k` to the existing tuner command to compare
all four backends. The default remains `ck,asm`. Winners use the same CSV schema;
`triton_preshuffle_*` and `flydsl_mxpsh_*` kernel names encode their launch settings.
Triton cache modifiers are explicit: `_cmcg` selects `.cg`, `_cmca` selects `.ca`,
and `_cmnone` or no `_cm` suffix uses the Triton default (`None`).

`aiter/configs/model_configs/narrow_n_a4w4_blockscale_tuned_gemm.csv` contains the
qualified narrow-N rows. These select the new backends only at exact M, with
BF16 output, row-major MXFP4 activations, preshuffled weights and the default
shuffled per-1x32 scales. `fallbackKernelName` / `fallbackSplitK` retain the prior
CK/ASM choice for padded M, unsupported arguments or an absent FlyDSL dependency.
Absent fallback columns select the default ASM path. Compilation failures propagate.
Set `AITER_LOG_TUNED_CONFIG=1` to log a rejected backend choice once per shape,
dtype and kernel. The default gfx950 op test also runs these CSV-selected shapes.

**Note**: All commands require setting `GEMM_A4W4_BLOCKWISE_HIP_CLANG_PATH=/work/llvm-project/build/bin/` environment variable.

### Output Configuration

#### `-o2, --profile_file`
- **Type**: String
- **Default**: `""` (empty string)
- **Description**: Optional output file to store **all** tuning results (not just the best ones). Useful for profiling and analyzing all kernel candidates.

**Example**:
```bash
--profile_file aiter/configs/profile_a4w4_blockscale_all.csv
```

#### `--sort`
- **Type**: Boolean (True/False)
- **Default**: `True` (enabled by default for GEMM tuners)
- **Description**: Sort the output file according to the key columns(e.g., `cu_num`, `N`, `M`, `K` for GEMM). Useful for maintaining consistent ordering in result files. The flag is enabled by default to ensure results are always sorted.

**Example**:
```bash
--sort True   # Enable sorting (default)
--sort False  # Disable sorting
```

### Tuning Configuration

#### `--errRatio`
- **Type**: Float
- **Default**: `0.05` (5%)
- **Description**: Tolerable error ratio threshold. Only kernels with error ratios below this threshold will be considered valid candidates.

**Example**:
```bash
--errRatio 0.01
```

#### `--mp`
- **Type**: Integer
- **Default**: Number of available GPUs
- **Description**: Number of parallel processes to use for tuning across multiple GPUs.

**Example**:
```bash
--mp 4
```

#### `--batch`
- **Type**: Integer
- **Default**: `100`
- **Description**: Number of shapes to tune in each batch.

**Example**:
```bash
--batch 50
```

#### Candidate shape legality

The tuner skips a candidate that cannot run the shape, and `gemm_a4w4` applies the same
rules (`a4w4_ck_shape_legal`, `a4w4_asm_shape_legal` in `aiter/ops/gemm_op_a4w4.py`) when a
tuned row or the default selection names a kernel. A tuned row that is illegal for its shape
is ignored with a one-time warning and the default ASM selection runs (bf16 output; see the
last paragraph of this section).

- CK: `N % 16 == 0`, `K % (256 << splitK) == 0`, and `N % NPerBLOCK == 0` (whole N tiles).
  The instances use `GemmSpecialization::Default` with a preshuffled B, and CK checks no N
  padding for that layout, so the last N tile reads past B whenever `N % NPerBLOCK != 0`
  (a tile wider than N, for example N=96, faults). Whether a partial last tile faults depends on the
  memory after B (an isolated probe faulted every instance at N=192, K=5120, and ran N=224,
  288, 800 and 7168 correctly), so the rule does not rely on that slack. 13 rows of
  `aiter/configs/a4w4_blockscale_tuned_gemm.csv` name a CK instance with a partial last
  tile; they fall back to the default ASM selection at run time until they are re-tuned.
- ASM: `N % 16 == 0` and `K % 64 == 0`. A kernel with `full_n_tile` set to 1 in
  `hsa/gfx950/f4gemm/f4gemm_bf16_per1x32Fp4.csv` (192x256 and 224x256, which give wrong
  results at a partial last N tile) also needs `N % tile_N == 0`; the C++ default selection
  reads the same flag. The default selection also keeps its earlier 128x512 rule
  (`N % 512 == 0`), which the flag does not require.

A tuned CK row whose instance is not compiled into the prebuilt `module_gemm_a4w4_blockscale`
(it only holds the instances of the tuned file used at build time) falls back the same way
instead of raising, when the output is bf16 (the only dtype the ASM kernels write). For another
output dtype `gemm_a4w4` keeps the error, which names the missing instance; rebuild with
`AITER_REBUILD=1` to use that row. Likewise a tuned CK row that is illegal for its shape
still runs as configured when the output is not bf16, because there is no ASM kernel to take over.

#### `-k, --splitK`
- **Type**: Flag (boolean)
- **Default**: `False`
- **Description**: Enable split-K optimization for GEMM kernels. Split-K divides the K dimension across multiple workgroups to improve parallelism and performance for certain shapes.

**Example**:
```bash
-k
--splitK
```

#### `--all`
- **Type**: Flag (boolean)
- **Default**: `False`
- **Description**: Retune all shapes based on file relationship.
- If `tune_file` == `untune_file`: Retune all shapes in the tune file
- If `tune_file` != `untune_file`: Retune shapes that exist in untuned file


**Example**:
```bash
--all
```

#### `--run_config [TUNED_CSV]`
- **Type**: Optional argument
- **Default**: disabled
- **Description**: Run production-operator benchmark only and exit (no tuning).
  - `--run_config /path/to/tuned.csv`: read shapes from that tuned CSV and run tuned kernels from that file.
  - `--run_config` (no path): read shapes from `-i/--untune_file` and run default kernels.

**Examples**:
```bash
# benchmark tuned kernels from specified tuned config
python3 csrc/ck_gemm_a4w4_blockscale/gemm_a4w4_blockscale_tune.py \
  --run_config aiter/configs/a4w4_blockscale_tuned_gemm.csv

# benchmark default kernels using shapes from -i
python3 csrc/ck_gemm_a4w4_blockscale/gemm_a4w4_blockscale_tune.py \
  -i aiter/configs/a4w4_blockscale_untuned_gemm.csv --run_config
```

#### `--compare`
- **Type**: Flag (boolean)
- **Default**: `False`
- **Description**: Run pre-tune and post-tune production benchmark, print compare results, and keep a compare candidate CSV.
  - Pre-tune reads shapes from `-i/--untune_file`.
  - Post-tune uses configs written to `<tune_file>.candidate.csv` during the compare run.
  - The final tuned CSV is only updated when `--update_improved` is also set.
  - Shapes with no valid pre-run baseline can still update when the post-tune benchmark passes.

**Example**:
```bash
--compare
```

#### `--update_improved`
- **Type**: Flag (boolean)
- **Default**: `False`
- **Description**: With `--compare`, update the final tuned CSV for shapes improved by at least `--min_improvement_pct`, or for shapes with no valid pre-run baseline when the post-tune benchmark passes.

**Example**:
```bash
--compare --update_improved
```

#### `--min_improvement_pct`
- **Type**: Float
- **Default**: `3.0`
- **Description**: With `--compare --update_improved`, the minimum percentage improvement required before a compared result replaces the final tuned CSV entry when both pre/post benchmarks are valid. Shapes with no valid pre-run baseline but passing post-tune are still allowed to update.

### Profiling Configuration

#### `--warmup`
- **Type**: Integer
- **Default**: `5`
- **Description**: Number of warmup iterations before profiling.

**Example**:
```bash
--warmup 10
```

#### `--iters`
- **Type**: Integer
- **Default**: `101`
- **Description**: Number of profiling iterations to run for performance measurement.

**Example**:
```bash
--iters 200
```

#### `--timeout`
- **Type**: Integer
- **Default**: `None`
- **Description**: Timeout in seconds for each task group.

**Example**:
```bash
--timeout 300
```

### Debugging and Verbose Output

#### `-v, --verbose`
- **Type**: Flag (boolean)
- **Default**: `False`
- **Description**: Enable verbose output with detailed logging information.

**Example**:
```bash
-v
```

## Notes
If you use flag `PREBUILD_KERNELS=1` when you install aiter, it will build gemm a4w4 kernels in tuned gemm csv by default. If you want to use the new result of gemm_a4w4_blockscale_tune, please remove `build` and `*.so` in `aiter/jit` first, then re-install aiter after finishing tune. This can take a lot of time and is not recommended.
