# CK GEMM A8W8 Blockscale Tune

1. Install aiter:
`cd $aiter_path`
`python3 setup.py develop`

2. Add GEMM shapes in `aiter/configs/a8w8_blockscale_untuned_gemm.csv`
    |**M**|**N**|**K**|
    |-----|-----|-----|
    |128  |1536 |7168 |

3. Start tuning:
Run the following cmd to start tuning, please wait a few minutes as it will build gemm_a8w8_blockscale_tune via jit:
`python3 csrc/ck_gemm_a8w8_blockscale/gemm_a8w8_blockscale_tune.py -i aiter/configs/a8w8_blockscale_untuned_gemm.csv -o aiter/configs/a8w8_blockscale_tuned_gemm.csv --libtype both`
`--libtype` accepts `ck`, `cktile`, `asm`, `opus`, `flydsl`, `all` (default), or `both`.
`both` compares CK/CKTile only; `all` compares every supported backend, including FlyDSL.
You can find the results in [a8w8_blockscale_tuned_gemm.csv](../../aiter/configs/a8w8_blockscale_tuned_gemm.csv), like this:
    |**gfx**  |**cu_num**|**M**|**N**|**K**|**kernelId**|**splitK**|**us**|**kernelName**|**tflops**|**bw**|**errRatio**|
    |---------|----------|-----|-----|-----|------------|----------|------|--------------|----------|------|------------|
    |gfx942   |80        |128  |1536 |7168 |23          |0         |32.99 |xxxxxxxx      |125.4     |89.5  |0.01        |

    `gfx` identifies the GPU architecture (e.g. `gfx942`, `gfx950`). `cu_num` is the number of compute units and distinguishes partitioned or binned variants of the same architecture (e.g. MI308X vs MI300X both use `gfx942`).

4. Build tuned kernels and test:
Test the performance, modify the test instance in `op_tests/test_gemm_a8w8_blockscale.py` and run it, please wait a few minutes as it will build gemm_a8w8_blockscale tuned kernels in `aiter/configs/a8w8_blockscale_tuned_gemm.csv` via jit:
`python3 op_tests/test_gemm_a8w8_blockscale.py`
If you have built gemm_a8w8 kernels before tuning new GEMM shapes, please add `AITER_REBUILD=1` before your test cmd, such as `AITER_REBUILD=1 python3 op_tests/test_gemm_a8w8_blockscale.py`. It will rebuild kernels from `AITER_CONFIG_GEMM_A8W8_BLOCKSCALE`, the default one will be results merged from `aiter/configs/a8w8_blockscale_tuned_gemm.csv` and tuned fmoe csv under `aiter/configs/model_configs/xx_a8w8_blockscale_tuned_gemm_xx.csv`, the merged result is store in `/tmp/aiter_configs/a8w8_blockscale_tuned_gemm.csv`.

## Ordered split-K reduction on gfx942 and gfx950

For `splitK=2`, `3` or `4` (four, eight or sixteen K partitions), the
ordered kernels reduce FP32 partials in partition order and round once.
CK fuses the reduction into the last workgroup for each tile; CK-Tile
launches a separate reduction. The workspace must fit in `INT32_MAX` bytes
(`4 * (1 << splitK) * M * N`). Unsupported CK launches and oversized
workspaces retain the original atomic path.

## Opt-in batch invariance on gfx942

Repeatability at a fixed M does not guarantee the same bits across M: the
tuner may change both the number of partitions and the MFMA instruction shape.
For batch-invariant execution on gfx942, pass the flag on the call itself:

```python
y = aiter.gemm_a8w8_blockscale(x, weight, x_scale, w_scale, deterministic=True)
```

This mode requires gfx942, plain weights, FP32 scales with 128x128 weight
blocks, BF16 output and no `split_k` override. Unsupported configurations
raise `NotImplementedError`. Both matrices must use `torch.float8_e4m3fnuz`
or `uint8` views of native FNUZ bytes. Other dtypes raise `TypeError`.
The op packs strided scales and matrices with non-unit inner strides.

This mode bypasses providers and tuning tables and uses CK with `splitK=0`.
For every `(N, K)`, it selects the 16x64x256 tile (ID 8) for `M <= 64` and
the 32x64x256 tile (ID 13) for `M > 64`. Both use 16x16 MFMA and the same
K accumulation order.

The default `deterministic=False` keeps normal M-dependent dispatch
regardless of PyTorch's global deterministic setting.

**Performance cost:** Enable `deterministic=True` only when you need bitwise
equality across batch sizes. On MI300X at `M=16384`, we measured the following
latencies relative to the default tuned FlyDSL dispatch (median of five runs):

- `(N, K) = (5120, 2048)`: 2.0×
- `(N, K) = (7168, 2048)`: 2.2×
- `(N, K) = (2112, 7168)`: 2.1×

The cost depends on the shape and the tuned backend. Benchmark your workload
before enabling this mode.

Run the split-K and batch-invariance checks without the benchmark sweep:
`python3 op_tests/test_gemm_a8w8_blockscale.py -m`.

## More Options

### FlyDSL blockscale (gfx950, gfx942)

Use `--libtype flydsl` for FlyDSL only, or `--libtype all` to compare it with
the other backends. Inputs are FP8 (E4M3FN on gfx950, E4M3FNUZ on gfx942) with
FP32 scales; output is BF16. Each candidate runs only on its own arch
(`kernel_fits_shape` in
[flydsl_gemm_a8w8_blockscale_common.py](../../aiter/ops/flydsl/gemm_tune/flydsl_gemm_a8w8_blockscale_common.py)
has the exact limits):

| kernelId | kernelName | gfx | B | Shapes | Output |
|---|---|---|---|---|---|
| 0 | `flydsl_blockscale_8w_256x256x128_F8_F8_B16_ps0` | gfx950 | plain | K % 256 == 0, N % 8 == 0 | BF16, FP16 |
| 1 | `flydsl_blockscale_8w_256x256x128_F8_F8_B16_ps1` | gfx950 | preshuffled | K % 256 == 0, N % 16 == 0 | BF16, FP16 |
| 2 | `flydsl_blockscale_8w_2x4lds_pf1_256x256x128_F8_F8_B16_ps0` | gfx942 | plain | K % 128 == 0, N % 16 == 0, any M | BF16, FP16 |
| 3 | `flydsl_blockscale_8w_2x4lds_pf1_256x256x128_F8_F8_B16_ps1` | gfx942 | preshuffled | K % 128 == 0, N % 16 == 0, any M | BF16, FP16 |

IDs 2/3 are the gfx942 2x4-LDS pf1 kernel: a 256x256 tile on eight waves
with A and B staged through 64 KiB of LDS. Like IDs 0/1, it rounds BF16 and
FP16 output to nearest even, and its `B16` names serve FP16 calls too.

- Plain B: row-major `x_scale[M, K/128]`; the adapter transposes it to
  `[K/128, M]` inside the timed call.
- `--preshuffle`: `x_scale` is stored as `[K/128, M]`
  (`x_scale.T.contiguous().view_as(x_scale)`), prepared before timing.
  Pass `-o aiter/configs/a8w8_blockscale_bpreshuffle_tuned_gemm.csv`, and keep
  `--preshuffle` when replaying with `--run_config`.

Public API defaults are unchanged; FlyDSL runs only where a tuned CSV row
selects it.

### Output Configuration

#### `-o2, --profile_file`
- **Type**: String
- **Default**: `""` (empty string)
- **Description**: Optional output file to store **all** tuning results (not just the best ones). Useful for profiling and analyzing all kernel candidates.

**Example**:
```bash
--profile_file aiter/configs/profile_a8w8_blockscale_all.csv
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
--mp 1
```

#### `--batch`
- **Type**: Integer
- **Default**: `100`
- **Description**: Number of shapes to tune in each batch.

**Example**:
```bash
--batch 50
```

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
python3 csrc/ck_gemm_a8w8_blockscale/gemm_a8w8_blockscale_tune.py \
  --run_config aiter/configs/a8w8_blockscale_tuned_gemm.csv

# benchmark default kernels using shapes from -i
python3 csrc/ck_gemm_a8w8_blockscale/gemm_a8w8_blockscale_tune.py \
  -i aiter/configs/a8w8_blockscale_untuned_gemm.csv --run_config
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
If you use flag `PREBUILD_KERNELS=1` when you install aiter, it will build gemm a8w8 blockscale kernels in tuned gemm csv by default. If you want to use the new result of gemm_a8w8_blockscale_tune, please remove `build` and `*.so` in `aiter/jit` first, then re-install aiter after finishing tune. This can take a lot of time and is not recommended.
