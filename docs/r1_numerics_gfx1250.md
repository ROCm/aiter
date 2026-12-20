# DeepSeek-R1 MXFP4 numerical options on gfx1250

Set `AITER_R1_NUMERICS` before starting the workers. Use the same value on every
rank and restart the workers when changing it. The setting is process-wide.
AITER sees operator arguments, so the application chooses the option and sets
its KV cache format separately.

| Value | Intended comparison | Effect on matching calls |
| --- | --- | --- |
| `default` or unset | Baseline | Keep the original routing precision and GEMM selection |
| `bf16_route` | FP8 KV | Round selected compact route weights through BF16 |
| `dense_sk1` | NVFP4 KV | Use retuned single-split FlyDSL kernels for small dense MLP projections |

Only one value can be selected. Both options target gfx1250 with 256 CUs.
Neither changes MLA, the KV format, graph sizes or the scheduler. Other
models with identical operator arguments in the same process also match.

## Compact routing

The older MoRI gather stored weights in BF16 before converting them back to
FP32. Compact dispatch preserves FP32. To reproduce the gather rounding,
`bf16_route` copies the selected weights through BF16 after top-k. The
expert IDs and the caller's tensor stay unchanged. The compact dispatch and
the fused stage-1 path both receive contiguous FP32 weights.

This applies to EP4 with hidden size 7168, expert intermediate size 2048,
260 experts including the per-rank shared experts, top-9, FP4 dispatch and
BF16-only combine without post-expert RMSNorm. It adds two device copies and
six bytes of persistent scratch per route at capacity. The compact stage owns
the buffers because fused stage 1 consumes the pointer later at GEMM1.

## Dense MLP

`dense_sk1` changes the summation order in the MXFP4 projections below.
It keeps FP32 accumulation and BF16 output. The final rounding can move
in either direction. Measure accuracy and latency on the intended workload.

| Projection | Actual M | N | K | Original split count |
| --- | --- | --- | --- | --- |
| down | 1, 2, 4, 8, 16, 32, 48, 64 | 7168 | 18432 | 4 |
| gate and up | 1, 2, 4, 8 | 36864 | 7168 | 2 |

The selector checks the original FlyDSL kernel name after normal lookup
and padding. For example, M=48 can use the M=64 row while M=49 retains its
original selection. The replacement must also be launchable at the actual M.
Explicit `AITER_CONFIG_GEMM_A4W4_MXSCALE_BPRESHUFFLE` tables, power selection,
ASM paths and other layouts keep their usual behavior.

Run the CPU dispatch tests with `python -m pytest -q tests/test_r1_gfx1250.py`.
On a matching GPU, repeat the same shapes with the option unset for a baseline.

```bash
AITER_R1_NUMERICS=dense_sk1 python op_tests/test_gemm_a4w4.py \
    -mnk 1,36864,7168 16,7168,18432 32,7168,18432 48,7168,18432 64,7168,18432
```
