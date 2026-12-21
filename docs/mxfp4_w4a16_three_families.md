# gfx1151 MXFP4 W4A16 kernel consolidation

The public API stays unchanged. Prepare the checkpoint once with
`prepare_gemm_mxfp4_w4a16_weight`, then call `flydsl_gemm_mxfp4_w4a16` with
BF16 activations and the prepared weights. Default selection uses the existing
exact rows, transfer ranges and device heuristic. The experimental
`general_schedules=True` option still needs eager qualification before graph capture.

## Dispatch

`MXFP4W4A16Config.family` derives one of three packed WMMA implementations
from the schedule fields. No second family identifier needs to be synchronized
with the tuning JSON. Each stored row specifies its M, N and K tile sizes plus overrides of the config defaults.
The public operation and offline prebuilder both use
`_select_launch` to pass the same compile-time options.

| Family | Source under `rdna3/` | Specializations |
| --- | --- | --- |
| Compact | `scale_reuse4_repacked.py` | Four packed words per scale, optional compact split-K partials |
| General | `repacked.py` | Staged or register operands, decode interleaving, workgroup split-K, last-arrival bypass, cache phases |
| Pipeline | `pipeline.py` | Prefetch, scale reuse, fragment layouts, lower or upper wave ownership |

Legacy checkpoint order and incomplete scale groups retain the existing compatibility
kernel. These inputs cannot assume a split-nibble K32 layout. The small-row path
uses WMMA. The previous packed-dot prototype had mixed results across weight
reuse regimes. No packed-dot path is enabled here.

## Measurements on Radeon 8060S, 40 CUs, WGP mode, FlyDSL 0.5.5

For the consolidation alone, all 358 comparisons against the V87 worktree
produced identical code objects and bitwise-identical BF16 outputs on synthetic
inputs. The comparisons cover 88 default rows, 262 frozen V69 plans and eight
V87 plans. Some shapes occur in multiple suites. On 14 independently timed plans
the geometric mean latency change was +0.14% hot and +0.09% rotating.
Every paired median was within 1%. The audit after tuning reproduced all outputs
bitwise. Only the two intentionally retuned default rows changed binaries.

The additional search measured 59 schedules across five attention-output sizes.
The training layers were 3, 7, 11 and 15. Finalists were verified on layers
35, 39, 43 and 47. The public default comparison used 32 paired timing blocks
per size with a repeated weight and with four rotating weights. Times below are
median microseconds per GEMM in the confirmation run, N=5120 and K=6144.

| M | Previous hot | New hot | Previous rotating | New rotating |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 83.59 | 58.96 | 83.83 | 71.62 |
| 32 | 90.00 | 80.71 | 90.11 | 80.81 |

M=16 uses three hot stages per eight K32 stages. M=32 uses one per four.
The existing M=32 transfer interval covers M=17 through 31. Every transferred
size improved in both runs. Across all 17 affected sizes the confirmation run
reduced geometric mean latency by 13.72% hot and 12.52% rotating.

ROCprofv3 at M=16 reported 104 VGPRs, 10 KiB LDS and zero scratch for both
schedules. At M=1024 the old and candidate schedules both used 192 VGPRs,
30 KiB LDS and zero scratch. Changing traversal and cache modifiers produced a
training win that disappeared on held-out layers. The 512, 1024 and 2048
defaults remain unchanged. These are kernel measurements. No new end-to-end
serving or full roofline sweep was performed.

## Validation

Run the focused tests with FlyDSL and ROCm available on gfx1151.

```sh
GPU_ENABLE_WGP_MODE=1 FLYDSL_GPU_ARCH=gfx1151 AITER_TRITON_ONLY=1 \
  python -m pytest -q op_tests/flydsl_tests/test_flydsl_gemm_mxfp4_w4a16.py
```

The pruned search in the tuner in `op_tests/tuners/tune_mxfp4_w4a16.py` adds
cache-phase fractions and paired traversal/cache candidates when the axes
are unconstrained. Benchmark both weight reuse regimes before updating a row,
including every off-grid size that inherits the new row.

## Lessons from earlier exploration

- Keep the measured table as the default. Removing the rows while retaining
  the old heuristic raised geometric mean latency by 38% on 88 exact shapes
  and 34% on 54 off-grid shapes. Cache the experimental selector's result
  before graph capture. Its first call includes compilation and measurement.
- Choose schedules using output tile count, K depth and the working set.
  For narrow outputs, try local split-K when the grid cannot fill the GPU.
  For wide prefill, test prefetch and scale reuse. A fixed M threshold misses
  both cases. Keep small final tiles legal when M is not aligned.
- Time a repeated weight and multiple rotating weights. Cache-sensitive tiny
  batches can pick opposite winners. For weights that fit once in the 32 MiB
  cache but exceed it across four buffers, check latency in both regimes
  before changing cache hints. Recheck transfer intervals on independent layers.
- Decoding once into BF16 scratch and calling dense GEMM took 1.79–3.63 times
  fused latency on six of seven narrow prefill shapes. The remaining shape,
  (4096, 211, 3968), improved only with warm weights. Include both launches
  and scratch usage when revisiting this approach.
- Separate the compute references. On the historical 262-shape sweep the
  compute-limited median reached 66.9% hot and 67.9% rotating against a
  52.51 TFLOP/s WMMA control. The 33.90 TFLOP/s dense torch.mm control used
  in the NVFP4 study gives a different percentage for the same kernel.
  The 85% WMMA target remains open. Profile the compute pipeline before
  introducing more kernel families.
