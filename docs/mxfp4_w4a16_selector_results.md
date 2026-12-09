# gfx1151 MXFP4 W4A16 selector validation

The first frozen selector tested nine new token counts for each of six TP=1 projections of `amd/Qwen3.8-27B-Quark-AWQ-MXFP4`. It delivered 1.339× geometric-mean speedup over the old heuristic and came within 5% of the fastest tested schedule on 53/54 cases. The largest gap was GDN BA at M=1301, which took 62.30 µs against 55.22 µs.

A second calibration changed only GDN BA for 1024 < M < 2048. At M=1301 the revised launcher measured **54.14 µs**. On **nine additional, previously unseen BA sizes** the median gap was **0.00%** and the largest was **0.00%**. For the original 54 shape pairs, 53 select the same configs as in the first holdout and the corrected case was retimed. With that correction, the geometric-mean speedup is **1.342×**, the median gap is **0.00%**, the 95th percentile is **1.87%**, and the largest gap is **3.56%** (out at M=657). All timings use a 40-CU gfx1151.

| Projection | N × K | Speedup over heuristic | Median gap to fastest timed | Worst gap |
|---|---|---:|---:|---:|
| gate/up | 34816 × 5120 | 1.200× | 0.00% | 1.05% |
| down | 5120 × 17408 | 1.243× | 0.00% | 2.85% |
| QKVZ | 16384 × 5120 | 1.225× | 0.00% | 0.79% |
| BA | 96 × 5120 | 2.275× | 0.00% | 0.00% |
| QKV | 14336 × 5120 | 1.180× | 0.00% | 0.00% |
| out | 5120 × 6144 | 1.194× | 0.00% | 3.56% |

## Selection

1. An exact shape uses its measured row. This covers 88 stored configs, including the 78 power-of-two rows in the cumulative kernel audit.
2. For other M up to 8191 at the six production N/K pairs, binary search retrieves a calibrated interval and the M of its source config. A zero source uses the device heuristic. The transferred config runs through the same legality checks as an explicit launch. A shape-specific decoder or reduction can fall back to its portable variant.
3. Other N/K pairs, CU counts and larger unmeasured M use the existing device heuristic. Two additional synthetic shapes at M=83 took 61.06 µs for N=3072, K=2048 and 42.19 µs for N=768, K=3072.

The first calibration measured nearby schedules across the doubling intervals. A wider sweep measured distinct saved schedules at 25 sizes per projection, with 34 additional sizes for the narrow GDN BA projection. For each portable config, the offline fit scaled nearby measured times by the number of M tiles and weighted nearby M and tile counts more heavily. For BA between 1024 and 2048, 32 additional training sizes compared schedules within the same M tile count. Nine further blind sizes checked that change. The runtime table stores the resulting contiguous intervals. Selection adds no on-device tuning.

## Measurements

The first holdout used M=11, 41, 89, 157, 311, 657, 1301, 2703 and 5503. Packed checkpoint weights came from layer 0 for MLP and GDN, and layer 3 for full attention. Each arm passed eager and graph comparisons to a blockwise FP32 reference rounded to BF16. ROCm events measured three graph replays in each of eight rotating, alternating-order blocks. The targeted BA validation used 12 blocks of six replays at each of the nine additional sizes and the M=1301 confirmation. Reported times are medians in microseconds. Weight repacking, activation quantization and Python dispatch are outside the timed region.

The comparison includes the previous heuristic and distinct legal transfers from the projection table. For M above 1024, challenger source rows start at 128. The fastest timed arm is a lower latency observed in this finite comparison. Exhaustive per-shape optimality and off-grid roofline percentages were not measured.

[All 63 shape results](assets/mxfp4_w4a16/offgrid-selector-holdout.csv) · [Exact-grid replay](assets/mxfp4_w4a16/offgrid-selector-exact-replay.csv) · [Per-arm samples and fit](assets/mxfp4_w4a16/offgrid-selector-evidence.zip).

To repeat the holdout with the checkpoint on a 40-CU gfx1151 device, run from the repository root in the ROCm/FlyDSL environment.

```sh
AITER_TRITON_ONLY=1 GPU_ENABLE_WGP_MODE=1 FLYDSL_GPU_ARCH=gfx1151 \
python -m op_tests.tuners.bench_qwen38_mxfp4_selector \
  --checkpoint /path/to/model.safetensors --output /tmp/qwen38-holdout \
  --m 11 41 89 157 311 657 1301 2703 5503 --blocks 8 --replays 3
```

## Tuned-grid replay and native profile

Fresh eager and captured launches passed on all 78 original grid shapes. All 80 compiled objects matched the previous winning ELF hashes. The median latency change across the repeated sweep was −0.04%. The largest upward timing difference on identical objects was attention output at M=64, from 121.53 to 129.58 µs on separate runs. All 26 targeted pytest cases passed.

At gate/up M=41, an independent host rocprofv3 replay of the two captured code objects measured median dispatch times of 547.36 µs for the selected schedule and 924.64 µs for the M=32 transfer over eight launches each. Both outputs passed the native reference check. The CSV reports the uninstrumented graph measurement. The evidence archive contains the native traces and raw per-arm timing samples.
