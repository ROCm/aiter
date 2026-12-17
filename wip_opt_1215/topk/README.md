# WIP: gfx1250 Gluon Top-K (Prefill + Decode) Optimization (Dec 15, 2026)

Base commit: `a9d4cea19` (`origin/omuhamma/gfx1250-dsa-prefill-topk`, PR #8069).
Paused mid-tuning before machine migration; open PR branch untouched.

## Baseline Audit (MI455X, 256 CUs, 320 KB LDS/CU, HBM=17 TB/s)
- Prefill baseline (`bench_out/base_cold.json`): 18 SGPR spills (prefill) / 62 SGPR spills (decode mode); 11-54% of 17 TB/s (`6892x93.5K`: `298.2 us` / `8.52 TB/s`; `1149x93.5K`: `82.6 us` / `5.28 TB/s`; `6781x16K`: `88.2 us` / `4.63 TB/s`; `4096x4K`: `34.7 us` / `1.93 TB/s`).
- Decode baseline: 7/15/17 SGPR spills, 5-21% of 17 TB/s (`8x317K`: `20.3 us`; `48x79.4K`: `23.0 us`; `96x317K`: `122.9-254.6 us` due to `> 64 rows` C++ one-block radix fallback cliff).

## Progress Before Pause
- Cut prefill SGPR spills from **18/62 down to 0-2** (`c504_s1k`: 76-80 VGPRs, 96 SGPRs, **0 VGPR / 0 SGPR spills**).
- `proto_prefill_v7.py` wins on key shapes:
  - `pf_c48_sub_1149x93.5k`: `82.6 -> 65.4 us` (`-20.8%`, `5.28 -> 6.67 TB/s`)
  - `pf_c48_6892x93.5k`: `298.2 -> 285.3 us` (min `264.6 us`, `8.90 TB/s`)
  - `pf_4096x4k`: `34.7 -> 19.4 us` (`1.79x`)
- `proto_prefill_v8.py` (NBIN=256 BPT=1, coalesced emit, `CAPW=1016` for `>16K`) was written and mid-run when paused to resolve mid-size (`32K`) dispatch regressions.
- `topk_decode.py` optimization (specifically removing the `> 64 rows` radix cliff for `M=65..512` and tightening split-filter + select for `M=1..64`) has NOT been started yet.

## Next Steps on New Machine
1. Finish benchmarking `proto_prefill_v8.py` and tune `(M, ctx)` dispatch thresholds so every shape in `bench_suite.py` beats or ties baseline with 0 regressions.
2. Optimize `topk_decode.py` in Gluon (extend fast Gluon path to `M=1..512`, eliminate 7/15/17 SGPR spills, keep bit-exact parity with `top_k_per_row_decode(stable=True, values=...)`).
3. Wire into `aiter/ops/triton/_gluon_kernels/gfx1250/topk/{topk_prefill,topk_decode}.py`, run `test_topk_decode_gluon.py` + adversarial tie/edge-case tests, `black` + `ruff`, then land cleanly on `omuhamma/gfx1250-dsa-prefill-topk` (PR #8069).
