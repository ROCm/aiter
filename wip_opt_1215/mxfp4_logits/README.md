# WIP: gfx1250 MXFP4 MQA Logits Optimization (Dec 15, 2026)

Base commit: `6cfb440e0` (`origin/omuhamma/gfx1250-mxfp4-indexer-logits`).
Paused mid-tuning before machine migration; open PR branch untouched.

## Key Hardware Findings (MI455X / gfx1250, FP4=19.7 PF, HBM=17 TB/s)
- Pure FP4 WMMA bare-metal microbench (`probe_hw_peak*.py`): **18,087 TF (91.8% of 19.7 PF)**.
- Actual MQA logits compute ceiling (`probe_relu_and_f16wmma.py`, `HS_MMA_F32ACC`): because `D_head=128` is one WMMA `K=128` step and every output tile requires ReLU + FP32 head-weight reduction across 32 heads, the bare-metal hardware ceiling is **9,189 TF (46.6% of 19.7 PF)**.

## Best Prototype Numbers Before Pause
- **Prefill (`proto_prefill_v3.py`, 2x2 sub-grouped `BM=4, M_INSTR=32`, 0 spills @ 256 VGPR / 4 waves/SIMD)** — hits **~88% of the 9,189 TF HW ceiling**:
  - `pf_6892_93k_c48`: `698.6 -> 640.2 us` (`-8.4%`, `-1.40 ms/step`, `7,392 -> 8,066 TF`)
  - `pf_1149_93k_c48sub`: `131.2 -> 122.5 us` (`-6.7%`)
  - `pf_3390_16k_c16sub`: `73.0 -> 67.7 us` (`-7.2%`)
  - `pf_3903_128k_c1`: `556.5 -> 513.1 us` (`-7.8%`, `-1.04 ms/step`, `7,977 TF`)
- **Decode (`proto_decode_v2.py` / `proto_decode_v3.py`)**:
  - `dc_96x1_317k`: `168.6 -> 144.9 us` (`-14.0%`, **89.1% of 17 TB/s HBM BW**)
  - `dc_12x8_317k`: `70.5 -> 64.7 us` (`-8.2%`)

## Next Steps on New Machine
1. Finish evaluating `proto_prefill_v3.py` (with unmasked interior fast path) and `proto_decode_v2/v3/v4.py` across the full shape matrix in `bench_mxfp4_logits.py`.
2. Wire winning prefill + paged decode kernels cleanly into `aiter/ops/triton/_gluon_kernels/gfx1250/attention/mxfp4_mqa_logits.py` and `configs/gfx1250*/gluon/attention/mxfp4_mqa_logits/DEFAULT.json` (0 spills, zero regressions, zero fp8_mqa_logits regressions).
3. Run `test_mqa_logits_mxfp4.py` + `test_fp8_mqa_logits.py`, `black` + `ruff`, then cherry-pick/rebase clean commits onto `omuhamma/gfx1250-mxfp4-indexer-logits`.
