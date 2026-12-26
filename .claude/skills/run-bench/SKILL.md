---
name: run-bench
description: Run a model's gfx1250 operator microbench suite (op_tests/bench_gfx1250_combo.py --dsr1, --dsv41, ...) and turn the result into one self-contained report.html with the run command, environment and per-case performance (DSR1 also gets operators, shapes and kernels). Use when asked to benchmark, re-measure or report a model's kernels at its serving shapes, or to compare them across aiter commits or PRs.
argument-hint: <suite> <out_dir> [gpus]
---

# Run bench

One command runs a suite and writes the report:

```bash
cd /app/aiter            # the aiter checkout under test
bash .claude/skills/run-bench/run.sh dsr1  /data/$USER/bench_runs/<tag> 3
bash .claude/skills/run-bench/run.sh dsv41 /data/$USER/bench_runs/<tag> 0,1,2,3
```

`<suite>` is a combo suite flag without the dashes. `[gpus]` becomes
`HIP_VISIBLE_DEVICES`: single-GPU ops run on the first one, `mega_moe` needs four.
On a shared node with `gpu-lock`, put it in front: `gpu-lock bash .../run.sh ...`.

`<out_dir>` ends up with `combo.log` (the suite's JSON tables), `provenance.txt`
(host, suite, aiter commit, ROCm / torch / triton / FlyDSL versions, combo sha256,
exact command), `status.txt` (start, end, exit code) and `report.html`. Rebuild the
report from an existing directory with `python3 .claude/skills/run-bench/report.py <out_dir>`.

Options: `OPS="moe mla_v4_decode"` picks operators, `AITER_BENCH_TOKENS=1,1536`
overrides every sweep, `IMAGE=<tag@digest>` records the image (it is not visible
from inside the container).

To add a model suite, see the `add-bench-suite` skill.

## Before running

1. The GPUs must be idle (`amd-smi monitor -v -u`): other processes skew every number.
2. Record what is under test: the aiter commit and any PR applied on top. A run
   against a different aiter is a different result; keep each in its own `<out_dir>`.
3. After switching aiter commits, clear stale JIT builds (`aiter/jit/*.so`,
   `aiter/jit/build`, `~/.aiter`, `~/.flydsl`, `~/.triton`) and install the FlyDSL
   version `requirements.txt` pins.

## Reading the result

- `status.txt` exit code 0 and the header's failed-case count 0 mean every case
  ran.
- MoE GB/s is the grouped-GEMM UT's own effective-bandwidth model. Report it as
  is; do not patch it here.
- MoE tile configs come from `aiter/configs/tuned_grouped_fmoe.csv` and the
  model configs beside it; note which config the run used.

### dsr1

- MoE runs the plain grouped GEMM (`fused_moe` -> `grouped_moe_gfx1250`). The S1F
  stage-1 fusion (dispatch + GEMM1) exists only inside MegaMoE, so it is not
  measured. Only gemm1 and gemm2 are timed; the activation quant kernel is not.
- MLA decode checks each case against the UT's fp32 reference (`err`). Cases
  above 32M KV tokens (batch x ctx) are skipped by design: they do not fit the UT
  on one GPU.
- Heads are per GPU. DP attention keeps all 128 query heads on every GPU; decode
  reads one latent KV head all of them share, prefill is causal (`is_causal=True`,
  as in ATOM's non-chunked prefill) MHA with 128 KV heads.
- Prefill times the asm kernel and `flash_attn_varlen_func` (the call ATOM
  makes). The UT's FlyDSL candidate is switched off: DSR1 never runs it.

### dsv41

- Shapes are one rank of the V4.1-Flash DEP4 recipe (EP4 + DP attention, 64 heads
  a rank); token counts are per rank.
- The main model's token axis (GEMM M, MoE / Mega MoE tokens a rank, MLA
  decode batch) is decode steps of 1, 8, 16, 32, 64, 96, 112, 128, 256 and 512
  sequences x 6 DSpark rows (capture-ladder points; c2560 on D16 runs at 112,
  672 tokens) plus a lone token, then prefill chunks 4096/8192/16384. topk and
  score_qk_fp4 decode, and the LM heads, take those sequences. MLA decode
  sweeps every KV pool at 8 / 112 / 512 sequences and 4K/16K/64K rows at the
  rest. The prefill-only sweeps (MLA prefill, topk / score_qk_fp4 prefill) keep
  their own tiers.
- `mega_moe` runs only the recipe's S1F+Mega on the fp4 wire (base+Mega, stage 1
  unfused, is disabled for now; with the 1111 image's mori 47df0dad it hangs,
  so it needs mori main). It needs four GPUs. The recipe environment sets no
  `AITER_S1F_MAX_RECV`: aiter main leaves EP4 top-6 uncapped, so every tier runs
  `s1f_stage1_*` as the P and D servers do (a 4096 / 6144 cap sent 4096+ back to
  dispatch + GEMM1). Known gap: `AITER_MOE_LOC=1` (IOD-local expert weights,
  `_loc_` kernels in production) is not on aiter main, so it is set to mirror
  the recipe but has no effect; the rows run without IOD-local weights.
- MLA decode / prefill run bf16 (opus, triton) and v41_fp4 (asm) at 64 heads.
  Decode adds the DSpark draft layers' bf16 opus call: 5 rows a sequence, each
  over its sequence's 128-row window plus the 5 block rows; `batch` is
  sequences x 5. It runs in-process (`pa_sparse_prefill_opus`, ATOM's entry)
  so `run_perftest` rotates input copies; the UT child re-reads cached inputs
  and came out ~30% fast. Production drafts at the DP-max batch padded to the
  capture ladder, so the table sweeps that ladder (ATOM's default: 1..8, then
  every 16 to 512). Seqs a rank = the sequences decoding on it (at most
  concurrency / D DP ranks, capped by max-num-seqs; requests in prefill or KV
  transfer do not count), rounded up the ladder over the DP max: c2560 on D16
  allows 160 a rank, the trace held 93-101 and ran at 112.
- The GEMM ops call the entry points ATOM calls, so the tuned tables pick the
  kernels a server runs: `a8w8_blockscale` is every MXFP8 linear (32x32 e8m0
  weight scales) through the UT's bpreshuffle call, `a8w8_bmm` the attention's
  grouped `wo_a`, `a16w16` the BF16 GEMMs through `tgemm.mm`. The
  `a8w8_blockscale` kernel column also lists the UT's reference kernels
  (hipBLASLt `Cijk_*`, torch elementwise); the aiter kernel is the
  `gemm_a8w8_mx32_*` / `batched_gemm_a8w8_mx32_*` one.
- `a8w8_bmm` times both entries: `fused_quant` (ATOM's, writes the FP8 codes and
  scales `wo_b` reads) and `bf16`. Its `fused_quant err` is the share of codes
  off `quantize_fp8` of the bf16 output by more than e4m3 rounding.
- The two LM heads in `a16w16` run at decode sequences, not tokens: the target
  head at 24 rows a sequence (4 DP ranks x 6 DSpark rows, vocab / 4 columns),
  DSpark's draft head at 5 rows a sequence over the whole vocab.
