# aiter: experimental and untested work (saved 2026-12-14)

Nothing here was tested end to end unless the note says so. It is saved because the dev machine goes away.

Branch base: `00e2e4fd3`, the aiter used for the 12/14 c16/c48 runs (`omuhamma/k31-integ-1210b` + the two A2 external-record commits).

## 1. Uncommitted changes, one patch per worktree (`experimental/uncommitted/`)

Restore one: `git checkout <base> && git apply experimental/uncommitted/<name>.patch`. Every base commit is reachable from this branch (see section 2) or already on GitHub.

| Patch | What | Base commit | Files |
|---|---|---|---:|
| `aiter-a4w4-1210.patch` | 12/10 a4w4 MoE path + gemm2_half_m | `02e3fd103e` 2026-12-10 gfx1250 AR + AttnRes: no VGPR spills past 4 GPUs | 5 |
| `aiter-dcp-1212b.patch` | 12/12 dcp agent: sparse MLA DCP pieces, prefill top-k, mxfp8 quant | `02e3fd103e` 2026-12-10 gfx1250 AR + AttnRes: no VGPR spills past 4 GPUs | 8 |
| `aiter-dcp4fix-integ.patch` | identical copy of aiter-p5-dcp4fix | `02e3fd103e` 2026-12-10 gfx1250 AR + AttnRes: no VGPR spills past 4 GPUs | 4 |
| `aiter-idle-1212b.patch` | 12/12 idle agent host fixes: cache Gluon GEMM layouts, AttnRes device props, direct launch | `02e3fd103e` 2026-12-10 gfx1250 AR + AttnRes: no VGPR spills past 4 GPUs | 4 |
| `aiter-idle-a2.patch` | 12/12 idle agent fixes on the A2 tree (+ new direct_launch.py) | `cfd55850a5` 2026-12-11 gfx1250 KDA replay: optional external (a, k, err) record buf | 8 |
| `aiter-idle-a2d.patch` | 12/12 idle agent: direct-launch test variant on the A2 tree | `cfd55850a5` 2026-12-11 gfx1250 KDA replay: optional external (a, k, err) record buf | 5 |
| `aiter-idx-1212b.patch` | 12/12 idx agent: AttnRes configs for T <= 4095 + top-k junk-slot change | `02e3fd103e` 2026-12-10 gfx1250 AR + AttnRes: no VGPR spills past 4 GPUs | 6 |
| `aiter-p1-gemm.patch` | 12/11 p1: GEMM + causal_conv1d prefill changes | `02e3fd103e` 2026-12-10 gfx1250 AR + AttnRes: no VGPR spills past 4 GPUs | 5 |
| `aiter-p2-ares.patch` | 12/11 p2: AttnRes NUM_BLOCKS 5/6/7 | `02e3fd103e` 2026-12-10 gfx1250 AR + AttnRes: no VGPR spills past 4 GPUs | 3 |
| `aiter-p2-dcp.patch` | 12/11 p2: DCP q pack reads q_pe in place | `02e3fd103e` 2026-12-10 gfx1250 AR + AttnRes: no VGPR spills past 4 GPUs | 3 |
| `aiter-p4-moe-small-1211.patch` | 12/11 p4: situ_and_mul + AttnRes small-M changes | `02e3fd103e` 2026-12-10 gfx1250 AR + AttnRes: no VGPR spills past 4 GPUs | 6 |
| `aiter-p5-dcp4fix.patch` | 12/11 p5: DCP4 sparse MLA changes | `02e3fd103e` 2026-12-10 gfx1250 AR + AttnRes: no VGPR spills past 4 GPUs | 4 |
| `aiter-p8-tune-1211.patch` | 12/11 p8: router GEMM + MoE a8w4 config tune | `02e3fd103e` 2026-12-10 gfx1250 AR + AttnRes: no VGPR spills past 4 GPUs | 2 |
| `aiter-p8-tunerig.patch` | 12/11 GEMM tuner rig (tuner tool changes + installed configs) | `1f181d84ae` 2026-12-04 [Triton/Gluon] GEMM tuner from ROCm/aiter #9044 + #7041 (Bos | 22 |
| `aiter-replay.patch` | 11/29 gfx950 KDA replay: MoE tuned CSV edits | `1b9a0d48a9` 2026-11-29 [Triton/Gluon] gfx950 KDA cache_state_updates: the chunked r | 3 |
| `aiter-tune-1212b.patch` | 12/12 tune agent: configs for 10 prefill GEMM shapes + MoE a8w4 tweak | `02e3fd103e` 2026-12-10 gfx1250 AR + AttnRes: no VGPR spills past 4 GPUs | 12 |
| `aiter-tune-rig-1212b.patch` | GEMM tuner rig used 12/13 (tuner tool changes + configs it installed; the M=2048/4096 winners are in PR #7189) | `1f181d84ae` 2026-12-04 [Triton/Gluon] GEMM tuner from ROCm/aiter #9044 + #7041 (Bos | 26 |
| `aiter_tune.patch` | 12/04 GEMM tuner rig (tuner tool changes + installed configs) | `1f181d84ae` 2026-12-04 [Triton/Gluon] GEMM tuner from ROCm/aiter #9044 + #7041 (Bos | 21 |
| `chk_topk_p1.patch` | 11/25 DSA prefill top-k classify variant (scratch) | `3421247af5` 2026-11-25 [Triton/Gluon] gfx1250 DSA prefill top-k: span refine, deepe | 6 |
| `chk_topk_p2.patch` | 11/25 DSA prefill top-k variant (scratch) | `3421247af5` 2026-11-25 [Triton/Gluon] gfx1250 DSA prefill top-k: span refine, deepe | 5 |
| `gpu1_logits_p1955.patch` | 11/24 fp8_mqa_logits experiment (scratch) | `bf74b62e76` 2026-11-24 fp8_mqa_logits gfx1250: head sum on the matrix core, pipelin | 4 |
| `gpu1_logits_r4.patch` | 11/24 fp8_mqa_logits experiment r4 (scratch) | `bf74b62e76` 2026-11-24 fp8_mqa_logits gfx1250: head sum on the matrix core, pipelin | 5 |
| `gpu2_a8w8.patch` | 11/26 a8w8 k9p GEMM experiment (scratch) | `522545d15f` 2026-11-26 gfx1250 PTPC a8w8: k9p persistent 1-wave/SIMD kernel (experi | 6 |
| `gpu3_flydsl.patch` | 11/25 FlyDSL grouped MoE experiment (scratch) | `76f19a0453` 2026-11-25 [Triton/Gluon] gemm_a16w32: configs that fit the LDS on Trit | 4 |
| `moe_work_fp4_indexer_aiter.patch` | 12/07 MXFP4 MQA logits work in progress | `4b8e419028` 2026-12-07 [Triton/Gluon] [gfx1250] MXFP4 MQA logits (prefill and paged | 4 |
| `p3_aiter.patch` | 12/11 p3: sparse MLA late gather, MoE XG1 tail, routing qpt table | `02e3fd103e` 2026-12-10 gfx1250 AR + AttnRes: no VGPR spills past 4 GPUs | 7 |
| `pr8043.patch` | flash-kda-950 test edit | `27b89478cc` 2026-11-30 FlashKDA gfx950 K2: use shared_memory_descriptor.reinterpret | 1 |


### 1b. Patches added in a second pass (standalone clones outside the main repos)

| Patch | What | Base commit | Files |
|---|---|---|---:|
| `moe_work_aiter_g1.patch` | 11/28 MoE a8w4 experiment clone g1 (a8w4 GEMM, activations, quant_moe, tuned fmoe CSVs) | `4bab55b95` 2026-11-28 | 7 |
| `moe_work_aiter_g1_clean.patch` | 11/28 MoE a8w4 clone g1, cleaned variant | `4bab55b95` 2026-11-28 | 7 |
| `moe_work_aiter_g2.patch` | 11/28 MoE a8w4 clone g2 (adds reduce changes) | `4bab55b95` 2026-11-28 | 7 |
| `moe_work_aiter_route.patch` | 11/28 MoE a8w4 routing clone | `4bab55b95` 2026-11-28 | 6 |
| `kwork_gpu3_flydsl_scratch_wt_exp.patch` | 11/25 FlyDSL grouped MXFP4 MoE scratch | `76f19a045` 2026-11-25 | 3 |

Do not enable the 12/11 GEMM XCD remap: it faulted GPU 3.

## 2. Local-only commits kept in this branch history

The first commit on this branch is a merge with the `ours` strategy: it changes no files, it only makes these local branches reachable so their commits are on GitHub.

| Local branch | Tip | Last commit |
|---|---|---|
| `attnres-eager` | `36e3f437b` | 2026-11-29 [Triton/Gluon] AttnRes: optional caller output buffers |
| `k31-integ` | `e96f92a52` | 2026-12-03 Merge omuhamma-moe (graph-safe MoE, local) into k31-integ |
| `k31-integ-nosplit` | `06b366529` | 2026-12-03 k31-integ test: SPLIT_TAIL off in gfx1250 a16w16 / a8w8_ptpc configs (accuracy b |
| `kda-gfx950-replay` | `1b9a0d48a` | 2026-11-29 [Triton/Gluon] gfx950 KDA cache_state_updates: the chunked record layout |
| `omuhamma-moe` | `cffa8b911` | 2026-12-03 [Triton/Gluon] gfx1250 MoE a8w4: CUDA-graph-safe chain, SiTU decode kernel, moe_ |
| `omuhamma/a4w4-eval-1210` | `02e3fd103` | 2026-12-10 gfx1250 AR + AttnRes: no VGPR spills past 4 GPUs |
| `omuhamma/ar-gfx1250-opt` | `02e3fd103` | 2026-12-10 gfx1250 AR + AttnRes: no VGPR spills past 4 GPUs |
| `omuhamma/dcp-1212b` | `02e3fd103` | 2026-12-10 gfx1250 AR + AttnRes: no VGPR spills past 4 GPUs |
| `omuhamma/dcp4fix-integ-1211` | `02e3fd103` | 2026-12-10 gfx1250 AR + AttnRes: no VGPR spills past 4 GPUs |
| `omuhamma/gfx1250-ar-attnres` | `951f8cc9e` | 2026-12-08 gfx1250 AR + AttnRes: reject packs_per_thread other than 0, 1 or 2 |
| `omuhamma/gfx1250-draft-attn` | `29e15aaf7` | 2026-12-08 test_swa_split_attention: formatting |
| `omuhamma/gfx1250-gluon-moe-perf` | `217a633a9` | 2026-12-08 [Triton/Gluon] [gfx1250] MoE routing_sigmoid: 16 warps x 16 rows for 1025..2048  |
| `omuhamma/gfx1250-mxfp4-logits-topk-fused` | `4d529f403` | 2026-12-07 [Triton/Gluon] [gfx1250] mxfp4_paged_mqa_logits: next_n 3-4 back to one row a wa |
| `omuhamma/gfx1250-mxfp4-mqa-logits` | `4b8e41902` | 2026-12-07 [Triton/Gluon] [gfx1250] MXFP4 MQA logits (prefill and paged decode) for the Kim |
| `omuhamma/gfx1250-mxfp4-mqa-logits-perf` | `4d529f403` | 2026-12-07 [Triton/Gluon] [gfx1250] mxfp4_paged_mqa_logits: next_n 3-4 back to one row a wa |
| `omuhamma/gfx1250-topk-decode` | `dc3b1bc46` | 2026-12-08 [Triton/Gluon] [gfx1250] Decode top-k: more than 256 rows go to radix only from  |
| `omuhamma/idle-1212b-layout-cache` | `02e3fd103` | 2026-12-10 gfx1250 AR + AttnRes: no VGPR spills past 4 GPUs |
| `omuhamma/idle-a2-direct-test` | `cfd55850a` | 2026-12-11 gfx1250 KDA replay: optional external (a, k, err) record buffer |
| `omuhamma/idle-a2-layout-cache` | `cfd55850a` | 2026-12-11 gfx1250 KDA replay: optional external (a, k, err) record buffer |
| `omuhamma/idx-1212b` | `02e3fd103` | 2026-12-10 gfx1250 AR + AttnRes: no VGPR spills past 4 GPUs |
| `omuhamma/k31-gemm-retune` | `1f181d84a` | 2026-12-04 [Triton/Gluon] GEMM tuner from ROCm/aiter #9044 + #7041 (Boss2002n) |
| `omuhamma/k31-idx-fusion-1210` | `adc8713c3` | 2026-12-10 gfx1250 MXFP4 paged MQA logits: optional fused key insert (KEYS, default off; WI |
| `omuhamma/k31-integ-1207` | `2b0cde95e` | 2026-12-07 Merge omuhamma/gfx1250-mxfp4-mqa-logits-perf (4d529f403) into k31-integ-1207 |
| `omuhamma/k31-integ-1208` | `f3312d6b5` | 2026-12-08 Merge omuhamma/gfx1250-gluon-moe-perf (217a633a9) into k31-integ-1208 |
| `omuhamma/k31-integ-1209` | `33f6e6d71` | 2026-12-08 [Config] gfx1250 gemm_a16w16: Kimi-K3.1 decode retune, M <= 128 |
| `omuhamma/k31-integ-1210` | `c562af994` | 2026-12-09 [Config] gfx1250 gemm_a16w16: PR #7189 retune + local small-M buckets |
| `omuhamma/k31-integ-1210b` | `02e3fd103` | 2026-12-10 gfx1250 AR + AttnRes: no VGPR spills past 4 GPUs |
| `omuhamma/k31-interactivity` | `5a4739b2f` | 2026-12-07 [Triton/Gluon] [gfx1250] gemm_a16w16: optional add_residual epilogue (Y += X @ W |
| `omuhamma/k31-latent-upproj-gluon` | `1ab4d6847` | 2026-12-09 [Config] gfx1250 gemm_a16w16 N=1792 K=3584: retune M <= 8, 16, 128, 256 with add |
| `omuhamma/k31-routing-1210` | `cd2d2027e` | 2026-12-10 gfx1250 decode routing: DPP expert scan and smaller rare-row code, bit-exact |
| `omuhamma/kda-core-1210` | `cecea827c` | 2026-12-10 gfx1250 KDA decode: keep the 6-slot verify looped (unrolled body misses the cold |
| `omuhamma/kda-decode-roofline` | `551ebc164` | 2026-12-08 kda decode: loop the token body for more than 4 slots |
| `omuhamma/kda-external-records` | `00e2e4fd3` | 2026-12-14 gfx1250 KDA replay: external records require pad_slot_guard |
| `omuhamma/kda-packed-records` | `1ec392341` | 2026-12-10 gfx1250 KDA replay: optional packed (a, k, err) records in one slot |
| `omuhamma/p1-gemm-1211` | `02e3fd103` | 2026-12-10 gfx1250 AR + AttnRes: no VGPR spills past 4 GPUs |
| `omuhamma/p2-ares-1211` | `02e3fd103` | 2026-12-10 gfx1250 AR + AttnRes: no VGPR spills past 4 GPUs |
| `omuhamma/p2-dcp-qpack-1211` | `02e3fd103` | 2026-12-10 gfx1250 AR + AttnRes: no VGPR spills past 4 GPUs |
| `omuhamma/p3-prefill-attn-1211` | `02e3fd103` | 2026-12-10 gfx1250 AR + AttnRes: no VGPR spills past 4 GPUs |
| `omuhamma/p5-dcp4fix-1211` | `02e3fd103` | 2026-12-10 gfx1250 AR + AttnRes: no VGPR spills past 4 GPUs |
| `omuhamma/p8-router-tune-1211` | `02e3fd103` | 2026-12-10 gfx1250 AR + AttnRes: no VGPR spills past 4 GPUs |
| `omuhamma/routing-decode-1209` | `9416e3c5c` | 2026-12-09 [Triton/Gluon] [gfx1250] MoE a8w4: routing quantizes up to 2048 tokens, decode r |
| `omuhamma/routing-flydsl` | `151764c36` | 2026-12-09 [FlyDSL] [gfx1250] MoE routing: one-launch decode routing kernel up to 16 rows |
| `omuhamma/sparse-mla-decode-r3` | `26b28f2b6` | 2026-12-09 [Triton/Gluon] [gfx1250] K3 sparse MLA decode: optional bf16 split partials (off |
| `omuhamma/topk-decode-1209` | `ba693ae6d` | 2026-12-09 [Triton/Gluon] [gfx1250] Decode top-k: two small launches (split filter, one-blo |
| `omuhamma/topk-decode-1210` | `d0abc72a0` | 2026-12-10 gfx1250 decode top-k: resolve the sample threshold to an exact key on crowded bi |
| `omuhamma/topk-decode-flydsl` | `56c991ed2` | 2026-12-09 [FlyDSL] [gfx1250] Decode top-k: FlyDSL select for rows past 32K (after the spli |
| `omuhamma/topk-sampled-gfx1250` | `574051d26` | 2026-12-10 topk sampled: build and serve on gfx1250 (wave32) |
| `omuhamma/tune-1212b` | `02e3fd103` | 2026-12-10 gfx1250 AR + AttnRes: no VGPR spills past 4 GPUs |
| `p4-k1-1211` | `02e3fd103` | 2026-12-10 gfx1250 AR + AttnRes: no VGPR spills past 4 GPUs |
| `p4-moe-small-1211` | `02e3fd103` | 2026-12-10 gfx1250 AR + AttnRes: no VGPR spills past 4 GPUs |
| `pr7028` | `de1cbe9b5` | 2026-11-20 Merge branch 'main' into omuhamma/kda-prefill-conv1d |
| `pr8344` | `cae6e00a0` | 2026-11-20 FlashKDA tests: checkpoint refusal checked on the Triton route on every arch; ru |
| `sparse-mla-shared-scale` | `6af7c4ad8` | 2026-11-29 [Triton/Gluon] gfx1250 K3 sparse MLA: experimental shared KV scale (576-value re |
| `work/gpu3_sparse_mla_1209` | `b11a1d3e8` | 2026-12-09 [Triton/Gluon] [gfx1250] K3 sparse MLA reduce + v-up + gate: fuse only where it  |
| `4bab55b95e501078eafae204312b9c308b9e5ea9` | `4bab55b95` | 2026-11-28 FlashKDA: plan an empty varlen sequence as one zero-chunk segment |
| `1f181d84aeb620d2aefff78557c399a0d3983a8c` | `1f181d84a` | 2026-12-04 [Triton/Gluon] GEMM tuner from ROCm/aiter #9044 + #7041 (Boss2002n) |
| `1f181d84aeb620d2aefff78557c399a0d3983a8c` | `1f181d84a` | 2026-12-04 [Triton/Gluon] GEMM tuner from ROCm/aiter #9044 + #7041 (Boss2002n) |
| `c562af994e4dccdf01647f17d6ec8e6f605ef3cd` | `c562af994` | 2026-12-09 [Config] gfx1250 gemm_a16w16: PR #7189 retune + local small-M buckets |
| `22c003af945468819c4aa25da27f8edfa45a1f2a` | `22c003af9` | 2026-12-07 Merge commit '4d529f403' into HEAD |
| `4b8e419028415e19013cc80552a96112b9cb1302` | `4b8e41902` | 2026-12-07 [Triton/Gluon] [gfx1250] MXFP4 MQA logits (prefill and paged decode) for the Kim |
| `aiter_base:omuhamma/flash-kda-950` | `27b89478c` | 2026-11-30 FlashKDA gfx950 K2: use shared_memory_descriptor.reinterpret |
| `aiter_base:omuhamma/gfx1250-kda-decode-k31` | `f0b11cfb5` | 2026-11-27 [Triton/Gluon] gfx1250 KDA decode: K3.1 tuning, slot rows in registers, unaligne |
| `aiter_base:pr9097` | `e8b12bece` | 2026-12-02 [Triton/Gluon] FlashKDA: allow the pinned table upload inside a CUDA graph captu |
| `aiter_base:work/gpu0_sparse_mla` | `e6b9b8973` | 2026-11-27 [Triton/Gluon] K3 sparse MLA tests: keep only the necessary cases |
| `aiter_base:work/gpu1_logits` | `0c3f1b2ac` | 2026-11-27 fp8_mqa_logits gfx1250: wider stores, early K loads, big tiles, host hints |
| `aiter_base:work/gpu1_sparse_mla_fuse` | `88f46c956` | 2026-12-08 [Triton/Gluon] [gfx1250] K3 sparse MLA decode: 16-head workgroups for 9-32 and 9 |
| `aiter_base:work/gpu2_topk` | `95edf7eff` | 2026-11-27 [Triton/Gluon] gfx1250 DSA prefill top-k: classify variant, routing, pure Gluon |

## 3. Old commits saved as patch series (`experimental/unpushed_commits/`)

These four detached worktrees (11/24-11/27 GPU scratch) live in a partial clone whose objects could not be packed, so their commits are saved with `git format-patch`. Restore with `git am` on top of the listed base.

| Series | Base | Commits |
|---|---|---:|
| `gpu1_logits_r2/` | `88f8a5538` (2026-11-18 main) | 9 |
| `gpu1_logits_vf/` | `88f8a5538` (2026-11-18 main) | 9 |
| `gpu1_logits_wip/` | `88f8a5538` (2026-11-18 main) | 12 |
| `gpu3_r2/` | `76f19a045` (2026-11-25) | 4 |

## 4. Not saved

- `kwork/chk_mla_pr`, `kwork/chk_mla_prev`, `kwork/gpu1_upproj_ref`: comparison checkouts whose git metadata is gone, so their state could not be read.
- Monokernel work (`moe_work/mono_1214`, `vllm-mono-*-1214`): left out on purpose.
