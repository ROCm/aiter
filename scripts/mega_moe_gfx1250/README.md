# DeepSeek V4.1 Flash routed MegaMoE on gfx1250

This opt-in recipe targets four gfx1250 GPUs with 256 CUs each. Each rank
serves 128 physical expert slots. The input has hidden size 5120, intermediate
size 2304, six routes per token, MXFP4 activations and weights, FP4 dispatch
and BF16 combine. The benchmark replays routes that have already been placed.
It does not perform expert placement or run the local FP8 shared FFN.

| Tokens per rank | EP4 receive bound | CSV bucket | S1F | GEMM2 waves | GEMM2 cluster |
|---:|---:|---:|---|---|---|
| 6144 | 24576 | 32768 | M256, 4 buffers | 4 × 2, 3 buffers | 1 × 4 |
| 16384 | 65536 | 65536 | M256, 4 buffers | 4 × 2, 3 buffers | 1 × 2 |

The grouped lookup key uses the padded receive bound, `expert=128`,
`topk=-1` and `ep_fused=1`. The `-1` is the grouped-kernel lookup sentinel.
The benchmark takes `-e 512 -k 6`. The table lives outside the default config
search path. Source it only for the EP4 workload above. AITER's usual token
bucketing, including fallback to the largest compatible row on overflow,
still applies. Start a fresh process when switching recipes.

## Run one size

Use Bash at the repository root with the FlyDSL version in `requirements.txt`
and a working MoRI CCO installation. Start each size in its own process.
The subshell confines the settings to the benchmark.

```bash
(
  set -eu
  source scripts/mega_moe_gfx1250/enable.sh
  export HIP_VISIBLE_DEVICES=0,1,2,3 OMP_NUM_THREADS=4
  export FLYDSL_GPU_ARCH=gfx1250 MORI_GPU_ARCHS=gfx1250
  export MORI_SHMEM_HEAP_SIZE=17179869184 AITER_MEGA_QUANT_FUSE=128
  export AITER_FLYDSL_AOT_WARM_UP=0 AITER_FLYDSL_AOT_RUNTIME_BUILD=0
  export PYTHONPATH="$PWD:${PYTHONPATH:-}"
  tpr=6144  # or 16384
  route=(--routing zipf --zipf_s 0.87)
  if [[ -n "${ROUTING_DIR:-}" ]]; then
    route=(--routing_dir "$ROUTING_DIR")
  fi
  torchrun --standalone --nproc_per_node=4 op_tests/multigpu_tests/bench_mega_moe.py \
    -q a4w4_mxfp4 -tpr "$tpr" -hd 5120 -id 2304 -e 512 -k 6 --layers 1 \
    --stage1_fused true --stage2_fused true --dispatch_wire fp4 --combine_quant none \
    --iod_placement off --swiglu_limit 10 "${route[@]}" --seed 4 \
    --warmup 30 --iters 201 --profile_table 1 --prof_replays 48 --acc_verify 1
)
```

Synthetic Zipf routing is a smoke workload. For a matched replay, point
`ROUTING_DIR` to the same four `rank<N>.pt` files on both revisions. Each
file contains `ids` and `weights` tensors of shape `[1, tpr, 6]`. Use global
physical IDs in `[0, 512)`. A recorded distribution can change both rank
imbalance and the fraction of remote stores.

## Verify dispatch and compare

Check `MEGA-CHECK` for a pass across all four ranks and `events_complete`
in the profile summary. The optimized kernel table should include
`tdm_compact_plan_*_mclear`, `s1f_stage1_*_w2x2_b4_K5120_e128` and
`mxfp4_tdm_fp4_apre_*_w4x2_b3_K2304_e128_cluster1x{4,2}` with
`_localmarker_w47_band2048x16`. GEMM2 includes the peer stores.
The combine synchronization and reduction run separately.

The benchmark uses the classic HIP graph path for named per-kernel timings
and the default path for wall-clock timings. Compare each metric against the
same metric in the other run. `per_layer_us` is the mean of rank medians.
`moe_per_layer_us` subtracts the separately measured RMSNorm and residual
graph. Summing profiled kernels need not reproduce either measurement.

For an E128 four-wave control on a checkout without E128 rows, copy the two
CSV rows and set `m_warp2=2`, `num_buffer_stage2=4`, `cluster_n2=4`.
Set `waves_per_tensor_tdm2=2` for bucket 32768 and `1` for bucket 65536.
In the control subshell replace the `source` command with the following.

```bash
export AITER_CONFIG_GROUPED_FMOE=/path/to/four_wave_control.csv
export AITER_MEGAKERNEL=0 AITER_MEGA_S1F=1 AITER_S1F_MAX_RECV=0
export AITER_MOE_LOC=0 AITER_MEGA_PLAN_PREFETCH=0 MEGA_DISPATCH_WIRE=fp4
export AITER_FLYDSL_PERSISTENT_WORKERS1=256 AITER_FLYDSL_PERSISTENT_WORKERS2=256
export AITER_S1F_M256_NUM_BUFFERS=3 AITER_FLYDSL_A2_PRESHUFFLE=0
export AITER_EP_GEMM2_OVERLAP=0 AITER_EP_GEMM2_MIX=0
```

## Synchronization

Waves 0–3 load operands and waves 4–7 issue the previous tile's scatter
stores. All eight waves compute. Input slots 0 and 1 are disjoint from C.
Before slot 2 can overwrite the overlapping 16 KiB, each issuing wave must
observe its own local generation marker. The inline quantizing compact plan
clears the markers on every replay. A prefetched plan lacks that clear and
keeps the conventional scatter path. The marker only protects source LDS.
The worker drains outstanding stores before the separate combine step.
