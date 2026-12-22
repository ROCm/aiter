# DSV4.1 Flash: GEMM2 EP scatter V2

At 16,384 tokens per rank on four gfx1250 GPUs, V2 reduced GEMM2 latency
by 12.07%. GEMM1 took 41.03 µs longer, so the end-to-end median fell by
only 1.66%. Both runs passed the benchmark's accuracy check.

| Metric | Main (`4b56f50be7`) | V2 (`b21f47299e`) |
| --- | ---: | ---: |
| Fused dispatch + GEMM1 (µs) | 670.70 | 711.73 |
| GEMM2 + EP scatter (µs) | 581.58 | 511.38 |
| End-to-end median (µs) | 1688.26 | 1660.21 |
| GEMM2 remote payload per GPU, each direction (TB/s) | 1.298 | 1.476 |

These are two branch configurations, not an isolated scatter ablation.
Each revision had one successful run with 32 profiling replays and 32 timing
iterations. Kernel times are profiler averages, not end-to-end medians.
With balanced routing, each GPU sends and receives 16,384 × 4.5 remote
routes × 5,120 BF16 values × 2 bytes = 720 MiB per direction. Dividing
that payload by GEMM2 time gives effective bandwidth, not hardware counters.

## Kernel configuration

Both stages use 256×256×256 tiles (M×N×K) and a 2×2 wave grid. S1F uses
three pipeline buffers on both revisions. GEMM2 uses four buffers and a
1×4 cluster on main, versus three buffers and a 1×2 cluster on V2.

On V2, persistent workgroups overlap the previous tile's scatter with the
next tile. Waves 0 and 1 load inputs while waves 2 and 3 issue gather-stores.
The kernel waits for stores before reusing the corresponding LDS region.
The overlap path selects three buffers even though the CSV specifies four.

## Reproduce

Run from the repository root on each revision with four idle GPUs. Use a
fresh shell for each run. On V2 only, set these overrides before launching:

```bash
export AITER_GROUPED_A4W4_A_PRESHUFFLE=0
export AITER_FLYDSL_A2_PRESHUFFLE=1
```

The first flag avoids a compact input layout that V2 cannot use with fused
dispatch. The second lets GEMM1 write preshuffled MXFP4 input for GEMM2
without a separate conversion kernel. Leave both flags unset on main.

```bash
HIP_VISIBLE_DEVICES=0,1,2,3 PYTHONPATH="$PWD" \
FLYDSL_RUNTIME_CACHE_DIR="$(mktemp -d)" \
AITER_MEGA_S1F=1 AITER_MOE_EXPERT_BALANCE=True \
torchrun --standalone --nproc_per_node=4 op_tests/multigpu_tests/bench_mega_moe.py \
    -tpr 16384 --layers 1 -e 384 -k 6 -hd 5120 -id 2304 \
    --fused_shared_experts 0 --routing uniform -q a4w4_mxfp4 \
    --dispatch_wire fp4 --stage1_fused true --stage2_fused true \
    --profile_table 1 --prof_replays 32 --acc_verify 1 \
    --warmup 5 --iters 32 --seed 0 --data-init uniform
```

Check the `s1f_stage1` and `epscatter` kernel names in the profile table.
The V2 GEMM2 name should contain `apre`, `w2x2_b3` and `cluster1x2`.
