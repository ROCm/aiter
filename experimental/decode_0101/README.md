# Decode kernels, 2027-01-01: results and patches

gfx1250, TP4, one GPU, kernel tests only. No server run, no four-GPU run. Apply patches from the root of the
repository with `git apply <patch>`.

## In the code of this branch

Grouped LDS reads for the BF16 ring GEMMs, the commit before this folder. Off by default.

| Switch | Kernel |
|---|---|
| `AITER_MOE_FRONT_GROUP_LDS=1` | MoE front GEMM |
| `AITER_KDA_GROUP_LDS=1` | KDA input and output projections |

Same bits as before in 310,000 replays, faster at every size tested:

| Kernel | Rows | Before us | After us | Roofline us | % of roofline |
|---|---:|---:|---:|---:|---:|
| MoE front | 96 | 18.0 | 14.1 | 6.5 | 46 |
| MoE front | 288 | 39.8 | 25.0 | 8.9 | 36 |
| KDA input | 96 | 25.8 | 19.1 | 10.7 | 56 |
| KDA input | 288 | 49.1 | 31.5 | 14.7 | 47 |
| KDA output | 288 | 19.1 | 12.4 | 3.6 | 29 |

"Before" is the same kernel with the LLVM expert scheduling mode off. The default kernels have it on and can be
faster than "before". Compare with them before you turn a switch on. With a switch on, sizes that the grouped kernel
does not cover still use the default kernel, with expert scheduling.

## tested/: ran on a GPU, not ready

| Patch | Result | Base |
|---|---|---|
| `experts-16` | Expert GEMMs, weights read from the near half of the memory: about 3.5 to 8 % faster at 6 to 192 rows, slower when all rows pick the same 16 experts | parent of the code commit |
| `experts-32-control` | The 32-row expert kernels with guards, for comparison. Above 256 rows they are at about 84 to 100 % of roofline and mostly faster than the 16-row ones: keep them | `experts-16` |
| `dsa-attention` | 17.5 -> 16.4 us at 96 rows, 32.8 -> 44.0 us at 288 rows | parent of the code commit |
| `dsa-topk-list-896`, `dsa-topk-list-768` | Use one of the two. Smaller lists: 20.9 -> 16.8 us at 288 rows, but not faster in 9 of 104 cases | parent of the code commit |
| `kda-keep-accumulator` | Guard against LLVM #250127, not a speedup | parent of the code commit |
| `kda-full-table` | No steady gain | parent of the code commit |

## untested/: compiled, never ran on a GPU

| Patch | What | Before the first launch | Base |
|---|---|---|---|
| `latent-up-sliced` | New latent up GEMM for 1 to 512 rows, `sliced_k=True`. Same bits in a CPU emulator | second review of the synchronization | this branch |
| `front-sched`, `bf16-all-sched` | Two versions of another load and barrier order for the BF16 ring. Conflict with the grouped reads | review of the synchronization | parent of the code commit |
| `kda-ntload` | KDA recurrence: read-once loads, state loads overlap | | `kda-keep-accumulator` |
| `router-sort` | Smaller grids for router and sort. Changes the default path: needs a switch | review of the synchronization | parent of the code commit |
| `dsa-index-scores` | Index scores: placement and read-once loads | | parent of the code commit |
| `dsa-topk-lds`, `dsa-topk-lds-split` | Use one of the two. Top-2048: more work in the LDS, the second also splits the launch | review of the synchronization for the second | parent of the code commit |
| `dsa-attention-h32-h96` | Sparse attention: two workgroups for h32, read-once loads for h96 | review | parent of the code commit |
| `moe-tail-latent-up` | Expert sum, all-reduce, RMS norm and latent up in one launch. One aiter and one vllm patch | review of the synchronization, needs four GPUs | parent of the code commit |
| `kda-output-allreduce-attnres` | KDA output projection, all-reduce and attention residual in one launch. One aiter and one vllm patch | review of the synchronization, needs four GPUs | parent of the code commit |

The vllm patches apply to `omuhamma/k31-1250` at `1fdddcc16`.

## Other folders

- `results/`: all timings. `before_us` and `measured_us` are measured, `floor_us` is calculated, `nominal_pct` is the
  share of the roofline.
- `bench/`: the test scripts, for reference. They need helper modules and a folder layout that are not here.
