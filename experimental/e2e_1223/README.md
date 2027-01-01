# gfx1250 end-to-end test tree, 2026-12-23

**Out of date.** This branch has moved on, use [../e2e_0101](../e2e_0101/README.md). `setup.sh` in this folder fits only commit e8d185f11.

This branch = `omuhamma-experimental` (the AITER of the omk31-v37 image) + the BF16 GEMM kernels of `omuhamma/gfx1250-a16w16-ring-splitk`
+ the a4w4 MoE of `omuhamma-moe`. Use it for server runs; the other two branches are for review.

## Set up (inside the omk31-v37 container)
```
git clone --depth 1 -b omuhamma/gfx1250-e2e-1223 https://github.com/ROCm/aiter.git e2e_src
bash e2e_src/experimental/e2e_1223/setup.sh ~/e2e_1223
```
The script copies the container's AITER and vLLM to `~/e2e_1223`, puts the changed files of this branch on top, applies `vllm_a4w4.patch`
and prints the two server commands. It changes nothing in the image. The compiled AITER modules of the image are used as they are.

## Switches
| What | How | Default |
|---|---|---|
| BF16 GEMMs (ring, split-K) | always on: `gemm_a16w16` picks them from its config files | on |
| a4w4 MoE | `A4W4_MOE=1` = kernel config `aiter_gluon_moe_a4w4` with `--moe-backend aiter_gluon_a8w4` | off |

## Know before you run
- Not run in a server before. Kernel tests only: every value of the a4w4 MoE equals `forward_routed_a4w4`, in CUDA graphs too.
- a4w4 has FP4 activations, the default a8w4 chain has FP8: the outputs differ, so check accuracy.
- Decode steps of up to 64 rows use the separate MoE decode kernel when it is enabled, with or without `A4W4_MOE=1`.
- The BF16 decode kernel keeps 256 MB of scratch per GPU and stream (512 MB with CUDA graphs).
- Kernels compile at their first use: send warmup requests before a measurement.
- To compare, run three servers: the image as it is, this tree, this tree with `A4W4_MOE=1`.
