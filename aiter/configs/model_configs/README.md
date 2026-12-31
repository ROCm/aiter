# Quickly Gemm Performance Tuning for Popular Models

This is an instruction for quickly important kernels performance tuning including Gemm/FlashAttn/MoE for some popular models. 

### 1. Install aiter:
`cd $aiter_path` 
`python3 setup.py develop`

### 2. Create model configuration files
Taking GEMM kernel in Llama-70B model for example, `aiter/configs/model_configs/llama70B_untuned_gemm.csv` contains the usually used GEMM kernels in Llama-70B including those in Attention and MLP moduldes. The GEMM shape in this file also consider model deployed with different parallelism recipes inlcuding TP1/TP4/TP8. 

### 3. Tune the best configuration
#### 3.1 General GEMM kernel performance tuning
  If you want to tune the Llama-70B GEMM kernels, then copy `aiter/configs/model_configs/llama70B_untuned_gemm_bf16.csv` to `aiter/configs/untuned_gemm.csv`.
  Then refer to the steps in [GEMM performance tune](https://github.com/ROCm/aiter/tree/main/gradlib) for kernel performance tuning. 


#### 3.2 FP8 GEMM kernel performance tuning

- ##### MXFP8 GEMM with Per Token or Per Tensor quantization. Weight in plain format:
  If you want to tune the Llama-70B GEMM kernels with FP8 datatype and the weight is in plain format, then copy `aiter/configs/model_configs/llama70B_untuned_gemm.csv` to `aiter/configs/a8w8_untuned_gemm.csv`.Then refer to the steps in [CK gemm a8w8 tune](https://github.com/ROCm/aiter/tree/main/csrc/ck_gemm_a8w8) for kernel performance tuning. 


- ##### MXFP8 GEMM with Per Token or Per Tensor quantization. Weight in preshuffling format:
   If you want to tune the Llama-70B GEMM kernels with FP8 datatype and the weight is in preshuffling format, then copy `aiter/configs/model_configs/llama70B_untuned_gemm.csv` to `aiter/configs/a8w8_bpreshuffle_untuned_gemm.csv`.
   Then refer to the steps in [CK gemm a8w8 tune preshuffle](https://github.com/ROCm/aiter/tree/main/csrc/ck_gemm_a8w8_bpreshuffle) for kernel performance tuning. 


- ##### MXFP8 GEMM with Per Block quantization.
  If you want to tune the Llama-70B GEMM kernels with FP8 datatype and use the Per Block quantization, then copy `aiter/configs/model_configs/llama70B_untuned_gemm.csv` to `aiter/configs/a8w8_blockscale_untuned_gemm.csv`.
  Then refer to the steps in [CK gemm a8w8 blockscale tune](https://github.com/ROCm/aiter/tree/main/csrc/ck_gemm_a8w8_blockscale) for kernel performance tuning. 


#### 3.3 MXFP4 GEMM kernel performance tuning
- ###### MXFP4 GEMM with Per Block quantization (weight preshuffle).
  If you want to tune the Llama-70B GEMM kernels with MXFP4 datatype, then copy `aiter/configs/model_configs/llama70B_untuned_gemm.csv` to `aiter/configs/a4w4_blockscale_untuned_gemm.csv`
  Then refer to the steps in [CK gemm a4w4 blockscale tune](https://github.com/ROCm/aiter/tree/main/csrc/ck_gemm_a4w4_blockscale) for kernel performance tuning. 


#### 3.4 gfx1250 MoE IOD tuning

Set overrides before loading the model. On gfx1250 (SPX/NPS1), the default
DSV4.1 Flash MXFP4 weights use the following two tables:

- [Weight layout](../gfx1250_moe_iod.csv) (`AITER_CONFIG_MOE_IOD`):
  one row per local expert count and logical `(N, K)`, separately for W13
  and W2. The tuned `(k_stride, k_panel, group)` is `(8, 4, 4)` for 24, 48
  and 96 local experts. All token counts reuse the same packed weights.
- [A4W4 launch settings](../gfx1250_moe_iod_schedule.csv)
  (`AITER_CONFIG_MOE_IOD_SCHEDULE`): exact token buckets for two K4-placed
  weights. For local rows (`ep_fused=0`), 960 tokens with 24 local
  experts and an expert mask use the 1024 bucket with `topk=-1`. Its two
  GEMMs use 128x256x256 tiles and `iod_workers=768` total workgroups per
  launch. Zero keeps the automatic IOD grid; `AITER_MOE_LOC_PW` overrides
  the CSV for experiments.
  For S1F with BF16 scatter (`ep_fused=1`), `token` is the exact unpadded
  receive bound (EP size times the per-rank graph size), and `topk` is
  the actual routing count, 6. The grouped table still
  supplies the compact plan's alignment and tiles. Only a matching tile
  can take the GEMM2 grid and pipeline overrides from the fused row.
  Unmatched buckets keep their regular grouped MoE settings.

Set `AITER_CONFIG_MOE_IOD_SCHEDULE=''` to keep placement but disable the
launch overrides, or `AITER_IOD_PLACE=0` to disable placement entirely.

##### DSv4.1 Flash EP16 decode

Use `moe_shuffle_weight_scale` for both pairs at load time, with relayout
allowed. Separate weight and scale shuffles cannot activate K4. On gfx1250
SPX/NPS1 with HIP 7.17.26405 or newer the default K4 packer uses a single
contiguous allocation per pair and computes the reader table without a probe.
An older runtime or contiguous allocation failure can use the probed LOC1
path. Check the `packed contiguous K4 weight` messages for both W13 and W2.

At 384 experts, EP16, top-6 and 960 tokens/rank, the balanced load is
240 routes per local expert. The fused path resolves the base tile from
the 16384 bucket and the K4 scatter row at **15360**, not 1024. S1F uses
256 producers and the global queue; GEMM2 uses 1280 workers. Keep
`AITER_S1F_MAX_RECV` unset: a 4096 cap from an EP4 recipe disables S1F here.
`AITER_GROUPED_DEBUG=1` prints the selected `K4 S1F scatter override`.

For ATOM, use the joint weight/scale loader with `ATOM_MORI_V2=1`,
`MEGA_DISPATCH_WIRE=fp4` and BF16 combine. The December 14 P8D16 recipe
enables EPLB at C2560: 16 redundant experts change E24 into E25. Run that
recipe with `EPLB=0` to reproduce E24. Do not bypass the loader's relayout
guards for expert migration, IPC or weight caching.

For a local, communication-free comparison, run
`python op_tests/flydsl_tests/bench_dsv41_ep16_iod.py`. The default comparison
includes tile selection; the matched control uses the K4 tiles on both sides.
For the distributed MoE chain, run the following with a 16-rank launcher
(replace the launcher for multiple nodes), then repeat with `AITER_IOD_PLACE=0`:

```bash
AITER_MOE_EXPERT_BALANCE=true AITER_MEGA_PLAN_PREFETCH=0 \
torchrun --standalone --nproc_per_node=16 op_tests/multigpu_tests/bench_mega_moe.py \
  -q a4w4_mxfp4 -e 384 -k 6 -hd 5120 -id 2304 -tpr 960 --layers 8 \
  --stage1_fused true --stage2_fused true --dispatch_wire fp4 --combine_quant none \
  --warmup 8 --iters 51 --acc_verify 1 --profile_table 0
```

The local graph, distributed MoE chain and serving throughput measure
different workloads. The four-rank E24 scatter row is only for reproducing
the EP16 tile configuration with 96 total experts; it does not model EP16 traffic.

## Model List
The model list we have summarized including:
- [Llama3.3-70B](https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct)
- [Llama-405B](https://huggingface.co/meta-llama/Llama-3.1-405B)
- [Qwen3-32B](https://huggingface.co/Qwen/Qwen3-32B)

