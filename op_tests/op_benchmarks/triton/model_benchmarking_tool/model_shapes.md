# model_shapes.json — Structure and fields

This file defines benchmark shapes per model and kernel for the model benchmarking script. It is keyed by **model name**; each model has **kernel names** mapping to a **list of shape objects**.

For a new kernel to be run by the script, the corresponding benchmark must be imported in `bench_models.py` and the kernel name (as used in this JSON) must be added to `KERNEL_DICT` there.

## Top-level structure

```text
{
  "<model_name>": {
    "<kernel_name>": [ { <shape_fields> }, ... ],
    ...
  },
  ...
}
```

- **Model name**: string (e.g. `"Llama3 405B"`, `"GPT-OSS 120B"`).
- **Kernel name**: string identifying the benchmark (see below).
- **Shape list**: one or more objects; each object describes one shape variant.

## Kernel types and shape fields

### GEMM kernels (e.g. `gemm_a16w16`, `gemm_a8w8_per_token_scale`, `gemm_a8w8_blockscale`, `gemm_afp4wfp4`)

| Field     | Type   | Description |
|----------|--------|-------------|
| `N`      | int    | Output/inner dimension N. |
| `K`      | int    | Inner dimension K. |
| `TP_dim` | string \| null | `"N"`, `"K"`, or `null`. |

Every model lists its LM head GEMM under `gemm_a16w16`: `N` = `vocab_size`,
`K` = `hidden_size`, `TP_dim` = `"N"`. Checkpoints keep `lm_head` in BF16. It
is the entry with the largest `N`.

DeepSeek-V4's `wq_a` and `wkv` are one fused GEMM (`wqkv_a`). It has
N = `q_lora_rank` + `head_dim`. vLLM also fuses them. Do not list the two
GEMMs as separate shapes.

The DeepSeek-V4 compressor GEMM is BF16 (`gemm_a16w16`). N = 2 x `coff` x
`head_dim`, where `coff` is 2 for compress ratio 4 and 1 otherwise. On ROCm,
vLLM runs the CSA compressor and the indexer compressor as one GEMM
(N = 2048 + 512). The HCA compressor has N = 1024. vLLM writes FP32 output,
but the bench writes BF16.

`gemm_afp8wfp8` uses the same fields. It runs FP8 activations with 1x32 scales
and FP8 weights with 32x32 scales (DeepSeek-V4.1). It outputs BF16. It needs
the TN layout and a K that is a multiple of 32 after the TP split. DeepSeek-V4
Flash and Pro have 128x128 weight scales, so they use `gemm_a8w8_blockscale`.

The DeepSeek-V4.1-Flash entry also lists the Engram `wkv` GEMM
(N = 25600, K = 6144) and the DSpark draft shapes: `main_proj` (N = 5120,
K = 15360), the draft router (N = 128), the Markov head (N = 129280, K = 256),
the 128-expert top-3 draft MoE, and the draft sparse MQA block (`extra_len` 5).
It leaves out the Engram embed and gate (no kernel), the DSpark confidence head
(N = 1) and the vision encoder. The MTP projections (`mtp_e_proj`, `mtp_h_proj`
of DeepSeek-V4-Flash and -Pro, `mtp.fc` of Qwen3.5) are ordinary GEMM shapes in
their model entries.

### Batched GEMM kernels (`batched_gemm_a8w8`, `batched_gemm_afp4wfp4`, `batched_gemm_a16wfp4`, `batched_gemm_bf16`)

| Field     | Type   | Description |
|----------|--------|-------------|
| `B`      | int    | Batch size. |
| `N`      | int    | Dimension N. |
| `K`      | int    | Dimension K. |
| `TP_dim` | string \| null | `"B"`, `"N"`, `"K"`, or `"null"`. |

DeepSeek-V4's grouped low-rank output projection (`wo_a`) and the Kimi-K3 MLA
absorb batched GEMMs are listed under `batched_gemm_bf16`. vLLM, SGLang and
ATOM run `wo_a` in BF16 (or as an FP8 mxscale batched GEMM, which `KERNEL_DICT`
does not have). The reference runs the Kimi-K3 absorb batched GEMMs in BF16.

### MoE GEMM kernels (e.g. `moe_op_gemm_a8w8`, `moe_op_gemm_a8w8_blockscale`, `moe_op_gemm_a8w4`, `moe_op_gemm_a4w4`)

| Field   | Type | Description |
|--------|------|-------------|
| `E`     | int | Number of experts. |
| `Dim1`  | int | First dimension (i.e. hidden_size). |
| `Dim2`  | int | Second dimension (i.e. moe_intermediate_size*2). |
| `TopK`  | int | Number of experts per token (top-k). |
| `swiglu_limit` | float | Optional. `moe_op_gemm_a4w4` and `moe_op_gemm_a8w4` only. Run the DeepSeek-V4 SwiGLU in the first GEMM: `silu(clamp(gate, max=L)) * clamp(up, -L, L)`, with no residual. It is 10.0 for DeepSeek-V4. The default keeps the bench defaults. |
| `act_dtype` | string | Optional. `moe_op_gemm_a8w4` only. Activation format: `"fp8"` (static per-tensor scale, the default) or `"mx8"` (MXFP8, one E8M0 scale for each 32 values). DeepSeek-V4 uses `"mx8"`. |

The clamp limit has almost no effect on the run time. `act_dtype` changes the
kernel path. `moe_op_gemm_a4w4` has no `act_dtype`: its activations are always
MXFP4.

The tool skips a `moe_op_gemm_a4w4` or `moe_op_gemm_a8w4` shape that needs
more device memory than the GPU has. Use a larger `--TP` for such shapes.

Known issue: on gfx950, `moe_op_gemm_a4w4` for DeepSeek-V4.1-Flash at TP 8 and
M = 4096 stops the process with a GPU memory access fault. M = `batch_size` x
`seq_len`. This is the default run (batch 1, seq 4096, TP 8). The fault is in
the first GEMM kernel (`_moe_gemm_a4w4`, `BLOCK_M=64`, `BLOCK_N=512`), not in
the tool. The shape passes at M = 128, 256, 512, 1024 and 32768.
DeepSeek-V4-Flash and DeepSeek-V4-Pro pass at M = 4096. Kimi-K3 was not tested
at M = 4096.

A GPU fault ends the process. The tool writes the CSV after all kernels run,
so the fault loses all results. Until the fix, exclude the kernel, for example
`--kernel '^(?!moe_op_gemm_a4w4$)'`. To find the passing shapes, run it alone
with other `--model`, `--TP` or `--seq_len` values. For a long sweep, split the
run by `--model` or `--kernel`. Use one `--output_file` for each part.

### RMSNorm (`rmsnorm`)

| Field | Type | Description |
|-------|------|-------------|
| `N`   | int  | Normalization dimension. |

### Fused RMSNorm and MXFP4 quant (`fused_rms_mxfp4_quant`)

| Field | Type | Description              |
|-------|------|--------------------------|
| `N`   | int  | Normalization dimension. |

It reads the same shape as `rmsnorm`. It runs RMSNorm with a residual add, and
ends with an MXFP4 quant.

### Gated RMSNorm (`fused_rms_gated_mxfp4_quant`)

| Field        | Type   | Description                                                                     |
|--------------|--------|---------------------------------------------------------------------------------|
| `num_heads`  | int    | Total number of heads. The tool divides this value by TP.                       |
| `head_dim`   | int    | Width of one head. It is the group size of the norm.                            |
| `activation` | string | Optional. Gate activation: `"sigmoid"` or `"silu"`. The default is `"sigmoid"`. |

The row width is `num_heads` x `head_dim`. The tool runs the fused provider
only. This op ends with an MXFP4 quant, but the Kimi-K3 `o_norm` and the
Qwen3.5 gated norm have no quant. Use this op as the nearest match, not an
exact one. The bench has no FLOPs, so the tool skips the `throughput` metric.

### RoPE (`rope`)

| Field         | Type   | Description                                                                                  |
|---------------|--------|----------------------------------------------------------------------------------------------|
| `num_heads`   | int    | Total number of query heads.                                                                 |
| `num_kv_heads`| int    | Number of key/value heads.                                                                   |
| `head_dim`    | int    | Rotated width (rotary dim), not the full head width. Use 64 for DeepSeek-style partial rope. |
| `two_inputs`  | string | `"true"` or `"false"`.                                                                       |
| `positions`   | string | `"true"` or `"false"`.                                                                       |
| `rotate_style`| string | `"neox"` or `"gptj"`.                                                                        |
| `inverse`     | bool   | Optional. Benchmark the inverse rotation of one tensor (the DeepSeek-V4 attention output). |

With `"inverse": true` the shape needs only `num_heads`, `head_dim` and
`rotate_style`. It runs the backward RoPE kernel, which is the inverse
rotation, on one sbhd tensor with positions. The tool divides `num_heads` by TP.
It ignores `num_kv_heads`, `two_inputs` and `positions`. The result row has an
`inverse` column.

### MHA — Multi-Head Attention (`mha`)

| Field     | Type   | Description |
|----------|--------|-------------|
| `hq`     | int    | Number of query heads. |
| `hkv`    | int    | Number of key/value heads. |
| `dqk`    | int    | Query/key head dimension. |
| `dv`     | int    | Value head dimension. |
| `comment`| string | Optional label (e.g. `"Prefill"`, `"Text"`, `"Vision"`). |
| `sink`   | bool   | Optional. When true, enables attention sink in the MHA benchmark. |
| `sliding_window_left` | int | Optional. Left sliding-window size (`--window-size-left`); omit for no window. |
| `sliding_window_right` | int | Optional. Right sliding-window size (`--window-size-right`); omit for no window. Default Triton skips a right window unless `-impl dao_ai` or an fp8 dtype. |

### MLA — Multi-head Latent Attention (`mla`)

| Field     | Type   | Description |
|----------|--------|-------------|
| `hq`     | int    | Number of query heads. |
| `hkv`    | int    | Number of key/value heads. |
| `dqk`    | int    | Query/key head dimension. |
| `dv`     | int    | Value head dimension. |
| `comment`| string | Optional label (e.g. `"Decode"`). |

**Warning:** The MLA benchmark (`bench_mla_decode.py`) doesn't read these fields. It takes the head
count from `op_tests/op_benchmarks/triton/utils/model_configs.json` and hardcodes the DeepSeek-V3
MLA dimensions (`kv_lora_rank=512`, `qk_rope_head_dim=64`). To bench a new MLA model, add it to
`MLA_BENCH_MODELS` in `bench_models.py` and `bench_attn_models.py`, which map the model name to a
`model_configs.json` entry, and to `MLA_MODEL_FAMILIES` in `bench_mla_decode.py`. The model must use
the DeepSeek-V3 MLA dimensions. Models without a mapping are skipped. The scripts check the head
count reported by the benchmark against `hq`.

Kimi-K3 uses no RoPE (`mla_use_nope`), but the benchmark still applies it. The
`mla` result for Kimi-K3 is slightly too high.

### Unified Attention (`unified_attention`)

| Field            | Type        | Description                                                                                                |
|------------------|-------------|------------------------------------------------------------------------------------------------------------|
| `hq`             | int         | Number of query heads.                                                                                     |
| `hkv`            | int         | Number of key/value heads.                                                                                 |
| `dqk`            | int         | Query/key head dimension.                                                                                  |
| `dv`             | int         | Value head dimension.                                                                                      |
| `block_size`     | int         | Optional. KV cache block size. Omit the key to use `DEFAULT_BLOCK_SIZE` from `bench_unified_attention.py`. |
| `sliding_window` | int \| null | Optional. Sliding-window size for unified attention; omit when not used.                                   |

Set the optional boolean `output_gate` field to benchmark the Qwen3.5
`output * sigmoid(gate)` attention epilogue.

### Sparse MQA decode (`sparse_mqa`)

| Field            | Type | Description                                                                        |
|------------------|------|------------------------------------------------------------------------------------|
| `hq`             | int  | Total number of query heads. The tool divides this value by TP.                    |
| `hkv`            | int  | Number of key/value heads.                                                         |
| `dqk`            | int  | Query/key head dimension.                                                          |
| `dv`             | int  | Value head dimension.                                                              |
| `kv_len`         | int  | Number of keys in the main sliding-window cache.                                   |
| `extra_len`      | int  | Number of keys in the compressed cache. With `compress_ratio`, optional top-k cap. |
| `compress_ratio` | int  |  Optional. Context length divided by compressed keys.                              |
| `page`           | int  | Optional. Page size of the main cache. The default is 64.                          |
| `extra_page`     | int  | Optional. Page size of the compressed cache. The default is 64.                    |

The tool runs `sparse_mqa` on gfx1250 and gfx950. Other architectures are
skipped. gfx1250 uses the `v4_a8w8` provider: fp8 Q and the 640 B KV record.
gfx950 uses the `v4_a16w8` provider: bf16 Q and the 584 B KV record. The two
providers move different bytes. Do not compare the bandwidth of a gfx950 row
with a gfx1250 row. The kernel tests do not cover a compressed cache of page
size 2 (HCA) on gfx950. Check these rows.

The sparse MQA benchmark uses `batch_size` as decode token concurrency.
A shape without `compress_ratio` has fixed key counts, so the tool runs
only the first requested `seq_len` value for it.

A shape with `compress_ratio` follows `seq_len`. The tool uses
`min(seq_len, kv_len)` window keys and `min(seq_len // compress_ratio,
extra_len)` compressed keys. Without `extra_len`, there is no cap.

The benchmark runs one shared KV head with one head dimension, so the tool
skips shapes with `hkv` other than 1 or `dv` other than `dqk`.

For DeepSeek-V4, `kv_len` is the 128-key sliding window. CSA layers
use `compress_ratio` 4 and `extra_len` set to the indexer top-k
(`index_topk` in the model config). HCA layers use `compress_ratio` 128
and read all compressed keys. DeepSeek-V4.1 layers use `compress_ratio` 2 or
1 with top-k 512. V4.1 stores compressed keys as FP4, but the bench reads
FP8 keys. Treat the V4.1 results as a stand-in.

### Sparse MQA prefill (`sparse_mqa_prefill`)

| Field            | Type | Description                                                              |
|------------------|------|--------------------------------------------------------------------------|
| `hq`             | int  | Total number of query heads. The tool divides this value by TP.          |
| `hkv`            | int  | Number of key/value heads. It must be 1.                                 |
| `dqk`            | int  | Query/key head dimension. It must be 512.                                |
| `dv`             | int  | Value head dimension. It must be equal to `dqk`.                         |
| `kv_len`         | int  | Number of keys in the sliding window.                                    |
| `extra_len`      | int  | Optional. Cap on the compressed keys of a query (the indexer top-k).     |
| `compress_ratio` | int  | Optional. Context length divided by compressed keys.                     |

This runs `pa_prefill_sparse`, the public entry of `bench_sparse_attention_dsv4.py`,
on every architecture that has it. The tool runs `batch_size` x `seq_len` queries
(M) in one launch. Each query selects at most `min(seq_len, kv_len)` window keys
and, for a shape with `compress_ratio`, `min(seq_len // compress_ratio,
extra_len)` compressed keys. A shape without `compress_ratio` has window keys
only. The bench draws a random key count for each query, from a quarter of this
maximum to the maximum, so the average is below the top-k. It reports FLOPs and
bytes for the keys that it drew. The KV pool is BF16 and has M + M / `compress_ratio`
rows. It is a stand-in for the FP8 cache of the model. The tool supports the
`time`, `throughput` and `bandwidth` metrics. Use a small `--batch_size` and
`--seq_len`: the Q tensor has M x `hq` x 512 elements.

### Manifold-constrained hyper-connections (`mhc`)

| Field | Type   | Description                                     |
|-------|--------|-------------------------------------------------|
| `n`   | int    | Number of residual streams.                     |
| `C`   | int    | Hidden size per residual stream.                |
| `op`  | string | DSV4 operation: `"pre"`, `"post"`, or `"head"`. |

MHC shapes are replicated and are not divided by TP. The benchmark supports
the `time` and `bandwidth` metrics.

`mhc_fused_post_pre` runs the fused delayed seam kernel: the post block of
one layer and the pre block of the next layer, with the RMSNorm of the next
layer.

| Field  | Type   | Description                                                                                                               |
|--------|--------|---------------------------------------------------------------------------------------------------------------------------|
| `n`    | int    | Number of residual streams.                                                                                               |
| `C`    | int    | Hidden size per residual stream.                                                                                          |
| `mode` | string | Optional. `"post"` for a regular seam, or `"no_post"` for an Engram seam without the post block. The default is `"post"`. |

The tool does not divide it by TP. It supports the `time` and `bandwidth`
metrics. The kernel has tuned configs for gfx942, gfx950 and gfx1250. The
configs are for C = 5120 (DeepSeek-V4.1).

### Kimi Delta Attention (`kda_attention_prefill`, `kda_attention_decode`)

| Field            | Type | Description                                                      |
|------------------|------|------------------------------------------------------------------|
| `hq`             | int  | Total number of KDA heads. The tool divides this value by TP.    |
| `dqk`            | int  | Query/key head dimension.                                        |
| `dv`             | int  | Value head dimension.                                            |
| `tokens_per_seq` | int  | Optional. Decode tokens per sequence per step. The default is 1. |

Prefill uses `bench_chunk_kda.py`. Decode uses `bench_kda.py`. Both keys
support the `time` and `bandwidth` metrics on gfx950 and gfx1250. The
benchmarks report memory throughput, so the tool skips the TFLOPS
`throughput` metric.

Prefill uses `batch_size` and `seq_len`. Decode keeps a fixed-size recurrent
state, so its cost does not depend on the context length. Decode uses
`batch_size` as the number of sequences, runs only the first requested
`seq_len` value, and reports `tokens_per_seq` in the `seq_len` column. Set
`tokens_per_seq` above 1 to model speculative decoding.

Prefill supports only `dqk` = `dv` = 128. Decode needs `dv` = `dqk`. The tool
skips shapes that do not match.

### Attention residuals (`attn_res`)

| Field         | Type   | Description                                                           |
|---------------|--------|-----------------------------------------------------------------------|
| `D`           | int    | Hidden size.                                                          |
| `L`           | int    | Number of residual candidates, including the prefix.                  |
| `op`          | string | Optional. `"gate"` for inference or `"fwd"`. The default is `"gate"`. |
| `layout`      | string | Optional. Layout for `"fwd"`: `"packed"` or `"sequence"`.             |
| `add_hidden`  | bool   | Optional. Fuse the first hidden-state add.                            |
| `add_hidden2` | bool   | Optional. Fuse a second hidden-state add.                             |
| `close_block` | bool   | Optional. Fuse the block close operation.                             |
| `onorm`       | bool   | Optional. Enable output RMSNorm.                                      |

Attention-residual shapes are replicated and are not divided by TP. The
benchmark supports the `time` and `bandwidth` metrics.

### Gated DeltaNet (`gated_delta_net_prefill`, `gated_delta_net_decode`)

| Field         | Type   | Description                                                     |
|---------------|--------|-----------------------------------------------------------------|
| `hk`          | int    | Total number of key heads. The tool divides this value by TP.   |
| `dqk`         | int    | Query/key head dimension.                                       |
| `dv`          | int    | Value head dimension.                                           |
| `ratio`       | int    | Optional. Number of value heads per key head. The default is 2. |
| `layout`      | string | Optional. Decode packed QKVZ layout. The default is `"flat"`.   |
| `slots`       | int    | Optional. Decode state-pool size. The default is 512.           |
| `state_dtype` | string | Optional. Decode state dtype: `"fp32"` or `"bf16"`.             |
| `fp8`         | bool   | Optional. Enable the decode FP8 output. The default is false.   |

The fused Gated DeltaNet benchmarks run on gfx950. Prefill uses `batch_size`
and `seq_len`. Decode uses `batch_size` and runs only the first requested
`seq_len` value. Both keys support the `time` and `bandwidth` metrics.

The fused prefill kernel has one fixed topology: 4 key heads, 8 value heads
and head dimension 128 per GPU, with the interleaved (Qwen3-Next) QKVZ layout.
The tool skips prefill shapes that do not match it after the TP split. For
example, Qwen3.5-35B-A3B (16 key heads) runs only with `--TP 4`. The kernel
also needs 1024 to 16384 tokens (`batch_size` x `seq_len`) and `batch_size`
<= 64. The tool skips other combinations of `batch_size` and `seq_len`, and
prints a `Skipping ... at batch_size=... seq_len=...` line for each. Decode
needs `dv` = `dqk`.

### Gated DeltaNet prefill block (`gated_delta_rule_prefill`)

Benchmarks the non-fused chunked prefill (`chunk_gated_delta_rule_opt_vk`,
stages K1 to K6) from `bench_gated_delta_rule_block.py`. Unlike the fused
prefill above, it takes the head counts from the shape, so it runs at every TP
rank. It uses the Triton backend and the `time` metric only: the wall time of
the whole block, with `batch_size` sequences of `seq_len` tokens.

| Field   | Type | Description                                                     |
|---------|------|-----------------------------------------------------------------|
| `hk`    | int  | Total number of key heads. The tool divides this value by TP.   |
| `dqk`   | int  | Query/key head dimension.                                       |
| `dv`    | int  | Value head dimension. The default is `dqk`.                     |
| `ratio` | int  | Optional. Number of value heads per key head. The default is 2. |

### Short causal conv (`causal_conv1d_prefill`)

| Field        | Type | Description                                                                                                                                         |
|--------------|------|-----------------------------------------------------------------------------------------------------------------------------------------------------|
| `k_dim`      | int  | Total width of the key (and query) channels. The tool divides this value by TP.                                                                     |
| `v_dim`      | int  | Total width of the value channels. The tool divides this value by TP.                                                                               |
| `row_stride` | int  | Optional. Row stride of the input, if the input is a slice of a wider row. The tool divides this value by TP. The default is 2 x `k_dim` + `v_dim`. |

This is the conv of Kimi KDA (kernel width 4) and of Qwen Gated DeltaNet. It
runs on q, k and v together (2 x `k_dim` + `v_dim` channels). It runs
`causal_conv1d_split_qkv_triton_tile_fn` for `batch_size` sequences of
`seq_len` tokens. It times the path that vLLM runs and does not compare it
with the 2D-tile path. It supports the `time` and `bandwidth` metrics.

### SwiGLU with clamp (`fused_clamp_act_mul`)

| Field          | Type   | Description                                                                                             |
|----------------|--------|---------------------------------------------------------------------------------------------------------|
| `N`            | int    | Intermediate size, the width of the output. The tool divides this value by TP.                          |
| `swiglu_limit` | float  | Clamp limit of the gate and the up input. It is 10.0 for DeepSeek-V4.                                   |
| `quant`        | string | Optional. Output quant: `"none"`, `"fp8"` (FP32 scales), or `"ue8m0"` (MXFP8). The default is `"none"`. |
| `topk`         | int    | Optional. Experts per token, for a routed expert. The bench runs M x `topk` rows. The default is 1.     |

The bench input has width 2 x `N`. `N` must be a multiple of 32 after the TP
split. The tool does not use per-row weights. Use `"ue8m0"` for the MXFP8
activations of a MoE with MXFP4 weights, and `"fp8"` for the activations of a
blockscale GEMM. The bench reports no FLOPs, so the tool skips the
`throughput` metric.

### MoE SiTU epilogue (`moe_situ_epilogue`)

| Field                      | Type | Description                                                                         |
|----------------------------|------|-------------------------------------------------------------------------------------|
| `shared_intermediate_size` | int  | Width of the shared gate and of the shared up projection. The tool divides this value by TP. |
| `num_experts`              | int  | Width of the router logits.                                                         |
| `routed_latent_size`       | int  | Width of the routed latent.                                                         |

This is the Kimi-K3 epilogue of the merged projection `[shared gate, shared up,
router logits, routed latent]`. It applies SiTU to the shared expert, and it
copies the router logits (FP32) and the routed latent (BF16). The tool runs
`batch_size` x `seq_len` rows. The router and the latent are replicated, so
the tool does not divide them by TP. The bench reports only time. The SiTU of
the routed experts is part of the MoE GEMM in the model, and no kernel runs it
as a separate op. This bench does not cover it.

### Output gate (`fused_sigmoid_mul`)

| Field        | Type | Description                                                                                        |
|--------------|------|----------------------------------------------------------------------------------------------------|
| `num_heads`  | int  | Total number of heads. The tool divides this value by TP.                                          |
| `head_dim`   | int  | Width of one head.                                                                                 |
| `row_prefix` | int  | Optional. Width of the columns before the gate in a merged row. The gate is a column slice of it. |

This is the Kimi-K3 MLA output gate `x * sigmoid(gate)`. The row width is
`num_heads` x `head_dim`, and the tool runs `batch_size` x `seq_len` rows. With
`row_prefix` the gate is a strided slice of a row that is `row_prefix` + width
wide (the merged q_a, kv_a and gate projection). The tool runs the fused
provider only. It supports the `time` and `bandwidth` metrics.

### Fused Q/K norm and RoPE (`fused_qk_norm_rope`)

| Field        | Type | Description                                                         |
|--------------|------|---------------------------------------------------------------------|
| `hq`         | int  | Total number of query heads. The tool divides this value by TP.     |
| `hkv`        | int  | Number of KV heads. The tool divides it by TP (at least 1).         |
| `head_dim`   | int  | Head dimension. It must be 256.                                     |
| `rotary_dim` | int  | Rotated width of each head. It must be 64.                          |

This is the Qwen3.5 full-attention prologue: the Q/K GemmaRMSNorm `x * (1 + w)`
and the partial NeoX RoPE, in one launch. It runs on gfx950 only. The kernel has
one fixed topology on each GPU: 4 query heads, 1 KV head, head dimension 256 and
rotary dimension 64. The tool skips a shape that does not match it after the TP
split. For example, Qwen3.5-35B-A3B (16 query heads, 2 KV heads) runs only with
`--TP 4`. The tool runs `batch_size` x `seq_len` tokens. It supports the `time`
and `bandwidth` metrics. The kernel does not apply MRoPE sections. For text, all
sections use the same position, so the result is the same.

### DeepSeek-V4 Q/KV producer (`dsv4_qnorm_rope_kv_insert`)

| Field     | Type   | Description                                                                                              |
|-----------|--------|----------------------------------------------------------------------------------------------------------|
| `hq`      | int    | Total number of query heads. The tool divides this value by TP.                                          |
| `variant` | string | Optional. `"fused"` (the default), `"unfused"` or `"split"`.                                             |
| `write_q` | bool   | Optional. Write the bf16 Q. The default is true. Set false for the pure-decode shortcut.                 |

The kernel does, for each token, the per-head RMSNorm and GPT-J RoPE of Q, and
the RoPE, UE8M0 FP8 quant and paged insert of the KV (head dimension 512,
rotary dimension 64). `"fused"` also emits the a8w8 Q pair. `"unfused"` writes
only the bf16 Q. `"split"` is the unfused producer and the standalone Q pack,
as two launches. The tool runs `batch_size` x `seq_len` tokens. The local head
count is padded to a multiple of 16. The producer writes the 640 B aligned KV
record only, so it matches the gfx1250 `sparse_mqa` provider and not the 584 B
record of gfx950. It supports the `time` and `bandwidth` metrics. The bandwidth
counts the bytes of the selected variant.

### DeepSeek-V4 paged K cache (`dsv4_k_cache`)

| Field | Type   | Description                                              |
|-------|--------|----------------------------------------------------------|
| `op`  | string | `"insert"` (quantize and write) or `"gather"` (read and dequantize). |

The shapes do not depend on TP: there is one KV head of dimension 512. The tool
runs `batch_size` requests of `seq_len` tokens. The record follows the arch:
584 B (packed) on gfx950 and 640 B (aligned) elsewhere. The bench runs both ops
in one call, and the tool keeps the one that `op` selects. It supports the
`time` and `bandwidth` metrics.

### KV compressor (`kv_compressor`)

| Field            | Type | Description                                                          |
|------------------|------|----------------------------------------------------------------------|
| `compress_ratio` | int  | Context length divided by compressed keys. Use 4 (CSA) or 128 (HCA). |
| `head_dim`       | int  | Head dimension of the compressed key. The bench supports only 512.   |

This is the DeepSeek-V4 fused compress, norm, RoPE and cache-store kernel. The
bench has tuned variants for compress ratios 4 and 128, and it uses the
DeepSeek-V4-Pro TP4 state layout for both. The tool skips other ratios, so
DeepSeek-V4.1 (ratios 2 and 1) has no shape. The bench runs M = `batch_size` x
`seq_len` tokens in one launch and needs about 3 MB of device memory for each
token, for each rotating buffer. Use a small `--batch_size` and `--seq_len`.
It supports the `time` and `bandwidth` metrics. The bandwidth counts the state
rows that the kernel gathers and the record that it writes.

### Indexer logits (`fp8_mqa_logits`, `pa_mqa_logits_mxfp4`)

| Field            | Type | Description                                                 |
|------------------|------|-------------------------------------------------------------|
| `num_heads_q`    | int  | Number of indexer heads (`index_n_heads`).                  |
| `head_dim`       | int  | Indexer head dimension (`index_head_dim`).                  |
| `compress_ratio` | int  | Context length divided by compressed keys.                  |
| `tokens_per_seq` | int  | Optional. Query tokens for each sequence. The default is 1. |

The DeepSeek-V4 indexer scores the compressed keys. The bench runs one decode
step: `batch_size` sequences, `tokens_per_seq` queries for each, and
`seq_len` / `compress_ratio` keys for each (at least `tokens_per_seq`). The tool
sweeps `seq_len` and does not divide the heads by TP.

`fp8_mqa_logits` runs FP8 queries and keys. It supports the `time` and
`throughput` metrics. `pa_mqa_logits_mxfp4` runs MXFP4 queries and a paged
MXFP4 key cache, as the DeepSeek-V4.1 indexer does. It runs on gfx950 only. It
supports all three metrics. Its `bandwidth` is the unique bytes moved (keys and
logits), not the bytes read.

### MoE routing (`moe_routing`)

Runs `bench_moe_routing.py`: the full `routing` call of the MoE router. It
includes the score function, the top-k and the sort of the tokens by expert. It
does not include the router GEMM or the hash routing layers (DeepSeek-V4
layers 0 to 2). The bench runs M = `batch_size` x `seq_len` rows. The tool does
not shard it, and it supports only the `time` metric.

| Field                   | Type   | Description                                                                         |
|-------------------------|--------|-------------------------------------------------------------------------------------|
| `N`                     | int    | Number of experts.                                                                  |
| `topk`                  | int    | Experts for each token.                                                             |
| `score_mode`            | string | Optional. `"softmax"` (default), `"sigmoid"` or `"sqrtsoftplus"`.                   |
| `bias`                  | bool   | Optional. Add an fp32 selection bias. Needs `sigmoid` or `sqrtsoftplus`.            |
| `renorm`                | bool   | Optional. Renormalize the selected weights to sum to 1. Not used by `"softmax"`.    |
| `routed_scaling_factor` | float  | Optional. Scale of the selected weights. The default is 1.0. Not used by `"softmax"`. |
| `dtype`                 | string | Optional. Router logits dtype: `"fp32"` (default), `"bf16"` or `"fp16"`.            |

### Top-k (`topk_indexer`)

Runs `bench_topk.py`. It times only the top-k, in FP32. The tool does not
shard it, and skips the `throughput` and `bandwidth` metrics.

`topk_indexer` selects the compressed keys of the DeepSeek-V4 indexer. The
bench runs one row for each sequence (a decode step) with `seq_len` /
`compress_ratio` candidates, and sweeps `seq_len`. It selects at most as many
keys as it has candidates. It does not include the indexer scores.

| Field            | Type | Description                                |
|------------------|------|--------------------------------------------|
| `compress_ratio` | int  | Context length divided by compressed keys. |
| `topk`           | int  | Keys to select (`index_topk`).             |

## Example

```json
{
  "Llama3 405B": {
    "gemm_a8w8_per_token_scale": [
      { "N": 106496, "K": 16384, "TP_dim": "N" },
      { "N": 16384, "K": 53248, "TP_dim": "K" }
    ],
    "rmsnorm": [
      { "N": 16384 }
    ],
    "rope": [
      {
        "num_heads": 128,
        "num_kv_heads": 8,
        "head_dim": 128,
        "two_inputs": "true",
        "positions": "true",
        "rotate_style": "neox"
      }
    ],
    "mha": [
      { "hq": 128, "hkv": 8, "dqk": 128, "dv": 128 }
    ],
    "unified_attention": [
      { "hq": 128, "hkv": 8, "dqk": 128, "dv": 128 }
    ]
  }
}
```
