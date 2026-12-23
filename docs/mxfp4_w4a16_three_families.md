# gfx1151 MXFP4 W4A16 GEMM

Prepare packed E2M1 weights and E8M0 scales once per layer. For each input,
pass the prepared weights and contiguous BF16 activations to the GEMM.

If a runtime stores the prepared tensors as separate layer parameters,
use `PreparedMXFP4Weight.from_packed(packed, scales)` to wrap them without
copying or repacking. This expects the two tensors returned by preparation.

```python
from aiter.ops.flydsl import (
    flydsl_gemm_mxfp4_w4a16,
    prepare_gemm_mxfp4_w4a16_weight,
)

prepared = prepare_gemm_mxfp4_w4a16_weight(weight, scale)
output = flydsl_gemm_mxfp4_w4a16(activations, prepared)
```

K must be divisible by 32. Pass checkpoint bytes to the preparation function
before calling the GEMM. All three kernel families share one prepared layout.
The packed E2M1 bytes have shape `[K/8, N, 4]` and the E8M0 scales have
shape `[K/32, N]`. Reuse the same prepared weight as M changes between
decode and prefill.

## Schedule selection

The launcher checks the input device even when a caller supplies a schedule.
Only gfx1151 has a tested kernel set and a tuned selector. Other GPUs,
including gfx1100, require their own selector and kernel validation.

`select_mxfp4_w4a16_config` uses M, N, K, architecture and CU count.
It validates and caches the selected schedule. The first call can compile
a kernel. Warm up the operation before capturing a graph.

| Kernel family | Source under `kernel/` | Typical use |
| --- | --- | --- |
| Dot2 | `dot2.py` | Small-M decode with BF16 pairs and FP32 accumulation |
| General | `general.py` | Narrow outputs, split-K reductions and cache-aware decode |
| Pipeline | `pipeline.py` | Prefetched WMMA with two or four packed words per scale lookup |

The dot2 kernel handles selected word-major shapes with one to eight rows.
Each lane decodes four packed words per E8M0 scale, then uses
`v_dot2_f32_bf16` to accumulate only the requested rows. For a narrow
output, several lanes share a column and reduce their K ranges with XOR
shuffles. For 32-column tiles, every lane owns a column and the wave
shares activation loads. The waves reduce FP32 partials in LDS before a
single BF16 store per output. No global reduction workspace is needed.

Dot2 specializes on the exact row count in every `runtime_m` mode. The
two WMMA kernels share a launcher in `gemm_mxfp4_w4a16.py`. Each launch
passes a frozen config as a compile-time argument. Each kernel defines its
own config class. The gfx1151 selector in `selector/gfx1151.py` imports
these classes and returns the selected kernel's config. The WMMA kernels
share tile validation, B loads, decoding, output stores and global split-K
reduction in `kernel/common.py`.

Callers that supply an explicit schedule can import
`Rdna3Mxfp4W4a16Dot2Config`, `Rdna3Mxfp4W4a16GeneralConfig` or
`Rdna3Mxfp4W4a16PipelineConfig` from `aiter.ops.flydsl`. For example,

```python
from aiter.ops.flydsl import Rdna3Mxfp4W4a16PipelineConfig

config = Rdna3Mxfp4W4a16PipelineConfig(stage_k=32, b_decode_mode="prefetch4")
output = flydsl_gemm_mxfp4_w4a16(activations, prepared, config=config)
```

For explicit schedules, `b_decode_mode` chooses how to decode the weights.
General supports `standard` and `shared` scale tables. Pipeline uses
`prefetch2` or `prefetch4` to reuse one scale lookup across two or four
eight-weight words. Four-word prefetch requires one lane per channel and
a K32 stage. With `wmma_a_pipeline=True`, Pipeline uses fragment-major B
storage and overlaps the next A fragment load with the current WMMA.
`lds_buffers` selects one or two staging buffers. When phased B caching
is enabled, one cache phase spans `k_unroll` stages.

`split_k` sets the number of partitions. General’s `split_k_mode` selects `global`
for ordinary FP32 partials, `workgroup` for local reduction, `compact`
for live row pairs at M ≤ 8, or `bypass` to keep the last arrival's partial
in registers. Compact partials use General and allocate only the required
row slots. M=1 uses a single row.

At M=64–128, the selector uses the output grid and K length to choose the
number of waves per tile and whether to split K. Selected schedules check
the E8M0 scale once per channel in each stage and reuse the resulting BF16
lookup tables across packed words. For 128-row tiles with A in registers,
the kernel can fetch the next 32 values in two 16-value WMMA fragments.
When that schedule splits K in two, the last thread to arrive for each
output fragment keeps its own partial sum and reads its peer's FP32 values
in two chunks to avoid register spills.

For narrow outputs, workgroup split-K keeps reductions local. For short
inputs, the number of output tiles per CU determines how much additional
K parallelism to expose. Larger inputs use staged tiles and can split off a
smaller final row tile. The launcher uses the config class to choose the kernel.

The `lds_mode` setting controls both staged operands. The default
`padding` adds eight BF16 elements per row. `swizzle` also exchanges
row bits 0 and 2. On single-buffer K64 pipeline tiles, `xor_a` or
`xor_b` replaces the selected operand's padding and row permutation
with an XOR of the 16-byte vector index and the low three row bits.
The other operand keeps the padded row permutation. `lds_buffers`
controls the number of staging buffers separately.

The default prepared layout uses tile-count specialization with runtime
row bounds where supported. Explicit configs use exact rows by default.
Callers can request exact rows with `runtime_m=False`, dynamic rows with
`runtime_m=True`, or tile-count specialization with `runtime_m="tiles"`.
