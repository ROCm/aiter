# gfx1151 MXFP4 W4A16 GEMM

Prepare packed E2M1 weights and E8M0 scales once per layer. For each input,
pass the prepared weights and contiguous BF16 activations to the GEMM.

```python
from aiter.ops.flydsl import (
    flydsl_gemm_mxfp4_w4a16,
    prepare_gemm_mxfp4_w4a16_weight,
)

prepared = prepare_gemm_mxfp4_w4a16_weight(weight, scale)
output = flydsl_gemm_mxfp4_w4a16(activations, prepared)
```

For K divisible by 32, all four kernel families share one prepared layout.
The packed E2M1 bytes have shape `[K/8, N, 4]` and the E8M0 scales have
shape `[K/32, N]`. Reuse the same prepared weight as M changes between
decode and prefill.

## Schedule selection

`select_mxfp4_w4a16_config` uses M, N, K, architecture and CU count.
It validates and caches the selected schedule. The first call can compile
a kernel. Warm up the operation before capturing a graph.

| Kernel family | Source under `rdna3/` | Typical use |
| --- | --- | --- |
| Dot2 | `dot2.py` | Small-M decode with BF16 pairs and FP32 accumulation |
| General | `general.py` | Narrow outputs, split-K reductions and cache-aware decode |
| Compact | `compact.py` | Four packed words per scale, with optional compact split-K partials |
| Pipeline | `pipeline.py` | Larger prefills with prefetched weights and scale reuse |

The dot2 kernel handles selected word-major shapes with one to eight rows.
Each lane decodes four packed words per E8M0 scale, then uses
`v_dot2_f32_bf16` to accumulate only the requested rows. For a narrow
output, several lanes share a column and reduce their K ranges with XOR
shuffles. For 32-column tiles, every lane owns a column and the wave
shares activation loads. The waves reduce FP32 partials in LDS before a
single BF16 store per output. No global reduction workspace is needed.

Dot2 specializes on the exact row count in every `runtime_m` mode. The
three WMMA families handle the remaining shapes. The WMMA launchers in
`dispatch.py` also route checkpoint-order weights to `compat.py`. Shared
decoding and split-K reduction helpers live in `common.py`.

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
smaller final row tile. The launch derives its family and options directly
from the config. Legacy packing and incomplete scale blocks use a compatible
schedule.

For selected K64 pipeline tiles, `xor_lds` permutes the eight 16-byte
vectors in each row of A or decoded B. The vector index is XORed with the
low three row bits. This removes eight BF16 padding elements per row
on that operand and keeps vector loads aligned. The other operand keeps
its padded row permutation.

The default prepared layout uses tile-count specialization with runtime
row bounds where supported. Explicit configs use exact rows by default.
Callers can request exact rows with `runtime_m=False`, dynamic rows with
`runtime_m=True`, or tile-count specialization with `runtime_m="tiles"`.
