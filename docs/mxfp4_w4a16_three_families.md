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

## Schedule selection

`select_mxfp4_w4a16_config` uses M, N, K, target architecture and CU count.
It validates and caches the selected schedule. The first call can compile
a kernel. Warm up the operation before capturing a graph.

| WMMA family | Source under `rdna3/` | Typical use |
| --- | --- | --- |
| General | `repacked.py` | Narrow outputs, split-K reductions and cache-aware decode |
| Compact | `scale_reuse4_repacked.py` | Four packed words per scale, with optional compact split-K partials |
| Pipeline | `pipeline.py` | Larger prefills with prefetched weights and scale reuse |

For narrow outputs, workgroup split-K keeps reductions local. For short
inputs, the number of output tiles per CU determines how much additional
K parallelism to expose. Larger inputs use staged tiles and can split off a
smaller final row tile. The launch derives its family and options directly
from the config. Legacy packing and incomplete scale blocks use a compatible
schedule.

The default prepared layout uses tile-count specialization with runtime
row bounds where supported. Explicit configs use exact rows by default.
Callers can request exact rows with `runtime_m=False`, dynamic rows with
`runtime_m=True`, or tile-count specialization with `runtime_m="tiles"`.
