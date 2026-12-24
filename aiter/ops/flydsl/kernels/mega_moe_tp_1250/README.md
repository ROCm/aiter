# gfx1250 TP4 MoE decode

`aiter.ops.flydsl.mega_moe_tp_1250.MegaMoeTP1250` is an opt-in path for
replicated decode inputs. It does not change the gfx950 `MegaMoeTP` dispatcher.
Use four full 256-CU gfx1250 devices, one process per device, or one device to
check the local shard. Initialize the process group and select the current
device before constructing the layer. All ranks must use the same tokens,
route IDs, weights for those routes, and collective order.

## Inputs

- The activation is contiguous BF16 `[T, 6144]`, where `T` is one of
  `8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 256`. Do not divide
  `T` by four. Each rank has an intermediate width of 768.
- Supply unscaled FP32 router weights and int32 expert IDs, both `[T, 4]`.
  IDs outside `[0, 128)` are dropped. The shared expert gets every token
  once, in input order. It is not a fifth router column.
- Use 128 MXFP4 routed experts and one MXFP8 E4M3 shared expert. Each
  weight group is `(gate_up, gate_up_scale, down, down_scale)`. Logical
  matrices have shapes `[E, 1536, 6144]` and `[E, 6144, 768]`. Pack two
  FP4 values per byte along K. Use one E8M0 scale per 32 values along K.
  Retain the leading dimension for the shared expert.

Starting from raw per-rank weights with gate rows before up rows:

```python
import torch
from aiter.ops.flydsl.mega_moe_tp_1250 import MegaMoeTP1250
from aiter.ops.shuffle import moe_shuffle_scale, moe_shuffle_weight

def prepare(w1, s1, w2, s2):
    e = w1.size(0)
    gate = dict(experts_cnt=e, gate_up=True, is_guinterleave=True)
    return tuple(t.view(torch.uint8) for t in (
        moe_shuffle_weight(w1, **gate),
        moe_shuffle_scale(s1, **gate),
        moe_shuffle_weight(w2, experts_cnt=e),
        moe_shuffle_scale(s2, experts_cnt=e),
    ))

layer = MegaMoeTP1250(prepare(*routed), prepare(*shared), group=tp_group)
y = layer.forward_ar(x, topk_weights, topk_ids)
assert layer.poll_errors() == 0  # outside capture and timing
```

The default tail gathers four routed BF16 rows in FP32, rounds to BF16,
multiplies by two, adds the shared BF16 result and all-reduces the BF16
partial. To fuse this with an existing collective, pass
`finish_ar(grouped, rows, weights, shared)` as the `finish_ar` keyword.
It replaces **both** gather and all-reduce. It owns the returned output.
`rows[t, k] == -1` means no contribution. Never read padding in `grouped`.
The views expire at the next call; consume them on the current stream.

## Scheduling and memory

The persistent grid runs 512 CTAs of four waves. Each builds an M16 map.
Through 32 tokens a per-expert bitmap gives each route its ordinal. For
larger steps a lane reserves the row with an atomic. Each CTA finishes
placement before it can wait on an expert. FC2 tickets follow all FC1
producers for that M tile. The shared M32 pool works beside routed FC1,
then rejoins the routed queue. The control banks alternate across calls,
including graph replays at different sizes. Use one stream per workspace.

At T8, two waves per K partition run shared FC1 and combine FP32 partials
before SwiGLU. Routed FC1 alternates two K1024 activation panels while each
wave streams four K256 weight slots. Wider batches use K128 routed FC1
from T40. FC2 uses N768 at T16/40/48/56 and N1024 from T64.

`mirror=True` trades memory for IOD locality. It creates a second layout
with two identical copies per 16 KiB weight granule. Preparing both matrices
costs 1728 MiB per rank per layer plus alignment and selector tables. Original
weights remain live. T8 uses neither mirror. Warm every required plan before
graph capture; calibration runs only on first use of each mirror. Keep all
weights immutable and discard graphs before replacing a layer.

For benchmarking, keep the same router, collective, downstream operations
and graph boundaries on both sides. Exclude initialization, compilation,
packing and graph capture. Report the slowest rank per sample and separate
results for each live T. Do not compare a fused consumer with a different
standalone all-reduce as if only the expert kernel had changed.
