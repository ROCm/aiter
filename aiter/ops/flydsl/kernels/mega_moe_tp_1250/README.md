# Single-launch gfx1250 TP4 MoE decode

`aiter.ops.flydsl.mega_moe_tp_1250.MegaMoeTP1250` is an opt-in path for
replicated decode inputs. Each call to `layer(x, gate, bias, residual, norm)`
launches one persistent grid per rank. That grid computes the router projection,
biased sigmoid top-4, placement, routed and shared experts, weighted gather,
TP all-reduce, residual add, Gemma RMSNorm and MXFP8 conversion. There is no
second kernel, host callback or framework collective between these stages.
Graph capture is optional. The gfx950 dispatcher is unchanged.

Use four idle 256-CU gfx1250 devices on the same host with direct peer access,
one process per device. One device is supported for local shard validation.
Set the current device and initialize the process group before constructing
the layer. All ranks must use the same replicated inputs, sizes and call order;
only the expert weights differ by rank. The grid needs two resident CTAs per CU.
Do not run it alongside other work that can prevent full-grid residency.

## Inputs

- The activation is contiguous BF16 `[T, 6144]`, where `T` is one of
  `8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 256`. Do not divide
  `T` by four. Each rank has an intermediate width of 768.
- `gate` is BF16 `[128, 6144]`, `bias` is FP32 `[128]`, `residual` is BF16
  `[T, 6144]` and `norm` is the BF16 `[6144]` offset in `1 + norm`.
  All tensors must be contiguous, aligned to 16 bytes and on the local device.
  The router rounds logits to BF16, selects by `sigmoid(logit) + bias` and
  normalizes the four **unbiased** scores. The shared expert gets every token.
- Use 128 MXFP4 routed experts and one MXFP8 E4M3 shared expert. Each
  weight group is `(gate_up, gate_up_scale, down, down_scale)`. Logical
  matrices have shapes `[E, 1536, 6144]` and `[E, 6144, 768]`. Pack two
  FP4 values per byte along K. Use one E8M0 scale per 32 values along K.
  Retain the leading dimension for the shared expert.

Starting from raw per-rank weights with gate rows before up rows:

```python
import torch
from aiter.ops.flydsl.mega_moe_tp_1250 import MegaMoeTP1250
from aiter.ops.shuffle import moe_shuffle_weight_scale

def pack(w1, s1, w2, s2):
    e = w1.size(0)
    first = moe_shuffle_weight_scale(
        w1, s1, e, gate_up=True, is_guinterleave=True, allow_relayout=False
    )
    second = moe_shuffle_weight_scale(w2, s2, e, allow_relayout=False)
    return tuple(t.view(torch.uint8) for t in (*first, *second))

layer = MegaMoeTP1250(pack(*routed), pack(*shared), group=tp_group)
try:
    layer.prepare([x.size(0)])  # collective setup, outside timing and capture
    q, carry, scales = layer(x, gate, bias, residual, norm)
    layer.check_errors()       # collective diagnostic, outside timing and capture
    # Consume the borrowed outputs before the next call or close.
finally:
    layer.close()              # collective; retire any graphs first
```

`q` is E4M3 `[T, 6144]`, `carry` is the BF16 residual output of that shape,
and `scales` is E8M0 `[T, 192]` (raw uint8 on torch versions without that
dtype). The FP32 residual sum feeds normalization with epsilon `1e-6`. The
normalized values round to BF16 before quantization in groups of 32.
`layer.routes(T)` exposes the last full call's unscaled gates and IDs.

If the caller already owns `[T, 4]` FP32 weights and int32 expert IDs,
call `layer.prepare([T], precomputed=True)` and then
`y = layer.forward_ar(x, topk_weights, topk_ids)`. This specialization
starts with the supplied routes and stops at the BF16 all-reduce. It also
launches just one grid. Invalid IDs are dropped; repeated IDs keep separate
slots. Neither entry accepts a separate reduction callback.

Construction maps peer inboxes; `prepare` compiles the requested plans and
prepares any replicas. Warm each entry and plan eagerly before capturing it.
Use one stream per instance. All outputs are views into the workspace, valid
until the next call. `poll_errors()` reads the local sticky timeout bits;
`check_errors()` checks every rank and rejects the entire layer on failure.
Discard results from every rank if any rank times out.

## Scheduling and memory

The persistent grid runs 512 CTAs of four waves. The router uses eight K
splits through T128, four at T256. Disjoint CTAs quantize the inputs for
the shared expert and start its GEMMs during routing. Placement keeps the
BF16 input in registers, quantizes it to FP4 once and writes the four rows.
Each CTA builds an M16 map.
Through 32 tokens a per-expert bitmap gives each route its ordinal. For
larger steps a lane reserves the row with an atomic. FC2 tickets follow
all FC1 producers for that M tile. The shared M32 pool rejoins the routed queue.

At T8, two waves per K partition run shared FC1 and combine FP32 partials
before SwiGLU. Routed FC1 alternates two K1024 activation panels while each
wave streams four K256 weight slots. Wider batches use K128 routed FC1
from T40. FC2 uses N768 at T16/40/48/56 and N1024 from T64.

Free workers consume ready FC2 stripes (768 or 1024 columns) without a grid
barrier. Each wave accumulates four weighted FP32 contributions, rounds to
BF16, doubles the result, then adds the unscaled shared row. The CTA sends
four rows of the stripe directly to all inboxes and publishes one 64-bit
epoch tag per destination, after draining its system-scope stores. Row
owners wait for all contributing stripes, sum BF16 partials in rank order
in FP32 and round to BF16.

The inbox uses 24 MiB of payload plus 32 KiB of tags per rank at TP4. Strides
use capacity, not live T. A sender cannot enter epoch `e+2` until it has
received `e+1` from every rank, which means all ranks have retired `e`.
Two banks suffice even when alternating sizes. Epoch advancement is on device.

`mirror=True` trades memory for IOD locality. It creates a second layout
with two identical copies per 16 KiB weight granule. Preparing both matrices
costs 1728 MiB per rank per layer plus alignment and selector tables. Original
weights remain live. T8 uses neither mirror. Keep weights immutable.

## Validation

From the repository root, first validate a shard, then run on four idle GPUs:

```bash
python -m pytest -q --noconftest tests/test_mega_moe_tp_1250.py
test_file=op_tests/multigpu_tests/test_mega_moe_tp_1250.py
python "$test_file" --tokens 8 16 64 256 --profile
torchrun --standalone --nproc-per-node=4 "$test_file" --all-shapes --profile --bench
torchrun --standalone --nproc-per-node=4 "$test_file" --all-shapes --mirror --profile --bench
```

`--profile` requires GPU activity tracing and asserts one GPU kernel per
warmed eager call on each rank. The test checks mixed-size graph replays
against eager results. `--bench` reports the median of five replays of
20 calls, taking the slowest rank per replay. Reference and setup collectives
are outside both capture and timing. Add `--precomputed` to test the shorter
BF16 interface separately; its timings do not include the router or norm.
