# MHA v4

MHA v4 is the BF16-output attention path backed by explicit format, scale, packing, and sparse
dispatch metadata. Unsupported recipes fail instead of falling back to another attention engine.

The quantized MFMA kernels implement Fused-Softmax Attention
([arXiv 2611.09225](https://arxiv.org/abs/2611.09225)): a frozen row maximum with exact rollback,
Schraudolph's exponential folded into the score MFMA, a two-stage conversion of P, and the row sum
as an MFMA. Please cite the paper when building on these kernels or their softmax.

### Experimental gfx1201 Fused-Softmax Attention

On gfx1201 the default uses online softmax and BF16 probabilities. To experiment
with the RDNA4 adaptation of Section 4, set `AITER_MHA_V4_FUSED_SOFTMAX=1` before
the forward call or graph capture. This selects dense unmasked BSHD with D=128,
one KV split, no per-batch key lengths, E4M3 V and BF16, E4M3 or INT8 Q/K.
It accepts MHA and GQA with 2, 4, 8 or 16 query heads per KV head. Other
cases keep their existing kernels.

For dense fused BF16 Q/K and E4M3 V with equal query and key lengths,
the default scale is folded into Q once per query tile for at least 4,096 tokens.
The log2-scaled Q is rounded to BF16 before WMMA. This saves score
multiplications but can increase output and LSE error. Custom scales
keep the original Q. See [#10165](https://github.com/ROCm/aiter/pull/10165)
for the corresponding gfx942 optimization.

For block-sparse BSHD, use `AITER_MHA_V4_SPARSE_FUSED_SOFTMAX=1` separately.
The same operand and head restrictions apply. Each mask row starts at its
first selected key block. Empty rows return zero output and negative infinite
LSE. The 64x64, 256x64 and 256x128 masks are supported. The sparse flag does
not change Sol-Attn. For 64x64 masks with a multiple of 32 KV heads, retain online
softmax from 12,288 keys for BF16 Q/K and from 24,576 keys for FP8 or INT8
Q/K. Fusion did not consistently improve these long sequences.

Set `AITER_MHA_V4_SOL_FUSED_SOFTMAX=1` separately for Sol-Attn with
the same formats and block sizes. The selected tokens and pooled columns
share a single running softmax. Each pooled column contributes the mass
of the block it represents. The bitmap excludes blocks already processed.
The fused path supports optional Jensen correction. Tilt and multiple KV
ranges retain online softmax.

The first tile seeds a frozen log2 reference. When a tile exceeds it by more
than 32 bits, both running sums are rescaled by the same power of two.
For floating-point Q/K, the WMMA accumulator carries the exponential bias and
row offset. Unlike MX MFMA, ordinary WMMA needs software scaling. INT8
applies both after the integer dot. A BF16 Schraudolph proxy is narrowed to
E4M3 with a power-of-two scale per row per tile. WMMA consumes the rounded P
for both PV and the row sum. Only the reference adjustment is exact. Both
the output and the returned LSE can incur additional approximation error.
For a sparse row with a single selected key, normalization cancels the
probability scale in the output but the approximate LSE can still differ
from the exact logit. Leave sparse fusion off if accurate LSE is required.

## Scope

- Contiguous BF16 BSHD inputs with head dimension 128. Dense BF16 also supports 256
  on GFX950 and GFX1201. GFX950 supports 256 for dense MXFP4/6/8 as well.
- BF16 BSHD output.
- Dense, sorted block-sparse, and Sol-Attn inference.
- Each sparse and Sol-Attn row declares the KV tiles per sequence it can traverse (`lut_max`);
  the launcher refuses longer sequences instead of overrunning a staged LUT.
- Grouped-query ratios `1, 2, 4, 8, 16` (THD takes any `Hq % Hkv == 0`).
- Dense attention accepts per-batch key lengths via `seqlens_k` on all GFX950 rows,
  the BF16 Q/K rows on GFX942 and all supported dense rows on GFX1201. Lengths clamp to the
  padded key extent. Sparse attention does not accept per-batch key lengths.
- Log-sum-exp via `return_lse` wherever the selected manifest row declares `lse`. On GFX950 and
  GFX942 that is every row.
  The value is the log-sum-exp of the *quantized* scores, so its error tracks the row max at each
  format's score precision (~0.001 nats for BF16 Q/K, 36 for MXFP6, 153 for MXFP4, against 1418
  nats of range): safe for merging same-recipe ring chunks, wrong as an absolute quantity or across
  mixed recipes.
- Whole documents in THD via `cu_seqlens`, causal or not, for all-BF16 operands at head dimension
  256 on GFX950 and GFX1201: Q `[total, Hq, 256]` and K/V `[total, Hkv, 256]` for any `Hq % Hkv == 0`, one
  `cu_seqlens` for Q and K. Token offsets are 64-bit, so a pack may exceed 4 GiB.
- BSHD causal mask via `causal`, per token or in blocks of `causal_block` tokens, on GFX950 with
  `seqlens_k` and `return_lse`: MXFP4, MXFP6 and MXFP8 operands at head dimension 256, and MXFP4,
  MXFP6, MXFP8, FP8 and INT8/FP8 operands at head dimension 128.
- No backward, dropout, RNG state, or separate Q and K document lengths yet.

### GFX1201 dense and block-sparse forward

Pass contiguous BF16 Q, K and V in BSHD order. Dense attention supports
head dimensions 128 and 256. Block-sparse attention and Sol-Attn require 128.
The Triton kernel supports causal and noncausal attention, GQA, different query and
key lengths, a BF16 output buffer and optional FP32 LSE. It defaults to one KV split.
For dense attention, you can pass `seqlens_k` as a contiguous GPU int32 tensor with
one length per batch item. Each length is clamped to the padded K/V extent.
An empty prefix gives zero output and negative infinity for LSE.

```python
import torch
from aiter.ops.mha_v4 import AttentionFormat as F, mha_v4

out = mha_v4(q, k, v, F.BF16, F.BF16, F.BF16)
```

For `mha_v4_packed`, use the same formats and three `AttentionScaleMode.NONE`
values. For dense BSHD, pass `causal=True` for a bottom-right mask. This works
with BF16 at D=128 or D=256 and with the FP8 V formats below at D=128.
Causal calls use online softmax. Set `causal_block` to a positive number of tokens (default 1)
to let queries see their entire block. Positions before the first valid key
produce zero output and `-inf` LSE.

At head dimension 128, `mha_v4` and `mha_v4_sol` accept `F.BF16, F.BF16,
F.FP8_E4M3` for dense, block-sparse and Sol-Attn forward. Pass BF16 inputs
as usual. AITER quantizes V once per tensor. The attention kernel loads FP8
values by tile, converts them to BF16 for the PV dot product and applies the
FP32 descale once to the result. The output stays BF16. V does not affect LSE.

For `mha_v4_packed`, pass contiguous native E4M3 V, its single FP32 GPU descale,
and scale modes `NONE, NONE, F32_PER_TENSOR`. For Sol-Attn, pool the stored V
codes with `sol_prepare` so that `mean_v` shares V's dtype and scale.

At D=128, use `F.INT8, F.INT8, F.FP8_E4M3` for signed INT8 Q/K with FP8 V
in dense, block-sparse and Sol-Attn calls. The raw API takes BF16 inputs.
It estimates the common component of K on the GPU, subtracts it where the
upstream smoothing gate passes, and restores the shift to the exported LSE.
The kernel accumulates QK in INT32 and applies the Q and K scales before
softmax. Dense calls support KV splitting.

With `mha_v4_packed`, supply contiguous INT8 Q/K, E4M3 V and three FP32
per-tensor descales. Its LSE corresponds to the supplied keys. For Sol-Attn,
pass those same codes to `sol_prepare` to generate INT8 K means, FP8 V means
and optional E4M3 K variance.

For per-tensor FP8 at D=128, pass `F.FP8_E4M3` for all three operands.
Dense, block-sparse and Sol-Attn calls use the same K smoothing and LSE
correction as INT8. After smoothing, the raw API rotates Q and K with a
normalized Hadamard transform and quantizes each tensor separately.
QK uses FP8 inputs and FP32 accumulation. PV uses BF16 as above.
For packed calls, supply the rotated E4M3 Q/K codes, unrotated E4M3 V
and three FP32 per-tensor descales. MXFP8 scales are unsupported on GFX1201.

For BF16 attention with head dimension 256, `mha_v4` also accepts
THD inputs. Concatenate whole documents into Q `[total, Hq, 256]` and K/V
`[total, Hkv, 256]`. The number of query heads must be a multiple of the
number of KV heads. Pass a contiguous int32 GPU vector `cu_seqlens` with
the shared cumulative token offsets from zero through `total`. Repeated
offsets denote empty documents. Set `max_seqlen` to a positive upper bound
on document length. Each document attends only to itself. Set `causal=True` to
let each query see its own token and earlier tokens in that document.
The mask restarts at each document boundary. Output has the
shape of Q, and optional LSE has shape `[Hq, total]`. Omit `block_mask` and
`seqlens_k` for THD.

Dense BSHD and THD accept `kv_splits` with or without a causal mask. The default
is 1. Request more splits to process disjoint key ranges in parallel, or use
`kv_splits="auto"` for the existing AITER heuristic. Each split writes FP32
output and LSE partials for `lse_merge`. Empty ranges contribute zero weight.
BSHD accepts `seqlens_k` and allows one split per 64 padded keys at D=128
or 32 at D=256, with a minimum of one. Sparse attention uses one split.

For block-sparse attention, pass a boolean `block_mask` on the same device.
A true entry selects one KV block for the corresponding query block. The
default tile is 256×64. Pass `block_tile=(64, 64)` for finer control or
`block_tile=(256, 128)` for masks and packed LUTs with 128 keys per column.
Each 128-key column is processed in two 64-key steps. All three geometries
mask the partial final block, so pass the original K/V tensors without
padding. In ordinary block-sparse mode an empty row returns zero output
and negative infinity for LSE.

Sol-Attn uses the same three tile sizes. It computes selected blocks exactly
and adds one mean K/V pair per remaining block, weighted by its token count.
Both passes share a single softmax. An empty selection uses all the block
means. The optional LSE includes both passes.

```python
from aiter.ops.mha_v4 import mha_v4_sol

out, lse = mha_v4_sol(
    q, k, v, F.BF16, F.BF16, F.BF16,
    beta=0.4, block_tile=(256, 128), return_lse=True,
)
```

For a fixed selection, supply `block_attn_mask` to `sol_prepare` and pass
its LUT, means and bitmap together to `mha_v4_packed`. Use the same tile
sizes for both calls. To split the Sol-Attn softmax into ranges, pass
`kv_range_tokens` to `mha_v4_sol` or `mha_v4_packed`. Use a multiple of 32 KV
tiles (2048 tokens for 64-key tiles or 4096 for 128-key tiles). The default
of zero keeps one range. Selection stays global. Each range combines exact
and pooled blocks, then the kernel merges their softmax states in FP32
without another launch. The final range may be short.

For a low-rank correction to pooled values,
pass `sol_tilt=(rank, k_plane_stride_bytes, params)` to `mha_v4_packed`.
The correction leaves the pooled logits, exact blocks and LSE unchanged.

Use the contiguous plane-zero views returned by the following producers.
Keep all factor planes in the same allocation as their means. A clone of
just the mean loses them. Ranks 1 through 64 are supported. The producers
require one KV head per query head.

| Q/K | V | Factor and parameter producers |
|---|---|---|
| FP8 | FP8 | `sol_tilt_factors` returns both means and the complete `sol_tilt` tuple |
| INT8 | FP8 | `sol_tilt_planes` and `sol_tilt_valu_params(planes, q_descale, k_descale)` |
| BF16 | BF16 or FP8 | `sol_tilt_planes` and `sol_tilt_scaled_params(planes, planes.v_plane_stride)` |

For the optional Jensen correction, set `k_variance=True` in `sol_prepare`.
Pass the returned `mean_k_var` to `mha_v4_packed`. This adds half the
scaled score variance to each pooled logit. Exact blocks do not change.
The kernel rounds squared queries to BF16 for this extra dot product.

GFX1201 uses raster dispatch by default. Set `sorted_dispatch=True` for
Sol-Attn. Rows that select at least 90% of the KV blocks start first.
The other rows stay grouped by head, longest first. For sparse and
Sol-Attn calls, `AITER_MHA_V4_WORK_ORDER` can select `lpt`, `head`,
`head-promoted` or `raster`. An explicit `sorted_dispatch=False` keeps
raster dispatch. The order changes no attention values.

```python
# Ordinary block-sparse example with 512 queries and 256 keys, shared across heads.
mask = torch.tensor([[[True, False, True, False], [False, True, False, True]]],
                    device=q.device).expand(q.shape[0], -1, -1)
out = mha_v4(q, k, v, F.BF16, F.BF16, F.BF16, block_mask=mask)
```

Use the packed LUT API below to reuse a mask. Omit the mask for dense
attention to avoid building and traversing a full LUT.

### CDNA recipes

Supported GFX950 recipes. Every recipe is available in both dense and sorted-sparse mode with the
same V packing and scale modes, and every Sol-Attn row uses that packing too.

| Q/K | V | Modes |
|---|---|---|
| BF16 | BF16 | dense, sparse, Sol-Attn |
| BF16 | FP8 | dense, sparse, Sol-Attn |
| INT8 | FP8 | dense, sparse, Sol-Attn |
| MXFP8 | FP8 | dense, sparse, Sol-Attn |
| FP8 | FP8 | dense, sparse, Sol-Attn |
| FP8 | MXFP6 | dense, sparse, Sol-Attn |
| MXFP6 | FP8 | dense, sparse, Sol-Attn |
| MXFP6 | MXFP6 | dense, sparse, Sol-Attn |
| MXFP6 | MXFP4 | dense, sparse, Sol-Attn |
| MXFP4 | MXFP4 | dense, sparse, Sol-Attn |

GFX942 ships BF16/BF16, BF16/FP8, and per-tensor FP8/FP8 and INT8/FP8, each in all three modes.

MXFP4 Q/K requires MXFP4 V. The FP8-V variant is retired.

On CDNA, head dimension 256 exists only for all-BF16, all-MXFP4, all-MXFP6 and MXFP8 (FP8 V) operands,
dense, on GFX950. Every other recipe, sorted sparse, and GFX942 reject it. All-BF16 also has the
THD rows there, which exist at no other head dimension.

## Ownership

`aiter.ops.mha_v4` owns:

- `AttentionFormat`, `AttentionScaleMode`, and `AttentionPack`;
- raw recipe selection and validation;
- dense/sparse/Sol-Attn manifest dispatch and the geometry queries (`mha_v4_block_tile`,
  `mha_v4_block_tiles`, `mha_v4_kv_tile`, `mha_v4_operands`);
- `mha_v4`, `mha_v4_sol`, `mha_v4_sol_prequantized`, and `mha_v4_packed`;
- final launch wrappers that rebuild packed views.

`aiter.ops.mha_v4_quant` owns:

- rotation and quantization producers;
- packed-buffer allocation and sizing;
- MXFP4/MXFP6 layout constants;
- `mxfp4_k_view`, `mxfp6_k_view`, `mxfp4_v_view`, `mxfp6_k_view_hd256`, and
  `mxfp8_k_view_hd256`.

The dependency is one-way: `mha_v4` imports `mha_v4_quant`. The entrypoint re-exports the
established producer API for compatibility, but new implementation-facing code should import
producers from `mha_v4_quant`.

Q, K, and V remain separate custom ops so distributed runtimes can overlap preprocessing with
communication. Nonstandard layouts cross custom-op boundaries as contiguous raw buffers and are
rebuilt only at the launch boundary.

### Producer Backends

Backend choice is private to `mha_v4_quant`; recipe selection does not branch on it.

| Producer | Backend |
|---|---|
| Per-tensor INT8/FP8 | Triton |
| Rotated FP8 and FP8 V | Triton |
| Canonical MXFP6 V | Triton |
| MXFP8/MXFP6/MXFP4 Q and K | HIP `module_mha_v4_quant` |
| FP6-P MXFP6 V | HIP `module_mha_v4_quant` |
| FP6-P MXFP4 V | HIP `module_mha_v4_quant` |

No manifest row consumes canonical MX V: every MXFP6-V and MXFP4-V row selects the FP6-P pack.
`quantize_v_mxfp6` is retained only as the reference the FP6-P layout test permutes against.

## APIs

Use `mha_v4` for BF16 inputs and canonical preprocessing:

```python
output = mha_v4(
    query,
    key,
    value,
    q_format=AttentionFormat.MXFP6,
    k_format=AttentionFormat.MXFP6,
    v_format=native_fp8_format(),
    block_mask=None,
)
```

Use `mha_v4_packed` when preprocessing is external or overlapped:

```python
output = mha_v4_packed(
    packed_query,
    packed_key,
    packed_value,
    q_scale,
    k_scale,
    v_scale,
    q_format,
    k_format,
    v_format,
    q_scale_mode,
    k_scale_mode,
    v_scale_mode,
    v_pack=AttentionPack.DEFAULT,
)
```

Formats and scale modes are independent manifest dimensions. Tensor dtype, shape, stride, and
storage validate a selected row; they never select one. Omitting raw scale modes selects the
canonical recipe from `scale_modes_for_formats()`; supplying them requires all three modes and
selects another explicitly supported recipe such as MXFP8.

Pass `cu_seqlens` to `mha_v4` for documents concatenated along the token axis (THD):

```python
output, lse = mha_v4(
    query,  # [total_tokens, Hq, 256]
    key,  # [total_tokens, Hkv, 256]
    value,
    *(AttentionFormat.BF16,) * 3,
    cu_seqlens=cu_seqlens,  # int32 [batch + 1], shared by Q and K
    max_seqlen=max_seqlen,  # the longest document
    causal=True,
    return_lse=True,  # [Hq, total_tokens]
    kv_splits="auto",
)
```

The manifest's `mode` 3 rows serve it, one per `mask`. `kv_splits` slices each work-group's key
walk inside the one launch on rows declaring `kv_range`, and the slices are merged by their LSE
like the dense key ranges; a slice keeps at least 256 keys of the longest document's walk. The
partials are FP32. On a row declaring `pair_split`, a causal pair's 2-5 slices run on one more
work-group than slices when that fits the device's CUs, which the launcher passes in.

Pass `causal` without `cu_seqlens` to mask BSHD operands:

```python
output = mha_v4(
    query,  # [batch, Sq, Hq, 256]
    key,  # [batch, Sk, Hkv, 256]
    value,
    *(AttentionFormat.MXFP4,) * 3,
    causal=True,
    causal_block=1,  # tokens per block; a query sees all of its own block
    kv_splits="auto",
)
```

The mask is aligned to the bottom right, as flash-attn's: the queries are the last `Sq` positions
of the keys (of each batch's `seqlens_k`, when given), so query `i` stands at key position
`p = i + Sk - Sq` and sees keys `[0, (p // causal_block + 1) * causal_block)`. A query before the
first key outputs 0 with an LSE of `-inf`. The manifest's `mode` 0 rows with `mask` 1 serve it.
They start their heaviest query tiles first, and `kv_splits` slices each work-group's key walk
inside the one launch on rows declaring `kv_range`, never folded into the batch as the dense
per-tensor recipes' key ranges are: MX operands are packed per tile. The partials are BF16.

Without `causal`, `kv_splits` slices a dense call of the head-dimension-256 MX operands the same
way: on the causal row, under a block holding every key, which masks nothing. That needs `Sq <= Sk`
and neither `seqlens_k` nor `block_mask`; `"auto"` stays whole where it does not hold. A key length
that is not whole KV tiles then ends on a tile of the approximate softmax, where the unsplit call
runs the exact one.

## Packed Layouts

MX producers return contiguous raw buffers when the ASM layout is not representable as an ordinary
contiguous tensor. Rebuild logical views with the helpers in `mha_v4_quant` immediately before
calling `mha_v4_packed`.

MXFP4 V uses E2M1 values with one E8M0 scale per `(channel, 32-token)` block. Each 128-token tile
contributes 8,192 data bytes and 512 scale bytes. The data buffer includes 64 bytes of launch slack.

At head dimension 256 the MXFP4 producers run the hd128 kernels on a `[B, S, 2H, 128]` view, so
each tile carries twice the data and scale bytes and the slack doubles to 128 bytes. The Hadamard
acts on each 128-wide half independently, which keeps it orthogonal and Q.K^T unchanged.

hd256 MXFP6 reuses the hd128 MXFP6 producers the same way, then byte-gathers each pair of 128-token
hd128 K/V records into two 64-token hd256 records: K 13,312 bytes (row stride 208) with its K-scale
tail inside the record, V 12,288 bytes (row stride 192), V scales 1,024 bytes per 128 tokens.

hd256 MXFP8 keeps Q and V natural BSHD (Q from the hd128 producer on the half-head view) and packs
K into one 17,408-byte record per 64 tokens (row stride 272): 16 KiB of data in the FP8 MFMA lane
order, then the same 1 KiB K-scale tail as MXFP6. `mxfp8_k_view_hd256` rebuilds the BSHD view.

E8M0 Q and K descales are contiguous `[B, S, H, D / 32]`, as the producers write them, and the
launcher rejects any other strides: no kernel reads a descale's token stride, and most derive every
scale address from the head counts. The hd128 64x64 sparse and Sol-Attn MXFP8 and MXFP4 rows read
K scales head-major instead, one run of whole 64-token tiles per `(batch, KV head)`, so the
launcher relays them out on every call into a zeroed buffer with the same slack; callers always
pass the producer layout. hd128 MXFP6 K carries its scales inside the K records, and its descale
is not read.

`AttentionPack.DEFAULT` is the canonical V token order. `AttentionPack.V_FOR_FP6_P` selects the V
token order that FP6-P and FP4-P consumers require, and a row's packing no longer depends on the
mode: dense and sparse rows for the same recipe select the same pack. Numeric format and consumer
pairing remain separate dispatch contracts even when the physical V layout is identical.

Changing a custom op's output shape or packed layout requires a versioned custom-op name.

## Sparse Contract

Raw callers pass an optional boolean `block_mask`:

- shape `[B, H, Qtiles, KVtiles]` or `[B, Qtiles, KVtiles]` with head broadcast;
- geometry `block_tile`, defaulting to the recipe's own: on gfx950 256x64 for BF16 and BF16/FP8
  Q/K and 256x128 for the rest, on gfx942 and gfx1201 256x64 by default;
- gfx950 also ships 64x64 sparse and Sol-Attn rows for FP8, INT8/FP8, BF16, BF16/FP8, MXFP8,
  FP8/MXFP6, MXFP6, MXFP6/MXFP4, MXFP4 (the MX V rows in FP6-P order) and MXFP6/FP8;
- gfx942 ships 64x64 sparse and Sol-Attn rows for FP8, INT8/FP8, BF16 and BF16/FP8.

The geometry is a property of the manifest row, so the rows no longer agree on one KV tile per
arch. Ask `mha_v4_block_tile(mha_v4_operands(...), mode)` or `mha_v4_block_tiles(...)` with the
operands being launched; `mha_v4_kv_tile()` without operands raises where the rows disagree rather
than returning a tile the mask may not match.

Packed callers pass all or none of the int32 LUT triple: `kv_block_indices`, `lut_start`, and
`lut_count`, and with it the `block_tile` the LUT was built for. It is required: a LUT holds block
numbers, not their size, so one read at another KV tile attends to the wrong keys with every index
still in range, and a default that moves with the manifest would do exactly that to an old LUT.
LUT/work-table rows are per query head, including under GQA. Dense uses manifest `mode=0`; sorted
sparse uses `mode=1` and a separate launcher/code object. A row declaring `ragged_kv` accepts a key
length that is not a multiple of its KV tile; the others refuse it.

Each LUT row lists distinct KV blocks in ascending order, as `block_attn_mask_to_ragged_lut`
builds it. The kernels stage a row in a region sized for the key length's blocks, so a row that
repeats a block can overrun it, and they finish at the partial last block, so a block listed after
it is never visited.

An empty sparse row is valid and writes a zero output tile. Set `AITER_MHA_V4_VALIDATE_LUT=1` for
device-side validation of each row's start, count and indices, including that they ascend; it
synchronizes and is disabled by default.

Dense and sparse code objects may use different reduction schedules. Compare their outputs with a
strict numerical tolerance or cosine threshold, not bit equality. Comparisons between two launches
of the same code object may remain exact where determinism is part of the test.

## Sol-Attn Contract

Sol-Attn (arXiv 2607.24027) is manifest `mode=2`. It runs the same block-sparse exact pass as
`mode=1`, then a second pass over pooled per-block K/V that masks off the blocks the LUT already
covered, so a below-threshold block contributes its zeroth-order term instead of nothing. Both
passes share one online-softmax state, and `return_lse` reports that one softmax.

Raw API: `mha_v4_sol(..., beta=0.4)`. It takes no selection, because routing has to see the
quantized K the kernel will read; `beta` sets the per-query-tile threshold at
`mean_j(proxy) + beta * std_j(proxy)`, so it selects a block density rather than a block count.
It always uses the canonical scale modes, and applies `mha_v4`'s K-mean smoothing: the shared
component is a constant shift of every score in a query row, pooled columns included, and of every
block's routing proxy for a query tile, so neither the output nor the selection sees it, and the
exported LSE is corrected for it as in `mha_v4`. A packed K pools from its unshifted source, so
`sol_prepare(k_shift=...)` takes the shift its quantizer removed. It serves every recipe with a
mode-2 row except MXFP8, whose formats are FP8's; MXFP8 runs through the packed API.

Packed API: the LUT triple plus `mean_k`, `mean_v`, and `block_bitmap`, all set or all omitted, and
rejected without a LUT triple. `aiter.ops.triton.attention.utils.sol_prepare()` produces all
of them from one selection, either routed from `beta` or supplied as `block_attn_mask`, so the
bitmap and the LUT cannot disagree. A supplied mask changes only the LUT and the bitmap; the
unselected blocks are still swept from the pooled K/V, which is what separates Sol-Attn from a
`mode=1` launch over the same mask. The pooling block is the row's KV tile and is not passed to the
kernel, so pool at `mha_v4_block_tile()`'s answer.

Pooled scales: a per-tensor or per-channel descale survives pooling over the sequence, so BF16,
BF16/FP8, FP8, and INT8/FP8 leave `mean_k_scale` and `mean_v_scale` unset. An E8M0 1x32 operand
pools in dequantized space and is requantized, so its pooled scale must be passed: an MXFP4 or
MXFP8 K passes `mean_k_scale`, and an MX V recipe passes `mean_v_scale`. The requirement is
checked against the scale modes, because an unset slot means "read the source scale", not
"error". An MXFP6 K is the exception: its packer stores each 128-token tile's scales inside the
tile's record, and the kernel reads the pooled scales from `mean_k`'s and `mean_k_var`'s records,
so the launch ignores `mean_k_scale` and `mean_k_var_scale` there and checks instead that
`mean_k` and `mean_k_var` are views of whole records with the packer's 256-byte slack behind
them. `sol_prepare()` still returns those scale images, which `sol_jensen_cap()` and
`sol_tilt_planes()` work from. MXFP6/FP8's V descale is per channel, so it passes no pooled scale
at all. MX operands are not element addressable, so name them in `k_packed_format` /
`v_packed_format` and pass the pre-quantization tensors as `k_source` / `v_source`; FP6-P V rows
take `mxfp4_fp6_p` or `mxfp6_fp6_p`, and MXFP6/FP8's FP8 V needs neither. A pooled V keeps V's
128-token packing whatever the KV tile, so at 64x64 its scale image covers the pooled rows rounded
up to 128.

Rows declaring `sorted` launch over a work table ordered by `lut_count` (`sorted_dispatch`), as
sorted-sparse rows always do. A 256-row query tile reuses each K/V tile enough that load balance
decides, so its table is longest first (Sol-Attn in four levels of the KV length). A 64-row tile
leans on neighbouring tiles sharing a head's K/V in L2, so its table starts every tile with at
least 90% of the KV tiles in its LUT, head by head, then runs the heads in raster order, longest
first within each. `AITER_MHA_V4_WORK_ORDER=lpt|head|head-promoted|raster` overrides the order per
call. The order changes only scheduling, and the output is bitwise identical either way.
`kv_range_tokens` splits the softmax into LSE-merged key ranges on rows declaring `kv_range`.

Prequantized API: `mha_v4_sol_prequantized(q, k, v, q_descale, k_descale, v_descale, q_format,
k_format, v_format, beta=0.4)` runs `mha_v4_sol` on operands quantized beforehand, as Attention
A2A's input hop delivers them, without BF16 Q/K/V. It serves `MHA_V4_SOL_PREQUANTIZED_RECIPES`,
the mode-2 recipes with an MX operand: MXFP4, MXFP6, MXFP6/MXFP4, MXFP6/FP8 and FP8/MXFP6, MX V in
FP6-P order. Each operand comes as `mha_v4_sol`'s quantizer writes it: an MX Q row-major with the
softmax multiplier folded in, an MX K or V as `mxfp4_k_view`, `mxfp6_k_view`, `mxfp4_v_view` or
`quantize_v_mxfp6_fp6_p` returns it at the call's real key length, starting at a batch's first
tile record of a buffer that holds all of them. An MX operand routes and pools on block means
`sol_attn_pool_mx_qkv` (`aiter/ops/triton/attention/sol_attn_pool_mx.py`) takes from its codes,
which carry the codes' rounding; an FP8 operand routes and pools on its codes, as in `mha_v4_sol`.
hd128 MXFP6 K's scales are those in its records' tails (record offset 16,384): the pooling and the
launch both read the tail, and the `[B, S, H, 4]` scale image is passed through unread, so a
producer must write the tail, and the image only has to exist with that shape. K must arrive
unsmoothed, as the A2A sender quantizes it: `mha_v4_sol`'s K-mean smoothing corrects the LSE
with the BF16 Q, which a receiver does not hold. `return_lse` is then exact; a smoothed K gives
the same output but the smoothed K's LSE. CUDA-graph trees (`torch.compile`'s "reduce-overhead")
are not supported here: they copy only a graph input's view extent, and the K/V views end before
their last tile record, which the pooling and `mha_v4_packed`'s launch both read. The pooling
alone takes the raw K/V buffers and is safe under them.

## Compile And ABI Rules

1. Keep Q, K, V preprocessing and ASM launch behind separate custom ops.
2. Pass exotic layouts across custom-op boundaries as contiguous raw buffers.
3. Fake implementations must expose exact output shapes and dtypes.
4. Version custom-op names when output shape, packed layout, or ABI changes.
5. Preserve `Optional[T]` in public/fake/custom-op declarations; `T | None` caused a measured
   Inductor regression.
6. Do not infer dispatch from tensor metadata or redirect unsupported recipes.

## Validation

Run `python3 op_tests/test_mha_v4.py` and `python3 op_tests/test_mha_v4_sparse.py` for entrypoint
changes; CI runs them as scripts, not under pytest. Sol-Attn routing or pooling changes also need
`pytest op_tests/triton_tests/attention/test_sol_prepare.py`, and pooling from MX codes
`pytest op_tests/triton_tests/attention/test_sol_attn_pool_mx.py`. Quantizer/layout changes additionally
require byte-level checks at aligned and ragged sequence lengths, eager/fullgraph parity, allocator
churn, and downstream-consumer coverage. Kernel performance changes require the relevant retained
model captures and balanced multi-GPU target-shape benchmarks.

`_KEY_LENGTHS_CAPABLE_QV` is a claim about the deployed dense objects, keyed on
`(q_format, v_format)` alone -- a new object for an already-claimed pair inherits the claim without
being rebuilt, and answers stay plausible because the feature is simply ignored. The suite
disassembles every claimed row rather than trusting the table. LSE is claimed per row instead, by
the manifest's `lse` column.

Key implementation locations:

- Python dispatch: `aiter/ops/mha_v4.py`
- Producers and layouts: `aiter/ops/mha_v4_quant.py`
- HIP quantization: `csrc/kernels/mha_v4_quant.cu`
- Host launcher: `csrc/py_itfs_cu/asm_mha_v4_fwd.cu`
- Manifests and binaries: `hsa/<arch>/fmha_v4_fwd/`
