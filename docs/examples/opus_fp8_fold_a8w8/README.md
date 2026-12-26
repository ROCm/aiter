# Folded-fp8 GEMM for gfx1201 (RDNA4)

## The problem

A8W8 block-scaled GEMM is the standard quantized GEMM of DeepSeek-style inference: fp8 operands,
one fp32 scale per 128 elements of K, fp32 accumulation, bf16 output.

```
Y[m,n] = sum_kb ( sum_{k in kb} xq[m,k] * wq[n,k] ) * sx[m,kb] * sw[n,kb]
```

On CDNA3.5 (gfx950) that inner scaling is free: the scaled-MMA instructions
(`v_mfma_scale_f32_16x16x32_f8f6f4`) take the scale as an operand and apply it as part of the
multiply-accumulate. gfx1201 has no such instruction. The only 16x16x16 fp8 primitive on this part
is `v_wmma_f32_16x16x16_fp8_fp8_w32_gfx12`, which knows nothing about scales.

So on gfx1201 the scale has to be applied in software, per K block. That forces two things:

1. a per-block fp32 multiply of an intermediate, and
2. a **second accumulator** to hold the sum of the current block separately from the running total.

The second one is what hurts. An fp32 accumulator set for the 16-wave tile already fills the
256-VGPR-per-thread budget; two sets spill. Measured on the block-scale path this way: **164 TFLOP/s**
against 245 TFLOP/s for the same kernel with a single accumulator.

## What MXFP8 suggested

MXFP8 is fp8 with a per-32-element scale, and the whole point of it is that the scale lives *beside*
the data and gets applied for free. Take that idea one step further: if the scale is going to be
applied to the operand anyway, it may as well be applied **before** the operand becomes fp8.

That is folding. Instead of storing `xq = fp8(x / sx)` and a scale, store

```
Xf = fp8(xq * sx)         Wf = fp8(wq * sw)
```

which is the operand with the scale already baked into its bytes. The GEMM is then

```
Y[m,n] = sum_k Xf[m,k] * Wf[n,k]
```

a plain single-accumulator fp8 GEMM: no scale tensor, no scale register, no second accumulator, no
per-block multiply. Exactly the shape the hardware wants, and exactly the shape of MXFP8 with a
factor of 1.

The price is one extra fp8 rounding per operand, because `xq * sx` is no longer exactly representable
in fp8. Everything else is identical.

## What got built

**The GEMM** (`csrc/opus_gemm/opus_a8w8_fp8_fold_gfx1201.cu` and `csrc/opus_gemm/include/gfx1201/`). Written directly against OPUS tile primitives:
16x16x16 `v_wmma` fragments, LDS staging with a swizzle that avoids bank conflicts, a two-stage
software pipeline over K, optional split-K with a reduce kernel, and 80 pre-tuned tile shapes chosen
at compile time. Two weight layouts: row-major, and a pre-swizzled `[K/64, N, 64]` form that makes
the K block of BN rows one contiguous run (still selected for M <= 64 and N >= 4096; the BK=256
row-major tiles are faster for N in {2048, 2560, 4096}).

**The folding helpers** (`aiter/ops/opus/opus_fp8_fold_a8w8_gfx1201.py`).

| function | what it does |
|---|---|
| `prepare_weight_cfg(wq, ws, small_m_hint)` | fold the weight scale in, pick the layout, return `(W, cfg_id)` |
| `prepare_activation(xq, xs)` | fold the activation scale in |
| `gemm_a8w8_blockscale_prequantized(Xf, Wf)` | run the GEMM |
| `fold_scale(t, s, block=128)` | the raw folding primitive, range-checked |
| `wpack_weight(W)` | the pre-swizzle |

The kernel cannot tell a row-major weight from a pre-swizzled one, both are `[N, K]` bytes, so
pairing a weight with the wrong `cfg_id` reads the wrong data silently. `prepare_weight_cfg` returns
the tensor and the id together so that cannot happen.

**The caller does two things**: prepare the weight once at load, and fold the activation per call.
Where the activation gets folded matters a lot:

| M | fold inside the quantiser | separate `prepare_activation` pass |
|---:|---:|---:|
| 16 | 67 us | 183 us |
| 1024 | 583 us | 730 us |
| 4096 | 2580 us | 3475 us |

If the quantiser can emit `fp8(q*s)` directly it should: that rides along on a pass over data it
already touches. A separate pass has to read the quantised fp8 back, upcast, multiply, write again.

## What it costs in accuracy

Relative RMS on a 7168x5120 weight:

| comparison | value |
|---|---|
| kernel output vs the folded-operand fp32 product | 1.7e-03 (bf16 output rounding only) |
| folded vs block-scale product | 3.8e-02 (the extra rounding) |
| kernel output vs fp32 ground truth | 5.3e-02 (total) |

The block-scale product is itself 3.7e-02 from fp32 ground truth, so the two error sources are
independent and add in quadrature: 3.7^2 + 3.8^2 -> 5.3. Folding roughly doubles the error power
while keeping the answer within 5% of fp32.

`fold_scale` checks the range and raises rather than clipping when `|t*s|` would exceed the fp8
maximum of 448.

## Where the shapes and the reference numbers come from

The shape sets and every reference number in this document are taken from
[ROCm/aiter PR #2350](https://github.com/ROCm/aiter/pull/2350), which added gfx1201 measurements for
the Qwen3 model shapes to the aiter tuning tables. **That PR has since been closed**, so treat it as
a source of measurements rather than as something to merge; the numbers in its tables are still what
CK's blockwise GEMM reaches on this chip, and they remain the only gfx1201 block-scale reference in
the tree.

Using them means the comparison is like for like: same chip, same shapes, same precision contract,
and no re-benchmarking of a baseline this tree does not own. Every one of the 253 measured
shapes has a tuned row and beats those numbers.

## Where it stands

Measured on the 253 gfx1201 shapes that also have a reference number in those PR tables. Cold
weight, median of 11 rounds, same chip:

| | value |
|---|---|
| shapes faster than the reference | 253 of 253 |
| geomean speedup over those | 1.600x |
| best single shape | 2.90x |
| peak throughput | 258 TFLOP/s |

By M (geomean speedup, all shapes faster): 4097+ 34/34 at 1.87x, 1025-4096 28/28 at 1.78x,
257-1024 69/69 at 1.59x, 65-256 70/70 at 1.51x, M<=64 52/52 at 1.49x. The small shapes run in
15-40 us, where kernel launch and the cold weight read dominate and the arithmetic is under 5% of
the time; no tile choice moves them more than a few percent.

## Scope

This is a separate entry point. It is not wired into `gemm_a8w8_blockscale`'s libtype dispatch,
because it computes a different function: folded operands rather than in-kernel block scaling. That
operator is unchanged by this contribution, as is every other shared file. The only two files this
touches are `aiter/jit/optCompilerConfig.json` (registry entry) and `docs/index.rst` (a docs toctree).


## How to use it

```python
from aiter.ops.opus.opus_fp8_fold_a8w8_gfx1201 import (
    prepare_weight_cfg, prepare_activation, gemm_a8w8_blockscale_prequantized)

# once, at weight load.  small_m_hint is the smallest M this weight will serve: the
# pre-swizzled layout is only selected for M <= 64 and N >= 4096.
W, cfg = prepare_weight_cfg(wq, ws, small_m_hint=decode_batch)

# per call
X = prepare_activation(xq, xs)
Y = gemm_a8w8_blockscale_prequantized(X, W, cfg_id=cfg)
```

`docs/examples/opus_fp8_fold_a8w8/example_fp8_fold_a8w8.py` is a runnable version of the above: it prepares
the weight, times both ways of folding the activation, and checks the result against the
folded-operand product and against fp32 ground truth.

Run it with:

```bash
GPU_ARCHS=gfx1201 python3 docs/examples/opus_fp8_fold_a8w8/example_fp8_fold_a8w8.py
GPU_ARCHS=gfx1201 python3 op_tests/test_opus_fp8_fold_a8w8_gfx1201.py
```

## Files

| path | what |
|---|---|
| `csrc/opus_gemm/opus_a8w8_fp8_fold_gfx1201.cu` | the host router, the fold kernel, the reduce |
| `csrc/opus_gemm/include/gfx1201/` | the tile template, the kernel, the heuristics, the kid table |
| `csrc/opus_gemm/gen_fold_instances.py` | turns the tile list into instantiations and the kid table |
| `aiter/ops/opus/opus_fp8_fold_a8w8_gfx1201.py` | folding helpers and the GEMM entry point |
| `op_tests/test_opus_fp8_fold_a8w8_gfx1201.py` | self-contained correctness and timing test |
| `docs/examples/opus_fp8_fold_a8w8/` | this page and the runnable example |
| `aiter/configs/a8w8_blockscale_fp8_fold_*.csv` | tuned tables for the shapes that went into the global table |
| `aiter/configs/model_configs/a8w8_blockscale_fp8_fold_*.csv` | tuned tables per model, mirroring the reference PR's layout |
