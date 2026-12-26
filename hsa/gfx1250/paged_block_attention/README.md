# gfx1250 paged block attention

`aiter.paged_block_attention_asm()` runs these kernels: the attention of a drafted
block of 8 tokens over its paged prefix (sliding window) and over the block itself,
without a causal mask. The Muse Spark DFlash2 draft uses it; the shape below is one GPU
of TP4.

## Shape

BF16 `q`, `k`, `v`, caches and output. 16 query heads, 2 KV heads, head dim 128, page
64, caches `[pages, 64, 2, 128]`. gfx1250 B0 or later.

## Kernels

| Code object | Batch | Row tiles | KV splits | Workgroups |
|---|---|---|---|---|
| `pa_dflash2_bf16_d128_page64_mt1` | 1-2 | 1 | 8 | `batch * 64` |
| `pa_dflash2_bf16_d128_page64_mt1` | 3-8 | 1 | 4 | `batch * 32` |
| `pa_dflash2_bf16_d128_page64_mt2` | 9-16 | 2 | 4 | `batch * 16` |
| `pa_dflash2_bf16_d128_page64_large_mt2` | 17 and more, except multiples of 128 | 2 | 1 | `batch * 4` |
| `pa_dflash2_bf16_d128_page64_large_mt4` | positive multiples of 128 | 4 | 1 | `batch * 2` |

A KV head has 64 (query row, query head) rows in 4 row tiles of 16. A workgroup owns
`row_tiles` of them, so different workgroups write different output rows. With KV
splits, several workgroups share the window. The last wave to arrive reuses its own
partial from registers and reads the other splits in the same launch. It always
reduces in split order.

The `large` kernels step by whole pages without splitting the window or reading
rows outside it. At batch 64 and for batches not divisible by 8, MT2 places
the two readers of each KV head 8 workgroups apart for XCD-local reuse. A
workgroup keeps its original position if the swap would cross the grid boundary.
MT4 reads each KV head once and groups both heads of a request on the same XCD.
Its grid fills the 256 WGPs in complete rounds at multiples of 128 requests.
Other unsplit batches keep MT2 to avoid slowing down uneven prefix lengths.

## Launch and ABI

Use the matching Python wrapper and rebuild `module_paged_block_attention_asm` when
updating the code objects. The old split-counter buffer is too small for this layout.

- Grid `(batch, 8 / row_tiles, splits)`, block `(128, 1, 1)`: four wave32.
- 120 bytes of arguments, all preloaded: `KernelArgs` in
  `csrc/py_itfs_cu/asm_paged_block_attention.cu`. At byte 64, split kernels take the
  partials pointer and the unsplit kernel takes the batch size as a `uint64_t`.
- 278528 bytes of LDS, 1024 VGPRs: one workgroup fills a WGP.
- KV splits only: FP32 partial sums, `640 * splits` words for each of the `batch * 32`
  waves, without initialization; and one int32 counter every 32 words (128 bytes)
  to avoid contention between unrelated atomics. Allocate `batch * 32 * 32` int32
  words or more, initially zero. A launch leaves the counters at 0. Launches that
  overlap need different counters.
- The kernels prefetch up to 8 KB of a `block_tables` row, bounded by the row stride.
  That range must be mapped.

## Numerics

The running softmax keeps a reference exponent a row, which moves when `log2` of a
probability would exceed 32. The order of the sums differs from other implementations,
so the last BF16 bits can differ.

The ASM source and its build script are maintained separately and are not distributed
with AITER.

## Tests

```
pytest op_tests/test_paged_block_attention_asm.py
python op_tests/test_paged_block_attention_asm.py --bench --batch 1 8 64
```
