# gfx950 sparse MLA PP

Call `aiter.ops.asm.mla_pp.try_mla_pp` on gfx950:

```python
from aiter.ops.asm.mla_pp import try_mla_pp

result = try_mla_pp(
    q, kv, indptr, indices, q_scale, kv_scale, out=None,
    return_lse=True, scale=softmax_scale, decode=True,
)
```

Use `decode=True` for independent single-token requests.
Use the default `decode=False` for prefill.
The same query count can describe either workload.
The helper returns `None` for unsupported layouts or a missing code object.
Otherwise it returns BF16 output and optional FP32 log-sum-exp (LSE).

- Use contiguous FP8 E4M3FN Q with shape `[queries, 32, 512]`.
  The query count must be between 1 and 131,072.
- If you supply `out`, use a contiguous BF16 tensor with the same shape as Q.
  Do not overlap any input with `out`.
- Use flat KV rows with 512 FP8 values and a row stride of 512 to 16,368 bytes.
  PP also accepts the same bytes as `uint8`. Align each row, Q and output to 16 bytes.
- Use contiguous int32 CSR offsets and IDs. Supply valid, nondecreasing offsets.
  Use fewer than `2**30` IDs and fewer than `2**31` KV rows.
  PP masks IDs outside `[0, kv_rows)`. An empty or fully masked row gives zero output and LSE `-inf`.
- Use positive, finite scales. Supply one FP32 value each for Q and KV on the same GPU.

## Workgroup selection

Leave `kv_splits=None` for automatic selection. The MI355X policy uses host shape data only.

| Splits | Prefill or other CSR lengths | Decode with 2,048 entries per query on average |
|---:|---:|---:|
| 16 | 1–8 | 1–6 |
| 8 | 9–16 | 7–20 |
| 4 | 17–64 | 21–56 |
| 2 | 65–128 | 57–112 |
| 1 | 129 or more | 113 or more |

PP reduces the count if a split averages fewer than 128 entries.
For up to 512 queries, set `kv_splits` to 1, 2, 4, 8, 16, or 32 to override this policy.
The value 1 disables split-KV across workgroups. It does not disable pairs.

Without split-KV, each full set of 512 queries uses 256 pairs.
For the remainder `r`, PP uses `max(0, r - 256)` pairs and one single per other query.
For decode batches of 257–512 requests, PP uses as many pairs as possible instead.
At 257 queries, decode uses 128 pairs and one single. Prefill uses one pair and 255 singles.
PP maps pairs and singles to XCDs separately.

## Kernel design

Each workgroup has two groups of four waves. One group does matrix work
while the other does softmax. Both matrix products use the same KV bytes in LDS.

- Single: The groups process alternate 64-key tiles of one query.
  The workgroup combines the two partial outputs.
- Pair: Each group processes all tiles of a different query.
  Each query has its own CSR row and output. A group with fewer tiles still participates in the barriers.

With split-KV, each workgroup reads a disjoint range from the original CSR row.
It writes a BF16 partial output and an FP32 log-sum-exp.
The ASM merge uses one wave per query and head. It combines the partials
in FP32 and writes BF16 output. The unsplit path needs no merge.

One full tile uses 32 KiB of KV and performs 4,194,304 matrix FLOPs.
This gives 128 FLOP/B before Q loads, ID loads, and output stores.

PP uses buffer loads if `(kv_rows - 1) * stride_bytes + 512 <= 2**32`.
Above that limit it uses global loads with 64-bit addresses.
The test uses the whole KV view, not the selected IDs.
Both paths load KV directly into LDS.

For prefill pairs with buffer loads, PP can copy both ID lists to LDS before the first tile.
Both lists must start at 16-byte boundaries and have the same length.
The length must be a multiple of 128 from 256 to 2,048.
All eight waves check the IDs. If every ID is valid, the loop processes two tiles per iteration.
Otherwise, both groups use a four-tile ID ring. Pairs that fail the layout checks also use this ring.

### LDS layout

The offsets below are in bytes from the start of the workgroup LDS.

- `0x00000`: Four 32 KiB KV slots. Each wave group uses two slots.
- `0x20000`: Two four-tile ID rings for singles, decode and wide pairs.
- `0x20800`: Two FP8 probability tiles (P).
- `0x21800`: The maximum values from each wave.
- `0x21c00`: The flags for the rescale step.
- `0x21c10`: The statistics for the final merge.
- `0x21d00`: Two 8 KiB ID lists for prefill pairs with buffer loads.
  Each group can reuse the first 1 KiB of its list as a ring.
- `0x21e00`: A temporary Q tile for singles.
- `0x25d00`: Eight ID validity flags for the prefill pair.

For pairs, each group uses its second KV slot for Q before the first refill.
The final single-query merge reuses KV slots after the last read.

### Wave group barriers

The second group waits at one extra barrier after setup.
This delay lets one group compute QK or PV while the other group computes softmax.
At each phase barrier, the waves in each group share P and the rescale flag.
Then the groups exchange roles.

A rescale step needs two more barriers. The first makes the new maxima available.
Before the second barrier, the waves correct P and clear the flag.

### Softmax and cache constants

The kernel adds `5.0` to the base-2 exponent. This multiplies the probabilities by 32 before FP8 conversion.
The rescale threshold is `8.4` because `2^8.4` is below the E4M3 maximum of 448.

Decode uses the non-temporal (`nt`) hint on all KV loads.
Prefill keeps the default policy for KV because adjacent queries can reuse KV rows.
Only the two initial vector loads per wave for the full ID lists use `nt` in prefill.
Ring refills, Q, output and the merge use the default policy.

## Code object

The full AITER build includes `mla_hd512_fp8_pp.co` for gfx950.
The kernel needs no JIT build at run time.
The symbols `pp_prefill` and `pp_decode` accept the pair and single counts
after the common 80-byte argument block. The `_wide` suffix selects global loads.
The `_split` suffix selects a split entry. It takes `log2(kv_splits)` instead of the two counts.
The five `mla_pp_merge_*` symbols combine the partial results.

Run the accuracy tests from the AITER root:

```sh
python -m pytest -q op_tests/test_sparse_mla_pp.py
```

## Benchmark

Run the synthetic benchmark on one gfx950 GPU:

```sh
python op_tests/op_benchmarks/bench_sparse_mla_pp.py \
    --backend pp --queries 1 32 128 512 2048 8192 16384 \
    --pp-splits default --rounds 21 --seeds 1501 2501 3501 --output /tmp/pp.json

python op_tests/op_benchmarks/bench_sparse_mla_pp.py \
    --backend pp --decode --keys 2048 --warm --queries 1 8 32 64 128 256 257 384 512 \
    --modes valid interleaved tail --rounds 50 --output /tmp/pp-decode.json
```

The default mode selects independent random KV IDs.
For a synthetic prefill test, use this command:

```sh
python op_tests/op_benchmarks/bench_sparse_mla_pp.py \
    --backend pp --selection correlated --queries 512 2048 8192 16384 \
    --modes valid --output /tmp/pp-correlated.json
```

`correlated` uses the last queries of one 131,072-token prompt by default.
It scatters 128-row pages across a 5 GiB pool. Each query selects 2,048 distinct causal IDs.
Groups of queries share subsets of IDs for different intervals.
The default `--overlap 0.67` approximates adjacent query overlap in one GLM layer 3 capture.
Actual overlap depends on the prompt length, query count and masks.
Use `--context` to change the prompt length. The first query must have at least `--keys` available rows.
This test does not replay model tensors or reproduce the exact model latency.

The default random cases use 2,048 entries for 8 MiB and 2,051 for 5 GiB.
`--keys 2048` selects 2,048 entries for both pools.
`--decode` changes the PP policy only. To compare policies, keep all other options the same.
Independent random IDs in the 5 GiB pool can favor the decode policy.
`masked` pads the lists to 2,176 entries and masks every seventh ID.
`interleaved` masks every seventh ID without extra entries. `tail` masks the same count at the end.
Each trial starts with a 512 MiB write. `--warm` adds one untimed replay.
The times include the ASM merge and exclude the write and Python dispatch.

Use `--backend base` on the merge target to measure the default `sparse_mla_fwd`
dispatch. Use the same script with `--backend gluon` on the checkout for
[AITER PR #9239](https://github.com/ROCm/aiter/pull/9239). Use `--backend hk`
on the checkout for [AITER PR #6743](https://github.com/ROCm/aiter/pull/6743).
Use an absolute path to the benchmark script. Set `PYTHONPATH` to the
reference checkout. Use the same GPU for all runs.

To compare split counts, run:

```sh
python op_tests/op_benchmarks/bench_sparse_mla_pp.py \
    --backend pp --queries 1 4 8 16 32 64 128 256 512 \
    --pp-splits 1 2 4 8 16 32 --output /tmp/pp-split.json
```
