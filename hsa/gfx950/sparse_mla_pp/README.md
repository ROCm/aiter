# gfx950 sparse MLA PP

Call `aiter.ops.asm.mla_pp.try_mla_pp` with FP8 E4M3FN Q and flat KV rows.
Use 32 heads, a width of 512, and finite positive FP32 scales.
Use contiguous int32 CSR offsets and indices. Align Q, KV and output to 16 bytes.
The helper returns `None` for unsupported layouts or a missing code object.
Leave `kv_splits=None` for automatic selection.
PP uses up to 16 splits for 1–8 queries and 8 splits for 9–16 queries.
It uses up to 4 splits for 17–64 queries and 2 splits for 65–128 queries.
PP reduces the count if a split averages fewer than 128 CSR entries.
Above 128 queries, PP uses one workgroup per query by default.
For up to 512 queries, you can override this policy.
Set `kv_splits` to 1, 2, 4, 8, 16, or 32.

## Kernel design

One workgroup processes one KV range of a query. Two groups of four waves
use a ping-pong schedule on alternate 64-key tiles. One group does matrix
work while the other does softmax. Both matrix products use the same KV
bytes in LDS. The kernel combines the two partial outputs inside the workgroup.

With split-KV, each workgroup reads a disjoint range from the original CSR row.
It writes a BF16 partial output and an FP32 log-sum-exp.
The ASM merge uses one wave per query and head. It combines the partials
in FP32 and writes BF16 output. The unsplit path needs no merge.

One full tile uses 32 KiB of KV and performs 4,194,304 matrix FLOPs.
This gives 128 FLOP/B before Q loads, ID loads, and output stores.

The code object has narrow and wide entries for both modes.
The narrow entries use 32-bit buffer offsets. The wide entries use 64-bit
addresses. All entries mask invalid IDs and write zero for fully masked rows.

### LDS layout

The offsets below are in bytes from the start of the workgroup LDS.

- `0x00000`: Four 32 KiB KV slots. Each wave group uses two slots.
- `0x20000`: Two index buffers. Each buffer holds four tiles of 64 IDs.
- `0x20800`: Two FP8 probability tiles (P).
- `0x21800`: The maximum values from each wave.
- `0x21c00`: The flags for the rescale step.
- `0x21c10`: The statistics for the final merge.
- `0x21e00`: A temporary Q tile for the narrow path only.

The final merge reuses KV slots after the last read.

### Wave group barriers

The group for odd tiles waits at one extra barrier after setup.
This delay lets one group compute QK or PV while the other group computes softmax.
At each phase barrier, the groups share P and the rescale flag. Then they exchange roles.

A rescale step needs two more barriers. The first makes the new maxima available.
Before the second barrier, the waves correct P and clear the flag.

### Softmax and cache constants

The kernel adds `5.0` to the base-2 exponent. This multiplies the probabilities by 32 before FP8 conversion.
The rescale threshold is `8.4` because `2^8.4` is below the E4M3 maximum of 448.

The wide path selects the non-temporal (`nt`) hint from the total index count.
At or below `0x480000` entries, all KV loads use `nt`.
Above that limit, only the first 128 bytes of each KV row use `nt`.
The cutoff corresponds to 2,048 queries with 2,304 entries each.
It is a performance choice, not a hardware limit.

## Code object

The full AITER build includes `mla_hd512_fp8_pp.co` for gfx950.
The kernel needs no JIT build at run time.

Run the accuracy tests from the AITER root:

```sh
python -m pytest -q op_tests/test_sparse_mla_pp.py
```

## Benchmark

Run the automatic split benchmark on one gfx950 GPU:

```sh
python op_tests/op_benchmarks/bench_sparse_mla_pp.py \
    --backend pp --queries 1 32 128 512 2048 8192 16384 \
    --pp-splits default --rounds 21 --seeds 1501 2501 3501 --output /tmp/pp.json
```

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
