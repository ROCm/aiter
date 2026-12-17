# gfx950 sparse MLA PP

Call `aiter.ops.asm.mla_pp.try_mla_pp` with FP8 E4M3FN Q and flat KV rows.
Use 32 heads, a width of 512, and finite positive FP32 scales.
Use contiguous int32 CSR offsets and indices. Align Q, KV and output to 16 bytes.
The helper returns `None` for unsupported layouts or a missing code object.
Leave `kv_splits=None` for automatic selection. For 1–8, 9–16, 17–64,
and 65–128 queries, PP uses up to 16, 8, 4, and 2 splits, respectively.
PP reduces the count if a split averages fewer than 128 CSR entries.
Above 128 queries, PP uses one workgroup per query by default.
For up to 512 queries, set `kv_splits` to 1, 2, 4, 8, 16, or 32 to override this policy.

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

## Code object

The full AITER build includes the code object. The assembly does not need
a JIT build at run time. To rebuild it, run this command in this directory
with ROCm 7.2.4:

```sh
/opt/rocm/llvm/bin/clang++ -target amdgcn-amd-amdhsa -mcpu=gfx950 \
    -x assembler mla_hd512_fp8_pp.s -o mla_hd512_fp8_pp.co
```

Run the accuracy tests from the AITER root:

```sh
python -m pytest -q op_tests/test_sparse_mla_pp.py
```

## Benchmark

Run the ticket benchmark on one gfx950 GPU:

```sh
python op_tests/op_benchmarks/bench_sparse_mla_pp.py \
    --backend pp --output /tmp/pp.json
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
