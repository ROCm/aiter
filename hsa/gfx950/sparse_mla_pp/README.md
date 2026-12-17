# gfx950 sparse MLA PP

Set `AITER_SPARSE_MLA_PP=1` to enable this path in `sparse_mla_fwd`.
Use FP8 E4M3FN Q and a flat FP8 KV pool with scalar scales.
Use 32 heads, a latent width of 512, and `qk_rope_head_dim=0`.
Use finite, positive Q and KV scales. Set `dot_precision="fp8"`.
The wrapper converts int64 CSR inputs to int32. All values must fit in int32.
Align Q, KV and output pointers to 16 bytes.
If the PP code object is absent, the wrapper uses its usual fallback.
With no split override, the wrapper selects PP at 512 queries or more.
For 1 to 512 queries, set `kv_splits` to 1, 2, 4, 8, 16, or 32 to select PP.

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
python -m pytest -q op_tests/triton_tests/attention/test_sparse_mla_pp.py
```

## Benchmark

Run the ticket benchmark on one gfx950 GPU:

```sh
python op_tests/op_benchmarks/triton/bench_sparse_mla_pp.py \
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
python op_tests/op_benchmarks/triton/bench_sparse_mla_pp.py \
    --backend pp --queries 1 4 8 16 32 64 128 256 512 \
    --pp-splits 1 2 4 8 16 32 --output /tmp/pp-split.json
```
