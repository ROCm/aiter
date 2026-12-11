# gfx950 sparse MLA PP

Set `AITER_SPARSE_MLA_PP=1` to enable this path in `sparse_mla_fwd`.
Use FP8 E4M3FN Q and a flat FP8 KV pool with scalar scales.
Use 32 heads, a latent width of 512, and `qk_rope_head_dim=0`.
Use `dot_precision="fp8"` and int32 CSR indices.
For fewer than 512 queries or more than one KV split, the wrapper keeps
its regular path.

One workgroup processes one query. Two groups of four waves use a ping-pong
schedule on alternate 64-key tiles. One group does matrix work while the
other does softmax. Both matrix products use the same KV bytes in LDS.
The kernel combines the two partial outputs inside the workgroup.

One full tile uses 32 KiB of KV and performs 4,194,304 matrix FLOPs.
This gives 128 FLOP/B before Q loads, ID loads, and output stores.

The code object has two entry points. The narrow entry uses 32-bit
buffer offsets. The wide entry uses 64-bit addresses. Both mask invalid
IDs and write zero output for fully masked rows.

## Code object

The full AITER build includes the code object. It does not need a JIT
build at run time. To rebuild it, run this command in this directory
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

Use the same script with `--backend gluon` on the checkout for
[AITER PR #9239](https://github.com/ROCm/aiter/pull/9239). Use `--backend hk`
on the checkout for [AITER PR #6743](https://github.com/ROCm/aiter/pull/6743).
Use an absolute path to the benchmark script. Set `PYTHONPATH` to the
reference checkout. Use the same GPU for all runs.
The benchmark does not force PP on batches below 512 queries.
