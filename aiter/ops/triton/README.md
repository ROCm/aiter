# AITER Triton ops

This folder has the Triton and Gluon kernels of AITER and their Python
wrappers. Every change in `aiter/ops/triton/` must obey the rules below.
Coding agents find these rules through [`AGENTS.md`](AGENTS.md). Copilot
uses the same rules to review PRs
(`.github/instructions/aiter-ops-triton.instructions.md`). The full config
rules are in [`configs/AGENTS.md`](configs/AGENTS.md).

## Rules

### Kernels

1. Before you add a kernel, find kernels with the same or almost the same
   function. Extend or reuse them. Do not add a duplicate.
2. Put a new kernel in its own PR, together with its wrapper, unit test and
   benchmark.
3. Put the wrapper in the correct category folder. Put the kernel body at the
   same path under `_triton_kernels/` (Triton) or `_gluon_kernels/<arch>/`
   (Gluon). Do not add files at the top of `aiter/ops/triton/`.
4. Launch a kernel only from its public wrapper. Tests, benchmarks and other
   code call the wrapper.
5. Give each launchable kernel a `repr=` from `make_kernel_repr`. See
   [Config-aware kernel names in traces](#config-aware-kernel-names-in-traces).
6. Use the [shared helpers](#shared-helpers). Do not write local copies of
   common code, such as activations, shuffles or config loading. Put a new
   shared helper in the shared module, not in a kernel file. Shared
   `@triton.jit` device helpers go in `_triton_kernels/common/`.
7. Use architecture names (`gfx942`, `gfx950`, `gfx1250`) in code and folder
   names. Do not use product names such as MI300 or MI355.
8. Allocate tensors on the device of the inputs (`device=x.device`). Give
   floating-point allocations an explicit `dtype`. Do not use
   `device="cuda"` in library code. Do not call `torch.set_default_device` or
   `torch.set_default_dtype`.
9. Use absolute imports from the category path, for example
   `from aiter.ops.triton.gemm.basic.gemm_a16w16 import gemm_a16w16`. Do not
   use relative imports or the old flat paths.
10. Do not import `torch` in `utils/_triton/`, in config loading, or in new
    kernel modules. These parts must also work without PyTorch, for example
    with JAX-Triton.

### Configs

11. Put tuning values in the JSON files in `configs/`. Do not put tuning
    values in Python or in CSV files. Do not put comments or notes in the
    JSON files.
12. Read configs only through the loaders in `utils/`.
13. In GEMM configs, use only `M_LEQ_<x>` keys and `"any"` for M buckets.
    The unified attention table `attn_2d_deterministic` (gfx950 and gfx942 Triton) has only
    an `"any"` entry. Deterministic prefill uses it for every batch, so do not
    tune it per shape. See
    [Unified attention](configs/AGENTS.md#unified-attention).
14. Use `autotune_configs()` for every `@triton.autotune` config list.
15. Put `kpack` only in gfx942 configs.

### Tests and benchmarks

16. Add a unit test in `op_tests/triton_tests/`. Use the folder that matches
    the wrapper folder. See the
    [test rules](../../../op_tests/triton_tests/README.md).
17. Add a benchmark: `op_tests/op_benchmarks/triton/bench_<op>.py`.
    Benchmarks obey the
    [device and dtype rules](../../../op_tests/triton_tests/README.md#device-and-dtype)
    of the tests.

### Comments and docs

18. Keep comments short: one or two sentences that tell what the code does,
    or why. Do not write long explanations.
19. Give each public wrapper a docstring: what it computes, its arguments,
    its return value and its limits.
20. Log with `%` placeholders. Library code uses `AiterTritonLogger()`, and
    tests and benchmarks use `from aiter import logger`. Do not use `print`
    or f-strings in log calls.
21. Write docs, comments and PR descriptions in
    [ASD-STE100](https://www.asd-ste100.org/) (Simplified Technical English):
    short sentences, simple words, one instruction in each sentence.
    You can use technical terms.

### Pull requests

22. Change one backend in each PR. Triton and Gluon are one backend.
23. Keep PRs small: one problem in each PR. For work that depends on other
    work, use [stacked PRs](https://docs.github.com/en/pull-requests/how-tos/stacked-pull-requests).
24. Write the PR description with these parts: motivation, technical
    details, test plan and test results.
25. Assign the PR to yourself and answer the reviewers. Code owners can close
    PRs that stay inactive.
26. Make sure that the PR has the `Triton/Gluon` label. Add the
    `ci:triton-300x` label when you change gfx942 code or configs.
27. Review your PR yourself before you ask for a review.
28. Open the PR from the `ROCm/aiter` repository. Use a fork only if you do
    not have access.
29. Remove the `Co-authored-by` lines of AI agents from your commits before
    the merge.

## Reference

### FlashAttention Dao-AI implementation

Select the Dao-AI Triton implementation per call through the public MHA API:

```python
from aiter.ops.triton.attention.mha import flash_attn_func

out = flash_attn_func(q, k, v, implementation="dao_ai")
```

`flash_attn_varlen_func` accepts the same selector. Omitting it preserves the
configured Triton default. The selected implementation and dropout RNG state
are retained for backward. This does not change the separate `aiter.ops.mha`
dispatch. The Dao-AI varlen LSE layout remains `(heads, total_q)`.

KV-cache attention uses the existing public Triton wrapper. It does not support
backward, nonzero softcap or split counts above one. Its kernel package is
internal at `_triton_kernels/attention/dao_ai/`. The former
`_triton_kernels/flash_attn_triton_amd/` path forwards imports temporarily so
current FlashAttention releases continue to work during the transition.

### Folder layout

```text
aiter/ops/triton/
├── gemm/              GEMM wrappers: basic/, batched/, feed_forward/, fused/, grouped/
├── attention/         MHA, MLA, lean attention, unified attention
├── moe/               mixture-of-experts ops
├── normalization/     RMSNorm, LayerNorm and fused add + norm
├── quant/             FP8, MXFP4 and MXFP8 quantization
├── rope/              RoPE and fused RoPE ops
├── fusions/           small fused kernels
├── comms/             multi-GPU communication kernels
├── conv/              convolution kernels
├── gated_delta_net/   Gated DeltaNet ops
├── kimi_delta_attn/   Kimi Delta Attention
├── gluon/             Gluon wrappers
├── _triton_kernels/   Triton kernel bodies, same paths as the wrappers;
│                      shared device helpers in common/
├── _gluon_kernels/    Gluon kernel bodies: <arch>/ and the wrapper path
├── configs/           tuned JSON configs
└── utils/             shared code
```

Tests use the same folders under `op_tests/triton_tests/`. Old flat imports
(`aiter.ops.triton.gemm_a16w16`) still work through `_BACKWARD_COMPAT_MAP` in
`__init__.py`. They are only for old external code.

### Shared helpers

| Need | Use |
| ---- | --- |
| Activations in a kernel | `_triton_kernels/common/activation.py` |
| Weight and scale shuffles | `utils/shuffle.py` |
| Config loading | `utils/config_utils.py` and the `utils/*_config_utils.py` loaders |
| Autotune config lists | `utils/tuned_config_utils.py::autotune_configs` |
| Split-K second-stage reduce | `_triton_kernels/common/splitk_reduce.py` |
| Split-K in one launch (the last split adds the partials) | `_tile_on_xcd` and `_sum_splits_on_xcd` in `_triton_kernels/common/splitk_reduce.py`, counters and partials from `utils/fused_splitk.py` |
| Program ID and XCD remapping | `_triton_kernels/common/pid_preprocessing.py` |
| Tile lookup for ragged batches | `_triton_kernels/common/segment_tile.py` |
| Gluon helpers: sigmoid, MXFP scale, RoPE | `_gluon_kernels/common/utils.py` |
| gfx950 multi-GPU Gluon helpers: polls, error records, peer stores | `_gluon_kernels/common/comms_gfx950.py` |
| IPC buffers of a gfx950 Gluon multi-GPU op | `comms/ipc_buffers.py::IpcCommBuffers` |
| Architecture checks | `utils/_triton/arch_info.py::get_arch` |
| Kernel names in traces | `utils/_triton/kernel_repr.py::make_kernel_repr` |
| Launches without Triton's per-call dispatch | `utils/fast_launch.py::fast_launch` |
| Logging in library code | `utils/logger.py::AiterTritonLogger`, level from `AITER_TRITON_LOG_LEVEL` |
| Logging in tests and benchmarks | `from aiter import logger`, level from `AITER_LOG_LEVEL` |

### Configs

Each tuned config file is in this path:

```text
configs/<arch>/<backend>/<op>/<d_type>/DEFAULT.json
configs/<arch>/<backend>/<op>/<d_type>/<CONFIG_NAME>-<suffix>.json
```

`<op>` is `gemm`, `moe`, `conv`, `mhc`, `attention`, `gmm`, `comms`, `fusions`, `quant`
or `normalization`.

The plain `<arch>/` folder holds the configs of the CU count the arch was
tuned on. A family tuned on another CU count has its own tree,
`configs/<arch>/<cu_num>cu/<backend>/<op>/<d_type>/`, with its own
`DEFAULT.json`. The loaders read that tree on a device with that CU count
and the plain folder in every other case. See
[CU trees](configs/AGENTS.md#cu-trees).

The suffix depends on the family. For example, GEMM files use
`N=<N>-K=<K>`, batched GEMM files use `B=<B>-N=<N>-K=<K>` and MHC files use
`C=<C>`. Some families use a custom suffix.

Example: `configs/gfx950/triton/gemm/gemm_a16w16/GEMM-A16W16-N=256-K=7168.json`.
`<d_type>` is the config name in lowercase, with `_` in place of `-`. A GEMM
kernel loads its config with one call:

```python
def _get_config(M: int, N: int, K: int):
    return get_gemm_config("GEMM-A16W16", M, N, K)  # returns (config, is_tuned)
```

Unified attention keys have only the axes that they need, for example
`D_LEQ_128.Q_LEQ_1.DT_fp8_fp8`. The dtype key is `DT_<q>_<k>` (query, K
cache). When the V cache dtype is not the K cache dtype (A8K4V8), the loader
first tries the three-dtype key `DT_<q>_<k>_<v>`, then `DT_<q>_<k>`,
`DT_<q>_any`, `DT_any_<k>` and `"any"`. The `SPLIT_*` keys enable the
length-aware KV split for up to 4 query heads per KV head (`G_LEQ_4`). Decode
keeps the uniform split through `SPLIT_DECODE_UNIFORM_MAX_KV` tokens. With
a larger bound, a group can lend workgroups to a single long request. The
GPU uses the live lengths, not the capacity of the page table, to decide. See
[Unified attention](configs/AGENTS.md#unified-attention).

The gated delta rule `chunk_fwd_kernel_o_opt_vk` entry has a `"dispatch"`
list of exact-shape rules: `H`, `Hg`, `K`, `V`, `BT`, an optional
`min_programs` and a `config`. The rules are read once, at the first launch.
With autotuning off, a launch with exactly that shape and at least
`min_programs` tile programs uses the `config` without the autotuner. Other
launches use the autotuned kernel. With autotuning on, the rule configs are
extra candidates.

[`configs/AGENTS.md`](configs/AGENTS.md) has the layout, the file names, the
loaders, the JSON format and the steps to add a config. To tune a GEMM, use
the scripts in [`utils/_triton/tuning/`](utils/_triton/tuning/README.md).
They write the tuned files into `configs/`.

### Config-aware kernel names in traces

`make_kernel_repr` puts the config values in the kernel name. Then each trace
row shows the config that the kernel used.

```python
_gemm_a16w16_repr = make_kernel_repr(
    "_gemm_a16w16_kernel",
    ["BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "GROUP_SIZE_M", "NUM_KSPLIT"],
)

@triton.jit(repr=_gemm_a16w16_repr)  # Gluon: @gluon.jit(repr=_gemm_a16w16_repr)
def _gemm_a16w16_kernel(...):
    ...
```

Put the compile-time and tuned config keys in the list. A device helper that
you cannot launch alone does not need a `repr`.

### Run tests and benchmarks

```bash
pytest op_tests/triton_tests/              # all tests
pytest op_tests/triton_tests/gemm/basic/   # one folder
python op_tests/op_benchmarks/triton/bench_gemm_a16w16.py
```

### TP4 FP4 all-gather on gfx1250

`comms/all_gather_fp4.py` gathers already-packed uint8 FP4 codes and optional
row metadata. It does not quantize or dequantize. Each rank supplies
`[local_rows, hidden / 2]` codes. For MXFP4 scales and MoE routing, metadata
has `hidden / 32 + 8 * topk` bytes per row. Outputs contain four shards in
rank order. The global row count is `4 * local_rows`.

Create `Fp4AllGather` on each rank with the same CPU process group and buffer
limits. Call `all_gather_fp4` in the same order on one stream per rank.
The IPC storage has two banks. Calls support HIP graphs. Check `comm.errors`
outside graph capture, then call `comm.close()` on every rank.

```bash
torchrun --standalone --nproc-per-node=4 -m pytest -q op_tests/triton_tests/comms/test_all_gather_fp4.py
torchrun --standalone --nproc-per-node=4 -m op_tests.op_benchmarks.triton.bench_all_gather_fp4 --rows 8192 16384 --output /tmp/fp4_ag.csv
```

The benchmark uses `RotatingBufferBench.bench_synced` and reports the slowest
rank. Payload bandwidth is gathered output bytes divided by time. Bus
bandwidth is three quarters of payload bandwidth for TP4, per rank and per
direction. TX+RX bandwidth is twice this bus bandwidth. These are effective
payload rates in GB/s (decimal bytes), not hardware traffic counters. Timing
includes publication, peer synchronization and the copy into the local output;
it excludes quantization and IPC setup.

The gfx1250 config uses 4096 words per block and eight warps. Publication also
copies the local shard to the output. The read kernel uses a one-dimensional
grid grouped by peer and reads only the three remote shards. `PEER_GROUP=0`
selects this schedule; a positive value interleaves groups of that many tiles.
`LOCAL_COPY` controls the local copy during publication.
