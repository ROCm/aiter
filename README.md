<div align="center">
<img src="docs/assets/aiter_logo.png" alt="AITER" width="400">
<br><br>

[![CI](https://github.com/ROCm/aiter/actions/workflows/aiter-test.yaml/badge.svg)](https://github.com/ROCm/aiter/actions/workflows/aiter-test.yaml)
[![Release](https://img.shields.io/github/v/release/ROCm/aiter)](https://github.com/ROCm/aiter/releases)
[![Docs](https://img.shields.io/badge/Docs-rocm.github.io%2Faiter-blue)](https://rocm.github.io/aiter)
[![Last Commit](https://img.shields.io/github/last-commit/ROCm/aiter)](https://github.com/ROCm/aiter/commits)

</div>

--------------------------------------------------------------------------------

**AITER** (AI Tensor Engine for ROCm) is AMD's high-performance AI operator library, providing optimized GPU kernels for inference and training workloads on ROCm. It serves as a unified collection of production-ready operators that framework developers can integrate directly into their stacks.

### Key Features

- **C++ and Python APIs** — use operators from either level
- **Multiple kernel backends** — Triton, Composable Kernel (CK), and hand-tuned ASM
- **Inference and training** — not just serving kernels, but also training and GEMM+communication fused kernels
- **Framework-agnostic** — integrate into vLLM, SGLang, or any custom framework

## News

- **[2026/07]** [Kimi-K3 support](https://github.com/ROCm/aiter/pull/4397) — FlyDSL SiTUv2 fused-MoE kernels, strided grouped-topk router, and tuned GEMM/fused-MoE configs (BF16, A8W4, FP4) for Kimi-K3
- **[2026/04]** [AITER v0.1.12.post1 Released](https://github.com/ROCm/aiter/releases/tag/v0.1.12.post1) — patch on v0.1.12 with GEMM and scale masking accuracy fixes; v0.1.12 highlights include blockwise sparse Sage Attention, fused gated RMSNorm+group quantization, etc., plus MI355X tuned configs for Kimi-K2.5 and DeepSeek-V3
- **[2026/02]** [JAX-AITER: Bringing AMD's Optimized AI Kernels to JAX on ROCm](https://rocm.blogs.amd.com/software-tools-optimization/jax-aiter/README.html)
- **[2026/02]** [Beyond Porting: How vLLM Orchestrates High-Performance Inference on AMD ROCm](https://blog.vllm.ai/2026/02/27/rocm-attention-backend.html)
- **[2026/01]** [Character.ai: 2x Production Inference Performance on AMD Instinct GPUs](https://blog.character.ai/technical-deep-dive-how-digitalocean-and-amd-delivered-a-2x-production-inference-performance-increase-for-character-ai/)
- **[2026/01]** [ROCm Becomes a First-Class Platform in the vLLM Ecosystem](https://rocm.blogs.amd.com/software-tools-optimization/vllm-omni/README.html)
- **[2025]** [Accelerated LLM Inference with vLLM 0.9.x and ROCm](https://rocm.blogs.amd.com/software-tools-optimization/vllm-0.9.x-rocm/README.html)
- **[2025]** [Accelerate DeepSeek-R1 Inference: Integrate AITER into SGLang](https://rocm.blogs.amd.com/artificial-intelligence/aiter-intergration-s/README.html)
- **[2025/08]** [AITER-Enabled MLA Layer Inference on AMD Instinct MI300X](https://rocm.blogs.amd.com/software-tools-optimization/aiter-mla/README.html)
- **[2025/08]** [Tutorial: MLA Decoding Kernel of the AITER Library to Accelerate LLM Inference](https://rocm.docs.amd.com/projects/ai-developer-hub/en/latest/notebooks/gpu_dev_optimize/aiter_mla_decode_kernel.html)
- **[2025/03]** [Accelerating DeepSeek Inference with AMD MI300 — Microsoft](https://techcommunity.microsoft.com/blog/azure-ai-foundry-blog/accelerating-deepseek-inference-with-amd-mi300-a-collaborative-breakthrough/4407673)
- **[2025/03]** [AITER: AI Tensor Engine For ROCm — Launch Announcement](https://rocm.blogs.amd.com/software-tools-optimization/aiter-ai-tensor-engine/README.html)

## Ecosystem

AITER is the **default kernel backend for LLM inference on AMD GPUs**, integrated into the major serving frameworks and powering production workloads at scale.

### Framework Integration

| Framework | Integration | Status | Operators Used |
|---|---|---|---|
| [**vLLM**](https://github.com/vllm-project/vllm) | Default attention backend on ROCm | Production | MHA, MLA, Paged Attention, Fused MoE, GEMM, RMSNorm, RoPE+KVCache |
| [**SGLang**](https://github.com/sgl-project/sglang) | Default on ROCm Docker | Production | Attention, Fused MoE, Block-scale GEMM, All-reduce, RMSNorm |
| [**ATOM**](https://github.com/ROCm/ATOM) | Built natively on AITER | Active development | All AITER operators (attention, MoE, sampling, communication) |
| [**JAX**](https://github.com/ROCm/jax-aiter) | XLA FFI bridge, no PyTorch dependency | Experimental | MHA/FMHA, RMSNorm, BF16 GEMM |
| Various customer proprietary inference engines | Kernel-level integration | Production | Attention, MoE, GEMM, quantization |

### Performance Highlights

| Operator | Speedup |
|---|---|
| MLA decode kernel | up to **17x** |
| [MHA prefill kernel](op_tests/cpp/mha/README.md) | up to **14x** |
| Block-scaled Fused MoE | up to **3x** |
| Block-scaled GEMM | up to **2x** |
| DeepSeek-R1 e2e (SGLang) | 6,484 → **13,704** tok/s (2.1x) |
| JAX-AITER attention (MI350) | **4.39x** median |

> For detailed benchmarks, see the [ATOM Benchmark Dashboard](https://rocm.github.io/ATOM/benchmark-dashboard/).

### Supported Hardware

| GPU | Architecture | Status |
|---|---|---|
| AMD Instinct MI300X | gfx942 (CDNA3) | Fully supported |
| AMD Instinct MI325X | gfx942 (CDNA3) | Fully supported |
| AMD Instinct MI350 | gfx950 (CDNA4) | Supported |
| AMD Instinct MI355X | gfx950 (CDNA4) | Supported |
| AMD Pro W7900 | gfx1100 (RDNA3) | Experimental<sup>1</sup> |
| AMD AI Max and Max Pro 400/300 Series | gfx1151 (RDNA3.5) | Experimental<sup>1,2</sup> |
| AMD Radeon AI PRO R9700 | gfx1201 (RDNA4) | Experimental<sup>1</sup> |

<sup>1</sup> On RDNA, Triton and most FlyDSL kernels run, as do most HIP kernels (norm, RoPE, quant, activation, plus some GEMM/attention). Most CK and ASM kernels are CDNA-only. Experimental does not mean suboptimal: AITER often ships faster kernels than the defaults in upstream frameworks such as vLLM, so installing it is **strongly recommended** on these parts. Ongoing RDNA optimization work — attention, MoE, GEMM and beyond — lands here first.

<sup>2</sup> On `gfx1151` (Strix Halo / Ryzen AI Max+ 395, RDNA3.5), one known gap: the **non-stage1 `deepgemm_fp8_paged_mqa_logits`** path rejects gfx1151 in its supported-arch assertion (`gfx942`/`gfx950`/`gfx1250`), and a locally patched overlay still hits a Triton `Unsupported lhs dtype fp8e4nv` compile error on `tl.dot`. Until this lands, route that paged-MQA surface to the in-tree Triton fallback. See [ROCm/aiter#9434](https://github.com/ROCm/aiter/issues/9434) for the full report. Other RDNA kernels (norm, RoPE, quant, activation, most GEMM/attention, MoE) are unaffected.

## Operators

AITER provides optimized kernels for attention, MoE, GEMM, normalization, quantization, communication, and more. Each operator has unit tests under [`op_tests/`](op_tests/) that you can run directly:

```bash
# Example: run a single operator test
python3 op_tests/test_mha.py
python3 op_tests/test_mla.py
python3 op_tests/test_moe.py
python3 op_tests/test_gemm_a8w8.py
python3 op_tests/test_rmsnorm2d.py

# See all available operator tests
ls op_tests/test_*.py
```

### QSA scorer dispatch

Import QSA operators from `aiter.ops.qsa`, not backend kernel modules. The public
metadata query
`qsa_paged_mqa_logits_supports_flydsl(q, compressed_k_cache, page_table, compress_ratio)`
includes FlyDSL availability, the live GPU (gfx942/gfx950), unit-column-stride
page-table policy, and the backend's geometry predicate. gfx1250 is not served
by this wave64 BF16 MFMA scorer. It does not construct a binding, launch a
kernel, or read tensor values.
CPU-metadata tests explicitly simulate `aiter.ops.qsa.get_gfx_runtime`; CPU
tensor placement does not bypass the GPU requirement or prove GPU execution.

`qsa_paged_mqa_logits(..., allow_flydsl=True)` uses FlyDSL for eligible BF16
calls with more than 256 rows and Triton otherwise. Quantized keys and stacked
decode remain Triton. Non-unit-column-stride page tables stay on Triton without
a FlyDSL page-table copy. Ordinary calls query and launch directly without
constructing a bound scorer. Only scores in `[0, visible_groups[row])` are defined.
Empty page-table capacity stays on Triton so its empty-output metadata
initialization is preserved for either value of `allow_flydsl`.

Layers retaining their own fallback can cache
`bind_qsa_paged_mqa_logits_flydsl(q, compressed_k_cache, compress_ratio)` once
per Q dtype/head geometry/device and cache binding. The object retains the
cache, not Q. Release it when rebinding the cache. Its `supports(q, page_table)`
checks live ABI metadata; calling it as
`scorer(q, page_table, token_to_request, query_positions, context_lens, divisor, logits, visible_groups, row_starts=None)`
fills preallocated outputs and returns True, or returns False without launching
when the ABI is not served. The caller then retains its own fallback. Callers
choose the prefill row threshold; binding itself is independent of that policy.
Zero-column logits are refused without a launch or changes to visibility and
row-start outputs; the caller's fallback initializes those outputs.
The bound call validates output buffers (contiguous FP32 logits
`[rows, columns]` with `columns > 0`, contiguous int32 `visible_groups`
`[rows]`, and contiguous int32 `row_starts` `[rows]` when supplied, all on Q's
device) as well as the backend's 2 GiB addressing limits, returning `False`
without launching when any check fails. Similarly, `qsa_paged_mqa_logits`
falls through to Triton when `logits` or `compressed_k_cache` exceeds the
backend's 2 GiB addressing limit. CPU/meta inputs remain useful for metadata
queries and buffer-limit checks, but an otherwise valid launch requires CUDA Q.
Invalid Q ranks report unsupported rather than indexing their dimensions.
Prototype Q strides are not cached as static capability: a strided
prototype can later serve contiguous Q without rebinding. No public redispatch
or second static geometry query is needed to use this bound path.

CPU metadata, binding/ABI, and validation coverage runs with
`python3 -m pytest -q tests/test_qsa_flydsl_scorer_support.py`.
For real 257-row FlyDSL/native numerical and public-dispatch coverage, run
`ROCPROFILER_REGISTER_ENABLED=1 python3 op_tests/test_flydsl_qsa_paged_mqa_logits.py -c --dispatch-case supported strided_page_table 8_heads dim_64 ratio_2`.
These checks cover a custom divisor, capped columns, `row_starts`, and the
strided-page-table fallback. Both gfx942 and gfx950 require real hardware runs;
simulated architecture metadata is not numerical validation.


## Release Plan

AITER publishes a scheduled release every week. Each scheduled release uses a release branch named after the target version, such as `release/v0.1.20`, and a matching release tag, such as `v0.1.20`. The normal version progression moves from one scheduled release tag to the next, for example `v0.1.19` to `v0.1.20`.

For scheduled releases, automation creates any missing `release/vX.Y.Z` branch and matching `vX.Y.Z` tag from the configured release source ref, which defaults to `main`. The tag must point at the release branch HEAD. The GitHub Release page is created with the release branch as the target, generated notes are diffed against the previous scheduled tag, and the notes state the diff base.

If a hotfix is required after a release, the fix is cherry-picked onto the corresponding release branch and published as a post-release tag. Post-releases use the `.postN` suffix, for example `v0.1.20.post1`. Post-release tags must already exist on the matching release branch; automation refuses to create a post tag from `main`.

Release automation validates that the release tag points at the matching release branch HEAD, builds manylinux_2_28 wheels for ROCm 7.2, 7.14, 10.0, and 10.1 with Python 3.10 and 3.12, validates that exactly eight wheels were produced, and uploads the complete wheel set to the matching GitHub Release. It does not upload partial wheel sets.

## Installation

```bash
git clone --recursive https://github.com/ROCm/aiter.git
cd aiter
./.github/scripts/install_triton.sh
AITER_USE_SYSTEM_TRITON=1 python3 -m pip install -e .
```

If you happen to forget the `--recursive` during `clone`, you can use the following command after `cd aiter`
```bash
git submodule sync && git submodule update --init --recursive
```

### FlyDSL

AITER uses [FlyDSL](https://github.com/ROCm/FlyDSL)-based kernels across a range of operators (e.g., GEMM and MoE). FlyDSL is a required dependency and is installed automatically when you run `python3 -m pip install -e .`.

To install it manually:

```bash
pip install -r requirements.txt
```

### Triton

AITER includes Triton-based operators that require Triton from AMD PyPI, with the correct version selected based on your ROCm installation. For an editable installation, run the install script before `pip install -e .` as shown above.

The script installs triton 3.9.0 from `pypi.amd.com`, so it needs Python 3.11 or newer and network access to that index. On Python 3.10 it prints a reminder and keeps the Triton you already have; if the index cannot be reached or has no build for your Python and ROCm, it exits without changing your Triton.

To keep an existing compatible Triton installation, skip the script and set:

```bash
AITER_USE_SYSTEM_TRITON=1 python3 -m pip install -e .
```

### Build parallelism

AITER compiles kernels ahead of time during wheel builds and on first use through runtime JIT. Both paths size their compiler pools from one shared policy in `aiter_worker_limits.py` instead of per-entrypoint constants.

**Automatic sizing.** The CPU budget is 80% of the smaller of affinity-available CPUs and the tightest readable cgroup v2 `cpu.max` or v1 `cpu.cfs_quota_us` / `cpu.cfs_period_us` quota, rounded down with a one-worker minimum (including sub-CPU quotas). For example, 192 visible CPUs with an 8-CPU quota yield six workers before memory and explicit ceilings apply. Quotas are reread on each worker-policy call. Unlimited, missing, unreadable, or malformed quota entries add no constraint; CPU shares/weights and burst allowances do not increase this sustained budget, and ancestors hidden by the container's cgroup mount cannot be inspected.

The memory budget is effective available memory divided by the observed 1.5 GB (1.40 GiB) RSS estimate per worker. The FlyDSL AOT replay pools fork their workers from a process that already holds torch, aiter and the jobs, so a worker adds only its private memory: they set 2 GB aside for the driver and the per-arch replay processes and divide the rest by 0.5 GB per worker (measured private peaks per worker: p90 0.11 GB MoE, 0.22 GB GEMM, 0.26 GB MegaMoE; largest single worker 0.49 GB). Effective available memory is the smaller of host `MemAvailable` and remaining cgroup v2/v1 memory when a finite container limit is present. Reclaimable page cache is counted as used, and a finite limit with an unreadable usage file fails closed to one worker.

**Ceilings.** `AITER_MAX_JOBS` is AITER's optional top-level worker ceiling. CPU compilation additionally applies the live CPU and memory caps; GPU execution uses the device allowance described below. Invalid values fall back to automatic sizing, and non-positive values impose a one-worker ceiling. Automatic results are not written back into the environment. A generic `MAX_JOBS` inherited from vLLM, SGLang, PyTorch, or another parent framework is ignored by plain AITER imports and remains unchanged.

For an AITER-owned compile, worker-ceiling precedence is:

1. An explicitly set `AITER_MAX_JOBS` is AITER's requested ceiling.
2. Otherwise, runtime JIT and AITER-owned standalone entrypoints use a valid positive legacy `MAX_JOBS` as a ceiling. Runtime JIT reads it without modifying either variable; standalone entrypoints copy it into `AITER_MAX_JOBS` and warn that it is deprecated.
3. Otherwise, AITER uses automatic sizing. Plain imports do not perform any legacy lookup.

The compatibility paths never change `MAX_JOBS`. Both explicit and legacy ceilings remain upper bounds on the applicable CPU-compilation or GPU-execution budget. The runtime lookup occurs only at the AITER-owned compiler boundary, not during `import aiter` or generic worker-policy calls.

The OPUS `csrc/opus_gemm/gen_co/build_co.py` and `op_tests/opus/device/setup.py` entrypoints accept `--jobs N`, `--jobs=N`, `-j N`, and `-jN` as additional worker ceilings. They never override tighter CPU, memory, environment, or work-count limits. Omitting the option keeps automatic sizing; zero and negative values select one worker. The device-test builder also retains its Python `build(verbose=False, jobs=None)` interface.

**Nested fan-out.** Process-pool workers set the AITER compilation budget to one; AITER's Ninja launcher enforces that budget with an explicit `-j 1` argument. Ninja does not read `NINJAFLAGS`, and arbitrary Ninja invocations are not constrained by these environment settings. Workers also set CMake/Make parallelism controls and one-thread environment hints for OpenMP, BLAS, and NumExpr; numerical runtimes must read those hints before initialization.

When the wheel prebuild compiles several modules in parallel, it divides the live budget between the outer module pool, capped at 5 concurrent modules, and each module's inner Ninja invocation, handing the inner share to the nested compilers through `AITER_MAX_JOBS` for the duration of that phase.

**GPU-executing pools.** Pools whose tasks execute kernels on the GPU during an AITER build, such as the PA-Gluon accuracy prebuild, use a separate device budget. The pool is capped at visible GPUs times `AITER_GPU_WORKERS_PER_DEVICE` (default 8), further limited by submitted work and `AITER_MAX_JOBS`. PA-Gluon assigns workers round-robin to devices at startup and runs each worker's tests on its assigned device, so no device receives more than its allowance. Device discovery uses `torch.cuda.device_count()`, including PyTorch's visibility-mask handling and, on ROCm, its amdsmi discovery with HIP-runtime fallback. PA-Gluon requires at least one visible GPU; CPU-only compilation continues to use the CPU/memory policy. Nested compilation inside GPU workers remains limited to one job.

**Cgroup-memory diagnostics.** Diagnostics compare the memory budget with the CPU budget after applying the requested worker ceiling. A warning is emitted when memory reduces that budget to three workers or fewer, or by at least a factor of four. Repeated warnings are suppressed unless the budget halves or reaches one worker, with a 60-second minimum interval. Recovery resets the reporting baseline without bypassing that interval. These diagnostics do not change worker selection or discount reclaimable page cache.

Examples:

```bash
AITER_MAX_JOBS=8 python3 -m pip install -e .
AITER_MAX_JOBS=8 python3 -m aiter.aot.pa
```

### Opus — Lightweight C++ Template for Kernel Development

[Opus](csrc/include/opus/) is a single-header C++ template library (`opus.hpp`) for writing HIP kernels on AMD GPUs — vectorized load/store, layout abstractions, and MFMA wrappers with a strong focus on **build time optimization** (up to 61x faster than standard torch extension builds). See the [Opus README](csrc/include/opus/README.md) and [`op_tests/opus/`](op_tests/opus/) for details.

### Triton-based Communication (Iris)

AITER supports GPU-initiated communication using the [Iris library](https://github.com/ROCm/iris). This enables high-performance Triton-based communication primitives like reduce-scatter and all-gather.

```bash
pip install -e .
pip install -r requirements-triton-comms.txt
```

For more details, see [docs/triton_comms.md](docs/triton_comms.md).

## Contributing

See [CONTRIBUTE.md](CONTRIBUTE.md) for setup, code style, testing and the PR
process. To find who to contact for a pull request, see [CONTACTS.md](CONTACTS.md);
to help review, see [REVIEWERS.md](REVIEWERS.md).

One rule up front: **a pull request changes one kernel backend**:
Triton/Gluon (Triton and Gluon count as one), HIP, ASM, CK, OPUS or FlyDSL.
Work that spans two backends is two PRs; when one cannot land without the
other, open them as
[stacked pull requests](https://docs.github.com/en/pull-requests/get-started/about-stacked-prs)
so each is reviewed on its own and they merge in order.
