# FlyDSL AOT Pre-compilation & Tests

This directory holds the **AOT (Ahead-Of-Time) pre-compilation entry points** for
FlyDSL kernels. Each module derives the runtime-reachable jobs from aiter's
tuned CSV configs—including ABI/cache variants that share a kernel name—and
compiles them up front so the runtime JIT path hits the cache.

| Module | Description |
| --- | --- |
| `moe.py` | Every FlyDSL kernel the tuned fused-MoE / FHMoE / gfx1250 grouped rows reach, by replaying `fused_moe` itself (see below). Built only with `AITER_FLYDSL_AOT_PREBUILD_MOE=1`; the runtime replays calls itself (`call_replay.py`) |
| `gemm.py` | Every FlyDSL kernel the tuned GEMM tables reach, by replaying each table's public GEMM entry (see below). Built only with `AITER_FLYDSL_AOT_PREBUILD_GEMM=1`; the runtime replays calls itself (`call_replay.py`) |
| `conv.py` | conv3d implicit-GEMM kernels and the NCDHW->NDHWC pre-transpose, by replaying `flydsl_conv_implicit` |
| `chunk_gdn_h.py` | chunk-gdn-h opt (K5) kernels, by replaying `chunk_gated_delta_rule_fwd_h_flydsl_opt` |
| `gdn_fused_prefill.py` | gfx950 single-kernel GDN prefill, by replaying `gdn_fused_prefill_fwd` per head shape in `DEFAULT_SHAPES` |
| `mega_moe.py` | MegaMoE A8W4 and A4W4 bundles of every deployment profile, by preloading `MegaMoEV2` itself (see below). Built only with `AITER_FLYDSL_AOT_PREBUILD_MEGA_MOE=1` |
| `fmha.py` | gfx942 and gfx950 dense, packed varlen and paged batch prefill forward, with per-worker preload |
| `fmha_fp8.py` | gfx950 FP8 flash-attention forward, by replaying `flydsl_flash_attn_fp8_func` per head shape in `DEFAULT_SHAPES` |
| `qkv_front.py` | gfx950 MiniMax-M3.1 TP4 QKV front (one-launch and split-K tiers), by replaying `qkv_chain_insert` over 1-128 rows |
| `unified_attention.py` | gfx950 FP8 unified-attention (prefill and decode, Hkv=4 GQA 4/8/16), by replaying `unified_attention(..., backend="flydsl")` per router key, plus a steered split-KV job (2, 3, 4, 6, 8 splits) per reachable bf16 key; run-only serves a split key only when a job enrolls it and runs other calls single-pass |
| `fp8_extend.py` | gfx950 head-dim-64 FP8 fp8_extend kernel for the Muse shapes (Hkv 4 and 2, GQA 8, full and 2048-window layers), by replaying `unified_attention(..., backend="flydsl")`. No build runs it (it is not in `AOT_MODULES`) and no launch warms it up: fill the cache with `python -m aiter.aot.flydsl.fp8_extend` or an explicit `warm_up_module("fp8_extend")` (listed in `WARM_UP_MODULES`). Without that, a key JIT-compiles lazily on first call. Run-only mode serves the enrolled keys from the cache and declines every other call to Triton. `logb` is compile-time, so the keys cover batches of fewer than 256 sequences only |
| `pa_decode_plan.py` | PA decode planner, every batch bucket, block size and window mode up to each arch's LDS limit, by replaying `plan_pa_decode` (see below) |
| `mxfp4_moe.py` | Not part of the AOT build; the MXFP4 tuner's `--fast-scan` precompiles its candidates with it |
| `common.py` | Job collection, the deadlock-free fork pool, `run_aot` (what `setup.py` runs: only the replays asked for by `AITER_FLYDSL_AOT_PREBUILD_*`), and cache-hit checking logic |
| `replay.py` | The shared driver of the replaying modules other than MoE/MegaMoE: per-arch processes, worker batches, size scans and bisection, `--check` |
| `dry_run.py` | Runs aiter's real host code on CPU (FakeTensors, `COMPILE_ONLY=1`, GPU runtime forbidden) |

The runtime side of the cache is here too: `aot_cache.py` (the persistent
cache and its entries), `aot_launch.py` (`@aot_factory` and the launchers
kernels bind to), `aot_warm_up.py` and `aot_warm_up_child.py` (the replay a
first miss runs on the device), `call_warm_up.py` and `call_signature.py`
(the replay of a GEMM / fused-MoE call or a MegaMoE instance at its first
launch that misses) and `source_snapshot.py` (what each source held when the
process imported it). Kernels and their launchers stay in
`aiter/ops/flydsl`, and the paths `sources.py` declares are relative to it.

### How `moe.py` works

`moe.py` does not restate any MoE launch logic. For every tuned row it builds
what a caller passes `fused_moe` (bf16 activations, routing, and weights
quantized and preshuffled the way `op_tests/test_moe_2stage.py` prepares them)
as FakeTensors and calls the runtime's own implementation (`_fused_moe_impl`,
or `_fhmoe_impl` for shared-expert rows) inside `dry_run`. The runtime looks the
row up, picks and parameterizes its kernels, sizes its buffers and launches its
auxiliary kernels as at inference; every FlyDSL launch on that path is
compiled into the cache instead of run. Kernel or wrapper changes therefore
need no AOT change.

- Each row is replayed at its tuned token count and at the smallest M that
  `get_padded_M` maps to it, because some compile-time parameters follow the
  actual M. Where the two request different FlyDSL kernels, the replay bisects
  the M between them down to every M at which the runtime switches kernels,
  since a row can switch more than once in its bucket (e.g. the gfx1250
  stage-1 quant's K split). These extra replays are reported as `[BISECT]`.
  `--row-tokens-only` replays the tuned count only.
- Caller-side choices a row does not fix are enumerated: expert bias for
  Swiglu + MXFP4 rows only (the GPT-OSS path; on both stages, and on stage 1
  alone, since a stage-2 bias makes the runtime re-select configs whose stage 2
  cannot take one), both gate/up layouts for MXMOE
  stage-1 rows, the default and model SiTUv2 betas, a received token count
  (`num_local_tokens`, as callers behind an EP dispatch pass), and for FHMoE
  rows with MXFP8 routed weights both values of `clamp_shared`, which the
  runtime compiles into stage 1 (MXFP4 rows keep the shared expert clamped).
  Combinations the runtime rejects (`NotImplementedError`) are reported as
  `[SKIP]`.
- The default caller of a row must be served. If the runtime refuses it at
  only some of the row's token counts, an M-dependent runtime limit applies
  (e.g. the FlyDSL route-reduce workspace beyond 32-bit addressing, which
  `op_tests/test_moe_2stage.py` skips as well); those token counts compile
  nothing and are reported as `[REFUSED]`. Refused at every token count, or
  failing with any other error, the row fails the build.
- Rows of the gfx1250 grouped table replay with the gate/up-interleaved
  weights and n32k4 scales gfx1250 callers pass; `_fused_moe_impl` hands them
  to FlyDSL's grouped GEMM. Grouped rows tuned for EP only (`topk` -1, or
  `ep_fused`) are skipped: the runtime picks them only under a caller's expert
  mask or MegaMoE's stage-2 scatter, and the table records neither the global
  expert count nor the real topk.
- Each row compiles for the arch its `gfx` column names. When `GPU_ARCHS`
  names targets, as `setup.py`'s wheel build has it, only rows of those archs
  are replayed; unset or `native`, rows of every arch are.
- aiter fixes some arch-dependent values at import (e.g. `dtypes.fp8`), so the
  replay runs in one process per arch, started with `GPU_ARCHS` naming that
  arch and `AITER_AOT_REPLAY=1`. Under that flag `get_gfx_runtime()` and
  `dtypes.fp8` answer the `GPU_ARCHS` arch instead of probing a device, so a
  visible GPU of another arch cannot leak in; the GPUs stay hidden all the
  same. `python -m aiter.aot.flydsl.moe` starts those processes side by side,
  as many as the worker budget (`AITER_MAX_JOBS`, below) gives a worker each,
  and splits the budget between them by job count; with fewer workers than
  archs, the rest wait for a later round. Beforehand, it builds aiter's C++
  core module and the one
  behind the two-stage host-side query once, for the arch with the most
  two-stage jobs and with the whole budget: the replays run only their host
  code, and not every toolchain builds every arch (ROCm 7.2 cannot build the
  cluster launch gfx1250 builds turn on).
- A worker replays up to 12 jobs of one row in turn, so the kernels they share
  compile once. `AITER_FLYDSL_AOT_TIMEOUT` applies to the worker's whole batch.
- `--check` compiles nothing and fails on any kernel the replay would need but
  the cache lacks; it is the CPU-side counterpart of the step-2 test below.

### How `mega_moe.py` works

`mega_moe.py` does not restate MegaMoE's kernel selection either. For each rank
of each deployment profile it builds the runtime's own `MegaMoEV2` inside
`dry_run`, with FakeTensor expert weights, and calls `preload_aot_bundles()`:
the method serving uses to load every kernel of the profile's fused routes.

- mori shmem, through which `MegaMoEV2` allocates its symmetric buffers and
  exchanges peer pointers, hands out FakeTensors and fake addresses, so no GPU,
  process group or mori install is needed.
- The device reports itself as an MI355X, because the combine launch geometry
  is tuned per GPU model.
- The instance builds every route of its plan. For a layout within the fused
  kernels' limits (`fused_limit_violation`; a tuned layout runs its tune, any
  other the default config), `preload_aot_bundles()` loads the small-input kernel
  (a8w4 or a4w4) of every token bucket of each reachable small-input capacity
  (256 and 512), and, for an instance at an MTPR in `LARGE_M_MTPRS`
  (1024..32768, every layout), the large-input persistent kernel (a8w4 or
  a4w4). The default build covers the V4.1-Flash EP4,
  EP2 and EP8 profiles at the MTPRs of ATOM's instances (`V41_FLASH_MTPRS`:
  128, 8192, 16384, 32768; the large-input kernel at 8192, 16384 and 32768);
  one MTPR of the EP4 profile alone:
  `python -m aiter.aot.flydsl.mega_moe --world-size 4 --model-dim 5120
  --inter-dim 2304 --experts-per-rank 96 --mtpr 8192 --quant a8w4`.
- `--check` compiles nothing: with `FLYDSL_RUNTIME_RUN_ONLY=1`, any kernel the
  replay reaches but the cache lacks fails the job, which tests that the runtime's
  cache keys hit the artifacts the build produced.
- Like the MoE replay, it runs in a process of its own, started with
  `GPU_ARCHS=gfx950` and `AITER_AOT_REPLAY=1`; both
  `python -m aiter.aot.flydsl.mega_moe` and `setup.py` (with
  `AITER_FLYDSL_AOT_PREBUILD_MEGA_MOE=1`) start it that way. It
  is skipped when `GPU_ARCHS` names targets without gfx950.

### How `gemm.py`, `conv.py`, `chunk_gdn_h.py`, `gdn_fused_prefill.py` and `fmha_fp8.py` work

They follow `moe.py`: none restates launch logic. Each turns a tuned row (or,
for `gdn_fused_prefill.py` and `fmha_fp8.py`, a configured head shape) into
what a caller passes the op's
public entry, as FakeTensors, and `replay.py` calls that entry inside
`dry_run`. The runtime looks the row up, picks and parameterizes its kernels
and launches them; every FlyDSL launch is compiled into the cache instead.

- `gemm.py` replays one public entry per tuned table (`TABLES`):
  `gemm_a8w8_bpreshuffle` (at an INT8 FlyDSL row also with a fused bias,
  another 4-wave kernel of the same row), `gemm_a8w8_blockscale` and
  `gemm_a8w8_blockscale_bpreshuffle` with FP32 scales (each with bf16 and
  fp16 output, which their rows leave open; the first through its body
  `_gemm_a8w8_blockscale_native` and the second with `out=`, since the
  routed custom ops they are otherwise run their fakes under the dry run and
  launch nothing),
  `gemm_a8w8_blockscale_abpreshuffle`, `gemm_a8w8_mxfp8_bpreshuffle`,
  `gemm_a8w8_blockscale_bpreshuffle` with e8m0 scales,
  `batched_gemm_a8w8_mxscale_bpreshuffle` (and its `_fused_quant` entry,
  another kernel of the same row, at every row: it runs FlyDSL at an OPUS
  row too), `gemm_a16w16`, `gemm_a4w4` and `gemm_a6w6`.
  A row tuned at M also serves the M down to the previous tuned M
  of its shape. On gfx1250 (`SCAN_ARCHS`) those M are identified first:
  replayed with each FlyDSL launch stopped at its cache key, so nothing
  compiles. Not every M is identified, only those `scan_sizes` names, where
  the runtime's choice can change: on each piece of the range where the
  padded-M lookup finds the same row, the first `lcm(1..cluster_m)` M-tile
  counts of the kernel of each row it finds and the last (each ragged, at the
  other parity, and full); where it finds none (a sparse table), every size
  class the untuned-shape heuristics tell apart; and every power of two
  (about 15K M instead of 2.27M for the default tables, and the same kernels
  as identifying every M). Then one M per set of kernels the
  row's own replay did not build is replayed for real, reported as `[SCAN]`. Bisecting between the two ends
  would miss kernels there, since the gfx1250 GEMMs' kernels follow M's tile
  counts (the heuristics' picks; a compute kernel is one binary for every
  cluster_m, except that a launch fitting to one workgroup runs the plain
  kernel), so two sizes that request one kernel can bound a size that requests
  another. Rows of other archs are replayed at
  both ends and bisected between them where they request different kernels
  (`[BISECT]`). Either way this reaches the FlyDSL heuristic kernels the
  runtime falls back to below a shape's smallest tuned M; the scan also
  reaches them past a smallest M the runtime refuses. The a4w4 table's
  non-FlyDSL rows are replayed too, since M below them falls back to FlyDSL.
- `conv.py` replays each row with both output layouts (part of the compile
  key) from an NCDHW input, which reaches the pre-transpose as well.
- `chunk_gdn_h.py` replays each row at its batch shape, with `g` head- and
  token-major and a dense and indexed initial state, and each of those layouts
  over batch sizes the table never measured, where the BV rule decides.
- `gdn_fused_prefill.py` replays each head shape with and without
  `track_state` and `has_initial_state` (compile-time flags), over batch
  sizes from 1 sequence up, bisected where the wrapper's BV rule switches.
- `fmha_fp8.py` replays a grid of batch sizes and sequence lengths per head
  shape, bisecting between grid points where the wrapper switches kernels.
  Between grid points of the batch and query length the wrapper can still
  pick a launcher no grid point does (causal cross attention at batch 1,
  query length 5675 and key/value length 66157 splits 11 ways), so each
  launcher it can pick at all is replayed too, with its tile and split count
  pinned through the wrapper's own overrides.
- `pa_decode_plan.py` replays `plan_pa_decode` at the largest batch of
  each bucket, at each task capacity where the block size can change and
  with and without a window. Capacity stops at the batch times the CU
  count, so each arch replays with the most CUs any of its devices has.
- Ops with a Python body behind `torch_compile_guard` run that body under
  `dry_run(python_ops=True)`, so a replay can enter at a public op; C++ ops
  still dispatch to their fakes.
- A call the runtime refuses (`NotImplementedError`) is reported as `[SKIP]`.
  A call the runtime hands to another backend (Triton, asm, CK) compiles no
  FlyDSL kernel; a row that never reaches FlyDSL is reported as
  `[UNREACHED]`. Reaching the GPU runtime from host code fails the build.
- At a size inside a row's range the runtime may meet a limit of its own,
  which the module names in `REFUSALS` (`gemm.py`: for some untuned M,
  `gemm_a8w8_blockscale_abpreshuffle` has no FlyDSL kernel that fits). A size
  that fails with one is reported as `[REFUSED]`; any other error there fails
  the build, as it does at the row itself.
- Each module runs one process per arch its jobs compile for, with
  `GPU_ARCHS` pinned and `AITER_AOT_REPLAY=1`, as `moe.py` does. `--csv` points
  the runtime's tuned-config lookups of those processes at the given tables.
  A GEMM CSV belongs to the table whose `AITER_CONFIG_*` variable names it,
  under any file name, else to the table its file name holds; any other file
  is an error, not a table to skip.
- `--check` compiles nothing and fails on any kernel the replay would need but
  the cache lacks. Set `AITER_FLYDSL_AOT_TRACEBACK=1` for a failing replay's
  traceback.

---

## 0. Set up the environment

Run everything inside your Python virtualenv, e.g.:

```bash
source /path/to/venv/bin/activate
```

All commands below assume you run them from the repo root (the top-level `aiter`
directory of your checkout).

---

## 1. Run AOT pre-compilation (compile smoke test)

The most direct "test" is to run each module as a `python -m` entry point and
confirm every replay compiles. Each module prints a per-arch summary at the end
and exits 0 when all succeed, 1 on any failure — so it plugs straight into CI.

```bash
# MoE / Mixed-MoE (default CSVs)
python -m aiter.aot.flydsl.moe

# MoE rows of gfx1250 only, which CI's gfx942;gfx950 wheel build leaves out
GPU_ARCHS=gfx1250 python -m aiter.aot.flydsl.moe

# GEMM
python -m aiter.aot.flydsl.gemm

# conv3d
python -m aiter.aot.flydsl.conv

# chunk-gdn-h
python -m aiter.aot.flydsl.chunk_gdn_h

# single-kernel GDN prefill (DEFAULT_SHAPES, or ad hoc H:Hg)
python -m aiter.aot.flydsl.gdn_fused_prefill
python -m aiter.aot.flydsl.gdn_fused_prefill --shape 48:16

# MegaMoE profile bundles (all token buckets and all eight ranks)
python -m aiter.aot.flydsl.mega_moe

# Restrict the deployment profiles when building a smaller custom image.
python -m aiter.aot.flydsl.mega_moe --experts-per-rank 48
```

### Dense, varlen and batch prefill

Use the same AOT cache directory for offline compilation and serving. Select
the target CU count, for example 80 for MI308X, 304 for MI300X or 256 for
MI355X. The wheel build does not compile these shapes.

```bash
export AITER_FLYDSL_AOT_CACHE_DIR=/var/tmp/aiter-fmha
export GPU_ARCHS=gfx942
python -m aiter.aot.flydsl.fmha --cu-num 80 --entries-only --suite models
```

- `--suite models` replays the 111 varlen and 141 batch-prefill workloads
  in `fmha_models.py`. This includes packed ViT QKV, mixed lengths, FP8
  prefill with per-tensor descales and KV pools larger than 4 GiB. The jobs
  preserve the benchmark flags and include KV lengths up to 1M. The CLI
  groups jobs by the objects the runtime selectors request. On gfx942 this
  suite also includes the two deterministic entries described below.
- `--suite deterministic` builds only the gfx942 BF16 D128 sliding-window
  varlen kernels for North Mini Code TP1 (32 Q heads, 4 KV heads, default
  scale, with and without LSE). Both use the cached-prefix example from
  [#10060](https://github.com/ROCm/aiter/pull/10060) (B=9, Q=64, KV=16384,
  window `(4095, 0)`). The fixed kernel takes lengths and window bounds at
  launch, so `--expand` adds no length variants. Changing the head count,
  scale or KV addressing mode requires a separate entry.
- `--suite examples` selects the small GQA examples, including dense forward,
  single-token queries and split-KV. Plain `--suite all` or a command without
  any shape or precision options uses the model and example suites. The
  example defaults are causal BF16 without LSE. `--dtype fp16`, `--dtype fp8`
  (prefill only), `--non-causal` and `--return-lse` apply to examples or
  explicit shapes.
- Use repeated `--shape` options or a space-separated
  `AITER_FLYDSL_AOT_FMHA_SHAPES` to select per-rank model shapes. Explicit
  CLI shapes or a suite override the environment. Use
  `op:B:H:Hkv:D:Dv:Q:KV[:page_size]`. A single length repeats over B.
  Comma-separated lengths give the individual sequences for a mixed batch.
  `dense` uses BSHD, `varlen` separate THD tensors, `packed` a shared QKV
  allocation, `prefill` a flat page list and `vllm` a 2D block table.
  The default page size is 1. A gfx950 prefill shape handled by ASM
  requests no FlyDSL object and replay continues with the next shape.

To prepare a serving model for varying lengths, add `--expand` at build time
and use `expand=True` when preloading its worker. For example, run the
following after setting the cache directory and target as above.

```bash
export AITER_FLYDSL_AOT_FMHA_SHAPES="varlen:3:8:2:256:256:4096,2048,1024:4096,2048,1024 vllm:1:8:2:128:128:1:512:128"
python -m aiter.aot.flydsl.fmha --cu-num 80 --entries-only --expand
```

Run once per worker after selecting its device and before graph capture.
The preload uses fake tensors, so even large KV pools need no real input
buffers. It can build missing objects. It never runs attention.

```python
from aiter.aot.flydsl.fmha import warmup

warmup(expand=True)  # Reads AITER_FLYDSL_AOT_FMHA_SHAPES above.
# For the fixed benchmark suite use warmup(suite="models").
# For only the two gfx942 deterministic entries use warmup(suite="deterministic").
```

**On a disk miss**, a configured shape list is replayed first using causal
BF16 without LSE. If the key is still missing, call warm-up replays the
captured arguments in a subprocess. Common inference calls also sample
Q and KV lengths up to 32K, including batch and mixed-length boundaries.
The same sampling is available offline with `--expand`. The subprocess
builds each missing object once. This is synchronous and can add seconds
to a cold request. Prebuild and preload latency-sensitive deployments.
Cache hits do not start a replay.

The grid is representative. Unusual masks, vectorized KV or a new layout
can need additional entries. Validate deployment shapes on the target GPU
with `AITER_FLYDSL_AOT_RUNTIME_BUILD=0 FLYDSL_RUNTIME_RUN_ONLY=1` before
serving in run-only mode. `AITER_FLYDSL_AOT_WARM_UP_SHAPES=0` disables
call-based replay, `AITER_FLYDSL_AOT_WARM_UP=0` disables all automatic
replays, and `AITER_FLYDSL_AOT_CACHE=0` selects the JIT path.

### FP8 flash attention

The FP8 flash-attention kernel picks its tile, rescale threshold and split-K
factor per call, so a serving process JIT-compiles each new combination on the
request path. `fmha_fp8` replays the wrapper over a grid of batch sizes and
sequence lengths, and once per launcher it can pick, for each head shape in
its `DEFAULT_SHAPES` table. Add a model by
adding an entry (`num_heads, num_kv_heads, head_dim, head_dim_v, layout`, heads
per rank, layout `varlen_cross` for the chunked-prefill serving path).

```bash
# every configured shape
python -m aiter.aot.flydsl.fmha_fp8
# ad hoc shape, without editing DEFAULT_SHAPES
python -m aiter.aot.flydsl.fmha_fp8 --shape 12:12:192:128

# the MiniMax-M3.1 TP4 QKV front, rows 1-128 bisected where the tier or tile switches
python -m aiter.aot.flydsl.qkv_front
```

The PA decode planner compiles one kernel per batch bucket (1, 2, 4, ...,
clipped to the arch's LDS), block size (64 to 1024 threads, from the plan's
task capacity) and dense/windowed mode; batch, capacity, partition cap and
window are passed at launch, and `max_batch_size` only bounds the batch.
`run_aot` replays the whole set up to each arch's LDS limit (16256 on gfx942,
40832 on gfx950, 81792 on gfx1250), so it serves every `max_batch_size`.

```bash
# every planner kernel up to each arch's LDS limit, as the wheel build does
python -m aiter.aot.flydsl.pa_decode_plan
# one arch
GPU_ARCHS=gfx950 python -m aiter.aot.flydsl.pa_decode_plan
```

The gfx1250 MoE build imports aiter, so it needs aiter's C++ core module. An
installed wheel ships it. Built for gfx1250, the module needs a HIP that
declares the cluster launch API, which ROCm 7.2.4's does not; there, build it
once for a CDNA arch first (it has host code only):

```bash
GPU_ARCHS=gfx950 python -c "import aiter"
GPU_ARCHS=gfx1250 python -m aiter.aot.flydsl.moe
```

MegaMoE defaults to every profile the service ships: DeepSeek-V4-Pro r0/r32/r64
(`experts_per_rank=48/52/56`), Kimi-K3 (`experts_per_rank=112`) and
DeepSeek-V4.1-Flash EP4 / EP2 / EP8 (`world_size=4/2/8`,
`experts_per_rank=96/192/48`, MTPR 128/8192/16384/32768 unless `--mtpr` is
given), each for both quants (a8w4 and a4w4) unless `--quant` is given; a4w4
doubles the V4.1-Flash jobs. The expert count is part of the
compiled ABI, so one profile cannot safely reuse another profile's bundle.

### Common arguments

```bash
# Custom CSV(s) — every module supports --csv and accepts multiple paths
python -m aiter.aot.flydsl.moe --csv /path/to/config1.csv /path/to/config2.csv
python -m aiter.aot.flydsl.chunk_gdn_h --csv /path/to/tuned.csv

# MoE: verify an existing cache on CPU instead of compiling
python -m aiter.aot.flydsl.moe --csv /path/to/config.csv --check
```

### MXFP4 activation and stage2 settings

MXFP4 AOT accepts `--swiglu-limit` for a positive finite SiLU/SwiGLU clamp
limit. Omitted standalone callers read `AITER_MXFP4_TUNE_SWIGLU_LIMIT`; an
unset or empty variable preserves SwiGLU limit 7 and unclamped SiLU/Situv2.
Batch `run_aot` (including `PREBUILD_KERNELS` installs) ignores the variable
and always compiles the default limits. Situv2 rejects an explicit limit and
retains its existing `(beta, linear_beta)` variants `(1, 1)` and `(4, 25)`.

Set the same output switches before tuning, AOT and production:
`AITER_FLYDSL_STAGE2_FP8=1` selects FP8 route output for reduce, and
`AITER_MXFP4_INTERMEDIATE=1` selects packed FP4 scatter output for BM128,
BN128/BN256 without bias. With both enabled, reduce uses FP8 and scatter uses
FP4. Bias scatter retains BF16. Each switch is enabled only by the value `1`.

A tuned row can also select FP8 route output by its stage 2 name, without the
switch: a v1 reduce name with an `_fp8` suffix (`..._reduce_fp8`,
`..._reduce_bnt2_fp8_sbm64`) or a v2 reduce name with `fp8` in the output field
(`flydsl_moe2_layout_afp8_wfp4_fp8_..._reduce_...`). Tuning (`--flydsl-stage2-fp8`),
AOT and production all read it from the name. `AITER_FLYDSL_STAGE2_FP8=1` remains
a global override that turns FP8 route output on for every other reduce row.

```bash
# Standalone compilation of a separately tuned limit-5, both-switches CSV.
AITER_FLYDSL_STAGE2_FP8=1 AITER_MXFP4_INTERMEDIATE=1 \
  python -m aiter.aot.flydsl.mxfp4_moe \
  --csv /path/to/limit5-both-winner.csv --swiglu-limit 5
```

The full default `run_aot` model corpus includes Situv2 rows, which reject a
custom limit. Compile custom-limit kernels with the standalone command above,
passing only CSVs compatible with that activation limit.

Production receives `swiglu_limit=5` through its explicit API and the same
stage2 environment. The caller associates each winner CSV with those settings:
CSV shape keys and names do not encode the limit or switches (only FP8 route
output can be named, as above). A limit-5 tuning
run can silently skip a same-key default-limit row without `--all`, or replace
that row with a valid retuned winner under `--all`; switch changes have the
same collision. Use the intended configuration's separate winner file.

Successful AOT compilation must be followed by exact named production replay
with `FLYDSL_RUNTIME_RUN_ONLY=1` in the same FlyDSL cache. Scatter's final BF16
reduction uses the existing C++ auxiliary module, whose build is separate from
the FlyDSL cache. Compilation success by itself establishes neither numerical
correctness nor precompiled replay acceptance.

### Environment variables

| Variable | Purpose | Default |
| --- | --- | --- |
| `AITER_AOT_IMPORT` | Set to `1` so `import aiter` only loads the lightweight JIT core and skips the full top-level op namespace — faster and avoids heavy import side effects during AOT compilation (this is what `setup.py` sets while pre-compiling). | `0` |
| `FLYDSL_RUNTIME_CACHE_DIR` | Cache directory | `~/.flydsl/cache` |
| `AITER_MAX_JOBS` | Optional AITER-local ceiling for concurrent CPU compilation workers. If it is unset, standalone FlyDSL AOT CLIs adopt a valid positive legacy `MAX_JOBS` with a `FutureWarning`; AITER imports and runtime JIT do not. Sizing and precedence follow the shared policy in the [top-level README](../../../README.md#build-parallelism); invalid values use automatic sizing and non-positive values impose a one-worker ceiling. | auto |
| `AITER_FLYDSL_AOT_TIMEOUT` | Wall-clock cap (seconds) of one worker: one kernel, or for the replaying modules the batch of jobs it replays in turn. A worker stuck *alive* past this is killed (and retried); `0` disables. | `1200` |
| `AITER_FLYDSL_AOT_MAX_RETRIES` | Retries for a worker that **died abnormally** (OOM-kill / segfault / timeout-kill). A clean compile error is never retried. `0` disables. | `2` |
| `AITER_CONFIGS` | Resolves the default CSV lookup path (same as the runtime JIT) | repo built-in |
| `ARCH` / `GPU_ARCHS` | Selects which jobs to build, not what arch a job compiles *for* (that comes from the CSV's `gfx`, with legacy `cu_num` fallback). Every module applies it (`GPU_ARCHS` only) before it starts its per-arch replays, so both `python -m` and the `setup.py` path (`run_aot`) honour it. | auto-detect |

> **About the compile target arch.** The arch each kernel is actually compiled
> for is taken from the CSV's `gfx` column, with `cu_num_to_arch(...)` retained
> as a fallback for legacy rows, and applied internally via `FLYDSL_GPU_ARCH`.
> That internal var is overwritten
> for every job, so setting `ARCH` / `GPU_ARCHS` / `FLYDSL_GPU_ARCH` in your shell
> does **not** change what gets built. To cross-compile, use the target `gfx` and
> `cu_num` values in the CSV. Every module additionally runs each target arch in
> its own process with `GPU_ARCHS` pinned and `AITER_AOT_REPLAY=1`, so it builds
> the same kernels on a machine with or without GPUs.

Example:

```bash
AITER_MAX_JOBS=16 python -m aiter.aot.flydsl.moe
```

`run_aot` (the `setup.py` build) runs the modules as stages of one build
rather than one after another. It takes the worker budget once, and the
stages replay side by side, one per eight workers of it (so in turn below
sixteen). Their pools share the budget worker by worker: each worker holds
one of the budget's slots while it runs (a locked file under
`AITER_FLYDSL_AOT_SLOTS`, which `run_aot` sets for its replay processes), so
a stage or arch that finishes leaves its workers to the others. The MoE stage
(`AITER_FLYDSL_AOT_PREBUILD_MOE=1`) starts alone, because it first builds the
C++ modules every replay imports; the others start once it has. A stage that fails does not stop the others:
`run_aot` reports every failure after all have run. A module run on its own
(`python -m aiter.aot.flydsl.<module>`) shares its own budget the same way
between its archs.

The slots are budgeted once, when the build starts: unlike a pool that sizes
itself as it starts, a later stage does not see memory that has run short
since. Workers end with the replay process that supervises them, and replay
processes with the build that started them (`PR_SET_PDEATHSIG`), so a killed
process leaves no worker running without a deadline, holding a slot.

An explicit `AITER_MAX_JOBS` always takes precedence. Legacy adoption copies
the positive value without changing `MAX_JOBS`; without either setting, worker
selection is fully automatic.

---

## 2. Run the "AOT cache hit" test

Compiling successfully is not enough — you also want to verify that the **runtime
actually hits the AOT cache** (no cache miss). That is done by
`op_tests/test_moe_2stage.py`, which wraps test cases with
`aiter.aot.flydsl.common.fail_on_aot_cache_miss`: if the runtime falls back to
JIT compilation, the case fails.

Full flow:

```bash
source /path/to/venv/bin/activate

# (1) First compile the kernels into the cache
python -m aiter.aot.flydsl.moe

# (2) Then run the MoE 2stage test with cache checking.
#     When a case has check_aot_cache=True it routes through
#     test_fmoe_with_aot_cache_check, which raises AssertionError on a cache miss.
python op_tests/test_moe_2stage.py
```

> Note: both steps must use the **same** `FLYDSL_RUNTIME_CACHE_DIR` and run on
> (or target) the **same GPU arch**, otherwise step 2 will be treated as a miss
> because the cache dir / arch don't line up.

---

## 3. Troubleshooting

- **`CSV file not found`**: check the `--csv` path, or whether `AITER_CONFIGS`
  points at a valid config directory.
- **Lots of `[FAIL]` prints + exit code 1**: an individual replay failed;
  stdout names the job and the error. Rerun the module with
  `AITER_FLYDSL_AOT_TRACEBACK=1` (and `--csv` narrowed to the failing table)
  for the traceback. `FlyDSL AOT dry run reached the GPU runtime` means host
  code on the replayed path queries the device in a way `dry_run.py` does not
  stand in for yet.
- **Every kernel fails with the same error** (e.g. `'ArithValue' object has no
  attribute 'ir_value'`): this is a **FlyDSL version mismatch**, not a per-kernel
  problem. Check the *imported* FlyDSL:
  ```bash
  python -c "import flydsl, os; print(flydsl.__version__, os.path.dirname(flydsl.__file__))"
  ```
  If the version is older than the project's `FLYDSL_VERSION` (top-level
  `setup.py`), a stale build is winning on `PYTHONPATH`. Either `pip install` the
  matching version *and* drop the shadowing entry from `PYTHONPATH`, or rebuild
  your local FlyDSL checkout (`scripts/build.sh`, after `pip install
  nanobind==2.12.0` if CMake reports it missing) so the on-`PYTHONPATH` build dir
  is refreshed to the right version.
- **`ReplayHookBroken`, or an `AttributeError` on `JitFunction`, after a FlyDSL
  upgrade**: the replay learns each launch's cache key by hooking two private
  names of FlyDSL's `jit_function` module, `JitFunction._compile_or_execute`
  and `_artifact_cache_key` (`replay.requested_kernels`). A release that renames
  either fails every replay with an `AttributeError`; one whose launches stop
  deriving their key in `_artifact_cache_key` fails them with
  `ReplayHookBroken`. A scan (`SCAN_ARCHS`) also hooks `JitFunction._trace` and
  its `convert_to_jit_arguments` / `get_ir_types`, to trace each distinct
  launch once (`replay._trace_identity`). Update `requested_kernels` for that
  release.
- **Worker OOM / killed (exitcode -9)**: abnormal exits are auto-retried
  (`AITER_FLYDSL_AOT_MAX_RETRIES`) and the default worker count is already
  bounded by the shared CPU and memory policy. If it still happens,
  lower `AITER_MAX_JOBS`. Nested compiler fanout is fixed at one inside each
  AOT worker.
- **A kernel hangs / never finishes**: it is killed once it exceeds
  `AITER_FLYDSL_AOT_TIMEOUT` (default 1200 s) and then retried. Lower the timeout
  to fail faster, or raise it for genuinely slow kernels.
- **`hipModuleLoadData ... hipErrorNoBinaryForGpu` printed but the kernel still
  shows `[OK]`**: expected when AOT-compiling for an arch that is **not** the
  machine's GPU (e.g. building `gfx950` artifacts on a different card). MLIR
  compilation and the cache write succeed; only the *load* step fails, which AOT
  does not need. It is noise, not a failure.
- **Step 2 reports a cache miss**: confirm step 1 actually ran, the cache dir and
  arch match, and the CSV config hasn't changed.
