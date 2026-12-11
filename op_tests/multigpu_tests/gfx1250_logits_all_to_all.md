# gfx1250 all-to-all for the DP lm_head logits exchange

Status: **validated on 4x MI455X (gfx1250), 2026-12-10**.
`test_gfx1250_all_to_all.py` passes: CU, SDMA (stacked and 2D) and all-gather
are bit-exact with RCCL, including back-to-back calls and graph replays.
Timings are in [section 4](#4-measurements-4x-mi455x-idle-gpus): the 2D SDMA
path, zero-copy, is the fastest at every R >= 24 (R=768: 117 µs, vs 156 µs CU
and 278 µs RCCL) and within 5–15% of the fabric's measured ceiling from R=768
up; the Lamport all-gather stays the fastest at R <= 12.

**Dependency:** the 2D SDMA path (`layout="rows"`, test methods `sdma2d*`)
needs `cco_sdma_put2d_ptr__thread`, added by
[ROCm/mori#1202](https://github.com/ROCm/mori/pull/1202) and not in MORI main
yet. Everything else in this PR works with current MORI: without the symbol,
`layout="rows"` raises at construction and the test skips `sdma2d*`. See
section 3.

## 1. Where the op is used

ATOM, DeepSeek-V4.1-Flash, served as DEP4 (`-tp 4 --enable-dp-attention
--enable-expert-parallel`). ATOM rewrites that into DP=4 with attention TP=1:
see `atom/model_engine/engine_core_mgr.py`, `config.tensor_parallel_size = 1`.

The decode LM head is `ParallelLMHead._dp_sharded_logits` in
`atom/model_ops/embed_head.py`. Each DP rank:

1. pads its hidden rows to the DP-agreed height R and all-gathers the hidden rows
   of the 4 ranks -> `[4R, hidden]`;
2. projects them onto its 1/4 vocab slice ->
   `logits_shard [4R, V/4]` bf16 (V = 129280, V/4 = 32320);
3. **exchanges** them so it ends with `[R, V]`: its own rows over the whole
   vocab. That exchange is this op.

`ATOM_DP_LM_HEAD_MODE` picks step 3:

| mode | what it does | data received a rank |
|---|---|---|
| `all2all` (**ATOM's default**) | RCCL `all_to_all_single`, then a (W <-> R) permute | 3 x R x 64,640 B |
| `allgather` | all-gather along the vocab dim, keep own rows | 3 x 4R x 64,640 B (4x the all-to-all) |
| `argmax` | exchange only per-row (max, id) | tiny; greedy only |

ATOM's own gfx1250 recipes set `ATOM_DP_LM_HEAD_MODE=allgather`:

- `recipes/DeepSeek-V4.1-Flash.md`, section "gfx1250 (MI455X)";
- `recipes/DeepSeek-V4.md`. Its stated reason is "avoids RCCL
  `all_to_all_single`, which cannot be captured into a hipGraph on gfx1250".

That reason dates from when the head was inside the decode graph. Before ATOM
#3736 (2026-11-24), `logits_in_graph = (TP == 1)` put it there under
DP-attention. Since #3736 the decode graph records the forward only, and the head
runs eagerly after it (`ModelRunner.run_lm_head`; ATOM's CLAUDE.md says the
same). So `all2all` should work today. This was found by reading the code and
**not verified at runtime**.

The upshot: the exchange runs **eagerly**, and the baseline to beat is RCCL
all-to-all + permute.

### When the exchange runs

`_can_use_dp_sharded_head` allows it only on **pure decode steps**:

- every DP rank is decoding (`running_tokens_are_unified`);
- not on prefill or mixed steps;
- not on draft steps.

It also needs the logits, so:

- **Greedy-only steps skip it.** The verify head (`ArgmaxVerifyHead`) samples
  from local logits.
- **The production benchmark always takes it.** It samples with temperature
  1.0 and top_p 0.95, and sets `ATOM_SPEC_LOSSLESS_SAMPLING=1`, so the ratio
  verify reads the logits. That makes it one exchange per decode step.

## 2. Cases and data volume

R = rows a rank = **6 x the decode bucket of the busiest DP rank**:

- 6 rows a request: DSpark `--num-speculative-tokens 5`, the decoded token plus
  5 drafts;
- the bucket: `--cudagraph-capture-sizes`, `1..8, 12, 16, 24, ..., 64, 80, 96,
  112, 128, 160, 192, 200..256`, capped at `--max-num-seqs`.

See ATOM `atom/utils/forward_context.py`, `_running_tokens`.

Each rank:

- sends a `[R, 32320]` bf16 block to every peer: R x 64,640 B, i.e.
  **252 KiB a row**, because every row carries the whole vocab;
- receives one block from each of the 3 peers;
- keeps its own block.

| concurrency (4 ranks) | max-num-seqs | steady R | block a peer | sent a rank | input a rank `[4R, 32320]` |
|---|---|---|---|---|---|
| 1 request / rank | - | 6 | 0.37 MiB | 1.1 MiB | 1.5 MiB |
| C32 | 128 | 48 | 3.0 MiB | 8.9 MiB | 11.8 MiB |
| C64 | 64 | 96 | 5.9 MiB | 17.8 MiB | 23.7 MiB |
| C128 | 64 | 192 | 11.8 MiB | 35.5 MiB | 47.3 MiB |
| C256 | 128 | 384 | 23.7 MiB | 71.0 MiB | 94.7 MiB |
| C512 | 128 | 768 | 47.3 MiB | 142 MiB | 189 MiB |
| C1024 | 256 | 1536 | 94.7 MiB | 284 MiB | 379 MiB |

"Steady R" assumes concurrency / 4 requests per rank. During ramp-up and tail,
or when the 4 ranks hold unequal loads, R falls on smaller buckets; it never goes
below 6.

The test's `PERF_ROWS` is `(6, 12, 48, 96, 192, 384, 768, 1536)`. Except at the
smallest R, this is **bandwidth-bound**, not the latency-bound regime of a
typical decode all-reduce.

## 3. The two implementations in this PR

### CU: `a2a_gfx1250` (custom all-reduce family)

`csrc/include/custom_all_reduce_gfx1250.cuh`, reached through
`GroupCoordinator.all_to_all` → `CustomAllreduce.custom_all_to_all` →
`ops.all_to_all_gfx1250`.

It mirrors the gfx1250 all-gather (`ag_gfx1250_lastdim`), which **pulls**:

- Each rank reads row block `rank` of every rank's registered input, in place,
  through the same `RankData`.
- `start_sync` waits until every rank has published its input; `end_sync` waits
  until no peer still reads ours.
- `gather_last=True` writes `[R, W*C]` directly, so no permute is needed.
  `gather_dim=0` gives the `all_to_all_single` layout.
- Zero-copy: the producer can write into `all_to_all_buffer(...)`, a view of the
  registered pool, and call `all_to_all(..., registered=True)`.
- Graph capture works as for the gfx9 kernel: staged, or read in place when
  capture registers the input.
- Launch: 512 threads per block, blocks = min(512, packs / 2048), i.e. up to
  two blocks a CU on MI455X (256 CUs). Capping at one a CU was 10–15% slower
  at R >= 192 (R=768: 181 vs 155 µs). The main loop issues ngpus x 4 remote
  16-byte loads per thread before any store.
  - A `__builtin_amdgcn_sched_barrier(0)` keeps the compiler from sinking each
    load to its store.
  - A clang `ext_vector_type` pack keeps the arrays out of scratch.
  - Checked in the gfx1250 ISA: 0 scratch, 82 VGPRs at W=4, 144 at W=8.
- No `scales` on gfx1250: `should_custom_a2a` returns False, so the call falls
  back to NCCL.

Before this PR, `_a2a_transport_ok()` excluded gfx1250 outright, so on MI455X
`GroupCoordinator.all_to_all` always went to NCCL.

### SDMA: `aiter/ops/sdma_all_to_all.py` (`SdmaAllToAll`)

Built on aiter's `SdmaComm`, i.e. MORI cco SDMA queues plus a hipIpc arena.

- **One call**:
  1. a 1-workgroup post kernel. Thread p is peer p. It does a READY handshake:
     write into p only once p has said its receive region is free for this
     epoch. Then it posts `put_ptr` with a remote signal, split over 4 queues.
  2. a CU copy of the own block;
  3. a 1-workgroup wait kernel that spins until every (peer, queue) signal has
     counted this call.
- **State** lives on the device: epoch, ready flags, expected counts. So it is
  graph-capturable.
- **Output layout**: stacked `[W*R, C]`. SDMA copies are linear, so `[R, V]`
  needs a separate permute, about 100 µs at R=768.

### SDMA 2D: `SdmaAllToAll(layout="rows")`

The permute costs as much as the transfer (R=768: 118 µs transfer, 108 µs
permute), so the 2D variant writes `[R, V]` directly:

- A peer's block is one rectangle: R rows of 64,640 B, source pitch 64,640 B,
  destination pitch V x 2 = 258,560 B, at column `rank * 64,640` of the peer's
  `[R, V]`. gfx1250 has a rectangle copy packet (`COPY_LINEAR_RECT_GFX12`, MORI
  `ccoSdma::put2d`). At 16-byte elements both pitches fit its 16-bit field,
  so R up to 64Ki rows is one packet. With `num_queues=n` the R rows are split
  over n queues; n=1 is the fastest (section 4) and what the test uses.
- **MORI change needed.** MORI's FFI has `put2d` on windows only. aiter keeps
  its data in a hipIpc arena, not a MORI window, so it needs a raw-pointer
  entry point: `ccoSdma::put2dPtr` / `get2dPtr` in `include/mori/cco/cco.hpp`
  and `cco_sdma_{put,get}2d_ptr__<coop>` in
  `src/cco/device/cco_device_wrapper.cpp`, the 2D counterparts of
  `cco_sdma_{put,get}_ptr__<coop>` with the same `flags` word; aiter passes
  `REMOTE_SIGNAL`. Proposed in
  [ROCm/mori#1202](https://github.com/ROCm/mori/pull/1202), not in MORI main
  yet. Without it `layout="rows"` raises at construction, before any kernel is
  loaded, and the test skips it.
- **One wave per (peer, queue)** in the post kernel. MORI submits the lanes of
  one wave that target different (peer, queue)s one group after another. A 2D
  group costs ~3.5 µs, so 12 of them in one wave made the post kernel 43 µs
  at every R, and the 2D path slower than the linear one up to R=192.
  Separate waves run side by side; each (peer, queue) still has one poster.
- The own block is a strided CU copy into `[R, V]`, overlapping the SDMA
  transfers.

## 4. Measurements (4x MI455X, idle GPUs)

### `test_gfx1250_all_to_all.py --perf --graph` (2026-12-10)

µs per call, slowest rank, median of 7 x 10 back-to-back calls, eager (what
ATOM runs today). `rccl`, `sdma` and `sdma_zc` include the permute to
`[R, V]`; `cu*` and `sdma2d*` write `[R, V]` directly. `_zc` / `_reg`: the
input already sits in the op's buffer (zero-copy); otherwise it is copied in.
Every custom path served every case, except `allgather`, which fell back to
NCCL at R >= 768 (input > 128 MiB). Block a peer = R x 64,640 B; a rank sends
3 blocks.

`sdma*` use 4 queues, `sdma2d*` 1.

| R | block a peer | sent a rank | rccl | allgather | cu | cu_reg | sdma | sdma_zc | sdma2d | sdma2d_zc | ceiling¹ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6 | 379 KiB | 1.11 MiB | 44.0 | **14.7** | 36.9 | 34.8 | 33.5 | 32.0 | 23.9 | 21.4 | 0.8 |
| 12 | 758 KiB | 2.22 MiB | 59.2 | **18.3** | 34.5 | 31.8 | 35.9 | 33.2 | 25.3 | 22.5 | 1.6 |
| 24 | 1.48 MiB | 4.44 MiB | 144.2 | 28.2 | 38.2 | 33.3 | 39.3 | 35.9 | 28.2 | **23.7** | 3.1 |
| 48 | 2.96 MiB | 8.88 MiB | 153.6 | 84.9 | 42.4 | 36.8 | 46.0 | 40.3 | 32.9 | **27.4** | 6.2 |
| 96 | 5.92 MiB | 17.8 MiB | 175.8 | 139.2 | 51.4 | 42.2 | 62.4 | 52.3 | 43.5 | **33.9** | 12.5 |
| 192 | 11.8 MiB | 35.5 MiB | 213.6 | 217.2 | 76.0 | 59.9 | 95.7 | 79.0 | 63.0 | **46.5** | 25.0 |
| 384 | 23.7 MiB | 71 MiB | 277.7 | 409.4 | 117.8 | 88.3 | 159.0 | 129.1 | 100.4 | **70.5** | 50.0 |
| 768 | 47.3 MiB | 142 MiB | 278.0 | 790.0 | 211.3 | 155.6 | 282.0 | 226.7 | 173.2 | **117.4** | 100.0 |
| 1536 | 94.7 MiB | 284 MiB | 482.2 | 1545.2 | 396.6 | 290.6 | 525.1 | 419.8 | 317.8 | **211.1** | 199.9 |

¹ Bytes sent a rank / 1.49 TB/s, the highest rate measured on this fabric
(below): the transfer time alone, without any fixed cost.

Graph replays of the capturable methods are within 1–3 µs of eager, except
`allgather` (up to 7% faster) and `cu` copy-in at large R (R=768: 160 µs graph
vs 211 µs eager, since capture registers the input and skips the copy-in).

SDMA zero-copy (stacked) split in its parts (µs):

| R | transfer (post + wait) | permute | sum | effective rate |
|---:|---:|---:|---:|---:|
| 6 | 27.7 | 7.5 | 32.9 | 0.04 TB/s |
| 96 | 34.0 | 20.3 | 51.8 | 0.55 TB/s |
| 384 | 71.1 | 58.7 | 129.2 | 1.05 TB/s |
| 768 | 118.2 | 108.0 | 227.1 | 1.26 TB/s |
| 1536 | 213.3 | 207.1 | 420.6 | 1.40 TB/s |

### Is 2D SDMA the best? (separate probes, 2026-12-10)

Queue count, `sdma2d_zc`, µs (TB/s sent a rank):

| queues | R=48 | R=192 | R=768 | R=1536 | R=3072 |
|---:|---:|---:|---:|---:|---:|
| 1 | **27.9** (0.33) | **46.5** (0.80) | **117.7** (1.27) | **211.7** (1.41) | **398.8** (1.49) |
| 2 | 29.2 | 47.9 | 118.8 | 212.4 | 400.3 |
| 4 | 33.7 | 52.6 | 123.3 | 217.1 | 405.3 (1.47) |
| 8 | 52.3 | 70.9 | 153.2 | 271.4 | 506.9 (1.18) |
| `cu_reg` | 36.4 | 59.9 | 155.0 | 291.5 | 583.5 (1.02) |

More queues add post cost (one more 2D submission each) and no bandwidth.

One call of `sdma2d_zc`, kernel trace, µs:

| queues | R | post kernel | own-block copy | wait kernel | post start → wait end |
|---:|---:|---:|---:|---:|---:|
| 1 | 6 | 9.2 | 3.4 | 2.5 | 19.1 |
| 1 | 48 | 8.7 | 4.2 | 7.0 | 24.0 |
| 1 | 192 | 8.6 | 10.7 | 18.9 | 43.0 |
| 1 | 768 | 8.4 | 38.0 | 62.9 | 113.6 |
| 1 | 1536 | 8.3 | 70.0 | 124.7 | 207.4 |
| 4 | 768 | 12.9 | 37.9 | 65.2 | 120.0 |

The transfer starts when the post kernel has posted and runs during the copy
and the wait: R=768 moves 142 MiB in ~101 µs, 1.47 TB/s. The post kernel,
~8.5 µs at any R, is the READY handshake (one cross-GPU round trip) plus one
2D submission per peer.

CU + SDMA at once: a share of each block's rows pulled by the CU kernel, the
rest by 2D SDMA, on two streams (µs; the two-stream harness itself adds
~17 µs at 0%):

| CU share | R=768 | R=1536 | R=3072 |
|---:|---:|---:|---:|
| 0% | **140.2** | **234.5** | **422.5** |
| 12.5% | 149.9 | 258.1 | 504.5 |
| 25% | 155.2 | 255.0 | 592.4 |
| 50% | 159.1 | 322.8 | 695.5 |

Any CU share is slower: the two compete for the same limit, the XGMI links
and remote memory, which SDMA alone nearly fills. 1.49 TB/s sent a rank (3
links, ~0.5 TB/s each way) is the measured ceiling, not a datasheet number.

What this shows:

- **R >= 24: `sdma2d_zc` is the fastest**: 1.3–1.4x faster than `cu_reg`
  from R=384 up (R=768: 117 vs 156 µs; R=1536: 211 vs 291 µs), 2.4x faster
  than RCCL at R=768.
- **It is close to optimal at large R.** Time ≈ ~10–20 µs fixed + bytes /
  1.49 TB/s: R=768 is 85% of the ceiling, R=1536 95%. What is left is the
  post kernel and the launch gaps, not bandwidth.
- **R <= 12: the Lamport all-gather is the fastest** (15–18 µs vs 21–23 µs),
  although it receives 4x the data: one push, no handshake, one kernel.
  `sdma2d_zc` cannot go much below ~19 µs (post + copy + wait kernels and the
  handshake). A Lamport-style push all-to-all would be the small-R choice.
- **Without the MORI change, `cu_reg` is the fastest** at R >= 48: 1.8x
  (R=768) to 4x (R=48) faster than RCCL and 1.3–1.5x faster than stacked SDMA,
  whose permute eats its bandwidth lead.
- **Copy-in costs 25–50%** at large R (`cu` vs `cu_reg`: 211 vs 156 µs;
  `sdma2d` vs `sdma2d_zc`: 173 vs 117 µs at R=768). The lm_head GEMM should
  write into the op's buffer (`all_to_all_buffer` / `send_view`).
- **CU has a ~31–35 µs floor at R <= 24.** It does not move with the block
  count (swept 16..512): start handshake, remote read and end handshake.
- **RCCL is faster here than in the earlier standalone benchmark** (279.8 vs
  410.2 µs at R=768; RCCL 2.30.7). The SDMA numbers match it within 1 µs, so
  the difference is in RCCL, not in the setup.

### Earlier standalone benchmark (2026-12-09)

This preceded the test and used the same methods.

| method | R=768 eager | R=768 graph | R=1536 eager | R=1536 graph |
|---|---|---|---|---|
| RCCL a2a + permute (`all2all`) | **410.2** | (not capturable) | **628.6** | - |
| `all_gather(use_custom=True)` + keep rows (`allgather`)¹ | 785.7 | 728.5 | 1546.4 | 1436.3 |
| `all_gather` NCCL (pynccl) + keep rows | 1044.3 | (capture failed) | 1845.7 | - |
| SDMA a2a, copy-in + permute | 282.8 | 284.7 | 526.2 | 528.6 |
| SDMA a2a, zero-copy + permute | **227.5** | 229.3 | **421.0** | 421.9 |
| CU `a2a_gfx1250`, zero-copy (from the test above) | 155.1 | 156.7 | 290.8 | 293.5 |

¹ Whether the custom all-gather kernel actually served this is unverified.
`should_custom_ag` caps the input at `AITER_CUSTOM_AG_MAX_SIZE`, 128 MiB by
default at W=4, so larger inputs fall back to NCCL. The new test records the
path it took.

Breakdown of one SDMA call at R=768 (47.3 MiB a peer):

- **Transfer**: about 120 µs, i.e. about 1.2 TB/s sent a rank.
- **Permute**: about 100 µs.

Post-kernel time by number of queues: 12 µs with 1, 20 µs with 4, 36 µs with
8; the 4 queues are posted one after another.

Reference rates, sent or received a rank, at large blocks:

| path | rate |
|---|---|
| SDMA | 1.05–1.19 TB/s at ≥ 60 MiB blocks; 0.88 TB/s at 30 MiB |
| CU stores into the peers (Triton copy kernel) | 0.69–0.73 TB/s |
| the custom all-gather above | about 0.82 TB/s received |

The pre-test estimate for CU was about 185 µs at R=768 and 370 µs at R=1536;
the measured 155 / 291 µs beat it. Stacked SDMA keeps no edge over CU at any R,
because of the permute; 2D SDMA, which has none, beats CU from R=48 up. At small
R all of them are even (~29–35 µs), not the clear CU win that was expected.

## 5. Running it

```bash
# correctness, 4 ranks: CU / SDMA / all-gather vs RCCL, bit for bit;
# also back-to-back calls on reused buffers and graph replays
pytest op_tests/multigpu_tests/test_gfx1250_all_to_all.py
# timing over the decode cases (+ graph replays)
python op_tests/multigpu_tests/test_gfx1250_all_to_all.py --perf --graph
python op_tests/multigpu_tests/test_gfx1250_all_to_all.py --perf --rows 6 96 768 --no-check
```

Before running:

- **The GPUs must be idle.** On a shared machine, check that
  `/sys/class/kfd/kfd/proc/` has no other process. Other tenants skewed earlier
  runs by 10–15%.
- **SDMA needs MORI** built with `BUILD_CCO_SDMA=ON` for gfx1250, and
  `HSA_ENABLE_SDMA` not 0.
  - The test sets `MORI_SOCKET_IFNAME=lo`.
  - `SdmaComm` sets `MORI_ENABLE_SDMA=1` itself.
  - If SDMA is unavailable, the test warns and compares CU and RCCL only.
  - `sdma2d*` also needs `cco_sdma_put2d_ptr__thread`
    ([ROCm/mori#1202](https://github.com/ROCm/mori/pull/1202)) in MORI's device
    bitcode (section 3); without it the test warns and skips them.
- **The first run JIT-builds** `module_custom_all_reduce_gfx1250`, which now
  contains `all_to_all`.

## 6. Gotchas found on the way (SDMA / FlyDSL on gfx1250)

- **Own-block copy:** don't copy the own block with `hipMemcpyAsync(kind =
  hipMemcpyDeviceToDeviceNoCU)` next to ≥ 4 MORI SDMA queues per peer. The puts
  stalled about 2.5 ms per call: 121 µs became 2626 µs. With 1 queue it is fine.
  `SdmaAllToAll(own_copy="cu")`, the default, avoids it.
- **No timer instruction:** gfx1250 has no `s_memrealtime` ("Cannot select"), so
  spins give up after a poll count, not a wall-clock deadline.
- **FlyDSL type annotations:** no `from __future__ import annotations` in a file
  with FlyDSL kernels. `fx.Int64` annotations then become strings and the
  arguments arrive as 32 bits.
- **`flyc.compile` launches the kernel:** give kernels a `live` flag and
  compile them with `live=0`.
- **`if` in a FlyDSL kernel body is a device branch:** names assigned inside it
  are not visible after it.
- **Concurrent posts lose signals:** MORI drops remote signals of concurrent puts
  on the same (peer, queue). Keep one poster per (peer, queue).
- **Posts to several (peer, queue)s from one wave are serial:** MORI's
  thread-scope post handles one (peer, queue) group per pass (reserve, write,
  doorbell). Put each (peer, queue) on its own wave to overlap them.
- **A kernel that fails to load poisons the next torch launch:**
  `hipErrorNoBinaryForGpu` from a FlyDSL module load (e.g. an extern missing
  from the MORI bitcode) is reported by the next torch kernel as its own. Check
  for the extern in the bitcode before compiling.

## 7. Next steps

1. ~~Validate on a GPU~~ and ~~measure~~: done 2026-12-10, see section 4. The
   block-count sweep moved the launch from one block a CU to up to two.
   `threads` and `unroll` were not swept.
2. **Land the MORI entry point**
   ([ROCm/mori#1202](https://github.com/ROCm/mori/pull/1202),
   `cco_sdma_put2d_ptr__thread`), then 2D SDMA becomes usable outside this
   machine. The linear post kernel could also take one wave per (peer, queue);
   it was not tried, since the stacked layout needs the permute anyway.
3. **Small R.** At R <= 12 every path except the Lamport all-gather sits at
   ~29–35 µs. A Lamport-style push all-to-all below a size cutoff (each rank
   writes its blocks with sentinels into the peers' inboxes, as
   `lamport_ag_gfx1250` does) should bring it near 15 µs.
4. **Wire it into ATOM.** With the MORI change: `SdmaAllToAll(layout="rows")`,
   with the lm_head GEMM writing `logits_shard` into `send_view(...)`. Without
   it: `dp_group.all_to_all(logits_shard, 0, -1)` (no permute), the GEMM
   writing into `dp_group.all_to_all_buffer(...)`. Either way, drop
   `ATOM_DP_LM_HEAD_MODE=allgather` from the gfx1250 recipes.
5. **Beyond an exchange.** Sampling and the lossless ratio verify only need
   per-row statistics: per-shard logsumexp, the logit at the draft ids, a
   Gumbel-max draw within top-p. Computed shard-locally, these would replace
   the 252 KiB-per-row exchange with a few bytes.
