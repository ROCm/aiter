# gfx1250 all-to-all for the DP lm_head logits exchange

Status: **draft, written while the GPUs were busy**. The SDMA path has been
measured on 4x MI455X (gfx1250). The CU path (`a2a_gfx1250`) and
`test_gfx1250_all_to_all.py` have **not run on a GPU yet**. What has been
checked is listed in [Status](#status). The test is the next step.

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
- Launch: 512 threads per block, blocks = min(CUs, packs / 2048). The main loop
  issues ngpus x 4 remote 16-byte loads per thread before any store.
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

## 4. Measurements so far (4x MI455X, idle GPUs, 2026-12-09)

These come from a standalone benchmark that preceded this test, same methods.
µs per call, slowest rank, median. "eager" is what ATOM runs today.

| method | R=768 eager | R=768 graph | R=1536 eager | R=1536 graph |
|---|---|---|---|---|
| RCCL a2a + permute (`all2all`) | **410.2** | (not capturable) | **628.6** | - |
| `all_gather(use_custom=True)` + keep rows (`allgather`)¹ | 785.7 | 728.5 | 1546.4 | 1436.3 |
| `all_gather` NCCL (pynccl) + keep rows | 1044.3 | (capture failed) | 1845.7 | - |
| SDMA a2a, copy-in + permute | 282.8 | 284.7 | 526.2 | 528.6 |
| SDMA a2a, zero-copy + permute | **227.5** | 229.3 | **421.0** | 421.9 |
| CU `a2a_gfx1250` | not run yet | | | |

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

**Estimate, not measured.** CU `gather_last` at about 0.8 TB/s would take about
185 µs at R=768 and about 370 µs at R=1536. Writing the final layout directly
saves the ~100 µs permute that SDMA cannot avoid, so CU should match or beat
SDMA. At small R, CU should win clearly: one launch, against SDMA's post kernel,
cross-rank handshake and 3–4 launches. Whether SDMA keeps an edge above some R
is what the test must show.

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

## 7. Next steps

1. **Validate on a GPU.** Run `pytest` on 4 idle gfx1250 GPUs. If it fails, the
   likely suspects are:
   - the `custom_all_to_all` routing on gfx1250, i.e. `_a2a_transport_ok` and
     whether `input_buffer` views resolve (`get_buffer_RD` on the pool base plus
     `src_off`);
   - the gfx1250 transports (IPC / VMM / symm_mem).
2. **Measure.** Run `--perf --graph` over `PERF_ROWS` and fill in the CU row of
   section 4. Tune `threads`, `unroll` and block count of `a2a_gfx1250` if it
   does not reach the all-gather's rate. Compare one block per CU with more.
3. **Wire it into ATOM**, depending on the result. ATOM's `all2all` mode could call
   `dp_group.all_to_all(logits_shard, 0, -1)` (no permute), and let `tgemm.mm`
   write `logits_shard` into `dp_group.all_to_all_buffer(...)` (zero-copy).
   Then drop `ATOM_DP_LM_HEAD_MODE=allgather` from the gfx1250 recipes.
4. **Beyond an exchange.** Sampling and the lossless ratio verify only need
   per-row statistics: per-shard logsumexp, the logit at the draft ids, a
   Gumbel-max draw within top-p. Computed shard-locally, these would replace
   the 252 KiB-per-row exchange with a few bytes.
