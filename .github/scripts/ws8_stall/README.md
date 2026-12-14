# ws8-stall experiment (diagnostic branch, not for merge)

## Problem

In about half of the multi-GPU CI jobs on `linux-aiter-do-mi350x-8`, cross-GPU ops
at world size 8 (sometimes 4) take 50–230 ms each (mode ~100 ms) instead of
microseconds. RCCL is affected as well. The slowdown comes in bursts of 1–7 minutes that start at
a test's first ws8 phase, and it pushes the `Tests` step past its 2-hour limit. It did not
reproduce on a local MI350X node with the same tests, test order and CPU pinning.

## Hypotheses

| | Hypothesis | Predicts in this experiment |
|---|---|---|
| H1 | KFD evicts the ranks' user queues; the restore is scheduled ~100 ms later | `EVICT` lines during slow windows; `local` op slow on the evicted ranks; vm deltas show the trigger (page migration, compaction, THP collapse) |
| H2 | Another process (another container) uses the same GPUs and gets time-sliced with ours | `QUEUES` shows more than one owner on a GPU during slow windows, without evictions |
| H3 | The cross-GPU path itself is slow (link/fabric/firmware state) | `car`/`rccl` slow while `local` is fast on every rank, with no evictions and no extra owners |

## What runs

- `monitor.py` runs in the background for the whole test step (started by
  `aiter_test.sh` on this branch). It logs node state once (driver, amdgpu
  parameters, NUMA/THP/compaction settings, GPU NUMA nodes). After that it logs every
  KFD queue eviction, every change in queue owners per GPU, and a 10 s heartbeat:
  GPU busy %/SCLK, node PSI, and deltas of the page-migration, compaction and
  reclaim counters. It only reads `/sys` and `/proc`. KFD sysfs is node-global, so
  other containers' processes show up too.
- `probe.py` runs 4 rounds of fresh ws2, ws4 and ws8 process groups, the way
  the tests spawn ranks. Each rank runs three host-synchronized ops, and per
  second it records p50/max latency: `local` (own GPU only), `car` (aiter custom
  all-reduce, 8 KB lamport path) and `rccl` (RCCL all-reduce, 8 KB).
- The job runs `probe.py`, then the three tests that showed the slowdown in CI
  (`test_ar_add_lamport.py`, `test_custom_allreduce_lamport.py`,
  `test_custom_allreduce.py`), then `probe.py` again. That takes about 30 min on a healthy node (including container setup) and
  under an hour on a slow one, well within the 120 min job limit.
- `analyze.py` reads a job log and, for every slow probe window, lists the
  monitor events inside it. It also compares the eviction rate in slow and
  healthy time.

The job uses `aiter-revert-fast.yml` (`workflow_dispatch`, any ref, chosen runner),
so no PR is needed. That workflow builds aiter from source, so modules are JIT-built on
first use. The probe builds its modules before it times anything.

## Run

```bash
git push -u origin users/vpietila/ci-ws8-stall-probe
.github/scripts/ws8_stall/dispatch.sh 3 ws8_stall_runs
```

About half of the CI jobs are slow, so 3 runs give an ~88 % chance of catching at
least one slow job. A run with no slow windows is still useful: it gives the eviction
rate and queue owners on a healthy node, to compare against.
