# ws8-stall experiment (diagnostic branch, not for merge)

## Problem

In about half of the multi-GPU CI jobs on `linux-aiter-do-mi350x-8`, cross-GPU ops
at world size 8 (sometimes 4) take 50–230 ms each (mode ~100 ms) instead of
microseconds. RCCL is affected as well. The slowdown comes in bursts of 1–7 minutes that start at
a test's first ws8 phase, and it pushes the `Tests` step past its 2-hour limit. It did not
reproduce on a local MI350X node with the same tests, test order and CPU pinning.

## What the first CI run showed (run 49286965557)

The probe reproduced the slowdown: ws8 was slow in 123 of 126 seconds, while ws2 and
ws4 were healthy. During ws8 the monitor counted ~2,300 KFD queue evictions of
~200 ms each across all eight GPUs, about 174 evicted ms per second per rank, against
0.2–1.1 ms/s at ws2/ws4. No GPU ever had a second queue owner, and the `local` op
stayed mostly fast. So H1 (queue eviction) holds, H2 is ruled out, and H3 is unlikely.
The node had `numa_balancing=0`, THP `always`, `compaction_proactiveness=20`,
1.6 TB of page cache, and page migration bursts of up to 1M pages per 10 s. The
container's CPUs are all on NUMA node 0, while GPUs 4–7 sit on node 1.

What is still unknown is **why** the queues are evicted at ws8 and not at ws4.

Runs 49290458522 and 49297599253 (another node) were slow too. In every fresh ws8
world the evictions start ~40 s after launch, about 16 s into the measurement,
after a burst of ~900k migrated pages and direct compaction during init. While the
evictions last, the vm counters show few migrations but steady `pgmigrate_fail`
(~2,500 per 10 s). In the first version of the probe, ws2/ws4 worlds measured for
only 10 s and ended ~20 s after launch, **before** that onset. So "ws8 only" may
just mean "lives longer than ~40 s". This version measures every world for 40 s.

## Result: THP is the trigger (run 49318897595)

| spec (3 rounds, interleaved) | slow s | evicted ms/s per rank | eviction triggers |
|---|---|---|---|
| `8` | 32/93 | 126 | svm=1269 userptr=373 |
| `8+nothp` | **0/93** | **0.4** | none |
| `8+bind0` | 58/100 | 131 | svm=1086 userptr=279 |
| `2`, `4`, `4@4-7`, `4@0,1,4,5` | 1/132 | 2–20 | userptr |

With THP off for the ranks (`prctl(PR_SET_THP_DISABLE)`), the KFD evictions
disappear entirely. Binding host memory to NUMA node 0 changes nothing. The
triggers are MMU-notifier invalidations of the ranks' GPU-mapped host memory
(SVM and userptr ranges), presumably from khugepaged collapse and compaction of
THP pages.

`aiter_test.sh` on this branch now turns THP off for itself and every test it
starts (`AITER_TEST_NO_THP=1`, the default here). That is a per-process setting,
inherited across fork and exec, and it changes nothing on the node. The next run
checks it on the real tests (see Run).

## Hypotheses for the trigger (before the result)

| | Hypothesis | Predicts in this experiment |
|---|---|---|
| T0 | Time, not size: a node-wide timer (e.g. proactive compaction resuming after its deferral) evicts any process group alive for more than ~40 s | every spec turns slow at the same onset, including `2` |
| T1 | World size itself: with more ranks there are more IPC-shared buffers, and each eviction fans out to every rank that maps them | `8` slow; `4@4-7` and `4@0,1,4,5` healthy |
| T2 | Spanning NUMA nodes or using the far node's GPUs | `4@0,1,4,5` or `4@4-7` slow as well |
| T3 | THP: khugepaged collapse or THP splits migrate pages under the ranks' mappings | `8+nothp` healthy; triggers `userptr`/`svm`, unmap `mmu_notify_migrate` |
| T4 | Host pages on the far NUMA node get migrated (compaction/proactive reclaim) | `8+bind0` healthy |
| T5 | VRAM/GTT pressure | trigger `ttm` |

## What runs

- `probe.py` runs 3 rounds of fresh process groups, the way the tests spawn ranks.
  The world specs (`<ws>[@<gpus>][+<variant>]`) are
  `2 4 4@4-7 4@0,1,4,5 8 8+nothp 8+bind0`, and their order rotates each round.
  Every world measures for 40 s.
  Each rank runs three host-synchronized ops, and per second the probe records
  p50/max latency: `local` (own GPU only), `car` (aiter custom all-reduce, 8 KB
  lamport path) and `rccl` (RCCL all-reduce, 8 KB). Each rank also subscribes to
  its own KFD SMI events on its GPU (no privileges needed). These report every
  queue eviction with its trigger (svm/userptr/ttm/...), the restore time, and
  unmap-from-GPU and migration events with their triggers. `+nothp` sets
  `PR_SET_THP_DISABLE` and `+bind0` sets `set_mempolicy(MPOL_BIND, node 0)` in each
  rank before torch loads. Both are per-process settings, with no node-wide change.
- `monitor.py` runs in the background for the whole test step (started by
  `aiter_test.sh` on this branch). It logs node state once, then every KFD queue
  eviction node-wide, every change in queue owners per GPU, and a 10 s heartbeat
  with GPU busy %/SCLK, PSI and the page-migration, compaction, THP and
  reclaim counters. It only reads `/sys` and `/proc`.
- `analyze.py` reads a job log and prints a per-world table and a per-spec
  summary: slow seconds, evicted ms/s per rank as the monitor sees it and as the
  ranks report it, and the eviction triggers. It then lists the slow windows with
  their evictions by GPU (`-v` adds the heartbeats). It also reads logs from the
  first version of the probe.

The job uses `aiter-revert-fast.yml` (`workflow_dispatch`, any ref, chosen runner),
so no PR is needed. That workflow builds aiter from source, so modules are JIT-built on
first use. The probe builds its modules before it times anything. A job takes
about 25 min of probe time plus container setup.

## Run

```bash
git push origin users/vpietila/ci-ws8-stall-probe
.github/scripts/ws8_stall/dispatch.sh 2 ws8_stall_runs
# check the mitigation on the tests that were slow (healthy: ~90, ~85, ~140 s;
# slow jobs: 350-370, 420-435, 600-710 s)
WS8_TESTS="op_tests/multigpu_tests/test_ar_add_lamport.py op_tests/multigpu_tests/test_custom_allreduce_lamport.py op_tests/multigpu_tests/test_custom_allreduce.py .github/scripts/ws8_stall/probe.py" \
    .github/scripts/ws8_stall/dispatch.sh 2 ws8_stall_runs
# re-download and analyze runs that already finished
.github/scripts/ws8_stall/dispatch.sh fetch 49286965557 49290458522
```

The workflow passes only the test list through, so change the probe defaults
(`DEFAULT_WORLDS`, rounds, seconds) on the branch to vary the experiment.
