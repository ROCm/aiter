# One-stage MoE handoff / 换容器交接记录

Updated: 2026-12-04. Workspace: `/app/aiter`.
Branch: `dev/one_stage_moe`.
Base HEAD: `21eed3f91d04da85255e00d0a2fbf7964e751ca1`.

**这是为换容器保存的进度提交，实现未完成。缓存修复后的融合 shared=1 尚未通过 GPU 验证。**
**This is a progress checkpoint for container migration, not a completed implementation. Fused shared=1 has not been GPU-validated after the cache fix.**

## 1. Goal and interfaces / 目标与接口

Fuse routed GEMM1 + activation/requantization + GEMM2 + EP scatter + cross-rank
sync + combine into one persistent kernel. Reuse the FP8 shared-expert GEMMs
from PR https://github.com/ROCm/aiter/pull/9047 so local shared compute overlaps
the combine rendezvous.

Preserve the existing single-GPU `flydsl_one_stage_moe` signature for debugging.
The new EP entry point is `flydsl_one_stage_moe_ep`.
MegaMoE selects the experimental integration with `AITER_FLYDSL_ONE_STAGE_MOE=1`.
Dispatch and workspace resets remain separate; S1F and concurrent next-layer
plan prefetch are disabled on this resident-worker path. Only BF16 combine is
supported. Shared FP8 inputs remain local and bypass dispatch.

Scheduling: each worker completes its routed tasks and retires remote stores,
then publishes its completion flag. The last worker coordinates the cross-rank
rendezvous; other workers execute statically assigned shared up/down tiles.
Shared down waits for its M row's up tiles. Routed reduction starts after the
rendezvous; shared outputs are added after their down tiles become ready.
The coordinator owns no shared tiles, so sync never depends on shared completion.

Shared geometry currently: `64x128x128`, `2x2` waves, `nb3`.
The final binary's residency limits the worker count. Multiple shared experts
are represented in the implementation, but their fused GPU validation is pending.

## 2. Recorded results / 已记录结果

Native EP4 workload: DSV4.1 Flash, TPR128, H5120/I2304, 384 global / 96 local
experts, topk6, routed A4W4, one layer, warmup2/iters3. Pinned FlyDSL0.4.1.
Timings below are historical observations, not validation of the latest code.

| Case | Result | Native median | Artifact |
|---|---|---:|---|
| Split shared=0 | Accuracy PASS; logits diff 0.02149352 | 206.055 us | `baseline.log` |
| Initial fused shared=0, scalar combine, 256 workers | Accuracy PASS; same logits diff | 249.468 us | `fused0_scalar.log` |
| Initial fused shared=1, 512 workers | GPU memory faults on all ranks | Invalid | `fused1.log` |
| Recovery EP2 shared=1, 512 workers | Reproduced fault at 0xb509f000 | Invalid | `recover_shared1_ep2.log` |
| EP2 with kernarg preload disabled | Stalled during benchmark preparation, before fused kernel | No result | `recover_shared1_nopreload_ep2.log` |
| EP2 after cache fix | Stalled during benchmark preparation, before fixed fused kernel | No result | `cachefix_shared1_ep2.log` |

The scalar combine has since been replaced with vector buffer loads/stores;
that latest combine has compiled offline but has not been GPU-validated.
Do not infer speedup or a stable regression from the latest implementation yet.

### Isolated shared-expert GPU test

After recovery, `shared_smoke.py` completed both standalone shared stages:
M128, H5120, I2304, one expert, both using `64x128x128 nb3`.

- Up + SiLU + MXFP8 quantization: completed.
- Down: completed.
- Logits diff: **1.8582366035329555e-05**, passes the script's `<0.001` criterion.
- `checkAllclose(atol=0.05, rtol=0.05)` emitted a warning:
  **97 / 655360** elements exceeded tolerance; max abs delta **0.103515625**.
- This was not a strict elementwise allclose pass.
- Log: `shared_smoke.log`.

### CPU / compile checks

- `python op_tests/test_one_stage_moe_config.py`: **26 tests PASS**.
- Includes two new production-factory closure/cache regression tests.
- Actual pinned FlyDSL cache-key check now distinguishes ranks, arena handles,
  and shared configurations.
- CPU-only compilation with pinned0.4.1: standalone and EP4 shared=1 **PASS**;
  log `cachefix_compile.log`.
- Black/Ruff passed for the latest edited kernel and CPU test; earlier changes
  passed their checks. `git diff --check` passed.
- Offline compilation still emits the pre-existing `group` closure warning in
  `mxfp4_preshuffle_gfx1250_tdm.py:1635`; compilation succeeds.

## 3. Definite cache bug and fix / 已确认的缓存问题

FlyDSL0.4.1's closure fingerprint includes primitive scalar/tuple values but
ignores captured dataclass instances. `make_one_stage_moe` captured `config`
and `ep`, so rank, embedded arena handle, shared specs and some routed options
were invisible to the disk-cache identity.

Before the fix, actual compiler manager keys for rank0, rank1 with a different
arena address, and shared=1 were all:
`23e6455ed23d6ee348b2209786f9d264`.

The kernel factory now captures a scalar SHA256 suffix derived from the full
`repr((config, ep))` and uses it in the kernel name. This makes the specialization
visible to the pinned compiler without changing public launch signatures.
CPU tests cover rank, arena, shared count/geometry and standalone codegen options.

**The collision is proven; whether it fully explains the observed memory fault
still requires GPU testing. Do not claim the fault is fixed yet.**

Another compatibility fix: pinned0.4.1 does not accept `compile_only=True`.
The host compiles with ALL device-pointer arguments replaced by null public
`PointerJitArg` placeholders, checks compiled residency, then launches real args.
No live pointer may leak into that preliminary compile call.

## 4. Current GPU/process blocker / GPU 与进程阻塞

At the final checkpoint, `rocm-smi --showpids` still reported our processes:

| Role | Container PID | Host / KFD PID |
|---|---:|---:|
| Test rank0 | 3952 | 53411 |
| Test rank1 | 3953 | 53412 |
| Elastic launcher | 3943 | 53399 |
| Outer runner | 3938 | Not recorded |

GPUs0/1 were busy; GPUs2/3 last reported idle. Recheck after container change;
**these PIDs are historical and may be recycled—verify ownership before killing.**

SIGTERM and SIGKILL from the container returned `Permission denied` even with
same-root ownership and CAP_KILL present. AppArmor label:
`docker-default//&unconfined (enforce)`; Seccomp=0.
AppArmor is a suspect, not a confirmed cause without host audit logs.
An earlier kill attempt returned `No such process` because the user had already
removed those older jobs; do not attribute that cleanup to the agent.

Host audit check:

```bash
sudo journalctl -k --since "30 minutes ago" | grep -E 'apparmor="DENIED".*signal'
```

User plans to recreate the container, adding this to the original Docker options:

```bash
--security-opt apparmor=unconfined
```

Keep existing GPU devices and mounts. Recreating the container may not by itself
recover a GPU hang; confirm a tiny tensor operation completes before resuming
multi-GPU tests. No new idle-monitor loop was started during this resumed work.

## 5. Files and preservation / 文件与保存

Modified implementation files:

- `aiter/ops/flydsl/grouped_moe_gfx1250.py`
- `aiter/ops/flydsl/one_stage_moe.py`
- `aiter/ops/flydsl/kernels/gemm_a8w8_gfx1250.py`
- `aiter/ops/flydsl/kernels/mega_moe_gfx1250/mega_moe.py`
- `aiter/ops/flydsl/kernels/mega_moe_gfx1250/stages/combine_fused.py`
- `aiter/ops/flydsl/kernels/mega_moe_gfx1250/types.py`
- `aiter/ops/flydsl/kernels/one_stage_moe_gfx1250/{config.py,kernel.py,README.md}`
- `op_tests/multigpu_tests/bench_mega_moe.py`
- `op_tests/test_one_stage_moe_config.py`

New implementation files included in the checkpoint:

- `aiter/ops/flydsl/shared_expert.py`
- `aiter/ops/flydsl/kernels/shared_expert_gfx1250.py`
- `aiter/ops/flydsl/kernels/one_stage_moe_gfx1250/epilogue.py`

Preserve the user's original `3rdparty/composable_kernel` gitlink difference
and untracked `aiter/jit/flydsl_aot/`. Neither is part of our implementation backup.
Do not format the submodule or discard these user changes.

Artifacts: `/workspace/experiments/one_stage_ep_20261204/`.
This report is saved both there and at `/app/aiter/ONE_STAGE_MOE_HANDOFF.md`.
Implementation backups beside the artifacts:

- `implementation_tracked.patch`: tracked implementation diff against HEAD.
- `implementation_snapshot.tar.gz`: current versions of changed/new source files
  and this report, excluding the user's submodule/AOT artifacts.

**Ensure `/app/aiter` and `/workspace` are backed by retained host mounts or copy
them out before removing the old container. Uncommitted/untracked changes and
container-local logs do not survive container deletion automatically.**

## 6. Environment and resume order / 环境与恢复顺序

Pinned compiler installed at `/tmp/aiter-one-stage-flydsl041` (FlyDSL0.4.1).
This `/tmp` install may disappear. Recreate it with the same package source,
for example `python -m pip install --no-deps --target /tmp/aiter-one-stage-flydsl041 flydsl==0.4.1`.
System FlyDSL was0.5.0; previous PR validation used0.5.5. Do not silently switch
compiler versions when comparing results.

MORI dependencies used by runners:
`/workspace/benchmarks/dsv41_flash_ep4_s1f_20261130/deps`.
The runner also reads environment settings and the elastic wrapper from
`/workspace/benchmarks/dsv41_flash_shared_fallback_20261202/`.
Keep these directories. `/usr/local/bin/gpu-lock` was not installed; recheck it
in the new container and use it if available. Always check GPU PIDs before launch.

1. Verify branch, dirty files, mounts, compiler and dependencies. Read this report
   and `STATE.md`; do not restart implementation from scratch.
2. Verify old jobs are gone, GPUs idle, and a tiny GPU add + synchronize completes.
3. Check the unchanged single-GPU routed interface against its existing reference.
4. Run EP2 shared=1 to validate the cache fix, then EP4 shared=0/1. Confirm actual
   launch/accuracy completion rather than treating import or compile as success.
5. If a memory fault remains, isolate launch stages and capture fault location;
   kernarg-preload-disabled testing has not yet reached the target kernel.
6. Validate shared>1, partial M, uneven token counts across ranks, alternating
   inputs and graph replay. Local token counts must not select collective layouts.
7. Tune worker count/geometry and compare native timings with split shared=0.
   The earlier256-worker scalar-combine result regressed; do not call performance
   good until the final vector/shared implementation has real measurements.
8. Update the experimental README and results. The user requested a progress
   commit and push before container migration. This report is part of that
   checkpoint; use `git log -1` to obtain its commit ID. GPU validation remains
   pending despite committing the progress.

Commands after recovery:

```bash
cd /app/aiter
python op_tests/test_one_stage_moe_config.py
rocm-smi --showpids
ONE_STAGE_TEST_WORLD=2 python /workspace/experiments/one_stage_ep_20261204/run.py cachefix_ep2_retry 1 512
# After the prior run exits and a fresh idle check succeeds:
python /workspace/experiments/one_stage_ep_20261204/run.py cachefix_ep4_shared1 1 512
```

`run.py LABEL SHARED_COUNT WORKERS [TPR...]`: only exact label `baseline` disables
one-stage. EP2 uses192 global experts (96/rank), so it is a debug workload, not
DSV4.1 Flash EP4 performance. EP2's environment JSON currently omits the later
selected-device override; fix recording before formal comparisons.

`run_single.py` launches `shared_smoke.py` onGPU0. Its O_EXCL marker
`shared_smoke.claimed` prevents duplicate launches. Old wait monitor7407 and
smoke8471 have exited. Remove the marker only after confirming no old launcher
or monitor remains; preserve the previous log before rerunning.

Telegram bridge was restarted for thread
`01a22b8c-3c83-7433-88ef-d0fb960d5dd9`, last containerPID3399.
After recreation, check `/workspace/config/codex/telegramctl.sh status` and use
the existing two-way bridge only. Do not send Telegram messages directly.
User prefers Chinese-first bilingual updates. No subagents are authorized.
