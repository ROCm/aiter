# Completion-counter one-stage MoE on gfx1250

本实现采用 DeepGEMM **shared-expert 整行块 completion counter** 的依赖模型。
独立 TG workers 分别执行 GEMM1 和 GEMM2 tasks，通过 global intermediate
payload/scales 交换数据。每个 GEMM1 N tile 完成后 release 增加对应 M tile
的 counter；GEMM2 acquire 等待该行块的所有 producers 完成。无需硬件 cluster。

This implementation follows DeepGEMM's **shared-expert whole-row completion
counter** dependency model. Independent TG workers execute GEMM1 and GEMM2 tasks
and exchange intermediate payload/scales through global memory. Each completed
GEMM1 N tile release-increments its M tile's counter; GEMM2 acquire-waits for all
producers of that row block. Hardware clusters are unnecessary.

融合范围：GEMM1、activation、MX requantization、GEMM2 共用一次计算 kernel
launch。路由、输入量化、最终 top-k gather/reduce 仍在外部。每次调用还有一次
workspace 清零操作，因此完整路径并非只有一次 GPU 操作。

Fusion covers GEMM1, activation, MX requantization, and GEMM2 in one compute
kernel launch. Routing, input quantization, and final top-k gather/reduce remain
external. Each invocation also resets its workspace, so the full path contains
more than one GPU operation.

## Communication methods / 通信方法

| Method / 方法 | Dependency / 依赖 | Data and synchronization / 数据与同步 | Tradeoff / 取舍 |
|---|---|---|---|
| Previous cluster version / 原 cluster 版本 | Fixed M tile ownership / 固定 M tile 所有权 | Global intermediate; cluster barrier / 全局中间结果；cluster barrier | No global polling; fixed TG participation and tails / 无全局轮询；固定 TG 参与及尾部等待 |
| DeepGEMM shared experts; this version / DeepGEMM shared experts；本版本 | Whole M block / 整个 M block | Global intermediate; release counter, acquire polling / 全局中间结果；release 计数、acquire 轮询 | Independent stage tasks; whole-row wait / 两阶段任务独立；等待整行 |
| DeepGEMM routed experts / DeepGEMM routed experts | K-block dependencies / K block 依赖 | Global intermediate; dependency masks and reusable ring slots / 全局中间结果；依赖 mask 和可复用 ring slots | Earlier K consumption; more state and reuse synchronization / 可提前消费 K；状态及复用同步更复杂 |
| CUTLASS example 13 block-resident fusion / CUTLASS 示例 13 block 内融合 | One CTA owns the dependency / 一个 CTA 拥有依赖 | Register/shared-memory intermediate; CTA-local synchronization / 寄存器或共享内存中间结果；CTA 内同步 | Avoids cross-CTA intermediate exchange under supported tile constraints / 在受支持 tile 约束下避免跨 CTA 中间结果交换 |

本版本借鉴 shared-expert 的同步模型，并将其应用到现有 routed expert buffers。
没有移植 DeepGEMM 的完整调度流水线、双 CTA cluster、locality domains 或 routed
K-block mask，也没有把 CUTLASS 描述为单一通用 MoE 同步实现。

This version applies the shared-expert synchronization model to the existing
routed expert buffers. It does not port DeepGEMM's complete scheduler pipeline,
two-CTA clusters, locality domains, or routed K-block masks. The CUTLASS row
refers specifically to example 13, rather than a universal MoE implementation.

## Task scheduling and progress / 任务调度与前进性

设 `H=hidden`、`I=intermediate`、`L=有效 M tile 总数`：配对 gate/up GEMM1
为 `N=2I`，GEMM2 为 `N=H, K=I`。因此 producer 数量按 **2I** 计算。
`T1=2I/BN1`、`T2=H/BN2`，`P=L*T1`、`Q=L*T2`。`L` 由 GPU 上的 expert
ends 得到，不需要 CPU 读回路由计数。

Let `H=hidden`, `I=intermediate`, and `L=total live M tiles`. Paired gate/up
GEMM1 has `N=2I`; GEMM2 has `N=H, K=I`. The producer count therefore uses **2I**.
Define `T1=2I/BN1`, `T2=H/BN2`, `P=L*T1`, and `Q=L*T2`. The GPU derives `L`
from expert ends without copying routing counts to the CPU.

```text
One atomic task head, initially zero:

[0, P)      GEMM1: m = ticket // T1;       n = ticket % T1
[P, P + Q)  GEMM2: m = (ticket-P) // T2;   n = (ticket-P) % T2
[P + Q, ...)      worker exits

worker:
    claim ONE ticket using thread 0
    -> broadcast ticket within this TG through LDS + workgroup barrier
    -> execute task completely (including publication for GEMM1)
    -> claim next ticket
```

关键前进性规则：**禁止预领下一个任务**。第一个 consumer ticket 被领取时，
所有 producer tickets 已被领取。尚未发布的 producer 必然仍由正在执行该任务
的 TG 持有；它不会一边持有未完成 producer，一边等待 consumer。producer
本身不等待其他 TG，因此等待者不会把未启动的 producer 挡在设备外。不依赖
block ID 的启动顺序，也不要求整个 worker pool 同时驻留。

The critical progress rule is **no preclaiming the next task**. When the first
consumer ticket is claimed, all producer tickets have been claimed. Every
unpublished producer is still owned by a TG executing that task; that TG cannot
also wait as a consumer. Producers do not wait for other TGs, so waiting
consumers cannot prevent an unlaunched producer from becoming resident. This
requires neither block-ID launch order nor simultaneous residency of the pool.

没有固定的 producer/consumer TG 角色，也没有跨 TG 的 grid barrier。不过，
consumer 必须等到**全局所有 producer tasks 都被领取**后才有机会开始；它还需
等待自身 M tile 的 counter。主要重叠是 GEMM1 的执行尾部与 GEMM2，尚不支持
每完成一行就立即入队 consumer 或按 K block 提前消费。counter 消除了固定
cluster ownership，但不能保证完全没有等待或达到峰值利用率。

There are no fixed producer/consumer TG roles and no cross-TG grid barrier.
However, consumers become eligible only after **all producer tasks globally
have been claimed**, then wait for their own M tile's counter. Overlap is mainly
between the GEMM1 execution tail and GEMM2. There is no immediate per-row
consumer enqueue or early K-block consumption. Counters remove fixed cluster
ownership but do not guarantee zero waiting or peak utilization.

## N=2048 and N=3072 examples / 调度示例

下面以 GEMM1 的 `N` 和 `BN1=256` 为例。假设两个有效 M tiles `A/B`、8 个
workers、tile 耗时相等且领取顺序理想。表中的分组只是便于说明，实际没有分轮
barrier，TG 完成后立即领取后续任务，TG 编号与 ticket 不绑定。

The examples use GEMM1's `N` and `BN1=256`, with two live M tiles `A/B`, eight
workers, equal tile durations, and ideal claim order. The groups below are
illustrative: there is no round barrier, and a TG immediately claims another
task when finished. TG IDs are not tied to tickets.

| GEMM1 N | Producers per M / 每 M 的 producers | Producer tickets / Producer tickets 分组 | Ready threshold / 就绪阈值 |
|---|---:|---|---:|
| 2048 (`I=1024`) | 8 | `0..7: A[n0..7]`; `8..15: B[n0..7]` | 8 |
| 3072 (`I=1536`) | 12 | `0..7: A[n0..7]`; `8..15: A[n8..11], B[n0..3]`; `16..23: B[n4..11]` | 12 |

`N=3072` 是 12 个 tiles；原 cluster8 的 `8+4` 尾部不再强制四个 TG
等待同一个 expert，空出的 workers 可以领取另一个 M tile 的任务。只有一个
M tile 时仍只有 12 个 producer tasks，因此并行度仍受工作量限制。如果 3072
指的是 **GEMM2 N=H**，它定义的是 12 个 consumer tiles；ready threshold
仍由 GEMM1 的 `2I/BN1` 决定。

`N=3072` means 12 tiles. The old cluster8 `8+4` tail no longer forces four TGs
to wait for the same expert; available workers can claim another M tile's work.
A single M tile still provides only 12 producer tasks, so available work still
limits parallelism. If 3072 instead means **GEMM2 N=H**, it defines 12 consumer
tiles; the ready threshold remains GEMM1's `2I/BN1`.

### 32 experts, one M tile each / 32 experts，每个一个 M tile

对于 GEMM1 `N=3072, BN1=256`，共有 `32*12=384` 个独立 producer tasks。
假设设备能同时执行本 kernel 的 256 个 TG，选择 `WORKERS=256`：

For GEMM1 `N=3072, BN1=256`, there are `32*12=384` independent producer tasks.
Assume the device can run 256 TGs of this kernel simultaneously and choose
`WORKERS=256`:

```text
First 256 tickets:
    experts 0..20: all 12 N tiles each          (252 tasks)
    expert 21: N tiles 0..3                    (  4 tasks)

Remaining 128 producer tickets:
    expert 21: N tiles 4..11                   (  8 tasks)
    experts 22..31: all 12 N tiles each        (120 tasks)

Once all 384 producers have been claimed:
    free workers claim GEMM2 tasks
    each consumer waits only for its row's counter == 12
    outstanding producers continue on their current workers
```

| Scheduling / 调度 | Initial useful producer TGs / 初始有效 producer TG | Constraint / 约束 |
|---|---:|---|
| Original 32 clusters of 4 / 原 32 个 cluster4 | 128 | Each TG owns three N tiles / 每 TG 固定三个 N tiles |
| Original 32 clusters of 8 / 原 32 个 cluster8 | 256 | Fixed `8+4` tail within each expert / 每 expert 固定 `8+4` 尾部 |
| Current independent tasks / 当前独立任务 | Up to 256 / 最多 256 | Workers refill from 384 tasks / 从 384 个 tasks 动态补充工作 |

这里的 256 是驻留能力假设，不代表一个 TG 必然对应一个 SM/CU。默认 worker
数使用设备报告的 multiprocessor count；可显式设置 256。实际并发度受 LDS、
寄存器和设备调度影响。此例说明可用并行度，不构成实测性能或加速比结论。

The assumed residency of 256 does not imply one TG per SM/CU. The default worker
count uses the device-reported multiprocessor count; 256 can be selected
explicitly. LDS, registers, and device scheduling determine actual concurrency.
This example illustrates available parallelism, not measured performance or a
speedup claim.

## Publication and visibility / 发布与可见性

```text
Producer: every writer wave
    GEMM1 complete K reduction -> activation -> MX quantization
    -> device-scope TDM payload stores + device-scope scale stores
    -> tensor_wait(0)
    -> s_wait_storecnt(0)
    -> agent release fence
    -> workgroup barrier
    -> thread 0 only: atomic_add(row_counter, 1, Release, Agent)

Consumer:
    thread 0: volatile atomic load(row_counter, Acquire, Agent)
              repeat with s_sleep(1) until count >= T1
    -> workgroup barrier
    -> agent acquire fence in every reader wave
    -> GEMM2 device-scope intermediate payload AND scale loads
```

- 每个完整 GEMM1 N tile 只增加一次 counter。payload 与 scales 都完成写回
  才能发布，不能只等 tensor engine，也不能让 lane 0 早于其他 writer waves
  发布。release RMW 链与观察最终计数的 acquire 建立所有 producers 的依赖。
- 消费者只有 thread 0 轮询，TG barrier 传递同步，每个 reader wave 在读取前
  还执行 acquire fence。这里直接使用真正的 Acquire load，不依赖名字含有
  acquire、实际却是 Monotonic 的 helper。
- GEMM bodies 使用逻辑 `cluster_m=cluster_n=1`、`defer_c_wait=0` 和
  `device_scope_io=1`。没有 physical cluster metadata、cluster barrier
  或跨 TG multicast。TG 内 LDS 传递 ticket 与跨 TG broadcast 是不同概念。
- 两个 GEMM 共用按较大需求分配的 LDS arena，额外分配一个 4-byte ticket。
  下次领取前的 workgroup barrier 防止 ticket 被提前覆盖，也保护 arena 复用。

- Each complete GEMM1 N tile increments exactly once. Both payload and scales
  must finish storing before publication; waiting only for the tensor engine
  or publishing before other writer waves is insufficient. Release RMW chains
  and an acquire observing the final count establish all producer dependencies.
- Only thread 0 polls; the TG barrier transfers synchronization, and every
  reader wave also executes an acquire fence before reading. This uses a real
  Acquire load rather than a helper named acquire that actually uses Monotonic.
- GEMM bodies use logical `cluster_m=cluster_n=1`, `defer_c_wait=0`, and
  `device_scope_io=1`. There is no physical cluster metadata, cluster barrier,
  or cross-TG multicast. LDS ticket distribution within a TG is distinct from
  cross-TG broadcast.
- Both GEMMs share an LDS arena sized to the larger requirement, plus a four-byte
  ticket. The workgroup barrier before the next claim prevents premature ticket
  overwrite and protects arena reuse.

基础 TDM builder 保留 device-scope cache policy：loads 和 quant-scale stores
使用 device scope bit `16`，TDM output 使用 `16|3`。这参考现有
[split-K exchange](../splitk_fused_epilogue_gfx1250.py)，仍需硬件指令及可见性验证。

The base TDM builder retains the device-scope cache policy: device scope bit
`16` for loads and quant-scale stores, and `16|3` for TDM output. This follows
the existing [split-K exchange](../splitk_fused_epilogue_gfx1250.py); emitted
instructions and hardware visibility still require validation.

## Workspace and replay / Workspace 与重复执行

workspace 使用 int32，第 0 个 word 是 task head，第 `(m+1)*32` 个 word 是
M tile `m` 的 counter，彼此间隔 128 bytes。总大小为
`(allocated_M_tiles+1)*128` bytes。host 检查总 tickets 加每 worker 的终止
领取不会溢出 int32。live rows 必须不超过已分配容量。

The workspace is int32: word 0 is the task head, and word `(m+1)*32` holds M tile
`m`'s counter, with 128 bytes between entries. Its size is
`(allocated_M_tiles+1)*128` bytes. The host checks that total tickets plus one
terminal claim per worker fit int32. Live rows must fit the allocated capacity.

wrapper 每次在选定 stream 上分配并清零独立 workspace，然后在同一 stream
launch。graph capture 包含清零，因此 replay 不会沿用旧计数。没有全局缓存或
kernel 内 grid 初始化 barrier。调用者提供的 intermediate payload/scales
同样必须独立，不能被并发调用共享或与输入输出 alias。

Each wrapper invocation allocates and zeros a private workspace on the selected
stream, then launches on that stream. Graph capture includes the reset, so
replay cannot retain old counters. There is no global workspace cache or
in-kernel grid initialization barrier. Caller-provided intermediate payload and
scales must likewise be disjoint across concurrent invocations and must not
alias inputs or outputs.

代价包括全局 task-head 原子竞争、每 producer 一次 counter 原子操作、consumer
轮询、workspace 清零、全量 intermediate 流量，以及整行等待。尚未通过性能测试
证明这些代价低于原 cluster 方案。

Costs include global task-head atomic contention, one counter atomic per
producer, consumer polling, workspace reset, full intermediate traffic, and
whole-row waits. Benchmarks have not established whether these costs are lower
than the previous cluster implementation.

## Enable / 启用

```bash
export AITER_USE_GROUPED_GEMM=1
export AITER_FLYDSL_ONE_STAGE_MOE=1
export AITER_FLYDSL_ONE_STAGE_WORKERS=0  # Device multiprocessor count; e.g. 256 to override

export AITER_TDM_TILE_M=64
export AITER_TDM_TILE_M2=64
export AITER_TDM_TILE_N=256
export AITER_TDM_TILE_N2=256
export AITER_TDM_M_WARP=1
export AITER_TDM_N_WARP=4
export AITER_TDM_M_WARP2=1
export AITER_TDM_N_WARP2=4
```

`AITER_FLYDSL_ONE_STAGE_CLUSTER_SIZE` 和 `AITER_FLYDSL_ONE_STAGE_CLUSTERS`
已移除且不再读取；请改用 `AITER_FLYDSL_ONE_STAGE_WORKERS`。
`OneStageMoeConfig` 的 `cluster_size/persistent_clusters` 同样替换为 `workers`。
两阶段路径的 cluster geometry 和 persistent-worker 设置不控制本调度器。
关闭 opt-in 仍使用原来的两阶段路径。计时 hook 报告 `one_stage_moe`，包括
wrapper 的 workspace reset 成本，具体边界取决于现有计时工具。

`AITER_FLYDSL_ONE_STAGE_CLUSTER_SIZE` and `AITER_FLYDSL_ONE_STAGE_CLUSTERS` are
removed and no longer read; use `AITER_FLYDSL_ONE_STAGE_WORKERS` instead.
`OneStageMoeConfig.cluster_size/persistent_clusters` are likewise replaced by
`workers`. Two-stage cluster geometry and persistent-worker settings do not
control this scheduler. Disabling the opt-in retains the existing two-stage
path. Timing hooks report `one_stage_moe`, including the wrapper's workspace
reset cost within the existing timing tool's measurement boundaries.

已有 routed buffers 可直接使用 [`flydsl_one_stage_moe`](../../one_stage_moe.py)
与 [`OneStageMoeConfig`](config.py)。expert ends 遵循 contiguous-M routing
契约：expert starts 按 `tile_m` 对齐，允许空 experts，最终有效行数不超过
容量。这些设备数据约束由 routing 保证，不通过 CPU readback 检查。

Already-routed buffers can use [`flydsl_one_stage_moe`](../../one_stage_moe.py)
with [`OneStageMoeConfig`](config.py). Expert ends follow the contiguous-M
routing contract: starts align to `tile_m`, empty experts are allowed, and the
last valid row fits capacity. Routing guarantees these device-data constraints;
they are not checked through CPU readback.

支持 MXFP4/MXFP8 activations 与 MXFP4 weights、配对 gate/up 的
SiLU/SwiGLU/SiTUv2、可选 bias、BF16/FP16 输出，以及可选 preshuffled MXFP4
payload。`H` 和 `2I` 为 1024 的倍数，`BN` 为 256 的倍数，`BK` 为 128 的
倍数，N 不允许不完整 tile；两个阶段 M tile 相同，每 TG 四个 waves。
不支持 compact/P2P dispatch 和 scatter-combine，必须启用 GEMM1 融合
requantization；关闭 full-K scale prologue，使用 preshuffled A scales。

Supported: MXFP4/MXFP8 activations with MXFP4 weights, paired gate/up
SiLU/SwiGLU/SiTUv2, optional biases, BF16/FP16 output, and optional preshuffled
MXFP4 payloads. `H` and `2I` must be multiples of 1024, `BN` a multiple of 256,
and `BK` a multiple of 128, with no partial N tiles. Stages share the same M
tile; each TG has four waves. Compact/P2P dispatch and scatter-combine are
unsupported. Fused GEMM1 requantization is required; full-K scale prologue is
disabled and A scales are preshuffled.

## Validation / 验证

本改动仅在 Windows CPU 上验证，**没有进行 FlyDSL gfx1250 编译、GPU 数值
验证或性能测试**。CPU 模型不能验证 GPU memory model 或实际 cache 行为。

This change is validated only on a Windows CPU host. **FlyDSL gfx1250
compilation, GPU numerical validation, and benchmarks have not been run.** The
CPU model cannot validate the GPU memory model or actual cache behavior.

```bash
python op_tests/test_one_stage_moe_config.py
python -m compileall -q aiter/ops/flydsl/kernels/one_stage_moe_gfx1250 \
    aiter/ops/flydsl/one_stage_moe.py aiter/ops/flydsl/grouped_moe_gfx1250.py
```

14 个 CPU tests 覆盖配置/溢出检查、cache key、host workspace 每次清零及
stream 顺序。调度测试直接解释生产 kernel AST，模拟每 TG 四个独立推进的
waves、原子 ticket/counter、TG barriers 和受限驻留。36 组配置覆盖单 worker、
超额启动、不同 N tile 数、空 experts、空 batch 和部分 M tiles；另有
32 experts、384 producers、256 workers、64 TG 驻留的场景。检查任务恰好
执行一次、发布前所有 writer waves 完成、消费前整行就绪以及无调度死锁。

The 14 CPU tests cover configuration/overflow checks, cache keys, per-call host
workspace reset, and stream ordering. Scheduling tests interpret the production
kernel AST, modeling four independently advancing waves per TG, atomic
tickets/counters, TG barriers, and limited residency. Thirty-six configurations
cover one worker, oversubscription, differing N tile counts, empty experts, an
empty batch, and partial M tiles. An additional case uses 32 experts, 384
producers, 256 workers, and residency of 64 TGs. Checks establish exactly-once
task coverage, all writer waves finishing before publication, whole-row
readiness before consumption, and absence of scheduling deadlock in the model.

真机上需先与相同输入/布局的两次 launch 路径比较 intermediate payload/scales
及有效输出，再测 repeated calls、expert ends 改变的 graph replay、独立
scratch 的并发 stream、不同 worker 数及超额启动。检查 release/acquire
atomics、device-scope 访问和 waits 的生成指令，再比较包括 reset 的端到端时间。

On hardware, first compare intermediate payload/scales and valid outputs
against the two-launch path with identical inputs/layouts. Then test repeated
calls, graph replay with changing expert ends, concurrent streams with disjoint
scratch, varying worker counts, and oversubscription. Inspect emitted
release/acquire atomics, device-scope accesses, and waits before comparing
end-to-end timing including reset.

## References / 参考

- [Reusable TDM GEMM body](../mxfp4_preshuffle_gfx1250_tdm.py).
- [DeepGEMM shared counter wait and publication](https://github.com/deepseek-ai/DeepGEMM/blob/c7849af3eeb532b37c44983cf8951d6ddad9c457/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe.cuh#L712-L720): `SharedLinear2` waits with `ld_acq`; lines 1237–1250 publish with `red_add_rel` after TMA-store completion.
- [DeepGEMM shared task scheduling](https://github.com/deepseek-ai/DeepGEMM/blob/c7849af3eeb532b37c44983cf8951d6ddad9c457/deep_gemm/include/deep_gemm/scheduler/mega_moe.cuh#L422-L472): separate `SharedLinear1` / `SharedLinear2` tasks.
- [CUTLASS block-resident fusion example](https://github.com/NVIDIA/cutlass/blob/e13f5cd4142c43efc37c2f6339923eb4a57afb99/examples/13_two_tensor_op_fusion/README.md).
