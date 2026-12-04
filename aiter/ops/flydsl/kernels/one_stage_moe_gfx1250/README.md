# Static-scheduled completion-bytemap MoE on gfx1250

独立 TG workers 分别执行 GEMM1 和 GEMM2 tasks，通过 global intermediate
payload/scales 交换数据。每个 GEMM1 N tile 独占一个 completion byte，完成后
发布 `1`；GEMM2 等待该 M tile 的全部 bytes。完成发布不使用 atomic RMW，
任务按 worker ID 静态分配，不再使用 atomic task head。无需硬件 cluster。

Independent TG workers execute GEMM1 and GEMM2 tasks and exchange intermediate
payload/scales through global memory. Each GEMM1 N tile owns one completion byte
and publishes `1`; GEMM2 waits for all bytes of its M tile. Publication requires
no atomic RMW. Tasks are statically assigned by worker ID; no atomic task head remains.
Hardware clusters are unnecessary.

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
| DeepGEMM shared experts / DeepGEMM shared experts | Whole M block / 整个 M block | Global intermediate; release counter, acquire polling / 全局中间结果；release 计数、acquire 轮询 | Independent stage tasks; whole-row wait / 两阶段任务独立；等待整行 |
| This version / 本版本 | Whole M block / 整个 M block | Global intermediate; single-writer bytes, device-scope I/O / 全局中间结果；独占 byte、device-scope I/O | No completion RMW; polls multiple bytes / 无 completion RMW；需检查多个 bytes |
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

所有 workers 使用同一份静态 task 编号，没有固定 producer/consumer 分组。
设 `L` 为有效 M tiles、`T1=2I/BN1`、`T2=H/BN2`，则
`P=L*T1`、`Q=L*T2`。`L` 来自 GPU 上的 expert ends。

All workers use the same static task numbering, with no separate producer and
consumer pools. Let `L` be live M tiles, `T1=2I/BN1`, `T2=H/BN2`,
`P=L*T1`, and `Q=L*T2`. The GPU obtains `L` from expert ends.

```python
for ticket in range(worker_id, P + Q, num_workers):
    if ticket < P:
        m, n = ticket // T1, ticket % T1
        gemm1(m, n)
        publish_byte(m, n)
    else:
        m, n = (ticket - P) // T2, (ticket - P) % T2
        wait_for_all_producer_bytes(m)
        gemm2(m, n)
```

每个 worker 先完成自己的 producer tickets，再进入 consumer 区间；没有
跨 TG 的 phase barrier，因此可与其他 workers 的 producer 尾部重叠。
任务分配没有 atomic、LDS ticket 或 ticket 广播 barrier。

Each worker finishes its own producer tickets before entering the consumer
range. There is no cross-TG phase barrier, so consumers can overlap other
workers' producer tails. Assignment needs no atomic, LDS ticket, or ticket
broadcast barrier.

静态调度要求整个 worker pool 能驻留：否则等待中的 consumer 可能占满 GPU，
阻止尚未启动的 producer。host 先 compile-only，再通过编译产物的
`max_blocks_per_cu()` 查询（含实际 LDS/VGPR 等资源）检查
`workers <= max_blocks_per_cu * CU_count`，超出则在 launch 前报错。
此上限不是 GPU 资源预留；测试在 gpu-lock 下独占 GPU 运行，不支持并发启动
多个依赖全池驻留的 kernels。不能直接沿用原动态调度的 oversubscription 保证。

Static scheduling requires residency for the entire worker pool. Otherwise,
waiting consumers can prevent unlaunched producers from running. The host
compiles without dispatching, queries the artifact's `max_blocks_per_cu()`
(including actual LDS/register usage), and rejects
`workers > max_blocks_per_cu * CU_count` before launch. This query does not
reserve resources. Tests run with exclusive GPU access under gpu-lock;
concurrent kernels that each require whole-pool residency are unsupported.
The former dynamic scheduler's oversubscription guarantee no longer applies.

## Shared mainloop / 共享主循环

当两个阶段的 `GemmTile` 相同、K 都是完整 tile 且足够填满配置的 pipeline 时，
调度器选择输入/权重指针、N 和 K，然后调用同一份 GEMM prologue/mainloop。
A/B 和 scale 的地址步长、K-loop 次数都随当前 stage 变化。主循环完成后，
运行时 stage 分支选择现有 activation+requant epilogue 或普通输出 epilogue。
不同 tiling、K 残余 tile 或短 K 保留原来的两个 GEMM body。

With identical `GemmTile` configurations, full K tiles, and both reductions
covering the configured pipeline, one prologue/mainloop serves both stages.
Pointers, N, K, payload/scale strides, and loop bounds follow the selected stage.
A runtime branch then selects the existing activation+requant or passthrough
epilogue. Different tilings, ragged K tails, and short reductions retain the
separate GEMM bodies. Consumer readiness is checked before the shared body;
producer completion is published only after its epilogue and ending TG barrier.

`tdm_as_in_prologue=True` 复用独立 GEMM bodies 的完整 K scale 预加载路径；
当前不与共享 mainloop 组合。默认仍关闭，`tdm_b_th` 默认仍为 0。
AS 预加载增加 LDS，必须重新检查 worker pool 的驻留上限。

`tdm_as_in_prologue=True` uses the separate GEMM bodies' full-K scale preload;
it does not currently combine with the shared mainloop. It remains disabled
by default, and `tdm_b_th` still defaults to 0. AS preloading increases LDS,
so the worker pool must be checked against the new compiled residency bound.

For Flash EP4 TPR128 / M32N256K128, kernel function code shrinks from 11,220 to
8,036 bytes (28.4%); `.text` including padding shrinks from 11,648 to 8,448 bytes.
VGPR135, SGPR105, scratch0, and LDS60KiB are unchanged. Const/random timing is
close to the previous version; this does not demonstrate an I-cache bottleneck.
Both versions pass alternating-input checks for A4W4 M32/M64 and A8W4 M32.

## Publication and visibility / 发布与可见性

```text
Producer: GEMM1 body, every writer wave
    K reduction -> activation -> MX quantization
    -> device-scope TDM payload stores + device-scope scale stores
    -> s_wait_storecnt(0) -> tensor_wait(0) -> ending workgroup barrier
Scheduler:
    thread 0 only: store_u8(row_flags[n], 1, Monotonic, Agent)

Consumer:
    first wave: lanes poll distinct bytes using volatile Monotonic/Agent loads
                repeat with s_sleep(1) until each assigned byte == 1
    -> workgroup barrier
    -> GEMM2 device-scope intermediate payload AND scale loads
```

- 每个 producer 独占一个 byte；GEMM1 内部完成输出等待及 TG barrier 后，
  thread 0 才发布。调度器不再重复 wait/barrier，也不调用 release/acquire
  fence，因此这条交接路径没有额外 `global_wb` / `global_inv`。
- consumer 第一 wave 按 lane 并行轮询，超过 32 个 producers 时分批检查。
  保留 TG barrier，保证其他 waves 不会在就绪检查完成前进入 GEMM2。
- 此实现依赖 gfx1250 的 device-scope payload/scales/flag 访问和显式完成等待，
  不能直接推广到普通低 scope 的缓存访问。CPU 调度测试不验证硬件可见性；
  GPU 验证需要交替输入，避免相同输入 replay 掩盖过期数据。

- Each producer owns one byte. The GEMM1 body completes output stores and a
  TG rendezvous before thread 0 publishes. The scheduler adds no duplicate
  waits/barrier or release/acquire fences (`global_wb` / `global_inv`).
- The first consumer wave polls bytes in batches of 32. Its TG barrier remains
  necessary to keep other waves from entering GEMM2 before readiness is known.
- This path relies on gfx1250 device-scope payload/scales/flag accesses and
  explicit completion waits. It is not a generic replacement for release/acquire
  with lower-scope cached accesses. CPU schedule tests do not model hardware
  visibility; GPU validation alternates inputs to expose stale-data reads.
- By default both GEMM bodies use `cluster_m=cluster_n=1`, `defer_c_wait=0`, and
  `device_scope_io=1`. Loads and quant-scale stores use device scope bit `16`;
  TDM output uses `16|3`, as in the existing
  [split-K exchange](../splitk_fused_epilogue_gfx1250.py).
- Both GEMMs share an LDS arena sized to the larger requirement. Internal
  TDM/DS waits and the ending TG barrier still protect LDS reuse between tasks.

实验选项 `overlap_output_store=True` 复用 GEMM 的 `defer_c_wait`，将两个阶段的
输出完成等待移到下一任务的 `before_issue` callback。该 callback 先 drain
上一任务的 tensor/scale stores 并同步所有 waves，再发布上一 producer 的 ready，
最后检查当前 consumer 的 ready。最后一个任务在退出前显式 drain；没有任务的
worker 不参与这个等待。C 的 LDS 布局、输入 TDM 发射和 tensor wait count 不变。

The experimental `overlap_output_store=True` option reuses `defer_c_wait` for
both stages. The next task's `before_issue` callback drains the previous
tensor/scale stores and synchronizes writer waves, publishes the previous
producer's byte, then checks the current consumer's readiness. Each worker
drains its final task before exit; workers without tasks skip that drain.
The C layout, input TDM issues, and pipeline tensor wait counts are unchanged.
The callback follows descriptor construction in the source, but the compiler
can sink pure descriptor arithmetic after the wait; inspect assembly when
assessing how much preparation actually overlaps the output store.

Validation on gfx1250 / FlyDSL 0.5.5, Flash EP4 TPR128, M32N256K128,
NB3, WPT2: workers 512/768/1024 passed constant/random bitwise payload,
scale, and output comparisons, including 200 alternating-input graph replays
per configuration. At 1024 workers, full GEMM1+GEMM2 including workspace reset
fell from 138.11 to 106.92 us (constant) and 143.23 to 109.77 us (random),
compared with the static scheduler with explicit release/acquire fences.
Timings are medians of five interleaved runs with warmup5/iters32. This sampled
validation does not establish correctness for other memory-scope policies.

## Current performance / 当前性能

2026-12-04，gfx1250 / FlyDSL 0.5.5，DSV4.1 Flash EP4 单卡模拟，balanced
routing。TPR 指每 rank 的源 token 数，全局 token 为 `4 * TPR`。配置为
384 个全局 / 96 个本地 experts、topk6、H5120/I2304、A4W4，无 shared expert；
GEMM1 融合 SiLU 和 requantization。

Measured on 2026-12-04 with gfx1250 / FlyDSL 0.5.5, using a single-GPU
DSV4.1 Flash EP4 simulation with balanced routing. TPR means source tokens
per rank; global tokens are `4 * TPR`. The workload has 384 global / 96 local
experts, topk6, H5120/I2304, A4W4, no shared expert, and fused GEMM1 SiLU and
requantization.

两边均使用 M32/N256/K128、1x4 waves、NB3、WPT2、cluster1x1、BTH1，
关闭 AS-in-prologue、next-stage prefetch 和 rolled drain。One-stage 使用
shared mainloop、1280 static workers，`overlap_output_store=False`
（`defer_c_wait=0`）；普通 two-stage 使用 `persistent_workers=0`，grid
裁剪到有效 M tiles。这是相同参数的对比，并非生产 CSV 自动选参的性能扫描。

Both paths use M32/N256/K128, 1x4 waves, NB3, WPT2, cluster1x1, and BTH1,
with AS-in-prologue, next-stage prefetch, and rolled drain disabled. One-stage
uses the shared mainloop and 1280 static workers with
`overlap_output_store=False` (`defer_c_wait=0`). Ordinary two-stage uses
`persistent_workers=0`, with its grid trimmed to live M tiles. This compares
matching parameters rather than a production-CSV tuning sweep.

下表为 warmup5/iters32、五次交错测量的中位数。One-stage 每次执行 workspace
reset，但计时排除 reset；两边都不计 dispatch、输入 quant、routing 和最终
gather/reduce。此口径与上面的历史含 reset 数据不同。

The table reports medians of five interleaved measurements, warmup5/iters32.
One-stage resets its workspace on every call, but reset time is excluded.
Both paths exclude dispatch, input quantization, routing, and final
gather/reduce. This scope differs from the historical reset-inclusive results
above.

| TPR | Global tokens | Init | One-stage µs | One-stage BW TB/s | Two-stage µs | Two-stage BW TB/s | One-stage latency change / 延迟变化 |
|---:|---:|---|---:|---:|---:|---:|---:|
| 128 | 512 | constant | 96.154 | 18.89 | 95.313 | 19.06 | +0.88% |
| 128 | 512 | random | 96.842 | 18.76 | 95.890 | 18.95 | +0.99% |
| 256 | 1024 | constant | 97.890 | 18.68 | 96.911 | 18.87 | +1.01% |
| 256 | 1024 | random | 98.706 | 18.53 | 97.412 | 18.77 | +1.33% |
| 512 | 2048 | constant | 100.463 | 18.44 | 99.066 | 18.70 | +1.41% |
| 512 | 2048 | random | 104.019 | 17.81 | 100.064 | 18.51 | +3.95% |

One-stage 在前五组慢 0.9%–1.4%，TPR512 random 慢 4.0%；没有确认融合提速。
TPR128/256/512 分别有 768/1536/3072 条本地 routed rows，即每 expert
8/16/32 行。三者均为 96 个 M32 tiles，GEMM1/GEMM2 分别有 1728/1920 个
逻辑 tasks。编译驻留上限为 5 TG/CU，共 1280 workers。

One-stage is 0.9%–1.4% slower in the first five cases and 4.0% slower at
TPR512 random; these results do not establish a fusion speedup.
TPR128/256/512 have 768/1536/3072 local routed rows, or 8/16/32 rows per
expert. All three have 96 M32 tiles, giving 1728 GEMM1 and 1920 GEMM2 logical
tasks. Compiled residency is at most 5 TGs/CU, or 1280 workers.

普通 two-stage 的独立 GEMM 计时和带宽如下。独立计时不一定相加等于连续执行
两阶段的测量值。

Separate GEMM timings and bandwidth for ordinary two-stage follow. Their
independent timings need not sum to the sequential-pair measurement above.

| TPR | Init | GEMM1 µs | GEMM1 BW TB/s | GEMM2 µs | GEMM2 BW TB/s |
|---:|---|---:|---:|---:|---:|
| 128 | constant | 60.863 | 19.82 | 31.297 | 19.50 |
| 128 | random | 61.095 | 19.74 | 31.597 | 19.32 |
| 256 | constant | 61.412 | 19.69 | 31.737 | 19.51 |
| 256 | random | 62.091 | 19.48 | 32.007 | 19.35 |
| 512 | constant | 62.859 | 19.33 | 32.611 | 19.53 |
| 512 | random | 63.753 | 19.06 | 33.000 | 19.30 |

BW 按有效数据量计算，每个 active expert 的权重只计一次，包括 MXFP4 payload
和 E8M0 scales；不是实测 HBM counter，不计 padding、重复读取和同步流量。

BW counts useful bytes, including MXFP4 payload and E8M0 scales, with each
active expert's weights counted once. It is not measured HBM traffic and
excludes padding, repeated fetches, and synchronization traffic.

```text
b = 0.5 + 1/32
GEMM1 bytes = E_active * 2*H*I*b + routed_rows*(H+I)*b
GEMM2 bytes = E_active * H*I*b + routed_rows*(I*b+2*H)
Combined BW = (GEMM1 bytes + GEMM2 bytes) / combined_time
```

六组均通过 payload、scale、输出逐位对比及每组 12 次交替输入检查；测试均持有
GPU lock，并在连续空闲 10 秒后启动。Const 为 `const_init=0.1`，random
使用 EP 测试的原生随机初始化。两边使用相同的量化输入和权重。

All six cases passed bitwise payload, scale, and output checks, plus 12
alternating-input checks per case. Each run held the GPU lock and started
after 10 idle seconds. Const uses `const_init=0.1`; random uses the EP test's
native random initializer. Both paths receive identical quantized inputs and
weights.

本机复现实验和原始日志保存在以下目录；这些文件不随 repository 分发。

The local reproduction runner and raw results are saved below; these artifacts
are not distributed with the repository.

```text
/workspace/experiments/counter_flash_ep4/tokens_128_256_512/
  run.py          # python3 run.py: run all six cases with lock/idle checks
  bench.py        # --tpr 128|256|512 --init constant|random
  comparison.md
  result_*.json
  tpr*.log
```

## Workspace and replay / Workspace 与重复执行

workspace 按 int32 分配、按 byte 访问。每个 M tile 分配
`stride=ceil(T1/128)*128` bytes，producer `(m,n)` 写 byte `m*stride+n`。
总大小为 `allocated_M_tiles*stride` bytes；不再预留 task-head 区域。

The workspace is allocated as int32 and accessed as bytes. Each M tile has
`stride=ceil(T1/128)*128` bytes; producer `(m,n)` writes byte `m*stride+n`.
Total storage is `allocated_M_tiles*stride` bytes, without a task-head header.

wrapper 每次在选定 stream 上分配并清零独立 workspace，然后在同一 stream
launch。graph capture 包含清零，因此 replay 不会沿用旧的就绪标记。没有全局缓存或
kernel 内 grid 初始化 barrier。调用者提供的 intermediate payload/scales
同样必须独立，不能被并发调用共享或与输入输出 alias。

Each wrapper invocation allocates and zeros a private workspace on the selected
stream, then launches on that stream. Graph capture includes the reset, so
replay cannot retain old ready flags. There is no global workspace cache or
in-kernel grid initialization barrier. Caller-provided intermediate payload and
scales must likewise be disjoint across concurrent invocations and must not
alias inputs or outputs.

代价包括每 producer 一次 byte store、consumer
轮询、workspace 清零、全量 intermediate 流量，以及整行等待。尚未通过性能测试
证明这些代价低于原 cluster 方案。

Costs include one byte store per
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
payload。`H` 和 `2I` 为 256 的倍数，`BN` 为 256 的倍数，`BK` 为 128 的
倍数，N 不允许不完整 tile；两个阶段 M tile 相同，每 TG 四个 waves。
不支持 compact/P2P dispatch 和 scatter-combine，必须启用 GEMM1 融合
requantization；默认关闭 full-K scale prologue，使用 preshuffled A scales。

Supported: MXFP4/MXFP8 activations with MXFP4 weights, paired gate/up
SiLU/SwiGLU/SiTUv2, optional biases, BF16/FP16 output, and optional preshuffled
MXFP4 payloads. `H` and `2I` must be multiples of 256, `BN` a multiple of 256,
and `BK` a multiple of 128, with no partial N tiles. Stages share the same M
tile; each TG has four waves. Compact/P2P dispatch and scatter-combine are
unsupported. Fused GEMM1 requantization is required; full-K scale prologue is
disabled by default and A scales are preshuffled.

## Validation / 验证

静态 bytemap 版本在 gfx1250、FlyDSL 0.5.5 上完成 Flash EP4 单 rank 验证：
H5120/I2304/E96/topk6，tile32x256x128，global tokens=512/1024/2048/4096，
workers=512/768/1024，const/random 共 24 组。中间 payload、scale、输出
均逐位一致，每组通过十次 graph replay。此验证不包含多卡通信。

The static bytemap version passes Flash EP4 rank-local validation on gfx1250/
FlyDSL 0.5.5: H5120/I2304/E96/topk6, tile32x256x128, global tokens
512/1024/2048/4096, workers512/768/1024, constant/random (24 cases).
Intermediate payload, scale, and output are bitwise equal; each case passes
ten graph replays. These tests do not validate multi-GPU communication.

静态调度并未普遍提速：global tokens=2048、workers=1024 时，五次交错复测
中位数144.14/152.10 us（const/random，含 reset），动态 bytemap 为
141.00/149.81 us。512 workers 部分场景小幅改善，768/1024 通常更慢。

Static scheduling does not consistently improve performance: at global
tokens2048/workers1024, five interleaved repeats give medians 144.14/152.10 us
(constant/random, including reset), versus 141.00/149.81 us for dynamic bytemap.
Some 512-worker cases improve slightly; 768/1024 generally regress.

```bash
python op_tests/test_one_stage_moe_config.py
python -m compileall -q aiter/ops/flydsl/kernels/one_stage_moe_gfx1250 \
    aiter/ops/flydsl/one_stage_moe.py aiter/ops/flydsl/grouped_moe_gfx1250.py
```

20 个 CPU tests 覆盖配置/溢出、cache key、每次 workspace reset、stream
顺序、编译后驻留上限检查，以及直接解释 kernel AST 的静态任务所有权和同步。
调度测试覆盖36组全部驻留的配置、空 experts、部分 M tiles，以及40/130个
producer 的跨轮询批次/bytemap cache line 情况；另验证 defer C 的发布顺序和
退出等待，以及超额启动确实可能死锁。

The 20 CPU tests cover configuration/overflow, cache keys, per-call reset,
stream ordering, the prelaunch residency guard, and static ownership and
synchronization interpreted from the kernel AST. Scheduling checks cover 36
fully resident configurations, empty experts, partial M tiles, and 40/130
producers spanning polling batches/cache lines, plus deferred-C publication
ordering and final drains. A negative test demonstrates
why an oversubscribed static pool can deadlock.

## References / 参考

- [Reusable TDM GEMM body](../mxfp4_preshuffle_gfx1250_tdm.py).
- [DeepGEMM shared counter wait and publication](https://github.com/deepseek-ai/DeepGEMM/blob/c7849af3eeb532b37c44983cf8951d6ddad9c457/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe.cuh#L712-L720): `SharedLinear2` waits with `ld_acq`; lines 1237–1250 publish with `red_add_rel` after TMA-store completion.
- [DeepGEMM shared task scheduling](https://github.com/deepseek-ai/DeepGEMM/blob/c7849af3eeb532b37c44983cf8951d6ddad9c457/deep_gemm/include/deep_gemm/scheduler/mega_moe.cuh#L422-L472): separate `SharedLinear1` / `SharedLinear2` tasks.
- [CUTLASS block-resident fusion example](https://github.com/NVIDIA/cutlass/blob/e13f5cd4142c43efc37c2f6339923eb4a57afb99/examples/13_two_tensor_op_fusion/README.md).

## Experimental EP integration

`flydsl_one_stage_moe` remains the standalone single-GPU entry point. It accepts
exactly the previous public arguments and does not need a communication arena,
process group, or shared expert. It remains useful for isolating routed GEMM
errors before testing communication.

`flydsl_one_stage_moe_ep` adds the BF16 P2P-scatter and combine tail. MegaMoE
selects it with `AITER_FLYDSL_ONE_STAGE_MOE=1`; S1F and concurrent next-layer plan
prefetch are disabled for this resident-worker path. Dispatch and workspace
resets still run separately. The fused kernel contains:

1. Routed GEMM1, activation/requantization and GEMM2 with P2P scatter.
2. One completion slot per worker, published after its remote stores retire.
3. A coordinator in the last worker, which waits for routed completion and
   performs the existing monotonic cross-rank rendezvous.
4. Local shared gate/up + SiLU + MXFP8 quantization and down projection on the
   other workers, independent of the rendezvous. Shared inputs bypass dispatch.
5. Routed top-k reduction after the rendezvous, followed by local shared-output
   addition. Shared output readiness is tracked per down-projection tile.

The coordinator does not compute shared tiles and the rendezvous never waits
for shared completion. Shared consumers wait only for their own M tile's
producers. All workers participate in routed completion even when assigned no
routed tasks. Local token counts size shared/combine work, but do not select a
collective protocol or change the symmetric arena layout.

The shared specs currently use the conservative four-CTA geometry
`64x128x128`, `2x2` waves, `nb3` (short K reduces the buffer count). The compiled
kernel's actual LDS/register residency remains the final worker-count limit.
The launcher fingerprints the full routed and EP configurations as a scalar
closure value. FlyDSL 0.4.1 does not fingerprint captured dataclass instances;
without this key, ranks or shared-expert variants can reuse an artifact with
the wrong embedded arena address or geometry.
The initial implementation uses BF16 combine; persistent quantized scatter and
deferred output stores remain unsupported and are rejected explicitly.

Validation is in progress: EP4 TPR128 shared=0 passed the native benchmark's
accuracy check. Shared=1 encountered a GPU memory access fault and is not yet
validated. Do not treat this experimental path as a performance recommendation.

Example after validation:

```bash
AITER_FLYDSL_ONE_STAGE_MOE=1 AITER_FLYDSL_ONE_STAGE_WORKERS=512 \
  torchrun --standalone --nproc_per_node=4 \
  op_tests/multigpu_tests/bench_mega_moe.py \
  -q a4w4_mxfp4 -e 384 -k 6 -hd 5120 -id 2304 -tpr 128 --layers 1 \
  --stage1_fused true --stage2_fused true --fp8_shared_experts 1 \
  --combine_quant none --acc_verify 1 --profile_table 0
```

Use `--fp8_shared_experts 0` for the routed baseline, `2` for multiple shared
FFNs, and `-tpr 65 128 193 256` for uneven ranks and partial M tiles. Single-layer
FP8 shared inputs are prepared before graph capture and timing.
