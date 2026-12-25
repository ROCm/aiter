# MI355X 八卡 MegaMoE 的两段 GEMM 重叠与 small_m 性能对齐

**GEMM2 可以在其他工作组仍计算 GEMM1 时准备行表。** 在本次 BALANCE 测试中，naive 将全网格 barrier 改为按 M tile 等待后，端到端从 229.31 降到 225.38 µs。进一步让同一个 XCD 动态领取两段 GEMM 的任务，并在该 XCD 内交接 A2，实验版达到 **181.82 µs**。线上默认 `small_m` 为 **173.61 µs**，还差 **8.21 µs（4.73%）**。

下文用实验标签区分版本。`naive` 是提交 `e7d73ed7a` 的基线，`overlap` 是在此基础上按 M tile 等待的版本，`xcd` 是额外的实验补丁。将 W2 和 scale 的序言预取移到等待之前是下一项待验证的改动。

## 1. 谁能先进入 GEMM2

一个 unit 由一个工作组（WG）计算一个 `(m_tile, n_tile)`。本例每个 rank 有 48 个本地专家，每个专家收到 28 行，占一个逻辑 M tile，按 BM32 计算。两段 GEMM 的计算宽度均为 256。

| 阶段 | 一个 WG 产生的列 | 每个 M tile 的 unit 数 | 每个 rank 的 unit 数 |
|---|---|---:|---:|
| GEMM1 | 128 列 gate 和 128 列 up 经 SwiGLU 得到 128 列 A2 | `N1 = 2304 / 128 = 18` | 864 |
| GEMM2 | 256 列 BF16 输出 | `N2 = 5120 / 256 = 20` | 960 |

同一个 M tile 的 20 个 GEMM2 单元都要读完整的 2304 列 A2 和对应的量化 scale。因此必须等齐这个 M tile 的 18 份写回。其他 M tile 的进度不影响这次读取。

### 用 WG 400 看一次真实执行

`overlap` 沿用 [naive 的静态轮转](naive_mega_moe.py)，每段各自从 `unit = bid` 开始，步长为 512。下表中的 `(m_tile, n_tile)` 分别取 `unit` 除以本阶段 N tile 数的商和余数，编号从 0 开始。

| 工作组 | GEMM1 任务 | 第一个 GEMM2 任务 |
|---|---|---|
| WG 0 | unit 0 和 512，第二个是 `(28, 8)` | unit 0，即 `(0, 0)` |
| WG 400 | 只有 unit 400，即 `(22, 4)` | unit 400，即 `(20, 0)` |

WG 400 做完 GEMM1 后，要等的是 **M tile 20**。它的 18 个生产者对应 GEMM1 unit 360–377。WG 400 自己刚写完的是 M tile 22，WG 0 还在写 M tile 28，两者都不在这次等待的依赖中。

以下数据取自 `traces/overlap0.pkl`，rank 0 首轮图回放去掉预热后的第一次采样，以本卡最早的 `p2_plan` 为零点。

| 时间（µs） | 事件 |
|---:|---|
| 60.00 | WG 0 开始第二个 GEMM1 单元 |
| 64.32 | WG 400 完成自己的 GEMM1 单元 |
| 64.64 | WG 400 进入第一个 `g2_unit`，开始准备行表并检查就绪状态 |
| 75.20 | WG 400 经过 `g2_go`，可以读取 A2 |
| 97.24 | WG 400 结束第一个 GEMM2 单元 |
| 137.68 | WG 0 结束第二个 GEMM1 单元 |
| 157.74 | 本 rank 最后一个 WG 到达 `p3_g1_done` |

WG 400 的准备和计算都与 WG 0 的 GEMM1 尾部重叠。64.64–75.20 µs 这段 **10.56 µs** 包含行表准备、等待就绪、缓存操作和 WG 内同步。现有打点无法单独量出 `tile_rows()` 的计算时间。

## 2. `tile_rows()` 的等待应该放在哪里

在归档的 `candidate.py` 中，`run_gemm()` 第 466 行调用 `tile_rows()`。第 231–258 行准备以下信息，直到第 262 行才轮询计数。这里的行号对应 `overlap` 源码快照。

| 操作 | 数据来源 | 能否在 A2 就绪前进行 |
|---|---|---|
| 从 `incl` 归约得到专家编号，计算 `e_rows`、`tile` 和 `half_height` | plan 写入 LDS 的 `incl`、`rows` | 可以 |
| 用 `i = tile + tid * tiles` 定位行，求 `src`、`start` 和 `slot` | plan 按源 rank 建立的 `before` | 可以 |
| 读取路由和权重，写入 `route`、`route_wt` | dispatch 已写好的 `srcmap_t`、`route_w_t` | 可以 |
| 写入 `a_rows[tid] = m_tile * TILE_M + tid` | M tile 编号和 64 行的存储步长 | 可以，只生成行号 |
| 预取 W2 及 W2 scale | 专家编号、N tile 编号和预排权重 | 可以，当前 naive 仍放在等待后 |
| 将 A2 scale 或 A2 数据从 GMEM 搬到 LDS | GEMM1 的量化输出 | 必须等当前 M tile 就绪 |

八卡 `overlap` 在每个 rank 的本地显存中为每个 M tile 分配一个 int32 计数器。M tile `m` 对应 `state[16 + m]`。

```text
GEMM1 每完成一个 N tile                   GEMM2 每开始一个 N tile
写 A2 和 A2 scale                         计算 expert、BM、route、a_rows
等待本 WG 各 wave 的写回完成               线程 0 等待 count[m] == N1
WG 内同步                                 线程 0 执行 agent acquire
线程 0 执行 agent release                 WG 内同步
线程 0 原子增加 count[m]                   开始 A2 scale 和 A2 的 DMA
```

GEMM1 的发布点在 `candidate.py` 第 495–502 行。GEMM2 的 20 个消费者都只读计数，达到 18 后保持不变。最后拿到 combine 票的 WG 确认所有消费者都已结束，再清零本轮用过的计数器，避免下一轮路由或 tile 数变化时误读旧值。

八卡路径移除的是两段 GEMM 之间的全网格等待。WG 内的 `fx.barrier()` 仍负责协调各个 wave。单卡 `local_gemms=True` 保留全网格 barrier，方便分别计时。

## 3. 为什么重叠了 85 µs，端到端只快约 4 µs

独立的 12 轮 ktrace 记录了两段 GEMM 的相交区间，也记录了在最后一个 WG 结束 GEMM1 时，已有多少个 GEMM2 单元执行完毕。

| ktrace 指标 | 静态分配 `overlap` | 线上 `small_m` |
|---|---:|---:|
| GEMM1 与 GEMM2 时间区间重叠 | 85.45 µs | 46.88 µs |
| GEMM1 结束前经过 `g2_go` 的单元数 | 约 627 / 960 | 约 860 / 960 |
| GEMM1 结束前已完成的 GEMM2 单元数 | 约 268 / 960 | 约 475 / 960 |
| 最后一个 GEMM1 单元结束后到 GEMM2 结束 | 44.04 µs | 22.79 µs |

时间区间里包含访存、同步和资源竞争。naive 的两个区间相交得更久，但 GEMM1 结束时，线上已经多做完约 207 个 GEMM2 单元。这里的“完成”按 `g2_unit` 结束计，跨卡写回仍可能在途。

静态轮转会把两段中较多的任务都分给低编号 WG。WG 0–351 各做两块 GEMM1 和两块 GEMM2，WG 352–447 各做一块和两块，WG 448–511 各做一块和一块。后两组共 160 个 WG 可以提前进入 GEMM2，但做完自己的任务后无法接手其他 WG 的剩余任务。

## 4. 对齐 173.61 µs 的实测路径

下表统一使用 `locality` 批次的 32 轮八卡无打点端到端数据，每行包含 dispatch、plan、两段 GEMM 和 combine。

| 实验标签 | 任务分配和交接方式 | 端到端（µs） |
|---|---|---:|
| `naive` | 静态轮转，全网格 barrier | 229.31 |
| `overlap` | 静态轮转，按 M tile 等待 | 225.38 |
| `queue` | 保留静态 GEMM1，GEMM2 动态领取 | 215.32 |
| `fenced` | 两段共享每个 XCD 的队列，每个单元仍执行 agent 级同步 | 210.56 |
| `last` | 同 XCD 交接，最后一个生产者额外发布 ready | 183.06 |
| `xcd` | 同 XCD 交接，消费者直接等完成计数 | **181.82** |
| `barrier` | 线上 small_m 加全网格 barrier 的实验版 | 225.85 |
| `small_m` | 线上默认按 M tile 就绪执行 | **173.61** |

**第一步，动态领取 GEMM2。** `queue` 中，WG 的线程 0 用原子加领取下一块 GEMM2 任务，通过 LDS 将编号广播给整个 WG。先完成 GEMM1 的 WG 可以继续领取任务。相对 `overlap` 节省 10.06 µs。

**第二步，将生产者与消费者放到同一个 XCD。** `xcd` 将 48 个 M tile 分给 8 个 XCD，每个 XCD 负责 6 个完整 M tile。每个 XCD 的一个队列依次包含 108 个 GEMM1 单元和 120 个 GEMM2 单元。WG 领取到编号 108 时就能准备该 XCD 的第一个 GEMM2 单元。此时 GEMM1 的任务都已分配，仍可能有部分尚未完成，因此还要检查目标 M tile 的计数。

**第三步，在确认同 XCD 的前提下缩小同步范围。** `fenced` 和 `xcd` 使用相同队列。前者在生产端逐单元执行 agent release，消费端执行 agent acquire。后者保留写回完成等待、WG 内同步、原子计数和消费端 L1 失效，利用该 XCD 共享的 L2 交接。两者相差 **28.74 µs**，是这一批里收益最大的一项。这是整套交接方式的差值，包含指令调度和并发变化。

这个条件不能省略。静态轮转可能把同一 M tile 的生产者分到不同 XCD。线上 [按工作量切分 XCD](../aiter/ops/flydsl/kernels/mega_moe/mega_moe_small_m.py#L2437)，在切分点落入同一 M tile 时，[分别完成写回并累计计数](../aiter/ops/flydsl/kernels/mega_moe/mega_moe_small_m.py#L2594)，最后发布该 tile 的 ready epoch。实验版直接按完整 M tile 划分，遇到 tile 数不能均分或专家负载倾斜时，仍需复测负载均衡和正确性。

## 5. 下一步实验是将 W2 的序言预取移到等待之前

**181.82 µs 的 `xcd` 版尚未实施这一项。** 现有 [naive GEMM 序言](naive_gemm.py#L236) 先发 `issue_ascales()` 和 `issue()`，随后才发 `load_b()`。直接把整个序言前移会过早读取仍在生成的 A2 和 scale。

线上 [`_run_g2()`](../aiter/ops/flydsl/kernels/mega_moe/mega_moe_small_m.py#L2946) 先发起 ready 的第一次读取，随后读取路由信息并调用 [`ring_g2_start()` 对应的权重预取](../aiter/ops/flydsl/kernels/mega_moe/gemm_ring.py#L927)。它在权重读取发出后才比较 ready epoch，未命中时继续轮询。ready 的首次读取可以和 W2 读取同时在途。

在 `locality/isa0/` 下各自的 `17_final_isa.s` 中可以查到以下顺序。行号只适用于这次无打点编译。

| 事件 | `overlap` | `xcd` | `small_m` |
|---|---:|---:|---:|
| 读取路由和权重系数 | 6692、6696 | 6736、6740 | 10126、10127 |
| 首次读取完成计数或 ready | 6716 | 6760 | 10121 |
| 首次比较是否就绪 | 6718 | 6762 | 10167 |
| 序言中 W2 和 scale 的加载 | 6837–6846 | 6884–6893 | 10156–10165 |
| 首次为 A2 或其 scale 发 DMA | 6780 | 6827 | 10250 |

建议先采用同 XCD 队列和交接方案。它相对 `overlap` 已节省 43.56 µs。随后以 `xcd` 为基线，保持两步 W2 预取深度和 K 循环内的 `half` 调度，分两次测量 GEMM2 入口顺序的影响。

1. **先提前 W2 和 scale。** 拆开 `tile_rows()` 的行表准备和就绪等待，在专家与 N tile 确定后，提前调用 `load_b(slots[0], 0, 0)` 和 `load_b(slots[1], 1, 0)`。复用这两组 VGPR，移除序言原位置的重复读取。保持 A2、A2 scale 的 DMA 在就绪检查和 WG 同步之后。
2. **再提前第一次就绪读取。** 已知 `m_tile` 就能发起首次读取。完成行表准备并发出 W2 预取后再检查结果，仍未就绪才轮询。`xcd` 判断 `count[m] == N1`，线上判断 `ready[m] == epoch`。保留各自的可见性保证。

每一步都检查 BM32 的实际 ISA，确认首次比较前已发出两步共 8 条 W2 和 2 条 W2 scale 读取，每 wave 每个 GEMM2 单元仍为 72 条 W2、18 条 W2 scale 和 144 条 MFMA。同步检查 VGPR spill、每 CU 驻留 WG 数和八卡逐元素结果。最后以同批无打点端到端为准。移动 `g2_go` 附近的工作会改变分段耗时，剩余 8.21 µs 中有多少能通过提前预取收回，仍需实测。

## 6. 数据与复核

测试使用 MI355X × 8、gfx950、FlyDSL 0.6.0、PyTorch 2.13.0+rocm10.1.0。DSv4.1-Flash，A8W4，BALANCE，每 rank 224 个 token，D=5120，I=2304，384 个专家，top-6，MTPR=256。各实现共用输入和预排权重指针，独立管理工作区。

- **端到端**。每轮均衡轮换版本顺序，HIP event 计时的图包含 50 次完整 forward，取每次平均耗时。各卡取 32 轮中位数，再取 8 卡最大值。预热、JIT 和权重预排不计时。相同批次内，`overlap` 和 `xcd` 均在 32 轮中全部快于 `naive`。
- **重叠诊断**。独立 ktrace 每轮 6 次调用，取后 5 次的中位数，各卡取 12 轮的中位数，再取卡间均值。重叠从第一个 `g2_go` 到最后的 `p3_g1_done`。WG 400 的时间线只引用一条实际样本。
- **正确性**。各 naive 实验版本都与基线八卡逐元素一致。`locality` 另做了 20 次变更输入的检查，覆盖全空路由、部分无效路由、BM64、多 tile 和非均匀路由。性能数字仅对应上述 BALANCE case。

持久化归档位于以下目录。

```bash
cd /workspace/cguo/experiments/2026-12-18-megamoe/gemm-overlap-EwE2QiJl
sha256sum --quiet -c CHECKSUMS
```

| 文件 | 用途 |
|---|---|
| `locality/summary.csv`、`locality/rank*.csv`、`locality/pairs.csv` | 同批端到端汇总、每卡原始结果和配对差值 |
| `traces/trace_summary.csv`、`traces/unit_distribution.csv`、`traces/overlap0.pkl` | 重叠区间、WG 分工和时间线 |
| `candidate.py`、`variants/xcd/naive_mega_moe.py` | 225.38 µs 和 181.82 µs 对应的源码快照 |
| `naive-per-tile.patch`、`naive-per-tile-to-xcd.patch` | 从 `e7d73ed7a` 到 `overlap`，再从 `overlap` 到 `xcd`。已经有前一项改动时只需第二份补丁 |
| `verify.log`、`replay.sh` | 校验结果和复测入口。在相同环境、八卡空闲时执行 `bash replay.sh`，脚本会创建同级新目录 |
