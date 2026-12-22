# MI355X MegaMoE GEMM1 优化结论

在单卡 BALANCE 测试中，优化版 GEMM1 从 **282.24 µs 降到 145.26 µs**，加速 **1.94 倍**。同批线上 `small_m` barrier 版为 **139.39 µs**。主要收益来自预排 FP4 权重 W1 和 E8M0 scale，建议先改这两处，保留现有工作分配。

基线为 `cguo/mega355` 的 `91121019a`。当前 [naive_gemm.py](naive_gemm.py) 按 tile 自动选择 BM32 或 BM64，GEMM1 和 GEMM2 均已预排权重并跨两个 K 步复用 scale。`pair32asc` 是后续实验副本。[原始 README](README.md) 记录的是早期八卡端到端测试，两组时间不能直接比较。

## 单卡实测

[单卡测试](test_mega_moe_gemm.py) 用一张 MI355X 模拟 EP8 的 rank 0，按 `test_moe_2stage.py` 的 BALANCE 规则预先生成路由。每 rank 224 个 token，384 个专家，top-6，D = 5120，I = 2304，激活为 MXFP8，权重为 MXFP4。

每个本地专家分到 28 行，共 48 个 M tile。每个工作单元计算一个 (M, N) tile。GEMM1 有 48 × 18 = 864 个单元，GEMM2 有 48 × 20 = 960 个单元，均由 512 个工作组执行。

| 版本 | GEMM1 µs | GEMM2 µs | 两段总跨度 µs |
|---|---:|---:|---:|
| `base`，naive BM64 | 282.24 | 96.23 | 380.66 |
| `pair32`，预排 W1 和 scale、加 cache hint、两步复用 scale、按需 BM32 | 148.34 | 81.99 | 235.12 |
| `pair32asc`，再把 A scale 批量预载进 LDS | **145.26** | 82.18 | **233.82** |
| `prod`，线上 small_m barrier 版 | 139.39 | 53.15 | 195.60 |

这批实验在 GPU 4 上预热后随机交替跑 12 轮。每轮重放一张含 6 次调用的图，丢掉第一次，对后 5 次取中位数，表中再取 12 轮中位数。两段输出均通过逐路相对 L2 检查，阈值为 0.05。优化版整体相对 L2 分别约为 0.00070 和 0.00180。

- GEMM1 取所有 CTA 的 `max(p3_g1_done) - min(p2_plan)`，GEMM2 取 `max(p5_g2_done) - min(g2_go)`。总跨度从最早的 `p2_plan` 到最晚的 `p5_g2_done`，包括两段之间的交接。
- 两版均关闭 GEMM1 与 GEMM2 的重叠。每个 CTA 在打完 `p3_g1_done` 后才进入跨 CTA 轮询，因此没有把交接轮询的时间计入该 CTA 的 GEMM1。K 循环内的 `s_barrier` 则计入 GEMM1。
- 权重预排在计时外完成。测试跳过 dispatch 和 combine，GEMM2 向本卡写 BF16。八卡通信、跨 rank 写回和线上正常重叠时的性能仍需单独验证。

## 最大收益来自 W1 和 scale 的排布

额外打点显示，naive 和线上每个 GEMM1 单元平均用时分别为 119.15 和 53.45 µs，其中 K 循环分别为 113.38 和 49.64 µs。**约 97% 的单元时间差出现在 K 循环。**

下面固定 BM64，保持 A 的预取、K 循环结构和 cache hint 不变。阶段时间来自独立的 `verify` 批次，取两次图重放各自中位数的均值。其余列来自 GPU 2 的 ATT，按一个 wave 执行一个稳态 K 步统计，每步 K = 128。

| 改动 | GEMM1 µs | W1 load | W1 scale load | 总指令数 | Stall cycles |
|---|---:|---:|---:|---:|---:|
| `base`，原始行主序 | 277.665 | 4 | 4 | 103.75 | 5822 |
| `w64`，仅预排 FP4 W1 | 230.085 | 4 | 4 | 104.75 | 4081 |
| `s64`，仅预排 W1 scale | 208.760 | 4 | 2 | 101.75 | 4011 |
| `wson64`，两者均预排 | **165.675** | **4** | **2** | **101.75** | **3121** |

指令数是跨 wave 的平均值。A scale 只由一个 wave 搬运，因此均值可以有小数。统计时把 ATT 对同一次 `s_barrier` 记录的两个事件计作一条指令。

同批线上为 140.175 µs。两者一起预排节省 111.990 µs，消除了原始差距的 **81.5%**。两个单项的收益不能直接相加。

### FP4 W1 读取次数不变，地址更连续

[naive 的 load_step](naive_gemm.py#L151) 已经用 `buffer_load_dwordx4` 让每个 lane 读 16 B。以一个 16 行权重块为例，省略块起始地址后，字节偏移如下。

```python
row16, g = lane % 16, lane // 16
raw_offset = row16 * 2560 + step * 64 + g * 16
shuffled_offset = step * 1024 + lane * 16
```

原始布局的 64 个 lane 分散在 16 个行段，每段 64 B，相邻行起点相隔 2560 B。预排后整个 wave 连读 1024 B。每个 K 步仍执行 4 条 W1 load 和 16 条 MFMA，地址计算指令数相同，编译器还多插入了一条 `s_nop`。W1 load 上记录的 stall 从 **1126 降到 574 cycles**。这些数据支持优先改善访存连续性，实际 HBM 事务数和 L2 命中率还需要硬件计数器验证。

### W1 scale 可以减少读取次数

参考 [权重预处理](../op_tests/multigpu_tests/test_mega_moe_v2.py#L396) 和 [线上 GEMM1](../aiter/ops/flydsl/kernels/mega_moe/gemm_ring.py#L339)，在绑定权重时一次性执行 `shuffle_weight_a16w4(w1_q, 16, True)` 和 `shuffle_scale_a16w4(w1_scale, local_experts, True)`。一个 scale dword 的四个字节依次对应以下组合。

| 字节 | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| 含义 | 偶数 K 步 gate | 偶数 K 步 up | 奇数 K 步 gate | 奇数 K 步 up |

GEMM1 共 40 个 K 步。原始版本每个 wave 读 160 次 W1 scale。预排后，同一步的 gate/up 共用 dword，降到 80 次。再展开相邻两个 K 步，只在偶数步加载，降到 **40 次**。W1 是 MFMA 的第一个操作数，用 `opsel_a = 2 * (step % 2) + gu` 选字节，其中 gate 的 `gu = 0`，up 的 `gu = 1`。

## 后续改动各自贡献了多少

| 同批对照 | GEMM1 变化 µs | 观察 |
|---|---:|---|
| 预排后对 W1 和 scale 加 `sc0 nt`，`wson64 → ws64nt` | 165.675 → 156.925 | 节省 8.75 µs。原始行主序 BM32 单独加 hint 曾从 273.465 增至 367.620 µs |
| BM64 展开两个 K 步，`ws64nt → unroll64` | 156.925 → 153.880 | 仍然每步读 scale，软件移位选字节 |
| BM64 跨步复用 scale 并用 MFMA 选字节，`unroll64 → pair64` | 153.880 → 152.950 | BM32 上同项对照为 151.840 → 148.600 µs |
| 按有效行数选择 BM32，`pair64 → pair32` | 152.950 → 148.600 | 逻辑行距仍为 64。每个 wave 的 MFMA 从 640 降至 320，A DMA 从 80 降至 40 |
| BM32 序言预载 A scale，`pair32 → pair32asc` | 148.34 → 145.26 | 每个 wave 平均从 10 条 scale DMA 降至 2 条，A 数据预取保持不变 |

前四行来自 `verify`，最后一行来自 12 轮 `repeat`。BM32 需要配合访存与 K 步调度评估。单独应用 [BM32/BM64 patch](gemm_bm32_bm64.patch) 时，原始版本只从 278.435 降到 273.465 µs。

### 在已预排的 BM64 上复测 `sc0 nt`

以 `c6dea5297` 为基线，仅对 [W1 和 scale 的两处加载](naive_gemm.py#L159) 设置 `cache_modifier=3`。按 [AMD CDNA4 ISA 表 49](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-cdna4-instruction-set-architecture.pdf#page=93)，`sc0` 在 `sc1=0` 时选择工作组作用域，`nt` 提示数据短期复用少。这组读取绕过向量 L1，L2 按流式策略处理，仍可命中。地址、读取宽度和指令数均不变。

GPU 4 上用相同权重和激活做 20 轮配对，两种执行顺序各 10 轮。GEMM1 中位数从 169.33 降至 160.68 µs，节省 8.65 µs（5.11%），20 轮均更快。两段有效输出逐位一致。GPU 2 上的独立 GEMM1 计数器实验显示，L2 命中率从 31.27% 降至 29.47%，等待 L2 返回数据的累计 stall 降低 24.4%。该计数器跨硬件单元累加，不能直接换算成阶段耗时。

## ATT 与 occupancy

关闭 ktrace，用 rocprofv3 抓第 5 次目标 kernel。naive 在 GPU 2，线上在 GPU 3，各采 4 个 SE 的 CU 1，共 32 个 wave。从首次批量读取输入到最后一条 MFMA，分别得到 56 和 52 个完整的 GEMM1 单元样本。下表按每个 wave 每个单元统计，包含序言和收尾，单位为 cycles。

| 指标 | naive BM64 | 线上 small_m BM32 |
|---|---:|---:|
| VMEM load 的 stall | 125255 | 59329 |
| K 段内 `s_barrier` 的 stall | 71546 | 10662 |
| `vmcnt(0)` 的 Idle / Stall | 0 / 281 | 0 / 736 |
| `vmcnt(n > 0)` 的 stall | 25711 | 28250 |
| 动态 `stall = 0` 事件的发射时间 / 指令前空隙 | 11834 / 718 | 3812 / 293 |

基线和线上都只在 K 段收尾执行一次 `vmcnt(0)`。ATT 把这段等待记在 Stall 列。对动态 `stall = 0` 事件，发射时间包含正常发射成本，无法全部归为拥堵。VMEM 和 barrier 的等待会相互影响，各 wave 的时间也会重叠，不能把这些数相加换算成阶段加速。

| 单卡无打点版本 | VGPR / 线程 | 静态 LDS / WG | WG / CU | Wave / CU |
|---|---:|---:|---:|---:|
| `base` | 212 | 69,904 B | 2 | 8 |
| `pair32asc` | 228 | 69,904 B | 2 | 8 |
| `prod` | 251 | 67,728 B | 2 | 8 |

MI355X 每个 CU 有 160 KiB LDS，最多容纳 32 个 wave。每个 WG 有 256 个线程，即 4 个 wave。HIP 驻留查询和 ATT 的同时驻留记录均为 **2 WG/CU，理论 occupancy 25%**。完整 EP8 编译产物中，优化版与线上分别用 227 和 254 个 VGPR，驻留上限仍相同。

## XCD 调度没有稳定收益

在 `pair32asc` 上叠加 [XCD patch](gemm1_xcd.patch) 的调度逻辑。用 ktrace 的 `xcc_id` 验证，同一个 M tile 的 18 个 N tile 从分布在 8 个 XCD 变成集中在 1 个 XCD。每个 XCD 仍处理 108 个单元。动态和静态方案各自独立跑 12 轮，只与同批基线配对。

| 方案 | 同批基线 µs | 方案中位数 µs | 逐轮配对差值的中位数 µs | 快于基线的轮数 |
|---|---:|---:|---:|---:|
| 完成后再从 XCD 队列领取任务 | 140.215 | 152.010 | +11.550 | 0/12 |
| 当前 tile 计算前提前领取下一份 | 140.215 | 142.810 | +2.225 | 2/12 |
| 每个 CTA 只在 plan 领取一次 | 140.215 | 145.430 | +4.580 | 0/12 |
| 无原子队列，静态重排工作编号 | 141.360 | 141.195 | −0.040 | 6/12 |

提前领取时，集中到同一 XCD 比使用同一队列但分散到 8 个 XCD 的对照快 5.72 µs，仍未超过默认调度。静态重排的收益也不稳定。两批的线上中位数分别为 139.385 和 140.210 µs，基线只差 0.83 和 1.15 µs。首批的 5.87 µs 差距随批次波动。

## 建议实施顺序

1. [bind_weights](naive_mega_moe.py#L639) 在绑定时预排 W1 和 scale。GEMM1 已对这两类读取启用 `sc0 nt`。
2. 两段 GEMM 均在一个 256-K tile 内复用 W scale。已接入 BM32/BM64 自动选择，两种高度均在序言预载 A scale。
3. GEMM2 已接入 W2 和 scale 预排。单卡结果见下节，八卡跨 rank 写回仍需单独复核。

## GEMM2 预排与 NT

固定 GEMM1 为 `ws64nt`。GEMM2 的 W2 按 16 行块顺序存放，两个相邻块共享一个 scale dword，其中四个字节依次对应偶数 K 步的两个块和奇数 K 步的两个块。首批对照沿用 small_m 的策略，W2 使用 `cache_modifier=2`（`nt`），W2 scale 使用默认策略。

| GPU 4 单卡 BALANCE，20 轮交替测量 | GEMM1 µs | GEMM2 µs | 两段总跨度 µs |
|---|---:|---:|---:|
| W2 和 scale 行主序 | 160.325 | 92.920 | 259.05 |
| W2 和 scale 预排 | 160.015 | 71.215 | 236.93 |
| 预排后仅给 W2 加 `nt` | 159.635 | 66.610 | 231.82 |

与行主序相比，GEMM2 中位数减少 26.31 µs（28.3%）。三版有效输出逐位一致。预排在计时外进行。完整 EP8 编译产物用了 247 个 VGPR，未出现 VGPR spill，HIP 查询的驻留上限为每 CU 两个工作组。

### W2 和 scale 的缓存策略

预排后单独比较缓存策略。下表来自另一批测试，GEMM2 和两段跨度为 GPU 4 上 20 轮交替打点的中位数，整个单卡内核为 GPU 2 上 36 轮关闭 ktrace 后用 GPU 事件测得的中位数。两种口径分列比较。

| W2 | W2 scale | GEMM2 µs | 两段跨度 µs | 整个单卡内核 µs |
|---|---|---:|---:|---:|
| `nt` | 默认 | 66.220 | 231.280 | 227.342 |
| `sc0 nt` | 默认 | 66.275 | 230.600 | 227.471 |
| `sc0 nt` | `sc0 nt` | 69.625 | 236.075 | 231.132 |

只调整 W2 时，GEMM2 中位数变化 0.08%，因此让 W1 和 W2 共用 `sc0 nt`。继续给 W2 scale 加相同标记后，GEMM2 比首行慢 5.14%，20 轮都慢。这组实验在跨 K 复用之前完成，当时相邻两个 K 步都会从显存读取同一份 scale dword。三版有效输出逐位一致。

## 两段 GEMM 跨 K 复用 W scale

以下数据来自 `TILE_K=128` 的跨步复用实验，对照 `f379817d6`，保持 A 的 DMA、BM64、工作分配和缓存策略不变。[load_step](naive_gemm.py#L151) 在偶数步为每对权重块取一个完整 dword，放在两个数据 slot 共享的寄存器中。奇数步无需重算 scale 地址或再次读取。[mma_step](naive_gemm.py#L178) 用编译期常量 `opsel_a = 2 * parity + side` 选择字节，GEMM1 保留 gate 在前的累加器顺序，GEMM2 保留相邻输出列的顺序。

| 指标 | 每步读取 | 跨步复用 |
|---|---:|---:|
| GEMM1 每 wave 每单元的 W scale load | 80 | 40 |
| GEMM2 每 wave 每单元的 W scale load | 36 | 18 |
| GEMM1 µs | 159.395 | 153.800 |
| GEMM2 µs | 66.615 | 65.205 |
| 两段总跨度 µs | 230.780 | 223.895 |
| 关闭 ktrace 的单卡内核 µs | 227.816 | 221.318 |

GPU 3 的 ATT 确认两段的 FP4 权重 load 仍为 160 和 72，MFMA 仍为 640 和 288。GPU 4 按 20 轮配对测阶段时间和总跨度，GPU 2 用 36 轮事件计时测无打点内核。两版有效输出逐位一致。完整 EP8 编译产物使用 245 个 VGPR，未发生 VGPR spill，仍可驻留 2 WG/CU。当时的 128-K 版本另测了 GEMM2 为 1、2、3 和 17 个 K 步的收尾。

### 当前 256-K 流水线

[入口](naive_mega_moe.py#L150) 要求两段 GEMM 的 K 都是 256 的正整数倍。[主循环](naive_gemm.py#L206) 每轮处理一个 tile，直接按 `kt` 寻址 W scale。每个 tile 的两步共用一份 scale，[compute](naive_gemm.py#L191) 依次给 `mma_step` 传入 `parity=0` 和 `parity=1`。DSv4 的 GEMM1 有 20 个完整 tile，GEMM2 有 9 个完整 tile。

### 按有效行数选择 BM32 或 BM64

以 `82568da3c` 的固定 BM64 为基线。两版均使用 `TILE_K=256` 和两步共享的 W scale。[tile_rows](naive_mega_moe.py#L223) 按 small_m 的方式轮流分配路由。设专家有 `n` 行、`t = ceil(n / 64)` 个 tile，第 `j` 个 tile 的第 33 行对应专家内的序号 `j + 32 * t`（从 0 开始）。这个序号达到或超过 `n` 时，[run_tile](naive_mega_moe.py#L456) 选择 BM32，否则选择 BM64。空专家不产生 tile。

BALANCE 每个本地专家恰好 28 行，GEMM1 的 864 个单元和 GEMM2 的 960 个单元都走 BM32。单卡测试使用 ktrace 的 `compute_m` 标记检查 naive 的实际分支。两版使用相同的 512 个工作组，保留 64 行逻辑步长。BM32 减少 A 的搬运和 MFMA 次数，GEMM1 仅量化前 32 行，GEMM2 仅处理相应的行并按路由写回。

| 单位 µs | 固定 BM64 | 自动选择 | 耗时降低 |
|---|---:|---:|---:|
| GEMM1 | 153.315 | 146.435 | 4.49% |
| GEMM2 | 68.205 | 59.470 | 12.81% |
| 两段总跨度 | 225.650 | 212.440 | 5.85% |
| 无打点单卡内核 | 222.512 | 210.103 | 5.58% |

GPU 4 上 20 轮交替打点，GPU 2 上 36 轮无打点复测。两版有效输出逐位一致。单独验证了每专家 32、33、65 行等边界和同次调用中混合高度的路由。完整 EP8 编译时 VGPR 从 237 增至 255，没有 VGPR spill。静态 LDS 仍为 69,904 B，HIP 查询的驻留上限保持 2 WG/CU。未执行八卡通信。

### BM32 在序言预载 A scale

以 `eab42c1b0` 为基线，固定 `TILE_K=256`。两段 GEMM 的 BM32 路径在[序言](naive_gemm.py#L126)将整个 M tile 的 E8M0 scale 按 16 B 搬入 LDS，和第一个 A tile 共用一次异步标记与等待。A 的三阶段环占 24,576 B，后面单独存一份 scale。GEMM1 按 `a_rows` 收集 32 行，每行 160 B。GEMM2 的 32 行 A2 连续存放，将 32 × 72 B 当成连续区域搬运，允许向量跨行。这轮实验只改 BM32，BM64 仍逐步加载。

| 单卡 BALANCE，单位 µs | 逐步搬运 | BM32 预载 | 同批 small_m barrier |
|---|---:|---:|---:|
| GEMM1 | 143.335 | 140.730 | 142.715 |
| GEMM2 | 58.905 | 56.760 | 52.710 |
| 两段总跨度 | 210.790 | 205.715 | 198.660 |
| 无打点单卡内核 | 214.394 | 207.842 | 201.902 |

GPU 4 上 20 轮交替打点，GPU 2 上 36 轮关闭打点复测。两版 naive 有效输出逐位一致。GPU 3 的 ATT 记录显示，每个工作组每单元的 A scale DMA 指令数，GEMM1 从 40 降至 5，GEMM2 从 18 降至 3，所有 scale DMA 都在首条 MFMA 前发出。完整 EP8 仅编译检查，使用 256 个 VGPR，无 VGPR spill，静态 LDS 仍为 69,904 B，HIP 查询仍可驻留 2 WG/CU。

### BM64 也在序言预载 A scale

以只预载 BM32 的版本为对照。原先用三阶段缓冲区的大小 50,688 B 判断是否能预载，漏算了 epilogue 复用的空间。[共享 tile 缓冲区](naive_mega_moe.py#L144) 实际有 66,560 B。BM64 的 A 三阶段环占 49,152 B，加上整块 scale 后，GEMM1 需要 59,392 B，GEMM2 需要 53,760 B。这轮实验按实际容量选择预载或逐步加载，无需增加 LDS 或同步。

单卡 BALANCE 每个专家 33 行和 64 行时，全部单元都走 BM64。224 token 的原始用例只走 BM32，作为对照。每格为仅 BM32 预载 → 两种高度都预载的中位数，单位 µs。

| 每 rank token | 每专家行数 | GEMM1 | GEMM2 | 两段总跨度 | 无打点单卡内核 |
|---:|---:|---:|---:|---:|---:|
| 224 | 28 | 138.395 → 139.305 | 57.425 → 56.460 | 203.660 → 204.185 | 208.573 → 207.411 |
| 264 | 33 | 154.690 → 153.065 | 69.830 → 66.180 | 227.860 → 222.835 | 223.561 → 217.940 |
| 512 | 64 | 176.910 → 170.585 | 71.930 → 69.500 | 251.280 → 242.350 | 251.516 → 235.187 |

三组分别在 GPU 4、2、5 上做同卡交替对比，阶段打点 20 轮，关闭打点后用 HIP event 测 36 轮。两组 BM64 的无打点耗时分别下降 2.51% 和 6.49%，各 36 轮均更快。在 GPU 4 上依次复测全部输入，33 行和 64 行分别下降 2.64% 和 7.57%。28 行对照两次分别变化 −0.56% 和 +0.66%，未观察到稳定收益。

三组两段输出均逐位一致。每专家行数边界、混合 BM 和 当时 GEMM2 恰好装满共享 tile 缓冲区（K=8704）及回退（K=8960）均通过精度检查。

GPU 3 上 512 token 的 ATT 显示，每个工作组每单元的 A scale DMA 指令数，GEMM1 从 40 降至 10，GEMM2 从 18 降至 5。每个 lane 从搬 4 B 改为搬 16 B，所有 scale DMA 都在首条 MFMA 前发出。完整 EP8 仅编译检查，VGPR 从 256 降至 221，SGPR spill 计数从 17 增至 21，VGPR spill 和 scratch 仍为 0。静态 LDS 保持 69,904 B，HIP 查询的驻留上限仍为 2 WG/CU。

### 在序言开头一次搬入 A scale

两段 GEMM 的 BM32 和 BM64 都使用同一条路径。[序言开头](naive_gemm.py#L200)调用一次 [issue_ascales](naive_gemm.py#L126) 搬入整个 K 的 A scale，与第一个 A tile 共用异步标记和等待。[issue](naive_gemm.py#L139) 只搬 A。[load_step](naive_gemm.py#L173) 每步从 LDS 读取对应行的 4 B。每个 (M, N) 单元独立预载一次。

[共享缓冲区](naive_mega_moe.py#L144)按两段 GEMM 中较大的 K 和 C tile 的空间需求取最大值。GEMM2 的 K=8960 时，单个工作组的静态 LDS 从 69,904 B 增至 70,416 B，仍能整块预载。若两组所需的 LDS 超过 160 KiB，[构建时检查](naive_mega_moe.py#L166)会拒绝该形状，避免网格同步时有工作组无法驻留。

以已启用 BM32 和 BM64 预载的上一版为对照。两批测试对调初始化顺序，表中为改前 → 改后的单卡 BALANCE 中位数，单位 µs。阶段打点共 40 轮，无打点共 72 轮。

| 每 rank token | BM | GEMM1 | GEMM2 | 无打点单卡内核 |
|---:|---:|---:|---:|---:|
| 224 | 32 | 139.895 → 140.885 | 57.065 → 57.200 | 209.473 → 209.002 |
| 264 | 64 | 152.870 → 152.040 | 66.740 → 66.730 | 218.699 → 218.475 |
| 512 | 64 | 169.470 → 169.305 | 69.355 → 69.410 | 232.757 → 233.912 |

两段有效输出逐位一致。三组输入的单卡 ISA 在统一内核名后完全相同。完整 EP8 仅编译检查，ISA 也与上一版一致，仍为 221 个 VGPR、69,904 B 静态 LDS、2 WG/CU。DSv4 在上一版就已整块预载，此次简化没有改变其执行指令。

## 复现和原始数据

从仓库根目录开始。`test_mega_moe_gemm.py --impl both` 可直接对照当前实现和线上 barrier 版。复测实验副本需要挂载归档目录。示例使用 GPU 4，可换成空闲卡。

```bash
set -eo pipefail
export ROCR_VISIBLE_DEVICES=4
export AITER_REPO="$PWD"
export PYTHONPATH="$AITER_REPO:$AITER_REPO/cguo:${PYTHONPATH:-}"
export AITER_FLYDSL_AOT_CACHE=0
python3 cguo/test_mega_moe_gemm.py --impl both

archive=/workspace/cguo/experiments/2026-12-18-megamoe
run=$(mktemp -d "$archive/run-XXXXXXXX")
cp -a "$archive/replay/benchmark/." "$run/"
cd "$run"
python3 bench.py base s64 w64 wson64 ws64nt unroll64 pair64 unroll32 pair32 prod |& tee verify.log
python3 repeat.py |& tee repeat.log
python3 repeat_xcd.py |& tee xcd.log
python3 static_xcd.py |& tee static.log
```

归档目录下可按以下路径核对数据。

- `issue-once-NtfSMyQO/` 的 `paired.csv` 汇总首次 `issue` 预载的两批数据，`isa.log` 记录 ISA 对照。
- `bm64-asc-exPajbnB/` 的 `summary.csv` 汇总三组 BALANCE 对照，`repeat_gpu4/summary.csv` 保存同卡复测，`bs512/att_counts.csv` 保存 BM64 动态指令统计。
- `bm32-asc-Qlt9XMpe/` 的 `timings.csv`、`events.csv` 和 `att_counts.csv` 保存 BM32 预载 A scale 的复测结果。
- `auto-bm-s0rUyla6/` 的 `timings.csv`、`events.csv`、`edges.log` 和 `mixed.log` 保存自动选择 BM 的计时及边界验证。
- `kpair-n9319Fnf/` 的 `timings.csv`、`events.csv` 和 `att_per_wave_unit.csv` 分别保存跨 K 复用的阶段时间、无打点时间和动态指令统计。
- `w2-sc0nt-AwAsJVME/timings.csv` 和同目录的 `events.csv` 保存 W2 缓存策略对照。
- `w2nt-EB7JFgzE/timings.csv` 保存 GEMM2 三组对照的逐轮时间。
- `ws64nt-XgIM3r0i/timings.csv` 保存 20 轮配对数据，同目录的 `pmc/` 保存独立 GEMM1 的计数器结果。
- `results/mi355x-gemm-ablation.csv` 按批次保存计时。XCD 对照见同目录的 `mi355x-xcd-timing.csv` 和 `mi355x-static-timing.csv`。
- `results/mi355x-b-preshuffle-steady.csv` 和 `results/mi355x-b-preshuffle-opcodes.csv` 保存稳态指令统计。
- 在 `replay/analysis/` 运行 `bsteady.py` 和 `btraffic.py` 可从 ATT 重新汇总数据。`occupancy.log` 保存 HIP 查询结果。
- `raw/mega355-isa.AZoRmr/` 保存原始 trace、ISA 和完整日志。
