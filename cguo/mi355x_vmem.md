# MI355X MegaMoE 的 VMEM 发射与预取调优方法

**当前配置先保留每个 wave 每个 128-K step 的 4 条 W load。** 每个 CU 驻留两个工作组（WG）时，不必按驻留数把 4 条机械地减半。若要降低连续发射的压力，可以把 4 条拆成 2+2，中间穿插独立计算，再用真实 GEMM 耗时决定是否采用。

| 要回答的问题 | 本次测到的结果 | 调优时怎么用 |
|---|---|---|
| 一个 wave 能记录多少条未完成的 VMEM 指令？ | `VM_CNT` 为 6 位，窄读实测到 63 | 判断在途数量和等待条件 |
| 单 wave 连发多少条 128-bit load 后开始增加 stall？ | 第 2–15 条的 stall 中位数为 0，第 16 条开始增加 | 用于隔离单 wave 行为 |
| 512 WG、每 WG 4 wave 时，一组发几条 W load？ | 每 wave 发 3 条时组内全零率 100%，4 条时 75%，5 条时 0% | 以 4 条为起点，与 2+2 对照 |
| 连续跨卡写怎么分组？ | 同一配置下，写一个 peer 从第 3 条附近出现长尾 | 从 2 条一组开始测，同时看下一块的等待 |

以上是 MI355X、gfx950、wave64 上特定指令排布的测量结果。物理 FIFO 深度仍未确定。本文把每个 WG 处理的一个输出 tile 称为一个 unit，把每个 wave 连续发出的 N 条同类指令称为一组。“组内”统计从第 2 条开始，首条等待单列。预取方案均在实验副本中验证，源码基线为 `f14b1c7a9`。

## 1. 先算一个 step 究竟发了多少条

[naive_gemm.py](naive_gemm.py#L67) 中 `TILE_K = 256`，一次 MFMA 覆盖 128-K，因此一个 K tile 有两个 step。GEMM1 计算 128 列 gate 和 128 列 up，GEMM2 计算 256 列。两者每个 WG 实际读取的 W 都有 256 行，见 [G1_COLS 与 G2_COLS](naive_mega_moe.py#L73)。

一条 `buffer_load_dwordx4` 的宽度是 **128 bit/lane，即 16 B/lane**。64 个 lane 全部有效、地址连续对齐时，一条 wave 指令读取 1 KiB，覆盖 8 条 128 B 的 L1 cache line。

| 范围 | W 数据量 | wave 级读取指令数 |
|---|---:|---:|
| 每 wave，一个 step | 64 × 128 × 0.5 B = 4 KiB | 4 |
| 每 WG，一个 step | 256 × 128 × 0.5 B = 16 KiB | 16 |
| 每 WG，一个 K tile | 256 × 256 × 0.5 B = 32 KiB | 32 |
| 每 CU，两个 WG 各算一个 step | 2 × 16 KiB = 32 KiB | 32 |

可直接从 [load_step](naive_gemm.py#L151) 核对。两个 GEMM 的 `N_BLOCKS` 都是 4，外层 `j` 取 0、1，内层 `side` 取 0、1，展开后正好 4 条 W 数据读取。每个 K tile 的第 0 步还读 2 个 W scale dword，两步共享。A 的 GMEM→LDS 搬运、scale 和路由读取也会占用访存资源，上表只计算 W 数据。

这里有两个容易混淆的 32。一个 WG 读取两步、两个 WG 各读取一步，累计指令数相同。要判断它们是否同时在途，还需看发射时刻和此前请求的完成情况。

## 2. 两个 WG 会不会把发射压力翻倍？

[当前 grid](naive_mega_moe.py#L604) 是 2 × 256 CU。每个 WG 有 4 个 wave，每个 CU 驻留 8 个 wave。`fx.barrier()` 只对齐同一个 WG 内的 wave。两个 WG 独立推进，可能错峰，也可能在不同的 K step 上竞争同一条访存路径。

在八卡原版 naive 的 ATT 中，用 `occupancy.json` 的 SE、CU、SIMD、wave slot、开始时间和 `workgroup_id` 配对。按 W load 的目的 VGPR 追踪到消费它的 MFMA，验证每步 4 个权重片段各被两条 MFMA 使用。以 WG 内最早成功发出的 W load 作为该步的起点。

| 同一 CU 上的两个 WG | 配对 step 数 | 同一步起点差中位数 | 最近任意一步起点差中位数 |
|---|---:|---:|---:|
| GEMM1 第一个 unit | 1,280 | 3,720 cycles | 658 cycles |
| GEMM1 第二个 unit | 640 | 6,378 cycles | 760 cycles |
| GEMM2 第一个 unit | 576 | 3,146 cycles | 670 cycles |
| GEMM2 第二个 unit | 450 | 4,372 cycles | 660 cycles |

例如 GEMM2 第一块里，按同一个 step 比较会看到 3,146 cycles 的间隔。允许匹配另一个 WG 的前后 step 时，最近间隔只有 670 cycles。**同一步错开，不保证其他步没有竞争。** 这些时间差也不能用作访存延迟。

## 3. 用微基准找发射拐点

每组先执行 `s_waitcnt vmcnt(0) lgkmcnt(0)` 和 WG barrier，保留相同的短指令间隔，再向独立的 VGPR 连发 N 条 `buffer_load_dwordx4 sc0 nt`。每个 N 单独编译，检查 ISA 中途没有插入等待。连发结束立即读取 `IB_STS`，随后排空请求。

```asm
s_getreg_b32 s7, hwreg(7)
```

```cpp
unsigned vmcnt = (ib & 15u) | ((ib >> 18) & 48u);
```

每个配置执行 12 轮，ATT 去掉首轮，VM_CNT 取全部有效 wave 的 12 轮平均。每个 wave 的一轮构成一组。组内最大 stall 取第 2 到 N 条的最大值，再跨组计算 P50 和 P90。组内全零率是这些指令全部零 stall 的组占比。

| 配置 | N/每 wave | 首条 stall P50 | 组内最大 stall P50 / P90 | 组内全零率 | 末尾 VM_CNT 均值 |
|---|---:|---:|---:|---:|---:|
| 单 CU、单 wave | 15 | 8 | 0 / 0 | 100% | 15 |
| 单 CU、单 wave | 16 | 8 | 4 / 4 | 0% | 16 |
| 单 CU、单 wave | 32 | 8 | 12 / 12 | 0% | 32 |
| 512 WG × 4 wave | 2 | 10 | 0 / 0 | 100% | 2 |
| 512 WG × 4 wave | 3 | 18 | 0 / 0 | 100% | 3 |
| 512 WG × 4 wave | **4** | **22** | **0 / 12** | **75%** | **4** |
| 512 WG × 4 wave | 5 | 22 | 88 / 88 | 0% | 5 |
| 512 WG × 4 wave | 8 | 22 | 518 / 1,180 | 0% | 8 |
| 256 WG × 8 wave | 4 | 78 | 8 / 30 | 37.5% | 4 |

stall 单位为 GPU 周期。最后一行和 512 WG × 4 wave 的总 wave 数相同，WG 内同步范围不同。比较这两行就能看出，不能只用每 CU 的 wave 总数预测发射压力。

**同时看时间戳。** 按 [ROCm ATT decoder 定义](https://github.com/ROCm/rocm-systems/blob/develop/projects/rocprofiler-sdk/source/include/rocprofiler-sdk/experimental/thread-trace/trace_decoder_types.h#L129-L145)，成功发射时刻为 `time + stall`。单 wave 改用 32-bit 窄读测试计数边界时，连发 63 条后读到 63。连发 64 条时，第 63 到 64 条的发射间隔中位数达到 640 cycles，第 64 条自己的 stall 中位数仍为 0。只看 stall 字段会漏掉两条指令之间的空隙。

## 4. 用 PMC 区分发射压力和下游带宽

先固定 ISA、WG 数和合并访问方式，只把每轮的地址步长设为 0，比较重复读取与流式读取。下表为 256 WG × 4 wave。FIFO 计数除以目标 W load 总数，取三次独立采集的中位数。

| 地址模式 | N | L2 命中率 | DRAM 读请求数 / load | 命令 FIFO 满计数 / load | 组内最大 stall P50 |
|---|---:|---:|---:|---:|---:|
| 流式 | 4 | 0.60% | 8.00 | 0.25 | 0 |
| 重复 | 4 | 93.73% | 0.50 | 0.25 | 0 |
| 流式 | 5 | 0.63% | 8.00 | 2.70 | 88 |
| 重复 | 5 | 93.74% | 0.50 | 2.70 | 88 |

即使下游读请求明显减少，第 5 条的拐点仍然存在。512 WG × 4 wave 下，N 从 4 增至 5，命令 FIFO 满计数从 0.54 升至 12.03。证据指向 SQ→TA 发射路径的共享资源回压。持续负载下，下游也会影响回压。256 WG、N=16 时，重复地址和流式地址对应的归一化计数分别为 7.85 和 17.05。

| 要排查的现象 | 建议采集的计数器 |
|---|---|
| 发射等待和请求规模 | `SQ_WAIT_INST_ANY`、`SQ_INSTS_VMEM_RD`、`SQ_INSTS_VMEM_WR` |
| SQ→TA 的命令、地址、写数据 FIFO 满 | `SQ_VMEM_TA_CMD_FIFO_FULL`、`SQ_VMEM_TA_ADDR_FIFO_FULL`、`SQ_VMEM_WR_TA_DATA_FIFO_FULL` |
| 缓存路径和下游读取 | `TA_ADDR_STALLED_BY_TC_CYCLES`、`TCP_PENDING_STALL_CYCLES`、`TCC_HIT`、`TCC_MISS`、`TCC_EA0_RDREQ_DRAM` |
| 跨卡与本地写请求的 credit 压力 | `TCC_EA0_WRREQ_GMI_CREDIT_STALL`、`TCC_EA0_WRREQ_DRAM_CREDIT_STALL` |

用 `rocprofv3 --list-avail` 核对本机计数器定义。本机 `SQ_WAIT_INST_ANY` 以 4 周期为单位。FIFO 满计数适合在同条件下比较增量，不能反推物理槽位数。各层的等待可以重叠，不能相加作为 kernel 时间。带宽乘平均延迟可以估算维持该带宽所需的平均在途字节数，不能直接换算成每 wave 的无 stall 发射条数。

## 5. 跨卡写要看长尾和下一块

用 [scatter_bf16](naive_mega_moe.py#L402) 同形的 `global_store_dwordx4`，64 位 VGPR 地址、独立数据寄存器，GPU 0 发起，切换目的地址表。下表为组内最大 stall 的 P90，单位 cycles。范围来自 CU1 和 CU5 两处采样。

| 4 wave/WG | N | 本卡 | 一个 peer | 七个 peer 轮转 |
|---|---:|---:|---:|---:|
| 256 WG | 4 | 16 | 16 | 76–96 |
| 256 WG | 6 | 16 | 18,028–21,826 | 2,636–2,746 |
| 512 WG | 2 | 16 | 16 | 16 |
| 512 WG | 3 | 16 | 8,320–15,622 | 550–1,213 |
| 512 WG | 4 | 16 | 26,581–27,302 | 5,483–5,665 |

连续 store 在低负载下也有基础等待。这里用 2 条作为避免严重长尾的测试起点。512 WG、N=4 时，本卡、单 peer、七 peer 的 GMI 写 credit stall 按目标 store 数归一化后约为 0、2,250、462。单卡发起的压力测试不能完全复现八卡同时通信、部分 lane 无效和 token 地址分散的真实 scatter。

实际 kernel 还要追踪上一个 unit 的最后一次写回，到下一个 unit 可以开始计算之间的等待。naive 静态取任务，重点看 [tile_rows](naive_mega_moe.py#L225) 读路由后的等待。small_m 在 [XCD 队列领取任务](../aiter/ops/flydsl/kernels/mega_moe/mega_moe_small_m.py#L2026) 时还会执行原子操作、`vmcnt(0)` 和 WG 同步。只比较第二块内部会漏掉这个间隔。

## 6. 回到真实 MegaMoE 做决策

基线为 8 张 MI355X，EP8 BALANCE，224 tokens/rank，384 个专家，top-6，每个专家 28 行，BM32。GEMM1、GEMM2 之间有 grid barrier。每轮图内调用 6 次，丢弃首个样本，每卡取中位数，最后取八卡最大值。只看 ktrace 阶段时间。以下各组在同批内比较。

| 只改变对应段的 W 预取 | 原版 | 提前 1 步 | 提前 2 步 |
|---|---:|---:|---:|
| naive GEMM1，K=5120，40 步 | 143.18 µs | 148.68 µs | 142.00 µs |
| naive GEMM2，K=2304，18 步 | 82.28 µs | 74.74 µs | 75.29 µs |

这组测了 16 轮。GEMM1 两步版在相同展开、消除 MOV 的对照中失去优势。当前调优建议为 GEMM1 保留原版，GEMM2 优先试 W2 提前一步。

具体实现时，按 [compute 的双槽顺序](naive_gemm.py#L191) 编号，令 `s = 2 * kt + ks`。原版序言只读 W[0]，提前一步版再读 W[1]，即 `(kt, ks) = (0, 1)`。每次 MFMA 用完 W[s] 后，把 W[s+2] 直接写进刚释放的槽，A 仍按原时机读取 A[s+1]。末尾跳过越界预取，两个 step 都用完当前 scale 后再更新。这样可以单独检验 W 的调度变化。

**把序言和滚动预取分开验证。** 给四个版本都单独展开首个 256-K tile，固定编译调度约束并检查最终 ISA。7 轮对照中，naive 不预取为 81.21 µs，只在序言提前第 2 步为 82.17 µs，只从第 3 步起滚动预取为 74.85 µs，两者都开为 74.70 µs。主要收益来自循环。第一块写回更分散，第二块进入 `tile_rows` 的平均时刻从 30.86 变成 31.31 µs，通过同步的时刻却从 42.29 提前到 38.10 µs。

**固定机器码，只换写回地址。** small_m barrier 的独立对照中，W2 不提前与默认提前两步的 GEMM2 分别为 78.45 和 64.82 µs。改为本卡写回后分别为 52.44 和 56.15 µs。判断错峰收益时，必须保留真实跨卡对照。

**最后按阶段耗时选方案。** 同时看每个 WG 的第一个 unit、两块间隔、第二个 unit 和最后完成的 WG。不要只追求 stall=0。微基准中在 8 条 load 之间各插入 16 个 `s_nop 0`，组内最大 stall 中位数从 160 降到 0，首末发射跨度却从 228 增至 476 cycles。生产代码优先穿插独立的 MFMA、地址计算或 LDS 读取。

## 7. 复查与复现

以下目录位于实验机的 `/workspace/cguo/experiments/`。原始 ATT、ISA、PMC、图表和实验补丁都保留在对应目录。

| 相对目录 | 关键文件 |
|---|---|
| `2026-12-23-mi355-vmem-egUKFA7V/` | `MI355X-VMEM.html`、`results.csv`、`counters.csv`、`fifo_per_op.csv` |
| `2026-12-23-mi355-vmem-egUKFA7V/wgphase/` | `check.py`、`steps.csv`、`summary.csv` |
| `2026-12-18-megamoe/w-prefetch-g6tOI5Xf/` | `trace/compare.csv`、`ring/compare.csv` |
| `2026-12-18-megamoe/w-scatter-moLq2buU/` | `fixed/compare.csv`、`when.csv`、`store_stats.csv` |
| `2026-12-18-megamoe/sm-w-PWeqIHyn/` | `trace/distribution.csv`、`att5/att_summary.csv`、`mirror2/summary.csv` |

只复查结果可直接看 CSV。需要在同一 ROCm 环境、八张空闲且能 P2P 访问的 MI355X 上重测微基准时，运行以下命令。脚本会创建同级新目录。

```bash
cd /workspace/cguo/experiments/2026-12-23-mi355-vmem-egUKFA7V
bash reproduce.sh
```

### 架构和指标参考

- [AMD CDNA4 ISA §4.4 与表 20](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-cdna4-instruction-set-architecture.pdf#page=30)、[MI350 微架构](https://rocm.docs.amd.com/en/latest/reference/gpu-arch/mi350.html)。
- [AMD MI300X 的 VMEM 发射实验](https://rocm.blogs.amd.com/software-tools-optimization/scheduling_VMEM_loads_gfx942/README.html) 在特定排布下观察到 13 到 14 条的拐点。跨型号或换调度后需重新测量。
- `aiter-kernel-dev` 提交 `0fb2456` 的 [IB_STS 位域](https://github.com/aifw-kernel-poc/aiter-kernel-dev/blob/0fb2456011d3384042b9797ee62c6d13505a8acc/skills/cdna4-isa/chapters/ch05-scalar-alu-operations.md#L94-L98)、[FIFO 回压指标](https://github.com/aifw-kernel-poc/aiter-kernel-dev/blob/0fb2456011d3384042b9797ee62c6d13505a8acc/kernel-wiki/wiki/mi350/mi350-bottleneck-pipeline-stalls.md#L68-L88) 和 [GMI 写请求指标](https://github.com/aifw-kernel-poc/aiter-kernel-dev/blob/0fb2456011d3384042b9797ee62c6d13505a8acc/kernel-wiki/wiki/mi350/mi350-pmc-memory-latency-tlb.md#L155-L167)。
