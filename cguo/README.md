# MegaMoE 单 kernel 的 naive 实现（v1）

照 MegaMoEV2 small_m 单 kernel 的阶段划分重写的一个可读版本。dispatch 和 combine 的协议照搬原 kernel，目标是时间对齐；GEMM1 和 GEMM2 的单元划分与原 kernel 相同，单元内部的流水全部去掉，只保留最直白的写法。

测试配置：DeepSeek-V4.1-Flash，EP8，A8W4（MXFP8 激活、MXFP4 权重），hidden 5120，inter 2304，384 个 expert（每 rank 48 个），top-6，MI355X，每 rank 224 token。

## 1. 结论

- dispatch 段已对齐：naive 24.6 µs，原 kernel 25.7 µs。
- combine 尾段已对齐：都是 10.5 µs（从最后一张 combine 票到 kernel 结束）。
- GEMM1、GEMM2 的单元数与原 kernel 相同：864 和 960。reducer 数也相同，都是 256。
- GEMM 段 naive 是 465.1 µs，原 kernel 是 149.4 µs。整个 kernel naive 是 500.2 µs，原 kernel 是 185.5 µs。差距全部在 GEMM 段，这是 v1 有意不做流水造成的。
- 不打点的端到端时间 naive 是 504.5 µs，原 kernel 是 186 µs。
- 结果正确：与 fp32 参考的 relL2 是 0.05196，原 kernel 在 routes 套件 uniform224 上是 0.05196。与“输入和 GEMM1 输出先按 MXFP8 舍入”的参考比是 0.0024。连续 5 次调用结果逐位相同。每 rank 1、7、64、100、256 token 也都通过。

## 2. 文件

代码在仓库 `cguo/` 目录（分支 `cguo/mega355`），仓库其它代码没有改动。打点数据不进仓库，放在 `/shared_nfs/cguo/megamoe/megamoe_naive/logs/`。

| 文件 | 内容 |
|---|---|
| `naive_mega_moe.py` | kernel 和 host 封装 `NaiveMegaMoE`，中文注释，约 680 行（原 `mega_moe_small_m.py` 2684 行，另有共享的 GEMM 和通信模块） |
| `test_naive_mega_moe.py` | 8 卡测试：正确性、端到端计时、ktrace 打点。输入、权重量化、参考实现和计时都直接调用仓库的 `test_mega_moe_v2.py` |
| `analyze_naive_ktrace.py` | 把 naive 的打点和原 kernel 的打点并排对比，输出本文第 4、5 节的表 |
| `analyze_small_m_ktrace.py` | 原 small_m kernel 的打点解析（对比文档第 5 节用的脚本），上面的脚本复用它的解析函数 |
| `check_mfma_layout.py` | 单卡验证 `v_mfma_scale_f32_16x16x128_f8f6f4` 的 lane 布局 |

## 3. 与原 small_m 的对应

| 阶段 | 原 small_m | naive v1 |
|---|---|---|
| grid | 512 个 workgroup（每 CU 2 个），全部常驻 | 同 |
| dispatch | workgroup 1–224 各发一个 token：量化成 MXFP8，每个目标 rank 发一次整行，每条路由在目标 rank 占一个固定槽位，最后一个 producer 给 8 个 rank 写 done flag | 同。行的存储布局也相同（每条 store 指令 64 个 lane 写连续 1 KB） |
| plan | 每个 workgroup 等 8 个 done flag，读计数，在 LDS 建表 | 同 |
| GEMM1 | 864 个单元（48 个 m-tile × 18 个 n-tile），按 XCD 分片动态领取；权重预取、LDS DMA 环形流水 | 864 个单元，静态轮转（workgroup c 做 c、c+512）；K 循环每步先把 A 搬进 LDS 再算，不预取、不双缓冲 |
| GEMM1 → GEMM2 | 每个 m-tile 一个 ready 计数，GEMM2 可以和 GEMM1 尾部重叠 | 全网格一个 barrier |
| GEMM2 | 960 个单元（48 × 20），尾声把 BF16 结果行写回源 rank | 960 个单元，静态轮转，K 循环同 GEMM1；尾声写回方式同原 kernel |
| combine | 写回落地后取票，最后一张票的 workgroup 给 8 个 rank 写完成 flag；按票序最后 256 个 workgroup 当 reducer，等 8 个 flag 后求 top-k 行之和 | 同 |

dispatch 里和原 kernel 不同的几处，都是为了简化：

- 原 kernel 每个 (expert, 源 rank) 只有前 16 条路由直接在目标 rank 上原子加，其余由最后一个 producer 一次补加。naive 每条路由都直接原子加。224 token 时每个 (expert, 源 rank) 平均约 3.5 条路由，两种做法发出的原子操作基本一样多。
- 原 kernel 的最后一个 producer 让 4 个 wave 一起发 flag（经 LDS 共享名次）。naive 只用 wave 0。
- 原 kernel 在 token 很少（≤4）时把一个 token 分给 4 个 wave 发。naive 始终只用 wave 0。

## 4. 实测时间线（每 rank 224 token）

单位 µs，从 kernel 第一个 wave 起算，同一 rank 内的相对时间。naive 是 1 次运行 × 8 个 rank × 5 次 launch，原 kernel 是 2 次运行 × 8 个 rank × 5 次 launch，各自取平均。

| 事件 | 原 small_m | naive | 差 |
|---|---|---|---|
| 512 个 workgroup 全部进入 | 0.5 | 0.4 | −0.1 |
| producer 发送落地（中位） | 18.1 | 17.2 | −0.9 |
| producer 发送落地（最晚） | 20.2 | 20.6 | +0.4 |
| 最后一个 producer 发出 done flag | 22.8 | 21.6 | −1.1 |
| 看到 8 个 rank 的 done flag（中位） | 24.8 | 24.1 | −0.8 |
| **plan 建好，dispatch 结束（中位）** | **25.7** | **24.6** | **−1.0** |
| 第一个 GEMM1 单元开始 | 26.1 | 24.6 | −1.5 |
| 一半 workgroup 做完 GEMM1 | 108.7 | 280.1 | +171.3 |
| 最后一个 GEMM1 单元结束 | 149.0 | 348.6 | +199.6 |
| 第一个 GEMM2 单元开始 | 103.5 | 350.4 | +246.9 |
| 最后一个 GEMM2 单元结束 | 173.6 | 489.0 | +315.4 |
| **本 rank 的结果行全部写到源 rank（最后一张票）** | **175.0** | **489.7** | |
| reducer 看到 8 个 rank 的完成 flag（中位） | 181.0 | 496.8 | |
| 求和写出完成 | 185.4 | 500.0 | |
| **kernel 结束** | **185.5** | **500.2** | |

三段墙钟时间：

| 阶段 | 原 small_m | naive | 差 |
|---|---|---|---|
| dispatch（0 → plan 建好） | 25.7 | 24.6 | −1.0 |
| GEMM（plan 建好 → 最后一张票） | 149.4 | 465.1 | +315.7 |
| combine（最后一张票 → 结束） | 10.5 | 10.5 | +0.1 |
| 合计 | 185.5 | 500.2 | +314.8 |

combine 尾段两边的内部构成也一致：最后一张票之后，naive 7.1 µs 后 reducer 看到全部 flag，再 3.2 µs 求和写完；原 kernel 是 6.0 和 4.4。

## 5. CU 时间分配

每个 workgroup 在各状态的平均耗时（µs），各项之和等于 kernel 跨度。

| 状态 | 原 small_m | naive |
|---|---|---|
| producer：量化 + 发 token 行 + 路由原子加，直到落地 | 7.8 | 7.3 |
| producer：发 done flag | 0.9 | 0.4 |
| 等 8 个 rank 的 done flag | 15.3 | 16.0 |
| 在 LDS 里建 plan | 0.8 | 0.5 |
| 其它入口开销 | 0.7 | 0.4 |
| **dispatch 小计** | **25.5** | **24.6** |
| GEMM1 单元 | 82.8 | 240.2 |
| GEMM1 循环开销 | 5.2 | 0.3 |
| 原：等 owner 的 plan 字；naive：GEMM1 → GEMM2 全网格 barrier | 4.2 | 85.1 |
| GEMM2 单元：等该 m-tile 的 GEMM1 输出（naive 没有这步等待，1.0 是两个相邻打点之间的开销） | 3.1 | 1.0 |
| GEMM2 单元 | 33.6 | 117.5 |
| GEMM2 循环开销 | 7.0 | 1.7 |
| **GEMM 小计** | **135.9** | **445.8** |
| 等自己的写回落地 + 取 combine 票 | 1.1 | 1.5 |
| reducer：等 8 个 rank 的完成 flag | 6.6 | 6.4 |
| reducer：top-k 行求和 + 写输出 | 1.5 | 1.1 |
| workgroup 已做完，kernel 还没结束 | 14.8 | 20.6 |
| **合计** | **185.5** | **500.2** |

producer 两行是摊到全部 512 个 workgroup 的平均值，224 个 producer 各自实际用时约为 512/224 倍。

## 6. 几个观察

- **dispatch 的写法对时间影响很大。** v1 第一版每个 lane 量化一个 32 元素块，同一条 store 指令里各 lane 写的 16 字节之间隔 16 字节，scale 也是逐字节写到远端。那一版 plan 建好在 56.3 µs。改成原 kernel 的布局后降到 24.6 µs：每 1024 个元素一段，lane l 管 16 个元素，相邻两个 lane 共用一个 scale；scale 先在 LDS 拼成 4 字节的字再发。改后量化结果和第一版逐位相同。
- **dispatch 剩下的 1 µs 差别**主要在最后一个 producer 发 flag 的那一步：naive 0.4 µs，原 kernel 0.9 µs。原 kernel 在这一步多了一次 LDS 共享和 workgroup barrier，以及补加计数的分支。
- **GEMM 慢是单元本身慢。** GEMM1 每个单元 naive 约 142 µs，原 kernel 约 49 µs；GEMM2 每个单元约 63 µs 对 18 µs。naive 的 K 循环每一步都要等 A 从全局内存搬进 LDS、权重从全局内存读进寄存器，中间没有重叠。
- **静态轮转加全网格 barrier 又浪费约 85 µs。** 864 个 GEMM1 单元分给 512 个 workgroup，352 个做 2 个，160 个做 1 个；做 1 个的要在 barrier 上等另一半。原 kernel 的 GEMM2 能在这段时间里提前开始。
- **GEMM 的权重读取量与原 kernel 相同。** 单元划分一致，所以下一步加流水时可以逐项对比单元耗时。

## 7. 读代码时要知道的几点

- **MFMA 布局**（`check_mfma_layout.py` 已验证）：`v_mfma_scale_f32_16x16x128_f8f6f4`，g = lane // 16。FP8 操作数 lane l 提供第 l%16 行的 K 字节 [16g, +16) 和 [64+16g, +16)，不是连续的 32 字节；FP4 操作数提供第 l%16 行的字节 [16g, +16)；scale 是第 g 个 32 元素块的 E8M0。naive 把权重放 A、激活放 B，结果 lane l 的 4 个值是输出第 l%16 行、第 4g..4g+3 列。
- **权重用未 shuffle 的行主序**：w1 是 [48, 2×2304, 5120/2]，前 2304 行是 gate、后 2304 行是 up；w2 是 [48, 5120, 2304/2]。即仓库测试里 `_quantize_weights` 给出的参考布局。
- **跨 rank 地址**：所有对称张量用 mori 对称堆分配，每个 rank 上偏移相同，所以 peer 地址 = 本地地址 + delta[peer]，构造时逐个张量断言过。
- **计数器不清零**：除 epoch 外的状态字都是单调递增的，每次 launch 用 epoch 算目标值。路由计数分两半按 epoch 奇偶轮换，由最后一张 combine 票的 workgroup 清掉本次用过的那一半。
- **所有 workgroup 必须同时驻留**：kernel 里有自旋等待和全网格 barrier。grid 固定为 2 × CU 数。

## 8. 测量方法

| 数据 | 方法 |
|---|---|
| 端到端 | 仓库 `test_mega_moe_v2.py` 的 `_time_replays`：50 次调用的 CUDA graph，15 次 replay 取中位数，各 rank 取最大值（与对比文档里单 kernel 的口径相同） |
| kernel 内部 | FlyDSL `ktrace`，10 ns 精度；6 次调用的 graph，取第 2–6 次。分析用 `analyze_small_m_ktrace.py` 的同一套解析函数，两个 kernel 用同一套打点名 |
| 正确性 | 仓库的 fp32 参考 `_reference`，门限 relL2 < 0.08（routes 套件的默认值） |

本文 naive 的打点在 `/shared_nfs/cguo/megamoe/megamoe_naive/logs/ktrace_v2/`。原 kernel 的数据来自 `/shared_nfs/cguo/megamoe/bench_logs/v41_flash_ep8_ktrace/run1`、`run2`，即对比文档第 5 节的那两次运行。

## 9. 复现

容器同对比文档第 8 节（`cguo_megamoe_bench`，最新 vllm ROCm 镜像，`pip install -e` 仓库）。以下在容器内仓库的 `cguo/` 目录下执行。

正确性和端到端计时：

```bash
torchrun --nproc-per-node 8 test_naive_mega_moe.py --tokens 224
torchrun --nproc-per-node 8 test_naive_mega_moe.py --tokens 1,7,64,100,256
```

kernel 内部打点和对比：

```bash
FLYDSL_KTRACE_ENABLE=1 FLYDSL_KTRACE_BUFFER_BYTES=1073741824 \
NAIVE_KTRACE_OUT=/shared_nfs/cguo/megamoe/megamoe_naive/logs/ktrace_v2 \
  torchrun --nproc-per-node 8 test_naive_mega_moe.py --tokens 224 --ktrace
python3 analyze_naive_ktrace.py /shared_nfs/cguo/megamoe/megamoe_naive/logs/ktrace_v2
```

MFMA 布局检查（单卡）：

```bash
python3 check_mfma_layout.py
```
