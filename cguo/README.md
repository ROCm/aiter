# MegaMoE 单 kernel 的 naive 实现

照 MegaMoEV2 small_m 单 kernel 的阶段划分重写的一个可读版本：

- **dispatch 和 combine**：协议照搬原 kernel，目标是时间对齐。
- **GEMM1 和 GEMM2** 共用 [K tile 循环](naive_gemm.py#L206)。当前版本按有效行数自动选择 BM32 或 BM64，用三阶段 LDS 预取 A，相邻两个 K 步共用 W scale。早期八卡测量数据保留在下文，当前单卡结果见 [GEMM 优化记录](gemm1_optimization.md)。

代码风格参照 `cguo/gfx1250` 分支的 `cguo/naive_grouped_gemm_mxfp4.py`，用的都是 FlyDSL 的高层接口：

- kernel 参数用 `fx.Pointer`，全局内存通过 `ptr_buf_tensor` 下标访问，宽访问用 `buf_copy_load/store`。
- LDS 是 `fx.struct` 里的带类型指针，16 字节读写用 `make_lds_copy_ops`。
- MFMA 用 `make_mma_atom` 加 `fx.gemm`，操作数放在 rmem 片段里。

测试配置：DeepSeek-V4.1-Flash，EP8，A8W4（MXFP8 激活、MXFP4 权重），hidden 5120，inter 2304，384 个 expert（每 rank 48 个），top-6，MI355X，每 rank 224 token。

## 1. 结论

- **dispatch 段已对齐**：naive 25.1 µs，原 kernel 25.7 µs。
- **combine 尾段**（最后一张 combine 票到 kernel 结束）：这次运行 naive 11.6 µs，原 kernel 10.5 µs。同一版代码三次运行分别是 11.6、12.0、13.2 µs。
  - 求和写出本身是对齐的：3.1 µs，原 kernel 4.4 µs。
  - 多出来的时间都在等其它 rank 的完成 flag。各 rank 的 GEMM 结束时间差了 10 µs 左右，原 kernel 只差约 4 µs。naive 的 GEMM 单元慢、耗时波动也大，所以 rank 之间差得更多。combine 协议本身和原 kernel 一样。
- **单元数一致**：GEMM1、GEMM2 都和原 kernel 相同，分别是 864 和 960 个。reducer 数也相同，都是 256 个。
- **GEMM 段慢在预期之内**：naive 493.5 µs，原 kernel 149.4 µs，原因是 K 循环不做任何重叠。整个 kernel naive 530.3 µs，原 kernel 185.5 µs。不打点的端到端时间 naive 535.3 µs，原 kernel 186 µs。
- **结果正确**：
  - 与 fp32 参考的 relL2 是 0.05196，原 kernel 在 routes 套件 uniform224 上也是 0.05196。
  - 与"输入和 GEMM1 输出先按 MXFP8 舍入"的参考比是 0.0024。
  - 连续 5 次调用结果逐位相同。每 rank 1、7、64、100、256 token 也都通过。

## 2. 文件

代码在仓库 `cguo/` 目录（分支 `cguo/mega355`），仓库其它代码没有改动。打点数据不进仓库，放在 `/shared_nfs/cguo/megamoe/megamoe_naive/logs/`。

| 文件 | 内容 |
|---|---|
| `naive_mega_moe.py` | kernel 和 host 封装 `NaiveMegaMoE`，约 600 行。原 `mega_moe_small_m.py` 有 2684 行，另外还有共享的 GEMM 和通信模块 |
| `naive_gemm.py` | 两段 GEMM 共用的 K 循环，每个 wave 对 32 或 64 行激活和四组 16 行权重计算 MFMA |
| `test_naive_mega_moe.py` | 8 卡测试，包括正确性、端到端计时和 ktrace 打点。输入生成、权重量化、参考实现和计时都直接调用仓库的 `test_mega_moe_v2.py` |
| `analyze_naive_ktrace.py` | 把 naive 的打点和原 kernel 的打点并排对比，输出本文第 4、5 节的表 |
| `analyze_small_m_ktrace.py` | 原 small_m kernel 的打点解析脚本（对比文档第 5 节用的就是它），上面的对比脚本复用它的解析函数 |
| `check_mfma_layout.py` | 单卡验证 `v_mfma_scale_f32_16x16x128_f8f6f4` 的 lane 布局 |

## 3. 与原 small_m 的对应

| 阶段 | 原 small_m | naive |
|---|---|---|
| grid | 512 个 workgroup（每 CU 2 个），全部常驻 | 同 |
| dispatch | workgroup 1–224 各发一个 token：量化成 MXFP8，给每个目标 rank 发一次整行；每条路由在目标 rank 占一个固定槽位；最后一个 producer 给 8 个 rank 写 done flag | 同。行的存储布局也相同，每条 store 指令 64 个 lane 写连续 1 KB |
| plan | 每个 workgroup 等 8 个 done flag，读计数，在 LDS 建表 | 同 |
| GEMM1 | 864 个单元（48 个 m-tile × 18 个 n-tile），按 XCD 分片动态领取；权重预取，LDS DMA 环形流水 | 按完整 M tile 分配给各 XCD，工作组在所属 XCD 的队列里动态领取单元 |
| GEMM1 → GEMM2 | 每个 m-tile 一个 ready 计数，GEMM2 可以和 GEMM1 尾部重叠 | 八卡路径按 M tile 等待。单卡隔离测试保留全网格 barrier |
| GEMM2 | 960 个单元（48 × 20），尾声把 BF16 结果行写回源 rank | 继续从同一个 XCD 队列领取，负责和 GEMM1 相同的 M tile，写回方式同原 kernel |
| combine | 写回落地后取票；最后一张票的 workgroup 给 8 个 rank 写完成 flag；按票序最后 256 个 workgroup 当 reducer，等齐 8 个 flag 后求 top-k 行之和 | 同 |

[tile_rows](naive_mega_moe.py#L231) 把同一专家的路由轮流分配给它的 M tile。每个 tile 最多 32 个有效行时计算 BM32，超过 32 行时计算 BM64。例如，一个专家的 65 行分到两个 tile，分别有 33 和 32 行。两段 GEMM 对同一 tile 选择相同的高度，plan 和 `a2` 仍按每 tile 64 行寻址。

八卡路径中，每个 GEMM1 单元写完 A2 和 scale 后，将对应 M tile 的计数加一。GEMM2 在首次读取 A2 前等该计数达到 `I // G1_COLS`（本例为 18）。其它 M tile 可以继续算 GEMM1。下文早期测量中的全网格 barrier 属于改动前的版本。

八卡路径中，[每个 XCD 负责一个连续的 M tile 区间](naive_mega_moe.py#L468)。同一 M tile 的所有 N 列都在同一 XCD 上计算。线程 0 在 [claim](naive_mega_moe.py#L356) 中原子递增本 XCD 的队列头，将旧值写入 LDS 的 `word[2]`。首次领取在 plan 开头，之后每做完一块再领一次，复用 plan 和单元末尾的工作组同步来广播编号。

本例每个 XCD 负责 6 个 M tile。队列编号 0–107 对应 GEMM1，108–227 对应 GEMM2，达到 228 时退出。工作组领到 108 后，直接用它进入 GEMM2，减去 108 得到局部编号 0。单卡隔离测试的两段 GEMM 仍按工作组编号静态轮转。

八卡路径通过同一 XCD 的共享 L2 交接 A2 和 scale。GEMM1 各 wave 等待写回完成，工作组同步后由线程 0 增加计数。GEMM2 的线程 0 等齐该 M tile 的 18 份写回，再执行 `invalidate_l1()`。整个工作组同步后才首次读取该 tile 的 A2 和 scale。若改成跨 XCD 分配或允许跨 XCD 领取任务，需要为跨 XCD 的交接恢复 agent release 和 acquire。

两段 GEMM 都要求 K 为 256 的正整数倍。每个 K tile 固定处理 256 个元素，包含两个 128-K 的 MFMA 步。

1. BM32 和 BM64 都在[序言开头](naive_gemm.py#L200)调用一次 `issue_ascales()`，把当前计算单元的全部 A scale 搬到 LDS。`issue(kt, lds_slot)` 只搬 A。scale 在整个 K 循环期间常驻 LDS，[load_step](naive_gemm.py#L173) 每步按行读取对应的 4 B。
2. 每个 wave 每步读四块 FP4 权重。偶数步另外读两个 W scale dword，奇数步继续用寄存器里的值。GEMM1 的每个 dword 对应 gate 和 up，GEMM2 的每个 dword 对应两个相邻的 16 行块。
3. 每个 wave 每步做 8 次（BM32）或 16 次（BM64）MFMA。两个 slot 依次调用 `mma_step(slots[0], 0)` 和 `mma_step(slots[1], 1)`，对应 `opsel_a=0,1` 和 `opsel_a=2,3`。

两个 GEMM 的差别只在参数上：

| 参数 | GEMM1 | GEMM2 |
|---|---|---|
| A 行表 `a_rows` | 收到的 token 行 | `a2` 里本 M tile 的前 32 或 64 行 |
| 每个 wave 的权重行 `w_rows` | 32 行 gate 和对应的 32 行 up | 64 行 hidden |

dispatch 里有三处和原 kernel 不同，都是为了简化：

- **路由计数**：原 kernel 每个 (expert, 源 rank) 只有前 16 条路由直接在目标 rank 上原子加，其余由最后一个 producer 一次补加。naive 每条路由都直接原子加。224 token 时每个 (expert, 源 rank) 平均约 3.5 条路由，两种做法发出的原子操作基本一样多。
- **发 flag**：原 kernel 的最后一个 producer 让 4 个 wave 一起发 flag（经 LDS 共享名次），naive 只用 wave 0。
- **少 token 的情况**：原 kernel 在 token 很少（≤4）时把一个 token 分给 4 个 wave 发，naive 始终只用 wave 0。

## 4. 实测时间线（每 rank 224 token）

单位 µs，从 kernel 第一个 wave 起算，是同一 rank 内的相对时间。naive 取 1 次运行 × 8 个 rank × 5 次 launch 的平均，原 kernel 取 2 次运行 × 8 个 rank × 5 次 launch 的平均。

| 事件 | 原 small_m | naive | 差 |
|---|---|---|---|
| 512 个 workgroup 全部进入 | 0.5 | 0.5 | −0.1 |
| producer 发送落地（中位） | 18.1 | 16.4 | −1.7 |
| producer 发送落地（最晚） | 20.2 | 19.8 | −0.4 |
| 最后一个 producer 发出 done flag | 22.8 | 20.8 | −2.0 |
| 看到 8 个 rank 的 done flag（中位） | 24.8 | 23.7 | −1.1 |
| **plan 建好，dispatch 结束（中位）** | **25.7** | **25.1** | **−0.5** |
| 第一个 GEMM1 单元开始 | 26.1 | 25.0 | −1.0 |
| 一半 workgroup 做完 GEMM1 | 108.7 | 294.7 | +185.9 |
| 最后一个 GEMM1 单元结束 | 149.0 | 361.0 | +212.0 |
| 第一个 GEMM2 单元开始 | 103.5 | 362.7 | +259.1 |
| 最后一个 GEMM2 单元结束 | 173.6 | 517.9 | +344.3 |
| **本 rank 的结果行全部写到源 rank（最后一张票）** | **175.0** | **518.7** | |
| reducer 看到 8 个 rank 的完成 flag（中位） | 181.0 | 527.0 | |
| 求和写出完成 | 185.4 | 530.1 | |
| **kernel 结束** | **185.5** | **530.3** | |

三段墙钟时间：

| 阶段 | 原 small_m | naive | 差 |
|---|---|---|---|
| dispatch（0 → plan 建好） | 25.7 | 25.1 | −0.5 |
| GEMM（plan 建好 → 最后一张票） | 149.4 | 493.5 | +344.2 |
| combine（最后一张票 → 结束） | 10.5 | 11.6 | +1.2 |
| 合计 | 185.5 | 530.3 | +344.8 |

combine 尾段的构成：最后一张票之后，naive 过 8.3 µs reducer 看到全部 flag，再用 3.1 µs 求和写完；原 kernel 是 6.0 µs 和 4.4 µs。

## 5. CU 时间分配

每个 workgroup 在各状态的平均耗时（µs），各项之和等于 kernel 跨度。

| 状态 | 原 small_m | naive |
|---|---|---|
| producer：量化 + 发 token 行 + 路由原子加，直到落地 | 7.8 | 6.9 |
| producer：发 done flag | 0.9 | 0.4 |
| 等 8 个 rank 的 done flag | 15.3 | 16.0 |
| 在 LDS 里建 plan | 0.8 | 1.4 |
| 其它入口开销 | 0.7 | 0.4 |
| **dispatch 小计** | **25.5** | **25.1** |
| GEMM1 单元 | 82.8 | 249.9 |
| GEMM1 循环开销 | 5.2 | 0.3 |
| 原：等 owner 的 plan 字；naive：GEMM1 → GEMM2 全网格 barrier | 4.2 | 87.3 |
| GEMM2 单元：等该 m-tile 的 GEMM1 输出（naive 没有这步等待，0.9 是两个相邻打点之间的开销） | 3.1 | 0.9 |
| GEMM2 单元 | 33.6 | 133.2 |
| GEMM2 循环开销 | 7.0 | 1.3 |
| **GEMM 小计** | **135.9** | **472.9** |
| 等自己的写回落地 + 取 combine 票 | 1.1 | 1.8 |
| reducer：等 8 个 rank 的完成 flag | 6.6 | 7.2 |
| reducer：top-k 行求和 + 写输出 | 1.5 | 1.1 |
| workgroup 已做完，kernel 还没结束 | 14.8 | 22.0 |
| **合计** | **185.5** | **530.3** |

producer 两行是摊到全部 512 个 workgroup 的平均值，224 个 producer 各自的实际用时约为表中数值的 512/224 倍。

## 6. 几个观察

- **dispatch 的写法对时间影响很大。** 第一版每个 lane 量化一个 32 元素块，同一条 store 指令里各 lane 写的 16 字节之间隔着 16 字节，scale 也是逐字节写到远端，plan 要到 56.3 µs 才建好。改成原 kernel 的布局后降到 25 µs 左右，量化结果和第一版逐位相同。新布局是：
  - 每 1024 个元素一段，lane l 管其中 16 个元素，相邻两个 lane 共用一个 scale；
  - 4 个 scale 用 lane shuffle 拼成一个 4 字节的字再发。
- **GEMM 慢是单元本身慢。** GEMM1 每个单元 naive 约 148 µs，原 kernel 约 49 µs；GEMM2 每个单元约 71 µs，原 kernel 约 18 µs。naive 的 K 循环每一步先等 A 搬进 LDS，再等权重读进寄存器，两次访存都没有和计算重叠。
- **静态轮转加全网格 barrier 又浪费约 87 µs。** 864 个 GEMM1 单元分给 512 个 workgroup，352 个做 2 个，160 个只做 1 个；只做 1 个的要在 barrier 上等其它 workgroup。原 kernel 的 GEMM2 能在这段时间里提前开始。
- **combine 尾段跟着 GEMM 的速度变。** reducer 要等最慢的那个 rank 写完。单元越慢、耗时波动越大，各 rank 的 GEMM 结束时间就差得越多。之前一版 GEMM 单元快约 5–15%，尾段是 10.5 µs。
- **GEMM 的权重读取量与原 kernel 相同。** 单元划分一致，以后给 `gemm()` 加流水时可以逐项对比单元耗时。

## 7. 读代码时要知道的几点

- **MFMA 布局**（`check_mfma_layout.py` 已验证）：指令是 `v_mfma_scale_f32_16x16x128_f8f6f4`，记 g = lane // 16。
  - FP8 操作数：lane l 提供第 l%16 行的 K 字节 [16g, +16) 和 [64+16g, +16)，不是连续的 32 字节。
  - FP4 操作数：lane l 提供第 l%16 行的字节 [16g, +16)。
  - scale：第 g 个 32 元素块的 E8M0。
  - naive 把权重放 A、激活放 B，结果 lane l 的 4 个值是激活第 l%16 行、权重第 4g..4g+3 行。
- `bind_weights` 接收行主序权重，在绑定时按 small_m 的布局预排 W1、W2 和各自的 E8M0 scale。W1 按 gate/up 配对，W2 按相邻的 16 行块配对。W1、W1 scale 和 W2 都用 `sc0 nt`，W2 scale 保持默认缓存策略。
- **跨 rank 地址**：所有对称张量都用 mori 对称堆分配，每个 rank 上的偏移相同，所以 peer 地址 = 本地地址 + `peer_delta[peer]`。构造时对每个张量都断言过这一点。
- 生产和取票计数随 launch 累加。拿到最后一张 combine 票的工作组清零所有 XCD 队列头、本次用过的路由计数区和所有已用 M tile 的完成计数。
- **FlyDSL 改写规则**：在运行时 `if` 里给 LDS 或 buffer 下标写值时，被写的对象必须是当前函数的局部变量。所以 `tile_rows` 把三张 LDS 表作为参数传进来，远端 scale 写之前也先把 buffer view 存进局部变量。
- **所有 workgroup 必须同时驻留**。工作组之间仍有自旋等待，grid 固定为 2 × CU 数。

## 8. 测量方法

| 数据 | 方法 |
|---|---|
| 端到端 | 仓库 `test_mega_moe_v2.py` 的 `_time_replays`：50 次调用录成一个 CUDA graph，replay 15 次取中位数，各 rank 取最大值（与对比文档里单 kernel 的口径相同） |
| kernel 内部 | FlyDSL `ktrace`，10 ns 精度；6 次调用的 graph，取第 2–6 次。分析用 `analyze_small_m_ktrace.py` 的同一套解析函数，两个 kernel 用同一套打点名 |
| 正确性 | 仓库的 fp32 参考 `_reference`，门限 relL2 < 0.08（routes 套件的默认值） |

本文 naive 的打点在 `/shared_nfs/cguo/megamoe/megamoe_naive/logs/ktrace_v3/`。原 kernel 的数据来自 `/shared_nfs/cguo/megamoe/bench_logs/v41_flash_ep8_ktrace/run1` 和 `run2`，即对比文档第 5 节的那两次运行。

## 9. 复现

容器同对比文档第 8 节（`cguo_megamoe_bench`，最新 vllm ROCm 镜像，仓库用 `pip install -e` 安装）。以下命令都在容器内仓库的 `cguo/` 目录下执行。

正确性和端到端计时：

```bash
torchrun --nproc-per-node 8 test_naive_mega_moe.py --tokens 224
torchrun --nproc-per-node 8 test_naive_mega_moe.py --tokens 1,7,64,100,256
```

kernel 内部打点和对比：

```bash
FLYDSL_KTRACE_ENABLE=1 FLYDSL_KTRACE_BUFFER_BYTES=1073741824 \
NAIVE_KTRACE_OUT=/shared_nfs/cguo/megamoe/megamoe_naive/logs/ktrace_v3 \
  torchrun --nproc-per-node 8 test_naive_mega_moe.py --tokens 224 --ktrace
python3 analyze_naive_ktrace.py /shared_nfs/cguo/megamoe/megamoe_naive/logs/ktrace_v3
```

MFMA 布局检查（单卡）：

```bash
python3 check_mfma_layout.py
```
