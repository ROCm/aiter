# NVIDIA DeepGEMM 与 MI355X cguo 的 MegaMoE 实现对比

两边都把专家并行（EP）的 dispatch、GEMM1、SwiGLU、GEMM2 和 combine 放进一个常驻 kernel。对于 DeepSeek-V4.1-Flash、EP8、每 rank 224 个 token 的配置，**两边每个 M tile 都有 18 个 GEMM1 任务和 20 个 GEMM2 任务**。差别主要在数据何时可用、哪个任务能先执行。

- **通信量取决于 token 的复用方式**。cguo 由源 rank 主动推送，同一 token 在同一目标 rank 上只写一份。DeepGEMM 由专家所在 rank 按路由拉取，排成连续的专家输入，收齐一个 M block 就可以开始计算。
- **GEMM2 等待的数据范围不同**。cguo 在同一 XCD 内交接中间激活，GEMM2 读数据前等齐整个 M tile。DeepGEMM 交替调度两段 GEMM，按 GEMM2 当前要读的 K block 检查就绪状态。
- **路由权重的乘法位置会影响舍入**。DeepGEMM 在中间激活量化前乘路由权重，cguo 在 GEMM2 后乘。即使路由、输入和权重完全相同，MXFP8 舍入也可能产生不同输出。

第 1–9 节基于 2026-12-28 的源码，对比 SM100 和 MI355X 的 EP8、A8W4 路径。第 10 节结合 `cguo/gfx1250` 的 EP4、A4W4 历史实验，分析如何让 18 个 N tile 并行复用一次跨卡拉取。通信量按激活和 scale 的逻辑字节数估算，未做跨平台性能实测。

## 1. 版本、入口与对比范围

| 项目 | NVIDIA | AMD |
|---|---|---|
| 代码 | vLLM `8cd4b9d1`，随仓库构建的 DeepGEMM `6ac329be` | `cguo/mega355` 分支，`9993222a3` 加工作区改动 |
| 硬件与实现 | Blackwell SM100，CUDA C++、CuTe、PTX | MI355X gfx950，FlyDSL、ROCDL |
| 对比路径 | `deep_gemm_mega_moe`，SM100 的 `fp8_fp4_mega_moe_inference` | `NaiveMegaMoE.forward`，多卡 EP 路径 |
| 形状 | D = 5120，I = 2304，384 个路由专家，top-6 | 相同，EP8 每 rank 48 个专家 |
| 量化 | MXFP8 激活 × MXFP4 权重，每 32 个元素一个 E8M0 scale | 相同 |
| 比较边界 | 已有 top-k 结果，计算 routed experts | 相同，每 rank 224 个 token，容量 `mtpr=256` |

**vLLM 调用链**。V4.1 的 MoE 继承 V4 的 NVIDIA 实现。选择原生 `deep_gemm_mega_moe` 后，模型先计算 top-k，再调用 `DeepGemmMegaMoEExperts.forward`。普通路径用 Triton 量化输入并把路由写入对称缓冲区，随后调用 DeepGEMM。安装了外部 `deep_gemm` 时 vLLM 优先导入外部包，本文按 CMake 固定的版本追踪。[V4.1 入口](https://github.com/vllm-project/vllm/blob/8cd4b9d1f3ca63b9f33278d9d1c36b20ec389d2e/vllm/models/deepseek_v41/nvidia/model.py#L137-L164) · [路由](https://github.com/vllm-project/vllm/blob/8cd4b9d1f3ca63b9f33278d9d1c36b20ec389d2e/vllm/models/deepseek_v4/nvidia/model.py#L469-L529) · [专家调用](https://github.com/vllm-project/vllm/blob/8cd4b9d1f3ca63b9f33278d9d1c36b20ec389d2e/vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py#L1283-L1368) · [版本固定](https://github.com/vllm-project/vllm/blob/8cd4b9d1f3ca63b9f33278d9d1c36b20ec389d2e/cmake/external_projects/deepgemm.cmake#L30-L62) · [导入顺序](https://github.com/vllm-project/vllm/blob/8cd4b9d1f3ca63b9f33278d9d1c36b20ec389d2e/vllm/utils/deep_gemm.py#L265-L289) · [DeepGEMM 分支选择](https://github.com/vllm-project/DeepGEMM/blob/6ac329befe1ba5916911a7491f9ead8bf1e99041/deep_gemm/mega_moe/ext.py#L245-L274)

**cguo 调用链**。`NaiveMegaMoE` 是按 AITER `MegaMoEV2 small_m` 阶段划分重写的实现。`forward(x, wts, ids)` 直接接收 BF16 输入、FP32 路由权重和 INT32 专家 ID。工作区包含 W2 提前预取和路由计数向量化读取等改动。记录时两个文件的 Git blob 短哈希分别是 `naive_mega_moe.py@0132730d0` 和 `naive_gemm.py@b167667c2`。[封装入口](naive_mega_moe.py#L648-L724) · [多卡测试](test_naive_mega_moe.py#L77-L118) · [模型配置](../op_tests/multigpu_tests/test_mega_moe_v2.py#L158-L164) · [与 AITER small_m 的关系](README.md#L42-L54)

vLLM 还支持按专家负载均衡（EPLB）映射物理专家，并在每个 EP rank 持有完整共享 MLP、形状和精度匹配时融合 shared expert。为了与 cguo 对齐，下文只统计 routed experts，假设没有冗余专家。[共享专家融合条件](https://github.com/vllm-project/vllm/blob/8cd4b9d1f3ca63b9f33278d9d1c36b20ec389d2e/vllm/models/deepseek_v4/nvidia/model.py#L377-L405) · [共享权重检查](https://github.com/vllm-project/vllm/blob/8cd4b9d1f3ca63b9f33278d9d1c36b20ec389d2e/vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py#L489-L535) · [EPLB 映射](https://github.com/vllm-project/vllm/blob/8cd4b9d1f3ca63b9f33278d9d1c36b20ec389d2e/vllm/model_executor/layers/fused_moe/prepare_megamoe.py#L110-L149)

## 2. 从输入到输出

| 阶段 | NVIDIA DeepGEMM | cguo |
|---|---|---|
| 输入准备 | 独立 Triton kernel 写入 MXFP8、scale、INT64 ID 和 FP32 权重 | producer 在 dispatch 内量化输入 |
| 对称内存 | PyTorch Symmetric Memory，NVLink P2P | MoRI SHMEM，按 `peer_delta` 计算 xGMI P2P 地址 |
| Dispatch | 先发布计数和索引，再按路由拉取数据 | 主动推送路由和按目标 rank 去重的 token |
| GEMM1 输入 | 按专家排列的连续 ring buffer | 通过 LDS 中的 `a_rows` 间接读取 token 行 |
| 中间激活 A2 | MXFP8 数据和 scale 按环形槽位复用 | 按最大 M tile 数预留完整 A2 和 scale |
| GEMM2 写回 | BF16 写回源 rank，按 `[topk, token, D]` 排列 | BF16 写回源 rank，按 `[token, topk, D]` 排列 |
| Combine | 每个 token 等待所选专家所在的 rank | reducer 等齐所有 rank 的完成 flag |
| 最终输出 | FP32 累加后转 BF16 | FP32 累加后转 BF16 |

下面沿一条路由追踪计算过程，箭头表示数据依赖。

```text
DeepGEMM SM100
  BF16 + top-k → Triton 量化及准备输入
    ↓ 进入 MegaMoE kernel
  发布计数和索引 → 按路由拉取 → M block 就绪 → GEMM1
    ↓ 等待当前 K block 所需的 A2 列
  GEMM2 → BF16 远端写回 → 按 token 等相关 rank → combine

cguo MI355X
  BF16 + top-k
    ↓ 进入 MegaMoE kernel
  量化并推送 → 等齐 dispatch flag → LDS 建表 → GEMM1
    ↓ 等待当前 M tile 的全部 A2 列
  GEMM2 → BF16 远端写回 → 取票 → 等齐各 rank 的 flag → combine
```

[DeepGEMM 对称内存](https://github.com/vllm-project/DeepGEMM/blob/6ac329befe1ba5916911a7491f9ead8bf1e99041/deep_gemm/mega_moe/symmetric_buffer.py#L34-L45) · [DeepGEMM 缓冲区布局](https://github.com/vllm-project/DeepGEMM/blob/6ac329befe1ba5916911a7491f9ead8bf1e99041/deep_gemm/include/deep_gemm/layout/mega_moe_inference.cuh#L392-L455) · [cguo kernel 入口](naive_mega_moe.py#L611-L625) · [cguo 内存分配](naive_mega_moe.py#L661-L692)

## 3. Dispatch 如何按路由拉取或按目标 rank 推送

### DeepGEMM 的 Pull

1. 源 rank 在 CTA 内统计各专家的路由数，再合并各 SM 的计数。最后完成统计的 SM 把总数发布到专家所在 rank。
2. 源 rank 写出每条路由的 `token_topk_idx`。目标 rank 收齐计数后计算专家布局，并在读取各个索引槽时等待该槽就绪。
3. 目标 rank 的 dispatch warp 拉取 token、scale 和路由权重，将数据排入本地专家 ring buffer。一个 M block 的有效行全部到达后，发布就绪计数。
4. GEMM1 的激活加载 warp 只等待所需的 M block。其他 block 的数据仍可继续传输。

[计数和索引交换](https://github.com/vllm-project/DeepGEMM/blob/6ac329befe1ba5916911a7491f9ead8bf1e99041/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh#L394-L456) · [拉取与发布就绪计数](https://github.com/vllm-project/DeepGEMM/blob/6ac329befe1ba5916911a7491f9ead8bf1e99041/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh#L503-L619) · [GEMM1 等待条件](https://github.com/vllm-project/DeepGEMM/blob/6ac329befe1ba5916911a7491f9ead8bf1e99041/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh#L838-L849)

### cguo 的 Push

1. Producer WG 的 wave 0 为每条有效路由领取固定槽位，更新远端 `counts[half, expert, src_rank]`，写入 `srcmap` 与 `route_w`。
2. 每个 token 量化一次。若 top-k 中多个专家位于同一个 rank，该 rank 只接收一份 token 和 scale。
3. 最后一个 producer 在远端写入完成后发布 dispatch flag。各 WG 等齐所有源 rank 的 flag，在 LDS 中构建专家行数、来源偏移和 M tile 前缀和。
4. GEMM1 使用行表 gather 激活。同一个 rank 内的多个专家可以引用同一行。

[发送和去重](naive_mega_moe.py#L268-L348) · [建立 plan](naive_mega_moe.py#L358-L403) · [行表映射](naive_mega_moe.py#L231-L266)

### EP8、top-6 下的数据量

假设源 rank 为 0，一个 token 选择了下面 6 个专家。

| 专家 ID | 15 | 23 | 56 | 60 | 97 | 155 |
|---|---:|---:|---:|---:|---:|---:|
| 目标 rank | 0 | 0 | 1 | 1 | 2 | 3 |

DeepGEMM 按路由拉取，共 6 行，其中 4 行跨卡。cguo 对目标 rank 去重，共 4 行，其中 3 行跨卡。两边都要保留 6 条独立路由，GEMM2 也都要返回 6 份专家结果。

按本地测试的均匀随机路由，从 384 个专家中不放回地抽取 6 个。任一 rank 拥有 48 个专家，被选中至少一次的概率为 `p = 1 − C(336, 6) / C(384, 6)`。一行输入含 5120 字节 MXFP8 和 160 字节 scale，共 5280 字节。[测试输入生成](../op_tests/multigpu_tests/test_mega_moe_v2.py#L325-L356)

| 每个 token 的期望值 | DeepGEMM | cguo |
|---|---:|---:|
| 逻辑输入行数，含本地 | 6 | 8p ≈ 4.43 |
| 跨卡输入行数 | 6 × 7/8 = 5.25 | 7p ≈ 3.88 |
| 跨卡激活和 scale | 27.07 KiB | 19.99 KiB |

在这个分布下，**按目标 rank 去重可减少约 26.2% 的跨卡输入激活和 scale 字节数**。估算范围只覆盖 dispatch 的输入数据。路由元数据、原子操作、缓存、链路开销和 BF16 回传都会影响实测时间。两种方案的取舍在于重复传输的开销和后续 GEMM 读取连续数据的收益。

## 4. 线程分工和 GEMM 流水

### NVIDIA 的 warp 分工

SM100 使用每 SM 一个 CTA、两个 CTA 一个 cluster。每个 CTA 有 512 个线程，共 16 个 warp。不同 warp 通过 mbarrier、TMA 和 TMEM 流水协作。

| Warp | 职责 |
|---|---|
| 0–3 | 统计路由、交换索引和拉取 token |
| 4 | TMA 加载激活与激活 scale，并检查输入依赖 |
| 5 | TMA 加载权重与权重 scale |
| 6 | 由 leader CTA 发射 2-CTA 的 tcgen05 MMA |
| 7 | 由 leader CTA 领取任务并向 cluster 发布 |
| 8–15 | Epilogue、激活、量化、远端写回与 combine |

[启动参数](https://github.com/vllm-project/DeepGEMM/blob/6ac329befe1ba5916911a7491f9ead8bf1e99041/csrc/jit_kernels/impls/sm100_fp8_fp4_mega_moe_inference.hpp#L241-L249) · [线程数配置](https://github.com/vllm-project/DeepGEMM/blob/6ac329befe1ba5916911a7491f9ead8bf1e99041/csrc/jit_kernels/heuristics/mega_moe_inference.hpp#L205-L248) · [各 warp 的代码](https://github.com/vllm-project/DeepGEMM/blob/6ac329befe1ba5916911a7491f9ead8bf1e99041/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh#L812-L1088)

### cguo 的 wave 内预取和计算交错

MI355X 上每 CU 常驻两个 WG，每个 WG 有 4 个 64 线程的 wave。默认 512 个 WG 中有 224 个 producer，最后 256 张票对应的 WG 参与归约。一个 WG 可以先后承担多种职责。

- Dispatch 时 producer 的 wave 0 发送数据。Plan 阶段 wave 0 建表，wave 1 缓存写回地址。
- 两段 GEMM 都由 4 个 wave 进行加载和计算。A 通过 DMA 进入三级 LDS 环形缓冲，A scale 在序言中一次性装入 LDS。
- W 进入 VGPR，加载与 `v_mfma_scale_f32_16x16x128_f8f6f4` 交错。GEMM1 提前加载一个 128-K step 的 W，GEMM2 提前两个。
- 当前工作区的 GEMM2 在等待 A2 之前已经发起首个 K tile 的两步 W2 加载。依赖 A2 的行表读取、scale 读取和 DMA 放在等待之后。

[常驻和 LDS 约束](naive_mega_moe.py#L151-L175) · [MFMA 与预取配置](naive_gemm.py#L71-L118) · [GEMM2 序言和 K 循环](naive_gemm.py#L242-L286)

## 5. 分块与任务数

每个专家平均收到 `224 × 8 × 6 / 384 = 28` 行。DeepGEMM 根据各 rank 平均 token 数选择逻辑 BLOCK_M，候选值为 16、32、64、128、192、240。本例期望值 28 大于阈值 24，考虑一倍标准差后为 `28 + √28 ≈ 33.29`，选用 BLOCK_M = 64。cguo 固定使用 64 行逻辑步长。[DeepGEMM 分块规则](https://github.com/vllm-project/DeepGEMM/blob/6ac329befe1ba5916911a7491f9ead8bf1e99041/csrc/jit_kernels/heuristics/mega_moe_inference.hpp#L92-L127) · [vLLM 平均 token 数](https://github.com/vllm-project/vllm/blob/8cd4b9d1f3ca63b9f33278d9d1c36b20ec389d2e/vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py#L1287-L1298) · [cguo 参数](naive_mega_moe.py#L73-L76)

| 参数 | DeepGEMM | cguo |
|---|---:|---:|
| 调度单元 | 一对 CTA | 一个 WG |
| 逻辑 M tile | 64 | 64 |
| 实际计算高度 | 有效行数向上对齐到 16 | 有效行数 ≤ 32 用 BM32，否则 BM64 |
| K tile | 128 | 256，包含两个 128-K MFMA step |
| GEMM1 每个任务的原始输出列 | 2 × 128 | 256 |
| SwiGLU 后每个任务的 A2 列 | 128 | 128 |
| GEMM2 每个任务的输出列 | 2 × 128 | 256 |
| 每个 M tile 的 GEMM1 任务 | 2304 / 128 = 18 | 18 |
| 每个 M tile 的 GEMM2 任务 | 5120 / 256 = 20 | 20 |

**当每个本地专家恰好占一个 M tile 时**，两边每 rank 都有 `48 × 18 = 864` 个 GEMM1 任务和 `48 × 20 = 960` 个 GEMM2 任务。路由偏斜时，空专家和超过 64 行的专家都会改变任务总数。相同任务数也不能直接换算成相同的硬件执行时间。

| 单个 tile 有效行数 | DeepGEMM MMA 行数 | cguo MFMA 行数 |
|---:|---:|---:|
| 1–16 | 16 | 32 |
| 17–32 | 32 | 32 |
| 33–48 | 48 | 64 |
| 49–64 | 64 | 64 |

同一专家超过 64 行时，DeepGEMM 按 16 行对齐的步长切分，cguo 把行轮流分配给各 tile。例如 65 行时，DeepGEMM 分成 48 和 17 行，实际计算 48 和 32 行。cguo 分成 33 和 32 行，实际计算 64 和 32 行。[DeepGEMM 步长](https://github.com/vllm-project/DeepGEMM/blob/6ac329befe1ba5916911a7491f9ead8bf1e99041/deep_gemm/include/deep_gemm/scheduler/mega_moe/inference.cuh#L305-L322) · [实际 MMA 高度](https://github.com/vllm-project/DeepGEMM/blob/6ac329befe1ba5916911a7491f9ead8bf1e99041/deep_gemm/include/deep_gemm/scheduler/mega_moe/inference.cuh#L129-L138) · [cguo 行分配](naive_mega_moe.py#L239-L245)

## 6. 两段 GEMM 如何重叠

### 任务领取顺序

**cguo 按完整 M tile 分配给各 XCD**。48 个 M tile 均分到 8 个 XCD 时，每个 XCD 负责 6 个。队列编号 0–107 对应 108 个 GEMM1 任务，108–227 对应 120 个 GEMM2 任务。WG 通过原子加动态领取，领完 GEMM1 任务就能领取 GEMM2。此时其他 WG 仍可能在计算 GEMM1。同一个 M tile 的两段计算使用同一 XCD 的共享 L2。[队列领取](naive_mega_moe.py#L350-L356) · [任务编号](naive_mega_moe.py#L476-L500)

**DeepGEMM 为两段 GEMM 维护独立的任务计数器**。调度器先发出若干波 GEMM1 任务，之后交替领取 GEMM2 和 GEMM1。发布 GEMM2 任务前，调度器确认对应 M block 所需的 GEMM1 任务都已被领取。支持多个 locality domain 时按 N 方向划分任务，任务量足够大且本地队列耗尽时允许跨域领取。[预热波数](https://github.com/vllm-project/DeepGEMM/blob/6ac329befe1ba5916911a7491f9ead8bf1e99041/deep_gemm/include/deep_gemm/scheduler/mega_moe/inference.cuh#L17-L47) · [任务队列和调度](https://github.com/vllm-project/DeepGEMM/blob/6ac329befe1ba5916911a7491f9ead8bf1e99041/deep_gemm/include/deep_gemm/scheduler/mega_moe/inference.cuh#L371-L435)

### A2 何时可以读取

A2 是 GEMM1 经 SwiGLU 和 MXFP8 量化后的结果，也是 GEMM2 的输入。**领取 GEMM2 任务和读到 A2 是两个不同的时间点。**

| | DeepGEMM | cguo |
|---|---|---|
| 生产者通知 | 每个 GEMM1 CTA 写完 64 列 A2 后翻转一个 bit | 每个 GEMM1 WG 写完 128 列 A2 后将计数加一 |
| 每 M tile 的状态 | 64 位 mask，本例使用 36 位 | 一个完成计数，本例目标值为 18 |
| 消费者等待 | 每读一个 128 列 K block，检查对应两个 bit | 读取 A2 前等齐 18 份结果，失效 L1 后同步 WG |
| 可重叠范围 | 同一 M tile 内，已完成的列可先消费 | 不同 M tile 的 GEMM1 和 GEMM2 可重叠，W2 可先预取 |

```text
DeepGEMM，同一个 M block
  GEMM1 CTA     [0][1]  [2][3]  [4][5]  ...  [34][35]
                   ↓       ↓       ↓             ↓
  GEMM2 读 A2    K0      K1      K2     ...     K17

cguo，同一个 M tile
  GEMM1 WG      [0] [1] [2] [3] ... [16] [17]
                     全部写完，计数达到 18 ↓
  GEMM2 读 A2                            K0 → K1 → ... → K8
```

DeepGEMM 的 mask 随 ring buffer 的复用代次改变预期值。cguo 在本轮最后一张 combine 票处清理用过的 M tile 计数。cguo 的全网格 GEMM 间 barrier 只用于单卡隔离测试。[DeepGEMM 依赖状态](https://github.com/vllm-project/DeepGEMM/blob/6ac329befe1ba5916911a7491f9ead8bf1e99041/deep_gemm/include/deep_gemm/scheduler/mega_moe/inference.cuh#L148-L178) · [K 循环等待](https://github.com/vllm-project/DeepGEMM/blob/6ac329befe1ba5916911a7491f9ead8bf1e99041/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh#L851-L856) · [cguo 发布和重置](naive_mega_moe.py#L519-L581) · [cguo 消费端](naive_gemm.py#L248-L268)

## 7. 路由权重和舍入顺序带来的数值差异

以一条路由为例，设 `w` 是路由权重，`g` 和 `u` 是 GEMM1 的 gate、up 累加值，`S` 是带 clamp 的 SwiGLU，`Q` 表示 MXFP8 量化后按对应 scale 解释的数值。两边都将 gate 限制在上界以内，将 up 限制在正负上界之间。当前测试上界为 10。

```text
DeepGEMM   A2 = Q(w × S(BF16(g), BF16(u)))
            y = BF16(A2 @ W2ᵀ)

cguo       A2 = Q(S(g, u))
            y = BF16(w × (A2 @ W2ᵀ))
```

在精确算术下，标量权重可以移过线性变换。使用 MXFP8 后，`Q(w × A)` 与 `w × Q(A)` 一般不相等。DeepGEMM 还在激活前将 gate 和 up 舍入到 BF16，cguo 对 FP32 累加值直接计算激活。比较两边数值时，应区分这两个舍入点。当前 cguo 的 PyTorch 参考采用 GEMM2 后加权的顺序。[DeepGEMM 激活与量化](https://github.com/vllm-project/DeepGEMM/blob/6ac329befe1ba5916911a7491f9ead8bf1e99041/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh#L1206-L1310) · [cguo 激活和加权](naive_mega_moe.py#L405-L446) · [PyTorch 参考](../op_tests/multigpu_tests/test_mega_moe_v2.py#L683-L721)

## 8. Combine 归约需要等哪些 rank

两边都在 GEMM2 的 epilogue 将每条路由的 BF16 结果写回源 rank。源 rank 按 token 汇总有效的 top-k 行，用 FP32 累加并输出 BF16。

- **DeepGEMM** 在本 rank 的 epilogue 完成 grid sync 后通知各 rank。归约某个 token 时，warp 根据 top-k ID 只等待相关专家所在 rank 的完成信号，再用两级 TMA 缓冲预取和累加。工作区清理可以与归约重叠，清理结束仍有跨 rank 同步。[归约与预取](https://github.com/vllm-project/DeepGEMM/blob/6ac329befe1ba5916911a7491f9ead8bf1e99041/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh#L1537-L1630) · [工作区清理](https://github.com/vllm-project/DeepGEMM/blob/6ac329befe1ba5916911a7491f9ead8bf1e99041/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh#L735-L811)
- **cguo** 在每个 WG 完成远端写回后取票。最后一张票负责通知所有 rank 并复位计数器，最后 256 张票对应的 WG 等齐所有 rank 的 flag，再求和写出。[取票和归约](naive_mega_moe.py#L547-L604)

例如一个 token 只涉及 rank 0、2、5，DeepGEMM 的归约 warp 收到这三个 rank 的信号就能处理该 token。cguo 的 reducer 还要等待其余五个 rank。局部等待对整体尾延迟的影响取决于路由分布、最慢 rank 的完成时间和最终同步。

## 9. 对 cguo 的可验证优化方向

优先验证前两项。细化 A2 依赖能让已领取的 GEMM2 更早读取输入，改变任务调度顺序则能让它更早被领取。两者可以分别测量，再组合验证。

| 方向 | 对当前代码的具体改动 | 重点观察 |
|---|---|---|
| 按 K tile 发布 A2 就绪 | 每 M tile 用 18 个 bit，GEMM2 的第 `k` 个 256-K tile 等待 bit `2k` 和 `2k+1` | 首次 A2 读取、等待时间、额外轮询开销 |
| 每 XCD 内交替调度 | 两套任务计数器，先预热 GEMM1，再交替领取两段任务 | GEMM2 首次启动时间、最后一个 WG 完成时间 |
| 按 token 等待相关 rank | 根据有效路由生成等待集合 | 路由偏斜时的 combine 尾延迟和额外读开销 |
| 扩展有效 M 高度 | 评估 BM16、BM48 | 不同路由分布下节省的 MFMA 与寄存器、LDS 成本 |
| Dispatch 与 GEMM1 重叠 | 保留目标 rank 去重，改成按专家或 M tile 通知数据就绪 | 首个 GEMM1 开始时间、远端通知开销 |
| 复用 A2 环形槽位 | 根据同时活跃的 M tile 数限制容量 | 大 batch 的显存占用、槽位复用等待 |
| 分离加载和计算 wave | 尝试让专用 wave 负责数据搬运 | MFMA 利用率、同步开销和常驻 WG 数量 |

实现按 K tile 等待时，`issue_ascales()` 目前在序言一次读入整个 K 维的 scale，需同步调整为按已就绪的范围读取。调度器也要保证所需 GEMM1 任务已发出，避免所有常驻 WG 都在等待尚未执行的生产者。若引入跨 XCD 领取，还要处理当前同 XCD 共享 L2 交接所依赖的内存可见性。[预取和等待](naive_gemm.py#L248-L278) · [本地 GEMM 重叠实验](gemm_overlap_optimization.md)

验证时可复用 [多卡测试](test_naive_mega_moe.py#L77-L140) 和 [ktrace 分析脚本](analyze_naive_ktrace.py)。对比两端耗时时，统一从 BF16 输入和已有 top-k 开始，计入 vLLM 的输入准备，分别记录 routed experts 和共享专家的开销。表中各项均为待验证的优化假设。

## 10. gfx1250 能否只跨卡拉取一次，同时并行计算 18 个 N tile？

**可以。把搬运任务按路由行分配，把计算任务按 `(m_tile, n_tile)` 分配。** 接收端的 producer 将每条远端路由的激活和 scale 拉到本卡全局内存一次。一个 M tile 就绪后，18 个 WG 都能读取这份本地输入，独立计算各自的 N tile。它们之间没有串行依赖，实际同时驻留的 WG 数由资源和调度决定。

本节采用 `cguo/gfx1250` 分支 `3870416c3` 的历史配置。DeepSeek-V4.1-Flash 使用 EP4、每 rank 256 个 token、A4W4，每卡 96 个路由专家和 1 个本地共享专家。GEMM1 的 tile 为 `32 × 256 × 256`，每个 M tile 有 `2 × 2304 / 256 = 18` 个 N tile。这里的 FP4 行大小和流量估算只适用于该配置。[历史测试配置](https://github.com/ROCm/aiter/blob/3870416c3fd7bc80026963bb14472b824f95a95e/cguo/MEGAMOE_GFX1250.md#L113-L121)

### 10.1 之前的 Pull 为什么慢

第 3 步的 Direct Pull 实验让 GEMM1 的每个 WG 通过 `a_rows` 定位远端 A。每个 lane 同步读取数据到 VGPR，再写入本 WG 的 LDS。每个 K tile 都要等待跨卡读取，18 个 N tile 的 WG 各自重复这一过程。历史记录中 GEMM1 从约 80 µs 增至约 240 µs，整层耗时为 412.7 µs。同期按目标 rank 去重的 Push 为 229.2 µs/层。两版的 combine 也有变化，整层时间差包含多项改动。[Direct Pull 实验记录](https://github.com/ROCm/aiter/blob/3870416c3fd7bc80026963bb14472b824f95a95e/cguo/MEGAMOE_GFX1250.md#L633-L642) · [第 3 步 Push 数据](https://github.com/ROCm/aiter/blob/3870416c3fd7bc80026963bb14472b824f95a95e/cguo/MEGAMOE_GFX1250.md#L29-L35)

| 数据暂存位置 | 每条远端路由的激活跨卡读取次数 | 18 个 N tile 如何计算 |
|---|---:|---|
| 每个计算 WG 直接拉到自己的 LDS | 18 | 18 个 WG 并行，各自承担跨卡读取 |
| 单个 WG 把完整的 A 暂存在自己的 LDS | 1 | 同一个 WG 依次处理多个 N tile，或同时保留多份累加结果 |
| 独立 producer 拉到本卡全局内存 | 1 | 18 个计算 WG 并行，从同一份本地 A 加载到各自的 LDS |

若只靠一个 WG 的 LDS 复用，BM32 的完整 A 和 scale 就需要 `32 × 2720 B = 85 KiB`，还需容纳 B 的流水缓冲。若逐 K tile 拉取并同时更新 18 个 N tile，则需要保留多份累加结果，增加 VGPR 压力。将 A 写入本卡全局内存后，跨 WG 复用由共享地址和就绪信号保证。L2 命中率决定本地读的开销。

### 10.2 DeepGEMM 如何让多个计算任务复用一次 Pull

SM100 每个 CTA 的 4 个 dispatch warp 在全卡范围内按行分工。每个 warp 从 `sm_idx × 4 + warp_idx` 开始，步长为 `num_sms × 4`。搬运任务编号里没有 `n_tile`。它们通过 TMA 拉取远端激活，经 shared memory 写入本卡 `l1_token_buffer`，再更新 M block 的就绪计数。GEMM1 的 18 个 CTA pair 随后各自从本卡加载 A。[行分工](https://github.com/vllm-project/DeepGEMM/blob/6ac329befe1ba5916911a7491f9ead8bf1e99041/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh#L611-L646) · [远端读和本地写](https://github.com/vllm-project/DeepGEMM/blob/6ac329befe1ba5916911a7491f9ead8bf1e99041/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh#L498-L523) · [GEMM1 本地加载](https://github.com/vllm-project/DeepGEMM/blob/6ac329befe1ba5916911a7491f9ead8bf1e99041/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh#L816-L882)

```text
gfx1250 旧 Direct Pull
  远端 A ─┬─ xGMI → WG 0  的 LDS → N0
          ├─ xGMI → WG 1  的 LDS → N1
          └─ ...  → WG 17 的 LDS → N17

gfx1250 候选方案，按 DeepGEMM 的方式暂存
  远端 A → xGMI → 接收端 producer → 本卡 A / A_scale
    M tile 就绪后
    本卡 A ─┬─ 本地读 → WG 0  的 LDS → N0
            ├─ 本地读 → WG 1  的 LDS → N1
            └─ ...    → WG 17 的 LDS → N17
```

这里的“一次”按 `(源 rank, token, 专家)` 计数。同一个 token 命中目标 rank 上两个不同专家时，按路由拉取仍会搬两份。按目标 rank 去重还需要让两个专家引用同一行，或在接收端做本地复制。

### 10.3 用同一批路由估算跨卡数据量

历史记录中，rank 0 有 1346 条远端路由。每行包括 `5120 / 2 = 2560 B` 的 MXFP4 激活和 `5120 / 32 = 160 B` 的 E8M0 scale。下面用十进制 MB 统计一层的输入激活与 scale，省略元数据、同步信号和 GEMM2 回传。

| 方案 | 计算口径 | 跨卡数据量 |
|---|---|---:|
| 第 3 步 Direct Pull | 1346 × 18 × 2720 B | 65.90 MB |
| 接收端 producer Pull，写入本地 A | 1346 × 2720 B | 3.66 MB |
| 第 4.4 步按路由 Push，代入相同路由数 | 1346 × 2720 B | 3.66 MB |
| 第 3 步按目标 rank 去重的 Push | 历史记录按约 256 × 2.5 行估算 | 约 1.7 MB |

**相对旧 Direct Pull，先暂存到本卡可减少约 94.4% 的逻辑跨卡读取量。与第 4.4 步的 Push 相比，两者传输的激活字节数相同。** 旧实验中约 40 倍的差距同时包含 18 次重复读取和按目标 rank 去重两项因素。新方案能否加速取决于远端读延迟、并发请求数量，以及接收端能否优先备齐即将计算的 tile。[历史流量口径](https://github.com/ROCm/aiter/blob/3870416c3fd7bc80026963bb14472b824f95a95e/cguo/MEGAMOE_GFX1250.md#L639-L642) · [按路由发送和按 rank 去重的区别](https://github.com/ROCm/aiter/blob/3870416c3fd7bc80026963bb14472b824f95a95e/cguo/README.md#L670-L674)

### 10.4 基于 gfx1250 第 4.4 步的对照实验

第 4.4 步的 `plan` 已经交换各专家的路由数，生成行偏移、`pieces` 和 `src_mask`。GEMM1 的前 64 个 WG 执行发送，其余计算 WG 预取 W1，等待所需来源的 tile flag 后读取本地 A。这套 consumer 可以同时用于 Push 和 Pull。[Plan 的布局](https://github.com/ROCm/aiter/blob/3870416c3fd7bc80026963bb14472b824f95a95e/cguo/naive_moe_plan.py#L2-L49) · [Producer 数量与调度](https://github.com/ROCm/aiter/blob/3870416c3fd7bc80026963bb14472b824f95a95e/cguo/README.md#L862-L879) · [GEMM1 的等待逻辑](https://github.com/ROCm/aiter/blob/3870416c3fd7bc80026963bb14472b824f95a95e/cguo/naive_grouped_gemm_mxfp4.py#L508-L525)

| 环节 | 第 4.4 步 Push 基线 | 候选 Pull |
|---|---|---|
| 输入 | 源 rank 本地分配 `_x` 和 `_x_scale` | 放到 peer 可读的对称内存，量化完成后发布本轮就绪信号 |
| Plan | 发送端计算每条路由的目标行 | 交换源 token 索引、top-k 槽位和路由权重，接收端按 GEMM1 需要的顺序组织拉取任务 |
| Producer | 本地 TDM gather，远端写入 A 和 scale | 尝试用 TDM 读取远端行，经 LDS 写入本地 A 和 scale |
| 就绪通知 | 源 rank 写远端 `flags[tile, src]` | 接收端确认对应来源的 A、scale 和 `row_map` 写入可见后，在本卡发布同一 flag |
| 计算和回传 | 本地 GEMM1，GEMM2 直接写回，源 rank 归约 | 沿用相同的计算布局、N 方向并行度和回传路径 |

计数到齐只能确定要搬多少行。由于 plan 和输入量化由不同 WG 并行执行，Pull 还需确认对应的源索引及量化结果已经可读，并保证对端读完前源缓冲区不会被下一轮覆盖。gfx1250 的 `combine_pull` 有 TDM 读取远端行的实验记录，可参考其读路径。[输入分配](https://github.com/ROCm/aiter/blob/3870416c3fd7bc80026963bb14472b824f95a95e/cguo/naive_mega_moe.py#L275-L300) · [调用顺序](https://github.com/ROCm/aiter/blob/3870416c3fd7bc80026963bb14472b824f95a95e/cguo/naive_mega_moe.py#L347-L366) · [远端 TDM 读取实验](https://github.com/ROCm/aiter/blob/3870416c3fd7bc80026963bb14472b824f95a95e/cguo/NAIVE_COMBINE_PLAN.md#L386-L404)

1. **先比较数据方向。** 两版都用 64 个 producer WG、`group_m=8`、相同的 GEMM 分块和预取。使用相同输入、路由和权重，检查每条路由的 A、scale、回传位置和最终输出，并验证连续调用的 flag 复位或代次切换。
2. **再比较调度顺序。** Push 需要多个源 rank 协调发送顺序。Pull 允许接收端优先请求下一个 M tile 缺少的行。分别用均匀和偏斜路由，记录首个 tile 就绪时间、GEMM1 等待 flag 的时长和最后一个 tile 到齐的时间。
3. **最后调节读并发。** 扫描 32、64、96、128 个 producer WG 和不同的在途 TDM 请求数，观察能否覆盖远端读往返延迟。比较 plan、含 producer 的 GEMM1、最慢 rank 的整层耗时和实际链路流量。

以上是 gfx1250 的候选实验方案。3.66 MB 和 94.4% 来自路由计数推算，暂存式 Pull 相对第 4.4 步 Push 的性能仍待实测。
