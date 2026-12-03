# Cluster-owned one-stage MoE on gfx1250

This implementation fuses GEMM1, activation, MX requantization, and GEMM2 into
one kernel launch. One hardware cluster owns the complete dependency for one
`(expert, M tile)`. Routing/input quantization and final top-k gather/reduce
remain outside this launch. The intermediate payload and E8M0 scales still
pass through global memory.

本实现把 GEMM1、activation、MX 重新量化和 GEMM2 融合为一次 kernel launch。
一个硬件 cluster 拥有一个 `(expert, M tile)` 的完整依赖。路由、输入量化和
最终 top-k gather/reduce 仍在此次 launch 之外。中间 payload 和 E8M0 scales
仍通过 global memory 交换。

## Core scheduling rules / 核心调度原则

1. **Ownership is an M tile, not a group of N tiles.** With hidden dimension
   `H` and intermediate dimension `I`, the paired gate/up GEMM1 has `N=2I`,
   while GEMM2 has `N=H, K=I`. Each cluster computes *all* GEMM1 N tiles for its
   M tile before any of its GEMM2 tiles start.

   **调度所有权是 M tile，不是一组 N tiles。** hidden dimension 为 `H`、
   intermediate dimension 为 `I` 时，配对 gate/up 的 GEMM1 为 `N=2I`，
   GEMM2 为 `N=H, K=I`。每个 cluster 必须完成其 M tile 的全部 GEMM1 N tiles，
   才能开始该 M tile 的任何 GEMM2 tile。

2. **Clustering and multicast are independent.** The outer kernel declares
   `(C, 1, 1)` on both the kernel definition and launch, where `C` is 4 or 8.
   Its inlined GEMM bodies use logical `cluster_m=cluster_n=1` and explicit
   coordinates. This disables multicast while retaining hardware cluster
   scheduling and barriers. Do not pass `C` into the inner GEMM's `cluster_n`:
   that would enable multicast and reintroduce matched-load requirements.

   **Clustering 和 multicast 相互独立。** 外层 kernel 的定义和 launch 都声明
   `(C, 1, 1)`，其中 `C` 为 4 或 8。内联 GEMM 使用逻辑上的
   `cluster_m=cluster_n=1` 和显式 tile 坐标，关闭 multicast，同时保留硬件
   cluster 调度和 barrier。不要把 `C` 传给内层 GEMM 的 `cluster_n`，否则会
   启用 multicast，重新引入各 TG 必须匹配加载操作的约束。

3. **TG rank `r` owns N tiles `r, r+C, r+2C, ...` in each stage.** The stages
   may have different N tile counts and tile widths. A TG with no tile, or no
   final-round tile, skips compute but still participates in the stage barrier.
   No barrier is needed between individual N tiles: each TG manages its own
   LDS reuse. The ordinary TG barrier inside each GEMM body remains necessary.

   **TG rank `r` 在每个阶段负责 `r, r+C, r+2C, ...` 这些 N tiles。** 两阶段
   的 N tile 数量和宽度可以不同。没有 tile 或没有最后一轮 tile 的 TG 跳过
   计算，但仍参加阶段 barrier。不同 N tiles 之间不需要 cluster barrier，
   每个 TG 自己管理 LDS 复用；GEMM 内部的普通 TG barrier 仍然需要保留。

4. **Separate clusters progress independently.** Two clusters of four TGs can
   process two experts, or two M tiles of the same expert, concurrently. Do not
   combine them into one eight-TG synchronization group if independence matters.
   A TG does not necessarily map one-to-one onto an SM/CU.

   **独立 clusters 独立推进。** 两个四 TG clusters 可以同时处理两个 experts，
   也可以处理同一个 expert 的两个 M tiles。如果需要独立同步，不要把它们
   合并成一个八 TG 同步组。TG 和 SM/CU 并不保证一一对应。

For `N=3072, BN=256`, there are 12 logical tiles. Cluster 8 uses `8+4`,
whereas cluster 4 gives every TG three tiles. A 15-tile workload would use
`8+7`; the same tail participation rule applies. Full N tiles are required,
but their count does **not** have to divide the cluster size.

`N=3072, BN=256` 有 12 个逻辑 tiles。cluster 8 对应 `8+4`；cluster 4 则每个
TG 做三个 tiles。15 个 tiles 的任务对应 `8+7`，同样遵循尾部 TG 参与同步的
规则。N 必须能划分为完整 tiles，但 tile 数量**不必**被 cluster 大小整除。

```text
Cluster A: TG 0..3 -> expert A, M tile 0 -> all GEMM1 N -> barrier -> all GEMM2 N
Cluster B: TG 0..3 -> expert B, M tile 0 -> all GEMM1 N -> barrier -> all GEMM2 N
```

## Example: 32 experts and insufficient M parallelism / 示例：32 experts 与不足的 M 并行度

Suppose there are 32 experts, each with exactly one valid M tile. For a GEMM
with `N=3072, BN=256`, each M tile needs 12 N tiles. Assume the device can
concurrently execute 256 TGs of this kernel and all 32 clusters can reside at
once. This is a residency assumption, not a guarantee of one TG per SM/CU.
Allocated clusters without valid rows do not contribute useful parallelism.

假设有 32 个 experts，每个 expert 恰好只有一个有效 M tile。对于
`N=3072, BN=256` 的 GEMM，每个 M tile 需要 12 个 N tiles。再假设设备能同时
执行此 kernel 的 256 个 TG，且 32 个 clusters 都能同时驻留。这是驻留能力的
假设，不代表一个 TG 必然对应一个 SM/CU。没有有效行的已分配 clusters 不提供
有效计算并行度。

| Configuration / 配置 | Useful TGs / 有用 TG 数 | Tiles per TG / 每 TG 的 tile 数 | Longest sequence / 最长执行序列 | Tile-allocation efficiency / 分配效率 |
|---|---:|---|---:|---:|
| 32 clusters of 4 | 128 | All TGs: 3 | 3 tiles | 100% |
| 32 clusters of 8 | 256 | Ranks 0–3: 2; ranks 4–7: 1 | 2 tiles | 75% |

```text
One M tile, cluster 4:
    TG 0: 0 -> 4 -> 8
    TG 1: 1 -> 5 -> 9
    TG 2: 2 -> 6 -> 10
    TG 3: 3 -> 7 -> 11

One M tile, cluster 8:
    TG 0..3: tiles 0..3 -> tiles 8..11
    TG 4..7: tiles 4..7 -> wait for peers

Equal tile duration t, ignoring synchronization and contention:
    cluster 4: approximately 3t
    cluster 8: approximately 2t
```

Cluster 4 divides the tiles evenly but exposes only half of the assumed TG
capacity. Cluster 8 exposes more parallel work and shortens the critical path,
despite its `8+4` tail. The idealized speedup for this GEMM stage is `3/2=1.5x`;
this is not a measured result or an end-to-end MoE speedup prediction.

cluster 4 的 tile 分配均衡，但仅提供上述假设 TG 容量一半的工作。cluster 8
虽然存在 `8+4` 的尾部，却提供更多并行任务并缩短关键路径。这一 GEMM 阶段的
理想加速比是 `3/2=1.5x`；这不是实测结果，也不是端到端 MoE 加速比预测。

Choose using the **total number of valid M tiles across experts**, both stages'
N tile counts, and actual residency limits from registers, LDS, and cluster
placement. Few M tiles favor testing cluster 8; many M tiles can fill the
device with independent clusters of 4 and avoid uneven tails. Expert count
alone is insufficient: one expert may contribute several M tiles.

选择时应考虑**所有 experts 的有效 M tile 总数**、两个阶段的 N tile 数量，
以及寄存器、LDS 和 cluster placement 决定的实际驻留限制。M tiles 少时优先
测试 cluster 8；M tiles 多时，可以用独立的 cluster 4 填满设备并减少尾部
不均衡。不能仅根据 expert 数量判断，因为一个 expert 可能贡献多个 M tiles。

The implementation currently defaults to 4 and does not choose adaptively.
For this small-M example, select 8 explicitly; keep the persistent pool large
enough to expose all 32 useful clusters, or leave it at zero:

当前实现默认为 4，尚未自动选择 cluster 大小。对这个小 M 示例，应显式选择
8；persistent pool 应足够大，以提供全部 32 个有效 clusters，或保持为零：

```bash
export AITER_FLYDSL_ONE_STAGE_CLUSTER_SIZE=8
export AITER_FLYDSL_ONE_STAGE_CLUSTERS=0
```

## Synchronization and memory / 同步与内存

Every writer wave completes this sequence before stage2 can read:

stage2 读取之前，每个 writer wave 都必须完成以下顺序：

```text
GEMM1 full K reduction
    -> activation + MX quantization
    -> device-scope TDM payload stores + device-scope scale stores
    -> tensor_wait(0)
    -> s_wait_storecnt(0)
    -> agent release fence
    -> cluster_barrier() on ALL TGs
    -> agent acquire fence
    -> device-scope GEMM2 activation AND scale loads
```

- `tensorcnt` and `storecnt` cover different engines. Neither wait replaces
  the other. `defer_c_wait=0` is mandatory in this implementation.
- The cluster barrier joins all TGs; its workgroup barrier first joins the
  waves of each TG. A lane-0 signal issued before other writers finish is wrong.
- No global ready flags, completion counters, or spin loops are used. The
  expert prefix-sum reads are routing metadata, not readiness polling.
- Both GEMMs share one LDS arena sized to the larger requirement. Inner tile
  bodies finish their stores and TG barriers before reusing it.
- Each invocation owns a full intermediate buffer. Never alias this scratch
  with input/output buffers or share it between concurrent invocations.
- A persistent cluster also synchronizes after GEMM2 before advancing to its
  next M tile. There is no global/grid barrier or all-clusters-resident rule.

- `tensorcnt` 和 `storecnt` 对应不同的执行引擎，不能互相替代。本实现必须使用
  `defer_c_wait=0`。
- cluster barrier 汇合所有 TG，内部的 workgroup barrier 先汇合每个 TG 的
  waves。其他 writers 尚未完成时，lane 0 提前发信号是不正确的。
- 不使用 global ready flags、完成计数器或自旋等待。expert prefix-sum 读取
  是路由元数据访问，不是 readiness polling。
- 两个 GEMM 共用按较大需求分配的 LDS arena。内层 tile body 在复用之前完成
  自己的写回和 TG barrier。
- 每次调用拥有完整 intermediate buffer。scratch 不可与输入/输出 alias，
  也不可被并发调用共用。
- persistent cluster 在 GEMM2 后还会同步一次，再推进到下一个 M tile。
  不使用全局/grid barrier，也不要求所有 clusters 同时驻留。

The base TDM builder's opt-in `device_scope_io` adds gfx1250 device scope
(`16`) to loads and quant-scale stores, and uses the existing device-store
policy (`16 | 3`) for TDM output. Other users retain the original policy.
This follows the existing [cluster split-K exchange](../splitk_fused_epilogue_gfx1250.py).
GPU instruction inspection and hardware visibility tests are still required.

基础 TDM builder 新增可选 `device_scope_io`：给 loads 和量化 scale stores
增加 gfx1250 device scope (`16`)，TDM 输出使用现有 device-store policy
(`16 | 3`)。其他调用保留原策略。此设计参考已有的
[cluster split-K 数据交换](../splitk_fused_epilogue_gfx1250.py)。生成指令和硬件
可见性仍需后续在 GPU 环境验证。

## Enable / 启用

The existing grouped gfx1250 MoE entry point supports an explicit opt-in:

现有 grouped gfx1250 MoE 入口支持显式启用：

```bash
export AITER_USE_GROUPED_GEMM=1
export AITER_FLYDSL_ONE_STAGE_MOE=1
export AITER_FLYDSL_ONE_STAGE_CLUSTER_SIZE=4
export AITER_FLYDSL_ONE_STAGE_CLUSTERS=0
```

`CLUSTERS=0` launches one cluster per allocated M tile and skips unused capacity
using device-side expert ends. A positive value bounds the pool; cluster `c`
visits M tiles `c, c+pool_size, ...`. It does not dynamically steal work.
The default cluster size is 4; 8 is available for shapes with little M
parallelism. There is no claim that either is universally optimal.

`CLUSTERS=0` 为每个已分配 M tile 启动一个 cluster，通过设备端 expert ends
跳过未使用容量。正数限制 cluster pool 大小，cluster `c` 依次访问
`c, c+pool_size, ...` 这些 M tiles；不进行动态工作窃取。默认 cluster 大小为
4，M 并行度较小时可以选择 8。两者都不保证对所有形状最优。

The existing `AITER_TDM_TILE_*`, wave-grid, buffer-count, and B temporal-hint
settings still configure the tile bodies. Both stages must use the same
`tile_m`. For a consistent starting geometry:

现有 `AITER_TDM_TILE_*`、wave-grid、buffer 数量和 B temporal-hint 设置继续
配置内层 tiles。两个阶段必须使用相同 `tile_m`。可从下面的一致配置开始：

```bash
export AITER_TDM_TILE_M=64
export AITER_TDM_TILE_M2=64
export AITER_TDM_TILE_N=256
export AITER_TDM_TILE_N2=256
export AITER_TDM_M_WARP=1
export AITER_TDM_N_WARP=4
export AITER_TDM_M_WARP2=1
export AITER_TDM_N_WARP2=4
```

The new cluster settings supersede the two-stage cluster geometry and
`AITER_FLYDSL_PERSISTENT_WORKERS*` settings for this path. Full-K scale prologue
loading is disabled, and prequantized inputs use preshuffled scales. Existing
per-kernel timing hooks report `one_stage_moe` in place of `gemm1` and `gemm2`.
With the opt-in off, dispatch retains the existing two-stage path.

本路径使用新的 cluster 设置，替代两阶段的 cluster geometry 和
`AITER_FLYDSL_PERSISTENT_WORKERS*` 设置。关闭全 K scale prologue loading，
预量化输入使用 preshuffled scales。现有逐 kernel 计时 hook 用
`one_stage_moe` 替代 `gemm1`、`gemm2`。未启用时保留原来的两阶段路径。

For already-routed buffers, call
[`flydsl_one_stage_moe`](../../one_stage_moe.py) with a
[`OneStageMoeConfig`](config.py). The wrapper checks buffer capacities, GPU,
dtype, layout contiguity, and bias configuration without reading routing
counts back to the CPU. Expert ends must follow the existing contiguous-M
contract, with starts aligned to `tile_m`. This metadata contract is supplied
by routing, not checked by a device-to-host copy.

已有路由后 buffers 时，可以用 [`OneStageMoeConfig`](config.py) 调用
[`flydsl_one_stage_moe`](../../one_stage_moe.py)。wrapper 检查 buffer 容量、
GPU、dtype、布局连续性和 bias 配置，不把路由计数读回 CPU。expert ends 必须
遵循现有 contiguous-M 契约，expert 起始位置按 `tile_m` 对齐。这一元数据
契约由路由提供，不通过 device-to-host copy 检查。

Supported: MXFP4 or MXFP8 activations with MXFP4 weights; paired gate/up
SiLU/SwiGLU/SiTUv2; optional biases; BF16/FP16 output; optional preshuffled
MXFP4 payloads. `H` and `2I` must be multiples of 1024, `BN` a multiple of 256,
and `BK` a multiple of 128. TGs currently have four waves. Compact/P2P
dispatch and scatter-combine are rejected; fused GEMM1 requantization is
required. Shape/layout checks may reject a previously tuned two-stage row.

支持：MXFP4/MXFP8 activations 配 MXFP4 weights，配对 gate/up 的
SiLU/SwiGLU/SiTUv2，可选 biases，BF16/FP16 输出，以及可选的 preshuffled
MXFP4 payload。`H`、`2I` 必须是 1024 的倍数，`BN` 是 256 的倍数，`BK` 是
128 的倍数；TG 当前使用四个 waves。不支持 compact/P2P dispatch 和
scatter-combine，且必须启用 GEMM1 融合重新量化。已有两阶段调优配置可能不满足
这些形状/布局条件。

## Validation status / 验证状态

This change is statically verified on a Windows CPU host. It has **not** been
compiled by FlyDSL for gfx1250, executed on a GPU, or benchmarked. Static
verification does not establish numerical correctness or hardware ordering.

本改动在 Windows CPU 环境完成静态验证，**尚未**经过 gfx1250 FlyDSL 编译、
GPU 执行或性能测试。静态验证不等同于数值正确性或硬件内存顺序验证。

```bash
python op_tests/test_one_stage_moe_config.py
python -m compileall -q aiter/ops/flydsl/kernels/one_stage_moe_gfx1250 \
    aiter/ops/flydsl/one_stage_moe.py \
    aiter/ops/flydsl/kernels/mxfp4_preshuffle_gfx1250_tdm.py \
    aiter/ops/flydsl/grouped_moe_gfx1250.py
```

The CPU suite checks configuration rejection and cache-key separation. It also
interprets the **production kernel's scheduling AST**, replacing GEMMs and
memory operations with events. Across 72 configurations and randomized TG
progress, it checks exact producer/consumer coverage, expert ownership, full
producer completion before consumption, and barrier convergence. Cases include
cluster 4/8, persistent pools 1/2/7, inactive allocated clusters, partial M
tiles, empty experts, an empty batch, N tails, and TGs with zero N tiles.
This is a control-flow model, not a GPU emulator.

CPU 测试检查非法配置拒绝和 cache-key 区分，还直接解释**生产 kernel 的调度
AST**，把 GEMMs 和内存操作替换为事件。在 72 组配置及随机 TG 推进顺序下，
检查 producer/consumer 完整且不重复的覆盖、expert 所有权、消费前 producer
全部完成，以及 barrier 收敛。包含 cluster 4/8、persistent pools 1/2/7、
无任务的已分配 clusters、部分 M tiles、空 experts、空 batch、N 尾部和零
N tiles 的 TG。这是控制流模型，不是 GPU 模拟器。

On gfx1250, next validate against the existing two-launch path using identical
quantized inputs and layouts; compare valid intermediate payloads/scales and
outputs. Include repeated calls, graph replay with changing expert ends,
concurrent calls with disjoint scratch, and grids exceeding residency. Inspect
the emitted cluster metadata, device-scope accesses, waits, and barrier. Then
compare end-to-end time for cluster 4/8 and several pool sizes at small/large M.

后续在 gfx1250 上使用相同量化输入和布局，与现有两次 launch 的路径对照，
比较有效 intermediate payload/scales 和输出。覆盖重复调用、expert ends
变化的 graph replay、独立 scratch 的并发调用，以及超过驻留容量的 grid。
检查生成的 cluster metadata、device-scope 访问、wait 和 barrier，再比较
小/大 M 下 cluster 4/8 及不同 pool 大小的端到端耗时。

## References / 参考

- [Reusable TDM GEMM body](../mxfp4_preshuffle_gfx1250_tdm.py).
- [Existing cluster split-K exchange](../splitk_fused_epilogue_gfx1250.py).
- [DeepGEMM dependency masks and scheduler](https://github.com/deepseek-ai/DeepGEMM/blob/c7849af3eeb532b37c44983cf8951d6ddad9c457/deep_gemm/include/deep_gemm/scheduler/mega_moe.cuh).
- [CUTLASS block-resident fusion](https://github.com/NVIDIA/cutlass/blob/e13f5cd4142c43efc37c2f6339923eb4a57afb99/examples/13_two_tensor_op_fusion/README.md).

DeepGEMM uses global dependency signals to share intermediate work between
independently scheduled blocks. This implementation keeps the full dependency
inside one cluster, allowing a hardware barrier instead. The tradeoff is fixed
ownership and potential tail/straggler bubbles, not guaranteed peak utilization.

DeepGEMM 用 global dependency signals 在独立调度的 blocks 间共享中间结果。
本实现把完整依赖放在一个 cluster 内，因此可以使用硬件 barrier。代价是固定
ownership，以及可能的尾部/慢 TG 等待，不能保证始终达到峰值利用率。
