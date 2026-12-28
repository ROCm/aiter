# MI355X MegaMoE 优化方案 · P0 Combine NT

**以 `9993222a3` 为基线，本轮只改 `combine()` 中读取 BF16 路由结果的一行。** 给 `buf_copy_load` 增加 `cache_modifier=2`，让编译器生成带 `nt` 的加载指令。这项改动可以直接应用到该提交，不依赖其他 GEMM 或调度改动。

两次独立复测中，固定输入的主测试分别节省 **6.39 µs 和 6.36 µs**，约为端到端耗时的 **3.5%**。换输入或改变测试顺序后，收益小于主测试。建议单独提交 P0，保留其余代码作为对照。

## 1. 实现顺序

1. **固定基线。** 保留提交中已有的 XCD 内动态队列、按 M tile 等待和同 XCD 的 A2 交接。GEMM1 与 GEMM2 继续重叠，线上对照用默认 `small_m`。
2. **只改本地归约读取。** 在 [naive_mega_moe.py 的 combine()](naive_mega_moe.py#L547) 中搜索 `row_k = buf_copy_load(comb_t`。提交版在第 596 行，整理文档时的工作区在第 601 行。
3. **先验精度和 ISA，再看端到端。** 分别用固定输入和连续变化输入复测。其余优化暂缓，保持这一步可独立评估、独立回退。

```diff
- row_k = buf_copy_load(comb_t, (tok * topk + k) * ROW_UNITS + unit, unit_elems=4)
+ row_k = buf_copy_load(comb_t, (tok * topk + k) * ROW_UNITS + unit, unit_elems=4, cache_modifier=2)
```

GEMM2 已把乘过路由权重的结果写到 token 所属 rank 的 `comb_inp`。该 rank 等齐各来源的完成标志后，读取同一 token 的六份 BF16 结果，用 FP32 累加再转回 BF16。每份输入在本次归约中只消费一次，因此用 `nt`（non-temporal）提示硬件这些数据短期内复用的机会较少。线上 [small_m 的 BF16 分支](../aiter/ops/flydsl/kernels/mega_moe/mega_moe_small_m.py#L1268) 也使用缓存修饰值 `2`。

改动范围止于 `comb_t` 的数据读取。跨卡 scatter、ticket、完成标志、缓存失效、无效路由掩码、求和顺序和输出写回均保持原样。`nt` 是缓存提示，不提供同步语义。

## 2. 从上一个 commit 单独验证 P0

下表为无打点端到端时间，单位 µs。每行都在同一进程内对照各版本。节省量只比较 `9993222a3` 与在该提交上单独应用 P0 的版本。

| 固定输入主测试 | 提交版 | 提交版 + P0 | 节省 | 线上 `small_m` | P0 胜出轮数 |
|---|---:|---:|---:|---:|---:|
| 第一批 | 183.51 | 177.12 | **6.39** | 175.31 | 80/80 |
| 第二批 | 182.68 | 176.32 | **6.36** | 174.66 | 80/80 |

**区分提交版与工作区。** 整理时，`naive_gemm.py` 和 `naive_mega_moe.py` 已有未提交的 W2 预取、scale 调度和 plan 向量化改动。同批另测的“工作区 + P0”分别为 174.29 和 173.46 µs。只从上一个 commit 做 P0，两批仍分别比线上慢 1.81 和 1.66 µs。

### 输入复用对结果的影响

主测试结束后，另建计算图做两组补充测试，每组 60 轮。固定图重复使用一组输入。变化图依次使用预先准备好的 50 组激活、路由权重和专家编号，每次调用切换一组，保持每个专家的总行数相同。两种图都重复回放，测试中未主动清空缓存。

| 补充测试及执行顺序 | 提交版 | 提交版 + P0 | 节省 |
|---|---:|---:|---:|
| 第一批，先固定输入 | 182.83 | 177.60 | 5.24 |
| 第一批，再连续换输入 | 182.76 | 177.64 | 5.12 |
| 第二批，先连续换输入 | 182.51 | 179.18 | 3.33 |
| 第二批，再固定输入 | 182.58 | 181.97 | 0.60 |

两批补充测试的收益范围是 **0.60–5.24 µs**。第二批还在计时前增加了逐次输出校验，无法把波动单独归因于测试顺序。固定输入主测试的约 6.4 µs 适用于上述回放条件，评估推理收益时还要看实际请求的输入复用情况。

## 3. 验收与复核

测试使用 8 张 MI355X、gfx950、FlyDSL 0.6.0，DSv4.1-Flash，A8W4，BALANCE。每 rank 224 个 token，D=5120，I=2304，384 个专家，top-6，每专家 28 行。权重预排与 JIT 在计时外完成。每轮均衡轮换版本顺序，HIP event 测得的图时间除以 50，再取各卡中位数中的最大值。

- **精度**通过了 12 组额外输入检查，包括无效路由、空 rank、BM64、单 token 和同一 token 发往多个 rank。第二批还保存了变化图的 50 次输出，P0 与提交版在所有 rank 上逐位一致。
- **ISA** 统一 kernel 符号名后逐行比较，只有六条 `buffer_load_dwordx4` 增加 `nt`。提交版与 P0 均为 227 个 VGPR，VGPR spill 为 0。
- **计时**按未舍入值计算节省量。胜出轮数将各版本每轮最慢卡耗时配对比较。

```asm
buffer_load_dwordx4 v[6:9], v11, s[20:23], 0 offen
buffer_load_dwordx4 v[6:9], v11, s[20:23], 0 offen nt
```

上面两行依次是修改前、修改后同一位置的指令。寄存器编号对应本轮编译产物。

此前在另一组相同缓冲区的[交叉实验][cross]中，前 11 次调用用普通读或 NT，第 12 次再单独选择。保持第 12 次普通读，只将前 11 次改为 NT，第 12 次的两段 GEMM 总跨度从 160.28 降到 157.36 µs，Combine 尾段都约为 8.67 µs。这支持前序调用留下的缓存状态会影响后续 GEMM 的解释，无法据此确定是哪一级缓存。上表的收益均为完整 forward 的差值。

## 4. 补丁与实测数据

[一行补丁][patch]、[第一批结果][first]、[第二批结果][second]和[六条指令的差异][isa]保存在工作区外的实验目录。CSV 中 `naive` 对应 `9993222a3`，`headnt` 对应提交版加 P0，`best` 和 `ntbest` 是未提交工作区的对照。只看 P0 时比较前两项。

```text
/workspace/cguo/experiments/2026-12-18-megamoe/plan-9993222a3-W1ADyWjk/p0/
```

[patch]: ../../experiments/2026-12-18-megamoe/plan-9993222a3-W1ADyWjk/p0/combine-nt.patch
[first]: ../../experiments/2026-12-18-megamoe/plan-9993222a3-W1ADyWjk/p0/test/comparison.csv
[second]: ../../experiments/2026-12-18-megamoe/plan-9993222a3-W1ADyWjk/p0/recheck/comparison.csv
[isa]: ../../experiments/2026-12-18-megamoe/plan-9993222a3-W1ADyWjk/p0/test/isa_changes.csv
[cross]: ../../experiments/2026-12-18-megamoe/after-auto-3Ak6FBuc/joint/cross_summary.csv
