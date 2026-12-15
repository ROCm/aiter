# varlen 速度对齐 · 第 1 步：MFMA 16x16x16 → 16x16x32

| 项目 | 内容 |
|---|---|
| 基线 | `a4d2774a7`（v0 naive，`cguo/varlen_naive.py` 555 行） |
| 本步 | v1，`cguo/varlen_naive.py` 576 行（+21） |
| batch prefill 的同一步 | `bbe5c6877` |
| 环境 | `vllm/vllm-openai-rocm:latest`（digest `6735b43d`），torch 2.13.0+rocm10.1.0，HIP 7.16，FlyDSL 0.5.5，MI355X（gfx950） |
| 日期 | 2026-12-15 |

## 结论

FlyDSL kernel 时间下降 5%–21%：hd64 5%–10%，hd80 8%，hd128 13%–15%，hd256 20%–21%。精度套件 FlyDSL 40/40。
对齐 CK 的进度：两个 SWA 例已经快于 CK（0.92× / 0.93×），其余还慢 1.4×–2.8×（本步之前是 1.5×–3.2×）。

## 改了什么

gfx950 有 `v_mfma_f32_16x16x32_{bf16,f16}`，一条指令的 K 维是 32，是 16x16x16 的两倍。本步只换 MFMA 形状，算法其余部分不动。

1. **QK（Sᵀ = K·Qᵀ）**：每个 lane 每步喂 8 个连续的 head-dim 元素（原来 4 个）。Q 改成 16 字节的 global load，K 从 LDS 一次读 8 个元素。每个 16-key 子块的 MFMA 条数从 `D/16` 降到 `D/32`。
2. **PV（Oᵀ = Vᵀ·Pᵀ）**：一条 MFMA 处理 32 个 key。把两个 16-key 的 Sᵀ 子块拼成一个 B 操作数：lane 组 `g` 的槽位 `s*4 + r` 对应 key `c*32 + s*16 + g*4 + r`，正是 Sᵀ 累加器里的顺序；V 按同样的 key 顺序读。所以 P 仍然留在原 lane，不需要跨 lane 搬动。
3. **hd ≡ 16 (mod 32)（48 / 80 / 112 …）**：QK 最后 16 个 head-dim 元素用一条 16x16x16 收尾（`QK_STEPS` 列表里的尾步）。PV 的 K 维是 key（每 tile 64 个），不受 head dim 影响。
4. **wrapper**：Q 的 token / head stride 要求从 4 的倍数改为 8 的倍数（Q 变成 16 字节读取）。最后一维连续、hd 是 16 的倍数时，常规 view 的 stride 都是 hd 的倍数，自然满足。

每个 wave、每个 64-key tile 的 MFMA 条数：

| hd | v0：QK + PV | v1：QK + PV |
|---|---|---|
| 64 | 16 + 16 = 32 | 8 + 8 = 16 |
| 80 | 20 + 20 = 40 | 12 + 10 = 22 |
| 128 | 32 + 32 = 64 | 16 + 16 = 32 |
| 256 | 64 + 64 = 128 | 32 + 32 = 64 |

## 精度

- 精度套件 40 例（`bench_varlen.py --suite acc`）：FlyDSL 40/40，CK 40/40。
- `test_varlen_naive.py`：40 passed。
- 另外单独验证了 hd48、hd112（套件里没有，走 16x16x16 尾步）：通过。
- 性能套件上 FlyDSL 与 CK 输出的最大差 0.0156，与 v0 相同。

## 性能

时间单位 µs，kernel 设备时间；`fly/ck` 大于 1 表示 FlyDSL 更慢。

| # | 形状 | CK | v0 | v1 | v1 相对 v0 | fly/ck：v0 → v1 |
|---|---|---|---|---|---|---|
| 0 | gpt-oss SWA128 + sink，hd64 64/8，b1 × 8192 | 90.6 | 92.8 | 83.1 | −10.5% | 1.03 → 0.92 |
| 1 | gpt-oss SWA128 + sink，hd64 64/8，b4 × 2048 | 88.6 | 91.8 | 82.2 | −10.5% | 1.04 → 0.93 |
| 2 | gpt-oss 全量 causal + sink，hd64 64/8，b1 × 8192 | 745.2 | 1799.4 | 1629.9 | −9.4% | 2.41 → 2.19 |
| 3 | gpt-oss 全量 causal + sink，hd64 64/8，b4 × 2048 | 241.0 | 690.0 | 620.8 | −10.0% | 2.86 → 2.58 |
| 4 | bf16 hd64 32/8 causal，b1 × 8192 | 412.0 | 973.2 | 924.9 | −5.0% | 2.36 → 2.25 |
| 5 | fp16 hd128 32/8 causal，b1 × 8192 | 622.1 | 1814.5 | 1567.5 | −13.6% | 2.92 → 2.52 |
| 6 | fp16 hd128 32/8 causal，b4 × 2048 | 204.5 | 662.2 | 574.8 | −13.2% | 3.24 → 2.81 |
| 7 | fp16 hd128 32/8 非 causal，b2 × 4096 | 621.7 | 1327.6 | 1155.5 | −13.0% | 2.14 → 1.86 |
| 8 | bf16 hd128 32/8 window 4095，b1 × 8192 | 481.3 | 1251.4 | 1068.6 | −14.6% | 2.60 → 2.22 |
| 9 | bf16 hd256 16/2 causal，b1 × 8192 | 998.3 | 2525.0 | 2002.1 | −20.7% | 2.53 → 2.01 |
| 10 | bf16 hd256 16/8 window 4095 + soft cap 50，b1 × 8192 | 859.9 | 1656.4 | 1331.3 | −19.6% | 1.93 → 1.55 |
| 11 | ViT hd80 16/16 非 causal，b16 × 1024 | 171.2 | 265.1 | 245.0 | −7.6% | 1.55 → 1.43 |
| 12 | fp16 hd128 32/8 causal，混合 extend b32 | 2282.9 | 4951.7 | 4300.8 | −13.1% | 2.17 → 1.88 |

测量方法：

- 7 张卡（0–4、6、7）分片跑 `bench_varlen.py` 性能套件。GPU 5 被其他租户占用，排除。
- v0 和 v1 各跑 3 轮，每一轮里 case 分到哪张卡一一对应，只做同卡比较。表中 v0 / v1 是 3 轮的中位数，CK 是 6 轮的中位数。
- 每轮的 kernel 时间来自 torch profiler 设备时间，3 组 × 30 次取最快。
- 三次同卡配对的降幅：两个约 90 µs 的 SWA 例在 −7.9% 到 −12.1% 之间，其余 11 例彼此相差不超过 1.4 个百分点。FlyDSL 同卡重复测量的噪声中位数是 0.17%，最大 1.34%。

## 观察

- 降幅随 hd 增大：hd 越大，MFMA 在一个 tile 里占的比重越高。
- hd256 的 MFMA 条数减半只换来 −20%。推断 MFMA 之外的开销还占大头：K/V 装入 LDS、PV 的 V 操作数逐元素读 LDS、逐元素的 mask 和 `exp2`、每个 tile 两次 barrier。这是从条数和降幅推出来的，没有做 profile。
- 例 4（hd64 32/8）只降了 5%，同是 hd64 的 gpt-oss 全量例降了 9%–10%。原因没有分析。

## 下一步

第 2 步：PV 的 Vᵀ 操作数改用 `ds_read_b64_tr_b16` 转置读取。现在每条 PV MFMA 的 V 操作数是 8 次标量 LDS 读。batch prefill 的同一步是 `19973a28b`，当时 FlyDSL / CK 从 2.35× 降到 1.91×。

## 复现

```bash
# 容器 cguo_bp_repro 内，cguo/ 目录下
python3 -m pytest -q test_varlen_naive.py
python3 bench_varlen.py --suite acc

# 宿主机，7 卡分片跑性能套件（约 1.5 分钟一轮）
GPUS="0 1 2 3 4 6 7" /shared_nfs/cguo/bp_repro/ab/varlen_perf_8gpu.sh <out_dir> [gpu_offset]
```

原始数据：`/shared_nfs/cguo/bp_repro/varlen_run_1215/` 下 `c`、`c2`、`d` 是 v0，`s1_c`、`s1_c2`、`s1_d` 是 v1，`s1_acc` 是精度套件。
