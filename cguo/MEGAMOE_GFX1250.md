# gfx1250 MegaMoE：线上测试方式、baseline 与复现计划

目标：基于 naive grouped MXFP4 GEMM（见 `README.md`）写 MegaMoE 模式，参考线上的 `MegaMoEGfx1250`
（`aiter/ops/flydsl/kernels/mega_moe_gfx1250/mega_moe.py`）。第一步先复现线上的测速，作为之后对比的 baseline。

只关心 gfx1250。MegaMoEV2（`aiter/ops/flydsl/kernels/mega_moe/`）只支持 gfx950，不在范围内。

## 线上测试方式

脚本：`op_tests/multigpu_tests/bench_mega_moe.py`，torchrun 每卡一个进程。

- 把 N 层 MoE（每层一次 `MegaMoEGfx1250` forward 加残差）录进一张 CUDA graph，用 torch.profiler 对 graph replay 计时。
  报 `min/median/mean/max_us`（整条 N 层链）和 `per_layer_us = median / N`。
- 每层用同一份专家权重（`w1_a` / `w2_a`），只有路由按层不同。每卡这份权重约 1.7 GB，远大于 L2，所以层数不影响每层时间，
  只决定录 graph 前预热（`_CAPTURE_WARMUP = 3` 遍整条链）的时长。
- 精度：一个 fp32 参考模型（`RefModel`，不用任何 mori / fused_moe kernel），打印 `MEGA-CHECK ... PASS/FAIL`。
- 两个开关决定走哪条路：

  | 配置 | dispatch | combine | 含义 |
  |---|---|---|---|
  | `s1_false_s2_false` | mori | fused_moe + mori combine | 分离版本 |
  | `s1_false_s2_true` | mori | gemm2 融合 P2P scatter + FlyDSL reduce | 中间版本 |
  | `s1_true_s2_true` | FlyDSL compact plan（S1F：dispatch 融进 GEMM1） | gemm2 融合 | 完整 MegaMoE |

  `both` 会展开成多组，在同一个进程里跑完，共用权重、路由和参考，并以 `s1_false_s2_false` 为基准算 `speedup_vs_base`。
  `s1_true_s2_false` 不存在：compact plan 的行只能靠 gemm2 scatter 找回自己的 token。
- 带 stage1_fused 的配置会自动跑两遍：先在 `DEBUG_HIP_GRAPH_CLASSIC_PATH=1` 下 profile（kernel 表的名字才对），
  再 exec 一个新进程在默认 graph 路径上计时和查精度。
- `AITER_MEGA_PLAN_PREFETCH=0` 表示不提前给下一层的 `next_topk_ids`，和模型里一样（下一层的路由依赖这一层的输出）。
- 分离版本之前测过，在录 graph 那一步失败（11-05 在另一个容器里的 both/both 也卡在 capture 预热，见 `~/mega.md`），
  所以这次只跑 `s1_true_s2_true`。

## baseline case：DSV4.1 Flash EP4，融合 shared expert，tpr 256

| 项 | 值 | 依据 |
|---|---|---|
| shape | hidden 5120，intermediate 2304，384 个路由专家，topk 6，a4w4 mxfp4 | DSV4.1 Flash |
| shared expert | `--fused_shared_experts 1`：每卡 96 + 1 = 97 个专家，MegaMoE 跑 topk 7 | ATOM 的 `ATOM_FUSE_SHARED_EXPERT` 默认 1，DEP4（DP + EP + mori）下会融合 |
| dispatch / combine | fp4 dispatch，bf16 combine | 线上 recipe：`MEGA_DISPATCH_WIRE=fp4`；`ATOM_MEGA_COMBINE_WIRE=fp4` 只影响 prefill 且无收益，没开 |
| tokens/rank | 256 | compact 路径按 `tpr × world = 1024` 查调优表 |
| 调优行 | `dsv41_flash_tuned_grouped_fmoe.csv`，`expert=97, topk=-1, token=1024`：tile 32x256x256 / 32x512x128，1x4 warps，2 / 2 buffers | #5899 的提交 2f81baa03 从 96 专家的行复制而来（4096 档除外） |

- 调优表的查法：EP 下 `topk=-1`，token 是接收量向上取 2 的幂（`_get_padded_m`）。mori 路径按本卡实际收到的 token 数，
  compact 路径按 `compact_recv_bound`，没有时用 `max_tokens_per_rank × world`。
  `AITER_CONFIG_GROUPED_FMOE` 默认会合并 `model_configs/*tuned_grouped_fmoe.csv`，dsv41 Flash 的表默认生效。
- 调优行里的 `us` 列（这一行是 99.3）不能当参考：这批行是复制来的，值是不是在这个 case 上测的不确定。
- 线上 recipe 里的 `AITER_S1F_BLOCK_RUNS`、`AITER_S1F_ANY_TILE`、`AITER_TDM_COMPACT_ROUTE_*` 在当前代码里已经不存在了；
  `AITER_MEGA_S1F` 默认 1，`AITER_S1F_MAX_RECV` 有按 shape 的默认值。所以 bench 的默认值就是线上配置。

## 参考值：#5899 的实测

[#5899](https://github.com/ROCm/aiter/pull/5899)（11-13 合入，merge commit `56121ed0b1`）正文里的命令，在 repo 外运行：

```bash
AITER_MEGA_PLAN_PREFETCH=0 HIP_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 \
  op_tests/multigpu_tests/bench_mega_moe.py -q a4w4_mxfp4 -e 384 -k 6 -hd 5120 -id 2304 \
  --fused_shared_experts 1 --layers 8 --stage2_fused true --dispatch_wire fp4 --stage1_fused true \
  --profile_table 0 --acc_verify 0 --warmup 3 --iters 20 -tpr 256
```

kernel 表另加 `--profile_table 1`，精度另用 `--layers 2 --acc_verify 1`。

97 专家那张表（EP4，`--fused_shared_experts 1`，`--iters 20`）。每个 tpr 在 before / after 之间交替跑两轮取平均；
tpr 256 / 512 的第一轮 before 跑到 245.0 / 246.5，被当作冷启动剔除。单位 us/层：

| tokens/rank | before（94cb8f546） | 97 专家行（2f81baa03） |
|---|---|---|
| **256** | 210.3 | **202.7** |
| 512 | 225.6 | 225.2 |
| 1024 | 293.6 | 293.9 |
| 1152 | 333.3 | 297.9 |
| 1536 | 370.3 | 327.5 |
| 2048 | 422.1 | 379.1 |
| 4096 | 676.2 | 574.5 |
| 8192 | 1180.2 | 999.8 |

同一 PR 里 96 专家（`--fused_shared_experts 0`，`--warmup 3 --iters 8`）的 EP4 表，单位 us/层：

| tokens/rank | main（6d8c8e9c2） | #5899 |
|---|---|---|
| 8 | 111.7 | 105.8 |
| 64 | 184.8 | 179.8 |
| 1024 | 266.0 | 267.5 |
| 4096 | 605.3 | 538.1 |
| 8192 | 1045.1 | 898.2 |

精度：EP4 top-7、2 层时 logits diff 约 0.042，容差 0.0636。PR 只给了 EP2 的 kernel 分解（tpr 256：S1F 157.1 + GEMM2 86.4 us），没给 EP4 的。

和 PR 测量时的差别：
- 代码是 11-30 的 main，PR 是 11-13。97 专家 256 / 512 / 1024 档的调优行和当时一字不差（中间 #7960 把文件从
  `dsv41_tuned_grouped_fmoe.csv` 改名成 `dsv41_flash_tuned_grouped_fmoe.csv`，没动这几行）。
- 之后改到 S1F / GEMM 代码的只有 #7921：256 行 tile 只在接收量 ≥ 65536 时启用；GEMM2 的 `defer_c_wait` 只作用于
  persistent bf16 scatter 的行；另外加了指令预取。所以 tpr 256 预计接近 202.7。

## 复现的做法

脚本：`/home/cguo/mega_bench/run_ep4_mega.sh`（容器 `cguo_dsv41`，日志也在 `/home/cguo/mega_bench/`）。

| 轮次 | 参数 | 用途 |
|---|---|---|
| `pr5899_tpr256_cold` | PR 命令 | 冷启动，丢掉 |
| `pr5899_tpr256_r1` / `r2` | PR 命令 | 取平均，和 202.7 对比 |
| `pr5899_tpr256_kernels` | 加 `--profile_table 1` | kernel 分解 |
| `pr5899_tpr256_acc` | 加 `--layers 2 --acc_verify 1` | 精度 |

- 命令和 PR 一样，只多了环境变量 `MORI_GPU_ARCHS=gfx1250`（mori 的编译目标，不改测量参数）。
- 每一轮开跑前，先等 `rocm-smi --showpids` 连续 3 次（间隔 30 s）没有别人的进程；运行中每 5 s 采样一次，
  别人的进程记在 `foreign_<轮次>.log`，有记录的那轮作废重跑。

结果：待测（11-30 中午 GPU 被另一个 4 卡 ATOM 服务占满）。

## 环境

- 容器 `cguo_dsv41`（镜像 `rocm/fw-bringup-mlperf:gfx1250-atom-20261109-dsv41`，挂载 `/home/cguo`）。
- aiter：`/home/cguo/aiter`（editable 安装），分支 `cguo/gfx1250` merge 了上游 `origin/main` `68f7f67502`（11-30）。
  merge 前的基点是 11-25 的 `ffbd9c6ac7`，中间的 99 个提交里和这个 case 有关的见下面的清单。
- mori 1.2.5（`/app/mori`，`c1f2f646`，和线上 recipe 同一版本），FlyDSL 0.5.3，torch 2.11。
- 运行时架构是 `gfx1250`（不是 A0 的 gfx1250-strict），a4w4 和 fp4 dispatch 不受 #8670 的 strict 回退影响。
- 不能在 `/tmp` 下运行：`/tmp/aiter` 会遮住 aiter 包。
- 预编好的 JIT `.so` 只有 `module_aiter_core`、`module_gemm_a8w8_blockscale`、`module_moe_asm`。
  merge 后只有 `module_moe_asm` 的源码变了（top-k kernel 的内部实现，接口不变），bench 用 torch 生成路由，用不到它。

## 后续复现计划（只看 gfx1250）

### #5899 之后已合入、和性能有关的

| PR | 合入 | 内容 | 上游给的数据 | 复现方式 |
|---|---|---|---|---|
| [#7960](https://github.com/ROCm/aiter/pull/7960) | 11-14 | DSV4.1 Flash EP4 调优行重调；token 数超出调优范围时回退到最大的已调档位 | 只测 GEMM1+GEMM2（`test_moe_ep.py`，96 专家，常数数据）：每卡 8 token 53.9 → 46.5 us，256 token 105.6 → 103.4，8192 token 431.0 → 301.7 | `test_moe_ep.py --ep-mode real` 单卡 |
| [#7921](https://github.com/ROCm/aiter/pull/7921) | 11-26 | 接收量 ≥ 65536 时 S1F 写 M16 打包 A，GEMM1 用 256³、2×2 prefill kernel；GEMM2 EP scatter 推迟最后一次 TDM 等待（`defer_c_wait`）；预取 kernel 代码；新增 96 / 97 专家的 topk=6 行 | 96 专家、8 层：tpr 16384 1704 → 1654，tpr 32768 3258 → 3111，tpr 512 217.0 → 214.7（GEMM2 57.6 → 55.2）us/层；预取：强制 256 tile 时 tpr 8192 930.2 → 918.6 | bench_mega_moe，`--fused_shared_experts 0`，tpr 512 / 16384 / 32768 |
| [#8157](https://github.com/ROCm/aiter/pull/8157) | 11-23 | A-preshuffle 路径去掉 GEMM1 前的两次额外 launch（`fill_(-1)` 和 g2l LUT） | 没给数 | 先确认 S1F 下会不会走到这条路径 |
| [#8600](https://github.com/ROCm/aiter/pull/8600)、[#8678](https://github.com/ROCm/aiter/pull/8678) | 11-26、11-30 | MegaMoE 和 grouped MoE 的 kernel 改走 AOT 缓存加载 | 没给 graph 下的数 | 主要影响首次编译和 eager 的 host 开销，graph 计时预计不变 |

修正类（不影响性能，只要不出错）：#7973（S1F M256 wave 布局）、#8540（tile 超出 VGPR 分区时回到编译器分配）、
#8091（mori plan 按运行时架构描述）、#8670 / #8724（A0 / strict 相关）。

### 还没合入的

| PR | 状态 | 内容 | 上游给的数据 | 复现方式 |
|---|---|---|---|---|
| [#8728](https://github.com/ROCm/aiter/pull/8728) | draft | MoE 权重按 IOD 本地放置（`AITER_MOE_LOC`），DSv4.1 EP4 调优行重调，S1F 调优（tile_m 96 变体、每个 IOD 一个 GEMM1 队列） | 端到端 DEP4：c128 吞吐 +3.1%，c512 +7.0%；bench 只验证了精度 | 切到 PR 分支，bench_mega_moe 对比 `AITER_MOE_LOC=0/1` |
| [#8667](https://github.com/ROCm/aiter/pull/8667) | open | compact plan 拆成 arrive / sync / finish 三个 kernel，跨卡等待单独放进 sync | 作者说不需要等待时总延迟多约 6 us；4 卡 bench 没测 | 4 卡对比 main 和这个分支 |
| [#8889](https://github.com/ROCm/aiter/pull/8889) | open | S1F 的 packed A 只在 store 数装得下 storecnt 时启用（修 V4-Pro） | V4.1 Flash 行为不变 | 回归检查 |
| [#8880](https://github.com/ROCm/aiter/pull/8880) | open | compact plan 在 TDM store 前重新写好 hist 行头（正确性修正） | — | 回归检查 |
| [#8054](https://github.com/ROCm/aiter/pull/8054)、[#8053](https://github.com/ROCm/aiter/pull/8053) | open | e96 中间档调优行（接收 4097–5376）和 e32 draft 行；同一个 2 次幂档位内允许多行调优 | — | 对应档位单测 |

4 卡机器上不复现：#8731、#8189、#8186（EP8 / EP16 / DEP8），#8092（DSR1 的 shape）。

### #5899 之前已合入、属于这次测量的一部分

#6430（MegaMoE gfx1250 重构和 stage 开关）、#6564（S1F：dispatch 和 GEMM1 融成一个 kernel）、#7315（S1F 默认开启）、
#7501（MX combine 每个 chunk 带自己的 scale 行）、#7661（combine reduce 里直接加 shared expert 输出）、
#7664（bf16 combine reduce 直接读输入）、#7726（grouped MoE prefill 优化）。

### 顺序

1. #5899 的其余点：97 专家 tpr 512 / 1024 / 1152 / 4096 / 8192，96 专家 tpr 8 / 64 / 1024 / 4096 / 8192（值见上面两张表）。
2. #7921：96 专家 tpr 512（214.7），prefill tpr 16384 / 32768（1654 / 3111）。
3. #7960：`test_moe_ep.py` 单测 GEMM，和它的表对照。
4. #8728：端到端收益最大的未合入 PR，做 `AITER_MOE_LOC` A/B。
5. #8667：补上作者没做的 4 卡测量。
