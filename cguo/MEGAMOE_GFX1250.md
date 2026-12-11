# gfx1250 MegaMoE：线上测试方式、baseline 与复现计划

目标：基于 naive grouped MXFP4 GEMM（见 `README.md`）写 MegaMoE 模式，参考线上的 `MegaMoEGfx1250`
（`aiter/ops/flydsl/kernels/mega_moe_gfx1250/mega_moe.py`）。第一步先复现线上的测速，作为之后对比的 baseline。

只关心 gfx1250。MegaMoEV2（`aiter/ops/flydsl/kernels/mega_moe/`）只支持 gfx950，不在范围内。

## 当前结论（12-02）

- **#5899 的 97 专家表复现了**（下面「复现：97 专家表」）：8 个 tpr 的 after/before 都和 PR 一致（tpr 256 都是 −3.6%，
  1152 起 −13% 到 −16%，PR −10% 到 −15%）。绝对值 tpr ≤ 4096 比 PR 低 1–5%，8192 高约 1%。当前 `cguo/gfx1250` 和 PR 的
  after 在 ±1.5% 以内，#5899 之后的改动对这个 case 没有影响。
- **#5899 的其余数据复现了一部分**（「复现：#5899 的其余数据」）：EP4 96 专家 5 个点、EP2 192 专家 tpr 8–1024 的 5 个点，
  this head 相对 main 的变化都和 PR 一致；EP4 tpr 4096 / 8192 的收益比 PR 略大（−14.5% / −16.7%，PR −11.1% / −14.1%）。
  plan 改成按流顺序执行没有影响，和 PR 一样。
- **分离 recipe 要更新的 mori**：镜像里的 mori 没有 ROCm/mori#844，`--stage1_fused false` 在 arena setup 报错。
  原地编一份新 mori（`/home/cguo/mori_v2`）后，线上分离版本能正常录 graph，以前记的"录 graph 失败"没有复现。
- **naive MegaMoE 第 0 步搭好了**（「naive MegaMoE」）：mori dispatch + naive GEMM + mori combine，bench 不改，
  per_layer_us 和上面的表同一口径。精度和 PR 相同（2 层 logits diff 0.0422–0.0423）。速度是线上分离版本的 1.7–1.8 倍
  （tpr 256：432 对 235，完整 MegaMoE 197）。两个 GEMM 已经在线上的 6% 以内，差距几乎全在 torch 写的路由映射
  （约 196 us）和单独的 act + quant（17.5 us）。
- **naive 第 1 步完成**（「naive MegaMoE / 第 1 步」）：路由映射和 A 搬运换成 3 个 FlyDSL kernel（route、psum、gather），
  tpr 256 从 437.6 降到 260.6 us/层，是线上分离（241.8）的 1.08 倍（第 0 步 1.81 倍）。路由映射本身 5.3 us，比线上的 9.3 us 少；
  剩下的差距几乎全是单独的 act + quant（17.3 us）和 GEMM2 A scale 的 torch 排布（3.5 us），即第 2 步的目标。
- **naive 第 2 步完成**（「naive MegaMoE / 第 2 步」）：SiLU·mul + MXFP4 融进 GEMM1 的 epilogue，e8m0 直接写成 GEMM2 的
  A scale 布局。tpr 256 从 260.5 降到 240.4 us/层，和线上分离（242.5）持平（0.99 倍），少的 20.1 us 正是第 1 步预计的 20.8 us。
  第一次只跑了一轮（20261109 镜像那台机器）；12-02 在 20261111 那台机器上和第 3 步交替两轮，是 240.1（线上分离 242.0），
  kernel 表见第 3 步。
- **naive 第 3 步完成：mori 换成自己写的推（push）**（「naive MegaMoE / 第 3 步」）：dispatch 和 combine 都是发送端把行写进
  对端的 cco 对称内存，接收区保持 mori 的 token-major 布局，所以第 2 步的专家计算（含 TDM 的 GEMM）一行没改。
  tpr 256 从 240.1 降到 229.2 us/层（−4.5%），是线上分离（242.0）的 0.95 倍、完整 MegaMoE（202.4）的 1.13 倍；
  2 层 / 8 层 MEGA-CHECK PASS，logits diff 0.042265 / 0.113559，和第 2 步相同。dispatch 加 barrier 从 mori 的 42.1 us
  降到 16.6，combine 一侧反而从 18.3 涨到 27.1（推整行 bf16 + barrier + reduce）。和完整版剩下的差距约四分之三在
  combine 一侧（18.6 us，第 5 步的目标），dispatch 一侧只差 5.9 us（第 4 步）。
  之前试过一版拉（pull）：GEMM1 直接从 token 所在的卡读 A，412.7 us/层，跨卡流量约是推的 40 倍，没有保留。
- **20261111 镜像、另一台机器**（「环境」）：第 0 步的三个速度复现了，437.6 / 241.2 / 202.0（上面 432 / 235 / 197），
  整体高 1–2.5%，比值一致。镜像自带的 mori 跑分离 recipe 会卡死，要用 mori_v2（「mori 版本」）；这台机器的 torch profiler
  默认抓不到 kernel，`--profile_table 1` 要套 `kineto_clock_fix.py`（12-02 机器重启后不再出现）。
- **线上完整版比分离版快 19–35%**，来自两处融合：dispatch 进 GEMM1（S1F）、GEMM2 直接写对端。分别是 naive 第 4、5 步的目标。
- bench 自己的 torch RMSNorm 每层 30–40 us，所有配置都有，PR 的数据里也有。

## TODO

- [ ] #5899 的其余数据还剩约 94 个点：EP2 tpr 4096 / 8192，top-7 recv cap，预填充 recv cap，EP2 kernel 分解，2 层精度，
  `6eacb1c4e` 的 61 层数据。`/home/cguo/mega_bench/series_pr.sh` 在排队，GPU 空了就从断点续跑（11-30 09:12 起 4 张卡
  被另一个容器的 ATOM 服务占着），跑完用 `summarize_pr.py` 出表填进下面。
- [x] naive 第 1 步：路由映射换成 kernel（route + psum + remap，A 搬运和 A scale 排布合成一个），目标回到线上分离版本附近。
  tpr 256：260.6 对线上分离 241.8（1.08 倍）。
- [ ] naive 在 tpr 512–8192 上测：第 1–3 步都只测了 tpr 256。直接测第 3 步，和第 2 步、线上两个版本交替
  （`/home/cguo/gemm_repro_1111/mega/run_naive3.sh "512 1024 ..." 2`）。
- [x] naive 第 2 步：SiLU·mul + MXFP4 融进 GEMM1 的 epilogue。tpr 256：240.4 对线上分离 242.5（0.99 倍），一轮。
- [x] naive 第 3 步：mori dispatch / combine 换成自己写的推，代码和单卡测试完成。
- [x] naive 第 3 步的 4 卡验证：2 层 / 8 层 MEGA-CHECK PASS（0.042265 / 0.113559）；tpr 256：229.2 对第 2 步 240.1、
  线上分离 242.0、完整 MegaMoE 202.4（交替两轮）；kernel 分解见「第 3 步」。
- [x] naive 第 3 步的 combine 换成一个 kernel 的拉（TDM 读，`5168a1078`）：tpr 256 218.9 对完整 MegaMoE 203.1、
  线上分离 242.2；见 `NAIVE_COMBINE_PLAN.md`。剩下的步骤见 `NAIVE_ALIGN_PLAN.md`。
- [ ] naive 第 4 步：dispatch 融进 GEMM1。发送端直接写进接收端 GEMM1 要的按专家排好的布局（要先有 compact plan，让发送端
  知道每一行的位置），按 tile 置 flag，GEMM1 等 flag 后照旧 TDM 读本地；去掉接收端的路由映射和 gather。对齐 #5899 的 S1F。
  combine 换成拉之后，tpr 256 上这一侧比完整版多 9.5 us（kernel 表）。计划见 `NAIVE_ALIGN_PLAN.md`。
- [ ] naive 第 5 步：GEMM2 的 epilogue 直接写源 rank，去掉 gather_reduce，combine 只读本地（线上 `stage2_fused`）。
  tpr 256 上这一侧比完整版多 8.5 us（拉之前是 18.6）。建议先于第 4 步做，计划见 `NAIVE_ALIGN_PLAN.md`。
- [ ] naive 在 decode 档（tpr 8 / 64，tile 16）还没测：第 0 步的扫描只覆盖了 97 专家表的 tpr 256–8192。
- [ ] 「后续复现计划」的第 2–5 项（#7921、#7960、#8728、#8667）。
- [ ] naive 补上 LDS → TDM 的 flush（#8880 / #8737）：plan 的 hist 行、GEMM1 / GEMM2 的 epilogue。见「各 PR 对 naive 版本的适用性」。
- [ ] naive 试 GEMM2（和 GEMM1）的 `tdm_b_th=1` 和 `prefetch_kernel_code`，combine 读 slot 用 nontemporal。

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
- 分离版本以前记的是在录 graph 那一步失败（11-05 在另一个容器里的 both/both 也卡在 capture 预热，见 `~/mega.md`）。
  这次在镜像的 mori 上它停在 arena setup（缺 ROCm/mori#844）；换成新 mori 后能正常录 graph，见「naive MegaMoE / mori 版本」。

## main 上 MegaMoE full 支持的模型（12-11，main `9367c4644`）

MegaMoE full（S1F + GEMM2 融合 scatter，`MegaMoEGfx1250`）不按模型名开关，按形状走（hidden、inter、每卡专家数、topk、
EP 大小）。下表是 main 上有调优行或实测记录的模型。

| 模型 | 形状（hidden / inter / 专家 / topk） | EP | 主要 PR（合入日期） |
|---|---|---|---|
| DeepSeek-V4-Pro | 7168 / 3072 / 384 / 6 | EP4；EP8 有调优行；EP2 在 #8889 验过 | #4785（08-21）：gfx1250 MegaMoE 的第一个 PR（stage2），在这个形状上测；`bench_mega_moe.py` 的默认参数也是它（61 层）。#5489（09-17）：DSV4 conc2048 decode 优化。#8189（12-01）：EP8 调优行（`tuned_grouped_fmoe.csv`，expert 48）。#8889（12-02）：S1F 打包 A 的 store 数溢出 storecnt，V4-Pro 服务起不来，这个 PR 修的 |
| DeepSeek-V4.1 Flash | 5120 / 2304 / 384 / 6；融合 shared 后 topk 7，EP4 每卡 97 个专家 | EP2 / 4 / 8 / 16 | #7068（10-28）：第一批调优行，EP2 / 4 / 8，a4w4 和 a8w4，在 MegaMoE 融合流程里调。#7315（11-03）：S1F 默认开，默认值在 DSV4.1 Flash DEP4 上调。#5899（11-13）：EP2 / EP4 所有宽度走 S1F，加 97 专家行。#7960（11-14）、#7921（11-26）：EP4 重调和 prefill。#8189（12-01）：EP8 / EP16 所有宽度走 S1F。#9124（12-09）：EP16 decode tile 和 compact plan 的 LDS 上限 |
| DeepSeek-R1 | 7168 / 2048 / 256 / 8；融合 shared 后 EP4 每卡 65 个专家，topk 9 | EP4 | #6430（10-30）：bench 加 `--fused_shared_experts`，按 ATOM DP+EP 和 DeepSeek-R1 的跑法。#7726（11-13）：DSR1 EP 调优。#8262（11-23）：DSR1 EP4 MegaMoE 的 ep_fused=1 调优行，tpr 12288 每层 2361 → 1994.5 us |
| Kimi-K3 | 3584 / 3072 / 每卡 112 个专家（EP8）/ 16，SiTUv2 | EP8（两台机器） | #8189（12-01）：tile_m 128 的 S1F 放开到 EP5–8，(8, 16) 接收上限 8192，EP8 调优行，`tdm_b_th` 接进 S1F。tpr 320 每层 275.7 → 231.0 us |

- S1F 覆盖范围（`s1f_ctl.py` 的 `_S1F_MAX_RECV_BY_SHAPE`，默认上限 4096）：
  - topk 6（V4-Pro、V4.1 Flash）在 EP2 / 4 / 8 / 16 不设上限；topk 7（V4.1 Flash 融合 shared）在 EP2 / 4 不设上限。
  - K3 的 (8, 16) 上限 8192。
  - DSR1 的 (4, 9) 不在表里，用 4096：接收量超过 4096（约 tpr 455 以上）回退成分开的 dispatch + GEMM1。
  - prefill 的 256 tile + 打包 A 只对 hidden 5120（V4.1 Flash）开；V4-Pro 没测，不开（#8889）。
- 不在 main 上：K3 的 decode megakernel（#7345）只在 `k3-455-dev` 分支（#9096 移植）。
- 不算支持：Qwen3.5-35B-A3B 的 CSV 有 gfx1250 EP4 行（#6915，11-26），但提交没有说明，找不到 MegaMoE 实测；
  MiniMax M3、GPT-OSS、Kimi K2、Qwen3.8 的 CSV 没有 EP 行，只用于 TP / 单卡 grouped MoE。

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

## 复现：97 专家表

做法：
- before / after 跑的就是 PR 的两个提交。`2f81baa03` 是 `94cb8f546` 的下一个提交，只在 `dsv41_tuned_grouped_fmoe.csv`
  里加了 13 行 `expert=97`，代码相同。所以只建一个 worktree（`/home/cguo/aiter_pr5899`，`2f81baa03`），每轮开跑前把这份
  CSV 换成对应提交的版本，日志里记它的 md5 和 97 专家行数。日志也确认了 before 在 token=1024 是 `config miss`（默认 tile），
  after 选中 32x256x256 / 32x512x128。
- PR 时期的代码要 FlyDSL 0.4.1（`cguo/gfx1250` 要 0.5.3）：镜像自带的 0.4.1 拷到 `/home/cguo/mega_bench/pydeps_flydsl041`，
  和 worktree 一起放在 `PYTHONPATH` 最前面，不动 editable 安装。
- 另加一列 cur：当前的 `cguo/gfx1250`（11-30 的 main，97 专家行和 `2f81baa03` 一字不差）。
- 每个 tpr 先跑一轮 before 预热，丢掉；再按 before → after → cur 交替两轮，取平均。命令和 PR 相同，只多了
  `MORI_GPU_ARCHS=gfx1250`。
- 每轮开跑前等 `rocm-smi --showpids` 连续 3 次（间隔 10 s）没有 KFD 进程。运行中每 5 s 采样一次，按 `/proc/<pid>/cgroup`
  判断进程是不是本容器的：有别人的进程，这一轮作废重跑；采样时已经退出的 pid（本容器 rank 启动和退出时的短命子进程）只计数。

结果，单位 us/层：

| tokens/rank | before | before（PR） | after | after（PR） | after/before | after/before（PR） | cur |
|---|---|---|---|---|---|---|---|
| **256** | 206.0 | 210.3 | **198.5** | **202.7** | 0.964 | 0.964 | 197.4 |
| 512 | 223.8 | 225.6 | 220.7 | 225.2 | 0.986 | 0.998 | 220.6 |
| 1024 | 286.6 | 293.6 | 287.6 | 293.9 | 1.003 | 1.001 | 288.2 |
| 1152 | 326.6 | 333.3 | 283.3 | 297.9 | 0.868 | 0.894 | 284.9 |
| 1536 | 363.5 | 370.3 | 309.8 | 327.5 | 0.852 | 0.884 | 313.9 |
| 2048 | 413.6 | 422.1 | 361.6 | 379.1 | 0.874 | 0.898 | 366.0 |
| 4096 | 658.7 | 676.2 | 553.8 | 574.5 | 0.841 | 0.850 | 553.7 |
| 8192 | 1190.3 | 1180.2 | 1007.8 | 999.8 | 0.847 | 0.847 | 1004.2 |

- 绝对值：tpr ≤ 4096 比 PR 低（before 约 2%，after 2–5%），8192 高约 1%（PR 这一档是 4 轮的中位数）。
- after/before 和 PR 一致：tpr 256 都是 −3.6%，512 / 1024 不变，1152 起 −13% 到 −16%（PR −10% 到 −15%），8192 都是 −15.3%。
- 预热轮和正式轮一样（tpr 256 / 512 是 205.8 / 224.6），没有出现 PR 里 245 的冷启动。两轮之间差别在 1.2% 以内，
  也没有出现 PR 在 8192 碰到的 1168 那种离群值。
- cur 和 after 在 ±1.5% 以内：#5899 之后的改动在这个 case 上没有影响。

脚本和数据在 `/home/cguo/mega_bench/`：`run_bench.sh`（容器内跑一次）、`bench_lib.sh`（等空闲、采样、重跑、续跑、
`PAUSE` 文件暂停）、`series_97.sh`、`summarize.py`（出上表），结果在 `results_97.tsv`，每轮日志在 `logs/<轮次>.log`。

## 复现：#5899 的其余数据（进行中）

`series_pr.sh` 按 PR 正文里每张表用的提交和参数跑，规则和 97 专家表一样（每点先预热一轮丢掉，再在几个版本之间交替两轮取平均）。
每个提交一个 worktree（`/home/cguo/aiter_wt_<提交>`），11-10 之前的提交用 FlyDSL 0.4.1，`6eacb1c4e` 用 0.5.0
（`/home/cguo/mega_bench/pydeps_flydsl050`）。

| PR 里的数据 | 提交 | 对比 | 状态 |
|---|---|---|---|
| EP4 96 专家，top-6，`--iters 8` | main `6d8c8e9c2` / previous head `891de7fd8` / this head `13808714a` | 交替 | 完成 |
| EP2 192 专家，top-6（tpr 256 / 512 用 `--iters 50`） | 同上 | 交替 | tpr 8–1024 完成，4096 / 8192 待测 |
| plan 改成按流顺序执行，EP2 | `8cf0c8c09` 对 `13808714a` | 并入 EP2 | tpr 8 / 1024 完成，8192 待测 |
| top-7 recv cap，EP2 / EP4 tpr 4096 / 8192，EP4 tpr 8 | `5f8706427`，`AITER_S1F_MAX_RECV=4096` 对默认 | 交替 | 待测 |
| 预填充 recv cap，EP4 top-7 zipf 0.2，tpr 2048–6144，`--iters 20` | `dc5ef4e6d`，`AITER_S1F_MAX_RECV=6144` 对 0 | 交替 | 待测 |
| EP2 kernel 分解（`--profile_table 1`） | `13808714a` | — | 待测 |
| 2 层精度（PR Testing 一节的 17 个点） | 各自的提交 | — | 待测 |
| 自查：EP4 top-7，61 层，zipf 0.2，tpr 8 / 2048 / 6144 | `6eacb1c4e` | — | 待测 |

- 预填充那张表 PR 是在作者的本地集成分支上测的，这里直接用 `dc5ef4e6d`（它已经内置了那些 S1F 默认值，recipe 里另外几个
  环境变量在这个提交里已经不存在），只看两种 cap 之间的相对变化。
- 不复现：端到端 ATOM serving、去重上界测试、"首个 forward 直接录 graph"、eager 变 bound 测试（依赖作者的本地集成分支或
  定制脚本，bench 没有对应开关）。

EP4，96 专家，单位 us/层：

| tokens/rank | main | main（PR） | previous head | previous head（PR） | this head | this head（PR） | this head 对 main | PR |
|---|---|---|---|---|---|---|---|---|
| 8 | 111.5 | 111.7 | | | 105.5 | 105.8 | −5.4% | −5.3% |
| 64 | 181.1 | 184.8 | | | 176.5 | 179.8 | −2.5% | −2.7% |
| 1024 | 257.1 | 266.0 | | | 257.9 | 267.5 | +0.3% | +0.6% |
| 4096 | 599.1 | 605.3 | 600.6 | 614.9 | 512.3 | 538.1 | −14.5% | −11.1% |
| 8192 | 1038.3 | 1045.1 | 1056.5 | 1063.2 | 864.9 | 898.2 | −16.7% | −14.1% |

EP2，192 专家（已完成的点），单位 us/层：

| tokens/rank | main | main（PR） | previous head | previous head（PR） | this head | this head（PR） | this head 对 main | PR |
|---|---|---|---|---|---|---|---|---|
| 8 | 115.2 | 116.9 | 120.1 | 120.4 | 107.8 | 108.5 | −6.4% | −7.2% |
| 64 | 262.7 | 267.3 | 266.6 | 272.9 | 257.7 | 261.3 | −1.9% | −2.2% |
| 256 | 296.7 | 299.7 | | | 293.4 | 297.9 | −1.1% | −0.6% |
| 512 | 309.0 | 312.2 | | | 305.7 | 309.9 | −1.1% | −0.7% |
| 1024 | 335.8 | 346.1 | 336.2 | 346.6 | 336.2 | 343.8 | +0.1% | −0.7% |

plan 改成按流顺序执行（EP2，`13808714a` → `8cf0c8c09`）：tpr 8 107.8 → 107.5（−0.3%，PR +0.1%），
tpr 1024 336.2 → 337.1（+0.3%，PR −0.2%），都在噪声以内。

- 和 97 专家表一样，相对变化和 PR 一致，绝对值低 1–4%。
- EP2 tpr 4096 的 main 只跑完一轮：第一次那轮跑的时候另一个容器的 ATOM 服务正好起来（采样记到 3 次外来进程），作废重跑过，
  之后就一直在等 GPU。

## 环境

- 容器 `cguo_dsv41_1104`（镜像 `rocm/fw-bringup-mlperf:gfx1250-atom-20261104-dsv41`，挂载 `/home/cguo`）。
- aiter：`/home/cguo/aiter`（editable 安装），分支 `cguo/gfx1250` merge 了上游 `origin/main` `68f7f67502`（11-30）。
  merge 前的基点是 11-25 的 `ffbd9c6ac7`，中间的 99 个提交里和这个 case 有关的见下面的清单。
  镜像的系统 Python 开了 PEP 668，`pip install` 要加 `--break-system-packages`；setup.py 自己装 FlyDSL 也会被挡，
  所以先单独装 `flydsl==0.5.3` 再装 aiter。
- FlyDSL 0.5.3，torch 2.11。mori 1.2.5（`/app/mori`，`c1f2f646`，和线上 recipe 同一版本）给完整 MegaMoE（compact）用；
  分离 recipe 要更新的 mori，见下面「mori 版本」。
- 运行时架构是 `gfx1250`（不是 A0 的 gfx1250-strict），a4w4 和 fp4 dispatch 不受 #8670 的 strict 回退影响。
- 不能在含 `aiter/` 子目录的目录下运行（`/tmp`、`/home/cguo`）：那个目录会被当成命名空间包，遮住 aiter 包
  （`aiter.__file__` 变成 None）。bench 都在 `/home/cguo/mega_bench` 下跑。
- 新 worktree 第一次运行时 JIT 编 `module_aiter_core` / `module_quant`，约 25 s，在计时之前。
- 12-01 起在另一台机器上：容器 `cguo_gemm_1111`（镜像 `rocm/fw-bringup-mlperf:gfx1250-atom-20261111`，挂载 `/home/cguo`）。
  - 镜像自带 aiter（`/app/aiter`，11-11）和 FlyDSL 0.5.0；容器里同样 editable 安装 `/home/cguo/aiter`，先装 `flydsl==0.5.3`。
  - 分离 recipe（线上和 naive）用 `/home/cguo/mori_v2`，完整 MegaMoE 用镜像的 mori，见「mori 版本」。
  - 这台机器的 torch profiler 抓不到 kernel：驱动（amdgpu 7.1.0.31300009）把 GPU 时间戳换算到 host 时比 `CLOCK_MONOTONIC`
    超前约 8.9 s（4 张卡都是，几分钟内只漂几 ms），kineto 用 `CLOCK_MONOTONIC` 定采集窗口，kernel 全被当成 out-of-range 丢掉。
    per_layer_us 是 host 计时，不受影响；`--profile_table 1` 和 `bench_vs_prod.py` 要通过
    `/home/cguo/gemm_repro_1111/kineto_clock_fix.py <脚本> <参数>` 启动（torchrun 下放在脚本前面）：它先用 roctracer 测出超前量，
    每次 profile 结束前多等这么久。kernel 时长不受影响，导出的 trace 里 kernel 整体右移约 8.9 s。
  - 批量跑用 `/home/cguo/gemm_repro_1111/mega/run_mega.sh`（等空闲、按 cgroup 判断外来进程并重跑，分离 → naive → 完整交替），
    kernel 表用同目录的 `prof_tables.sh`；结果在 `results*.tsv`、`logs*/`。
  - 12-02 回到这台机器（`ct-heliosr-2b805-c3-1`）测第 3 步，机器刚重启过：GPU 时间戳不再超前（`kineto_clock_fix.py` 测出
    0 s），profiler 直接能抓到 kernel。第 3 步的交替计时和精度用同目录的 `run_naive3.sh`，kernel 表用 `prof_naive3.sh`，
    结果在 `results_naive3.tsv`、`logs_naive3/`；第 2 步的代码（`4ffb304139` 的 `cguo/`，加一个指向 `op_tests` 的链接）
    放在 `naive_step2/`。
- 12-01 下午又换到 `ct-heliosr-2b805-c3-2`：容器 `cguo_dsv41`（镜像 `rocm/fw-bringup-mlperf:gfx1250-atom-20261109-dsv41`，
  挂载 `/home/cguo`），FlyDSL 0.5.3、torch 2.11，aiter 同样 editable 安装 `/home/cguo/aiter`。
  - 镜像的 mori 是 `c1f2f646`，和 1104 镜像相同：分离 recipe 要 mori_v2，照「mori 版本」的命令在这里也编了一份
    `/home/cguo/mori_v2`（`74ec17cb6`，约 70 s）。
  - 机器是共享的，别的容器会起 ATOM 服务占卡，机器也会重启。批量跑用 `/home/cguo/mega_bench/series_naive2.sh`
    （等空闲、按 cgroup 判断外来进程并重跑）。

## naive MegaMoE

目标：在 naive grouped MXFP4 GEMM（`README.md`）上搭 MegaMoE，测法和 `bench_mega_moe.py` 完全一样，per_layer_us 可以
直接和上面的表比，然后一步一步逼近 #5899。

### 第 0 步：mori dispatch + naive 专家 + mori combine

- 用 MegaMoE 的分离 recipe（`--stage1_fused false --stage2_fused false`）：dispatch 和 combine 都是 mori，只换中间的专家计算。
  线上这一段是 `MegaMoEGfx1250._compute` 调 `fused_moe`；`NaiveMegaMoE` 继承 `MegaMoEGfx1250`，只重写 `_compute`。
- bench 一行不改：`bench_naive_mega_moe.py` 导入 `bench_mega_moe`，换掉它的 `DeviceMoEPipeline`，setup 时用
  `NaiveMegaMoE` 和 naive 的权重布局。权重、token、逐层路由、fp32 参考（MEGA-CHECK）、8 层 graph 计时和汇总表都是 bench 自己的。

文件（现在的状态，第 3 步之后）：

| 文件 | 作用 |
|---|---|
| `naive_mega_moe.py` | `naive_moe_experts`（专家计算，第 2 步起没变）、`NaiveMegaMoE`（第 3 步：自己的 cco arena 和一层的顺序）、`naive_expert_weights`（权重转 naive 布局）、`naive_tiles`（查调优表） |
| `naive_moe_route.py` | 第 1 步：路由映射 + A 搬运的 3 个 kernel（route、psum、gather）和 host 入口 `naive_route_gather` |
| `naive_moe_p2p.py` | 第 3 步：跨卡的部分。arena 布局、对端地址表、barrier，推的 dispatch；一个 kernel 的拉式 combine（`combine_pull`：发 ready、等、TDM 读进 LDS、求和，见 `NAIVE_COMBINE_PLAN.md`） |
| `bench_naive_mega_moe.py` | bench 入口，参数和 `bench_mega_moe.py` 相同 |
| `test_naive_mega_moe.py` | 专家计算的单卡正确性：模拟 token-major 的接收行，和 fp32 参考比，并检查 `num_valid` 之后的行没被写 |
| `test_naive_moe_route.py` | 第 1 步的单卡正确性：和 torch 路由映射比 psum、每条路由的行、搬过去的 payload 和 scale |
| `test_naive_moe_p2p.py` | 第 3 步传输的单卡正确性：4 块普通显存假装 4 个 rank 的 arena，查 dispatch 的接收行、`combine_pull` 的和（和 fp32 参考逐位相同）以及 `ready` 槽 |

第 0–2 步用 mori 的那一版在 `4ffb304139`。

专家计算（`naive_moe_experts`），输入是 mori 交过来的 token-major 接收行（fp4 payload、e8m0 行、全局 topk id 和权重、
设备上的接收行数）：

| 步骤 | 实现 | 说明 |
|---|---|---|
| 1. 路由映射 | torch（`route_map`） | 每条本地路由分一个 contiguous 行；专家起点按 tile 对齐，`psum[e] = start[e] + rows[e]`，和 naive GEMM 的约定相同 |
| 2. A 行和 A scale 换成 contiguous 顺序 | `flydsl_moe_scatter_copy_token` + `preshuffle_act_scale` | |
| 3. GEMM1 | naive | bf16 `[rows, 2*inter]`。w1 保持 gate 行在前、up 行在后（不用线上的 GUGU 交错） |
| 4. SiLU(gate)·up → MXFP4 | `act_mul_and_mxfp4_quant`（Triton），scale 再按 (M tile, K tile) 排 | 线上融在 GEMM1 的 epilogue 里 |
| 5. GEMM2 | naive | bf16 `[rows, hidden]` |
| 6. 每个接收行的加权和 | `flydsl_moe_gather_reduce` | 直接写进 mori combine 的 staging 行 |

- 所有 launch 都是静态 grid，最坏情况的行数和线上同一个公式（`contiguous_rows`，即 `_grouped_a8w4_tdm_moe` 的
  `contiguous_m`），psum 之后的 tile 在 GEMM 里提前退出，整层可以录进 graph。代价是 1、2、4、6 按最坏情况处理：
  EP4 均匀路由下，最坏情况约是实际路由数的 4 倍。
- tile：和线上查同一个调优表、同一行（`expert=97, topk=-1, token=接收行数向上取 2 的幂`），只取 tile / wave 网格 /
  buffer 数；split-K、cluster、persistent、tdm_b_th 等不管。两个 GEMM 的 tile_m 不同时，专家起点按大的那个对齐。

### mori 版本

- 镜像里的 mori 没有 ROCm/mori#844 的 `Plan.describe()`，MegaMoE 的 mori dispatch / combine 在 arena setup 就报错
  （`MegaMoE sizes mori's arena regions with Plan.describe(), which needs ROCm/mori#844 or later`）。#5899 正文里
  `--stage1_fused false` 停在 arena setup 也是这个原因。
- 分离 recipe（线上 fused_moe 和 naive 都一样）用一份原地编译的新 mori：`/home/cguo/mori_v2`，main `74ec17cb6`
  （11-30，1.2.6.dev106），在容器里
  `BUILD_UMBP=OFF ROCM_PATH=/usr/local/lib/python3.12/dist-packages/_rocm_sdk_devel python3 setup.py build_ext --inplace`
  （`ROCM_PATH` 要指 `_rocm_sdk_devel`，镜像默认的 `_rocm_sdk_core` 没有 HIP 的 CMake 配置）。
- 运行时 `PYTHONPATH=/home/cguo/mori_v2/python`，`MORI_JIT_CACHE_DIR` 另给一个目录（两个 mori 默认共用 `~/.mori/jit`）。
  镜像里的 mori 不动。
- 用新 mori，线上的分离 recipe 能正常录 graph；以前记的"分离版本录 graph 失败"没有复现。
- 镜像 `rocm/fw-bringup-mlperf:gfx1250-atom-20261111`（12-01 测）：自带的 mori 是 `/app/mori` `47df0dad`
  （11-11，1.2.5.dev129），已经有 `Plan.describe()`，arena setup 能过，但分离 recipe 会卡死：
  - 线上分离和 naive 第 0 步都一样（tpr 256）：4 个 rank 都停在录 graph 前 3 遍 eager 预热之后的 `torch.cuda.synchronize()`
    （`bench_mega_moe.py` 第 802 行），4 张卡 GFX 100%，host 95% CPU，日志不再输出，8 分钟后手动杀掉。正常一遍约 10 s。
  - 换成 `/home/cguo/mori_v2`（`74ec17cb6`）后两者都正常跑完；完整 MegaMoE（compact）用镜像的 mori 也正常。
  - `47df0dad..74ec17cb6` 之间 82 个提交，和这个现象可能有关的有 #1085（FlyDSL intranode dispatch 丢掉负 expert id 的槽位）、
    #1075（-1 expert 槽位发给 PE 0）、#1064（gfx1250 dispatch warp 默认值）、#1098（gfx1250 TDM 描述符），没有逐个二分。
  - 所以在这个镜像上分离 recipe 同样要用 mori_v2；mori_v2 照上面的命令在这个镜像里编译，约 25 s。

### 运行

```bash
# 单卡正确性：专家计算（接收行数 32 / 1024 / 4096 / 4608 / 8192）、路由映射、第 3 步的传输（4 个假 rank）
HIP_VISIBLE_DEVICES=0 python cguo/test_naive_mega_moe.py
HIP_VISIBLE_DEVICES=0 python cguo/test_naive_moe_route.py
HIP_VISIBLE_DEVICES=0 python cguo/test_naive_moe_p2p.py

# 4 卡，和 97 专家表同样的参数；在不含 aiter/ 子目录的目录下运行。第 3 步不用 mori 的 EP，镜像自带的 mori（cco）就行
AITER_MEGA_PLAN_PREFETCH=0 MORI_GPU_ARCHS=gfx1250 HIP_VISIBLE_DEVICES=0,1,2,3 \
torchrun --standalone --nproc_per_node=4 /home/cguo/aiter/cguo/bench_naive_mega_moe.py \
  -q a4w4_mxfp4 -e 384 -k 6 -hd 5120 -id 2304 --fused_shared_experts 1 --layers 8 \
  --stage1_fused true --stage2_fused true --dispatch_wire fp4 \
  --profile_table 0 --acc_verify 0 --warmup 3 --iters 20 -tpr 256
```

kernel 表加 `--profile_table 1`（bench 会先在 classic graph 路径上 profile，再开新进程计时），精度加
`--layers 2 --acc_verify 1`。线上完整 MegaMoE 是同一条命令换成 `op_tests/multigpu_tests/bench_mega_moe.py`。
第 0–2 步（mori 那一版）要 `--stage1_fused false --stage2_fused false`，再加
`PYTHONPATH=/home/cguo/mori_v2/python MORI_JIT_CACHE_DIR=/root/.mori/jit_mori_v2`（「mori 版本」），代码用 `4ffb304139` 的。
批量跑：20261111 那台机器用 `/home/cguo/gemm_repro_1111/mega/run_naive3.sh`（第 3 步和第 2 步、线上分离、完整 MegaMoE
交替，`ACC=1` 时只跑精度），另一台机器有 `/home/cguo/mega_bench/series_naive3.sh`（pull 版时写的，换成 push 版直接用）。

### 结果（tpr 256）

- 正确性：单卡 5/5（rel_err ≤ 4.9e-3，cos 0.999997，`num_valid` 之后的行没被写）。4 卡 2 层 MEGA-CHECK PASS，
  logits diff 0.0423（容差 0.0636；#5899 的 EP4 top-7 也是 0.042x）。
- 速度，单位 us/层：

| 配置 | per_layer_us |
|---|---|
| naive 第 0 步（mori + naive + mori） | 430.0 |
| 线上分离（mori + fused_moe + mori） | 235.8 |
| 线上完整 MegaMoE（上表 cur） | 197.4 |
| #5899 的 97 专家行 | 202.7 |

- kernel 分解（`--profile_table 1`，每次调用的 us，按阶段对齐）：

| 阶段 | naive 第 0 步 | 线上分离 | 线上完整 MegaMoE |
|---|---|---|---|
| 路由映射 | torch 约 196 | 7.4（`moe_route_g2l_lds` 3.4、`moe_contiguous_psum_remap` 4.0） | 11.6（`tdm_compact_plan`） |
| A 行换成按专家顺序 | 8.0（scatter copy） | 5.4（`moe_fused_quant_preshuffle`，A scale 排布一起做） | 在 S1F 里（接收时直接写到位） |
| dispatch | 35.8（mori） | 39.5（mori） | 在 S1F 里 |
| GEMM1 | 81.2（bf16 输出） | 79.2（epilogue 做 SiLU·mul + MXFP4） | 91.2（S1F：dispatch + GEMM1 + act + quant） |
| act + quant | 17.5 | 在 GEMM1 里 | 在 S1F 里 |
| GEMM2 | 47.8 | 45.1 | 51.3（epilogue 乘权重，直接写到对端） |
| 加权求和 + combine | 5.7 + 20.9（mori） | 5.3 + 17.9（mori） | 6.9（sync）+ 3.9（reduce） |
| bench 的 RMSNorm、残差和发送端量化 | 约 40 | 约 43 | 约 32 |

  S1F 编译时带 `stage1_act` 和 `stage1_quant_out=1`（`s1f_stage1.py` 第 761–763 行），分离版本 GEMM1 的 kernel 名里是
  `act1_q1`：act + quant 在线上两个版本里都融在 GEMM1 里。完整 MegaMoE 那一次 profiler 丢了约 7% 的记录，所以这张表都用
  每次调用的平均值。
- 这一档两个 GEMM 已经在线上的 6% 以内。和线上分离版本约 195 us 的差距几乎全在 torch 写的路由映射和单独的 act + quant 上。
  torch 那 196 us 里最大的几项：`arange < num_valid` 的比较 20 us、`scatter_add` 计数（原子冲突）14 us、排序 25 us，
  其余是几十个 2–4 us 的小 kernel。
- 线上完整版比分离版快的部分来自两处融合：dispatch 进 GEMM1（S1F 91 us，对分离版 dispatch + GEMM1 共 119 us），
  GEMM2 直接写对端（51 + 7 + 4 = 62 us，对分离版 GEMM2 + 加权求和 + mori combine 共 68 us）。
- bench 自己的 torch RMSNorm 每层 30–40 us，所有配置都有，#5899 的数据里也有。

### 结果（全部 tpr）

EP4，`--fused_shared_experts 1`，`--iters 20`。每个 tpr 先跑一轮线上分离预热，再按 线上分离 → naive 交替两轮取平均，
两轮差别在 1% 以内。完整 MegaMoE 一列是上面 97 专家表的 cur。单位 us/层：

| tokens/rank | naive 第 0 步 | 线上分离 | naive / 线上分离 | 线上完整 MegaMoE | #5899 97 专家行 |
|---|---|---|---|---|---|
| 256 | 432.1 | 235.3 | 1.84 | 197.4 | 202.7 |
| 512 | 482.4 | 268.6 | 1.80 | 220.6 | 225.2 |
| 1024 | 612.2 | 351.5 | 1.74 | 288.2 | 293.9 |
| 1152 | 662.0 | 366.8 | 1.80 | 284.9 | 297.9 |
| 1536 | 718.4 | 403.0 | 1.78 | 313.9 | 327.5 |
| 2048 | 839.7 | 480.6 | 1.75 | 366.0 | 379.1 |
| 4096 | 1284.1 | 747.5 | 1.72 | 553.7 | 574.5 |
| 8192 | 2237.8 | 1315.2 | 1.70 | 1004.2 | 999.8 |

- naive 在每一档都是线上分离的 1.7–1.8 倍。
- 线上分离比完整 MegaMoE 慢 19%（tpr 256）到 35%（tpr 4096），这是后面第 3、4 步要拿回来的部分。
- 精度（2 层）：tpr 256 / 1152 / 8192 的 logits diff 是 0.0423 / 0.0423 / 0.0422，都 PASS（#5899 在 1152 / 8192 是 0.0423 / 0.0422）。
- 数据在 `/home/cguo/mega_bench/results_naive.tsv`，`summarize_naive.py` 出上表。

### 第 1 步：路由映射和 A 搬运换成 kernel

`naive_moe_route.py` 用 3 个 FlyDSL launch 替换 torch 的路由映射、`flydsl_moe_scatter_copy_token` 和 GEMM1 的
`preshuffle_act_scale`，`naive_moe_experts` 里第 1、2 步不再有 torch op：

| kernel | grid | 做什么 |
|---|---|---|
| `naive_moe_route` | 每条路由一个线程 | 本 rank 专家上的 live 路由先用 workgroup 级 LDS 原子在 workgroup 内排名，再每个 (workgroup, 专家) 一次设备原子在 `counts` 上占一段槽位；其余路由写 `DROPPED_ROUTE_ROW` |
| `naive_moe_psum` | 1 个 workgroup | `start[e]` = 前面各专家按 tile 对齐后的行数之和，`psum[e] = start[e] + counts[e]`，然后把 `counts` 清零 |
| `naive_moe_gather` | 每条路由一个 wave | `row = start[e] + slot` 写回 `route_rows`；fp4 payload（2560 B，每个 lane 每步 16 B）拷到 `a[row]`；e8m0 直接写成 GEMM1 的 `[M/tile_m][K/tile_k][tile_m][tile_k/32]` |

- 和线上的对应：`naive_moe_route` 是 `moe_route_g2l_lds` 的两级原子；`naive_moe_psum` 加 gather 的 `row` 一步是
  `moe_contiguous_psum_remap`；gather 的拷贝是 `moe_fused_quant_preshuffle`（prequantized 时只搬运和排布）。
- `counts` 不需要单独清零：psum kernel 是它唯一的读者，读完就清零，下一次调用的 route kernel 从 0 开始。线上是 `moe_g2l_lut`
  先清零，多一次 launch。MegaMoE 每个 rank 的专家是连续的一段，本地专家号直接是 `global_id - first_expert`，不需要 g2l 表。
- 不再需要 `row_to_token`：gather 按路由推，每条路由拷自己那一行，padding 行不写。GEMM 不 store padding 行，gather_reduce
  也只读路由行，所以 padding 行里是什么不影响结果。
- wire 的行距直接传给 gather（payload 行距 16 B 对齐、scale 行距 4 B 对齐时），不再先 `.contiguous()`。
- 专家内的槽位顺序取决于原子，和第 0 步的稳定排序不同。每行单独计算，gather_reduce 按 k 的顺序求和，所以输出和这个顺序无关。

正确性：
- `test_naive_moe_route.py` 7/7：recv 32 / 1024 / 4096 / 4608 / 8192（80% live），加上 1024 全 live 和 0 live，输入按 wire 行距
  跨行。psum 和 torch 参考一致；每条本地路由占自己专家里不重复的一行，其余路由是 DROPPED；payload 和 scale 都在对的位置；
  连续调用两次，`counts` 每次都回到 0。
- `test_naive_mega_moe.py` 5/5，rel_err 和第 0 步完全相同（3.953e-3 / 4.832e-3 / 4.470e-3 / 4.872e-3 / 3.863e-3）。
- 4 卡 2 层 MEGA-CHECK PASS，logits diff 0.042318（容差 0.0636）。

速度：tpr 256，20261111 镜像那台机器（「环境」），先跑一轮线上分离预热丢掉，再按 分离 → naive → 完整 交替两轮取平均，
两轮差别在 0.4% 以内。单位 us/层：

| 配置 | per_layer_us |
|---|---|
| naive 第 0 步（同一台机器） | 437.6 |
| **naive 第 1 步** | **260.6** |
| 线上分离 | 241.8 |
| 线上完整 MegaMoE | 201.9 |

naive / 线上分离从 1.81 降到 1.08。

kernel 分解（`--profile_table 1`，HIP classic graph 路径，每次调用的 us，4 个 rank 的平均）：

| 阶段 | naive 第 1 步 | 线上分离 |
|---|---|---|
| 路由映射 | 5.3（`naive_moe_route` 2.9、`naive_moe_psum` 2.4） | 9.3（`moe_g2l_lut` 1.9、`moe_route_g2l_lds` 3.4、`moe_contiguous_psum_remap` 4.0） |
| A 行换成按专家顺序 + A scale 排布 | 6.8（`naive_moe_gather`） | 5.4（`moe_fused_quant_preshuffle`） |
| dispatch（mori） | 39.5 | 39.2 |
| GEMM1 | 81.6（bf16 输出） | 80.5（epilogue 做 SiLU·mul + MXFP4） |
| act + quant | 17.3 | 在 GEMM1 里 |
| GEMM2 的 A scale 排布 | 3.5（torch permute + copy） | 在 GEMM1 里 |
| GEMM2 | 50.3 | 48.0 |
| 加权求和 + combine（mori） | 5.7 + 18.4 | 5.3 + 17.8 |
| bench 的 RMSNorm、残差和发送端量化 | 约 42 | 约 45 |

- 这两次 profile 的 per_layer_us 是 260.9 / 242.4，差 18.5 us。路由映射比线上少 4 us；差距几乎全是单独的 act + quant 和
  GEMM2 A scale 的排布（共 20.8 us），也就是第 2 步要融进 GEMM1 epilogue 的部分。其余各项都在 ±2.3 us 以内。
- 单 rank 离群值按其余 3 个 rank 算：naive rank 0 的 bench `MulFunctor` 105 us（其余 4.0–4.5），线上 rank 1 的发送端量化
  85 us（其余 2.3–2.6）。
- 默认 graph 路径下 naive 那份表丢了记录，相邻 kernel 的名字错位：每个 rank 上 GEMM1 + gather 合计都是 87–92 us，单项在
  rank 之间却差到 7 倍。所以两份都改在 classic 路径上抓（bench 说这条路径计时慢约 1%）。

### 第 2 步：SiLU·mul + MXFP4 融进 GEMM1 的 epilogue

`naive_grouped_gemm_mxfp4(..., silu_mxfp4=(tile_m2, tile_k2))`：GEMM1 的 epilogue 不再写 bf16 `[rows, 2*inter]`，直接写
GEMM2 的 A（fp4 `[rows, inter/2]`）和它的 e8m0。单独的 `act_mul_and_mxfp4_quant` 和 GEMM2 前的 `preshuffle_act_scale` 都去掉了，
每行写回从 9216 B 降到 1152 + 72 B。

- **gate / up 配对**：`naive_expert_weights` 把 `w1` 的行（和 scale）按 32 行一组重排成 16 行 gate 加同样 16 列的 up
  （`interleave_gate_up`）。WMMA 块（32 个 W 行 × 16 个 A 行）里，lane 的第 v 个值和第 v+8 个值正好是同一列的 gate 和 up，
  每个 lane 每块出 8 个激活后的列，不用跨 lane，一条 `v_cvt_scalef32_pk8_fp4_f32` 转完。线上是逐列 GUGU 交错，每块每个 lane
  只有 4 对，要两块才凑满一次 pk8 转换。
- **MX 块**：相邻两个 WMMA 块是一个 32 列的 MX 块，一半在 lane l、一半在 l^16。amax 用线上的 `emit_amax_e8m0_native_scale`
  （lane 内取最大，再 `shuffle_xor(16)`），RoundUp 规则，和第 1 步 `act_mul_and_mxfp4_quant(scaling_mode="roundup")` 相同。
  SiLU 用线上的 tanh 写法（一条 TRANS），fp4 直接从 fp32 转，不经过 bf16。
- **写回**：fp4 每个 lane 每块一条 `ds_store_b32` 进 LDS（行距 tile_n/4 + 16 B），再每个 wave 一条 TDM store，越界行由 TDM 丢掉。
  e8m0 由 khalf = 0 的 lane 按字节直接写到全局，布局就是 GEMM2 的 `[M/tile_m2][K/tile_k2][tile_m2][tile_k2/32]`（线上也是按字节
  `buffer_store`）。
- 限制：a4w4；每个 wave 的 N（tile_n / n_warp）是 64 的倍数；inter 是 tile_k2 的倍数。

正确性：
- `test_naive_grouped_gemm.py` 新增 3 个 silu_mxfp4 用例：16x64x128；tpr 256 的 32x256x256 w1x4（GEMM2 tile_m 32、tile_k 128）；
  128x256x256 w2x2（每个 wave 2 个 MX 块，GEMM2 tile_m 32、tile_k 256）。fp4 值和 e8m0 与 `act_mul_and_mxfp4_quant`
  （fp32 输入）逐字节一致，padding 行没写。原来 15 个 bf16 用例照旧通过。
- `test_naive_mega_moe.py` 的参考改成在 fp32 的 GEMM1 结果上做 act + quant（之前先舍入成 bf16，对应当时 GEMM1 的 bf16 输出）：
  5/5，rel_err 4.5e-3 / 3.4e-3 / 4.4e-3 / 4.7e-3 / 3.8e-3。`test_naive_moe_route.py` 7/7。
- 4 卡 2 层 MEGA-CHECK PASS，logits diff 0.042265（第 1 步 0.042318，容差 0.0636）。

速度：tpr 256，20261109 镜像那台机器（「环境」）。先跑一轮线上分离预热丢掉，再按 分离 → naive 第 2 步 → naive 第 1 步 → 完整
跑一轮；第 2 轮没跑。naive 第 1 步用的是 `2e3447297f` 的 `cguo/`（`/home/cguo/mega_bench/naive_step1/`）。单位 us/层：

| 配置 | per_layer_us |
|---|---|
| naive 第 1 步 | 260.5 |
| **naive 第 2 步** | **240.4** |
| 线上分离 | 242.5（预热轮 242.2） |
| 线上完整 MegaMoE | 202.6 |

- 第 2 步比第 1 步少 20.1 us，和第 1 步 kernel 分解里的 act + quant（17.3）加 GEMM2 A scale 排布（3.5）共 20.8 us 一致。
  naive / 线上分离从 1.07 降到 0.99。
- 第 1 步和三个线上配置的数和 20261111 那台机器（260.6 / 241.8 / 201.9）差 0.4% 以内。
- 结果在 `/home/cguo/mega_bench/results_naive2.tsv`，日志在 `logs_naive2/`。

### 第 3 步：mori 换成自己写的推（push）

不再用 mori：dispatch 和 combine 都换成最简单的推，即发送端把行直接写进对端的内存，接收端只读本地。接收区保持 mori 的
token-major 布局，所以第 2 步的专家计算（路由映射、gather、两个 TDM 的 GEMM、gather_reduce）一行不改。mori 的调优
（远端原子占槽、发送端的行合并、分块调度）都没有做。

> 12-09 起 combine 一侧（下面第 5–7 步：combine、barrier、reduce）换成了一个 kernel `naive_moe_combine_pull`：
> 拉，TDM 读，`comb` 区换成 `y`（gather_reduce 的输出）和 `ready`，arena 从 22.7 MiB 降到 12.7 MiB；
> tpr 256 每层 229.2 → 218.9 us。见 `NAIVE_COMBINE_PLAN.md`。本节描述的是推的版本（`5b30a758f`）。

每个 rank 一块 cco 对称内存（`naive_moe_p2p.arena_regions`），所有 rank 布局相同，所以 rank p 的某个区域就是
`peers[p] + 偏移`。`peers` 是各 rank arena 起点的地址表，构造时由一个 kernel 从 cco window（`lsa_ptr(p, 0)`）填一次；
其余 kernel 只拿这张表，不碰 cco，所以单卡测试可以把它指向 4 块普通显存。

| 区域（tpr 256 时的大小） | 内容 | 谁写 | 谁读 |
|---|---|---|---|
| `recv_x`、`recv_scale`（2.6 MB、164 KB） | 接收行的 fp4 和 e8m0：源 rank s 的 token t 固定在第 s × max_tokens + t 行 | 源 rank 的 dispatch | 本 rank 的 gather |
| `recv_ids`、`recv_wts`（各 28 KB） | 同一行的全局 topk id 和权重 | 源 rank 的 dispatch | 本 rank 的路由映射、gather_reduce、combine |
| `comb`（10.5 MB） | `[发来的 rank, token, hidden]` bf16：各 rank 算好的这个 token 的部分和 | 各 rank 的 combine | 本 rank 的 reduce |
| `barrier` | 每个对端最近一次推过来的 phase | 所有 rank | 本 rank |

一层（`NaiveMegaMoE.forward`）：

| 步骤 | 实现 | 说明 |
|---|---|---|
| 1. 发送端量化 | `dynamic_per_group_scaled_quant`（线上发送端同一个量化） | 写进本地 buffer，只有本 rank 读 |
| 2. dispatch | `naive_moe_dispatch`，每个 token 槽一个 workgroup | topk id 和权重写到所有 rank（token 数之后的槽写 -1，各 rank 不会留着上一层的旧行）；fp4 行和 e8m0 只写到有它专家的 rank |
| 3. barrier | `naive_moe_barrier`，1 个 wave | 每个 lane 一个对端：release，把本 rank 的 phase 推到对端的槽，等所有对端推过来，acquire |
| 4. 专家计算 | `naive_moe_experts`（第 2 步原样） | 所有接收行都当 live（`num_valid` = world × max_tokens）；没有本地专家的行只有被丢掉的路由 |
| 5. combine | `naive_moe_combine`，每个接收行一个 workgroup | 命中本地专家的行，把 gather_reduce 的结果（这个 token 在本 rank 的路由的加权和）写到源 rank 的 `comb[本 rank, token]` |
| 6. barrier | 同 3 | |
| 7. reduce | `naive_moe_reduce`，每个本地 token 一个 workgroup | 这个 token 去过的 rank 的 `comb` 行，按 rank 顺序 fp32 相加，写 bf16 |

- 固定槽位：每个 (源 rank, token) 在每个 rank 上都有自己的一行，不用 mori 那样的远端原子占槽。代价是接收区按
  world × max_tokens 行开，没有发来的行也要被路由映射扫一遍（它们的 id 是 -1 或者都不在本 rank，路由全被丢掉）。
- 跨卡可见性：推是远端 store，写它的 kernel 结束时已经落到对端；接下来的 barrier 保证对端在这之后才读。接收端的
  kernel（第 2 步原样）用普通 load 读本地，靠 kernel 边界拿到新数据，和线上 fused combine 的 reduce 同一个做法。
- 一层两个 barrier 就够：下一层的 dispatch 写对端接收区之前，本 rank 已经过了这一层的第二个 barrier，所有对端的
  gather 和 combine 都读完了接收区；下一层的 combine 写对端 `comb` 之前，本 rank 已经过了下一层的第一个 barrier，
  所有对端的 reduce 都读完了。
- 精度和 mori 那一版一样：每个 rank 先在 gather_reduce 里把本 rank 的路由加成 bf16，源 rank 再把各 rank 的 bf16 加起来
  （mori 的 bf16 combine 也是这样）。
- 限制：bias、shared expert 加法、量化 combine 都没有，碰到就报错；recv bound、下一层 id 这些提示参数忽略。
- bench 用 `--stage1_fused true --stage2_fused true`：naive 同时替换了 dispatch 和 combine，对应线上的完整 MegaMoE；
  不用 mori 的 EP，镜像自带的 mori（只用 cco）就行。

正确性：
- `test_naive_moe_p2p.py` 4/4：4 块显存假装 4 个 rank，tpr 8 / 256 / 1152（80% 的 token）和 256 全满，每个用例跑两遍，
  第二遍 token 更少。每个 rank 的接收行、id、权重都和发送端一致，token 数之后的槽是 -1；combine + reduce 的结果和
  torch 按同样顺序算的 fp32 和逐位相同，token 数之后的输出行没被写。
- 专家计算、GEMM 和路由映射的代码和第 2 步相同：`test_naive_moe_route.py` 7/7，`test_naive_mega_moe.py` 5/5，rel_err 和
  第 2 步相同（第一次因为别人占满了显存 OOM 没跑，12-02 换到 20261111 那台机器后补上）。
- 4 卡 MEGA-CHECK：2 层 PASS，logits diff 0.042265（和第 2 步相同，容差 0.0636）；8 层 PASS，0.113559（容差 0.2163），
  同一台机器上第 2 步是 0.113557、完整 MegaMoE 是 0.113869。

速度：tpr 256，20261111 镜像那台机器（「环境」，12-02 重启之后）。先跑一轮线上分离预热丢掉（241.5），再按 分离 → 第 2 步 →
第 3 步 → 完整 交替两轮取平均，两轮差别在 0.6% 以内，运行中没有外来进程。第 2 步用 `4ffb304139` 的 `cguo/` 和 mori_v2，
第 3 步和完整 MegaMoE 用镜像的 mori。单位 us/层：

| 配置 | per_layer_us |
|---|---|
| naive 第 2 步 | 240.1 |
| **naive 第 3 步** | **229.2** |
| 线上分离 | 242.0 |
| 线上完整 MegaMoE | 202.4 |

- 第 3 步比第 2 步少 10.9 us（−4.5%），naive / 线上分离从 0.99 降到 0.95，naive / 完整 MegaMoE 是 1.13。
- 第 2 步和两个线上配置的数，和以前的测量（第 2 步那次 240.4 / 242.5 / 202.6，第 1 步这台机器的 241.8 / 201.9）差 0.3% 以内。

kernel 分解（`--profile_table 1`，HIP classic graph 路径，每次调用的 us，4 个 rank 的平均）：

| 阶段 | naive 第 3 步 | naive 第 2 步 | 线上完整 MegaMoE |
|---|---|---|---|
| 发送端量化 | 2.3 | 2.4 | 没有单独的 kernel |
| dispatch | 8.2（`naive_moe_dispatch`）+ 8.4（`naive_moe_barrier`） | 42.1（mori，rank 之间 32.9–50.8） | 14.6（`tdm_compact_plan`），其余在 S1F 里 |
| 路由映射 + A 搬运 | 2.8 + 2.4 + 6.9（route、psum、gather） | 2.8 + 2.4 + 6.6 | 在 compact plan 和 S1F 里 |
| GEMM1 | 81.3 | 81.5 | 91.8（S1F：dispatch + GEMM1 + act + quant） |
| GEMM2 | 50.1 | 50.4 | 53.7（epilogue 乘权重，直接写到对端） |
| 加权求和 | 5.8 | 5.7 | 在 GEMM2 里 |
| combine | 14.7（`naive_moe_combine`）+ 8.4（barrier）+ 4.0（`naive_moe_reduce`） | 18.3（mori） | 6.9（sync）+ 3.9（reduce） |
| bench 的 RMSNorm 和残差 | 38.6 | 38.3 | 38.6 |

- 专家计算（路由映射到加权求和）和第 2 步的差别都在 0.3 us 以内。
- dispatch 加 barrier 16.6 us，是 mori 的 40%。combine 一侧 27.1 us，比 mori 多 8.8 us：每个命中本地专家的接收行都要推
  一整行 bf16（10 KB）回源 rank，之后还有一个 barrier 和一个 reduce。barrier 的 8.4 us 里包括等最慢的对端（rank 之间 7.6–9.3）。
- 按表算第 3 步比第 2 步少 16.7 us，实测少 11.0 us（这两次 profile 的 per_layer_us 是 229.4 / 240.4）。第 2 步那份表丢了约 7%
  的记录（完整 MegaMoE 那份也是），每次调用加起来 250.4 us，比它的 per_layer_us 还多 10 us，mori dispatch 在 rank 之间
  差到 1.5 倍，所以 mori 的 42.1 us 不能直接相减，以 per_layer_us 为准。第 3 步那份记录完整，加起来 233.8 us。
- 和完整 MegaMoE 的差距（表里 24.5 us，计时 26.8）：dispatch 一侧（发送端量化 + dispatch + barrier + 路由映射 + gather +
  GEMM1）112.3 对 compact plan + S1F 106.4，只差 5.9；combine 一侧（GEMM2 + 加权求和 + combine + barrier + reduce）82.9 对
  GEMM2 + sync + reduce 64.4，差 18.6。所以 tpr 256 上第 5 步（GEMM2 直接写对端）能拿回的比第 4 步多。

#### 先试过的拉（pull），没有保留

第 3 步先做过一版拉的（代码没有留在提交历史里）：每个 rank 把自己的 token 写进 arena，GEMM1 按行地址表（`a_rows`）直接从 token 所在的卡读 A，
A 不走 TDM，改成每个 lane 同步 load 再写 LDS；combine 也是源 rank 从对端读结果。精度 PASS（2 层 logits diff 0.042245），
但 tpr 256 是 412.7 us/层（第 2 步 239.5，完整 MegaMoE 203.2），GEMM1 从约 80 us 涨到 240 us。原因：

- 远端读要等：每个 K tile 都等一次跨卡往返；推是远端写，发出去就不用等。
- 同一行要被 18 个 N tile 的 workgroup 读，拉的话每个都跨卡读一遍；推一次到接收端显存，之后 18 个都读本地（L2 共用）。
  tpr 256 时 rank 0 一层的跨卡流量：拉约 66 MB（1346 条远端路由 × 18 × 2720 B），推约 1.7 MB（约 256 × 2.5 行），差约 40 倍。
- 远端行没法直接推进对端的 VGPR 或 LDS（它们没有全局地址），推的目的地只能是对端显存，所以接收端照旧 TDM 读本地。

### 后续步骤

每一步都用 `bench_naive_mega_moe.py` 在 97 专家表的 tpr 上测，和线上同一层级的配置比：

1. **路由映射换成 kernel**（已完成，见「第 1 步」）：route + psum + remap（线上 `moe_route_g2l_lds` +
   `moe_contiguous_psum_remap`），A 搬运和 A scale 排布合成一个（线上 `moe_fused_quant_preshuffle`）。
2. **SiLU·mul + MXFP4 融进 GEMM1 的 epilogue**（已完成，见「第 2 步」；`README.md` 后续方案第 9 条）：GEMM1 每行写回从 9216 B（bf16，2×inter 列）
   降到 1224 B（fp4 + e8m0），去掉单独的 act + quant，scale 直接写成 GEMM2 要的 (M tile, K tile) 布局，去掉 GEMM2 前的
   torch 排布。tpr 256 上这两项共 20.8 us，做完预计和线上分离持平。
3. **mori 换成自己写的推**（已完成，见「第 3 步」）：dispatch 推到对端的 token-major 接收区，combine 推回
   源 rank 再求和，专家计算不变。tpr 256 从 240.1 降到 229.2 us/层，和完整 MegaMoE 还差 26.8。
4. **dispatch 融进 GEMM1**：先做 compact plan（各 rank 交换每个 (rank, 专家) 的计数，发送端算出每一行在接收端的位置），
   发送端直接写进 GEMM1 要的按专家排好的布局，按 tile 置 flag，GEMM1 等 flag 后照旧 TDM 读本地，去掉接收端的路由映射和
   gather。对齐 #5899 的 S1F。
5. **GEMM2 的 epilogue 直接写对端**：结果按权重乘好推到源 rank 的槽里，源 rank 只做求和（线上 `stage2_fused` 的
   P2P scatter + reduce），去掉单独的 gather_reduce 和 combine。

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
| [#8880](https://github.com/ROCm/aiter/pull/8880) | open | compact plan 每次 TDM store hist 行之前，每个 wave 先 `flush_lds_store`（#8737 的 workaround；早一版是重新写行头，已去掉）（正确性修正） | — | 回归检查 |
| [#8054](https://github.com/ROCm/aiter/pull/8054)、[#8053](https://github.com/ROCm/aiter/pull/8053) | open | e96 中间档调优行（接收 4097–5376）和 e32 draft 行；同一个 2 次幂档位内允许多行调优 | — | 对应档位单测 |

4 卡机器上不复现：#8731、#8189、#8186（EP8 / EP16 / DEP8），#8092（DSR1 的 shape）。

### #5899 之前已合入、属于这次测量的一部分

#6430（MegaMoE gfx1250 重构和 stage 开关）、#6564（S1F：dispatch 和 GEMM1 融成一个 kernel）、#7315（S1F 默认开启）、
#7501（MX combine 每个 chunk 带自己的 scale 行）、#7661（combine reduce 里直接加 shared expert 输出）、
#7664（bf16 combine reduce 直接读输入）、#7726（grouped MoE prefill 优化）。

### 顺序

1. #5899 的其余点：97 专家表已完成，EP4 96 专家已完成，其余见「复现：#5899 的其余数据」。
2. #7921：96 专家 tpr 512（214.7），prefill tpr 16384 / 32768（1654 / 3111）。
3. #7960：`test_moe_ep.py` 单测 GEMM，和它的表对照。
4. #8728：端到端收益最大的未合入 PR，做 `AITER_MOE_LOC` A/B。要用 96 专家（`--fused_shared_experts 0`）：
   97 专家的权重放置不了，LOC=0/1 没有差别，见下一节。
5. #8667：补上作者没做的 4 卡测量。

### 各 PR 对 naive 版本的适用性（12-11）

逐个读了上面各 PR 的 diff（合入的看 commit，未合入的看 `refs/pr/N`），看哪些能用于 naive 继续优化或扩展。
naive 现在的结构见 `README.md` 4.4 节：plan 融合量化、hist 行用带 tag 的 TDM 整行写；GEMM1 非 persistent，
前 64 个 WG 是 producer，b2、gm8、b_first，tile 按 flag 等待；GEMM2 scatter；一个 combine kernel；只有 bf16 combine。

#### 1. 必须修：LDS → TDM 读到旧数据（#8880，依赖 #8737）

- 现象（#8880）：DSV4.1 Flash EP4 serving 间歇 hang。一张卡停在 compact plan 等对端的 hist 行：行的第一个 32-dword
  块没有 tag（原始计数），其余块是当前 tag。发送方在 TDM store 之前已经打了 tag、`s_wait_dscnt 0`、barrier。
- 原因：gfx1250 上 DS store 之后用 TDM 读 LDS，可能读到旧数据，根因不明。#8737 的 workaround 是 `flush_lds_store`：
  每个 wave 在 barrier 前对自己的一个 scratch dword 做 5 次故意 bank 冲突的 ds_store 再 ds_load 一次。
  #8737 同时修了 GEMM epilogue 里同样原因的数据损坏。
- naive 有同样的写法：
  - `naive_moe_plan.py:264-275`：4 个 wave 写 `row[tid] = tag | count`，`gpu.barrier()`，再 TDM store 整行。
    对端 `max_iters=0` 会一直等，其余卡也会卡在后面的等待上。
  - `naive_grouped_gemm_mxfp4.py:607`：GEMM1 的 silu_mxfp4 epilogue 和 GEMM2 的 scatter epilogue 都是
    DS 写 C tile、barrier、TDM store / gather-store。出错时不会 hang，而是悄悄写错行。
  - 不受影响：producer（TDM load 直接 TDM store，中间没有 DS store）；combine（不用 TDM）。
- 本分支基于 11-30 11:35 的 main，#8737 在同一天 17:23 合入，所以 naive 和这次对比的线上 full 都没有 flush。
  到目前为止多次输出 bitwise 一致；#8880 说它只在 serving 并发 replay 下偶尔出现。
- 改法：拿到 `flush_lds_store` / `get_flush_lds_size`（rebase 或只搬这两个函数），在上面三处 barrier 之前让每个 wave
  都调一次（flush 只对调用它的 wave 自己写的数据有效）。代价：每个 wave 6 条 DS 指令，LDS 多约 1 KiB scratch。

#### 2. 小改动，可以直接试

| 来源 | 线上有、naive 没有 | 判断 |
|---|---|---|
| #7921 `prefetch_kernel_code` | 一次 launch 只把 kernel 前约 32 KiB 预载进指令 cache，被别的大 kernel 挤掉后尾部要冷读。线上 GEMM2、S1F 的 kernel 名都带 `_ipf`；helper 已在 `gemm_common_gfx1250.py:128` | 先 dump naive 的 ISA 看代码大小，超过 32 KiB 才有用。GEMM1 带 producer，最可能超 |
| tpr 256 调优行的 `tdm_b_th=1` | 线上 GEMM2 是 `t32x512x128_..._bth1_epscatter_..._ipf`，B 的 TDM load 带 cache hint 1；naive 用默认 `TensorLoad()`（`naive_grouped_gemm_mxfp4.py:350`）。#8728 提到新 main 的 S1F GEMM1 在 tile_m 32 档也开了 bth1 | 一个参数。GEMM2 53.9 对 53.5 us，bth1 和 ipf 是两边 kernel 名里仅剩的差别 |
| #7664 | naive combine 的结构已经一样（每 lane b128 直读、topk 个 load 先发完、fp32 累加、grid = tokens），只差线上读 slot 用 `nontemporal=True` | combine 11.9 对 11.7 us |

#### 3. 潜力最大、工作量也大：#8728 IOD 本地权重

- 机制：16 KiB 块在哪个 IOD 由 `a14^a17^a20` 加每 2 MiB 页的 phase 决定（phase 运行时探测一次）；workgroup b 在
  IOD `((b+c)&7)>=4`，c 从 HW_ID2 读（`launch_rotation`）。权重按 256n×128k 的块重排，每块只在一个 IOD 上；
  GEMM 查表（`unit_offsets`）得到 B / B-scale 的地址，按 IOD 分任务（`domain_tile`）。
- 数据：端到端 DEP4 c128 +3.1%、c512 +7.0%；已放置的权重上，S1F claim 改固定步长 tpr 192 196.5 → 183.1 us/层，
  每 XCC 一个队列 184.9 → 179.4。没有 tpr 256 的 LOC=0/1 直接对比。
- **97 专家不生效**：`place()` 要 `E × (N/256) × (K/128)` 被 32 整除（scale 填满整数个 granule pair）。

  | 专家数 | W1（N 4608，K 5120） | W2（N 5120，K 2304） |
  |---|---|---|
  | 96 | 69120，整除 | 34560，整除 |
  | 97 | 69840，余 16 | 34920，余 8 |

  97 专家时两份权重都打 "stays unplaced"，保持原布局。
- naive 要用：tile 都在 `readable()` 范围内（GEMM1 1 列 × 2 个 k 块，GEMM2 2 列 × 1 个 k 块）。要改三处：
  用 `place()` 重排权重；B / B-scale 的 TDM 地址改查表；workgroup → IOD 的调度和 gm8 swizzle、shared 优先、
  按 tile 的 flag 一起重新设计。naive 自己控制重排，可以给 scale 补空块绕过 97 不整除。前提 SPX + NPS1。
  先在 96 专家上跑线上 A/B，看 tpr 256 能拿多少再决定。

#### 4. 扩展到别的 tpr / 配置时用得上

- #7921 `defer_c_wait`：只在 GEMM2 persistent、tile_m > 32、buffer > 2 时生效，tpr 256 线上也没开。naive GEMM2
  非 persistent，没有下一个 tile 可以藏这次等待。tpr ≥ 512 时先把 GEMM2 改成 persistent 再加（tpr 512 GEMM2 57.6 → 55.2）。
- prefill（#7921 / #7726，接收 ≥ 65536）：producer 写 M16 打包 A，GEMM1 256³、2×2 wave。现成的坑：
  #8889（storecnt 6 位，V4-Pro 打包 A 一次 61 个 store 溢出）、#8540（1x4 的 256 tile 放不进固定 VGPR 分区）、
  #7973（M256 的 wave 布局）。
- #7315：线上默认接收 > 4096 不走 S1F。naive 扩到大 tpr 时保留 4.3 的分离路径，按接收量切换。
- #7661 `shared_add`：shared expert 不融合时（96 专家）在 combine 累加里加上 shared 的输出，结果和事后再加 bitwise
  一致；`shared_ready` event 让 shared 在旁路 stream 上并行。naive combine 每 lane 多一个 b128 load，改动小。
- #7501：线上 fp4 / fp8 combine 把 scale 放在每 256 个特征后的一条 128 B line 里，因为跨卡写半条 line 很贵。
  naive 只有 bf16 combine，线上 tpr 256 也是 bf16，优先级低。同样的问题在 naive producer 上也有：a_scale 是单独
  数组，每行 160 B，跨卡写时每行写出半条 line；线上是 payload 和 scale 在一起的 2816 B 整行。GEMM1 只差 0.2 us，空间不大。
- #8670 / #8724：MI450 A0（gfx1250-strict）没有 fp4 WMMA，a4w4 kernel 输出 NaN，naive 的 a4w4 GEMM 也一样。
  要上 A0 就让 plan 量化成 fp8，走 naive 已有的 a8w4，并用 `get_gfx_runtime()` 判断架构。

#### 5. 不适用，或已经继承

- #8667：动机是 plan 在旁路 stream 上和上一层 GEMM 重叠时，等待别占着 wave 和 LDS。naive 的 plan 在主 stream，
  下一层路由依赖这一层输出；作者说不需要等时总延迟多约 6 us，tpr 256 只会更慢。
- #7960：超出范围回退到最大档位已在 HEAD，naive 用同一个 `_find_grouped_config`，自动继承。
- #8053 / #8054：档位中间的调优行（还没有 CSV 用）和 32 专家 draft 的行（naive 不跑 draft）。
- #8157：线上非 S1F 的 A-preshuffle 路径，naive 没有。
- #8600 / #8678：AOT 缓存，只影响首次编译和 eager 的 host 开销，graph 计时不变。
- #8091：mori 相关，naive 不用 mori。
- #6430 / #6564：naive 4.4 本身就在复现它们。

建议顺序：第 1 部分 → 第 2 部分（三个参数，一次 4 卡 kernel 表看效果）→ 第 3 部分先跑 96 专家的线上 LOC A/B。
