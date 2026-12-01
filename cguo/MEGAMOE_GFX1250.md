# gfx1250 MegaMoE：线上测试方式、baseline 与复现计划

目标：基于 naive grouped MXFP4 GEMM（见 `README.md`）写 MegaMoE 模式，参考线上的 `MegaMoEGfx1250`
（`aiter/ops/flydsl/kernels/mega_moe_gfx1250/mega_moe.py`）。第一步先复现线上的测速，作为之后对比的 baseline。

只关心 gfx1250。MegaMoEV2（`aiter/ops/flydsl/kernels/mega_moe/`）只支持 gfx950，不在范围内。

## 当前结论（12-01）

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
  只跑了一轮（20261109 镜像那台机器），没抓 kernel 表。
- **20261111 镜像、另一台机器**（「环境」）：第 0 步的三个速度复现了，437.6 / 241.2 / 202.0（上面 432 / 235 / 197），
  整体高 1–2.5%，比值一致。镜像自带的 mori 跑分离 recipe 会卡死，要用 mori_v2（「mori 版本」）；这台机器的 torch profiler
  默认抓不到 kernel，`--profile_table 1` 要套 `kineto_clock_fix.py`。
- **线上完整版比分离版快 19–35%**，来自两处融合：dispatch 进 GEMM1（S1F）、GEMM2 直接写对端。这是 naive 第 3、4 步的目标。
- bench 自己的 torch RMSNorm 每层 30–40 us，所有配置都有，PR 的数据里也有。

## TODO

- [ ] #5899 的其余数据还剩约 94 个点：EP2 tpr 4096 / 8192，top-7 recv cap，预填充 recv cap，EP2 kernel 分解，2 层精度，
  `6eacb1c4e` 的 61 层数据。`/home/cguo/mega_bench/series_pr.sh` 在排队，GPU 空了就从断点续跑（11-30 09:12 起 4 张卡
  被另一个容器的 ATOM 服务占着），跑完用 `summarize_pr.py` 出表填进下面。
- [x] naive 第 1 步：路由映射换成 kernel（route + psum + remap，A 搬运和 A scale 排布合成一个），目标回到线上分离版本附近。
  tpr 256：260.6 对线上分离 241.8（1.08 倍）。
- [ ] naive 第 1 步在 tpr 512–8192 上测（`/home/cguo/gemm_repro_1111/mega/run_mega.sh "512 1024 ..." 2`）。
- [x] naive 第 2 步：SiLU·mul + MXFP4 融进 GEMM1 的 epilogue。tpr 256：240.4 对线上分离 242.5（0.99 倍），一轮。
- [ ] naive 第 3 步：dispatch 换成 FlyDSL compact plan，GEMM2 的 epilogue 直接写对端，去掉 mori combine。
- [ ] naive 第 4 步：dispatch 融进 GEMM1（S1F），对齐 #5899。
- [ ] naive 在 decode 档（tpr 8 / 64，tile 16）还没测：第 0 步的扫描只覆盖了 97 专家表的 tpr 256–8192。
- [ ] 「后续复现计划」的第 2–5 项（#7921、#7960、#8728、#8667）。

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

| 文件 | 作用 |
|---|---|
| `naive_mega_moe.py` | `naive_moe_experts`（专家计算）、`NaiveMegaMoE`、`naive_expert_weights`（权重转 naive 布局）、`naive_tiles`（查调优表） |
| `bench_naive_mega_moe.py` | bench 入口，参数和 `bench_mega_moe.py` 相同 |
| `test_naive_mega_moe.py` | 单卡正确性，不走 mori：模拟 fp4 wire 的接收行，和 fp32 参考比，并检查 `num_valid` 之后的行没被写 |
| `naive_moe_route.py` | 第 1 步：路由映射 + A 搬运的 3 个 kernel（route、psum、gather）和 host 入口 `naive_route_gather` |
| `test_naive_moe_route.py` | 第 1 步的单卡正确性：和 torch 路由映射（第 0 步的 `route_map`）比 psum、每条路由的行、搬过去的 payload 和 scale |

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
# 单卡正确性：接收行数 32 / 1024 / 4096 / 4608 / 8192（tpr 8 / 256 / 1024 / 1152 / 2048 的 tile）
HIP_VISIBLE_DEVICES=0 python cguo/test_naive_mega_moe.py
HIP_VISIBLE_DEVICES=0 python cguo/test_naive_moe_route.py

# 4 卡，和 97 专家表同样的参数；在不含 aiter/ 子目录的目录下运行
PYTHONPATH=/home/cguo/mori_v2/python MORI_JIT_CACHE_DIR=/root/.mori/jit_mori_v2 \
AITER_MEGA_PLAN_PREFETCH=0 MORI_GPU_ARCHS=gfx1250 HIP_VISIBLE_DEVICES=0,1,2,3 \
torchrun --standalone --nproc_per_node=4 /home/cguo/aiter/cguo/bench_naive_mega_moe.py \
  -q a4w4_mxfp4 -e 384 -k 6 -hd 5120 -id 2304 --fused_shared_experts 1 --layers 8 \
  --stage1_fused false --stage2_fused false --dispatch_wire fp4 \
  --profile_table 0 --acc_verify 0 --warmup 3 --iters 20 -tpr 256
```

kernel 表加 `--profile_table 1`，精度加 `--layers 2 --acc_verify 1`。线上的分离版本是同一条命令换成
`op_tests/multigpu_tests/bench_mega_moe.py`。批量跑用 `/home/cguo/mega_bench/series_naive.sh`。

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

### 后续步骤

每一步都用 `bench_naive_mega_moe.py` 在 97 专家表的 tpr 上测，和线上同一层级的配置比：

1. **路由映射换成 kernel**（已完成，见「第 1 步」）：route + psum + remap（线上 `moe_route_g2l_lds` +
   `moe_contiguous_psum_remap`），A 搬运和 A scale 排布合成一个（线上 `moe_fused_quant_preshuffle`）。
2. **SiLU·mul + MXFP4 融进 GEMM1 的 epilogue**（已完成，见「第 2 步」；`README.md` 后续方案第 9 条）：GEMM1 每行写回从 9216 B（bf16，2×inter 列）
   降到 1224 B（fp4 + e8m0），去掉单独的 act + quant，scale 直接写成 GEMM2 要的 (M tile, K tile) 布局，去掉 GEMM2 前的
   torch 排布。tpr 256 上这两项共 20.8 us，做完预计和线上分离持平。
3. **gemm2 的 epilogue 直接写对端**：dispatch 换成 FlyDSL compact plan，gemm2 融合 P2P scatter + FlyDSL reduce，去掉 mori combine。
4. **dispatch 融进 GEMM1（S1F）**：即完整 MegaMoE（`s1_true_s2_true`），对齐 #5899。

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

1. #5899 的其余点：97 专家表已完成，EP4 96 专家已完成，其余见「复现：#5899 的其余数据」。
2. #7921：96 专家 tpr 512（214.7），prefill tpr 16384 / 32768（1654 / 3111）。
3. #7960：`test_moe_ep.py` 单测 GEMM，和它的表对照。
4. #8728：端到端收益最大的未合入 PR，做 `AITER_MOE_LOC` A/B。
5. #8667：补上作者没做的 4 卡测量。
