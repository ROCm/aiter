# naive MegaMoE：对齐完整 MegaMoE（第 4–6 步）

## 现状（12-09，`ct-heliosr-2b805-c3-1`，`cguo_gemm_1111`，tpr 256，`5168a1078`）

参数和 97 专家表相同（EP4，`--fused_shared_experts 1`，`--iters 20`，8 层），us/层：

| | 平均 | 来源 |
|---|---|---|
| naive：推的 dispatch + 一个 kernel 的 TDM 拉 combine | **218.9** | 和完整版交替 3 轮（218.7 / 219.2 / 218.8） |
| 完整 MegaMoE（mori） | **203.1** | 同上（203.4 / 203.0 / 202.9） |
| 线上分离（mori_v2） | 242.2 | 12-09 上午，`cguo_dsv41`，`NAIVE_COMBINE_PLAN.md` 开头的表 |

比线上分离快 23 us（0.90 倍），比完整版还慢 15.8 us（1.08 倍）。

## 差距在哪

kernel 表（`--profile_table 1`，classic graph 路径，每次调用的 us，4 个 rank 平均；日志
`~/gemm_repro_1111/mega/logs_pull/prof_{pull,full}_tpr256.log`）。单项相加约差 18 us，比实测的 15.8 多算一点。

| | naive | 完整 MegaMoE | 差 |
|---|---|---|---|
| dispatch 之前和 dispatch | 发送端量化 2.4 + dispatch 8.1 + barrier 12.4 | `tdm_compact_plan` 14.2（含发送端量化和等待） | |
| 接收端把行排成按专家 | route 2.8 + psum 2.2 + gather 6.6 | 没有（发送端已经排好） | |
| GEMM1 | 81.7 | S1F 92.4（dispatch 和 GEMM1 是同一个 kernel） | |
| **dispatch 一侧小计** | **116.2** | **106.7** | **+9.5** |
| GEMM2 | 50.4 | 53.7（epilogue 直接写对端） | |
| combine | gather_reduce 5.8 + `combine_pull` 16.9 | sync 7.0 + topk reduce 4.0 | |
| **combine 一侧小计** | **73.1** | **64.6** | **+8.5** |
| bench 自带的 RMSNorm 等 | 38.2 | 38.9 | ≈ 0 |

GEMM 本身不慢：naive 的 GEMM1 81.7、GEMM2 50.4；完整版 S1F 的 92.4 里含着 dispatch，GEMM2 的 53.7 里含着写对端
（多 3.3）。差距都在 GEMM 外面的搬运和同步。

## 完整版怎么做

- **dispatch**
  - `mega_moe_gfx1250/compact_plan.py`（`tdm_compact_plan`）：发送端把本地每条路由计数到（目标 rank，本地专家）桶，
    allgather 直方图，写出每条路由在接收端按专家排好（compact）的那一行（`tok_map`）；发送端量化也在这里。
    接收端不再跑路由映射。
  - `mega_moe_gfx1250/s1f_stage1.py`（S1F）：常驻 kernel。生产者 CTA 按 plan 的 run table 用 TDM 把行写进目标 rank 的
    `disp_out`，每写完一个 flag tile（`FLAG_M` 行）就置 `tile_flag[tile][本 rank]`；GEMM1 的消费者每个 m-tile
    只等它那几个 flag tile，没有全局 barrier。
- **combine**
  - GEMM2 打开 `enable_ep_scatter`（`mxfp4_preshuffle_gfx1250_tdm.py`）：epilogue 给每行乘上它的路由权重，
    把行写到源 rank 的 `comb_inp`。
  - `mega_moe_gfx1250/combine.py`：`ep_combine_fused_sync`（7.0，每个对端一个 lane：推 phase、等）→
    `ep_combine_fused`（4.0，每个 token 按 k = 0..topk-1 的顺序 fp32 加，转 bf16）。

## 第 5 步（先做）：GEMM2 直接写源 rank，combine 只读本地（目标 −8.5 us）

### 5a：GEMM2 的 epilogue 写对端

- 现在：GEMM2 → 本地的路由行 `[m_rows, hidden]` → gather_reduce 按 `route_rows`（(接收行, k) → GEMM 行）
  把本 rank 的路由加权求和 → arena 的 `y[接收行]` → `combine_pull` 跨卡读 `y`。
- 改成：naive GEMM2（`naive_grouped_gemm_mxfp4.py`）的 epilogue 对每个输出行乘路由权重、转 bf16，写到源 rank s
  的 `comb[t, k]`（`peer_base(s) + off_comb + (t * topk + k) * ROW_BYTES`）。
  - 每个 GEMM 行要知道（源 rank s，token t，k，权重）：路由映射（`naive_route_gather`）顺带写一张反向表
    （GEMM 行 → 接收行 × topk + k），权重从 `recv_wts` 取。
  - 写对端先用每个 lane 的 `global_store`（和 dispatch 一样），之后再看要不要换 TDM store。
  - padding 行（tile 里超出专家行数的行）不写。
- arena：去掉 `y`，加 `comb` `[max_tokens, topk, hidden]` bf16（tpr 256 是 18.4 MB，比 `y` 多 7.9 MB）。
  gather_reduce（5.8 us）不要了。

### 5b：combine 一个 kernel，只读本地

- 结构照 `combine_pull`：WG 0 先 release，再把 phase 写进每个 rank 的 `ready[本 rank]`（意思变成"我的 GEMM2 写完了"）；
  wave p 在 token 去过 rank p 时等 `ready[p]`，acquire；然后读本地的 `comb[t, 0..topk-1]`，按 k 的顺序 fp32 加，
  转 bf16 写 `out`。
- 一个 kernel 而不是 sync + reduce 两个：拉的实验里，一个 kernel 比"barrier + 不带同步的拉"每层快 2.6 us
  （`NAIVE_COMBINE_PLAN.md` 第 6 节）。
- 读本地：先每个 lane 普通 load；再试 TDM 读进 LDS（7 × 10 KB = 70 KB，比现在的 40 KB 大，要看占用）。
- 读后写：rank p 下一层的 GEMM2 写 rank s 的 `comb` 之前，要先过下一层 dispatch 之后的 barrier，那时 rank s
  已经跑完这一层的 combine。和现在 `y` 的论证一样。
- 精度：求和从"每个 rank 的 bf16 部分和相加"变成"topk 个已经乘过权重的 bf16 行相加"，和完整版 combine 是同一种做法。
  输出和现在不再逐位相同，要重新过 MEGA-CHECK。
- 跨卡流量：每个 token 约 7 行（现在约 3.5 行，读），在 GEMM2 的 epilogue 里写，可以和计算重叠。

### 验证

- 单卡测试：GEMM2 的 epilogue 写到 4 块假 arena（peers 表），combine 的结果和 torch 参考（每条路由 w·y 转 bf16，
  再按 k 的顺序 fp32 加）逐位比。
- 4 卡：2 层 MEGA-CHECK；和完整版交替 3 轮计时；kernel 表看 GEMM2 多了多少（完整版多 3.3）、combine 多少。
- 预期：combine 一侧从 73.1 降到 64 左右。

## 第 4 步：dispatch 对齐 S1F（目标 −9.5 us）

### 4a：发送端算接收端的行号

- 新的 plan kernel：本地路由按（目标 rank，本地专家）计数 → 把直方图写到所有 rank 的 arena（allgather）→
  等齐 → 每条路由的目标行 = 专家起点 + 前面 rank 的计数 + 本 rank 内的序号。发送端量化合进来。
- dispatch 按路由写：fp4 行和 e8m0 scale 直接写进接收端按专家排好的行（GEMM1 的 A 布局），同时写每行的
  （源 rank，token，k），第 5 步的 epilogue 要用。
- 去掉接收端的 route（2.8）、psum（2.2）、gather（6.6）和发送端单独的量化（2.4）。代价是 plan kernel 的计数和
  直方图交换（完整版这一项 14.2，含等待），以及按路由发送：每个 token 约 7 行 fp4，现在按 rank 去重约 3.5 行。
- 接收区按最坏情况开（world × max_tokens × topk 条路由，每个专家的起点按 tile 对齐），比现在的 world × max_tokens
  行大。tpr 越大越划算：接收端不用再扫 world × max_tokens 行。

### 4b：按 tile 置 flag，GEMM1 等 flag

- dispatch 每写完 GEMM1 的一个 M tile（或更细的 flag tile）就在目标 rank 置 flag（release + phase）；
  GEMM1 每个 M tile 读 A 之前轮询自己的 flag，acquire。去掉 dispatch 之后的 barrier（12.4，大部分是在等最慢的 rank）。
- 先做两个 kernel（dispatch、GEMM1）靠 flag 衔接。同一个 stream 上两个 kernel 是串行的，GEMM1 拿不到和
  本 rank dispatch 的重叠，只是从"等所有 rank"变成"每个 tile 只等给它送行的 rank"。要重叠就得像 S1F 那样放进
  同一个常驻 kernel；4b 先把这两种的差测清楚再定。

### 验证

- 单卡：dispatch 之后接收端按专家排好的行、scale、反向表，和现在 route + gather 的结果逐位比。
- 4 卡：第 4 步不改数值，输出应和第 5 步之后逐位相同（dump 比较）；2 层 MEGA-CHECK；计时；kernel 表。

## 第 6 步：覆盖

- 到现在都只测了 tpr 256。还要测 tpr 512–8192 和 decode 档（tpr 8 / 64，tile 16），和完整版交替。
- 8 层 MEGA-CHECK（什么时候跑由用户定）。

## 功能对齐（不影响速度，用到再做）

bias、shared expert 加法（`shared_add` / `shared_ready`）、量化的 combine wire（fp8 / fp4）、recv bound 等提示参数。
现在碰到就报错。

## 待定

| | 选项 | 建议 | 决定 |
|---|---|---|---|
| E1 顺序 | 先第 5 步 / 先第 4 步 | 先 5：改的是 GEMM2 的 epilogue 和 `combine_pull`，刚做完的拉可以直接改；4 要新写 plan kernel、改接收区布局 | |
| E2 第 5 步写对端 | 每个 lane `global_store` / TDM store | 先 `global_store`（epilogue 里行已经在寄存器），慢了再试 TDM | |
| E3 combine 读本地 | 每个 lane load / TDM 进 LDS | 两个都试，TDM 要 70 KB LDS | |
| E4 第 4 步的形态 | 两个 kernel + flag / 像 S1F 的一个常驻 kernel | 先两个 kernel，4b 测完再定 | |
| E5 旧路径 | 环境变量保留 / 直接替换 | 直接替换，代码保持最少（和 `5168a1078` 的清理一样）；对比用上一个提交跑 | |

## 风险

- 第 5 步：GEMM2 epilogue 的远端 store 会拖慢 GEMM2（完整版多 3.3 us）；跨卡写的行数翻倍。
- 第 4 步：plan 要等所有 rank 的直方图，多一次全局同步；按路由发送，跨卡流量翻倍；接收区按最坏情况开，
  tpr 大时要算显存。
- 第 5 步之后输出和现在不再逐位相同，比较基准换成 MEGA-CHECK 和 torch 参考。
