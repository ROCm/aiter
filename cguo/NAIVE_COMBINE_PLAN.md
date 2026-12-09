# naive MegaMoE：combine 从 3 个 kernel 合成 1 个

目标：naive 第 3 步（`983a1956e8`）combine 一侧的 `naive_moe_combine` + `naive_moe_barrier` + `naive_moe_reduce`
合成一个 kernel。gather_reduce、两个 GEMM、dispatch 和 dispatch 之后的 barrier 都不动。

## 背景：第 3 步的 4 卡结果（12-09，`cguo_dsv41`，tpr 256）

参数和 97 专家表相同（EP4，`--fused_shared_experts 1`，`--iters 20`）。先跑一轮第 3 步预热丢掉，再按
第 3 步 → 第 2 步 → 线上分离 → 完整 MegaMoE 交替两轮。每一轮开跑前确认 GPU 上没有进程，运行中没有别人的进程。
单位 us/层：

| 项 | 第 1 轮 | 第 2 轮 | 平均 |
|---|---|---|---|
| MEGA-CHECK 2 层 | PASS，0.042265（容差 0.063559） | | |
| MEGA-CHECK 8 层 | PASS，0.113557（容差 0.216346） | | |
| naive 第 3 步（推） | 229.9 | 229.1 | **229.5** |
| naive 第 2 步（mori，`4ffb304139`） | 239.4 | 240.1 | 239.8 |
| 线上分离（mori_v2） | 242.5 | 241.9 | 242.2 |
| 完整 MegaMoE | 202.7 | 202.3 | 202.5 |

kernel 分解（`--profile_table 1`，classic graph 路径，每次调用的 us，4 个 rank 平均）。这 3 次运行时
`aoli_pr7988_*` 容器在跑 AOT 编译（GPU use 0%），3 次的 per_layer_us 是 228.8 / 240.8 / 243.0，和上面的计时一致：

| 阶段 | 线上分离 | 第 2 步（mori） | 第 3 步（推） |
|---|---|---|---|
| dispatch 一侧 | 35.7 | 36.9 | 8.0 dispatch + 9.7 barrier = 17.7 |
| combine 一侧 | 18.0 | 17.8 | 14.7 combine + 9.7 barrier + 4.0 reduce = 28.4 |
| GEMM1 / GEMM2 | 80.5 / 48.8 | 81.3 / 51.2 | 81.5 / 50.5 |

- 第 3 步比第 2 步快 10.3 us/层，是 dispatch 一侧省 19.2、combine 一侧多 10.6 相抵的结果。
- dispatch 一侧省下来的部分：mori 的 gfx1250 dispatch（`ep_intranode_1250x.hpp` 第 1331–1424 行，EP4 走 `kCntX`）
  接收区紧密排列，发送端写 payload 前要等更低编号 rank 把计数写过来；naive 是固定槽位，发之前位置就定了。
  mori dispatch kernel 里这次等待和数据搬运合在一起，kernel 表拆不开各占多少。
- combine 一侧多出来的部分：mori 的 bf16 combine 是拉（`UseP2PRead = !EpCombinePush`，只有 fp4 / fp8 combine 才推），
  一个 kernel 里先跨卡同步（`EpCrossDeviceBarrier1250x`），再用 TDM 读对端的 staging 行、fp32 求和。
  naive 是推：结果先推到源 rank 的 `comb`，barrier 之后再读回来加，多了一个纯拷贝的 kernel 和一次本地写读。
- barrier 每次 9.7 us，各 rank 7.7–12.4，主要是在等最慢的 rank。combine 各 rank 14.6–14.8，几乎一样，不在等别人。

## 现在的 combine（第 3 步）

| 顺序 | kernel | 做什么 | us |
|---|---|---|---|
| 1 | `flydsl_moe_gather_reduce` | 每个接收行：本卡路由的加权和，写本地 `_expert_out` | 5.8 |
| 2 | `naive_moe_combine` | 命中本卡专家的行（10 KB bf16），推到源 rank 的 `comb[本 rank, t]` | 14.7 |
| 3 | `naive_moe_barrier` | 所有 rank 都推完 | 9.7 |
| 4 | `naive_moe_reduce` | `out[t] = Σ comb[p, t]`，fp32，按 rank 顺序；读满 4 行，没去过的 rank select 成 0 | 4.0 |

只有一处跨卡依赖（对端推完 → 源 rank 读），所以只有一次 barrier。同一张卡上前后两个 kernel 靠 stream 顺序。
`comb` 的读后写（下一层 combine 不能在这一层 reduce 读完前写）由下一层 dispatch 之后的 barrier 保证。

ISA（只编译不 launch，见「数据」）里看到的：
- dispatch / combine 的远端写就是普通的 `global_store_b128`，后面没有 `s_wait_storecnt`，wave 发完就 `s_endpgm`。
  写的完成靠 kernel 边界（所有 store 确认后 kernel 才算结束），加上 barrier 里 release 的 `global_wb scope:SCOPE_SYS`
  （整个缓存的写回）和 `s_wait_storecnt 0x0`，然后才写 phase。
- `copy_row`（`naive_moe_p2p.py` 第 105–111 行）每 16 B 是 load → `s_wait_loadcnt 0x0` → store，3 段串行，本地 load 的延迟
  每行暴露 3 次；多半是因为源和目的都是裸指针，编译器不敢重排。dispatch 对 4 个对端各重新 load 一遍源行。
- barrier 的 3 条 `s_wait_storecnt 0x0` 都来自源码里显式的内存序：第 156 行 `fence_system_release`、第 157 行 release store、
  第 164 行 `fence_system_acquire`（后者还有 `global_inv scope:SCOPE_SYS`）。

## 方案：拉

数据（各 rank 的 gather_reduce 输出）在 combine 开始前就算好了。所以每个 rank 只要在 kernel 开头由 WG 0 发一次
"我的数据好了"，所有 WG 等信号、读对端的行、求和，一个 kernel 做完。WG 0 先发信号、后等待，不会出现 WG 之间的循环等待。

推 + 按行 flag 也能合成一个 kernel，但同一个 grid 里有 WG 在推、有 WG 在等：grid 超过 GPU 能同时驻留的 WG 数时，
等待的 WG 可能占住位置，让还没调度的推送 WG 跑不起来，跨卡互相卡死，要改成 persistent grid 才能避免。
推留给第 5 步（GEMM2 epilogue 直接写对端）。

### Step 1：arena（`naive_moe_p2p.arena_regions`、`NaiveMegaMoE._build`）

- `_expert_out`（现在是普通显存，`naive_mega_moe.py` 第 259 行）挪进 arena，新区域 `y`：`[world × max_tokens, hidden]` bf16，
  10.5 MB。gather_reduce 直接写到这里，对端才能读。
- 新增 `ready[world]`（int64），和现有的 `barrier[world]` 分开。
- `comb` 不再需要（也是 10.5 MB），arena 总大小基本不变；保留与否见 D3。
- 验证：数值和第 3 步完全相同，这一步只换了 gather_reduce 输出的地址。

### Step 2：新 kernel `naive_moe_combine_pull`（`naive_moe_p2p.py`）

grid = 本 rank 的 token 数，每个 WG 负责一个 token t，block 256。

1. 发信号（只有 WG 0）：lane p 先 `fence_system_release`，再把 phase 写到 rank p 的 `ready[本 rank]`。这时 gather_reduce
   已经结束（kernel 边界），release 保证 `y` 先写回到对端能看到的地方。
2. 等（每个 WG）：从 `topk_ids[t]` 算出 token t 去过的 rank，对应的 lane 轮询本卡的 `ready[p] ≥ phase`，然后
   `fence_system_acquire`，再在 WG 内 `s_barrier`。
3. 拉 + 求和：对每个去过的 rank p，读 rank p 的 `y[本 rank × max_tokens + t]`。所有段的 load 先全部发出（最多 4 个 rank × 3 段），
   再按 rank 顺序 fp32 累加，写 `out[t]`。跨卡往返只暴露一次，不重复 copy_row 逐段串行的问题。
4. phase：这个 kernel 只读，不加一。phase 由这一层 dispatch 之后的 barrier 加过；`ready` 和 `barrier` 是两个区域，值不冲突。
   每层只剩一次 barrier，phase 每层加 1。
5. 数值：求和顺序和精度与现在的 `naive_moe_reduce` 相同（按 rank 顺序，fp32 加 bf16 部分和），输出应逐位相同。

### Step 3：`forward`（`naive_mega_moe.py` 第 323–325 行）

- `combine(...)`、`barrier(...)`、`reduce(...)` 三行换成一行 `combine_pull(...)`。
- 读后写不用新加保护：rank p 下一层的 gather_reduce 要覆盖 `y`，得先过下一层 dispatch 之后的 barrier，那时所有 rank
  都已经跑完这一层的 pull。

### Step 4：单卡测试（`test_naive_moe_p2p.py`）

- 4 块显存假装 4 个 rank。单卡上只能顺序 launch，第一个 launch 等不到其他"rank"的信号会卡住，所以测试由 host 先把
  每个假 rank 的 `ready` 槽填好再 launch。
- 轮询打开 `spin_until_ge_i64(max_iters=...)`：信号缺了直接 trap，不会挂死。
- 检查：和现在推 + reduce 的输出逐位相同；token 数之后的输出行没被写。

### Step 5：4 卡验证（照 `~/mega_bench/series_naive3_push.sh` 改，开跑前同样确认没人用卡）

- MEGA-CHECK 2 层和 8 层：应该和现在完全一样，0.042265 / 0.113557。
- tpr 256 计时：拉 → 推（现在的第 3 步）→ 完整 MegaMoE，交替两轮。
- kernel 表：新 kernel 的时间和各 rank 的分布。参照 mori 的拉式 combine 17.8 us（也包含等最慢的 rank），只是量级参考。

## 待定

| | 选项 | 建议 | 决定 |
|---|---|---|---|
| D1 合成方式 | 拉 / 推 + 按行 flag | 拉：一个 rank 只发一次信号，没有驻留卡死的问题 | |
| D2 每个 WG 等谁 | 只等 token 去过的 rank / 等全部 4 个 | 只等去过的；平均一个 token 去 3.5 个 rank，收益小，等全部也可以 | |
| D3 旧的推路径 | 用环境变量保留 / 直接替换 | 保留，同一份代码交替计时；arena 多 10.5 MB（`comb`），测完再删 | |
| D4 跨卡读 | 每个 lane 普通 `global_load` / TDM | 先普通 load，所有段先发出再等；延迟压不住再考虑 TDM（mori 用 TDM） | |
| D5 一个 token 几个 WG | 1 个 / hidden 拆到 2–4 个 | 先 1 个（grid 256）；延迟藏不住再拆，让在途的 load 更多 | |

## 风险

- 跨卡读的延迟：每个 WG 至少等一次跨卡往返。grid 只有 256 个 WG 时，能藏延迟的并行度有限（D5）。
- 读到旧缓存：本卡 L2 可能留着上一层读过的对端 `y`。等到信号后的 `global_inv scope:SCOPE_SYS` 会作废它们；也可以把读改成
  系统级 load，双保险。
- 等最慢的 rank：barrier 那 9.7 us 里大部分是在等最慢的 rank，合成一个 kernel 后这部分还在，只是挪进了新 kernel。

## 数据

- `/home/cguo/mega_bench/results_naive3p.tsv`：精度、计时、kernel 表三次运行的结果；每次运行的日志和 GPU 进程采样在 `logs_naive3p/`。
  脚本：`series_naive3_push.sh`（精度和计时）、`series_naive3_push_kern_now.sh`（kernel 表）。
- ISA：`/home/cguo/mega_bench/asm_p2p/`（dispatch、combine、reduce）、`/home/cguo/mega_bench/asm_barrier/`（barrier）。
- 只编译导 ISA 的做法：`COMPILE_ONLY=1`（变量名不带 `FLYDSL_` 前缀；`FLYDSL_COMPILE_ONLY` 不生效，kernel 会真的 launch），
  加 `HIP_VISIBLE_DEVICES=-1`，直接调 launcher 的 `_compile_only(...)`，`FLYDSL_DEBUG_DUMP_ASM=1 FLYDSL_DUMP_DIR=<目录>`。
