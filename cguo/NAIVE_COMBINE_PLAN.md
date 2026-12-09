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

### Step 1：arena（`naive_moe_p2p.arena_regions`、`NaiveMegaMoE._build`）——已完成

- `_expert_out`（原来是普通显存，`naive_mega_moe.py` 第 259 行）挪进 arena，新区域 `y`：`[world × max_tokens, hidden]` bf16，
  10.5 MB。gather_reduce 直接写到这里，对端才能读。
- 新增 `ready[world]`（int64），和现有的 `barrier[world]` 分开。
- `comb` 不再需要（也是 10.5 MB），arena 总大小基本不变；保留与否见 D3。
- 验证：数值和第 3 步完全相同，这一步只换了 gather_reduce 输出的地址。

做了什么（12-09，`ct-heliosr-2b805-c3-1`，容器 `cguo_gemm_1111`，20261111 镜像）：
- `arena_regions`：`y` 放在 `recv_wts` 后面，`ready` 放在最后（`barrier` 后面）。`comb` 先留着，第 3 步的推路径还在用它
  （D3）。tpr 256 的 arena 从 12.7 MiB 涨到 22.7 MiB。
- `NaiveMegaMoE._build`：`_expert_out` 改成 arena 里 `y` 区域的 view，`naive_moe_experts` 和 gather_reduce 的调用不变。
  `ready` 这一步还没有用到，arena 建好时整体清零。
- `test_naive_moe_p2p.py`：combine 改成从每个假 rank 的 `y` 区域读（和 `forward` 一样），而不是普通显存。

结果。旧版是 `0a34b40e6` 的 `cguo/`，拷在 `/home/cguo/gemm_repro_1111/mega/naive_step3/`，和新版同一台机器交替跑：
- 单卡 `test_naive_moe_p2p.py` 4/4 PASS。
- 4 卡 MEGA-CHECK：
  - 2 层：两版都是 PASS，0.0422646648，和 12-02 的第 3 步相同。
  - 8 层：用 bench 的 `MEGA_OUT_DUMP` 把每个 rank 的输出存下来，新旧各跑两次。4 次运行 × 4 个 rank 的输出全部逐位相同，
    logits diff 都是 0.1135591597（PASS，容差 0.216346），和 12-02 第 3 步在这台机器上的值相同。
  - 在这之前旧版还单独跑过一次 8 层（没有 dump），结果是 0.11355733。所以同一份旧代码在这台机器上出过两个值。
    0.11355733 也是 12-02 第 2 步（mori）和 `cguo_dsv41` 上第 3 步的值（上面表里的 0.113557）。`RefModel` 在 GPU 上用
    fp32 `@` 算参考，那次没有 dump，分不清抖的是设备输出还是参考。以后比数值用 dump 逐位比，不只看 logits diff。
- 计时（tpr 256，先跑一轮旧版预热丢掉，再交替两轮；第 2 轮旧版碰到外来进程重跑了一次），单位 us/层：

  | | 第 1 轮 | 第 2 轮 | 平均 |
  |---|---|---|---|
  | 第 3 步（旧） | 229.6 | 230.3 | 229.9 |
  | Step 1（`y` 在 arena） | 229.5 | 229.2 | 229.4 |

  差别在噪声以内（两个 MEGA-CHECK 8 层运行附带的计时：旧 230.1 / 230.4 / 229.4，新 230.4 / 230.3 / 229.6）。
- kernel 表（`--profile_table 1`，classic graph 路径，每次调用的 us，4 个 rank 平均，两版各跑两次）。这几次 profiler
  都丢了约 10% 的记录（calls 21 而不是 24），平均值仍然可用：

  | kernel | 旧 第 1 次 | 旧 第 2 次 | 新 第 1 次 | 新 第 2 次 |
  |---|---|---|---|---|
  | `moe_gather_reduce`（写 `y`） | 5.91 | 5.72 | 5.91 | 5.65 |
  | `naive_moe_combine`（读 `y`） | 14.73 | 14.63 | 14.70 | 14.83 |
  | `naive_moe_reduce` | 3.99 | 3.95 | 4.01 | 4.12 |
  | `naive_moe_barrier` | 8.47 | 12.68 | 14.72 | 10.77 |

  - 写 `y`（gather_reduce）、读 `y`（combine）的两个 kernel 不受影响，arena 的显存和普通显存一样快。
  - barrier 同一版前后两次就差 4–6 us，主要是在等最慢的 rank，和这一步无关；各 rank 在 6.5–18.9 之间。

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

做了什么（已完成，`build_combine_pull` / `combine_pull`，D1–D5 都按「建议」一列实现）。和上面不同的有两处：
- **等待放在每个 wave 里，没有 WG 内的 `s_barrier`**。每个 wave 里，lane p 满足 p < world、p ≠ 本 rank、token 去过 p
  时，轮询本卡的 `ready[p]`。然后每个 wave 自己做 `fence_system_acquire`。
  - 原因：acquire 只对执行它的 wave 有明确语义，这样就不用依赖"wave 0 的 `global_inv` 能不能覆盖同一个 WG 的其他 wave"。
  - 代价：每个 WG 的 8 个 wave 都要轮询，读的是本卡上最多 3 个 int64。
  - 本 rank 自己的 `y` 不用等：gather_reduce 在同一个 stream 上已经跑完。
- **token 没去过的 rank 也发 load，但地址换成本 rank 自己那一行**。这一行在本地，不用等；加的时候 select 0，
  和 `naive_moe_reduce` 一样。这样 12 个 load 都没有分支，可以一起发出。
- 对照 mori：`EpCrossDeviceBarrier1250x`（`ep_intranode_1250x.hpp` 第 2913 行，EP ≤ 8 不做 grid 会合时）是每个 block
  都给所有对端发信号、等所有对端，用的是 relaxed system store / load，不加 fence。这里只有 WG 0 发信号，
  release 和 acquire 都加了，更保守一些。
- ISA（`/home/cguo/gemm_repro_1111/mega/asm_pull/`）：
  - 发信号是 `global_wb scope:SCOPE_SYS` + `s_wait_storecnt 0x0`，再 `global_store_b64 ... scope:SCOPE_SYS`。
  - 轮询是 `global_load_b64 ... scope:SCOPE_SYS` 的循环（测试里带 `s_trap 2`），acquire 是 `global_inv scope:SCOPE_SYS`。
  - 然后 12 条 `global_load_b128`（4 个 rank × 3 段）连续发出，之后才有 `s_wait_loadcnt`。VGPR 68。
  - 第一版有两个问题。一是第 3 段的 4 个 load 被调度到前两段的加法之后，排在 `s_wait_loadcnt 0x0` 后面，等于两次跨卡往返。
    二是读对端基址（peer table）的 4 个 load 排在 acquire 之后，又多一次本地往返。
  - 改法：基址在等待之前读（peer table 是静态的），12 个 load 后面加 `rocdl.sched_barrier(0)`。VGPR 从 89 降到 68。

### Step 3：`forward`（`naive_mega_moe.py` 第 323–325 行）

- `combine(...)`、`barrier(...)`、`reduce(...)` 三行换成一行 `combine_pull(...)`。
- 读后写不用新加保护：rank p 下一层的 gather_reduce 要覆盖 `y`，得先过下一层 dispatch 之后的 barrier，那时所有 rank
  都已经跑完这一层的 pull。

做了什么（已完成）：默认走 `combine_pull`。按 D3，`NAIVE_MEGA_COMBINE=push`（在构造时读）回到推 + barrier + reduce，
同一份代码可以交替计时。bench 打印的 `# naive experts` 行带上了 `combine pull|push`。
（12-09 清理时推的路径和这个开关都删了，只留拉，见第 7 节。）

### Step 4：单卡测试（`test_naive_moe_p2p.py`）

- 4 块显存假装 4 个 rank。单卡上只能顺序 launch，第一个 launch 等不到其他"rank"的信号会卡住，所以测试由 host 先把
  每个假 rank 的 `ready` 槽填好再 launch。
- 轮询打开 `spin_until_ge_i64(max_iters=...)`：信号缺了直接 trap，不会挂死。
- 检查：和现在推 + reduce 的输出逐位相同；token 数之后的输出行没被写。

做了什么（已完成，4/4 PASS）：
- 推 + reduce 之后，在同样的行上再跑一遍拉，phase 第一遍是 2、第二遍是 3。假 rank 按 0..3 依次 launch。
- launch rank s 之前，host 只填编号比 s 大的 rank 的 `ready` 槽；编号比 s 小的，必须由它们自己的 kernel 发过来，
  缺了就 trap（`max_iters = 2^20`）。
- 检查四项：
  - 拉的结果和推 + reduce 逐位相同；
  - token 数之后的行没被写；
  - phase 没被改；
  - 两遍之后，每个 rank 的 4 个 `ready` 槽都等于这一遍的 phase。

### Step 5：4 卡验证（照 `~/mega_bench/series_naive3_push.sh` 改，开跑前同样确认没人用卡）

- MEGA-CHECK 2 层和 8 层：应该和现在完全一样，0.042265 / 0.113557（20261111 那台机器上 8 层是 0.113559，偶尔出
  0.113557，见 Step 1）。用 `MEGA_OUT_DUMP` 和推版本的输出逐位比（20261111 那台机器：`run_naive3y.sh` 的 `DUMP=1`、
  `cmp_dumps.py`）。
- tpr 256 计时：拉 → 推（现在的第 3 步）→ 完整 MegaMoE，交替两轮。
- kernel 表：新 kernel 的时间和各 rank 的分布。参照 mori 的拉式 combine 17.8 us（也包含等最慢的 rank），只是量级参考。

结果（20261111 那台机器，脚本 `/home/cguo/gemm_repro_1111/mega/run_pull.sh`，结果在 `results_pull.tsv`、`logs_pull/`、
`dump_pull/`）：
- MEGA-CHECK 2 层：拉 PASS，0.0422646648，和推相同；用 `MEGA_OUT_DUMP` 比，4 个 rank 的输出逐位相同。
  8 层没跑，等决定。
- tpr 256 计时：先跑一轮推预热丢掉，再按 拉 → 推 → 完整 MegaMoE 交替两轮，单位 us/层。
  - 这次没有等 GPU 空闲（`NOWAIT=1`）：当时另一个容器在 4 张卡上连续跑 bench sweep。
  - 每次运行都记了外来进程的采样数：预热和第 1 轮拉有重叠（16 / 20 次），其余都是 0。
  - 第 1 轮拉和第 2 轮只差 0.01，所以保留。

  | 配置 | 第 1 轮 | 第 2 轮 | 平均 |
  |---|---|---|---|
  | **拉** | 225.8 | 225.8 | **225.8** |
  | 推（第 3 步） | 230.1 | 230.2 | 230.1 |
  | 完整 MegaMoE | 202.3 | 202.3 | 202.3 |

  - 拉比推快 4.3 us/层（−1.9%），离完整 MegaMoE 还差 23.5。
  - kernel 表那两次运行（也都没有外来进程）的 per_layer_us 是：拉 225.8，推 229.8。
- kernel 表（`--profile_table 1`，classic graph 路径，每次调用的 us，4 个 rank 平均；两次都丢了约 10% 的记录，平均值可用）：

  | 阶段 | 推 | 拉 |
  |---|---|---|
  | dispatch 之后的 barrier | 11.4（一层两次 barrier 的平均） | 13.7（各 rank 19.1 / 14.2 / 15.7 / 5.7） |
  | combine 一侧 | 14.7 combine + 11.4 barrier + 4.0 reduce = 30.1 | **22.7** `combine_pull`（各 rank 20.1 / 19.4 / 28.1 / 23.0） |
  | GEMM1 / GEMM2 / gather_reduce | 81.2 / 50.4 / 5.8 | 81.8 / 50.5 / 5.7 |

  - 按表算，combine 一侧少 7.4，dispatch 之后的 barrier 多 2.3，净少 5.1，和计时少的 4.3 对得上。
    barrier 多出来的部分，是等最慢 rank 的时间在两个同步点之间挪动了。
  - `combine_pull` 22.7 比 mori 的拉式 combine（17.8）慢，而且各 rank 差得多（19.4–28.1）。这个数里包含等最慢的 rank；
    要把等待和搬运分开，得在 kernel 里打时间戳，还没做。
  - 下一步可以试 D5（hidden 拆到 2–4 个 WG，让在途的 load 更多）和 D4（TDM）。

## 拉为什么比 mori 慢（排查，12-09）

拉只是把三个 kernel 合成了一个：它同样要先同步，再去 global load，原理上不比推快。
- 推这一侧真正干活的部分是 combine 14.7 + reduce 4.0 = 18.7 us。拉在最后到达的 rank 上（基本不用等）是 19.4 us。
- 每层省下的 4.3 us 来自少了一个同步点和两个 kernel，不是拉本身更快。
- 剩下的问题是：`combine_pull` 22.7 us，比 mori 的拉式 combine 18.2 us 慢在哪。

### 1. 用已有的 kernel 表拆开这 4.5 us

同一台机器上，第 2 步（mori combine，12-02，`logs_naive3/prof_naive2_tpr256_classic.log`）和这次拉的各 rank 时间：

| | rank 0 | rank 1 | rank 2 | rank 3 | 平均 |
|---|---|---|---|---|---|
| GEMM1+GEMM2（第 2 步 / 拉） | 133.3 / 134.3 | 134.7 / 135.7 | 127.6 / 126.7 | 131.9 / 132.3 | |
| mori combine | 17.7 | **15.7** | 22.4 | 17.2 | 18.2 |
| `combine_pull` | 20.1 | **19.4** | 28.1 | 23.0 | 22.7 |

- 两次 rank 之间快慢的规律一样：rank 1 的 GEMM 最慢、最后到；rank 2 最快、等得最久。
- 用"每个 rank 的时间 ≈ 基本开销 + 它比最后一个 rank 早到多少（按 GEMM1+GEMM2 算）"去套，两边都能对上（误差约 1 us）。
  mori 的基本开销约 **15.7**，拉约 **19.4**。
- 所以 4.5 us 里约 **3.7 us 在 kernel 自身**，约 0.8 us 是这次 GEMM 的快慢差更大（8.9 vs 7.1 us），多等了一些。

### 2. mori 的 bf16 拉式 combine 怎么做

代码：`/home/cguo/mori_v2`（`74ec17cb`）`src/ops/dispatch_combine_v2/ep_intranode_1250x.hpp`，`EpCombine1250xBody` 的
`UseP2PRead` 分支（第 6065 行起）和 `EpCrossDeviceBarrier1250x`（第 2913 行）。kernel 名 `..._64x8` 是 blockNum 64 × warpPerBlock 8。

| | `combine_pull` | mori |
|---|---|---|
| 网格 | 256 个 WG，一个 token 一个 | 64 个 block × 8 个 warp；每 4 个 warp 负责一个 token，一个 warp 读一个源 rank |
| 同步 | WG 0 发信号前 `global_wb SCOPE_SYS`；2048 个 wave 每个 `global_inv SCOPE_SYS` | gather_reduce 直接写进 staging 行（`staged = false`），不做 grid 会合：每个 block 都给所有对端发信号、等所有对端，relaxed store / load，不加 fence，也不 acquire |
| 轮询 | 每个 WG 8 个 wave、每个最多 3 个 lane，不 sleep | 每个 block 只有 wave 0 的 lane 0..3，带 `s_sleep 15` |
| 读 | 每个 lane `global_load_b128` 到 VGPR | 一条 TDM（默认 cache policy）把整行 10 KB 读进 LDS，2 个 buffer 跨 token 流水（`MORI_COMB_QUAD 2`） |
| token 没去过的 rank | 读一整行本地的 10 KB | TDM 读本地 128 B 的 dummy |
| 输出 | 每个 lane `global_store` | 从 LDS 求和，再 TDM store |

### 3. kernel 里的时间戳

（12-09 清理时时间戳的代码删了，`36ff329bc` 里还有。）

- **怎么打开**：`NAIVE_PULL_STAMPS=<路径前缀>`。打开后 `build_combine_pull(stamps=True)`，每个 WG 的 thread 0 往
  `ts[phase % 64, t]` 记以下字段：
  - 6 个时间点：开始、发完信号、poll 完、acquire 完、load 全部回来、store 完成；
  - phase、rank、token 去过的 rank 的 mask。

  `close()` 时每个 rank 存成 `<前缀>_r<rank>.pt`。分析用 `/home/cguo/gemm_repro_1111/mega/ana_stamps.py`。
  打开 stamps 会多加 `s_wait_loadcnt` / `s_wait_storecnt`，对计时有一点影响。关掉时不生成任何多余代码。
- **时钟**：gfx1250 没有 `s_memrealtime`（`comm_ops.memrealtime()` 在这里编不过），所以改用 `llvm.readsteadycounter`
  （`s_sendmsg_rtn_b64 REALTIME`，`s1f_stage1._now` 也是这样做的）。
  - 频率用 `calib_steady.py` 标定：99.86 MHz，一个 tick 约 10 ns。
  - 各卡的计数器不对齐，互相差几毫秒，所以只能在同一个 rank 内比较。
- **两次运行都没能单独占卡**：第一次和别的容器的 bench sweep 重叠（foreign=16），第二次碰上 ATOM 服务
  （DeepSeek-V4.1-Flash TP4）启动（foreign=36），per_layer_us 都是 225.0–225.6。两次的拆分一致，但绝对值可能偏高。
  下表是第二次（`stamps/pull2_tpr256_r*.pt`），us，64 层的中位数：

| | rank 0 | rank 1 | rank 2 | rank 3 |
|---|---|---|---|---|
| 第一个 WG 开始 → 最后一个 WG 结束 | 18.8 | **14.3** | 25.5 | 19.1 |
| 所有 WG 开始的时间跨度 | 1.1 | 1.2 | 1.1 | 1.1 |
| WG 0 发信号（`global_wb` + store） | 0.9 | 0.9 | 1.0 | 0.9 |
| poll p50（等对端信号） | 6.5 | **1.1** | 13.1 | 6.6 |
| poll p50：要等 rank 1 的 WG / 不用等 rank 1 的 WG | 6.6 / 2.3 | – | 13.2 / 10.3 | 6.6 / 2.9 |
| acquire p50 / max（`global_inv SCOPE_SYS`） | 1.0 / 5.0 | 0.8 / 5.1 | 1.0 / 5.1 | 0.9 / 5.1 |
| 最后一个 WG 做完 acquire 的时刻 | 12.3 | 7.1 | 19.0 | 12.6 |
| load p50 / max | 7.4 / 10.7 | 7.7 / 10.5 | 7.0 / 10.2 | 7.2 / 10.5 |
| store p50 | 0.4 | 0.4 | 0.4 | 0.4 |

1. **轮询本身没有争用问题。** poll 时间按 WG 编号分成 4 段几乎一样，没有前快后慢的爬坡。
   不用等 rank 1 的 WG，2–3 us 就轮询完；要等 rank 1 的 WG 等了 6.6 us。
   所以这段是真的在等最慢的 rank 发信号（rank 1 的 GEMM 最慢），不是 2048 个 wave 互相抢；rank 1 自己的 poll 只有 1.1 us。
   怀疑点 H2（轮询）排除。
2. **发信号很便宜**（0.9 us），release fence 不是瓶颈。
3. **acquire 是 mori 没有的一笔开销**：每个 WG 的 `global_inv SCOPE_SYS` 中位数约 1 us，最长到 5 us。
   rank 1 上最后一个 WG 要到 7.1 us 才做完 acquire，拖后了它的 load。
4. **load 是最大的一块**：每个 WG 中位数 7–7.7 us，最长约 10.5 us。所有 WG 同时在读，这段受带宽限制，
   TDM 或多开 WG（D4 / D5）要解决的就是这里。
5. **WG 之外还有约 5 us。** rank 1 从第一个 WG 开始到最后一个 WG 结束是 14.3 us，干净运行的 kernel 表是 19.4 us。
   差出来的部分在 kernel 启动到第一个 WG 开始、最后一个 store 到 kernel 结束之间。
   这一点还没坐实：时间戳和 kernel 表不是同一次运行，前者还和别的进程重叠。

### 4. 下一步

- **a.** 打开时间戳，在真实 bench 里试两个变体：
  - acquire 每个 WG 只做一次（wave 0 轮询 + `s_barrier` + 一次 `global_inv`）；
  - 像 mori 那样完全不做 acquire。

  看 acquire 和 load 怎么变，并用 dump 确认输出仍然和推逐位相同。
- **b.** 同一次运行里同时出 kernel 表和时间戳，查清 WG 之外那约 5 us。
- **c.** 等 GPU 空出来再跑一遍，更新绝对值。
- 之后再按原计划做第 3 步的 4 卡 microbench（预先置好 `ready`、没有等待），试 D4（TDM）和 D5（一个 token 拆给多个 WG）。

### 5. 读改成 TDM + LDS（D4，12-09，`ct-heliosr-2b805-c3-2`；4 卡结果见第 6 节）

只换读的方式，网格（一个 token 一个 WG）、信号、求和顺序都不动，所以输出应该和 VGPR 版逐位相同。
`build_combine_pull(read="tdm")`，`NAIVE_PULL_READ=tdm` 打开（在构造时读；默认还是 `vgpr`，等验证完再切）：
- wave p（p < world）负责 rank p 的那一行。token 去过 p 时：p 不是本 rank 就由 lane 0 轮询 `ready[p]`，
  然后这个 wave 做 acquire；之后发一条 TDM（1 × 5120 bf16，`tdm_prims` 的裸地址描述符）把整行 10 KB 读进 LDS 的第 p 个槽。
  token 没去过的 rank 不读，那个槽留着不写，求和时 select 0。
- `s_wait_tensorcnt 0` 加一次 workgroup barrier 之后，8 个 wave 的每个 lane 从 LDS 读自己那 16 B × 4 个 rank，
  按 rank 顺序 fp32 加，`global_store_b128` 写 `out`。LDS 每个 WG 40 KB（动态分配）。
- 顺带的变化：acquire（`global_inv SCOPE_SYS`）只在要读对端的 wave 里做，每个 WG 最多 3 次，原来是 8 次；
  轮询只用 lane 0，原来是每个 wave 最多 3 个 lane。

ISA（只编译：`~/mega_bench/compile_pull.py`，`HIP_VISIBLE_DEVICES=-1 COMPILE_ONLY=1 FLYDSL_GPU_ARCH=gfx1250`；
结果在 `~/mega_bench/asm_pull_tdm/{vgpr,tdm}/`）：

| | vgpr | tdm |
|---|---|---|
| 读对端 | 12 条 `global_load_b128` | 1 条 `tensor_load_to_lds`（只在 wave p） |
| 等读完 | `s_wait_loadcnt` | `s_wait_tensorcnt 0` + `s_barrier_signal/wait` |
| 求和的输入 | VGPR | 12 条 `ds_load_b128` |
| VGPR | 68 | 45 |

已知的小问题：本 rank 的 `ready` 槽地址（`peer_base(peers, rank)`）被编译器挪进了轮询分支，轮询前多一次本地读。

待跑（`~/mega_bench/series_pull_tdm.sh`，GPU 空闲时）：单卡测试 → MEGA-CHECK 2 / 8 层两种读法、dump 逐位比较
（`cmp_pull_dumps.py`）→ 预热后 vgpr → tdm → 完整 MegaMoE 交替两轮 → 两种读法的 kernel 表。

### 6. 4 卡结果：vgpr vs tdm，一个 kernel vs 三个 kernel（12-09，`ct-heliosr-2b805-c3-1` 重启后，`cguo_gemm_1111`）

都是 tpr 256、8 层，3 轮交替计时（`run_pull.sh`，`NOWAIT=1`），per_layer_us。下面每种做法都过了 2 层 MEGA-CHECK
（logits_diff 0.042265），4 卡 logits 和推逐位相同。

**读的方式**（都是一个 kernel 的拉）：

| | round1 | round2 | round3 | 平均 | `combine_pull`（各 rank） |
|---|---|---|---|---|---|
| vgpr | 226.2（foreign 4） | 224.7 | 224.4 | 224.6（round2/3） | 21.1（17.4 20.1 24.4 22.6） |
| tdm | 218.5（foreign 8） | 219.2 | 219.9 | 219.6（round2/3） | **16.9**（16.1 13.2 20.9 17.2） |

- tdm 每层快 5.0 us。kernel 本身平均少 4.3 us；等得最少的 rank（基本开销）从约 17.4 降到 13.2，已经低于 mori 的拉式
  combine（18.2，基本开销 15.7，是 12-08 的数）。
- 时间戳（rank 1，等得最少）：一个 WG 从开始到数据读完的中位数没变（10.9 → 10.7），尾巴短了：最后一个 WG 读完
  14.0 → 12.1，最后一个 store 15.1 → 12.1。vgpr 每个 WG 有 8 次 `global_inv SCOPE_SYS`，最慢的要 5 us；tdm 最多 3 次。

**一个 kernel vs 三个 kernel**：pull3 = gather_reduce 写进 arena 的 y → barrier → 不带同步的拉
（没有 ready 信号、不等待、不做 acquire）。

| | round1 | round2 | round3 | 平均 | `combine_pull` | barrier（每次 × 每层次数） |
|---|---|---|---|---|---|---|
| tdm，一个 kernel | 218.2 | 219.5 | 219.5 | **219.1** | 16.6（15.7 14.4 19.8 16.2） | 13.5 × 1 |
| tdm，三个 kernel | 221.3 | 221.6 | 222.3 | 221.7 | **10.8**（10.4 11.2 10.3 11.2） | 11.7 × 2 |
| vgpr，一个 kernel | 225.0 | 225.1 | 226.2 | 225.4 | 22.3（20.3 20.6 27.0 21.5） | 15.7 × 1 |
| vgpr，三个 kernel | 224.7 | 226.8（foreign 15） | 224.9 | 约 224.8 | 12.9（10.5 13.7 13.4 14.0） | 16.0 × 2 |

- 不带同步时，TDM 拉本身要 10.8 us，4 个 rank 几乎一样；vgpr 是 12.9。纯搬数据 TDM 快约 2 us。
- tdm 下一个 kernel 比三个 kernel 每层快 2.6 us：省掉一次 barrier，kernel 里的同步又便宜（每个 WG 只有一个 lane
  轮询，最多 3 次 acquire）。vgpr 下 kernel 里的同步贵（每个 WG 8 次 acquire），省掉的 barrier 被抵消，两者一样快。
- 所以 TDM 带来的约 6 us 里，约 2 us 来自搬数据本身，约 3 us 来自 kernel 内同步变便宜，后者只有一个 kernel 才拿得到。

**推的三个 kernel 换成 TDM**（顺带测的）：combine 改成一个 wave 的 WG，TDM 读进 LDS 再 TDM 写到对端；reduce 改成
TDM 读进 LDS 再求和。

| | push | 只换 combine | 只换 reduce | 都换 |
|---|---|---|---|---|
| per_layer_us（3 轮平均） | 230.3 | 224.6 | 228.9 | 223.9 |
| combine / reduce kernel | 14.7 / 4.1 | 9.8 / 4.0 | 14.8 / 3.2 | 9.7 / 3.2 |

排名：一个 kernel 的 tdm 拉 219.1 < 三个 kernel 的 tdm 拉 221.7 < 推 + TDM 223.9 < vgpr 拉 ≈ 225 < 推 230.3。
这些实验代码（pull3、推的 TDM）没有提交，patch 在 `~/gemm_repro_1111/mega/wip_pull3_pushtdm.patch`。

### 7. 清理：只留一个 kernel 的 TDM 拉（12-09）

结论是一个 kernel 的 TDM 拉最快，所以代码只留它，并且相对拉之前的 `5b30a758f`（第 3 步，推）改动尽量少：
- `naive_moe_p2p.py`：删推的 `combine`；`reduce` 原地改成 `combine_pull`（TDM 读，结构同第 5 节）；arena 的 `comb`
  原位换成 `y`，加 `ready`；加 `lds_load`。vgpr 读、时间戳（`steady_now`、`STAMP_*`）、`went_to` 都不要了；
  `max_iters` 留着（测试里等待超时就 trap，不会挂死）。
- `naive_mega_moe.py`：`_expert_out` 放进 arena 的 `y`，删 `_comb`，`forward` 最后三行换成 `combine_pull`。
  `NAIVE_MEGA_COMBINE`、`NAIVE_PULL_READ`、`NAIVE_PULL_STAMPS` 都删了。
- `bench_naive_mega_moe.py` 和 `5b30a758f` 一样。`test_naive_moe_p2p.py`：combine + reduce 那段换成 `combine_pull`，
  和 fp32 参考逐位比，再查 `ready` 槽和 phase。
- 相对 `5b30a758f`：py 改动 +138 / −107（`36ff329bc` 是 +403 / −17），其中约 −50 是删掉的推的 combine。

验证：单卡测试 4/4；4 卡 2 层 MEGA-CHECK PASS（0.042265），logits 和推逐位相同；arena 22.7 → 12.7 MiB。

| per_layer_us | round1 | round2 | round3 | 平均 | kernel 表那次 |
|---|---|---|---|---|---|
| naive（清理后） | 218.7 | 219.2 | 218.8 | **218.9** | 218.6 |
| 完整 MegaMoE（mori） | 203.4 | 203.0 | 202.9 | **203.1** | 203.6 |

清理后 `combine_pull` 16.9 us（17.7 14.4 20.9 14.5），和清理前一样（求和改成基准 reduce 的写法，LDS 读放在
`if u < UNITS` 里，速度不变）。和完整版还差 15.8 us/层。

## 待定

| | 选项 | 建议 | 决定 |
|---|---|---|---|
| D1 合成方式 | 拉 / 推 + 按行 flag | 拉：一个 rank 只发一次信号，没有驻留卡死的问题 | 拉，一个 kernel（第 6 节） |
| D2 每个 WG 等谁 | 只等 token 去过的 rank / 等全部 4 个 | 只等去过的；平均一个 token 去 3.5 个 rank，收益小，等全部也可以 | |
| D3 旧的推路径 | 用环境变量保留 / 直接替换 | 保留，同一份代码交替计时；arena 多 10.5 MB（`comb`），测完再删 | 测完删了（第 7 节） |
| D4 跨卡读 | 每个 lane 普通 `global_load` / TDM | 先普通 load，所有段先发出再等；延迟压不住再考虑 TDM（mori 用 TDM） | TDM（每层快 5 us，第 6 节） |
| D5 一个 token 几个 WG | 1 个 / hidden 拆到 2–4 个 | 先 1 个（grid 256）；延迟藏不住再拆，让在途的 load 更多 | |

## 风险

- 跨卡读的延迟：每个 WG 至少等一次跨卡往返。grid 只有 256 个 WG 时，能藏延迟的并行度有限（D5）。
- 读到旧缓存：本卡 L2 可能留着上一层读过的对端 `y`。等到信号后的 `global_inv scope:SCOPE_SYS` 会作废它们；也可以把读改成
  系统级 load，双保险。
- 等最慢的 rank：barrier 那 9.7 us 里大部分是在等最慢的 rank，合成一个 kernel 后这部分还在，只是挪进了新 kernel。

## 数据

- `/home/cguo/mega_bench/results_naive3p.tsv`：精度、计时、kernel 表三次运行的结果；每次运行的日志和 GPU 进程采样在 `logs_naive3p/`。
  脚本：`series_naive3_push.sh`（精度和计时）、`series_naive3_push_kern_now.sh`（kernel 表）。
- Step 1（20261111 那台机器）：`/home/cguo/gemm_repro_1111/mega/results_naive3y.tsv`，日志在 `logs_naive3y/`，dump 在
  `dump_naive3y/`。脚本：`run_naive3y.sh`（旧版 `naive_step3/` 和工作区交替；`ACC=1` 精度、`DUMP=1` 存输出、
  `PROF=1` kernel 表）、`cmp_dumps.py`（dump 逐位比较，在容器里跑）。
- ISA：`/home/cguo/mega_bench/asm_p2p/`（dispatch、combine、reduce）、`/home/cguo/mega_bench/asm_barrier/`（barrier）。
- 只编译导 ISA 的做法：`COMPILE_ONLY=1`（变量名不带 `FLYDSL_` 前缀；`FLYDSL_COMPILE_ONLY` 不生效，kernel 会真的 launch），
  加 `HIP_VISIBLE_DEVICES=-1`，直接调 launcher 的 `_compile_only(...)`，`FLYDSL_DEBUG_DUMP_ASM=1 FLYDSL_DUMP_DIR=<目录>`。
