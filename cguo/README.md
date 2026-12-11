# gfx1250 naive grouped MXFP4 MoE GEMM

目标：把线上 kernel `aiter/ops/flydsl/kernels/mxfp4_preshuffle_gfx1250_tdm.py`
拆成一个可读的 FlyDSL naive 版本，再一步一步还原线上的优化，每一步都验证正确性并和线上对比速度。

## 文件

| 文件 | 作用 |
|---|---|
| `naive_grouped_gemm_mxfp4.py` | naive kernel：`build_naive_grouped_gemm`（编译期配置）、`preshuffle_weights`（权重转线上布局）、`interleave_gate_up`（w1 的 gate / up 按 16 行配对）、`naive_grouped_gemm_mxfp4`（host 入口；A 和 A scale 都按行排（`[M, K/32]`，第 4 步起）；`silu_mxfp4` 时 epilogue 做 SiLU·mul + MXFP4，见 `MEGAMOE_GFX1250.md`「第 2 步」；`scatter` 时 epilogue 乘路由权重，用 TDM gather-store 把每行直接写进源 rank 的 `comb` 槽，见 `NAIVE_ALIGN_PLAN.md`「5a / 5b」；第 4 步的 `wait`（先发 K tile 0 的 W，每个 M tile 再等 flag）、`produce`（前几个 WG 跑生产者）、`last_first`（M tile 从最后一个专家的第一个 tile 开始）、`group_m`（swizzle 每组几个 M tile），见下面「naive MegaMoE 第 4 步」） |
| `test_naive_grouped_gemm.py` | 正确性：和 torch fp32 参考对比，并检查专家之间的 padding 行没有被写 |
| `bench_vs_prod.py` | 和线上 kernel 对比速度：dsv41 Flash TP4 a4w4，按 `dsv41_flash_tuned_grouped_fmoe.csv` 的 tile / wave / num_buffers 配置 |
| `naive_mega_moe.py`、`bench_naive_mega_moe.py`、`test_naive_mega_moe.py` | 在这个 kernel 上搭的 MegaMoE（EP4 端到端），见 `MEGAMOE_GFX1250.md`「naive MegaMoE」 |
| `naive_moe_route.py`、`test_naive_moe_route.py` | naive MegaMoE 第 1 步：路由映射 + A 搬运的 3 个 kernel（gather 顺带写 GEMM2 的 row map：每行的目标 TDM 行和权重）和它们的单卡测试 |
| `naive_moe_p2p.py`、`test_naive_moe_p2p.py` | naive MegaMoE 第 3 / 5 步：替换 mori 的推的 dispatch、barrier、对端地址表，`comb` 的 TDM 行几何（`comb_scatter`），一个 kernel 的 combine（发 ready、只等去过的 rank、本地 7 行按 k 求和），和单卡测试。拉式 combine（`NAIVE_COMBINE_PLAN.md`）已被第 5 步替换 |
| `naive_moe_plan.py`、`test_naive_moe_plan.py` | naive MegaMoE 第 4 步：plan kernel（4.2，交换各 rank 每个专家的路由数，发送端算出每条路由在接收端的行；4.4 起计数整行 TDM 写、其余 WG 做发送端量化，shared expert 的片段最先发、片段按接收端派发 tile 的顺序排）、生产者（`build_producer`：按片段用 TDM 把行直接写进接收端的 GEMM1 A，再置 flag；在 GEMM1 的前几个 WG 里跑，4.3 的单独 send kernel 已删），和单卡测试（4 块显存冒充 4 个 rank，4 个 stream 同时跑；生产者在测试里单独成一个 kernel）；见下面「naive MegaMoE 第 4 步」 |

运行（容器内，在仓库根目录；不要在 `/tmp` 下运行，`/tmp/aiter` 会遮住 aiter 包）：

```bash
HIP_VISIBLE_DEVICES=0 python cguo/test_naive_grouped_gemm.py
HIP_VISIBLE_DEVICES=0 python cguo/bench_vs_prod.py --tokens 1 16 128 1024 8192 32768
HIP_VISIBLE_DEVICES=0 python cguo/test_naive_moe_plan.py
```

20261111 镜像那台机器上 torch profiler 默认抓不到 kernel，`bench_vs_prod.py` 打出 0 us，要套
`/home/cguo/gemm_repro_1111/kineto_clock_fix.py` 运行（原因见 `MEGAMOE_GFX1250.md`「环境」）。在那里复现的 T=8192（3 轮）：
gemm1 线上 130.4–134.9 / naive 128.5–136.2 us（0.98–1.01 倍），gemm2 线上 121.3–122.5 / naive 104.9–106.8 us（0.86–0.88 倍）；
gemm1 和下表一致，gemm2 的线上比下表的 115.1 慢约 6%。

shape：E=384，topk=6，gemm1 N=1152 K=5120，gemm2 N=5120 K=576；均衡路由（与 tuner 一致）。

## 已完成的优化

按实际完成顺序排列；编号沿用最初的路线图。

### step0：naive 基线
- 每个 lane 用 `buffer_load` 直接把 A / W / scale 从 global 读到 WMMA 寄存器布局，每个 workgroup 1 个 wave。
- 输出：每个 lane 直接 `buffer_store_b128` 写 bf16。
- 路由和线上一致：专家起点按 tile_m 对齐，`psum[e] = starts[e] + rows[e]`。
  - 找专家：lane 并行数 psum，`shuffle_xor` 求和，`readfirstlane` 广播。
  - grid 按最坏情况开，尾部没有活的 tile 由 `has_work` 提前退出。
- K 在 host 端补零到 tile_k 的倍数。

### step3：TDM 把 A / W / scale 从 global 搬到 LDS
- 每个操作数一个 TDM 描述符：`make_tiled_tdm_atom` + `tdm_partition` + `fx.copy`。
- 数据再用 `ds_load_b128` / `ds_load_b32` 从 LDS 读到寄存器。
- TDM 是 wave 级标量指令，`s_wait_tensorcnt` 只统计本 wave 发出的 copy，所以要再加 barrier 等其他 wave。
- gfx1250 有个 hazard：TDM 发出后紧跟分支不行，需要先插一条 `s_nop 0`。

### step2：m_warp × n_warp 个 wave
- 每个 wave 负责输出里的一块 `WARP_M x WARP_N`。
- 4 个 TDM copy 分给各个 wave（wave i 发第 i 个）。
- tile / wave / num_buffers 和线上 CSV 完全对齐。

### step4：多 buffer 流水
- LDS 里开 `NB = num_buffers` 个 stage，TDM 比 WMMA 提前 NB-1 个 K tile 发出。
- 分 prologue / steady / drain 三段；`s_wait_tensorcnt(COPIES * newer)` 只等最老的那个 tile。

### step4b：寄存器双缓冲
- 两组 fragment 寄存器：当前 K step 做 WMMA 的同时，用 `ds_load` 读下一个 K step。
- 跨 tile 时提前读下个 tile 的 step 0，每个 tile 只需一次 barrier。
- 效果几乎为 0，说明瓶颈不在这里。之后的 tile_k 探测发现真正的瓶颈是 64 B 的短行，于是做了 step1。

### step1：权重换成线上布局（(16,16) preshuffle + n32k4 scale）
- 用 `shuffle_weight(w, layout=(16, 16))`：16 行一组，组内 16 B 块号 c、行 r 的位置是 `(c*16 + r)*16`。
  - 一个 K tile 在每组内是一段连续的 `16 * tile_k/2` 字节，tile_k=128 时是 1 KB。
- 用 `shuffle_scale_n32k4(w_scale)`：32 行一组，每个 WMMA K step 128 B。
- TDM box 的变化（以 gemm2 T=16 为例；TDM 指令条数不变，变的是每行长度）：

  | 操作数 | step4b | step1 |
  |---|---|---|
  | W | 64 行 × 64 B | 4 行 × 1024 B |
  | W scale | 64 行 × 4 B | 2 行 × 128 B |

  TDM 按行发 burst，每行有固定开销，短于 128 B 的行跑不满带宽（见 `mega_moe_gfx1250/tdm_prims.py` 的 `TDM_ROW_FLOOR_BYTES`）。
- LDS → 寄存器：16 个 lane 读连续的 256 B，没有 bank 冲突。
- 效果：T=16 gemm1 78.4 → 25.0 us，权重读带宽 3.6 → 11.3 TB/s（线上 12.0 TB/s）。

### step5：epilogue 改为 LDS 暂存 + TDM store（对应线上约第 2774–2832 行）
1. 第一次 `fx.barrier()`：所有 wave 读完输入 stage 后，C 才能复用这块 LDS。
2. 每个 lane 用 `ds_store_b128` 把 8 个 bf16 写进 LDS。行距是 `tile_n + 16` 列，用来打散 bank（同线上 `STORE_PAD`）。
3. 第二次 `fx.barrier()`，然后每个 wave 发一条 TDM store（`num_warps=NUM_WAVES`，按行切分）。
   - 全局 view 是 `(rows_end - blk_m, tile_n)`，越界的 padding 行和 pad 列由硬件丢弃。
4. 最后 `s_wait_tensorcnt(0)`：TDM 读完 LDS 之后 wave 才能退出。
5. 在 epilogue 前加 `rocdl.sched_barrier(0)`。原先每行一个边界分支，天然隔开了调度区域。去掉分支后，主循环和 epilogue 成了同一个调度区域，调度器为了让 WMMA 和末尾的 cvt / `ds_store` 交错，把 WMMA 越推越晚。
   - WMMA 只碰寄存器，可以越过 barrier；`ds_load` 被 barrier 固定在原段不动。
   - 于是 `ds_load` 比 WMMA 超前的距离从 1 个 K tile 涨到 2.2 个，好几个 tile 的 fragment 同时占着寄存器。
   - 128×256×128 的 VGPR 416 → 550，每个 SIMD 从 2 个 wave 降到 1 个；128×384×256 涨到 1023 个 VGPR，并出现 scratch 溢出。

   加上 `sched_barrier` 后恢复原样。逐段数据见「epilogue 能否和最后的 WMMA 重叠」。
- 效果：大 M 的 gemm2 从慢 2.7–2.8 倍降到 1.12–1.13 倍。

### step6：A 的 LDS 行补 16 B（对应线上 `LDS_PAD_A = 16`）
- **问题**：A 在 LDS 里每行是一个 K tile，行距是 2 的幂（fp4 下 tile_k=128 为 64 B，256 为 128 B）。一条 `ds_load_b128` 里 16 个 lane 读 16 行，起始 bank 只有 1–4 种，因此有 4–16 路冲突。
- **做法**：`A_LDS_PITCH = A_TILE_BYTES + 16`，行距变成 80 B、144 B……，16 个 lane 的起始 bank 两两不同。
  - `tdm_k_tile` 加了一个 `lds_pitch` 参数：LDS 布局按 `(lds_pitch, 1)` 做 stride，atom 自动生成描述符的 pad 字段。
  - `load_act` 按新的行距读。W 已经是 preshuffle 布局，本来就没有冲突，scale 也不需要处理。
- **验证（只编译）**：A 描述符 group1 的第一个字段从 `0` 变成 `0x06D00000`，即 pad_enable=1，每 16 dword（64 B）补 4 dword（16 B）。VGPR 变化在 ±5 以内。每个 stage 的 LDS 多出 `tile_m × 16 B`，例如 T=8192 gemm1 从 68 涨到 72 KB，和线上相同。
- **效果**：收益和 A 在 LDS 读取中的占比一致。
  - T=8192 gemm1（w1×2，每个 wave 128 行）：每步 A 16 条、W 8 条 `ds_load_b128`，快了 14%（1.57 → 1.34 倍）。
  - T=32768 gemm1（w2×2）：A 8 条、W 24 条，快了 8.5%（1.13 → 1.04 倍）。
  - 大 M 的 gemm2 快 3–4%；decode 基本不变。

### step7：A scale 按 (M tile, K tile) 连续排布（对应线上 A scale 的 m16k4 预排布）
- **问题**：A scale 原来按行存（`[M, K/32]`），每个 K tile 的 TDM box 是 tile_m 行、每行只有 tile_k/32 B。例如 T=8192 gemm1 是 128 行 × 8 B，远低于 TDM 每行 128 B 的带宽下限。
  - 这个配置是 w1×2：wave 0 同时发 A（128 行）和 A scale（128 行）两个 copy，每个 tile 要处理的行数翻倍。
  - 它又只有 2 个 buffer，TDM 只能提前 1 个 tile，这部分延迟几乎全部暴露。
- **证据**（对照实验，见「剩余差距分析」）：线上改用按行存的 A scale（`row_major_ascale=1`）后，T=8192 gemm1 从 128.6 慢到 158.5 us（+23%）；其他 gemm1 行只慢 0–2%。
- **做法**：
  - 新增 `preshuffle_act_scale(a_scale, tile_m, tile_k)`：K 补到 tile_k 的倍数，排成 `[M/tile_m][Kp/tile_k][tile_m][tile_k/32]`，返回 4 维张量，用形状表明布局。和 `preshuffle_weights` 一样在 GEMM 之外做；实际流水线里由量化 kernel 直接写出这个布局，线上的 m16k4 布局也是同样的目的。
  - kernel：A scale 的 TDM 每个 M tile 只有一行（`AS_ROW_BYTES`），K tile kt 是这一行里第 kt 个连续块（`AS_BLOCK_BYTES = tile_m × tile_k/32`）。数据落到 LDS 里仍然是按行排列，`load_act_scale` 不用改。
  - host：a_scale 的形状里已经没有原始 K，所以改用 dtype 判断 a4w4 / a8w4（a8w4 要求传入 `torch.float8_e4m3fn`）。
- **验证（只编译）**：这个 box 只有一行，被编成一维 TDM 描述符（T=8192 gemm1：每个 K tile 一段 1024 B）；VGPR 不变；正确性 15/15。
- **效果**：
  - T=8192 gemm1：175.7 → 164.7 us（1.34 → 1.25 倍）；
  - T=8192 gemm2：125.3 → 122.1 us；
  - 其余行变化在 ±3% 以内，属于噪声。
  - 对照实验里同样布局的 T=8192 gemm1 测到 151.6 us，而 benchmark 单次测量是 162–165 us。两者的 ISA 只差 32 行 SGPR 写法（VGPR 都是 506）。后来在同一进程里交替跑了 3 轮，单位 us：

    | 行 | step6 | 对照实验 naive_as | step7 |
    |---|---|---|---|
    | T=8192 gemm1 | 175.7 / 180.4 / 177.5 | 162.6 / 160.3 / 152.3 | 160.2 / 158.3 / 155.9 |
    | T=8192 gemm2 | 127.6 / 127.7 / 129.8 | 126.6 / 124.9 / 127.4 | 125.4 / 125.6 / 126.3 |
    | T=32768 gemm1 | 392.8 / 391.8 / 390.9 | 389.1 / 390.1 / 388.5 | 388.8 / 388.3 / 389.7 |

    step7 和 naive_as 落在同一个范围里，是同一个 kernel。T=8192 gemm1 单次测量本身就会在 152–163 us 之间浮动，151.6 是对照实验里偏低的一次。按最小值算，step7 在这一行比 step6 快 11%（175.7 → 155.9）。

### step8：每个 wave 各发自己那一份 TDM，去掉归属分支和 `s_nop`
- **问题**：原来每个 copy 由一个 wave 发（`if wave == i % NUM_WAVES`），每个 copy 后面跟一条 `s_nop 0`，用来避开 gfx1250"TDM 后面不能紧跟分支"的 hazard。T=8192 gemm1 的主循环每个 K tile 因此有 6 个分支、3 条 `s_nop`，循环体也被切成了好几个基本块。
- **做法**：
  - `tdm_k_tile` 的 atom 用 `num_warps=NUM_WAVES`，`tdm_partition(atom, wave, make_layout(NUM_WAVES, 1), ...)`，每个操作数的 box 由所有 wave 分摊。
  - 每个 wave 每个 K tile 发 4 条 TDM（`COPIES = 4`），原来"wave 数要整除 4"的断言删掉。
  - `issue` 不再有分支，也不再插 `s_nop`。
  - 线上默认是每 2 个 wave 分一个 tensor（`num_waves_per_tensor_tdm=2`），4 个 wave 时分成两组，组之间仍有归属判断；naive 用最简单的"全部 wave 分"，完全没有分支。
- **验证（只编译）**：
  - 6 个配置的 ISA 里都没有"TDM 后紧跟分支或 label"，`s_nop` 为 0，每个 kernel 只剩 1–2 个分支（`has_work` 和循环回跳）。
  - 多 wave 配置的 VGPR 下降：128×256 w2×2 从 414 降到 378，a8w4 32×128 w1×2 从 186 降到 149。
  - T=8192 gemm1 主循环每个 K tile：分支 6 → 1，`s_nop` 3 → 0。循环体成了一个基本块，调度器自己把 `s_wait_dscnt` 从 4 拆到 10（线上 11）。VALU 从 16 变成 25，应该是每个 wave 都要算自己那份 TDM 的地址偏移。
  - 正确性 15/15。
- **效果**：naive 自身只有两行有明显变化：T=16 gemm1 25.1 → 23.3 us（−7%，追平线上），T=1 gemm1 7.3 → 7.0 us（−4%）。其余行在 ±2% 内。
  - 表里部分比值的改善来自线上这一次测得偏慢（例如 T=128 gemm2 线上 39.6 → 41.0 us）。
  - 等待粒度已经接近线上，T=8192 gemm1 仍差 1.23 倍，说明剩下的差距不在等待次数和分支上（后来 step9 找到了原因：workgroup 的发射顺序）。
- **测量方式**：这一列逐行测，每行开跑前确认没有别人的 GPU 进程，运行中每秒采样一次；出现别人的进程就作废这一行，等 GPU 空了重跑。

### step9：workgroup 按线上的分组 swizzle 发射（对应线上第 671–695 行，`TILES_PER_GROUP = 16`）
- **问题**：rocprofv3 ATT 显示，T=8192 gemm1 的 naive 有 59% 的时间卡在等 TDM，线上只有 24%。原因是 naive 的 grid 让共用同一个 A tile 的 9 个 workgroup 分散到不同的 XCD，而且在时间上相隔很远，A 在 L2 里留不住。分析见下面「Workgroup 发射顺序、XCD 与 L2」。
- **做法**：
  - grid 从二维的 (M tile 数, N tile 数) 改成一维的 M tile 数 × N tile 数。
  - kernel 开头用线上同样的公式把 block id 换算成 (m_tile, n_tile)：每 `GROUP_M = 16` 个 M tile 一组，组内 M 在内层、N 在外层，最后一组可能不满 16 个。
  - 新增 kernel 参数 `m_tiles`；A scale 的 TDM 改用换算后的 `m_tile`。
  - 共用一个 A tile 的 N 个 workgroup，编号是 j、j+16、…，`% 8` 都相同，所以落在同一个 XCD、同一个 L2 上，而且编号相邻。
- **验证**：正确性 15/15；6 个编译配置的 VGPR 不变。
- **效果**：同一进程里和 step8 交替跑 3 轮取最小值，单位 us：

  | 行 | step8 | step9 | 变化 |
  |---|---|---|---|
  | T=8192 gemm1 | 155.5 | **128.6** | **−17%** |
  | T=8192 gemm2 | 124.2 | 118.4 | −5% |
  | T=1024 gemm1 | 84.5 | 79.9 | −5% |
  | T=32768 gemm1 | 388.7 | 374.5 | −4% |
  | T=32768 gemm2 | 353.3 | 343.8 | −3% |
  | T=1024 gemm2 | 50.5 | 49.3 | −2% |
  | T=16 gemm2 | 10.1 | 10.4 | +3% |
  | 其余 5 行 | | | ±1% 以内 |

  - T=8192 gemm1 和线上的差距从 1.23 倍降到 1.02 倍（benchmark 单次测量：线上 133.1 us，naive 136.0 us）。
  - 收益大小和"A 有多大、被几个 N tile 复用"一致：gemm1 每行的 A 是 2.5 KB，复用 3–9 次，收益最大；gemm2 的 A 很小（每行 288 B），收益只有 2–5%。
  - T=16 gemm2 的 +3% 在测量噪声边缘：decode 阶段每个专家只有 1 行，W 没有复用，换顺序也不改变读取量。

### step10：按线上的规则选流水方式，decode 和两级 buffer 的配置让每个 stage 都在飞（对应线上第 1974–2044 行，`run_mainloop` 的 post-compute 分支）
- **问题**：step9 和线上的 ATT 对比（T=8192 gemm1，见下面「rocprofv3 ATT：step9 和线上的剩余差异」）显示，差距全在 K 主循环里，最大的一项是 TDM 预取少一个 tile：
  - 线上在 `tile_m ≤ 32` 或 `num_buffers ≤ 2` 时（12 行里的 10 行）走 post-compute：prologue 把 NB 个 stage 全部发满，每个 K tile 等到只剩 NB−1 个 tile 在飞，算完立刻把空出来的 stage 发成 kt+NB。
  - naive 一直是 prologue 发 NB−1 个，循环顶发 kt+NB−1，等到只剩 NB−2 个在飞。b2 的配置等于每个 K tile 都把 TDM 排空（`s_wait_tensorcnt 0`）；gemm2 每个 K tile 只有 2–4 条 WMMA，TDM 延迟几乎全部暴露。
- **做法**：
  - `REFILL_AFTER_READ = tile_m <= 32 or NB <= 2`，和线上同一条规则。
  - 这种配置下 prologue 发 NB 个 tile，然后 `wait_oldest(NB - 1)`。`compute(kt, refill=True)` 在最后一个 K step 的 WMMA 之后依次做：
    1. `s_wait_dscnt(0)` + barrier：所有 wave 都读完了这个 stage；
    2. 把 tile kt+NB 发到这个 stage；
    3. `wait_oldest(NB - 1)`：tile kt+1 已到 LDS；
    4. 读 tile kt+1 的 step 0（step4b 的跨 tile 预读保留）。
  - 每个 K tile 因此有两次 barrier，一次表示"这个 stage 可以覆盖"，一次表示"下一个 tile 已到"。`s_wait_dscnt(0)` 是显式加的：TDM 写 LDS 不会等本 wave 还没完成的 `ds_load`，单 wave 的 workgroup 又没有 barrier。
  - drain 段算最后 NB 个 tile，不再发 TDM。
  - 其余配置（只有 T=32768 两行：tile_m=128、b4）保持 step9 的写法。
- **验证（只编译）**：
  - 每行的等待都和线上相同：T=8192 gemm1 `s_wait_tensorcnt 4`（step9 是 0），T=16 gemm1（b3）是 8（step9 是 4），T=128 gemm1（b4）是 12（step9 是 8）。
  - 最终版的 ISA 在 10 行上和下表的 step10 逐字相同，在 T=32768 两行上和 step9 逐字相同。
  - 正确性 15/15。
- **效果**：同一进程里和 step9 交替跑 3 轮取最小值，单位 us：

  | 行 | step9 | step10 | 变化 |
  |---|---|---|---|
  | T=1 gemm1 | 7.0 | **5.5** | **−21%** |
  | T=1 gemm2 | 3.7 | 3.3 | −11% |
  | T=16 gemm2 | 10.5 | **9.3** | **−11%** |
  | T=8192 gemm2 | 117.8 | **105.5** | **−10%** |
  | T=16 gemm1 | 24.5 | 23.5 | −4% |
  | T=8192 gemm1 | 133.0 | 130.5 | −2% |
  | T=1024 gemm2 | 49.6 | 48.8 | −2% |
  | T=128 gemm1 | 74.7 | 74.2 | −1% |
  | T=128 gemm2 | 43.3 | 43.6 | +1% |
  | T=1024 gemm1 | 81.1 | 82.0 | +1% |
  | T=32768 两行 | | | 代码不变 |

  - benchmark 单次测量：T=16 gemm2 和线上持平（9.5 / 9.5 us），T=8192 gemm2 比线上快 10%（104.1 / 115.1 us）；T=1 gemm2、T=16 gemm1、T=8192 gemm1 也略快于线上。
  - T=128 gemm2 和 T=1024 gemm1 在交替测量里慢约 1%，在噪声边缘。单次 benchmark 里这两行的比值变成 1.09 和 1.03 倍，其中有跨 session 的漂移（线上自己这两行从 40.3 / 84.3 变成 41.1 / 82.7 us）。可能是每个 tile 多出的那次 barrier 比加深的预取更贵，还没有抓 trace 确认。
- **试过但没有保留**：
  - T=32768 两行也让每个 stage 都在飞：gemm1 373.4 → 381.2 us，gemm2 342.3 → 352.2 us，各慢 2–3%。线上这两行同样不走 post-compute（第 1975 行注释：mid-compute 更适合 prefill），它的 mid-compute 等待时也只留 NB−2 个 tile 在飞，和 step9 的结构相同。
  - 在 refill 前加 `sched_barrier(0)`，强制和线上一样先发完这个 tile 的 WMMA 再 refill。不加时，LLVM 在 T=8192 gemm1 上会把这个 tile 的 32 条 WMMA 全推到下一个 tile 的等待之后。实测加了不更好：T=1 gemm1 5.8 vs 5.5 us，T=8192 gemm1 132.2 vs 130.5 us，只有 T=8192 gemm2 稍好（104.2 vs 105.5 us）。

## 性能进度

单位 us，naive 版；最后两列是线上 kernel 和当前的 naive/线上比值（step10 那次 benchmark）。
step3 用的是 naive 自己扫出来的 tile，和线上不可比，所以表从 step2 开始。

| T | gemm | 配置 | step2 | step4 | step4b | step1 | step5 | step6 | step7 | step8 | step9 | step10 | 线上 | naive/线上 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 16x64x256 w1x1 b2（线上 sk4） | 10.6 | 8.2 | 8.0 | 7.1 | 7.1 | 7.0 | 7.3 | 7.0 | 7.3 | **5.7** | 4.5 | 1.28 |
| 1 | 2 | 16x128x128 w1x2 b2 | 3.9 | 3.3 | 3.7 | 3.4 | 3.6 | 3.6 | 3.8 | 3.7 | 3.7 | 3.4 | 3.6 | 0.93 |
| 16 | 1 | 16x384x128 w1x2 b3 | 78.8 | 77.5 | 78.4 | 25.0 | 24.8 | 25.0 | 25.1 | 23.3 | 24.1 | 23.3 | 23.5 | 0.99 |
| 16 | 2 | 16x64x128 w1x1 b2 | 19.0 | 18.7 | 19.5 | 10.6 | 10.4 | 10.3 | 10.4 | 10.3 | 10.5 | **9.5** | 9.5 | **1.00** |
| 128 | 1 | 16x128x512 w1x2 b4 | 188.6 | 161.1 | 148.4 | 83.2 | 83.1 | 79.3 | 77.3 | 78.0 | 79.3 | 78.9 | 74.1 | 1.06 |
| 128 | 2 | 16x128x128 w1x2 b3 | 82.3 | 69.9 | 71.9 | 45.8 | 45.3 | 45.4 | 45.3 | 44.5 | 42.4 | 44.6 | 41.1 | 1.09 |
| 1024 | 1 | 32x128x256 w1x2 b2 | 179.0 | 164.3 | 162.3 | 91.1 | 90.3 | 86.9 | 87.8 | 87.5 | 83.3 | 85.6 | 82.7 | 1.03 |
| 1024 | 2 | 32x128x128 w1x2 b3 | 107.7 | 96.5 | 98.6 | 69.0 | 51.3 | 50.6 | 50.7 | 49.7 | 49.6 | 48.9 | 48.4 | 1.01 |
| 8192 | 1 | 128x128x256 w1x2 b2 | 328.5 | 313.7 | 322.9 | 239.1 | 203.7 | 175.7 | 164.7 | 161.5 | 136.0 | 131.5 | 132.6 | 0.99 |
| 8192 | 2 | 128x128x128 w1x2 b2 | 307.7 | 283.6 | 292.7 | 308.2 | 130.6 | 125.3 | 122.1 | 121.1 | 117.4 | **104.1** | 115.1 | **0.90** |
| 32768 | 1 | 128x384x256 w2x2 b4 | 1406.3 | 1003.8 | 966.7 | 566.2 | 428.0 | 391.5 | 395.8 | 393.0 | 381.9 | 384.8 | 381.7 | 1.01 |
| 32768 | 2 | 128x256x128 w2x2 b4 | 1050.7 | 891.6 | 893.1 | 928.8 | 366.3 | 350.2 | 348.3 | 347.8 | 335.3 | 335.7 | 330.6 | 1.02 |

step9 和 step10 这两列是 benchmark 的单次测量，同样逐行加了保护；和上一步的精确对比以各自一节里的交替测量为准。T=32768 两行 step10 的代码和 step9 相同，两列的差别是测量波动。

每次 benchmark 之间线上本身也有 ±3% 左右的波动（例如 T=16 gemm1 线上测到过 22.7 / 23.3 / 23.6 / 23.8 us），比值的小幅变化以此为准。

## 过程中的发现

- **Occupancy 不是差距来源。** 用 clang `-Rpass-analysis=kernel-resource-usage` 对 dump 出的 IR 统计，naive 和线上每行的 VGPR、LDS、每个 CU 驻留的 WG 数几乎一样。
  - prefill 阶段每个 SIMD 只有 1–2 个 wave，T=1 / T=16 的 gemm1 填不满 256 个 CU。
  - 这些是静态值；实际 occupancy 需要用 rocprof 计数器测。
  - step6 给 A 加 padding 后，T=16 gemm1 的 LDS 从 79.7K 涨到 80.4K，每个 CU 驻留的 WG 从 4 个降到 3 个。这和线上一致（81.0K，3 个），测速上也没有看出变化。
- **线上 K tail 越界读（K=576、tile_k=128）。** `add_tdm_loads` 的 view extent 用了 `inner * K_TILES`（`mxfp4_preshuffle_gfx1250_tdm.py` 第 1028 行），没有用按 K_TAIL 截断的长度。于是最后一个 K tile：
  - A 每行多读 32 B（读进下一行）；
  - W 每个 16 行组多读 512 B（读进下一组）。

  后果：最后一个专家有行且后面的内存未映射时会 GPU fault；专家有 ≥2 行时误差 1.4–2.9%。把 A 的 pitch 补大后误差恢复到 0.2%，由此确认原因。这是 #7655（6850fe1773）引入的回退；fused_moe 的 verify 仍能通过（rel_l2 2.6e-3 → 4.2e-3）。
  - `bench_vs_prod.py` 里用 `a_row_stride_bytes` 和权重尾部补零绕开了这个问题；线上代码没有改。

## Epilogue 分析

### 输出布局和 topk 归约
- GEMM 不做 topk 求和：每个路由在 `grouped_out` 里占一行，`grouped_out` 和 GEMM 输入一样用 contiguous-M 布局。
- 以 T=16、topk=6、E=384、均衡路由为例：
  - 96 个路由，专家 e 唯一的那一行在第 16e 行；
  - `contiguous_m = min(96 + 384·16 − 6, 96 + 96·15) = 1536` 行，`grouped_out` 是 1536 × 5120 × 2 B = 15.7 MB，有效的只有 96 行（6.25%）。
- padding 行只占地址空间，不产生读写：GEMM 写回时丢掉它们，后面的 reduce 也只读有效行。真正的浪费在计算上：每个 16 行的 M tile 只有 1 行有效。
- TP 路径：gemm2 之后单独跑 `flydsl_moe_gather_reduce`（`kernels/moe_gather_reduce.py`）。
  - 每个 workgroup 负责一个 token：`out[t] = Σ_k w[t,k] · grouped_out[topids_to_rows[t,k]]`，fp32 累加，不用 atomic，结果确定。
  - 开 `doweight_stage1` 时权重改在 gemm1 里乘，gather 权重全为 1。
- EP 路径：gemm2 的 epilogue 先乘路由权重再截断成 bf16，再用 TDM gather-store 直接写进目标 rank 的 combine buffer；combine 只做不加权求和。
- 为什么不在 GEMM 里求和：同一个 token 的 6 个结果来自 6 个专家、6 个不同的 workgroup，只能靠 atomic 或跨 WG 同步。
- 两个 benchmark 都只测 grouped GEMM，不含 reduce。

### 为什么先写 LDS 再用 TDM 写回
LDS 在这里起换布局的作用：把 WMMA 累加器布局（lane = 行，每个 lane 一次拿 8 列）换成行主序。主要收益在写回粒度。
以 T=32768 gemm2（128×256，w2×2）为例，每个 WG 输出 64 KB：

| | 每个 lane 直接 `buffer_store_b128` | LDS + TDM |
|---|---|---|
| 写全局的指令 | 4 wave × 32 条 | 4 条（每个 wave 1 条） |
| 内存系统看到的写段 | 2048 段 × 32 B（每条指令写 16 行各 32 B，行距 10 KB） | 128 行 × 512 B |
| 128 B cache line | 由 4 条不同指令拼满 | 一次写满 |

次要收益：
- 向量内存指令和地址计算少了，逐行边界分支（exec mask）也没有了；
- padding 行和 pad 列由 TDM 越界裁剪；
- TDM 是异步 DMA。

多走一步 LDS 代价小：
- 每个 CU 的 LDS 带宽远高于它能分到的 HBM 带宽；
- 行距补 16 列，`ds_store_b128` 达到 b128 写入的下限（不补是 16 路冲突）；
- C 复用输入 stage，只有 C 比 stage 大时 LDS 才变大。step5 时 128×128 从 34 涨到 36 KB；step6 给 A 补 padding 后，stage 本身变成 38 KB（和线上相同），C 不再额外占 LDS。

实测：T=32768 gemm2 写回 2.01 GB，kernel 929 → 366 us，按写回量算的带宽下限 2.17 → 5.5 TB/s。
收益和"输出字节 / 计算量"成正比：

| 场景 | 效果 |
|---|---|
| gemm2（N=5120，K=576） | 受益最大 |
| gemm1（N=1152，K=5120） | 次之 |
| decode | 基本不变 |

### 代码分段（`naive_grouped_gemm_mxfp4.py` 第 397–439 行）
例子：128×256×128，w2×2，`WM_REP = WN_REP = 4`，`ACC_LEN = 16`，`C_PITCH = 272`。

1. **第 398–401 行，`sched_barrier(0)` + 第一次 barrier。**
   - 累加器布局：lane l 是第 l%16 行；值 v 是第 `(v//8)*16 + (l//16)*8 + v%8` 列。
   - `sched_barrier` 只约束编译器的调度，不生成指令。
   - barrier 保证所有 wave 读完输入 stage 后，C 才覆盖它：C 占 128×272×2 = 68 KB，落在 102 KB 的 stage 区开头。
2. **第 402–409 行，寄存器 → LDS。**
   - 每个 WMMA 块：fp32 → bf16（8 条 `v_cvt_pk_bf16_f32`）；按 f=0/1 各取 8 个值，`ds_store_b128` 写到 `(row*C_PITCH + col)*2`。
   - 例：wave 3、lane 21，`wm=1, wn=2, f=1` → row 85，col 216，字节偏移 46672。
   - 每个 wave 32 条 `ds_store_b128`。padding 行也照写，没有分支。
3. **第 410 行，第二次 barrier。** TDM 按行分给各 wave（wave w 负责第 32w–32w+31 行、全部 256 列），和计算时的 2×2 分块不同，所以必须等所有 wave 写完。
4. **第 412–422 行，全局 view。**
   - `bf16_ptr`：`ptr_arg` 传进来的指针只按 1 B 对齐，所以显式造一个 16 B 对齐的 bf16 指针。
   - view 形状是 `(rows_end - blk_m, tile_n)`，行数是运行时值：decode 时为 1，prefill 时 ≥128。
   - 列数 256 小于 LDS 行宽 272，所以 pad 列会被丢弃。
5. **第 423–427 行，TDM store atom。** box 为 `(tile_m, C_PITCH)`；LDS 布局是紧密的，不需要 TDM pad 字段；`num_warps=NUM_WAVES` 让每个 wave 负责 32 行。
6. **第 428–433 行，LDS view。** 从 LDS 偏移 0 开始，带一个长度为 1 的 stage 维，形状和读取路径的 `(box, NB)` 一致。
7. **第 434–437 行，`tdm_partition`。** 用 `wave` 选出本 wave 的 32 行：全局地址和 LDS 地址都按 32 行偏移，每个 wave 的有效行上限是 `max(0, rows_end − blk_m − 32·wave)`。
8. **第 438–439 行，发 store + 等待。**
   - 每个 wave 1 条 `tensor_store_from_lds`。
   - `s_wait_tensorcnt(0)`：TDM 读完 LDS 前 wave 不能退出。这条等待紧跟在 TDM 后面，也顺带满足了"TDM 后不能紧跟分支"的 hazard。

### 编译后的 TDM store 描述符（128×256 w2×2，从 LLVM IR 解出）

| 字段 | 值 | 含义 |
|---|---|---|
| data_size | `1<<16` | 元素 2 B（bf16） |
| tensor_dim0 | 256 | 全局每行有效列数，第 256–271 列丢弃 |
| tensor_dim1 | `max(0, rows_end − blk_m − 32·wave)`（运行时） | 越过专家有效行的行丢弃 |
| tile_dim0 | 272 | 每行从 LDS 读 `C_PITCH` 个元素 |
| tile_dim1 | 32 | 每个 wave 32 行 |
| stride | 5120 | 全局行距 N |
| LDS 地址 | `lds + wave × 8704` 个元素 | 32 行 × 272 |
| 全局地址 | `c + (blk_m·N + blk_n)·2 + wave·32·10240` B | |

每个 wave 的 epilogue：128 条 cvt、32 条 `ds_store_b128`、2 次 barrier、1 条 `tensor_store_from_lds`、1 条 `s_wait_tensorcnt`。

### epilogue 能否和最后的 WMMA 重叠
不需要等所有 WMMA 算完，硬约束只有两条：
1. 块 (wm, wn) 的 cvt 只依赖这一块最后一条 WMMA 的结果，由硬件按寄存器依赖等待；
2. 写 LDS 前所有 wave 的 `ds_load` 都要完成（第一次 barrier）。WMMA 只读寄存器，barrier 等的是 `ds_load`，不是 WMMA。

现在已有的重叠：
- `sched_barrier` 只决定发射顺序。WMMA 流水执行，barrier 不等它的结果。
- epilogue 处理块的顺序和 `mma_step` 一样，最早用到的 `acc[0][0]` 是最后一个 K step 里最早发出的 WMMA，`acc[3][3]` 留到最后。
- 这个配置每个 SIMD 有 2 个 wave，一个做 epilogue 时矩阵单元可以给另一个用。
- 真正串行的是两次 barrier（等 WG 内最慢的 wave）和最后的 `s_wait_tensorcnt`。

不加 `sched_barrier` 会怎样：编译器把 WMMA 挪到 epilogue 的 barrier 之后，和 cvt / `ds_store` 交错。这说明 WMMA 越过 barrier 是合法的，但这种推迟会沿着主循环一路往前传导。

统计方法：对 128×256×128 w2×2（K=640，5 个 K tile）编译两版 ISA，按 `s_barrier` 切段，再从后往前推活跃寄存器。
每次主循环 barrier 表示"tile k 已在 LDS"。每个 tile、每个 wave 有 28 条 `ds_load`（104 个 VGPR）和 16 条 WMMA；"超前"指截至这一段，`ds_load` 比 WMMA 多做的 tile 数。

| 段 | 读的 tile | 有 `sched_barrier`：ds_load / WMMA，超前 | 没有：ds_load / WMMA，超前 |
|---|---|---|---|
| 第 0 次 barrier 后 | tile 0 | 28 / 0，1 | 28 / 0，1 |
| 第 1 次后 | tile 1 | 28 / 16，1 | 28 / 16，1 |
| 第 2 次后 | tile 2 | 28 / 24，0.5 | 28 / 4，1.75 |
| 第 3 次后 | tile 3 | 28 / 16，0.5 | 28 / 12，2.0 |
| 第 4 次后 | tile 4 | 28 / 24，0 | 28 / 13，2.2 |
| epilogue（第 5 次后） | — | WMMA 0，cvt 128，store 32 | WMMA 35，cvt 120，store 32 |
| 活跃 VGPR 峰值 | | 396 = 累加器 192 + fragment 181（约 1.7 个 tile） | 537 = 累加器 256 + fragment 275（约 2.6 个 tile） |

- **`ds_load` 不会动**：它不能挪到"tile k 已到 LDS"的 barrier 之前（数据还没到），也不能挪到下一个 barrier 之后（那之后这个 stage 会被下一个 TDM 覆盖）。所以每个 tile 的 28 条 `ds_load` 固定在自己那一段。
- **有 `sched_barrier`**：这是设计上的寄存器双缓冲。tile_k=128 时一个 tile 只有 1 个 K step，等价于读 tile k+1 的同时算 tile k，`ds_load` 超前 1 个 tile。WMMA 在 epilogue 之前全部发完。
- **没有 `sched_barrier`**：中间几段只发了 4、12、13 条 WMMA，最后 35 条（2.2 个 tile）挤进 epilogue。`ds_load` 超前到 2.2 个 tile，峰值时 16 个累加器全活着，再加上约 2.6 个 tile 的 fragment，分配到 550 个 VGPR（超过 512），每个 SIMD 只能放 1 个 wave。
- 这相当于编译器自动加深了一层软件流水：`ds_load` 的延迟藏得更好，但每个 SIMD 少一个 wave。两者谁快尚未实测。

更深的重叠，按改动从小到大：
1. **第一次 barrier 提前到最后一个 K step 之前。** 有寄存器双缓冲，最后一个 K step 的数据上一步已经读进寄存器，这一步没有 `ds_load`。再用 `sched_group_barrier` 控制交错，比如 WMMA(0,0)、WMMA(0,1)、块 (0,0) 的 cvt+store、WMMA(0,2)……既藏住 cvt/store，又控住 VGPR。收益上限约是每个 wave 128 条 cvt 加 32 条 `ds_store` 的时间。
2. **C 用独立的 LDS 区域，去掉第一次 barrier。** 128×256 会从 102 KB 涨到 170 KB，每个 CU 从 2 个 WG 降到 1 个，得不偿失；小 tile 几乎免费（16×64 的 C 只有 2.5 KB）。
3. **persistent kernel + 延迟等待（线上 `defer_c_wait`）。** C 放在最后一个 pipeline stage，TDM store 发出后不等，直接进入下一个 tile 的 prologue（线上第 543–545 行、第 2830 行，用于 persistent stage1 的量化输出）。

线上普通的非 persistent 路径和 naive 一样：主循环结束 → `stage_fence(0)`（第 2232–2234 行）→ 写 LDS → TDM store，也没做第 1 条那种交错。

## 剩余差距分析（step6 之后测）

### 这次 benchmark 里线上实际开了什么
调优 CSV 中这 12 行只有 T=1 gemm1 用了 `split_k1=4`。`cluster_m` / `cluster_n` 写的是 -1，`_select_cluster_*` 会把它解析成 1，所以 cluster 和 multicast 都没开。除 split-K 外，两边配置相同，剩下的差别都在实现细节。

### 对照实验（单位 us，同一进程里交替跑 3 轮取最小值，GPU 上没有别人的进程）
| T | gemm | 线上 | 线上，A scale 按行存 | 线上，关 split-K | naive（step6） | naive，A scale 连续 |
|---|---|---|---|---|---|---|
| 1 | 1 | 4.5 | 4.4 | 6.7 | 7.3 | 7.4 |
| 16 | 1 | 23.7 | 23.6 | | 25.5 | 24.9 |
| 128 | 1 | 72.8 | 73.1 | | 77.7 | 77.1 |
| 1024 | 1 | 81.1 | 81.7 | | 86.2 | 85.5 |
| 8192 | 1 | 128.6 | 158.5 | | 175.6 | 151.6 |
| 32768 | 1 | 374.5 | 380.2 | | 392.3 | 389.1 |
| 1 | 2 | 3.6 | | | 3.8 | 3.8 |
| 16 | 2 | 9.5 | | | 10.6 | 10.5 |
| 128 | 2 | 40.2 | | | 45.2 | 44.9 |
| 1024 | 2 | 46.2 | | | 51.0 | 50.9 |
| 8192 | 2 | 111.2 | | | 128.2 | 124.7 |
| 32768 | 2 | 323.2 | | | 353.3 | 353.2 |

（gemm2 的 K=576 有半个 128 的尾块，线上不支持按行存的 A scale，所以那一列只有 gemm1。）

- **split-K**：T=1 gemm1 这一行 2.8 us 的差距里，有 2.2 us（79%）来自 split-K。这一行只有 108 个 workgroup，填不满 256 个 CU；去掉 split-K 后 naive 只比线上慢 1.09 倍。
- **A scale 布局**：只在 T=8192 gemm1 上影响很大，其他行 ≤3%。step7 已处理。

### 主循环：ISA 对比（T=8192 gemm1，每个 K tile）
两边的 WMMA（32 条）和 `ds_load_b128`（48 条）完全相同，差别在：

| 每个 K tile | 线上 | naive |
|---|---|---|
| `s_wait_dscnt` | 11 | 4 |
| 分支 / `s_nop` | 1 / 0 | 6 / 3 |
| VALU | 3 | 16 |
| scale 的 `ds_load` | 6 | 13 |

- **等待粒度**：线上每次只等下一条 WMMA 需要的那几个 `ds_load`；naive 一大批读完才统一等一次，LDS 延迟藏得少。
- **发 TDM 的方式**：naive 用 `if wave == i` 决定哪个 wave 发哪个 copy，每个 copy 带一个分支和一个 `s_nop`，每个 tile 还要重算 stage 地址；线上每个 wave 各发自己那一份，没有分支。

### 主循环：扫 K（gemm2 的形状 N=5120，K 取 128 的倍数，naive 用连续 A scale）
把耗时拟合成 `t = a + b × (K/128)`，a 是固定开销，b 是每个 128 的 K tile 的开销：

| T | 配置 | 线上 a / b | naive a / b | b：naive 比线上 |
|---|---|---|---|---|
| 16 | 16×64×128 w1×1 b2 | −1.1 / 2.35 | −2.1 / 2.90 | +23%（K=1024 处有突跳，拟合不准） |
| 128 | 16×128×128 w1×2 b3 | 5.2 / 7.61 | 4.3 / 7.89 | +4% |
| 1024 | 32×128×128 w1×2 b3 | 8.7 / 8.00 | 10.6 / 8.33 | +4% |
| 8192 | 128×128×128 w1×2 b2 | 46.4 / 11.89 | 25.2 / 19.09 | +61% |

- 固定开销两边差不多（T=8192 时 naive 反而更低），差距在每个 tile 的开销上，也就是主循环。
- 只有 2 个 buffer 的配置差距最大：TDM 只能提前 1 个 tile，而 naive 的等待又是大块的。step10 按线上的规则让这类配置多一个 tile 在飞。

### 已排除（在这个 benchmark 里两边相同）
- **找专家**：线上第 727–750 行用的算法和 naive 相同（lane 并行数 psum，再 `shuffle_xor` 求和）。
- **K 尾块**：目前两边读的字节数和 WMMA 条数相同。线上最后一个 K tile 有越界读的 bug，也按整个 tile 去读；线上的尾块同样做 1 个 128 的 WMMA 步（K=576 的最后 64 补零）。等线上修好这个 bug，gemm2 线上会少读最多 11%，这一项才会变成差距。
- **occupancy、epilogue**：两边已经一致。
- **主循环里的 VALU 地址计算**：试过，没有收益，见下一节。

### 试过但没有保留：预先算好 LDS 地址（step8 之后）
- **问题**：step8 之后主循环每个 K tile 有 25 条 VALU，线上只有 3 条。其中约 16 条是 `v_add_nc_u32 vX, s_stage, v_lane`：stage 号 `kt % NB` 是运行时的值，编译器给每个 WMMA 块、每次读都单独留了一个循环外的 lane 偏移寄存器，每个 tile 都要给它们加一次 stage 基址。其余 8 条是填 hazard 的 `v_nop`。
- **做法**：
  1. **中间版**：每个读取器（A、W、A scale、W scale）只保留一个 lane 偏移，WMMA 块、K step、第几次读的差别都作为编译期常量折进 `ds_load` 的立即数 offset。每个 tile 的 VALU 从 25 降到 15（7 次加法和 8 条 `v_nop`）。
  2. **展开版**：再把稳态循环按 NB 展开，每份循环体里的 stage 号都是编译期常量，stage 偏移也进了立即数。循环里的 VALU 变成 0。
  - 两个版本的正确性都是 15/15，`s_nop` 为 0，没有任何 TDM 后紧跟分支。
- **结果**（同一进程里交替跑 3 轮取最小值，单位 us，GPU 上没有别人的进程）：

  | 行 | step8 | 中间版 | 展开版 |
  |---|---|---|---|
  | T=1 gemm1 | 7.3 | 7.3 | 7.4 |
  | T=16 gemm1 | 23.9 | 23.7 | 23.6 |
  | T=128 gemm1 | 75.8 | 75.3 | 77.2 |
  | T=128 gemm2 | 44.0 | 43.3 | 43.5 |
  | T=1024 gemm1 | 85.2 | 86.1 | 84.6 |
  | T=8192 gemm1 | 155.4 | 153.6 | 152.7 |
  | T=8192 gemm2 | 123.8 | 123.4 | 126.2 |
  | T=32768 gemm1 | 384.3 | 403.0 | 393.2 |
  | T=32768 gemm2 | 353.3 | 356.8 | 357.2 |

  另外 3 行（T=1 gemm2、T=16 gemm2、T=1024 gemm2）三个版本之间相差都不超过 0.5 us。
- **结论**：除了 T=32768 gemm1，其余各行三个版本的差别都在 ±2% 以内；T=32768 gemm1 两个新版本反而慢 2–5%。展开版还让这一行的 VGPR 从 674 涨到 786，代码量也变大。所以 VALU 地址计算不是瓶颈：和每个 tile 的 32 条 WMMA、48 条 `ds_load` 比，它的开销很小。代码回退到 step8。

## Workgroup 发射顺序、XCD 与 L2（step9 的依据）

结论：让共用同一个 A tile 的 workgroup 落在同一个 XCD 上，并且在差不多同一时间运行，这个 A tile 就只需要从显存读一次进这个 XCD 的 L2。在 T=8192 gemm1 这一行，应该让 A 留在 L2：A 被复用 9 次，B 一次复用都没有。但在更大的 batch 下情况会反过来。

step9 用线上的分组 swizzle 验证了这一点：T=8192 gemm1 从 155.5 us 降到 128.6 us（−17%），和线上的差距从 1.23 倍降到 1.02 倍。

### rocprofv3 ATT 的证据（T=8192 gemm1，step8）
用 `rocprofv3 -i input.yaml -- python prof_driver.py ...` 抓了 thread trace（`advanced_thread_trace: true`，`att_target_cu: 1`）。下面是被 trace 的 CU 上所有 wave 的周期合计：

| | naive | 线上 |
|---|---|---|
| kernel 耗时（profiler 下） | 169.5 / 171.2 us | 140.1 / 140.6 us |
| wave 总周期 | 1,516,308 | 1,119,928 |
| 卡在 `s_wait_tensorcnt`（等 TDM 数据到 LDS） | **893,692（59%）** | 267,695（24%） |
| 卡在 `s_wait_dscnt` | 182,101 | 239,829 |
| 卡在 barrier | 57,635 | 104,752 |

- 两边主循环的结构差不多：一次 TDM 从发出到被等待，中间都隔着大约一个 tile 的计算。所以是 naive 的 TDM 本身更慢，数据来源更远。LDS 等待和 barrier 反而是线上更多。
- 抓 trace 时遇到的坑：rocprofv3 1.3.5 同时开 `sys_trace: true` 和 ATT 时，在最后写 rocpd 数据库那一步会段错误崩溃，ATT 也来不及解码；关掉 `sys_trace` 就能正常解码出 `ui_output_*` 和 `stats_*.csv`。所以分两遍跑：
  - 一遍 `sys_trace: true`：崩溃之前 kernel / HIP / HSA 的 CSV 已经写好；
  - 一遍 ATT 专用：`sys_trace: false`，加 `kernel_iteration_range: "[2-3]"`，只抓缓存预热之后的 dispatch。
  - 两份 yaml 都要加 `att_library_path` 指向 `librocprof-trace-decoder.so` 所在目录。

### gfx1250 的拓扑
- KFD topology：`Num_Xcc = 8`、`Cu_Count = 256`，也就是每个 XCD 32 个 CU；一共 16 个 shader engine，每个 XCD 2 个。
- rocminfo 报的 L2 是 4096 KB。MI300 / gfx950 上这个数是按单个 XCD 报的，所以应是每个 XCD 有一个独立的 4 MB L2，共 32 MB。gfx1250 上没有实测确认。
- workgroup 和 XCD 的对应关系：workgroup w 在 XCD `w % 8` 上（aiter `mega_moe_large_m.py` 第 1948 行的注释，这段是 gfx950 的代码，gfx950 同样是 8 个 XCD × 32 个 CU；gfx1250 未实测）。XCD 内部再由硬件派到当时有空闲资源的 CU 上。

### 例子：T=8192 gemm1（128×128×256，w1×2，b2）
- 384 个专家，每个专家正好 128 行，也就是一个 M tile。N=1152，切成 9 个 N tile。A tile e（128 × 2560 B = 320 KB）被 (e, n0)…(e, n8) 这 9 个 workgroup 用到；每个专家的 W tile 只被它唯一的那个 M tile 用到。
- **naive（step8 及以前的 grid）**：grid 是 (765, 9)，M 在最内层，workgroup 编号 w = e + 765·n。765 % 8 = 5，所以 A tile 0 的 9 个使用者落在 XCD 0、5、2、7、4、1、6、3、0 上：几乎每个 XCD 都要从显存单独读一次这份 A，而且两次使用之间编号相隔 765，在时间上也离得很远。
- **线上 / step9**：一维 grid，大小 = M tile 数 × N tile 数。每 16 个 M tile 分成一组，组内 M 在内层。组内第 j 个 M tile 的 9 个使用者，编号是 j、j+16、…、j+128，`% 8` 全都是 j % 8，所以落在同一个 XCD 上，而且都在相邻的 144 个编号之内，几乎同时驻留。这份 A 只读一次进 L2，之后 8 次都命中。
- **每个 CU 上跑什么**：两边分发的单位都是 workgroup，不会把 9 个 N tile 塞进同一个 CU。每个 workgroup 2 个 wave，输出 128×128；每个 wave 输出 128（M）× 64（N），也就是 8 个 16 行的 M 块 × 2 个 32 列的 N 块。每个 K tile 分 2 个 K step、每步 16 条 `v_wmma_scale_f32_32x16x128_f4`，20 个 K tile 共 640 条。受 VGPR 限制每个 SIMD 驻留 2 个 wave，所以每个 CU 8 个 wave、4 个 workgroup。整卡一次驻留 1024 个 workgroup，3456 个有效 workgroup 大约要跑 3.4 轮。

### A 和 B 谁留在 L2 更划算
- 复用次数：A tile = N tile 数（N / tile_n）；B（W）tile = 同一专家的 M tile 数（每个专家的行数 / tile_m）。
- 能留在 L2 时，少从显存读的量 =（复用次数 − 1）× 这份数据的总量：

| 行 | A 总量 × 复用次数 | 可省的读取 | W 总量 × 复用次数 | 可省的读取 | 该留谁 |
|---|---|---|---|---|---|
| T=8192 gemm1 | 126 MB × 9 | 约 1.0 GB | 1.13 GB × 1 | 0 | **A** |
| T=8192 gemm2 | 16 MB × 40 | 约 0.6 GB | 0.57 GB × 1 | 0 | A |
| T=32768 gemm1 | 503 MB × 3 | 约 1.0 GB | 1.13 GB × 4 | **约 3.4 GB** | **W** |

- **decode 和中等 batch**：每个专家只有一个 M tile，W 没有任何复用，只有 A 值得留在 L2。这一行这一点最明显：A 有 9 个使用者，而且每份 A 有 320 KB。
- **大 batch prefill**：每个专家的 M tile 变多，W 的复用越来越重要。step8 的 grid 里同一专家的几个 M tile 编号相邻，对 W 复用天然友好，所以 T=32768 gemm1 之前只慢 1.03 倍。
- **线上 swizzle 两头兼顾，但偏向 A**：同一个 A tile 的使用者一定在同一个 XCD 上；同一专家的几个 M tile 在组内编号相邻，按 `w % 8` 会分散到不同的 XCD，W 还是要在多个 XCD 各读一份。

## rocprofv3 ATT：step9 和线上的剩余差异（step10 的依据）

T=8192 gemm1（128×128×256，w1×2，b2），naive 是 step9。两边都是 ATT 专用那一遍（`kernel_iteration_range: "[2-3]"`），分两次抓。被 trace 的 SIMD 上同时有 2 个 wave，tile 一个接一个地跑，所以每个 wave 的时长就是一个 tile 的时长。下面是一次 dispatch 里 28 个有活 wave 的均值，单位是周期：

| | naive（step9） | 线上 |
|---|---|---|
| wave 总时长 | 51.0K | 49.8K |
| prologue（到第一条循环指令） | 4.3K | 5.0K |
| 稳态循环每次迭代 | 2283（共 19 次） | 2186（共 18 次） |
| 循环之后（drain + epilogue） | 3.3K（1 个 tile） | 5.5K（2 个 tile） |

naive 慢 2.4%，和 benchmark 的 1.02 倍一致；差距全在稳态循环里，prologue 和 epilogue 反而是 naive 更快。另一次 dispatch 的每次迭代是 2320 vs 2074。

主循环的差异，按影响大小排：
1. **TDM 预取少一个 tile（step10 已处理）。**
   - naive 的 `s_wait_tensorcnt 0x0` 是最大的 stall：412K 周期，约每个 wave 每次迭代 776 周期；线上对应的 `s_wait_tensorcnt 0x4` 是 143K。
   - naive 等完以后还要过 barrier、28 条 `ds_load`、3 条 WMMA、分支和描述符 SALU 才发下一批 TDM，平均约 450 周期里这个 wave 没有 TDM 在飞。
   - 只编译对比其他行：等待时线上总比 naive 多一个 tile 在飞（T=16 gemm2 `tensorcnt` 4 vs 0，T=1 gemm2 2 vs 0，T=1024 gemm2 8 vs 4，T=128 gemm1 12 vs 8）。
2. **barrier 一次 vs 两次（step10 已处理）。** naive 每个 tile 一次 barrier，同时表示"下一个 tile 已到"和"当前 stage 可以覆盖"，所以 refill 只能排在等待之后。线上拆成两次：循环顶等待后一次；最后一条 WMMA 后马上 `s_barrier_signal`，中间放约 17 条描述符 SALU，再 `s_barrier_wait`，然后发 TDM。
3. **kstep1 的 LDS 读被 LLVM 挪进了 WMMA 流。**
   - naive 源码的顺序是：kstep0 的 WMMA，kstep1 的读全部发出，再做 kstep1 的 WMMA。但 naive 只有 epilogue 前一个 `sched_barrier`，LLVM 把 kstep1 的 A fragment 读下沉到使用之前，变成"2 条 `ds_load`、一次 `s_wait_dscnt`、2 条 WMMA"的循环，其中 5 次是 `s_wait_dscnt 0`。
   - 这 16 条 WMMA 用了约 590 周期（中位数），其中 dscnt stall 约 435 周期；线上背靠背的 16 条约 250 周期。
   - 线上用 `emit_hints`（`sched_dsrd` / `sched_mfma`，`mg10`）固定顺序：barrier 后 kstep0 的 21 条读一次发完，WMMA 前的 `s_wait_dscnt` 从 0x13 递减到 0x4，每条 WMMA 只等自己的 fragment；做完 10 条 WMMA 后把 kstep1 的读一次发到另一组寄存器；kstep1 的 16 条 WMMA 只等 0x4 和 0x0 两次。
   - 按 `s_set_vgpr_msb` 解出物理寄存器后，naive 循环里有 26 处 `ds_load` 或 VALU 覆盖了前 1–2 条 WMMA 还在读的 VGPR；线上 9 处，其中 5 处隔了 3 条 WMMA。
   - 这一行这部分大多被 TDM 等待盖住；TDM 不再是瓶颈的行会露出来。
4. **没开 expert scheduling mode。** 线上编译时带 `amdgpu-expert-scheduling-mode=1`、`amdgpu-kernarg-preload=1`、`amdgpu-kernarg-preload-count=32`（`mxfp4_preshuffle_gfx1250_tdm.py` 第 3101–3105 行）。前者生成 kernel 入口的 `s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 2`，之后依赖由编译器用 `s_wait_alu depctr_*` 显式管理（线上整个 kernel 90 条，naive 0 条）。naive 循环里因此：
   - 有两组 `v_nop ×4`：紧接着的地址 `v_add` 写的 VGPR（物理 v275 / v274）正被前一条 WMMA 读，这是 hazard 填充。线上循环里没有 `v_nop`。
   - 紧跟在 WMMA 后面的 `ds_load` 每次 idle 约 21 周期，循环里 8 处，约 170 周期/迭代（`ds_load` idle 合计 130K，线上 22K），其中几处并没有寄存器重叠。推测是非 expert 模式下的硬件依赖互锁，还没有 A/B 确认。
5. **地址 VALU 和 scale 读更多。**
   - naive 每个 tile 约 17 条地址 VALU（LDS 地址分散在十几个基址 VGPR 上）；线上 3 条：A、B 各一个基址加立即数 offset，stage 切换用 `s_cselect 0x9000`。第 4 条里的 `v_nop` 就是这些地址 VALU 造成的。
   - scale 读：naive 13 条（6 条 `ds_load_b32`、4 条 `ds_load_2addr_b32`、3 条 `ds_load_2addr_stride64_b32`），线上 6 条 `ds_load_2addr_b32`。线上把两个 M fragment 的 scale 放进同一个 VGPR，32 条 WMMA 里有 16 条带 `matrix_b_scale:MATRIX_SCALE_ROW1`。
   - step8 之后单独去掉地址 VALU 没有收益（见「预先算好 LDS 地址」），这一项要和第 3、4 条一起看。

主循环之外：
- **padding tile 的提前退出更重。** grid 按最坏情况开，这一行约一半 workgroup 是 padding。
  - 线上的 kernarg 已预加载，只用一条 `s_load_b32` 读 `psum[E-1]`，比较后就退出，空 wave 约 500–610 周期。
  - naive 先等 kernarg 的 `s_load`，再跑完 12 条 `buffer_load` 的 384 专家查找（中间因为复用地址寄存器 v3 还有 `s_wait_xcnt`）才判断 `has_work`，空 wave 约 660–830 周期。
  - 这一行影响不到 1%，K 循环短的 gemm2 占比更大。上面「已排除」里"找专家的算法相同"指的是有活的 tile。
- **naive 不差的地方**：prologue 到第一条 TDM（1.5K vs 1.9K 周期）、epilogue。线上循环顶还有 naive 没有的 `s_wait_storecnt 0x0` / `s_wait_xcnt 0x0`（约 42 周期/迭代）。

分析方法：逐指令统计来自 `ui_output_*/code.json`；按段计时用每个 wave 的 `se*_wv*.json` 时间线，以循环头指令切分迭代，再按段首指令的发射时间求差。其他行没有 trace，用只编译的 ISA 把主循环压成 `TDM`、`T4`（`s_wait_tensorcnt 4`）、`BS` / `BW`（barrier signal / wait）、`Lx12`、`d4`、`W` 这样的序列来对比顺序。

## 后续优化方案

按预期收益和依据排序（A 的 LDS padding、A scale 连续布局、无分支的 TDM 发射、分组 swizzle、TDM 预取深度已分别在 step6–step10 完成）。step10 之后，除了 T=1 gemm1（1.28 倍），其余 11 行都在线上的 1.09 倍以内，其中 9 行在 1.03 倍以内：

1. **split-K（线上 `k_waves`）。** 只影响 T=1 gemm1，这一行还差 1.28 倍。step10 后 naive 是 5.7 us，已经比关掉 split-K 的线上（6.7 us，见「对照实验」）快，剩下的差距都来自 split-K。
   - 每组 wave 算一段 K，部分和经 LDS 归约（线上的 `K_PARTIAL_B` / `GROUP_ARENA_B`）。
2. **T=128 的两行（gemm2 1.09 倍、gemm1 1.06 倍）。** 先用 rocprofv3 ATT 抓这两行，看 step10 多出的那次 barrier 和 kstep1 的读调度（「rocprofv3 ATT」第 3 条）各占多少。
   - 顺带在 gfx1250 上实测 workgroup → XCD 的映射（每个 workgroup 读一下所在 XCD 的硬件寄存器），确认 `w % 8` 这条规则。
3. **打开 expert scheduling mode 和 kernarg 预加载。** 只是编译选项（线上第 3101–3105 行），先 A/B，看 `v_nop` 和 WMMA 后 `ds_load` 的 idle 是否消失。
4. **用 `sched_group_barrier` 固定主循环里 LDS 读和 WMMA 的顺序**（线上 `emit_hints` 的 `mg10`），再把两个 M fragment 的 scale 合进一个 VGPR（`MATRIX_SCALE_ROW1`），减少 scale 读和地址 VALU。
5. **padding tile 先查 `psum[E-1]` 再找专家。** 改动小，主要影响 padding 多、K 循环短的行。
6. **A 数据预排布（线上 `a_preshuffled`）。** 需要 gemm1 的 epilogue 直接按 K32/M16 块写出 fp4。这样 A 的 TDM 行变长，LDS 也不需要 padding。
7. **kernel 内处理 K tail，去掉 host 端补零。** 现在不是差距来源（原因见上面"已排除"），但正确的做法是 gemm2 少读最多 11%：最后一个 K tile 用正确的 extent 做越界保护，只做 `ceil(K_TAIL/128)` 个 WMMA K step。
8. **cluster + B multicast。** 同一专家的多个 M tile 共享同一块 W，prefill 阶段可以减少 L2/HBM 流量（这次 benchmark 里线上也没开）。按「A 和 B 谁留在 L2 更划算」的分析，大 batch 下 W 的复用比 A 更重要，而现在的 swizzle 会把同一专家的几个 M tile 分到不同 XCD 上，这正是 multicast 或按 XCD 重排可以补的地方。
9. **融合 epilogue。** bias、SwiGLU / SiTUv2、gemm1 输出的 MX 量化（`stage1_quant_out`，可以直接写成 gemm2 要的预排布 A）、gemm2 的 EP scatter。
10. **epilogue 和最后一个 K step 交错。** 把第一次 barrier 提前，用 `sched_group_barrier` 让 cvt/`ds_store` 和最后的 WMMA 交错（见「epilogue 能否和最后的 WMMA 重叠」）。收益有限。
11. **persistent kernel / tile 调度。** 解决小 M 填不满 GPU、大 M 尾轮不均的问题；顺带可以让 TDM store 和下一个 tile 的主循环重叠（线上 `defer_c_wait`）。

## naive MegaMoE 第 4 步：dispatch 对齐（进行中）

目标：去掉接收端的 route / psum / gather 和 dispatch 之后的 barrier，让发送端直接把行写到接收端按专家排好的位置，
GEMM1 每个 tile 只等给它送行的 rank（`NAIVE_ALIGN_PLAN.md`「第 4 步」）。12-10 拆成 6 小步：

| 小步 | 内容 | 状态 |
|---|---|---|
| 4.1 | A scale 按行排 `[M, K/32]`，发送端可以像写 A 一样整行写 scale | 完成（`90007ef961`） |
| 4.2 | plan kernel：交换计数，发送端算出每条路由在接收端的行 | 完成 |
| 4.3 | 生产者先做成单独的 kernel：按片段用 TDM 写到接收端，每个（tile，源 rank）置 flag；GEMM1 每个 tile 等 flag | 完成（正确；比第 5 步慢约 6.7 us/层，见下） |
| 4.4 | 合成一个 kernel（不常驻）：生产者 block 的 id 在前，GEMM1 block 在后，shared expert 优先；plan 并入发送端量化、计数整行 TDM 写 | 完成（204.3 us/层：比第 5 步快 6.5，比线上 full 慢 0.9，见下） |
| 4.5 | 4 卡：输出和第 5 步逐位比，MEGA-CHECK，交替计时，kernel 表 | 完成（4.4 和 4.3 逐位相同，4.3 和第 5 步逐位相同） |
| 4.6 | 清理：删掉 route / psum / gather、dispatch 和它之后的 barrier | |

### 4.1：A scale 按行排

- GEMM 的 A scale 从分块的 `[M/tile_m, K/tile_k, tile_m, tile_k/32]` 改成按行排的 `[M, K/32]`，TDM 读法和读 A 一样。
  读进 LDS 后的布局不变，WMMA 不用动。删掉 `preshuffle_act_scale`。
- GEMM1 的 `silu_mxfp4` epilogue 按行写 GEMM2 的 A scale；gather 整行拷贝 scale，不再需要 GEMM1 的 tile 参数。
- 结果（12-10，`ct-heliosr-2b805-c3-2`，`cguo_dsv41`，tpr 256；对照的改前是 `3c83bf50df`。GPU 上有用户允许同跑的
  `muse_probe_random`，约 640 MB）：

  | | 改后 | 改前 |
  |---|---|---|
  | MEGA-CHECK 2 层 | PASS，0.042257 | PASS，0.042257 |
  | 输出 dump | 4 个 rank 逐位相同 | |
  | 第 1 / 2 轮（us/层） | 209.2 / 209.2 | 211.4 / 211.7 |
  | gather（kernel 表） | 5.7 | 8.0 |
  | GEMM1（rank 0 / 2 / 3） | 82.1 / 81.0 / 80.9 | 82.9 / 80.3 / 80.8 |

  - 快的约 2.3 us 都在 gather：它不再按 GEMM1 的 tile 布局写 scale。GEMM1 / GEMM2 没变。
  - 改前那张 kernel 表的 rank 1 被 muse_probe 拖慢（GEMM1 102.7 us，其他 rank 的 combine 等它到 37 us），表里只比 rank 0 / 2 / 3。
  - 单卡：GEMM 23/23、route 7/7、专家计算 5/5、p2p 4/4。`bench_vs_prod` 的 GEMM 时间在噪声内不变。

### 4.2：plan kernel（`naive_moe_plan.py`）

每个 rank 一个 WG，每个全局专家一个 lane（EP4：388 个专家，416 个 lane）：

1. 用 LDS 原子加统计本 rank 每个专家的路由数，同时给每条路由一个序号。
2. 把 `phase << 32 | 计数` 写到每个 rank 的 `hist[phase 奇偶][本 rank][专家]`（arena 新加的区域，24.8 KB）。
   值里带着 phase，所以用普通的系统级写和轮询，不需要 fence。奇偶两个槽交替用：一个 rank 写下一层的计数时，
   已经看到了所有 rank 这一层的计数，所以所有 rank 都已经读完了上一层。
3. 等齐 4 个 rank 的计数，每个 rank 算出同一套布局：专家 g 在接收端的起点 = 同一 rank 上前面各专家 padding 后行数之和；
   各来源 rank 按编号依次排在后面。三次 block scan（wave 内 DPP 扫描 + LDS 汇总各 wave）。
4. phase 加一。每个 rank 都要等所有 rank 的计数，而它是在上一层的 kernel 之后才发计数的，所以 plan 同时是层与层之间的同步，
   接替 dispatch 之后的 barrier。

输出（本 rank 用）：

| 输出 | 内容 | 谁用 |
|---|---|---|
| `starts` / `psum` | 本 rank 各专家的行范围，格式和 route kernel 的一样 | GEMM |
| `send_list` | 本 rank 的路由（`t * topk + k`），按专家分组 | 4.3 的生产者 |
| `pieces` | （专家，接收端首行，行数，`send_list` 偏移），按 GEMM1 tile 边界切开，一个片段只喂一个 tile；按专家排 | 4.3 的生产者 |
| `src_mask` | 本 rank 每个 GEMM1 tile 有哪些来源 rank 的行（padding tile 为 0） | 4.3 里 GEMM1 等 flag |

- 单卡测试：4 种配置（tpr 256 tile 32 / align 32、align 64（有纯 padding 的 tile）、tpr 64 tile 16、tpr 1024 tile 64）全过。
  和 torch 参考逐项比：`starts` / `psum`、`src_mask`、片段按专家排序且不跨 tile、每条有效路由正好出现一次且落在它的行上。
  每种配置连跑 3 次，两个奇偶槽都被复用；有 3% 的路由 id 是 -1。
- 单卡上 4 个 plan 必须在 4 个硬件队列上：HIP 默认每张卡 4 个队列，和默认 stream 轮转共用，两个互相等待的 plan 落到同一个队列就死锁。
  测试里设 `GPU_MAX_HW_QUEUES=8`。4 卡实跑每个 rank 一张卡，没有这个问题。
- 耗时（rocprofv3，`hist` 预先填好一个很大的 phase，plan 不等任何 rank，量的是它自己的工作）：

  | | tpr 256（tile 32） | tpr 1024（tile 64） |
  |---|---|---|
  | 第一版 | 6.6（最快 5.8） | 11.5 |
  | 4 个来源的计数一起读，再轮询没到的 | 6.1 | 10.9 |
  | `topk_ids` 一次全部读出，再做 LDS 原子加 | **5.6**（最快 4.9） | **9.1** |

  对照：完整版的 `tdm_compact_plan` 是 11.2 us（含发送端量化和等待），现在 naive 接收端的 route + psum + gather 是 3.0 + 2.4 + 5.7。
  4 卡上 plan 还要加上等最慢那个 rank 的时间，原来这部分在 barrier 里（6.5–8.3 us）。
- 前向还没有接 plan；arena 多了 `hist` 之后，4 卡 2 层 MEGA-CHECK 仍然 PASS（0.042257）。

### 4.3：send kernel，GEMM1 等 flag

前向换成：发送端量化 → plan → send → GEMM1（每个 M tile 先等 flag）→ GEMM2 → combine。
dispatch、它之后的 barrier、route / psum / gather 不再调用（代码留到 4.6 删）。

- arena 新加 `a`、`a_scale`、`row_map`、`flags`（[GEMM1 tile][源 rank] int64）。tpr 256 时 GEMM1 最坏 10176 行，arena 20.2 → 46.7 MiB。
- send（`naive_moe_plan.send`）：每个 WG 一个 wave，按 `pieces` 一个片段一个片段地发（照 S1F 的生产者，不带它的 4-wave 流水）：
  1. 片段的每 8 行一组，TDM gather-load 按 token 号从 `x` / `x_scale` 读进 LDS，一个片段的所有组同时在飞；
  2. TDM gather-store 写到接收端 `a` / `a_scale` 的连续行，系统级写穿（`SCOPE_SYS`）；每行一个 lane 写 `row_map`（这条路由在本 rank 的 comb TDM 行、权重）；
  3. 等 `tensorcnt` / `storecnt` 归零，lane 0 把 phase 写进接收端 `flags[tile][本 rank]`。不用 fence，和线上一样。
- GEMM1（`wait=(flags, src_mask, phase)`）：有活的 tile 在主循环之前，wave 0 的 lane s 等 `src_mask` 里每个来源 rank s 的 flag ≥ phase，
  然后 workgroup barrier。A / A scale 直接读 arena（等 flag 模式下断言没有补齐拷贝）。
- 单卡：plan + send 测试 4/4（接收端每行的 fp4 / e8m0、`row_map`、每个片段的 flag）；GEMM 23/23、专家计算 5/5、p2p 4/4。
- 4 卡（12-10，c3-2，tpr 256）：MEGA-CHECK 2 层 PASS（0.042257），输出和第 5 步 **4 个 rank 逐位相同**。
- 计时（12-10 08:06–08:11，`ct-heliosr-2b805-c3-1`，`cguo_gemm_1111`，tpr 256，8 层，GPU 上没有任何别人的进程）：
  两边各预热一次丢掉，再按 4.3 → 第 5 步交替 3 轮。第 5 步用 `a4b2e19fc1` 的 `cguo/` 快照
  （`/home/cguo/gemm_repro_1111/mega/naive_step5/`，脚本 `run_s43.sh`）。单位 us/层：

  | | 第 1 轮 | 第 2 轮 | 第 3 轮 | 平均 |
  |---|---|---|---|---|
  | 4.3 | 217.7 | 215.7 | 215.8 | **216.4** |
  | 第 5 步 | 209.3 | 210.4 | 209.2 | **209.7** |

  - 4.3 慢 6.7 us/层。第 5 步的 209.7 和上午 4.1 的 209.2 一致。
  - 这里原来是 c3-2 上的 250 / 241（GPU 1 上同跑 `muse_probe_random`）。之后在 c3-2 上停掉所有别人的进程重测，
    仍是 249.7 / 240.5（差 9.2），而第 5 步上午在 c3-2 上还是 209。所以两边多出的约 31 us 是 c3-2 那台机器下午变慢了，
    和 muse_probe、和代码都无关；c3-2 恢复之前，计时都在 c3-1 上做。

  kernel 表（同一时段，两个版本紧挨着跑，`PROF=1 bash run_s43.sh 256 1`；这两次运行的 per_layer_us 是 216.3 / 209.4）。
  第 5 步那张表丢了记录：rank 0–2 的 kernel 加起来是 223–230 us，超过 209 的层时间，barrier 偏大，不能用；
  rank 3 加起来 210.4，和层时间对得上。所以按 rank 3 比；4.3 的表记录完整，括号里是它四个 rank 的范围：

  | | 第 5 步（rank 3） | | 4.3（rank 3） |
  |---|---|---|---|
  | dispatch | 8.5 | send | 13.6（13.2–13.6） |
  | barrier + route + psum + gather | 5.5 + 2.9 + 2.4 + 5.9 = 16.6 | plan（含等别的 rank） | 18.1（16.2–18.1） |
  | GEMM1 | 81.4 | GEMM1（含等 flag） | 83.6（81.1–84.1） |
  | GEMM2 + combine | 50.2 + 12.3 | GEMM2 + combine | 50.2 + 12.2 |
  | 加起来（含层间的 torch kernel 和量化，约 41） | 210.4 | | 218.5 |

  - 多出的时间按 rank 3 拆：send 比 dispatch 多 5.1，GEMM1 等 flag 多 2.2，plan 比它接替的 barrier + route + psum + gather 多 1.5。
  - send 的第一版每 8 行一组串行（读 → 等 → 写 → 等），22.9 us；改成一个片段的所有组同时在飞、WG 从 256 加到 512 后 13.6 us。
  - send 比 dispatch 慢，估计主要是跨卡字节多：按路由发，每个 rank 约 1150 行跨卡（约 3.1 MB），dispatch 按 rank 去重约 1.7 MB。
    两者的时间比（13.6 / 8.5）和字节比接近。这部分在 4.3 里完全露在 GEMM1 前面；4.4 把 send 放进 GEMM1 的 kernel，
    让它和 GEMM1 读权重重叠，是第 4 步真正要拿的收益（线上 S1F 也是按路由发）。
  - plan 在四个 rank 上都是 16.2–18.1 us，没有哪个 rank 明显短。如果多出的只是在等最慢的 rank，最后到的那个 rank
    应该接近自身的 5.6 us 加一次同步（第 5 步里最后到的 rank 3，barrier 是 5.5 us），也就是 11 us 左右。
    多出的约 6 us 还不知道在哪：可能是各 rank 逐层轮流最晚到，也可能是交换计数本身慢（跨卡写、轮询）。
    要在 plan 里打时间戳才能分开。

### 4.4：生产者放进 GEMM1，plan 和 GEMM1 对齐线上（204.3 us/层，比线上 full 慢 0.9）

目标：GEMM1 的 tile 谁的行先到谁先算，send 不再整段露在 GEMM1 前面（4.3 里是 13.6 us/层）。
前向现在是：plan（其余 WG 做发送端量化）→ GEMM1（前 `NAIVE_PRODUCERS` 个 WG 是生产者，tile 从 shared expert 开始，
每个 tile 先等 flag）→ GEMM2 → combine。分三版做。

#### 第一版（`0cebc4a42`）

在 `9f8ee9cb3`（只编译过，已 revert，改动存在 stash 里）上做了四处：

1. **生产者放进 GEMM1**：`naive_moe_plan.build_producer` 从 4.3 的 send kernel 拆出来，两边共用；一个 wave 是一个 worker，
   按 `pieces` 的下标间隔 `workers` 领片段。GEMM1 的 grid 前面多 `NAIVE_PRODUCERS` 个 WG（默认 64，线上 S1F 也是 64），
   id 最小、最先派发，所以不会死锁；必须是 8 的倍数，tile 的 id % 8（所在 XCD）才不变。一个 run 槽（8 行 fp4 + e8m0）21760 B，
   GEMM1 的 79360 B LDS 放得下 3 个：每个生产者 WG 前 3 个 wave 干活，一次一个 run，LDS 不涨。
2. **shared expert 放最前**（plan `rot=1`，GEMM `expert_shift = EPR − 1`）：shared expert 是 LOCAL_REPLICA
   （`bench_mega_moe.shared_dispatch_routings`），tpr 256 时 8 个 GEMM1 tile，只要本 rank 的行。做法是把每个 rank 的专家
   转一位排布，GEMM 取权重时再转回来。**第二版换成了线上的做法**，见下。
3. **片段按接收端派发 tile 的顺序排**（plan `interleave`）：原来片段按全局专家号排，rank 0 的专家最先发完、rank 3 的最后，
   而几乎每个路由 tile 都要等齐 4 个来源。改成按（专家，接收端 rank − 本 rank mod world）排，每一轮都给 4 个接收端前面的专家送行。
4. **等 flag 的轮询之间 `s_sleep(1)`**：一开始可能有上千个 tile 同时在等，和生产者共用 CU。

4 卡测试（12-11，`ct-heliosr-2b805-c3-1`，重启后 `sudo modprobe amdgpu`，GPU 上没有别人的进程）：

- 2 层 MEGA-CHECK PASS（0.042257）；默认、`NAIVE_PRODUCERS=0 / 128`、`NAIVE_SHARED_FIRST=0 NAIVE_INTERLEAVE=0` 四种配置，
  4 个 rank 的输出都和 4.3 逐位相同。
- 交替 3 轮（us/层；`s44o` 是生产者在 GEMM1 里、用 4.3 的布局和顺序）：

  | 4.3 | 默认（rot 1 + 交错） | 生产者 128 | 生产者 0（send kernel） | 生产者 32 | `s44o` |
  |---|---|---|---|---|---|
  | 218.1 | 221.4 | 220.7 | 223.1 | 224.5 | 225.0 |

- 把 rot 和交错分开测（kernel 表，每次调用 us，4 个 rank 平均）：

  | | GEMM1（含生产者） | GEMM2 |
  |---|---|---|
  | 4.3 | 83.0 + send 13.4 | 53.7 |
  | 都不开（`s44o`） | 102.2 | 54.2 |
  | 只开 rot | 100.4 | **59.3** |
  | 只开交错 | **97.1** | 53.6 |
  | 都开（默认） | 95.8 | **59.3** |
  | send kernel，只开 rot / 只开交错 | 83.7 / 82.8 | **59.0** / 54.8 |

  - **rot 让 GEMM2 慢 5 us**，有没有生产者都一样（GEMM2 不等任何东西）。GEMM2 把每行写回来源 rank 的 `comb`：shared expert 的行
    全是本地写，路由专家的行大多跨卡。rot 之后 GEMM2 最后跑的 tile 从 shared expert 变成路由专家，推测是结尾变成了等跨卡写，没有验证。
    rot 给融合的 GEMM1 只省 1.3–1.8 us。
  - **交错让融合的 GEMM1 快 5.1 us**；用 send kernel 时没有作用（行在 GEMM1 开始前已经到齐）。
- 只开交错（`NAIVE_SHARED_FIRST=0`）交替 3 轮：216.95；生产者 128 / 256 时 216.7 / 217.0；同时段 4.3 218.6、默认 221.2。
  比 4.3 只快 1.6，比第 5 步还慢约 6。

#### 和线上完整 MegaMoE 对比（12-11）

交替 3 轮：线上 full 203.2，第 5 步 211.1，第一版（只开交错）217.3，4.3 218.2。kernel 表（每次调用 us，4 个 rank 平均）：

| | 线上 full | 第一版（只开交错） |
|---|---|---|
| plan（最后到的 rank） | `tdm_compact_plan` 9.6，含发送端量化 | 15.3，另有量化 2.4 |
| GEMM1（含生产者） | S1F 92.2（91.2–92.7） | 96.7（93.5–100.2） |
| GEMM2 | 52.8 | 53.8 |
| combine | sync 7.1 + reduce 3.9 | 11.6 |

读线上代码（`aiter/ops/flydsl/kernels/mega_moe_gfx1250/`），和 naive 不一样的地方：

- `compact_plan.py`：1 个 plan block（1024 线程）+ 128 个量化 block（`q128`，量化藏在 plan 的等待里）。每个 rank 的计数是一行
  `(gen16 << 16) | count` 的 dword，每个对端一条 TDM store；每个线程轮询 16 B，标签就在数据里，不用 fence。send list 在等计数时就排好。
- `s1f_stage1.py` / `s1f_ctl.py`（S1F）：
  - 常驻 512 个 CTA（每个 CU 2 个），4 个 buffer（CSV 是 2 个）。
  - 64 个生产者 CTA，每个是 4 个 wave 的流水（认领 / 读 / 两个写），动态认领 run，干完转去当消费者。
  - 消费者的第一个 tile 静态分配，之后从原子队列取；只有读 A 的 wave 等 flag，B 的 prologue 照常发；下一个 tile 的 flag
    在上一个 tile 的 epilogue 里预查；轮询间隔 `s_sleep 64`。
  - 一条 wire 行（2816 B）里 fp4 和 scale 连在一起，每个 run 一个 TDM gather 加一个 store。
  - **shared expert 优先不动排布**：plan 把它的 run 排在最前，消费者队列从它的第一个 m tile 开始转一圈（`s1f_stage1.py` 第 1737 行）。

#### 第二版（`f34608298`）：shared expert 优先改成线上的做法，plan 并入量化、计数整行 TDM 写

1. **shared expert 优先**：
   - 排布恢复原样，去掉 rot 和 GEMM 的 `expert_shift`。
   - GEMM 新加 `last_first`：有效的 M tile `[0, live)` 从最后一个专家的第一个 tile `sh = ceil(psum[E−2] / tile_m)` 开始，
     依次是 sh … live−1、0 … sh−1；padding tile 仍在最后。GEMM1 打开，GEMM2 不变。
   - plan 把每个 rank 最后一个专家（shared expert）的片段排在最前面发。
2. **plan**：
   - grid 是 1 + 99 个 WG（tpr 256；最多 128）：WG 0 做 plan，其余做发送端量化（照线上的 `_wire_quant`：一个 lane 一组 32 列，
     RoundUp 的 e8m0，`cvt_scalef32_pk8`）。去掉单独的量化 kernel（2.4 us）。
   - 每个 rank 的计数是一行 416 个 int32 `tag << 16 | count`（tag 是 phase 的低 16 位），wave p 用一条 TDM store
     （13 × 32 dword，系统级写穿）写到 rank p 的 `hist[奇偶][本 rank]`；每个 lane 按项轮询，直到标签对上。arena 的 `hist` 24.8 → 13.3 KB。
   - send_list 只依赖本 rank 的计数，挪到等待之前算。
   - kernel 名：plan `..._q99_sf_il`，GEMM1 `..._lastfirst`。
3. **量化的 amax 下限**：HIP 的 `dynamic_per_group_scaled_quant` 每组的 amax 从 `kAmaxFloor = 1e-10` 起（`csrc/include/quant_amax_floor.h`），
   线上 compact plan 的量化从 0 起。所以线上注释里说的"和 HIP 逐位一致"只在 amax ≥ 1e-10 时成立：全零的组线上 scale 是 0、HIP 是 92
   （fp4 都是 0，数值相同）；amax < 1e-10 的组两边的 scale 和 fp4 都不同。naive 照 HIP 从 1e-10 起。

开关（`naive_mega_moe.SendCfg`，环境变量；bench 的 `# naive experts` 行会打出来）：

| 变量 | 默认 | 含义 |
|---|---|---|
| `NAIVE_PRODUCERS` | 64 | GEMM1 的生产者 WG 数；0：退回 4.3 的单独 send kernel（plan 仍按下面两个开关） |
| `NAIVE_SHARED_FIRST` | 1 | shared expert 的片段最先发，GEMM1 从它的 tile 开始 |
| `NAIVE_INTERLEAVE` | 1 | 片段按接收端派发 tile 的顺序排 |
| `NAIVE_WAIT_TRAP` | 0 | 调试：等 flag 超过这么多次轮询就 trap，不挂死 |

测试（12-11，c3-1，GPU 上没有别人的进程）：

- 单卡 plan 8/8：每种配置跑两种顺序（4.3 的、4.4 的）。新加量化检查：每个 rank 的 x / x_scale 和 `dynamic_per_group_scaled_quant`
  逐字节比，输入里有全零、×1e-30、×1e30 的组（加下限之前，全零和很小的组对不上）。send 用 plan 量化出的 x。
  单卡 plan（最后启动的 rank，含量化）tpr 256 7.5–8.0 us；第一版不含量化是 8.6–9.4。
- 单卡 GEMM 25/25，`expert_shift` 用例换成 `last_first`（输出和不转一样）。
- 4 卡 2 层 MEGA-CHECK PASS（0.042257）；默认、`NAIVE_SHARED_FIRST=0`、`NAIVE_PRODUCERS=0` 三种配置，4 个 rank 的输出都和 4.3 逐位相同。

计时（12-11 03:34–03:37，交替 3 轮，GPU 上没有别人的进程；`run_s44.sh`，第一版用 `0cebc4a42` 的快照 `naive_step44/`）。单位 us/层：

| | 第 1 轮 | 第 2 轮 | 第 3 轮 | 平均 |
|---|---|---|---|---|
| 线上 full | 203.1 | 202.8 | 202.0 | **202.6** |
| 第二版 | 206.4 | 206.7 | 206.9 | **206.7** |
| 第二版，`NAIVE_SHARED_FIRST=0` | 207.8 | 208.0 | 207.7 | **207.9** |
| 第 5 步 | 211.9 | 211.0 | 211.6 | **211.5** |
| 第一版，`NAIVE_SHARED_FIRST=0`（之前最好） | 217.0 | 217.2 | 217.6 | **217.3** |
| 4.3 | 218.4 | 216.6 | 218.4 | **217.8** |

- plan 的改动省 9.4（217.3 → 207.9），shared expert 优先省 1.2。比第 5 步快 4.8，比线上 full 慢 4.0。

kernel 表（`PROF=1 bash run_s44.sh 256 1`，每次调用 us，4 个 rank 平均）：

| | 线上 full | 第二版 | 第一版（`NAIVE_SHARED_FIRST=0`） |
|---|---|---|---|
| plan（最后到的 rank） | 9.4，含量化 | 8.6，含量化 | 16.5，另有量化约 2.6 |
| GEMM1（含生产者） | 92.3 | 95.0 | 96.7 |
| GEMM2 | 53.4 | 53.9 | 53.3 |
| combine | 6.7 + 3.9 = 10.6 | 11.4 | 12.0 |
| 层间 torch kernel | 38.4 | 38.3 | 40.9（含量化） |

- plan 只比最后到的 rank。每次 graph 重放各 rank 在主机上的启动时刻不同，这个差落在第一层的 plan 上（plan 是 barrier），
  同一张表里第二版各 rank 的 plan 平均是 8.6–33.4，平均值不能比。
- 和线上还差的 4 us：GEMM1 +2.8，GEMM2 +0.5，combine +0.8。plan 已经持平。
- GEMM1 上 S1F 还有这些没对齐：只让读 A 的 wave 等 flag（B 的 prologue 先发）、在上一个 tile 的 epilogue 里预查 flag、
  常驻 kernel + 原子队列 + 4 个 buffer、wire 行（每个 run 一个 TDM）、生产者的 4 wave 流水和动态认领。

#### 第三版（本提交）：GEMM1 照 S1F 改 swizzle 分组和等 flag 的顺序

GEMM 新加三个编译期参数（`group_m`、`wait_sleep`、`b_first`），都由 `SendCfg` 的环境变量控制，只作用于 GEMM1：

| 变量 | 默认 | 含义 |
|---|---|---|
| `NAIVE_G1_GROUP_M` | 8 | GEMM1 的 swizzle 每组几个 M tile（S1F 的 `gm8`；原来 16，GEMM2 仍是 16） |
| `NAIVE_B_FIRST` | 1 | GEMM1 等 flag 之前先发 K tile 0 的 W 和 W scale，等到之后再发 A 和 A scale（S1F 里读 B 的 wave 不等 flag）。tile 0 仍是连着的 4 个拷贝，`s_wait_tensorcnt` 的计数不用改 |
| `NAIVE_G1_BUFFERS` | 0 | > 0 时 GEMM1 用这么多 buffer（S1F 是 4）；0 用 CSV 的 2 |
| `NAIVE_WAIT_SLEEP` | 1 | 轮询 flag 之间的 `s_sleep`（S1F 是 64） |

测试（12-11，c3-1，GPU 上没有别人的进程）：每个开关单独开、以及新的默认，2 层 MEGA-CHECK 都 PASS，4 个 rank 的输出和 4.3 逐位相同。

计时（交替 3 轮，us/层）。单个开关，以第二版为基准：

| 第二版 | `GROUP_M` 8 | 4 个 buffer | W 先发 | sleep 64 | sleep 8 |
|---|---|---|---|---|---|
| 206.8 | 205.0 | 205.0 | 205.8 | 206.3 | 206.9 |

组合：`GROUP_M` 8 + 4 个 buffer + W 先发 204.3，再加 sleep 64 是 204.4，`GROUP_M` 8 + W 先发（2 个 buffer）204.5，
`GROUP_M` 8 + 4 个 buffer 205.0。各开关的收益不能相加，基本是同一处的收益；在 `GROUP_M` 8 + W 先发之上，4 个 buffer 只多 0.2（噪声以内），
所以默认只开这两个，buffer 数仍按 CSV，每个 CU 驻留的 WG 数不变。

新默认和线上（12-11 04:00–04:03）：

| | 第 1 轮 | 第 2 轮 | 第 3 轮 | 平均 |
|---|---|---|---|---|
| 线上 full | 203.2 | 203.6 | 203.3 | **203.4** |
| 第三版（默认） | 204.6 | 203.8 | 204.3 | **204.3** |
| 第三版 + 4 个 buffer | 204.0 | 204.3 | 204.2 | **204.2** |
| 第二版 | 206.3 | 206.2 | 206.5 | **206.3** |
| 第 5 步 | 210.5 | 210.8 | 210.9 | **210.8** |

kernel 表（`PROF=1`，每次调用 us，4 个 rank 平均）：

| | 线上 full | 第二版 | 第三版（默认） | 第三版 + 4 个 buffer |
|---|---|---|---|---|
| GEMM1（含生产者） | 92.7 | 94.8 | 92.9 | 93.1 |
| GEMM2 | 53.5 | 53.9 | 53.9 | 53.9 |
| combine | 7.8 + 3.9 = 11.7 | 11.6 | 11.9 | 11.5 |
| plan（最后到的 rank） | 9.1 | 8.7 | 8.9 | 9.4 |

- GEMM1 追平 S1F。各 kernel 都和线上差 0.4 以内，剩下的 0.9 us/层在单个 kernel 上看不出来。
- S1F 还有这些没做：常驻 kernel + 原子队列、wire 行（每个 run 一个 TDM）、生产者的 4 wave 流水和动态认领、
  在上一个 tile 的 epilogue 里预查 flag。tpr 256 上不做也已持平；其他 tpr 还没测（第 6 步）。

#### 精简：只留 plan + GEMM1 里的生产者这一条路

目标是相对 4.1（`90007ef961`）改动最少：4.4 三版里有收益的改动都留下、写死，没收益的开关和退路都删掉。
前向只剩一条路：plan（含发送端量化）→ GEMM1（前 64 个 WG 是生产者）→ GEMM2 → combine。

| 留下（写死） | 收益（见上面三版） |
|---|---|
| 生产者放进 GEMM1，64 个 WG | 和 send kernel 比 1.7（第一版，221.4 / 223.1） |
| 片段按接收端派发 tile 的顺序排 | GEMM1 快 5.1（第一版） |
| plan 并入发送端量化、计数整行 TDM 写 | 9.4（第二版，217.3 → 207.9） |
| shared expert 优先（plan 先发它的片段，GEMM1 `last_first`） | 1.2（第二版） |
| GEMM1 `group_m` 8、K tile 0 的 W 在等 flag 之前发 | 2.3（第三版，206.8 → 204.5） |

删掉的：

- `SendCfg` 和它的环境变量（`NAIVE_PRODUCERS`、`NAIVE_SHARED_FIRST`、`NAIVE_INTERLEAVE`、`NAIVE_WAIT_TRAP`、
  `NAIVE_G1_BUFFERS`、`NAIVE_G1_GROUP_M`、`NAIVE_WAIT_SLEEP`、`NAIVE_B_FIRST`）。生产者数和 GEMM1 的 `group_m`
  是 `naive_mega_moe` 的常量 `PRODUCERS = 64`、`GEMM1_GROUP_M = 8`；4 个 buffer（多 0.2，噪声以内）、sleep 8 / 64 不再能选。
- 4.3 的 send kernel（`build_send` / `send`，`NAIVE_PRODUCERS=0` 的退路），生产者的 `slots`（GEMM1 里一直是 1）。
- plan 的 `shared_first` / `interleave`：只剩 4.4 的顺序。
- GEMM 的 `b_first`（并进 `wait`：有 `wait` 就先发 W）、`wait_sleep`（写死 `s_sleep(1)`）、`wait_max_iters`（调试 trap）。
- kernel 名随之去掉 `_sf_il`（plan）、`_bfirst`（GEMM1）。

没动：第 3 / 5 步的代码（`naive_moe_experts`、dispatch、barrier、route / psum / gather、arena 的 `recv_*`），留给 4.6 删。
单卡 plan 测试只测 4.4 的顺序；生产者在测试里单独成一个 kernel（`send`，512 个单 wave 的 WG），
因为一块 GPU 上放不下 4 个互相等对方行的 GEMM1。

验证（12-11，c3-2，`cguo_dsv41`）：

- 不用 GPU（`HIP_VISIBLE_DEVICES=-1 COMPILE_ONLY=1`，`/home/cguo/mega_bench/compile_step44_min.py`，tpr 256 EP4）：
  plan、GEMM1（含生产者）、GEMM2 三个 kernel 的 ISA 和精简前（`17196c4654`，开关取默认值）除了 kernel 名逐行相同
  （1144 / 1632 / 924 行），所以 4 卡输出和计时不变。
- GPU（10:38–10:41，`series_step44_min.sh`；开跑前连续 3 次检查没有别人的进程，跑的过程中也没有）：
  - 单卡：plan + 生产者 4/4（生产者是测试里新的 send kernel），GEMM 25/25，p2p 4/4。
  - 4 卡 tpr 256 2 层 MEGA-CHECK：精简后、精简前（`17196c4654` 的快照 `naive_step44_head/`，开关都取默认值）都 PASS（0.042257）；
    两边 4 个 rank 的输出逐位相同（`MEGA_OUT_DUMP`，`cmp_pull_dumps.py`）。
