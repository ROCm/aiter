# mega_moe_tp_gfx942：kernel 设计（任务划分与流水线）

<!-- 入口文档第 2 节只放骨架；这里给每个核心 kernel 的完整任务划分与逐拍流水线，写给要读 / 改 kernel 的人。
     只写当前实现，不写过程（哪个里程碑、谁定的、试过什么）；关键行链接到代码；与代码对不上就改这里。
     源码 docstring 已写全的规则（Rules）与命名（Naming）只链接过去，不在这里重复。 -->

本目录四个 kernel 各把单卡 op 的最后一步与其后的跨卡求和（all-reduce；`comm_mode="ag_rs"` 时为 reduce-scatter）合进同一个
kernel（down_tp 之后另有一个 gather kernel）：
- [decode_tp.py](decode_tp.py)：decode 档的 Down decode（单槽 / 槽对 / 槽对加 shared wave / 混合）+ 跨卡求和；
- [sum_tp.py](sum_tp.py)：中段（TP4、输出小于 `FUSED_MIN_BYTES`；ar 时到 `MID_MAX_M` 行）的 route_sum + 跨卡求和；
- [tp_reduce.py](tp_reduce.py)：融合档的 route_sum / sorted_sum + 跨卡求和（原子流式 Down 之后为拷贝模式）；
- [down_tp.py](down_tp.py)：融合档的 prefill / 流式 Down + 跨卡求和，其后接 gather（launch 名 `a8w4_tp_reduce`）；
  prefill 的计算体是单卡 [gemm2_a8w4.py](../moe_gemm_2stage/gfx9_fp8/gemm2_a8w4.py#L52) 的 TP 编译变体（见「Down_tp 的 prefill 计算体」节）。

另有 DP 的入口 kernel [quant_ag_tp.py](quant_ag_tp.py)（见「DP 入口：量化 + 汇集 a8w4_quant_ag_tp」节）与 down_tp
分块模式推送 partial 用的 SDMA 队列 [sdma.py](sdma.py)（见「token 分块 + SDMA one-shot 求和」节）。

计算部分就是 gfx9_fp8 的 kernel 主体（decode_tp 直接调用其 partials 函数；down_tp 的流式档 / prefill 档用其带编译期 TP 钩子的
流式 Down / prefill Down，钩子关闭时单卡 kernel 不变），任务划分与流水线见其
[kernels.md](../moe_gemm_2stage/gfx9_fp8/kernels.md)；host 分派见 [mega_moe_tp_gfx942.py](../../mega_moe_tp_gfx942.py) 与
[moe_a8w4.py](../../moe_a8w4.py#L2448) 的 `_TPHooks`。

## 先读：Gluon 风格的分阶段写法
每个 kernel 一节，先给一段 Gluon 风格的函数，一个 program = 一个 CTA。写法与计算部分的记号（M、H、TOPK、route、loc_ids、
routes、tree_sum、route_sum、wave_id、uniform、wait_vmem、ballot、atomic_add 等）沿用 gfx9_fp8
[kernels.md](../moe_gemm_2stage/gfx9_fp8/kernels.md) 的「先读」，这里只补跨卡的部分。不用纯 Triton，是因为这几个 kernel 的
要点在块级张量写法里无处可写：partial 留在 VGPR 还是经 LDS、写到哪张卡的哪块缓冲、用哪种可见性（system scope）、谁等谁、
等多久、哪个 wave 负责交换、barrier 保护什么。所以每段先用注释写**放置**（含跨卡缓冲）与**预取**，再按序言 / 稳态 / 收尾写
各阶段，Gluon 没有的操作写成伪操作；只求看懂、不求能运行（张量下标代替地址运算，省略 mask 与类型转换）。
```python
# —— 卡、token 与 partial ——
# rank：本卡号；WORLD：TP 卡数（decode_tp / sum_tp：2、4；tp_reduce / down_tp / quant_ag_tp：2、4、8）；peer：其余各卡。
#   各卡以同样的 M 做同样的调用：parity / epoch 的推进不靠 host 状态，CUDA graph 重放也照样推进。
# AR（comm_mode="ar"）：各卡输入同样的 M 个 token，各卡都要完整的 out bf16 [M, H]。
# DP（comm_mode="ag_rs"）：rank r 持 M_r 个 token，先汇集成 M = WORLD·M_r 行；token t 的 home(t) = t // M_r。
#   汇集：入口 a8w4_quant_ag_tp 把本卡的 M_r 行量化成 FP8 + 每 token scale（与单卡入口同一规则），连同路由写进各卡
#   inbox、按 epoch 置旗（不融合时 all_gather），见「DP 入口：量化 + 汇集 a8w4_quant_ag_tp」节。
#   每卡只要自己 token 的和：out bf16 [M_r, H]（decode_tp 例外：写 part [M, H] 里 home 的行，host 再取本卡的 M_r 行）。
# partial：本卡（中间维的 1/WORLD）对一个输出值的贡献，即单卡 kernel 本该写出的值；结果 = rank_sum(各卡的 partial)。
# X@s：rank s 上的对称缓冲 X（各卡同址同布局，地址查 tab）；X@rank 是本卡的。
# —— 划分单位 ——
# blk（decode_tp）：一个 token 的 16 个输出通道，NB = H/16，blk = token·NB + jj；交换 wave 的 lane l = 16s + c（rank s、通道 c）。
# unit（sum_tp、down_tp）/ 项（item，tp_reduce）：一个 token 的 512 列（down_tp：列块里的 512 列），CB = H/512，
#   sum_tp 的 u = t·CB + c；一个 wave 一个 unit / 项，一个 lane 一个 16 B 包（8 列）。
# tile（tp_reduce、down_tp）：TT 个相邻 token，tile i 从 token i·TT 起（末 tile 截到 M）。
# owner：收齐各卡 partial、求和、写出（AR 时再推给各 peer）的 rank。OWN_TILE（AR）：tile i 归 i % WORLD；
#   OWN_HOME（DP）：tile r + WORLD·i 是 rank r 的 token r·M_r + i·TT 起的 TT 个（截在 (r+1)·M_r，每卡 tpr = ⌈M_r/TT⌉ 个），
#   归 rank r（仍是 tile % WORLD）：owner 交错，同时在途的 tile 用上所有链路，不会都挤向一张卡。
#   sum_tp："ar2" 的 owner = u % WORLD，"dp" 的 owner = home(t)。decode_tp 无 owner（"ar" 各卡都求和，"dp" 只 home 求和）。
# 列块 q（down_tp）：列 [col0(q), col0(q) + CWD(q))，S = NSPLIT ≤ NSPLIT_MAX = 16 块，块宽都是 512 的倍数。CW 空时等宽：
#   CWD = H/S、col0(q) = q·CWD；CW = (w_0 … w_{S−1})（以 512 列为单位、按 grid 序、Σ = H/512；只配 prefill Down，不配 OS /
#   COPY）时 CWD(q) = 512·w_q、col0(q) = 512·Σ_{p<q} w_p，X / Y / gather 按块宽各走一支（DownTP._col0 / _by_width）；
#   flag / epoch 槽 v = q·tpq + tile，tpq = WORLD·⌈⌈m_max/WORLD⌉/4⌉（最大批在最小 TT = 4 下的 tile 数），按 NSPLIT_MAX·tpq 布局。
# 角色（down_tp，同一个 1-D grid 里交错）：C(s) 计算 WG（列块 s 的 Down，写完 route 行后 ctr[s] += 1）；X(q) reduce WG
#   （等 ctr，按 route 求和成 partial 发给 owner，置 RS）；Y(q) owner WG（等 RS、rank_sum、写 out 与 landing、置 AG）；
#   gather：第二个 kernel（launch 名 a8w4_tp_reduce），等 AG 后把 landing 里别卡求和的行拷进 out。
# COPY（down_tp）：计算 WG 用 agent 范围 bf16 原子加把各 route 加进本卡 routes 的 token 行（不写 loc），partial 即该行；
#   TOPK = 0（tp_reduce 拷贝模式）：partial 即 src（原子流式 Down 的输出，可以就是 out）的行。
# AG = 0（只配 OWN_HOME）：owner 只写自己的 out、不写 landing；AG flag 照发（告诉 peer 它的 partial 已读走），gather 不拷贝。
# shared 列：折叠的 shared expert 算一路 route（loc 的末列、routes 里 routed 行之后），TOPK = loc 的列数（含它）。
# quad（quant_ag_tp）：本卡 M_r 行里的 4q … 4q + 3；CTA w 轮取 quad w、w + nwg、…，wave i 管行 r = 4q + i，全局行 rank·M_r + r
# WIDTH（quant_ag_tp）：路由列数 = TOPK（含 shared 列），≤ WIDTH_MAX = 15；MW = 1 + 2·WIDTH：一行的元数据字数
# —— Down_tp 的划分与开关（DownTP 字段，编译期）——
# task_pad：每列块的 C 数，task_num（流式 task_num·GPB）向上取整到 XCD 整轮；GPB：流式每列块的列组数 = CWD/512。
# UPW：一个 tile 每 wave 的 unit 数；UX：X 一步的 unit 数（0 即 UPW），STEPS = UPW/UX。
# NX / NY（末块 NXT / NYT）：每列块的 X / Y 数；AX / AY：X / Y 段插在下一列块 C 的 AX/8、AY/8 处；
#   GX / GY：X / Y 一组的 tile 数（一组一次 wait_vmem + barrier + flag）。
# out0：AG = 0 时本卡 out 第 0 行对应的 token（rank·M_r），否则 0。
# ROUTE_AUX：C 写 routes（prefill 另有 loc）的 cache 位，默认 SYS（写穿）；SYS_NT = SYS | 2，另加 nt。
# PRO / LAS / PG / WPE：prefill C 的调度开关（结果逐位不变；PG 不配 PRO；LAS 只在 K < 512 时起作用）；DRY / TRACE / STAMP：只用于计时分析
#   （见 DownTP docstring）。
# RTA / XS：prefill C 写 route 行的算术（改结果位，各卡、各次仍逐位一致）：RTA 转 bf16 平局远离 0（(bits + 0x8000) >> 16）；
#   XS：C 只乘通道因子、不乘行 scale，X 求和时按槽乘（route_sum_s）。XS 不配 COPY；流式 Down 两者都不配。
# OS：分块模式（两卡、无 owner）的 one-shot 求和，见「token 分块 + SDMA one-shot 求和」节。
# —— 跨卡缓冲（对称、不缓存）——
# inbox：收 peer 的 partial。decode_tp int32 [2][WORLD][MAX_M·NB][16]；sum_tp int32 [2][WORLD][UNITS][256]；
#   tp_reduce bf16 [(WORLD−1)·rps, H]，区 (rank − owner − 1) % WORLD；down_tp bf16 [WORLD·rps, H]，owner 自己的在区 WORLD−1。
#   rps：一个源区的行数，OWN_TILE ⌈tiles/WORLD⌉·TT、OWN_HOME tpr·TT；tp_reduce 与 down_tp 共用一块 inbox（取大者）。
# landing：owner 推回的和。sum_tp（"ar2"）int32 [2][UNITS][256]；tp_reduce / down_tp bf16 [M_max, H]
#   （down_tp 分块模式：peer 的 SDMA 推来的 partial）。
# flags（tp_reduce / down_tp）int32：RS[i][s]（rank s 的 partial 已到 owner）在 i·WORLD + s；AG[i]（和已推出）在 slots·WORLD + i；
#   flags@q.RS[i][s] 即 rank q 上的。down_tp 用自己的 flags2 / epoch2，以槽 v 代替 tile i；flags2 之后另有分块模式用的
#   MAX_CHUNKS·CHUNK_WORDS = 4·128 字（见「token 分块 + SDMA one-shot 求和」节）。
# tab int64（按 int32 读）：各卡缓冲的地址。decode_tp [WORLD]（inbox）；sum_tp [2, WORLD]（inbox、landing）；
#   tp_reduce / down_tp [3, WORLD]（landing、inbox、flags；down_tp 的 tab2 把 flags 换成 flags2）；down_tp 分块模式的
#   tab3 [4, WORLD] = tab2 再加一行（[3][0]：本卡 SDMA 队列描述符的地址）；quant_ag_tp 的 qtab [2, WORLD]（qinbox、qflags）。
# 哨兵：decode_tp 的字 0xFFFFFFFF、sum_tp 的半字 0xFFFF，都是 kernel 不会写出的 NaN：数据就是 flag，不另设 flag、不要 fence。
# qinbox（quant_ag_tp）uint8 [M_max·REC]，REC = H + 128：行 g 在 g·REC，FP8 行后接 scale、WIDTH 个 id、WIDTH 个权重（各 4 B）
# qflags（quant_ag_tp）int32 [256·WORLD]：qflags[w][s]（rank s 的 CTA w 已推完）在 w·WORLD + s，存 ep 的低 30 位；建立时置零
# —— 本卡状态（普通显存，建立时与 reset() 时初始化）——
# parity[blk / u]（decode_tp / sum_tp）int32：本次用的 buffer b ∈ {0, 1}；每卡用完都翻 b ^= 1，复位与再写错开一次调用。
# epoch[i / v]（tp_reduce / down_tp）int32：本次 epoch = epoch + 1，flag 里存它（比低 30 位）；POISON = 1 << 30：owner 等 RS 超时。
# ctr[q]（down_tp）int32：列块 q 已完成的计算 WG 数（agent 范围原子加），= task_pad 即完成；gather 的 WG 0 清零。
#   分块模式每块一组：块 c 的在 ctr[c·NSPLIT_MAX + q]（ctr 共 NSPLIT_MAX·MAX_CHUNKS = 64 字）。
# err int32 [1]：等待超时置位，tp_reduce / down_tp（含分块模式）位 1、decode_tp 位 2、sum_tp 位 4、quant_ag_tp 位 8；
#   limit：等待上限，单位 LIMIT_TICKS = 1024 个 100 MHz 时钟；发现 err 已置位的等待只读一次就放弃。
# qepoch[w]（quant_ag_tp）int32 [256]：本次 ep = qepoch[w] + 1，写回在 copy 之后；reset() 清 qflags 与 qepoch（不碰 qinbox）
# —— 伪操作（计算部分的见 gfx9_fp8 先读）——
# s_load(t[i])：标量（SMEM）读，wave 内统一；keep(v…)：空的有副作用 asm，让这批标量读在此一起发出（否则各沉到首次使用处）
# sys_load(X@s[i]) / sys_store(X@s[i], v)：system scope 读写，写穿到目标卡显存、读绕过缓存；buffer 指令用
#   aux = SYS = sc0|sc1 = 17，decode_tp 用 one-as monotonic 的 global 读写。跨卡数据与同一 launch 内跨 XCD 的数据都用它
# shuffle(v, src)：取本 wave lane src 的 v（ds_bpermute）；readlane(v, k)：取 lane k 的 v 成标量
# ballot_any(p)：本 wave 有 lane 的 p 为真（ballot ≠ 0），wave 内统一，可直接做循环条件
# late, v = wait_until(load, done, limit)：反复 v = load() 直到 done(v)，每轮 s_sleep 2；memrealtime（100 MHz）计时，
#   满 limit·LIMIT_TICKS 就放弃（late = 真）；简写 wait_until(读什么, 到齐=条件)：同上，limit 省略
# atomic_or(err, bit)：global 原子 OR；wait_vmem()：s_waitcnt vmcnt(0)；gl.barrier()：s_barrier；tid：CTA 内线程号
# _DROP：越界的 buffer 偏移 0x7FFFFF00，读到 0、写被丢弃：让部分 lane「不读 / 不写」而不分支
# —— 语义 ——
# rank_sum(p_0 … p_{WORLD−1})：各卡 partial 转 f32，按 rank 0 … WORLD−1 的顺序相加，只舍入一次到 bf16（RTE）
# route_sum：partial = Σ_k routes[loc[t, k]]，f32 按槽顺序（loc < 0 加 +0），舍入一次（同单卡 a8w4_route_sum / sorted_sum）
# route_sum_s（XS）：partial = Σ_k fma(s[t, k], routes[loc[t, k]])，f32 按槽顺序、舍入一次；
#   s[t, k] = x_scale[t, k]·sorted_weights[loc[t, k]]（C 不开 XS 时乘的同一个 f32 积），折叠 shared 列为 1
#   （其行已由 shared 的 Down 乘过），loc < 0 为 0
# canonical(v)：恰为哨兵的值改成另一个 NaN（字 0x7FFFFFFF、半字 0x7FFF）：发出去的数据不会被当成「未到」
# —— 各路径的条件与 kernel 调用顺序 ——
# host：forward（AR）/ _forward_ag_rs（DP）经 moe_a8w4._TPHooks 替换 op 的最后一步；op 的分档见 gfx9_fp8 先读。
#   同一 _TPHooks 每次调用还给 op 自己的 kernel 选项（各选项的效果见 gfx9_fp8 kernels.md 对应 kernel 节）：
#   stream_routes（padded I ≥ STREAM_ROUTES_MIN_I = 512，即 DeepSeek-V4.1）：流式档的 Down 不用原子加，按排序行写 route 行
#   （compile_a8w4_down_stream 的 ATOMIC=False，只由钩子编译），prep 不清零 out，折叠 shared 的 M 行接在 routes 末尾，
#   由 sum_tp / tp_reduce / down_tp（或单卡的 a8w4_route_sum）求和：每次调用逐位相同；Qwen（I 320 / 192）用单卡的原子 Down。
#   stream_pipe / stream_slim（(WORLD, H) ∈ STREAM_DOWN_PIPE = {(4, 5120)} / STREAM_DOWN_SLIM = {(4, 5120), (2, 2560)}）：
#   流式 Down 的 PIPE / 块 32 共享 tile 每个 64-K 步从 LDS 读激活（LDS_ACTS；DeepSeek-V4.1 的 K576 默认已如此），down_tp 的
#   流式 Down 同样取；unpad（UNPAD_I，见下）；shared_gemm（SHARED_GEMM，按 (N, K) 查表，M 为层算的全部行，DP 即 WORLD·M_r）：
#   折叠 shared 的 Gate/Up FP8 GEMM (1152, 5120) 从 M 4096 起换 tile（64, 192, 256）；shared Down 用单卡 op 自己的 GEMM。
# unpad（I 补零到 64 的倍数时，如 Qwen3.8 TP4 的 160 补到 192）：逐路由 decode Gate/Up 只算真通道（I_REAL）；decode_tp
#   （单槽 / 槽对）与流式 Down 的末 64-K 步只算真的 32-K 半（K_REAL）；流式 bm < STREAM_UNPAD_QUANT_MIN_BM = 64 时
#   Gate/Up 不融合量化：轻 wave Gate/Up 只盖真通道（I_REAL）→ a8w4_row_quant_fp8 → Down；bm64 仍是融合量化的补零 tile。
# 对称缓冲 ws 只在 WORLD ∈ FUSED_WORLDS = (2, 4) 时建，否则都不融合。
# decode 档上限：DECODE_TIER_MAX_M[(WORLD, H)]（(2, 2560) 为 6、(4, 2560) 为 10、(4, 5120) 为 6），
#   其余用 op 的 _decode_max_m（H5120 为 10）。(4, 5120) 含 DeepSeek-V4.1 的主层与 MTP 层（E128）；DP 按 M = WORLD·M_r 比。
# AR：
#   decode（M ≤ DECODE_TP_MAX_M = 32 且在 decode 档）：op 的 decode 前段 → decode_tp：
#     M < 3 单槽 a8w4_down_decode_tp；M ≥ DECODE_TP_PREQUANT_MIN_M = 3 且槽对放得下时槽对 a8w4_down_decode_pq_tp
#     （op 给的是单槽输入时层先 row_quant_decode(mid)）。
#     带 shared expert 时取下面第一个成立的（topk：routed 列数）：
#     混合（M ≤ DECODE_SHARED_MIXED_MAX_M = 10 且 M·topk·I ≤ DECODE_SHARED_MIXED_TP_MAX_WORK = 10368）：a8w4_gateup_decode
#       （SHARED 形态）→ a8w4_down_decode_mixed_tp，M ≥ DECODE_TP_DEFER_MIN_M = 2 时带 DEFER（见 decode_tp 节）；
#     槽对加 shared（本可折叠进槽对 Down，M ≤ DECODE_SHARED_PAIR_TP_MAX_M = 7）：a8w4_gateup_decode（SHARED 形态）→
#       a8w4_row_quant_decode → a8w4_down_decode_pq_shared_tp（MIXED：多一个 wave 算 shared 的 FP8 Down），无旁路 stream；
#     折叠（op 只在槽对 Down 时折叠）：旁路 stream 上 shared 的 FP8 GEMM 链与 routed 的 decode 前段并行（gfx9_fp8
#       「shared expert 折叠」），join 后 a8w4_down_decode_pq_shared_tp（SHARED：再加 out 里 shared 的值）。
#     DeepSeek-V4.1 TP4 主层（H 5120、topk 6、I 576）：M1–3 混合、M4–6 槽对加 shared；decode 档里不出现折叠。
#     其 MTP 层（E128、topk 3）：M1–6 混合。两层 M ≥ 7 都出 decode 档：走流式档（shared 折叠进流式 Down，中段 sum_tp）。
#   融合（_fuses：M ≥ FUSED_MIN_M = 33、2·M·H ≥ FUSED_MIN_BYTES = {2: 2 MiB, 4: 1 MiB}，且 M > MID_MAX_M[(WORLD, H)]（缺省 0））：
#     prefill Down 且 (WORLD, H) ∈ STREAM_SPEC：down_tp → gather（计算体为 gfx9_fp8 prefill Down 的 TP 变体，见 Down_tp 节）
#       （DownTP 字段 = STREAM_SPEC 叠 DOWN_TUNE，见 Down_tp 节「当前分档」）
#       (2, 2560) 的 M ≥ 8192（CHUNK_SPEC）且各卡都有 SDMA 队列（_Workspace.sdma_table()）时按 token 分块：每块一个
#       one-shot down_tp（OS），最后 gather 加上 peer 推来的 partial（CHUNK_DOWN：AITER_MEGA_MOE_TP_CHUNK=0 关闭），
#       见「token 分块 + SDMA one-shot 求和」节
#     流式 Down 且 STREAM_TIER_SPEC 对该 M 有值：down_tp（流式；原子 Down 时 COPY，stream_routes 时写 route 行）→ gather
#     其余：op 的 Down → tp_reduce（a8w4_tp_reduce；原子流式 Down 之后为拷贝模式）
#   中段（未融合，_mid_fuses：M ≤ ws.mid_m、M·CB ≥ WORLD；op 走流式 / prefill 档）：
#     ws.mid_m = min(m_max, max(输出 < FUSED_MIN_BYTES 的最大 M, MID_MAX_M[(WORLD, H)]))，WORLD ∉ MID_WORLDS = (4,)
#     或 H % 512 ≠ 0 时为 0；MID_MAX_M = {(4, 5120): 1024}：这些层到 1024 行越过 FUSED_MIN_BYTES 也走这里
#     写 route 行的 Down（prefill；流式 stream_routes）→ sum_tp "ar2"（a8w4_route_sum_tp）；原子流式 Down 之后 → all_reduce
#   其余：op 原样 → all_reduce（custom all-reduce；输出 ≥ AR_RCCL_MIN_BYTES 时 RCCL）
# DP：汇集 → 同一个 op（M = WORLD·M_r，条件同上），融合 kernel 换成只写 home 的版本（名字加 _rs）：
#   汇集（_entry_fuses：ws 有 qinbox、H % 512 = 0、路由列数 ≤ quant_ag_tp.WIDTH_MAX = 15、op 在该批的档收预量化行，
#     即 moe_a8w4._prequant_ok）：a8w4_quant_ag_tp，op 经 hook 的 x_scale 收 FP8 行、不再量化；不成立时 all_gather(x, ids, w)
#     qinbox 只在 AITER_MEGA_MOE_TP_DP_ENTRY ≠ 0（DP_ENTRY_FUSED）且不满 2 GiB 时建（_Workspace.add_entry）
#     op 收预量化行时：流式与 prefill 的 prep 只排序（a8w4_stream_sort），只去重 Gate/Up 的 decode 只写计划
#     （a8w4_row_plan_decode），逐路由 decode 与混合 Gate/Up（PREQUANT）直接读 FP8 行
#   decode：decode_tp "dp"（…_tp_rs，不带 DEFER；shared 的三种同 AR，按 M = WORLD·M_r 选：DeepSeek-V4.1 TP4 只有
#     M_r 1 在 decode 档：主层槽对加 shared、MTP 层混合；M_r ≥ 2 走流式档）；中段：sum_tp "dp"（a8w4_route_sum_tp_rs；原子流式 Down 之后同「其余」）
#   融合（_fuses 不看 MID_MAX_M：仍以 FUSED_MIN_BYTES 为界）：prefill Down 且 STREAM_SPEC：down_tp（OWN_HOME、AG = 0，
#     字段再叠 STREAM_SPEC_DP 与 DOWN_TUNE_DP，…_tp_rs，不分块）→ gather（只等 AG）；流式 Down 不融合（STREAM_TIER_SPEC_DP 为空）→
#     tp_reduce（OWN_HOME、AG = 0，a8w4_tp_reduce_rs）
#   其余：reduce_scatter_ordered（custom reduce-scatter，或 all_to_all 后本卡按 rank 序 f32 相加）
```

## DP 入口：量化 + 汇集 a8w4_quant_ag_tp（[quant_ag_tp.py](quant_ag_tp.py#L160)）
DP（`comm_mode="ag_rs"`）每层在 op 之前的入口 kernel：一次 launch 代替 all_gather(x, ids, w) 与 op 对 M 行的输入量化。
每卡只量化本卡的 M_r 行，连同路由写进本卡的输出与各 peer 的 qinbox，然后置旗；等齐各 peer 的旗后，从本卡 qinbox
把它们的行拷进输出（xq / xs / ido / two 各 M 行，各卡逐位相同）。
字节与 op 自己的输入量化逐位相同，op 经 [`_TPHooks.x_scale`](../../moe_a8w4.py#L2499) 收这些行、不再量化：
流式与 prefill 的 prep 只排序（`a8w4_stream_sort`，[QUANT=False](../moe_gemm_2stage/gfx9_fp8/stream_a8w4.py#L1251)；DP 不分块，
不走 moe_sorting），只去重 Gate/Up 的 decode 只写计划
（`a8w4_row_plan_decode`，[L1300](../../moe_a8w4.py#L1300)），逐路由 decode 直接读 FP8 行（[L1484](../../moe_a8w4.py#L1484)）；
混合 Gate/Up decode 以 PREQUANT 读 FP8 行（[L1592](../../moe_a8w4.py#L1592)）。
条件见 [_entry_fuses](../../mega_moe_tp_gfx942.py#L1386)（op 侧 [_prequant_ok](../../moe_a8w4.py#L3141)），host 侧见
[_quant_gather](../../mega_moe_tp_gfx942.py#L1402)；ds DP4（H5120）的各档 M_r 都走它。
协议同 tp_reduce（设备上的 epoch、system scope 的发布 / 获取、限时等待）；命名与规则 1–5 见 [docstring](quant_ag_tp.py#L25)。

**Gluon 风格**
```python
# grid = nwg = min(256, ⌈M_r/4⌉) 个 CTA，256 线程 = 4 wave；CTA w 轮取 quad q = w、w + nwg、…，wave i 管行 4q + i
# 放置：全部 global ↔ VGPR 直读直写，不用 LDS。push 一行：2·CHUNKS 条 16 B x 读与 ids、tw 各 1 条 4 B 读一起发出，
#       预取距离 0（不跨 quad）；max|x|、s、1/s 在 VGPR（64 lane 同值）。FP8 字先普通写本卡 xq，同一组寄存器再
#       sys_store 到各 peer 的 qinbox；元数据一 lane 一字（lane 0 scale、1..WIDTH id、WIDTH+1..MW−1 权重），同样两路写出。
#       copy 一行：各 peer 的 CHUNKS 条 16 B + 1 条 4 B sys_load 全部先发，再普通写进 xq / xs / ido / two。
#       qflags 用 sys_load / sys_store，err 用 sys_load 与 atomic_or；x、路由、tab、epoch 与四个输出普通读写
@gluon.jit
def a8w4_quant_ag_tp(x, ids, tw, xq, xs, ido, two, tab, epoch, err, m, rank, limit, nwg):   # WORLD、H、WIDTH 编译期
    w, l = gl.program_id(0), lane_id()
    ep = uniform(epoch[w]) + 1                     # 序言：普通读；tab 的 2·WORLD 个地址也普通读成 uniform
    want = ep & _EPOCH_BITS                        # 旗值：ep 的低 30 位（_EPOCH_BITS = POISON − 1），不带 POISON
    peers = [(rank + k) % WORLD for k in range(1, WORLD)]   # 第 k 步各卡写向不同的 peer
    def store_meta(g, word):                       # 3 条 4 B 普通写；不相关的 lane 偏移 _DROP（不分支）
        if l == 0: xs[g] = word                    # scale 的位
        elif l <= WIDTH: ido[g, l − 1] = word
        elif l < MW: two[g, l − 1 − WIDTH] = word
    for q in range(w, ⌈m/4⌉, nwg):                 # 稳态一 push
        r = 4 * q + wave_id(); g = rank * m + r    # r ≥ m 的 wave 读写都 _DROP，照样走到两个 barrier
        v = x[r, cols].to(f32)                     # cols：块 c 的 1024c + 16l + [0, 16)，c < CHUNKS
        word = ids[r, l − 1] if 1 <= l <= WIDTH else tw[r, l − 1 − WIDTH]   # l = 0、l ≥ MW 读 0
        s = row_scale(max(abs(v)))                 # 位按无符号比（NaN 胜 Inf）+ 6 步 shuffle_xor 蝶形：64 lane 同值
        odd = ballot_any(s < SCALE_MIN or s > 3e38 or isnan(s))   # SCALE_MIN = 2^-60；wave 内统一
        y = to_fp8(clamp(v / s, ±240)) if odd else quant_fast(v, s, 1)   # 两路都与 quant_row 逐位相同
        xq[g, cols] = y
        for p in peers: sys_store(qinbox@p[g, cols], y)
        if l == 0: word = bits(s)
        store_meta(g, word)
        for p in peers: sys_store(qinbox@p[g, H + 4 * l], word)   # l < MW
    wait_vmem(); gl.barrier()                      # 发布：4 个 wave 推出的行与元数据都已写完，才置旗
    if tid == 0:
        for p in peers: sys_store(qflags@p[w][rank], want)
    if wave_id() == 0:                             # 获取：只有 wave 0 等；lane s（s < WORLD、≠ rank）读 rank s 的旗
        late, _ = wait_until(sys_load(qflags@rank[w][s]), 到齐=都等于 want)   # 轮询前先 sys_load(err)
        if late and l == 0: atomic_or(err, 8)      # 超时照常往下拷：结果错、不挂起
    gl.barrier()                                   # wave 1–3 在此等 wave 0：见齐旗后全 CTA 才读 qinbox
    for q in range(w, ⌈m/4⌉, nwg):                 # 稳态二 copy：同一组 quad
        r = 4 * q + wave_id()
        got = [(g, sys_load(qinbox@rank[g, cols]), sys_load(qinbox@rank[g, H + 4 * l]))   # l < MW
               for g in [s * m + r for s in peers]]   # (WORLD−1)·(CHUNKS+1) 条读全部先发
        for g, y, word in got:
            xq[g, cols] = y; store_meta(g, word)   # 普通写
    if tid == 0: epoch[w] = ep                     # 收尾：普通写
```

**任务划分**

| 层级 | 形状 / 数量 | 负责的数据 |
|---|---|---|
| grid | nwg = min(256, ⌈M_r/4⌉) | CTA w：quad w、w + nwg、… |
| CTA | 256 线程 = 4 个 wave | 一个 quad：本卡 4 行 + 各 peer 同号 4 行 |
| wave | 每个 quad 1 行 | push 本卡行 r，copy 各 peer 的行 r |
| lane | 每块 16 列 + 1 个元数据字 | lane < MW：scale / id / 权重之一 |
| 列步 | CHUNKS = ⌈H/1024⌉ 块 | 一行的各块同时在途 |

M_r ≤ 1024 时每个 CTA 恰一个 quad，更大时轮取；H % 1024 = 512（`HALF`）时末块只用 lane 0–31。

**流水线**（每个 CTA；不跨 quad 预取）
```text
序言（body L174）：epoch[w] 普通读 → ep、want；tab 的 2·WORLD 个地址普通读（uniform），建各卡缓冲的描述符
push（每个 quad，L248）：
  1. 2·CHUNKS 条 16 B x 读（行 r；r ≥ M_r 与 HALF 末块 lane ≥ 32 的 _DROP）
     + ids、tw 各 1 条 4 B 读（lane 1..WIDTH 读 ids、WIDTH+1..MW−1 读 tw，其余 _DROP）：全部在途
  2. bf16 → f32；|v| 按位取 max，6 步 shuffle_xor 蝶形 → peak（64 lane 同值）
  3. s = peak/240（0 → 1）、recip = 1/s：各一次 IEEE 除法；odd = ballot_any(s 越界或 NaN)（L289）
  4. 每块：FP8 字（odd：逐值 IEEE 除法；否则 quant_fast(v, s, 1)，L291）→ 1 条 16 B 普通写 xq[g]
     → WORLD−1 条 16 B sys_store 到 qinbox@p[g]（peers 顺序，L293）
  5. 元数据字：3 条 4 B 普通写 xs / ido / two（按 lane 分流）→ WORLD−1 条 4 B sys_store 到 qinbox@p[g]（L301）
发布（L371）：wait_vmem → barrier → WORLD−1 条 4 B sys_store qflags@p[w][rank] = want（只 tid 0 的偏移有效）
获取（L309）：wave 0：sys_load err → lane s（s < WORLD、≠ rank）sys_load 本卡 qflags[w][s]，ballot 是否有 ≠ want；
  未齐 s_sleep 2 再读，满 limit·LIMIT_TICKS（err 已置位：读一次）放弃，lane 0 atomic_or(err, 8)；
  wave 1–3 直接到 barrier（L335）等 wave 0
copy（每个 quad，同一组，L337）：
  6. 各 peer s：CHUNKS 条 16 B + 1 条 4 B sys_load 本卡 qinbox 行 s·M_r + r，共 (WORLD−1)·(CHUNKS+1) 条全部先发
  7. 逐个 peer 行：CHUNKS 条 16 B 普通写 xq[g] + 3 条 4 B 普通写 xs / ido / two（L365）
收尾（L382）：普通写 epoch[w] = ep（只 tid 0 的偏移有效）
```
行号：[body](quant_ag_tp.py#L174)、[columns](quant_ag_tp.py#L222)、[push](quant_ag_tp.py#L248)、
[_fp8_words](quant_ag_tp.py#L123)、[store_meta](quant_ag_tp.py#L230)、[发布](quant_ag_tp.py#L371)、[wait](quant_ag_tp.py#L309)、
[copy](quant_ag_tp.py#L337)、[_spin](tp_reduce.py#L162)、[host 调用](../../mega_moe_tp_gfx942.py#L1412)。

**命名**
- kernel / launch 名 `a8w4_quant_ag_tp`（[L385](quant_ag_tp.py#L385)）；入口融合时它是 `last_path` 的第一项
  （[L1320](../../mega_moe_tp_gfx942.py#L1332)）。
- launch 参数 `(x, ids, tw, xq, xs, ido, two, tab, epoch, err, m, rank, limit, nwg)`（[L161](quant_ag_tp.py#L161)）；
  形状、qinbox 行布局与 qflags 下标见 docstring 的 Naming（[L25](quant_ag_tp.py#L25)）。
- host 传 `ws.qtab`、`ws.qepoch`、`_err`、`_limit_of(M)`、`grid(m)`；ids / tw 先转成连续的 int32 / f32
  （[L1314](../../mega_moe_tp_gfx942.py#L1326)）。
- 常量：`ERR_TIMEOUT` = 8（[L87](quant_ag_tp.py#L87)）、`NWG_MAX` = 256、`META` = 128、`WIDTH_MAX` = 15、
  `SCALE_MIN` = 2^-60（[L112](quant_ag_tp.py#L112)）。
- 编译期：`REC` = H + META、`CHUNKS` = ⌈H/1024⌉、`HALF`（H % 1024 = 512）、`MW` = 1 + 2·WIDTH（[L169](quant_ag_tp.py#L169)）。
- 缓冲大小：[inbox_bytes](quant_ag_tp.py#L95) = rows·(H + META)（host 取 rows = m_max = max_local_tokens·WORLD）、
  [flag_words](quant_ag_tp.py#L100) = NWG_MAX·WORLD。
- 代码里：`quads` = ⌈m/4⌉；`r` 本 wave 的行（4q + wave），`ok` = r < m，`g` 全局行（push rank·m + r，copy s·m + r）。
- `cols` 本 lane 各块的（首列, 有效）；`raw` x 字；`peak` / `scale` / `recip` / `odd`；`meta` 本 lane 的元数据字。
- `peer_inbox` / `peer_flags` / `own_inbox` / `own_flags` 是各卡缓冲的描述符；`rows` 是 copy 先发的读。

**流水线不变量**（docstring Rules 1–5 见 [L32](quant_ag_tp.py#L32)：设备上的 epoch、发布 / 获取、跨调用复用、
无死锁、等待有界；下面补实现层面的）
1. push 与 copy 用同一个 `_loop(w, quads, nwg, …)`（[L370](quant_ag_tp.py#L370) / [L381](quant_ag_tp.py#L381)），
   各卡 nwg = grid(M_r) 相同：CTA w 拷的正是各 peer 的 CTA w 推来的行，所以每个 CTA 一个旗 qflags[w][s] 就够。
2. 置旗前本 CTA 推出的数据都已写穿：gfx942 的 vmcnt 也计写（写确认后才减），[L371](quant_ag_tp.py#L371) 的 vmcnt(0)
   等到本 wave 的 sys_store 都确认，barrier 之后 tid 0 才置旗；获取端 wave 1–3 在 [L335](quant_ag_tp.py#L335) 的 barrier
   等 wave 0 的 [wait](quant_ag_tp.py#L309)。
3. qinbox 按全局行 g 分区：rank s 只写行 [s·M_r, (s+1)·M_r)，各源互不重叠；本卡的行只写本卡输出、不进 qinbox，
   copy 也只读 peers 的行。
4. 各卡输出逐位相同：推给 peer 的与写本卡输出的是同一组寄存器（FP8 字、元数据字），copy 原样搬运、不再计算。
5. 量化与 op 的输入量化逐位相同：校正商与穷举核对见 [_fp8_words](quant_ag_tp.py#L123)；odd（[_scale_odd](quant_ag_tp.py#L115)）
   由 ballot 得出、wave 内统一，整 wave 改走逐值 IEEE 除法。
6. 越界不分支：r ≥ M_r 的 wave、HALF 末块的 lane 32–63、元数据 lane ≥ MW 的读写都用 _DROP 偏移，所以 4 个 wave
   都走到两个 barrier。
7. _DROP 偏移越过每个描述符：qinbox 描述符的大小 M·REC 是 256 的倍数（REC 是 128 的倍数，M = WORLD·M_r 为偶数），
   且 M ≤ M_max（host 查 M_r ≤ max_local_tokens，[L1284](../../mega_moe_tp_gfx942.py#L1296)）、add_entry 只在
   M_max·REC < 2^31 时建（[L773](../../mega_moe_tp_gfx942.py#L785)），所以 M·REC ≤ 0x7FFFFF00 = _DROP；x、xq 等其余
   描述符都小于 M·REC，flags / epoch 只有几 KiB。
8. 只有 tid 0 写旗与 epoch（其余线程的偏移 _DROP）；epoch[w] 在 copy 之后写回（[L382](quant_ag_tp.py#L382)），
   只有 CTA w 读写它。
9. 旗只存 epoch 的低 30 位、不带 POISON：push 从不等待，置旗前没有可超时的等待；超时的处理见规则 5。limit 由
   [_limit_of](../../mega_moe_tp_gfx942.py#L1649) 给：本实例首次见该 M 时 300 s，之后 10 s。
10. peers = (rank + k) & (WORLD − 1)（[L205](quant_ag_tp.py#L205)）：第 k 步各卡写向不同的 peer；位与要求 WORLD
    为 2 的幂（断言 WORLD ∈ {2, 4, 8}）。
11. M_r = 0 时 host 不发 kernel（[L1310](../../mega_moe_tp_gfx942.py#L1322)），各卡 M_r 相同：规则 3 要的 M_r ≥ 1 成立。

**资源**
- LDS：0；barrier：2（发布前、获取后）。VGPR / 占用：未测。
- 寄存器：push 一行的 2·CHUNKS 条 x 读同时在途，每 lane 8·CHUNKS 个字（H5120 为 40），展开成 16·CHUNKS 个 f32
  直到量化完；copy 先发 (WORLD−1)·(4·CHUNKS + 1) 个字（TP4 H5120 为 63）；缓冲描述符 2·WORLD + 10 个。
- 跨卡缓冲（自己的 IPC 对称堆，uncached，建立时置零）：qinbox M_max·(H + 128) B（TP4 H5120、max_local_tokens 8192
  约 164 MiB），qflags 256·WORLD·4 B（TP4 4 KiB）；本卡 qepoch int32 [256]。
- 流量：每卡向每个 peer 写 M_r·(H + 4·MW) B，copy 再从本卡 qinbox 读 (WORLD−1)·M_r 行；大 M_r 受 xGMI 单链带宽
  限制（TP4 H5120 实测每链约 43 GB/s：M_r 8192 约 0.96 ms；M_r = 1 约 8.6 µs）。

## A8W4 Down decode 跨卡版 decode_tp（[decode_tp.py](decode_tp.py#L394)）
decode 档的 Down decode：主体与单卡 kernel 相同（gfx9_fp8 [kernels.md](../moe_gemm_2stage/gfx9_fp8/kernels.md) 的「A8W4 Down
decode（核内量化）」「A8W4 Down decode 槽对（预量化）」「混合 Down decode：shared FP8 作末 wave」三节），只把最后一步
「W 个 wave 的部分和经 LDS 相加后写 bf16 out」换成：一个 wave 与各卡交换 16 通道块的 f32 partial，按 rank 序相加后写出。
一次 launch 替换 Down 与其后的 all-reduce（"dp"：reduce-scatter）。变体：单槽 `a8w4_down_decode_tp`（单卡核内量化 Down
的逐路由形态：`compile_a8w4_down_decode_mixed` 不带 SHARED，每列一个 wave）、槽对
`a8w4_down_decode_pq_tp`、槽对加折叠 shared `a8w4_down_decode_pq_shared_tp`、槽对加 shared wave（`MIXED`，kernel 名
`a8w4_down_decode_pq_mixed_tp`，host 记的 launch 名同折叠的 `a8w4_down_decode_pq_shared_tp`）（以上
[compile_down_decode_tp](decode_tp.py#L394)）与混合 `a8w4_down_decode_mixed_tp`
（[compile_down_decode_mixed_tp](decode_tp.py#L665)），共用交换 [_exchange](decode_tp.py#L297)（= [_exchange_send](decode_tp.py#L196)
+ [_exchange_recv](decode_tp.py#L256)）；host 侧见 [_decode_down](../../mega_moe_tp_gfx942.py#L1527)。
`MIXED` = (E, KP)（[L414](decode_tp.py#L414)；只配槽对、不配 SHARED）：Down 的输入是混合 Gate/Up 的中间结果经行量化，
routing 末列是 shared expert，TOPK、W 都含它。前 W − 1 个 wave 照常算 TOPK − 1 个 routed 槽；末 wave
（[shared_wave](../moe_gemm_2stage/gfx9_fp8/decode_a8w4.py#L690)）就地读 shared 的 FP8 Down 权重（[N, KP]，16 行 × 64-K
块布局）算 shared 的那份，partial = routed 的和 + 它（[down_decode_pq_mixed_sum](../moe_gemm_2stage/gfx9_fp8/decode_a8w4.py#L784)）；
它与 routed wave 一样自己写 LDS 行、只隔 wave 级 fence 就做 MFMA。
单卡的槽对 Down 没有 MIXED；有了它，「槽对加 shared」不用旁路 stream 上的折叠 shared 链（见文首的路径）。
`K_REAL`（I 补零，单槽 / 槽对）：K − K_REAL ≥ 32 时末 64-K 块只读、只乘前 32-K 半，每个累加器 1 条 MFMA
（[_decode_tail](../moe_gemm_2stage/gfx9_fp8/decode_a8w4.py#L361)；lane 取哪段 K 见
[down_decode_mixed_partials](../moe_gemm_2stage/gfx9_fp8/decode_a8w4.py#L1780) /
[down_decode_pq_partials](../moe_gemm_2stage/gfx9_fp8/decode_a8w4.py#L455) 的 docstring）。层在 UNPAD_I 且
`weights.inter < I` 时传（[L1610](../../mega_moe_tp_gfx942.py#L1622)，routed 与折叠的调用），混合与槽对加 shared 不传。
混合在 "ar" 且 M ≥ `DECODE_TP_DEFER_MIN_M` = 2 时带编译期 `DEFER`（launch 名不变，
[_exchange_pair_deferred](decode_tp.py#L352)）：偶数 token 若有下一个 token，其 WG 发完即退，它的块由下一个 token 的 WG
收齐、求和、写出。原因：DS TP4 的混合 WG（8 wave）在 M = 2 时要跑两轮，等 peer 的 WG 占着槽位；一半 WG 不等，第二轮就早开始。

**Gluon 风格**
```python
# grid = (G, M)，64·W 线程。单槽 / 混合：G = H/32，WG 管 32 通道 = 块 2j、2j+1；槽对：G = H/16，WG 管块 j
#   W：单槽 TOPK（每列一个 wave，≤ 16）；槽对 min(⌈TOPK/2⌉, 3)，MIXED min(⌈(TOPK−1)/2⌉, 3) + 1；混合 TOPK（末列 shared
#   也占 wave），TOPK + 1 是 4 的倍数且放得下时 TOPK + 1（shared 列拆给两个 wave，各管一个 16 行块；DS TP4 为 8）
# 放置：主体同单卡：每个 wave 自己的 mq 行与 LUT 副本在 LDS（写完只隔 wave 级 fence），权重直进 VGPR，各 wave 的部分和
#       写 LDS part；序言先发的 64-K 块：单槽 min(3, 全部)、槽对 min(6, 全部)、混合全部（K/64）；MIXED 的 routed wave
#       同槽对，shared wave 全部 K/64 块（不等 id）。
#       交换不用 LDS：本卡 partial 在交换 wave 的 VGPR；peer 的 partial 由 peer sys_store 进本卡 inbox，本 wave 轮询读回。
#       交换的标量状态（parity[blk]、err、tab）在 barrier 之后与 part 的 LDS 读一批发出
@gluon.jit
def a8w4_down_decode_tp(mid, mid_scale, topk_ids, topk_weight, w2, w2_delta, w2_scale, out, M,
                        tab, parity, err, rank, limit):   # DEST、WORLD、MAX_M = 32、DEFER、变体都是编译期常量
    j, token = gl.program_id(0), gl.program_id(1)
    # 序言 + 稳态：单卡 kernel 到「part 写进 LDS」为止（SHARED：序言另读 out[token, 16j + c] = 本 rank 的 shared 输出；K_REAL：末块只算前 32-K 半）
    part = down_decode_mixed_partials(…, SHARED=False)  # 槽对：down_decode_pq_partials；混合：同函数 SHARED=True
    #   MIXED 的 wave W−1（shared_wave）：发 shared 行 mq[token, TOPK−1] 与全部 shared 权重块，行写进 LDS 零行之后，
    #   wave 级 fence 后 K/64 步 × 2 MFMA，写 part[(W−1)·32 + c]（live 才非 0）
    gl.barrier()                      # 保护：W 个 wave 的 part 都写完，交换 wave 才读（每个通道要读全部 W 行）
    # 收尾：单槽 / 混合 W ≥ 2 时 wave 0、1 各换一块（并行），W = 1 时 wave 0 依次换两块；槽对只 wave 0 换块 j；其余结束
    for jj in my_blocks(wave_id()):
        if DEFER: exchange_deferred(jj, token, part)       # 只混合 "ar"，TOPK ≥ 2（W ≥ 2）
        else: exchange_recv(exchange_send(jj, token, part), jj, token)
def exchange_send(jj, token, part, OWN=False):  # 一个 wave；lane l = 16s + c：rank s 的通道 c（s ≥ WORLD 的 lane 闲置）
    blk = token * NB + jj
    b, e, base = s_load(parity[blk]), s_load(err), s_load(tab[:])     # 先发标量读……
    y = tree_sum(part[:, 本块的通道 c])  # ……再发 part 的 LDS 读；keep(b, e, base)：两批一起在途，只等一次
    #   槽对：每个 wave 两列相加再 tree_sum，SHARED 再 + shared 值，MIXED 只对前 W−1 个 wave、再 + part[(W−1)·32 + c]；
    #   y 即单卡写 out 前的 f32 值；part 为 None：y = None
    peer = s < WORLD and s != rank
    if DEST == "ar":                  # 各卡都收、都写
        send, recv, writes = peer, peer, l < 16
    else:                             # "dp"：只有 token 的 home 收、写；其余卡只发给 home
        h = home(token)
        send, recv, writes = peer and s == h, peer and rank == h, l < 16 and rank == h
    if y is not None and (send or OWN and s == rank):   # OWN：也写本卡 inbox 自己的槽（"ar" 下没有 peer 写它）
        sys_store(inbox@s[b][rank][blk][c], canonical(y))   # 每个收方一次 64 B 写穿；先发后等
    return blk, b, e, y, recv, writes
def exchange_recv(st, jj, token, OWN=False):    # OWN：也等自己的槽，本卡那份从槽里读
    blk, b, e, y, recv, writes = st;  recv = recv or OWN and s == rank
    own = inbox@rank[b][s][blk][c]
    late, v = wait_until(lambda: sys_load(own), lambda v: not ballot_any(recv and v == SENTINEL),
                         limit if e == 0 else 0)
    if recv: sys_store(own, SENTINEL) # 复位：两次调用之后 buffer b 再用
    total = rank_sum([y if r == rank and not OWN else shuffle(v, 16 * r + c) for r in range(WORLD)])
    if writes: out[token, 16 * jj + c] = total.to(bf16)
    if l == 0: parity[blk] = b ^ 1    # 每个 rank 都翻（"dp" 的非 home 也翻），普通 store
    if late and l == 0: atomic_or(err, 2)
def exchange_deferred(jj, token, part):         # DEFER：偶数 token 的块交给下一个 token 的 WG
    if token % 2 == 0 and token + 1 < M: exchange_send(jj, token, part, OWN=True)  # lead：发完即退，不等、不写、不翻
    elif token % 2 == 1:                        # finisher：先发自己的，再收、写 token − 1 的，最后收、写自己的
        mine, prev = exchange_send(jj, token, part), exchange_send(jj, token - 1, None)   # prev：只读状态、不发
        exchange_recv(prev, jj, token - 1, OWN=True);  exchange_recv(mine, jj, token)
    else: exchange_recv(exchange_send(jj, token, part), jj, token)  # 奇数 M 的末 token：照常
```

**任务划分**

| 层级 | 形状 / 数量 | 负责的数据 |
|---|---|---|
| grid | (H/32, M)；槽对 (H/16, M) | 一个 token 的 32（16）通道 |
| CTA | 64·W 线程 | 1–2 个 16 通道块 |
| wave（主体） | W 个 | 同单卡：槽 / 槽对 / 列；MIXED 的末 wave 算 shared 的 FP8 Down |
| wave（交换） | wave 0、1；槽对 wave 0 | 一个块（W = 1：两块） |
| wave（交换，DEFER） | wave 0、1 | lead：本 token 的块 2j + wave，只发；finisher：本 token 与 token − 1 的块 2j + wave |
| lane（交换） | l = 16s + c，s < WORLD | rank s 的通道 c |
| K 步 | I/64 个 64-K 块 | 同单卡；K_REAL 时末块只算前 32-K 半 |

**流水线**
```text
主体（同单卡，见 gfx9_fp8 三节的逐拍流水线）
  序言：expert / 路由权重 → mid 行（单槽、混合）或 mq 片（槽对）→ 权重块（单槽前 min(3, 全部) 块、槽对前 min(6, 全部)
        块、混合全部 K/64 块）与通道因子；SHARED 另读 out[token, 16j + c]；各 wave 量化 / 写自己的 LDS 行 → wave 级 fence
  稳态：每个 64-K 块一组 MFMA，单槽 / 槽对每消耗一块补发一块；收尾乘通道因子 · 行 scale · 路由权重 → part 写 LDS；
        K_REAL：末 64-K 块只读、只乘前 32-K 半（每个累加器 1 条 MFMA）
  MIXED 的 wave W−1：mq[token, TOPK−1] 行 → 全部 K/64 块 shared 权重 → 通道因子、id、路由权重、行 scale
        → sched_barrier → 行写 LDS（零行之后）→ wave 级 fence → K/64 步 ×（LDS 读 + 2 MFMA）
        → live（id[token, TOPK−1] = E 且 id[token, 0] ≥ 0）取 acc · 因子 · 行 scale · 权重，否则 0
        → lane < 16 写 part[(W−1)·32 + c]
  barrier（单槽 L532、槽对 L491、混合 L728）
交换（一个 wave，_exchange L297 = _exchange_send L196 做 1–4 + _exchange_recv L256 做 5–8）
  1. s_load：parity[blk]、err 各一条，tab 每 4 字一条（2·WORLD 字）——先发
  2. part 的 LDS 读：单槽 / 混合 TOPK 个字（每列一个），槽对 2W 个字（列 col、col + 8），MIXED 2(W−1) + 1 个——后发；
     keep（L220）让两批一起在途
  3. y = tree_sum（SHARED 再 + bf16 的 shared 值，MIXED 再 + shared wave 的字）；bits = y 的位，0xFFFFFFFF 改
     0x7FFFFFFF（L246）
  4. send：收方 peer s 的 lane 16s + c 把 bits 写进 inbox@s[b][rank][blk][c]（system scope monotonic store）
  5. wait：lane 读 inbox@rank[b][s][blk][c]（system scope load）；ballot 看收方 lane 有无哨兵，有则 s_sleep 2 再读；
     memrealtime 计时，满 limit·1024 tick 放弃（err ≠ 0 时 limit = 0：读一次）
  6. recv 的 lane 把读到的字写回 0xFFFFFFFF（system scope，L272）
  7. total：WORLD 次 shuffle 取 lane 16s + c 的字（本 rank 用 y），f32 按 rank 序相加
  8. writes 的 16 个 lane 写 out[token, 16jj + c] = bf16(total)；lane 0 普通 store parity[blk] = b ^ 1；
     超时则 lane 0 atomic_or(err, 2)（L292–294）
W = 1（单槽 TOPK = 1）：wave 0 对块 2j、2j+1 依次做 1–8；W ≥ 2：wave 0、1 各做一块，同时进行
DEFER：lead 做 1–4（4 也写本卡 inbox 自己的槽）后结束；finisher 先对自己的块做 1–4，再对 token − 1 的同号块做 1
  （不读 part、不发）与 5–8（也等、复位自己的槽，7 的本 rank 那份取槽里的字），最后对自己的块做 5–8
```
行号：[_exchange_state](decode_tp.py#L126)、[_keep](decode_tp.py#L135)、[_spin_value](decode_tp.py#L156)、
[_exchange_send](decode_tp.py#L196)、[_exchange_recv](decode_tp.py#L256)、[_exchange](decode_tp.py#L297)、
[_exchange_pair](decode_tp.py#L323)、[_exchange_pair_deferred](decode_tp.py#L352)、
单槽 / 槽对 barrier [L532](decode_tp.py#L532) / [L491](decode_tp.py#L491)、混合 [L728](decode_tp.py#L728)；主体
[down_decode_mixed_partials](../moe_gemm_2stage/gfx9_fp8/decode_a8w4.py#L1756)（单槽与混合）/
[down_decode_pq_partials](../moe_gemm_2stage/gfx9_fp8/decode_a8w4.py#L427)，MIXED 的
[shared_wave](../moe_gemm_2stage/gfx9_fp8/decode_a8w4.py#L690)，求和
[down_decode_pq_sum](../moe_gemm_2stage/gfx9_fp8/decode_a8w4.py#L771) /
[down_decode_pq_mixed_sum](../moe_gemm_2stage/gfx9_fp8/decode_a8w4.py#L784) /
[down_decode_mixed_sum](../moe_gemm_2stage/gfx9_fp8/decode_a8w4.py#L1990)。

**命名**
- kernel 名 [kernel_name](decode_tp.py#L115)：base + `_tp`，DEST "dp" 再加 `_rs`；base 为 `a8w4_down_decode`、
  `a8w4_down_decode_pq`、`a8w4_down_decode_pq_shared`、`a8w4_down_decode_pq_mixed`（MIXED；host 按
  `a8w4_down_decode_pq_shared` 记 launch 名）、`a8w4_down_decode_mixed`。
- launch 参数：单卡 Down decode 的参数（到 `out`、`M`）之后接 `tab, parity, err, rank, limit`，含义见 docstring 的 Naming
  （[L56](decode_tp.py#L56)）；MIXED 在 `w_scale` 与 `out` 之间多 `shared_w, shared_scale`（shared 的 FP8 Down 权重与
  逐通道因子）。host 传 `ws.dtab`、`ws.parity` 与层的 `_err`。inbox 字数 [inbox_words](decode_tp.py#L110)。
- 代码里：`jj` 块在 token 内的序号，`sub` 交换 wave 号，`buf` = b，`own` 本卡 inbox 的字地址，`seen` 读到的字，
  `send` / `recv` / `writes` 三个 lane 谓词，`slot_rank` 闲置 lane 用的 rank（取本卡）。
- DEFER：`OWN` 本卡那份也经本卡 inbox 自己的槽；`lead` / `finish` / `alone` 三种 WG（偶数 token 有下一个 / 奇数 token /
  奇数 M 的末 token）；`mine` / `prev` finisher 本 token 与 token − 1 的块状态。

**流水线不变量**（docstring Rules 1–4 见 [L59](decode_tp.py#L59)：无死锁、两个 buffer、等待有界、逐位一致；下面补实现层面的）
1. part 在 LDS：单槽 / 混合 part[列·32 + ch]，ch = 16·(n//8) + 2·(n%8) + h（lane n < 16 写两个；shared 列拆分时两个 wave 各写一半，
   [_pair_channel](../moe_gemm_2stage/gfx9_fp8/decode_a8w4.py#L331)）；槽对 part[(2w + h)·16 + n%16]（lane 0–7、40–47 写），
   通道 c 取列 (c&1)·16 + c//2 与它 + 8。交换 wave 读全部 W 个 wave 的一列，所以 barrier 在交换之前，之后不再写 part。
2. 交换 wave：单槽 / 混合 W ≥ 2 时 wave 0 换块 2j、wave 1 换块 2j+1，W = 1 时 wave 0 先 2j 后 2j+1；槽对只 wave 0。
   各卡同一块由同号 WG、同号 wave 交换，W = 1 时块的先后也相同（规则 1 的前提）；DEFER 时各卡的 token t 的块都由
   (j, t) 发、(j, t + 1) 的同号 wave 收。
3. 先发后等：send 在 wait 之前，wait 只等本块的 peer（规则 1）。DEFER：finisher 也先发自己的块再等；它等的 lead
   token 号更小、从不等待，所以不会互等。
4. 数据即 flag：发出的位先 canonical；recv 的 lane 读到后马上写回哨兵，所以两次调用之后 buffer b 再用时 inbox 全是哨兵。
   DEFER：lead 写进自己槽的字由同一次调用的 finisher 等到后复位，不丢块、不留脏字。
5. parity[blk] 每次调用由每个 rank 的 lane 0 翻一次（"dp" 的非 home 也翻，不论收不收）。DEFER 推迟的块由 finisher
   在收到 lead 的字之后翻：lead 发之前读的 b 与 finisher 读的是同一个。
6. "dp"：home 不发，非 home 不收、不写；home 写 out（host 传的 part [M, H]）的 token 行，其余行不动。要求每卡每次都收
   （M ≥ WORLD，规则 2）：DP 的 M = WORLD·M_r 自然满足。
7. 超时：lane 0 atomic_or(err, 2) 后照常求和、写出（结果错、不挂起）；之后的调用要 `reset()`（规则 3）。
8. 本卡那份 partial 用寄存器里的 y（canonical 之前），peer 收到 canonical(y)：只有 y 的位恰为 0xFFFFFFFF（NaN）时两者不同。
   DEFER 推迟的块例外：本卡那份读自己槽里的 canonical(y)，与 peer 收到的位相同。
9. MIXED：shared wave 与 routed wave 一样各自写 LDS 行（wave 级 fence），只过交换前的那个 barrier；它的行在
   零行之后（routed 行数 · K + K 起），part 槽 (W−1)·32 + c 在 routed 的 (2w + h)·16 + n（w < W−1）之后，都不重叠。
   权重不等 id 就读；id[token, TOPK−1] ≠ E 或 id[token, 0] < 0 时贡献 0。各卡的 shared_w 是 shared expert 本卡的 TP 切片
   （[N, 本卡 I]），所以各卡 partial 都含自己那份，rank_sum 后即完整的 shared 输出；每卡 y 的加法次序固定
   （routed tree_sum 再加 shared）。
10. K_REAL：K − K_REAL ≥ 32 才走尾步（[_decode_tail](../moe_gemm_2stage/gfx9_fp8/decode_a8w4.py#L361) 断言
    K − K_REAL < 64）；跳过的后 32-K 在权重（补零）与中间结果（Gate/Up decode 的 I_REAL 在补的通道写 0）里都是 0，
    只省去读与 MFMA。层只在 routed 与折叠的调用传；混合与槽对加 shared 按补齐的 K 全算。

**资源**
- LDS：同单卡版（mq + part f32 [W, 32] + LUT，见 gfx9_fp8 三节）；MIXED 的 mq 在 routed 行与零行之后多一行 shared
  （(ROWS + 1)·K B，ROWS = 2·(W−1)·ROUNDS + 1，[down_decode_pq_storage](../moe_gemm_2stage/gfx9_fp8/decode_a8w4.py#L395)），
  放得下由 [down_decode_pq_mixed_fits](../moe_gemm_2stage/gfx9_fp8/decode_a8w4.py#L413) 检查；交换不占 LDS。
- 跨卡缓冲：inbox int32 2·WORLD·32·NB·16 个 = 2·WORLD·32·H·4 B（H2560：TP2 1.25 MiB、TP4 2.5 MiB；H5120 TP4 5 MiB），
  建立时与 `reset()` 时填 0xFF；parity int32 [32·NB]（H2560 为 20 KiB）。
- SGPR：交换多 2 + 2·WORLD 个标量字（DEFER 的 finisher 两份）；VGPR / 占用：同单卡主体（见 gfx9_fp8 三节），交换另加的未测。

## 路由求和 + 跨卡求和 sum_tp（[sum_tp.py](sum_tp.py#L176)）
中段（TP4，输出小于 `FUSED_MIN_BYTES`，ar 时到 `MID_MAX_M` 行；非原子流式 / prefill Down 之后）一次 launch 做 route_sum 与跨卡求和：每个 wave 先把本卡
一个 unit 的 route 行求和成 partial，再按 custom all-reduce 的协议交换（只推送、数据即 flag、无 fence、无 barrier）。
DEST "ar2"（AR）：two-shot，unit 的 owner `u % WORLD` 收齐、rank_sum、写自己的 out 并推到各 peer 的 landing，peer 在自己的
landing 等到后拷进 out。"dp"（DP）：owner = home(t)，只写 home 的 out [M_r, H]，其余卡只发。host 侧见
[_mid_reducer](../../mega_moe_tp_gfx942.py#L1487)。

**Gluon 风格**
```python
# grid = ⌈M·CB/4⌉，256 线程 = 4 wave；wave 管 unit u = 4·pid + wave_id()（u ≥ M·CB 的 wave 直接结束），lane 管 8 列
# 放置：loc 一个 lane 一列（lane < TOPK）读进 VGPR，readlane 成 TOPK 个标量；route 行 global → VGPR，TOPK 条 16 B 读
#       同时在途（每行一个 64 位基址的描述符）；partial 与和都在 VGPR。peer 的 partial 由 peer sys_store 进本卡 inbox，
#       owner 的和进本卡 landing，本 wave 轮询读回；不用 LDS、不用 barrier；状态的标量读与 route 读一起发出
@gluon.jit
def a8w4_route_sum_tp(loc, routes, out, tab, parity, err, M, rank, limit):   # DEST、WORLD、H、TOPK、UNITS 编译期
    u, l = uniform(4 * gl.program_id(0) + wave_id()), lane_id()
    if u >= M * CB: return
    t, cols = u // CB, 512 * (u % CB) + 8 * l + gl.arange(0, 8)
    b, e, base = s_load(parity[u]), s_load(err), s_load(tab[:])   # tab："ar2" inbox + landing，"dp" 只 inbox
    lk = [readlane(loc[t, l] if l < TOPK else 0, k) for k in range(TOPK)]   # 一条 4 B 读 + TOPK 次 readlane
    rows = [cdna3.buffer_load(routes[lk[k], cols]) if lk[k] >= 0 else 0 for k in range(TOPK)]   # 全部在途
    keep(b, e, base)                  # 标量读钉在 route 读之下，一起等
    sent = canonical(route_sum(rows)) # 发出的、也是本卡求和用的 partial
    lim = limit if e == 0 else 0
    owner = u % WORLD if DEST == "ar2" else home(t)
    if rank == owner:                 # missing(p)：p 的 4 个字里有半字 = 0xFFFF
        late, p = wait_until(lambda: [sys_load(inbox@rank[b][s][u][l]) for s != rank],
                             lambda p: not ballot_any(missing(p)), lim)
        for s != rank: sys_store(inbox@rank[b][s][u][l], 0xFFFFFFFF ×4)     # 复位
        if late and l == 0: atomic_or(err, 4)
        total = rank_sum([sent if s == rank else p[s] for s in range(WORLD)])
        if DEST == "ar2":
            total = canonical(total)
            out[t, cols] = total      # 普通 store
            for q != rank: sys_store(landing@q[b][u][l], total)
        else:
            out[t - rank * M_r, cols] = total   # home 的 out [M_r, H]
    else:
        sys_store(inbox@owner[b][rank][u][l], sent)   # 64 lane × 16 B = 1 KiB 写穿；"dp" 到此为止
        if DEST == "ar2":
            late, v = wait_until(lambda: sys_load(landing@rank[b][u][l]), lambda v: not ballot_any(missing(v)), lim)
            sys_store(landing@rank[b][u][l], 0xFFFFFFFF ×4)                  # 复位
            out[t, cols] = v
            if late and l == 0: atomic_or(err, 4)
    if l == 0: parity[u] = b ^ 1      # 每个 rank 都翻，普通 store
```

**任务划分**

| 层级 | 形状 / 数量 | 负责的数据 |
|---|---|---|
| grid | ⌈M·CB/4⌉ 个 WG（1-D） | 4 个相邻 unit |
| CTA | 256 线程 = 4 个 wave | 各 wave 互不通信 |
| wave | 1 个 unit | token t 的 512 列 |
| lane | 1 个 16 B 包 | 8 列（4 个字） |
| K 步 | 无；TOPK 条 route 行 | 一次全部在途 |

**流水线**
```text
一个 wave 一个 unit（body L194）
1. s_load：parity[u]、err 各一条，tab 每 4 字一条（"ar2" 4·WORLD 字，"dp" 2·WORLD 字）
2. lane < TOPK 一条 4 B buffer 读 loc[t, l]（其余 lane _DROP）；等它，TOPK 次 readlane 得各槽的 loc
3. TOPK 条 16 B buffer 读 route 行（每行一个描述符，基址 64 位；loc < 0 的槽 _DROP 读 0），全部在途；
   keep（L228）让 1 的标量读与它们一起等
4. f32 按槽相加、舍入一次（_sum_bf16），canonical → sent（4 个字）
5. 非 owner：1 条 16 B system scope 写到 inbox@owner[b][rank][u]（"dp" 的非 owner 接着做 9）
6. owner 等：每轮 WORLD 条 16 B system scope 读本卡 inbox[b][s][u]（本卡那条 _DROP），逐半字查 0xFFFF，ballot；
   未齐则 s_sleep 2 再读；memrealtime 计时
7. owner：WORLD 条 system scope 写把这些包复位成全 1（本卡那条 _DROP）；rank_sum，本卡那份用 sent
8. "ar2" owner：canonical(total) → 普通 store out[t, cols]，再 WORLD 条 system scope 写到各 peer 的 landing（本卡 _DROP）；
   "dp" owner：普通 store out[t − rank·M_r, cols]；
   "ar2" peer：在 landing@rank[b][u] 轮询（同 6，每轮 1 条 16 B 读），复位，普通 store out[t, cols]
9. 超时的 wave 由 lane 0 atomic_or(err, 4)；lane 0 普通 store parity[u] = b ^ 1（其余 lane 的偏移 _DROP，L336）
```
行号：[body](sum_tp.py#L194)、[receive](sum_tp.py#L250)、"ar2" [owner](sum_tp.py#L284) / [as_owner](sum_tp.py#L290) /
[as_peer](sum_tp.py#L301)、"dp" [owner](sum_tp.py#L318)、[_spin_words](sum_tp.py#L142)、[_sum_bf16](tp_reduce.py#L197)、
[_home](decode_tp.py#L187)。

**命名**
- kernel 名 [kernel_name](sum_tp.py#L113)：`a8w4_route_sum_tp`，"dp" 加 `_rs`。
- launch 参数 `(loc, src, out, tab, parity, err, M, rank, limit, nwg)`：`src` = routes（按排序行的 bf16），`loc` = loc_ids；
  `tab`、`parity`、`err`、`limit` 见 docstring 的 Naming（[L43](sum_tp.py#L43)）；host 传 `ws.mtab`、`ws.mparity`。
- 缓冲大小：[inbox_words](sum_tp.py#L103) = 2·WORLD·UNITS·256，[landing_words](sum_tp.py#L108) = 2·UNITS·256；
  UNITS = `ws.munits` = mid_m·CB。
- 代码里：`pack` 本 lane 的包在 unit 缓冲里的字节偏移，`col2` 本 lane 在 out / routes 行内的字节偏移，`slot(s)` 包
  [b][s][u] 在 inbox 里的偏移，`at` 包 [b][u] 在 landing 里的偏移，`sent` 发出的 partial。

**流水线不变量**（docstring Rules 1–4 见 [L47](sum_tp.py#L47)：无死锁、两个 buffer、等待有界、逐位一致；下面补实现层面的）
1. unit 之间完全独立：一个 wave 一个 unit，不用 LDS、不用 barrier，WG 只是 4 个 wave 的打包；u ≥ M·CB 的 wave 什么也不做
   （也不翻 parity）。
2. 先发后等：非 owner 先发 partial 再等 landing；"ar2" 的 owner 收齐后才推 landing（规则 1）。
3. 一个 16 B 包可能分几次落地，所以逐半字查哨兵（[_missing](sum_tp.py#L118)）；发出的 partial 与 "ar2" 推到 landing 的和
   都先 canonical（[_canonical](sum_tp.py#L128)）；"dp" 的和只写 out，不 canonical。
4. 本卡在求和里用 sent（canonical 之后），与 peer 收到的位相同；"ar2" 只有 owner 求和，各卡存同一份位（规则 4）。
5. parity[u] 每次调用由每个 rank 的 lane 0 翻一次；每卡每次都要收到每个 peer 的数据，两次调用后再写同一 buffer 时对方才已
   复位（规则 2）："ar2" 要 M·CB ≥ WORLD（[_mid_fuses](../../mega_moe_tp_gfx942.py#L1476) 检查），"dp" 要 M ≥ WORLD（DP 自然满足）。
6. 超时：等到超时的 wave 由 lane 0 atomic_or(err, 4)，照常写出（结果错、不挂起）；之后要 `reset()`（规则 3）。
   "ar2" 的 owner 超时后仍把缺一份（哨兵 NaN）的和推到各卡 landing：晚到的卡在这些 unit 上不必等、读到即用，结果错而
   本卡 err 不置位（报错靠其他卡的 err；decode_tp / tp_reduce / down_tp 晚到的卡要么结果对、要么本卡置位）。

**资源**
- LDS：0；barrier：0。VGPR / 占用：未测。
- 跨卡缓冲：inbox 2·WORLD·UNITS KiB，landing 2·UNITS KiB（UNITS = mid_m·CB；m_max 够大时 TP4 H2560 mid_m = 204、
  UNITS 1020：inbox 约 8 MiB、landing 约 2 MiB；H5120 mid_m = `MID_MAX_M` = 1024、UNITS 10240：inbox 80 MiB、landing 20 MiB），
  建立时与 `reset()` 时填 0xFF；parity int32 [UNITS]。

## 跨卡求和 a8w4_tp_reduce（[tp_reduce.py](tp_reduce.py#L207)）
融合批里不走 Down_tp 的那些用它代替本卡的末步规约（`a8w4_route_sum` / `sorted_sum`；原子流式 Down 之后没有末步）与
all-reduce：token tile 归 owner，非 owner 把 tile 的部分和写进 owner 的 inbox（RS），owner 按 rank 序求和后写本卡 out
与各同伴的 landing（AG），各卡再把 landing 拷进 out；各卡结果逐位相同。部分和两种来源：SUM（`TOPK` > 0）按 loc 把
routes 按槽相加（与 route_sum / sorted_sum 同序同舍入），COPY（`TOPK` = 0）直接读原子 Down 写好的行。层里由 `reduce`
钩子 [`_reducer`](../../mega_moe_tp_gfx942.py#L1947) 发起，用在 Down_tp 没接管的融合档：tp4 M205–384
`a8w4_down_stream_bm16>a8w4_tp_reduce`（原子流式 Down 之后，COPY）；DP M_r 26–384 的末个 kernel `a8w4_tp_reduce_rs`
（`OWNER=OWN_HOME, AG=0`；ds 的流式 Down 非原子，为 SUM，`TOPK` = topk + 1，前接 `shared_join`：它不是 kernel，折叠的
shared expert 此前已写好 routes 行与 loc 末列）。ar 的默认分档下 tp2 / tp4 / ds 的 SUM 已没有档走到（ds 到 `MID_MAX_M` = 1024 行
走 sum_tp、之后走 Down_tp）；关掉 `STREAM_DOWN`、或形状不在 `STREAM_SPEC` / `STREAM_TIER_SPEC` 里时仍会用到。
命名与规则 1–6 见 [docstring](tp_reduce.py#L4)，这里不重复。

**Gluon 风格**
```python
# grid = nwg 个 CTA（host 取 tiles：每 CTA 一个 tile；kernel 也支持轮取），256 线程（4 wave）；不用 LDS
# 放置：全部 global → VGPR 直读直写。部分和：一项的 TOPK 行（每行 16 B，各用一个 64 位基址的描述符：routes 可超
#       2 GiB）同时在途，项之间 sched_barrier，不跨项 / 跨 tile 预取；一个 tile 的 IPW 份部分和驻留 VGPR 直到推给
#       owner 或参与求和。inbox / landing / 标志 / err 是 sys_load / sys_store；out、epoch、loc、routes 普通读写。
#       写出：out 直写；AG 时同一份和再 sys_store 到每个同伴的 landing
@gluon.jit
def a8w4_tp_reduce(loc, src, out, tab, epoch, err, M, rank, slots, limit, nwg):
    for i in range(gl.program_id(0), tiles, nwg):    # 第一遍：部分和 → RS → 求和 → AG
        owner, t0, end = place(i)                    # OWN_TILE：i % WORLD、i·TT、M；OWN_HOME：见 docstring Owners
        ep, base = epoch[i] + 1, (i // WORLD) * TT - t0  # inbox 行 = 区·rps + base + t
        items = [(t, cols) for 本 wave 的项 idx = wave_id() + 4j]   # t = t0 + idx // CH，cols = 512 列块 idx % CH
        part = [(Σ_k routes[loc[t, k], cols]).to(bf16) if TOPK else src[t, cols] for t, cols in items]
        #       ↑ lane k < TOPK 读 loc[t, k]，readlane 逐槽广播；f32 按槽相加（loc < 0 加 +0），舍入一次
        if owner == rank:
            late, _ = wait_until(sys_load(flags@rank.RS[i][s]) for s != rank, 到齐=全等于 ep)   # wave 0 轮询
            gl.barrier()                             # 获取：见到 RS 后全 CTA 才读 inbox
            for (t, cols), p in zip(items, part):
                got = [sys_load(inbox@rank[(s - rank - 1) % WORLD, base + t, cols])   # s = rank 一项丢弃
                       for s in range(WORLD)]
                total = sum(p if s == rank else got[s] for s in range(WORLD)).to(bf16)   # f32，rank 序，舍入一次
                out[t if AG else t - rank * M_r, cols] = total
                if AG: for q != rank: sys_store(landing@q[t, cols], total)
            wait_vmem(); gl.barrier()         # 发布：全部 wave 写进各卡 landing 的数据都已完成，才发 AG
            if tid == 0:
                for q != rank: sys_store(flags@q.AG[i], (ep & 低 30 位) | (POISON if late else 0))
                epoch[i] = ep
        else:
            for (t, cols), p in zip(items, part):
                sys_store(inbox@owner[(rank - owner - 1) % WORLD, base + t, cols], p)
            wait_vmem(); gl.barrier()         # 发布：全部 wave 写进 owner inbox 的数据都已完成，才发 RS
            if tid == 0: sys_store(flags@owner.RS[i][rank], ep)   # 第一遍不写 epoch
    for i in range(gl.program_id(0), tiles, nwg):    # 第二遍：别的卡 own 的 tile，等 AG 后拷贝
        if i % WORLD == rank: continue
        ep = epoch[i] + 1                            # 与第一遍同一个 ep
        late, ag = wait_until(sys_load(flags@rank.AG[i]), 到齐=低 30 位等于 ep)   # ag 带 POISON：err |= 1
        gl.barrier()                                 # 获取：见到 AG 后全 CTA 才读 landing
        rows = [sys_load(landing@rank[t, cols]) for t, cols in items] if AG else []   # 全部先发
        for (t, cols), r in zip(items, rows): out[t, cols] = r
        if tid == 0: epoch[i] = ep
```

**任务划分**
| 层级 | 形状 / 数量 | 负责的数据 |
|---|---|---|
| grid | nwg（host：= tiles） | CTA w：tile w、w + nwg、…，两遍同序 |
| CTA（256 线程） | 4 wave | 一个 tile：TT 个 token × H 列 |
| wave | IPW = ⌈TT·H/512 / 4⌉ 项 | 项 wave + 4j |
| lane | 8 列（16 B） | 每项一段；SUM 时 lane k < TOPK 读槽 k |
| 项 | (token, 512 列) | TOPK 行（COPY：1 行）的部分和 |

TT 由 host 定（[`_tile_tokens`](../../mega_moe_tp_gfx942.py#L639)：M < 1024 取 1，否则 H ≤ 1280 取 4、≤ 2560 取 2、更大取 1，
一个 tile 约 10 KB bf16；当前形状 IPW ≤ 3）。

**流水线**（每个 tile；没有跨 tile 的预取）
```text
第一遍：
  epoch[i]（普通读，uniform）→ ep = +1
  每项：SUM：lane < TOPK 读 loc（普通）→ readlane 取行号 → TOPK 条 16 B 路由行（普通）→ f32 槽序相加 → bf16
        COPY：src 一条 16 B；项之间 sched_barrier（下一项的加载不越过本项的相加）
  owner：
    wave 0：sys_load err → lane s 轮询 RS[i][s]（sys_load，s ≠ rank；s_sleep 2；超时 lane 0 原子 err |= 1）→ barrier
    每项：WORLD 条 inbox 读（sys_load；s = rank 那条偏移 _DROP 不访存，改用本卡部分和）→ f32 rank 序相加 → bf16
          → out 写（普通）→ AG：WORLD 条 landing 写（sys_store，q = rank 那条 _DROP）→ sched_barrier
    s_waitcnt vmcnt(0) → barrier → tid 0：WORLD 条 AG[i] 写（sys_store，q = rank 那条 _DROP）→ epoch[i] = ep（普通）
  非 owner：
    每项：一条 inbox 写（sys_store；owner 的 inbox 地址按 owner 从 tab 的 WORLD 个地址里 select 出来）
    s_waitcnt vmcnt(0) → barrier → tid 0：RS[i][rank] 写到 owner（sys_store）
第二遍（owner ≠ rank 的 tile）：
  epoch[i] → ep；wave 0：sys_load err → 64 lane 同址轮询本卡 AG[i]（sys_load，比低 30 位；见 ep | POISON：err |= 1）
  → barrier
  AG：IPW 条 landing 读（sys_load）全部先发 → IPW 条 out 写（普通）；AG = 0：不读不写
  tid 0：epoch[i] = ep
```
关键代码：[几何](tp_reduce.py#L235)、[项](tp_reduce.py#L275)、[等待](tp_reduce.py#L286)、[限时轮询](tp_reduce.py#L162)、
[部分和](tp_reduce.py#L317)、[相加](tp_reduce.py#L197)、[owner](tp_reduce.py#L354)、[发布 AG](tp_reduce.py#L407)、
[非 owner](tp_reduce.py#L421)、[拷贝](tp_reduce.py#L450)、[两遍](tp_reduce.py#L486)、[host 调用](../../mega_moe_tp_gfx942.py#L1962)。

**命名**：项、`ITEMS = TT·H/512`、`IPW`、`CH = H/512`；`base`：tile 的 token 在源区里的行偏移（(i // WORLD)·TT − t0）；
源区：owner 的 inbox 分 WORLD − 1 区，rank s 的部分和在区 (s − owner − 1) mod WORLD；`tab` / `landing` / `inbox` / `flags` /
`epoch` / `err` 与标志布局见 [docstring Naming](tp_reduce.py#L41)；`SYS` = 17（sc0 sc1，[L94](tp_reduce.py#L94)）。

**流水线不变量**
1. 设备上的 epoch、发布 / 获取、跨调用复用、防死锁、限时与毒值、逐位相同：[docstring 规则 1–6](tp_reduce.py#L46)。
2. 两遍走同一组 tile、同一次序（同一 `_loop(first, tiles, nwg)`），第一遍不等 AG：第二遍的等待只依赖各卡同号 CTA 的
   第一遍（规则 4）。
3. 非 owner 第一遍不写 epoch，第二遍重读得到同一个 ep；owner 第一遍写回、第二遍跳过：每卡每 tile 每次调用 epoch 恰好 +1。
4. 一个 tile 的 out 行只由取到它的 CTA 读写，先读（COPY 的部分和）后写（和或 landing 拷贝），且写依赖读到的值：
   所以 COPY 时 src 可以就是 out（原子 Down 之后正是如此）。
5. AG = 0：out 是 [M_r, H]，owner（就是本卡）写行 t − rank·M_r；第二遍只等 AG（owner 已读完本卡的 inbox 区，
   规则 3 复用的前提），不拷贝，照常推进 epoch。
6. 每项的 inbox 读 / landing 写都发 WORLD 条，自己那条偏移 `_DROP`：指令照发、不访存，部分和槽用 select 换成本卡的。
7. 路由行按 64 位基址各建描述符（[L341](tp_reduce.py#L341)）：routes 可超 2 GiB，不能用 32 位 voffset。
8. 所有等待限时（`limit`），err 已置位时只轮询一次；超时后照常走完并留下错误位，不挂死（规则 5）。

**资源**：不用 LDS；VGPR / SGPR 未测（每 wave 驻留 IPW 份 16 B 部分和，SUM 时另有 TOPK 行在途）。
workspace（[`_Workspace`](../../mega_moe_tp_gfx942.py#L665)）：`landing` [M_max, H] bf16、`inbox`（与 Down_tp 共用，
[max((WORLD − 1)·rps, WORLD·rps₂), H]）、`flags` [slots·(WORLD + 1)] int32，都是 hipIpc uncached 对称内存；
`tab`、`epoch` [slots] 在本卡显存。

## 流式跨卡求和：Down_tp 与 gather（[down_tp.py](down_tp.py#L319)）
把跨卡求和藏到 Down 下面：一次 launch 的 1-D grid 里，计算 CTA（C）按列块依次算 Down，插在其间的 reduce CTA（X）把已完成
列块的路由行按 token 求和推给 owner（RS），owner CTA（Y）按 rank 序求和后推给同伴（AG）；第二个 kernel gather（launch 名
一律 `a8w4_tp_reduce`）把别人求的行从 landing 拷进 out。求和规则、buffer 与标志协议同 tp_reduce：非 COPY、不开 RTA / XS
时结果与「Down + tp_reduce」逐位相同；RTA / XS 只改 route 行的舍入与行 scale 的乘法位置（结果位不同、各卡仍一致）；
COPY 时同「原子 Down + tp_reduce 拷贝模式」（原子加的次序本身不定）。C 的 prefill 主体是 gfx9_fp8 的 prefill Down（[gemm2_a8w4](../moe_gemm_2stage/gfx9_fp8/gemm2_a8w4.py#L52)，
`TP=` 编译变体，下一节），流式主体是 gfx9_fp8 的流式 Down（`stream_a8w4`，`TP=` 钩子加角色分派与收尾，`TP=None` 时单卡 kernel
不变；stream_routes 时写 route 行、否则原子加即 COPY）。层里由
[`_prefill_down`](../../mega_moe_tp_gfx942.py#L1728) / [`_stream_down`](../../mega_moe_tp_gfx942.py#L1852) 挂上，launch 名
`a8w4_down_{prefill,stream}_bm{bm}_tp[_rs]`，之后 [`_gather`](../../mega_moe_tp_gfx942.py#L1652)：例如 tp2 M410–2052
`a8w4_down_stream_bm16_tp>a8w4_tp_reduce`（原子 Down，COPY；M ≥ 560 为 bm32、≥ 1306 为 bm64）；
ds M1025–1536 `a8w4_down_stream_bm32_tp>a8w4_tp_reduce`（stream_routes：写 route 行）；
ds M ≥ 1537 `a8w4_down_prefill_bm64_tp>a8w4_tp_reduce`；
DP M_r ≥ 385 `a8w4_down_prefill_bm64_tp_rs>a8w4_tp_reduce`（`OWNER=OWN_HOME, AG=0`）。各形状的档见入口文档第 2 节；
规则 7–10 见 [docstring](down_tp.py#L4)；规则 11–12 是 (2, 2560) ar prefill 大批的 token 分块（`OS`，one-shot 求和），
见「token 分块 + SDMA one-shot 求和」节，本节只写不分块的路径。

**Gluon 风格**（Down_tp）
```python
# grid = S·task_pad + (S − 1)·(NX + NY) + NXT + NYT 个 CTA（1-D，按 id 顺序起），256 线程（4 wave；流式 Down 也是 4 wave）
# 分段：C(0) | C(1)[:a] X(0) C(1)[a:b] Y(0) C(1)[b:] | … | C(S−1)[:a] X(S−2) C(S−1)[a:b] Y(S−2) C(S−1)[b:] | X(S−1) Y(S−1)
#       a / b = task_pad 的 AX/8、AY/8，向下取整到 4 的倍数
# 放置：C 同单卡 prefill Down（下一节）/ 单卡流式 Down（gfx9_fp8），只把 routes（prefill 另有 loc）的写改成 ROUTE_AUX（默认 SYS，写穿）；
#       X / Y 全部 global → VGPR 直读直写、不用 LDS。X：下一步的路由行在本步写之前发（距离 1 步；跨 tile 时
#       连带再下一个 tile 的 loc，XS 另带下一 tile 的 x_scale 与路由权重各 1 字）；
#       Y：组内下一 tile 的 WORLD 份部分和在本 tile 写之前发。同卡跨 CTA 的读写也用 sys_*（规则 7）
@gluon.jit
def a8w4_down_{prefill,stream}_tp(<Down 的参数>, loc, out, ctr, tab, epoch, err, rank, tpq, limit):   # TPArgs
    role, j, q = roles(gl.program_id(0), task_pad)   # 角色、角色内序号、列块
    if role == C:                                    # Down 主体：一个排序块 × 列块 q（流式：q 的 GPB 个列组之一）
        down(q, j)                                   # routes 写带 ROUTE_AUX（ATOMIC：原子加进 out）；prefill 列块 0 再写 loc
        #   prefill：CW 时从 col0(q) 起算 CWD(q) 列（64 列一块，块数运行时取）；PRO / LAS / PG 只改序言与块循环的
        #   发射次序（下一节，[DownTP docstring](down_tp.py#L345)）
        #   RTA：route 行转 bf16 平局远离 0；XS：不读、不乘行 scale（只乘通道因子），由 X 求和时乘
        wait_vmem(); gl.barrier()             # 发布：本 CTA 的 routes / loc 都已写穿
        if tid == 0: atomic_add(ctr[q], 1)           # 空块、填充块也计数：ctr[q] == task_pad ⇔ 列块 q 完成
    elif role == X:                                  # tile j、j + NX、…（末块 NXT）
        wait_until(sys_load(ctr[0]), sys_load(ctr[q]), 到齐=都等于 task_pad); gl.barrier()   # lane 0 / 1 各读一个
        sl = sys_load(loc[tile 0 的 token, 槽])       # lane l < UPW·TOPK：unit l // TOPK 的槽 l % TOPK
        nxt = sys_load(routes[sl 的行, cols]) for tile 0 第 0 步; sl1 = sys_load(loc[tile 1])
        if XS: sc = (x_scale[t, l % TOPK], sorted_weights[sl])   # 普通读；shared 列、sl < 0、tile 外不读（_DROP）
        wait_vmem()
        for n_i, i in enumerate(本 CTA 的 tile):
            for s in range(STEPS):                   # 一步 UX 个 unit，每 unit TOPK 行
                part = (Σ_k nxt[u][k]).to(bf16) for u   # f32 槽序；COPY：nxt 就是 out 的一行
                #   XS：route_sum_s，s[k] = readlane(row_scale(sc), u·TOPK + k)，row_scale 在 tile 开头算一次
                nxt = 第 s + 1 步的行，末步换成下一 tile 第 0 步的行 + sys_load(再下一 tile 的 loc)   # 预取
                #   XS：末步在这些之前先发下一 tile 的 sc（同序言）
                sys_store(inbox@owner[(rank - owner - 1) % WORLD, (i // WORLD)·TT + t − t0, cols], part)
            if n_i % GX == GX − 1 or 最后一个:        # 一组：lane < GX 读 epoch[v] → vmcnt(0) → barrier
                for 组内 tile: sys_store(flags@owner.RS[v][rank], epoch[v] + 1)   # X 不写 epoch
    elif role == Y:                                  # 自有 tile rank + WORLD·i，组 i ∈ GY·(j + NY·m) + [0, GY)
        want = epoch[v_l] + 1                        # lane l < GY·WORLD：组内第 l // WORLD 个 tile、来源 l % WORLD（含本卡）
        late, _ = wait_until(sys_load(flags@rank.RS[v_l][l % WORLD]), 到齐=等于 want); gl.barrier()   # 一次轮询整组
        parts = [sys_load(inbox@rank[(s - rank - 1) % WORLD, …]) for s in range(WORLD)]   # 组首 tile；本卡的在区 WORLD − 1
        for k in range(GY):
            total = sum(parts).to(bf16)              # f32，rank 序，舍入一次
            if k + 1 < GY: parts = 下一 tile 的 WORLD 份   # 预取
            out[t − out0, cols] = total              # AG：for q != rank: sys_store(landing@q[t, cols], total)
        ep = epoch[v] + 1 (tid < GY); wait_vmem(); gl.barrier()   # 发布：全部 wave 的和都已写穿
        for q != rank: sys_store(flags@q.AG[v], (ep & 低 30 位) | (POISON if late else 0)); epoch[v] = ep
```

**Gluon 风格**（gather）
```python
# grid = ⌈S·tiles / G⌉ 个 CTA，256 线程；G = 4（S·tiles ≥ 2048，GATHER_ITEMS / GATHER_FROM）否则 1
# 放置：landing → VGPR → out，不用 LDS；一组 G 项的全部 landing 读先发、再全部写，组间无预取
# OS = 1（分块模式）：tab 为 tab3，nwg 后另有 s1..s3、nags，G ≤ 32；见「token 分块 + SDMA one-shot 求和」节
# CW 且 G > 1：一组不跨列块，每块 ⌈tiles/G⌉ 组、共 S·⌈tiles/G⌉ 组（可多于 nwg，照样按 nwg 跨步）；行按块宽各走一支
@gluon.jit
def a8w4_tp_reduce(out, tab, epoch, ctr, err, M, rank, tpq, limit, nwg):   # compile_tp_gather
    if gl.program_id(0) == 0 and tid < S: sys_store(ctr[tid], 0)   # Down 已结束：下次调用从 0 计数
    for f0 in range(G·gl.program_id(0), S·tiles, G·nwg):           # 项 f = q·tiles + tile（列块优先）
        live = [f0 + g 的 tile 不归本卡 for g in range(G)]          # lane g < G 管一项
        ep = epoch[v] + 1
        late, ag = wait_until(sys_load(flags@rank.AG[v]) for live, 到齐=低 30 位等于 ep); gl.barrier()   # POISON：err |= 1
        rows = [sys_load(landing@rank[t, cols]) for live 项的 unit] if AG else []   # 全部先发
        for (t, cols), r in zip(…, rows): out[t, cols] = r
        epoch[v] = ep                                # wave 0 的 live lane（G = 1：tid 0）
```

**任务划分**
| 层级 | 形状 / 数量 | 负责的数据 |
|---|---|---|
| grid | [DownTP.grid](down_tp.py#L526) | 分段：C / X / Y |
| C，prefill（256 线程） | 每列块 task_pad | 一个排序块 × CWD(q) 列 |
| C，流式（4 wave） | 每列块 task_pad | 一个排序块 × 512 列（一个列组） |
| X（256 线程） | 每列块 NX（末块 NXT） | tile j + NX·i；每 GX 个一组发 RS |
| Y（256 线程） | 每列块 NY（末块 NYT） | 自有 tile，每 GY 个一组 |
| wave（X / Y / gather） | 每 tile UPW unit | unit wave + 4u |
| lane | 8 列（16 B） | X：持一个 loc 槽；Y：轮询一个 RS |
| X 一步 | UX unit × TOPK 行 | 相加后推 owner |
| gather（256 线程） | ⌈S·tiles / G⌉ | G 个相邻项（CW：同一列块里的） |

task_pad：prefill 取 task_num 向上到 4·max(XCD_CHUNK, 1) 的倍数（[launch_tp](../moe_gemm_2stage/gfx9_fp8/gemm2_a8w4.py#L918)，
XCD_CHUNK 置换见 [L288](../moe_gemm_2stage/gfx9_fp8/gemm2_a8w4.py#L288)）；流式取 task_num·GPB 向上到 4 的倍数
（[stream_a8w4.py](../moe_gemm_2stage/gfx9_fp8/stream_a8w4.py#L2381)，排序块 = j // GPB，列组 = q·GPB + j % GPB）。

**当前分档**（[STREAM_SPEC / DOWN_TUNE](../../mega_moe_tp_gfx942.py#L491)、[STREAM_TIER_SPEC](../../mega_moe_tp_gfx942.py#L521)、
[`_stream_spec`](../../mega_moe_tp_gfx942.py#L606)）。除注明外 S = 5、TT = 8、AX / AY = 2 / 6、GX / GY = 4 / 2：

| (WORLD, H) | Down | NX / NY | NXT / NYT | 其他字段 |
|---|---|---|---|---|
| (2, 2560) | prefill | 32 / 16 | 256 / 128 | UX 1；RTA、XS；LAS、WPE 3 |
| (4, 2560) | prefill | 64 / 32 | 256 / 128 | UX 1；RTA、XS；PRO、LAS、WPE 4 |
| (4, 5120) | prefill | 32 / 16 | 256 / 128 | TT 4、GX / GY 8 / 4；RTA；PG、CW |
| (2, 2560) | 流式 | 16 / 8 | 128 / 64 | UX 1 |
| (4, 2560)，M > 384 | 流式 | 16 / 8 | 128 / 64 | UX 1 |
| (4, 5120)，M > 512 | 流式 | 16 / 8 | 128 / 64 | — |

(4, 2560) prefill 在 M > 8192 时另加 `ROUTE_AUX = SYS_NT`；流式档 `COPY` = 是否原子 Down（Qwen 原子；ds 为 stream_routes，写 route 行）。
(4, 5120) prefill 的 CW (3, 3, 2, 1, 1) 即列宽 1536 / 1536 / 1024 / 512 / 512：末列块的 RS / AG 排在计算之后、藏不住，窄的末块缩短这段尾巴
（[DownTP docstring](down_tp.py#L356)）。(4, 5120) 的融合在 ar 下从 M > `MID_MAX_M` = 1024 起，流式行实际从 1025 起。
(2, 2560) 的 ar prefill 批 M ≥ 8192 且各卡有 SDMA 队列时按 [CHUNK_SPEC](../../mega_moe_tp_gfx942.py#L583) 分块：上表的
prefill 行改 NY = NYT = 0、NX 96、`OS` = 1（RTA、XS 照旧），gather 用 tab3（见「token 分块 + SDMA one-shot 求和」节）。
DP：prefill 同表再加 `OWNER=OWN_HOME, AG=0`（不分块），(4, 5120) 再叠 [STREAM_SPEC_DP](../../mega_moe_tp_gfx942.py#L549)
的 XS（改结果位，所以不放进只改调度的 DOWN_TUNE_DP；ds AR 不开 XS，见「资源」）与 [DOWN_TUNE_DP](../../mega_moe_tp_gfx942.py#L541)：
NSPLIT 4、CW (4, 3, 2, 1)，批 M = 4·M_r ≤ 8192（M_r ≤ 2048）时 PG、更大不开；流式表为空
（`STREAM_TIER_SPEC_DP = {}`），走 tp_reduce。流式 C 取 4 wave、R = 8，SHARE / PREFETCH（bm64 为 4，否则 2）/ LDS_ACTS
（bm32 且 K % 256 = 0，或 SLIM：(WORLD, H) ∈ STREAM_DOWN_SLIM、SHARE 且 bm32）/ W_AUX（H ≥ 5120 时 nt）同单卡流式 Down，
另加 PIPE（(WORLD, H) ∈ STREAM_DOWN_PIPE）、K_REAL（UNPAD_I 且 I 补零），不配 CW
（[调用](../../mega_moe_tp_gfx942.py#L1890)）；prefill C 的 TWO_PASS 取 blocks·S > 80。

**流水线**
```text
C(s)（prefill 主体见下一节，流式见 gfx9_fp8 kernels.md「A8W4 Down 流式」；钩子加三处：roles、ROUTE_AUX 写、finish）：
  序言：roles → 非 C 的 CTA 不进主体（prefill active = 0、流式 live = 0；流式的 X / Y 仍写 LUT 表、读 block head）
  主循环照旧；routes 写带 ROUTE_AUX（SYS 写穿或 SYS_NT）；流式 ATOMIC：bf16x2 原子加进 out（agent 范围）
  （prefill RTA：转 bf16 每值一条加法；XS：序言不读行 scale，收尾只乘通道因子）
  （prefill 另有编译期选项：CW 让块循环从 col0(q) 起、跑 CWD(q)/64 块，PG / PRO 重排序言的读，LAS 重排块循环）
  prefill：主循环之后列块 0 的 CTA 写 loc（ROUTE_AUX）
  finish：s_waitcnt vmcnt(0) → barrier → tid 0：ctr[s] += 1（agent 原子）
X(q)：
  wave 0：sys_load err → lane 0 / 1 轮询 ctr[0] / ctr[q]（sys_load）到 task_pad → barrier
  序言：loc(tile 0)（sys_load）→ tile 0 第 0 步的 UX·TOPK 条路由行 + loc(tile 1)（sys_load）
        （XS 再读 tile 0 的 x_scale、路由权重，普通读）→ s_waitcnt vmcnt(0)
  每 tile、每步（循环只携带下一步的行与两份 loc，XS 另带下一 tile 的两字 scale）：
    本步 UX 个 unit：f32 槽序相加（XS：按槽 fma 行 scale，tile 开头由 x_scale·权重算出）→ bf16（COPY：原样）
    发下一步的路由行（sys_load）；末步发下一 tile 的 scale（XS）、第 0 步 + 再下一 tile 的 loc   ← 预取 1 步，先于本步写
    UX 条 inbox 写（sys_store）
  每 GX 个 tile（或最后一个）：lane < GX 读 epoch → s_waitcnt vmcnt(0) → barrier → RS[v][rank]（sys_store）
    （这次 vmcnt(0) 也等掉已发的下一步加载）
Y(q)，每组 GY 个自有 tile：
  lane < GY·WORLD：读 epoch（普通）→ wave 0 轮询 RS[v][s]（sys_load，含本卡）→ barrier
  组首 tile：UPW·WORLD 条 inbox 读（sys_load）
  每 tile：f32 rank 序相加 → bf16；发组内下一 tile 的 inbox 读（预取，先于本 tile 写）
           → out 写（普通，行减 out0）；AG：WORLD 条 landing 写（sys_store，q = rank 那条 _DROP）
  tid < GY 读 epoch → s_waitcnt vmcnt(0) → barrier → AG[v] = ep | POISON?（sys_store，各同伴）→ epoch[v] = ep
gather，每组 G 项：
  CTA 0：ctr[0..S) = 0（sys_store）
  读 epoch（G > 1：lane g < G 各读一项）→ wave 0 轮询 AG[v]（sys_load，比低 30 位；见 POISON：err |= 1）→ barrier
  AG：G 项全部 landing 读（sys_load）先发 → 全部 out 写（普通）；AG = 0：都不发
  epoch[v] = ep（普通）
```
关键代码：[segments](down_tp.py#L507)、[roles](down_tp.py#L532)、[finish](down_tp.py#L573)、[计数](down_tp.py#L591)、
[X 等 ctr](down_tp.py#L748)、[loc 槽](down_tp.py#L770)、[路由行](down_tp.py#L820)、[发 RS](down_tp.py#L849)、
[X 一步](down_tp.py#L890)、[X 序言](down_tp.py#L940)、[Y 轮询](down_tp.py#L993)、[Y 预取](down_tp.py#L1020)、
[发 AG](down_tp.py#L1038)、[gather](down_tp.py#L1630)；XS：[读 scale](down_tp.py#L792)、[row_scales](down_tp.py#L806)、
[按槽乘](down_tp.py#L897)、[预取](down_tp.py#L916)、[_sum_bf16_scaled](down_tp.py#L194)。prefill 钩子：[roles](../moe_gemm_2stage/gfx9_fp8/gemm2_a8w4.py#L285)、
[active](../moe_gemm_2stage/gfx9_fp8/gemm2_a8w4.py#L311)、[routes 写](../moe_gemm_2stage/gfx9_fp8/gemm2_a8w4.py#L657)、
[loc 写](../moe_gemm_2stage/gfx9_fp8/gemm2_a8w4.py#L794)、[finish](../moe_gemm_2stage/gfx9_fp8/gemm2_a8w4.py#L812)、
[RTA 打包](../moe_gemm_2stage/gfx9_fp8/gemm2_a8w4.py#L243)、[XS 收尾](../moe_gemm_2stage/gfx9_fp8/gemm2_a8w4.py#L632)。
流式钩子：[断言](../moe_gemm_2stage/gfx9_fp8/stream_a8w4.py#L1726)、[roles](../moe_gemm_2stage/gfx9_fp8/stream_a8w4.py#L2298)、
[live](../moe_gemm_2stage/gfx9_fp8/stream_a8w4.py#L2309)、[routes 写](../moe_gemm_2stage/gfx9_fp8/stream_a8w4.py#L2144)、
[finish](../moe_gemm_2stage/gfx9_fp8/stream_a8w4.py#L2331)。

**命名**：C / X / Y（`ROLE_*`）、q、`CWD`、unit、`UPW` / `UX` / `STEPS`、槽 v、`tpq`、`ctr`、`task_pad`、`out0` 见文首记号；
buffer 与标志布局见 [docstring Naming](down_tp.py#L73)，X / Y 每步的加载与写见 [docstring Steps](down_tp.py#L66)；
`i // WORLD`：tile 在其 owner 的 tile 里的序号；`n`：本 CTA 的 tile 数（X）或组数（Y）。

**流水线不变量**
1. tp_reduce 的规则 1–6 加本文件的 [规则 7–10](down_tp.py#L85)（同卡跨 XCD 一致、防死锁、跨调用复用、X / Y 循环的在途访存）。
2. C 从不等待：钩子只在 Down 末尾加 `finish`，不等任何 flag；主体的算术同不带钩子的 Down（PRO / LAS / PG
   只改发射次序，CW 只改列块的起点与宽度），只有收尾的 RTA（舍入）与 XS（不乘行 scale）两处不同；非 C 的 CTA 在主体前被屏蔽。
3. `ctr[s] == task_pad` ⇔ 列块 s 的 routes（与 loc）全部写穿：每个 C（含空块、填充块）恰好加一次，且在
   `s_waitcnt vmcnt(0)` + barrier 之后（[`_signal`](down_tp.py#L591)）。
4. X 等 C(0) 与 C(q)：loc 由 prefill 的列块 0 写；流式 Down 不写 loc（launch 前已写好），等 ctr[0] 无害。
5. X 不写 epoch；本卡自有槽由 Y 在组末写回，别人的由 gather 写回：每卡每槽每次调用恰好 +1。X 读 epoch 在它发 RS 之前，
   Y 写 epoch 在见到该 RS 之后，所以 X 读到的是本次调用的旧值。
6. owner 自己的部分和也走 inbox（区 WORLD − 1），Y 一律从 inbox 读 WORLD 份。COPY 时 routes 就是 out：Y(q) 写某 tile 的 out 行前
   已等到本卡 X(q) 对它的 RS（X 对这些行的读已完成）；C(s > q) 只原子加列块 s 的列，与列块 q 不相交。
7. 槽按 `NSPLIT_MAX·tpq` 布局，不随本次 S、M 变：同一 (q, tile) 在任何调用里落同一槽，标志只存最近 epoch，无需清零（规则 1）。
8. gather 与 Down 同一 stream、在其后：CTA 0 清零 ctr 时本卡所有 X 已读完 ctr，下次调用的 C 从 0 计数。
9. landing / inbox 与 tp_reduce 共用，`flags2` / `epoch2` / `ctr` 是 Down_tp 自己的：跨路径复用同样由规则 9 保证。
10. `AX ≤ AY`、NX / NY 为 4 的倍数、`UPW·TOPK ≤ 64`（X 一条 loc 加载放下一个 tile 的槽）、`GY·WORLD ≤ 64`（Y 一次轮询放下
    一组）在 [`__post_init__`](down_tp.py#L403) 断言；CW 时还断言 `len(CW) == NSPLIT`、各宽 ≥ 1、`512·ΣCW == H`、不配 OS /
    COPY（否则 `H % (512·NSPLIT) == 0`），UPW 的两条按每种块宽各查。PG 不配 PRO
    （[gemm2_a8w4.py](../moe_gemm_2stage/gfx9_fp8/gemm2_a8w4.py#L174)）。流式另断言 `COPY == ATOMIC`、`H == N`、
    `TOPK ∈ {topk, topk + 1}`、不开 PRO / LAS（[stream_a8w4.py](../moe_gemm_2stage/gfx9_fp8/stream_a8w4.py#L1726)），
    不配 CW、RTA、XS（[L1295](down_tp.py#L1292)）；XS 不配 COPY（[L454](down_tp.py#L451)）。
11. XS 只挪乘法、不改求和规则：X 乘的 s 与 C 不开 XS 时乘的是同一个 f32 积，按槽序 fma、舍入一次；差别只在 route 行
    先舍入到 bf16 再乘 s。输入与次序在各卡、各次调用都相同，所以结果仍逐位一致（OS 分块与不分块也逐位相同）。

**资源**：C 的 LDS / VGPR：prefill 见下一节（含各层 kernel 的 VGPR），流式同单卡流式 Down（gfx9_fp8 kernels.md）；
`WPE` 是 `waves_per_eu` 编译提示（[DownTP docstring](down_tp.py#L347)）；PG 在两遍 gather 时把第二遍留在寄存器里、
到第一遍的片段读完（[L348](down_tp.py#L348)）。X / Y / gather 不用 LDS（流式 kernel 的 LDS 按 Down 分配，
X / Y 只写 LUT 表）；整个 launch 的 VGPR 取各角色的最大值，X / Y 的用量未测（X 每 wave 持下一步 UX·TOPK 份 16 B，
XS 另 2 字；Y 持 UPW·WORLD 份）。RTA / XS 省 C 收尾的 VALU：每 16 行 tile 14 条，RTA、XS 各 −4（下一节）。
workspace（[`_Workspace`](../../mega_moe_tp_gfx942.py#L665)）：`inbox` 至少 WORLD·rps₂ 行、
`flags2` [slots₂·(WORLD + 1) + 512] int32、`epoch2` [slots₂]、`ctr` 64 字（+ TRACE / STAMP 的时间戳），slots₂ = 16·tpq。

## Down_tp 的 prefill 计算体：gfx9_fp8 gemm2 的 TP 编译变体（[gemm2_a8w4.py](../moe_gemm_2stage/gfx9_fp8/gemm2_a8w4.py#L52)）
prefill 档 Down_tp 的 C 角色就是单卡 A8W4 Down prefill：`compile_a8w4_gemm2(TP=DownTP, CHUNKED=OS)`（经
[compile_down_tp](down_tp.py#L1245)），kernel 名 `a8w4_down_prefill_tp`。
计算体（分段、MFMA / VALU / 读交织、K ≥ 512 收尾延后、每 16 行 tile 1 VGPR 行 scale）见 gfx9_fp8
[kernels.md](../moe_gemm_2stage/gfx9_fp8/kernels.md)「A8W4 Down prefill」；本节只写 TP 钩子。
`TP=None` 时 TP 参数是编译期 None、不进 kernel 签名，单卡 kernel 不变（[L183](../moe_gemm_2stage/gfx9_fp8/gemm2_a8w4.py#L183)）。
`CHUNKED` 只作 TP 变体（[断言](../moe_gemm_2stage/gfx9_fp8/gemm2_a8w4.py#L141)）；TP 时 OUT_AUX 须为 0、`TP.TOPK == LOC_TOPK`。
loc 的列数 LOC_TOPK：折叠 shared 时多一列，由 shared 链写，本 kernel 不写那一列。

**Gluon 风格**
```python
# C CTA = 一个排序块 × 列块 part，每列块 task_pad 个，与 X / Y 同在一个 1-D grid（上节）；256 线程 = 4 wave；关 packed FP32
# 放置：同单卡体：mq 的 BM 行 gather 经 LDS 读进 VGPR 常驻（TWO_PASS 两段），LDS 再作输出 C[2]；
#       权重 global → VGPR 两槽，预取距离 1 块（下一块的读摊进本块各 64-K 步）。
#       routes / loc 的写带 ROUTE_AUX（SYS 写穿），给同 launch 里别的 XCD 上的 X 读（规则 7）。
#       PRO：块 0、1 的全部读与 loc 的 sorted id 先于 gather；PG：各段 gather 一次发进 VGPR，后段留到前段读完
@gluon.jit
def a8w4_down_prefill_tp(<单卡 Down 的参数，num_valid 位 CHUNKED 时是块的描述行 desc>, out, ctr, tab, epoch, err,
                         rank, tpq, limit, task_pad):
    role, j, part = TP.roles(gl.program_id(0), task_pad)     # 上节的分段；j：列块内序号
    e = j if XCD_CHUNK == 0 else xcd_perm(j)                # 块号按 XCD 轮转（同单卡的 1-D grid）
    if CHUNKED: live, e = chunk_block(desc, j if role == C else 0)   # live = j < desc[4]，e = desc[8 + j]
    else: live = e * BM < num_valid
    if role == C and live:                                  # 其余（X / Y、空块、填充块）不进主体
        if PRO: wr[0], wr[1] = 块 0、块 1 的全部读; sid = sorted_ids[e * BM + tid % BM]
        if PG: xr = [cdna3.buffer_load(mq[route, 段 p]) for p in 各段]; L.store(xr[0]); gl.barrier()
        else: L.store(cdna3.buffer_load(mq[route, 第一段])); gl.barrier()
        bm = BM // 2 if uniform(ids[BM // 2] & 0xFFFFFF) >= M else BM   # 两份特化（同单卡）
        if PG: row_scale = ms[route] * sorted_weights[…]; wr[0] = 块 0 的全部读   # 都先于读激活片段
        if PRO: row_scale = ms[route] * sorted_weights[…]
        b = L.load(B 操作数布局)        # TWO_PASS：barrier → 第二段写 LDS（PG：xr[1]）→ barrier → 再读；barrier
        if not (PRO or PG): row_scale = …; wr[0] = 块 0 的全部读   # XS：三处的 row_scale 都不读
        nBN, n0 = (8 * CW[part], col0(part) // 64) if CW else (H // 64 // NSPLIT, part * H // 64 // NSPLIT)
        compute(0, 读块 1 进槽 1)                            # PRO：不带读（块 1 已在槽 1）
        if K < 512: C[0] = 收尾(0); gl.barrier()
        for n in range(1, nBN):                             # 稳态，槽 s = n % 2
            if K >= 512: compute(n, 读 n+1, 摊入收尾(n−1) → C[1−s]); gl.barrier(); store(n − 1)   # 同单卡
            elif LAS: compute(n, 读 n+1); store(n − 1); C[s] = 收尾(n); gl.barrier()   # 读先于写穿的 store
            else: store(n − 1); compute(n, 读 n+1); C[s] = 收尾(n); gl.barrier()
        if K >= 512: C[1] = 收尾(nBN − 1); gl.barrier()
        store(nBN − 1)
        #   store(n)：sys_store(routes[e * BM + 行, (n0 + n) 块], C[n % 2].load(按行连续))，ROUTE_AUX
        #   收尾(n)：acc × 行 scale（XS 不乘）→ bf16（RNE；RTA：平局远离 0）
        if part == 0:                                       # 主循环之后；PRO 用序言读的 sid
            sys_store(loc[route], e * BM + gl.arange(0, BM), mask=(ids & 0xFFFFFF) < M)   # ROUTE_AUX
    TP.finish(role, j, part, TPArgs(…))   # C：wait_vmem(); gl.barrier(); tid 0：atomic_add(ctr[part], 1)
    #   OS：计数在 ctr[16·chunk + part]，t_lo / t_hi / chunk = desc[1..3]；X / Y：上节；XS 另传 ms、权重、topk
```

**任务划分**（默认 BM64；I 指补零后的值）
| 层级 | 形状 / 数量 | 负责的数据 |
|---|---|---|
| grid（1-D） | [TP.grid(task_pad)](down_tp.py#L526) | C / X / Y 分段（上节） |
| C CTA（256 线程） | 每列块 task_pad 个 | 1 个排序块 × 列块的 CWD 列 |
| wave | 每个 64 列块中的 16 列 | 列 (n0 + n)·64 + 16w … +15 × bm 行 |
| lane | l = 16b + r | 权重列 r 的 K 16b…16b+15；B 操作数的 1/64 |
| K 步 | I/64 个 64-K 步 × 2 个 K32 | 每个列块一次算完全部 K |

task_pad = task_num 向上取整到 XCDS·max(XCD_CHUNK, 1) = 4·max(XCD_CHUNK, 1)：各段起点仍是 XCD 数的倍数。
XCD 置换（XCD_CHUNK > 0）：step = j // 4，e = ((step // XCD_CHUNK)·4 + j % 4)·XCD_CHUNK + step % XCD_CHUNK。
CHUNKED 时块表外的位置（j ≥ desc[4]）与非 C 的 CTA 一样不进主体；X / Y 只查位置 0（其 j 可越过块数）。

**流水线**（只列 TP 相对单卡体的差异；单卡的序言 / 稳态 / 收尾见 gfx9_fp8 kernels.md「A8W4 Down prefill」）
```text
roles     TP.roles(wg, task_pad) → (role, j, part)；TRACE：tid 0 先记起始时间（TRACE 2 另记 HW_ID / XCC_ID）
块号      XCD_CHUNK > 0：XCD 置换 j；CHUNKED：e = desc[8 + j]，j ≥ desc[4] 不进主体
CW        块循环跑 nBN = 8·CW[part] 块（运行时值），起于 n0 = col0(part)/64
序言 默认 gather → LDS；barrier；判半块；激活片段 → VGPR；barrier；行 scale；块 0 的读；compute(0，带块 1 的读)
序言 PRO  块 0、块 1 的全部读、loc 的 sorted id → gather → LDS；barrier；判半块；行 scale；激活片段 → VGPR；
          barrier；compute(0，不带读)
序言 PG   各段 gather（与 sorted_ids[BM/2]）→ VGPR；第一段 → LDS；barrier；判半块；行 scale、块 0 的读；
          激活片段 → VGPR（TWO_PASS：barrier、第二段 VGPR → LDS、barrier、再读）；barrier；compute(0，带块 1 的读)
块 n      K < 512 默认：store(n−1) → compute(n，带 n+1 的读) → 收尾(n) → C[s] → barrier
K < 512   LAS：compute(n，带 n+1 的读) → store(n−1) → 收尾(n) → C[s] → barrier
          vmcnt 按发射序计：n+1 的读先于 n−1 写穿的 route store 发出，n+1 的 decode 不等这些 store
          C[1−s] 仍在下一次写它之前的 barrier 前读完（单卡规则 3）
K ≥ 512   同单卡（收尾延后）：compute(n，带 n+1 的读与 n−1 的收尾) → barrier → store(n−1)
收尾 tile 默认 14 条 VALU（4 乘行 scale + 8 RNE + 2 v_perm）；RTA：每值一条加 0x8000（−4）；XS：不乘行 scale（−4）
          sched_group_barrier 的 VALU 份额随之变（EPILOGUE_TILE_VALU）
store     routes 的 16 B 写与 loc 的写都带 ROUTE_AUX（SYS 写穿；SYS_NT 另加 nt）
loc       块循环之后 part 0 的 CTA 写有效路由的 loc（PRO：用序言读的 sorted id）
TRACE 2   序言末、块循环末各记一次时间
finish    C：s_waitcnt vmcnt(0) → barrier → tid 0：ctr[part] += 1（agent 原子；OS：ctr[16·chunk + part]）
          X / Y：上节（XS 另传 ms、sorted_weights、topk；OS 另传 desc[1..3]）
launch_tp task_pad 取整（见上）；grid = TP.grid(task_pad)；WPE：waves_per_eu 编译提示
```

**层里的取值**（[DOWN_TUNE](../../mega_moe_tp_gfx942.py#L507)、[DOWN_TUNE_DP](../../mega_moe_tp_gfx942.py#L541)、
[STREAM_SPEC](../../mega_moe_tp_gfx942.py#L491)、[STREAM_SPEC_DP](../../mega_moe_tp_gfx942.py#L549)；kernel VGPR 为 ISA 实测）
| 层 | K | 调度字段 | 算术 | VGPR |
|---|---|---|---|---|
| Qwen TP2 (2, 2560) | 320 | LAS、WPE 3 | RTA、XS | 136 |
| Qwen TP4 (4, 2560) | 192 | PRO、LAS、WPE 4 | RTA、XS | 114 |
| ds AR (4, 5120) | 576 | PG、CW (3, 3, 2, 1, 1) | RTA | 227 |
| ds DP (4, 5120) | 576 | NSPLIT 4、CW (4, 3, 2, 1)、PG | RTA、XS | 229（PG）/ 226 |

(4, 2560) 的 M > 8192 另加 `ROUTE_AUX = SYS_NT`；ds DP 的 PG 只在批 M = 4·M_r ≤ 8192 时开。
K ≥ 512（ds）本就收尾延后，LAS 无效，表里不开；PG 不配 PRO（[断言](../moe_gemm_2stage/gfx9_fp8/gemm2_a8w4.py#L174)）。
字段语义见 [DownTP docstring](down_tp.py#L345)；RTA / XS 改 route 行的结果位（[说明](down_tp.py#L362)），其余字段逐位不变。

**资源**：LDS 同单卡体：max(64·I B 激活, 2 × 64 × 64 × 2 B 输出)，TWO_PASS 时激活只占较大的一段（I576：20 KiB）。
ds（I576、TWO_PASS）每 CU 2 个 C WG；上表各层都无 spill。

关键代码（gemm2_a8w4.py）：[TP 段](../moe_gemm_2stage/gfx9_fp8/gemm2_a8w4.py#L52)、
[规则 6](../moe_gemm_2stage/gfx9_fp8/gemm2_a8w4.py#L78)、[TP 开关](../moe_gemm_2stage/gfx9_fp8/gemm2_a8w4.py#L170)、
[LAS](../moe_gemm_2stage/gfx9_fp8/gemm2_a8w4.py#L177)、[ROUTE_AUX](../moe_gemm_2stage/gfx9_fp8/gemm2_a8w4.py#L181)、
[收尾 VALU 份额](../moe_gemm_2stage/gfx9_fp8/gemm2_a8w4.py#L214)、[块的 token](../moe_gemm_2stage/gfx9_fp8/gemm2_a8w4.py#L220)、
[RTA 打包](../moe_gemm_2stage/gfx9_fp8/gemm2_a8w4.py#L243)、[roles](../moe_gemm_2stage/gfx9_fp8/gemm2_a8w4.py#L285)、
[XCD 置换](../moe_gemm_2stage/gfx9_fp8/gemm2_a8w4.py#L288)、[CHUNKED 块表](../moe_gemm_2stage/gfx9_fp8/gemm2_a8w4.py#L304)、
[active](../moe_gemm_2stage/gfx9_fp8/gemm2_a8w4.py#L311)、[gather_issue](../moe_gemm_2stage/gfx9_fp8/gemm2_a8w4.py#L381)、
[PG 序言](../moe_gemm_2stage/gfx9_fp8/gemm2_a8w4.py#L412)、[CW](../moe_gemm_2stage/gfx9_fp8/gemm2_a8w4.py#L423)、
[PRO 序言](../moe_gemm_2stage/gfx9_fp8/gemm2_a8w4.py#L510)、[load_act](../moe_gemm_2stage/gfx9_fp8/gemm2_a8w4.py#L544)、
[行 scale 的次序](../moe_gemm_2stage/gfx9_fp8/gemm2_a8w4.py#L585)、[epilogue_tile](../moe_gemm_2stage/gfx9_fp8/gemm2_a8w4.py#L632)、
[block（LAS）](../moe_gemm_2stage/gfx9_fp8/gemm2_a8w4.py#L737)、[序言与块循环](../moe_gemm_2stage/gfx9_fp8/gemm2_a8w4.py#L754)、
[loc 写](../moe_gemm_2stage/gfx9_fp8/gemm2_a8w4.py#L794)、[finish](../moe_gemm_2stage/gfx9_fp8/gemm2_a8w4.py#L812)、
[launch_tp](../moe_gemm_2stage/gfx9_fp8/gemm2_a8w4.py#L891)、[task_pad](../moe_gemm_2stage/gfx9_fp8/gemm2_a8w4.py#L918)、
[WPE](../moe_gemm_2stage/gfx9_fp8/gemm2_a8w4.py#L947)。

## token 分块 + SDMA one-shot 求和（[down_tp.py](down_tp.py#L1058)、[sdma.py](sdma.py#L183)）
(2, 2560) ar 的 prefill 批 M ≥ 8192 且各卡都有 SDMA 队列时，Down_tp 按 token 切块：每块一次 one-shot Down_tp
（`OS`：两卡，只有 C 与 X，没有 Y、不用 inbox；列块等宽，CWD = H/S：OS 不配 CW），X 把本卡 partial 写穿进本卡 out；
一个列块的 X 都写完，本卡 SDMA 队列就把这一列块拷进对卡 landing，拷贝与后面块的计算重叠。最后的 gather
（`compile_tp_gather(OS=1)`，launch 名仍是 `a8w4_tp_reduce`）在每卡把 out 与 landing 两份 partial 按 f32 相加、舍入一次：
与不分块路径逐位相同。
选块在层的 [`_chunks`](../../mega_moe_tp_gfx942.py#L1703)：[CHUNK_SPEC](../../mega_moe_tp_gfx942.py#L583) 给切点 0.78·M
（[`_chunk_starts`](../../mega_moe_tp_gfx942.py#L649) 取整到 WORLD·TT = 16 的倍数、去掉空块；M 8192 切成 [0, 6384)、
[6384, 8192)）与 NX 96，其余字段同「流式跨卡求和」节 (2, 2560) 的 prefill 行，再改 NY = NYT = 0。队列在
[`_Workspace.sdma_table`](../../mega_moe_tp_gfx942.py#L811) 首次调用时建（集体操作；CUDA graph 捕获中首次遇到则本次
不分块），建不成就不分块。`CHUNKED` 的 Gate/Up 与 Down 把 `num_valid_ids` 换成块的描述行：位置 j < desc[4] 的排序块是
desc[8 + j]（[chunk_block](../moe_gemm_2stage/gfx9_fp8/common_a8w4.py#L158)），task_num 取
[chunk_bound](../moe_gemm_2stage/gfx9_fp8/chunks_a8w4.py#L47)，Down 的 t_lo / t_hi / c 取 desc[1..3]。
块 c 的 Gate/Up 按本块的 routes（(t_hi − t_lo)·topk）选持久化（[`gateup_for`](../../moe_a8w4.py#L3497) →
[`_gateup_persist`](../../moe_a8w4.py#L1097)，H2560 门槛 [`GATEUP_PERSIST_MIN_ROUTES`](../../moe_a8w4.py#L259) = 65536）。
大块常持久化、路由少的块走 4 wave 版；持久化时块表按规则 [PT11](../moe_gemm_2stage/gfx9_fp8/gemm1_a8w4.py#L123) 查。
两种 Gate/Up 结果逐位相同，所以分块与不分块仍逐位相同。
规则 11–12 见 [docstring](down_tp.py#L100)。一次调用的 kernel（[`_prefill_chunks`](../../moe_a8w4.py#L3304)）：
```text
moe_sorting_opus → a8w4_row_quant_fp8(x)       分块要 expert 内按 token 序（prep 排序的次序不定），所以用 aiter 的排序
a8w4_chunk_blocks                              各块的排序块列表（块首 route 的 token 落在块内）
for c, 块 [t_lo, t_hi)：
  Gate/Up（CHUNKED，块 c 的列表；按块的 routes 选持久化）   c = 0 之后 fork 折叠的 shared expert
  量化 t_lo·topk 起的全部 route 行             块 c 的排序块只含 token ≥ t_lo 的 route；c = 0 之后 join
  a8w4_down_prefill_bm64_tp（OS，块 c）         X(0) 的 CTA 0 向 SDMA 队列提交块 c 的拷贝
a8w4_tp_reduce（gather，OS = 1）                out += landing；等队列做完；推进块纪元
```

**Gluon 风格**（a8w4_chunk_blocks，[chunks_a8w4.py](../moe_gemm_2stage/gfx9_fp8/chunks_a8w4.py#L68)）
```python
# grid = 1 个 CTA，1024 线程 = 16 wave；lane 管 K = ⌈grid/1024⌉ 个排序块 b_j = (wave·K + j)·64 + lane（排序顺序）
# 放置：b_j 首行的 token 直读进 VGPR；各 wave 每块的计数经 LDS cnt[16·CHUNKS] 汇总；desc 直写
@gluon.jit
def a8w4_chunk_blocks(sorted_ids, num_valid, desc):  # desc int32 [CHUNKS, 8 + grid + 1024]，host 已填 [1] / [2] / [3]
    blocks = ⌈num_valid / BM⌉
    tok[j] = sorted_ids[b_j·BM] & 0xFFFFFF           # b_j < blocks 才读
    member(j, c) = b_j < blocks and desc[c][1] ≤ tok[j] < desc[c][2]
    for c: if lane == 0: cnt[wave·CHUNKS + c] = Σ_j popcount(ballot(member(j, c)))
    gl.barrier()                                     # 保护 cnt：16 个 wave 的计数都已写
    for c:
        at = Σ_{w < wave} cnt[w·CHUNKS + c]          # 本 wave 在块 c 列表里的起点
        for j:
            m = ballot(member(j, c))
            if member(j, c): desc[c][8 + at + popcount(m & 低于本 lane 的位)] = b_j
            at += popcount(m)
        if wave == 0: desc[c][0] = num_valid（lane 0）；desc[c][4] = Σ_w cnt[w·CHUNKS + c]（lane 1）
```

**Gluon 风格**（Down_tp，OS）
```python
# grid = S·task_pad + (S − 1)·NX + NXT 个 CTA（分段同「流式跨卡求和」节，Y 段为空），256 线程
# 放置：C 同该节（排序块取块 c 的列表）；X 同该节（global → VGPR，预取 1 步），只把 partial 写进本卡 out。
#       SDMA 包是 wave 内统一的标量字，由 X(0) CTA 0 的 wave 0 sys_store 进 ring。R_c：flags2 之后块 c 的 128 字
@gluon.jit
def a8w4_down_prefill_bm64_tp(<Down 的参数>, desc_c, out, ctr, tab3, epoch, err, rank, tpq, limit):   # c = desc_c[3]
    role, j, q = roles(gl.program_id(0), task_pad)   # task_pad：块 c 的 chunk_bound 取整
    if role == C:                                    # 排序块 desc_c[8 + j]（j < desc_c[4]）× 列块 q
        down(q, j); wait_vmem(); gl.barrier(); if tid == 0: atomic_add(ctr[16·c + q], 1)
    elif role == X:                                  # 块 c 的 tile [t_lo/TT, ⌈t_hi/TT⌉) 里第 j、j + cnt、… 个
        if q == 0 and j == 0 and wave == 0: plan_os()   # 先于等待：提交块 c 的拷贝
        wait_until(sys_load(ctr[16·c]), sys_load(ctr[16·c + q]), 到齐=都等于 task_pad); gl.barrier()
        for 每个 tile、每步: part = route_sum(…)（XS：route_sum_s）; sys_store(out@rank[t, cols], part)   # 写穿：本卡队列读它
        xdone()
def plan_os():                                       # o = 1 − rank
    R_c.CEP[o] += 1; e_o = R_c.CEP[o] & 低 30 位    # 本次调用的块纪元（gather 收尾前 CEP[o] = CEP[rank] + 1）
    e = (R_c.CEP[rank] + 1) & 低 30 位              # = e_o
    if c == 0: sys_store(flags2@o.R_0.RDY[rank], e)   # 本卡已进入本次调用：对卡的队列可以写本卡 landing
    pk = [POLL(R_0.RDY[o] & 低 30 位 == e_o)] if c == 0 else [NOP]·6
    for q in range(S):
        pk += [POLL(R_c.TRG[q] & 低 30 位 == e),                   # 列块 q 的 X 都写完
               COPY2D(out[t_lo:t_hi, 列块 q] → landing@o 同址；行宽 2·CWD B，行距 2·H B),
               FENCE(R_c.ARR[q]@o = e), FENCE(R_c.SNT[q] = e)]    # 对卡已收到；本卡 out 已读完
    pk += [FENCE(done = 新 wptr 的低 32 位)] + [NOP] 补到 NBYTES
    if c != 0 or ring.done == ring.wptr: ring.store(pk); ring.commit()   # 块 0 要队列空闲，后面的块排在它后面
    else: atomic_or(err, 1)                          # 上次的拷贝没做完（某个等待放弃过）：本次不提交
def xdone():                                         # 每个 X CTA 结束时（没有 tile 的也计数）
    wait_vmem(); gl.barrier()                        # 保护：本 CTA 全部 partial 已写穿
    if tid == 0 and atomic_add(R_c.XCN[q], 1) == cnt − 1:   # 列块 q 的最后一个 X（cnt = NX，末块 NXT）
        e = (R_c.CEP[rank] + 1) & 低 30 位; bad = sys_load(err) != 0
        if bad: sys_store(flags2@o.R_c.PSN[rank], e | POISON)
        wait_vmem(); R_c.XCN[q] = 0; R_c.TRG[q] = e | (POISON if bad else 0)   # 放行 POLL（掩码不含 POISON）
```

**Gluon 风格**（gather，OS = 1）
```python
# grid = nwg = ⌈S·tiles / G⌉ 个 CTA，256 线程；tiles = ⌈M/TT⌉（两卡的 tile 都管），G = 4（S·tiles ≥ 2048）否则 1
# 放置：一组 G 项的 out 读与 landing 读（sys_load）全部先发，再全部写 out；不用 LDS，组间无预取
@gluon.jit
def a8w4_tp_reduce(out, tab3, epoch, ctr, err, M, rank, tpq, limit, nwg, s1, s2, s3, nags):   # s_k：块 k 的首 tile
    if gl.program_id(0) == 0 and tid < 64: sys_store(ctr[tid], 0)   # 各块的计数：下次调用从 0 起
    for f0 in range(G·gl.program_id(0), S·tiles, G·nwg):           # 项 f = q·tiles + tile（列块优先）
        c = [tile ≥ s1] + [tile ≥ s2] + [tile ≥ s3]  # 项所在的块；lane l < G 管项 f0 + l 的 ARR，lane 32 + l 管 SNT
        want = R_c.CEP[o] & 低 30 位                  # 本次块纪元
        wait_until(sys_load(R_c.ARR[q]), sys_load(R_c.SNT[q]), 到齐=都已达 want（模 2^30）); gl.barrier()
        if sys_load(R_c.PSN[o]) == want | POISON: atomic_or(err, 1)   # 对卡有等待放弃过
        rows = [(out[t, cols], sys_load(landing@rank[t, cols])) for G 项的 unit]   # 全部先发
        for (mine, peer) in rows: out[t, cols] = rank_sum(mine, peer)   # f32，舍入一次
    if gl.program_id(0) == 0: sdma_finish()         # 在本 CTA 的项之后
def sdma_finish():                                   # wave 0；e_c = R_c.CEP[o] & 低 30 位
    late, _ = wait_until(ring.done, 到齐=等于 wptr 的低 32 位)
    if late:                                         # 队列有 POLL 等不到：放行全部 POLL
        for c < nags: sys_store(flags2@o.R_c.PSN[rank], e_c | POISON); wait_vmem()
                      R_c.TRG[0..S) = e_c | POISON; if c == 0: R_0.RDY[o] = e_c
        wait_until(ring.done, 到齐=等于 wptr 的低 32 位); atomic_or(err, 1)
    gl.barrier()                                     # 整个 CTA 0：在 wave 0 的等待之后
    for c < nags: R_c.CEP[rank] += 1                 # tid 0；两个 CEP 重新相等
```

**任务划分**
| 层级 | 形状 / 数量 | 负责的数据 |
|---|---|---|
| 块 c | ≤ MAX_CHUNKS = 4（现用 2） | token [t_lo, t_hi)，界为 16 的倍数 |
| a8w4_chunk_blocks | 1 CTA，16 wave | lane 管 K 个排序块 |
| Down_tp C | 每列块 task_pad | 块 c 的一个排序块 × CWD 列 |
| Down_tp X | 每列块 NX 96（末块 NXT 256） | 块 c 的 tile j + cnt·i |
| X(0) CTA 0 的 wave 0 | 每块 1 | 块 c 的 SDMA 提交 |
| SDMA 队列 0 | 每卡 1 条 | 每列块一个 COPY2D |
| gather | ⌈S·tiles / G⌉ CTA | G 个相邻项（两卡的 tile） |
| gather CTA 0 的 wave 0 | 1 | 等队列；放弃时放行 POLL |

**流水线**
```text
块 c 的 Down_tp（两卡同样；块 c 的拷贝与块 c + 1 的 Gate/Up、量化、Down 重叠）：
  X(0) CTA 0 wave 0，先于其等待：CEP[o] += 1 → c = 0：RDY[rank]@o（sys_store）→ 包写进 ring（sys_store）
                                  → vmcnt(0) → wptr（sys_store）→ vmcnt(0) → doorbell（sdma.py 规则 2）
  C(s)：Down 主体（块 c 的排序块）→ vmcnt(0) → barrier → ctr[16·c + s] += 1（agent 原子）
  X(q)：轮询 ctr[16·c]、ctr[16·c + q] → 同「流式跨卡求和」节的 X 循环（预取 1 步），partial 写本卡 out（sys_store）
        → vmcnt(0) → barrier → XCN[q] += 1（agent 原子）
        最后一个：（err 已置位：PSN[rank]@o）→ vmcnt(0) → XCN[q] = 0 → TRG[q] = e
  队列 0（逐包按序）：c = 0：POLL RDY[o] → 每列块 q：POLL TRG[q] → COPY2D → FENCE ARR[q]@o → FENCE SNT[q]
        → … → FENCE done
gather（全部块的 Down 之后）：
  CTA 0：ctr[0..64) = 0（sys_store）
  每组 G 项：读 CEP[o] → wave 0 轮询 ARR[q] / SNT[q]（sys_load）→ barrier → 查 PSN[o]
            → G 项的 out 与 landing 读全部先发 → out 写（普通）
  CTA 0 wave 0：轮询 done（有界）→ 放弃：放行 POLL、再等、err |= 1 → barrier → CEP[rank] += 1（每块）
```
关键代码：[X 先提交](down_tp.py#L746)、[X 等 ctr](down_tp.py#L748)、[X 写 out](down_tp.py#L877)、
[块 0 要空闲队列](down_tp.py#L1102)、[逐列块的包](down_tp.py#L1131)、[提交](down_tp.py#L1153)、[XCN 计数](down_tp.py#L1177)、
[写 TRG](down_tp.py#L1207)、[gather 一组](down_tp.py#L1432)、[查 PSN](down_tp.py#L1474)、[两项求和](down_tp.py#L1492)、
[放行 POLL](down_tp.py#L1369)、[推进 CEP](down_tp.py#L1374)。SDMA 包与 ring：[poll](sdma.py#L92)、[copy2d](sdma.py#L106)、
[fence](sdma.py#L134)、[place](sdma.py#L156)、[commit](sdma.py#L227)。CHUNKED 钩子：
[Gate/Up](../moe_gemm_2stage/gfx9_fp8/gemm1_a8w4.py#L1957)、[持久化 Gate/Up（PT11）](../moe_gemm_2stage/gfx9_fp8/gemm1_a8w4.py#L123)、
[Down](../moe_gemm_2stage/gfx9_fp8/gemm2_a8w4.py#L304)、[块的 token](../moe_gemm_2stage/gfx9_fp8/gemm2_a8w4.py#L220)。

**命名**：布局见 [docstring Naming](down_tp.py#L73) 与 [常量](down_tp.py#L187)；R_c 是块 c 的区，e 是本次块纪元，
o = 1 − rank，NBYTES 见 [`_os_submit_bytes`](down_tp.py#L209)，s1..s3 / nags 是 gather 收的块首 tile 与块数。
| 标志 | 谁写 → 谁等 | 含义 |
|---|---|---|
| CEP[o] / CEP[rank] | plan_os / gather 收尾各 +1 | 块纪元；调用中前者 = 后者 + 1 |
| RDY[s]（只在 R_0） | 卡 s 的 plan_os → 对卡队列 | 卡 s 已进入本次调用 |
| TRG[q] | 末个 X(q) → 本卡队列 | 列块 q 的 partial 已写穿 |
| ARR[q] | 对卡队列 → 本卡 gather | 对卡 partial 已进本卡 landing |
| SNT[q] | 本卡队列 → 本卡 gather | 队列已读完本卡 out 的列块 q |
| XCN[q] | X(q) 原子加，末个清零 | 列块 q 已结束的 X 数 |
| PSN[s] | 卡 s 放弃时 → 对卡 gather | 带 POISON 的纪元：结果不可信 |

**流水线不变量**
1. 逐位：X 的 partial 是不分块路径的同一个 route_sum（XS 时 route_sum_s）；gather 的两项 f32 相加、舍入一次，即 owner 的 rank_sum，两卡结果相同。
2. 块 c 的 token 的 route 都在块 ≤ c 的 launch 里算完（规则 11）：一个 expert 内排序保持 token 顺序，route 所在排序块的
   块首 token 不晚于它；块 c 的排序块只含 token ≥ t_lo 的 route，量化从 t_lo·topk 起即覆盖；折叠 shared 在块 0 的 Down 前 join。
3. 列块 q 的拷贝在它的 X 全部写穿之后：每个 X CTA 在 vmcnt(0) + barrier 之后才计入 XCN[q]，计满才写 TRG[q]。
4. 队列写对卡 landing 在对卡进入本次调用之后：块 0 的包先 POLL 本卡的 RDY[o]，对卡在它块 0 的 Down 开始时才写，
   那时它上次读 landing 的 kernel 已结束；后面块的包排在块 0 之后。
5. gather 写和在队列读完本卡 out 之后（SNT[q]），读 landing 在对卡的拷贝完成之后（ARR[q]）：FENCE 在前面的包完成后才写。
6. 两卡调用次数相同，各方比较的纪元一致；标志只存最近纪元的低 30 位，「已达」按模 2^30 比较，无需清零。
7. 队列每设备共享（[sdma.py 规则 1](sdma.py#L25)），同设备的各实例须在同一 stream 上：一次调用的提交从空闲队列开始
   （块 0 检查），合计 ≤ RING_BYTES/2，gather 收尾等它们做完。
8. 放弃不卡死：最后的 X 总写 TRG（放弃过则带 POISON），gather 收尾放弃时再放行全部 TRG 与 RDY，POLL 掩码只比低 30 位，
   所以队列总能排空；PSN 把放弃告诉对卡的 gather。块 0 遇到不空闲的队列不提交、置 err；[`reset()`](../../mega_moe_tp_gfx942.py#L829) 重建队列
   （desc 原地重写，CUDA graph 仍有效）。
9. gather 与各块的 Down 同一 stream、在其后：CTA 0 清零 ctr 时本卡所有 X 已读完 ctr。

**资源**：flags2 之后 MAX_CHUNKS·CHUNK_WORDS = 4·128 字（[flag_words](down_tp.py#L228)），ctr 每块 16 字、共 64 字
（[ctr_words](down_tp.py#L233)），tab3 [4, 2]。一块的提交 NBYTES = ⌈4·(6 + 34·S + 4) / 64⌉·64 B（S = 5 时 768 B），
4 块合计 ≤ RING_BYTES/2 = 32 KiB（断言）。队列：每设备默认在 xGMI 引擎 2 / 4 / 6 上各一条（[SdmaQueues](sdma.py#L540)：
ring 64 KiB 与 4 KiB 指针页在本卡显存），本卡用 tab3[3][0] 指向的第 0 条，即对卡那条（引擎取 KFD 推荐的，
[push_order](sdma.py#L389)；设了 `AITER_MEGA_TP_SDMA_ENGINES` 则按它）。X / gather 不用 LDS，a8w4_chunk_blocks 的 LDS 64·CHUNKS B；desc int32
[CHUNKS, 8 + grid + 1024]，按 (M, 切点, grid) 缓存（[`_chunk_desc`](../../mega_moe_tp_gfx942.py#L1822)）。
