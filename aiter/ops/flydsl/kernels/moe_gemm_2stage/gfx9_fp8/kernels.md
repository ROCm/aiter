# gfx9_fp8 的 A8W4 MoE：kernel 设计（任务划分与流水线）

<!-- 入口文档第 2 节只放骨架；这里给每个核心 kernel 的完整任务划分与逐拍流水线，写给要读 / 改 kernel 的人。
     只写当前实现，不写过程（哪个里程碑、谁定的、试过什么）；关键行链接到代码；与代码对不上就改这里。
     本目录的其他 kernel（gemm1.py、gemm2*.py、quant.py、moe_reduce.py）是 FP8 / BF16 底座，不在本文范围（链上用到的
     aiter 外部 kernel 只给 roofline 短节）。每节末尾的「roofline 与分解」只写数字与结论，口径与方法在文首一节。 -->

每个 kernel 一节：Gluon 风格写法、任务划分与流水线，末尾的「roofline 与分解」给占线、分解与两级可达上限
（口径、本机校准与分解方法见「逐 kernel 的 roofline 口径」一节）；整条链的墙钟、空隙与 fork/join 见末节「链路与空隙」。

A8W4 的 GEMM kernel（prefill、decode 与流式的 Gate/Up、Down）共用 [common_a8w4.py](common_a8w4.py) 的私有权重布局与解码（字节级定义见该文件 docstring）：
- 权重 q：每 16 行 × 64-K 一个 512 B 块；布局上 lane `16b + r` 对应第 r 行 K `16b … 16b+15` 的 8 B，dword c 即第 c 条 MFMA 16x16x32
  的操作数——这是布局单位，不是读取宽度（decode、流式与 prefill Gate/Up 每 lane 一次读 16 B，见下）。
- delta d：每行每 32-K 组一个字节 `min(cmax − code, 11) × 8`；lane 每 4 个 64-K 块读 1 个 dword，第 kb%4 字节给第 kb 块。
- 解码：[fp8_lut](common_a8w4.py#L64) 用 1 次 v_perm 广播 delta、2 次减法得 8 项 |e2m1|→fp8 表；
  [fp4x8_to_fp8](common_a8w4.py#L79) 每个 dword 用 2 次 v_perm 查表得 8 个 fp8，符号位另拼。流式与 decode kernel 字节相同、指令更少：
  LUT 对从 LDS 里预建的表按 delta 字节取（每行每步 1 条 VALU + 1 条 ds_read_b64，代替 4 条 VALU；块 64 的流式 Gate/Up 为省 LDS 仍现算），
  一行两个 dword 的半字节移位合成一条 64 位移位（每行省 2 条；[_decode_row](stream_a8w4.py#L226)、[_decode_block](decode_a8w4.py#L266)）。
- 解码的下限（诊断：ISA 计数、numpy 逐位验证、VALU 微基准）：流式与 decode 每行 16 值 15 条 VALU——对齐 2（两条 64 位移位）、掩码 4、
  v_perm 4、符号合并 4（v_and_or_b32）、LUT 取字节 1，另 1 次 LDS 读，即每 8 值 7.5 条；块 64 流式 Gate/Up 每 8 值 9 条，prefill Gate/Up / Down 9 / 10 条。
  前 14 条是 4 位存储 + v_perm 查表的下限：v_perm 把整个字节当选择子、表只有 8 项，每个输出 dword 至少掩码、v_perm、符号合并各 1 条；
  16 值占满 64 位，原位只有一半的选择子与符号位，另一半要移位，一条 64 位移位恰好缺一位（右移丢一个符号、左移丢一个选择子），至少 2 条。
  排布只动得了 LUT：成对 LUT 索引（每两步一次取 16 位字段 + ds_read_b128，表 128 B → 2304 B）逐位相同、每行省 0.5 条，代理实测块 16 Gate/Up
  −0.8…−1.1%、decode −1.1…+0.2%，外推 bench −0.2…−0.4%；旋转排布逐位相同、条数不变；每 32 值一张表改了 MFMA 的 K 划分、不逐位；每值一字节每行 13 条但权重字节翻倍。
  所以不改布局：要动 prepare、8 个解码点、两张 LDS 表与布局用例，已存的 prepare 结果会静默算错，且与 dense A8W4 GEMM 的 fd2 布局分叉。
  解码 VALU 本身值 Gate/Up 的 15–26%（全免消融，M ≥ 64 大半来自 PTL 少降频），这部分只能靠少解码（复用、分摊）拿。
- decode kernel 的 routed 权重每 lane 一条 16 B（dwordx4）加载：Gate/Up（逐路由、混合与 [decode_dedup_a8w4.py](decode_dedup_a8w4.py)
  的去重版）读两个相邻 64-K 块（块对），槽对 Down 读两个槽的同一块（槽对），核内量化的 Down（逐路由与混合形态）的 routed 列读同一
  64-K 块的相邻两个 16 行块（行块对：每个 WG 32 个输出通道，每个通道的 MFMA 乘积与求和顺序和 8 B 单块读法相同，输出逐位不变）；
  LUT 从 LDS 里预建的表按 delta 字节取；lane 映射见 decode_a8w4.py 的 docstring（Block pairs、Slot pairs、Row-block pairs）。
- 流式 kernel 的 routed 权重也是每 lane 一条 16 B，读两个 16 行块各两行（成对行）：lane `16b + i` 读布局 lane `16b + 2(i&7)` 与 `+1`
  （i < 8 读第一块、≥ 8 读第二块，每个 quad 读连续 64 B），MFMA 链 p 取各 lane 行对的第 p 行；见两节流式 kernel。
  prefill 的 Gate/Up 每 lane 16 B 读相邻两行；prefill Down 仍每 lane 8 B（每 64 列块 13 条读对 72 条 MFMA，不是访存瓶颈）。
- 解出的值是 |e2m1| × 2^(5−delta)，delta ≤ 11 时精确；通道因子 s = 2^(cmax−132)（f32）与激活 scale 在 epilogue 一起乘。
- 这套布局与 dense A8W4 GEMM（gemm-a8w4 分支 `gemm_a8w4_ptpc/layout.py`）的 fd2 布局相同，每个 expert 一份；两边的辅助函数逐字相同。

多卡层（`MegaMoeTPGfx942`）复用这里的 kernel，只经 [`_TPHooks`](../../../moe_a8w4.py#L2448) 与编译期选项挂接（单卡入口一律不传，编出的
kernel 与 ISA 不变），挂接处与跨卡求和见 [mega_moe_tp_gfx942/kernels.md](../../mega_moe_tp_gfx942/kernels.md)。只由它打开的选项：decode 的
Gate/Up `I_REAL`、混合 Gate/Up `PREQUANT`、Down `K_REAL`、带 shared wave 的槽对 Down（`MIXED`）与 partials / sum 分段，去重 decode 只写计划；
流式 prep 的 `QUANT=False`、Gate/Up `I_REAL`、Down 的 `TP=` / `PIPE` / `K_REAL` 与写 routes 的形态（`stream_routes`）；prefill Gate/Up 的
`CHUNKED`（TP2 token 分块，4 wave 与持久化都收）；prefill Down 的 `TP=` / `CHUNKED=`（多卡 Down_tp 的计算体）。

## 先读：Gluon 风格的分阶段写法
每个 kernel 一节，先给一段 Gluon 风格的函数，一个 program = 一个 CTA。不用纯 Triton 的原因：Triton 的 `tl.load` / `tl.dot`
只描述块级张量算什么，数据经不经 LDS、留在哪些寄存器、提前几步加载、在哪里 barrier、wave 之间怎么分工，都由编译器决定，
源码里没有地方写，而这些正是这几个 kernel 的设计要点。所以每段先用注释写**放置**与**预取距离**，再按序言 / 稳态 / 收尾写出各阶段；
Gluon 没有的操作写成伪操作。指令级的细节（sched_group 排布、s_waitcnt 计数、lane 取址）在后面的逐拍流水线。
只求看懂、不求能运行：张量下标代替 offsets 运算，省略 mask、布局对象与类型转换，参数用 host 侧的张量名。共用的记号：
```python
# —— 张量 ——
# M：token 数；H：hidden；I：中间维（补零后）；E：expert 数；TOPK：每个 token 的路由数。路由 route = token·TOPK + slot。
# x / out：bf16 [M, H] 的输入与输出。xq / xs：x 按行量化后的 fp8 [M, H] 与 f32 scale [M]。
# mid：f32 [M, TOPK, I]（= swiglu(gate, up)）；mq / ms：mid 按行量化后的 fp8 [M·TOPK, I] 与 f32 [M·TOPK]。
# 排序输出（流式与 prefill 都用 stream_prep，格式同 aiter moe_sorting；int32，权重 f32）：
#   排序块 e = 同一 expert（sorted_expert_ids[e]）的 BM 个排序行；sorted_ids[排序行] = token | slot << 24，token ≥ M 的是
#   填充行（只在每个 expert 的末块尾部）；sorted_weights[排序行] = 路由权重；num_valid = 排序行总数（含填充行）：grid 按
#   排序块数的上界发射，e·BM ≥ num_valid 的 CTA 直接退出；loc_ids[token, slot] = 该路由排序后的行号（< 0 表示没有这条
#   路由，求和时跳过；同一 token 重复选同一 expert 时每条路由都保留、各占一行，各档都一样）。
#   topk_ids 里的 −1 是被屏蔽的路由（ATOM 的 padding 行）：stream_prep 不放它（loc = −1），decode 各 kernel 见各节。
# w1 / w2：fp4 权重码，w1_delta / w2_delta：delta 字节；w1_scale / w2_scale [E, 通道]：通道因子 2^(cmax − 132)，收尾才乘。
# plan [M·TOPK, 4]（H5120 decode 按 expert 去重 Gate/Up 的计划）：同一 expert 的路由按路由号每 2 条一组；
#   plan[r] = [条数, r, 同 expert 的下一条路由, —]，条数只在组首非 0；组首的 CTA 算全组，只读前「条数」个组员。
# —— Gluon 的真实操作（gl = triton.experimental.gluon.language，cdna3 = gl.amd.cdna3）——
# r = cdna3.buffer_load(t[下标])   global → VGPR；结果到第一次使用才等待，循环里先发后面几步的加载再算这一步就是预取
#                                  （decode_a8w4.py 读激活行用普通 global load，不查越界：越过行尾的 lane 钳到最后一片或不发；
#                                  decode_dedup_a8w4.py 与 stream_a8w4.py 用 raw buffer，越界偏移（_DROP）读到 0、写被丢弃）
# cdna3.buffer_store(v, t[下标])   VGPR → global；偏移越界（如填充行）的写被硬件丢弃
# L = gl.allocate_shared_memory(类型, [槽数, …], 布局)；L.index(i).store(r) / .load(布局)：VGPR ↔ LDS
# gl.barrier()                     CTA 内同步：之前写进 LDS 的数据对所有 wave 可见，之前读完的槽此后可以覆盖
# acc = cdna3.mfma(a, b, acc)      fp8 MFMA 16x16x32、f32 累加：acc[行, 列] += a[行, K]·b[K, 列]
# —— 伪操作 ——
# wave_id() / lane_id()：本 wave / lane 的编号；uniform(v)：readfirstlane，把 wave 内相同的值变成标量，供整 wave 分支
# wait_vmem()：等此前发出的全部 global 加载到齐（s_waitcnt vmcnt(0)）
# sched_barrier()：调度区边界（编译器不把指令挪过它）；interleave(MFMA, …)：区内 sched_group_barrier 排出的发射次序（每条 MFMA 后
#   跟几条读 / DS 写 / VALU）；s_setprio(n)：wave 的发射优先级（计算段 3、其余 0）
# stage_end()：乒乓一个 phase 的收口（sched_barrier + s_barrier + sched_barrier）；wait_lds()：等本 wave 此前的 LDS 读写完成（lgkmcnt(0)）
# decode(wr, …)：寄存器里的 fp4 码 + delta 字节 → fp8 操作数（v_perm 查表）；rcp(v)：硬件近似倒数
# to_fp8(v)：RNE 转 fp8，-0 存成 +0；xcd_work(L)：XCD 分块 1-D grid 的工作编号（见 Gate/Up 一节）
# wave_max(v)：wave 内求 max（4 步 DPP + 4 次 readlane）；tree_sum(v, axis=0)：顺序固定的树形求和（前 ⌈n/2⌉ 项与其余各自递归相加）
# atomic_add(t[下标], v)：global 原子加（agent 范围、不取回；bf16 时每 lane 两个相邻元素一条 bf16x2 指令），和的顺序不定；
#   LDS 上的 atomic_add 返回旧值（stream_prep 的计数与放置）
# thread_id()：CTA 内的线程号；exclusive_cumsum(v)：不含自身的前缀和（stream_prep 的扫描）
# valid_subblocks(ids, e, num_valid, M)：排序块 e 里首行是真实行（token < M）的 16 行子块数（有效行在块首，所以是前缀）
# ballot(p)：本 wave 各 lane 的谓词拼成 64 位掩码；popcount / 最低置位用来数同 expert 的路由（去重计划）
# —— 语义 ——
# silu(g) = g · rcp(1 + exp2(−g·log2e))；swiglu(g, u) = silu(g)·u，g、u 已乘完通道因子与激活 scale；
#   SwiGLU 截断 L > 0（编译期常量，kernel 名加 _swiglu）时先 g = min(g, L)、u = clamp(u, −L, L)；L = 0 时不发指令
# 屏蔽路由（id −1）：任何 kernel 都不读它的权重、不把它计入 out（路由权重是什么都一样），整行屏蔽的 token 得 bf16 +0
# row_scale(amax) = amax / 240（IEEE 除法），结果为 0 时取 1；quant_row(v) → (q, s)：s = row_scale(max|v|)，q = to_fp8(v / s)
#   行量化都按 quant_row 逐位一致：row_quant_fp8 是通用版（链上只量化 f32 的 mid；bf16 输入只作测试参考），row_quant_decode
#   是 decode 档用的版本，去重的 row_quant_plan 与 stream_prep（流式与 prefill）在同一次 launch 里顺带量化 x，流式 Gate/Up
#   可在收尾直接量化 mid
# quant_fast(v, s, k)：r = RN(1/s) 每行一次，q = RN(v·r) 后做 k 次 FMA 修正 q += (v − q·s)·r，再 clamp、to_fp8；decode 档的行量化
#   与 stream_prep 都用（bf16 的 x 一次修正：逐路由与混合 Gate/Up 的核内量化、row_quant_decode(x)、row_quant_plan、
#   stream_prep；f32 的 mid 两次：核内量化的 Down、row_quant_decode(mid)），fast_ok(amax)（amax ∈ [2^-60, 2^127) 或为 0）时
#   与 quant_row 的字节逐位相同，否则退回逐值除法
# route_sum（stream_a8w4.py，prefill 的末步）：out[t, :] = Σ_slot routes[loc_ids[t, slot], :]
#   （f32 按槽顺序相加后转 bf16，不读 loc < 0 或 ≥ 行数的槽；每行按 64 位基址取，可超 4 GiB；同底座 sorted_sum 的序与舍入）
# 调用顺序（host 见 ../../../moe_a8w4.py；给了 tile 参数时一律 prefill）：
#   decode（不排序、无 route_sum；H ≤ 4096 或 5120，decode kernel 放得下）：H < 4096 时 Gate/Up 的 WG 数 M·TOPK·I/16 <
#     DECODE_MAX_WGS = 2560（Qwen TP2 到 M11、TP4 到 M19），H5120 时 M ≤ DECODE_WIDE_MAX_M = 10，其余 H ≥ 4096 时 M ≤ DECODE_MAX_M = 7：
#     逐路由（H5120 只到 M = 7）：
#       [row_quant_decode(x)：M·TOPK·I/16 ≥ 2560，只有 H ≥ 4096 到得了] → gateup_decode → [row_quant_decode(mid)：H < 4096 或
#       H5120 时 M ≥ 4（核内量化版放不下时任何 M）、w2 加一个 expert ≤ 4 GiB、槽对版放得下] → down_decode(_pq) → out
#       （两种 Down 都放不下时该形状走流式档）
#     只去重 Gate/Up（H5120、8 ≤ M ≤ 10、w2 加一个 expert ≤ 4 GiB；Down 不去重，逐 token 直接写 out）：
#       row_quant_plan(x；写计划) → gateup_decode_dd → row_quant_decode(mid) → down_decode_pq
#   流式（decode 档之外且 M·TOPK ≤ R·E 或 I > 1024；R = 44，H ≥ 4096 为 256，H5120 且 M·TOPK ≥ 4096 为 24（I < 512 为 48），
#     H2560–4095 且排序块 64 尾部量化为 56；I ≥ 512 时至多 44（块 64 的 Down tile 放不进 LDS、即 I > 960 时至多 28）；
#     排序块：每 expert 平均 ≤ 12 行为 16，≤ 28 行为 32，其余 64）：
#     stream_prep(排序 + 量化 x + 清零 out；折叠 shared 时不清零) → gateup_stream（尾部量化，或另跑 row_quant_fp8(mid)；
#     每 expert 平均行数 ≥ 排序块时权重缓存读）
#     → down_stream（原子加进 out）→ out
#   prefill（其余；任意 M 与 H）：stream_prep(排序 + 量化 x + loc_ids、不清零 out)
#     → gateup_prefill → row_quant_fp8(mid) → down_prefill（再写一遍有效路由的 loc_ids）→ route_sum → out；
#     H5120 且 M·TOPK ≥ 16384 时两个 GEMM 按 XCD 分块（XCD_CHUNK）；I > 512 且估计 WG > 80 时 down_prefill 的激活分两段（TWO_PASS）；
#     routes 的字节 M·TOPK·H·2 ≥ DOWN_NT_MIN_BYTES（768 MiB）时 down_prefill 用 nt 写 routes（OUT_AUX 2，见 Down prefill 一节）；
#     tile (64, 128, 128) 且 2560 ≤ H < 4096、M·TOPK ≥ 65536，或 4096 ≤ H < 5120、I ≥ 512、M·TOPK ≥ 262144，或 H ≥ 5120、E ≥ 256、
#     M·TOPK ≥ 98304 时 gateup_prefill 换成持久化乒乓 gateup_prefill_pt（launch 名不变；见 Gate/Up prefill 一节）
#   入口：给了 tile 参数（prefill 档，只有它建 down_prefill）且 BM·I > 64 KiB（BM64 即 I > 1024）时，任何 kernel 启动前报错（不给时
#     这类形状在 decode 档之外一律走流式）；output 不在 4 B
#     边界上（从奇数个元素起的视图；BF16x2 原子按 4 B 对加）时整次调用写对齐的临时缓冲，最后一次拷进 output（output_copy）
#   带 shared expert（expert E 在路由最后一列，见 moe_a8w4.py 的 _moe_shared）只有两种走法：
#     混合：M ≤ 10、M·routed topk·I ≤ DECODE_SHARED_MIXED_MAX_WORK（10368）、routed 列在 decode 档且 TOPK ≤ 16（含 shared 列）时
#       gateup_decode → down_decode 的 SHARED 形态（shared 作末路，不另 launch、不相加；整层 DS TP4 到 M3、TP8 到 M5、MTP TP4 到 M6、
#       MTP TP8 到 M10）；
#     折叠：其余全部（shared 折叠一节）。routed 档照常（decode 档一律用槽对 Down，槽对 Down 不可用时改流式档），各档 kernel 以
#       TOPK+1 列的路由编译、跳过末列；x 量化之后 preshuffle GEMM(gate / up；按输入 ≤ 200 MiB 均分块) → shared_mid →
#       shared Down（每块 M ≥ 769（I ≤ 384）/ 8192 行用本目录的 a8w4_shared_down，I576 的 1024–8191 行用它的 8 wave、
#       4 wave 10 对与 4 wave 4 对瓦片中估计时间最短的（按时间折算占满 ≥ 5/8 时），否则 preshuffle GEMM；I576 从 8192 行起每 CU ≥ 2 个、
#       I ≤ 384 每 CU ≥ 8 个 256 × 1024 的 tile 且整轮 ≥ 7/8 时改用持久化乒乓 a8w4_shared_down_pp）写 out（未 16 B
#       对齐时写临时缓冲再拷进 out）或 prefill 的 routes 末尾 M 行（decode 与流式档在 side stream 上、routed Gate/Up 之后
#       发出；prefill 档在当前流上串行），最后一次规约前 join
```

## 逐 kernel 的 roofline 口径（[moe_a8w4.py](../../../moe_a8w4.py) 的 `KernelLaunch`）
在 `moe_a8w4.recording_launches()` 里（默认关闭）调用时，发射的每个 device kernel 在 host 侧登记一条 `KernelLaunch`
（`moe_a8w4.last_launches`，与 `last_path` 并列；每次调用都清空它，只有开关内的调用写入）：名字、stream、最少字节的三项与有用
运算量；不读 GPU 数据、不同步（graph 捕获时照样登记）。关闭时发射点只多一次 `if _recording` 判断，不求字节与运算量（eager
调用的 host 时间不变）；打开时每个 kernel 多约 4–9 µs host 时间。kernel 改名 / 合并时随代码改登记与本节，bench 不用改。
外部 kernel 也逐个登记：preshuffle GEMM（按行分块时每块一条，`<名>/chunk<i>`）、未对齐输出的
拷贝（`shared_fold_copy`）、路由张量的转换拷贝（`routing_copy/*`）；fork / join / mixed 标记与 `DEBUG_CHECKS` 的 host 检查不登记。

**字节** = 唯一 routed expert 数 × 每 expert 字节 + shared 字节 + 固定字节（唯一 expert 数由调用方在 host 上从路由列数出）。
按 kernel 接口的必需流量，每个不同字节算一次，不扣 cache 命中：权重、delta、通道因子按存储格式（含 I 补零）；激活、中间量、
输出按存储 dtype（x bf16、xq fp8 + xs f32、mid f32、mq fp8 + ms f32、routes bf16、out bf16）；先读后写的 out 算读 + 写，
原子加算一次写；排序元数据取最少（每条路由的 sorted id、sorted weight 各 4 B，num_valid 8 B，每个 expert 一个块的 expert 号
4 B，不计填充行）。**运算量**只算 GEMM 的有用部分 2·行数·N·K：routed 的行数为 M·topk，含屏蔽的路由（host 不读 ids），
shared 为 M；MXFP4 按解码后的 FP8 MFMA 算；N、K 用 I_pad，shared 用它自己的 I_pad，Down 的 K 补到 128 的部分不算；不计排序块
与 MFMA 列的填充；其余 kernel 为 0。一次调用合计 6·M·H·(topk·I_pad + I_s)（I_s 为 shared 的 I_pad，无 shared 时为 0）。
两种 shared I 口径：登记用 I_pad（TP8 为 320），bench 整层例的 MF_METRIC flops 仍用 shared 的原始 I（TP8 为 288），所以 TP8
层例的登记合计比 MF_METRIC 的 flops 多 6·M·H·32。

记号：R = M·topk 条 routed 路由，C 为路由张量列数（带 shared 时 topk+1），W1 / W2 = 一个 expert 的 w1 / w2 及其 delta、通道因子，
S1 / S2 = shared_w1 / shared_w2 及其行 scale，B = 4 B（块的 expert 号）。每个家族：每 expert 字节；shared 字节；固定字节；运算量。
- Gate/Up（decode、去重、流式、prefill）：W1（流式、prefill 加 B）；0；读 x 2MH 或 xq MH + xs 4M、ids 4R（去重加 plan 16R，
  流式与 prefill 换成 sorted id 4R + num_valid 8），写 mid 4RI 或尾部量化的 mq RI + ms 4R；4·R·I·H。
- Down（decode、流式、prefill）：W2（流式、prefill 加 B）；0；读 mq + ms 或 mid 4RI、ids 与 weights 各 4R（流式与 prefill 为
  sorted 8R + 8），写 out 2MH（SHARED 版先读后写，计 2 份）或 routes 2RH（prefill Down 另写 loc 4R）；2·R·H·I。
- 混合 Gate/Up / Down：W1 / W2；S1 / S2；x 2MH + ids 4MC + 写 mid 4MCI / 读 mid、ids、weights + 写 out；routed 部分 +
  4·M·I_s·H / 2·M·H·I_s。
- 行量化（decode、prefill、计划）：0；0；输入 + q + scale，计划版加 ids 4R、plan 16R；0。
- 流式 prep：B；0；读 ids、weights 8R 与 x 2MH，写 sorted 8R + 8、loc 4MC、xq + xs，清零时加 out 2MH；0。
- route_sum：0；0；loc 4MC + 它指向的 routes 2MCH（含 shared 行）+ out 2MH；0。
- shared 折叠（GEMM、shared_mid、GEMM）：0；S1 / 0 / S2；xq + xs + gate_up、gate_up + mq + ms + 12M（+ loc 4M）、mq + ms + out；
  2·M·2I_s·H / 0 / 2·M·H·I_s。GEMM 分块时（Gate/Up 按字节、Down 过 65536 行）每块一条：S1 / S2 只记在第一块（一次调用每个字节只计一次），固定字节与运算量按块的行数分。
- 小 kernel（routing_copy、shared_fold_copy）：0；0；读 + 写；0。

bench 计时的调用都不登记：计时之后在开关内再调一次 a8w4 取登记（`_recorded_launches`；kernel 只取决于形状、选项与模块常量，
与计时的调用相同）。`_kernel_us` 把它与 run_perftest 那一遍的 profiler 事件对齐：每个 stream 的事件按 profile 的顺序
（对不上再按开始时间），登记的 main / side / aux 各取一个 stream，每次调用的条数相同、kernel 名序列与多数调用相同才算对上；
几种取法都对得上时，最后结束的 stream 为 main（调用在末个 kernel 之前 join 侧流）。profiler 停止时丢了末尾几次调用的记录、
或个别调用的记录错位时，这些调用不用（`INFO kernel_map ... dropped_calls`），能用的不到一半就打印 `mismatch`；时间取能用的
调用去掉首次（多于 30 次时再去掉总时间的 IQR 离群）后的均值。bound：运算量 / 字节 < 112.5（450 TF ÷ 4 TB/s）为 mem。

### 本机校准（MI308X，PTL Enabled、VECTOR,F8；诊断：HIP / FlyDSL 微基准与 ATT 的时钟计数，3 轮中位）
| 项 | 本机值 | 在分解里的用法 |
|---|---|---|
| HBM 冷读（每次换缓冲，16 B nontemporal 读） | ≥ 1 GiB 3.83–3.88 TB/s（线的 96–97%）；256 MiB–1 GiB 3.9 / 4.3–4.5 双峰 | 「包络」= 同字节最快冷读时长（含 T0）：1 / 4 / 16 / 64 MiB 为 2.56 / 3.20 / 6.04 / 16.5 µs |
| 读写混合（拷贝，按读 + 写计） | ≥ 1 GiB 2.84 TB/s、64–256 MiB 3.0–3.1：写比读贵 κ ≈ 1.7 | 读写包络 BW_mix = BW_读·(R+W)/(R+1.7W) |
| FP8 MFMA | 持续（> 0.5 s）451 TF（纯 MFMA）/ 447 TF（GEMM 8192³）；短时（< 0.2 s）577 / 495 TF | PTL 约 1 s 一周期在 578 与 410 TF 间摆：450 TF 即持续上限 |
| 核心时钟（持续负载下） | eager 连发 1.84–1.85 GHz；graph 连续重放 1.57–1.65；流式 Down 单独循环 1.58–1.65、跟在 Gate/Up 后 1.39–1.57 | VALU / 延迟受限的 kernel 每 wave 周期数不变、时长随时钟变；ATT 的周期按采集时钟换算 |
| MALL | 256 MB | 一个 kernel 的工作集超过它（shared GEMM 65536 行块的 A 335 MB）时主循环 448 → 363 TF（TP4；TP8 422 → 356） |
| 单 kernel 固定开销 T0 | 2.3–2.5 µs（eager profiler 时长；1–2 MiB 的冷读 2.6–3.2 µs） | 每个 kernel 的下限：搬 B 字节的 kernel 最多到线的 B/(B + T0·4 TB/s) |
| graph 发射 | 空 kernel 1.8 µs（1 WG），连续重放后 2.8 / 3.1 µs（80 / 1280 WG）；spin kernel 之间空隙 0.78 µs | 真实 kernel 的 graph 槽 ≈ 它的 eager 时长（见末节） |
| 侧流 fork/join（graph） | 两条流各一个极短 kernel 时 11–12 µs/次；层内侧流不发 kernel ≈ 0，只发一个约 3 µs 的 kernel 0.4–4.8 µs | 只在两边都有 kernel 时付（见末节） |
| profiler 的扰动 | graph 重放里 < 4.4 µs 的 kernel 被拉长到 4.2–5.6 µs、空隙记 0 | 小 kernel 与空隙用 eager profiler（bench 口径）或无 profiler 的 graph 墙钟差 |

### 分解方法
- 官方数字 = 最终代码（M12 / M14 复核）bench 逐 kernel 中位数：同卡交替复核的 B 臂 4 次，逐 (case, launch) 取中位（eager `run_perftest`：每次调用轮换
  32 GiB 深拷贝，L2 / MALL 冷；整层墙钟是 CUDA graph 重放）；prefill 档的 routed kernel 用 M14 复核，其余（含 shared 链）用 M12 复核（kernel 相同；routed 主 kernel 两次复核逐 kernel 中位差 ≤ 1%，
  流式 prep / 行量化 1.2% / 2.5%）。
  分解实验是诊断，用同一 kernel 与同一协议（或注明），只用来拆分，合计再对官方核对（≤ 10% 算对上，超出的逐例写原因）。
- lab（与 bench 同协议的计时脚本）不设 `torch.set_default_device("cuda")`：设了会拉长每次调用的 host 时间、调用之间 GPU 空闲更久，每次调用的第一个
  kernel（Gate/Up）慢 10–20%，紧跟的 Down 不受影响；不设时 decode 94 个主 kernel 的 lab / 官方 = 0.93–1.08。
- 回归（sweep）：合成形状扫 K 或 N（专家循环平移，权重恒冷），T = T0 + n·t_step；每步字节或运算 ÷ t_step = 主循环自身的 TB/s / TFLOPS；
  台阶形的 N 扫描给每 CU 吞吐与尾效应。每次读 0.3–1.2 GB 的流式 Gate/Up 正处在带宽随字节量变化的区间（扫到 1.6 GB 截距为负），截距不可辨，改用消融。
- 消融：kernel 副本加编译期开关——主循环 0 步、去行量化、去 FP4 解码（权重直接当 MFMA 操作数，delta 照常装载）、MFMA 换成 VALU、去激活装载、
  去收尾写回、同几何的空 kernel——逐级加回（decode，各项之和 = lab 实测）或取单项 Δ（流式，配对测，加「余量」使之相加）。两处写法决定结果：
  去行量化要同时让 `_fast_div_ok` 恒真（只把 abs-max 换成逐 lane 值会让它在 wave 内发散、两条量化路径都跑，反而更慢）；去激活装载时各子块的
  B 要取不同的常数（取同一个会让编译器合并相同的 MFMA 链，Δ 里混进被删的 MFMA）。消融会改寄存器分配与占用：
  prefill 的 Gate/Up / Down 只拿它作上界与方向核对（分解以 ATT 锚定），prep 用只量化 / 只排序两个 grid 消融直接拆分。
- ATT（rocprofv3 线程跟踪，单 CU，不采 PMC）：每 wave 的序言 / 主循环 / 收尾、MFMA 忙比例、停顿归因、驻留与尾段；运行时钟取 realtime 计数对
  （gfx 时钟对 100 MHz）。权重要冷：每次调用前排队读一个 512 MiB 的缓冲（只读、不同步，MALL 里只留干净行），窗口 + 空 kernel 对官方
  0.89–1.07（decode 9 例中 7 例；全部 0.79–1.21，只作结构证据）；调用间同步、权重留在 MALL 的热读在 M ≥ 4 只有官方的 0.79–0.92，写入式冲刷留下脏行、窗口长 1.3–2.4 倍，都不用。
  prefill 的 ATT 在每次调用后同步，PTL 预算回升，小 M 的 ATT 时钟高于计时：取时钟最接近计时的一次，并以它锚定：实测 = 有用 MFMA@450 TF
  + 补零 + 时钟修正 + MFMA 空闲（访存 / VALU / barrier / LDS / 其他）+ PTL 时钟项（小 M Down）+ 尾 / 不均。
- 时钟对照：同一调用连发（同 bench）与每次调用后停 20 ms 各测一遍，差值是 PTL 在持续负载下降频的量（prefill：Gate/Up 0–11%（M98304 ≈ 0）、
  Down M ≤ 8192 0–14%、M ≥ 16384 ±2%），归入“PTL 下 FP8 持续 450 TF”这条硬上限；graph 重放与链内的时钟见校准表，同一 kernel 每 wave 的周期数不变。
- spacer：两个 kernel 之间插一个 spin kernel，看后一个变快多少——紧跟 Gate/Up 的 Down 被多记 0.25–0.40 µs、紧跟大 Gate/Up（≥ 864 WG）的行量化
  多记 0.6–1.5 µs，是前一个 kernel 收尾的记账。
- ISA 与编译元数据：VGPR / LDS → 每 SIMD 的 wave 数；主循环每步的 MFMA / VALU / VMEM 条数 → 发射上限。
- 链路：graph 消融（跳过某 kernel、侧流只留一个 kernel / 不发 kernel、侧流改串行）的无 profiler 墙钟差，与 graph 时间线（profiler，只看长 kernel 的起止）（末节）。
- 跨 case 模型：每个家族一组参数（如 T = c0 + c1·WG/80 + c2·字节/80、T = a + W_pad/R）拟合全部 bench case，对官方逐例核对；kernel 没改的家族
  直接用冻结基线时拟合的参数核对，≤ 10% 即「模型未变」。
- 可达上限两级：① 单 kernel（保持 kernel 边界与块结构）= max(包络(最少字节), T0 + 有用运算 / 450 TF) 再加不可消除的依赖或发射上限：decode 加
  0.8 µs（ids 读出后才知权重地址），流式取 T0 + 字节·r / 4 TB/s（r = 每个被选 expert 的排序块数期望；prep 另加 2 µs 排序段），prefill 的运算
  按含补零的 W_pad 计、Down 按 VALU 发射上限封顶（各节写明）；
  ② 链路 = 合并 / 融合后（少 launch、少中间量）整条链的上限，只靠少 kernel 才能拿到的归这一级（末节）。
- 已知的系统偏差：
  - 双流时 eager profile 的侧流 kernel 时长含与 routed 的竞争（shared GEMM 侧流官方 348.5 µs、隔离 10.1），侧流 kernel 按隔离值与整层 graph 消融
    核对；同时主流的小 kernel 在 M ≤ 256 偏快 20–37%，整层以 graph 墙钟为准；
  - 层内 kernel 比隔离慢 1–25%（M2048–8192 +5–25%、M ≥ 16384 +1–9%）：前面 routed 的计算留下的功耗态与脏数据回写（链前加约 1 ms 的 GEMM
    与 256 MiB 写复现 MTP 的 ±4%，DS 的 routed 更重、再深 2–9%）；
  - HBM 有两个带宽态（约 50 ms 切换），访存 kernel 单次 ±6%；2–4 µs 的行量化双峰（≈ 2.4 / 3.9 µs）是前一个 kernel 的收尾记账（spacer），不是它本身。

## A8W4 Gate/Up prefill（[gemm1_a8w4.py](gemm1_a8w4.py#L1927)）
按排序块算 mid[token, slot, :] = swiglu(x·w1_gate, x·w1_up)，f32 写出；结构同底座 `gemm1.py` 的 prefill_1x4，权重换成 mxfp4。
路由多时分派换成输出逐位相同的持久化 8 wave 双组乒乓（本节「持久化 8 wave 双组乒乓」小节）。
多卡层的 TP2 token 分块另编 `CHUNKED`：排序块号从块的描述行取（[chunk_block](common_a8w4.py#L158)），见多卡文档的 token 分块节。
持久化版也收 `CHUNKED`（[规则 PT11](gemm1_a8w4.py#L123)：序言查 item 0、1 的块，每项提前两项多一次元数据读，不加等待）。

**Gluon 风格**
```python
# grid = (2·I/BN, 排序块数；M·TOPK ≤ E 时取 M·TOPK)，256 线程；默认 BM=64、BN=128，TILE_K = 128（M > 2048）或 256
#   （BN128·TK128 时固定每 SIMD 4 wave）；XCD_CHUNK > 0 时改用 1-D grid
# 放置：x 按 token gather，global → VGPR 暂存（A_AHEAD 份）→ LDS 双缓冲 A[2]，4 个 wave 共读；权重 global → 本 wave
#       的 VGPR 两槽，不经 LDS；累加器一直在 VGPR。预取距离：权重 2 个 tile，x 在 H ≤ 2560 时 2 个 tile
#       （A_AHEAD = 2），否则 1 个
@gluon.jit
def a8w4_gateup_prefill(xq, xs, w1, w1_delta, w1_scale, sorted_ids, sorted_expert_ids, num_valid, mid):
    n_blk, e = gl.program_id(0), gl.program_id(1)    # n_blk：BN/2 个 gate 通道及同号 up 通道；e：排序块
    if XCD_CHUNK > 0: w = xcd_work(gl.program_id(0)); n_blk, e = w % (2 * I // BN), w // (2 * I // BN)
    if e * BM >= num_valid: return
    ids = sorted_ids[e * BM + gl.arange(0, BM)]      # 经 LDS 分给各线程；取完后 barrier，这块 LDS 让给 A[0]
    TILE_M = 有效行数向上取到 16 的倍数             # BM64；其他 BM 为 BM/2 或 BM（有效行在块首，各一份特化）
    token, slot, expert = ids[:TILE_M] & 0xFFFFFF, ids[:TILE_M] >> 24, sorted_expert_ids[e]
    ch = n_blk * (BN // 2) + 16 * wave_id() + gl.arange(0, 16)   # 本 wave 的 16 个 gate 通道；up 用同号的 I + ch
    A = gl.allocate_shared_memory(fp8, [2, BM, TILE_K], …)
    NT = H // TILE_K
    xr = [cdna3.buffer_load(xq[token, tile(0)]), None]   # gather：每线程 TILE_M·TILE_K/4096 条 16 B
    wr = [cdna3.buffer_load(w1[expert, wrow, tile(0)]), None]   # 每 lane 16 B = 相邻两行各 8 B，连同 delta
    wait_vmem()                                      # x(0)、W(0) 到齐；之后发的 W(1)、x(1) 不等
    wr[1] = cdna3.buffer_load(w1[expert, wrow, tile(1)])
    A.index(0).store(xr[0])
    if A_AHEAD == 2: xr[1] = cdna3.buffer_load(xq[token, tile(1)])
    wd = decode(wr[0], 块 0); gl.barrier()
    ce, co = gl.zeros([16, TILE_M], f32), gl.zeros([16, TILE_M], f32)       # 偶数行 / 奇数行（通道 2R、2R+1）
    for t in range(NT):
        if t + A_AHEAD < NT: xr[t % A_AHEAD] = cdna3.buffer_load(xq[token, tile(t + A_AHEAD)])
        for ki in gl.static_range(TILE_K // 64):
            b = A.index(t % 2).load(B 操作数布局)[64 * ki:64 * ki + 64, :]   # 按 K 置换视图读
            if ki > 0: wd = decode(wr[t % 2], 块 ki)
            ce = cdna3.mfma(wd.偶数行, b, ce); co = cdna3.mfma(wd.奇数行, b, co)
        if t + 2 < NT: wr[t % 2] = cdna3.buffer_load(w1[expert, wrow, tile(t + 2)])   # 本 tile 的槽已解码完
        if t + 1 < NT:
            wd = decode(wr[(t + 1) % 2], 块 0)
            A.index((t + 1) % 2).store(xr[(t + 1) % A_AHEAD])
        gl.barrier()                                 # 新槽写完才可读；本槽读完才会被 tile t+2 覆盖
    g, u = exchange(ce, co)                          # lane l 与 l^32 交换（ds_bpermute），每 lane 得 4 个相邻通道
    sx = xs[token][None, :]
    v = swiglu(g * w1_scale[expert, ch][:, None] * sx, u * w1_scale[expert, I + ch][:, None] * sx)
    cdna3.buffer_store(v.T, mid[token, slot, ch])    # f32，每 lane 4 个通道一次 16 B；填充行偏移越界被丢弃
```

**任务划分**（默认 BM64、BN128；I 指补零后的值）
| 层级 | 形状 / 数量 | 负责的数据 |
|---|---|---|
| grid | (2I/128, 排序块数) | x：64 gate + 同号 64 up 通道；y：1 个排序块 |
| CTA（256 线程） | 4 个 wave | 本块 TILE_M 个排序行（同一 expert）× 128 通道 × 全部 H |
| wave | 1 个 16 通道块 | gate、up 各 16 通道 × TILE_M 行 |
| lane | g = l/16、i = l%16 | gate（i<8）或 up 块的相邻两行 2(i%8)、+1 在每个 128-K 步里的第 g 个 32-K 组；token i 的累加 |
| K 步 | 128-K 步（两个 64-K 半块） | 每个半块每 wave 4·TILE_M/16 条 MFMA 16x16x32 |

**XCD 分块**（`XCD_CHUNK` = C > 0，[Gate/Up](gemm1_a8w4.py#L1944)、[Down](gemm2_a8w4.py#L295)）：MI308X 把一次 launch 的 WG L 发到 XCD L % 4
（`common_a8w4.XCDS`）；连续 C 个排序块的全部 WG 落在同一 XCD，同块各 N tile 共用激活行、同 expert 的相邻块共用权重。
host 在 H ≥ 5120 且路由 ≥ 16384 时开（Gate/Up C = 1、Down C = 4）；只改哪个 WG 算哪块，结果逐位不变。
K 置换：A 的 LDS 读视图把步内 MFMA 侧的 K 64h + 16g + 8c + v 映射到存储的 32g + 16h + 8c + v，权重按同一置换取址，
所以 lane 组 g 在步内两个半块用同一个 32-K 组：每步只建一次 LUT。

**流水线**（region 表与 4 条流水线规则见 [gemm1_a8w4.py 文件头](gemm1_a8w4.py#L29)，这里只列骨架）
```text
序言  tid < BM：sorted_ids → LDS；barrier；定 TILE_M；发 x(0)、W(0)；等全部到齐；发 W(1)；x(0) → buf 0；发 x(1)（A_AHEAD = 2）；解码 W(0) 第 0 块；barrier
tile k  region 0：发 x(k+A_AHEAD)；读 buf 的第 0、1 块；解码 W(k) 第 1 块；MFMA（偶 / 奇行各一套）
        region i：读第 i+1 块；解码 W(k) 第 i+1 块；MFMA
        last：MFMA；发 W(k+2) 进 tile k 的槽；解码 W(k+1) 第 0 块；暂存的 x(k+1) → buf^1；barrier
收尾  最后 A_AHEAD 个 tile 不发 x，最后一个不写 LDS，倒数第二个不发 W(k+2)
epilogue  ds_bpermute 交换偶 / 奇行累加器 → × 通道因子 × xs → [截断] → SiLU(gate)·up → 16 B buffer store 到 mid
```
关键代码：[排序行号进 LDS](gemm1_a8w4.py#L1982)、[半块分支](gemm1_a8w4.py#L2029)、[K 置换读视图](gemm1_a8w4.py#L483)、
[lane 取址](gemm1_a8w4.py#L542)、[权重加载](gemm1_a8w4.py#L595)、[解码与 LUT 复用](gemm1_a8w4.py#L622)、
[指令排布](gemm1_a8w4.py#L662)、[一拍](gemm1_a8w4.py#L689)、[序言](gemm1_a8w4.py#L739)、[主循环](gemm1_a8w4.py#L751)、
[反量化与截断](gemm1_a8w4.py#L765)、[SiLU 与写出](gemm1_a8w4.py#L327)、[1-D grid](gemm1_a8w4.py#L2075)。

**资源**：LDS 2·BM·TILE_K（BM64 时 TILE_K128 为 16 KiB、TILE_K256 为 32 KiB，排序行号的 1 KiB 与之复用）；VGPR 128（每 SIMD 4 wave，
溢出 2–5 个）。

#### 持久化 8 wave 双组乒乓（`PERSIST=1`，kernel [a8w4_gateup_prefill_pt](gemm1_a8w4.py#L1816)）
同一 GEMM、同样的输出位（每个累加器的 MFMA 次序与收尾运算同上面的 4 wave kernel）：每 CU 一个 512 线程 WG 持久化地走
（排序块，N tile）项，两组 4 wave 各走一条项流、组 1 晚一段，一组的计算段压在另一组的内存段下，上一项的收尾摊进下一项的头 15 步。
只建 BM64 / BN128 / TILE_K 128、K % 512 = 0、K ≥ 2560。分派（[_gateup_persist](../../../moe_a8w4.py#L1097)）：tile (64, 128, 128)、H % 512 = 0，
并且 2560 ≤ H < 4096、路由 ≥ `GATEUP_PERSIST_MIN_ROUTES`（65536），或 4096 ≤ H < 5120、补零后 I ≥ 512、
路由 ≥ `GATEUP_PERSIST_H4096_MIN_ROUTES`（262144，MiMo TP4 从 M32768 起），或 H ≥ 5120、E ≥ `GATEUP_FEW_WAVES_MIN_E`（256）、
路由 ≥ `GATEUP_FEW_WAVES_MIN_ROUTES`（98304）；launch 名不变，XCD 块传 0（PERSIST 自己按 PT_CHUNK 发块）。

**Gluon 风格**
```python
# grid = PT_WGS = CU 数向下取 XCDS 的倍数（MI308X 80，每 CU 1 个 WG，持久化），512 线程 = 2 组 × 4 wave，每 SIMD 2 wave
# 项 = 一个排序块的全部 64 行（填充行照算、写出越界丢弃，没有 TILE_M 特化）× 一个 N tile（64 gate + 同号 64 up 通道）；本 XCD 的项
#   块优先编号（排序块按 PT_CHUNK = 4 个一组轮流发给各 XCD）；组流 q = 2·(wg // XCDS) + 组，取第 q、q + PT_SPX、… 项（PT_SPX = 40）
# 放置：x 按 token gather，global → VGPR 暂存 2 槽 → 本组的 LDS 双缓冲 A[2]（每组 2 × 8 KiB）；权重 global → VGPR 原始 4 槽（delta
#       随偶数 tile）→ 解码成 fp8 两套，不经 LDS；累加器在 VGPR，项结束整体带进下一项（c_prev）。预取距离：A、W 都 2 个 tile，跨项
@gluon.jit
def a8w4_gateup_prefill_pt(xq, xs, w1, w1_delta, w1_scale, sorted_ids, sorted_expert_ids, num_valid, mid):
    wg, g = gl.program_id(0), wave_id() // 4
    items = 本 XCD 的项[2 * (wg // XCDS) + g :: PT_SPX]
    if not items: return                                        # 退出的 wave 不再参加 s_barrier
    A = gl.allocate_shared_memory(fp8, [2, 2, 64, 128], …).index(g)   # 本组的 ping / pong
    NT = H // 128                                                # 每项的 K 步：20 / 32 / 40（K2560 / 4096 / 5120）
    # 序言：项 0 的 ids 与 expert；发 A(0)、W(0)，wait_vmem()；A.index(0).store(xr[0])；读因子；发 A(1)、W(1)；解码 W(0, 0)；stage_end()
    if g == 1: stage_end()                                       # 组 1 晚一段：此后一组在计算段时另一组在内存段
    for it in items:
        c = gl.zeros(…)                                          # 上一项的累加器已作 c_prev 带进来
        for k in range(NT):                                      # 头 H00–H15、体 B0–B3（循环 (NT − 20)/4 次）、尾 T0–T3
            s_setprio(0)                                         # —— 内存段：只发 LDS 读写与 VMEM，不发 VALU ——
            b = A.index(k % 2).load(…)                           # LR A(k)：上一个内存段写入，隔着两个 barrier
            wait_vmem(直到 A(k+1)、W(k+1) 到齐)                    # 只等下一个 tile，其余留在途中（每 CU 约 32 条）
            A.index((k + 1) % 2).store(xr[(k + 1) % 2])          # A(k+1) → LDS：该槽的 A(k−1) 上一个内存段已读完
            xr[k % 2] = cdna3.buffer_load(xq[it.token, tile(k + 2)])               # DMA A(k+2)；K / N 偏移走 SGPR soffset
            wr[(k + 2) % 4] = cdna3.buffer_load(w1[it.expert, it.n, tile(k + 2)])  # DMA W(k+2)；k+2 ≥ NT 即下一项的 tile 0 / 1
            # 头步另发 c_prev 行块 n 的 ds_bpermute（H3n+1）与 store（H3n+5）；元数据读每段 ≤ 2 条（见下表）
            stage_end()                                          # 两组一起换段
            s_setprio(3)                                         # —— 计算段 ——
            wait_lds(只等 LR A(k))                                # A(k+1) 的写可以未完
            c = cdna3.mfma(W(k), b, c)                           # 32 条，按 VALU 条数均匀夹 2–3 条：解码 W(k,1)、W(k+1,0)，头步夹 c_prev 的收尾
            wait_lds(); stage_end()                              # A(k+1) 写完才过 barrier
        c_prev = c
    if g == 0: stage_end()                                       # 对上组 1 错开的那个 barrier
    # 末项收尾：交换 → × 因子 × xs →（截断）→ SiLU(gate)·up → 16 B store（填充行越界丢弃）
```

| 层级 | 形状 / 数量 | 负责的数据 |
|---|---|---|
| grid | PT_WGS = 80（CU 数向下取 XCDS = 4 的倍数） | 每 CU 1 个 WG；WG wg 落在 XCD wg % 4，管组流 2·(wg // 4) 与 +1 |
| CTA（512 线程） | 2 组 × 4 wave | 两条项流；每组自己的 A ping / pong，两组共用 barrier |
| 组 | 1 条项流 | 本 XCD 的第 q、q+40、… 项：排序块 64 行 × 64 gate + 64 up 通道 × 全部 K |
| wave | 组内 wave w | 项的 gate、up 各 16 通道 × 64 行（同 4 wave kernel 的 wave w） |
| lane | 同 4 wave kernel | gate / up 块相邻两行（每 lane 16 B）；收尾后每 lane 4 个通道 |
| K 步 | 128-K，每项 K/128 步 | 内存段 + 计算段，各以 barrier 收口；计算段 32 条 MFMA |

**流水线**（docstring 的 [K step 表](gemm1_a8w4.py#L72) 与 [规则 PT1–PT11](gemm1_a8w4.py#L91)；预取 2 个 tile，vmcnt 由
[_pt_vmcnt](gemm1_a8w4.py#L216) 按每条 VMEM 一个事件推导、各项相同）
| 步 | 内存段（prio 0，不发 VALU） | 计算段（prio 3） |
|---|---|---|
| 每步 k | LR A(k)；等 A(k+1)、W(k+1)；A(k+1) → LDS；发 A(k+2)、W(k+2) | 32 条 MFMA；夹解码 W(k,1)、W(k+1,0)（2–3 VALU / MFMA） |
| 头 H00–H15 | c_prev 行块 n 的 ds_bpermute（H3n+1）、store（H3n+5，在 tile 读之后）；读下一项 ids（H02）、再下一项 expert（H03）、本项 ids（H06）与 x_scale（H09） | c_prev 行块 n 的 send（H3n）、pick 与反量化（H3n+1–2）、SiLU（H3n+2–3）；x_scale 偏移（H08）、下一项 gather 偏移（H12） |
| 体 B0–B3 | 循环 (NT − 20)/4 次（K2560 没有体） | — |
| 尾 T0–T3 | T0 建下一项的描述符与 N 偏移（钉在 SGPR）；T0 / T1 把 ids / x_scale 广播到收尾行；T2 / T3 的 DMA 即下一项 tile 0 / 1；T3 先读本项通道因子 | T0 / T1 算收尾行的 store 偏移 |

序言见上；项衔接：流的最后一项之后，T2 / T3 走 0 字节视图；首项的头步 store 也走 0 字节视图（没有上一项）。MFMA 次序：每个累加器同
4 wave kernel；跨累加器 K2560（没有体）K 半块在外层、其余行在外层（各快约 1%）。关键代码：[项与 XCD 发块](gemm1_a8w4.py#L881)、
[项步进](gemm1_a8w4.py#L889)、[VALU 摊放](gemm1_a8w4.py#L191)、[一步](gemm1_a8w4.py#L1411)、[计算段](gemm1_a8w4.py#L1463)、
[序言](gemm1_a8w4.py#L1505)、[项循环](gemm1_a8w4.py#L1641)、[尾](gemm1_a8w4.py#L1730)、[末项收尾](gemm1_a8w4.py#L1774)、[项数](gemm1_a8w4.py#L1856)。

**命名与不变量**：见 docstring 的 [Naming](gemm1_a8w4.py#L85) 与 Pipeline rules PT1–PT11（内存段无 VALU、预取与 vmcnt、组内 LDS 读写
隔两个 barrier、delta 随偶数 tile、计算段 MFMA 次序与 VALU 摊放、收尾只在计算段、barrier 计数与组错位、元数据每段 ≤ 2 条、
权重 lane 同 4 wave、下一项描述符钉在 T0）。

**资源**：VGPR 191–199、无溢出（每 SIMD 2 wave）；LDS 32 KiB（两组各一对 8 KiB 的 A ping / pong）；每 CU 1 个 WG。
- 实测（同进程隔离，只计 Gate/Up，持久化 ÷ 4 wave，输出逐位同）：tp2 M8192 / 16384 / 32768 0.926 / 0.890 / 0.888，tp4 0.940 / 0.913 / 0.909，
  ds_tp4 M16384 / 32768 0.947 / 0.943，主干 TP8 层 0.949 / 0.940，mimo_tp4 M32768–98304 0.977–0.982（整次 0.983–0.987）；
  bench 4 次中位 14 例 0.879–0.981×（整次调用 0.932–0.986×），DS TP4 层 M98304 365 → 415 TF（92% 线）。ATT（SE0 CU1）SIMD MFMA 忙
  DS TP4 层 M32768 73.2 → 81.6%、tp2 69.1 → 80.2%：项周期 49012 拍（理想 40960），体步每两段 1160–1200 拍（87%），头 16 步每项多约 1560 拍。
- 不接：tp2 M4096 1.030、ds_tp4 M8192 1.024（每 expert 的残块按整 64 行 tile 算），mimo_tp4 M16384 / 24576 0.997 / 0.987–0.989，
  MTP（E128）0.99–1.02；mimo_tp8（I256）M24576–49152 0.977–0.983 但 M65536 1.01–1.04、M98304 1.09（单调门槛会让大 M 变慢）。
- 未采用：收尾 VALU 放内存段（DS 0.966 → 0.985、tp2 0.930 → 0.961，与另一组的 MFMA 争发射）；srcC 保活消 nop（慢 4–5%）；AGPR 累加器、
  IGLP 精确求解、每步钉 SGPR（无效）；免交换的权重 lane 排布（慢 5%）；预取 3 个 tile（慢 0.5%）；BN256（约 330 VGPR，I320 / 192 / 576
  补零 20% / 33% / 11%）、BM128（约 300 VGPR、LDS 64 KiB、要同 expert 两块）。
- 余量：寄存器分配让约一半 MFMA 换 dst、VALU 复用刚读完的 srcC → WAR s_nop（稳态每计算段约 50 拍，约 4%，FlyDSL 层无抓手）；
  K2560 每步的 soffset 被 LLVM 提到 H00（约 45 条 SALU）。

**roofline 与分解**（占线与实测/① 为现代码 bench 4 次中位，含持久化 14 例；分解表与下面的诊断是 4 wave kernel 的：ATT 锚定 20 次捕获、ISA、连发 / 停顿对照）
- compute bound（W_pad = 每块有效行向上取 16 后实算的 MFMA 量）；40 例 221–415 TF（49–92% 线，中位 78%），实测/① 1.08–1.66（中位 1.24），
  到线 0、≤ 1.10×① 1；最好 ds_layer_tp4 M98304（持久化，92%）。① = W_pad/450 TF + 2.4 µs；② 计算不变，写 FP8 mid 后行量化与 f32 mid 往返消失（末节）。
- 分解（ATT 锚定，µs，各项合计 = 官方；「ATT 推算」= 被跟踪 CU 的 MFMA 忙比推出的时长，对官方的误差是独立核对）：

| case | 官方 | ① | 有用 MFMA@450 | 补零 | 时钟修正（ATT GHz） | MFMA 空闲：访存 / VALU / barrier / LDS / 其他 | 尾 / 不均 | ATT 推算 | 主循环 |
|---|---|---|---|---|---|---|---|---|---|
| mimo_tp4 M32768 | 5507 | 4927 | 4887 | 38 | −851（1.66） | 444 / 255 / 129 / 229 / 102 | 274 | −5.0% | 424 TF |
| tp2 M32768 | 3597 | 2656 | 2625 | 29 | −345（1.58） | 280 / 387 / 132 / 171 / 95 | 223 | −6.2% | 354 TF |
| DS TP4 M4096 | 1055 | 727 | 644 | 81 | −89（1.57） | 158 / 90 / 38 / 50 / 28 | 56 | −5.3% | 327 TF |
| mimo_tp4 M2048 | 486 | 342 | 305 | 34 | −80（1.80） | 138 / 37 / 24 / 24 / 17 | −14 | +2.9% | 306 TF |

- 主循环：MFMA 忙 68–78%（大 M）/ 47–64%（M ≤ 4096，随捕获时钟），自身 306–424 TF；空闲以访存与 LDS + barrier 为主（大 M 各 26–38% / 28–31%；
  LDS 是 A 乒乓的 ds_write 33–35 拍，barrier 每 128-K 一次；tp2 M32768 是 VALU 最大）。时钟修正为负：MFMA 不满时 PTL 给的时钟高于 450 TF 对应的 1.37 GHz，空闲去掉它也跟着消失。
- 占用 / 次级：VGPR 128（溢出 2–5 个）→ 4 wave/SIMD；每 64-K 步 VALU 147–149 拍藏在 MFMA 256 拍下；末段驻留不到稳态一半 1–17 µs；
  补零效率 M ≥ 8192 0.94–1.00、M2048–4096 0.82–0.94；停顿比连发快 0–11%（PTL）。
- 核对：ATT 推算 4/4 在 −6.2…+2.9%（大 M 的 +5–6% 是末段驻留低与 XCD 间不均，计时隐含时钟 1.48–1.58 GHz 低于 ATT 的 1.57–1.66）；
  T = 54.7 + max(W_pad/R_形状, B_w/2.12 TB/s)（R 330–418 TF）34/34 ≤ 10%；其余形状 kernel 未变，冻结时的参数残差 −10.2…+6.4%。
- 剩余差距（40 例 Σ(实测 − ①) 14.2 ms：4 wave 的 26 例 6.6 ms，空闲以访存、LDS + barrier、VALU 为主；持久化的 14 例 7.6 ms，见上一小节的余量）：
  4 wave 例可试激活走 direct-to-LDS 省 VGPR 暂存与 ds_write、TILE_K 256（barrier 减半），把握中低。

## A8W4 Down prefill（[gemm2_a8w4.py](gemm2_a8w4.py#L255)）
按排序块算 routes[排序行, :] = (mq 行 · w2ᵀ) × 通道因子 × ms × 路由权重，bf16 写出给 `route_sum`；结构同底座 `gemm2.py` 的默认 prefill Down，
计算段的分步、交织与优先级照 `gemm2_8x1`（`priority`、`schedule_pack`）。
loc 的列数是 LOC_TOPK（默认 TOPK；折叠 shared expert 时多一列，见「shared expert 折叠」一节，本 kernel 不写那一列）。
多卡层 prefill Down_tp 的计算 WG 是本 kernel 的 `TP=`（DownTP）/ `CHUNKED=` 编译变体（`a8w4_down_prefill_tp`；`TP=None` 时 kernel 不变），
钩子（roles、CHUNKED、PRO / PG / LAS、CW、RTA / XS、ROUTE_AUX、finish）见[多卡文档](../../mega_moe_tp_gfx942/kernels.md)「Down_tp 的 prefill 计算体」节。

**Gluon 风格**
```python
# grid = (NSPLIT, 排序块数)，256 线程；NSPLIT = 1 / 2 / 4 个 WG 分 H（各自重新 gather 本块激活）；一律关 packed FP32
# 放置：mq 的 BM 行按路由 gather，global → VGPR → LDS，再整块（bm × I）读回 VGPR 常驻到结束，之后同一块 LDS 改作输出双缓冲
#       C[2]。TWO_PASS（I > 512 且 BM·I > 32 KiB）分两段 gather 同一块 LDS（I576：5 + 4 块）。权重按 64 列块
#       global → VGPR（两个槽轮换），预取距离 1 块：下一块的 13 条读（I576）按 LOAD_ORDER 摊进本块的各 64-K 步；
#       结果经 C 转成按行连续，再 16 B 合并写出（routes 的 store 带缓存位 OUT_AUX：0 默认，2 = nt；loc 不带）。
#       K ≥ 512（LATE）时块 n−1 的收尾摊进块 n 的各步
@gluon.jit
def a8w4_down_prefill(mq, ms, w2, w2_delta, w2_scale, sorted_ids, sorted_weights, sorted_expert_ids, num_valid,
                      routes, loc):
    part, e = gl.program_id(0), gl.program_id(1)    # 一个排序块 × 第 part 段 H/NSPLIT 列
    if XCD_CHUNK > 0: w = xcd_work(gl.program_id(0)); part, e = w % NSPLIT, w // NSPLIT
    if e * BM >= num_valid: return
    ids = sorted_ids[e * BM + gl.arange(0, BM)]
    route = (ids & 0xFFFFFF) * TOPK + (ids >> 24)
    L.store(cdna3.buffer_load(mq[route, 第一段])); gl.barrier()        # 全 CTA 一起 gather，每次 16 B
    bm = BM // 2 if uniform(ids[BM // 2] & 0xFFFFFF) >= M else BM   # 后一半全是填充：只算前一半（两份特化）
    b = [L.slice(0, bm).load(B 操作数布局)]          # TWO_PASS：barrier → gather 第二段 → barrier → 再读
    gl.barrier()                                     # L 读完才能改作 C
    row_scale = ms[route[:bm]] * sorted_weights[e * BM + gl.arange(0, bm)]   # 每 16 行 MMA tile 一个 VGPR
    wr[0] = cdna3.buffer_load(w2[expert, 块 0 的 16 列, :])                    # 序言：块 0 的全部读
    for n in range(H // 64 // NSPLIT):               # 槽 s = n % 2；块 n+1 的读进槽 1−s
        if not LATE and n > 0: cdna3.buffer_store(C.index(1 - s).load(按行连续), routes[e * BM + 行, 块 n−1 的列])
        s_setprio(3); w = decode(wr[s], 0)
        for k in range(I // 64):                     # 每步一个调度区（sched_barrier）
            if k + 1 < I // 64: w_next = decode(wr[s], k + 1)                  # 20 条 VALU
            if LATE and n > 0: t16 = bf16(acc_prev[EPI_AT[k]] * row_scale)     # 块 n−1 的收尾 tile，各 14 条 VALU
            wr[1 - s] += cdna3.buffer_load(块 n+1 的 LOAD_AT[k])              # delta 在它解码的权重前、通道因子最后
            acc = cdna3.mfma(w, b[k], acc); w = w_next   # sched_group_barrier：每条 MFMA 后 ≤1 条读，再它那份 VALU
            if LATE and n > 0 and k == WRITE_AT: C.index(1 - s).store(t16)      # DS 写夹在本步前几条 MFMA 之后
        acc = acc * w2_scale[expert, 列]; s_setprio(0)
        if not LATE: C.index(s).store(bf16(acc * row_scale)); gl.barrier()   # 下一块开头写出
        elif n > 0: gl.barrier(); cdna3.buffer_store(C.index(1 - s).load(按行连续), routes[e * BM + 行, 块 n−1 的列])
        acc_prev = acc
    if LATE: C.index(1).store(bf16(acc_prev * row_scale)); gl.barrier()        # 末块的收尾
    cdna3.buffer_store(C.index(1).load(按行连续), routes[e * BM + 行, 末块的列])
    if part == 0:                                    # 主循环后才写（写在开头整体慢约 30%）
        cdna3.buffer_store(e * BM + gl.arange(0, BM), loc[route], mask=(ids & 0xFFFFFF) < M)
```

**任务划分**（默认 BM64；I 指补零后的值）
| 层级 | 形状 / 数量 | 负责的数据 |
|---|---|---|
| grid | (NSPLIT, 排序块数) | 1 个排序块 × H/NSPLIT 列 |
| CTA（256 线程） | 4 个 wave | bm 行 mq 整块驻留；逐个 64 列块走完本段 |
| wave | 每个 64 列块中的 16 列 | 列 n·64 + 16w … +15 × bm 行 |
| lane | l = 16b + r | 权重列 r 的 K 16b…16b+15；B 操作数的 1/64 |
| K 步 | I/64 个 64-K 块 × 2 个 K32 | 每个列块一次算完全部 K |

NSPLIT 由 host 选（`_down_split`）：I_pad ≥ 256 时，排序块数·NSPLIT < 1000 就加倍，至多 4。TWO_PASS 只改激活进 VGPR 的方式，
MFMA 的次序与操作数都不变，结果与一段逐位相同。通道因子按 (N, 16) 的 stride-0 视图取（FlyDSL ≥ 0.5.1 要求片段跨整个 N tile）。

**流水线**（权重 VGPR 两槽，预取距离 1 个列块；输出 LDS 双缓冲 C[0] / C[1]；每个计算段 s_setprio 3、段后 0）
```text
序言  gather mq 的 BM 行 → LDS；barrier；readfirstlane 判半块定 bm；前 bm 行 → VGPR（TWO_PASS 再 gather 第二段）；barrier
      行 scale = ms × 路由权重；load_g2r(块 0，全部 LOAD_ORDER)；compute_block(槽 0，带块 1 的读，不带上一块收尾)
      不延后（K < 512）：收尾(槽 0) → C[0]；barrier
主循环 块 n = 1 … nBN−2 两块一圈（槽 1、0），再末块 nBN−1（槽 1，不带读）：
  不延后：C[1−s] → routes 块 n−1；compute_block(槽 s，带块 n+1 的读)；收尾(槽 s) → C[s]；barrier
  延后：compute_block(槽 s，带块 n+1 的读，步 k 算块 n−1 的收尾 tile EPI_AT[k]，步 WRITE_AT 写 C[1−s])；barrier；C[1−s] → routes 块 n−1
收尾  延后：收尾(槽 1) → C[1]；barrier；两种都 C[1] → routes 末块；part 0 写有效路由的 loc
compute_block  头：decode(k=0)；步 k = 0 … KB−1（每步 sched_barrier 收口）：decode(k+1)、[收尾 tile]、LOAD_AT[k] 条读进另一槽、
  bm/8 条 MFMA；sched_group_barrier 排成「MFMA、1 条读（还有时）、[WRITE_AT 步第 1…bm/32 条 MFMA 后各 1 条 DS 写]、
  这条 MFMA 那份 VALU」；尾：acc × 通道因子。delta 字节 → LUT → 16 个 fp8；bf16 = RNE 位运算 + 一条 v_perm 拼两值
```
- 规则（模块 docstring 1–6；6 是 vmcnt 按发射序计、TP 的 LAS 据此挪 store 阶段）：只排次序，每个累加链的 MFMA 与收尾运算次序由数据依赖固定，输出逐位不变；C[b] 两块后才重写，中间隔一次
  barrier；LATE（K ≥ 512）比块后立即收尾快 10–12%，代价是上一块的累加器多活一块（+15–21 VGPR），K256 会掉到 3 wave/SIMD、
  K320 / 192 实测慢或持平，所以只在 K ≥ 512；decode(块 n, 0) 留在段头（挪进上一块末步慢 0.6–2.1%）。

关键代码：[gather](gemm2_a8w4.py#L360)、[半块分支](gemm2_a8w4.py#L782)、[通道因子视图](gemm2_a8w4.py#L435)、
[激活进 VGPR 与第二段](gemm2_a8w4.py#L544)、[行 scale](gemm2_a8w4.py#L569)、[读的次序与分步](gemm2_a8w4.py#L187)、
[延后收尾的分步](gemm2_a8w4.py#L200)、[load_g2r](gemm2_a8w4.py#L471)、[decode](gemm2_a8w4.py#L613)、
[epilogue_tile](gemm2_a8w4.py#L632)、[interleave](gemm2_a8w4.py#L676)、[compute_block](gemm2_a8w4.py#L692)、
[block](gemm2_a8w4.py#L737)、[主循环](gemm2_a8w4.py#L765)、[bf16 打包](gemm2_a8w4.py#L233)、[两段的划分](gemm2_a8w4.py#L156)、
[1-D grid](gemm2_a8w4.py#L866)、[关 packed FP32](gemm2_a8w4.py#L864)。

**资源**：LDS = max(64·I B 激活, 2 × 64 × 64 × 2 B 输出)；TWO_PASS 时激活只占较大的一段（I576：20 KiB，不分段 36 KiB）。
64·I 须 ≤ 64 KiB 且每段 64·列数是 4096 的倍数，所以 BM32 配 I320 / 192 不可用，I_pad > 1024 时 prefill 不可用。

**输出缓存位**（`OUT_AUX`：routes 的 [copy atom](gemm2_a8w4.py#L657)；host 规则 [`DOWN_NT_MIN_BYTES`](../../../moe_a8w4.py#L275)，
在 [`_prefill_down`](../../../moe_a8w4.py#L1069) 里判）：routes 的字节 M·TOPK·H·2 ≥ 768 MiB（3 × 256 MiB 的 MALL）时 host 传
OUT_AUX = 2，routes 的 buffer_store 带 nt（只改这些 store 的缓存位，数值逐位不变；OUT_AUX = 0 时 ISA 与不带该参数时逐条相同）；
Down 多一个编译变体（独立缓存项），launch 名不变。
- 门槛依据：nt 写不进 MALL。routes 小到能留在 MALL（≤ 约 270 MB）时，紧接着的 route_sum 本可从 MALL 读回，nt 让它读不到缓存：
  route_sum 慢 1.07–1.23×（TP2 M2053 1.20×，TP4 M2612 / 4096 1.23× / 1.09×），Down + route_sum 1.02–1.04×；512 MiB 附近（MiMo TP4
  M8192、TP8 M8193）Down + route_sum 0.982–1.004×，在噪声内；routes ≥ 约 800 MB 时测过的形状全部变快，route_sum 自身也快 2–5%
  （读回时没有脏 routes 行占着 L2 / MALL）。所以门槛取 3×MALL。
- 收益（同进程 6–8 轮交替，nt ÷ 缓存写，Down + route_sum）：K192（TP4）M16384 / 32768 0.976–0.981× / 0.968–0.969×，K256（MiMo TP8）
  0.971–0.980×，K320（TP2 与整层 TP8）0.979–0.990×，K512 / 576 0.988–0.995×；整次调用 0.983–0.999×。Down 的写回约 1.1 TB/s
  （MiMo TP8 M32768：2.15 GB / 1979 µs），route_sum 3.58 → 3.76 TB/s（4 TB/s 线的 94%）。
- 备选：sc1（16）Down 1.007–1.044×、sc1|nt（18）1.006–1.037×，都更慢；sc0（1）≈ 1.000，sc0|nt（3）同 nt。Gate/Up 的 mid store
  加 nt / sc1 / sc1|nt 无收益（GU 0.998–1.024×、整次 0.999–1.012×），不用。

**roofline 与分解**（现代码 bench 4 次中位数；诊断：ATT 锚定（第 3 次派发、SE0 CU1）、ISA、连发 / 停顿对照）
- compute bound（M2048 的 2 例按字节判 memory）；40 例 34–84% 线（中位 58%），实测/① 1.17–1.98（中位 1.49），到线 0、≤ 1.10×① 0；最好
  ds_layer_tp4 M98304（84%，380 TF）。① = max(W_pad / min(450 TF, 发射上限), 字节/4 TB/s) + 2.4 µs；② 原子累加进 out，route_sum 与 routes 往返消失（末节）。
- 主循环（ATT）：K576（DS TP4 M32768）MFMA 忙 70.6%，VALU 有 62.8% 落在 MFMA 忙时，MFMA 空闲里访存停顿 3.3%、stall:MFMA 10.7%（同 SIMD
  两 wave 争 MFMA）；K512 / 320 / 256 / 192 MFMA 忙 68.3 / 58.8 / 60.1 / 45.1%，K192 的访存停顿 17.4% 是发射背压（写回 buffer_store 占 17%、读 22%）。
  bench：K576 343 TF（M32768）/ 380 TF（M98304）、K512 342、K320 288、K192 229 TF。
- 下表是分步交织之前的分解（ATT 锚定，µs，各项合计 = 当时官方；「PTL 时钟项」= 同链连发减每次调用后停 20 ms），说明空闲的来源：
  VALU（FP4 解码 + 收尾）与访存各占空闲的 37–51% / 27–34%，交织把二者藏进 MFMA 后剩下上一条的两项：

| case | 官方 | ① | 有用 MFMA@450 | 补零 | 时钟修正（ATT GHz） | MFMA 空闲：访存 / VALU / barrier / LDS / 其他 | PTL 时钟项 | 尾 / 不均 | ATT 推算 | 主循环 |
|---|---|---|---|---|---|---|---|---|---|---|
| DS TP4 M32768（K576） | 3826 | 2658 | 2577 | 79 | −466（1.67） | 481 / 681 / 95 / 124 / 109 | 0 | 148 | −3.9% | 325 TF |
| mimo_tp4 M32768（K512） | 3748 | 2484 | 2443 | 38 | −437（1.67） | 413 / 782 / 67 / 140 / 127 | 0 | 175 | −4.7% | 313 TF |
| tp2 M32768（K320） | 2175 | 1507 | 1312 | 30 | −191（1.60） | 317 / 371 / 83 / 98 / 78 | 0 | 77 | −3.5% | 288 TF |
| tp4 M32768（K192） | 1596 | 1015 | 787 | 18 | −114（1.60） | 228 / 307 / 106 / 67 / 112 | 0 | 85 | −5.3% | 240 TF |
| DS TP4 M4096（K576） | 772 | 405 | 322 | 81 | −80（1.72） | 104 / 138 / 20 / 33 / 35 | 105 | 14 | −15.4% | 277 TF |

- 次级 / 占用：每 (64 列 × 64-K) 步 MFMA 128 拍、VALU 114 / 118 / 140 / 155 / 161 拍（K576 / 512 / 320 / 256 / 192）→ 发射上限 88 / 86 / 74 / 68 / 66%，
  K ≤ 320 时先于 450 TF 线；VGPR 231 / 205 / 138 / 120 / 104（K ≥ 512 含延后收尾的 +15–21）→ 2 / 2 / 3 / 4 / 4 wave/SIMD；尾效应 ≤ 29 µs；
  补零效率 M ≥ 8192 0.89–0.99、M2048–4096 0.69–0.89（32 行粒度）；M ≤ 8192 停顿比连发快 0–14%，M ≥ 16384 只差 ±2%。
- 订正：行 scale 每 16 行 tile 一个 VGPR（关 packed FP32 才行）让 K256 留在 4 wave/SIMD；大 M 连发与停顿只差 2%，不是“Down 被降频”。
- 剩余差距（prefill 档 40 例 Σ(实测 − ①) 14.0 ms）：K ≥ 512 同 SIMD 两 wave 争 MFMA、VALU 空闲 17% 跨度；K ≤ 256 发射背压（每块 5 + 2 条 VMEM、
  写回每条 1 KiB）与每块 s_barrier（4.9–6.3% 跨度）——4 wave 下只靠次序已到顶。在途压到每 CU ≤ 48（vmcnt）慢 0.2–2.6%，K320 也延后收尾
  0.99–1.01×。要再快得改结构：8 wave 双组乒乓，或 A 块每 WG 一份放 LDS、8–12 个 wave 共享（每 SIMD 2 → 3 wave）、C 改直写，把握低。

## 行量化 prefill（[quant_a8w4.py](quant_a8w4.py#L76)）
把 f32 中间 [M·topk, I]（prefill 与流式不在 Gate/Up 收尾量化的 mid）按行量化成 fp8 与每行 scale，结果与参考（IEEE 除法）逐位一致。
bf16 输入版只作用例的参考：x 一律由 stream_prep 量化（流式与 prefill 都是）。

**Gluon 风格**
```python
# grid = ⌈rows / (256/L)⌉，256 线程：每行 L 个相邻 lane；不用 LDS，整行一次 global → VGPR，行内归约走 lane 间 shuffle
@gluon.jit
def row_quant_fp8(x, q, scale, rows):               # x：f32 [M·TOPK, I]（mid）或 bf16 [M, H]（只作参考）
    r = gl.program_id(0) * (256 // L) + gl.arange(0, 256 // L)   # 行号 ≥ rows 的读到 0、不写
    v = cdna3.buffer_load(x[r, :])                   # 16 B 片按 lane 交错：lane l 取片 l、l+L、…
    s = row_scale(gl.max(gl.abs(v), axis=1))         # maxnum（输入须有限），再 log2(L) 次 shuffle_xor
    if s >= 2 ** -64: y = 1 / s; qv = v * y; qv += (v - qv * s) * y; qv += (v - qv * s) * y   # 正确舍入的商
    else: qv = v / s                                 # 残差可能下溢：逐元素 IEEE 除法
    cdna3.buffer_store(to_fp8(qv), q[r, :]); cdna3.buffer_store(s, scale[r])
```
lane 数 L 从 64 起减半，直到整除每行的 16 B 片数且每 lane 至少 4 片（H2560 bf16：L64、每 lane 5 片；I320 / I192 f32：L16 / L8）。
关键代码：[lane 数](quant_a8w4.py#L36)、[16 B 读](quant_a8w4.py#L110)、[amax 与 scale](quant_a8w4.py#L125)、
[倒数与修正](quant_a8w4.py#L151)、[打包与 -0](quant_a8w4.py#L65)、[写回](quant_a8w4.py#L135)。

**资源**：不用 LDS。

**roofline 与分解**（最终代码（M12 / M14 复核）bench 中位数；本机读写包络见文首校准）
- memory bound。prefill（f32 mid）41 例 46–94% 线（中位 82%），实测/① 0.69–1.27（中位 1.02），35 例 ≤ 1.10×①；流式 89 例 2.6–38.7 µs，
  0.5–83% 线（中位 8%），实测/① 0.97–4.31（中位 1.47），11 例 ≤ 1.10×①。① = 2.4 µs + 字节 / 读写包络（prefill）、2.5 µs + 字节 / 4 TB/s（流式）。
- 分解（包络，µs）：

| case | 官方 | 读 / 写 MB | T0 | 读（TB/s） | 写 ×κ | 包络 = ① | 实测/① | 行速率项（行数 × 0.29 ns） |
|---|---|---|---|---|---|---|---|---|
| prefill DS TP4 M32768 | 167.1 | 453 / 114 | 2.4 | 101.5（4.46） | 43.4 | 147.3 | 1.13（按 ≥ 1 GiB 档 3.95 TB/s：1.01） | 57.0 |
| prefill mimo_tp4 M32768 | 179.2 | 537 / 135 | 2.4 | 122.8（4.37） | 52.6 | 177.8 | 1.01 | 76.0 |
| prefill tp4 M32768（I192） | 118.8 | 277 / 71 | 2.4 | 63.8（4.34） | 27.7 | 93.8 | 1.27（对 T0 + 行速率 106.9：1.11） | 104.5 |

- prefill 已在本机读写包络上：未到 1.10×① 的 6 例是 tp4（每行 768 B，受行速率）与 256 MiB–1 GiB 的双峰档（按 3.95 TB/s 档全部 ≤ 1.15×）；
  M ≤ 4096 读的是 Gate/Up 刚写的 mid（部分还在 MALL），常比冷包络快（0.69–1.06）。
- 流式：T0 占时长中位 52%；侧流例 M ≤ 256 多数偏快 20–37%（双流 eager 计时口径）；ds_layer 的 M ≥ 512（tp8 M512 除外）与 mtp_layer_tp4 的
  M ≥ 1152 与侧流的 shared GEMM 真并发、慢 1.7–3.8 倍（ds_layer_tp4 M1536 37 对 routed-only 10 µs，末节），其余 mtp_layer 例偏快 17–31%。
- 核对：prefill T = 2.61 + max(字节/3.59 TB/s, 行数 × 0.30 ns) 41/41 ≤ 10%，冻结时的参数 40/41（ds_layer_tp4 M2048 −10.1%：十几 µs、紧跟 Gate/Up），
  kernel 未变；流式 T = 4.34 + 0.216 µs/MB 无侧流 27/43 ≤ 10%（超出的是 3–6 µs 的小 kernel），侧流例几乎全超（上面两条原因）。
- 剩余差距：prefill 0.16 ms（tp4 的行速率与 256 MiB–1 GiB 双峰档）、流式 0.25 ms（0.15 ms 是 M ≥ 512 整层例与侧流 shared GEMM 并发，其余是 T0）；
  只能并进 Gate/Up 收尾（②，要跨 N tile 的行 amax）——流式的核内量化实测比单独的行量化 kernel 更慢（块尾的串行链），这一项目前不可达；
  把握 prefill 中低、流式低。

## route_sum 作 prefill 的末步（kernel 见「流式 prep 与 route_sum」一节）
prefill 的 Down 写 routes 后，out[t, :] = Σ_slot routes[loc[t, slot], :]（f32 按槽顺序相加后转 bf16）；折叠 shared 时多加一列。
与底座 sorted_sum 同序同舍入、输出逐位相同；每条路由的行按 64 位基址建描述符，routes 过 4 GiB（DS 整层 M98304 约 7 GB）也读对。
routes ≥ 768 MiB 时 Down 用 nt 写（见 Down prefill 一节「输出缓存位」），route_sum 读回快 2–5%；更小的 routes 留在 MALL 里读，所以照常缓存写。

**roofline 与分解**（最终代码（M14 复核）bench 中位数）
- memory bound（读 topk 行，整层折叠 shared 时 topk + 1；写 1 行）；41 例 81–102% 线（中位 92%），实测/① 0.84–1.16（中位 1.01）：到线 6 例（tp4 M4096、mimo_tp4 M2048、
  MTP 层 M2048–4096，都在 ≤ 256 MiB 的 MALL 档），≤ 1.10×① 33 例。① = 本机读写包络（已达）。
- 分解（包络，µs）：DS TP4 M32768 625.1 ≈ T0 2.4 + 读 2014 MB（3.92 TB/s）513.2 + 写 336 MB × κ 145.4 = 661（0.95×）；mtp_layer_tp8 M98304（5 GB，
  routes 过 4 GiB）1547 对包络 1485（1.04×）。没到 1.10×① 的 2 例（tp2 / tp4 M8192，读 462 MB）落在 256 MiB–1 GiB 的双峰档，按 3.95 TB/s 档为 1.02 / 1.03×。
- 核对：T = −2.48 + 字节/3.61 TB/s 39/41 ≤ 10%（ds_tp4 M2048 −11.1%：最小的一例，小尺寸带宽低于线性式；mtp_layer_tp8 M98304 −10.1%：最大的一例，
  官方 4 次离散 4%）；负截距 = 小尺寸的边际带宽高于大尺寸（同校准的读包络；每 wave 2·topk 条 16 B 加载同时在途）。
- 剩余差距：kernel 已到 ①；② 是整步消失：prefill Down 改原子累加进 out，只在 H < 5120 或 M ≤ 8192 划算（这一段 route_sum Σ 5.6 ms；H5120 大 M
  原子收尾慢 1.01–1.12×，那 8.3 ms 保留），整链预期 0.2–6.5%，把握中（kernel 序列 +2）。

## A8W4 Gate/Up decode（[compile_a8w4_gateup_decode_mixed](decode_a8w4.py#L1208)，kernel `a8w4_gateup_decode`）
decode 档唯一的 Gate/Up kernel（逐路由与混合是同一个 kernel 的两种形态）。不带 `SHARED` 是逐路由形态（本节）：
decode 档内（见文首调用顺序）、形状受支持（H%512 = 0，见 [gateup_decode_fits](decode_a8w4.py#L99)；host 只放行 H ≤ 4096 与 H5120）时
不排序，每个 WG 算一条路由 (token, slot) 的 16 个 gate 与同号 16 个 up 通道，写 mid[token, slot, ch]（f32）；launcher 参数 `(x, x_scale,
topk_ids, w, w_delta, w_scale, out, M)`。带 `SHARED` 是混合形态（末列 shared FP8，下文「混合 Gate/Up decode」），launcher 换成带 shared
权重的那组。编译期参数：`PREQUANT`（读 row_quant_decode 量化好的 x）、`ID_COLS`（折叠 shared 时 topk_ids 多出的末列不读）、
`BLOCKS`（每个 WG 管 1 或 2 个 16 通道块，见下「两块 WG」；2 只给不带 SHARED 的）。不带 SHARED
时 shared 分支的条件是常数假（`_never`），编译时整段折掉，逐路由形态只剩 routed 的代码。

**Gluon 风格**
```python
# grid = (I/16, M·TOPK)，256 线程（4 个 wave）；不排序（`BLOCKS = 2` 的差别见下「两块 WG」）
# 放置：x 的一行（H 个 fp8）放 LDS，4 个 wave 共读（A 操作数是广播读）；LUT 表（delta 0–11 各 8 B）放 LDS；权重 global →
#       本 wave 的 VGPR：序言先发前 P 个块对（核内量化版 P = min(块对数, GATEUP_PREFETCH_PAIRS = 6)，预量化版 P = 全部），
#       主循环每消耗一个块对补发一个（预取距离 P − 1），不分 tile、无双缓冲，第 p 个块对只等自己那几条加载；
#       4 个 wave 的部分和经 LDS 相加
@gluon.jit
def a8w4_gateup_decode(x, xq, xs, topk_ids, w1, w1_delta, w1_scale, mid):
    j, route = gl.program_id(0), gl.program_id(1)    # j：16 个 gate 通道及同号 up 通道；route：一条路由
    token, slot, expert = route // TOPK, route % TOPK, topk_ids[route]
    w = wave_id()                                    # w%2：gate / up；w//2：K 前半 / 后半
    ch = 16 * j + gl.arange(0, 16)                   # 本 CTA 的 16 个 gate 通道；up 用同号的 I + ch
    wrows = (w % 2) * I + ch                         # 本 wave 的 16 个权重行
    kb0 = (w // 2) * (H // 128)                      # 本 wave 那半段 K 的第一个 64-K 块
    lut = gl.allocate_shared_memory(u8, [96], …); lut.store(LUT 表)
    xl = gl.allocate_shared_memory(fp8, [H], …)
    # 序言：x 行不依赖 expert，最先发（预量化版线程 t 读 16 B 片 t + 256u，H5120 分两轮）；再发前 P 个块对
    xr = cdna3.buffer_load(xq[token, :] if PREQUANT else x[token, :])
    wr = [cdna3.buffer_load(w1[expert, wrows, 64 * (kb0 + 2 * p):64 * (kb0 + 2 * p + 2)])   # 块对 p：每 lane 16 B；
          for p in range(P)]                 # p 为偶数时先发一条 w1_delta 的 8 B（两行 × 4 个 64-K 块，供块对 p、p+1）
    cs = w1_scale[expert, ch], w1_scale[expert, I + ch]   # 收尾的通道因子也在序言读（tid < 16），收尾不再等访存
    # 屏蔽路由（expert = −1）：w1 / w1_delta 的 buffer 视图记录数取 0（越界检查连 SGPR 偏移一起算 → 读到 0、不访存），
    #   cs 不读（0），于是 mid 行为 0；id 零扩展后才乘字节数（符号扩展会让编译器在 id 的 s_load 后立刻等它，挡住 x 行加载）
    if PREQUANT:                                     # 编译期开关：M·TOPK·I/16（CTA 数）≥ 2560 时 host 先用 row_quant_decode 量化 x
        xl.store(xr); s = xs[token]
    else:                                            # CTA 少时每个 CTA 自己量化 bf16 的 x 行，省一次 launch
        red = gl.allocate_shared_memory(f32, [4], …)
        red.index(w).store(wave_max(gl.abs(xr))); gl.barrier()   # 每个 wave 只持有 x 行的一部分；barrier 保护 4 个 wave 的 max
        amax = gl.max(red.load(…)); s = row_scale(amax)
        xl.store(quant_fast(xr, s, 1) if fast_ok(amax) else to_fp8(gl.clamp(xr / s, -240, 240)))
    gl.barrier()                                     # x 行写完 LDS 才可读
    # 主循环：本 wave 那半段 K，共 H/256 个块对
    acc = gl.zeros([2, 16, 16], f32)                 # h = 0/1：lane 持有的两个权重行
    for p in range(H // 256):
        if 0 < p and p + P - 1 < H // 256:           # 补发：块对 p−1 的寄存器刚用完
            wr.append(cdna3.buffer_load(w1[expert, wrows, 块对 p + P − 1]))
        a = xl.load(A 操作数布局)[64 * (kb0 + 2 * p):64 * (kb0 + 2 * p + 2)]   # A 的 16 行都取自这个 token 的 x，
                                                     #   但行 0–7 与行 8–15 取的 K 组不同（见收尾）
        for h in gl.static_range(2):
            acc[h] = cdna3.mfma(a, decode(wr[p], h, lut), acc[h])   # LUT 按 delta 字节从 LDS 取
    # 收尾：输出 (行 m, 列 n) 只在 m//8 == n//8 时 A 与权重的 K 组对齐，所以取行 0 的列 0–7 与行 8 的列 8–15，
    #   各含一半 K 组；列 m 与 m+8 相加得通道 2m+h 的全 K（见代码 docstring “Block pairs”）。4 个 wave 的部分和经 LDS 相加
    part = gl.allocate_shared_memory(f32, [4, 2, 16], …)
    part.index(w).store(acc 的行 0 列 0–7 与行 8 列 8–15); gl.barrier()   # barrier：part 写完才读
    g, u = part[0] + part[2], part[1] + part[3]      # gate = wave 0 + 2，up = wave 1 + 3（各自先合并列 m 与 m+8）
    mid[token, slot, ch] = swiglu(g * cs[0] * s, u * cs[1] * s)   # f32；tid < 16 写
```

**两块 WG（`BLOCKS = 2`）**：grid = (I/32, M·TOPK)，512 线程（8 个 wave）；wave w 属于通道块 jb = 2j + w//4，在块内的角色是 w%4
（同上：gate / up × K 前后半）。x 行在 8 个 wave 之间分摊：核内量化版线程 t 持有 bf16 对 t + 512m（H2560 每线程 3 对、只有前 256 个
线程有第 3 对，越界的读 0、不写），8 个 wave 的 max 进 red[8]，量化后写 LDS 一次供 8 个 wave 读——x 行每 32 个通道只量化一次。
tid < 32 读通道因子并在收尾写块 tid//16 的通道 tid%16（part[8, 2, 16]）。每个通道的 MFMA 序列与 1 块时相同，max 与顺序无关，
fp8 字节逐值相同，所以输出逐位相同。host（[_gateup_block_pairs](../../../moe_a8w4.py#L3191)）只在逐路由、核内量化版且
⌈WG 数（M·TOPK·I/16）/CU 数⌉ 为偶数时用 2 块：两块一组不增加最忙 CU 的块数；为奇数时最忙的 CU 多一块（实测 TP2 M1 1.06×、
DS TP4 M1 1.07×、MiMo TP8 M4 1.09×）。偶数例同进程 A/B（MI308X，80 CU）：GU 0.94–0.98×（TP4 M1–2、MiMo M1–2、TP2 M2 / M8、
DS TP4 M2）。混合形态保持 1 块（2 块在 DeepSeek 层实测 0.94–1.16×，I576 的 MTP M5–6 慢 12–16%）。

**任务划分**（数字按 H2560、I320）
| 层级 | 形状 / 数量 | 负责的数据 |
|---|---|---|
| grid | (I/16, M·topk) | x：16 个 gate 通道块 j 与同号 up 块；y：一条路由 |
| CTA（256 线程；两块 WG 512） | 4 个 wave（两块 WG 8 个，每块 4 个） | 该路由 expert 的 32 行权重 × 全部 H（两块 WG 64 行） |
| wave | w%2：gate / up；w/2：K 前半 / 后半 | 16 行 × H/2（10 个块对） |
| lane | l | 块对中第 l/32 块的行 2(l%8)、2(l%8)+1，K 组 (l%32)/8，共 16 B |
| K 步 | 块对（相邻两个 64-K 块） | 每 wave 4 条 MFMA 16x16x32（2 行 × 2 个 K32） |

**流水线**（不分 tile：序言发出前 P 个块对，主循环按序消费、每步补发一个；无双缓冲）
```text
序言
  tid ≤ 11：LUT 表 → LDS lut（delta d 在字节 8d：|e2m1| 0–3、4–7 的 fp8 各一个 dword）
  expert = topk_ids[route]；本 wave 的 16 行块 rb = (w%2)·I/16 + j 与 K 起点 kb0
  发 x 行加载：预量化版线程 t 读片 t + 256u（片号 < H/16；H5120 两轮，第二轮只有 t < 64）各 16 B fp8；核内量化版每线程读
  ⌈H/(512·B)⌉ 个 bf16 对（B = BLOCKS；对号 t + 256·B·m ≥ H/2 的读 0）
  for p < P（sched_barrier 固定顺序）：p 偶时 delta dwordx2（两行 × 4 块）；权重 dwordx4
  tid < 16·B：通道因子 ws[gate][ch]、ws[up][ch]
x 行 → LDS xq
  预量化版：各片 16 B → LDS；barrier；scale = x_scale[token]
  核内量化版：lane 内 max|x| → DPP 4 步 + readlane 4 行 → LDS red[wave]（4·B 个）；barrier
              scale = max(red) / 240（IEEE，0 取 1）；fast_ok 时 q = quant_fast(x, scale, 1)，否则 RNE(clamp(x/scale))；
              两个 bf16 对共用一个 cvt_pk_fp8 dword、-0 修正一次管 4 字节 → 每对 2 B → LDS；barrier
主循环 p = 0 … H/256 − 1（第 p 个块对只等到自己的加载）
  p ≥ 1 且 p + P − 1 < H/256：先补发块对 p + P − 1（偶数时连同 delta）
  xop = LDS xq 第 kb0+2p+l/32 块、K 组 (l%32)/8 的 16 B（2 个 K32 的 A 操作数）
  每行 h：LUT 对 = LDS lut[delta 字节]；fp4 经 64 位移位 + v_perm 查表 → 2 个 fp8 i64
  MFMA 16x16x32 × 4：acc[h] += xop[c] · w[h][c]（c = 0, 1）
收尾
  lane 0–7（行 0 列 0–7）、lane 40–47（行 8 列 8–15）：acc[h][0] → LDS part[wave, h]；barrier
  tid < 16·B（块 tid//16 的通道 2m+h）：该块 4 个 wave 各取列 m + 列 m+8；gate = wave 0 + wave 2，up = wave 1 + wave 3
  × 通道因子 × scale → [截断] → gate · rcp(1 + exp2(−gate·log2e)) · up → f32 写 mid[route, j·16·B + tid]
```
关键代码：[LUT 表](decode_a8w4.py#L230)、[x 行加载](decode_a8w4.py#L1354)、[按 WG 选描述符](decode_a8w4.py#L1392)、
[权重加载](decode_a8w4.py#L1441)、[片写 LDS](decode_a8w4.py#L1471)、[核内量化](decode_a8w4.py#L1474)、[主循环](decode_a8w4.py#L1522)、
[块解码](decode_a8w4.py#L266)、[收尾](decode_a8w4.py#L1590)。

**命名**：rb 本 wave 的 16 行权重块号；kb0 本 wave 那半段 K 的首个 64-K 块；块对 p = 64-K 块 kb0+2p、kb0+2p+1；raws[p] 块对 p 的
16 B，deltas[p/2] 块对 p、p+1 共用的 delta 8 B；accs[h] 行 2m+h（h = 0/1）的累加器。

**流水线不变量**
1. x 行加载先于全部权重加载发出（它不依赖 expert），每条 delta 加载紧挨它覆盖的两个块对之前（sched_barrier 固定），第 p 个块对只等自己那几条；
   核内量化版序言只发前 P 个块对，其余在主循环里按序补发（同一时刻在途的块对 ≤ P，寄存器随之减少、每 SIMD 能多驻留 wave）。
2. 通道因子在序言由 tid < 16 读入（屏蔽路由不读），收尾不再访存。
3. LDS xq 写完后有一次 barrier 才进主循环；核内量化版另有一次 barrier 保护 4·B 个 wave 的 max（red）。
4. 只有 lane 0–7、40–47 的 acc[h][0] 有效（A 与 B 的 K 组对齐的输出），写 part 后 barrier，tid < 16 才合并。
5. 屏蔽路由不读权重、delta 与通道因子（0 字节视图、跳过），mid 行为 0。

**资源**：LDS 约 3.2 KiB（xq H B、part 512·B B、red 16·B B、LUT 96 B；H5120 多 2.5 KiB）；同时在途的权重：核内量化版至多 6 个块对
（每 lane 6 条 16 B；H5120 87 VGPR、每 SIMD 5 个 wave，全部先发时是 153 VGPR、3 个 wave），预量化版全部（H2560 10 条、H5120 20 条）。

**roofline 与分解**（最终代码（M12 复核）bench 中位数；诊断：消融（全部 47 个 decode 例）、冷权重 ATT、K / N 扫描、ISA、spacer）
- memory bound（FLOP/B 3.7–4.8）：每 WG 1 块 9 次 33–60% 线（中位 53%）、2 块 9 次 25–60%（42%）、预量化 3 次 63–65%；实测/① 1.29–1.86，
  到线 0、≤ 1.10×① 0。① = 包络（同字节冷读）+ 0.8 µs（ids 读出后才知权重地址，多一次串行访存）；②（Gate/Up + Down 一个 kernel）见末节。
- 分解（消融逐级加回，六项之和 = lab 实测，µs；负值来自加回顺序：VALU 受限时把 MFMA 换成 VALU 反而更慢）：

| case（形态） | 官方 | ① | 空 kernel | 序言 / 收尾 | 核内量化 | 权重流 | MFMA + A 读 | FP4 解码 | lab / 官方 | 固定（占 kernel） | 主循环 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ds_tp4 M1（1 块） | 10.22 | 7.31 | 1.78 | 1.69 | 0.59 | 4.19 | 0.12 | 2.00 | 1.01 | 4.06（39%） | 2.99 TB/s |
| ds_tp4 M2（2 块） | 15.62 | 11.17 | 1.96 | 1.75 | 0.92 | 9.74 | −0.75 | 2.21 | 1.01 | 4.63（29%） | 3.37 TB/s |
| ds_tp4 M4（1 块） | 30.41 | 18.51 | 2.27 | 3.20 | 2.24 | 15.02 | 1.93 | 3.59 | 0.93 | 7.71（27%） | 3.52 TB/s |
| ds_layer_tp4 M6（预量化） | 42.55 | 27.25 | 2.68 | 2.32 | 0.02 | 25.29 | 4.75 | 7.13 | 0.99 | 5.02（12%） | 2.96 TB/s |

- 到 ① 的差距（21 次合计 135.5 µs）：FP4 解码 43%、固定开销超出（T0 + 0.8 之上）34%、MFMA + A 读 19%、权重流超出包络 5%——HBM 读本身已在包络上。
- 主循环 2.4–3.5 TB/s，FP4 解码占 kernel 8–20%；每 64-K 步（每个 wave 走半个 K）VALU 32–33 拍对 MFMA 16 拍，VALU 上限 ≈ 4.6 TB/s（每 CU 每周期
  31 B，1.85 GHz）。冷权重 ATT：M4 VALU 发射 79%、停顿里 VALU 53% → M ≥ 4 发射受限；M1–2 发射 58–60%、停顿以 waitcnt / VMEM / 屏障为主，
  每 SIMD 只有 1.6–6 个 wave → 一个 WG 的串行延迟。每个 WG 首条 MFMA 前串行 330–401 条指令、2.4–2.7 µs（标量地址运算 1.0–1.1、x 行量化与
  LUT 0.7–1.1 µs）；尾效应 ≤ 1.34 µs（MiMo TP8 M2 只有 128 个 WG）；VGPR 76–85 → 5–6 wave/SIMD（预量化 126 → 4）。
- 核对：lab / 官方 21/21 在 0.93–1.06；T = c0 + c1·WG/80 + c2·MB/80：1 块（主循环 3.00 TB/s）R² 0.995、2 块（3.64）0.996、预量化（2.61）0.997，
  21/21 ≤ 10%（最大 9.7%）；1 块的冻结参数残差 −6…+6%，模型未变（2 块把 WG 减半，但每个 WG 的开销随之加倍）。
- 订正：VALU 发射受限只对 M ≥ 4 成立（64–81% 是权重留在 MALL 的热读，冷读下 M1–2 只有 58–60%）；VALU 上限比线高 12–15%，不是 8%。
- 剩余差距：FP4 解码（差距的 43%）——已在 4 位存储 + v_perm 的下限（见文首「解码的下限」：改排布最多省 LUT 那 0.5 条 / 行，decode Gate/Up
  −1.1…+0.1%），只能少解码；固定开销（34%）靠少发 WG / kernel（削序言未验证）。

## A8W4 Down decode（核内量化，[compile_a8w4_down_decode_mixed](decode_a8w4.py#L1999)，kernel `a8w4_down_decode`）
decode 档在 kernel 内量化 mid 的 Down（逐路由与混合是同一个 kernel 的两种形态）。不带 `SHARED` 是逐路由形态（本节）：
H < 4096 与 H5120 的 M ≤ 3、其余 H ≥ 4096 的 decode 档（M ≤ 7）每个 M、w2 加一个 expert 超过 4 GiB、或槽对版放不下时用（槽对版放不下
而它放得下时任何 M 都用它）；带 `SHARED` 是混合形态（下文
「混合 Down decode」）。每个 WG 算一个 token 的 32 个输出通道（相邻两个 16 行块，行块对），每个路由槽一个 wave（topk ≤ 16），在 LDS
里把各槽相加后直接写 bf16 out；launcher 参数 `(mid, mid_scale, topk_ids, topk_weight, w, w_delta, w_scale, out, M)`（同槽对版，mid_scale
不读）。[down_decode_mixed_fits](decode_a8w4.py#L1191)（`SHARED=False`）：K%64 = 0、1 ≤ topk ≤ 16、每个 wave 的 mid 行、部分和与 LUT
副本放得进 LDS。它与槽对版都放不下的形状 decode 档不接（走流式，流式接任意 M 与 I）；w2 超 4 GiB 而只有槽对版放得下时
这次调用也回落流式。

**Gluon 风格**
```python
# grid = (H/32, M)，64·TOPK 线程：TOPK 个 wave，wave w 管槽 w（混合形态另有 shared 的末 wave，见混合 Down 一节）
# 放置：每个 wave 自己的 mid 行（f32）global → VGPR（lane 交错读列 l + 64u），wave 内量化后写 LDS mq[w]，再按 A 操作数布局读回
#       （只有本 wave 读，wave 级 fence 代替 barrier）；权重、delta、通道因子与路由权重 global → VGPR：序言先发前 PREFETCH 块
#       （逐路由形态 3 块，混合形态全部），主循环每消耗一块补发一块；LUT 每个 wave 一份；TOPK 个 wave 的部分和经 LDS 相加后直接写 bf16 out
@gluon.jit
def a8w4_down_decode(mid, mid_scale, topk_ids, topk_weight, w2, w2_delta, w2_scale, out):
    j, token, w = gl.program_id(0), gl.program_id(1), wave_id()   # j：16 行块 2j、2j+1（32 个输出通道）
    l = lane_id(); blk, rp = (l % 16) // 8, l % 8    # lane 16g + n：行块 2j + n//8 的行 2(n%8)、2(n%8)+1，K 组 g = l//16
    expert, tw = topk_ids[token, w], topk_weight[token, w]   # 路由权重与 expert 一起最先读
    lut.index(w).store(LUT 表)                       # lane ≤ 11 写本 wave 的副本
    mr = cdna3.buffer_load(mid[token, w, :])         # 先发（不依赖 expert）：lane 读 I/64 个 f32（列 l + 64u）
    wr = [cdna3.buffer_load(w2[expert, 行块 2j+blk 的行 2rp、2rp+1, 块 kb 的 K 组 g]) for kb in range(PREFETCH)]
                                                     # 每 lane 16 B = 两行各 8 B；delta 每 4 块一条 8 B（两行各一个 dword）
    cs = cdna3.buffer_load(w2_scale[expert, 行块 2j+blk 的行 2rp、2rp+1])   # 两行的通道因子，8 B
    # expert = −1（屏蔽）：三者都经记录数为 0 的 buffer 视图读到 0、不访存（同 Gate/Up decode）
    amax = wave_max(gl.abs(mr)); s = row_scale(amax)
    mq.index(w).store(quant_fast(mr, s, 2) if fast_ok(amax) else to_fp8(gl.clamp(mr / s, -240, 240)))
    wave_fence()                                     # 本 wave 写完 mq[w] 再读；不发指令
    acc = gl.zeros([2, 16, 16], f32)                 # h = 0/1：lane 持有的两行；A 的 16 行都是本槽的 mq（广播），结果取行 0
    for kb in gl.static_range(I // 64):              # 每个 64-K 块 4 条 MFMA（2 行 × 2 个 K32）
        补发下一块（若还有）
        a = mq.index(w).load(A 操作数布局)[:, 64 * kb:64 * kb + 64]
        for h in gl.static_range(2):
            acc[h] = cdna3.mfma(a, decode(wr[kb], h, lut.index(w)), acc[h])   # 列 n 是行块 2j+n//8 的行 2(n%8)+h
    part.index(w).store(gl.where(expert >= 0, acc[·][0] * cs * s * tw, 0))   # select，不乘 0；按通道 16·blk + 2rp + h 排开
    gl.barrier()                                     # 唯一的 WG barrier：TOPK 个部分和写完才合并
    out[token, 32 * j + gl.arange(0, 32)] = tree_sum(part.load(…), axis=0).to(bf16)   # RTE；直接写 out，不需清零，也没有 route_sum
```

**任务划分**
| 层级 | 形状 / 数量 | 负责的数据 |
|---|---|---|
| grid | (H/32, M) | x：两个 16 行通道块 2j、2j+1；y：一个 token |
| CTA（64·topk 线程） | topk 个 wave（≤ 16） | 该 token 的全部 topk 个槽 |
| wave | 槽 w | 该槽 expert 的 32 行 × 全部 I |
| lane | l = 16g + n | 行块 2j + n/8 的行 2(n%8)、2(n%8)+1，K 组 g，每块 16 B；mid 列 l + 64u |
| K 步 | 64-K 块 | 4 条 MFMA 16x16x32（I320 为 5 块） |

行块对的乘积与 8 B 单块读法相同：lane 16g + n 在 MFMA 里是 lane 组 g、列 n，B 是行 2(n%8)+h 的 K 组 g，A 是同一 K 组的广播激活，
所以 MFMA (kb, c) 的列 n 恰是单块读法里该行那一列的 32 个乘积；各行的累加链（kb 递增、c = 0, 1）也相同，输出逐位不变。

**流水线**
```text
序言（每个 wave 各自进行）
  lane ≤ 11：本 wave 的 LUT 副本 → LDS；读本槽 expert、路由权重
  发 mid 行加载：lane 读 I/64 个 f32（列 l + 64u）
  发权重加载：前 PREFETCH 块，每块 1 条 dwordx4（两个行块各两行），每 4 块 1 条 delta dwordx2（排在其前）；两行的通道因子 dwordx2
wave 内量化本槽 mid 行
  amax：lane 内 → DPP + readlane；scale = amax / 240（IEEE，0 取 1）
  fast_ok 时 q = quant_fast(mid, scale, 2)，否则 RNE(clamp(mid/scale)) → 逐字节写 LDS mq[w]；wave 级 fence
主循环 kb = 0 … I/64 − 1
  先补发下一块；xop = LDS mq[w] 第 kb 块、K 组 l/16 的 16 B
  每行 h：LUT 对 = LDS lut[w][delta 字节]；解码 → 2 个 fp8 i64；MFMA 16x16x32 × 4：acc[h] += xop[c] · w[h][c]
收尾
  total[h] = 有效 ? acc[h] 行 0 × 通道因子[h] × scale × 路由权重 : 0（lane < 16 的列 n 即通道 16·(n/8) + 2(n%8) + h）
  lane < 16：total[h] → LDS part[w, 16·(l/8) + 2(l%8) + h]；barrier
  tid < 32：topk 个 wave 的部分和树形相加 → bf16（RTE）→ out[token, 32j + tid]（不需清零与 route_sum）
```
关键代码：[行块对偏移](decode_a8w4.py#L300)、[routed wave 的加载](decode_a8w4.py#L1904)、[wave 内量化](decode_a8w4.py#L1940)、
[主循环](decode_a8w4.py#L1947)、[部分和](decode_a8w4.py#L1967)、[求和](decode_a8w4.py#L1990)。

**命名与不变量**：mids 本 lane 的 I/64 个 mid 值；raws[i] 第 i 个 64-K 块的 16 B；deltas[i/4] 4 块共用的 delta 8 B；PREFETCH 默认逐路由
形态 min(I/64, 3)、混合形态 I/64（编译参数 `PREFETCH` 可改）；不带 SHARED 时 shared 分支的条件是常数假（`_never`），编译时整段折掉。
1. mid 行加载先于权重加载发出；每条 delta 加载紧挨它覆盖的 4 个块之前；在途的块 ≤ PREFETCH，其余在主循环里补发。
2. 每个 wave 只读自己写的 mq 行与自己的 LUT 副本，量化与 MFMA 之间只有 wave 级 fence；整个 WG 只在部分和处 barrier 一次。
3. 屏蔽槽（id −1）的权重读到 0，贡献由 select 置零（它的 mid 行可能是任意值、路由权重可能是 NaN）。
4. 部分和按固定顺序 tree_sum：同输入的输出逐位确定，且与冻结基线的单槽 Down（W 个 wave 轮转、量化后一次 barrier）逐位相同
   （每通道的乘积、累加链、select 与 topk 个部分和的 tree_sum 都不变；bench 的全部 decode 例实测逐位相同）。

**资源**：LDS = topk·(I + 128 + 96) B，TP2 topk11 约 5.8 KiB、DS TP4 4.7 KiB。

**roofline 与分解**（最终代码（M12 复核）bench 中位数；诊断：消融、冷权重 ATT、K 扫描、spacer）
- memory bound；12 次 18–53% 线（中位 32%），4–16 µs 的小 kernel，实测/① 1.08–1.56（中位 1.38），TP4 M1 1.08 ≤ 1.10×①。① = 包络 + 0.8 µs。
- 分解（消融，µs，同 Gate/Up decode 的六项）：

| case | 官方 | ① | 空 kernel | 序言 / 收尾 | 核内量化 | 权重流 | MFMA + A 读 | FP4 解码 | lab / 官方 | 固定（占 kernel） | 主循环 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| tp2 M1 | 5.15 | 4.25 | 1.79 | 1.29 | 0.49 | 1.35 | 0.43 | 0.16 | 1.07 | 3.57（65%） | 2.62 TB/s |
| ds_tp4 M1 | 7.54 | 5.34 | 1.81 | 1.36 | 0.77 | 1.94 | 0.68 | 1.25 | 1.04 | 3.94（50%） | 2.51 TB/s |
| mimo_tp4 M4 | 16.14 | 10.34 | 2.42 | 2.44 | 2.03 | 5.88 | 2.06 | 1.73 | 1.03 | 6.89（42%） | 3.52 TB/s |

- 到 ① 的差距（12 次合计 27.3 µs）：固定开销 48%、FP4 解码 35%、MFMA + A 读 30%、权重流 −12%（权重读与序言重叠）。
- 延迟受限：冷权重 ATT（DS M1）VALU 发射 49%，停顿 waitcnt 39% + barrier 21%——推断是每个 wave 量化自己的 mid 行后在规约前的 barrier 等最慢的那个；
  首条 MFMA 前 302 条指令、1.5 µs；K 扫描 T = 2.96 + n × 0.508 µs（tp2 M1，边际 1.87 TB/s）；VGPR 50–60 → 5.5–8 wave/SIMD，网格只给 2.8–6.4。
  紧跟 Gate/Up 时多记 0.25–0.40 µs（中间插 spin kernel 即消失，算在「序言 / 收尾」里）。
- 核对：lab / 官方 12/12 在 1.02–1.07；T = 3.40 + 0.061·WG/80 + 29.76·MB/80（主循环 2.69 TB/s，R² 0.993）12/12 ≤ 10%（最大 8.6%）；
  冻结基线（单槽读法）拟合的参数残差中位 −2%（−12…+3%）：同一特征下没有系统性变快。
- 剩余差距：固定开销（序言 + 规约前 barrier）是最大项：主要靠少一个 kernel（Gate/Up + Down 合一，②）或少发 WG；削序言未验证。

## A8W4 Down decode 槽对（预量化，[decode_a8w4.py](decode_a8w4.py#L791)）
H < 4096 或 H5120 时 M ≥ 4、w2 加一个 expert ≤ 4 GiB 且放得下（每行 I/16 个 16 B 片 ≤ 64·W 个线程；LDS 够）时用
（H5120 只去重 Gate/Up 的路径也用它；其余 H ≥ 4096 的 decode 档在 M ≤ 7 一律用核内量化版）：读预量化的 mq fp8 与 ms；一条 16 B 加载覆盖两个路由槽的同一 64-K 块，其余同核内量化版。

**Gluon 风格**
```python
# grid = (H/16, M)，64·W 线程：W = min(⌈TOPK/2⌉, 3) 个 wave，R = ⌈⌈TOPK/2⌉/W⌉ 轮，每轮一个槽对
# 放置：mq 片 global → VGPR → LDS，LUT 在 LDS，mq 已由前一个 row_quant_decode 量化好；权重直进 VGPR：各轮的 64-K 块展平后
#       序言先发前 DOWN_PQ_PREFETCH_BLOCKS = 6 块，主循环每消耗一块补发一块，通道因子在序言发出；一个 wave 同时算一个槽对：
#       lane 0–31 读低槽、32–63 读高槽 expert 的同一 64-K 块，一条 16 B 加载、一组 MFMA 推进两个槽
@gluon.jit
def a8w4_down_decode_pq(mq, ms, topk_ids, topk_weight, w2, w2_delta, w2_scale, out):
    j, token = gl.program_id(0), gl.program_id(1)
    w, half, n = wave_id(), lane_id() // 32, 16 * j + gl.arange(0, 16)
    slot = [[min(2 * (w + W * r) + s, TOPK - 1) for s in (0, 1)] for r in range(R)]   # 越界槽钳到 TOPK−1、贡献置零
    expert = [[uniform(topk_ids[token, q]) for q in pr] for pr in slot]
    tw = [[topk_weight[token, q] for q in pr] for pr in slot]                   # 两槽各自的路由权重
    lut = gl.allocate_shared_memory(u8, [96], …); lut.store(LUT 表)   # 每个 wave 都写（同字节同位置）
    xl = gl.allocate_shared_memory(fp8, [W, R, 2, I], …)
    zero = gl.allocate_shared_memory(fp8, [I], …); zero.store(0)   # 被屏蔽 lane 的 A 操作数；每个 wave 都写
    # 序言：mq 片先发（不依赖 expert），再发权重；权重按整张量寻址，lane 偏移 = 本半槽 expert × 每 expert 字节数（32 位）
    xr = [cdna3.buffer_load(mq[token * TOPK + slot[r][half], :]) for r in range(R)]   # lane l 读本半槽那一行的
    #   第 l%32 + 32u 个 16 B 片（u = 0 … ⌈I/512⌉−1；越界片钳到最后一片，只写有效片）
    sm = [[ms[token * TOPK + q] for q in pr] for pr in slot]                     # 两槽各自的行 scale
    wr = [cdna3.buffer_load(w2[expert[r][half], n, 块 kb]) for (r, kb) in 展平后的前 6 块]   # 每块一条 16 B；每 4 块一条 delta 8 B
    cs = [[cdna3.buffer_load(w2_scale[e, n]) for e in pr] for pr in expert]    # 两槽各自的通道因子
    for r in range(R): xl.index(w).index(r).index(half).store(xr[r])
    wave_fence()                                     # 每个 wave 只读自己写的 mq 行、LUT 与零行（别的 wave 写的是同样的字节）：
                                                     #   不必等别的 wave，不发指令
    # A 的行 0–7 与行 8–15 取的 K 组不同（同 Gate/Up decode 的块对），输出只取行 0/1 的列 0–7 与行 8/9 的列 8–15；
    #   列 m 与 m+8 各含一半 K 组，合成输出通道 16j + 2m + h（细节见 docstring “Slot pairs”）
    vals = gl.zeros([2, 16], f32)                    # vals[h][列]：两槽合并后的部分和
    for r in range(R):
        acc = gl.zeros([2, 16, 16], f32)             # h = 0/1：lane 持有的两个权重行
        for kb in gl.static_range(I // 64):
            keep = lane_id() % 2 == half             # 其余 lane 的 A 取零行：输出行 0/8 只含低槽、行 1/9 只含高槽
            src = xl.index(w).index(r).index(half) if keep else zero   # 按 lane 选地址，只读一次
            a = src.load(A 操作数布局)[:, 64 * kb:64 * kb + 64]
            for h in gl.static_range(2):
                acc[h] = cdna3.mfma(a, decode(wr[r], kb, h, lut), acc[h])
        for h in gl.static_range(2):
            for s in gl.static_range(2):             # acc[h] 的行 s 与 8+s 属于槽 s；两槽的因子不同，分开乘
                ok = 2 * (w + W * r) + s < TOPK
                ok = ok and expert[r][s] >= 0           # 屏蔽槽：select 置零
                vals[h] += gl.where(ok, acc[h][行 s 与 8+s] * cs[r][s][本列的通道] * sm[r][s] * tw[r][s], 0)
    part = gl.allocate_shared_memory(f32, [W, 2, 16], …)
    part.index(w).store(vals 的行 0/1 列 0–7 与行 8/9 列 8–15); gl.barrier()
    y = tree_sum(part[:, h, m] + part[:, h, m + 8])
    if SHARED: y += sh.to(f32)    # sh = out[token, n]：序言里与权重一起发出的读，out 先由折叠的 shared 写好（见 shared 折叠一节）
    out[token, 16 * j + 2 * m + h] = y.to(bf16)   # RTE，同 a8w4_down_decode
```

**任务划分**
| 层级 | 形状 / 数量 | 负责的数据 |
|---|---|---|
| grid | (H/16, M) | 同核内量化版 |
| CTA（64·W 线程） | W = min(⌈topk/2⌉, 3)；topk11 为 3 wave × 2 轮 | 该 token 的全部槽对 |
| wave | 槽对 p = w + W·r：低槽 2p、高槽 2p+1 | 越界槽钳到 topk−1、贡献置零 |
| lane | l：0–31 低槽、32–63 高槽 | 本槽块的行 2(l%8)、2(l%8)+1，K 组 (l%32)/8，共 16 B |
| K 步 | 64-K 块 | 4 条 MFMA 16x16x32（2 行 × 2 个 K32） |

A 操作数：l%2 == l/32 的 lane 取本槽本 K 组的激活，其余取 LDS 的全零行；
同一 MFMA 的输出行 0/8 只含低槽、行 1/9 只含高槽（两槽的通道因子不同，须分开乘；见 docstring “Slot pairs”）。

**流水线**
```text
序言
  每个 wave：lane ≤ 11 写 LUT → LDS；lane l 写 LDS 末尾全零行的片 l + 64u（被屏蔽 lane 的 A 操作数）——各 wave 写同样的字节
  每轮 r、半 s：slot、expert（readfirstlane 成标量）、路由权重、ms[token, slot]
  发 mq 行加载：lane 读本半槽的第 l%32 + 32u 个 16 B 片（越界片钳到最后一片）
  发权重加载：整张量 buffer，每 lane 偏移 = 本半槽 expert × 每 expert 字节数（32 位）
    各轮的块展平后前 6 块：每块 1 条 dwordx4；每 4 块 1 条 delta dwordx2；两槽的通道因子各 1 条 dwordx2
mq 片 → LDS 行 [w, r, 半]（只写有效片）；wave 级 fence（不等别的 wave）
主循环 r、kb = 0 … I/64 − 1
  先补发展平序列里的下一块；xop = 保留的 lane ? LDS 本槽行第 kb 块、K 组 (l%32)/8 的 16 B : 零行
  每行 h：LUT 对 = LDS lut[delta 字节]；解码 → 2 个 fp8 i64；MFMA × 4：acc[h] += xop[c] · w[h][c]
  vals[h] += Σ 有效槽 s：acc[h][s] × 通道因子[s][h] × ms[s] × 路由权重[s]（[0] 低槽、[1] 高槽）
  SHARED：再发 out[token, j·16 + tid%16] 的 bf16 读（折叠的 shared expert 的值，已乘路由权重）
收尾
  lane 0–7、40–47：vals[h] → LDS part[w, h]；barrier
  tid < 16（通道 2m+h）：各 wave 取列 m + 列 m+8 → 树形相加（SHARED：再加读到的值）→ bf16（RTE）→ out[token, j·16 + tid]
```
关键代码：[零行](decode_a8w4.py#L494)、[槽对](decode_a8w4.py#L511)、[mq 片](decode_a8w4.py#L527)、
[整张量寻址](decode_a8w4.py#L548)、[屏蔽 A 操作数](decode_a8w4.py#L626)、[主循环](decode_a8w4.py#L632)、[收尾](decode_a8w4.py#L678)。

**命名与不变量**：ROWS = 2·W·R 个暂存行，之后是零行；upper = l ≥ 32（高槽半）；keep = (l%2 == l/32)；chan_scale[q][h] 槽 q 的行 2(l%8)+h。
1. 每个 wave 自己写 LUT 与零行（同字节同位置）和自己的 mq 行，之后只读这些：暂存与主循环之间只有 wave 级 fence，没有 WG barrier
   （A/B：Dpq 0.976–1.002×）；越界片读最后一片、不写。
2. expert 号 readfirstlane 成标量，供通道因子的标量偏移；权重偏移是 32 位，整张量视图的记录数是 2^32 减一个 expert 的字节：
   expert −1 的偏移（含 SGPR 偏移）正落在其上，读到 0、不访存；host 只在 w2 加一个 expert ≤ 4 GiB 时选本 kernel。
3. 被屏蔽 lane 读零行：行 s / 8+s 只含槽 s，两槽各乘自己的通道因子、ms 与路由权重后才相加。
4. 部分和按固定顺序 tree_sum：同输入的输出逐位确定。
5. 屏蔽槽（id −1）的权重读到 0；H5120 只去重 Gate/Up 的路径里没人写它的 mid 行，mq / ms 由它量化而来（可为任意值，含 NaN）：
   按不变量 3 只进它自己的输出行，再由 select 丢弃，不会混进同一 MFMA 的另一槽。

**资源**：LDS = (2·W·轮数 + 1)·I B + 128·W B + 96 B，TP2 topk11 约 4.5 KiB；
每 lane 偏移是 32 位，w2 总字节数加一个 expert 须 ≤ 4 GiB（否则 host 改用核内量化版）。

**roofline 与分解**（最终代码（M12 复核）bench 中位数；诊断：消融、冷权重 ATT、I 扫描）
- memory bound；routed 7 次 35–67% 线（中位 47%）、SHARED 变体（折叠 decode，先读 out 再相加）9 次 45–65%（60%）；实测/① 1.39–1.82 / 1.41–1.80，
  到线 0、≤ 1.10×① 0。① = 包络 + 0.8 µs。
- 分解（消融，µs，同 Gate/Up decode 的六项；本 kernel 不在核内量化）：

| case | 官方 | ① | 空 kernel | 序言 / 收尾 | 核内量化 | 权重流 | MFMA + A 读 | FP4 解码 | lab / 官方 | 固定（占 kernel） | 主循环 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ds_tp4 M4 | 15.57 | 11.07 | 2.64 | 2.18 | −0.01 | 8.03 | 1.91 | 1.00 | 1.01 | 4.81（31%） | 3.41 TB/s |
| tp4 M16 | 20.29 | 11.17 | 3.80 | 5.07 | 0.00 | 10.09 | 0.41 | 0.98 | 1.00 | 8.87（44%） | 3.29 TB/s |
| ds_layer_tp4 M10（SHARED） | 35.42 | 22.46 | 4.35 | 4.31 | 0.14 | 18.16 | 4.39 | 3.09 | 0.97 | 8.80（26%） | 3.48 TB/s |
| ds_layer_tp8 M10（SHARED） | 21.23 | 14.01 | 4.35 | 3.75 | 0.43 | 10.91 | 0.36 | 1.59 | 1.01 | 8.53（40%） | 3.96 TB/s |

- 到 ① 的差距（16 次合计 107 µs）：固定开销 49%（同几何空 kernel 2.1–4.4 µs 加序言 / 收尾）、MFMA + A 读 23%、FP4 解码 22%、权重流 7%。
- 访存延迟受限：冷权重 ATT（DS M4）VALU 发射 65%、停顿 VMEM 58%，首条 MFMA 前 184 条指令、1.5 µs；I 扫描 T = 4.40 + n × 1.187 µs（3.50 TB/s）；
  VGPR 60–70 → 6.75–7.5 wave/SIMD；DS TP8 M6–10 的 SHARED 变体主循环已到 3.8–4.0 TB/s，差距约 2/3 是固定开销。
- 核对：lab / 官方 16/16 在 0.97–1.03；routed T = 3.49 + 0.093·G/80 + 22.90·MB/80（G = WG × 轮数，3.49 TB/s，R² 0.998）7/7，SHARED
  1.84 + 0.134·G/80 + 24.55·MB/80（3.26 TB/s，R² 0.974）8/9——mtp_layer_tp4 M8 +12%：topk 3 时每 WG 2 个 wave × 1 轮，落在单 WG 串行链的延迟区间。
- 订正：“VALU 发射 78%”是权重留在 MALL 的热读；冷读下只有 65%、访存延迟受限，解码只占 kernel 3–9%。
- 剩余差距：固定开销（差距的一半）——少发 WG（每 WG 更多轮槽对）或与 Gate/Up 合一（②）。

## 行量化 decode（[decode_a8w4.py](decode_a8w4.py#L883)）
槽对 Down 量化 mid（f32 [M·topk, I]），M·topk·I/16 ≥ 2560 时（只有 H ≥ 4096 的 decode 档到得了）与折叠 shared 时量化 x（bf16 [M, H]）；每行一次倒数加 FMA
修正（quant_fast：bf16 一次、f32 两次，fast_ok 之外逐元素 IEEE 除法），字节与 [quant_a8w4.py](quant_a8w4.py) 逐位一致。
一行超过 256 个 16 B 片的 bf16 行（H > 2048 的 x）改为一行一个 4-wave WG（`SPLIT`）：线程 t 读片 t + 256m，4 个 wave 的 max 经 LDS
red[4] 与一次 barrier 合成整行 amax，其余相同；否则一个 wave 要串行处理整行（H5120 每 lane 80 个值，1763 条 VALU）。
A/B：H5120 的 x 3.76 → 3.00 µs。

**Gluon 风格**
```python
# grid = ⌈rows/4⌉，256 线程：每个 wave 一行（SPLIT：grid = rows，每个 WG 一行）
# 放置：不用 LDS（SPLIT 只用 16 B 的 red）；lane 读 16 B 片 l + 64m 进 VGPR（SPLIT：线程 t 读 t + 256m），行内 max 用 DPP + readlane
@gluon.jit
def a8w4_row_quant_decode(x, q, scale, rows):        # x：bf16 [M, H] 或 f32 mid [M·TOPK, I]
    r = 4 * gl.program_id(0) + wave_id()             # 行号 ≥ rows 的 wave 不读不写
    v = cdna3.buffer_load(x[r, :])                   # 越过行尾的 lane 重读最后一片（不改 amax）
    amax = wave_max(gl.abs(v))
    s = row_scale(amax)
    q_r = quant_fast(v, s, 1 if bf16 else 2) if fast_ok(amax) else to_fp8(gl.clamp(v / s, -240, 240))
    cdna3.buffer_store(q_r, q[r, :])                 # 与 a8w4_row_quant_fp8 逐位一致
    cdna3.buffer_store(s, scale[r])                  # lane 0 写
```

**任务划分**
| 层级 | 形状 / 数量 | 负责的数据 |
|---|---|---|
| grid | ⌈rows/4⌉（SPLIT：rows） | 4 行（SPLIT：1 行） |
| CTA（256 线程） | 4 个 wave | 每 wave 1 行（rows 以外的 wave 不读不写）；SPLIT：4 个 wave 分一行 |
| lane | 16 B 片 l + 64m（SPLIT：t + 256m） | bf16 8 个、f32 4 个元素 |

**流水线**
```text
lane 读 16 B 片 l + 64m（越过行尾的 lane 重读最后一片，不改 amax）
lane 内 max|x| → DPP 4 步 + readlane 4 行得整行 amax（SPLIT：各 wave 的 max → LDS red[wave]，barrier，4 个取 max）；
scale = amax / 240（IEEE，0 取 1）
fast_ok：r = 1/scale（一次 IEEE 除法），q = RN(x·r) + bf16 一次、f32 两次 FMA 修正；否则 q = x/scale（IEEE）
q clamp ±240 → cvt_pk_fp8（RNE；两次转换写同一 dword）→ -0 改 +0（一次管 4 字节）→ 每 4 个打包成 32 位字
有效片写回：bf16 每片 8 B、f32 每片 4 B；lane 0（SPLIT：tid 0）写 scale
```
关键代码：[读片](decode_a8w4.py#L924)、[scale](decode_a8w4.py#L947)、[写回](decode_a8w4.py#L963)、[-0 处理](decode_a8w4.py#L203)。

**资源**：不用 LDS（SPLIT：16 B）。

**roofline 与分解**（最终代码（M12 复核）bench 中位数；诊断：消融、同几何空 kernel、spacer、ISA）
- memory bound，但只搬 0.04–0.17 MB（0.4–1.7% 线，占线无意义）：时长就是 T0 地板，① = 冷读包络 2.56 µs。mid 16 次 2.40–4.06 µs，13 次 ≤ 1.10×①；
  x（一行一个 4-wave WG）3 次 2.98–3.02 µs（1.16–1.18×①）。
- 分解（lab，µs）：同几何空 kernel 1.20–1.28 + 序言 / 收尾（一次读写往返）1.2–2.5 + 量化 0.1–0.5（x 0.3–0.5，一行由 4 个 wave 分担）。
- 双峰：紧跟 ≥ 864 个 WG 的大 Gate/Up 时 3.8–4.1 µs，否则 2.4–2.8；在两者之间插一个 spin kernel，行量化就回到 2.36 µs——多出的 0.6–1.5 µs 是前一个
  kernel 收尾记到它头上，不是它本身。核对：除这 3 次慢峰与 3 次快峰（共 6 次 >10%）外，T = 2.55 + 0.0052·行 µs 在 10% 内（与行数几乎无关）。
- 剩余差距：x 0.4–0.5 µs/次；只有并进相邻 kernel（②，末节）才能省掉整个 T0。

## 混合 Gate/Up decode：shared FP8 作末路（Gate/Up decode 的 `SHARED` 形态，[decode_a8w4.py](decode_a8w4.py#L1208)）
与逐路由形态是同一个 kernel（`compile_a8w4_gateup_decode_mixed`，名字同为 `a8w4_gateup_decode`，last_path 在 Down 之后记 `shared_mixed`）。
带 shared 的调用在 M ≤ `DECODE_SHARED_MIXED_MAX_M`（10）且 M·routed topk·I ≤ `DECODE_SHARED_MIXED_MAX_WORK`（10368）、routed 列在
decode 档、TOPK ≤ 16 时用，其余一律折叠（下文 shared 折叠一节）。按工作量而不按 M 划界：混合 kernel 每 token 的 wave 随 routed 列数
与 I 增长，折叠的 shared 链在侧流上与 routed 并行；整层 graph 同进程实测（混合 / 折叠）10368 及以下混合快（MTP TP8 M5–10
0.61–0.94×、MTP TP4 M5 / 6 0.85 / 0.90–0.96×、主干 TP8 M5 0.92×），主干 TP8 M6（11520）与 MTP TP4 M7（12096）持平，主干 TP4 M4
（13824）起折叠快（混合 1.05–1.22×）；所以整层 DS TP4 到 M3、TP8 到 M5、MTP TP4 到 M6、MTP TP8 到 M10 走混合
（[`_mixed_decode`](../../../moe_a8w4.py#L3096)，档位只按 routed 列判断）：shared（topk_ids 的末列，id = E）和 routed 列在同一个 launch
里算 Gate/Up，接着混合 Down（下一节）在同一个 launch 里把每列加进 out，没有 side stream、没有最后相加。
shared 权重直接用 prepare 存的 `shuffle_weight(16,16)`：K%64 = 0 时它就是 `[N/16][K/64][4][16 行][16 B]`（routed 块的两倍字节、
K 自然序），lane 16g+n 一条 16 B 加载拿到行 n 的 K 组 g，字节直接作 MFMA 的 B（不读 delta、不查 LUT），每行 scale 代替通道因子。
shared 生效 = 末列为 E 且 ids[t,0] ≥ 0（ATOM 规则）；不生效时 buffer 记录数取 0，不读权重，mid 行为 0。

**Gluon 风格**
```python
# grid = (I/16, M·(TOPK+1))，256 线程（4 个 wave）；TOPK 列 = R 个 routed 列 + 末列 shared；token t 的 grid 行 t·(TOPK+1)+s：
#   s < R 为 routed 路由（同逐路由 Gate/Up），s = R、R+1 是 shared 的两半 h（各 8 个 gate 行与同号 8 个 up 行 = 一条 MFMA 的
#   16 列），这样每个 WG 读的字节数与 routed 的相同
# 放置：同逐路由 Gate/Up：x 行（H 个 fp8）在 LDS，4 个 wave 共读；权重 global → VGPR，序言先发前 GATEUP_PREFETCH_PAIRS = 6 条
#       16 B（每 lane 共 H/256 条，两类 WG 是同一组加载指令，只是描述符与偏移按 WG 选），其余在主循环里每消耗一条补发一条
#       （两个分支各自补发；shared 分支不补发 delta）；LUT 在 LDS（routed 用）；4 个 wave 的部分和经 LDS 相加
@gluon.jit
def a8w4_gateup_decode(x, topk_ids, w1, w1_delta, w1_scale, shared_w1, shared_s1, mid):   # SHARED 形态
    j, y = gl.program_id(0), gl.program_id(1)
    token, s, w = y // (TOPK + 1), y % (TOPK + 1), wave_id()
    h = s - R                                        # shared 的哪一半（s ≥ R 时）
    xr = cdna3.buffer_load(x[token, :])              # 先发（不依赖 id）：线程 t 读 bf16 对 t + 256m
    if s >= R:                                       # 分支：shared WG 两个 id 一起发，routed WG 只等自己的 id
        live = topk_ids[token, R] == E and topk_ids[token, 0] >= 0
        rows = 16 * j + 8 * h + gl.arange(0, 8)      # lane 16g+n：n < 8 取 gate 行 rows[n]，n ≥ 8 取 up 行 I + rows[n−8]
        Q = H // 256                                 # 本 wave 管 K 的第 w 个四分之一：Q 个 64-K 块，每块每 lane 16 B
        wr = [cdna3.buffer_load(shared_w1[gate / up 行, 64 * (w * Q + p):64 * (w * Q + p + 1)]) for p in range(Q)]
        cs = shared_s1[rows], shared_s1[I + rows]    # tid < 8 且 live 才读
    else:
        expert = topk_ids[token, s]; live = expert >= 0
        wr, deltas, cs = 逐路由 Gate/Up 的块对加载与通道因子      # w%2 管 gate / up，w//2 管 K 的前后半
    # 不 live：权重与 delta 的 buffer 记录数取 0（读到 0、不访存），cs 不读（0），于是 mid 行为 0
    red.index(w).store(wave_max(gl.abs(xr))); gl.barrier()   # barrier 保护 4 个 wave 的 max
    amax = gl.max(red.load(…)); sx = row_scale(amax)
    xl.store(quant_fast(xr, sx, 1) if fast_ok(amax) else to_fp8(gl.clamp(xr / sx, -240, 240)))
    gl.barrier()                                     # x 行写完 LDS 才可读
    if s >= R:
        acc = gl.zeros([16, 16], f32)                # A 的 16 行相同（x 的 K 组 g），每个输出行都是列 n 的全组和
        for p in range(Q):
            acc = cdna3.mfma(xl.load(A 操作数布局)[64 * (w * Q + p):…], wr[p], acc)   # 每块 2 条
        part.index(w).store(acc[0]); gl.barrier()    # barrier：part 写完才读
        g, u = tree_sum(part[:, :8], axis=0), tree_sum(part[:, 8:], axis=0)   # tid < 8：4 个 K 四分之一相加
        mid[token, R, rows] = swiglu(g * cs[0] * sx, u * cs[1] * sx)
    else:
        mid[token, s, 16 * j:16 * j + 16] = 逐路由 Gate/Up 的主循环与收尾(xl, wr, deltas, cs, sx)
```

**任务划分**（数字按 DS TP4：H5120、I576、TOPK 7）
| 层级 | 形状 / 数量 | 负责的数据 |
|---|---|---|
| grid | (I/16, M·(TOPK+1)) = (36, 8M) | x：16 个通道块 j；y：token 的 R 条 routed 路由与 shared 两半 |
| CTA（256 线程） | 4 个 wave | routed：32 行 × 全部 H；shared：8 个 gate 与 8 个 up 行 × 全部 H |
| wave（routed） | w%2：gate / up；w/2：K 前后半 | 16 行 × H/2（20 个块对） |
| wave（shared） | w：K 的第 w 个四分之一 | 16 行 × H/4（20 个 64-K 块） |
| lane（shared） | l = 16g + n | 行 n（n < 8 gate、≥ 8 up）的 K 组 g，每块 16 B |
| K 步 | routed 块对；shared 64-K 块 | 块对 4 条、块 2 条 MFMA 16x16x32 |

**流水线**
```text
序言
  tid ≤ 11：LUT → LDS；发 x 行加载（线程 t 读 bf16 对 t + 256m，H5120 每线程 10 对）
  shared WG：读 ids[t, R]、ids[t, 0] → live；routed WG：读 ids[t, s] → live；按 WG 选权重描述符与偏移
  for p < 6（sched_barrier 固定顺序）：p 偶时 delta 8 B（shared 的记录数为 0，读到 0）；权重 16 B（其余在主循环里补发）
  tid < 16（shared 为 tid < 8）且 live：通道因子 / 行 scale 的 gate、up 值
x 行 → LDS xq
  lane 内 max|x| → DPP 4 步 + readlane → LDS red[wave]；barrier；scale = max(red) / 240（IEEE，0 取 1）
  fast_ok：r = 1/scale（一次 IEEE 除法），q = RN(x·r) + 一次 FMA 修正；否则 q = x/scale（IEEE）
  两个 bf16 对共用一个 cvt_pk_fp8 dword（第二次写高半字），-0 修正一次管 4 字节 → 每对 2 B 写 LDS；barrier
主循环
  routed：同逐路由 Gate/Up（块对、LUT 解码、每块对 4 条 MFMA）
  shared：p < H/256：xop = LDS xq 第 w·H/256 + p 块、K 组 l/16 的 16 B；MFMA × 2：acc += xop[c] · raw[p][c]
收尾
  shared：lane < 16 的 acc[0] → LDS part[w]；barrier；tid < 8：gate = Σ_w part[w][tid]、up = Σ_w part[w][8 + tid]
          × 行 scale × x scale → [截断] → silu · up → f32 写 mid[t, R, 16j + 8h + tid]
  routed：同逐路由 Gate/Up → mid[t, s, 16j + tid]
```
关键代码：[x 行加载](decode_a8w4.py#L1354)、[按 WG 选描述符](decode_a8w4.py#L1392)、[权重加载](decode_a8w4.py#L1441)、
[行 scale 与通道因子](decode_a8w4.py#L1455)、[x 行量化](decode_a8w4.py#L1474)、[主循环](decode_a8w4.py#L1507)、[收尾](decode_a8w4.py#L1544)、
[快速除法](decode_a8w4.py#L1040)、[x 行暂存](decode_a8w4.py#L1145)。

**命名与不变量**：R routed 列数（TOPK − 1）；SLOTS = TOPK + 1 每个 token 的 grid 行；half 是 shared 的哪 8 个通道；PAIRS 每 lane 的
16 B 加载数（H/256）；S_BLOCK 一个 16 行 × 64-K 的 FP8 块（1024 B）；S_UP 从 gate 行块到同号 up 行块的字节距离。
1. x 行加载先于 id 与权重加载发出；两类 WG 的权重加载是同一组指令（每 lane PAIRS 条 16 B、soffset 步长 1024 B）。
2. shared 生效 = 末列 E 且首列 ≥ 0；不生效时权重记录数为 0、行 scale 不读，mid 行为 0（屏蔽的 routed 路由同逐路由版）。
3. x 行的 FP8 字节与逐值 IEEE 除法逐位相同（一次修正；行最大值越界退回除法）；写完 LDS 后 barrier 才进主循环。
4. shared 只用 lane < 16 的 acc[0]（各输出行相同）；4 个 wave 的部分和按固定顺序 tree_sum，同输入的输出逐位确定。

**快速除法**：两个混合 kernel 在每 CU ≥ 2 个 WG 时受 VALU 限制，逐值 IEEE 除法（约 11 条）占 x 行量化的大半（routed Gate/Up
wave 约 1/3 的 VALU）。混合 kernel 每行只做一次 IEEE 除法求 r = RN(1/scale)，每值 q = RN(v·r) 再用 FMA 修正 q += (v − q·scale)·r：
Gate/Up 一次（BF16 x 对全部 BF16 行最大值穷举，FP8 字节与除法相同），Down 两次（第一次得忠实舍入、第二次得正确舍入）。
行最大值不在 [2^-60, 2^127) 且不为 0 时仍逐值除（太小的行余数会下溢）。两个 kernel 的逐路由形态与 decode 的行量化 kernel 也用这种量化。

**资源**（H5120 各形状相同）：102 VGPR（只先发 6 条 16 B，每 SIMD 4 个 wave；全部先发时 155、3 个 wave），LDS 5744 B
（xq 5120、part 512、red 16、LUT 96）。shared 拆两半让每个 WG 的字节数相同；代价是 WG 数从 R·I/16·M 增到 (R+2)·I/16·M
（DS TP4 M1：288 个，超过每 CU 3 个 WG 的 240 个槽）。

**roofline 与分解**（最终代码（M12 复核）bench 中位数；诊断：消融、冷权重 ATT、graph lab 与 ATT 时钟、H 扫描）
- memory bound（routed + shared 的最少字节）；19 次 28–59% 线（中位 48%），实测/① 1.35–1.89（中位 1.65），到线 0、≤ 1.10×① 0。① = 包络 + 0.8 µs。
- 分解（消融，µs，同 Gate/Up decode 的六项）：

| case | 官方 | ① | 空 kernel | 序言 / 收尾 | 核内量化 | 权重流 | MFMA + A 读 | FP4 解码 | lab / 官方 | 固定（占 kernel） | 主循环 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ds_layer_tp4 M1 | 11.59 | 8.56 | 1.85 | 2.13 | 0.75 | 6.29 | −0.26 | 1.24 | 1.04 | 4.73（39%） | 3.41 TB/s |
| mtp_layer_tp8 M1 | 7.62 | 5.04 | 1.74 | 1.81 | 0.51 | 2.99 | 0.68 | 0.15 | 1.03 | 4.06（52%） | 2.23 TB/s |
| mtp_layer_tp4 M6 | 29.04 | 15.75 | 2.49 | 3.82 | 2.61 | 16.64 | 0.62 | 3.01 | 1.01 | 8.92（31%） | 2.93 TB/s |

- 到 ① 的差距（19 次合计 135 µs）：固定开销 40%、FP4 解码 29%、权重流超出包络 26%（推测：shared 的 FP8 块与 routed 的 FP4 块每字节的 VALU / MFMA 量不同，
  同一网格里流不均）、MFMA + A 读 5%。
- 每 64-K 步 VALU 32–33 拍对 MFMA 24 拍（shared 半块）；VGPR 102 → 4 wave/SIMD；冷权重 ATT（DS 层 M1）VALU 发射 54%、首条 MFMA 前 437 条指令、
  2.4 µs，延迟受限。graph 连续重放下比 eager 慢 2–13%（M3–10；M1 ≈ 0）：时钟 1.57 对 1.84 GHz，每 wave 周期数不变（整层墙钟见末节）。
- 核对：lab / 官方 19/19 在 0.98–1.04；T = 4.29 + 1.309·WG/80 + 10.10·MB/80（R² 0.997，WG 数与字节在固定 H 下共线，c1 / c2 不可分）19/19 ≤ 10%；
  冻结参数残差 −5…+11%（中位 0%），同一特征下没有系统性变快。
- 剩余差距：固定开销（改法同 Gate/Up decode）与解码（已在下限，见文首「解码的下限」）；每 WG 两个通道块在混合形态实测 0.94–1.16×，不用。

## 混合 Down decode：shared FP8 作末 wave（Down decode 核内量化版的 `SHARED` 形态，[decode_a8w4.py](decode_a8w4.py#L1999)）
与逐路由形态是同一个 kernel（`compile_a8w4_down_decode_mixed`，名字同为 `a8w4_down_decode`）；下面只写 shared 那个 wave 的差别。
混合 Gate/Up 之后的 Down：每个 WG 算一个 token 的 32 个输出通道（行块对），每个路由列一个 wave（DS 7 个、MTP 4 个，与 M 无关），
最后一个 wave 读 shared 的 FP8 Down；TOPK + 1 是 4 的倍数且放得下时（DS：8 个 wave）shared 列拆给两个 wave（见下「shared 列拆分」）。
每个 wave 独立跑完自己那一列（自己的 LUT 副本与 LDS 行，量化与 MFMA 之间只有 wave 级
fence），所以全部 wave 先发权重加载，整个 WG 只在求和前 barrier 一次。[down_decode_mixed_fits](decode_a8w4.py#L1191)：K%64 = 0、
2 ≤ TOPK ≤ 16、每个 wave 的 mid 行、部分和与 LUT 副本放得进 LDS。

**Gluon 风格**
```python
# grid = (H/32, M)，64·TOPK 线程（TOPK 个 wave）；wave w 管第 w 列（w = R = TOPK − 1 是 shared）
# 放置：每个 wave 自己的 mid 行（f32）global → VGPR，wave 内量化后写 LDS mq[w]、按 A 操作数布局读回（只有本 wave 读，
#       wave 级 fence 代替 barrier）；routed 权重每块每 lane 16 B（行块对，同逐路由形态），shared 每块每个行块 16 B，
#       global → VGPR，序言一次发出（全部块；graph 下比只先发 3 块快 0–3%）；
#       LUT 每个 wave 一份；TOPK 个 wave 的部分和经 LDS 相加后直接写 bf16 out
@gluon.jit
def a8w4_down_decode(mid, topk_ids, topk_weight, w2, w2_delta, w2_scale, shared_w2, shared_s2, out):   # SHARED 形态
    j, token, w = gl.program_id(0), gl.program_id(1), wave_id()
    n = 16 * j + gl.arange(0, 16)
    expert, tw, first = topk_ids[token, w], topk_weight[token, w], topk_ids[token, 0]
    lut.index(w).store(LUT 表)                       # lane ≤ 11 写本 wave 的副本
    if w == R:                                       # 两个分支各自先发 mid 行（不依赖 id；shared 用常数行号）
        mr = cdna3.buffer_load(mid[token, R, :])
        live = expert == E and first >= 0
        wr = [[cdna3.buffer_load(shared_w2[行块 2j+b, 64 * kb:64 * kb + 64]) for kb in range(I // 64)]
              for b in (0, 1)]                       # 行块步长按补零的 KP；每块每个行块一条 16 B
        cs = shared_s2[两个行块的 n]
    else:
        mr = cdna3.buffer_load(mid[token, w, :]); live = expert >= 0
        wr, deltas, cs = 逐路由形态的加载(expert)     # 行块对：每 64-K 块每 lane 16 B，每 4 块一条 delta 8 B
    # 不 live：权重、delta、因子都经记录数为 0 的 buffer 视图读到 0、不访存
    amax = wave_max(gl.abs(mr)); s = row_scale(amax)
    mq.index(w).store(quant_fast(mr, s, 2) if fast_ok(amax) else to_fp8(gl.clamp(mr / s, -240, 240)))
    wave_fence()                                     # 本 wave 写完 mq[w] 再读；不发指令
    acc = gl.zeros([2, 16, 16], f32)                 # shared：两个行块；routed：两行（h，同逐路由形态）
    for kb in range(I // 64):                        # 每块 4 条 MFMA；shared 的字节直接作 B
        a = mq.index(w).load(A 操作数布局)[:, 64 * kb:64 * kb + 64]
        for b in (0, 1):
            acc[b] = cdna3.mfma(a, wr[b][kb] if w == R else decode(wr[kb], b, deltas, lut.index(w)), acc[b])
    part.index(w).store(gl.where(live, acc[·][0] * cs * s * tw, 0))   # select，不乘 0；32 个通道
    gl.barrier()                                     # 唯一的 WG barrier：TOPK 个部分和写完才合并
    out[token, 32 * j:32 * j + 32] = tree_sum(part.load(…), axis=0).to(bf16)   # RTE；直接写 out
```

**shared 列拆分**（`SPLIT`：TOPK + 1 是 4 的倍数且 TOPK + 1 个 wave 放得下，即 DS 的 TOPK 7 → 8 个 wave）：wave R 与 R+1 都读 shared 列
（id、路由权重、mid 行都取第 R 列），各自量化 mid 行写自己的 LDS 行 mq[w]，wave R+b 只读行块 2j+b 的 16 B、只算 acc[b]，
部分和照旧写 part[R, b·16 + 通道]——每个行块的 MFMA 序列与不拆时相同，输出逐位相同。shared 列读 FP8（routed 的 2 倍字节），不拆时
其余 wave 在求和前的 barrier 等它；拆开后每个 wave 的字节与 routed 列相同，8 个 wave 每 SIMD 2 个。A/B（同卡交替）：混合 Down
DS 层 M1–5 0.86–0.998×；MTP（TOPK 4 → 5 个 wave，每 SIMD 不均）拆开慢 1.04–1.07×，不拆。

**任务划分**（数字按 DS TP4：H5120、I576、TOPK 7）
| 层级 | 形状 / 数量 | 负责的数据 |
|---|---|---|
| grid | (H/32, M) = (160, M) | x：16 行通道块 2j、2j+1；y：一个 token |
| CTA（64·TOPK 线程） | TOPK 个 wave | 该 token 的全部列 |
| wave | w < R：routed 第 w 列；w = R：shared（拆分时 w = R、R+1 各管一个行块） | 该列的 32 行 × 全部 I（拆分时 shared 各 16 行） |
| lane | l = 16g + r | routed 同逐路由形态（行块对，每块 16 B）；shared 两个行块各自的行 r、K 组 g（各 16 B）；mid 列 l + 64u |
| K 步 | 64-K 块 | 4 条 MFMA 16x16x32（I576 为 9 块） |

**流水线**
```text
序言（每个 wave 各自进行）
  lane ≤ 11：本 wave 的 LUT 副本 → LDS；读本列 expert、路由权重与首列 id
  shared wave：发 mid 行（常数行号）→ 每块两个行块各 1 条 16 B 权重 → 两个行块的行 scale
  routed wave：发 mid 行 → 每块 1 条 dwordx4 权重（行块对；每 4 块前 1 条 delta dwordx2）→ 两行的通道因子（dwordx2）
wave 内量化本列 mid 行
  amax → scale；fast_ok：r = 1/scale，q = RN(v·r) + 两次 FMA 修正；否则 q = v/scale（IEEE）→ 逐字节写 LDS mq[w]；wave 级 fence
主循环 kb = 0 … I/64 − 1
  xop = LDS mq[w] 第 kb 块、K 组 l/16 的 16 B；shared：两个行块的 16 B 直接作 B；routed：LUT 解码 → 两行各 2 个 fp8 i64
  MFMA 16x16x32 × 4 → acc[0], acc[1]
收尾
  total = live ? acc[·][0] × 因子 × scale × 路由权重 : 0；lane < 16：两个 total → LDS part[w, 通道]；barrier
  tid < 32：TOPK 个部分和 tree_sum → bf16（RTE）→ out[token, 32j + tid]
```
关键代码：[LUT 副本](decode_a8w4.py#L1809)、[shared wave](decode_a8w4.py#L1826)、[routed wave 的量化](decode_a8w4.py#L1940)、
[部分和](decode_a8w4.py#L1978)、[求和](decode_a8w4.py#L1990)。

**命名与不变量**：KB / KBP 是 I 与 shared 补零后的 K（KP，128 的倍数）的 64-K 块数；R 是 shared 的 wave 号。
1. 两个分支各自先发 mid 行、shared 分支用常数行号：否则 LLVM 把两边相同的 abs-max 提到分支前，等 mid 返回才发权重加载。
2. 每个 wave 只读自己写的 mq 行与自己的 LUT 副本，量化与 MFMA 之间只有 wave 级 fence；整个 WG 只在部分和处 barrier 一次。
3. mid 行的 FP8 字节与逐值 IEEE 除法逐位相同（两次修正；行最大值越界退回除法）。
4. 屏蔽列与不生效的 shared 不读权重（记录数 0），贡献由 select 置零（它们的 mid 行与路由权重可以是任意值）；
   部分和按固定顺序 tree_sum，同输入的输出逐位确定。

**资源**：LDS = W·(I + 96) + 128·TOPK B（W = 拆分时 TOPK + 1，否则 TOPK；DS TP4 拆分 6272 B、MTP TP8 2176 B）；
VGPR MTP TP8 70（7 wave/SIMD）。范围见混合 Gate/Up 一节
（M ≤ 10 且 M·routed topk·I ≤ 10368；grid (H/32, M) 与 LDS 都与 M 无关，M5–10 用同一份编译结果）。

**roofline 与分解**（最终代码（M12 复核）bench 中位数；诊断：消融、冷权重 ATT、I 扫描、graph lab）
- memory bound；MTP（不拆）12 次 27–48% 线（中位 42%）、DS（shared 列拆给两个 wave）7 次 33–49%（43%）；实测/① 1.07–1.67 / 1.17–1.74，
  MTP TP8 M1 1.07 ≤ 1.10×①。① = 包络 + 0.8 µs。
- 分解（消融，µs，同 Gate/Up decode 的六项）：

| case | 官方 | ① | 空 kernel | 序言 / 收尾 | 核内量化 | 权重流 | MFMA + A 读 | FP4 解码 | lab / 官方 | 固定（占 kernel） | 主循环 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ds_layer_tp4 M1（拆） | 7.58 | 6.09 | 1.81 | 1.59 | 0.65 | 2.71 | 0.61 | 0.77 | 1.07 | 4.05（50%） | 3.19 TB/s |
| ds_layer_tp4 M3（拆） | 16.65 | 10.05 | 2.35 | 2.53 | 1.87 | 6.59 | 0.47 | 2.98 | 1.01 | 6.75（40%） | 3.24 TB/s |
| mtp_layer_tp8 M4 | 8.24 | 6.11 | 2.09 | 1.52 | 0.99 | 2.74 | 0.34 | 0.78 | 1.03 | 4.60（54%） | 3.40 TB/s |

- 到 ① 的差距（19 次合计 66 µs）：固定开销 59%、FP4 解码 39%、MFMA + A 读 12%、权重流 −10%（与序言重叠）。
- ISA：VALU 273 / 300 拍对 MFMA 96 / 128 拍（拆 / 不拆）；冷权重 ATT：拆分 M1 VALU 发射 52%、停顿 VMEM 31%，MTP M4 67%、VMEM 36%——
  延迟受限，首条 MFMA 前 276–327 条指令、1.5–2.2 µs；graph 连续重放下慢 0–8%（M3–10；M1 ≈ 0）。紧跟 Gate/Up 时多记 0.25–0.40 µs（spacer）。
- 核对：lab / 官方 19/19 在 1.01–1.08；MTP T = 2.27 + 0.007·WG/80 + 35.97·MB/80（2.22 TB/s，R² 0.998）、拆分 1.99 + 0.345·WG/80 + 30.64·MB/80（2.61 TB/s，
  R² 0.992），19/19 ≤ 10%；冻结参数残差 −11…+14%（中位 −2 / −3%），同一特征下没有系统性变快。
- 剩余差距：固定开销（序言与求和前的 barrier）——主要靠与 Gate/Up 合一（②）或少发 WG；削序言未验证。

## 去重计划与 x 行量化（[decode_dedup_a8w4.py](decode_dedup_a8w4.py#L185)）
只去重 Gate/Up 的 H5120 路径（8 ≤ M ≤ 10）的第一步：一次 launch 量化 x 的每一行（与 row_quant_decode 同算术、逐位一致），
并为每条路由写计划条目（格式见文首 plan，每组 2 条）；launcher 参数 `(x, xq, xs, topk_ids, plan, M)`，MAX_M 由 host 给
DECODE_WIDE_MAX_M。

**Gluon 风格**
```python
# grid = M·(1 + ⌈TOPK/4⌉)，256 线程：前 M 个 CTA 各量化 x 的一行，其余 CTA 的每个 wave 规划一条路由
# 放置：x 行 global → VGPR（每线程 16 B 片 t + 256m），行 amax 先在 wave 内、再经 LDS 的 4 个槽合并；规划时每个 wave
#       把全部 M·TOPK 个 expert id 按 64 条一段读进 VGPR（lane l 持有第 l + 64k 条），用 ballot 数同 expert 的路由
@gluon.jit
def a8w4_row_quant_plan(x, xq, xs, topk_ids, plan):
    b = gl.program_id(0)
    if b >= M:                                       # 规划：每个 token 用 ⌈TOPK/4⌉ 个 CTA，wave 管一个槽
        t, slot = (b - M) // ⌈TOPK/4⌉, ((b - M) % ⌈TOPK/4⌉) * 4 + wave_id()
        if slot < TOPK:
            r = t * TOPK + slot
            ids = topk_ids.flat[lane_id() + 64 * gl.arange(0, SEGS)]   # SEGS = ⌈MAX_M·TOPK/64⌉，越界为 −1
            e = topk_ids.flat[r]
            hit = [ballot(ids[k] == e) for k in range(SEGS)]           # 每段 64 位
            rank = Σ popcount(hit 中路由号 < r 的位); total = Σ popcount(hit)
            nxt = 路由号 r 之后的最低置位（从低段找起）；没有记 0x7FFFFFFF
            lead = rank % 2 == 0 and e >= 0           # 屏蔽路由（e = −1）也会配上越界的 −1，所以不让它领组
            plan[r] = [min(2, total - rank) if lead else 0, r, nxt, 0x7FFFFFFF]   # lane 0 写 16 B
    else:                                            # 量化第 b 行
        v = cdna3.buffer_load(x[b, :])               # 越过行尾的线程重读最后一片（不改 amax）
        red = gl.allocate_shared_memory(f32, [4], …)
        red.index(wave_id()).store(wave_max(gl.abs(v))); gl.barrier()   # barrier：4 个 wave 的 max 都写完才合并
        s = row_scale(gl.max(red.load(…)))
        xq[b, :] = quant_fast(v, s, 1) if fast_ok(amax) else to_fp8(gl.clamp(v / s, -240, 240)); xs[b] = s
```

**任务划分**
| 层级 | 形状 / 数量 | 负责的数据 |
|---|---|---|
| grid | M·(1 + ⌈topk/4⌉) | 前 M 个：x 的一行；其余：一个 token 的 4 条路由 |
| CTA（256 线程） | 4 个 wave | 一行的全部 H（H5120 640 片 16 B，第三轮只有前 128 个线程）或 4 条路由 |
| lane | 量化：16 B 片 t + 256m；规划：第 l + 64k 条路由的 id | MAX_M = 10、topk 6 时 SEGS = 1 |

**流水线**
```text
规划 CTA（b ≥ M）：wave 管路由 r：lane l 读第 l + 64k 条路由的 id（越界为 −1）；标量读 expert = ids[r]
  每段 ballot(id == expert) → rank、total → 找下一个成员 → lane 0 写 plan[r]（16 B）
量化 CTA（b < M）：线程读 x 行的 16 B 片 t + 256m → lane 内 max → wave_max → LDS red[wave]；barrier
  scale = max(red)/240（0 取 1）；q = quant_fast(x, scale, 1)（fast_ok 之外 clamp(x/scale)，IEEE）→ RNE fp8 → 每片 8 B 写 xq；tid 0 写 xs
```
关键代码：[规划一条路由](decode_dedup_a8w4.py#L130)、[量化分支](decode_dedup_a8w4.py#L235)。

**命名与不变量**：PW = ⌈TOPK/4⌉ 每个 token 的规划 CTA 数；SEGS 规划的 ballot 段数；_NONE = 0x7FFFFFFF 表示没有后续成员。
1. 规划 wave 只读 topk_ids、只由 lane 0 写 plan[r]；越界的路由号读 −1，不会与任何 expert ≥ 0 相同；屏蔽路由（−1）
   与它们相配，所以条数固定为 0：不领组、也不进任何组，去重的 Gate/Up 不算它。
2. SEGS 编译期固定（MAX_M 由 host 给 DECODE_WIDE_MAX_M，H5120 的 decode 档不超过它）：M > MAX_M 时 ballot 段不够，计划出错。

**资源**：LDS 16 B（4 个 wave 的 amax）；不用 MFMA。

**roofline 与分解**（最终代码（M12 复核）bench 中位数；诊断：消融、同几何空 kernel）
- memory bound；7 次 3.28–3.50 µs，1.28–1.37×①（① = 冷读包络 2.56 µs），与行数几乎无关（T = 3.21 + 0.020·行 µs）。
- 分解（lab，µs）：同几何空 kernel 1.21–1.24 + 序言 / 收尾 1.6–1.9 + x 量化与每路由 ballot 排名 0.5–0.8（单 wave 串行）。
- 剩余差距：0.7–0.9 µs/次；只有并进相邻 kernel（②，末节）才能省掉整个 T0。

## A8W4 Gate/Up decode 去重（[decode_dedup_a8w4.py](decode_dedup_a8w4.py#L531)）
H5120 只去重 Gate/Up 的路径（8 ≤ M ≤ 10）里代替逐路由 Gate/Up：grid 与逐路由版相同，但只有组首路由的 CTA 计算，一次读该
expert 的 16 行块，算组内 ≤ 2 条路由（两个 token 选同一 expert 时权重只读一次）。组大小 GROUP = 2、4 个 wave 是模块常量。

**Gluon 风格**
```python
# grid = (I/16, M·TOPK)，256 线程（WAVES = 4）；GROUP = 2
# 放置：组员 token 的 fp8 x 行 global → LDS [GROUP, H+16]，A 操作数按块对布局从 LDS 读（各 wave 读自己的 K 段）；
#       权重 global → VGPR：序言发出本 wave 那段 K 的全部块对，topk·I ≥ DECODE_DD_GATEUP_PREFETCH_MIN_TOPK_I（3072：主干 TP4）
#       时只先发 P = GATEUP_PREFETCH_PAIRS = 6 个、主循环每消耗一个补发一个；LUT 在 LDS；部分和经 LDS 跨 wave 相加
@gluon.jit
def a8w4_gateup_decode_dd(xq, xs, topk_ids, plan, w1, w1_delta, w1_scale, mid):
    j, route = gl.program_id(0), gl.program_id(1)
    count, members, expert = plan[route, 0], plan[route, 1:1 + GROUP], topk_ids.flat[route]
    # 上面三个标量加载与 kernarg 用空 asm 钉在分支前一起发出（否则 LLVM 把它们下沉进分支，变成几轮串行访存）
    if count == 0: return                            # 非组首：本路由由组首的 CTA 一起算
    w = wave_id()
    rb = (w % 2) * (I // 16) + j                     # w%2：gate / up 的 16 行块
    kb0 = (w // 2) * KB_PART                         # w//2：K 前半 / 后半（H/64 个 64-K 块分 2 段）
    xl = gl.allocate_shared_memory(fp8, [GROUP, H + 16], …)   # 行距 H+16
    xr = cdna3.buffer_load(xq[members // TOPK, :])   # 组员的 x 行先发（不等权重）；count 以外的行读到 0
    wr = [cdna3.buffer_load(w1[expert, rb, 64 * (kb0 + 2 * p):64 * (kb0 + 2 * p + 2)])   # 块对 p：每 lane 16 B；
          for p in range(P)]                         #   每两对先发一条 delta 8 B；共 PAIRS = KB_PART/2 对
    sx, cg, cu = xs[组员 token], w1_scale[expert, 16 * j + t], w1_scale[expert, I + 16 * j + t]   # tid < GROUP·16
    xl.store(xr); gl.barrier()                       # barrier：x 行写完才可读（LUT 表也在此前写好）
    acc = gl.zeros([2, 16, 16], f32)                 # h = 0/1：lane 持有的两个权重行
    for p in range(PAIRS):                           # 第 p 对只等自己的加载
        if 0 < p and p + P - 1 < PAIRS: wr.append(cdna3.buffer_load(w1[expert, rb, 块对 p + P − 1]))   # 补发
        a = xl.load(块对 A 布局)[:, 64 * (kb0 + 2 * p):64 * (kb0 + 2 * p + 2)]   # A 行 m 与 8+m 都取组员 m % GROUP
        for h in gl.static_range(2):
            acc[h] = cdna3.mfma(a, decode(wr[p], h, lut), acc[h])
    # acc[h] 的行 m 列 0–7 与行 8+m 列 8–15（m < GROUP）是组员 m 的两半 K 组，写 LDS；其余行是重复的组员，丢弃
    part = gl.allocate_shared_memory(f32, [4, 2, GROUP, 16], …)
    part.index(w).store(acc 的有效行); gl.barrier()  # barrier：各 wave 的部分和写完才相加
    # tid < GROUP·16：组员 m = t // 16、通道 16j + t%16（= 2c + h）：列 c 与 c+8 相加得全 K，偶数 wave 是 gate、奇数是 up
    g = (part[0, h, m, c] + part[0, h, m, c + 8]) + (part[2, h, m, c] + part[2, h, m, c + 8])   # gate：wave 0 + 2
    u = (part[1, h, m, c] + part[1, h, m, c + 8]) + (part[3, h, m, c] + part[3, h, m, c + 8])   # up：wave 1 + 3
    mid[members[m], 16 * j + t % 16] = swiglu(g * cg * sx[m], u * cu * sx[m])   # f32；求和顺序同逐路由版（逐位相同）
```

**任务划分**（H5120；I 指补零后的值）
| 层级 | 形状 / 数量 | 负责的数据 |
|---|---|---|
| grid | (I/16, M·topk) | x：16 个 gate 通道块 j 与同号 up 块；y：一条路由（只有组首计算） |
| CTA（256 线程） | 4 个 wave | 一组 ≤ 2 条路由 × 32 行权重 × 全部 H |
| wave | w%2：gate / up；w/2：K 前半 / 后半 | 16 行 × H/2：20 个块对 |
| lane | 块对中第 l/32 块的行 2(l%8)、+1，K 组 (l%32)/8，共 16 B | A 取组员 (l%8) mod GROUP 的同段 x |
| K 步 | 块对 | 4 条 MFMA 16x16x32（2 行 × 2 个 K32），组内各路由共用 |

**流水线**（不分 tile：序言发出前 P 个块对（P = 全部或 6），主循环按序消费、需要时每步补发一个；无双缓冲）
```text
序言
  tid ≤ 11：LUT → LDS；标量读 expert、plan[route]（条数、组员）与 kernarg，pin 在分支前（一轮标量访存）；条数 0 → 退出
  发组员 x 行：线程 t 读第 t + 256·u 片 16 B（组员 m = 片号 / (H/16)，m ≥ 条数的读到 0）
  发本 wave 的前 P 个块对：每块对 1 条 dwordx4，每两对 1 条 delta dwordx2（sched_barrier 固定顺序）
  tid < GROUP·16：组员 token 的 xs、通道因子（gate、up）
x 片 → LDS [组员, H+16]；barrier
主循环 p = 0 … PAIRS−1（第 p 对只等自己的加载）
  p ≥ 1 且 p + P − 1 < PAIRS：先补发块对 p + P − 1（偶数时连同 delta）
  xop = LDS 组员 (l%8)%GROUP 行、第 kb0+2p+l/32 块、K 组 (l%32)/8 的 16 B
  每行 h：LUT[delta 字节] → 解码 → MFMA × 2（两个 K32）：acc[h] += xop · w[h]
收尾
  lane < 32 的行 m 列 0–7、lane ≥ 32 的行 8+m 列 8–15（m < GROUP）→ LDS part[wave, h, m]；barrier
  tid < GROUP·16：各 wave 的列 c + 列 c+8 → gate = wave 0 + 2、up = wave 1 + 3 → × 通道因子 × xs → [截断] → SiLU(gate)·up
  → f32 写 mid[组员路由, 16j + t%16]（条数以外的线程不写）
```
关键代码：[组首判断](decode_dedup_a8w4.py#L621)、[x 行与权重](decode_dedup_a8w4.py#L402)、[主循环](decode_dedup_a8w4.py#L471)、
[收尾](decode_dedup_a8w4.py#L487)、[pin](decode_dedup_a8w4.py#L76)、[host 分派](../../../moe_a8w4.py#L1402)、
[H5120 路径](../../../moe_a8w4.py#L1274)。

**命名与不变量**：count / members / expert 组首条目与本路由的 expert；G = GROUP = 2；XS = H+16 LDS 行距；KB_PART 本 wave 的 64-K 块数；
P = PREFETCH 序言先发的块对数（全部或 6）；
em = t//16、cr = t%16 收尾线程的组员与通道行 2m'+h。
1. 条数、组员、expert 与 kernarg 的标量加载由 _pin 钉在分支前一起发出；非组首 CTA 在发任何向量加载之前退出。
2. 组员 x 行先于权重加载发出（不依赖 expert）；条数以外的组员读到 0、不分支；第 p 个块对只等自己的加载，同一时刻在途 ≤ P 个。
3. x 片写 LDS 后一次 barrier 才进主循环；部分和写 part 后一次 barrier，tid < GROUP·16 才合并。
4. 每个组员的输出与逐路由 Gate/Up 逐位相同（K 两半的部分和、相加顺序都相同）。

**资源**：LDS = 2·(H+16) B + 1 KiB（part）+ 96 B LUT（H5120 约 11.4 KiB）；每 lane 至多 P 条 16 B 权重加载同时在途（全部先发为 20 条）。

**roofline 与分解**（最终代码（M12 复核）bench 中位数；诊断：消融、冷权重 ATT、ISA）
- memory bound（字节按唯一 expert 计）；7 次 59–71% 线（中位 65%，decode 里离线最近），实测/① 1.46–1.61（中位 1.53），到线 0、≤ 1.10×① 0。
  ① = 包络 + 0.8 µs。
- 分解（消融，µs，同 Gate/Up decode 的六项）：

| case | 官方 | ① | 空 kernel | 序言 / 收尾 | 核内量化 | 权重流 | MFMA + A 读 | FP4 解码 | lab / 官方 | 固定（占 kernel） | 主循环 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ds_tp4 M8 | 51.27 | 34.45 | 3.12 | 6.23 | 0.01 | 30.94 | 3.35 | 6.31 | 0.97 | 9.36（19%） | 3.48 TB/s |
| ds_layer_tp4 M10 | 60.85 | 41.69 | 3.44 | 7.58 | 0.07 | 37.30 | 4.12 | 7.39 | 0.98 | 11.09（19%） | 3.54 TB/s |
| mtp_layer_tp4 M8 | 26.52 | 16.45 | 2.27 | 3.84 | −0.01 | 14.14 | 1.36 | 5.16 | 1.01 | 6.10（23%） | 3.04 TB/s |

- 到 ① 的差距（7 次合计 99 µs）：FP4 解码 43%、固定开销 36%（非组首的 WG 读完 plan 就退出，但都要派发）、MFMA + A 读 21%、权重流 −1%。
- 冷权重 ATT（DS M8）：VALU 发射 72%（热读 87%）、停顿 VALU 39% + VMEM 29%，首条 MFMA 前 233 条指令、1.7 µs；VGPR 82 → 5 wave/SIMD。
- 核对：lab / 官方 7/7 在 0.97–1.01；T = 6.61 + 0.070·WG/80 + 24.32·MB/80（3.29 TB/s，R² 1.000）7/7（最大 0.9%）；冻结参数残差 −9…+7%，模型未变。
- 剩余差距：解码（差距的 43%，已在下限，见文首「解码的下限」）；固定开销里非组首 WG 的派发只能靠每 WG 管更多块来省。

## A8W4 Gate/Up 流式（[stream_a8w4.py](stream_a8w4.py#L533)）
流式档（decode 档之外、每个 expert 平均不超过流式上限，或 I > 1024）按排序块（同一 expert 的 16 / 32 / 64 行）
算 swiglu(x·w1_gate, x·w1_up)：权重与激活直接从 global 读进 VGPR，不经 LDS 双缓冲；写 f32
mid[token, slot, :]，或在尾部量化成 fp8 mq[route, :] 与 ms[route]。

**Gluon 风格**
```python
# grid = (I/(16·G·W), 排序块数)，64·W 线程；排序块 BM = 16 / 32 / 64，G、W 见任务划分
# 放置：权重与激活都 global → VGPR 直读（权重带 non-temporal 位；每 expert 平均行数 ≥ BM 时一个 expert 的权重被多个块重读，
#       改缓存读），没有 prefill 那种整块 LDS 双缓冲；
#       SHARE（W > 1；尾部量化时还要 G ≤ 4）时激活由全 WG 分片只读一份，经 LDS 环（2·SYNC 槽，每槽一个 64-K 步；
#       轻 wave SYNC = 2，尾部量化 1）分给各 wave。预取距离 P 个 64-K 步，由分派给：
#       尾部量化 S = 1 为 4、否则 3（子块多时少预取，省 VGPR）；其余为 5。
#       共享时步 k+SYNC 的激活在步 k 写进 LDS（覆盖步 k−SYNC 用过的槽），每 SYNC 步一次 barrier
#       ACT_STEPS = A > 1（K ≥ 5120 的轻 wave 排序块 16 / 32 时 A = 4 / 2；排序块 64 时 A = 2，含尾部量化 tile）：SYNC = A，
#       每 lane 每组取一行 A 个 64-K 步里的 A·BM/W B（一条 4 / 8 / 16 B，超过 16 B 时多条 16 B，第 q 条取组内第 q·W + w 个 KiB），
#       A ≥ 2 时一行一组的字节是整条 128 B cache line（单步只有半条）；激活按组提前 2 组发，组 g 末尾写组 g+1（覆盖组 g−1 的槽）
#       再 barrier。排序块 64 的 LUT 用 VALU 算（LUT_LDS False），4 wave 的 WG LDS 正好 16 KiB
@gluon.jit
def a8w4_gateup_stream(xq, xs, w1, w1_delta, w1_scale, sorted_ids, sorted_expert_ids, num_valid, mid, mq, ms):
    c, e = gl.program_id(0), gl.program_id(1)        # c：W·G 个 16 通道 gate 块及同号 up 块；e：排序块
    ids = sorted_ids[e * BM + gl.arange(0, BM)]
    S = valid_subblocks(ids, e, num_valid, M)        # e·BM ≥ num_valid 时为 0。为 S = 1…BM/16 各编一份代码，
                                                     #   运行时按 S 分支进入其中一份，S = 0 直接退出
    token, slot, expert = ids[:16 * S] & 0xFFFFFF, ids[:16 * S] >> 24, sorted_expert_ids[e]
    ch = 16 * ((c * W + wave_id()) * G + gl.arange(0, G))   # 本 wave 的 G 个 gate 16 行块起点，up 块同号（I + ch）
    if SHARE: ring = gl.allocate_shared_memory(fp8, [2 * SYNC, BM, 64], 行内 16 B 片按 (行 >> 1) & 3 异或错开)   # 只用前 16·S 行
    NK = H // 64
    # 序言：先发 P 步。激活：不共享时每 lane 每子块 16 B（自己的那行）；共享时全 WG 把本步 BM 行 × 64 B 切片（子块 ≥ S 的片
    #   不读），每 lane 读 max(4, BM/W) B，lane 多于片数时多余的 wave 写 LDS 草稿槽。权重：每步 G 条 16 B（lane 0–7 读 gate
    #   块、8–15 读同号 up 块的相邻两行），每 4 步一条 8 B delta（两行各一个 dword）
    xr = {k: cdna3.buffer_load(xq[token, 64 * k:64 * k + 64]) for k in range(P)}
    wr = {k: cdna3.buffer_load(w1[expert, (ch, I + ch), 64 * k:64 * k + 64]) for k in range(P)}
    if SHARE:
        for j in range(SYNC): ring.index(j).store(xr.pop(j))
        gl.barrier()
    acc = gl.zeros([G, 2, 16, 16 * S], f32)          # [块对 j][链 p]：A 的行 R = gate（R < 8）或 up 块的通道 2(R&7)+p
    for k in range(NK):                              # 稳态
        if k + P < NK:                               # 先激活后权重：等激活时不必等后发的权重
            xr[k + P] = cdna3.buffer_load(xq[token, 64 * (k + P):64 * (k + P + 1)])   # A > 1：改为 k % A == 0 时发组 k+2A
            wr[k + P] = cdna3.buffer_load(w1[expert, (ch, I + ch), 64 * (k + P):64 * (k + P + 1)])
        if SHARE:
            if k + SYNC < NK: ring.index((k + SYNC) % (2 * SYNC)).store(xr.pop(k + SYNC))   # 写步 k−SYNC 用过的槽；
                                             # A > 1：改在组末（(k+1) % A == 0）写下一组的 A 个槽
            b = ring.index(k % (2 * SYNC)).load(B 操作数布局)   # [64, 16·S]
        else:
            b = xr.pop(k)                            # 每 lane 每子块 16 B，加载时已是 B 操作数布局
        for j in gl.static_range(G):                 # 每对：两行各从 LDS 表取 LUT、两个 dword 解码，每子块 4 条 MFMA
            for p in gl.static_range(2):
                acc[j, p] = cdna3.mfma(decode(wr[k][j], 行 p), b, acc[j, p])
        # AHEAD（S = 4 且 G = 1）：上面用的是上一步解好的两行，步 k+1 的两行在本步解（序言前先解步 0），
        #   sched_group_barrier 让每条 MFMA 后跟 3 条解码 VALU（16 条 MFMA 盖住 36 条）；S < 4 时在本步解（VALU 多于 MFMA 的 3 倍）
        if SHARE and (k + 1) % SYNC == 0 and k + 1 < NK: gl.barrier()   # 新写的槽可读；读完的槽此后可覆盖
    g, u = exchange(acc)                             # lane l 与 l^32 换一半（4 条 ds_bpermute）：各持 4 个通道的 gate 与 up
    # 收尾（累加器不经 LDS）
    sx = xs[token][None, :]
    v = swiglu(g * w1_scale[expert, gate 通道] * sx, u * w1_scale[expert, up 通道] * sx)
    if QUANT:                                        # H < 4096、BM > 16 且累加器放得下（8·(I/64)·(BM/16) ≤ 96 个 VGPR）时分派打开：
                                                     #   G = I/64、W = 4，一个 CTA 恰好算完一行的全部 I 个通道
        amax_l = gl.allocate_shared_memory(f32, [BM, W], …)
        amax_l.store(本 wave 每行的 max|v|); gl.barrier()   # lane 内 → xor 16、32
        amax = gl.max(amax_l.load(…), axis=1); s = row_scale(amax)
        route = token * TOPK + slot
        q = to_fp8(gl.clamp(v * rcp(s), -240, 240))  # v·rcp(s)×(1∓2^-20) 两端 RNE 一致即用，否则整 wave 回退 IEEE 除法
        cdna3.buffer_store(q, mq[route, 通道])        # 与 quant_row 逐位一致；每 4 个 fp8 一次 4 B
        cdna3.buffer_store(s, ms[route])             # wave 0 的 lane < 16：每个子块各写自己那一行
    else:
        cdna3.buffer_store(v, mid[token, slot, 通道])   # f32，每 lane 4 个通道一次 16 B；host 随后用 row_quant_fp8 量化
```

**任务划分**（G、W 由分派选：尾部量化时 G = I/64、W = 4，一个 WG 管全部 I；其余 G1，排序块 ≥ 32 且 I%128 = 0 时 W8、否则 W4，
激活都经 LDS 共享；H ≥ 4096 时不尾部量化，轻 wave 加 row_quant_fp8 更快；K ≥ 5120 时 ACT_STEPS = max(16·W/BM, 1)；
排序块 64（K%128 = 0，轻 wave 与 G ≤ 4 的尾部量化 tile）ACT_STEPS = 2、LUT 用 VALU）
| 层级 | 形状 / 数量 | 负责的数据 |
|---|---|---|
| grid | (I/(16·G·W), 排序块数) | x：W·G 个 gate 16 行块与同号 up 块；y：1 个排序块 |
| CTA（64·W 线程） | W 个 wave | 本块 expert 的 2·G·W 个 16 行权重块 × 全部 H |
| wave | G 个 gate 块 + 同号 G 个 up 块 | 本块的 S 个有效 16 行子块（S = 1 … BM/16） |
| lane | l = 16b + i | i < 8：gate 块第 2(i&7)、+1 行，i ≥ 8：同号 up 块的这两行，K 16b…16b+15（每 64-K 16 B）；子块第 i 个排序行的同段激活 16 B |
| K 步 | 64-K 块 | 每个块对：两行各 1 次 LUT（LDS 表；排序块 64 为 4 条 VALU）、2 个 dword 解码（64 位移位），每子块 4 条 MFMA 16x16x32 |

MFMA 的 A 是权重（链 p 的行 R 是 gate（R < 8）或 up 块的通道 2(R&7)+p），B 是 16 个排序行；输出 lane 16q+t 持有排序行 t
的 gate（q < 2）或 up 块 8 个通道 8(q&1) … +7，收尾 lane l 与 l^32 换一半后各持通道 8(q&1)+4(q>>1) … +3 的 gate 与 up。
每个通道的 MFMA 与原先每 lane 8 B 读一块时同序（同一链、同样的 K 分组），结果逐位相同。
M·topk ≤ E 时 grid 的 y 维取 M·topk；排序块里有效行在前，所以有效子块是前缀，kernel 按 S 生成 BM/16 份特化。

**流水线**（预取距离 P 个 64-K 步：S = 1 时 PREFETCH[0]，否则 PREFETCH[1]；W>1（尾部量化还要 G≤4）时激活经 LDS 环共享）
```text
序言（一轮访存）：num_valid、本块 expert、本 lane 各子块的 sorted id → token / slot
  S = 首行有效的子块数（越过 num_valid 为 0）；进入第 S 份特化体，S = 0 直接退出
发 kb = 0 … P−1：激活（共享时每 lane 读 max(4, BM/W) B，否则每子块 16 B）→ G 个块对各 16 B → 每 4 步 delta 1 条 8 B
各 wave 把 LUT 表（delta 0…11 各 8 B）写进 LDS（lane 写一项，内容相同，无需 barrier；LUT_LDS False 时不写、无此表）
共享：激活(0 … SYNC−1) → LDS 槽 0 … SYNC−1；lgkmcnt(0) + barrier
主循环 kb = 0 … H/64 − 1：
  发 kb+P 的激活与权重（先激活后权重，等激活时不必等后发的权重）
  共享：激活(kb+SYNC) → LDS 槽 (kb+SYNC)%(2·SYNC)；从槽 kb%(2·SYNC) 读本 lane 的 16 B 作 B（行内 16 B 片按 (行号>>1)&3 异或错开）
  不共享：B = 寄存器里的激活(kb)
  for G 个块对 × 2 行：取 delta 第 kb%4 字节（1 条 VALU）→ ds_read_b64 取 LUT（LUT_LDS False：fp8_lut 4 条 VALU）
    → 64 位移位 + 2 个 dword 解成 2 个 fp8 i64
    → 每子块 MFMA ×2（链 p）
  AHEAD（S = 4 且 G = 1）：本步的 MFMA 用上一步解好的两行，同时解 kb+1 的两行；每条 MFMA 后 3 条 VALU（sched_group_barrier）
  共享：每 SYNC 步一次 lgkmcnt(0) + barrier（读完的槽此后才会被覆盖）；sched_barrier
ACT_STEPS = A > 1：序言只发组 0、1 的激活（每 lane 一条 16 B；排序块 64、4 wave 时两条）并写组 0；组首步发组 g+2，
  组末步算完后写组 g+1 再 barrier
收尾
  lane l 与 l^32 交换一半累加值（4 条 ds_bpermute / 块对 / 子块）
  acc × 通道因子（gate、up 各自）× xs[token] → [截断] → g · rcp(1 + exp2(−g·log2e)) · u
  不量化：每子块 4 个 f32 一次 16 B store → mid[token, slot, ch … ch+3]（填充行偏移越界，store 被丢弃）
  量化：行 amax（lane 内 4G 个 → xor 16、32）→ LDS [子块][行][wave]；barrier；取 W 个 wave 的最大值
        scale = amax/240（0 取 1）；q = v·rcp(scale) 在 ×(1∓2^-20) 两端 RNE 一致即用，否则整 wave 回退 IEEE 除法
        每 4 个 fp8 一次 4 B store → mq[route, ch … ch+3]；wave 0 的 lane < 16 写 ms[route]
```
关键代码：[前导](stream_a8w4.py#L500)、[按 S 特化](stream_a8w4.py#L1026)、[共享激活](stream_a8w4.py#L822)、[ACT_STEPS 取址](stream_a8w4.py#L774)、
[分组发与写](stream_a8w4.py#L906)、[预取](stream_a8w4.py#L871)、[提前解码](stream_a8w4.py#L903)、[主循环](stream_a8w4.py#L905)、[SiLU 与截断](stream_a8w4.py#L619)、
[尾部量化](stream_a8w4.py#L664)、[夹逼与回退](stream_a8w4.py#L341)、[分派的 tile](../../../moe_a8w4.py#L1716)。

**命名与不变量**：S 有效子块数；P 预取步数；SYNC / RING = 2·SYNC 激活环的步数与槽数；LOADER 每 lane 每步读的激活字节，
LOADERS 读激活的 wave 数（其余 wave 写草稿槽）；A = ACT_STEPS。
1. SYNC ≤ min(PREFETCH)（构建时断言）：步 k 写进环的步 k+SYNC 激活此时已在途。
2. 环槽 (k+SYNC)%RING 在步 k 写、步 k+SYNC 读；每 SYNC 步一次 barrier，保证写前该槽已被所有 wave 读完、读前已写完。
3. ACT_STEPS > 1 只对共享激活起作用（不共享的 tile 忽略它，逐步自取），且 H/64 是 A 的倍数；此时 SYNC = A，
   每 lane 每组 A·BM/W B（4 / 8 / 16，或 32 / 64 = 2 / 4 条 16 B）。
4. 尾部量化与 quant_row 逐位一致：近舍入边界或 scale 非有限正规数时整 wave 回退 IEEE 除法。
5. 每个 64-K 步是一个调度区（sched_barrier）；AHEAD 只改解码的位置，每条链的 MFMA 次序不变，输出与 S < 4 / G > 1 的体同规则、逐位相同。

**资源**：LDS = 128 B LUT 表（LUT_LDS False 时没有）+ 共享时 2·SYNC·BM·64 B 激活环（SYNC1：BM16 2 KiB、BM64 8 KiB，轻 wave 的
SYNC2 翻倍，ACT_STEPS 时 SYNC = A，BM16 / 32 都是 8 KiB、BM64 16 KiB；BM/W < 4 时另加 64·4 B 草稿槽，分派用不到）+ 量化时
BM·W·4 B amax；BM64 4 wave 带 LUT 表是 16.1 KiB ⇒ 每 CU 3 个 WG，去表后 16 KiB 整 ⇒ 4 个（VGPR 120 也允许 4 wave/SIMD）；
累加器 8·G·S 个 VGPR，分派只在它 ≤ 96 时让一个 WG 管全部 I 并尾部量化（TP2 BM32 为 80，BM64 为 160 故不量化）。

**roofline 与分解**（占线与实测/① 为现代码 bench 4 次中位；分解为 M12 代码；诊断：消融（单项 Δ，同批配对）、ATT（停顿与时钟）、ISA、halfmfma 探针）
- memory bound（块 64 的 AI 109–711，11 次里 10 次按算力判）；93 次 44–85% 线（中位 71%），实测/① 1.13–2.19（中位 1.37），到线 0、≤ 1.10×① 0：
  块 16 68 次 54–82%（1.13–1.69×①）、块 32 11 次 49–64%（1.55–1.71）、块 64 11 次 49–85%（1.17–1.96）、尾部量化 3 次 44–52%（1.88–2.19）。
- 分解（T0 2.5 + 理想（字节·r/4 TB/s）+ 解码 / 激活环 / 收尾的单项 Δ + 余量 = lab 实测，µs；① = max(T0 + 理想, T0 + 运算/450 TF)，r = 每个被选
  expert 的排序块数期望，缓存读取取 1）：

| case（族） | 官方 | ① | 理想 | 解码 | 激活环 | 收尾 | 余量 | lab 对官方 | 骨架（最快） |
|---|---|---|---|---|---|---|---|---|---|
| ds_tp4 M64（块 16，H5120） | 259.0 | 191.9 | 189.4 | 40.5 | 8.8 | 4.9 | 10.2 | −1.1% | 3.89 TB/s |
| ds_tp4 M1024（块 32，H5120） | 499.2 | 308.6 | 306.1 | 36.7 | 40.5 | 28.2 | 76.2 | −1.8% | 3.41 TB/s |
| ds_layer_tp8 M2048（块 64，H5120） | 352.4 | 181.5 | 173.9 | 14.7 | 65.8 | 18.9 | 77.8 | +0.3% | 2.84 TB/s |
| tp2 M1024（尾部量化，G5） | 259.5 | 117.9 | 113.5 | 22.5 | 17.3 | 16.3 | 69.2 | −7.0% | 2.90 TB/s |

- 块 16：解码 40.5 µs（16%）是第一项（delta 装载全免只快 3–4%：每 64-K 步 31 条 VALU 已最少，卡在解码），骨架最快 3.89 TB/s 已到线。块 32：三项各 5–9%，余量 15–29%。
  块 64：骨架 = 运算线的 1.29–1.55×（2.2–2.8 TB/s），每步只发一条 MFMA 的探针让骨架省 20–33%（纯 MFMA 受限应省 50%）——MFMA 与权重流重叠差；
  ATT 停顿 VMEM 发射 34–51%、MFMA 只占 SIMD 约 40%；激活环 7–22%、解码 3–9%、收尾 4–10%。权重被选满时缓存读（reuse，mimo_tp8 M8192）：骨架 593 µs ≈ 运算线。
- 占用：VGPR 块 16 70 → 7 wave/SIMD、块 32 77–82 → 5–6、块 64 116–128 → 4（AHEAD 多 8 个；去掉 128 B LUT 表后每 CU 4 个 WG）、尾部量化 218–236 → 2；无溢出。
- 块 64 的 4 子块体提前一步解码（AHEAD）：ATT（MiMo TP8 M8192）VALU 有 70% 与 MFMA 同发、SIMD MFMA 忙 66%，bench 该例 85% 线；
  S < 4 的体与 VALU 多于 MFMA 的块 16 / 32 不提前（实测 1.00–1.03×，还多占 VGPR）。
- 核对：分解 10/10 在 −7.0…+2.5%；族模型 T = T0 + B·r / BW_族 85/92 ≤ 10%（无侧流 42/46）；块 16 / 32 与尾部量化块 32 没改，冻结时的参数 75/81 ≤ 10%
  （族中位残差 1.0–4.8%），模型未变；超出：块近满的 TP2 / TP4 M512 +15 / +13%、reuse 两例 +14 / −11%（按 M 的线性式 ≤ 5.5%）、侧流 3 次。
- 订正：激活环在块 64 占 7–22%（不是 31–41%）、块 32 ≤ 9%（不是 14%：旧消融各子块同一常数，MFMA 被合并）；delta 装载 2–9% 与解码 3–16% 分开算。
- 剩余差距（流式档 Σ(实测 − ①) 10.8 ms 中）：块 16 H5120 16%（受 FP4 解码的 VALU 所限：delta 并进宽装载等 4 种写法都在噪声内，
  解码条数已在下限，见文首「解码的下限」）；块 32 H5120 10%（激活已是整线装载、占用受 VGPR 所限；只剩收尾的 lane 交换与余量待定位，把握低）；块 64 四族 10%（更短的 MFMA 链 / 更多 wave、权重提前一步，−10…−25%，低—中）；② 只多省 1–2%。

## A8W4 Down 流式（[stream_a8w4.py](stream_a8w4.py#L1607)）
流式档按排序块算 (mq 行 · w2ᵀ) × 通道因子 × ms × 路由权重，分派一律用 `ATOMIC`：bf16x2 原子加直接累加进 prep 清零过的 out
（折叠 shared 时累加进 shared 已写好的 out）。不带 `ATOMIC` 时按排序行 bf16 写 routes（单卡分派不用，用例拿它逐位核对 tile；
多卡层的 ds 层经 `_TPHooks.stream_routes` 用它，由跨卡求和 kernel 按 loc 求和，每次逐位相同）。

**Gluon 风格**
```python
# grid = (H/(16·R·W), 排序块数)，64·W 线程（R8·W4、R4·W8 或 R16·W1，见任务划分）
# 放置：本块激活（16·S 行 mq，每行 I B）整块常驻 VGPR：W4（SHARE）时全 WG 分片只读一份进 LDS 再各自读回
#       （LDS_ACTS：BM32 且 I 不在 (256, 512) 内，或 BM64 且 I ≤ 256 时留在 LDS、每个 64-K 步再读，省 VGPR、每 CU 多放一个 WG；
#       BM64 且 I ≥ 512 时 R4·W8 也留在 LDS），
#       W1 时直接从 global 读；通道因子一条 16 B 加载后放 LDS（每 wave R·64 B，W1 为 1 KiB）；权重按 16 通道块对 global → VGPR（每 lane
#       每 64-K 块一条 16 B：lane 0–7 读块 2u、8–15 读块 2u+1 的相邻两行；H ≥ 5120 时带 non-temporal 位），预取 PP 个块对
#       （块对 u 算到第 kb 个 64-K 块时发块对 u+PP 的第 kb 个；PP = P/2，但至多 PAIRS−1：每 wave 两对的 R4·W8 开头只发第一对）；结果不经 LDS：写 routes 每 lane 16 B，或每行一条 bf16x2 原子加
# 占用布局（_LAYOUTS 的 9 种原子共享 tile，行表进 LDS，每 CU 多 1 个 WG）：LDS 只放前 S−1 个子块的行——R4·W8 I512 / 576 的 4 子块块分两遍，
#       4 wave 块 64 I320 / 256 与块 32 I320 / 512 / 576 末子块行留 VGPR；I192 只把行表放进 LDS；块 64 I ≤ 256 提前 1 对，块 32 I576 权重滚动提前 4 步
@gluon.jit
def a8w4_down_stream(mq, ms, w2, w2_delta, w2_scale, sorted_ids, sorted_weights, sorted_expert_ids, num_valid,
                     routes_or_out):
    c, e = gl.program_id(0), gl.program_id(1)        # c：W·R 个 16 通道输出块；e：排序块
    ids = sorted_ids[e * BM + gl.arange(0, BM)]
    S = valid_subblocks(ids, e, num_valid, M)        # 同 a8w4_gateup_stream
    rows = e * BM + gl.arange(0, 16 * S)             # 本块的排序行号
    route = (ids[:16 * S] & 0xFFFFFF) * TOPK + (ids[:16 * S] >> 24)
    expert, w = sorted_expert_ids[e], wave_id()
    ch = lambda u: 16 * ((c * W + w) * R + 2 * u) + gl.arange(0, 32)   # 本 wave 依次算的 R/2 个块对（32 通道）
    if SHARE:                                        # 激活加载先于权重发出：等激活时不必等权重
        A = gl.allocate_shared_memory(fp8, [BM, I + 16], …)   # 行距 I+16：16 行同列的 16 B 读落在不同 bank
        xr = cdna3.buffer_load(mq[route, :])         # 切成 16 B 片分给全 WG 的 lane；落在行外的 lane 写某行末尾不读的 16 B
    sc = gl.allocate_shared_memory(f32, [W, 16 * R], …)   # W1 时每 wave 256 个；共享时多出的 lane 写行末不读的 16 B
    fr = cdna3.buffer_load(w2_scale[expert, ch(0)[0]:ch(0)[0] + 16 * R])   # 本 wave 的 R·16 个通道因子
    wr = {u: cdna3.buffer_load(w2[expert, ch(u), :]) for u in range(PP)}   # 先发 PP 对：每对 I/64 × 16 B + delta
    sc.index(w).store(fr)
    if SHARE:
        A.store(xr); gl.barrier()
        a = A.load(B 操作数布局)                     # 每子块 I/64 个 16 B
        # 布局 vgprs：末子块的 a 在序言里直读 global；runs（S = 4）：先按 S = 3 跑完，barrier 后第 4 子块的行重载进 A[0:16] 再按 S = 1 跑
    else:                                            # W1：激活在前 P 块权重之后、通道因子写进 LDS（要等 fr 返回）之后才发，
        a = cdna3.buffer_load(mq[route, :])          #   算第 0 块前要等齐这些加载；每子块直接读 I/64 个 16 B
    # a[kb, h]：第 kb 个 64-K 块中第 h 条 MFMA 的 B 操作数（两条 MFMA 的 K 按文首的布局交错，不是前后两半）
    row_scale = ms[route] * sorted_weights[rows]     # 中间激活 scale × 路由权重
    if ATOMIC:                                       # 子块里 4 行一组的行偏移（token·2H，填充行 −1）与 row_scale 经 ds_bpermute
        off4, f4 = (token·2H)[4 * (lane_id() // 16) + gl.arange(0, 4)] + 本 lane 通道对的字节, row_scale[同上]   # 换到 C 布局
        # ROWS_LDS（BM64、I256）：改为每行的偏移与 row_scale 写进 LDS 表（共享 barrier 之前），每个块对的收尾再读（省 32 VGPR）
        full = token[16·s + 15] < M                  # 每子块：末行是真实行 ⇒ 整个子块无填充行（wave 一致）
    # delta：lane 组 b 与 b^1（相隔 16 个 lane）同属一个 32-K 组，要的 delta（两行各一个 dword）完全相同。于是每两个 256-K
    #   组只发一条 8 B 加载：偶数组取第 q 组、奇数组取第 q+1 组，再 xor-16 交换，各自拿齐，delta 加载减半；
    #   块对 u+1 的交换提前一对做（藏住延迟）；不共享激活且 K > 512 时（LATE_SWAP）挪到块对 u 的 MFMA 之后（省 VGPR）
    for u in range(R // 2):                          # 稳态
        acc = gl.zeros([2, 2, 16, 16 * S], f32)      # [行 p][MMA h]：A 的行 R 是块 2u+(R>>3) 的通道 2(R&7)+p；每个 64-K 块
        for kb in gl.static_range(I // 64):          #   的两条 MFMA 各进一条链（与一块一读时同序），末尾 h 两链相加；
                                                     #   ATOMIC 时两条 MFMA 先后进同一条链 acc[p, 0]（原子加本就不逐位可复现）
            if u + PP < R // 2: wr[u + PP][kb] = cdna3.buffer_load(w2[expert, ch(u + PP), 64 * kb:64 * kb + 64])
            for p in gl.static_range(2):             # 每行：delta 字节 → LDS 表取 LUT → 64 位移位 + 两个 dword 解码
                for h in gl.static_range(2):
                    acc[p, h] = cdna3.mfma(decode(wr[u], kb, p, h), a[kb, h], acc[p, h])   # ATOMIC 时 A、B 互换
        if not ATOMIC:                               # lane 16q+t 持有排序行 t 的通道 8q … 8q+7（链 p 为第 p 个奇偶）
            v = (acc[:, 0] + acc[:, 1]) * sc.index(w).load(…)[32 * u + 8 * q:…+8] * row_scale[t]
            cdna3.buffer_store(v.to(bf16), routes[rows, ch(u)[8 * q:8 * q + 8]])   # RNE；每 lane 16 B；填充行丢弃；之后 route_sum
        else:                                        # lane 16b+j 持有通道 2j、2j+1（链 0、1）× 行 4b … 4b+3
            v = acc[:, 0] * sc.index(w).load(…)[32 * u + 2 * j:…+2] * f4     # 标量 v_mul_f32（关 packed FP32）
            atomic_add(out 基址(SGPR) + off4 + 64·u, to_bf16(两个值))   # 每行一条（RNE）；一条指令覆盖 4 行各 64 B；
                                                     # full 的子块不加谓词，否则 off4 < 本 lane 通道字节（填充行）的 lane 不发
```

**任务划分**（R、W 由分派选：排序块 ≥ 32，或 H ≥ 4096 且 I ≤ 256，且共享激活行放得进 64 KiB LDS 时 R8·W4，否则 R16·W1；
BM64 且 I ≥ 512 时（放得进 LDS 即 I ≤ 960）R4·W8：同样的 LDS 与网格，8 个 wave 各管 4 块，激活每步从 LDS 读；原子且共享行的 9 种
tile 再按 [`_LAYOUTS`](stream_a8w4.py#L1550) 换占用布局，网格、wave 分工与每个通道的 MFMA 链不变）
| 层级 | 形状 / 数量 | 负责的数据 |
|---|---|---|
| grid | (H/(16·R·W), 排序块数) | x：W·R 个 16 通道输出块；y：1 个排序块 |
| CTA（64·W 线程） | W 个 wave | 共享时一起把本块 S·16 行 mq 装入 LDS |
| wave | R/2 个块对（R 个 16 通道块） | 每块全部 I；本块激活 S × I/64 × 16 B 驻留 VGPR |
| lane | l = 16b + i | 块 2u（i < 8）或 2u+1 的第 2(i&7)、+1 行，K 16b…16b+15（每 64-K 16 B）；子块第 i 个排序行的同段激活 16 B |
| K 步 | 64-K 块 | 每子块 4 条 MFMA，分属 4 条累加链（行 p × 第 h 条 MMA；ATOMIC 为 2 条：行 p；I320 为 5 步） |

写 routes 时每个通道的 MFMA 与原先每 lane 8 B 读一块时同序（链 h 与原来的两条链一一对应，末尾同样两链相加），结果逐位相同；
ATOMIC 的两条 MMA 进同一条链，和的舍入次序变了（原子加的顺序本就每次不同，按容差判）。

**流水线**（预取距离 PP = max(min(P/2, PAIRS−1), 1) 个块对，P = min(PREFETCH, R)；kernel 关 packed FP32）
```text
序言：前导同 Gate/Up；进入第 S 份特化体，S = 0 退出
共享：本块 S·16 行 mq（每行 I B）切成 16 B 片分给全 WG 的 lane 发加载（先于权重发出）；行外的 lane 写某行末尾不读的 16 B
通道因子：本 wave R·16 个 f32，一条 16 B 加载（lane·16 < R·64）
各 wave 把 LUT 表写进 LDS（同 Gate/Up）
发前 PP 个块对的权重：每对 I/64 × 16 B + delta（一条 8 B 取两组：奇数 16-lane 组取奇数组）
通道因子 → LDS 本 wave 的 R·64 B 区（W1 为 1 KiB；共享时 lane·16 ≥ R·64 的 lane 写某行末尾不读的 16 B）
共享：激活片 → LDS（行距 I+16，16 行的 16 B 读落在不同 bank）；barrier；每子块读 I/64 个 16 B → VGPR
不共享：每子块直接从 global 读 I/64 个 16 B → VGPR
行 scale = ms[route] × sorted_weights[排序行]；ATOMIC：每子块 4 行一组的行偏移（token·2H + 本 lane 通道字节，填充行小于后者）
  与行 scale 经 ds_bpermute 换到 C 布局；每子块读第 15 行的 token（readlane）判断整块无填充行
占用布局（_LAYOUTS）：LDS 只放前 S−1 个子块的行，行表一律进 LDS；vgprs：末子块的行在序言里直读 global 进 VGPR，其余每步读 LDS；
  runs（R4·W8、S = 4）：先按 S = 3 走完本序言后半与下面的主循环（含原子收尾）→ barrier（各 wave 读完槽 0 的行、行表与因子）
  → 第 4 子块的行重载进槽 0、行表与因子重写 → 按 S = 1 再走一遍（lane 相关值经 _opaque，免第一遍的同值地址跨整遍存活）
for u in 0 … R/2−1：
  块对 u+1 的 delta 经 xor-16 交换拼出两组（提前一对，藏住交换延迟；LATE_SWAP 时改在本对 MFMA 之后、收尾之前）
  for kb：发块对 u+PP 的第 kb 个 64-K 块（R4·W8：第二对在第一对里逐块发；roll：改发本 wave 第 g+ROLL 个 64-K 步，g = u·KB + kb）；
    两行各：delta 字节 → LDS 表取 LUT → 2 个 dword 解码 → 每子块 2 条 MFMA
    （链 (p, 0) / (p, 1)；ATOMIC 时激活作 A、权重作 B，两条都进链 (p, 0)）
  不 ATOMIC：每行两链相加 × 通道因子（LDS，2 条 16 B 读）× 行 scale → 链 0 / 1 两两 RNE 打包成 bf16 → 16 B store
    → routes[排序行, 块对 u 的通道 8q … 8q+7]（填充行丢弃）
  ATOMIC：链 × 通道因子（LDS，一条 8 B 读）× 行 scale（标量乘法）→ 链 0 / 1 即一对通道 → RNE 成 bf16x2 →
    agent 范围原子加 out[token, 通道对]（SGPR 基址 + 行偏移 + 立即数 64·u；每子块 4 条；无填充行的子块走不带谓词的一支，
    否则填充行的 lane 不发）
```
关键代码：[共享激活](stream_a8w4.py#L1846)、[行表](stream_a8w4.py#L1895)、[通道因子](stream_a8w4.py#L1903)、[权重与 delta](stream_a8w4.py#L1792)、
[delta 交换](stream_a8w4.py#L1813)、[主循环](stream_a8w4.py#L2012)、[写 routes](stream_a8w4.py#L2121)、[原子累加](stream_a8w4.py#L2080)、
[行偏移与整块判断](stream_a8w4.py#L2000)、[bf16x2 原子加](stream_a8w4.py#L174)、[LDS 预算](stream_a8w4.py#L1590)、[交换挪后](stream_a8w4.py#L1696)、
[占用布局](stream_a8w4.py#L1550)、[末子块留 VGPR](stream_a8w4.py#L1882)、[滚动预取](stream_a8w4.py#L2030)、[分两遍](stream_a8w4.py#L2152)、
[H5120 的权重缓存位](../../../moe_a8w4.py#L1954)。

**命名与不变量**：S 有效子块数；P = min(PREFETCH, R) 预取的通道块数（PP = max(min(P/2, PAIRS−1), 1) 个块对）；PAIRS = R/2；REGION 每 wave 的
通道因子区（共享时 R·64 B，否则 1 KiB）；KP = I+16 LDS 行距。
1. R 为偶数且 ≤ 16（16 B 加载读块对；一条 16 B 加载放下本 wave 的全部通道因子）。
2. 共享时激活加载先于权重发出；激活写进 LDS 后一次 barrier 才读回；行外的装载 lane 只写行距里末尾 16 B（从不读）；
   LDS 总量 ≤ 64 KiB 在构建时断言。
3. 每条 8 B delta 只由一个 16-lane 组加载，xor-16 交换给另一组；块对 u+1 的交换在块对 u 的 MFMA 之前（LATE_SWAP：之后）完成，
   早于块对 u+1 的第一条 MFMA；装载都提前 PP 对发出，PP ≤ PAIRS−1（两对的 wave 若开头齐发两对，每 wave 16–18 条权重读排在激活读之后）。LATE_SWAP = K > 512 且不共享激活（K576 R16W1：交换结果不再跨本对 MFMA 存活）。
4. ROWS_LDS 的表由各 wave 写同样的值（每 lane 写本行），共享时在激活的 barrier 之前写完；W1 时 wave 读自己的写，不需 barrier。
5. ATOMIC 时 out 须由 prep（ZERO）先清零；填充行（token ≥ M）不发原子加、不写 routes；有效行在块首，所以子块第 15 行
   是真实行时整个子块都是（不带谓词的一支只在这时走）。
6. 占用布局不改任何路由的 MFMA 链与收尾运算，输出逐位等于普通布局；runs 的第二遍只在 barrier 之后覆写槽 0 的行、行表与因子
   （第一遍各 wave 的末个收尾已读完），布局的 launcher 带 waves_per_eu，把 VGPR 压在 128 内不溢出（模块 docstring 规则 4、5）。

**资源**：LDS = 128 B LUT 表 + 通道因子（W1：1 KiB；共享：W·R·64 B）+ 共享时 BM·(I+16) B 激活（构建时断言 ≤ 64 KiB；TP2 BM32
为 12.6 KiB，DS I576 BM32 20.6 KiB（3 WG/CU），I1024 BM64 要 67 KiB 所以不共享）；激活占 S·I/64·4 个 VGPR（BM64、I320 为 80）；写 routes 时 4 条累加链占 16·S 个（一块一读时
8·S，块对多 8·S：DS BM16 R16W1 149→158 VGPR，仍 3 wave/SIMD；BM32 的 R8W4 掉一档，但更快）；ATOMIC 是 2 条链 8·S 个，另占 8·S 个
（行偏移与行 scale；ROWS_LDS 时改占 LDS 8·BM B）。普通布局的 ATOMIC VGPR / 每 SIMD wave：BM64 I320 236 / 2（LDS 23.1 KiB 也限 2）、
I256 LDS_ACTS + ROWS_LDS 134 / 3（不用表时 178 / 2）、I192 LDS_ACTS 164 / 3；
BM32 I320 125 / 4、I256 LDS_ACTS 108 / 4、I192 LDS_ACTS 90 / 5、I576 LDS_ACTS 134 / 3（LDS 限 3）；BM16 R16W1 I320 85 / 5、
I576 124 / 4（LATE_SWAP；提前交换 130 / 3）、R8W4 I256 78 / 6；写 routes 的 BM32 I576 LDS_ACTS 116 / 3（LDS 限 3；不读 LDS 时 180 / 2）。
分派的块 32 / 64 原子 tile 里有 9 种换占用布局（`_LAYOUTS`）：VGPR 70–156（压在 waves_per_eu 内）、LDS 只留 S−1 个子块的行（I192 只加行表），每 CU 多放 1 个 WG
（R4W8 1 → 2、块 64 I320 2 → 3、I256 / 192 3 → 4，块 32 I320 4 → 5、I512 / 576 3 → 4、I192 5 → 7；各 tile 的 VGPR、LDS 与 Down 时间见其注释）。块 16 / 32 在 I ≥ 512 也用原子
（DS I576、MiMo TP4 I512：Down 加求和对写 routes + route_sum 0.94–1.04，诊断）。BM64、I ≥ 512：激活 36 / 40 KiB（I512 / 576）
每 CU 只放一个 WG，R8W4 把激活放 VGPR 要 313 / 338 + AGPR 57 / 82 → 1 wave/SIMD；R4W8 + LDS_ACTS 168 / 170、0 溢出，
一个 8-wave 的 WG = 2 wave/SIMD，Down 快 9–16%（MiMo TP4 / DS TP4 M1024–32768，诊断）；原子 R4W8 分两遍后 122 / 128 VGPR、
LDS 28 / 31 KiB，每 CU 2 个 WG。所以这些形状流式到 44 行
（`STREAM_MAX_ROWS`）；I > 960 时 tile 放不进 LDS，仍止于 28 行（`STREAM_BM32_ROWS`），其后走 prefill。

**roofline 与分解**（占线与实测/① 为现代码 bench 4 次中位；分解为 M12 代码；诊断：消融（单独与链内）、ATT（停顿与时钟）、ISA）
- memory bound（块 64 的 AI 101–594，12 次里 7 次按算力判）；93 次 29–75% 线（中位 60%），实测/① 1.27–3.30（中位 1.56），到线 0、≤ 1.10×① 0：
  块 16 68 次 46–75%（1.27–2.02×①）、块 32 13 次 35–53%（1.85–2.66）、块 64 12 次 29–41%（2.32–3.30）。
  ① 同 Gate/Up 流式；② = ①（原子已免去 routes 与求和）。
- 分解（链内：每次 Down 前清零输出 + 树里的 Gate/Up（冷 w1）+ 行量化，只计 Down；T0 2.5 + 理想 + 单项 Δ + 余量，µs；块 64 的 ① 取运算线）：

| case（族） | 官方 | ① | 理想 | 解码 | 原子收尾 | 余量 | 链内对官方 | 单独对官方 |
|---|---|---|---|---|---|---|---|---|
| ds_tp4 M64（块 16 R16W1，H5120） | 159.5 | 100.2 | 97.7 | 26.2 | 13.7 | 7.3 | −7.6% | −15.5% |
| ds_tp4 M1024（块 32 ldsacts） | 325.8 | 161.4 | 158.8 | 42.4 | 42.8 | 66.1 | −4.0% | −10.0% |
| tp2 M2048（块 64 R8W4） | 266.1 | 84.5 | 63.6 | 22.8 | 89.8 | 76.9 | −3.9% | −10.4% |
| mimo_tp8 M8192（块 64 rowslds） | 764.0 | 307.9 | 57.9 | 31.5 | 308.8 | 351.0 | −1.6% | −4.0% |
| mimo_tp4 M1024（块 64 R4W8） | 301.5 | 78.9 | 75.5 | 34.0 | 56.7 | 126.3 | −2.2% | −10.2% |

- 原子收尾是块 32 / 64 的第一大项（占时长 14–29% / 18–36%；mimo_tp8 M8192 321 µs = 44%，537 MB 的 bf16x2 原子 ≈ 1.7 TB/s，大 M 边际 ≈ 0.75 TB/s），块 16 4–21%；
  R4W8（块 64、K ≥ 512）余量 69–108 µs（38–40%）最大：每 CU 只放一个 8-wave WG（LDS 36–40 KiB），ATT 停顿 waitcnt 23% + barrier 12% + LDS 10%
  （上表为第二对开头齐发时；逐块发后每 CU 在途均值 44–45、VMEM 发射停顿 6–8%，MiMo TP4 M1024 Down 0.93×）。
- 占用布局（`_LAYOUTS`）的杠杆是每 CU 多一个相位不同的 WG（一个在序言 / 收尾时另一个在 MFMA），不是单 WG 加 wave：R4W8 分两遍
  每 CU 1 → 2 个 WG，MiMo TP4 M1024 Down 263.7 → 204.9 µs（同进程 0.78×；ATT 驻留 wave 7.3 → 13.8、MFMA 忙 25 → 35%）；反例都更慢：
  同 WG 加 wave（R2W16）1.01–1.07×、更少更大的 WG 1.02–1.41×、只降 VGPR 不加 WG 1.00–1.05×。代价：每 CU 在途 65–105（> 48 占 74–94%
  的时间），压下去反而更慢；块 32 与 K ≤ 256 的布局 Down 只快 1–7%。
- 链内比单独慢 4–10%，慢在解码与收尾、骨架不变：跟在 MFMA 重的 Gate/Up 后持续循环的时钟 1.58 → 1.39 GHz（ds_tp4 M64；tp2 M2048 1.65 → 1.57），
  bench 是持续循环，所以按链内对账（12/12；单独 8/12）。订正：lab 比官方快主要是这个时钟，冷 / 暖输入只差 ≤ 4 µs（mimo_tp8 M8192 39 µs）。
- 块 16 K576（R16W1）交换挪后：每 SIMD 3 → 4 wave，Down −3.0…−3.7%（ds_tp4 M64 158 → 153 µs，2.50 → 2.59 TB/s，实测/① 1.56 → 1.51），
  整例 −0.3…−1%（Down 约占链路 1/3）；上面的分解表是挪后之前测的。
- 占用（VGPR → wave/SIMD）：块 16 78–124 → 4–6、块 32 92–134 → 3–5、块 64 R8W4 240 → 2（原 1，mtp_layer_tp8 M1365 149 → 100 µs）、rowslds 134 → 3、R4W8 → 2；
  `_LAYOUTS` 的 9 种 tile 再各多 1 个 WG/CU（见上面的资源）。
- 核对：族模型 78/92 ≤ 10%（无侧流 41/46）；超出：块近满（TP4 M512 +24%、MiMo TP8 M256 +14%）、大 M 原子收尾 ∝ M·H（mimo_tp8 M2048 / M8192 +14 / −12%，
  按 M 的线性式 ≤ 4.1%）、TP2 M48 −11%、侧流 9 次（双流 eager 计时 −10…−16%、与 shared GEMM 并发 +10…+12%）。
- 剩余差距（流式档 Σ(实测 − ①) 10.8 ms 中）：块 16 H5120 14%（delta 合装、提前两对等写法实测无收益，剩少用对时钟敏感的 VALU，把握低）；块 64 rowslds 9%（同 token 的多路先在
  WG 内合并再原子，大 M −10…−30%，低—中）；块 32 ldsacts H5120 6%（同样先在 WG 内合并再原子，余量要 ATT 定位，−10%，低）；R4W8 的“降 LDS 让每 CU 放 2 个 WG”已由分两遍的布局做到。

## 流式 prep（排序 + 输入量化 + 清零）与 route_sum（[stream_a8w4.py](stream_a8w4.py#L1228)）
流式档与 prefill 档（任意 M、H）用一次 launch 的 prep 代替 aiter 的 moe_sorting 与输入量化：
排序结果格式相同（同一 token 重复的 expert 每条路由都保留），量化与 quant_row 逐位一致；流式档的 Down 原子累加，同一次 launch
顺带把 out 清零（折叠 shared 时不清零：shared 先写 out）。route_sum 是 prefill 档的末步：Down 写 routes 后按 loc_ids 求和，代替底座
sorted_sum（同顺序同舍入，逐位相同）。折叠 shared expert 时（「shared expert 折叠」一节）prep 直接读
[M, topk+1] 的路由、按 SHARED 编译：末列一律不排序（不论 id），其 loc = −1，排序行与块的容量按 routed 列计。

**Gluon 风格**
```python
# prep：grid = n_sort + ⌈M/4⌉，256 线程；路由按 256 条一段，前 n_sort = min(段数, 64)（超过 64 段时每 CTA 取 span = ⌈段数/n_sort⌉
#       段，n_sort 取能整分的最少个数）个 CTA 排序，其余量化 x（一个 wave 一行）
# 放置：排序的计数 cnt、本区间之前的计数 bef 与游标 cur 都在 LDS（每 expert 一个字，另有每 lane 一个哑槽收无效 id）；
#       各排序 CTA 都统计全部路由，所以不用跨 CTA 通信；排序总量 ∝ n_sort·R，n_sort 封顶后随 R 线性。量化不经 LDS
@gluon.jit
def a8w4_stream_prep(topk_ids, topk_weight, x, sorted_ids, sorted_weights, sorted_expert_ids, num_valid, loc_ids,
                     xq, xs, out):
    b, t = gl.program_id(0), thread_id()
    if b < n_sort:
        start = 256 * span * b; my_e, my_w = topk_ids.flat[start + t], topk_weight.flat[start + t]   # 第一段先发
        cnt, bef, cur = LDS 清零; gl.barrier()
        for base in range(0, M * TOPK, 4096):        # 每线程 4 条 16 B 读 id；下一轮的 id 先发（软件流水）
            for e, k in 本轮的 (id, 路由号):
                atomic_add(cnt[e], 1)
                if base < start and k < start: atomic_add(bef[e], 1)   # 本区间起点之后的轮次整轮跳过 bef（wave 一致分支）
        gl.barrier()                                 # barrier：计数齐了才扫描
        padded = (cnt + BM - 1) // BM * BM           # 每线程 ⌈E/256⌉ 个连续 expert：线程内求和 → wave 内 6 步 ds_bpermute
        first = exclusive_cumsum(padded)             #   前缀和 → 4 个 wave 的总和经 LDS（一次 barrier）
        cur = first + bef; gl.barrier()              # barrier：游标写完才放置
        for u in range(span):                        # 本区间一段一轮，下一段的 id 与权重先发
            i = start + 256 * u + t
            pos = atomic_add(cur[my_e], 1)           # 各路由的排序行（同一 expert 内的先后不确定）
            sorted_ids[pos], sorted_weights[pos], loc_ids.flat[i] = token | slot << 24, my_w, pos   # 无效 id：loc = −1
        for e in 本线程的 expert 且 e % n_sort == b:   # 每个 expert 的块号与填充行只由一个排序 CTA 写
            sorted_expert_ids[first[e] // BM:(first[e] + padded[e]) // BM] = e
            sorted_ids[first[e] + cnt[e]:first[e] + padded[e]], sorted_weights[同上] = M, 0   # 到 4 行边界后每次 16 B
        if b == 0 and t == 0: num_valid[:] = [Σ padded, M]
    else:                                            # 一个 wave 一行（RQx 的内环）
        v = cdna3.buffer_load(x[行, :])              # 每 512 列块 lane 读 16 B
        amax = wave_max(gl.abs(v))                   # 按位比较（NaN 胜过 Inf），6 次 shuffle
        s = row_scale(amax)
        q = to_fp8(quant_fast(v, s, 1)) if fast_ok(amax) else to_fp8(v / s)   # 与 quant_row 逐位一致；判别整 wave 一致（ballot）
        xq[行, :], xs[行] = q, s
        if ZERO: out[行, :] = 0                       # 同一 lane 先读完 x 再写 0，out 可以就是 x

@gluon.jit  # grid = ⌈M·H/(512·P) / 4⌉，256 线程：每个 wave 管一段 = 一个 token 的 512·P 列（P = 2，H/512 为奇数时 1）
def a8w4_route_sum(loc_ids, routes, out, M, rows):
    seg, G = 4 * gl.program_id(0) + wave_id(), H // 512 // P
    t, cols = seg // G, (seg % G) * 512 * P + gl.arange(0, 512 * P)   # lane 每 512 列读 16 B
    loc = loc_ids[t, :]                              # lane < TOPK 读一次，再 readlane 逐槽广播成标量
    row = [routes + 2 * H * loc[s] for s in range(TOPK)]   # 每条路由的行一个描述符：64 位基址（wave 一致，标量算）
    v = [cdna3.buffer_load(row[s][cols]) if 0 <= loc[s] < rows else 0.0   # P·TOPK 条加载同时在途；
         for s in range(TOPK)]                                             #   没有这条路由（loc < 0 或越界）：不读
    acc = v[0]                                       # f32
    for s in range(1, TOPK):                         # 按槽顺序相加（与 sorted_sum 同序同舍入）
        acc += v[s]
    cdna3.buffer_store(acc.to(bf16), out[t, cols])   # RNE
```

**任务划分**
| kernel | grid × CTA | wave / lane |
|---|---|---|
| `a8w4_stream_prep` 排序 | min(⌈M·topk/256⌉, 64) × 256 线程 | 线程每段放 1 条路由（span 段），扫描时管 ⌈E/256⌉ 个连续 expert |
| `a8w4_stream_prep` 量化 | ⌈M/4⌉ × 256 线程 | wave 一行；lane 每 512 列块 16 B |
| `a8w4_route_sum` | ⌈M·H/(512·P) / 4⌉ × 256 线程 | wave 管一个 token 的 512·P 列（P = 2，H/512 为奇数时 1）；lane 每 512 列 16 B |

排序 CTA 数由 [stream_prep_sizes](stream_a8w4.py#L1190) 给出（launch 参数，不是编译变体）：每个排序 CTA 都要统计全部 R 条路由，
CTA 数随 R 增长时排序总量 ∝ R²，封顶 64 后排序段随 R 线性。排序块 BM 由 host 选
（[_stream_block_m](../../../moe_a8w4.py#L1997)：每 expert 平均 ≤ 12 行一律 16，与路由数和 H 无关）。

**流水线**
```text
prep 排序 CTA：先发本区间第一段的 id 与权重；LDS 计数清零；barrier
  直方图：每轮 4096 条路由（每线程 4 条 16 B id 读，下一轮的读先发）→ LDS 原子加 cnt[e]；起点之前的轮次里路由号在本区间之前的
    再加 bef[e]，之后的轮次不加；barrier
  扫描：padded = ⌈cnt/BM⌉·BM → 线程内求和 → wave 内 6 步 ds_bpermute 前缀和 → 4 个 wave 总和经 LDS（barrier）→ first[e]
  cur[e] = first[e] + bef[e] → LDS；barrier；本区间 span 段，每段：发下一段的读 → pos = LDS 原子加 cur[e] → 写 sorted_ids /
    sorted_weights / loc_ids
  e % n_sort == 本 CTA 的 expert：写块 expert 号与填充行（token = M、权重 0；到 4 行边界后每次 16 B）；CTA 0 的线程 0 写 num_valid
prep 量化 CTA（每 wave 一行）：读 16 B 片 → lane 内 max → 6 次 shuffle 得 amax → scale = amax/240（0 取 1）
  fast_ok(amax)：r = 1/scale 每行一次，每值 v·r 加一次 FMA 修正（quant_fast）；否则（NaN、Inf、amax < 2^-60）逐值 IEEE 除法
  每片 8 B 写 xq；ZERO：同一片的 out 写 0（16 B）；lane 0 写 xs
route_sum：lane < topk 读 loc_ids[token] → readlane 逐槽广播 → 每槽按 64 位基址建行描述符 → P·topk 条 16 B 加载同时在途
  （loc < 0 或 ≥ rows 不读、加 +0）
  f32 按槽顺序相加 → RNE 成 bf16 → 16 B 写 out[token, 列]
```
关键代码：[容量与排序 CTA 数](stream_a8w4.py#L1190)、[直方图](stream_a8w4.py#L1268)、[扫描](stream_a8w4.py#L1299)、
[放置](stream_a8w4.py#L1325)、[量化与清零](stream_a8w4.py#L1342)、[排序 CTA 主体](stream_a8w4.py#L1397)、[route_sum](stream_a8w4.py#L1085)。

**命名与不变量**：n_sort 排序 CTA 数；span 每个排序 CTA 的段数（每段 256 条路由）；EPT = ⌈E/256⌉ 每线程扫描的 expert 数；
CNT / BEF / CUR 三段 LDS 计数（每段后跟每 lane 一个哑槽）。
1. 每个排序 CTA 独立统计全部路由与本区间之前的路由，得到各 expert 的起点与自己的基址，CTA 之间不通信；
   各 CTA 的区间 [256·span·b, 256·span·(b+1)) 互不相交、n_sort·span ≥ 段数，所以每条路由恰好放一次。
2. 计数齐了才扫描、游标写完才放置，各一次 barrier；同一 expert 内的放置顺序由 LDS 原子加决定，不确定。
3. 每个 expert 的块号与填充行只由 e % n_sort 号排序 CTA 写，填充行 token = M、权重 0；越界 id 的路由 loc = −1。
4. ZERO 时每个 lane 先读完自己那片 x 再把同一片 out 写 0，所以 out 可以就是 x。

**资源**：prep 的 LDS 约 3·(256·⌈E/256⌉ + 64) 个字（E256 约 3.8 KiB、E513 约 9.8 KiB）；route_sum 不用 LDS。
排序容量按每个 expert 至多多出 BM−1 个填充行估上界（[stream_prep_sizes](stream_a8w4.py#L1190)），grid 按它发射，多出的块 CTA 退出。

**roofline 与分解：prep**（最终代码（M12 / M14 复核）bench 中位数；诊断：消融（只发量化 WG：同一 kernel 设 n_sort = 0；只发排序 WG：副本只改 grid；冷输入）、row_quant(x) 对照、连发对照）
- memory bound；流式 92 次 4.0–60 µs（中位 6.6，0.7–71% 线），实测/① 0.89–1.76（中位 1.28），22 次 ≤ 1.10×①；prefill 41 次 15–628 µs（32–73% 线），
  1.10–1.95（中位 1.37），2 次 ≤ 1.10×①。① = 2.4 µs + 字节 / 读写包络（prefill）、2.5 µs + 字节 / 4 TB/s + 2 µs 排序段（流式）；② = ①（已是唯一前端）。
- 结构：整核 ≈ max(排序段, 量化段) + 交叠损失；只发量化 WG（n_sort = 0）与 row_quant(x) 同速（0…+14%）≈ 读写包络；只发排序 WG ≈ 5–8 µs +
  0.25 ns/路由（整层 SHARED 编译 0.35–0.44 ns）。分解（prefill，µs）：

| case | 官方 | ① | 量化段 | 排序超出量化段 | 交叠损失 | 链内状态（官方 − lab） | lab 对官方 |
|---|---|---|---|---|---|---|---|
| DS TP4 M32768 | 180.8 | 142.7 | 150.2 | 0 | 31.3 | −0.8 | +0.4% |
| tp2 M32768（E513） | 135.1 | 77.5 | 79.9 | 18.6 | 29.6 | +6.9 | −5.1% |
| DS TP4 M4096 | 30.0 | 22.0 | 22.6 | 0 | 3.0 | +4.4 | −14.8% |

- 交叠损失：排序 WG 运行时与量化 WG 争 CU，DS / MiMo / MTP 整核比只量化多 2–32%；E513（TP2 / TP4）的排序段长于量化段（M32768 只排序 98.6 对只量化
  79.9 µs）。链内状态 > 10% 的 5 例都是 M ≤ 16384：单独连发比放在整条链里快（推断是前一次调用末尾 route_sum 的大写回与冷 x 读竞争），同链连发 13 例
  对官方 −4.3…+6.5%。流式：T0 占时长中位 38%，同一工作量在不同形状的整层例差 1–2.4 µs（bench 每次调用轮换深拷贝，输入冷的程度随形状族）。
- 核对：prefill T = 5.6 + max(Q, S) + 0.78·min(Q, S)（Q = 0.280 µs/MB × 3MH，S = 0.240 ns/路由，整层 ×1.85）39/41 ≤ 10%（mtp_layer_tp8 M2048 +10.4%、
  ds_tp4 M2048 −10.2%：小 M 的链内状态）；流式 T = 5.09 + 0.513·R/1000 + 3.56·(M·H/5120)/1000 µs 只有 48/92 ≤ 10%（ds 型 +12…+48%、mtp 型 −11…−18%，
  冷输入随形状族；占流式档 kernel 时间 2.8%，不影响结论）。
- 剩余差距：prefill 1.1 ms、流式 0.19 ms：排序 CTA 只统计自己的段再做一次跨 CTA 前缀和（现在为免通信每个 CTA 扫全部路由），E513 的排序段可降到
  读一遍 ids：tp2 / tp4 M32768 各 −40…−50 µs、prefill 档合计 0.5–1 ms，把握中。

**roofline 与分解：route_sum**：只在 prefill 档用（流式 Down 一律原子），数字见「route_sum 作 prefill 的末步」。

## shared expert 折叠（[shared_a8w4.py](shared_a8w4.py)，入口 `moe_a8w4._SharedFold`）
带 FP8 shared expert（DeepSeek-V4.1，路由末列 = E）的调用，不走混合 decode 的（上面两节）一律折叠，不再单独相加：shared
的两次稠密 GEMM 吃 routed 路径已量化的 x——Gate/Up 用 aiter 的 FlyDSL preshuffle FP8 GEMM（`_shared_gemm` 按 M 选 tile；gfx942
上比 CK 默认配置快），Down 在每块 M ≥ `SHARED_DOWN_MIN_M_SHORT_K`（769，I_pad ≤ 384）/ 8192 行（I576）时用本文件
的 `a8w4_shared_down`（下面“shared Down”小节；I576 的 `SHARED_DOWN_MIN_M`（1024）到 8191 行在它的 8 wave、4 wave 10 对与 4 对三种
瓦片中取估计时间最短的（按时间折算占满 ≥ 5/8 时）；tile 够多时用持久化乒乓 `a8w4_shared_down_pp`，见该小节末），其余仍用 preshuffle GEMM（`_shared_down`）——中间一步是本文件的
`a8w4_shared_mid`，结果（已乘 shared 的路由权重）写到 routed 路径最后一次规约会加它的地方。两种 Down 的结果逐位相同。
档位只按 routed 列判断（`_fold_tier`）；routed kernel 只看前 topk 列（prep 以 SHARED 编译；decode 的 kernel 以 ID_COLS = topk+1 编译，按 `common_a8w4.id_index` 跳过末列，不再拷贝 routed 列）。

| routed 档 | x 的量化来自 | shared Down 写到 | 规约 |
|---|---|---|---|
| decode（任意 M 都用槽对 Down；np / pp / wide-dd） | row_quant_decode（np / pp；Gate/Up 随之一律预量化）或计划 kernel（wide-dd） | out 本身 | 槽对 Down 的 SHARED 变体读回、相加后舍入一次 |
| 流式（原子 Down，任意 I_pad） | prep | out 本身（prep 不再清零） | routed 的 bf16x2 原子加在其上（本就不确定） |
| prefill（任意 M，含带 tile 参数的小 M） | prep | routes 末尾预留的 M 行，loc[:, topk] = 行号 | route_sum 以 topk+1 列求和 |

- decode 档的槽对 Down 用不了（w2 加一个 expert 超 4 GiB，或形状超出槽对 Down 的 LDS / lane 上限，`_decode_fold`）时，routed 改走
  流式档折叠（`_fold_tier`；流式 kernel 任意 M、任意 I_pad 可用，Down 一律原子，所以 decode 档能跑的输入照样能跑，如 E2 topk2
  H4096 I1088 M30 的块 64）。只涉及非目标形状。
- shared 的 Down GEMM 每线程写 16 B：out 未按 16 B 对齐时（decode、原子流式）GEMM 写对齐的临时缓冲，再一次拷贝进 out
  （`shared_fold_copy`，同一条流上），代价只落在未对齐这种少见情况。
- preshuffle GEMM 最多 65536 行（`gemm_kernels.PRESHUFFLE_M_MAX`：kernel 以 65536 行的 layout 看 A 和 C，超出即报错），所以
  M > 65536 时 `_shared_down` 按 65536 行分块（A、scale、C 的行视图，每块一次 GEMM，kernel 与 tile 按块的行数选）。
- Gate/Up 另按输入字节分块：每块 A（行 × H 字节）≤ `SHARED_GEMM_CHUNK_BYTES`（200 MiB）的最少均分块（`_shared_chunk`，由
  `_SharedFold` 经 `_shared_gemm(..., chunk)` 传入），H5120 每块 ≤ 40960 行，M98304 切 3 × 32768（原 65536 + 32768，多一次 launch）；
  H512 等小 H 仍是 65536 行先到。原因是 256 MB MALL：65536 行块的 A 335 MB 放不下，隔离每千行 26.3 µs（≤ 40960 行）→ 32.2 µs
  （≥ 57344 行），主循环 448 → 363 TF；切开后 M98304 层内 GU ×① 1.28 → 1.16（TP4）/ 1.27 → 1.18（TP8），整层同卡交替 0.987 / 0.984×，
  bench 4 次中位持平（GU −7.7 / −6.6%，routed prefill GU / Down 同时慢 1–2%）。Down 不跟着切：同块切与不切层内同速（1713 / 1116 µs）。
  bench M98304 为 ATOM split 的 0.94×（主干 TP4）/ 0.86×（MTP TP8）。

shared 的两次 GEMM 要求 tile_m·tile_k ≥ 每线程 16 B（四波 256 线程、两波（tile_n 32）128 线程；`_shared_gemm` 断言）：preshuffle
GEMM 的 A 按“每线程一个 16 B 片”拷进 LDS，tile 更小时拷贝覆盖的行超出 tile_m、写进另一 LDS stage，别的 wave 还在读时就是竞争
（四波 tile_m 16·tile_k 128：与别的 kernel 共享 CU 时偶发 8 行×16 列块错）。所以 M ≤ 48 的 Down（K = I_pad 640 / 384，tile_k 只能
128）用两波 (16, 32, 128)，速度与 (16, 64, 128) 相同。

**Gluon 风格**
```python
# shared_mid：256 线程，每行 G 个相邻 lane（G = mid_row_lanes：M ≤ 512 为 64（一 wave 一行），否则 I ≤ 320 为 8、其余 16），
#             grid = ⌈M / (1024/G)⌉；行内第 r 个 lane 读 gate / up 的第 r、r+G… 个 16 B 片（8 个 bf16，每次行内连续读 G·16 B）
@gluon.jit
def a8w4_shared_mid(gate_up, topk_ids, topk_weight, mq, ms, loc, base):   # gate_up bf16 [M, 2I]，mq fp8 [M, KP]
    t = (1024 // G) * gl.program_id(0) + thread_id() // G
    live = topk_ids[t, 0] >= 0 and topk_ids[t, TOPK] == E              # ATOM 的规则（首列屏蔽连 shared 一起丢）
    w = topk_weight[t, TOPK] if live else 0
    g, u = swiglu 截断(gate_up[t, :I].to(f32), gate_up[t, I:].to(f32))
    h = silu(g) * u if live else 0                                       # 丢弃的行整行为 0：Down GEMM 得 +0
    s = row_scale(行内 G 个 lane 的 DPP max(|h|))                         # amax / 240，全 0 行为 1
    q = fp8(h / s)  # G = 64：逐值 IEEE 除法；G = 8 / 16：倒数 + 两次 Markstein 修正（正确舍入，同一字节），行 amax 超出
                    # _fast_div_ok 时整 wave 回落 IEEE 除法（ballot 后 wave 一致分支）
    mq[t, :I] = q; mq[t, I:KP] = 0                                       # KP = Down 权重补零后的 K（640 / 384）
    ms[t] = s * w                                                        # 路由权重并进行 scale
    if LOC: loc[t, TOPK] = base + t if live else -1                       # 预留 routes 行
```

**次序（decode 与流式档；prefill 档在当前流上串行）**：x 量化的 kernel 之后记一个事件（`start`），侧流等它，但侧流的 GEMM → shared_mid → GEMM 在 routed
的下一个 kernel（Gate/Up）发出之后才发出（`fork`：graph 重放时 fork 不再把 Gate/Up 推后，M8–32 为先发出时的 0.89–0.99 倍）；
读 shared 结果的 kernel 之前 join。shared 链只读 routed 路径量化好的 x，输出就地（out = x）时 x 也在 shared 写 out 之前读完（decode
档的 Gate/Up 一律预量化；让侧流自己量化 x 慢 2–6%）。prefill 的 shared_mid 在 prep 之后写 loc 末列（prep 把末列置 −1），gemm2 只写 routed 列。
侧流只跟 decode 与流式档（任意 M）；prefill 档的 routed kernel 占满 CU，侧流无收益（M2048 / 4096 为串行的 1.00–1.02 倍），
在当前流上串行。graph 重放时 fork / join 本身很小（侧流不发 kernel ≈ 0，只发一个约 3 µs 的 mid 0.4–4.8 µs，含它）；
侧流链在小 M 大半藏在 routed Gate/Up 后面（decode M8 只露出 1.4–2.0 µs），M ≥ 512 几乎全部露出：对串行，decode M8 侧流省 5–7 µs，
流式 M256–1536 相差 −9.4…+3.8 µs、没有单调的边界（末节）；与 bench 的 split 参考（也是一 fork 一 join、不做最后相加）在流式档持平。fork 挪到
调用开头（侧流自己量化 x）没有收益。

**不变量**：丢弃 shared 的行 mq 全 0、ms = 0 → Down 输出 +0，整行屏蔽仍逐位 +0；route_sum 对 shared 行的 f32
求和顺序在 routed 之后、只舍入一次；除原子 Down 外结果逐位确定（graph 重放 = eager）。

### shared Down（[shared_a8w4.py](shared_a8w4.py) 的 `compile_shared_down` 与持久化乒乓 `compile_shared_down_pp`，分派 `moe_a8w4._shared_down`）
out[M, H] = bf16((mq[:, :I] · w2[:, :I]ᵀ) × ms × w2_scale)，与 preshuffle GEMM 逐位相同（每个累加链同样按 64-K 块、块内两次 MMA
的次序累加，收尾同为 (acc × ms) × w2_scale 再 RNE；权重 K 尾的补零只加 +0）。权重仍是 `shuffle_weight(16, 16)` 布局、K 补到 128
（与 preshuffle GEMM、混合 decode 共用），kernel 只读真实的 I_pad 列（I576 / 320，不是 640 / 384）。

```python
# grid = (H / NG, ⌈M / 64⌉)，64·W 线程：W = 4（激活常驻 VGPR）或 8（LDS_ACTS：激活每 64-K 步读 LDS，空出的 VGPR 让 I576 每 SIMD 2 wave）
# BM = 64（4 个 16 行子块），NG = 32·W·PAIRS 列：4 wave 的 PAIRS 4 / 10 / 20 = 512 / 1280 / 2560 列，8 wave 只用 PAIRS 4 = 1024 列
# 放置：权重 global → VGPR 直读，按 wave 的 64-K 块号 g = KB·u + kb 提前 LOOK 块发出（跨对连续）：I ≤ 384 一整对（LOOK = KB），
#       I > 384 的 4 wave 4 块、8 wave 3 块（每 CU 在途约 48）；激活与通道因子经 LDS 各读一次；收尾乘法不打包（-packed-fp32-ops）
@gluon.jit
def a8w4_shared_down(mq, ms, w2, w2_scale, out, M):
    L_a, L_ws = mq[rows, :I], w2_scale[本 WG 的 NG 列]       # 序言：64·W lane 均分 16 B 片，barrier（8 wave 且 I%128≠0 时末趟一半 lane
                                                            # 不读、写行尾不读的 16 B）
    W = {g: w2[块 g 的 2 × 16 列, 64-K] for g in range(LOOK)}   # 序言里先发前 LOOK 块（barrier 之前）
    if not LDS_ACTS: a = L_a → VGPR 常驻（lane 16q+j 持子块第 j 行每个 64-K 块的第 q 个 16 B，权重布局的 K 次序）
    else: b_next = L_a[子块 s, 0]                            # 8 wave：激活比 MFMA 提前一块从 LDS 读
    for u in range(PAIRS):              # 每 wave 一对 16 行权重块 = 32 列；通道因子提前一对读 LDS
        for kb in range(I // 64):        # 两条链 t：MFMA 行 R ↔ 本对的第 8(R>>2) + 4t + (R&3) 列（权重作 A、16 行激活作 B）
            g = KB * u + kb
            if g + LOOK < KB * PAIRS: W[g + LOOK] = w2[块 g + LOOK]     # 本块里发 LOOK 块之后的权重
            b = b_next if LDS_ACTS else a[:, kb]
            if LDS_ACTS and g + 1 < KB * PAIRS: b_next = L_a[子块 s, (g + 1) % KB]   # 每子块一条 16 B ds_read
            acc[t][s] += mfma(W.pop(g)[t], b[s])                        # × 2 个 MMA × 4 个子块 × 2 条链
            收尾(对 u-1 的子块 s，若 min(s+1, KB−1) == kb)：(acc × ms[行]) × L_ws[列] → RNE bf16 → lane 16q+j 存第 j 行的 8 列（16 B）
            if I > 384 and 本块带收尾子块:   # 37 条收尾 VALU 用 sched_group_barrier 排进本块 16 条 MFMA：前 5 条后各 3 条、其余各 2 条
                interleave(MFMA, VALU)
            sched_barrier()             # 每个 64-K 块收口：本块的权重 load、MFMA 与收尾子块不被调度器挪出本块
    收尾(末对，全部子块)
```

| 层级 | 形状 / 数量 | 负责的数据 |
|---|---|---|
| grid | (H / NG, ⌈M / 64⌉) | 64 行 × NG 列 |
| CTA（64·W 线程） | W = 4 或 8 个 wave | 64 行激活与 NG 个通道因子经 LDS 各读一次；wave w 负责第 w 组 PAIRS 对 |
| wave | PAIRS 对 × 32 列 | 每对 2 条 MFMA 链 × 4 个子块，累加器 32 个 f32 / lane |
| lane | l = 16q + j | 子块第 j 行；写本对第 8q…8q+7 列（16 B） |

- 资源（ISA）：VGPR TP8（I320，PAIRS 20）222（每 SIMD 2 wave），TP4（I576）292 + AGPR 36（每 SIMD 1 wave），无溢出；LDS 64·(I+16) + 4·NG B
  （I320、NG 2560：31744 B，每 CU 2 个 WG；I576：48128 B，每 CU 1 个，与 VGPR 限制一致）；8 wave（I576、NG 1024）VGPR < 200、
  LDS 41984 B，每 CU 1 个 WG = 每 SIMD 2 wave。
- 输出越界：描述符从本块首行起、长度到 M 为止，M 以外的行读 0、写被硬件范围检查丢掉（不分支）。
- PAIRS（`_shared_down_config`）：I ≤ 384 时 M ≤ 4096 为 4、≤ 16384 为 10、以上 20；I576 时 M < 8192 为 8 wave 的 4、4 wave 的 10 或
  4 wave 的 4（见瓦片选择；4 wave 的 4 对由 config 第三个值 WAVES 4 指定）、≤ 16384 为 10、以上 20；除 I576 的 M < 8192 外，N 不是
  128·PAIRS 的倍数时回落 4（K > 384 且 N % 1024 = 0 时这也是 8 wave：`_shared_down_kernel` 不给 WAVES 时由 PAIRS 推导）（隔离扫描）；
  I576 从 8192 行起、I ≤ 384 任意 M 先判 PAIRS 0（持久化乒乓，本小节末）。
- `SHARED_DOWN_NT_MIN_M`（2048）行起写回带非临时位（整层持平到快 0.8%；M1024 一快一慢 ±2%，不带）；I576 M < 8192 的三种瓦片一律带。
- 不打包 FP32（kernel 的 target feature `-packed-fp32-ops`，docstring 流水线规则 4）：否则编译器把收尾的标量乘法打包成 v_pk_mul_f32
  （8 wave 97 条、4 wave PAIRS 10 / 20 218 / 542 条），它不与 MFMA 并发；关掉后 0 条、逐位相同，隔离各瓦片快 0–5%（8 wave M2048
  34.9 → 33.8、PAIRS 10 M8192 142.0 → 139.8、I320 PAIRS 4 M8192 80.0 → 76.1 µs），层内 TP8 M1024–4096 0.95–0.96×。
- ATT（MTP TP8 M8192，层内，激活改经 LDS 之前）：VMEM 发射停顿 47%、waitcnt 16%、VALU 16%、MFMA 17%，每 wave 344 条 VMEM（权重 200、写 80、
  因子 40、激活 20）——激活与因子改经 LDS 后隔离再快 7–10%（I576 M4096 89 → 80 µs）。
- 提前 LOOK 块、收尾穿插与 8 wave 激活提前读（docstring 规则 2 / 5 / 6，逐位不变）：ATT（K576 M32768）每 CU 在途均值 / p90 37 / 47（8 wave
  M4096 43 / 62）、收尾 VALU 有 89% 落在 MFMA 忙时、MFMA 忙 78%；隔离 K576 4 wave M8192 / 16384 / 32768 129 / 244 / 466 µs（374 / 396 / 415 TF，
  不用这三条时的 0.92–0.94×），8 wave M1024–6144 0.91–0.92×；层内 TP4 shared Down 0.92–0.96×、整层 0.995–0.999×。K ≤ 384 两个 WG 互相填空，次序不影响（±1%）。
- 未采用（隔离同进程实测）：权重按原布局整行合并读（与置换读同速）、每 lane 8 B 写（慢 17–36%）、BM 32 / 48 / 96 / 128（慢或同速）、
  K ≤ 384 的穿插与少提前（±1%：K320 受 VMEM 发射所限，不是在途数）、8 wave 只提前 2 块（在途 p90 48，慢 2.5%）、权重提前 5 / 6 块（无益）、
  s_setprio（8 wave 慢 0.3–0.9%）、8 wave 把上一对的收尾全放末块（比摊到块 1..4 慢 3–6%）。
- 门槛（`SHARED_DOWN_MIN_M_SHORT_K` 769；I576 从 8192 行起 4 wave 或持久化乒乓，以下见瓦片选择）按独占卡整层 graph A/B 定（preshuffle / 本 kernel）：I320 MTP
  M1024 / 2048 / 8192 / 32768 0.999 / 1.029 / 1.022 / 1.041×、主干 M1024 / 1536 / 4096 1.011 / 1.019 / 1.012×；I576 主干 M1536 / 2048 /
  4096 / 8192 / 16384 0.998 / 1.009 / 1.000 / 1.006 / 1.008×，MTP M1152 / 2048 / 32768 0.980 / 0.993 / 1.025×；I576 M4096 4 wave 层内
  eager 92 → 103 µs（PAIRS 20 只有 128 个 WG）。K > 576 不用（激活整段常驻 VGPR / LDS）。
- 瓦片选择（I576、`SHARED_DOWN_MIN_M` 1024 到 8191 行，[_shared_down_config](../../../moe_a8w4.py#L2722)）：8 wave 4 对（1024 列，要 N % 1024 = 0）、
  4 wave 10 对（1280 列，要 N % 1280 = 0）与 4 wave 4 对（512 列；config 的第三个值 WAVES 4，不给时 K576 的 4 对建 8 wave）各算估计时间
  = 轮数 · 列数 · 每列代价 4 / 4 / 5（轮数 = ⌈WG 数 / CU⌉，WG 数 = ⌈M/64⌉ · N / 列数，CU 数取 `_cu_count`），取最小者，并列按此序；
  该瓦片按时间折算的占满率 WG 数 · 4 / (轮数 · CU · 代价) < 5/8 时改 preshuffle（盈亏点：8 wave 两轮 62.5% 满的 M1280 实测 1.003×；
  80 CU、N5120 不触发，N4608 的 M1280 / 1281 落在两侧）。
- 依据：三种瓦片的时间都按轮数阶梯增长（隔离每轮约 14.7 / 18.5 / 9.4 µs，前两种满轮为同行数 preshuffle 的 0.69–0.75×，4 对每列贵约
  1.25×：每 WG 的固定开销摊在一半的列上），preshuffle 的细 tile 按行数增长；所以按“轮数 × 列数 × 代价”比，满轮的 4 对也输给 90% 满的
  8 wave（M4608 73.6 / 74.1 / 81.8 µs，8 wave 与 10 对并列取 8 wave）。80 CU、N5120 的分段：8 wave M1024、1537–2048、2561–3072、
  3841–6144、6401–7168、7681–8191；10 对 M1025–1280、2049–2560、3073–3840、6145–6400、7169–7680；4 对 M1281–1536。
  隔离 µs（preshuffle → 8 wave / 10 对 / 4 对）：M1024 24.7 → 16.9 / 19.7 / 19.3、M1088 26.8 → 29.7 / 19.7 / 27.9、M1365 31.9 → 29.9 /
  37.1 / 28.1、M1536 34.4 → 30.0 / 37.2 / 28.4、M1664 37.0 → 30.2 / 37.3 / 36.8、M3328 66.8 → 59.5 / 55.9 / 63.7、M7680 149.6 → 117.3 /
  112.7 / 135.5；量过的 22 个 M 规则都选中最快的瓦片，输出逐位等于 preshuffle。
  整层：8 wave 在 bench 的 TP4 M1024 / 2048 / 4096 层内 0.83–0.90×、整层 0.986–1.002×（80 CU，规则 2 / 5 / 6 之前）；10 对在
  MTP TP4 M1152 / 1280（侧流，同卡 ABBA）0.999 / 0.997×，同进程 graph 的主干 TP4 M2304–7680（串行，bench 无此 M）0.994–0.999×；
  4 对在主干 TP4 M1536、MTP TP4 M1365（侧流，同卡 ABBA）层内 0.92 / 0.96×、整层 1.000 / 0.999×（侧流的收益被并发藏住）。
- 瓦片选择未用：按整轮占满率分层（≥ 7/8 先、4 对次、约 0.63 再）——4 对每列贵，分层会在 M1088 / 1600 / 1664 / 3328 选 4 对（为 preshuffle
  的 1.04 / 1.02 / 1.00 / 0.95×，最快的 10 对 / 8 wave / 8 wave / 10 对为 0.74 / 0.85 / 0.82 / 0.84×）；80 CU 的 M8191 仍是 8 wave
  （乒乓隔离 98.7 对 117.9 µs，0.84×，用例钉住）。

#### 持久化 8 wave 乒乓（[compile_shared_down_pp](shared_a8w4.py#L683)，`_shared_down_config` 返回 PAIRS 0）
同一 GEMM、同样的输出位（docstring 规则 1），改为 256 行 × 1024 列的 tile：两组 wave 一算一装，权重经 LDS 给 256 行共用（上面的瓦片
每 64 行重读一遍），WG 持久化地走多个 tile。分派（N % 1024 = 0、I 256–576：[shared_down_pp_supported](shared_a8w4.py#L672)；
tile 数 = ⌈M/256⌉ · N/1024）：I576 从 8192 行起且每 CU ≥ 2 个 tile（80 CU 的 M8192 为 160 个，正好两满轮）、I ≤ 384 每 CU ≥ 8 个（80 CU 即
M ≥ 32513），且整轮占满率 ≥ 7/8；其余照旧。

**Gluon 风格**
```python
# grid = G = min(tile 数, CU 数向下取 N/1024 的倍数)（持久化，每 CU 1 个 WG），512 线程 = 2 组 × 4 wave，组 1 晚一个 phase
# 放置：激活全 K 常驻 VGPR（wave 管 32 行 = 2 个子块；下一 tile 的在本 tile 内提前装：前 act_db 块（I ≤ 384 全部，否则 4 块）进
#       独立寄存器、每段 1 条，其余进最后一个 column tile 读完的寄存器）；权重 global → VGPR（提前 2 段）→ LDS 双槽（每段两个
#       64 列 × 64-K 块 = 8 KiB，组 g 装第 2i+g 块）→ VGPR，8 个 wave 共用；通道因子序言进 LDS；累加器两套（column tile h 用 h % 2），
#       收尾在 h+1 的计算段里（最后一个摊进下一 tile 的前几段）；写回每 lane 16 B、non-temporal，每个内存段最先发
@gluon.jit
def a8w4_shared_down_pp(mq, ms, w2, w2_scale, out, M, G):
    wg, g = gl.program_id(0), wave_id() // 4              # g：组（4 个 wave）
    cg = wg % (N // 1024)                                 # 本 WG 固定的 1024 列组：权重与因子只此一组
    Wl = gl.allocate_shared_memory(fp8, [2, 2, 64, 64], …)   # 槽 i % 2 放第 i 段的两块（两组各写一块）
    F = gl.allocate_shared_memory(f32, [1024], …)
    Wr = {i: cdna3.buffer_load(w2[第 i 段的块 2i+g]) for i in range(3)}   # 序言：W(0..2)、因子、首 tile 的激活（晚装的块除外）
    a = cdna3.buffer_load(mq[首 tile 的本 wave 32 行, :])
    F.store(w2_scale[cg 的列]); Wl.index(0).index(g).store(Wr.pop(0)); gl.barrier()
    if g == 1: stage_end()                                # 组 1 晚一个 phase：此后一组在计算段时另一组在内存段
    for tile in range(wg, n_tiles, G):                    # 稳态：相隔 G 个 tile，流水线跨 tile 不排空
        for i in range(K // 8):                           # 段 i = 第 2i、2i+1 个 64-K 块（16 个 column tile × K/64 块 / 2）
            s_setprio(0)                                  # —— 内存段 ——
            buffer_store(上一计算段的收尾字 → out)           # 每个内存段至多一次、最先发
            Wl.index((i + 1) % 2).index(g).store(Wr.pop(i + 1))   # W(i+1) r→s：该槽在内存段 i−1 已被两组读完
            Wr[i + 3] = cdna3.buffer_load(w2[第 i+3 段的块])        # 提前 2 段；越过本 tile 即下一 tile 的 W(1)、W(2)
            if i == 0: rs = ms[本 tile 的行]
            按 acts[i] 发激活加载（下一 tile 的前 act_db 块每段 1 条，其余每段至多 1 个 64-K 块）
            b, f = Wl.index(i % 2).load(…), F.load(本段收尾的列)   # LR W(i)：8 × 16 B
            wait_lds(); stage_end()                        # 本 wave 的 LDS 读写完成：W(i+1) 对两组可见、W(i) 已读完
            s_setprio(3)                                  # —— 计算段 ——
            for h, kb in 段 i 的两块:                       # 每块 16 条 MFMA：2 对 × 2 链 × 2 条 MMA × 2 子块
                acc[h % 2] = cdna3.mfma(b[块], a[kb], acc[h % 2])   # 权重作 A、激活作 B（链与 K 次序同 4 wave 瓦片）
            epi[i] / wrap[i] 的收尾：(acc × rs) × f → RNE bf16    # VALU 用 interleave 排进 32 条 MFMA（每条后 2–3 条）
            s_setprio(0); stage_end()
    末 tile 最后一个 column tile 的收尾与写回；if g == 0: stage_end()   # 两组的 barrier 数对齐
```

| 层级 | 形状 / 数量 | 负责的数据 |
|---|---|---|
| grid | G = min(tile 数, CU 数向下取 N/1024 的倍数) | WG c 走 tile c、c+G、…：列组固定为 c % (N/1024)，行块相隔 G/(N/1024) |
| CTA（512 线程） | 2 组 × 4 wave | 256 行 × 1024 列 = 16 个 64 列 column tile；每段两块权重经 LDS 给 8 个 wave |
| wave | 32 行（2 个子块）× 当前 column tile 的 64 列 | 全 K 激活常驻 VGPR；每块 16 条 MFMA；组 g 每段装第 2i+g 块 |
| lane | l = 16q + j | 子块第 j 行；写 column tile 里对 p 的第 8q…8q+7 列（16 B） |
| K 步（段） | 2 个 64-K 块；每 tile K/8 段 | 内存段 + 计算段，各以 barrier 收口 |

**流水线**（组 1 晚一个 phase：同一时刻一组在计算段、另一组在内存段，每 SIMD 的两个 wave（w、w+4）一算一装）
| phase | MFMA / VALU | LDS → VGPR | VGPR → LDS | DMA 与写回 | 优先级 |
|---|---|---|---|---|---|
| 内存段 i | — | W(i)（8 × 16 B）、本段收尾的因子 | W(i+1)（本组一块） | 先 store 上段收尾字，再取 W(i+3)、行 scale（i = 0）、acts[i] | 0 |
| 计算段 i | 32 条 MFMA（块 2i、2i+1）+ epi[i] / wrap[i] 的收尾 | — | — | — | 3 |

序言：因子、W(0..2)、首 tile 的激活；W(0) 与因子 r→s，barrier，组 1 多一个 barrier。tile 衔接：末两段取的权重即下一 tile 的 W(1)、W(2)，
下一 tile 的激活在末 3 段前发完，最后一个 column tile 的累加器与行 scale 随循环带入下一 tile，用上一 tile 的描述符收尾；收尾：末 tile 的
最后一个 column tile 收尾并写回，组 0 多一个 barrier。关键代码：[静态计划](shared_a8w4.py#L611)、[序言](shared_a8w4.py#L884)、
[tile 循环](shared_a8w4.py#L920)、[内存段](shared_a8w4.py#L958)、[计算段](shared_a8w4.py#L988)、[收尾](shared_a8w4.py#L1033)、[G](shared_a8w4.py#L1067)。

**命名与不变量**：见 docstring 的 Naming 与 Pipeline rules 1–7（输出位、双槽与 lgkmcnt(0)、M 以外的行只走 VGPR 偏移、跨 tile 携带、下一 tile
激活匀发、store 先发与每段收尾子块数、不打包 FP32 与 non-temporal）；静态计划 `shared_down_pp_plan`（纯 Python，也是下标的 CPU 模型）只在
I 256–576 成立（更短的 K 会让几个 column tile 的收尾绕进下一 tile）。

**资源**：VGPR I256 195 / I320 209 / I384 227 / I448 217 / I512 225 / I576 229，AGPR 0、无溢出（SGPR 106，少量溢到 VGPR lane）；
LDS 20 KiB（2 槽 × 8 KiB 权重 + 4 KiB 因子）；每 CU 1 个 WG（每 SIMD 2 wave）。
- 实测（同进程隔离，冷操作数，4 wave 瓦片 → 乒乓，输出逐位同）：K576 M8192 128.5 → 98.9 µs（0.77×，488 TF）、M16384 243.9 → 202.5
  （0.83×，477 TF）、M32768 457.9 → 425.7（0.93×，454 TF）、M65536 939 → 866；K320 M32768 310.7 → 282.6（0.91×）。ATT（K576 M32768）
  SIMD MFMA 忙 78.2 → 90.2%（稳态 92.1%，序言 1.5% + 收尾 0.5%）；K320 64.4%（内存段比计算段长 27%）：两种 tile 写回都约 1.2 TB/s
  （每行每 column tile 只写 128 B）。
- 层内（同卡 ABBA，eager）：K576 M8192 0.865 / 0.880×（主干 / MTP，整层 0.997 / 0.995×）、M16384 / 32768 / 98304 0.85–0.89×，
  K320 M32768 / 98304 0.92 / 0.93×；K320 M8192 / 16384 1.04–1.06 / 0.99–1.00×（层内每条 store 贵约 50%），所以 I ≤ 384 要每 CU ≥ 8 个
  tile；整层 0.995–1.004×（shared Down 约占层的 4%）。
- 未采用：每 tile 一个 WG（每 CU 只放 1 个 8 wave WG，序言 10–12%、收尾 2–7% 露出，只快 2–8%）、512 列 tile、只等 ds_write 的部分
  lgkmcnt（双槽下竞态、结果错）、K576 每段两个收尾子块、其他 cache 位（sc1 慢 1.5×、普通 store 慢 7–26%）、VALU 均匀 1:1 摊开、s_setprio 0/1（±1%）。

**roofline 与分解：shared Down（本 kernel）**（占线与实测/① 为现代码 bench 4 次中位；分解表是固定 load 位置之前的诊断：隔离链、消融（不写回 / 不收尾）、链前加负载复现层内态）
- compute bound；串行 22 次：K576（TP4）乒乓 8 次（M8192 / 16384 / 32768 与 M98304 的两块）76–102% 线、实测/① 0.98–1.28（到线 2），
  8 wave（M2048 / 4096）4 次 64–71%、1.34–1.42；K320（TP8）4 wave（M4096–16384）6 次 59–68%、1.45–1.62，乒乓（M32768 与 M98304 的
  两块）4 次 72–79%、1.26–1.37；侧流 56 次 12–65%、1.33–2.33（PAIRS 4 的 WG 数在 80 CU 上不整：TP8 M1152 3 WG/CU）。
  ① = T0 + 有用运算（K = I_pad）/ 450 TF。
- 模型（4 wave 瓦片）：T = t0 + ⌈WG/80⌉ · PAIRS · t_pair；K576 每对 2.15 µs（1 WG/CU，351 TF）、t0 3 µs，K320 每对 1.27 µs（2 WG/CU，按每 CU 槽 330 TF）、t0 4 µs；
  隔离 21 点残差 −2.9…+6.5%。分解（µs；单独 = 消融各项之和，层内态由链前负载复现）：

| case | 官方 | ① | MFMA + 读激活 | 收尾 VALU 与 store 发射 | 写回流量 | 前序 Gate/Up 的功耗态 | 层内态 | 合计（对官方） |
|---|---|---|---|---|---|---|---|---|
| DS TP4 M32768（PAIRS 20） | 609.1 | 431.9 | 413.0（0.96×①） | 72.5 | 48.8 | 25.0 | 3.4 | 562.7（−7.6%） |
| DS TP8 M32768（PAIRS 20） | 366.2 | 241.0 | 203.1（0.84×①） | 49.7 | 56.7 | 33.5 | 0 | 343.0（−6.3%） |
| DS TP8 M4096（PAIRS 4） | 53.7 | 32.2 | 29.3 | 8.3 | 6.2 | 0.7 | 5.6 | 50.1（−6.7%） |

- 上表是收尾穿插之前的分解：MFMA 与读激活本身已到 ① 的 0.84–0.96×；当时收尾与写回不和下一对的 MFMA 重叠，占单独时长 23%（K576）/ 34%（K320）——
  K576 的收尾 VALU 现已穿插进 MFMA（上面一条），K320 仍是；前序 Gate/Up 留下的功耗态再 +2–11%（链内对单独），层内再 +4–25%（官方对链内）。
- 固定 load 位置（每个 64-K 块后 sched_barrier；不固定时调度器把 K576 下一对 18 条权重 load 中的 16 条沉到收尾的 store 之后，
  下一对等权重时连带等这些 store）与收尾按子块摊到块 1..4（K < 320 时余下子块落在末块），逐位相同：隔离 K576 M8192 145 → 141、
  M32768 527 → 504 µs，K320 −2.4…−4.3%；层内 TP4 M8192–32768 −3.2…−6.2%（M32768 ×① 1.39 → 1.30）、TP8 M1024–32768 −1.2…−4.0%。
- 剩余差距：K576 的乒乓 M ≥ 16384 已到 0.88–1.02 线、M8192 0.76–0.78（每 64 行重读权重与每 WG 序言都已消去）；K576 M < 8192 仍是每 64 行
  重读权重的 8 / 4 wave 瓦片（M8191 钉在 8 wave，乒乓隔离 0.84×）；K320 是写回受限（两种 tile 写回都约
  1.2 TB/s ≈ 390 TF 封顶，层内 M8192 / 16384 乒乓反慢），要改写回形状才能再快，把握低。

**roofline 与分解：preshuffle GEMM**（aiter 外部 kernel；最终代码（M12 复核）bench 中位数；诊断：隔离链、链前加负载复现层内态、M32768–65536 细扫、分块对照）
- Gate/Up（N = 2·I_pad，K 5120）：串行档（M ≥ 2048）25 次 77–98% 线（中位 88%），实测/① 1.02–1.24（中位 1.10）：到线 4（TP4 M16384 / 32768，DS 与 MTP），
  另 7 次 ≤ 1.10×①（现代码 bench 4 次中位）。隔离主循环 448 TF（TP4）/ 422 TF（TP8），M ≤ 45056 隔离 = ① 的 0.98–1.08×，
  kernel 已在 ①；官方多出的是层内态 +1–21%（前面 routed 的计算与脏数据回写；链前加 1 ms GEMM + 256 MiB 写复现 MTP ±4%，DS 的 routed 更重、再多 2–9%；M98304 每个 32768 行块
  隔离 ≈ ①，层内 +14–18%）。块 A 超过 256 MB MALL 时主循环 448 → 363 TF（TP8 422 → 356），所以按字节分块（上一节）。
- 侧流（decode / 流式档 M4–1536）54 次的官方时长含与 routed 的竞争（ds_tp4 M128 348.5 对隔离 10.1 µs），按隔离为 1.10–2.5×①：M ≤ 256 是每 WG
  10 个 512-K 步 × 0.564 µs 的串行延迟（7.6 µs），M768 / 1365 / 1536 是 80 CU 的尾波。
- Down（N 5120，K = I_pad 补到 128 的倍数；TP4 M < 1024 与瓦片按时间占满 < 5/8 的 M（80 CU、N5120 无）、TP8 M < 769 用它）：串行 4 次（TP4 M2048 / 4096，现由 8 wave
  跑）1.63–1.85×①，收尾不与主循环重叠（bf16 每 lane 2 B 写，M4096
  固定段 27.3 µs）+ K 补零 640/576（+11%）；侧流 M ≤ 128 每 WG 只有 3–5 个 K 步（延迟），隔离 1.1–1.9×①。
- 分解（µs；层内因子由链前负载复现）：

| case | ① | 分解 | 模型 | 官方 | 模型对官方 |
|---|---|---|---|---|---|
| DS TP4 M4096 · Gate/Up | 109.8 | 有用 MFMA 107.4 + 固定 / 尾波 9.1 = 隔离 116.5；层内 ×1.103 | 128.5 | 133.8（MTP 128.0） | −4.0%（MTP +0.4%） |
| DS TP4 M4096 · Down | 56.1 | 有用 MFMA 53.7 + K 补零 6.0 + 收尾 27.3 = 87.1（隔离实测 82.4）；层内 ×1.092 | 90.0 | 95.5（MTP 91.6） | −5.8%（MTP −1.7%） |

- ① = T0 + 有用运算 / 450 TF（M ≥ 512）或冷读包络（小 M）。核对：串行档 70 次（Gate/Up、mid、Down）按“隔离拟合 × 层内因子”63/70 ≤ 10%（M98304 用隔离
  实测）；超出 7 次：DS M2048–8192 的层内态比复现的更深（+10…+14%）、mid 的绝对差只有 1.5–2 µs、M98304 块 1 +10.4%；代表例 9/9 在 8.2% 内；kernel 未变，
  冻结时的隔离模型残差 −1…−6%。
- 剩余差距：层内态（M2048–8192 +6–16%、M98304 每块 +14–18%）不是 kernel 能改的。

**roofline 与分解：shared_fold_mid**（最终代码（M12 复核）bench 中位数；诊断：ISA、隔离链）
- memory bound，但 VALU 发射受限：M > 512（每行 8 / 16 lane）的常用路径每行 986（I576）/ 488（I320）VALU 周期（每 wave 740 / 730 条 VALU，其中
  82 条超越函数按 1/4 速率），1.69 GHz 下 M32768 预测 62.1 / 32.0 µs，隔离 62.1 / 33.6；访存（① 23.5 / 14.1 µs）被藏住。
- 串行 22 次 13–41% 线（中位 29%），实测/① 1.76–3.17（中位 2.54），隔离 1.39–2.64；侧流 54 次官方 1.25–3.00（含竞争；隔离 1.0–2.0；M ≤ 512 一 wave 一行：T0 + 每行
  2480 周期，3–5 µs）。① = 冷读包络。分解：DS TP4 M32768 67.6 µs = T0 2.4 + VALU 59.7 = 隔离 62.1，层内 ×1.016 → 63.1（对官方 −6.7%）。
- 剩余差距：串行档超出 ① 0.49 ms（每值约 18 条 VALU + 2.3 条超越函数）；只有并进 Gate/Up GEMM 的收尾（②，要按行 amax：tile_n 覆盖 2·I_pad
  或两遍 scale）能消掉，把握低。

## ATOM 的 split 链（只作 bench 的 a8w4_split 对照）
算子里没有 split：shared 只走混合 decode 或折叠（上一节）。bench 的 a8w4_split 对照按 ATOM 的 split 臂计时（测试文件自带实现，
不计最后相加）：per_token_quant_hip(x) → CK gemm_a8w8_bpreshuffle(gate / up) → silu_and_mul → per_token_quant_hip(mid)
→ Down 输入补零（fill + copy）→ CK GEMM(Down)；它不是本算子的 kernel，不做 roofline 分解。

## 链路与空隙
整层墙钟（CUDA graph 重放）= 主流 kernel 之和 + graph 下的时钟变化 + 侧流的 fork/join 与露出；下表按档拆开并核对（最终代码（M12 / M14 复核）
bench 中位数；诊断：graph lab（跳过某 kernel、侧流只留一个 / 不发 kernel、侧流改串行）、graph 时间线、ATT 的时钟计数、连发 / 停顿对照）。

| 档（整层例） | 墙钟 = | 核对 | shared 增量（墙钟 − routed-only） |
|---|---|---|---|
| 混合 decode（M1–10） | Gate/Up、Down 各自的 graph 时长 + 交互 0–2.1 µs；graph 下比 eager 慢 2–13% / 0–8% | graph lab 5 例对官方墙钟 −2.3…+0.2% | 0.8–7.2 µs（② 1.3–2.3） |
| 折叠 decode（M4–10） | 主流 eager 和 + 主流在 graph 里的变慢与 fork/join 1.2–9.2 + 侧流露出 6.0–8.8 µs | graph lab 3 例对官方墙钟 −3.1…+0.3% | 3.5–10.0 µs（② 1.3–2.3）；墙钟 − 主流 eager 和 9.4–17.6 µs |
| 流式（M11–2048） | routed kernel 中位和 + 3 个边界（−2…+16 µs，多数 ≤ 7）+ shared 增量 | graph 时间线 8 例，侧流越界与官方增量一致 | M ≤ 256 4–16 µs；M ≥ 512 22–77 µs |
| prefill（M ≥ 2048，串行） | 主流 kernel 和：相邻 kernel 的开始 = 上一个的结束，空隙 ≈ 0 | graph 墙钟对 eager kernel 和 −1.0…+1.7%（中位 −0.3%） | 串行的 Gate/Up + mid + Down，route_sum 多读一列 |

- 例（各项之和对官方墙钟）：mtp_layer_tp4 M6（混合）Gate/Up 32.67 + Down 17.18 + 交互 0.71 = 50.56 对 51.47 µs（−1.8%）；ds_layer_tp4 M10（折叠）
  主流 eager 和 102.23 + graph 变慢与 fork/join 9.19 + 侧流露出 8.75 = 120.17 对 119.81 µs（+0.3%）；ds_layer_tp4 M1536 的 shared 增量 76.6 µs ≈ 侧流
  越过行量化 66.6 + join 后 Down 再晚 10.8；ds_layer_tp4 M32768 graph 墙钟 12902.4 对 eager kernel 和 12910.9 µs（−0.07%）。
- graph 下的时钟：decode 的 graph 连续重放没有主机空隙、平均功率更高，PTL 把时钟从 1.84–1.85 压到 1.57–1.65 GHz（−11…−15%），每 wave 周期数不变
  （ATT）——decode kernel 受核心时钟限制，混合 decode 的墙钟因此比 eager 主流和高 −2.9…+13.5%；流式 Down 在链内 1.39–1.57 GHz（单独 1.58–1.65）；
  prefill 连发比每次调用后停 20 ms 慢：Gate/Up 0–11%（M98304 ≈ 0）、Down M ≤ 8192 0–14%、M ≥ 16384 ±2%。
- 相邻 kernel 的空隙：graph 里真实 kernel 的槽 ≈ 它的 eager 时长（派发与收尾和前一个 kernel 重叠）；紧跟 Gate/Up 的 Down 多记 0.25–0.40 µs、
  紧跟大 Gate/Up 的行量化多记 0.6–1.5 µs（spacer）。
  少一个 kernel 省的是它的 T0（约 2–2.5 µs）与这点记账。
- fork / join：侧流不发 kernel 时 ≈ 0（−5.3…+0.8 µs），只发一个约 3 µs 的 mid 时 0.4–4.8 µs（含它）——跨流同步只在两边都有 kernel 时付；流式里 fork
  让 Gate/Up 起点比 prep 终点晚 4.8–5.5 µs，join 后 Down 再晚 0–11 µs。
- 侧流的露出与竞争（完整折叠 − 侧流只留 mid）：decode M8 1.4–2.0、流式 M64 9.5、M1024 34.9–51.1 µs，隔离的 shared 链 graph 14–16 / 19 / 41–62 µs——
  小 M 大半藏住；M ≥ 512 时 routed Gate/Up 与 shared GEMM 都吃满 CU，并发只省掉空转：侧流 GEMM 比并发的 routed Gate/Up 还长（ds_layer_tp4 M1536 580 对 531 µs），之后
  shared mid + Down 串行、routed Down 等 join，侧流越过 routed 行量化 25–67 µs，行量化并发时也慢（17.7 对 8.0、37 对 10 µs）。串行与侧流在流式
  M256–1536 相差 −9.4…+3.8 µs、没有单调的边界；decode M8 侧流省 5–7 µs。
- 侧流越界不是空闲，join 后移是零和：prep 清零 + shared Down 原子加、join 移到 routed Down 之后，ds_tp4 M1536 的 routed Down
  365 → 432 µs、shared Down 42 → 106 µs（原子收尾与 routed Down 抢 CU 与 L2 原子单元），改路径的 37 例慢 0.4–14%（不原子、只挪 join 的上限原型
  也只到 0.987–1.019）。每条跨流边固定约 5 µs（fork 4.7–5.1、join 5.5–10.4 µs，侧流早已结束时也付），挪 join 不减边数；能省的只有少一条边
  （串行，或把 shared 并进 routed kernel）。
- shared 增量合计 19.2 ms，占 95 个整层例墙钟和的 14%；增量 / ②：串行（prefill）1.23–1.90（M98304 最低）、侧流 1.13–8.94、混合 0.61–5.42；
  混合 decode 比关掉它（折叠 + 侧流）少 3.1–17.4 µs。
- 链路可达上限 ②（合并 / 融合后，对实测）：
  - decode：② = 整条链最少字节（含 shared）的冷读包络 + 0.8 + 1.8 µs（只留一次 Gate/Up → Down 的全设备依赖，行量化、fork/join 与中间量往返不再
    付费）；墙钟 / ② = 1.43–2.02（routed）、1.45–2.11（混合）、1.76–2.20（折叠），主流 Σ实测 / Σ① = 1.19–1.82 / 1.29–1.79 / 1.40–1.61；
  - 流式 routed 链：Σ① / 实测 0.42–0.77（Gate/Up① + Down① 占 Σ① 的 89–98%）；② 再把 mid 量化并进 Gate/Up 收尾只多省 1–2%（核内量化实测更慢，
    这一项目前不可达）；侧流越界只能靠少一条跨流边省（见上）；
  - prefill routed 链（205 次发射 175.3 ms）：Σ① 135.8 ms（实测 1.29×）；②a 119.3 ms（Gate/Up 写 FP8 mid、Down 原子累加，行量化与 route_sum
    消失，1.47×）；②b 127.7 ms（H5120 M ≥ 16384 保留 route_sum，1.37×）；
  - shared 增量的下限 ② = max(shared 字节 / 4 TB/s, shared 运算 / 450 TF)：混合 1.3–2.3 µs；串行 DS TP4 M32768 1288 对现在 1674 µs。
