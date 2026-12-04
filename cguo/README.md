# FlyDSL 替换 CK `mha_batch_prefill_func`（P0）

背景见 `/shared_nfs/cguo/ckattn/ckattn.md` 第 4.4 节：P0 是 `mha_batch_prefill_func` → `module_mha_batch_prefill`（CK `fmha_batch_prefill`）。它是 SGLang 在 ROCm 上默认 MHA 后端的 prefill / extend 路径，bf16 模型在 gfx950 和 gfx942 上都会落到 CK。

本目录是第一步：先写一个代码量少的 naive FlyDSL 版本，和 CK 对齐精度，并提供精度 / 性能对比工具，后续在此基础上逐步把速度逼近 CK。

| 项目 | 版本 |
|---|---|
| aiter | `cguo/dev_attn`，基于 `21ef5898f` |
| CK 子模块 | `39483cc9` |
| FlyDSL | `0.5.5`（`requirements.txt` 锁定版本） |
| 镜像 | `vllm/vllm-openai-rocm:latest`（digest `3cb773d23f06`），HIP 7.15，torch 2.13.0 |
| GPU | MI355X（gfx950），单卡 |

## 1. 环境

```bash
# 宿主机：GPU 1 对应 renderD184 / card56（KFD node 9）
docker run -d --name cguo-ckattn-gpu1 \
  --device /dev/kfd --device /dev/dri/renderD184 --device /dev/dri/card56 \
  --security-opt seccomp=unconfined --shm-size 16g \
  -v /shared_nfs/cguo/ckattn:/shared_nfs/cguo/ckattn \
  --entrypoint sleep vllm/vllm-openai-rocm:latest infinity

# 宿主机：CK 子模块（仓库里默认是空的）
cd /shared_nfs/cguo/ckattn/aiter && git submodule update --init --depth 1 3rdparty/composable_kernel

# 容器内：替换镜像自带的 amd-aiter 0.1.28.post1 / flydsl 0.4.2
docker exec -w /shared_nfs/cguo/ckattn/aiter cguo-ckattn-gpu1 bash -c \
  'pip uninstall -y amd-aiter && AITER_USE_SYSTEM_TRITON=1 AITER_MAX_JOBS=32 pip install -e .'
```

注意事项：

- **不要在 `/shared_nfs/cguo/ckattn` 目录下运行 Python。** 那里的 `aiter/` 是仓库根目录（没有 `__init__.py`），会被当成 namespace package 盖住真正的 `aiter` 包，表现为 `aiter.mha_batch_prefill_func` 不存在。在仓库根目录 `/shared_nfs/cguo/ckattn/aiter` 或 `cguo/` 下运行都没问题。
- pip 会提示 `vllm 0.34.0+rocm100 requires amd-aiter==0.1.28.post1`。这个容器里不跑 vLLM，可以忽略。
- CK batch prefill 按特性组合 JIT 编译（例如 `mha_batch_prefill_bf16_nlogits_nbias_mask_nlse_ndropout_nqscale_nsink`），每个变体首次调用约 35 秒。已编好的有 bf16 / fp16 的 mask / nmask，以及 bf16 logits mask。
- 容器以 root 运行，JIT 产物（`aiter/jit/build`、`*.so`、`__pycache__`）在 NFS 上属于 root。

## 2. 文件

| 文件 | 内容 |
|---|---|
| `bp_naive.py` | naive FlyDSL kernel 和 wrapper `flydsl_batch_prefill(...)`，参数与 `mha_batch_prefill_func` 一致 |
| `bench_batch_prefill.py` | 精度 / 性能对比工具：fp32 torch 参考 vs CK vs FlyDSL |
| `test_bp_naive.py` | pytest 回归测试，复用 bench 的精度用例，断言 FlyDSL 达标 |
| `debug_ck_page16.py` | CK 在 page 16 + causal 下间歇性出错的复现脚本（见第 6 节） |

## 3. 用法

在容器内、仓库根目录下：

```bash
docker exec -it -w /shared_nfs/cguo/ckattn/aiter cguo-ckattn-gpu1 bash

python cguo/bench_batch_prefill.py                  # 精度套件 + 性能套件
python cguo/bench_batch_prefill.py --suite acc      # 只跑精度（24 个用例）
python cguo/bench_batch_prefill.py --suite perf     # 只跑性能（15 个形状）
python cguo/bench_batch_prefill.py -b 8 -q 512 -k 4096 --hq 32 --hk 8 -d 128 --causal 1
python cguo/bench_batch_prefill.py ... --no-ref     # 大形状跳过 fp32 参考
python cguo/bench_batch_prefill.py --suite perf --csv cguo/perf_log.csv --tag v3-xxx   # 追加记录，跟踪每轮优化
# A/B 对比旧版本：取出某个 commit 的 kernel，放到挂载路径下再测
git show <commit>:cguo/bp_naive.py > ../bp_variants/bp_old.py
python cguo/bench_batch_prefill.py --suite perf --fly-module ../bp_variants/bp_old.py
pytest cguo/test_bp_naive.py -q                     # 精度回归
python cguo/debug_ck_page16.py                      # CK page16 问题复现
```

输入按 SGLang 的调用方式构造：

- page 1 时 KV 是 `[slots, Hk, D]`，否则是 `[pages, page_size, Hk, D]`；
- 页序随机打乱，池子里留几个空闲页；
- 使用 SGLang 1D 页表（`kv_indptr` 按页计数，加上 `kv_page_indices`）。

输出列的含义：

- `*_max`：相对 fp32 参考的最大绝对误差。
- `*_bad`：超出容差的元素百分比。容差和 `op_tests/test_batch_prefill.py` 一致：bf16 为 rtol 2e-2 / atol 1e-2，fp16 为 1e-3 / 1e-3。
- `fly_vs_ck_max`：FlyDSL 和 CK 输出的最大差异。
- `ck_ok` / `fly_ok`：分别表示没有元素超出容差。`fly_ok` 还要求：在 CK 自身正确时，FlyDSL 的最大误差不超过 CK 的 2 倍加 4e-3。
- `ck_us`：CK fmha 主 kernel 的设备时间，由 torch profiler 统计，warm cache。每个形状测 3 组、每组 `--iters` 次，取最快的一组，减少偶发干扰。
  - 平均值按 trace 里实际记录到的调用次数计算，而不是按迭代次数。profiler 对耗时较长的 kernel 经常漏记最后一次调用（CK 在 b1/8192 上 30 次里只记到 29 次）。v4 之前的版本是除以迭代次数的，所以长形状上 CK 的耗时被低估了约 3%。
  - 记录到的次数不到一半的那一组直接丢弃。
  - `perf_log.csv` 里的所有版本都已经用新方法重新测过。
- `ck_call_us`：整个 `mha_batch_prefill_func` 调用的设备时间，比 `ck_us` 多出约 28 µs，来自 wrapper 启动的 7 个 torch 小 kernel。
- `fly_us`：FlyDSL kernel 的设备时间。
- TFLOPS 按 causal 实际计算的 (q, k) 对数计算。

## 4. kernel 设计（`bp_naive.py`，当前为 v5）

- **划分**：一个 workgroup 有 4 个 wave，负责某个 (batch, head) 的 `block_m` 行 Q，每个 wave `M = block_m / 4` 行。GQA 下 `kv_head = head // (Hq / Hk)`。`block_n` 是每轮的 key 数。两种 M 共用一套代码。
- **默认 tile**：

  | 情况 | 默认 | 和 CK 对比 |
  |---|---|---|
  | hd ≤ 128 | 128×128，M=32，32x32x16 MFMA | 和 CK 相同 |
  | hd ≤ 128，128 行 tile 的 block 数 `batch·Hq·ceil(max_q/128)` < 0.8 × CU 数 | 64×64，M=16，16x16x32 | 切换规则和 CK 相同；CK 用的是 64×128、16x16x16 |
  | hd256 | 64×64 | CK 用 128×128。我们 128 行时需要 290 个寄存器，64 行在所有实测形状上都更快 |
- **grid 与调度**：grid 是 `(Hq, ceil(max_seqlen_q / block_m), batch)`，硬件按 x、y、z 的顺序分发 workgroup。
  - **q tile 反转**：`q_tile = num_q_tiles - 1 - y`。同一个 batch 内，所有 head 的最后一个 q tile（causal 下 key 最多）最先发，最轻的最后发，避免尾部空等。
  - **batch 最慢变化**：同一时刻只涉及一两个 batch 的 K/V，L2 局部性好，varlen 下尤其明显。
  - **head 重排**：x 方向第 p 个位置对应 `head = (p % Hk)·GROUP + p / Hk`。连续的 workgroup 会被轮流分到 8 个 XCD 上，这样排后同一个 GQA 组落在同一个 XCD，共享这个 XCD 的 L2 里的 K/V。不重排时，同组的 head 会被拆到 8 个 XCD 上，导致 non-causal / 长前缀 extend 慢 17%。
  - **提前退出**：`max_seqlen_q` 撑出来的空 tile 在读 Q 之前就退出。
- **MFMA**：两种形状每个 lane 都提供 8 个 A/B 元素（`LANE_K=8`），记 `lm = l % M`、`h = l / M`，K 维为 `KD = 512 / M`。

  | | M=16：`v_mfma_f32_16x16x32` | M=32：`v_mfma_f32_32x32x16` |
  |---|---|---|
  | A 的行 / B 的列 | `lm` | `lm` |
  | k 方向 | `8h + [0..7]` | `8h + [0..7]` |
  | 每个 lane 的累加值数 `ACC` | 4 | 16 |
  | 累加值 v 对应的行 `acc_row(v)` | `4h + v` | `8·(v/4) + 4h + v%4` |

  通用公式：`acc_row(v) = (v/4)·4·(64/M) + 4h + v%4`。
- **Q**：常驻寄存器。lane `l` 持有第 `lm` 行 Q 中、列 `ks·KD + 8h + [0..7]` 的元素。D=128、M=32 时共 8 个 16 字节向量。
- **K/V 加载（异步 DMA）**：每轮处理 `block_n` 个 key。K、V 各一块 LDS 缓冲，由 gfx950 的 `global_load_lds_dwordx4`（`fx.rocdl.cdna4.GlobalLoadAsyncLDS128b`）经页表直接 gather 进 LDS，不经过 VGPR，也没有 `ds_write`。
  - **gather 的实现**：每个 lane 给出自己那一行的 64 位全局地址，所以按页表 gather 不受限制，KV cache 超过 4 GB 也可以。
  - **LDS 布局**：DMA 把 wave 内第 i 个 lane 写到 `基址 + 16·i`，所以 K/V 行之间不能再加 padding，改用 XOR swizzle：第 r 行第 s 个 16 字节块存放全局的第 `s ^ swz(r % 16)` 块。`swz` 是对 4 位做循环左移，保证 K 读的 16 行、Vᵀ 转置读的 4 行 × 2 块都落在不同的 bank 上。
  - **越界的 key**：clamp 到最后一个有效行。读到的是有限数，mask 和 P=0 会把它们排除掉，所以不需要清零。
  - **完成跟踪**：每发出一组用 `asyncmark()` 标记，需要时用 `wait_asyncmark(n)` 等待，编译器不会自动插等待。
- **每轮流程**（参照 CK `qr_ks_vs_async`）：
  1. `wait_asyncmark(0)` + `s_barrier`：K(t) 在所有 wave 都到齐了，而且所有 wave 都读完了 V(t-1)。
  2. 预取下一块的 page id（普通读）；异步发出 V(t)。
  3. 计算 QK(t)。
  4. `s_barrier`：所有 wave 都读完了 K(t)。异步发出 K(t+1)，最后一轮会重新加载自己这一块，从而避免分支。
  5. 计算 softmax(t)。
  6. `wait_asyncmark(1)` + `s_barrier`：V(t) 到齐，K(t+1) 仍在传输。
  7. 计算 PV(t)。

  这样 V(t) 的加载和 QK、softmax 重叠，K(t+1) 的加载和 softmax、PV 重叠。屏障用的是 `rocdl.s_barrier`，而不是 `gpu.barrier`，因为后者带的 fence 会强制等 `vmcnt(0)`，等于把正在传输的 DMA 也等完。每个 barrier 之后都加了 `sched_barrier(0)`，防止编译器把 LDS 读调度到 barrier 之前。
- **QK**：计算 `Sᵀ = K·Qᵀ`，每 M 个 key 一块。A 操作数取 K 的 8 个连续元素（一次 `ds_read_b128`），B 操作数取 Q。第 b 块的第 v 个累加值是第 `lm` 行 Q 对 key `b·M + acc_row(v)` 的分数。
- **PV**：计算 `Oᵀ = Vᵀ·Pᵀ`。每条 MFMA 规约 KD 个 key；把 P 按「块、累加值」展平后，第 c 步正好取 `[8c, 8c+8)`。所以 P 在寄存器里直接转成 bf16 即可，不需要重排。第 e 个操作数位置对应展平序号 `8c + e` 那个值的 key，Vᵀ 必须按同样的 key 顺序读取。
- **Vᵀ 的读取**：V 按行（`[key][D]`，带 swizzle）写进 LDS，读的时候用 gfx950 的转置读 `ds_read_b64_tr_b16`（`fx.rocdl.cdna4.LDSReadTrans16_64b`）。
  - 在一组 16 个 lane 里，lane `l16` 给出的地址是第 `R + l16/4` 行、第 `C + 4·(l16%4)` 列起的 4 个元素；读回后，lane `l16` 拿到第 `C + l16` 列、第 `R + [0..3]` 行的 4 个值。
  - 这里 `R = key 基址 + 4h`，`C = dt·M + 16·(lm/16)`，也就是这组 lane 负责的那 16 个 d。
  - swizzle 下这个 lane 要读的块号是 `(dt·M/8 + v_chunk) ^ swz(行)`。`swz` 对 XOR 是线性的，而 key 基址在低位上不会和 `4h + l16/4` 重叠，所以可以拆成编译期常量 `swz(key 基址)` 和每个 lane 固定的 `v_lane` 两部分。
  - 每条 PV MFMA 做两次，拼成 8 个元素。
- **每轮指令数**（D=128、默认 128×128，从 ISA 统计）：
  - 64 条 `v_mfma_f32_32x32x16_bf16`；
  - 32 次 `ds_read_b128`（K）、64 次 `ds_read_b64_tr_b16`（V）；
  - 每轮 K、V 各 8 条 `global_load_lds_dwordx4`，没有 `ds_write`；
  - 3 次 `s_barrier`；
  - VGPR 250 个，没有溢出，LDS 64 KB（每个 CU 能放 2 个 workgroup）。
- **转置形式的好处**：每个 lane 只对应一行 Q，softmax 状态（m、l）和 O 的累加都在同一个 lane 里。跨 lane 的通信只有行 max 的 `shuffle_xor`（M=16 时偏移 16、32 两次，M=32 时偏移 32 一次），以及最后 l 的求和。
- **softmax**：在线 softmax，以 2 为底，`exp2` 用 `afn` 快速近似。对 `m = -inf` 做了保护，整行被屏蔽时输出 0。
  - **行最大值和 p 的计算**：行最大值对未缩放的分数求，再乘一次 `scale·log2e`。p 用一条 `exp2(fma(s, scale·log2e, -m))` 算出，省掉每个分数一次的乘法。
  - **lazy rescale**：每个 lane 判断自己这一行这一轮的最大值是否超过当前的 m 加阈值 `RESCALE_LOG2`，用 `rocdl.ballot` 汇总成整个 wave 的结果。只要有一行需要，就更新 m 并缩放 O、l；否则整段跳过（标量分支）。
  - **阈值取 0**：即任何一行出现新的最大值才缩放。这时数值和每轮都更新逐位一致，每行最大的那个 p 恰好是 bf16 里的 1.0，精度和 CK 对齐。取 8 会再快 1–3%，但最大误差会到 CK 的 1.6 倍（第 5 节）。
- **causal 与 mask**：右下角对齐，第 r 行可见的 key 为 `[0, r + 1 + kv_len - q_len)`。workgroup 级别据此裁掉多余的 KV tile。
  - **两段主循环**：前一段跑这个 workgroup 所有行都能完整看到的 tile（全部 key 都小于第一行的可见上界），不做 mask；后一段跑 causal 对角线和 kv_len 尾部，按行用 select 屏蔽。
  - **共用循环体**：两段循环共用同一个循环体 `tile_step(masked=...)`，异步加载的状态直接从第一段传进第二段。
- **已支持**：
  - bf16 / fp16；hd 64 / 128 / 256；GQA / MQA；
  - 3D linear KV（page 1）和 4D linear KV（任意 page size）；
  - SGLang 1D 页表；causal 和 non-causal；
  - 任意 stride 的 Q/K/V，最后一维连续即可，不会拷贝 KV cache。
- **暂不支持，wrapper 直接报错**：soft cap、滑窗、sink、LSE、fp8 / descale、kv_blockscale、5D vectorized 布局、vLLM 2D `block_table`、dropout、alibi、hd_v ≠ hd_q。

## 5. 当前结果（v6，2026-12-03，MI355X）

### 精度

FlyDSL 通过 24/24。CK 的 page 16 + causal 用例时好时坏（第 6 节），其余全部通过。

- **覆盖的用例**：
  - causal 和 non-causal；q = k、q < k、q > k（后者 causal 时有整行被屏蔽）；
  - 长前缀 extend（q=128，k=4096）；varlen（b=7）；
  - hd 64 / 256；page 16；fp16；decode 式的 q=1；
  - v6 新加的两类压力输入，causal 和 non-causal 各一个：
    - `q_mul=8`：Q 放大 8 倍，softmax 非常尖锐；
    - `k_ramp=4`：K 沿序列逐渐放大到 5 倍，行最大值在后面的 tile 里持续上涨，用来检验 lazy rescale。
- **v6 的误差**：每个用例的最大误差都和 CK 逐位相同。唯一的例外是 hd64 non-causal：0.00386 对 CK 的 0.00395，FlyDSL 略好。
- **误差水平**：FlyDSL 相对 fp32 参考的最大误差和 CK 基本相同，比如 b=1、q=k=1024 causal 时两者都是 0.00787。FlyDSL 与 CK 的输出最多差 1–2 个 bf16 ulp（0.0039–0.0078）。

### 性能（bf16，warm cache，每个形状 3 组 × 30 次取最快）

每个版本的原始数据都在 `cguo/perf_log.csv`，用 `tag` 列区分版本，旧版本通过 `--fly-module` 加载对应 commit 的 kernel 重新测量。v0–v4 是 v4 时用修正后的计时方法连续重测的。CK 整个调用比 CK kernel 多出约 28 µs，表里不再单列。最后两行是 v3 新加的 varlen 用例：
- 类 SGLang 的混合 extend batch：32 个请求，新 token 和缓存前缀都随机；
- 1 个 8192 的长序列加 16 个 128 的短请求。

| b | qo | kv | Hq/Hk | D | causal | CK kernel µs | v5 µs | v6 µs | v6 相对 v5 | CK TFLOPS | v6 TFLOPS | v6 / CK |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 8192 | 8192 | 32/8 | 128 | ✓ | 700.3 | 666.4 | 605.8 | 1.10× | 785 | 908 | 0.86× |
| 4 | 2048 | 2048 | 32/8 | 128 | ✓ | 203.8 | 215 | 199 | 1.08× | 675 | 691 | 0.98× |
| 16 | 512 | 512 | 32/8 | 128 | ✓ | 101.6 | 87.36 | 81 | 1.08× | 339 | 425 | 0.80× |
| 8 | 512 | 4096 | 32/8 | 128 | ✓ | 372.1 | 342 | 312.4 | 1.09× | 693 | 825 | 0.84× |
| 2 | 4096 | 4096 | 32/8 | 128 | ✗ | 711.9 | 652.7 | 611.2 | 1.07× | 772 | 900 | 0.86× |
| 1 | 8192 | 8192 | 64/8 | 128 | ✓ | 1386 | 1282 | 1194 | 1.07× | 793 | 921 | 0.86× |
| 4 | 2048 | 2048 | 64/8 | 128 | ✓ | 439.2 | 406.2 | 372.8 | 1.09× | 626 | 738 | 0.85× |
| 16 | 512 | 512 | 64/8 | 128 | ✓ | 184.1 | 167.4 | 158.4 | 1.06× | 374 | 435 | 0.86× |
| 8 | 512 | 4096 | 64/8 | 128 | ✓ | 726.8 | 633.3 | 585.7 | 1.08× | 709 | 880 | 0.81× |
| 2 | 4096 | 4096 | 64/8 | 128 | ✗ | 1440 | 1279 | 1184 | 1.08× | 764 | 929 | 0.82× |
| 1 | 8192 | 8192 | 16/2 | 256 | ✓ | 902 | 748 | 707.1 | 1.06× | 610 | 778 | 0.78× |
| 4 | 2048 | 2048 | 16/2 | 256 | ✓ | 257.4 | 237.1 | 223.3 | 1.06× | 534 | 616 | 0.87× |
| 16 | 512 | 512 | 16/2 | 256 | ✓ | 132.6 | 93.8 | 94.38 | 0.99× | 260 | 365 | 0.71× |
| 8 | 512 | 4096 | 16/2 | 256 | ✓ | 447.4 | 389.5 | 363.1 | 1.07× | 576 | 710 | 0.81× |
| 2 | 4096 | 4096 | 16/2 | 256 | ✗ | 890.9 | 748.8 | 715.7 | 1.05× | 617 | 768 | 0.80× |
| 32 | 79..1970 | 850..5815 | 32/8 | 128 | ✓ | 2996 | 2377 | 2210 | 1.08× | 608 | 824 | 0.74× |
| 17 | 128..8192 | 128..8192 | 32/8 | 128 | ✓ | 705.9 | 679.6 | 617.2 | 1.10× | 782 | 894 | 0.87× |

v6 在全部 17 个形状上都比 CK 快，FlyDSL/CK 在 0.71–0.98× 之间，v5 时唯一持平的 b4/2048、32/8 现在是 0.98×。相对 v5 提速 1.05–1.10×（hd256 b16/512 持平）。hd128 的峰值达到 908–929 TFLOPS。

#### v6 的 lazy rescale 阈值实验

| 阈值 `RESCALE_LOG2` | 相对 v5 | 最大误差（相对 CK） |
|---|---|---|
| 8（p 最大到 256） | 1.03–1.12× | 最多是 CK 的 1.6 倍，例如 `q_mul=8` causal 为 0.0239 对 0.0154 |
| **0（默认）** | 1.00–1.10× | 和 CK 逐位相同 |

误差变大的原因：每轮都更新最大值时，每行最大的那个 p 恰好是 2⁰ = 1.0，在 bf16 里可以精确表示；阈值为 8 时，主导项的 p 是 37.3 这类值，转成 bf16 会被舍入，而分母 l 是用未舍入的 fp32 p 累加的，分子分母对不上。softmax 越尖锐，这一项的影响越大。阈值 0 仍然能在「整个 wave 都没有出现新最大值」时跳过 O 的缩放，所以保住了大部分收益。

#### v5 的结果（异步流水线，v6 之前）

| b | qo | kv | Hq/Hk | D | causal | CK kernel µs | v4 µs | v5 µs | v5 相对 v4 | CK TFLOPS | v5 TFLOPS | v5 / CK |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 8192 | 8192 | 32/8 | 128 | ✓ | 701.1 | 723.4 | 666.4 | 1.09× | 784 | 825 | 0.95× |
| 4 | 2048 | 2048 | 32/8 | 128 | ✓ | 211 | 235.8 | 215 | 1.10× | 652 | 640 | 1.02× |
| 16 | 512 | 512 | 32/8 | 128 | ✓ | 101 | 92.05 | 87.36 | 1.05× | 341 | 394 | 0.86× |
| 8 | 512 | 4096 | 32/8 | 128 | ✓ | 370 | 378.4 | 342 | 1.11× | 697 | 754 | 0.92× |
| 2 | 4096 | 4096 | 32/8 | 128 | ✗ | 709 | 716.7 | 652.7 | 1.10× | 775 | 842 | 0.92× |
| 1 | 8192 | 8192 | 64/8 | 128 | ✓ | 1384 | 1458 | 1282 | 1.14× | 794 | 858 | 0.93× |
| 4 | 2048 | 2048 | 64/8 | 128 | ✓ | 442.9 | 438.5 | 406.2 | 1.08× | 621 | 677 | 0.92× |
| 16 | 512 | 512 | 64/8 | 128 | ✓ | 185.9 | 176.1 | 167.4 | 1.05× | 370 | 411 | 0.90× |
| 8 | 512 | 4096 | 64/8 | 128 | ✓ | 726.3 | 694.5 | 633.3 | 1.10× | 710 | 814 | 0.87× |
| 2 | 4096 | 4096 | 64/8 | 128 | ✗ | 1440 | 1406 | 1279 | 1.10× | 764 | 860 | 0.89× |
| 1 | 8192 | 8192 | 16/2 | 256 | ✓ | 900.5 | 892.2 | 748 | 1.19× | 611 | 735 | 0.83× |
| 4 | 2048 | 2048 | 16/2 | 256 | ✓ | 257 | 269.8 | 237.1 | 1.14× | 535 | 580 | 0.92× |
| 16 | 512 | 512 | 16/2 | 256 | ✓ | 131.7 | 108.9 | 93.8 | 1.16× | 261 | 367 | 0.71× |
| 8 | 512 | 4096 | 16/2 | 256 | ✓ | 446.7 | 459.9 | 389.5 | 1.18× | 577 | 662 | 0.87× |
| 2 | 4096 | 4096 | 16/2 | 256 | ✗ | 896.3 | 866.7 | 748.8 | 1.16× | 613 | 734 | 0.84× |
| 32 | 79..1970 | 850..5815 | 32/8 | 128 | ✓ | 2979 | 2636 | 2377 | 1.11× | 611 | 766 | 0.80× |
| 17 | 128..8192 | 128..8192 | 32/8 | 128 | ✓ | 698.8 | 726.6 | 679.6 | 1.07× | 790 | 812 | 0.97× |

v5 已经全面追上 CK：17 个形状里 FlyDSL/CK 在 0.71–1.02× 之间，只有 b4/2048、32/8 基本持平（1.02×），其余都比 CK 快。hd128 改成和 CK 一样每轮 128 个 key 后，累加顺序更接近 CK，FlyDSL 与 CK 的输出差异也从 0.0039 降到了 0.0020。

#### v5 的 tile 选择实验（异步流水线下）

| 配置 | hd128 FlyDSL/CK | hd256 FlyDSL/CK | 说明 |
|---|---|---|---|
| v4（同步，128×64 / 64×64） | 0.88–1.14× | 0.82–1.08× | 基准 |
| 64×64 | 0.82–1.19× | **0.72–0.91×** | hd256 默认 |
| 128×64 | 0.84–1.09× | 0.87–0.97× | |
| **128×128（CK 的 tile）** | **0.80–1.08×** | 0.86–0.98× | hd128 默认；VGPR 250，LDS 64 KB |
| 64×128 | 0.98–1.28× | 1.08–1.35× | |

- **CK 的 128×128 现在是 hd128 上最好的配置**：v4 时同步结构下它反而最慢（1.16–1.36×）。这印证了 tile 和 pipeline 是绑在一起的：没有异步加载时，大 tile 寄存器多、occupancy 低，藏不住访存延迟。
- **小 grid**（hd128，32–512 个 workgroup）：

  | 128 行 tile 的 block 数 | 64×64 | 128×64 | 128×128 |
  |---|---|---|---|
  | 32–128 个 | **0.68–0.72×** | 0.79–0.88× | 0.69–0.82× |
  | 256 个以上 | 0.91–1.04× | 0.97–1.08× | **0.87–0.96×** |

  切换点和 CK 的规则（block 数少于 0.8 × CU 数，MI355X 上约 205）一致，所以直接采用 CK 的规则。
- **hd256**：CK 用 128×128；我们 128 行时需要 290 个寄存器（含 34 个 AGPR），64×64 在所有形状上都更快，所以 hd256 不跟 CK。

#### v4 的 tile 选择实验（同步结构下，留作对照）

hd128 上，`block_m=128`（32x32x16）在所有形状上都是最好的：

| 配置 | hd128 FlyDSL/CK | hd256 FlyDSL/CK | 说明 |
|---|---|---|---|
| 64×64（M=16） | 1.11–1.42× | 0.81–1.06× | 和 v3 是同一种配置，但 hd256 快了很多，见下文 |
| **128×64（M=32）** | **0.89–1.15×** | 0.96–1.34× | hd128 默认 |
| 128×128（M=32） | 1.16–1.36× | 1.50–1.77× | VGPR 292（含 36 个 AGPR），每个 SIMD 只能放 1 个 wave |

- **hd128 的小 grid**：32–512 个 workgroup 的情况（单请求、头数少，或者短 q 加长前缀）也是 128 行更好，比 CK 的 0.95–1.22 倍；64 行则是 1.08–1.59 倍。所以 hd128 不需要 CK 那种小 grid 回退规则。
- **hd256**：128 行时每个 workgroup 用 256 个 VGPR、67.5 KB LDS，块大而少，causal 下难以均衡（b4/2048 是 1.34× 对 1.05×），所以默认用 64 行。
- **同样的 64×64，v4 的 hd256 比 v3 快 1.5–1.7 倍**：两个版本的 ISA 指令数完全相同（64 条 MFMA、64 次转置读、32 次 `ds_read_b128`），都没有溢出。差别在于 v4 用了 214 个 VGPR，v3 只用 140 个。
  - 推测：寄存器充裕时，编译器把更多 LDS 读提前发到 MFMA 之前，延迟藏得更好。
  - 这说明指令调度对性能影响很大，第 9 步需要专门处理，不能只依赖编译器。

#### v3 的调度实验

v2 时 causal 和 non-causal 差距很大（hd256 non-causal 1.01×，hd256 causal 2.6–2.8×），这个差距主要来自负载不均衡。v3 调整调度后：
- **hd128**：causal 自注意力提速 1.30–1.72×，现在 causal（1.11–1.43×）和 non-causal（1.26–1.32×）基本在同一水平，接下来要靠 kernel 本身的效率（tile、流水线）继续追。
- **hd256 causal**：仍是 1.59–1.71×，而 non-causal 已经持平。剩下的差距可能来自 mask 开销（第 7 步）。另一个可能：hd256 时每个 workgroup 的寄存器和 LDS 占用更大，对角线附近小 tile 的比例影响更大。

调度实验的中间结论，都已经体现在第 4 节的设计里：

| grid 顺序 | causal 自注意力 | non-causal / 长前缀 extend | varlen b32 |
|---|---|---|---|
| v2：`(q_tile, head, batch)` | 基准 | 基准 | 基准 |
| `(head, batch, q_tile 反转)`，head 不重排 | 1.4–1.6× | 0.83–0.97×（GQA 组被拆到不同 XCD） | 0.81× |
| 同上，加 head 重排 | 1.3–1.7× | 1.03–1.07× | 0.92×（同一时刻涉及所有 batch 的 K/V） |
| **v3：`(head 重排, q_tile 反转, batch)`** | 1.3–1.7× | 1.00–1.09× | **1.09×** |

空 workgroup 的开销是在一个极端用例上测的：1 个 8192 的长序列加 63 个 1 token 的请求，grid 里约有 25.6 万个空 workgroup。
- **没有提前退出时**：比单独跑 b1/8192 多 44 µs（+5%），CK 几乎不受影响。
- **加了提前退出后**：只多 17 µs，剩下的是 workgroup 分发本身的开销。
- **1 个长序列加 16 个 128 的短请求**：v3 和单独的 b1/8192 基本一样快。

同一组实验还暴露了另一个浪费：q=1、前缀 4096 的 decode 式请求，每个都要用 64 行的 tile 扫完所有 key。63 个这样的请求让 CK 多花 760 µs，让 FlyDSL 多花 830 µs，两边都很慢。

对照对象：CK 在 gfx950 上 bf16 / fp16 hd128 的配置是 `bm0=128, bn0=128, bk0=32`，4 个 wave 沿 M 排布，每个 wave 32 行，warp tile 为 32x32x16。pipeline 是 `qr_async`：Q 常驻寄存器，K/V 异步加载进 LDS。另外 `CustomFactory` 里还有一个 `64x128`、16x16x16 的小 grid 变体，在 block 数少于 CU 数时启用。hd256 是 `128x128x32`，`bn1=256`。配置来源是 `3rdparty/composable_kernel/example/ck_tile/01_fmha/codegen/ops/fmha_batch_prefill.py`。

## 6. 发现的 CK 问题：page 16 + causal + soft_cap=0 间歇性出错

- **现象**：
  - 最大误差约 1.1，最多约 50% 的元素超出容差。
  - 没有 NaN，说明输出都写了。
  - 同一输入多次调用的结果互不相同，是不确定性错误。
- **对照**：
  - 同样的输入，page 1 正确且结果确定。
  - page 1024 正确。
  - soft_cap=30 时 9/9 正确。
- **aiter 自己的测试也能复现**：用 `op_tests/test_batch_prefill.py::test_batch_prefill`，参数为 linear、sglang、bf16、page 16、causal、soft_cap 0，会间歇性失败。比如 b=1、8/1 头这一配置，上一轮通过，下一轮有 50.8% 的元素不匹配。
- **很可能的原因**：测试文件里已经记录了 gfx950 在 causal + soft_cap=0 时的编译器问题（`should_skip_rocm72_issue`），但跳过条件只匹配 ROCm 7.2。这个镜像的 HIP 是 7.15，所以没被跳过，问题仍然存在。
- **影响**：SGLang 默认走 page 1，不受影响。page 16 的 SGLang / RTP 路径会受影响。
- **复现**：`python cguo/debug_ck_page16.py`。

## 7. 后续计划

原则：每一步单独提交，在 `cguo/perf_log.csv` 里记一行（用 `bench --suite perf --csv`），并且 `pytest cguo/test_bp_naive.py` 必须保持全绿。先追性能，同时保持代码可读；功能扩展放在性能结构定型之后，避免每次改 pipeline 都要重写一遍特性逻辑。

### 阶段 1：性能逼近 CK（gfx950，bf16 hd128 优先，hd256 跟进）

按预期收益和实现难度排序：

1. **MFMA 换成 16x16x32 bf16**（gfx950 特有）。**已完成（v1）**：提速 1.09–1.26×，每轮 MFMA 从 64 条减到 32 条。
   - QK：每个 lane 持有 8 个连续的 d 元素，K 用 16 字节的 LDS 读，MFMA 指令数减半。
   - PV：k 维是 key。Sᵀ 累加器给出的是 `{g*4..+3} ∪ {16+g*4..+3}` 这 8 个 key，V 侧按同样的 key 排列读取即可（对 key 求和与顺序无关），P 仍然不需要重排。
2. **Vᵀ 操作数改用 `ds_read_b64_tr_b16`**（FlyDSL 中为 `fx.rocdl.cdna4.LDSReadTrans16_64b`），替换每条 MFMA 的 8 次 `ds_read_u16`。**已完成（v2）**：每轮 V 的 LDS 读从 128 次标量读变成 32 次转置读，V 写进 LDS 的方式不变。相对 v1 提速 1.10–1.28×，hd256 non-causal 提速 1.88× 并追平 CK。
   - 当时的猜想（转置读时相邻行在 bank 上有重叠）已在第 6 步实测确认：v5 之后的 XOR swizzle 下，V 的转置读有 2 路冲突。
3. **放大 tile，对齐 CK**。**已完成（v4）**：hd128 默认 `block_m=128`，即 4 个 wave × 32 行、32x32x16 MFMA；hd256 默认 `block_m=64`；`block_n=64`。
   - **为什么选 4 个 wave × 32 行，而不是 8 个 wave × 16 行**：v3 时每个 wave 每轮要从 LDS 读 32 KB 的 K/V，却只服务 16 行 Q，按估算 LDS 读带宽是 MFMA 时间的 2 倍。8 个 wave × 16 行时每个 wave 的读量不变；32 行时单位计算量的 LDS 读减半。
   - **结果**：相对 v3 提速 1.16–1.66×，和 CK 基本打平（第 5 节）。
   - **`block_n=128`**：v4 的同步结构下 VGPR 到了 292，各形状都更慢。v5 改成异步流水线后，hd128 用 128×128 只要 250 个 VGPR，成为默认配置，和 CK 一致。
   - **小 grid 回退**：hd128 实测不需要（见第 5 节）。
4. **K/V 异步加载，和计算重叠**。**已完成（v5）**：
   - **加载方式**：用 `GlobalLoadAsyncLDS128b`（`global_load_lds_dwordx4`，64 位逐 lane 地址）把 K/V 经页表直接 gather 进 LDS，配合 `asyncmark` / `wait_asyncmark`。
   - **重叠方式**：没有做 ping-pong 双缓冲，而是照 CK `qr_ks_vs_async` 的做法，K、V 各一块缓冲、拆开 barrier。V(t) 和 QK(t)、softmax 重叠，K(t+1) 和 softmax、PV 重叠。LDS 用量不变，occupancy 不掉。
   - **结果**：相对 v4 提速 1.05–1.19×。而且 CK 的 128×128 变成了 hd128 上的最优配置，现在 hd128 的 tile 和 CK 完全相同（见第 4、5 节）。
   - **还可以试的**：真正的双缓冲（K、V 各两份，每轮只要 1 次 barrier）。hd128 用 128×128 时需要 128 KB LDS，每个 CU 只能放 1 个 workgroup，要实测是否划算。
5. **页表读取**。部分完成（v5）：下一块的 page id 在本轮开头就读进寄存器，DMA 算地址时不再等。但同一行的 page id 仍被 `D/8` 个线程重复读。可以改成每个 tile 协作读一次放进 LDS 或 SGPR；page ≥ tile 时整个 tile 落在同一页，可以按连续块加载。
6. **LDS swizzle**。v5 为了配合 DMA 已经改用 XOR swizzle（16 字节块按行做 4 位循环左移），替代了原来的 padding。**第 9 步实验时实测过，修法已验证但未合入（2026-12-03）**：
   - **实测**（hd128，b2/4096 non-causal，`rocprofv3` 的 `SQ_LDS_BANK_CONFLICT`）：K 的 `ds_read_b128` 没有冲突；冲突全部来自 V 的 `ds_read_b64_tr_b16`，平均每条多 2 个周期，是 2 路冲突。
   - **原因**：M=32 时，一次转置读每拍服务 32 个 lane，覆盖 4 行，每行用 `swz(行) ^ {0..3}` 这 4 个块。循环左移下，第 0、1 行分别是 `0 ^ {0..3}` 和 `2 ^ {0..3}`，是同一组块；第 2、3 行也一样。
   - **修法**：每行 16 个块且 M=32 时，改成交换 4 位行号的高低两组 2 位，即 `((r & 3) << 2) | (r >> 2)`。16 行仍然两两不同（K 读的要求），每 4 行的高 2 位各不相同（V 读的要求）。它也是按位置换，对 XOR 线性，`swz(key 基址) ^ swz(lane)` 的拆法不用改。
   - **结果**：冲突降到 0，精度 24/24，输出和 v6 逐位相同。但在当前结构下速度不变（几何平均 1.000×），说明 kernel 现在不受 LDS 带宽限制，所以没有合入。代码在 `../bp_variants/bp_v7d.py`。
   - M=16（hd256 和小 grid 的 64 行 tile）时，每拍服务 8 行、每行 2 块，循环左移正好满足要求，按分析不需要改，但没有实测。
7. **softmax 开销**。**已完成（v6）**：相对 v5 提速 1.05–1.10×，精度和 CK 逐位一致。
   - **mask**：只在跨对角线的 tile 和 kv_len 尾部做。主循环拆成不带 mask 和带 mask 两段，共用同一个循环体。
   - **fma**：`scale` 融进 `exp2` 的 fma，行最大值对未缩放的分数求。
   - **lazy rescale**：按 wave 用 `ballot` 统一判断，没有任何一行需要时整段跳过 O、l 的缩放。默认阈值取 0，和每轮都更新逐位一致；阈值 8 会再快 1–3%，但误差会变大（第 5 节）。
   - **待做**：想用阈值 8 又不损失精度，可以让 l 也用 bf16 舍入后的 p 来累加，使分子分母一致。代价是每轮多一次 bf16→fp32 的拆包，要实测是否划算。
   - **跨 lane 的 max 不再需要改成 DPP**：M=32 时每轮只有 1 次 `shuffle_xor(32)`。
8. **调度**。**已完成（v3，提前到第 3 步之前做）**：
   - causal 时先发 key 最多的 q tile，再配合 head 重排和 batch 最慢变化（见第 4 节）。causal 自注意力提速 1.30–1.72×，其余形状持平或略快。
   - varlen 的空 workgroup：加了提前退出，极端情况下的开销从 44 µs 降到 17 µs。persistent kernel 加 work list 暂不做：剩下的收益只有这 17 µs，而且它要包住整个计算循环，等第 3 / 4 步把 tile 和流水线定型后再做更合适。
   - 新发现、待做：q 很短、前缀很长的 decode 式请求（例如 q=1、kv=4096），整个 KV 只靠一个 workgroup 串行扫完，CK 和 FlyDSL 都很慢。可以考虑沿 KV 切分并行（split-KV），最后再合并，留作单独的一项。
9. **指令级调度**：用 `sched_group_barrier` 交错 MFMA、`ds_read` 和 `v_exp`，加上 `s_setprio`，必要时做 ping-pong wave（参考 fp8 的 dualwave pipeline，`kernels/fmha_gfx950/pipeline.py`）。**已实验，未合入（2026-12-03）**：小改动只有约 2% 的收益，ping-pong 改动大、收益不稳定，所以暂不采用。
   - **测法**：实验代码都在 `../bp_variants/`。每个变体都和 v6 在同一进程里对同一组输入交替测（`ab.py`，17 个性能形状，每个形状取 3 轮里最好的一轮）。
   - **v6 的瓶颈**：每轮 MFMA 约 2048 个周期，softmax 的 VALU（含 64 个 `v_exp`）也约 2000 个周期，但两者基本串行。`rocprofv3` 计数（`prof.sh`）显示，MFMA 与 VALU 同时执行的周期（`SQ_VALU_MFMA_COEXEC_CYCLES`）只占 MFMA 忙碌周期的 7%，wave 有 46% 的时间停在 `s_waitcnt` 上。
   - **ISA 里看到的排布**（`dump_isa.py`、`isa_timeline.py`）：编译器把 softmax 的 exp 全部挪到了 PV 之前的 barrier 之后，然后才开始 PV；PV 每组先发 8 次转置读、等完，再跑 4 条 MFMA，读取没有提前量。
   - **各项结果**（耗时比 < 1 表示更快）：

     | 改动 | 文件 | 相对 v6 改动行数 | 耗时比 | 精度 |
     |---|---|---|---|---|
     | 只加 `s_setprio`（MFMA 段为 1，softmax 段为 0） | `bp_v7a.py` | 9 | 相对 v6 几何平均 1.006× | 逐位相同 |
     | PV 改成 key 块 c 在外层、D 块在内层，第 c 块的 exp 在用之前才算 | `bp_v7b.py` | 32 | 相对 v6：hd128 0.961–0.983×，hd256 持平 | 逐位相同 |
     | 上一项，再在 PV 段加 `sched_group_barrier`（每条 MFMA 配 2 次 V 读、4 条 VALU） | `bp_v7c_v4.py` | 50 | 相对 v6：0.965–0.997×，几何平均 0.981× | 逐位相同 |
     | 上一项，再加第 6 步的新 swizzle | `bp_v7d.py` | 61 | 相对 v7c_v4 持平 | 24/24，逐位相同 |
     | 行和改成每 8 个一组的树形 packed 加法 | `bp_v7e.py` | 66 | 相对 v7d 慢约 1% | 不再和 CK 逐位相同 |
     | 8-wave ping-pong（hd128，256 行，K/V 双缓冲） | `bp_v8c.py` | 595 | 相对 v7d：长形状 0.95–0.99×（b2/4096 non-causal 970 TFLOPS），中短形状 1.02–1.22× | 24/24 |

   - **小改动为什么有效**：PV 换了循环顺序以后，第 c+1 块的 exp 可以和第 c 块的 PV MFMA 交错，MFMA 与 VALU 同时执行的周期升到 MFMA 忙碌周期的 22%。PV 段加 `sched_group_barrier` 只多拿到约 1%，hd256 多 1.5–2%。
   - **ping-pong 的设计**：一个 workgroup 8 个 wave，分成两组，每组 4 个 wave、128 行，共用 128 个 key 的 K/V tile。B 组开头多走一次 barrier，落后一个阶段，于是同一个 SIMD 上（已用 `HW_ID` 确认 wave w 和 w+4 同 SIMD，`probe_simd.py`）一组做「PV(t-1) + QK(t)」时，另一组做 softmax。K、V 各两块缓冲，共 128 KB，只有 A 组发 DMA，提前两个阶段。
   - **ping-pong 为什么不行**：在每个 barrier 前后用 `s_memtime` 打点（`make_trace.py`、`trace_run.py`）测阶段时长：
     - 同一个 SIMD 上，一个 wave 的 MFMA 阶段和另一个 wave 的 softmax 阶段几乎不重叠。给 softmax 优先级时，它只要约 1630 个周期，MFMA 阶段却被拖到约 4290；给 MFMA 阶段优先级时，MFMA 阶段约 3600，softmax 被拖到约 4000。两边加起来都接近两者单独跑的时长之和。ping-pong 的收益全靠这种重叠，所以前提不成立。
     - v8c 在长形状上那一点收益，来自 MFMA 阶段里 QK 的 K 读被 `sched_group_barrier` 提前流水，不是来自两组重叠。
     - 每个 CU 只放 1 个 256 行的 workgroup，短序列的首尾开销和 causal 对角线浪费都被放大，所以中短形状明显更慢。
   - **踩过的坑**（以后改调度时有用）：
     - `MachineSink` 会把 softmax 的 exp 跨基本块沉到 barrier 之后。`sched_barrier` 只约束块内调度，挡不住；要用一条空的、带副作用的 inline asm（约束 `=v,0`）把 P 钉住，做法同 fp8 kernel 的 `_anchor_*`。
     - 双缓冲的缓冲区号是动态的（`t % 2`）时，LDS 读地址没法折进 `ds_read` 的立即数偏移，地址寄存器翻倍。VGPR 用满 256 以后，QK 的每次 K 读都紧跟 `lgkmcnt(0)`，读取被完全串行化。
     - FlyDSL 会把 kernel 里的 Python `while` 改写成 `scf.while`，编译期展开要用 `range_constexpr` 或手写。
   - **如果以后继续**：小改动可以直接取 `bp_v7c_v4.py`（约 50 行）。ping-pong 要先弄清楚同一 SIMD 上跨 wave 的 MFMA 和 VALU 为什么不能并行，否则不值得做。一个没验证过的方向是让 MFMA 用 AGPR 形式的累加器：现在 FlyDSL 和 CK 的 kernel 都是 `agpr_count: 0`。
10. **复用现有代码**：gfx950 fp8 FlyDSL FMHA（`aiter/ops/flydsl/kernels/fmha_gfx950/*`）已经把 gemm / softmax / lds / epilog 拆开了，评估能否直接复用它的 bf16 化版本，只替换 K/V 的 gather 部分。

每一步都看三个代表形状的 `fly_over_ck`：b=1/8192 causal、b=16/512 causal、b=8 q512/k4096 extend。目标是 hd128 ≤ 1.05×，再推进到 hd256。

### 阶段 2：补齐功能，覆盖 SGLang / RTP 实际调用

按调用频率排序，参考 `ckattn.md` 第 4.3 / 4.4 节：

1. `return_lse`：格式为 `[H, total_q]` fp32，SGLang extend 合并时需要。
2. `logits_soft_cap`：tanh 形式，对齐 CK 的 `CK_TILE_ATTENTION_LOGITS_SOFT_CAP_DEFAULT`。Gemma / Grok 会用到。
3. `window_size` 滑窗和 sink（`sink_ptr`、`sink_size`）：gpt-oss、MiMo 会用到。
4. fp8 KV per-tensor descale（`q_descale` / `k_descale` / `v_descale`），以及 `kv_block_descale`。
5. 5D vectorized KV 布局和 vLLM 2D `block_table`：ATOM 的 RTP 插件会用到。
6. gfx942：LDS 只有 64 KB，没有 16x16x32 bf16，需要单独选 tile。

每个特性都要在 `bench` / `test` 里加用例，和 CK 对比。不支持的组合在 gate 里显式拒绝，不能悄悄丢掉（`aiter/ops/flydsl/AGENTS.md`）。

### 阶段 3：正式接入 aiter

1. kernel 移到 `aiter/ops/flydsl/kernels/fmha_gfx950/`，wrapper 放进 `aiter/ops/flydsl/fmha_kernels.py`。用 `get_gfx_runtime()` 做分发。
2. 在 `mha_batch_prefill_func` 里加 FlyDSL 分发：gate 通过就走 FlyDSL，否则保持现有的 ASM → CK 顺序。
3. 注册 AOT cache（`aiter/aot/flydsl/sources.py`）。测试扩展到 `op_tests/test_batch_prefill.py`，用 `checkAllclose` 比较。
4. 端到端验证：用 SGLang aiter 后端跑 Llama / Qwen 的 prefill / extend，对比精度（如 GSM8K）和吞吐。
5. 按仓库约定，一个 PR 只动一个 backend，有依赖时用 stacked PR。

### 阶段 4：CK page16 问题反馈

把第 6 节的结论和 `debug_ck_page16.py` 提给 aiter / CK：修正 `should_skip_rocm72_issue` 的版本条件，或者跟进编译器修复。

## 8. 进度记录

| 版本 | 改动 | b1/8192 causal FlyDSL/CK | b16/512 causal | b8 q512/k4096 | 备注 |
|---|---|---|---|---|---|
| v0 | naive：64×64 tile，16x16x16 MFMA，同步加载，Vᵀ 用标量读 | 2.77× | 2.10× | 2.02× | 精度 20/20 |
| v1 | MFMA 换成 16x16x32（每轮 MFMA 64 → 32 条） | 2.35× | 1.79× | 1.76× | 精度 20/20；VGPR 90；V 仍为每轮 128 次 `ds_read_u16` |
| v2 | Vᵀ 改用 `ds_read_b64_tr_b16`（每轮 V 读 128 → 32 次） | 1.91× | 1.60× | 1.43× | 精度 20/20；VGPR 90；hd256 non-causal 0.97× |
| v3 | 调度：q tile 反转 + head 重排 + batch 最慢变化 + 空 tile 提前退出 | 1.33× | 1.11× | 1.34× | 精度 20/20；varlen b32 1.24×；hd256 causal 仍是 1.62–1.76× |
| v4 | hd128 用 128 行 tile（32x32x16 MFMA），hd256 保持 64 行；kernel 对 M 通用 | 1.03× | 0.92× | 1.01× | 精度 20/20（4 种 tile 配置都验过）；全部形状 0.85–1.20×；varlen b32 0.88× |
| v5 | K/V 异步 DMA 直写 LDS（XOR swizzle），按 CK `qr_ks_vs_async` 的方式和计算重叠；hd128 默认改为和 CK 相同的 128×128，小 grid 回退规则也和 CK 相同 | 0.95× | 0.86× | 0.92× | 精度 20/20（4 种 tile 配置都验过）；全部形状 0.71–1.02×；varlen b32 0.80× |
| v6 | softmax：主循环拆成带 / 不带 mask 两段；scale 融进 exp2 的 fma；lazy rescale（按 wave 用 ballot，阈值 0） | 0.86× | 0.80× | 0.84× | 精度 24/24（新增尖锐 / 最大值递增的压力用例），误差和 CK 逐位相同；全部形状 0.71–0.98× |

v0–v4 的数据都是 v4 时用修正后的计时方法（按实际记录到的调用次数求平均）重新测的，所以和更早记录的数字略有不同；修正前 CK 在长形状上被低估约 3%。v5 用的是同一种方法。
