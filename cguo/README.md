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
python cguo/bench_batch_prefill.py --suite acc      # 只跑精度（20 个用例）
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
- `ck_call_us`：整个 `mha_batch_prefill_func` 调用的设备时间，比 `ck_us` 多出约 28 µs，来自 wrapper 启动的 7 个 torch 小 kernel。
- `fly_us`：FlyDSL kernel 的设备时间。
- TFLOPS 按 causal 实际计算的 (q, k) 对数计算。

## 4. kernel 设计（`bp_naive.py`，当前为 v3）

- **划分**：一个 workgroup 有 4 个 wave，负责某个 (batch, head) 的 64 行 Q，每个 wave 16 行。GQA 下 `kv_head = head // (Hq / Hk)`。
- **grid 与调度**：grid 是 `(Hq, ceil(max_seqlen_q / 64), batch)`，硬件按 x、y、z 的顺序分发 workgroup。
  - **q tile 反转**：`q_tile = num_q_tiles - 1 - y`。同一个 batch 内，所有 head 的最后一个 q tile（causal 下 key 最多）最先发，最轻的最后发，避免尾部空等。
  - **batch 最慢变化**：同一时刻只涉及一两个 batch 的 K/V，L2 局部性好，varlen 下尤其明显。
  - **head 重排**：x 方向第 p 个位置对应 `head = (p % Hk)·GROUP + p / Hk`。连续的 workgroup 会被轮流分到 8 个 XCD 上，这样排后同一个 GQA 组落在同一个 XCD，共享这个 XCD 的 L2 里的 K/V。不重排时，同组的 head 会被拆到 8 个 XCD 上，导致 non-causal / 长前缀 extend 慢 17%。
  - **提前退出**：`max_seqlen_q` 撑出来的空 tile 在读 Q 之前就退出。
- **MFMA**：使用 gfx950 的 `v_mfma_f32_16x16x32_{bf16,f16}`（`MFMA_K=32`）。每个 lane 提供 8 个 A/B 元素（`LANE_K=8`），第 `g = l/16` 组 lane 持有 k 方向的 `8g + [0..7]`。累加器是 4 个 fp32，布局和 16x16x16 相同：lane `l` 持有第 `4g + [0..3]` 行、第 `l%16` 列。
- **Q**：常驻寄存器。lane `l` 持有第 `l % 16` 行 Q 中、列 `ks*32 + 8g + [0..7]` 的元素，D=128 时共 4 个 16 字节向量。
- **K/V**：每轮处理 64 个 key。256 个线程每人发 4 次 16 字节的 load，经页表 gather 进 LDS（行 stride 为 `D + 8`）。超出 `kv_len` 的行填 0。一轮有两次 barrier。
- **QK**：计算 `Sᵀ = K·Qᵀ`。A 操作数取 K 的 8 个连续元素（一次 `ds_read_b128`），B 操作数取 Q。结果中 lane `l` 持有第 `l % 16` 行 Q 对 key `j*16 + 4g + [0..3]` 的分数。
- **PV**：计算 `Oᵀ = Vᵀ·Pᵀ`。每条 MFMA 规约 32 个 key，由两个 16-key 子块拼成。第 c 步里，lane 组 g 的第 `s*4 + r` 个操作数位置对应 key `c*32 + s*16 + 4g + r`，这正是 Sᵀ 累加器的顺序，所以 P 在寄存器里直接转成 bf16 即可，不需要重排。Vᵀ 必须按同样的 key 顺序读取。
- **Vᵀ 的读取**：V 仍按行（`[key][D+8]`）写进 LDS，读的时候用 gfx950 的转置读 `ds_read_b64_tr_b16`（`fx.rocdl.cdna4.LDSReadTrans16_64b`）。在一组 16 个 lane 里，lane `l16` 给出的地址是第 `4g + l16/4` 行、第 `4·(l16%4)` 列起的 4 个元素；读回后，lane `l16` 拿到第 `l16` 列、第 `4g + [0..3]` 行的 4 个值，正好是一个 16-key 子块的 A 操作数。每条 PV MFMA 对两个子块各做一次，拼成 8 个元素。
- **每轮指令数**（D=128，从 ISA 统计）：32 条 MFMA（QK 16 + PV 16）、16 次 `ds_read_b128`（K）、32 次 `ds_read_b64_tr_b16`（V）、8 次 `ds_write_b128`、2 次 `s_barrier`。VGPR 90 个。
- **转置形式的好处**：每个 lane 只对应一行 Q，softmax 状态（m、l）和 O 的累加都在同一个 lane 里。跨 lane 的通信只有行 max 的两次 `shuffle_xor(16, 32)`，以及最后 l 的求和。
- **softmax**：在线 softmax，以 2 为底（`scale * log2e`），`exp2` 用 `afn` 快速近似。对 `m = -inf` 做了保护，整行被屏蔽时输出 0。
- **causal**：右下角对齐，第 r 行可见的 key 为 `[0, r + 1 + kv_len - q_len)`。workgroup 级别据此裁掉多余的 KV tile，行级别用 select 屏蔽。
- **已支持**：
  - bf16 / fp16；hd 64 / 128 / 256；GQA / MQA；
  - 3D linear KV（page 1）和 4D linear KV（任意 page size）；
  - SGLang 1D 页表；causal 和 non-causal；
  - 任意 stride 的 Q/K/V，最后一维连续即可，不会拷贝 KV cache。
- **暂不支持，wrapper 直接报错**：soft cap、滑窗、sink、LSE、fp8 / descale、kv_blockscale、5D vectorized 布局、vLLM 2D `block_table`、dropout、alibi、hd_v ≠ hd_q。

## 5. 当前结果（v3，2026-12-03，MI355X）

### 精度

FlyDSL 通过 20/20，CK 通过 19/20（CK 失败的那一条见第 6 节）。

- **覆盖的用例**：causal 和 non-causal；q = k、q < k、q > k（后者 causal 时有整行被屏蔽）；长前缀 extend（q=128，k=4096）；varlen（b=7）；hd 64 / 256；page 16；fp16；decode 式的 q=1。
- **误差水平**：FlyDSL 相对 fp32 参考的最大误差和 CK 基本相同，比如 b=1、q=k=1024 causal 时两者都是 0.00787。FlyDSL 与 CK 的输出最多差 1–2 个 bf16 ulp（0.0039–0.0078）。

### 性能（bf16，warm cache，每个形状 3 组 × 30 次取最快）

每个版本的原始数据都在 `cguo/perf_log.csv`，用 `tag` 列区分版本，旧版本通过 `--fly-module` 加载对应 commit 的 kernel 重新测量。CK 整个调用比 CK kernel 多出约 28 µs，表里不再单列。最后两行是 v3 新加的 varlen 用例：
- 类 SGLang 的混合 extend batch：32 个请求，新 token 和缓存前缀都随机；
- 1 个 8192 的长序列加 16 个 128 的短请求。

| b | qo | kv | Hq/Hk | D | causal | CK kernel µs | v2 µs | v3 µs | v3 相对 v2 | CK TFLOPS | v3 TFLOPS | v3 / CK |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 8192 | 8192 | 32/8 | 128 | ✓ | 677.3 | 1311 | 908.6 | 1.44× | 812 | 605 | 1.34× |
| 4 | 2048 | 2048 | 32/8 | 128 | ✓ | 197.8 | 475.4 | 283.4 | 1.68× | 695 | 485 | 1.43× |
| 16 | 512 | 512 | 32/8 | 128 | ✓ | 97.01 | 153.1 | 107.8 | 1.42× | 355 | 319 | 1.11× |
| 8 | 512 | 4096 | 32/8 | 128 | ✓ | 372 | 516.6 | 480.3 | 1.08× | 693 | 537 | 1.29× |
| 2 | 4096 | 4096 | 32/8 | 128 | ✗ | 687.1 | 955.3 | 907.8 | 1.05× | 800 | 606 | 1.32× |
| 1 | 8192 | 8192 | 64/8 | 128 | ✓ | 1387 | 2413 | 1854 | 1.30× | 793 | 593 | 1.34× |
| 4 | 2048 | 2048 | 64/8 | 128 | ✓ | 416.3 | 930.7 | 542.6 | 1.72× | 661 | 507 | 1.30× |
| 16 | 512 | 512 | 64/8 | 128 | ✓ | 178.7 | 295.9 | 214.5 | 1.38× | 385 | 321 | 1.20× |
| 8 | 512 | 4096 | 64/8 | 128 | ✓ | 734.8 | 1004 | 916.6 | 1.09× | 702 | 562 | 1.25× |
| 2 | 4096 | 4096 | 64/8 | 128 | ✗ | 1448 | 1822 | 1818 | 1.00× | 759 | 605 | 1.26× |
| 1 | 8192 | 8192 | 16/2 | 256 | ✓ | 877.9 | 2296 | 1462 | 1.57× | 626 | 376 | 1.67× |
| 4 | 2048 | 2048 | 16/2 | 256 | ✓ | 265 | 715 | 421.2 | 1.70× | 519 | 326 | 1.59× |
| 16 | 512 | 512 | 16/2 | 256 | ✓ | 133.7 | 214.4 | 164.4 | 1.30× | 257 | 209 | 1.23× |
| 8 | 512 | 4096 | 16/2 | 256 | ✓ | 445.4 | 782.9 | 761.6 | 1.03× | 579 | 338 | 1.71× |
| 2 | 4096 | 4096 | 16/2 | 256 | ✗ | 859.8 | 872.8 | 843.8 | 1.03× | 639 | 651 | 0.98× |
| 32 | 79..1970 | 850..5815 | 32/8 | 128 | ✓ | 2906 | 3898 | 3578 | 1.09× | 627 | 509 | 1.23× |
| 17 | 128..8192 | 128..8192 | 32/8 | 128 | ✓ | 680.7 | 1350 | 924.3 | 1.46× | 811 | 597 | 1.36× |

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
   - 还没验证的猜想：转置读时，相邻行在 bank 上有重叠。把 V 的行 padding 从 8 改成 16 个元素，可能让每半个 wave 的读取不再冲突，留到第 6 步一起做。
3. **放大 tile，对齐 CK**：`BLOCK_M=128`（4 个 wave × 32 行，改用 32x32x16 MFMA；或者 8 个 wave × 16 行），`BLOCK_N=128`。同时检查 VGPR 预算和 occupancy：hd128、每个 wave 32 行时，O 累加器每个 lane 需要 64 个 fp32 寄存器（现在 16 行时是 32 个）；gfx950 每个 wave 最多 512 个寄存器（256 个 arch VGPR 加 256 个 AGPR）。保留 64 行的小 grid 变体，给 block 数少于 CU 数的形状用（CK 也是这么做的）。
4. **K/V 双缓冲加异步加载**：
   - 用 `BufferCopyLDS128b` 或 `GlobalLoadAsyncLDS`（gfx950 的 global→LDS DMA，16 字节），配合 `asyncmark` / `wait_asyncmark`。
   - ping-pong 两份 LDS：计算第 t 块时预取第 t+1 块。
   - 拆开 barrier，让 K 的加载和 PV 重叠、V 的加载和 QK 重叠。这是 CK `qr_async` 的核心。
5. **页表读取**：现在每一行的 page id 被 16 个线程重复读。改成每个 tile 先协作读 64 / 128 个 page id 到 LDS 或 SGPR，再算地址。page ≥ tile 时整个 tile 落在同一页，可以按连续块加载。
6. **LDS swizzle**：对 K 行和 Vᵀ 读做 XOR swizzle，消除 bank 冲突。用 `rocprofv3` 的 `SQ_LDS_BANK_CONFLICT` 验证。
7. **softmax 开销**：
   - lazy rescale：max 增量低于阈值时不缩放 O。`kernels/fmha_gfx950/op_softmax.py` 的 fp8 版本有现成做法。
   - 用 `fma` 把 `scale` 融进 `exp2`。
   - 跨 lane 的 max 用 DPP / permlane。
   - 只在跨对角线的 tile 上做 mask，完全在对角线下方的 tile 跳过 mask 计算。
8. **调度**。**已完成（v3，提前到第 3 步之前做）**：
   - causal 时先发 key 最多的 q tile，再配合 head 重排和 batch 最慢变化（见第 4 节）。causal 自注意力提速 1.30–1.72×，其余形状持平或略快。
   - varlen 的空 workgroup：加了提前退出，极端情况下的开销从 44 µs 降到 17 µs。persistent kernel 加 work list 暂不做：剩下的收益只有这 17 µs，而且它要包住整个计算循环，等第 3 / 4 步把 tile 和流水线定型后再做更合适。
   - 新发现、待做：q 很短、前缀很长的 decode 式请求（例如 q=1、kv=4096），整个 KV 只靠一个 workgroup 串行扫完，CK 和 FlyDSL 都很慢。可以考虑沿 KV 切分并行（split-KV），最后再合并，留作单独的一项。
9. **指令级调度**：用 `sched_group_barrier` 交错 MFMA、`ds_read` 和 `v_exp`，加上 `s_setprio`，必要时做 ping-pong wave（参考 fp8 的 dualwave pipeline，`kernels/fmha_gfx950/pipeline.py`）。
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
| v0 | naive：64×64 tile，16x16x16 MFMA，同步加载，Vᵀ 用标量读 | 2.70× | 2.02× | 1.96× | 精度 20/20 |
| v1 | MFMA 换成 16x16x32（每轮 MFMA 64 → 32 条） | 2.32× | 1.87× | 1.70× | 精度 20/20；VGPR 90；V 仍为每轮 128 次 `ds_read_u16` |
| v2 | Vᵀ 改用 `ds_read_b64_tr_b16`（每轮 V 读 128 → 32 次） | 1.88× | 1.59× | 1.38× | 精度 20/20；VGPR 90；hd256 non-causal 1.01× |
| v3 | 调度：q tile 反转 + head 重排 + batch 最慢变化 + 空 tile 提前退出 | 1.34× | 1.11× | 1.29× | 精度 20/20；varlen b32 1.23×；hd256 causal 仍是 1.59–1.71× |

v0–v2 的数据是 v2 那一轮重新测量的结果（3 组取最快），和最初单次测量的数字略有出入。v3 的数据来自 `perf_log.csv` 里的 `v3-sched`。
