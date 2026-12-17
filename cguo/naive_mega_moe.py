"""MegaMoE 单 kernel 的 naive 实现（照 MegaMoEV2 small_m 的阶段划分重写，面向读懂而不是性能）。

一次 launch 完成一层 MoE 的 EP 前向：量化 → dispatch → GEMM1 → GEMM2 → combine。阶段和原 small_m kernel 对应：

  阶段            原 small_m（ROUTE_SMALL_M）                本文件（naive）
  dispatch        CTA 1..224 各发一个 token；固定槽位       同（照搬协议，目标是时间对齐）
  plan            每个 CTA 等 8 个 done 标志后在 LDS 建表   同
  GEMM1           864 个单元，按 XCD 分片动态领取，         864 个单元（48 m-tile x 18 n-tile），
                  权重预取 + LDS DMA 环形流水                CTA 静态轮转领取，K 循环不流水
  GEMM1 -> GEMM2  每个 m-tile 一个 ready 计数                全网格一个 barrier
  GEMM2           960 个单元，尾声 P2P 写回源 rank           960 个单元（48 m-tile x 20 n-tile），尾声同样 P2P 写回
  combine         ticket → 最后一个 CTA 发标志 → 归约       同（照搬协议，目标是时间对齐）

数据布局全部用最直白的行主序：
  权重     w1 [epr, 2*inter, model_dim/2] FP4，前 inter 行是 gate、后 inter 行是 up；w2 [epr, model_dim, inter/2]
           scale 是对应的 [.., .., K/32] E8M0 字节（即测试里 _quantize_weights 的参考布局，未 shuffle）
  激活     MXFP8：每 32 个元素一个 E8M0 scale，[行, K] 字节 + [行, K/32] 字节

跨 rank 通信用 mori 对称堆：每个对称张量在每个 rank 上的偏移相同，所以 peer 地址 = 本地地址 + delta[peer]。

只支持 gfx950（MI355X），grid = 2 x CU 数，所有 CTA 必须同时驻留（kernel 里有自旋等待）。
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import mori.shmem as ms
import torch
from flydsl.expr import const_expr, ktrace, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec
from mori.shmem import mori_shmem_create_tensor

from aiter.ops.flydsl.kernels import communication_ops_utils as comm
from aiter.ops.flydsl.kernels.mega_moe.dispatch import _wave_inclusive_scan_i32
from aiter.ops.flydsl.kernels.mega_moe.mega_moe_fused_gemm import AddrBuffer, load_at, store_at
from aiter.ops.flydsl.kernels.mxfp4_gemm_common import lds_typed_ptr, lds_vec_load
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

BM = 64  # 一个 m-tile 的行数
KSTEP = 128  # 一次 MFMA（16x16x128）的 K
G1_COLS = 128  # 一个 GEMM1 单元的 intermediate 列数（同时算 128 列 gate 和 128 列 up）
G2_COLS = 256  # 一个 GEMM2 单元的 hidden 列数
WAVES = 4
THREADS = WAVES * 64
SC_BYPASS = 17  # buffer load/store 的 sc0|sc1：绕过 L1/L2（和原 kernel 的 _SC0_SC1_CACHE 相同）
LOG2E = 1.4426950408889634

# state 数组（本地 i32）里各个字的下标。除 EPOCH 外都是单调递增计数器，按 epoch 推算本次的目标值，不需要清零。
ST_EPOCH = 0  # 上一次 launch 的 epoch，最后一个 CTA 在 kernel 末尾写回
ST_PRODUCED = 1  # 发完 token 的 producer CTA 数
ST_G1_DONE = 2  # 做完 GEMM1 的 CTA 数（GEMM1 -> GEMM2 的全网格 barrier）
ST_TICKET = 3  # combine ticket
STATE_WORDS = 16


# ---------------------------------------------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------------------------------------------


def uniform(v):
    """把 wave 内相同的 i32 值放进 SGPR（v_readfirstlane），后面的 buffer 访问就不需要逐 lane 处理。"""
    return fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(v).ir_value()))


def lane_value(v, lane):
    """wave 内第 lane 个 lane 的 i32 值（v_readlane，结果在 SGPR）。"""
    return fx.Int32(rocdl.readlane(T.i32, fx.Int32(v).ir_value(), lane))


def lds_i32(base, idx):
    return fx.Int32(lds_vec_load(base, idx * fx.Int32(4), T.i32, T.i32))


def lds_f32(base, idx):
    return fx.Float32(lds_vec_load(base, idx * fx.Int32(4), T.f32, T.f32))


def lds_vec(base, byte_off, n, elem):
    return Vec(lds_vec_load(base, byte_off, Vec.make_type(n, elem), elem, align=16))


def lds_store(base, idx, value, elem_ty=None):
    """把标量或向量写到 LDS 第 idx 个 4 字节字处（elem_ty 默认 i32）。"""
    elem_ty = T.i32 if elem_ty is None else elem_ty
    align = 16 if isinstance(value, Vec) else 4
    fx.ptr_store(value, lds_typed_ptr(base, elem_ty, align=align, byte_offset=idx * fx.Int32(4)))


def global_store_v4(addr_i64, words):
    """按 64 位地址（可以每个 lane 不同，例如写到不同的 peer）存 16 字节。"""
    fx.ptr_store(words, comm._to_ptr_global(addr_i64, fx.Int32, 16))


def mfma_w4_x8(acc, w4, x8, w_scale, x_scale):
    """acc += W @ X^T 的一个 16x16 块，K = 128。

    W：FP4 权重（A 操作数），lane l 提供第 l%16 行的 K 字节 [16g, 16g+16)，g = l // 16
    X：FP8 激活（B 操作数），lane l 提供第 l%16 行的 K 字节 [16g, 16g+16) 和 [64+16g, 64+16g+16)
    scale：各自第 g 个 32 元素块的 E8M0。结果 lane l 的 4 个值 = 输出第 l%16 行、第 4g..4g+3 列。
    （check_mfma_layout.py 验证过这个布局。）
    """
    atom = fx.make_mma_atom(
        fx.rocdl.cdna4.MFMA_Scale(16, 16, 128, fx.Float4E2M1FN, fx.Float8E4M3FN, opsel_a=0, opsel_b=0))
    wf = fx.make_rmem_tensor(4, fx.Int32)
    xf = fx.make_rmem_tensor(8, fx.Int32)
    cf = fx.make_rmem_tensor(4, fx.Float32)
    wf.store(w4)
    xf.store(x8)
    cf.store(acc)
    fx.gemm(atom, cf, wf, xf, cf, scale_a=w_scale, scale_b=x_scale)
    return Vec(cf.load())


def mx_quant(vals, pair_lanes=False):
    """一个 32 元素块 → MXFP8：返回 (E8M0, len(vals)/4 个 i32 的 FP8)。scale = 2^ceil(log2(amax / 448))。

    pair_lanes：块的 32 个元素分在相邻两个 lane 上（每个 lane 16 个），amax 取两个 lane 的较大值。
    """
    amax = fx.Float32(1e-10)
    for v in vals:
        amax = amax.maximumf(v.maximumf(fx.Float32(0.0) - v))
    if pair_lanes:
        amax = amax.maximumf(amax.shuffle_xor(fx.Int32(1), fx.Int32(64)))
    bits = (amax / fx.Float32(448.0)).bitcast(fx.Int32)
    e8m0 = ((bits >> fx.Int32(23)) & fx.Int32(0xFF)) + ((bits & fx.Int32(0x7FFFFF)) != fx.Int32(0)).select(
        fx.Int32(1), fx.Int32(0))
    e8m0 = (e8m0 < fx.Int32(254)).select(e8m0, fx.Int32(254))
    inv_scale = ((fx.Int32(254) - e8m0) << fx.Int32(23)).bitcast(fx.Float32)  # 2^(127 - e8m0)
    q = [v * inv_scale for v in vals]
    words = []
    for w in range_constexpr(len(vals) // 4):
        packed = fx.rocdl.cvt_pk_fp8_f32(T.i32, q[4 * w], q[4 * w + 1], fx.Int32(0), 0)
        packed = fx.rocdl.cvt_pk_fp8_f32(T.i32, q[4 * w + 2], q[4 * w + 3], packed, 1)
        words.append(fx.Int32(packed))
    return e8m0, words


def silu_clamped(g, u, limit):
    """V4.1 的 SwiGLU：gate 上限 limit，up 夹在 ±limit，silu(gate) * up。"""
    if limit > 0:
        g = fx.Float32(0.0) - (fx.Float32(0.0) - g).maximumf(fx.Float32(-limit))
        u = u.maximumf(fx.Float32(-limit))
        u = fx.Float32(0.0) - (fx.Float32(0.0) - u).maximumf(fx.Float32(-limit))
    return g * (fx.Float32(1.0) / (fx.Float32(1.0) + (g * fx.Float32(-LOG2E)).exp2())) * u


# ---------------------------------------------------------------------------------------------------------------
# kernel
# ---------------------------------------------------------------------------------------------------------------


@functools.cache
def build_kernel(*, npes, epr, topk, model_dim, inter_dim, mtpr, grid, producers, reducers, swiglu_limit):
    D, I = model_dim, inter_dim
    E = npes * epr  # 全局 expert 数
    CAP = npes * mtpr  # 每个本地 expert 的槽位数：源 rank r 用 [r*mtpr, (r+1)*mtpr)
    N1 = I // G1_COLS  # GEMM1 每个 m-tile 的 n-tile 数（V4.1-Flash: 18）
    N2 = D // G2_COLS  # GEMM2 每个 m-tile 的 n-tile 数（V4.1-Flash: 20）
    K1, K2 = D // KSTEP, I // KSTEP  # 两个 GEMM 的 K 步数（40, 18）
    SC1, SC2 = D // 32, I // 32  # 每行 E8M0 个数（160, 72）
    PITCH1 = G1_COLS + 4  # LDS 输出 tile 每行的 f32 个数（+4 错开 bank）
    PITCH2 = G2_COLS + 4
    ROW_I32 = D // 2  # 一行 BF16 输出的 i32 个数
    assert epr <= 64 and npes <= 64 and topk <= 64, "一个 lane 一个 expert / rank / route"
    assert D % 1024 == 0 and D // 128 <= 64, "dispatch：行按 1024 元素分段；scale 字一个 lane 一个"
    assert I % G1_COLS == 0 and D % G2_COLS == 0 and SC1 % 4 == 0 and SC2 % 4 == 0
    assert 0 < producers < grid and 0 < reducers <= grid
    assert ROW_I32 % 256 == 0

    @fx.struct
    class Lds:
        # GEMM 输出 tile（f32）。K 循环里它的前 8 KB 当 A 暂存区（64 行 x 128 字节 FP8），两者不同时使用。
        tile: fx.Array[fx.Float32, BM * PITCH2, 16]
        a_scale: fx.Array[fx.Int32, BM, 16]  # A 暂存区每行这 128 个 K 的 4 个 E8M0（一个 i32）
        row_info: fx.Array[fx.Int32, BM, 16]  # 当前 m-tile 每行的路由：(源 rank*mtpr + token) | k << 24；-1 = 空行
        row_w: fx.Array[fx.Float32, BM, 16]  # 每行的 top-k 权重
        cnt: fx.Array[fx.Int32, 64, 16]  # plan：每个本地 expert 收到的行数
        incl: fx.Array[fx.Int32, 64, 16]  # plan：每个本地 expert 的 m-tile 数前缀和（含自己）
        before: fx.Array[fx.Int32, 64 * npes, 16]  # plan：expert e 里排在源 rank s 前面的行数
        word: fx.Array[fx.Int32, 16, 16]  # 广播用

    # fmt: off
    @flyc.kernel(name=f"naive_mega_moe_e{epr}x{npes}_k{topk}_d{D}_i{I}_t{mtpr}_g{grid}",
                 known_block_size=[THREADS, 1, 1])
    def kernel(
        x: fx.Int64, ids: fx.Int64, wts: fx.Int64, cur_tok: fx.Int32, rank: fx.Int32,
        w1: fx.Int64, w1s: fx.Int64, w2: fx.Int64, w2s: fx.Int64,
        tok_rows: fx.Int64, tok_scales: fx.Int64, srcmap: fx.Int64, route_w: fx.Int64, counts: fx.Int64,
        disp_flag: fx.Int64, comb_inp: fx.Int64, comb_flag: fx.Int64,
        state: fx.Int64, send_cnt: fx.Int64, a2: fx.Int64, a2s: fx.Int64, out: fx.Int64, peer_delta: fx.Int64,
    ):
    # fmt: on
        tid = fx.Int32(fx.thread_idx.x)
        lane = tid & fx.Int32(63)
        wave = uniform(tid >> fx.Int32(6))
        l16 = lane & fx.Int32(15)
        g = lane >> fx.Int32(4)
        cta = fx.Int32(fx.block_idx.x)
        lds = fx.SharedAllocator().allocate(Lds).peek()
        tile = fx.Int32(fx.ptrtoint(lds.tile.ptr))
        a_scale = fx.Int32(fx.ptrtoint(lds.a_scale.ptr))
        row_info = fx.Int32(fx.ptrtoint(lds.row_info.ptr))
        row_w = fx.Int32(fx.ptrtoint(lds.row_w.ptr))
        cnt_t = fx.Int32(fx.ptrtoint(lds.cnt.ptr))
        incl_t = fx.Int32(fx.ptrtoint(lds.incl.ptr))
        before_t = fx.Int32(fx.ptrtoint(lds.before.ptr))
        word = fx.Int32(fx.ptrtoint(lds.word.ptr))

        def delta_of(peer):
            # peer rank 上对称堆的地址 = 本地地址 + delta[peer]
            return load_at(AddrBuffer(peer_delta), peer, fx.Int64)

        ktrace.mark("p0_entry")
        # 本次 launch 的 epoch：上一次 launch 的最后一个 CTA 写下的值 + 1（每个 rank 上相同）
        epoch = uniform(load_at(AddrBuffer(state), fx.Int32(ST_EPOCH), cache_modifier=SC_BYPASS)) + fx.Int32(1)
        half = epoch & fx.Int32(1)  # 每个 expert 的计数器分两半，按 epoch 奇偶轮换

        # =========================================================================================================
        # 1. dispatch：CTA 1..producers 的 wave 0 各负责 token cta-1, cta-1+producers, ...
        #    对每个 token：
        #      (a) 每条路由（lane k 管 top-k 的第 k 条）在目标 rank 上占一个槽位：
        #          槽位 = 本地 expert * CAP + 本 rank * mtpr + place，place 来自本 rank 的本地计数器 send_cnt[expert]；
        #          同时给目标 rank 的 counts[half][expert][本 rank] 原子加 1，并写 srcmap / route_w 两个槽位数组
        #      (b) 整行量化成 MXFP8 一次，发给它路由到的每个目标 rank 一次（同一 rank 的多条路由共用一行），
        #          放在目标 rank 的 tok_rows[本 rank * mtpr + token]
        #    发完后 s_waitcnt 等写全部完成；最后一个完成的 producer 给 8 个 rank 各写一个 done 标志 = epoch。
        # =========================================================================================================
        producer = (cta >= fx.Int32(1)) & (cta <= fx.Int32(producers))
        if producer:
            if wave == fx.Int32(0):
                for t in range(cta - fx.Int32(1), cur_tok, fx.Int32(producers)):
                    # (a) 路由
                    k_ok = lane < fx.Int32(topk)
                    route = t * fx.Int32(topk) + k_ok.select(lane, fx.Int32(0))
                    expert = load_at(AddrBuffer(ids), route)
                    weight = load_at(AddrBuffer(wts), route, fx.Float32)
                    valid = k_ok & (expert >= fx.Int32(0)) & (expert < fx.Int32(E))
                    expert = valid.select(expert, fx.Int32(0))
                    dest = expert // fx.Int32(epr)
                    local_e = expert - dest * fx.Int32(epr)
                    delta = delta_of(dest)
                    if valid:
                        place = fx.Int32(comm.atomic_add_agent(send_cnt + fx.Int64(expert) * fx.Int64(4), fx.Int32(1)))
                        cnt_word = (half * fx.Int32(epr) + local_e) * fx.Int32(npes) + rank
                        comm.atomic_add_system(counts + delta + fx.Int64(cnt_word) * fx.Int64(4), fx.Int32(1))
                        slot = fx.Int64(local_e * fx.Int32(CAP) + rank * fx.Int32(mtpr) + place)
                        comm.store_i32_global(srcmap + delta + slot * fx.Int64(4),
                            (rank * fx.Int32(mtpr) + t) | (lane << fx.Int32(24)))
                        comm.store_i32_global(route_w + delta + slot * fx.Int64(4), weight.bitcast(fx.Int32))
                    # (b) 整行量化一次（和原 kernel 相同的布局）：行按 1024 个元素分段，第 c 段里 lane l 负责元素
                    #     [c*1024 + 16l, +16)，相邻两个 lane 共用一个 32 元素块的 scale。这样一条 store 指令里
                    #     64 个 lane 写的是连续的 1 KB，跨 rank 写全是整 cache line。
                    #     scale 字节先放进 LDS（dispatch 时 tile 区空闲），再按 i32 读出来：lane w 发第 w 个字。
                    src = AddrBuffer(x + fx.Int64(t) * fx.Int64(2 * D))
                    segs = []
                    for c in range_constexpr(D // 1024):
                        vals = []
                        for h in range_constexpr(2):
                            raw = load_at(src, fx.Int32(c * 512 + h * 4) + lane * fx.Int32(8), fx.Int32, 4)
                            bf = Vec(raw).bitcast(fx.BFloat16).to(fx.Float32)
                            vals += [bf[i] for i in range_constexpr(8)]
                        e8m0, words = mx_quant(vals, pair_lanes=True)
                        segs.append(Vec.from_elements(words, fx.Int32))
                        if (lane & fx.Int32(1)) == fx.Int32(0):
                            fx.ptr_store(e8m0.to(fx.Int8), lds_typed_ptr(tile, T.i8, align=1,
                                byte_offset=fx.Int32(c * 32) + (lane >> fx.Int32(1))))
                    rocdl.s_waitcnt(lgkmcnt=0)
                    scale_word = lds_i32(tile, (lane < fx.Int32(SC1 // 4)).select(lane, fx.Int32(0)))
                    dest_or_none = valid.select(dest, fx.Int32(-1))
                    for k in range_constexpr(topk):
                        d_k = lane_value(dest_or_none, k)
                        first = d_k >= fx.Int32(0)
                        for j in range_constexpr(k):
                            first = first & (lane_value(dest_or_none, j) != d_k)
                        if first:  # 第 k 条路由是这个目标 rank 的第一条：发行
                            d_delta = fx.Int64(comm.wave_uniform_i64(delta_of(d_k)))
                            row = fx.Int64(rank * fx.Int32(mtpr) + t)
                            row_dst = AddrBuffer(tok_rows + d_delta + row * fx.Int64(D))
                            sc_dst = AddrBuffer(tok_scales + d_delta + row * fx.Int64(SC1))
                            for c in range_constexpr(D // 1024):
                                store_at(segs[c], row_dst, fx.Int32(c * 256) + lane * fx.Int32(4))
                            if lane < fx.Int32(SC1 // 4):
                                store_at(scale_word, sc_dst, lane)
            rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)  # 本 CTA 的远端写全部完成
            fx.barrier()
            ktrace.mark("d1_sends_drained")
            if wave == fx.Int32(0):
                last = fx.Int32(0)
                if lane == fx.Int32(0):
                    comm.fence_system_release()
                    old = fx.Int32(comm.atomic_add_agent(state + fx.Int64(ST_PRODUCED * 4), fx.Int32(1)))
                    last = (old + fx.Int32(1) == epoch * fx.Int32(producers)).select(fx.Int32(1), fx.Int32(0))
                if lane_value(last, 0) != fx.Int32(0):
                    # 最后一个 producer：所有 producer 的写都已完成，通知 8 个 rank（写对方 disp_flag[本 rank]）
                    comm.fence_system_acquire()
                    if lane < fx.Int32(npes):
                        comm.store_i32_system(disp_flag + delta_of(lane), rank, epoch)
        ktrace.mark("p1_sent")

        # =========================================================================================================
        # 2. plan：每个 CTA 的 wave 0 等 8 个源 rank 的 done 标志，读 counts[half][expert][源 rank]（48 x 8 个数），
        #    在 LDS 里建表：每个 expert 的行数、各源 rank 之前的行数、m-tile 数前缀和。
        #    m-tile 编号按 expert 排：expert e 占 [incl[e] - tiles[e], incl[e])，一个 m-tile 最多 64 行。
        # =========================================================================================================
        if wave == fx.Int32(0):
            if lane < fx.Int32(npes):
                comm.spin_until_eq_i32(disp_flag + fx.Int64(lane) * fx.Int64(4), epoch)
            comm.invalidate_l1()
            ktrace.mark("p2a_flags")
            e_ok = lane < fx.Int32(epr)
            e_lane = e_ok.select(lane, fx.Int32(0))
            base = (half * fx.Int32(epr) + e_lane) * fx.Int32(npes)
            total = fx.Int32(0)
            for s in range_constexpr(npes):
                lds_store(before_t, e_lane * fx.Int32(npes) + fx.Int32(s), total)
                total = total + load_at(AddrBuffer(counts), base + fx.Int32(s), cache_modifier=SC_BYPASS)
            total = e_ok.select(total, fx.Int32(0))
            tiles = (total + fx.Int32(BM - 1)) // fx.Int32(BM)
            incl = _wave_inclusive_scan_i32(tiles, lane)
            lds_store(cnt_t, lane, total)
            lds_store(incl_t, lane, e_ok.select(incl, fx.Int32(1 << 30)))
            if lane == fx.Int32(0):
                lds_store(word, fx.Int32(0), lane_value(incl, epr - 1))
        fx.barrier()
        num_tiles = uniform(lds_i32(word, fx.Int32(0)))
        ktrace.mark("p2_plan")

        def tile_rows(m_tile):
            """m-tile 属于哪个 expert、有几行；并把 64 行的路由和权重填进 LDS 的 row_info / row_w。"""
            # m-tile 的 expert = 前缀和 incl[e] <= m_tile 的 expert 个数（一个 lane 一个 expert，ballot 计数）
            below = rocdl.ballot(T.i64, lds_i32(incl_t, lane) <= m_tile)
            e = uniform(fx.Int32(fx.Int64(fx.math.ctpop(below))))
            e_count = uniform(lds_i32(cnt_t, e))
            e_tiles = (e_count + fx.Int32(BM - 1)) // fx.Int32(BM)
            first_row = (m_tile - (uniform(lds_i32(incl_t, e)) - e_tiles)) * fx.Int32(BM)
            rows = e_count - first_row
            rows = (rows < fx.Int32(BM)).select(rows, fx.Int32(BM))
            if tid < fx.Int32(BM):
                i = first_row + tid
                # expert e 的第 i 行来自哪个源 rank：before[e][s] <= i 的最后一个 s
                src = fx.Int32(0)
                start = fx.Int32(0)
                for s in range_constexpr(1, npes):
                    b = lds_i32(before_t, e * fx.Int32(npes) + fx.Int32(s))
                    past = i >= b
                    src = past.select(fx.Int32(s), src)
                    start = past.select(b, start)
                ok = tid < rows
                slot = ok.select(e * fx.Int32(CAP) + src * fx.Int32(mtpr) + i - start, fx.Int32(0))
                info = load_at(AddrBuffer(srcmap), slot)
                w = load_at(AddrBuffer(route_w), slot, fx.Float32)
                lds_store(row_info, tid, ok.select(info, fx.Int32(-1)))
                lds_store(row_w, tid, ok.select(w, fx.Float32(0.0)), T.f32)
            fx.barrier()
            return e

        def stage_a(ks, a_base, a_scale_base, k_bytes, a_row):
            """把 64 行 x 128 个 K 的 FP8（8 KB）和它们的 E8M0 搬进 LDS。a_row(r)：第 r 行在 a_base 里的行号和
            是否有效（a_base 每行 k_bytes 字节、a_scale_base 每行 k_bytes/32 字节）。每个线程搬 2 个 16 字节块；
            无效行填 0。基址对整个 wave 相同（放 SGPR），每个 lane 只是下标不同。"""
            for h in range_constexpr(2):
                chunk = tid + fx.Int32(h * THREADS)
                r = chunk >> fx.Int32(3)
                q = chunk & fx.Int32(7)
                row, ok = a_row(r)
                v = load_at(AddrBuffer(a_base), row * fx.Int32(k_bytes // 4) + ks * fx.Int32(32) + q * fx.Int32(4),
                    fx.Int32, 4)
                v = Vec.from_elements([ok.select(v[i], fx.Int32(0)) for i in range_constexpr(4)], fx.Int32)
                fx.ptr_store(v, lds_typed_ptr(tile, T.i32, align=16, byte_offset=chunk * fx.Int32(16)))
            if tid < fx.Int32(BM):
                row, ok = a_row(tid)
                s = load_at(AddrBuffer(a_scale_base), row * fx.Int32(k_bytes // 128) + ks)
                lds_store(a_scale, tid, ok.select(s, fx.Int32(0x7F7F7F7F)))

        def x_operand(ms):
            """MFMA 的激活操作数：A 暂存区第 ms*16 + l16 行，K 字节 [16g, +16) 和 [64+16g, +16)，以及它的 E8M0。"""
            r = fx.Int32(ms * 16) + l16
            lo = lds_vec(tile, r * fx.Int32(128) + g * fx.Int32(16), 4, fx.Int32)
            hi = lds_vec(tile, r * fx.Int32(128) + fx.Int32(64) + g * fx.Int32(16), 4, fx.Int32)
            x8 = Vec.from_elements([lo[i] for i in range_constexpr(4)] + [hi[i] for i in range_constexpr(4)], fx.Int32)
            xs = (lds_i32(a_scale, r) >> (g * fx.Int32(8))) & fx.Int32(0xFF)
            return x8, xs

        def w_operand(w_base, ws_base, row, row_bytes, ks):
            """MFMA 的权重操作数：权重第 row 行（每个 lane 自己的行）、第 ks 步的 K 字节 [16g, +16) 和它的 E8M0。"""
            w4 = load_at(AddrBuffer(w_base), row * fx.Int32(row_bytes // 4) + ks * fx.Int32(16) + g * fx.Int32(4),
                fx.Int32, 4)
            sw = load_at(AddrBuffer(ws_base), row * fx.Int32(row_bytes // 64) + ks)
            return w4, (sw >> (g * fx.Int32(8))) & fx.Int32(0xFF)

        def gemm(k_steps, w_rows, w_base, ws_base, row_bytes, a_base, a_scale_base, a_row):
            """一个单元的 K 循环：每步先把 A 的 64 行搬进 LDS，再让每个 wave 用自己的权重行做
            len(w_rows) x 4 个 16x16 MFMA。没有预取、没有双缓冲。acc[j][ms]：权重子块 j、行子块 ms。"""
            zero = Vec.filled(4, 0.0, fx.Float32)
            init = [zero for _ in range_constexpr(len(w_rows) * 4)]
            for ks_index, accs in range(fx.Int32(0), fx.Int32(k_steps), fx.Int32(1), init=init):
                ks = fx.Int32(ks_index)
                stage_a(ks, a_base, a_scale_base, k_steps * KSTEP, a_row)
                fx.barrier()
                ws = [w_operand(w_base, ws_base, r + l16, row_bytes, ks) for r in w_rows]
                new = list(accs)
                for ms in range_constexpr(4):
                    x8, xs = x_operand(ms)
                    for j in range_constexpr(len(w_rows)):
                        new[j * 4 + ms] = mfma_w4_x8(Vec(accs[j * 4 + ms]), ws[j][0], x8, ws[j][1], xs)
                fx.barrier()
                results = yield new
            return [Vec(a) for a in results]

        # =========================================================================================================
        # 3. GEMM1：单元 u = (m-tile, n-tile)，共 num_tiles * 18 个；CTA c 做 c, c+grid, c+2*grid, ...
        #    一个单元 = 64 行 x (128 列 gate + 128 列 up)，K = model_dim。wave w 负责 gate/up 各 32 列。
        #    结果 silu(gate) * up 先放 LDS，再按行每 32 列量化成 MXFP8 写到本地的 a2[m_tile*64 + 行]。
        # =========================================================================================================
        for u in range(cta, num_tiles * fx.Int32(N1), fx.Int32(grid)):
            ktrace.range_push("g1_unit")
            m_tile = uniform(u // fx.Int32(N1))
            n_tile = uniform(u - m_tile * fx.Int32(N1))
            e = tile_rows(m_tile)
            w_base = w1 + fx.Int64(e) * fx.Int64(2 * I * D // 2)
            ws_base = w1s + fx.Int64(e) * fx.Int64(2 * I * SC1)
            col0 = n_tile * fx.Int32(G1_COLS) + wave * fx.Int32(32)
            w_rows = [col0, col0 + fx.Int32(16), col0 + fx.Int32(I), col0 + fx.Int32(I + 16)]

            def a_row(r):
                # A 的第 r 行 = 收到的 token 行 tok_rows[源 rank * mtpr + token]
                info = lds_i32(row_info, r)
                ok = info >= fx.Int32(0)
                return ok.select(info & fx.Int32(0xFFFFFF), fx.Int32(0)), ok

            acc = gemm(K1, w_rows, w_base, ws_base, D // 2, tok_rows, tok_scales, a_row)
            # 尾声：silu(gate) * up → LDS tile[行][列]（f32）
            for s in range_constexpr(2):
                for ms in range_constexpr(4):
                    gate, up = acc[s * 4 + ms], acc[(2 + s) * 4 + ms]
                    act = Vec.from_elements(
                        [silu_clamped(fx.Float32(gate[i]), fx.Float32(up[i]), swiglu_limit) for i in range_constexpr(4)],
                        fx.Float32)
                    r = fx.Int32(ms * 16) + l16
                    c = wave * fx.Int32(32) + fx.Int32(s * 16) + g * fx.Int32(4)
                    lds_store(tile, r * fx.Int32(PITCH1) + c, act, T.f32)
            fx.barrier()
            # 线程 t 量化第 t/4 行的第 t%4 个 32 列块
            r = tid >> fx.Int32(2)
            blk = tid & fx.Int32(3)
            vals = []
            for q in range_constexpr(8):
                v = lds_vec(tile, (r * fx.Int32(PITCH1) + blk * fx.Int32(32) + fx.Int32(4 * q)) * fx.Int32(4), 4,
                    fx.Float32)
                vals += [v[i] for i in range_constexpr(4)]
            e8m0, words = mx_quant(vals)
            out_row = m_tile * fx.Int32(BM) + r
            col = n_tile * fx.Int32(G1_COLS) + blk * fx.Int32(32)
            store_at(Vec.from_elements(words[0:4], fx.Int32), AddrBuffer(a2), (out_row * fx.Int32(I) + col) // fx.Int32(4))
            store_at(Vec.from_elements(words[4:8], fx.Int32), AddrBuffer(a2),
                (out_row * fx.Int32(I) + col) // fx.Int32(4) + fx.Int32(4))
            store_at(e8m0.to(fx.Int8), AddrBuffer(a2s), out_row * fx.Int32(SC2) + n_tile * fx.Int32(4) + blk)
            fx.barrier()
            ktrace.range_pop()
        ktrace.mark("p3_g1_done")

        # GEMM1 → GEMM2：全网格 barrier（所有 CTA 的 GEMM1 输出都写完、对其它 XCD 可见）
        rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
        fx.barrier()
        if tid == fx.Int32(0):
            comm.fence_agent_release()
            comm.atomic_add_agent(state + fx.Int64(ST_G1_DONE * 4), fx.Int32(1))
            comm.spin_until_eq_i32(state + fx.Int64(ST_G1_DONE * 4), epoch * fx.Int32(grid))
            comm.fence_agent_acquire()
        fx.barrier()
        ktrace.mark("p4_plan_nv")

        # =========================================================================================================
        # 4. GEMM2：单元 v = (m-tile, n-tile)，共 num_tiles * 20 个；CTA c 做 c, c+grid, ...
        #    一个单元 = 64 行 x 256 列 hidden，K = inter_dim，A 是 a2 里这个 m-tile 的 64 行。wave w 负责 64 列。
        #    结果乘上路由权重，先放 LDS，再按行写回源 rank 的 comb_inp[token * topk + k]（BF16，跨 rank 写）。
        # =========================================================================================================
        for v in range(cta, num_tiles * fx.Int32(N2), fx.Int32(grid)):
            ktrace.range_push("g2_unit")
            ktrace.mark("g2_go")
            m_tile = uniform(v // fx.Int32(N2))
            n_tile = uniform(v - m_tile * fx.Int32(N2))
            e = tile_rows(m_tile)
            w_base = w2 + fx.Int64(e) * fx.Int64(D * I // 2)
            ws_base = w2s + fx.Int64(e) * fx.Int64(D * SC2)
            col0 = n_tile * fx.Int32(G2_COLS) + wave * fx.Int32(64)
            w_rows = [col0 + fx.Int32(16 * j) for j in range_constexpr(4)]

            def a_row2(r):
                # A 的第 r 行 = 本 m-tile 的 GEMM1 输出 a2[m_tile * 64 + r]（空行在 GEMM1 里已写成 0）
                return m_tile * fx.Int32(BM) + r, r >= fx.Int32(0)

            acc = gemm(K2, w_rows, w_base, ws_base, I // 2, a2, a2s, a_row2)
            # 尾声：乘路由权重 → LDS tile[行][列]
            for j in range_constexpr(4):
                for ms in range_constexpr(4):
                    r = fx.Int32(ms * 16) + l16
                    wr = lds_f32(row_w, r)
                    a = acc[j * 4 + ms]
                    val = Vec.from_elements([fx.Float32(a[i]) * wr for i in range_constexpr(4)], fx.Float32)
                    c = wave * fx.Int32(64) + fx.Int32(j * 16) + g * fx.Int32(4)
                    lds_store(tile, r * fx.Int32(PITCH2) + c, val, T.f32)
            fx.barrier()
            # 64 行 x 256 列 = 2048 段（每段 8 列 = 16 字节 BF16），每线程 8 段，按行连续写到源 rank
            for rr in range_constexpr(BM * G2_COLS // 8 // THREADS):
                chunk = fx.Int32(rr * THREADS) + tid
                r = chunk >> fx.Int32(5)
                q = chunk & fx.Int32(31)
                lo = lds_vec(tile, (r * fx.Int32(PITCH2) + q * fx.Int32(8)) * fx.Int32(4), 4, fx.Float32)
                hi = lds_vec(tile, (r * fx.Int32(PITCH2) + q * fx.Int32(8) + fx.Int32(4)) * fx.Int32(4), 4, fx.Float32)
                v8 = Vec.from_elements([lo[i] for i in range_constexpr(4)] + [hi[i] for i in range_constexpr(4)],
                    fx.Float32)
                bf_words = v8.to(fx.BFloat16).bitcast(fx.Int32)
                info = lds_i32(row_info, r)
                if info >= fx.Int32(0):
                    src_row = info & fx.Int32(0xFFFFFF)
                    src = src_row // fx.Int32(mtpr)
                    token = src_row - src * fx.Int32(mtpr)
                    k = info >> fx.Int32(24)
                    dst_row = fx.Int64(token * fx.Int32(topk) + k)
                    addr = comb_inp + delta_of(src) + (dst_row * fx.Int64(D) + fx.Int64(
                        n_tile * fx.Int32(G2_COLS) + q * fx.Int32(8))) * fx.Int64(2)
                    global_store_v4(addr, bf_words)
            fx.barrier()
            ktrace.range_pop()
        ktrace.mark("p5_g2_done")

        # =========================================================================================================
        # 5. combine：每个 CTA 等自己的跨 rank 写完成后领 ticket；拿到最后一张 ticket 的 CTA（这时本 rank 所有
        #    CTA 的写都完成了）给 8 个 rank 各写一个 combine 标志 = epoch，然后清本次用过的计数器、写回 epoch。
        #    最后 reducers 个领 ticket 的 CTA 当归约者：等 8 个 rank 的标志到齐，把每个 token 的 top-k 行加起来写到 out。
        # =========================================================================================================
        rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
        fx.barrier()
        ktrace.mark("c0_stores_drained")
        if tid == fx.Int32(0):
            old = fx.Int32(comm.atomic_add_agent(state + fx.Int64(ST_TICKET * 4), fx.Int32(1)))
            lds_store(word, fx.Int32(1), old - (epoch - fx.Int32(1)) * fx.Int32(grid))
        fx.barrier()
        ticket = uniform(lds_i32(word, fx.Int32(1)))
        ktrace.mark("c1_ticket", ticket)
        if ticket == fx.Int32(grid - 1):
            if tid < fx.Int32(npes):
                comm.fence_system_acquire()
                comm.fence_system_release()
                comm.store_i32_system(comb_flag + delta_of(tid), rank, epoch)
            # 本 rank 所有 CTA 都已读过 plan 和 epoch：清这一半的 expert 计数器和本地 place 计数器，写回 epoch
            for i in range_constexpr((epr * npes + THREADS - 1) // THREADS):
                idx = tid + fx.Int32(i * THREADS)
                if idx < fx.Int32(epr * npes):
                    store_at(fx.Int32(0), AddrBuffer(counts), half * fx.Int32(epr * npes) + idx,
                        cache_modifier=SC_BYPASS)
            for i in range_constexpr((E + THREADS - 1) // THREADS):
                idx = tid + fx.Int32(i * THREADS)
                if idx < fx.Int32(E):
                    store_at(fx.Int32(0), AddrBuffer(send_cnt), idx, cache_modifier=SC_BYPASS)
            if tid == fx.Int32(0):
                store_at(epoch, AddrBuffer(state), fx.Int32(ST_EPOCH), cache_modifier=SC_BYPASS)
        # 按 ticket 顺序的最后 reducers 个 CTA 当归约者（和原 kernel 这次测量时一样是 256 个）
        first_reducer = fx.Int32(grid - reducers)
        if ticket >= first_reducer:
            if tid < fx.Int32(npes):
                comm.spin_until_eq_i32(comb_flag + fx.Int64(tid) * fx.Int64(4), epoch)
                comm.invalidate_l1()
            fx.barrier()
            ktrace.mark("c2_flags")
            chunks = ROW_I32 // 256  # 一行分 10 段，每段 256 个 i32（512 个 BF16），一个 wave 一段
            items = cur_tok * fx.Int32(chunks)
            worker = (ticket - first_reducer) * fx.Int32(WAVES) + wave
            for item in range(worker, items, fx.Int32(reducers * WAVES)):
                tok = item // fx.Int32(chunks)
                col = (item - tok * fx.Int32(chunks)) * fx.Int32(256) + lane * fx.Int32(4)
                acc8 = Vec.filled(8, 0.0, fx.Float32)
                for k in range_constexpr(topk):
                    eid = load_at(AddrBuffer(ids), tok * fx.Int32(topk) + fx.Int32(k))
                    ok = (eid >= fx.Int32(0)) & (eid < fx.Int32(E))
                    words = load_at(AddrBuffer(comb_inp),
                        (tok * fx.Int32(topk) + fx.Int32(k)) * fx.Int32(ROW_I32) + col, fx.Int32, 4)
                    words = Vec.from_elements([ok.select(words[i], fx.Int32(0)) for i in range_constexpr(4)], fx.Int32)
                    acc8 = acc8 + words.bitcast(fx.BFloat16).to(fx.Float32)
                store_at(acc8.to(fx.BFloat16).bitcast(fx.Int32), AddrBuffer(out), tok * fx.Int32(ROW_I32) + col)
            if const_expr(ktrace.tracing_enabled()):
                rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                ktrace.mark("c3_reduced")
        if const_expr(ktrace.tracing_enabled()):
            ktrace.mark("p9_end")

    value_attrs = {
        "rocdl.waves_per_eu": 2,
        "rocdl.flat_work_group_size": f"{THREADS},{THREADS}",
    }

    # fmt: off
    @flyc.jit
    def launch(
        x: fx.Int64, ids: fx.Int64, wts: fx.Int64, cur_tok: fx.Int32, rank: fx.Int32,
        w1: fx.Int64, w1s: fx.Int64, w2: fx.Int64, w2s: fx.Int64,
        tok_rows: fx.Int64, tok_scales: fx.Int64, srcmap: fx.Int64, route_w: fx.Int64, counts: fx.Int64,
        disp_flag: fx.Int64, comb_inp: fx.Int64, comb_flag: fx.Int64,
        state: fx.Int64, send_cnt: fx.Int64, a2: fx.Int64, a2s: fx.Int64, out: fx.Int64, peer_delta: fx.Int64,
        stream: fx.Stream,
    ):
        kernel(x, ids, wts, cur_tok, rank, w1, w1s, w2, w2s, tok_rows, tok_scales, srcmap, route_w, counts,
            disp_flag, comb_inp, comb_flag, state, send_cnt, a2, a2s, out, peer_delta,
            value_attrs=value_attrs).launch(grid=(grid, 1, 1), block=(THREADS, 1, 1), stream=stream)
    # fmt: on

    return launch


# ---------------------------------------------------------------------------------------------------------------
# host 封装
# ---------------------------------------------------------------------------------------------------------------


class NaiveMegaMoE:
    """一个 rank 上的 naive MegaMoE。构造是集合操作（每个 rank 按相同顺序分配对称张量）。"""

    def __init__(self, *, rank, world_size, model_dim, inter_dim, experts, topk, mtpr=256, swiglu_limit=10.0,
                 producers=224, reducers=256, device=None):
        self.rank, self.npes = rank, world_size
        self.model_dim, self.inter_dim, self.topk, self.mtpr = model_dim, inter_dim, topk, mtpr
        self.experts, self.epr = experts, experts // world_size
        self.swiglu_limit, self.producers = swiglu_limit, producers
        self.reducers = min(reducers, 2 * torch.cuda.get_device_properties(device or 0).multi_processor_count)
        self.device = device or torch.device("cuda", torch.cuda.current_device())
        num_cu = torch.cuda.get_device_properties(self.device).multi_processor_count
        self.grid = 2 * num_cu  # 每个 CU 两个 CTA，全部同时驻留
        D, I, npes, epr = model_dim, inter_dim, world_size, self.epr
        rows = npes * mtpr
        self.max_tiles = (rows * min(topk, epr) + BM - 1) // BM + epr

        def sym(shape, dtype):
            t = mori_shmem_create_tensor(shape, dtype)
            t.zero_()
            return t

        # 对称堆（每个 rank 相同顺序、相同偏移）：别的 rank 往这里写
        self.tok_rows = sym((rows, D), torch.uint8)  # 收到的 token 行（FP8），行号 = 源 rank * mtpr + token
        self.tok_scales = sym((rows, D // 32), torch.uint8)
        self.srcmap = sym((epr, rows), torch.int32)  # 槽位 → (源 rank * mtpr + token) | k << 24
        self.route_w = sym((epr, rows), torch.float32)  # 槽位 → top-k 权重
        self.counts = sym((2, epr, npes), torch.int32)  # [half][本地 expert][源 rank] 的行数
        self.disp_flag = sym((npes,), torch.int32)  # [源 rank]：dispatch 完成的 epoch
        self.comb_inp = sym((mtpr * topk, D), torch.bfloat16)  # GEMM2 结果写回这里：行 = token * topk + k
        self.comb_flag = sym((npes,), torch.int32)  # [源 rank]：GEMM2 写回完成的 epoch
        ms.shmem_barrier_all()
        base = self.tok_rows.data_ptr()
        delta = [ms.shmem_ptr_p2p(base, rank, p) - base for p in range(npes)]
        for t in (self.tok_scales, self.srcmap, self.route_w, self.counts, self.disp_flag, self.comb_inp,
                  self.comb_flag):
            for p in range(npes):
                assert ms.shmem_ptr_p2p(t.data_ptr(), rank, p) - t.data_ptr() == delta[p], "对称堆偏移不一致"
        self.peer_delta = torch.tensor(delta, dtype=torch.int64, device=self.device)
        # 本地
        self.state = torch.zeros(STATE_WORDS, dtype=torch.int32, device=self.device)
        self.send_cnt = torch.zeros(npes * epr, dtype=torch.int32, device=self.device)
        self.a2 = torch.zeros((self.max_tiles * BM, I), dtype=torch.uint8, device=self.device)
        self.a2s = torch.zeros((self.max_tiles * BM, I // 32), dtype=torch.uint8, device=self.device)
        self.out = torch.zeros((mtpr, D), dtype=torch.bfloat16, device=self.device)
        self.launcher = build_kernel(npes=npes, epr=epr, topk=topk, model_dim=D, inter_dim=I, mtpr=mtpr,
            grid=self.grid, producers=producers, reducers=self.reducers, swiglu_limit=float(swiglu_limit))
        self.weights = None

    def bind_weights(self, w1, w1_scale, w2, w2_scale):
        """未 shuffle 的 MXFP4 权重：w1 [epr, 2*inter, model_dim/2]，w2 [epr, model_dim, inter/2]，scale 为 E8M0 字节。"""
        self.weights = tuple(t.contiguous() for t in (w1, w1_scale, w2, w2_scale))

    def __call__(self, x, wts, ids):
        n = x.shape[0]
        assert 0 < n <= self.mtpr and x.dtype == torch.bfloat16 and ids.dtype == torch.int32
        assert wts.dtype == torch.float32 and self.weights is not None
        x, wts, ids = x.contiguous(), wts.contiguous(), ids.contiguous()
        stream = fx.Stream(torch.cuda.current_stream().cuda_stream)
        p = lambda t: fx.Int64(t.data_ptr())  # noqa: E731
        w1, w1s, w2, w2s = self.weights
        _run_compiled(self.launcher, p(x), p(ids), p(wts), fx.Int32(n), fx.Int32(self.rank),
            p(w1), p(w1s), p(w2), p(w2s), p(self.tok_rows), p(self.tok_scales), p(self.srcmap), p(self.route_w),
            p(self.counts), p(self.disp_flag), p(self.comb_inp), p(self.comb_flag), p(self.state),
            p(self.send_cnt), p(self.a2), p(self.a2s), p(self.out), p(self.peer_delta), stream)
        return self.out[:n]
