# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Dense BSHD flash attention forward on gfx942 and gfx950.

A workgroup covers one query tile of one (batch, head). S^T = K Q^T
and O^T = V^T P^T keep each query row in the same lanes for both MFMAs
and the online softmax. K and V use separate LDS tiles.
Only key tiles crossing a mask or sequence boundary need masking.
"""

import functools
import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import const_expr, gpu, ptrtoint, range_constexpr, rocdl
from flydsl.expr.typing import Vector as Vec

from aiter.aot.flydsl.aot_launch import aot_factory
from aiter.jit.utils.chip_info import get_lds_capacity_bytes

from .fmha_dense.fmha_dense_config import PIPELINES, WAVE
from .tensor_shim import torch_to_fx_dtype

LOG2E = math.log2(math.e)
LN2 = math.log(2.0)


@aot_factory("fmha_dense_fwd")
@functools.lru_cache(maxsize=256)
def build_dense_fwd(
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    value_dim: int,
    flat: bool,
    wide: bool,
    dtype: torch.dtype,
    softmax_scale: float,
    window: bool,
    right_bounded: bool,
    sink_tokens: bool,
    has_sink: bool,
    bias_dtype: torch.dtype | None,
    vector_bias: bool,
    aligned_loads: bool,
    alibi: bool,
    vertical: bool,
    cuq_dtype: torch.dtype | None,
    cuk_dtype: torch.dtype | None,
    has_lse: bool,
    block_m: int,
    block_n: int,
    waves: int,
    aligned: bool,
    dropout_p: float,
    store_rand: bool,
    device: torch.device,  # Keep the JitFunction's own HIP module cache per device.
    per_head_scales: tuple[bool, bool, bool] | None = None,
    fp32_output: bool = False,
    signed_scores: bool = False,
    arch: str = "gfx950",
    wide_k_load: bool = False,
    relaxed_max: bool = False,
    register_steps: tuple[int, int] | None = None,
):
    Stride = fx.Int64 if wide else fx.Int32
    D, DV = head_dim, value_dim
    GROUP = num_heads // num_kv_heads
    elem = torch_to_fx_dtype(dtype)
    Pipeline, bf16_lane, fp8_lane, PROB_SHIFT = PIPELINES[arch]
    fp8 = dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz)
    fp32 = dtype == torch.float32
    # Preserve the dense path's higher precision for per-head scales and
    # FP32 output. Keep V in E4M3 in LDS and widen only the PV fragments.
    wide_pv = fp8 and (fp32_output or any(per_head_scales or ()))
    fp8_pv = fp8 and not wide_pv
    LDS_VEC = 128 // elem.width
    K_VEC, VEC = Pipeline.load_widths(elem, aligned_loads, wide_k_load)
    out_elem = fx.Float32 if fp32_output else fx.BFloat16 if fp8 else elem
    padded_q, padded_k = cuq_dtype is not None, cuk_dtype is not None
    q_index = fx.Int32 if cuq_dtype == torch.int32 else fx.Int64
    k_index = fx.Int32 if cuk_dtype == torch.int32 else fx.Int64
    has_bias = bias_dtype is not None
    bias_type = torch_to_fx_dtype(bias_dtype) if has_bias else fx.Float32
    BLOCK_M, BLOCK_N = block_m, block_n
    THREADS = waves * WAVE
    M = BLOCK_M // waves
    LANE_K = fp8_lane if fp8 else 1 if fp32 else bf16_lane
    KD = WAVE * LANE_K // M
    PV_LANE_K = bf16_lane if wide_pv else LANE_K
    PV_KD = WAVE * PV_LANE_K // M
    if fp8:
        assert D % 64 == 0 and DV % 32 == 0
        assert not (has_sink or dropout_p or has_bias or alibi)
    GROUPS = WAVE // M
    ACC = M * M // WAVE
    # CDNA3 consumes 16 or 32 FP8 columns per MFMA, CDNA4 64 or 128.
    # For a 16-bit tail, zero any missing columns of Q.
    if fp8:
        QK_STEPS = [(o, KD) for o in range(0, D, KD)]
    else:
        QK_STEPS = [(o, KD) for o in range(0, D - D % KD, KD)]
        QK_STEPS += [(o, 16) for o in range(D - D % KD, D, 16)]
    D_OFFS = list(range(0, DV - M + 1, M)) + ([DV - M] if DV % M else [])
    D_TILES = len(D_OFFS)
    N_BLK = BLOCK_N // M
    PV_STEPS = BLOCK_N // PV_KD
    RED_SHIFTS = [s for s in (16, 32) if s >= M]
    # Additive terms are already scaled and must be included in the max.
    # A runtime Q/K descale product need not be positive.
    FOLD = (
        not fp8
        and softmax_scale > 0
        and not has_bias
        and not alibi
        and per_head_scales is None
    )
    SCALE_LOG2E = softmax_scale * LOG2E
    MASK = window or right_bounded or padded_k or not aligned
    # Interleave batches at each query position so a later batch does not
    # restart the causal schedule at its most expensive tile.
    bf16_n128 = (
        dtype == torch.bfloat16
        and BLOCK_N == 128
        and (
            (D in (64, 128) and DV == 64)
            or (D in (128, 192) and DV == 128 and BLOCK_M == 64)
        )
        and per_head_scales is None
        and (vertical or not right_bounded)
        and not (
            window or padded_q or padded_k or has_sink or has_bias or alibi or dropout_p
        )
    )

    # Each DMA writes one contiguous chunk per lane. Allocate
    # space for any lanes past the last complete row. K and V can have
    # different pitches and therefore different XOR swizzles.
    def layout(dim, key):
        vec = K_VEC if key else VEC
        chunks = dim // vec
        loads = (BLOCK_N * chunks + THREADS - 1) // THREADS
        lds_chunks = dim // LDS_VEC
        swz = min(lds_chunks & -lds_chunks, 16)
        shift = max(0, swz.bit_length() - 2)
        if bf16_n128 and M == 32:
            # D64 has eight 16-byte chunks per row, D128 has sixteen.
            # V is read transposed and uses a different row grouping.
            if key:
                shift = 1 if D == 64 else 0
            else:
                shift = 0 if D == 128 and BLOCK_M == 256 else 2
        return chunks, loads, swz, shift

    KL, VL = layout(D, True), layout(DV, False)
    if register_steps:
        assert aligned and aligned_loads and M == 32
        assert not (wide_pv or dropout_p or window or padded_q or padded_k)
        assert KD == PV_KD == LDS_VEC
    K_SIZE, V_SIZE = Pipeline.lds_sizes(
        register_steps,
        D,
        DV,
        BLOCK_N,
        KD,
        KL[1] * THREADS * K_VEC,
        VL[1] * THREADS * VEC,
    )
    assert BLOCK_N % KD == 0 and min(D, DV) >= M and M in (16, 32)
    assert BLOCK_N % (GROUPS * 16) == 0
    assert (K_SIZE + V_SIZE) * (elem.width // 8) <= get_lds_capacity_bytes(arch)

    def swz(row, layout):
        if bf16_n128 and M == 32:
            return (row >> layout[3]) & (layout[2] - 1)
        if fp8_pv and layout[2] in (4, 8):
            # XOR the 16-byte chunks across groups of eight rows for
            # D64/D192 and pairs of rows for transposed V128 reads.
            return (row >> (3 if layout[2] == 4 else 1)) & (layout[2] - 1)
        row = row % layout[2]
        shift = layout[3]
        return ((row << 1) | (row >> shift)) & (layout[2] - 1)

    @fx.struct
    class SharedStorage:
        k: fx.Array[elem, K_SIZE, 16]
        v: fx.Array[elem, V_SIZE, 16]

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def dense_fwd_kernel(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        O: fx.Pointer,
        Lse: fx.Pointer,
        Seed: fx.Pointer,
        Rand: fx.Pointer,
        CuQ: fx.Pointer,
        CuK: fx.Pointer,
        Sink: fx.Pointer,
        Bias: fx.Pointer,
        Slopes: fx.Pointer,
        QScale: fx.Pointer,
        KScale: fx.Pointer,
        VScale: fx.Pointer,
        bias_b: fx.Int64,
        bias_h: fx.Int64,
        bias_q: fx.Int64,
        bias_k: fx.Int64,
        left: fx.Int32,
        right: fx.Int32,
        n_sink: fx.Int32,
        sq: fx.Int32,
        sk: fx.Int32,
        q_s_batch: Stride,
        k_s_batch: Stride,
        v_s_batch: Stride,
        q_s_tok: Stride,
        q_s_head: Stride,
        k_s_tok: Stride,
        k_s_head: Stride,
        v_s_tok: Stride,
        v_s_head: Stride,
        num_q_tiles: fx.Int32,
    ):
        def gptr(base, off, ty, align):
            pt = fx.PointerType.get(
                ty.ir_type, address_space=fx.AddressSpace.Global, alignment=align
            )
            return fx.inttoptr(pt, base + fx.Int64(off) * fx.Int64(ty.width // 8))

        def gload(base, off, n, ty=elem, aligned_ptr=True):
            view = fx.make_view(
                gptr(base, off, ty, (n if aligned_ptr else 1) * ty.width // 8),
                fx.make_layout(n, 1),
            )
            return Vec(view.load())

        def gstore(base, off, vec, ty=elem):
            n = vec.numel
            view = fx.make_view(
                gptr(base, off, ty, n * ty.width // 8), fx.make_layout(n, 1)
            )
            view.store(vec)

        def imin(a, b):
            return fx.Int32((a < b).select(a, b))

        def imax(a, b):
            return fx.Int32((a > b).select(a, b))

        q_base = fx.Int64(ptrtoint(Q))
        k_base = fx.Int64(ptrtoint(K))
        v_base = fx.Int64(ptrtoint(V))
        o_base = fx.Int64(ptrtoint(O))
        lse_base = fx.Int64(ptrtoint(Lse))
        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        k_lds = lds.k.ptr
        v_lds = lds.v.ptr

        def lds_load(base, off, n):
            return Vec(fx.make_view(base + fx.Int32(off), fx.make_layout(n, 1)).load())

        pipe = Pipeline(
            elem, M, D, DV, BLOCK_N, THREADS, aligned_loads, wide_k_load, register_steps
        )
        c_frag = fx.make_rmem_tensor(ACC, fx.Float32)
        mfma = {
            k: pipe.make_mfma(k, c_frag)
            for k in sorted({KD} | {w for _, w in QK_STEPS})
        }
        pv_mfma = pipe.make_mfma(PV_KD, c_frag, True) if wide_pv else mfma[KD]

        tid = fx.Int32(gpu.thread_idx.x)
        # Issue the heaviest causal tiles first. Adjacent K/V heads
        # are distributed across XCDs, grouped queries reuse their L2.
        pos = fx.Int32(gpu.block_idx.x)
        if const_expr(flat):
            tile_pos = (pos // num_heads) % num_q_tiles
            batch = (pos // num_heads) // num_q_tiles
            pos = pos % num_heads
        elif const_expr(fp8_pv or bf16_n128):
            # Schedule each query tile across all batches before moving
            # to the next tile, keeping the longest causal blocks first.
            tile_pos = fx.Int32(gpu.block_idx.z)
            batch = fx.Int32(gpu.block_idx.y)
        else:
            tile_pos = fx.Int32(gpu.block_idx.y)
            batch = fx.Int32(gpu.block_idx.z)
        head = (pos % num_kv_heads) * GROUP + pos // num_kv_heads
        q_tile = num_q_tiles - 1 - tile_pos
        if const_expr(
            vertical
            and not padded_q
            and (D == 128 or (D == 192 and not fp8_pv))
            and not (bf16_n128 and BLOCK_M == 256)
        ):
            # Pair expensive causal tiles with short ones in the second
            # half of the grid. This permutation also covers odd tile counts.
            half = num_q_tiles // 2
            q_tile = fx.Int32((tile_pos < half).select(q_tile, tile_pos - half))
        kv_head = head // GROUP
        wave = tid // WAVE
        lane = tid % WAVE
        lm = lane % M
        h = lane // M
        pipe.set_lane(lane, lm, h)
        q0 = q_tile * BLOCK_M
        q_row = q0 + wave * M + lm

        def length(ptr, maximum, index_type):
            base = fx.Int64(ptrtoint(ptr))
            a = gload(base, batch, 1, index_type)[0]
            b = gload(base, batch + 1, 1, index_type)[0]
            return imax(fx.Int32(0), imin(fx.Int32(b - a), maximum))

        # Batch mode retains physical BSHD strides. Cumulative lengths
        # only bound rows within this batch item.
        q_len, k_len = sq, sk
        if const_expr(padded_q):
            q_len = length(CuQ, sq, q_index)
        if const_expr(padded_k):
            k_len = length(CuK, sk, k_index)
        q_ok = q_row < q_len
        bh = fx.Int64(batch) * num_heads + fx.Int64(head)
        row = bh * fx.Int64(sq) + fx.Int64(q_row)

        def acc_row(i):
            return (i // 4) * 4 * GROUPS + i % 4

        def offset(s_batch, s_head, hd):
            return fx.Int64(batch) * fx.Int64(s_batch) + fx.Int64(hd) * fx.Int64(s_head)

        q_off = offset(q_s_batch, q_s_head, head) + fx.Int64(
            imin(q_row, sq - 1)
        ) * fx.Int64(q_s_tok)
        k_head = offset(k_s_batch, k_s_head, kv_head)
        v_head = offset(v_s_batch, v_s_head, kv_head)

        q_frag = []
        for ks in range_constexpr(len(QK_STEPS)):
            o, w = QK_STEPS[ks]
            n = M * w // WAVE
            off = q_off + fx.Int64(pipe.column(o, n))
            frag = pipe.load_q(gload, q_base, off, n)
            if const_expr(o + w > D):
                frag = (h * n < D - o).select(frag, Vec.filled(n, 0.0, elem))
            q_frag.append(frag)

        # The first and last rows bound the union and intersection of
        # the windows in this block. Only the intersection runs unmasked.
        center = q_row + k_len - q_len
        first = q0 + k_len - q_len
        last = imin(q0 + BLOCK_M, q_len) - 1 + k_len - q_len
        zero = fx.Int32(0)
        lo, full_lo = zero, zero
        hi, full_hi = k_len, k_len
        end = k_len
        if const_expr(vertical and not padded_q):
            # A causal row ends at the diagonal. No right-window add or
            # second key-length check is needed on its boundary tiles.
            end = center + 1
            hi = imax(zero, last + 1)
            full_hi = imax(zero, first + 1)
        elif const_expr(right_bounded):
            end = imin(k_len, center + right + 1)
            hi = imax(zero, imin(k_len, last + right + 1))
            full_hi = imax(zero, imin(k_len, first + right + 1))
        if const_expr(window):
            if const_expr(not sink_tokens):
                lo = imax(zero, first - left)
            full_lo = imax(zero, last - left)
        # Fully padded query blocks only run the epilogue. This writes
        # zero and -inf without separate output initialization kernels.
        if const_expr(padded_q):
            hi = fx.Int32((q0 < q_len).select(hi, zero))
            full_hi = fx.Int32((q0 < q_len).select(full_hi, zero))
        tile_hi = (hi + BLOCK_N - 1) // BLOCK_N
        tile_lo = imin(lo // BLOCK_N, tile_hi)
        full_start = imin((full_lo + BLOCK_N - 1) // BLOCK_N, tile_hi)
        full_end = imax(full_start, full_hi // BLOCK_N)
        n_full = full_end - full_start
        n_tiles = tile_hi - tile_lo

        def tile_at(t):
            if const_expr(window):
                # Visit whole tiles first, then left and right fringes.
                j = t - n_full
                edge = (j < full_start - tile_lo).select(tile_lo + j, tile_lo + t)
                return fx.Int32((t < n_full).select(full_start + t, edge))
            return t

        def lds_col(r, col, is_key):
            layout = KL if is_key else VL
            return ((col // LDS_VEC) ^ swz(r, layout)) * LDS_VEC + col % LDS_VEC

        pipe.bind_kv(
            tid,
            wave,
            (k_base, k_head, k_lds),
            (v_base, v_head, v_lds),
            num_kv_heads,
            gload,
            lds_load,
            lds_col,
        )

        def issue(buf, base, hd, stride, kv0, is_key):
            layout = KL if is_key else VL
            chunks, loads, _, _ = layout
            vec = K_VEC if is_key else VEC
            use_dma = pipe.dma_k if is_key else pipe.dma_v
            for i in range_constexpr(loads):
                c = tid + i * THREADS
                r, col = pipe.load_coords(c, chunks, vec, is_key)
                key = kv0 + r
                if const_expr(
                    padded_k or not aligned or BLOCK_N * chunks % THREADS != 0
                ):
                    key = imin(key, imax(zero, k_len - 1))
                off = hd + fx.Int64(key) * fx.Int64(stride) + fx.Int64(col)
                src = fx.make_view(
                    gptr(base, off, elem, 16 if aligned_loads else elem.width // 8),
                    fx.make_layout(vec, 1),
                )
                pipe.copy_to_lds(src, buf, i, vec, use_dma)
            if const_expr(use_dma):
                rocdl.asyncmark()

        def read_v(dt, c):
            if const_expr(fp32):
                # FP32 MFMA consumes one key per lane, in score-register order.
                r = (c // ACC) * M + h * 4 + acc_row(c % ACC)
                return lds_load(v_lds, r * DV + lds_col(r, lm + D_OFFS[dt], False), 1)
            v_frag = pipe.read_v(D_OFFS[dt], c, PV_LANE_K, acc_row)
            if const_expr(wide_pv):
                return v_frag.to(fx.Float32).to(fx.BFloat16)
            return v_frag

        neg_inf = fx.Float32(float("-inf"))
        f_zero = fx.Float32(0.0)
        zero_acc = Vec.filled(ACC, 0.0, fx.Float32)
        pipe.bind_qk(q_frag, zero_acc, mfma, QK_STEPS)
        c_scale = fx.Float32(SCALE_LOG2E)
        if const_expr(per_head_scales is not None):
            # GQA shares all three descales within each KV group. Apply V's
            # scale once after the reduction, keeping the accumulator in fp32.
            def descale(ptr, by_head):
                idx = fx.Int64(0)
                if const_expr(by_head):
                    idx = fx.Int64(batch) * num_kv_heads + fx.Int64(kv_head)
                return gload(fx.Int64(ptrtoint(ptr)), idx, 1, fx.Float32)[0]

            c_scale = (
                c_scale
                * descale(QScale, per_head_scales[0])
                * descale(KScale, per_head_scales[1])
            )
            v_scale = descale(VScale, per_head_scales[2])
        width = fx.Int32(WAVE)

        def row_reduce(x, op):
            for sh in RED_SHIFTS:
                x = op(x, x.shuffle_xor(fx.Int32(sh), width))
            return x

        if const_expr(dropout_p > 0):
            seed = gload(fx.Int64(ptrtoint(Seed)), 0, 1, fx.Int64)[0]
            offset_rng = gload(fx.Int64(ptrtoint(Seed)), 1, 1, fx.Int64)[0]
            rand_base = fx.Int64(ptrtoint(Rand))

        def dropout(p, tile):
            # One Philox draw supplies 16 uint8 values. Each (row, tile,
            # lane group, draw) has its own counter. CK keeps bytes <=
            # floor(255*(1-p)). Only PV sees the mask, never the LSE.
            draws = BLOCK_N // GROUPS // 16
            ctr = (
                (row * fx.Int64((sk + BLOCK_N - 1) // BLOCK_N) + fx.Int64(tile))
                * GROUPS
                + fx.Int64(h)
            ) * draws
            keep = math.floor(255 * (1 - dropout_p))
            result = []
            for draw in range_constexpr(draws):
                words = fx.random.randint4x(seed, offset_rng + ctr + draw)
                for j in range_constexpr(16):
                    f = draw * 16 + j
                    byte = fx.Int32(
                        (words[j // 4] >> fx.Uint32(8 * (j % 4))) & fx.Uint32(255)
                    )
                    if const_expr(store_rand):
                        key = tile * BLOCK_N + (f // ACC) * M + h * 4 + acc_row(f % ACC)
                        if q_ok & (key < sk):
                            idx = row * fx.Int64(sk) + fx.Int64(key)
                            if const_expr(signed_scores):
                                score = (byte <= keep).select(p[f], f_zero - p[f])
                                gstore(
                                    rand_base,
                                    idx,
                                    Vec.from_elements([score], fx.Float32),
                                    fx.Float32,
                                )
                            else:
                                gstore(
                                    rand_base,
                                    idx,
                                    Vec.from_elements([fx.Uint8(byte)], fx.Uint8),
                                    fx.Uint8,
                                )
                    result.append(fx.Float32((byte <= keep).select(p[f], f_zero)))
            return result

        if const_expr(has_bias):
            bias_base = fx.Int64(ptrtoint(Bias))
            bias_row = (
                fx.Int64(batch) * bias_b
                + fx.Int64(head) * bias_h
                + fx.Int64(imin(q_row, sq - 1)) * bias_q
            )
        if const_expr(alibi):
            slope = fx.Float32(gload(fx.Int64(ptrtoint(Slopes)), bh, 1, fx.Float32)[0])

        def issue_k(start):
            issue(k_lds, k_base, k_head, k_s_tok, start, is_key=True)

        def issue_v(start):
            issue(v_lds, v_base, v_head, v_s_tok, start, is_key=False)

        if const_expr(window or padded_q or padded_k):
            # These paths never use register prefetch. Keep the Python
            # pipeline object out of the runtime branch's SSA values.
            if n_tiles > 0:
                issue_k(tile_at(zero) * BLOCK_N)
        else:
            pipe.prefetch_k(tile_at(zero) * BLOCK_N, issue_k)

        maximum = pipe.maximum

        def process_tile(state, t, with_mask):
            m_old = fx.Float32(state[0])
            l_old = fx.Float32(state[1])
            o_acc = [Vec(state[2 + i]) for i in range_constexpr(D_TILES)]
            tile = tile_at(fx.Int32(t))
            kv0 = tile * BLOCK_N

            score_at, v_regs = pipe.begin_qk(kv0, issue_v)
            x = []
            for b in range_constexpr(N_BLK):
                s = score_at(b)
                for i in range_constexpr(ACC):
                    score = s[i]
                    if const_expr(not FOLD):
                        score = score * c_scale
                    key = kv0 + h * 4 + b * M + acc_row(i)
                    if const_expr(has_bias):
                        # The MFMA places four consecutive keys in each
                        # accumulator group. Fetch one vector per group.
                        if const_expr(vector_bias):
                            if const_expr(i % 4 == 0):
                                k4 = key
                                if const_expr(not aligned):
                                    k4 = imin(key, sk - 4)
                                bias_vec = gload(
                                    bias_base, bias_row + fx.Int64(k4), 4, bias_type
                                )
                            bias_value = bias_vec[i % 4]
                        else:
                            idx = bias_row + fx.Int64(imin(key, sk - 1)) * bias_k
                            bias_value = gload(bias_base, idx, 1, bias_type)[0]
                        score = fx.math.fma(
                            fx.Float32(bias_value), fx.Float32(LOG2E), score
                        )
                    if const_expr(alibi):
                        dist = (
                            key
                            if vertical
                            else fx.Int32(0) - imax(center - key, key - center)
                        )
                        score = score + slope * fx.Float32(dist) * fx.Float32(LOG2E)
                    if const_expr(with_mask):
                        vis = key < end
                        if const_expr(window):
                            inside = key >= center - left
                            if const_expr(sink_tokens):
                                inside = inside | (
                                    (key < n_sink)
                                    & (q_row < k_len)
                                    & (left + 1 < k_len)
                                )
                            vis = vis & inside
                        score = vis.select(score, neg_inf)
                    x.append(fx.Float32(score))

            pipe.finish_qk()
            # On the last tile, repeat K(t) to keep the prefetch in bounds.
            next_key = tile_at(imin(fx.Int32(t) + 1, n_tiles - 1)) * BLOCK_N
            k_regs = pipe.begin_pv(v_regs, next_key, issue_k)

            row_max = x[0]
            for i in range_constexpr(len(x) - 1):
                row_max = maximum(row_max, x[i + 1])
            row_max = row_reduce(row_max, maximum)
            if const_expr(FOLD):
                row_max = row_max * c_scale
            m_new = maximum(m_old, row_max)
            m_new, update = pipe.rebase_max(m_old, m_new, relaxed_max)
            m_use = fx.Float32((m_new == neg_inf).select(f_zero, m_new))
            alpha = fx.Float32(fx.exp2(m_old - m_use, fastmath="afn"))
            if const_expr(fp8_pv):
                # Scale both sums to preserve small FP8 probabilities.
                shift = fx.Float32(PROB_SHIFT) - m_use
                e = [xi + shift for xi in x]
            elif const_expr(FOLD):
                e = [fx.math.fma(xi, c_scale, f_zero - m_use) for xi in x]
            else:
                e = [xi - m_use for xi in x]
            p = [fx.Float32(fx.exp2(ei, fastmath="afn")) for ei in e]
            if const_expr(
                update is not None or fp8_pv or (bf16_n128 and (vertical or M == 32))
            ):
                # Reduce this tile independently of the running denominator.
                tile_sum = Vec.from_elements(p, fx.Float32).reduce(
                    "add", init_val=f_zero, fastmath="reassoc"
                )
                l_new = fx.math.fma(l_old, alpha, fx.Float32(tile_sum))
            else:
                l_new = l_old * alpha
                for pi in p:
                    l_new = l_new + pi
            alpha_acc = Vec.from_elements([alpha], fx.Float32).broadcast_to(ACC)
            if const_expr(update is not None):
                if update:
                    o_acc = [o * alpha_acc for o in o_acc]
            else:
                o_acc = [o * alpha_acc for o in o_acc]
            if const_expr(dropout_p > 0):
                p = dropout(p, tile)
            if const_expr(fp32):
                p_b = [
                    Vec.from_elements([p[c]], fx.Float32)
                    for c in range_constexpr(PV_STEPS)
                ]
            else:
                p_b = [
                    Vec.from_elements(
                        p[c * PV_LANE_K : (c + 1) * PV_LANE_K], fx.Float32
                    ).to(fx.BFloat16 if wide_pv else elem)
                    for c in range_constexpr(PV_STEPS)
                ]

            o_acc = pipe.pv(kv0, next_key, k_regs, o_acc, p_b, pv_mfma, read_v)
            return [m_new, l_new] + o_acc

        start_m, start_l = neg_inf, f_zero
        if const_expr(has_sink):
            # The virtual sink contributes once per row to the denominator.
            start_m = fx.Float32(
                gload(fx.Int64(ptrtoint(Sink)), head, 1, fx.Float32)[0]
            ) * fx.Float32(LOG2E)
            dominant = start_m == fx.Float32(float("inf"))
            start_m = fx.Float32(dominant.select(f_zero, start_m))
            start_l = fx.Float32(
                ((h == 0) & (start_m != neg_inf)).select(fx.Float32(1.0), f_zero)
            )
        init = [start_m, start_l] + [zero_acc for _ in range_constexpr(D_TILES)]
        first_edge = n_full
        for t, state in range(fx.Int32(0), first_edge, fx.Int32(1), init=init):
            main = yield process_tile(state, t, False)
        results = [main[i] for i in range_constexpr(len(init))]
        if const_expr(MASK):
            for t, state in range(first_edge, n_tiles, fx.Int32(1), init=results):
                results = yield process_tile(state, t, True)
        pipe.finish()
        m_fin = fx.Float32(results[0])
        if const_expr(fp8_pv):
            m_fin = m_fin - fx.Float32(PROB_SHIFT)
        l_sum = row_reduce(fx.Float32(results[1]), lambda a, b: a + b)
        l_pos = l_sum > f_zero
        inv = fx.Float32(l_pos.select(fx.Float32(1.0) / l_sum, f_zero))
        if const_expr(dropout_p > 0):
            inv = inv * fx.Float32(1 / (1 - dropout_p))
        if const_expr(per_head_scales is not None):
            inv = inv * v_scale
        if const_expr(has_sink):
            inv = fx.Float32(dominant.select(f_zero, inv))
            m_fin = fx.Float32(dominant.select(fx.Float32(float("inf")), m_fin))
        inv4 = Vec.from_elements([inv], fx.Float32).broadcast_to(4)

        o_off = (
            (fx.Int64(batch) * fx.Int64(sq) + fx.Int64(q_row)) * num_heads
            + fx.Int64(head)
        ) * DV
        if q_row < sq:
            for dt in range_constexpr(D_TILES):
                acc = Vec(results[2 + dt])
                for i in range_constexpr(ACC // 4):
                    vec = Vec.from_elements(
                        [acc[i * 4 + j] for j in range_constexpr(4)], fx.Float32
                    )
                    out = vec * inv4
                    if const_expr(not fp32_output and not fp32):
                        out = out.to(out_elem)
                    if const_expr(padded_q):
                        out = q_ok.select(out, Vec.filled(4, 0.0, out_elem))
                    col = h * 4 + acc_row(i * 4) + D_OFFS[dt]
                    if const_expr(dt * M != D_OFFS[dt]):
                        # The final V read overlaps the previous MFMA.
                        # Each output vector still has exactly one writer.
                        if col >= dt * M:
                            gstore(o_base, o_off + fx.Int64(col), out, out_elem)
                    else:
                        gstore(o_base, o_off + fx.Int64(col), out, out_elem)
            if const_expr(has_lse):  # noqa: SIM102 - separate static and per-lane tests
                if h == 0:
                    lse = fx.Float32(
                        l_pos.select(
                            (
                                m_fin
                                + fx.log2(
                                    fx.Float32(l_pos.select(l_sum, fx.Float32(1.0)))
                                )
                            )
                            * fx.Float32(LN2),
                            neg_inf,
                        )
                    )
                    if const_expr(padded_q):
                        lse = fx.Float32(q_ok.select(lse, neg_inf))
                    gstore(
                        lse_base,
                        row,
                        Vec.from_elements([lse], fx.Float32),
                        fx.Float32,
                    )

    @flyc.jit
    def launch(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        O: fx.Pointer,
        Lse: fx.Pointer,
        Seed: fx.Pointer,
        Rand: fx.Pointer,
        CuQ: fx.Pointer,
        CuK: fx.Pointer,
        Sink: fx.Pointer,
        Bias: fx.Pointer,
        Slopes: fx.Pointer,
        QScale: fx.Pointer,
        KScale: fx.Pointer,
        VScale: fx.Pointer,
        bias_b: fx.Int64,
        bias_h: fx.Int64,
        bias_q: fx.Int64,
        bias_k: fx.Int64,
        left: fx.Int32,
        right: fx.Int32,
        n_sink: fx.Int32,
        sq: fx.Int32,
        sk: fx.Int32,
        q_s_batch: Stride,
        k_s_batch: Stride,
        v_s_batch: Stride,
        q_s_tok: Stride,
        q_s_head: Stride,
        k_s_tok: Stride,
        k_s_head: Stride,
        v_s_tok: Stride,
        v_s_head: Stride,
        num_q_tiles: fx.Int32,
        batch: fx.Int32,
        stream: fx.Stream,
    ):
        if const_expr(flat):
            grid = (fx.Int64(num_q_tiles) * fx.Int64(batch) * num_heads, 1, 1)
        elif const_expr(fp8_pv or bf16_n128):
            grid = (num_heads, fx.Int64(batch), fx.Int64(num_q_tiles))
        else:
            grid = (num_heads, fx.Int64(num_q_tiles), fx.Int64(batch))
        dense_fwd_kernel(
            Q,
            K,
            V,
            O,
            Lse,
            Seed,
            Rand,
            CuQ,
            CuK,
            Sink,
            Bias,
            Slopes,
            QScale,
            KScale,
            VScale,
            bias_b,
            bias_h,
            bias_q,
            bias_k,
            left,
            right,
            n_sink,
            sq,
            sk,
            q_s_batch,
            k_s_batch,
            v_s_batch,
            q_s_tok,
            q_s_head,
            k_s_tok,
            k_s_head,
            v_s_tok,
            v_s_head,
            num_q_tiles,
        ).launch(
            grid=grid,
            block=(THREADS, 1, 1),
            stream=stream,
        )

    return launch
