# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""FlyDSL batch-prefill (paged KV) forward.

The launch wrapper in fmha_kernels.py validates linear and vectorized KV
layouts, packed SGLang and strided vLLM page tables, and optional features.
The kernel reads the same physical page IDs for K, V and per-page scales.

Algorithm:
  * one workgroup = 4 waves = block_m query rows of one (batch, head); a wave owns
    M = block_m / 4 rows and runs MxM MFMAs;
  * per block_n-key tile, K and V rows are gathered through the page table into LDS
    using the selected pipeline;
  * S^T = K Q^T and O^T = V^T P^T, so each lane holds the scores / output of
    exactly one query row (lane % M) and the softmax state never moves between
    lanes except for the row max / sum over the 64 / M lanes sharing a row;
  * online softmax in base 2; a soft cap turns the scores into log2 units first;
  * fp8: the q and k descales fold into the softmax scale and the v descale into the
    output scale; P enters the PV MFMA in fp8 at 2**P_SHIFT times its value, and l
    carries the same factor.
"""

import functools
import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import as_ir_value, const_expr, gpu, ptrtoint, range_constexpr
from flydsl.expr.typing import Vector as Vec

from aiter.aot.flydsl.aot_launch import aot_factory

from .fmha_batch_prefill.fmha_batch_prefill_config import CONFIGS, wave_ballot
from .tensor_shim import torch_to_fx_dtype

LOG2E = math.log2(math.e)
LN2 = math.log(2.0)
WAVE = 64
NUM_WAVES = 4
THREADS = NUM_WAVES * WAVE
# Lazy rescale threshold (log2 units). At 0 a tile rescales whenever a row gets a new max,
# which is bit-identical to eager rescaling: the row's top P is exactly 1.0 in bf16. 8 is
# 1-3% faster but leaves the top P rounded while l sums it unrounded, up to 1.6x CK's error.
# fp8 relies on 0: a larger threshold lets P exceed the fp8 range.
RESCALE_LOG2 = 0.0


@aot_factory("fmha_batch_prefill_fwd")
@functools.cache
def build_batch_prefill(
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    page_size: int,
    causal: bool,
    softmax_scale: float,
    dtype: torch.dtype,
    block_m: int,
    block_n: int,
    return_lse: bool,
    softcap: float,
    *,
    arch: str,
    dq: int,
    dv: int,
    vectorized: bool,
    k_inner: int,
    v_inner: int,
    kv_aligned: bool,
    steps: tuple | None,
    num_splits: int,
    canonical: bool,
    vllm: bool,
    blockscale: bool,
    left: int,
    right: int,
    sink_size: int,
    has_sink: bool,
    alibi: bool,
    softsign: bool,
    dropout_p: float,
    store_rand: bool,
    grouped: bool = False,
):
    D = head_dim
    GROUP = num_heads // num_kv_heads
    # grouped: every request has one query token. A workgroup serves one
    # (request, KV head) and its query rows are the GROUP query heads of that
    # KV head, all at the last key position.
    assert not grouped or (
        GROUP <= block_m // NUM_WAVES and not causal and right < 0 and num_splits == 1
    )
    GRID_HEADS = num_kv_heads if grouped else num_heads
    PAGE = page_size
    config = CONFIGS[arch]
    FP8 = dtype == config.fp8_dtype
    elem = torch_to_fx_dtype(dtype)
    out_elem = fx.BFloat16 if FP8 else elem
    v_bits = fx.Uint8 if FP8 else fx.Uint16
    VEC = 128 // elem.width  # elements per 16-byte global load / LDS DMA chunk
    P_SHIFT = config.fp8_p_shift if FP8 else 0.0
    BLOCK_M, BLOCK_N = block_m, block_n
    PREFETCH = steps is not None  # stage K/V in registers across the two products
    M = BLOCK_M // NUM_WAVES  # MFMA M = N, also the query rows of one wave
    assert M in (16, 32)
    LANE_K = config.lane_k(FP8, M, D, BLOCK_N)
    KD = LANE_K * WAVE // M  # MFMA K
    K_SIZE, V_SIZE = config.lds_sizes(
        steps, D, D, BLOCK_N, KD, BLOCK_N * D, BLOCK_N * D
    )
    GROUPS = WAVE // M  # lanes sharing one query row
    ACC = M * M // WAVE  # accumulator values per lane
    CHUNKS = D // VEC  # 16-byte chunks per K/V row
    SWZ = min(CHUNKS, 16)
    SWZ_BITS = SWZ.bit_length() - 1
    QK_STEPS = [(o, KD) for o in range(0, D, KD)]
    D_TILES = D // M
    N_BLK = BLOCK_N // M
    PV_STEPS = BLOCK_N // KD
    LOADS_PER_THREAD = BLOCK_N * CHUNKS // THREADS
    assert BLOCK_N % KD == 0 and BLOCK_N * CHUNKS % THREADS == 0
    # Packed K stores adjacent tokens of the same channel chunk together.
    # Transpose groups of 16 tokens in LDS without crossing a page boundary.
    PACK_K = vectorized and not PREFETCH and not FP8 and D >= 128 and PAGE % 16 == 0
    SCALE_LOG2E = softmax_scale * LOG2E
    SOFTCAP = softcap > 0.0
    # Take the max after scaling when a score has an additive term or a
    # tile-dependent scale. A nonpositive scale also reverses the raw order.
    SCALED_SCORE = SOFTCAP or alibi or blockscale or softmax_scale <= 0
    LOCAL = left >= 0 or (not causal and right >= 0)
    SKIP_LEFT = left >= 0 and not store_rand
    # Wide packed windows have a band of whole tiles between the left
    # edge and the causal diagonal. Neither mask is needed inside it.
    WINDOW_BAND = (
        PREFETCH
        and vectorized
        and causal
        and left >= 512
        and sink_size <= 0
        and not FP8
    )
    PREFIX_TILES = (max(sink_size, 0) + BLOCK_N - 1) // BLOCK_N
    page_index_type = fx.Int64 if vllm else fx.Int32
    RED_SHIFTS = [s for s in (16, 32) if s >= M]

    def swz(x):
        """XOR key of LDS row x (x < SWZ): x rotated left by one bit."""
        if isinstance(x, int):
            return ((x << 1) | (x >> (SWZ_BITS - 1))) & (SWZ - 1)
        return ((x << fx.Int32(1)) | (x >> fx.Int32(SWZ_BITS - 1))) & fx.Int32(SWZ - 1)

    if FP8:
        # An fp8 row is D bytes, so 256 / D rows share one 256-byte bank line: the key of
        # row x is its line index, with bits 0 and 1 swapped at D = 128 so that the two
        # neighbouring chunks a V^T read takes of rows {0..3, 8..11} + 4h differ above bit 0.
        SWZ = 16
        LINE_SHIFT = (256 // D).bit_length() - 1

        def swz(x):
            c = (lambda v: v) if isinstance(x, int) else fx.Int32
            j = x >> c(LINE_SHIFT)
            if D == 128:
                j = (j & c(4)) | ((j & c(1)) << c(1)) | ((j >> c(1)) & c(1))
            return j

    # LDS DMA lands lane i of a wave at base + 16 * i, so K / V rows are unpadded:
    # 16-byte chunk s of row r holds global chunk s ^ swz(r % SWZ). The rotation keeps
    # the 16 rows of a K read and the 4 rows x 2 chunks of a V^T read on distinct banks.
    @fx.struct
    class SharedStorage:
        k: fx.Array[elem, K_SIZE, 16]
        v: fx.Array[elem, V_SIZE, 16]

    def gptr(base, off, ty, align):
        pt = fx.PointerType.get(
            ty.ir_type, address_space=fx.AddressSpace.Global, alignment=align
        )
        return fx.inttoptr(pt, base + fx.Int64(off) * fx.Int64(ty.width // 8))

    def gload(base, off, n, ty=elem):
        view = fx.make_view(
            gptr(base, off, ty, min(n * ty.width // 8, 16)), fx.make_layout(n, 1)
        )
        return Vec(view.load())

    def gstore(base, off, vec, ty=out_elem):
        n = vec.numel
        view = fx.make_view(
            gptr(base, off, ty, n * ty.width // 8), fx.make_layout(n, 1)
        )
        view.store(vec)

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def batch_prefill_kernel(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        O: fx.Pointer,
        CuQ: fx.Pointer,
        KvIndptr: fx.Pointer,
        KvIndices: fx.Pointer,
        LastPageLen: fx.Pointer,
        q_s_tok: fx.Int32,
        q_s_head: fx.Int32,
        k_s_page: fx.Int32,
        k_s_tok: fx.Int32,
        k_s_head: fx.Int32,
        v_s_page: fx.Int32,
        v_s_tok: fx.Int32,
        v_s_head: fx.Int32,
        o_s_tok: fx.Int32,
        o_s_head: fx.Int32,
        num_q_tiles: fx.Int32,
        # Keep optional arguments after the common layout arguments.
        Lse: fx.Pointer,
        lse_s_head: fx.Int32,
        QDescale: fx.Pointer,
        KDescale: fx.Pointer,
        VDescale: fx.Pointer,
        table_stride: fx.Int64,
        Sink: fx.Pointer,
        Slopes: fx.Pointer,
        slope_stride: fx.Int32,
        Seed: fx.Pointer,
        Rand: fx.Pointer,
        max_k: fx.Int32,
    ):
        def load_i32(base, idx):
            return gload(base, idx, 1, fx.Int32)[0]

        def load_f32(ptr):
            return fx.Float32(gload(fx.Int64(ptrtoint(ptr)), 0, 1, fx.Float32)[0])

        def imin(a, b):
            return fx.Int32((a < b).select(a, b))

        def imax(a, b):
            return fx.Int32((a > b).select(a, b))

        q_base = fx.Int64(ptrtoint(Q))
        k_base = fx.Int64(ptrtoint(K))
        v_base = fx.Int64(ptrtoint(V))
        o_base = fx.Int64(ptrtoint(O))
        lse_base = fx.Int64(ptrtoint(Lse))
        cuq_base = fx.Int64(ptrtoint(CuQ))
        indptr_base = fx.Int64(ptrtoint(KvIndptr))
        indices_base = fx.Int64(ptrtoint(KvIndices))
        last_base = fx.Int64(ptrtoint(LastPageLen))

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        k_lds = lds.k.ptr
        v_lds = lds.v.ptr

        def lds_load(base, off, n):
            return Vec(fx.make_view(base + fx.Int32(off), fx.make_layout(n, 1)).load())

        def lds_col(row, col, is_key):
            return ((col // VEC) ^ swz(row % SWZ)) * VEC + col % VEC

        tid = fx.Int32(gpu.thread_idx.x)
        # Consecutive workgroups are dealt round-robin to the 8 XCDs; stepping the
        # kv head fastest keeps each GQA group on one XCD, sharing K/V in its L2.
        head_pos = fx.Int32(gpu.block_idx.x)
        if const_expr(num_splits > 1):
            split = head_pos // num_heads
            head_pos = head_pos % num_heads
        head = (head_pos % num_kv_heads) * GROUP + head_pos // num_kv_heads
        # Workgroups dispatch in x, y, z order: within a batch, the last q tiles
        # (most keys under causal) of every head go first, the lightest ones last.
        q_tile = num_q_tiles - 1 - fx.Int32(gpu.block_idx.y)
        # Distribute short causal tiles among the last waves of long tiles.
        if const_expr(PREFETCH and causal and left < 0):
            pos_q = fx.Int32(gpu.block_idx.y)
            half = num_q_tiles // 2
            q_tile = fx.Int32((pos_q < half).select(q_tile, pos_q - half))
        batch = fx.Int32(gpu.block_idx.z)
        kv_head = head // GROUP
        wave = tid // WAVE
        lane = tid % WAVE
        lm = lane % M  # query row in the wave, MFMA row of A / column of B
        h = lane // M  # operand k slice [LANE_K h, LANE_K h + LANE_K)

        def acc_offset(v):
            return (v // 4) * 4 * GROUPS + v % 4

        def acc_row(v):
            """MFMA row held by accumulator value v of this lane."""
            return h * 4 + acc_offset(v)

        q_beg = load_i32(cuq_base, batch)
        q_len = load_i32(cuq_base, batch + 1) - q_beg
        if const_expr(grouped):
            # head is the first query head of the KV head; rows are its GROUP heads.
            q_len = q_len * GROUP
        if const_expr(vllm):
            page_beg = fx.Int64(batch) * table_stride
            kv_len = load_i32(last_base, batch)
        else:
            page_beg = load_i32(indptr_base, batch)
            num_pages = load_i32(indptr_base, batch + 1) - page_beg
            if const_expr(PAGE == 1):
                kv_len = num_pages
            else:
                kv_len = (num_pages - 1) * PAGE + load_i32(last_base, batch)
                kv_len = imax(kv_len, fx.Int32(0))

        q0 = q_tile * BLOCK_M
        q_row = q0 + wave * M + lm
        q_ok = q_row < q_len
        # Empty tiles of the max_seqlen_q grid exit before touching Q.
        if q0 < q_len:
            # Clamped so a padded row never reads past the last Q token.
            q_tok = q_beg + imin(q_row, q_len - 1)

            q_off = fx.Int64(q_tok) * fx.Int64(q_s_tok) + fx.Int64(head) * fx.Int64(
                q_s_head
            )
            if const_expr(grouped):
                q_off = fx.Int64(q_beg) * fx.Int64(q_s_tok) + fx.Int64(
                    head + imin(q_row, q_len - 1)
                ) * fx.Int64(q_s_head)
            pipe = config(elem, M, D, D, BLOCK_N, THREADS, kv_aligned, False, steps)
            mfma = pipe.make_mfma(KD, fx.make_rmem_tensor(ACC, fx.Float32))
            pipe.set_lane(lane, lm, h)
            q_frag = [
                gload(q_base, q_off + fx.Int64(pipe.column(o, LANE_K)), LANE_K)
                for o, _ in QK_STEPS
            ]

            # Right-align Q against K for each request. Prefix tokens bypass
            # the left edge only and must still observe the causal upper bound.
            pos = q_row + kv_len - q_len
            if const_expr(grouped):
                pos = kv_len - 1
            if const_expr(right >= 0):
                kv_end = imax(
                    imin(kv_len, q0 + BLOCK_M + kv_len - q_len + right), fx.Int32(0)
                )
                row_lim = imin(kv_len, pos + 1 + right)
            else:
                kv_end = kv_len
                row_lim = kv_len
            num_tiles = (kv_end + BLOCK_N - 1) // BLOCK_N
            # Every row in this workgroup has its left edge at or after
            # the first row's. Keep prefix sinks and skip the gap before
            # the window. A returned dropout mask still needs every byte.
            if const_expr(SKIP_LEFT):
                lo = imax(q0 + kv_len - q_len - left, fx.Int32(0)) // BLOCK_N
                if const_expr(grouped):
                    lo = imax(kv_len - 1 - left, fx.Int32(0)) // BLOCK_N
                skip = imax(imin(lo, num_tiles) - PREFIX_TILES, fx.Int32(0))
                num_tiles = num_tiles - skip

            if const_expr(num_splits > 1):
                tile_start = num_tiles * split // num_splits
                num_tiles = num_tiles * (split + 1) // num_splits - tile_start

            def key_tile(t):
                if const_expr(num_splits > 1):
                    t = t + tile_start
                if const_expr(SKIP_LEFT):
                    if const_expr(PREFIX_TILES > 0):
                        return fx.Int32((t < PREFIX_TILES).select(t, t + skip))
                    return t + skip
                return t

            kv_head64 = fx.Int64(kv_head)

            def clamp_key(token):
                return imax(imin(token, kv_len - 1), fx.Int32(0))

            def lookup(key, prologue):
                # Only strided vLLM tables need wide row offsets. The launch
                # bound can overestimate kv_len, so guard the initial lookup.
                idx = page_beg + page_index_type(key // PAGE)
                if const_expr(prologue):
                    idx = (kv_len > 0).select(idx, page_index_type(0))
                page = load_i32(indices_base, idx)
                if const_expr(prologue):
                    page = (kv_len > 0).select(page, fx.Int32(0))
                return fx.Int32(page)

            def kv_offset(is_v, page, key, col):
                # For contiguous pools with <2^31 elements, only the final
                # byte offset needs widening. Preserve strides for all others.
                if const_expr(canonical):
                    if const_expr(vectorized):
                        start = (page * num_kv_heads + kv_head) * (D * PAGE)
                        if const_expr(is_v):
                            off = start + (key % PAGE // VEC * D + col) * VEC
                        else:
                            off = start + (col // VEC * PAGE + key % PAGE) * VEC
                    else:
                        off = (
                            (page * PAGE + key % PAGE) * num_kv_heads + kv_head
                        ) * D + col
                    return fx.Int64(off)
                s_page = v_s_page if is_v else k_s_page
                s_tok = v_s_tok if is_v else k_s_tok
                s_head = v_s_head if is_v else k_s_head
                offset = fx.Int64(page) * fx.Int64(s_page) + kv_head64 * fx.Int64(
                    s_head
                )
                if const_expr(vectorized and is_v):
                    offset = offset + fx.Int64(key % PAGE // VEC) * fx.Int64(s_tok)
                    offset = offset + fx.Int64(col) * v_inner
                elif const_expr(vectorized):
                    offset = offset + fx.Int64(col // VEC) * fx.Int64(s_tok)
                    offset = offset + fx.Int64(key % PAGE) * k_inner
                else:
                    offset = (
                        offset + fx.Int64(key % PAGE) * fx.Int64(s_tok) + fx.Int64(col)
                    )
                return offset

            def load_vector(is_v, token, col, width, page):
                key = clamp_key(token)
                if const_expr(page is None):
                    page = lookup(key, True)
                off = kv_offset(is_v, page, key, col)
                return gload(v_base if is_v else k_base, off, width)

            pipe.bind_kv(
                tid,
                wave,
                (k_base, kv_head64, k_lds),
                (v_base, kv_head64, v_lds),
                num_kv_heads,
                load_vector,
                lds_load,
                lds_col,
            )
            pipe.packed, pipe.pack_k, pipe.kv_len = vectorized, PACK_K, kv_len
            page_rows = pipe.page_rows(BLOCK_N, PAGE)

            def load_pages(kv0, prologue=False):
                return [lookup(clamp_key(kv0 + row), prologue) for row in page_rows]

            def issue_kv(kv0, is_v):
                pages = pipe.current if is_v else pipe.next_page
                for i in range_constexpr(LOADS_PER_THREAD):
                    linear = tid + i * THREADS
                    row = linear // CHUNKS
                    # Padded columns must still address a valid physical chunk.
                    if const_expr(PACK_K and not is_v):
                        row = row // 16 * 16 + linear % 16
                        col = (linear // 16 % CHUNKS) * VEC
                    elif const_expr(vectorized and is_v):
                        col = linear % D
                    else:
                        col = ((linear % CHUNKS) ^ swz(row % SWZ)) * VEC
                    if const_expr(is_v and dv < D):
                        col = imin(col, fx.Int32(dv - (1 if vectorized else VEC)))
                    if const_expr(not is_v and dq < D):
                        col = imin(col, fx.Int32(dq - VEC))
                    page = pages[i // pipe.loads_per_page]
                    off = kv_offset(is_v, page, clamp_key(kv0 + row), col)
                    src = fx.make_view(
                        gptr(
                            v_base if is_v else k_base,
                            off,
                            elem,
                            16 if kv_aligned else elem.width // 8,
                        ),
                        fx.make_layout(VEC, 1),
                    )
                    pipe.copy_to_lds(src, v_lds if is_v else k_lds, i, VEC, pipe.dma_v)
                pipe.commit_copy()

            def issue_k(kv0):
                issue_kv(kv0, False)

            def issue_v(kv0):
                issue_kv(kv0, True)

            neg_inf = fx.Float32(float("-inf"))
            f_zero = fx.Float32(0.0)
            zero_acc = Vec.filled(ACC, 0.0, fx.Float32)
            c_scale = fx.Float32(SCALE_LOG2E)
            if const_expr(FP8):
                c_scale = c_scale * load_f32(QDescale)
                if const_expr(not blockscale):
                    c_scale = c_scale * load_f32(KDescale)
                    v_descale = load_f32(VDescale)
            if const_expr(has_sink):
                m_init = fx.Float32(
                    gload(fx.Int64(ptrtoint(Sink)), head, 1, fx.Float32)[0]
                ) * fx.Float32(LOG2E)
                # Count the virtual token once per row. FP8 P carries 2**P_SHIFT.
                l_init = fx.Float32(
                    ((h == 0) & (m_init != neg_inf)).select(
                        fx.Float32(2.0**P_SHIFT), f_zero
                    )
                )
            else:
                m_init = neg_inf
                l_init = f_zero
            if const_expr(alibi):
                slope_idx = fx.Int64(batch) * fx.Int64(slope_stride) + fx.Int64(head)
                slope = fx.Float32(
                    gload(fx.Int64(ptrtoint(Slopes)), slope_idx, 1, fx.Float32)[0]
                ) * fx.Float32(LOG2E)
            width = fx.Int32(WAVE)

            if const_expr(SOFTCAP):
                cap2 = fx.Float32(LOG2E * softcap)
                if const_expr(not blockscale and not softsign):
                    # Fold the uniform descales and tanh factor once per workgroup.
                    tanh_scale = c_scale * fx.Float32(2.0 / softcap)

                def soft_cap(score, scale):
                    if const_expr(softsign):
                        score = score * scale
                        return score / (fx.Float32(1.0) + fx.absf(score) / cap2)
                    if const_expr(blockscale):
                        factor = scale * fx.Float32(2.0 / softcap)
                    else:
                        factor = tanh_scale
                    with fx.arith.fastmath("afn,arcp"):
                        e = fx.Float32(fx.exp2(score * factor, fastmath="afn"))
                        return cap2 - (cap2 + cap2) / (fx.Float32(1.0) + e)

            if const_expr(dropout_p > 0):
                seed = gload(fx.Int64(ptrtoint(Seed)), 0, 1, fx.Int64)[0]
                rand_base = fx.Int64(ptrtoint(Rand))
                rand_row = fx.Int64(head) * fx.Int64(lse_s_head) + fx.Int64(
                    q_beg + q_row
                )

            def dropout(p, tile):
                # One Philox draw supplies 16 bytes. Apply dropout only to PV.
                draws = BLOCK_N // GROUPS // 16
                ctr = (
                    (
                        rand_row * fx.Int64((max_k + BLOCK_N - 1) // BLOCK_N)
                        + fx.Int64(tile)
                    )
                    * GROUPS
                    + fx.Int64(h)
                ) * draws
                keep = math.floor(255 * (1 - dropout_p))
                result = []
                for draw in range_constexpr(draws):
                    words = fx.random.randint4x(seed, ctr + draw)
                    for j in range_constexpr(16):
                        f = draw * 16 + j
                        byte = fx.Int32(
                            (words[j // 4] >> fx.Uint32(8 * (j % 4))) & fx.Uint32(255)
                        )
                        if const_expr(store_rand):
                            key = tile * BLOCK_N + (f // ACC) * M + acc_row(f % ACC)
                            if q_ok & (key < kv_len):
                                gstore(
                                    rand_base,
                                    rand_row * fx.Int64(max_k) + fx.Int64(key),
                                    Vec.from_elements([fx.Uint8(byte)], fx.Uint8),
                                    fx.Uint8,
                                )
                        result.append(fx.Float32((byte <= keep).select(p[f], f_zero)))
                return result

            def row_reduce(x, op):
                for sh in RED_SHIFTS:
                    x = op(x, x.shuffle_xor(fx.Int32(sh), width))
                return x

            first_kv0 = key_tile(fx.Int32(0)) * BLOCK_N

            pipe.bind_qk(q_frag, zero_acc, {KD: mfma}, QK_STEPS)
            pages0 = load_pages(first_kv0, prologue=True)
            pipe.next_page = pages0
            pipe.prefetch_k(first_kv0, issue_k)

            @flyc.jit
            def lazy_rescale(o_in, m_in, l_in, tile_max):
                """Move the row max (and rescale O, l) only when some row of the wave sees a
                tile max above it by more than RESCALE_LOG2, so P stays below 2**RESCALE_LOG2;
                a tile that raises no row's max skips the O rescale entirely."""
                grow = wave_ballot(tile_max > m_in + fx.Float32(RESCALE_LOG2))
                o_out = [as_ir_value(o) for o in o_in]
                m_out = as_ir_value(m_in)
                l_out = as_ir_value(l_in)
                if grow == fx.Int64(0):
                    pass
                else:
                    m_new = m_in.maximumf(tile_max)
                    m_ref = fx.Float32((m_new == neg_inf).select(f_zero, m_new))
                    alpha = fx.Float32(fx.exp2(m_in - m_ref, fastmath="afn"))
                    alpha_acc = Vec.from_elements([alpha], fx.Float32).broadcast_to(ACC)
                    o_out = [as_ir_value(Vec(o) * alpha_acc) for o in o_in]
                    m_out = as_ir_value(m_new)
                    l_out = as_ir_value(l_in * alpha)
                return o_out, m_out, l_out

            def tile_step(state, t, masked):
                m_old = fx.Float32(state[0])
                l_old = fx.Float32(state[1])
                o_acc = [Vec(state[2 + i]) for i in range_constexpr(D_TILES)]
                pages = [
                    fx.Int32(state[2 + D_TILES + i])
                    for i in range_constexpr(len(page_rows))
                ]
                tile = key_tile(fx.Int32(t))
                kv0 = tile * BLOCK_N
                # The last trip reloads its own tile rather than branching around the prefetch.
                kv_next = key_tile(imin(fx.Int32(t) + 1, num_tiles - 1)) * BLOCK_N

                # Packed LDS tiles share page IDs across lanes. Defer the
                # next lookup until V is in flight to shorten their live range.
                pipe.current, pipe.masked = pages, masked
                if const_expr(not PACK_K):
                    pipe.next_page = load_pages(kv_next)
                score_at, v_regs = pipe.begin_qk(kv0, issue_v)
                if const_expr(PACK_K):
                    pipe.next_page = load_pages(kv_next)

                if const_expr(blockscale):
                    # PAGE is a multiple of BLOCK_N, so every lane in the
                    # tile refers to the same physical page and KV head.
                    scale_off = (fx.Int64(pages[0]) * num_kv_heads + kv_head64) * 2
                    scale_base = fx.Int64(ptrtoint(KDescale))
                    tile_scale = c_scale * fx.Float32(
                        gload(scale_base, scale_off, 1, fx.Float32)[0]
                    )
                    tile_v = fx.Float32(
                        gload(scale_base, scale_off + 1, 1, fx.Float32)[0]
                    )
                else:
                    tile_scale = c_scale

                # S^T block b: value v of this lane is key kv0 + b*M + acc_row(v) of row q_row.
                x = []
                for b in range_constexpr(N_BLK):
                    s = score_at(b)
                    for v in range_constexpr(ACC):
                        sv = s[v]
                        key = kv0 + acc_row(v) + b * M
                        if const_expr(SOFTCAP):
                            sv = soft_cap(sv, tile_scale)
                        elif const_expr(SCALED_SCORE):
                            sv = sv * tile_scale
                        if const_expr(alibi):
                            # CK uses the vertical convention for causal
                            # ALiBi, including its row constant in the LSE.
                            if const_expr(left < 0 and right == 0):
                                sv = sv + slope * fx.Float32(key)
                            else:
                                sv = sv - slope * fx.absf(fx.Float32(key - pos))
                        if const_expr(masked):
                            visible = key < row_lim
                            if const_expr(left >= 0):
                                visible = visible & (
                                    (key >= pos - left) | (key < sink_size)
                                )
                            sv = fx.Float32(visible.select(sv, neg_inf))
                        x.append(fx.Float32(sv))

                pipe.finish_qk()
                k_regs = pipe.begin_pv(v_regs, kv_next, issue_k)

                # Defer a positive uniform scale until after the row reduction.
                tile_max = x[0]
                for i in range_constexpr(len(x) - 1):
                    tile_max = pipe.maximum(tile_max, x[i + 1])
                tile_max = row_reduce(tile_max, pipe.maximum)
                if const_expr(not SCALED_SCORE):
                    tile_max = tile_max * c_scale
                if const_expr(PREFETCH):
                    m_new = pipe.maximum(m_old, tile_max)
                    m_ref = fx.Float32((m_new == neg_inf).select(f_zero, m_new))
                    alpha = fx.Float32(fx.exp2(m_old - m_ref, fastmath="afn"))
                else:
                    o_out, m_out, l_out = lazy_rescale(o_acc, m_old, l_old, tile_max)
                    o_acc = [Vec(o) for o in o_out]
                    m_new = fx.Float32(m_out)
                    l_new = fx.Float32(l_out)
                # fp8 P carries a 2**P_SHIFT factor.
                neg_m = fx.Float32(P_SHIFT) - fx.Float32(
                    (m_new == neg_inf).select(f_zero, m_new)
                )

                if const_expr(SCALED_SCORE):
                    p = [fx.Float32(fx.exp2(xi + neg_m, fastmath="afn")) for xi in x]
                else:
                    p = [
                        fx.Float32(
                            fx.exp2(fx.math.fma(xi, c_scale, neg_m), fastmath="afn")
                        )
                        for xi in x
                    ]
                if const_expr(PREFETCH):
                    tile_sum = Vec.from_elements(p, fx.Float32).reduce(
                        "add", init_val=f_zero, fastmath="reassoc"
                    )
                    l_new = fx.math.fma(l_old, alpha, fx.Float32(tile_sum))
                    alpha_acc = Vec.from_elements([alpha], fx.Float32).broadcast_to(ACC)
                    o_acc = [o * alpha_acc for o in o_acc]
                else:
                    for pi in p:
                        l_new = l_new + pi

                if const_expr(dropout_p > 0):
                    p = dropout(p, tile)

                p_b = [
                    pipe.cast_p(
                        Vec.from_elements(p[c * LANE_K : (c + 1) * LANE_K], fx.Float32)
                    )
                    for c in range_constexpr(PV_STEPS)
                ]

                def read_v(dt, c):
                    if const_expr(vectorized and not PREFETCH):
                        # Four adjacent P slots select four consecutive keys.
                        values = []
                        for part in range_constexpr(LANE_K // 4):
                            f = c * LANE_K + part * 4
                            row = (f // ACC) * M + acc_row(f % ACC)
                            off = (row // VEC * D + dt * M + lm) * VEC + row % VEC
                            v4 = lds_load(v_lds, off, 4)
                            if const_expr(masked):
                                # Packed loads include unused tokens. Clear NaN
                                # padding in whole words before the PV product.
                                valid = Vec.from_elements(
                                    [
                                        (kv0 + row + r < kv_len).select(
                                            v_bits((1 << elem.width) - 1), v_bits(0)
                                        )
                                        for r in range_constexpr(4)
                                    ],
                                    v_bits,
                                ).bitcast(fx.Uint32)
                                words = v4.bitcast(fx.Uint32)
                                v4 = Vec.from_elements(
                                    [
                                        words[j] & valid[j]
                                        for j in range_constexpr(elem.width // 8)
                                    ],
                                    fx.Uint32,
                                ).bitcast(elem)
                            values.extend(v4[i] for i in range_constexpr(4))
                        return Vec.from_elements(values, elem)
                    return pipe.read_v(dt * M, c, LANE_K, acc_offset)

                acc = [zero_acc] * D_TILES if blockscale else o_acc
                acc = pipe.pv(kv0, kv_next, k_regs, acc, p_b, mfma, read_v)
                if const_expr(blockscale):
                    scale = Vec.from_elements([tile_v], fx.Float32).broadcast_to(ACC)
                    acc = [o + a * scale for o, a in zip(o_acc, acc)]
                return [m_new, l_new] + acc + pipe.next_page

            # Skip masks only where all query rows see the entire key tile.
            # Window bounds are relative to the first tile after the skipped gap.
            if const_expr(causal):
                lim0 = imax(imin(kv_len, q0 + 1 + kv_len - q_len), fx.Int32(0))
            else:
                lim0 = kv_len
            full_tiles = lim0 // BLOCK_N
            if const_expr(num_splits > 1):
                full_tiles = imax(full_tiles - tile_start, fx.Int32(0))
            n_full = imin(full_tiles, num_tiles)
            first_full = fx.Int32(0)
            if const_expr(WINDOW_BAND):
                lo_last = imax(q0 + BLOCK_M - 1 + kv_len - q_len - left, fx.Int32(0))
                n_full = imin(imax(full_tiles - skip, fx.Int32(0)), num_tiles)
                first_full = imin(
                    imax((lo_last + BLOCK_N - 1) // BLOCK_N - skip, fx.Int32(0)), n_full
                )
            elif const_expr(LOCAL):
                n_full = fx.Int32(0)

            init = (
                [m_init, l_init] + [zero_acc for _ in range_constexpr(D_TILES)] + pages0
            )
            if const_expr(WINDOW_BAND):
                for t, state in range(fx.Int32(0), first_full, fx.Int32(1), init=init):
                    lower = yield tile_step(state, t, masked=True)
                init = [lower[i] for i in range_constexpr(len(init))]
            for t, state in range(first_full, n_full, fx.Int32(1), init=init):
                mid = yield tile_step(state, t, masked=False)
            init_masked = [mid[i] for i in range_constexpr(len(init))]
            for t, state in range(n_full, num_tiles, fx.Int32(1), init=init_masked):
                results = yield tile_step(state, t, masked=True)

            # Drain the last trip's redundant K reload before the workgroup exits.
            pipe.finish()
            l_sum = row_reduce(fx.Float32(results[1]), lambda a, b: a + b)
            inv = fx.Float32((l_sum > f_zero).select(fx.Float32(1.0) / l_sum, f_zero))
            if const_expr(FP8 and not blockscale):
                inv = inv * v_descale
            if const_expr(dropout_p > 0):
                inv = inv * fx.Float32(1.0 / (1.0 - dropout_p))
            inv4 = Vec.from_elements([inv], fx.Float32).broadcast_to(4)

            o_off = fx.Int64(q_beg + q_row) * fx.Int64(o_s_tok) + fx.Int64(
                head
            ) * fx.Int64(o_s_head)
            if const_expr(grouped):
                o_off = fx.Int64(q_beg) * fx.Int64(o_s_tok) + fx.Int64(
                    head + q_row
                ) * fx.Int64(o_s_head)
            if q_ok:
                if const_expr(num_splits > 1):
                    slot = (
                        fx.Int64(q_beg + q_row) * num_heads + fx.Int64(head)
                    ) * num_splits + fx.Int64(split)
                    o_off = slot * D
                    if h == 0:
                        stats = Vec.from_elements(
                            [fx.Float32(results[0]), l_sum], fx.Float32
                        )
                        gstore(lse_base, slot * 2, stats, fx.Float32)
                elif const_expr(return_lse):
                    # m is the row max in log2 units and l carries P's 2**P_SHIFT, so
                    # LSE = (m - P_SHIFT) ln 2 + ln l; -inf for a row that sees no key, as
                    # CK. Every lane of the row stores the same value: a branch to one lane
                    # cost ~1 us (4%) on small grids.
                    m_fin = fx.Float32(results[0]) - fx.Float32(P_SHIFT)
                    lse = (l_sum > f_zero).select(
                        m_fin * fx.Float32(LN2) + fx.log(l_sum), neg_inf
                    )
                    lse_off = fx.Int64(head) * fx.Int64(lse_s_head) + fx.Int64(
                        q_beg + q_row
                    )
                    lse_v = Vec.from_elements([fx.Float32(lse)], fx.Float32)
                    gstore(lse_base, lse_off, lse_v, fx.Float32)
                for dt in range_constexpr(D_TILES):
                    o_dt = Vec(results[2 + dt])
                    for q in range_constexpr(ACC // 4):
                        chunk = Vec.from_elements(
                            [o_dt[q * 4 + r] for r in range_constexpr(4)], fx.Float32
                        )
                        col = acc_row(q * 4) + dt * M
                        if const_expr(num_splits > 1):
                            gstore(o_base, o_off + fx.Int64(col), chunk, fx.Float32)
                        else:
                            out = (chunk * inv4).to(out_elem)
                            if const_expr(dv == D):
                                gstore(o_base, o_off + fx.Int64(col), out)
                            else:
                                if col < dv:
                                    gstore(o_base, o_off + fx.Int64(col), out)

    @flyc.kernel(known_block_size=[WAVE, 1, 1])
    def batch_prefill_merge_kernel(
        PartialO: fx.Pointer,
        Stats: fx.Pointer,
        O: fx.Pointer,
        Lse: fx.Pointer,
        o_s_tok: fx.Int32,
        o_s_head: fx.Int32,
        total_q: fx.Int32,
        CuQ: fx.Pointer,
        batch: fx.Int32,
    ):
        # One wave per packed (token, head). Keep partials unnormalized
        # in FP32 and convert to the output type only once, after merging.
        token = fx.Int64(gpu.block_idx.x)
        # Leave unused rows of an oversized packed Q allocation untouched.
        cu = fx.Int64(ptrtoint(CuQ))
        first = fx.Int64(gload(cu, 0, 1, fx.Int32)[0])
        last = fx.Int64(gload(cu, batch, 1, fx.Int32)[0])
        if (first <= token) & (token < last):
            head = fx.Int64(gpu.block_idx.y)
            slot = (token * num_heads + head) * num_splits
            cols = D // WAVE
            col = fx.Int64(gpu.thread_idx.x) * cols
            stats = [
                gload(fx.Int64(ptrtoint(Stats)), (slot + i) * 2, 2, fx.Float32)
                for i in range_constexpr(num_splits)
            ]
            maximum = stats[0][0]
            for i in range_constexpr(1, num_splits):
                maximum = maximum.maximumf(stats[i][0])
            empty = maximum == fx.Float32(float("-inf"))
            origin = fx.Float32(empty.select(fx.Float32(0.0), maximum))
            denom = fx.Float32(0.0)
            acc = Vec.filled(cols, 0.0, fx.Float32)
            for i in range_constexpr(num_splits):
                weight = fx.Float32(fx.exp2(stats[i][0] - origin, fastmath="afn"))
                denom = denom + weight * stats[i][1]
                part = gload(
                    fx.Int64(ptrtoint(PartialO)),
                    (slot + i) * D + col,
                    cols,
                    fx.Float32,
                )
                acc = acc + part * Vec.from_elements([weight], fx.Float32).broadcast_to(
                    cols
                )
            safe = fx.Float32(empty.select(fx.Float32(1.0), denom))
            inv = Vec.from_elements([fx.Float32(1.0) / safe], fx.Float32).broadcast_to(
                cols
            )
            o_off = token * fx.Int64(o_s_tok) + head * fx.Int64(o_s_head) + col
            gstore(fx.Int64(ptrtoint(O)), o_off, (acc * inv).to(elem))
            if const_expr(return_lse):  # noqa: SIM102 - preserve DSL staging
                if col == 0:
                    lse = (maximum + fx.log2(safe)) * fx.Float32(LN2)
                    gstore(
                        fx.Int64(ptrtoint(Lse)),
                        head * fx.Int64(total_q) + token,
                        Vec.from_elements([lse], fx.Float32),
                        fx.Float32,
                    )

    @flyc.jit
    def launch(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        O: fx.Pointer,
        CuQ: fx.Pointer,
        KvIndptr: fx.Pointer,
        KvIndices: fx.Pointer,
        LastPageLen: fx.Pointer,
        q_s_tok: fx.Int32,
        q_s_head: fx.Int32,
        k_s_page: fx.Int32,
        k_s_tok: fx.Int32,
        k_s_head: fx.Int32,
        v_s_page: fx.Int32,
        v_s_tok: fx.Int32,
        v_s_head: fx.Int32,
        o_s_tok: fx.Int32,
        o_s_head: fx.Int32,
        num_q_tiles: fx.Int32,
        Lse: fx.Pointer,
        lse_s_head: fx.Int32,
        QDescale: fx.Pointer,
        KDescale: fx.Pointer,
        VDescale: fx.Pointer,
        table_stride: fx.Int64,
        Sink: fx.Pointer,
        Slopes: fx.Pointer,
        slope_stride: fx.Int32,
        Seed: fx.Pointer,
        Rand: fx.Pointer,
        PartialO: fx.Pointer,
        Stats: fx.Pointer,
        max_k: fx.Int32,
        batch: fx.Int32,
        stream: fx.Stream,
    ):
        batch_prefill_kernel(
            Q,
            K,
            V,
            PartialO if num_splits > 1 else O,
            CuQ,
            KvIndptr,
            KvIndices,
            LastPageLen,
            q_s_tok,
            q_s_head,
            k_s_page,
            k_s_tok,
            k_s_head,
            v_s_page,
            v_s_tok,
            v_s_head,
            o_s_tok,
            o_s_head,
            num_q_tiles,
            Stats if num_splits > 1 else Lse,
            lse_s_head,
            QDescale,
            KDescale,
            VDescale,
            table_stride,
            Sink,
            Slopes,
            slope_stride,
            Seed,
            Rand,
            max_k,
        ).launch(
            grid=(GRID_HEADS * num_splits, fx.Int64(num_q_tiles), fx.Int64(batch)),
            block=(THREADS, 1, 1),
            stream=stream,
        )

        if const_expr(num_splits > 1):
            batch_prefill_merge_kernel(
                PartialO, Stats, O, Lse, o_s_tok, o_s_head, lse_s_head, CuQ, batch
            ).launch(
                grid=(fx.Int64(lse_s_head), num_heads, 1),
                block=(WAVE, 1, 1),
                stream=stream,
            )

    return launch
