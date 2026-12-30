# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""FlyDSL varlen flash-attention forward for gfx942 and gfx950.

Packed Q and packed or paged K/V. Logical lengths drive the bottom-right
mask, physical starts address Q/K/V, O and LSE. K and V have independent
row widths. Streaming sink tokens are real keys, whereas a learned sink
contributes only to the softmax denominator. Dropout uses CK's Philox
mapping so its backward can reconstruct the mask from the saved state.

Each wave owns M query rows. Computing S^T = K Q^T and O^T = V^T P^T
keeps each row's online softmax state in the same lanes. Whole KV tiles run
first, followed by masked edges. Split KV merges FP32 numerators and row
sums at a common log2 origin. The pipeline supplies the K/V schedule and
MFMA operand layout for each architecture.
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

from .fmha_varlen.fmha_varlen_config import PIPELINES, WAVE
from .kernels_common import LOG2E
from .tensor_shim import torch_to_fx_dtype

LN2 = math.log(2.0)


@aot_factory("fmha_varlen_fwd")
@functools.cache
def build_varlen_fwd(
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    head_dim_v: int,
    dtype: torch.dtype,
    softmax_scale: float,
    masked: bool,
    *,
    arch: str,
    logits_soft_cap: float = 0.0,
    has_sink: bool = False,
    has_lse: bool = False,
    block_m: int = 64,
    block_n: int = 64,
    sink_tokens: bool = False,
    softsign: bool = False,
    has_bias: bool = False,
    has_alibi: bool = False,
    page_size: int = 0,
    dropout_p: float = 0.0,
    store_rand: bool = False,
    kv_load: str = "global",
    num_splits: int = 1,
    waves: int = 4,
    register_steps: tuple[int, int] | None = None,
    sequence_tiles: bool = True,
    relaxed_max: bool = False,
    has_descales: bool = False,
    fp32_bias: bool = False,
    batch_invariant: bool = False,
):
    """Specialize the arithmetic and memory layout, keeping lengths dynamic."""
    assert kv_load in ("global", "buffer", "global64")
    if kv_load == "buffer":
        assert not page_size and head_dim == head_dim_v
        assert head_dim in (64, 128, 256) or (
            head_dim == 80
            and ((block_m, block_n) == (64, 128) or register_steps is not None)
        )
    if num_splits > 1:
        assert head_dim_v in (64, 128, 256)
        assert not (sink_tokens or has_sink or dropout_p or has_bias)
    Pipeline = PIPELINES[arch]
    NUM_WAVES = waves
    THREADS = waves * WAVE
    GROUP = num_heads // num_kv_heads
    elem = torch_to_fx_dtype(dtype)
    fp8 = elem.width == 8
    out_elem = fx.BFloat16 if fp8 else elem
    prob_shift = Pipeline.prob_shift if fp8 else 0.0
    VEC = 128 // elem.width
    BLOCK_M, BLOCK_N = block_m, block_n
    M = BLOCK_M // NUM_WAVES  # MFMA M = N, also the query rows of one wave
    assert M in (16, 32) and head_dim % VEC == head_dim_v % VEC == 0
    # Round only the LDS layout to MFMA tiles. Global rows can end at any
    # 16-byte chunk, including halfway through a 16-wide MFMA.
    D = (head_dim + 15) // 16 * 16
    DV = (head_dim_v + M - 1) // M * M
    lane_k = Pipeline.fp8_lane_k if fp8 else Pipeline.lane_k
    KD = lane_k * WAVE // M  # MFMA K
    GROUPS = WAVE // M  # lanes sharing one query row
    ACC = M * M // WAVE  # accumulator values per lane
    K_CHUNKS, V_CHUNKS = D // VEC, DV // VEC
    K_SWZ = min(K_CHUNKS & -K_CHUNKS, 16)
    V_SWZ = min(V_CHUNKS & -V_CHUNKS, 16)
    # QK steps as (head-dim offset, MFMA K); with M = 16, one 16x16x16 closes D % 32 == 16.
    QK_STEPS = [(o, KD) for o in range(0, D - D % KD, KD)]
    QK_STEPS += [(D - 16, 16)] if D % KD else []
    D_TILES = DV // M
    N_BLK = BLOCK_N // M
    PV_STEPS = BLOCK_N // KD
    RED_SHIFTS = [s for s in (16, 32) if s >= M]
    # Every thread issues the same number of DMA chunks; those past the tile land behind it.
    K_LOADS = (BLOCK_N * K_CHUNKS + THREADS - 1) // THREADS
    V_LOADS = (BLOCK_N * V_CHUNKS + THREADS - 1) // THREADS
    assert BLOCK_N % KD == 0
    use_register = register_steps is not None
    # The fixed D128 pipeline prefetches K/V in registers but still needs
    # physical offsets and both edges of the per-sequence window.
    prefix_only = use_register and not batch_invariant
    if use_register:
        assert M == 32 and KD == VEC and D == head_dim
        assert DV == head_dim_v or (head_dim == head_dim_v == 80 and not fp8)
        assert not (
            page_size
            or dropout_p
            or has_sink
            or sink_tokens
            or has_bias
            or has_alibi
            or logits_soft_cap
        )
        assert num_splits == 1
    if fp8:
        assert use_register
    SOFT_CAP = logits_soft_cap > 0.0
    # For a large cap the subtraction in 1 - 2/(1 + exp(2x)) loses
    # precision near zero. Use the regular tanh there.
    FAST_CAP = (
        0.0 < logits_soft_cap <= 128.0
        and not softsign
        and not has_bias
        and not has_alibi
    )
    # Fold a positive scale into exp2 only when no score transform
    # intervenes between the dot product and the row maximum.
    SCALE_FIRST = (
        fp8 or SOFT_CAP or has_bias or has_alibi or has_descales or softmax_scale <= 0
    )
    SCALE_LOG2E = softmax_scale * LOG2E
    RAND_WORDS = BLOCK_M * BLOCK_N // 4 if dropout_p else 0

    def swz(x, period, rot=1):
        """XOR key of an LDS row, rotated left by rot bits."""
        bits = period.bit_length() - 1
        if isinstance(x, int):
            return ((x << rot) | (x >> (bits - rot))) & (period - 1)
        return ((x << fx.Int32(rot)) | (x >> fx.Int32(bits - rot))) & fx.Int32(
            period - 1
        )

    K_SIZE, V_SIZE = Pipeline.lds_sizes(
        register_steps,
        D,
        DV,
        BLOCK_N,
        KD,
        K_LOADS * THREADS * VEC,
        V_LOADS * THREADS * VEC,
    )
    lds_bytes = (K_SIZE + V_SIZE) * (elem.width // 8) + RAND_WORDS * 4
    assert lds_bytes <= get_lds_capacity_bytes(arch)

    @fx.struct
    class SharedStorage:
        k: fx.Array[elem, K_SIZE, 16]
        v: fx.Array[elem, V_SIZE, 16]
        if RAND_WORDS:
            rand: fx.Array[fx.Uint32, RAND_WORDS, 16]

    def gptr(base, off, ty, align):
        pt = fx.PointerType.get(
            ty.ir_type, address_space=fx.AddressSpace.Global, alignment=align
        )
        return fx.inttoptr(pt, base + fx.Int64(off) * fx.Int64(ty.width // 8))

    def gload(base, off, n, ty=elem):
        view = fx.make_view(
            gptr(base, off, ty, n * ty.width // 8), fx.make_layout(n, 1)
        )
        return Vec(view.load())

    def gstore(base, off, vec, ty=elem):
        n = vec.numel
        view = fx.make_view(
            gptr(base, off, ty, n * ty.width // 8), fx.make_layout(n, 1)
        )
        view.store(vec)

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def varlen_fwd_kernel(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        O: fx.Pointer,
        Lse: fx.Pointer,
        CuQ: fx.Pointer,
        CuK: fx.Pointer,
        Sink: fx.Pointer,
        PadQ: fx.Pointer,
        PadK: fx.Pointer,
        Pos: fx.Pointer,
        Table: fx.Pointer,
        Rng: fx.Pointer,
        Rand: fx.Pointer,
        QScale: fx.Pointer,
        KScale: fx.Pointer,
        VScale: fx.Pointer,
        scale_stride: fx.Int32,
        q_s_tok: fx.Int32,
        q_s_head: fx.Int32,
        k_s_tok: fx.Int32,
        k_s_head: fx.Int32,
        v_s_tok: fx.Int32,
        v_s_head: fx.Int32,
        o_s_tok: fx.Int32,
        o_s_head: fx.Int32,
        lse_s_head: fx.Int32,
        pos_stride: fx.Int32,
        table_stride: fx.Int32,
        k_page: fx.Int32,
        v_page: fx.Int32,
        max_k: fx.Int32,
        sink_size: fx.Int32,
        window_left: fx.Int32,
        window_right: fx.Int32,
        num_q_tiles: fx.Int32,
    ):
        def load_i32(base, idx):
            return gload(base, idx, 1, fx.Int32)[0]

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
        cuk_base = fx.Int64(ptrtoint(CuK))
        sink_base = fx.Int64(ptrtoint(Sink))

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        k_lds = lds.k.ptr
        v_lds = lds.v.ptr

        def lds_load(base, off, n):
            return Vec(fx.make_view(base + fx.Int32(off), fx.make_layout(n, 1)).load())

        c_frag = fx.make_rmem_tensor(ACC, fx.Float32)

        def make_mfma(k):
            # MxMxk: a lane feeds M * k // 64 contiguous A / B elements.
            mma_atom = fx.make_mma_atom(fx.rocdl.MFMA(M, M, k, elem))
            a_frag = fx.make_rmem_tensor(M * k // WAVE, elem)
            b_frag = fx.make_rmem_tensor(M * k // WAVE, elem)

            def call(a, b, c):
                a_frag.store(Vec(a))
                b_frag.store(Vec(b))
                c_frag.store(Vec(c))
                fx.gemm(mma_atom, c_frag, a_frag, b_frag, c_frag)
                return Vec(c_frag.load())

            return call

        mfma = {k: make_mfma(k) for k in sorted({KD} | {w for _, w in QK_STEPS})}

        tid = fx.Int32(gpu.thread_idx.x)
        # Consecutive workgroups are dealt round-robin to the 8 XCDs; stepping the
        # kv head fastest keeps each GQA group on one XCD, sharing K/V in its L2.
        head_pos = fx.Int32(gpu.block_idx.x)
        if const_expr(num_splits > 1):
            split = head_pos // num_heads
            head_pos = head_pos % num_heads
        head = (head_pos % num_kv_heads) * GROUP + head_pos // num_kv_heads
        if const_expr(sequence_tiles):
            batch = fx.Int32(gpu.block_idx.z)
            tile_pos = fx.Int32(gpu.block_idx.y)
        else:
            batch = fx.Int32(gpu.block_idx.y)
            tile_pos = fx.Int32(gpu.block_idx.z)
        kv_head = head // GROUP
        wave = tid // WAVE
        lane = tid % WAVE
        lm = lane % M  # query row in the wave, MFMA row of A / column of B
        h = lane // M  # this lane's slice of an MFMA step's K range

        def acc_row(v):
            """MFMA row held by accumulator value v of this lane, less the lane's 4h."""
            return (v // 4) * 4 * GROUPS + v % 4

        q_beg = load_i32(cuq_base, batch)
        q_len = load_i32(cuq_base, batch + 1) - q_beg
        k_beg = load_i32(cuk_base, batch)
        kv_len = load_i32(cuk_base, batch + 1) - k_beg

        if const_expr(not prefix_only):
            q_beg = load_i32(fx.Int64(ptrtoint(PadQ)), batch)
            k_beg = load_i32(fx.Int64(ptrtoint(PadK)), batch)

        # Start long causal tiles early. For sequence-local full attention,
        # skip excess workgroups based on each sequence's actual query length.
        local_tiles = use_register and sequence_tiles and not masked
        if const_expr(local_tiles):
            num_q_tiles = (q_len + BLOCK_M - 1) // BLOCK_M
        q_tile = Pipeline.query_tile(num_q_tiles, tile_pos, masked, D, register_steps)
        if const_expr(has_bias or has_alibi):
            pos_base = fx.Int64(ptrtoint(Pos))
        if const_expr(has_alibi):
            slope = gload(pos_base, batch * pos_stride + head, 1, fx.Float32)[0]
        score_scale = fx.Float32(SCALE_LOG2E if use_register else softmax_scale)
        value_scale = fx.Float32(1.0)
        if const_expr(has_descales):
            scale_idx = fx.Int32(0)
            if const_expr(not use_register):
                scale_idx = batch * scale_stride + (scale_stride != 0).select(
                    kv_head, 0
                )
            qs = gload(fx.Int64(ptrtoint(QScale)), scale_idx, 1, fx.Float32)[0]
            key_scale = gload(fx.Int64(ptrtoint(KScale)), scale_idx, 1, fx.Float32)[0]
            value_scale = gload(fx.Int64(ptrtoint(VScale)), scale_idx, 1, fx.Float32)[0]
            score_scale = score_scale * qs * key_scale
        if const_expr(dropout_p > 0):
            rng_base = fx.Int64(ptrtoint(Rng))
            seed = gload(rng_base, 0, 1, fx.Int64)[0]
            offset = (
                gload(rng_base, 1, 1, fx.Int64)[0]
                + fx.Int64(batch * num_heads + head) * 64
            )
            rand_base = fx.Int64(ptrtoint(Rand))

        q0 = q_tile * BLOCK_M
        q_row = q0 + wave * M + lm
        q_ok = q_row < q_len
        q_active = q0 < q_len
        if const_expr(local_tiles):
            q_active = q_active & (q_tile >= 0)
            q_ok = q_ok & (q_tile >= 0)
        if q_active:
            pipe = Pipeline(elem, M, D, DV, BLOCK_N, THREADS, register_steps, kv_load)
            kv_head64 = fx.Int64(kv_head)
            k_off = fx.Int64(k_beg) * fx.Int64(k_s_tok) + kv_head64 * fx.Int64(k_s_head)
            v_off = fx.Int64(k_beg) * fx.Int64(v_s_tok) + kv_head64 * fx.Int64(v_s_head)
            pipe.bind_kv(
                tid,
                wave,
                (k_base, k_off, k_s_tok, k_lds),
                (v_base, v_off, v_s_tok, v_lds),
                kv_len,
                gload,
                lds_load,
                swz,
                K_SWZ,
                V_SWZ,
            )
            # Clamped so a padded row never reads past the last Q token.
            q_tok = q_beg + imin(q_row, q_len - 1)
            q_off = fx.Int64(q_tok) * fx.Int64(q_s_tok) + fx.Int64(head) * fx.Int64(
                q_s_head
            )

            def load_q(o, w):
                n = M * w // WAVE
                col = pipe.column(o, n)
                if const_expr(o + w > head_dim):
                    # A zero Q fragment cancels the repeated last K chunk.
                    q_col = imin(col, fx.Int32(head_dim - n))
                    frag = gload(q_base, q_off + fx.Int64(q_col), n)
                    return Vec.from_elements(
                        [
                            (col < head_dim).select(frag[i], elem(0.0))
                            for i in range_constexpr(n)
                        ],
                        elem,
                    )
                return gload(q_base, q_off + fx.Int64(col), n)

            q_frag = [load_q(o, w) for o, w in QK_STEPS]

            if const_expr(prefix_only):
                # Packed full/causal tiles form a contiguous prefix.
                hi = kv_len
                full_hi = kv_len
                if const_expr(masked):
                    x_end = q_row + kv_len - q_len + 1
                    hi = imax(fx.Int32(0), imin(q0 + BLOCK_M, q_len) + kv_len - q_len)
                    full_hi = imax(fx.Int32(0), q0 + kv_len - q_len + 1)
                n_full = full_hi // BLOCK_N
                n_tiles = (hi + BLOCK_N - 1) // BLOCK_N

                def tile_at(step):
                    return step

            else:
                # CK's bottom-right generic mask (block_masking.hpp) for this sequence:
                # row i sees keys [i + 1 - y, min(i + x, kv_len)). Causal is left < 0, right = 0.
                if const_expr(masked):
                    left = fx.Int32((window_left >= 0).select(window_left, kv_len - 1))
                    right = fx.Int32(
                        (window_right >= 0).select(window_right, q_len - 1)
                    )
                    if const_expr(batch_invariant):
                        # Tail lanes also vote on the wave's softmax rescale.
                        # Their mask must not depend on the longest peer.
                        left = imin(left, kv_len - 1)
                        right = imin(right, q_len - 1)
                    mx = 1 + right + kv_len - q_len
                    my = 1 + left + q_len - kv_len
                    x_start = q_row - my + 1
                    x_end = imin(q_row + mx, kv_len)
                    q_last = imin(q0 + BLOCK_M, q_len) - 1
                    kv_hi = imax(imin(q_last + mx, kv_len), fx.Int32(0))
                    kv_lo = imin(imax(q0 - my + 1, fx.Int32(0)), kv_hi)
                    # Keys that every row of the tile sees: from the last row's window start to
                    # the first row's end.
                    all_lo = imax(q_last - my + 1, fx.Int32(0))
                    all_hi = imax(imin(q0 + mx, kv_len), fx.Int32(0))
                else:
                    kv_hi = kv_len
                    kv_lo = fx.Int32(0)
                    all_lo = fx.Int32(0)
                    all_hi = kv_len
                tile_lo = kv_lo // BLOCK_N
                tile_hi = (kv_hi + BLOCK_N - 1) // BLOCK_N
                if const_expr(num_splits > 1):
                    # Partition only the visible tiles. A short sequence may have
                    # empty splits, which still write a zero sum and numerator.
                    count = tile_hi - tile_lo
                    tile_hi = tile_lo + count * (split + 1) // num_splits
                    tile_lo = tile_lo + count * split // num_splits
                # Key tiles [full_lo, full_hi) lie inside those keys and need no mask. They run
                # first; the tiles on a mask edge (below, then above them) run after, masked.
                full_lo = imin(
                    imax((all_lo + BLOCK_N - 1) // BLOCK_N, tile_lo), tile_hi
                )
                full_hi = imax(imin(all_hi // BLOCK_N, tile_hi), full_lo)
                # Append only prefix tiles strictly before the sliding window.
                # The boundary tile may contain both regions and is visited once.
                window_tiles = tile_hi - tile_lo
                n_tiles = window_tiles
                if const_expr(sink_tokens):
                    prefix_tiles = imin((sink_size + BLOCK_N - 1) // BLOCK_N, tile_lo)
                    n_tiles = window_tiles + prefix_tiles
                n_full = full_hi - full_lo
                n_head = full_lo - tile_lo

                def tile_at(step):
                    j = step - n_full
                    edge = fx.Int32(
                        (j < n_head).select(tile_lo + j, full_hi + j - n_head)
                    )
                    tile = fx.Int32((step < n_full).select(full_lo + step, edge))
                    if const_expr(sink_tokens):
                        tile = fx.Int32(
                            (step < window_tiles).select(tile, step - window_tiles)
                        )
                    return tile

            def issue_kv(lds_buf, base, s_tok, s_head, kv0, is_k):
                """Stage K/V in LDS. Buffer loads zero-fill the tail and global
                loads repeat the last valid row."""
                chunks = K_CHUNKS if is_k else V_CHUNKS
                period = K_SWZ if is_k else V_SWZ
                rot = pipe.k_rot if is_k else 1
                width = head_dim if is_k else head_dim_v
                # Each tile lies in one page since BLOCK_N divides page_size.
                if const_expr(page_size > 0 and page_size % BLOCK_N == 0):
                    page_id = load_i32(
                        fx.Int64(ptrtoint(Table)),
                        batch * table_stride + kv0 // page_size,
                    )
                    page_offset = fx.Int64(page_id) * fx.Int64(
                        k_page if is_k else v_page
                    )
                for i in range_constexpr(K_LOADS if is_k else V_LOADS):
                    c = tid + i * THREADS
                    r = c // chunks
                    slot = (c % chunks) ^ swz(r % period, period, rot)
                    if const_expr(kv_load == "buffer"):
                        pipe.copy_buffer(base, lds_buf, i, r, s_tok, slot, kv0)
                    else:
                        key = imax(imin(kv0 + r, kv_len - 1), fx.Int32(0))
                        col = slot * VEC
                        if const_expr(width < chunks * VEC):
                            col = imin(col, fx.Int32(width - VEC))
                        if const_expr(page_size > 0):
                            if const_expr(page_size % BLOCK_N != 0):
                                page_id = load_i32(
                                    fx.Int64(ptrtoint(Table)),
                                    batch * table_stride + key // page_size,
                                )
                                page_offset = fx.Int64(page_id) * fx.Int64(
                                    k_page if is_k else v_page
                                )
                            off = page_offset + fx.Int64(key % page_size) * fx.Int64(
                                s_tok
                            )
                        else:
                            off = fx.Int64(k_beg + key) * fx.Int64(s_tok)
                        off = off + kv_head64 * fx.Int64(s_head)
                        src = fx.make_view(
                            gptr(base, off + fx.Int64(col), elem, 16),
                            fx.make_layout(VEC, 1),
                        )
                        pipe.copy_to_lds(src, lds_buf, i)
                pipe.mark()

            neg_inf = fx.Float32(float("-inf"))
            f_zero = fx.Float32(0.0)
            zero_acc = Vec.filled(ACC, 0.0, fx.Float32)
            c_scale = fx.Float32(SCALE_LOG2E)
            width = fx.Int32(WAVE)

            def row_reduce(x, op):
                for sh in RED_SHIFTS:
                    x = op(x, x.shuffle_xor(fx.Int32(sh), width))
                return x

            # A learned sink is one more logit in the softmax denominator, with no value:
            # the running max starts at it and l at exp(0) = 1 (counted on one lane of those
            # that share a row). A -inf sink then drops out at the first rescale.
            if const_expr(has_sink):
                m_init = fx.Float32(
                    gload(sink_base, head, 1, fx.Float32)[0]
                ) * fx.Float32(LOG2E)
                l_init = fx.Float32((h == 0).select(fx.Float32(1.0), f_zero))
            else:
                m_init = neg_inf
                l_init = f_zero

            def draw_random(kv0):
                # CK's reference_batched_dropout_randval maps one Philox
                # counter to 16 rows of a column of a 32x32 score tile.
                # Transpose these bytes in shared memory for S^T.
                def draw_tile(tile):
                    row = tile // (BLOCK_N // 32) * 32
                    col = tile % (BLOCK_N // 32) * 32
                    counter = fx.Uint64(offset + fx.Int64(lane))
                    words = fx.random.universal.philox(
                        seed,
                        fx.Uint32(counter),
                        fx.Uint32(counter >> fx.Uint64(32)),
                        fx.Uint32((q0 + row) // 32),
                        fx.Uint32((kv0 + col) // 32),
                        7,
                    )
                    for i in range_constexpr(4):
                        r = row + (lane // 32) * 8 + (i // 2) * 16 + (i % 2) * 4
                        idx = (r // 4) * BLOCK_N + col + lane % 32
                        fx.make_view(
                            lds.rand.ptr + fx.Int32(idx), fx.make_layout(1, 1)
                        ).store(Vec.from_elements([words[i]], fx.Uint32))

                rand_tiles = RAND_WORDS // (4 * WAVE)
                if const_expr(rand_tiles < NUM_WAVES):
                    if wave < rand_tiles:
                        draw_tile(wave)
                else:
                    for draw in range_constexpr(rand_tiles // NUM_WAVES):
                        draw_tile(wave + draw * NUM_WAVES)

            def dropout(p, kv0):
                keep = math.floor(255 * (1 - dropout_p))
                row = fx.Int64(head) * fx.Int64(lse_s_head) + fx.Int64(q_beg + q_row)
                result = []
                for i in range_constexpr(BLOCK_N // GROUPS):
                    k = (i // ACC) * M + h * 4 + acc_row(i % ACC)
                    idx = ((q_row - q0) // 4) * BLOCK_N + k
                    word = lds_load(lds.rand.ptr, idx, 1)[0]
                    byte = fx.Int32(
                        (word >> fx.Uint32((q_row % 4) * 8)) & fx.Uint32(255)
                    )
                    if const_expr(store_rand):  # noqa: SIM102 - staged DSL branch
                        if q_ok & (kv0 + k < kv_len):
                            gstore(
                                rand_base,
                                row * fx.Int64(max_k) + fx.Int64(kv0 + k),
                                Vec.from_elements([fx.Uint8(byte)], fx.Uint8),
                                fx.Uint8,
                            )
                    result.append(fx.Float32((byte <= keep).select(p[i], f_zero)))
                return result

            def issue_k(start):
                issue_kv(k_lds, pipe.k_base, k_s_tok, k_s_head, start, True)

            def issue_v(start):
                issue_kv(v_lds, pipe.v_base, v_s_tok, v_s_head, start, False)
                if const_expr(dropout_p > 0):
                    draw_random(start)

            pipe.bind_qk(q_frag, zero_acc, mfma, QK_STEPS)
            maximum = pipe.maximum

            # Empty sequences and empty splits must never dereference K or V.
            def prefetch():
                pipe.prefetch_k(tile_at(fx.Int32(0)) * BLOCK_N, issue_k)

            if n_tiles > 0:
                prefetch()

            def tile_step(state, step, with_mask):
                m_old = fx.Float32(state[0])
                l_old = fx.Float32(state[1])
                o_acc = [Vec(state[2 + i]) for i in range_constexpr(D_TILES)]
                step = fx.Int32(step)
                kv0 = tile_at(step) * BLOCK_N
                score_at, v_regs = pipe.begin_qk(kv0, issue_k, issue_v)

                # S^T block b: value v of this lane is key kv0 + b*M + 4h + acc_row(v) of row q_row.
                x = []
                for b in range_constexpr(N_BLK):
                    s = score_at(b)
                    for v in range_constexpr(ACC):
                        key = kv0 + h * 4 + (b * M + acc_row(v))
                        xl = s[v]
                        if const_expr(use_register and SCALE_FIRST):
                            xl = xl * score_scale
                        elif const_expr(FAST_CAP):
                            # Evaluate the capped logit directly in log2 units.
                            cap2 = fx.Float32(LOG2E * logits_soft_cap)
                            factor = score_scale * fx.Float32(
                                2.0 * LOG2E / logits_soft_cap
                            )
                            with fx.arith.fastmath("afn,arcp"):
                                exp = fx.Float32(fx.exp2(xl * factor, fastmath="afn"))
                                xl = cap2 - (cap2 + cap2) / (fx.Float32(1.0) + exp)
                        elif const_expr(SCALE_FIRST):
                            z = xl * score_scale
                            if const_expr(SOFT_CAP):
                                norm = z * fx.Float32(1.0 / logits_soft_cap)
                                if const_expr(softsign):
                                    z = z / (fx.Float32(1.0) + fx.absf(norm))
                                else:
                                    z = fx.Float32(logits_soft_cap) * fx.tanh(norm)
                            if const_expr(has_bias):
                                idx = fx.Int64(q_tok) * fx.Int64(pos_stride) + fx.Int64(
                                    imin(key, kv_len - 1)
                                )
                                z = z + fx.Float32(
                                    gload(
                                        pos_base,
                                        idx,
                                        1,
                                        fx.Float32 if fp32_bias else elem,
                                    )[0]
                                )
                            if const_expr(has_alibi):
                                # CK uses slope * key for pure causal masks,
                                # including the row constant in the returned LSE.
                                delta = q_row + kv_len - q_len - key
                                dist = imax(delta, fx.Int32(0) - delta)
                                vertical = (window_left < 0) & (window_right == 0)
                                z = z + slope * fx.Float32(
                                    vertical.select(key, fx.Int32(0) - dist)
                                )
                            xl = z * fx.Float32(LOG2E)
                        if const_expr(with_mask):
                            if const_expr(masked and prefix_only):
                                vis = key < x_end
                            elif const_expr(masked):
                                vis = (key >= x_start) & (key < x_end)
                                if const_expr(sink_tokens):
                                    vis = vis | (
                                        (key < sink_size)
                                        & (key < x_end)
                                        & (my < q_len)
                                        & (q_row < kv_len)
                                    )
                            else:
                                vis = key < kv_len
                            xl = vis.select(xl, neg_inf)
                        x.append(fx.Float32(xl))

                # Repeat the final tile to keep the last prefetch in bounds.
                kv_next = tile_at(imin(step + 1, n_tiles - 1)) * BLOCK_N
                k_regs = pipe.begin_pv(v_regs, kv_next, issue_k)

                row_max = x[0]
                for i in range_constexpr(len(x) - 1):
                    row_max = maximum(row_max, x[i + 1])
                row_max = row_reduce(row_max, maximum)
                if const_expr(not SCALE_FIRST):
                    row_max = row_max * c_scale
                m_new = maximum(m_old, row_max)
                if const_expr(relaxed_max):
                    # Keep the previous log2 origin until a weight would
                    # exceed 2^6. O and the denominator must move together.
                    # FlyDSL 0.6 has no typed wave-wide vote.
                    bits = rocdl.ballot(
                        fx.Int64.ir_type,
                        fx.as_ir_value(m_new - m_old > fx.Float32(6.0)),
                    )
                    update = fx.Int64(bits) != fx.Int64(0)
                    m_new = fx.Float32(update.select(m_new, m_old))
                m_use = fx.Float32((m_new == neg_inf).select(f_zero, m_new))
                alpha = fx.Float32(fx.exp2(m_old - m_use, fastmath="afn"))

                if const_expr(fp8):
                    # Scale both sums to preserve small probabilities through FP8 PV.
                    shift = fx.Float32(prob_shift) - m_use
                    e = [xi + shift for xi in x]
                elif const_expr(SCALE_FIRST):
                    e = [xi - m_use for xi in x]
                else:
                    # 2^(x * scale - m) with one fused multiply-add per score.
                    e = [fx.math.fma(xi, c_scale, f_zero - m_use) for xi in x]
                p = [fx.Float32(fx.exp2(ei, fastmath="afn")) for ei in e]
                alpha_acc = Vec.from_elements([alpha], fx.Float32).broadcast_to(ACC)
                if const_expr(use_register):
                    tile_sum = Vec.from_elements(p, fx.Float32).reduce(
                        "add", init_val=f_zero, fastmath="reassoc"
                    )
                    l_new = fx.math.fma(l_old, alpha, fx.Float32(tile_sum))
                else:
                    l_new = l_old * alpha
                    for pi in p:
                        l_new = l_new + pi
                if const_expr(relaxed_max):
                    if update:
                        o_acc = [o * alpha_acc for o in o_acc]
                else:
                    o_acc = [o * alpha_acc for o in o_acc]

                if const_expr(dropout_p > 0):
                    p = dropout(p, kv0)

                # Each V fragment must follow the score accumulator's key order.
                p_b = [
                    pipe.cast_p(
                        Vec.from_elements(p[c * lane_k : (c + 1) * lane_k], fx.Float32)
                    )
                    for c in range_constexpr(PV_STEPS)
                ]

                o_acc = pipe.pv(kv0, kv_next, k_regs, o_acc, p_b, mfma[KD], acc_row)
                return [m_new, l_new] + o_acc

            init = [m_init, l_init] + [zero_acc for _ in range_constexpr(D_TILES)]
            for step, state in range(fx.Int32(0), n_full, fx.Int32(1), init=init):
                mid = yield tile_step(state, step, False)
            init_edge = [mid[i] for i in range_constexpr(len(init))]
            for step, state in range(n_full, n_tiles, fx.Int32(1), init=init_edge):
                results = yield tile_step(state, step, True)

            pipe.finish()
            m_fin = fx.Float32(results[0])
            if const_expr(fp8):
                m_fin = m_fin - fx.Float32(prob_shift)
            l_sum = row_reduce(fx.Float32(results[1]), lambda a, b: a + b)
            l_pos = l_sum > f_zero
            if const_expr(use_register):
                inv = fx.Float32(l_pos.select(value_scale / l_sum, f_zero))
            else:
                inv = fx.Float32(l_pos.select(fx.Float32(1.0) / l_sum, f_zero))
                if const_expr(dropout_p > 0):
                    inv = inv * fx.Float32(1.0 / (1.0 - dropout_p))
                if const_expr(has_descales):
                    inv = inv * value_scale
            inv4 = Vec.from_elements([inv], fx.Float32).broadcast_to(4)

            o_off = fx.Int64(q_beg + q_row) * fx.Int64(o_s_tok) + fx.Int64(
                head
            ) * fx.Int64(o_s_head)
            if const_expr(num_splits > 1):
                row = fx.Int64(q_beg + q_row) * num_heads + fx.Int64(head)
                slot = row * num_splits + fx.Int64(split)
                o_off = slot * head_dim_v
            if q_ok:
                for dt in range_constexpr(D_TILES):
                    o_dt = Vec(results[2 + dt])
                    for q in range_constexpr(ACC // 4):
                        o4 = [o_dt[q * 4 + r] for r in range_constexpr(4)]
                        raw = Vec.from_elements(o4, fx.Float32)
                        if const_expr(num_splits == 1):
                            out = (raw * inv4).to(out_elem)
                        start = dt * M + acc_row(q * 4)
                        col = h * 4 + start
                        if const_expr(num_splits > 1):
                            if const_expr(has_descales):
                                raw = raw * Vec.from_elements(
                                    [value_scale], fx.Float32
                                ).broadcast_to(4)
                            gstore(o_base, o_off + fx.Int64(col), raw, fx.Float32)
                        elif const_expr(start + 4 * GROUPS <= head_dim_v):
                            gstore(o_base, o_off + fx.Int64(col), out, out_elem)
                        elif const_expr(start < head_dim_v):
                            if col < head_dim_v:
                                gstore(o_base, o_off + fx.Int64(col), out, out_elem)
                if const_expr(num_splits > 1):
                    if h == 0:
                        gstore(
                            lse_base,
                            slot * 2,
                            Vec.from_elements([m_fin, l_sum], fx.Float32),
                            fx.Float32,
                        )
                elif const_expr(has_lse):  # noqa: SIM102 - preserve DSL staging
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
                        gstore(
                            lse_base,
                            fx.Int64(head) * fx.Int64(lse_s_head)
                            + fx.Int64(q_beg + q_row),
                            Vec.from_elements([lse], fx.Float32),
                            fx.Float32,
                        )

    @flyc.kernel(known_block_size=[WAVE, 1, 1])
    def merge_kv_kernel(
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
            cols = head_dim_v // WAVE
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
                    (slot + i) * head_dim_v + col,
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
            if const_expr(has_lse):  # noqa: SIM102 - preserve DSL staging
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
        Lse: fx.Pointer,
        PartialO: fx.Pointer,
        Stats: fx.Pointer,
        CuQ: fx.Pointer,
        CuK: fx.Pointer,
        Sink: fx.Pointer,
        PadQ: fx.Pointer,
        PadK: fx.Pointer,
        Pos: fx.Pointer,
        Table: fx.Pointer,
        Rng: fx.Pointer,
        Rand: fx.Pointer,
        QScale: fx.Pointer,
        KScale: fx.Pointer,
        VScale: fx.Pointer,
        scale_stride: fx.Int32,
        q_s_tok: fx.Int32,
        q_s_head: fx.Int32,
        k_s_tok: fx.Int32,
        k_s_head: fx.Int32,
        v_s_tok: fx.Int32,
        v_s_head: fx.Int32,
        o_s_tok: fx.Int32,
        o_s_head: fx.Int32,
        lse_s_head: fx.Int32,
        pos_stride: fx.Int32,
        table_stride: fx.Int32,
        k_page: fx.Int32,
        v_page: fx.Int32,
        max_k: fx.Int32,
        sink_size: fx.Int32,
        window_left: fx.Int32,
        window_right: fx.Int32,
        num_q_tiles: fx.Int32,
        batch: fx.Int32,
        stream: fx.Stream,
    ):
        grid = (
            (num_heads * num_splits, fx.Int64(num_q_tiles), fx.Int64(batch))
            if sequence_tiles
            else (num_heads * num_splits, fx.Int64(batch), fx.Int64(num_q_tiles))
        )
        varlen_fwd_kernel(
            Q,
            K,
            V,
            PartialO,
            Stats,
            CuQ,
            CuK,
            Sink,
            PadQ,
            PadK,
            Pos,
            Table,
            Rng,
            Rand,
            QScale,
            KScale,
            VScale,
            scale_stride,
            q_s_tok,
            q_s_head,
            k_s_tok,
            k_s_head,
            v_s_tok,
            v_s_head,
            o_s_tok,
            o_s_head,
            lse_s_head,
            pos_stride,
            table_stride,
            k_page,
            v_page,
            max_k,
            sink_size,
            window_left,
            window_right,
            num_q_tiles,
        ).launch(
            grid=grid,
            block=(THREADS, 1, 1),
            stream=stream,
        )

        if const_expr(num_splits > 1):
            merge_kv_kernel(
                PartialO, Stats, O, Lse, o_s_tok, o_s_head, lse_s_head, CuQ, batch
            ).launch(
                grid=(fx.Int64(lse_s_head), num_heads, 1),
                block=(WAVE, 1, 1),
                stream=stream,
            )

    return launch
