# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx1201 BF16 MHA v4, dense and block-sparse forward.

Each wave owns 16 query rows. Adjacent half-waves split the reduction
over keys. The K and V tiles occupy disjoint LDS regions so the next K
load can overlap the previous PV reduction. Batch offsets are always 64-bit.
Dense V loads use a bounded buffer when all tile offsets fit, with
64-bit flat addressing for larger spans.
"""

import math

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from .fmha_gfx1201.flash_attn_func_common import (
    flatten_scores,
    kv_load_schedule,
    mask_scores,
)
from .kernels_common import LOG2E
from .tensor_shim import buf_base_i64, buf_copy_load, ptr_buf_tensor


def build_mha_v4(
    heads,
    kv_heads,
    head_dim,
    block_m,
    block_n,
    vec,
    waves,
    scale,
    tail,
    q_tile,
    kv_tile,
    write_lse,
    buffer_v,
    heads_per_group,
    sol,
    has_lengths,
    ordered,
    jensen,
    thd,
    causal_block,
    kv_splits,
    fp8_v,
    int8_qk,
    fp8_qk,
    var_divisor,
    range_cols,
    tilt,
    tilt_unit,
    fused_softmax=False,
    prescale_q=False,
):
    """Specialize the WMMA loop for the compute tile and logical LUT geometry."""
    BLOCK_M, BLOCK_N = block_m, block_n
    NUM_HEADS = heads
    GROUP = heads // kv_heads
    SPARSE = q_tile != 0
    Q_TILE = q_tile if SPARSE else BLOCK_M
    # One logical LUT column can cover two 64-key WMMA steps.
    KV_TILE = kv_tile
    PARTS = KV_TILE // BLOCK_N
    RETURN_LSE = write_lse
    ORDERED = ordered
    HAS_LENGTHS = has_lengths
    THD = thd
    CAUSAL = causal_block > 0
    BLOCK_CAUSAL = CAUSAL and not THD
    SPLIT = kv_splits > 1
    OUT_DTYPE = fx.Float32 if SPLIT else fx.BFloat16
    TAIL_MASK = tail or HAS_LENGTHS or THD or CAUSAL or SPLIT
    MASK_BOUNDARY = CAUSAL or (TAIL_MASK and (fused_softmax or BLOCK_M != 128))
    BLOCK_SIZE = BLOCK_M // 16 * 32
    D_CHUNKS = head_dim // 16
    BUFFER_V = buffer_v
    BUFFER_K = SPARSE and BUFFER_V
    HEADS_PER_GROUP = heads_per_group
    SCALED_QK = int8_qk or fp8_qk
    QK_DTYPE = fx.Int8 if int8_qk else fx.Float8E4M3FN if fp8_qk else fx.BFloat16
    ACC_DTYPE = fx.Int32 if int8_qk else fx.Float32
    FP8_V = fp8_v
    FUSED_SOFTMAX = fused_softmax
    V_DTYPE = fx.Float8E4M3FN if FP8_V else fx.BFloat16
    NUM_S_ACCS = BLOCK_N // 16
    NUM_S_VALS = BLOCK_N // 2
    # Pad the K stride for byte WMMA or the original BF16 transpose.
    STRIDE = head_dim + (8 if FUSED_SOFTMAX else 4)
    # Reusing the K tile for V halves the LDS footprint for 64-row
    # sparse blocks. Each phase must finish reading before the next store.
    # Separate 32-column tiles let the BF16 buffer path overlap K and V work.
    SHARE_KV = SPARSE and BLOCK_M == 64 and NUM_HEADS >= 32 and not BUFFER_K
    TILE_ELEMS = BLOCK_N * STRIDE
    V_BASE = 0 if SHARE_KV else TILE_ELEMS
    LDS_ELEMS = TILE_ELEMS + V_BASE
    # The transposed E4M3 tile uses byte offsets in a BF16 allocation.
    if FUSED_SOFTMAX:
        # The Jensen pass stages BF16 variance even when K is one byte.
        # Its last wave may still read the tile when the first stages V.
        V_BASE = TILE_ELEMS // 2 if SCALED_QK and not jensen else TILE_ELEMS
        LDS_ELEMS = V_BASE + (BLOCK_N + 8) * head_dim // 2
    # Each wave loads 16x16 E4M3 fragments, eight bytes per lane.
    NUM_V = BLOCK_N * head_dim // (BLOCK_SIZE * 8)
    if FUSED_SOFTMAX and BLOCK_N * head_dim % (BLOCK_SIZE * 8):
        raise ValueError("The transposed V tile must have whole wave fragments")
    VEC_WIDTH = vec
    THREADS_PER_ROW, LOAD_BATCHES, GUARD = kv_load_schedule(
        BLOCK_SIZE, head_dim, BLOCK_N, vec
    )
    NUM_CHUNKS = BLOCK_N * THREADS_PER_ROW
    SHIFT_INDEX = 2 + D_CHUNKS + (0 if SPARSE else NUM_V)
    # For zero or negative scales, scale before applying the tail mask
    # and finding the row maximum. Keep -inf sentinels unscaled.
    JENSEN = jensen
    SOL = sol
    RANGE_COLS = range_cols
    TILT = tilt
    PRE_SCALE = FUSED_SOFTMAX or SCALED_QK or SOL or scale <= 0.0
    SM_SCALE_LOG2E = 1.0 if prescale_q else (LOG2E if PRE_SCALE else scale * LOG2E)
    LN2 = math.log(2.0)

    @fx.struct
    class SharedStorage:
        kv: fx.Array[fx.BFloat16, LDS_ELEMS, 16]

    @flyc.kernel(known_block_size=[BLOCK_SIZE, 1, 1])
    def mha_v4_kernel(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        VScale: fx.Pointer,
        QScale: fx.Pointer,
        KScale: fx.Pointer,
        O: fx.Pointer,
        LSE: fx.Pointer,
        Indices: fx.Pointer,
        Lengths: fx.Pointer,
        Order: fx.Pointer,
        Starts: fx.Pointer,
        Counts: fx.Pointer,
        MeanK: fx.Pointer,
        MeanV: fx.Pointer,
        Bitmap: fx.Pointer,
        Variance: fx.Pointer,
        Tilt: fx.Pointer,
        tilt_rank: fx.Int32,
        plane_stride: fx.Int32,
        capacity: fx.Int32,
        m: fx.Int32,
        n: fx.Int32,
    ):
        elem_dtype = fx.BFloat16
        m64, padded = fx.Uint64(m), fx.Uint64(n)
        bid = fx.Uint64(gpu.block_idx.x)
        if const_expr(SPLIT):
            split = bid % kv_splits
            bid = bid // kv_splits
        tid = fx.Uint64(gpu.thread_idx.x)
        wave = tid // 32
        lane16 = tid % 16
        klane = (tid % 32) // 16

        def global_ptr(tensor, dtype):
            ty = fx.PointerType.get(dtype.ir_type, address_space=fx.AddressSpace.Global)
            return fx.inttoptr(ty, buf_base_i64(tensor))

        def global_view(ptr, offset, width):
            return fx.make_view(
                fx.add_offset(ptr, fx.Int64(offset)), fx.make_layout(width, 1)
            )

        def lut_read(tensor, offset):
            slot = global_view(global_ptr(tensor, fx.Int32), offset, 1)
            return fx.Int64(fx.Int32(slot.load()[0]))

        # THD uses m for the total token count and n for the longest document.
        extent = padded if const_expr(THD) else m64
        rows = (extent + BLOCK_M - 1) // BLOCK_M
        batch = (bid // NUM_HEADS) // rows
        # Adjacent query tiles reuse K/V lines from the same head. This
        # also helps wide sparse attention with shared prefix blocks.
        if const_expr(ORDERED):
            parts_m = Q_TILE // BLOCK_M
            slot = bid // parts_m
            work = fx.Uint64(
                global_view(global_ptr(Order, fx.Int64), slot, 1).load()[0]
            )
            lut_height = (m64 + Q_TILE - 1) // Q_TILE
            batch = (work // lut_height) // NUM_HEADS
            head = (work // lut_height) % NUM_HEADS
            tile = (work % lut_height) * parts_m + bid % parts_m
        elif const_expr(HEADS_PER_GROUP > 1):
            # Run adjacent heads together while keeping nearby queries
            # close enough to reuse common prefix blocks.
            group = (bid // (rows * HEADS_PER_GROUP)) % (NUM_HEADS // HEADS_PER_GROUP)
            head = group * HEADS_PER_GROUP + bid % HEADS_PER_GROUP
            tile = (bid // HEADS_PER_GROUP) % rows
        elif const_expr(SHARE_KV or (not SPARSE and BLOCK_M == 128 and BLOCK_N == 64)):
            head = (bid // rows) % NUM_HEADS
            tile = bid % rows
        else:
            head = bid % NUM_HEADS
            tile = (bid // NUM_HEADS) % rows
        q_row = tile * BLOCK_M + wave * 16 + lane16
        if const_expr(THD):
            begin = lut_read(Lengths, batch)
            end = lut_read(Lengths, batch + 1)
            valid = (begin >= fx.Int64(0)) & (end > begin) & (end <= fx.Int64(m))
            active = valid & (fx.Int64(tile * BLOCK_M) < end - begin)
            q_start = fx.Uint64(active.select(begin, fx.Int64(0)))
            kv_start = q_start
            n64 = fx.Uint64(active.select(end - begin, fx.Int64(0)))
            q_in_bounds = q_row < n64
            if const_expr(CAUSAL):
                # Clip the key walk and V prefetch to the end of this query tile.
                limit = (tile + 1) * BLOCK_M
                n64 = (n64 < limit).select(n64, limit)
            lse_start = head * m64 + q_start
        else:
            q_start = batch * m64
            kv_start = batch * padded
            q_in_bounds = q_row < m64
            lse_start = (batch * NUM_HEADS + head) * m64
            if const_expr(HAS_LENGTHS):
                length = lut_read(Lengths, batch)
                length = (length < fx.Int64(0)).select(fx.Int64(0), length)
                n64 = (fx.Uint64(length) < padded).select(fx.Uint64(length), padded)
            else:
                n64 = padded
        if const_expr(BLOCK_CAUSAL):
            # Right-align BSHD with the valid keys. Clip both loads and
            # prefetches to the final causal block touched by the tile.
            shift = fx.Int64(n64) - fx.Int64(m64)
            first = fx.Int64(tile * BLOCK_M) + shift
            pos = fx.Int64(q_row) + shift

            def visible_keys(position):
                zero = fx.Int64(0)
                before = position < zero
                count = (
                    before.select(zero, position) // causal_block + 1
                ) * causal_block
                count = (count < fx.Int64(n64)).select(count, fx.Int64(n64))
                return before.select(zero, count)

            # A dummy key keeps softmax finite for empty rows in mixed tiles.
            limit = visible_keys(pos)
            last_key = fx.Int32((limit > fx.Int64(0)).select(limit - 1, fx.Int64(0)))
            n64 = fx.Uint64(visible_keys(first + BLOCK_M - 1))
        q_offset = ((q_start + q_row) * NUM_HEADS + head) * head_dim
        if const_expr(SPLIT):
            # Divide the visible walk by whole tiles. Only its last tile may be short.
            blocks = (n64 + BLOCK_N - 1) // BLOCK_N
            lo = (blocks * split // kv_splits) * BLOCK_N
            hi = (blocks * (split + 1) // kv_splits) * BLOCK_N
            n64 = (hi < n64).select(hi, n64) - lo
            kv_start = kv_start + lo
            if const_expr(CAUSAL):
                if const_expr(THD):
                    limit = fx.Int64(q_row) + 1
                    first = fx.Int64(tile * BLOCK_M)
                first = first - fx.Int64(lo)
                remaining = limit - fx.Int64(lo)
                last_key = fx.Int32(
                    (remaining > fx.Int64(0)).select(remaining - 1, fx.Int64(0))
                )
            # The packed THD output has a single batch across all documents.
            extra = split if const_expr(THD) else batch * (kv_splits - 1) + split
            lse_start = lse_start + extra * NUM_HEADS * m64
            out_offset = q_offset + extra * m64 * NUM_HEADS * head_dim
        else:
            out_offset = q_offset
        kv_base = (kv_start * kv_heads + head // GROUP) * head_dim
        lds_kv = fx.SharedAllocator().allocate(SharedStorage).peek().kv.ptr

        if const_expr(FUSED_SOFTMAX):
            lds_v8 = fx.recast_iter(
                fx.PointerType.get(fx.Float8E4M3FN.ir_type, lds_kv.address_space),
                lds_kv,
            )
            pv_atom = fx.make_mma_atom(
                fx.rocdl.WMMA(16, 16, 16, fx.Float8E4M3FN, fx.Float32)
            )
        if const_expr(SCALED_QK):
            lds_qk = fx.recast_iter(
                fx.PointerType.get(QK_DTYPE.ir_type, lds_kv.address_space), lds_kv
            )
            qs = global_view(global_ptr(QScale, fx.Float32), fx.Int64(0), 1).load()[0]
            ks_scale = global_view(
                global_ptr(KScale, fx.Float32), fx.Int64(0), 1
            ).load()[0]
            score_scale = fx.Float32(scale) * fx.Float32(qs) * fx.Float32(ks_scale)
            if const_expr(int8_qk):
                qk_atom = fx.make_mma_atom(
                    fx.rocdl.WMMA(
                        16, 16, 16, fx.Int8, fx.Int32, sign_a=True, sign_b=True
                    )
                )
            else:
                qk_atom = fx.make_mma_atom(
                    fx.rocdl.WMMA(16, 16, 16, QK_DTYPE, fx.Float32)
                )
        else:
            score_scale = fx.Float32(scale)

        if const_expr(TILT):
            word = lut_read(Tilt, fx.Int64(0))
            vshift = (((word >> 8) & 255) ^ 128) - 128
            if const_expr(fp8_qk):
                sshift = ((word & 255) ^ 128) - 128
                sigma = (
                    score_scale * fx.Float32(tilt_unit) * fx.exp2(fx.Float32(sshift))
                )
            else:
                sigma = fx.Float32(
                    global_view(global_ptr(Tilt, fx.Float32), fx.Int64(1), 1).load()[0]
                )
            tilt_gain = sigma * fx.exp2(fx.Float32(vshift))

        def shared(offset, width, byte_qk=False):
            if const_expr(FUSED_SOFTMAX and byte_qk == 2):
                ptr = lds_v8
            else:
                ptr = lds_qk if const_expr(byte_qk) else lds_kv
            return fx.make_view(ptr + fx.Int32(offset), fx.make_layout(width, 1))

        q_ptr = global_ptr(Q, QK_DTYPE)
        k_ptr = global_ptr(K, QK_DTYPE)
        v_ptr = global_ptr(V, V_DTYPE)
        o_ptr = global_ptr(O, OUT_DTYPE)

        def _fmax(a, b):
            return fx.Float32(a).maximumf(fx.Float32(b))

        atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 16, elem_dtype, fx.Float32))

        def wmma_acc(a, b, acc):
            lhs = fx.make_rmem_tensor(8, elem_dtype)
            rhs = fx.make_rmem_tensor(8, elem_dtype)
            dst = fx.make_rmem_tensor(8, fx.Float32)
            lhs.store(Vec(a))
            rhs.store(Vec(b))
            dst.store(Vec(acc))
            fx.gemm(atom, dst, lhs, rhs, dst)
            return Vec(dst.load())

        def wmma_qk8(a, b, acc):
            # Each lane supplies eight Q/K bytes packed into two dwords.
            lhs = fx.make_rmem_tensor(2, fx.Int32)
            rhs = fx.make_rmem_tensor(2, fx.Int32)
            dst = fx.make_rmem_tensor(8, ACC_DTYPE)
            lhs.store(Vec(a).bitcast(fx.Int32))
            rhs.store(Vec(b).bitcast(fx.Int32))
            dst.store(Vec(acc))
            fx.gemm(qk_atom, dst, lhs, rhs, dst)
            return Vec(dst.load())

        def wmma_pv8(a, b, acc):
            # Unlike INT8 QK, FP8 PV always uses FP32 accumulation.
            lhs = fx.make_rmem_tensor(2, fx.Int32)
            rhs = fx.make_rmem_tensor(2, fx.Int32)
            dst = fx.make_rmem_tensor(8, fx.Float32)
            lhs.store(Vec(a).bitcast(fx.Int32))
            rhs.store(Vec(b).bitcast(fx.Int32))
            dst.store(Vec(acc))
            fx.gemm(pv_atom, dst, lhs, rhs, dst)
            return Vec(dst.load())

        def fetch(ptr, start, pooled=False):
            # Redirect surplus lanes and partial KV rows to a valid row.
            # Only valid lanes store to LDS. Masked scores have zero weight.
            pieces = []
            for i in range_constexpr(LOAD_BATCHES):
                chunk = tid + fx.Uint64(i * BLOCK_SIZE)
                row = chunk // THREADS_PER_ROW
                if const_expr(GUARD):
                    row = row % BLOCK_N
                token = fx.Uint64(start) + row
                if const_expr(pooled):
                    length = fx.Uint64(cols)
                    token = (token < length).select(token, length - fx.Uint64(1))
                    base = (batch * length * kv_heads + head // GROUP) * head_dim
                else:
                    if const_expr(TAIL_MASK):
                        token = (token < n64).select(token, fx.Uint64(0))
                    base = kv_base
                col = (chunk % THREADS_PER_ROW) * VEC_WIDTH
                idx = base + token * (kv_heads * head_dim) + col
                pieces.append(Vec(global_view(ptr, idx, VEC_WIDTH).load()))
            return pieces

        def kv_resource(ptr):
            # The resource bound zero-fills partial tiles and the unused
            # final V prefetch on the dense path.
            base_ptr = fx.add_offset(ptr, fx.Int64(kv_start * (kv_heads * head_dim)))
            return ptr_buf_tensor(
                base_ptr,
                elem=fx.BFloat16,
                unit_elems=8,
                n=1 << 28,
                num_records_bytes=fx.Int64(n64) * fx.Int64(kv_heads * head_dim * 2),
            )

        if const_expr(BUFFER_V):
            v_resource = kv_resource(v_ptr)
        if const_expr(BUFFER_K):
            k_resource = kv_resource(k_ptr)

        def fetch_buffer(resource, start):
            pieces = []
            for i in range_constexpr(LOAD_BATCHES):
                chunk = tid + fx.Uint64(i * BLOCK_SIZE)
                row = chunk // THREADS_PER_ROW
                if const_expr(GUARD):
                    row = row % BLOCK_N
                token = fx.Uint64(start) + row
                col = (chunk % THREADS_PER_ROW) * (VEC_WIDTH // 8)
                idx = (token * kv_heads + head // GROUP) * (head_dim // 8) + col
                for j in range_constexpr(VEC_WIDTH // 8):
                    pieces.append(
                        buf_copy_load(
                            resource,
                            fx.Int32(idx + j),
                            elem=fx.BFloat16,
                            unit_elems=8,
                        )
                    )
            return pieces

        def fetch_v(start, pooled=False):
            if const_expr(FUSED_SOFTMAX):
                result = []
                for i in range_constexpr(NUM_V):
                    frag = wave + fx.Uint64(i * (BLOCK_SIZE // 32))
                    # RDNA4 GLOBAL_LOAD_TR_B64, ISA section 11.6. Swap
                    # row bits 2 and 3 before the wave transpose.
                    tok = (
                        fx.Uint64(start)
                        + (frag // D_CHUNKS) * 16
                        + (lane16 % 4)
                        + (lane16 // 4 % 2) * 8
                        + (lane16 // 8) * 4
                    )
                    if const_expr(pooled):
                        # A pooled row holds one V vector per logical KV block.
                        tok = (tok < fx.Uint64(cols)).select(tok, fx.Uint64(0))
                        base = (batch * cols * kv_heads + head // GROUP) * head_dim
                        src = global_ptr(MeanV, V_DTYPE)
                    else:
                        if const_expr(TAIL_MASK):
                            tok = (tok < n64).select(tok, fx.Uint64(0))
                        base = kv_base
                        src = v_ptr
                    addr = (
                        base
                        + tok * (kv_heads * head_dim)
                        + (frag % D_CHUNKS) * 16
                        + klane * 8
                    )
                    ptr = fx.to_llvm_ptr(fx.add_offset(src, fx.Int64(addr)))
                    # The LLVM intrinsic returns two packed dwords per lane.
                    result.append(
                        Vec(
                            fx.rocdl.global_load_tr_b64(Vec.make_type(2, fx.Int32), ptr)
                        ).bitcast(fx.Float8E4M3FN)
                    )
                return result
            if const_expr(BUFFER_V):
                return fetch_buffer(v_resource, start)
            return fetch(v_ptr, start)

        def stage(pieces, base, width, parts, byte_qk=False):
            for i in range_constexpr(LOAD_BATCHES):
                chunk = tid + fx.Uint64(i * BLOCK_SIZE)
                offset = (
                    chunk // THREADS_PER_ROW * STRIDE
                    + chunk % THREADS_PER_ROW * VEC_WIDTH
                )
                for j in range_constexpr(parts):
                    slot = offset + base + j * width
                    if const_expr(GUARD):
                        if chunk < fx.Uint64(NUM_CHUNKS):
                            shared(slot, width, byte_qk).store(pieces[i * parts + j])
                    else:
                        shared(slot, width, byte_qk).store(pieces[i * parts + j])

        V_WIDTH = 8 if const_expr(BUFFER_V) else VEC_WIDTH
        V_PARTS = VEC_WIDTH // V_WIDTH
        c_neg_inf = fx.Float32(float("-inf"))
        c_zero_f = fx.Float32(0.0)
        c_one_f = fx.Float32(1.0)
        c_sm_scale_log2e = fx.Float32(SM_SCALE_LOG2E)
        c_zero_v8f32 = Vec.filled(8, 0.0, fx.Float32)

        def reduction_peer(value):
            return fx.Float32(value).shuffle_xor(fx.Int32(16), fx.Int32(32))

        q_b_packs = []
        safe_q = q_in_bounds.select(q_offset, fx.Uint64(0))
        for ks in range_constexpr(D_CHUNKS):
            q_vec = Vec(global_view(q_ptr, safe_q + ks * 16 + klane * 8, 8).load())
            if const_expr(prescale_q):
                q_fp32 = q_vec.to(fx.Float32)
                q_vec = Vec.from_elements(
                    [q_fp32[r] * fx.Float32(scale * LOG2E) for r in range_constexpr(8)],
                    fx.Float32,
                ).to(elem_dtype)
            q_b_packs.append(q_vec)

        cols = (fx.Int64(n64) + KV_TILE - 1) // KV_TILE
        if const_expr(SPARSE):
            lut_rows = (m64 + Q_TILE - 1) // Q_TILE
            row_id = (batch * NUM_HEADS + head) * lut_rows + tile // (Q_TILE // BLOCK_M)
            first = lut_read(Starts, row_id)
            count = lut_read(Counts, row_id)
            valid = (first >= fx.Int64(0)) & (count >= fx.Int64(0)) & (count <= cols)
            valid = valid & (first + count <= fx.Int64(capacity))
            steps = valid.select(count, fx.Int64(0)) * PARTS
        else:
            steps = cols

        def scores(query, byte_qk=False, seed=None):
            # QK transposed, reduced over 16-element head fragments.
            zero = (
                Vec.filled(8, 0, fx.Int32)
                if const_expr(byte_qk and int8_qk)
                else c_zero_v8f32
            )
            if const_expr(seed is not None):
                zero = seed
            s_accs = [zero for _ in range(NUM_S_ACCS)]
            for ks in range_constexpr(D_CHUNKS):
                k_col = fx.Int64(ks * 16) + klane * 8
                for acc in range_constexpr(NUM_S_ACCS):
                    k_row = lane16 + fx.Int64(acc * 16)
                    key = Vec(shared(k_row * STRIDE + k_col, 8, byte_qk).load())
                    if const_expr(byte_qk):
                        s_accs[acc] = wmma_qk8(key, query[ks], s_accs[acc])
                    else:
                        s_accs[acc] = wmma_acc(key, query[ks], s_accs[acc])
            if const_expr(byte_qk and int8_qk):
                for acc in range_constexpr(NUM_S_ACCS):
                    s_accs[acc] = s_accs[acc].to(fx.Float32)
            return flatten_scores(s_accs, num_s_accs=NUM_S_ACCS)

        def accumulate_v(o_accs, p_vals, v_pieces):
            if const_expr(SHARE_KV or TILT):
                gpu.barrier()
            if const_expr(FP8_V and not FUSED_SOFTMAX):
                # E4M3 values are exactly representable in BF16 for the PV WMMA.
                for i in range_constexpr(LOAD_BATCHES):
                    v_pieces[i] = v_pieces[i].to(fx.Float32).to(elem_dtype)
            if const_expr(FUSED_SOFTMAX):
                # Swap lane bits 3 and 4 for the WMMA fragment order.
                dst_lane = lane16 % 8 + lane16 // 8 * 16 + klane * 8
                for i in range_constexpr(NUM_V):
                    frag = wave + fx.Uint64(i * (BLOCK_SIZE // 32))
                    shared(
                        fx.Uint64(V_BASE * 2) + frag * 256 + dst_lane * 8, 8, 2
                    ).store(v_pieces[i])
            else:
                stage(v_pieces, V_BASE, V_WIDTH, V_PARTS)
            gpu.barrier()
            probs = []
            for i in range_constexpr(NUM_S_ACCS):
                values = [p_vals[i * 8 + j] for j in range(8)]
                if const_expr(FUSED_SOFTMAX):
                    probs.append(
                        Vec.from_elements(values, fx.Float32).to(fx.Float8E4M3FN)
                    )
                else:
                    probs.append(Vec.from_elements(values, fx.Float32).to(elem_dtype))

            # Issue the next LDS gather before consuming the current
            # fragments. Each half wave contributes eight adjacent keys.
            def read_v(step, dc):
                packs = []
                for part in range_constexpr(BLOCK_N // 32):
                    row = fx.Int64(part * 32 + step * 16) + klane * 8
                    offset = fx.Int64(V_BASE + dc * 16) + lane16 + row * STRIDE
                    if const_expr(FUSED_SOFTMAX):
                        frag_v = (part * 2 + step) * D_CHUNKS + dc
                        read = fx.Uint64(V_BASE * 2 + frag_v * 256) + (tid % 32) * 8
                        packs.append(Vec(shared(read, 8, 2).load()))
                    else:
                        elems = []
                        for j in range_constexpr(8):
                            elems.append(
                                fx.ptr_load(lds_kv + fx.Int32(offset + j * STRIDE))
                            )
                        packs.append(Vec.from_elements(elems, elem_dtype))
                return packs

            current = read_v(0, 0)
            for frag in range_constexpr(2 * D_CHUNKS):
                dc = frag % D_CHUNKS
                if const_expr(frag + 1 < 2 * D_CHUNKS):
                    upcoming = read_v((frag + 1) // D_CHUNKS, (frag + 1) % D_CHUNKS)
                for part in range_constexpr(BLOCK_N // 32):
                    index = part * 2 + frag // D_CHUNKS
                    if const_expr(FUSED_SOFTMAX):
                        o_accs[dc] = wmma_pv8(current[part], probs[index], o_accs[dc])
                    else:
                        o_accs[dc] = wmma_acc(current[part], probs[index], o_accs[dc])
                if const_expr(frag + 1 < 2 * D_CHUNKS):
                    current = upcoming

            if const_expr(SHARE_KV or TILT):
                gpu.barrier()
            return o_accs

        def advance(state, kv_block_start, pooled, stop=None):
            m_running, l_running = state[0], state[1]
            o_accs = [state[2 + i] for i in range_constexpr(D_CHUNKS)]
            if const_expr(pooled):
                pieces = fetch(global_ptr(MeanK, QK_DTYPE), kv_block_start, True)
            elif const_expr(BUFFER_K):
                pieces = fetch_buffer(k_resource, kv_block_start)
            else:
                pieces = fetch(k_ptr, kv_block_start)
            if const_expr(BUFFER_K):
                stage(pieces, 0, V_WIDTH, V_PARTS)
            else:
                stage(pieces, 0, VEC_WIDTH, 1, SCALED_QK)
            gpu.barrier()
            if const_expr(pooled and FUSED_SOFTMAX):
                v_pieces = fetch_v(kv_block_start, True)
            elif const_expr(pooled):
                v_pieces = fetch(global_ptr(MeanV, V_DTYPE), kv_block_start, True)
            elif const_expr(SPARSE):
                v_pieces = fetch_v(kv_block_start)
            else:
                v_pieces = [
                    state[2 + D_CHUNKS + i]
                    for i in range_constexpr(
                        NUM_V if FUSED_SOFTMAX else LOAD_BATCHES * V_PARTS
                    )
                ]

            # Seed QK with the row offset in accumulator units. With INT8
            # the accumulator is integral, so apply the bias after the dot.
            if const_expr(FUSED_SOFTMAX):
                # A sparse row can begin at any selected column. Use the
                # accumulated mass to identify its first nonempty step.
                first_tile = (
                    l_running == c_zero_f
                    if const_expr(SPARSE)
                    else fx.Int64(kv_block_start) == fx.Int64(0)
                )
                anchor = first_tile.select(c_zero_f, m_running)
            if const_expr(prescale_q):
                # Q already carries the log2 scale. Seed WMMA in those units.
                init = fx.Float32(126.94202) - anchor
                seed = Vec.from_elements([init], fx.Float32).broadcast_to(8)
                s_raw = scores(q_b_packs, SCALED_QK, seed)
            elif const_expr(FUSED_SOFTMAX and not int8_qk):
                den = (
                    _fmax(score_scale, c_zero_f - score_scale) < fx.Float32(1.0e-20)
                ).select(c_one_f, score_scale)
                init = (fx.Float32(126.94202) - anchor) / (den * c_sm_scale_log2e)
                seed = Vec.from_elements([init], fx.Float32).broadcast_to(8)
                s_raw = scores(q_b_packs, SCALED_QK, seed)
                for r in range_constexpr(NUM_S_VALS):
                    s_raw[r] = (
                        _fmax(score_scale, c_zero_f - score_scale) < fx.Float32(1.0e-20)
                    ).select(init, s_raw[r] * score_scale)
            else:
                s_raw = scores(q_b_packs, SCALED_QK)
            if const_expr(FUSED_SOFTMAX and int8_qk):
                bias_i = (fx.Float32(126.94202) - anchor) / c_sm_scale_log2e
                for r in range_constexpr(NUM_S_VALS):
                    s_raw[r] = fx.math.fma(s_raw[r], score_scale, bias_i)
            elif const_expr(PRE_SCALE and not FUSED_SOFTMAX):
                for r in range_constexpr(NUM_S_VALS):
                    s_raw[r] = s_raw[r] * score_scale
            if const_expr(pooled):
                if const_expr(JENSEN):
                    # Reuse the K tile after all waves finish QK.
                    var_type = fx.Float8E4M3FN if const_expr(SCALED_QK) else elem_dtype
                    var = fetch(global_ptr(Variance, var_type), kv_block_start, True)
                    if const_expr(SCALED_QK):
                        for i in range_constexpr(LOAD_BATCHES):
                            var[i] = var[i].to(fx.Float32).to(elem_dtype)
                    gpu.barrier()
                    stage(var, 0, VEC_WIDTH, 1)
                    gpu.barrier()
                    squared = []
                    for ks in range_constexpr(D_CHUNKS):
                        qf = Vec(q_b_packs[ks]).to(fx.Float32)
                        squared.append(Vec(qf * qf).to(elem_dtype))
                    correction = scores(squared)
                    if const_expr(SCALED_QK):
                        weight = (
                            fx.Float32(0.5 * var_divisor) * score_scale * score_scale
                        )
                    else:
                        weight = fx.Float32(0.5 * scale * scale)
                    for r in range_constexpr(NUM_S_VALS):
                        s_raw[r] = s_raw[r] + weight * correction[r]
                # Bits set in sol_prepare mark the columns already evaluated exactly.
                pitch = ((cols + KV_TILE - 1) // KV_TILE) * (KV_TILE // 32)
                base = fx.Int64(row_id) * pitch + kv_block_start // 32
                full_bias = fx.Float32(math.log(KV_TILE))
                if const_expr(TAIL_MASK):
                    last_size = fx.Int64(n64) - (cols - 1) * KV_TILE
                    # rocdl.log is base 2, but pre-scaled scores use natural logs.
                    last_bias = fx.Float32(
                        fx.rocdl.log(T.f32, fx.Float32(last_size).ir_value())
                    ) * fx.Float32(LN2)
                else:
                    last_bias = full_bias
                for group in range_constexpr(BLOCK_N // 32):
                    # A 32-column range may end halfway through this 64-column tile.
                    if const_expr(RANGE_COLS > 0):
                        live = kv_block_start + group * 32 < stop
                        word = lut_read(Bitmap, live.select(base + group, base))
                    else:
                        word = lut_read(Bitmap, base + group)
                    for j in range_constexpr(16):
                        bit = fx.Int64(klane) * 8 + (j // 8) * 16 + j % 8
                        col = kv_block_start + group * 32 + bit
                        skip = (((word >> bit) & 1) != fx.Int64(0)) | (col >= stop)
                        bias = (col == cols - 1).select(last_bias, full_bias)
                        r = group * 16 + j
                        s_raw[r] = skip.select(c_neg_inf, s_raw[r] + bias)
            elif const_expr(MASK_BOUNDARY):
                if const_expr(BLOCK_CAUSAL or (CAUSAL and SPLIT)):
                    boundary = first
                    cutoff = last_key
                else:
                    boundary = tile * BLOCK_M if const_expr(CAUSAL) else n64
                    cutoff = fx.Int32(q_row)
                if fx.Int64(kv_block_start) + fx.Int64(BLOCK_N) > fx.Int64(boundary):
                    s_raw = mask_scores(
                        s_raw,
                        kv_block_start,
                        klane,
                        cutoff,
                        n64,
                        c_neg_inf,
                        num_s_accs=NUM_S_ACCS,
                        causal=CAUSAL,
                    )
            elif const_expr(TAIL_MASK):
                s_raw = mask_scores(
                    s_raw,
                    kv_block_start,
                    klane,
                    fx.Int32(q_row),
                    n64,
                    c_neg_inf,
                    num_s_accs=NUM_S_ACCS,
                    causal=False,
                )

            local_max = s_raw[0]
            for r in range_constexpr(NUM_S_VALS - 1):
                local_max = _fmax(local_max, s_raw[r + 1])
            peer_max = reduction_peer(local_max)
            row_max = _fmax(local_max, peer_max)
            if const_expr(FUSED_SOFTMAX):
                # Frozen base-2 reference and whole-bit rollback, adapted
                # from arXiv:2611.09225, Sec. 4 for unscaled RDNA4 WMMA.
                top = row_max * c_sm_scale_log2e - fx.Float32(126.94202)
                shift_m = (first_tile | (top > fx.Float32(32.0))).select(
                    fx.Float32(fx.math.ceil(top)), c_zero_f
                )
                m_new_raw = anchor + shift_m
                # Carry both sums in this tile's units. Bounding the shift
                # at -48 keeps the previous numerator in FP32 range even
                # for 2**31 keys, 32 bits of growth and |V| up to 448.
                log_tile = _fmax(
                    fx.Float32(-40.0), fx.Float32(fx.math.ceil(top)) - shift_m
                ) - fx.Float32(8.0)
                prior = state[SHIFT_INDEX]
                corr = fx.exp2(
                    prior - log_tile - _fmax(c_zero_f, shift_m), fastmath="fast"
                )
                # A whole bit of log2 scale is 128 BF16 codes. Combine the
                # tile scale and rollback before rounding the BF16 proxy.
                adjust = fx.Float32(0.5) - (shift_m + log_tile) * fx.Float32(128.0)
                factor = c_sm_scale_log2e * fx.Float32(128.0)
                p_vals = []
                for r in range_constexpr(NUM_S_VALS):
                    code = fx.math.fma(s_raw[r], factor, adjust)
                    bits = fx.Int32(_fmax(c_zero_f, code))
                    p_vals.append((bits << fx.Int32(16)).bitcast(fx.Float32))
                # Multiply the same rounded P by ones for the denominator.
                sums = c_zero_v8f32
                ones = Vec.filled(8, 1.0, fx.Float32).to(fx.Float8E4M3FN)
                for part in range_constexpr(NUM_S_ACCS):
                    vals = [p_vals[part * 8 + j] for j in range(8)]
                    prob = Vec.from_elements(vals, fx.Float32).to(fx.Float8E4M3FN)
                    sums = wmma_pv8(ones, prob, sums)
                l_new = l_running * corr + fx.Float32(sums[0])
                for dc in range_constexpr(D_CHUNKS):
                    o_accs[dc] = o_accs[dc] * corr
                o_accs = accumulate_v(o_accs, p_vals, v_pieces)
            else:
                m_new_raw = _fmax(m_running, row_max)

                diff_m_raw = m_running - m_new_raw
                diff_m_scaled = diff_m_raw * c_sm_scale_log2e
                corr = fx.exp2(diff_m_scaled, fastmath="fast")

                scaled_max = c_sm_scale_log2e * m_new_raw
                neg_scaled_max = c_zero_f - scaled_max

                p_vals = []
                local_sum = c_zero_f
                for r in range_constexpr(NUM_S_VALS):
                    diff = fx.math.fma(s_raw[r], c_sm_scale_log2e, neg_scaled_max)
                    p = fx.exp2(diff, fastmath="fast")
                    p_vals.append(p)
                    local_sum = local_sum + p

                peer_sum = reduction_peer(local_sum)
                tile_sum = local_sum + peer_sum
                l_corr = corr * l_running
                l_new = l_corr + tile_sum

                corr_vec = Vec.from_elements([corr], fx.Float32).broadcast_to(8)
                for dc in range_constexpr(D_CHUNKS):
                    o_accs[dc] = o_accs[dc] * corr_vec

                o_accs = accumulate_v(o_accs, p_vals, v_pieces)
            if const_expr(pooled and TILT):
                # Retain the pooled probabilities. Each plane only changes V.
                for plane, prev in range(
                    fx.Int64(1), fx.Int64(tilt_rank) + 1, fx.Int64(1), init=o_accs
                ):
                    offset = fx.Int64(plane) * fx.Int64(plane_stride)
                    a_ptr = fx.add_offset(global_ptr(MeanK, QK_DTYPE), offset)
                    b_ptr = fx.add_offset(global_ptr(MeanV, V_DTYPE), offset)
                    a_pieces = fetch(a_ptr, kv_block_start, True)
                    stage(a_pieces, 0, VEC_WIDTH, 1, SCALED_QK)
                    gpu.barrier()
                    b_pieces = fetch(b_ptr, kv_block_start, True)
                    projection = scores(q_b_packs, SCALED_QK)
                    weights = []
                    for r in range_constexpr(NUM_S_VALS):
                        weights.append(p_vals[r] * projection[r] * tilt_gain)
                    tilted = yield accumulate_v(
                        [prev[i] for i in range_constexpr(D_CHUNKS)], weights, b_pieces
                    )
                o_accs = tilted
            updates = [m_new_raw, l_new] + o_accs
            if const_expr(not SPARSE):
                # The buffer bound handles the last prefetch. For flat
                # loads redirect it to the start of the sequence.
                following = fx.Int64(kv_block_start) + fx.Int64(BLOCK_N)
                if const_expr(not BUFFER_V):
                    following = (following < fx.Int64(n64)).select(
                        following, fx.Int64(0)
                    )
                updates += fetch_v(following)
            if const_expr(FUSED_SOFTMAX):
                updates.append(log_tile)
            return updates

        init_args = [c_zero_f if const_expr(FUSED_SOFTMAX) else c_neg_inf, c_zero_f] + [
            c_zero_v8f32 for _ in range(D_CHUNKS)
        ]
        if const_expr(not SPARSE):
            init_args += fetch_v(fx.Int64(0))
        if const_expr(FUSED_SOFTMAX):
            init_args.append(c_zero_f)
        if const_expr(RANGE_COLS > 0):
            pitch = ((cols + KV_TILE - 1) // KV_TILE) * (KV_TILE // 32)
            bitmap_row = fx.Int64(row_id) * pitch
            # Carry the merged FP32 state and the next sorted LUT offset.
            for segment, merged in range(
                fx.Int64(0), cols, fx.Int64(RANGE_COLS), init=init_args + [fx.Int64(0)]
            ):
                lo = fx.Int64(segment)
                hi = (lo + RANGE_COLS < cols).select(lo + RANGE_COLS, cols)
                cursor = merged[2 + D_CHUNKS]
                for j0, pos in range(lo, hi, fx.Int64(32), init=[cursor]):
                    bits = fx.Int32(lut_read(Bitmap, bitmap_row + fx.Int64(j0) // 32))
                    next_pos = yield [pos[0] + fx.Int64(fx.ctpop(bits))]
                total = valid.select(count, fx.Int64(0))
                stop = (next_pos < total).select(next_pos, total)
                for i, state in range(
                    cursor * PARTS, stop * PARTS, fx.Int64(1), init=init_args
                ):
                    col = lut_read(Indices, first + fx.Int64(i) // PARTS)
                    ok = (col >= lo) & (col < hi)
                    start = (
                        ok.select(col, lo) * KV_TILE + (fx.Int64(i) % PARTS) * BLOCK_N
                    )
                    exact = yield advance(state, start, False)
                end = (stop - cursor == hi - lo).select(lo, hi)
                for j, state in range(lo, end, fx.Int64(BLOCK_N), init=exact):
                    local = yield advance(state, fx.Int64(j), True, hi)
                peak = _fmax(merged[0], local[0])
                prev = fx.exp2((merged[0] - peak) * c_sm_scale_log2e, fastmath="fast")
                curr = fx.exp2((local[0] - peak) * c_sm_scale_log2e, fastmath="fast")
                updates = [peak, merged[1] * prev + local[1] * curr]
                left = Vec.from_elements([prev], fx.Float32).broadcast_to(8)
                right = Vec.from_elements([curr], fx.Float32).broadcast_to(8)
                for dc in range_constexpr(D_CHUNKS):
                    updates.append(merged[2 + dc] * left + local[2 + dc] * right)
                result = yield updates + [stop]
        else:
            for step, state in range(fx.Int64(0), steps, fx.Int64(1), init=init_args):
                if const_expr(SPARSE):
                    col = lut_read(Indices, first + step // PARTS)
                    valid_col = (col >= fx.Int64(0)) & (col < cols)
                    kv_block_start = (
                        valid_col.select(col, fx.Int64(0)) * KV_TILE
                        + (step % PARTS) * BLOCK_N
                    )
                else:
                    kv_block_start = step * BLOCK_N

                result = yield advance(state, kv_block_start, False)

            if const_expr(SOL):
                # The second pass continues the exact pass's row state.
                end = (valid & (count == cols)).select(fx.Int64(0), cols)
                for start, state in range(
                    fx.Int64(0), end, fx.Int64(BLOCK_N), init=result
                ):
                    corrected = yield advance(state, fx.Int64(start), True, cols)
                result = corrected

        denom = result[1]
        if const_expr((SPARSE and not SOL) or HAS_LENGTHS or THD or SPLIT):
            denom = (steps == fx.Int64(0)).select(c_one_f, denom)
        if const_expr(BLOCK_CAUSAL or (CAUSAL and SPLIT)):
            if const_expr(SPLIT):
                empty = (remaining <= fx.Int64(0)) | (steps == fx.Int64(0))
            else:
                empty = pos < fx.Int64(0)
            denom = empty.select(c_one_f, denom)
            inverse = empty.select(c_zero_f, c_one_f / denom)
        else:
            inverse = c_one_f / denom
        if const_expr(FP8_V):
            # Exact and pooled V share the same per-tensor scale.
            descale = global_view(
                global_ptr(VScale, fx.Float32), fx.Int64(0), 1
            ).load()[0]
            inverse = inverse * fx.Float32(descale)

        inv = Vec.from_elements([inverse], fx.Float32).broadcast_to(8)
        if q_in_bounds:
            for dc in range_constexpr(D_CHUNKS):
                out = Vec(result[2 + dc] * inv)
                if const_expr(not SPLIT):
                    out = out.to(elem_dtype)
                global_view(o_ptr, out_offset + dc * 16 + klane * 8, 8).store(out)

        if const_expr(RETURN_LSE):
            log_sum = fx.Float32(fx.rocdl.log(T.f32, fx.Float32(denom).ir_value()))
            lse = (
                (
                    result[0] + result[SHIFT_INDEX]
                    if const_expr(FUSED_SOFTMAX)
                    else result[0] * c_sm_scale_log2e
                )
                + log_sum
            ) * fx.Float32(LN2)
            if const_expr((SPARSE and not SOL) or HAS_LENGTHS or THD or SPLIT):
                lse = (steps == fx.Int64(0)).select(c_neg_inf, lse)
            if const_expr(BLOCK_CAUSAL or (CAUSAL and SPLIT)):
                lse = empty.select(c_neg_inf, lse)
            if q_in_bounds & (klane == fx.Uint64(0)):
                offset = lse_start + q_row
                global_view(global_ptr(LSE, fx.Float32), offset, 1).store(
                    Vec.from_elements([lse], fx.Float32)
                )

    @flyc.jit
    def launch(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        VScale: fx.Pointer,
        QScale: fx.Pointer,
        KScale: fx.Pointer,
        O: fx.Pointer,
        LSE: fx.Pointer,
        Indices: fx.Pointer,
        Lengths: fx.Pointer,
        Order: fx.Pointer,
        Starts: fx.Pointer,
        Counts: fx.Pointer,
        MeanK: fx.Pointer,
        MeanV: fx.Pointer,
        Bitmap: fx.Pointer,
        Variance: fx.Pointer,
        Tilt: fx.Pointer,
        tilt_rank: fx.Int32,
        plane_stride: fx.Int32,
        capacity: fx.Int32,
        batch_size: fx.Int32,
        m: fx.Int32,
        n: fx.Int32,
        stream: fx.Stream,
    ):
        extent = n if const_expr(THD) else m
        tiles = (fx.Uint64(extent) + BLOCK_M - 1) // BLOCK_M
        if const_expr(ORDERED):
            tiles = ((fx.Uint64(m) + Q_TILE - 1) // Q_TILE) * (Q_TILE // BLOCK_M)
        grid = fx.Uint64(batch_size) * NUM_HEADS * tiles * kv_splits
        attrs = {
            "rocdl.waves_per_eu": waves,
            "rocdl.flat_work_group_size": f"{BLOCK_SIZE},{BLOCK_SIZE}",
            "passthrough": [
                ["denormal-fp-math-f32", "preserve-sign,preserve-sign"],
                ["no-nans-fp-math", "true"],
                ["unsafe-fp-math", "true"],
            ],
        }
        op = mha_v4_kernel(
            Q,
            K,
            V,
            VScale,
            QScale,
            KScale,
            O,
            LSE,
            Indices,
            Lengths,
            Order,
            Starts,
            Counts,
            MeanK,
            MeanV,
            Bitmap,
            Variance,
            Tilt,
            tilt_rank,
            plane_stride,
            capacity,
            m,
            n,
            value_attrs=attrs,
        )
        op.launch(grid=(grid, 1, 1), block=(BLOCK_SIZE, 1, 1), stream=stream)

    launch.compile_hints = {
        "fast_fp_math": True,
        "unsafe_fp_math": True,
        "llvm_options": {"enable-post-misched": SHARE_KV, "lsr-drop-solution": True},
    }
    return launch
