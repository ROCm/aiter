# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL QSA sparse paged GQA decode: BLOCK_N=32 over four waves (gfx950).

The tile follows the live Triton decode kernel. One workgroup owns
``(row, kv_head, split)`` and walks its tiles with no cross-tile
pipelining: each tile resolves its indices and pages, then issues the whole
K and V gather before the first wait, each wave fetching eight tokens.
K and V get separate LDS regions. Every wave computes the full QK, so
softmax stays in registers with no cross-wave reduction, and PV splits D
across the four waves. Q is loaded once per workgroup and shared through
LDS. Splits write the partials the shared split merge reduces.

Host dispatch lives in ``aiter.ops.flydsl.qsa_paged``.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import (
    BFloat16,
    Float32,
    Int32,
    Int64,
    fastmath,
    gpu,
    range_constexpr,
)
from flydsl.expr import math as fxmath

from aiter.ops.flydsl.kernels.kernels_common import (
    LOG2E,
    ceildiv,
    div_nonneg,
    kernel_signature,
)
from aiter.ops.flydsl.kernels.qsa.sparse_gqa import (
    _DECODE_BANDS_WIDE,
    _NEG_INF,
    _build_merge_kernel,
    _merge_slice,
)
from aiter.ops.flydsl.kernels.tensor_shim import buf_base_i64, buf_copy_atom

_BLOCK_N = 32
_THREADS = 256
_NUM_WAVES = _THREADS // 64
_TOKENS_PER_WAVE = _BLOCK_N // _NUM_WAVES
# Eight lanes share a token, so one gather instruction reads 128 contiguous
# bytes from each of eight token rows.
_LANES_PER_TOKEN = 64 // _TOKENS_PER_WAVE
_HEAD_DIM = 256
# Triton's split target: four workgroups per CU, at most 64 splits.
_WGS_PER_CU = 4
_MAX_SPLITS = 64
# 168 VGPRs, three waves per SIMD, as the Triton tile compiles.
_WAVES_PER_EU = 3
# sc0 nt, Triton's ``.cg`` on the K/V gathers.
_KV_CACHE_POLICY = 3


def _addr(t):
    """A tensor argument's device address (in a launch body)."""
    return Int64(fx.ptrtoint(fx.get_iter(t)))


def _decode_splits(
    rows: int, n_sel: int, n_kv_heads: int, head_dim: int, num_cus: int
) -> int | None:
    """Split count for this tile, or None when the launch keeps the ladder.

    Triton picks a power-of-two split count and cuts the selection into
    contiguous chunks of ``cdiv(n_sel, splits * 32)`` tiles, which leaves
    the tail splits empty. This keeps the chunk length and drops the empty
    splits, so every workgroup carries the same number of tiles, give or
    take one.
    """
    if head_dim != _HEAD_DIM:
        return None
    base = rows * n_kv_heads
    if base > _DECODE_BANDS_WIDE[-1]:
        return None
    target = max(1, _WGS_PER_CU * num_cus)
    if base >= target:
        splits = 1
    else:
        splits = 1 << (min(target // base, _MAX_SPLITS).bit_length() - 1)
    tiles = max(1, ceildiv(n_sel, _BLOCK_N))
    if base * tiles < num_cus:
        return tiles
    return ceildiv(tiles, ceildiv(tiles, splits))


def build_qsa_sparse_gqa_decode_module(
    n_q_heads: int,
    n_kv_heads: int,
    head_dim: int,
    page_size: int,
    n_splits: int,
    kv_strides: tuple[int, int, int] | None = None,
):
    if n_kv_heads < 1 or n_q_heads % n_kv_heads:
        raise ValueError(
            f"{n_q_heads} query heads do not group over {n_kv_heads} KV heads"
        )
    group_size = n_q_heads // n_kv_heads
    if group_size > 16:
        raise ValueError(f"group must fit one MFMA M dim, got {group_size}")
    if head_dim != _HEAD_DIM:
        raise ValueError(f"the decode tile is built for head_dim {_HEAD_DIM}")
    if page_size < 1:
        raise ValueError(f"page_size must be positive, got {page_size}")
    if n_splits < 1 or n_splits > 128:
        raise ValueError(f"n_splits must be in 1..128, got {n_splits}")
    dense_kv_strides = (
        page_size * n_kv_heads * head_dim,
        n_kv_heads * head_dim,
        head_dim,
    )
    if kv_strides is None:
        kv_strides = dense_kv_strides
    else:
        kv_strides = tuple(int(s) for s in kv_strides)
        if len(kv_strides) != 3 or any(s <= 0 or s % 8 for s in kv_strides):
            raise ValueError(
                f"kv_strides must be 3 positive multiples of 8, got {kv_strides}"
            )
    strided_kv = kv_strides != dense_kv_strides
    merge_slice = _merge_slice(head_dim)
    qk_steps = head_dim // 32
    q_load_steps = qk_steps // _NUM_WAVES
    gather_rounds = head_dim // (8 * _LANES_PER_TOKEN)
    wave_d = head_dim // _NUM_WAVES
    out_chunks = wave_d // 16

    @fx.struct
    class SharedStorage:
        k: fx.Array[BFloat16, _BLOCK_N * head_dim, 16]
        v: fx.Array[BFloat16, _BLOCK_N * head_dim, 16]
        q: fx.Array[BFloat16, 16 * head_dim, 16]
        live_masks: fx.Array[Int64, _NUM_WAVES, 8]

    @flyc.kernel(
        name="qsa_sparse_gqa_decode_"
        + kernel_signature(
            hq=n_q_heads,
            hk=n_kv_heads,
            d=head_dim,
            ps=page_size,
            bn=_BLOCK_N,
            blk=_THREADS,
            ns=n_splits,
            **({"kvs": "x".join(str(s) for s in kv_strides)} if strided_kv else {}),
        ),
        known_block_size=[_THREADS, 1, 1],
    )
    def split_kernel(
        token_to_req_p: Int64,
        q_p: Int64,
        indices_p: Int64,
        page_table_p: Int64,
        k_cache_p: Int64,
        v_cache_p: Int64,
        n_req: Int32,
        n_sel: Int32,
        partial_out_p: Int64,
        partial_lse_p: Int64,
        out_p: Int64,
        table_width: Int32,
        n_cache_blocks: Int32,
        rows: Int32,
        softmax_scale_log2: Float32,
    ):
        row = fx.block_idx.x
        kv_h = fx.block_idx.y
        split = fx.block_idx.z
        tid = fx.thread_idx.x
        zero = Int32(0)
        one = Int32(1)
        page = Int32(page_size)
        thread_coord = fx.idx2crd(tid, fx.make_layout((_NUM_WAVES, 64), (64, 1)))
        wave = Int32(thread_coord[0].unpack())
        lane = Int32(thread_coord[1].unpack())
        lane_m = lane % Int32(16)
        lane_kg = div_nonneg(lane, Int32(16))
        # This lane gathers token ``tok_row`` of each tile, D chunks
        # ``chunk0 + 8 * round``.
        tok_row = wave * Int32(_TOKENS_PER_WAVE) + div_nonneg(
            lane, Int32(_LANES_PER_TOKEN)
        )
        chunk0 = lane % Int32(_LANES_PER_TOKEN)

        vec_layout = fx.make_layout(8, 1)
        g_copy = buf_copy_atom(16, BFloat16)
        kv_copy = buf_copy_atom(16, BFloat16, cache_modifier=_KV_CACHE_POLICY)
        lds_copy = fx.make_copy_atom(fx.UniversalCopy128b(), BFloat16)
        pv_a_atom = fx.make_copy_atom(fx.rocdl.cdna4.LDSReadTrans(16, 64), BFloat16)
        # [pages, page, kv_heads, D] with unit D stride and span at most 4 GiB.
        kv_pages = max(1, (1 << 31) // kv_strides[0])
        kv_layout4 = fx.make_layout(
            (kv_pages, page_size, n_kv_heads, head_dim),
            (kv_strides[0], kv_strides[1], kv_strides[2], 1),
        )
        kv_ptr_ty = fx.PointerType.get(
            BFloat16.ir_type, address_space=fx.AddressSpace.Global, alignment=16
        )
        k_buf = fx.rocdl.make_buffer_tensor(
            fx.make_view(fx.inttoptr(kv_ptr_ty, k_cache_p), kv_layout4)
        )
        v_buf = fx.rocdl.make_buffer_tensor(
            fx.make_view(fx.inttoptr(kv_ptr_ty, v_cache_p), kv_layout4)
        )

        def flat_view(ptr, elem):
            ty = fx.PointerType.get(
                elem.ir_type,
                address_space=fx.AddressSpace.Global,
                alignment=elem.width // 8,
            )
            return fx.make_view(
                fx.inttoptr(ty, ptr), fx.make_layout((0x7FFFFFFF,), (1,))
            )

        t2r_buf = flat_view(token_to_req_p, fx.Int32)
        idx_buf = flat_view(indices_p, fx.Int32)
        pt_buf = flat_view(page_table_p, fx.Int32)
        out_buf = flat_view(out_p, BFloat16)
        pout_buf = flat_view(partial_out_p, Float32)
        plse_buf = flat_view(partial_lse_p, Float32)

        storage = fx.SharedAllocator().allocate(SharedStorage).peek()
        k_arr = storage.k
        v_arr = storage.v
        q_arr = storage.q
        live_masks = storage.live_masks.view(fx.make_layout(_NUM_WAVES, 1))

        qk_mma = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 32, BFloat16))
        qk_wave_mma = fx.make_tiled_mma(qk_mma, fx.make_layout((1, 1, 1), (0, 0, 0)))
        qk_q_copy = fx.make_tiled_copy_B(g_copy, qk_wave_mma).get_slice(lane)

        def qk_mfma(a_vec, b_vec, c_vec):
            qk_a = fx.make_rmem_tensor(fx.make_layout(8, 1), BFloat16)
            qk_b = fx.make_rmem_tensor(fx.make_layout(8, 1), BFloat16)
            qk_c = fx.make_rmem_tensor(fx.make_layout(4, 1), Float32)
            fx.memref_store_vec(a_vec, qk_a)
            fx.memref_store_vec(b_vec, qk_b)
            fx.memref_store_vec(c_vec, qk_c)
            fx.gemm(qk_mma, qk_c, qk_a, qk_b, qk_c)
            return fx.Vector(fx.memref_load_vec(qk_c))

        def kv_elem(n, d0):
            """Element offset of ``(token n, dim d0)`` in a K or V tile.

            Rows are dense and each 16-byte chunk is XORed by a 4-bit code of
            ``n % 16``. Bit 3 alternates with the token, so the eight lanes of
            each token in a gather store land in disjoint bank halves; bits
            1:3 are distinct over eight aligned tokens, so the PV transpose
            read, four tokens by two chunks per row, is conflict-free; and
            all four bits are distinct over sixteen tokens, the QK read.
            """
            nl = n % Int32(16)
            code = (
                (nl % Int32(2)) * Int32(8)
                + (div_nonneg(nl, Int32(2)) % Int32(4)) * Int32(2)
                + div_nonneg(nl, Int32(8))
            )
            chunk = div_nonneg(d0, Int32(8)) ^ code
            return n * Int32(head_dim) + chunk * Int32(8) + d0 % Int32(8)

        def lds_store8(arr, elem, vec8):
            frag = fx.make_rmem_tensor(vec_layout, BFloat16)
            fx.memref_store_vec(vec8, frag)
            fx.copy(lds_copy, frag, fx.make_view(arr.ptr + elem, vec_layout))

        def lds_load8(arr, elem):
            frag = fx.make_rmem_tensor(vec_layout, BFloat16)
            fx.copy(lds_copy, fx.make_view(arr.ptr + elem, vec_layout), frag)
            return fx.Vector(fx.memref_load_vec(frag))

        req = t2r_buf[row]
        valid_req = (req >= zero) & (req < n_req)
        safe_req = valid_req.select(req, zero)

        # Each wave loads qk_steps / 4 K32 steps of the 16-row Q tile as MFMA
        # B fragments and publishes them (step, lane)-major. One descriptor
        # covers this row's live group, so the padding rows read zero.
        q_head = row * Int32(n_q_heads) + kv_h * Int32(group_size)
        q_ptr_ty = fx.PointerType.get(
            BFloat16.ir_type,
            address_space=fx.AddressSpace.Global,
            alignment=16,
        )
        q_group = fx.rocdl.make_buffer_tensor(
            fx.make_view(
                fx.inttoptr(
                    q_ptr_ty,
                    buf_base_i64(q_p) + Int64(q_head) * Int64(head_dim * 2),
                ),
                fx.make_layout((group_size, head_dim), (head_dim, 1)),
            ),
            max_size=False,
            num_records_bytes=group_size * head_dim * 2,
        )
        total_tiles = div_nonneg(n_sel + Int32(_BLOCK_N - 1), Int32(_BLOCK_N))
        tile_start = div_nonneg(split * total_tiles, Int32(n_splits))
        tile_end = div_nonneg((split + one) * total_tiles, Int32(n_splits))
        col_start = tile_start * Int32(_BLOCK_N)
        col_end = fx.min(tile_end * Int32(_BLOCK_N), n_sel)
        n_tiles = (tile_end > tile_start).select(tile_end - tile_start, zero)

        def load_index(t):
            col_i = col_start + t * Int32(_BLOCK_N) + tok_row
            in_col = col_i < col_end
            return idx_buf[row * n_sel + in_col.select(col_i, zero)]

        def load_page(tok):
            safe_tok = (tok >= zero).select(tok, zero)
            lp = div_nonneg(safe_tok, page)
            lp_live = lp < table_width
            return pt_buf[safe_req * table_width + lp_live.select(lp, zero)]

        # Overlap tile 0 and tile 1 index loads with the prologue Q gather.
        q_frags = []
        for j in range_constexpr(q_load_steps):
            q_step = wave * Int32(q_load_steps) + Int32(j)
            q_tile = fx.make_view(
                fx.get_iter(q_group) + q_step * Int32(32),
                fx.make_layout((16, 32), (head_dim, 1)),
            )
            q_src = qk_q_copy.partition_S(q_tile)
            q_frag = fx.make_fragment_like(q_src)
            fx.copy(g_copy, q_src, q_frag)
            q_frags.append(q_frag)
        tok0 = load_index(zero)
        tok1 = load_index(one)
        for j in range_constexpr(q_load_steps):
            q_step = wave * Int32(q_load_steps) + Int32(j)
            lds_store8(
                q_arr,
                (q_step * Int32(64) + lane) * Int32(8),
                fx.Vector(fx.memref_load_vec(q_frags[j])),
            )
        # Overlap tile 0 page_table load with the Q LDS barrier and reads.
        phys0 = load_page(tok0)
        gpu.barrier()
        q_regs = [
            lds_load8(q_arr, (Int32(ks * 64) + lane) * Int32(8))
            for ks in range_constexpr(qk_steps)
        ]

        # See ``_NEG_INF``. The carried max stays -inf until a finite score
        # arrives; ``m_exp`` below is only the exponent base.
        neg_inf = Float32(_NEG_INF)
        zero_f = Float32(0.0)
        zeros8 = fx.Vector.filled(8, 0.0, BFloat16)
        init_acc = [fx.Vector.filled(4, 0.0, Float32) for _ in range(out_chunks)]
        init_acc.append(neg_inf)
        init_acc.append(zero_f)
        init_acc.extend([tok0, tok1, phys0])

        for tile64, state in range(0, n_tiles, 1, init=init_acc):
            t = Int32(tile64)
            tok = Int32(state[out_chunks + 2])
            tok_n1 = Int32(state[out_chunks + 3])
            phys = Int32(state[out_chunks + 4])
            col_i = col_start + t * Int32(_BLOCK_N) + tok_row
            in_col = col_i < col_end
            safe_tok = (tok >= zero).select(tok, zero)
            lp = div_nonneg(safe_tok, page)
            page_off = safe_tok - lp * page
            lp_live = lp < table_width
            phys_live = (phys >= zero) & (phys < n_cache_blocks)
            live = valid_req & in_col & (tok >= zero) & lp_live & phys_live
            safe_phys = phys_live.select(phys, zero)

            # The whole tile's K and V are in flight before the first wait.
            gathered = []
            for kv in (k_buf, v_buf):
                kv_row = fx.logical_divide(
                    fx.slice(kv, (safe_phys, page_off, kv_h, None)), vec_layout
                )
                for gr in range_constexpr(gather_rounds):
                    src = fx.slice(
                        kv_row, (None, chunk0 + Int32(gr * _LANES_PER_TOKEN))
                    )
                    frag = fx.make_fragment_like(src)
                    fx.copy(kv_copy, src, frag)
                    gathered.append(frag)

            # Every wave's QK and PV reads of the previous tile are done.
            gpu.barrier()
            for gr in range_constexpr(gather_rounds):
                d0 = (chunk0 + Int32(gr * _LANES_PER_TOKEN)) * Int32(8)
                vec8 = fx.Vector(fx.memref_load_vec(gathered[gr]))
                lds_store8(k_arr, kv_elem(tok_row, d0), live.select(vec8, zeros8))
            # ballot has no stable export. The i64 result is the wave64 mask.
            live_masks[wave] = Int64(fx.rocdl.ballot(Int64.ir_type, live))
            gpu.barrier()
            # Issue next-tile page_table and +2 index loads so they hide behind
            # this tile's QK, softmax, and PV.
            tok_n2 = load_index(t + Int32(2))
            phys_n1 = load_page(tok_n1)

            # K @ Q^T keeps the C fragment token-major per lane: lane holds
            # tokens ng*16 + lane_kg*4 + i for head lane_m, which is the PV
            # B fragment as it stands. Batch each ng's LDS reads before its
            # MFMAs so LLVM does not serialize ds_read -> lgkmcnt(0) -> mfma.
            qk_accs = []
            for ng in range_constexpr(2):
                n_tok = Int32(ng * 16) + lane_m
                k_vecs = [
                    lds_load8(
                        k_arr, kv_elem(n_tok, Int32(ks * 32) + lane_kg * Int32(8))
                    )
                    for ks in range_constexpr(qk_steps)
                ]
                fx.rocdl.sched_barrier(0)
                acc4 = fx.Vector.filled(4, 0.0, Float32)
                for ks in range_constexpr(qk_steps):
                    acc4 = qk_mfma(k_vecs[ks], q_regs[ks], acc4)
                qk_accs.append(acc4)

            m_prev = Float32(state[out_chunks])
            l_prev = Float32(state[out_chunks + 1])
            tile_max = neg_inf
            scores = []
            score_lives = []
            for ng in range_constexpr(2):
                # Token ng*16 + lane_kg*4 + i was gathered by wave
                # ng*2 + lane_kg//2, from lane ((lane_kg%2)*4 + i) * 8.
                sub_bits = Int64(
                    live_masks[Int32(ng * 2) + div_nonneg(lane_kg, Int32(2))]
                )
                sc = []
                lives = []
                for i in range_constexpr(4):
                    bit = ((lane_kg % Int32(2)) * Int32(4) + Int32(i)) * Int32(
                        _LANES_PER_TOKEN
                    )
                    score_live = ((sub_bits >> Int64(bit)) & Int64(1)) != Int64(0)
                    score = qk_accs[ng][i] * softmax_scale_log2
                    score = score_live.select(score, neg_inf)
                    sc.append(score)
                    lives.append(score_live)
                    tile_max = fx.max(tile_max, score, fastmath="nnan")
                scores.append(sc)
                score_lives.append(lives)
            tile_peer = fx.gpu.shuffle_xor(tile_max, 32, 64)
            tile_max = fx.max(tile_max, tile_peer, fastmath="nnan")
            tile_peer = fx.gpu.shuffle_xor(tile_max, 16, 64)
            tile_max = fx.max(tile_max, tile_peer, fastmath="nnan")
            m_new = fx.max(m_prev, tile_max, fastmath="nnan")
            # ninf folds `x == -inf` to false. The persisted max stays -inf
            # on a fully masked row; exp2 subtracts the finite stand-in.
            with fastmath(None):
                row_alive = m_new > neg_inf
                hist_empty = m_prev == neg_inf
            m_exp = row_alive.select(m_new, zero_f)
            m_prev_exp = hist_empty.select(m_exp, m_prev)
            alpha = hist_empty.select(zero_f, fxmath.exp2(m_prev_exp - m_exp))
            # A zero denominator has nothing to carry.
            alpha = (l_prev == zero_f).select(zero_f, alpha)
            p_sum = Float32(0.0)
            p_i32s = []
            for ng in range_constexpr(2):
                probs = []
                for i in range_constexpr(4):
                    live_score = score_lives[ng][i].select(scores[ng][i], m_exp)
                    p = score_lives[ng][i].select(
                        fxmath.exp2(live_score - m_exp), zero_f
                    )
                    p_sum = p_sum + p
                    probs.append(p)
                # cvt_pk_bf16_f32 has no stable export.
                p_i32s.append(Int32(fx.rocdl.cvt_pk_bf16_f32(probs[0], probs[1])))
                p_i32s.append(Int32(fx.rocdl.cvt_pk_bf16_f32(probs[2], probs[3])))
            p_vec8 = fx.Vector.from_elements(p_i32s, Int32).bitcast(BFloat16)
            p_peer = fx.gpu.shuffle_xor(p_sum, 32, 64)
            p_sum = p_sum + p_peer
            p_peer = fx.gpu.shuffle_xor(p_sum, 16, 64)
            p_sum = p_sum + p_peer
            l_new = l_prev * alpha + p_sum
            alpha4 = fx.Vector.from_elements([alpha], Float32).broadcast_to(4)

            for gr in range_constexpr(gather_rounds):
                d0 = (chunk0 + Int32(gr * _LANES_PER_TOKEN)) * Int32(8)
                vec8 = fx.Vector(fx.memref_load_vec(gathered[gather_rounds + gr]))
                lds_store8(v_arr, kv_elem(tok_row, d0), live.select(vec8, zeros8))
            gpu.barrier()

            # V @ P^T on this wave's D quarter using 16x16x32 BF16 MFMA.
            # ds_read_tr16 transposes a 16-lane x 4-bf16 footprint; packing the
            # two ng halves matches p_vec8's identical K permutation.
            v_frags = []
            for c in range_constexpr(out_chunks):
                d_base = wave * Int32(wave_d) + Int32(c * 16)
                src_d = d_base + (lane_m % Int32(4)) * Int32(4)
                pair = []
                for ng in range_constexpr(2):
                    src_n = (
                        Int32(ng * 16)
                        + lane_kg * Int32(4)
                        + div_nonneg(lane_m, Int32(4))
                    )
                    a_frag = fx.make_rmem_tensor(fx.make_layout(4, 1), BFloat16)
                    fx.copy(
                        pv_a_atom,
                        fx.make_view(
                            v_arr.ptr + kv_elem(src_n, src_d), fx.make_layout(4, 1)
                        ),
                        a_frag,
                    )
                    pair.append(fx.Vector(fx.memref_load_vec(a_frag)).bitcast(Int32))
                v_frags.append(pair)
            fx.rocdl.sched_barrier(0)
            next_acc = []
            for c in range_constexpr(out_chunks):
                acc4 = fx.Vector(state[c]) * alpha4
                v0, v1 = v_frags[c]
                v_vec8 = fx.Vector.from_elements(
                    [v0[0], v0[1], v1[0], v1[1]], Int32
                ).bitcast(BFloat16)
                next_acc.append(qk_mfma(v_vec8, p_vec8, acc4))
            results = yield next_acc + [m_new, l_new, tok_n1, tok_n2, phys_n1]

        m_final = Float32(results[out_chunks])
        l_final = Float32(results[out_chunks + 1])
        # PV C keeps one query head on lane_m and four contiguous D rows in
        # each VGPR vector. Store that fragment directly.
        if lane_m < Int32(group_size):
            head = kv_h * Int32(group_size) + lane_m
            has = l_final > Float32(0.0)
            for c in range_constexpr(out_chunks):
                d_base = wave * Int32(wave_d) + Int32(c * 16)
                for i in range_constexpr(4):
                    d = d_base + lane_kg * Int32(4) + Int32(i)
                    value = has.select(fx.Vector(results[c])[i] / l_final, zero_f)
                    if n_splits == 1:
                        out_buf[
                            (row * Int32(n_q_heads) + head) * Int32(head_dim) + d
                        ] = value.to(BFloat16)
                    else:
                        pout_buf[
                            ((split * rows + row) * Int32(n_q_heads) + head)
                            * Int32(head_dim)
                            + d
                        ] = value
        # Every wave holds the same max and sum; wave 0 stores the LSE.
        if (
            n_splits > 1
            and wave == zero
            and lane_kg == zero
            and lane_m < Int32(group_size)
        ):
            head = kv_h * Int32(group_size) + lane_m
            has = l_final > Float32(0.0)
            # log(0) and -inf + log are poison under ninf. An empty split
            # stores -inf, and both operands of the log-sum are finite
            # on that path.
            lse_m = has.select(m_final, zero_f)
            lse_den = has.select(l_final, Float32(1.0))
            lse = has.select(
                lse_m + fxmath.log(lse_den) * Float32(LOG2E),
                neg_inf,
            )
            plse_buf[(split * rows + row) * Int32(n_q_heads) + head] = lse

    merge_kernel = _build_merge_kernel(n_splits, head_dim)

    @flyc.jit
    def launch(
        q: fx.Tensor,
        k_cache: fx.Tensor,
        v_cache: fx.Tensor,
        indices: fx.Tensor,
        page_table: fx.Tensor,
        token_to_req: fx.Tensor,
        partial_out: fx.Tensor,
        partial_lse: fx.Tensor,
        out: fx.Tensor,
        n_sel: Int32,
        n_req: Int32,
        table_width: Int32,
        n_cache_blocks: Int32,
        softmax_scale_log2: Float32,
        rows: Int32,
        kv_heads: Int32,
        n_heads: Int32,
        stream: fx.Stream,
    ):
        split_kernel(
            _addr(token_to_req),
            _addr(q),
            _addr(indices),
            _addr(page_table),
            _addr(k_cache),
            _addr(v_cache),
            n_req,
            n_sel,
            _addr(partial_out),
            _addr(partial_lse),
            _addr(out),
            table_width,
            n_cache_blocks,
            rows,
            softmax_scale_log2,
        ).launch(
            grid=(rows, kv_heads, n_splits),
            block=(_THREADS, 1, 1),
            stream=stream,
        )
        if n_splits > 1:
            merge_kernel(partial_out, partial_lse, out).launch(
                grid=(rows, n_heads, head_dim // merge_slice),
                block=(64, 1, 1),
                stream=stream,
            )

    launch.compile_hints = {
        "fast_fp_math": True,
        "unsafe_fp_math": True,
        "waves_per_eu": _WAVES_PER_EU,
        "llvm_options": {
            "amdgpu-kernarg-preload": True,
            "amdgpu-kernarg-preload-count": 32,
        },
    }
    return launch
