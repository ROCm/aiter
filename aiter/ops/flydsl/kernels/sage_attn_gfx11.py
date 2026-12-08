# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Sage attention forward for gfx11 (RDNA3 / RDNA3.5): INT8 Q K^T, 16-bit P V.

The inputs are what ``sage_quant`` produces for the Triton ``fav3_sage`` path on
these parts: Q and K as int8 with one fp32 scale per (batch, head, block), the Q
block BLOCK_M rows and the K block BLOCK_N rows, ``softmax_scale * log2(e)``
folded into Q and K smoothed upstream; V as f16 / bf16 (gfx11 has no FP8 WMMA,
so V is passed through at 16 bits, as the Triton path does); O in the V type.

Computed transposed so that every lane owns one query row:

  S^T[key, q] = K[key, :] . Q[q, :]          (A = K from LDS, B = Q in VGPRs, IU8 WMMA)
  O^T[d, q]  += V^T[d, key] . P^T[key, q]    (A = V^T from LDS, B = P^T in VGPRs, f16 WMMA)

gfx11 WMMA takes v16 A/B operands (lanes 16-31 replicate lanes 0-15; the int8
operands are 16 bytes per lane) and puts lane L's accumulator element ``si`` at
D[2*si + L/16][L%16]. The query is therefore L%16 in both lane halves: the row
max needs one xor-16 exchange and the row sum stays per lane until the epilogue.

The scores are dequantized by ``q_scale[q block] * k_scale[kv tile]`` inside the
exp2 argument and the running max is kept in those (log2) units, so no further
softmax scale is applied. P is packed to the V type; l sums P in fp32.

Q/K/V/O are contiguous BSHD. Batch and both sequence lengths are runtime
values. Every batch slice gets its own bounds-checked buffer descriptor, so
loads past a sequence end return zero and stores past it are dropped; keys past
the end are additionally masked when the KV length can have a tail.
"""

import math as host_math

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from .tensor_shim import (
    _run_compiled,
    buf_base_i64,
    buf_copy_load,
    buf_copy_store,
    ptr_arg,
    ptr_buf_tensor,
)

WAVE_SIZE = 32
WMMA_MNK = 16
LDS_LIMIT_BYTES = 65536
NEG_BIG = -1.0e30  # finite: NEG_BIG - m stays finite, exp2 of it is exactly 0
_LN2 = host_math.log(2.0)

# K rows (int8) are padded by 16 bytes: every 16-byte row read of one WMMA
# operand stays 16-byte aligned and the 16 rows spread over the LDS banks.
# V^T rows (16-bit) are padded by 8 elements for the same reason.
K_PAD_BYTES = 16
V_PAD = 8


def sage_lds_bytes(head_dim, block_n, double_buffer):
    """LDS footprint of one configuration (int8 K tile + 16-bit V^T tile, times buffers)."""
    one = block_n * (head_dim + K_PAD_BYTES) + head_dim * (block_n + V_PAD) * 2
    return one * (2 if double_buffer else 1)


def build_sage_attn_module_gfx11(
    num_heads,
    head_dim,
    causal=False,
    dtype_str="f16",
    out_dtype_str=None,
    kv_tail=True,
    num_waves=16,
    block_n=32,
    vt_rows=2,
    double_buffer=True,
    head_group=None,
    waves_per_eu=None,
    num_kv_heads=None,
    return_lse=False,
    unsafe_fp_math=True,
    fast_fp_math=True,
    batch_loads=False,
    v_transposed=False,
    qk_split=False,
    lazy_rescale=False,
    ablation=(),
):
    """Build the gfx11 Sage attention forward kernel.

    Args:
        num_heads, head_dim: compile-time head geometry (``head_dim % 16 == 0``).
        causal: top-left aligned causal mask; the caller guarantees Lq == Lk.
        dtype_str: V and P type, "f16" or "bf16".
        out_dtype_str: O type, "f16" or "bf16" (``None``: the V type).
        kv_tail: mask keys at or past ``seq_kv``. Pass False only when the KV
            length is a multiple of ``block_n``.
        num_waves: waves per workgroup; each wave owns 16 query rows. The Q
            scale block is ``16 * num_waves`` rows.
        block_n: keys per main-loop tile (multiple of 16); also the K scale block.
        vt_rows: keys packed per LDS write in the V -> V^T transpose (2, 4, 8).
        double_buffer: ping-pong the K/V^T tile in LDS (one barrier per tile).
            Dropped automatically when two buffers do not fit in LDS.
        head_group: heads walked fastest in the block order (``None`` = all of
            them, 1 = one head at a time).
        waves_per_eu: ``rocdl.waves_per_eu`` occupancy hint.
        num_kv_heads: K / V heads (``None`` = ``num_heads``); fewer than
            ``num_heads`` is GQA / MQA.
        return_lse: also write the natural-log softmax log-sum-exp of every query
            row, fp32 ``[batch, num_heads, seq_q]``, to the ``LSE`` launch argument.

    Returns:
        ``launch(Q, K, V, O, q_scale, k_scale, batch, seq_q, seq_kv, stream=...,
        lse=...)``; ``lse`` is required with ``return_lse``.

    The builder does not check launch arguments. The wrapper does; a direct
    caller must guarantee ``seq_q, seq_kv >= 1``, every batch slice of Q / K /
    V / O below 2 GiB (32-bit buffer offsets), 16-byte aligned tensors, and the
    scale shapes ``[batch, heads, ceil(seq_q / (16 num_waves))]`` and
    ``[batch, kv_heads, ceil(seq_kv / block_n)]``.
    """
    if head_dim % 16 != 0 or head_dim <= 0:
        raise ValueError(f"head_dim must be a positive multiple of 16, got {head_dim}")
    if dtype_str not in ("bf16", "f16"):
        raise ValueError(f"dtype_str must be bf16 or f16, got {dtype_str!r}")
    if out_dtype_str is None:
        out_dtype_str = dtype_str
    if out_dtype_str not in ("bf16", "f16"):
        raise ValueError(f"out_dtype_str must be bf16 or f16, got {out_dtype_str!r}")
    if block_n % WMMA_MNK != 0 or vt_rows not in (2, 4, 8) or block_n % vt_rows != 0:
        raise ValueError(f"unsupported block_n={block_n} / vt_rows={vt_rows}")

    H = num_heads
    D = head_dim
    HKV = num_heads if num_kv_heads is None else int(num_kv_heads)
    if HKV < 1 or H % HKV != 0:
        raise ValueError(f"num_heads={H} must be a multiple of num_kv_heads={HKV}")
    GROUP = H // HKV  # query heads per K/V head
    if head_group is None:
        head_group = num_heads
    HEAD_GROUP = head_group if head_group >= 1 and num_heads % head_group == 0 else 1
    ND = D // WMMA_MNK
    BLOCK_M = WMMA_MNK * num_waves
    BLOCK_N = block_n
    NK = BLOCK_N // WMMA_MNK
    THREADS = num_waves * WAVE_SIZE
    TOK = H * D  # elements between consecutive Q / O tokens (BSHD)
    TOK_KV = HKV * D  # elements of one K / V token row
    is_bf16 = dtype_str == "bf16"
    elem = fx.BFloat16 if is_bf16 else fx.Float16
    o_elem = fx.BFloat16 if out_dtype_str == "bf16" else fx.Float16
    # dev-only timing ablations (wrong results): no_qk, no_pv, no_exp, no_rescale,
    # no_stage, qk_noload, pv_noload
    ABL = frozenset(ablation)
    BATCH_LOADS = bool(batch_loads)
    V_TRANSPOSED = bool(v_transposed)
    # GEMM1 accumulates the even and odd d-chunks separately: twice the
    # independent WMMA chains, so a dependent WMMA never waits on the previous
    # one (BLOCK_N 32 has only two chains otherwise).
    QK_SPLIT = bool(qk_split) and ND > 1
    # Rescale the O^T accumulators only when the running max moved (a wave
    # takes the branch when any of its lanes needs it).
    LAZY_RESCALE = bool(lazy_rescale)

    if sage_lds_bytes(D, BLOCK_N, False) > LDS_LIMIT_BYTES:
        raise ValueError(
            f"head_dim={D}, block_n={BLOCK_N} exceeds {LDS_LIMIT_BYTES} B of LDS"
        )
    double_buffer = (
        double_buffer and sage_lds_bytes(D, BLOCK_N, True) <= LDS_LIMIT_BYTES
    )
    NBUF = 2 if double_buffer else 1

    # LDS layout per buffer, in bytes: K tile (int8 rows), then V^T tile (16-bit rows).
    K_ROW_B = D + K_PAD_BYTES
    K_SIZE_B = BLOCK_N * K_ROW_B
    V_ROW = BLOCK_N + V_PAD  # elements
    V_SIZE_B = D * V_ROW * 2
    BUF_B = K_SIZE_B + V_SIZE_B
    LDS_TOTAL_B = BUF_B * NBUF

    K_CHUNKS = BLOCK_N * (D // 16)  # one 16-byte chunk per (key, d0)
    K_PER_THR = -(-K_CHUNKS // THREADS)
    KBLKS = D // 16
    DBLKS = D // 8
    V_BLOCKS = (BLOCK_N // vt_rows) * DBLKS  # vt_rows keys x 8 d per block
    V_PER_THR = -(-V_BLOCKS // THREADS)
    # v_transposed: V arrives as [batch, kv_heads, head_dim, seq_pad] 16-bit rows;
    # one 16-byte chunk per (d row, 8 keys), straight copies into V^T.
    VT_CHUNKS = D * (BLOCK_N // 8)
    VT_PER_THR = -(-VT_CHUNKS // THREADS)
    VT_CPR = BLOCK_N // 8  # chunks per V^T row
    CONCAT16 = list(range(16))

    _name_flags = (
        f"{'_causal' if causal else ''}"
        f"{'_tail' if kv_tail else ''}"
        f"{'_gqa' + str(GROUP) if GROUP > 1 else ''}"
        f"{'_lse' if return_lse else ''}"
        f"{'_db' if double_buffer else ''}"
        f"{'_bl' if BATCH_LOADS else ''}"
        f"{'_vt' if V_TRANSPOSED else ''}"
        f"{'_qs' if QK_SPLIT else ''}"
        f"{'_lz' if LAZY_RESCALE else ''}"
        f"{'_abl_' + '_'.join(sorted(ABL)) if ABL else ''}"
    )
    KERNEL_NAME = (
        f"sage_attn_gfx11_h{H}_d{D}_{dtype_str}"
        f"{'_o' + out_dtype_str if out_dtype_str != dtype_str else ''}"
        f"_w{num_waves}n{BLOCK_N}v{vt_rows}"
        f"{_name_flags}"
    )

    @fx.struct
    class SharedStorage:
        kv: fx.Array[fx.Int32, LDS_TOTAL_B // 4, 16]

    def _wmma_pv(a, b, acc):
        if const_expr(is_bf16):
            return fx.rocdl.wmma_f32_16x16x16_bf16(
                acc.type, a.bitcast(fx.Int16), b.bitcast(fx.Int16), acc
            ).result
        return fx.rocdl.wmma_f32_16x16x16_f16(acc.type, a, b, acc).result

    def _wmma_qk(a, b, acc):
        return fx.rocdl.wmma_i32_16x16x16_iu8(
            acc.type, a, b, acc, signA=True, signB=True, clamp=False
        ).result

    def _lds_barrier():
        # Waits on LDS only. gpu.barrier() also drains vmcnt, which would block on
        # the next tile's global prefetch issued at the top of the iteration.
        _llvm.inline_asm(
            res=None,
            operands_=[],
            asm_string="s_waitcnt lgkmcnt(0)\ns_barrier",
            constraints="",
            has_side_effects=True,
        )

    def _exp2(x):
        # Arguments are <= 0 (<= -huge for masked keys); a flushed denormal is fine.
        return fx.Float32(fx.rocdl.exp2(T.f32, fx.Float32(x).ir_value()))

    def _log2(x):
        # Only applied to the row sum, which is >= 1.
        return fx.Float32(fx.rocdl.log(T.f32, fx.Float32(x).ir_value()))

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def sage_attn_kernel(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        O: fx.Pointer,
        LSE: fx.Pointer,
        QS: fx.Pointer,
        KS: fx.Pointer,
        seq_q: fx.Int32,
        seq_kv: fx.Int32,
        v_t_row_len: fx.Int32,
    ):
        lds_i32 = fx.SharedAllocator().allocate(SharedStorage).peek().kv.ptr
        lds_elem = fx.recast_iter(elem, lds_i32)

        def lds_i32_view(off_dw, n):
            p = fx.add_offset(lds_i32, fx.make_int_tuple(fx.Int32(off_dw)))
            return fx.make_view(p, fx.make_layout(n, 1))

        def lds_elem_view(off, n):
            p = fx.add_offset(lds_elem, fx.make_int_tuple(fx.Int32(off)))
            return fx.make_view(p, fx.make_layout(n, 1))

        def lds_v16(off):
            """16 consecutive 16-bit elements at element offset ``off``."""
            return Vec(lds_elem_view(off, 8).load()).shuffle(
                Vec(lds_elem_view(off + 8, 8).load()), CONCAT16
            )

        tid = fx.thread_idx.x
        bat = fx.block_idx.z
        n_qblk = (seq_q + (BLOCK_M - 1)) // BLOCK_M
        n_kv_tiles = (seq_kv + (BLOCK_N - 1)) // BLOCK_N
        # Linear block id -> (head, qblk), HEAD_GROUP heads fastest (see the gfx11
        # flash attention kernel: workgroups that cover several heads of the same
        # tokens share pages).
        lin = fx.block_idx.x
        per_group = n_qblk * HEAD_GROUP
        grp = lin // per_group
        rem = lin - grp * per_group
        head = grp * HEAD_GROUP + rem % HEAD_GROUP
        qblk = rem // HEAD_GROUP
        wave = tid // WAVE_SIZE
        lane = tid % WAVE_SIZE
        l16 = lane % 16
        hh = lane // 16
        is_h0 = hh == 0

        if const_expr(causal):
            # Longest rows first: the diagonal blocks have the most KV tiles.
            qblk = n_qblk - 1 - qblk

        kv_head = head // GROUP if GROUP > 1 else head  # GROUP is a Python int

        def i8_batch_buf(ptr, seqlen, tok):
            # One batch slice of an int8 BSHD tensor, addressed in dwords; OOB
            # loads (rows past the sequence) return 0.
            slice_bytes = fx.Int64(seqlen) * tok
            base = buf_base_i64(ptr) + fx.Int64(bat) * slice_bytes
            return ptr_buf_tensor(
                base,
                elem=fx.Int32,
                unit_elems=4,
                unit_stride=1,
                num_records_bytes=slice_bytes,
            )

        def e16_batch_buf(ptr, seqlen, tok, e=elem):
            slice_bytes = fx.Int64(seqlen) * tok * 2
            base = buf_base_i64(ptr) + fx.Int64(bat) * slice_bytes
            return ptr_buf_tensor(
                base,
                elem=e,
                unit_elems=8,
                unit_stride=1,
                num_records_bytes=slice_bytes,
            )

        q_buf = i8_batch_buf(Q, seq_q, TOK)
        k_buf = i8_batch_buf(K, seq_kv, TOK_KV)
        if const_expr(V_TRANSPOSED):
            v_buf = e16_batch_buf(V, v_t_row_len, HKV * D)
        else:
            v_buf = e16_batch_buf(V, seq_kv, TOK_KV)
        o_buf = e16_batch_buf(O, seq_q, TOK, o_elem)
        qs_buf = ptr_buf_tensor(
            buf_base_i64(QS), elem=fx.Float32, unit_elems=1, unit_stride=1
        )
        ks_buf = ptr_buf_tensor(
            buf_base_i64(KS), elem=fx.Float32, unit_elems=1, unit_stride=1
        )

        def g_load16b(buf, off_dw):
            return Vec(buf_copy_load(buf, off_dw, elem=fx.Int32, unit_elems=4))

        def g_load8(buf, off):
            return buf_copy_load(buf, off, elem=elem, unit_elems=8)

        # ---- Q -> VGPRs as WMMA B operands: 16 int8 per lane per 16-d chunk ----
        q_row = qblk * BLOCK_M + wave * 16 + l16
        q_base_dw = (q_row * TOK + head * D) // 4
        q_vecs = [g_load16b(q_buf, q_base_dw + 4 * c) for c in range_constexpr(ND)]

        # Block scales: one Q scale per workgroup, one K scale per KV tile.
        q_desc = fx.Float32(qs_buf[(bat * H + head) * n_qblk + qblk])
        ks_row = (bat * HKV + kv_head) * n_kv_tiles

        if const_expr(causal):
            n_tiles = ((qblk + 1) * BLOCK_M + (BLOCK_N - 1)) // BLOCK_N
            n_tiles = (n_tiles < n_kv_tiles).select(n_tiles, n_kv_tiles)
        else:
            n_tiles = n_kv_tiles

        # ---- K / V tile staging: global -> VGPRs -> LDS (K row-major int8, V^T) ----
        def k_chunk(i):
            chunk = tid + i * THREADS
            if const_expr(K_PER_THR * THREADS > K_CHUNKS):
                # Surplus threads redo the last chunk: same data, same address.
                chunk = (chunk < K_CHUNKS).select(chunk, K_CHUNKS - 1)
            return chunk

        def v_block(i):
            blk = tid + i * THREADS
            if const_expr(V_PER_THR * THREADS > V_BLOCKS):
                blk = (blk < V_BLOCKS).select(blk, V_BLOCKS - 1)
            return blk

        def gload_tile(tile):
            key0 = tile * BLOCK_N
            kregs = []
            for i in range_constexpr(K_PER_THR):
                chunk = k_chunk(i)
                row = chunk // KBLKS
                off_dw = ((key0 + row) * TOK_KV + kv_head * D) // 4 + (
                    chunk % KBLKS
                ) * 4
                kregs.append(g_load16b(k_buf, off_dw))
            vregs = []
            if const_expr(V_TRANSPOSED):
                for i in range_constexpr(VT_PER_THR):
                    chunk = tid + i * THREADS
                    if const_expr(VT_PER_THR * THREADS > VT_CHUNKS):
                        chunk = (chunk < VT_CHUNKS).select(chunk, VT_CHUNKS - 1)
                    d = chunk // VT_CPR
                    vregs.append(
                        g_load8(
                            v_buf,
                            (kv_head * D + d) * v_t_row_len
                            + key0
                            + (chunk % VT_CPR) * 8,
                        )
                    )
                return kregs, vregs
            for i in range_constexpr(V_PER_THR):
                blk = v_block(i)
                kb0 = key0 + (blk // DBLKS) * vt_rows
                d0 = (blk % DBLKS) * 8
                vregs.append(
                    [
                        g_load8(v_buf, (kb0 + r) * TOK_KV + kv_head * D + d0)
                        for r in range_constexpr(vt_rows)
                    ]
                )
            return kregs, vregs

        def store_tile(regs, bb):
            """``bb``: byte offset of the buffer."""
            kregs, vregs = regs
            for i in range_constexpr(K_PER_THR):
                chunk = k_chunk(i)
                off_dw = (bb + (chunk // KBLKS) * K_ROW_B) // 4 + (chunk % KBLKS) * 4
                lds_i32_view(off_dw, 4).store(kregs[i])
            v_base = (bb + K_SIZE_B) // 2  # element offset of this buffer's V^T
            if const_expr(V_TRANSPOSED):
                for i in range_constexpr(VT_PER_THR):
                    chunk = tid + i * THREADS
                    if const_expr(VT_PER_THR * THREADS > VT_CHUNKS):
                        chunk = (chunk < VT_CHUNKS).select(chunk, VT_CHUNKS - 1)
                    d = chunk // VT_CPR
                    lds_elem_view(v_base + d * V_ROW + (chunk % VT_CPR) * 8, 8).store(
                        Vec(vregs[i])
                    )
                return
            for i in range_constexpr(V_PER_THR):
                blk = v_block(i)
                krow0 = (blk // DBLKS) * vt_rows
                d0 = (blk % DBLKS) * 8
                # Dword t of a row holds d0+2t (low half) and d0+2t+1 (high half);
                # pair up consecutive keys of one d into dwords along V^T rows.
                words = [Vec(r).bitcast(fx.Int32) for r in vregs[i]]
                for t in range_constexpr(4):
                    lo_w = []
                    hi_w = []
                    for pr in range_constexpr(vt_rows // 2):
                        a = fx.Int32(words[2 * pr][t])
                        b = fx.Int32(words[2 * pr + 1][t])
                        lo_w.append((a & 0xFFFF) | (b << 16))
                        hi_w.append(a.shrui(fx.Int32(16)) | (b & fx.Int32(-65536)))
                    for half, ws in ((0, lo_w), (1, hi_w)):
                        dst = v_base + (d0 + 2 * t + half) * V_ROW + krow0
                        lds_elem_view(dst, vt_rows).store(
                            Vec.from_elements(ws, fx.Int32).bitcast(elem)
                        )

        # ---- P^T operand assembly ----
        def pack2(a, b):
            """Two f32 P values in [0, 1] -> one dword of elem, a in the low half."""
            if const_expr(is_bf16):
                # Round-to-nearest-even without the NaN guard (P is never NaN):
                # gfx11 has no f32 -> bf16 convert instruction.
                ra = a.bitcast(fx.Int32)
                rb = b.bitcast(fx.Int32)
                ra = ra + 0x7FFF + (ra.shrui(fx.Int32(16)) & 1)
                rb = rb + 0x7FFF + (rb.shrui(fx.Int32(16)) & 1)
                return fx.Int32(fx.rocdl.perm_b32(rb, ra, fx.Int32(0x07060302)))
            return Vec.from_elements([a.to(elem), b.to(elem)], elem).bitcast(fx.Int32)[
                0
            ]

        # Lane L holds keys 2*si + L/16 of its query; the B operand wants all 16 keys
        # in order. After swapping packed pairs with lane L^16, one v_perm_b32 per
        # dword interleaves own/partner halves (selector depends on the lane half).
        sel_even = is_h0.select(fx.Int32(0x05040100), fx.Int32(0x01000504))
        sel_odd = is_h0.select(fx.Int32(0x07060302), fx.Int32(0x03020706))

        zero8 = Vec.filled(8, 0.0, fx.Float32)
        zero8i = Vec.filled(8, 0, fx.Int32)
        # Loop state: m, l, O^T accumulators, and the K scale of the current tile
        # (loaded one iteration ahead so its latency hides behind the tile).
        init = (
            [fx.Float32(NEG_BIG), fx.Float32(0.0)]
            + [zero8 for _ in range_constexpr(ND)]
            + [fx.Float32(ks_buf[ks_row])]
        )

        store_tile(gload_tile(fx.Int32(0)), 0)
        _lds_barrier()

        for j, state in range(0, n_tiles, 1, init=init):
            m_old = fx.Float32(state[0])
            l_old = fx.Float32(state[1])
            o_acc = [Vec(state[2 + i]) for i in range_constexpr(ND)]
            k_desc = fx.Float32(state[2 + ND])
            j32 = fx.Int32(j)
            cur = 0
            if const_expr(double_buffer):
                cur = (j32 & 1) * BUF_B

            nxt = j32 + 1
            nxt = (nxt < n_tiles).select(nxt, j32)
            if const_expr("no_stage" not in ABL):
                next_regs = gload_tile(nxt)
            k_desc_next = fx.Float32(ks_buf[ks_row + nxt])
            # Keep the prefetch at the top of the body; the machine scheduler would
            # otherwise sink it next to its LDS store and lose the overlap.
            fx.rocdl.sched_barrier(0)

            # Dequantization of this tile's scores (includes softmax_scale * log2 e).
            score_scale = q_desc * k_desc

            # ---- S^T = K Q^T on the IU8 WMMA. All K fragments are read first so
            # the LDS latency is paid once, not once per WMMA; c outer so
            # consecutive WMMAs hit independent accumulators ----
            s_accs = [zero8i for _ in range_constexpr(NK)]
            s_accs2 = [zero8i for _ in range_constexpr(NK)]
            if const_expr("no_qk" not in ABL):
                k_frags = [
                    [
                        Vec(
                            lds_i32_view(
                                (cur + (kb * 16 + l16) * K_ROW_B) // 4 + 4 * c, 4
                            ).load()
                        )
                        for kb in range_constexpr(NK)
                    ]
                    for c in range_constexpr(ND)
                ]
                if const_expr(BATCH_LOADS):
                    # Keep the loads issued together: the machine scheduler would
                    # otherwise sink each one next to its WMMA.
                    fx.rocdl.sched_barrier(0)
                for c in range_constexpr(ND):
                    for kb in range_constexpr(NK):
                        a = k_frags[c][kb]
                        if const_expr("qk_noload" in ABL):
                            a = q_vecs[(c + kb) % ND]
                        if const_expr(QK_SPLIT and c % 2 == 1):
                            s_accs2[kb] = _wmma_qk(a, q_vecs[c], s_accs2[kb])
                        else:
                            s_accs[kb] = _wmma_qk(a, q_vecs[c], s_accs[kb])
                if const_expr(QK_SPLIT):
                    for kb in range_constexpr(NK):
                        s_accs[kb] = (
                            Vec(s_accs[kb], dtype=fx.Int32)
                            + Vec(s_accs2[kb], dtype=fx.Int32)
                        ).ir_value()
            else:
                for kb in range_constexpr(NK):
                    s_accs[kb] = Vec(q_vecs[kb % ND]).shuffle(
                        Vec(q_vecs[(kb + 1) % ND]), list(range(8))
                    )

            s_vals = []
            for kb in range_constexpr(NK):
                accf = Vec(s_accs[kb], dtype=fx.Int32).to(fx.Float32)
                row = []
                for si in range_constexpr(8):
                    x = fx.Float32(accf[si]) * score_scale
                    if const_expr(causal or kv_tail):
                        key = j32 * BLOCK_N + kb * 16 + 2 * si + hh
                    if const_expr(causal):
                        x = (key > q_row).select(fx.Float32(NEG_BIG), x)
                    if const_expr(kv_tail):
                        x = (key >= seq_kv).select(fx.Float32(NEG_BIG), x)
                    row.append(x)
                s_vals.append(row)

            # ---- online softmax in dequantized log2 units ----
            m_loc = s_vals[0][0]
            for kb in range_constexpr(NK):
                for si in range_constexpr(8):
                    if const_expr(kb != 0 or si != 0):
                        m_loc = fx.maxnumf(m_loc, s_vals[kb][si])
            m_loc = fx.maxnumf(m_loc, m_loc.shuffle_xor(16, WAVE_SIZE))
            m_new = fx.maxnumf(m_old, m_loc)
            alpha = _exp2(m_old - m_new)
            neg_m = fx.Float32(0.0) - m_new
            l_new = l_old * alpha
            if const_expr("no_rescale" not in ABL):
                if const_expr(LAZY_RESCALE):
                    if m_new > m_old:
                        o_acc = [
                            Vec.from_elements(
                                [
                                    fx.Float32(o[si]) * alpha
                                    for si in range_constexpr(8)
                                ],
                                fx.Float32,
                            )
                            for o in o_acc
                        ]
                else:
                    o_acc = [
                        Vec.from_elements(
                            [fx.Float32(o[si]) * alpha for si in range_constexpr(8)],
                            fx.Float32,
                        )
                        for o in o_acc
                    ]

            v_base = (cur + K_SIZE_B) // 2
            for kb in range_constexpr(NK):
                if const_expr("no_pv" not in ABL):
                    # V^T fragments first: their LDS latency hides behind the exp2s.
                    v_frags = [
                        lds_v16(v_base + (dc * 16 + l16) * V_ROW + kb * 16)
                        for dc in range_constexpr(ND)
                    ]
                    if const_expr(BATCH_LOADS):
                        fx.rocdl.sched_barrier(0)
                own = []
                for si in range_constexpr(8):
                    if const_expr("no_exp" in ABL):
                        p = s_vals[kb][si] + neg_m
                    else:
                        p = _exp2(s_vals[kb][si] + neg_m)
                    l_new = l_new + p
                    own.append(p)
                ownp = [
                    pack2(own[2 * j2], own[2 * j2 + 1]) for j2 in range_constexpr(4)
                ]
                partp = [
                    ownp[j2].shuffle_xor(16, WAVE_SIZE) for j2 in range_constexpr(4)
                ]
                dwords = []
                for j2 in range_constexpr(4):
                    dwords.append(
                        fx.Int32(fx.rocdl.perm_b32(partp[j2], ownp[j2], sel_even))
                    )
                    dwords.append(
                        fx.Int32(fx.rocdl.perm_b32(partp[j2], ownp[j2], sel_odd))
                    )
                p_vec = Vec.from_elements(dwords, fx.Int32).bitcast(elem)
                if const_expr("no_pv" not in ABL):
                    for dc in range_constexpr(ND):
                        a = v_frags[dc]
                        if const_expr("pv_noload" in ABL):
                            a = p_vec
                        o_acc[dc] = Vec(_wmma_pv(a, p_vec, o_acc[dc]))
                else:
                    pf = Vec(p_vec).bitcast(fx.Float32)
                    o_acc[0] = Vec.from_elements(
                        [
                            fx.Float32(o_acc[0][si]) + fx.Float32(pf[si % 4])
                            for si in range_constexpr(8)
                        ],
                        fx.Float32,
                    )

            if const_expr("no_stage" in ABL):
                _lds_barrier()
            elif const_expr(double_buffer):
                # The other buffer was last read in iteration j-1 and every wave has
                # passed that iteration's barrier, so it is free to overwrite now.
                store_tile(next_regs, BUF_B - cur)
                _lds_barrier()
            else:
                _lds_barrier()
                store_tile(next_regs, 0)
                _lds_barrier()

            results = yield [m_new, l_new] + o_acc + [k_desc_next]

        # ---- epilogue: O = O^T / l, 128-bit stores ----
        l_fin = fx.Float32(results[1])
        l_fin = l_fin + l_fin.shuffle_xor(16, WAVE_SIZE)
        inv = fx.Float32(1.0) / l_fin
        # Recomputed rather than kept live across the main loop (VGPR pressure).
        q_row_fin = qblk * BLOCK_M + (tid // WAVE_SIZE) * 16 + (tid % 16)
        o_base = q_row_fin * TOK + head * D
        for dc in range_constexpr(ND):
            o = Vec(results[2 + dc])
            # Lane L holds d = 16*dc + 2*si + L/16. After a swap with lane L^16
            # both lanes see all 16 d of the query; lanes 0-15 store d 0..7 and
            # lanes 16-31 store d 8..15.
            own = [fx.Float32(o[si]) * inv for si in range_constexpr(8)]
            part = [own[si].shuffle_xor(16, WAVE_SIZE) for si in range_constexpr(8)]
            ev = [is_h0.select(own[si], part[si]) for si in range_constexpr(8)]
            od = [is_h0.select(part[si], own[si]) for si in range_constexpr(8)]
            out = []
            for si in range_constexpr(4):
                out.append(is_h0.select(ev[si], ev[si + 4]).to(o_elem))
                out.append(is_h0.select(od[si], od[si + 4]).to(o_elem))
            buf_copy_store(
                o_buf,
                o_base + dc * 16 + hh * 8,
                Vec.from_elements(out, o_elem),
                elem=o_elem,
                unit_elems=8,
            )

        if const_expr(return_lse):
            # lse = ln 2 * (m + log2 l): m is already in log2 units. Both lane
            # halves hold the row's m and l; lanes 0-15 store. One [seq_q] fp32
            # row per (batch, head); rows past seq_q and the upper lane half are
            # pointed past the bound and dropped.
            lse = (fx.Float32(results[0]) + _log2(l_fin)) * fx.Float32(_LN2)
            lse_base = buf_base_i64(LSE) + (
                (fx.Int64(bat) * H + fx.Int64(head)) * fx.Int64(seq_q) * 4
            )
            lse_buf = ptr_buf_tensor(
                lse_base,
                elem=fx.Float32,
                unit_elems=1,
                num_records_bytes=fx.Int64(seq_q) * 4,
            )
            buf_copy_store(
                lse_buf,
                is_h0.select(q_row_fin, seq_q),
                lse,
                elem=fx.Float32,
                unit_elems=1,
            )

    @flyc.jit
    def launch_sage_attn(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        O: fx.Pointer,
        LSE: fx.Pointer,
        QS: fx.Pointer,
        KS: fx.Pointer,
        batch_size: fx.Int32,
        seq_q: fx.Int32,
        seq_kv: fx.Int32,
        v_t_row_len: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        n_qblk = (seq_q + (BLOCK_M - 1)) // BLOCK_M
        sage_attn_kernel._func.__name__ = KERNEL_NAME
        sage_attn_kernel(
            Q,
            K,
            V,
            O,
            LSE,
            QS,
            KS,
            seq_q,
            seq_kv,
            v_t_row_len,
            value_attrs={
                "rocdl.waves_per_eu": (
                    int(waves_per_eu)
                    if const_expr(waves_per_eu is not None and int(waves_per_eu) >= 1)
                    else None
                ),
            },
        ).launch(grid=(n_qblk * H, 1, batch_size), block=(THREADS, 1, 1), stream=stream)

    launch_sage_attn.compile_hints = {
        "fast_fp_math": fast_fp_math,
        "unsafe_fp_math": unsafe_fp_math,
    }

    def _launch(
        Q,
        K,
        V,
        O,
        q_scale,
        k_scale,
        batch_size,
        seq_q,
        seq_kv,
        stream=None,
        lse=None,
        v_t_row_len=None,
    ):
        if return_lse and lse is None:
            raise ValueError(
                "built with return_lse=True: pass lse=, fp32 [batch, num_heads, seq_q]"
            )
        _run_compiled(
            launch_sage_attn,
            ptr_arg(Q),
            ptr_arg(K),
            ptr_arg(V),
            ptr_arg(O),
            ptr_arg(O if lse is None else lse),  # not read unless return_lse
            ptr_arg(q_scale),
            ptr_arg(k_scale),
            batch_size,
            seq_q,
            seq_kv,
            seq_kv if v_t_row_len is None else v_t_row_len,
            fx.Stream(None) if stream is None else stream,
        )

    _launch.block_m = BLOCK_M
    _launch.block_n = BLOCK_N
    _launch.double_buffer = double_buffer
    _launch.kernel_name = KERNEL_NAME
    return _launch
