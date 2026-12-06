# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""gfx942 Gluon split-KV kernel for speculative-decode verify calls of head size
512 with FP8 q and KV.

A verify call has 1 + K query tokens per sequence. With up to 64 query rows per KV
head (tokens x query heads of one KV head: 6 x 8 = 48 rows on Gemma 4 31B's
global layers) one program holds a KV head's rows, so each KV tile is loaded once
per segment. The program is the 3d kernel's (one query block per sequence, KV
head and segment; the 3d kernel's segment split and partials, reduced by
reduce_segments) and so is the arithmetic (exp2 online softmax, P cast to the KV
FP8 type before PV, the same descales). A program is spent differently:

- two programs per CU: K and V tiles single-buffered in LDS (32 keys, 32 KB), Q
  and the 64 x 512 fp32 accumulator split into four 128-dim chunks over 4 waves
  of 16 rows on the 16x16x32 FP8 MFMA, at waves_per_eu 2, so one program's loads
  and barriers overlap the other's math;
- V one tile ahead in registers and the page indices one tile ahead of the loads
  that use them (a load's address never waits on a just-issued load);
- V rows loaded in the key order the PV operand takes P in: operand row
  8g + 4h + i holds key 16h + 4g + i, which is where the QK^T result already
  keeps P's column, so P feeds the PV MFMA with no cross-lane exchange;
- the program id walks the segment fastest, so a sequence's segments spread over
  the XCDs, and the sequences longest first (each program ranks the batch's
  lengths), so the longest programs never start in the last wave.

Only the MFMA shape and the accumulation order within a tile differ from the 3d
kernel, so the error against fp32 is the 3d kernel's.
"""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

# a Triton without Gluon's CDNA3 ops or gl.barrier (Triton < 3.7) fails this
# import: the dispatcher then keeps the call off this kernel
from triton.experimental.gluon.language.amd import cdna3  # noqa: F401

if not hasattr(gl, "barrier"):
    raise ImportError("the gfx942 verify kernel needs gl.barrier (Triton 3.7)")


@gluon.jit
def _qk(
    Q0,
    Q1,
    Q2,
    Q3,
    kb,
    qk_scale,
    MFMA: gl.constexpr,
    DOT_K: gl.constexpr,
    BLOCK_M: gl.constexpr,
    TILE: gl.constexpr,
    DC: gl.constexpr,
):
    S = gl.zeros([BLOCK_M, TILE], dtype=gl.float32, layout=MFMA)
    S = gl.amd.cdna3.mfma(Q0, kb.slice(0, DC, 0).load(DOT_K), S)
    S = gl.amd.cdna3.mfma(Q1, kb.slice(DC, DC, 0).load(DOT_K), S)
    S = gl.amd.cdna3.mfma(Q2, kb.slice(2 * DC, DC, 0).load(DOT_K), S)
    S = gl.amd.cdna3.mfma(Q3, kb.slice(3 * DC, DC, 0).load(DOT_K), S)
    return S * qk_scale


@gluon.jit
def _softmax(S, M, L):
    m_j = gl.maximum(M, gl.max(S, 1))
    # a row that sees no key of the tile (the causal tail) keeps P = 0
    m_j = gl.where(m_j > float("-inf"), m_j, 0.0)
    P = gl.exp2(S - m_j[:, None])
    alpha = gl.exp2(M - m_j)
    L = L * alpha + gl.sum(P, 1)
    return P, alpha, m_j, L


@gluon.jit
def _p_operand(p8, DOT_P: gl.constexpr, BLOCK_M: gl.constexpr, TILE: gl.constexpr):
    # columns 16h + 4g + i -> 8g + 4h + i: lane group g of the QK^T result
    # already holds them, so the layout conversion moves no data
    p8 = p8.reshape([BLOCK_M, 2, 4, 4]).permute([0, 2, 1, 3]).reshape([BLOCK_M, TILE])
    return gl.convert_layout(p8, DOT_P)


@gluon.jit
def _pv(p8, alpha, acc0, acc1, acc2, acc3, vb, DOT_V: gl.constexpr, DC: gl.constexpr):
    acc0 = gl.amd.cdna3.mfma(
        p8, vb.slice(0, DC, 1).load(DOT_V), acc0 * alpha[:, None]
    )
    acc1 = gl.amd.cdna3.mfma(
        p8, vb.slice(DC, DC, 1).load(DOT_V), acc1 * alpha[:, None]
    )
    acc2 = gl.amd.cdna3.mfma(
        p8, vb.slice(2 * DC, DC, 1).load(DOT_V), acc2 * alpha[:, None]
    )
    acc3 = gl.amd.cdna3.mfma(
        p8, vb.slice(3 * DC, DC, 1).load(DOT_V), acc3 * alpha[:, None]
    )
    return acc0, acc1, acc2, acc3


@gluon.jit
def _kv_load(
    head_ptr,
    pg,
    j,
    off,
    stride0,
    stride1,
    TPB: gl.constexpr,
    TILE: gl.constexpr,
):
    return gl.load(
        head_ptr + pg.to(gl.int64) * stride0 + ((j % TPB) * TILE) * stride1 + off
    )


@gluon.jit
def _longest_first(
    seq_lens_ptr,
    num_seqs,
    rank,
    SEQS_P2: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    """The sequence at ``rank`` in the batch ordered by length, longest first
    (ties by index)."""
    if SEQS_P2 == 1:
        return rank
    RANKS: gl.constexpr = gl.BlockedLayout([1, 1], [8, 8], [NUM_WARPS, 1], [1, 0])
    offs_i = gl.arange(0, SEQS_P2, layout=gl.SliceLayout(1, RANKS))
    offs_j = gl.arange(0, SEQS_P2, layout=gl.SliceLayout(0, RANKS))
    len_i = gl.load(seq_lens_ptr + offs_i, mask=offs_i < num_seqs, other=-1)
    len_j = gl.load(seq_lens_ptr + offs_j, mask=offs_j < num_seqs, other=-1)
    # rank of j: the sequences before it in the order
    before = (len_i[:, None] > len_j[None, :]) | (
        (len_i[:, None] == len_j[None, :]) & (offs_i[:, None] < offs_j[None, :])
    )
    rank_j = gl.sum(before.to(gl.int32), 0)
    return gl.sum(gl.where(rank_j == rank, offs_j, 0), 0)


@gluon.jit(do_not_specialize=["num_seqs"])
def kernel_unified_attention_verify_gfx942(
    segm_out_ptr,
    segm_max_ptr,
    segm_expsum_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    bt_ptr,
    seq_lens_ptr,
    cu_q_ptr,
    scale,
    q_descale_ptr,
    k_descale_ptr,
    v_descale_ptr,
    num_seqs,
    bt_stride,
    q_stride0,
    q_stride1,
    k_stride0,
    k_stride1,
    k_stride2,
    v_stride0,
    v_stride1,
    v_stride2,
    NUM_QH: gl.constexpr,
    NUM_KVH: gl.constexpr,
    NUM_QPK: gl.constexpr,
    HEAD: gl.constexpr,
    BLOCK_SIZE: gl.constexpr,
    BLOCK_M: gl.constexpr,
    TILE: gl.constexpr,
    NUM_SEGMENTS: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    SEQS_P2: gl.constexpr,
):
    gl.static_assert(TILE == 32, "P's key order assumes two 16-key MFMA column blocks")
    DC: gl.constexpr = HEAD // 4
    MFMA: gl.constexpr = gl.amd.AMDMFMALayout(
        version=3, instr_shape=[16, 16, 32], transposed=True, warps_per_cta=[NUM_WARPS, 1]
    )
    DOT_Q: gl.constexpr = gl.DotOperandLayout(0, MFMA, 8)
    DOT_K: gl.constexpr = gl.DotOperandLayout(1, MFMA, 8)
    DOT_P: gl.constexpr = gl.DotOperandLayout(0, MFMA, 8)
    DOT_V: gl.constexpr = gl.DotOperandLayout(1, MFMA, 8)
    # K^T tile [HEAD, TILE]: 16 contiguous dims of one key per thread
    K_LOAD: gl.constexpr = gl.BlockedLayout([16, 1], [32, 2], [1, NUM_WARPS], [0, 1])
    # V tile [TILE, HEAD]: 4 keys x 8 contiguous dims per thread, transposed into
    # LDS keys-fastest
    V_LOAD: gl.constexpr = gl.BlockedLayout([4, 8], [8, 8], [1, NUM_WARPS], [1, 0])
    K_SMEM: gl.constexpr = gl.SwizzledSharedLayout(8, 1, 16, [0, 1])
    V_SMEM: gl.constexpr = gl.SwizzledSharedLayout(8, 4, 4, [0, 1])
    TPB: gl.constexpr = BLOCK_SIZE // TILE

    # segment fastest, then KV head, then sequence; sequences longest first, so
    # the longest programs never start in the last wave
    pid = gl.program_id(0)
    seg = pid % NUM_SEGMENTS
    kv_head = (pid // NUM_SEGMENTS) % NUM_KVH
    seq = _longest_first(
        seq_lens_ptr, num_seqs, pid // (NUM_SEGMENTS * NUM_KVH), SEQS_P2, NUM_WARPS
    )

    seq_len = gl.load(seq_lens_ptr + seq)
    q_start = gl.load(cu_q_ptr + seq)
    q_len = gl.load(cu_q_ptr + seq + 1) - q_start
    # the 3d kernel's split (reduce_segments reads the same one)
    tps = gl.cdiv(seq_len, NUM_SEGMENTS * TILE)
    t0 = seg * tps
    if t0 * TILE < seq_len:
        ctx = seq_len - q_len
        t1 = gl.minimum(t0 + tps, gl.cdiv(seq_len, TILE))
        # tiles every query row sees whole (keys <= ctx), then the causal tail
        t_full = gl.maximum(gl.minimum(t1, (ctx + 1) // TILE), t0)

        offs_qm = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, DOT_Q))
        offs_qd = gl.arange(0, DC, layout=gl.SliceLayout(0, DOT_Q))
        q_row = offs_qm // NUM_QPK
        q_off = (
            (q_start + q_row)[:, None] * q_stride0
            + (kv_head * NUM_QPK + offs_qm % NUM_QPK)[:, None] * q_stride1
            + offs_qd[None, :]
        )
        q_msk = (q_row < q_len)[:, None]
        Q0 = gl.amd.cdna3.buffer_load(q_ptr, q_off, mask=q_msk, other=0.0)
        Q1 = gl.amd.cdna3.buffer_load(q_ptr, q_off + DC, mask=q_msk, other=0.0)
        Q2 = gl.amd.cdna3.buffer_load(q_ptr, q_off + 2 * DC, mask=q_msk, other=0.0)
        Q3 = gl.amd.cdna3.buffer_load(q_ptr, q_off + 3 * DC, mask=q_msk, other=0.0)

        RCP_LN2: gl.constexpr = 1.4426950408889634
        qk_scale = (
            scale * RCP_LN2 * gl.load(q_descale_ptr) * gl.load(k_descale_ptr)
        )
        v_scale = gl.load(v_descale_ptr)

        offs_m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, MFMA))
        qpos = offs_m // NUM_QPK
        mask_lim = ctx + qpos + 1
        offs_tn = gl.arange(0, TILE, layout=gl.SliceLayout(0, MFMA))

        M = gl.full(
            [BLOCK_M], float("-inf"), gl.float32, layout=gl.SliceLayout(1, MFMA)
        )
        L = gl.zeros([BLOCK_M], gl.float32, layout=gl.SliceLayout(1, MFMA))
        acc0 = gl.zeros([BLOCK_M, DC], gl.float32, layout=MFMA)
        acc1 = gl.zeros([BLOCK_M, DC], gl.float32, layout=MFMA)
        acc2 = gl.zeros([BLOCK_M, DC], gl.float32, layout=MFMA)
        acc3 = gl.zeros([BLOCK_M, DC], gl.float32, layout=MFMA)

        offs_kd = gl.arange(0, HEAD, layout=gl.SliceLayout(1, K_LOAD))
        offs_kt = gl.arange(0, TILE, layout=gl.SliceLayout(0, K_LOAD))
        k_off = offs_kd[:, None] + offs_kt[None, :] * k_stride1
        # V rows in the order the PV operand reads P's keys
        offs_vr = gl.arange(0, TILE, layout=gl.SliceLayout(1, V_LOAD))
        offs_vt = 16 * ((offs_vr // 4) % 2) + 4 * (offs_vr // 8) + offs_vr % 4
        offs_vd = gl.arange(0, HEAD, layout=gl.SliceLayout(0, V_LOAD))
        v_off = offs_vt[:, None] * v_stride1 + offs_vd[None, :]

        k_buf = gl.allocate_shared_memory(k_ptr.dtype.element_ty, [HEAD, TILE], K_SMEM)
        v_buf = gl.allocate_shared_memory(v_ptr.dtype.element_ty, [TILE, HEAD], V_SMEM)

        bt_row = bt_ptr + seq * bt_stride
        k_head = k_ptr + kv_head * k_stride2
        v_head = v_ptr + kv_head * v_stride2

        if t_full > t0:
            last = t_full - 1
            pg = gl.load(bt_row + t0 // TPB)
            v_regs = _kv_load(v_head, pg, t0, v_off, v_stride0, v_stride1, TPB, TILE)
            for j in range(t0, t_full):
                k_regs = _kv_load(
                    k_head, pg, j, k_off, k_stride0, k_stride1, TPB, TILE
                )
                pg_next = gl.load(bt_row + gl.minimum(j + 1, last) // TPB)
                gl.barrier()
                v_buf.store(v_regs)
                k_buf.store(k_regs)
                v_regs = _kv_load(
                    v_head,
                    pg_next,
                    gl.minimum(j + 1, last),
                    v_off,
                    v_stride0,
                    v_stride1,
                    TPB,
                    TILE,
                )
                pg = pg_next
                gl.barrier()
                S = _qk(Q0, Q1, Q2, Q3, k_buf, qk_scale, MFMA, DOT_K, BLOCK_M, TILE, DC)
                P, alpha, M, L = _softmax(S, M, L)
                p8 = _p_operand(P.to(v_ptr.dtype.element_ty), DOT_P, BLOCK_M, TILE)
                acc0, acc1, acc2, acc3 = _pv(
                    p8, alpha, acc0, acc1, acc2, acc3, v_buf, DOT_V, DC
                )
        for j in range(t_full, t1):
            gl.barrier()
            blk = gl.load(bt_row + j // TPB).to(gl.int64)
            in_blk = (j % TPB) * TILE
            k_regs = gl.load(
                k_head + blk * k_stride0 + in_blk * k_stride1 + k_off,
                mask=((j * TILE + offs_kt) < seq_len)[None, :],
                other=0.0,
            )
            v_regs = gl.load(
                v_head + blk * v_stride0 + in_blk * v_stride1 + v_off,
                mask=((j * TILE + offs_vt) < seq_len)[:, None],
                other=0.0,
            )
            k_buf.store(k_regs)
            v_buf.store(v_regs)
            gl.barrier()
            S = _qk(Q0, Q1, Q2, Q3, k_buf, qk_scale, MFMA, DOT_K, BLOCK_M, TILE, DC)
            S = gl.where(
                (j * TILE + offs_tn)[None, :] < mask_lim[:, None], S, float("-inf")
            )
            P, alpha, M, L = _softmax(S, M, L)
            p8 = _p_operand(P.to(v_ptr.dtype.element_ty), DOT_P, BLOCK_M, TILE)
            acc0, acc1, acc2, acc3 = _pv(
                p8, alpha, acc0, acc1, acc2, acc3, v_buf, DOT_V, DC
            )

        # the 3d kernel's partials: the unnormalized output, the row max (log2)
        # and sum
        offs_od = gl.arange(0, DC, layout=gl.SliceLayout(0, MFMA))
        qhead = kv_head * NUM_QPK + offs_m % NUM_QPK
        tok = (q_start + qpos).to(gl.int64)
        row_ok = qpos < q_len
        o_off = (
            (tok * NUM_QH + qhead)[:, None] * (NUM_SEGMENTS * HEAD)
            + seg * HEAD
            + offs_od[None, :]
        )
        gl.store(segm_out_ptr + o_off, acc0 * v_scale, mask=row_ok[:, None])
        gl.store(segm_out_ptr + o_off + DC, acc1 * v_scale, mask=row_ok[:, None])
        gl.store(segm_out_ptr + o_off + 2 * DC, acc2 * v_scale, mask=row_ok[:, None])
        gl.store(segm_out_ptr + o_off + 3 * DC, acc3 * v_scale, mask=row_ok[:, None])
        s_off = (tok * NUM_QH + qhead) * NUM_SEGMENTS + seg
        gl.store(segm_max_ptr + s_off, M, mask=row_ok)
        gl.store(segm_expsum_ptr + s_off, L, mask=row_ok)
