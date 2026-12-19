# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""gfx942 Gluon kernel for long prefill calls of head size 512 with FP8 q and KV.

It runs the 2d unified-attention program (BLOCK_M 128 query rows: BLOCK_Q tokens
x the query heads of one KV head; 32-key tiles; the 2d grid and its early exit)
and the 2d kernel's arithmetic (exp2 online softmax, P cast to the KV FP8 type
before PV, the same descales), and changes how a program is spent:

- 8 waves of 16 rows on the 16x16x32 FP8 MFMA: a wave's 16 x 512 fp32
  accumulator is 128 VGPRs, rescaled in place, at 2 waves per SIMD. The Triton
  2d kernel at BLOCK_M 128 runs 4 waves of 32 rows whose 32 x 512 accumulator
  sits in AGPRs, so each tile's rescale moves it AGPR -> VGPR -> AGPR;
- Q goes from global memory straight into its MFMA operand layout; K tiles go
  through LDS double-buffered (stored one tile ahead), V tiles single-buffered
  (48 KB in all), with the next tiles' global loads in flight during the
  current tile's math;
- the tiles every row of the block sees whole are software-pipelined: the
  softmax of tile j runs next to QK^T of tile j+1, then PV of tile j; the
  diagonal tiles run unpipelined with the causal mask;
- a tile never crosses a KV page (TILE divides the page): one scalar page
  lookup per tile; V's LDS swizzle keeps its keys-fastest transposed reads free
  of bank conflicts.

Only the MFMA shape and the accumulation order within a tile differ from the 2d
kernel, so outputs match it to FP8 rounding and their error against fp32 is the
2d kernel's.
"""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl
# a Triton without Gluon's CDNA3 ops or gl.barrier (Triton < 3.7) fails this
# import: the dispatcher then keeps the 2d kernel
from triton.experimental.gluon.language.amd import cdna3  # noqa: F401

if not hasattr(gl, "barrier"):
    raise ImportError("the gfx942 long-prefill kernel needs gl.barrier (Triton 3.7)")


@gluon.jit
def _qk(Q, k, qk_scale, MFMA: gl.constexpr, BLOCK_M: gl.constexpr, TILE: gl.constexpr):
    S = gl.zeros([BLOCK_M, TILE], dtype=gl.float32, layout=MFMA)
    S = gl.amd.cdna3.mfma(Q, k, S)
    return S * qk_scale


@gluon.jit
def _softmax(S, acc, M, L):
    m_j = gl.maximum(M, gl.max(S, 1))
    P = gl.exp2(S - m_j[:, None])
    alpha = gl.exp2(M - m_j)
    L = L * alpha + gl.sum(P, 1)
    acc = acc * alpha[:, None]
    return P, acc, m_j, L


@gluon.jit
def _kv_load(
    head_ptr,
    bt_row,
    j,
    off,
    stride0,
    stride1,
    TPB: gl.constexpr,
    TILE: gl.constexpr,
):
    blk = gl.load(bt_row + j // TPB).to(gl.int64)
    return gl.load(head_ptr + blk * stride0 + ((j % TPB) * TILE) * stride1 + off)


@gluon.jit(do_not_specialize=["num_seqs"])
def kernel_unified_attention_long_prefill_gfx942(
    out_ptr,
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
    o_stride0,
    o_stride1,
    k_stride0,
    k_stride1,
    k_stride2,
    v_stride0,
    v_stride1,
    v_stride2,
    NUM_QPK: gl.constexpr,
    HEAD: gl.constexpr,
    BLOCK_SIZE: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_Q: gl.constexpr,
    TILE: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    MFMA: gl.constexpr = gl.amd.AMDMFMALayout(
        version=3,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[NUM_WARPS, 1],
    )
    DOT_Q: gl.constexpr = gl.DotOperandLayout(0, MFMA, 8)
    DOT_K: gl.constexpr = gl.DotOperandLayout(1, MFMA, 8)
    DOT_P: gl.constexpr = gl.DotOperandLayout(0, MFMA, 8)
    DOT_V: gl.constexpr = gl.DotOperandLayout(1, MFMA, 8)
    # K^T tile [HEAD, TILE]: 16 contiguous dims of one key per thread
    K_LOAD: gl.constexpr = gl.BlockedLayout([16, 1], [32, 2], [1, NUM_WARPS], [0, 1])
    # V tile [TILE, HEAD]: 4 keys x 8 contiguous dims per thread, stored keys-fastest
    V_LOAD: gl.constexpr = gl.BlockedLayout([4, 8], [8, 8], [1, NUM_WARPS], [1, 0])
    K_SMEM: gl.constexpr = gl.SwizzledSharedLayout(8, 1, 16, [0, 1])
    V_SMEM: gl.constexpr = gl.SwizzledSharedLayout(8, 4, 4, [0, 1])
    TPB: gl.constexpr = BLOCK_SIZE // TILE

    kv_head = gl.program_id(0)
    qb = gl.program_id(1)
    # the sequence of this query block (numbered as the 2d grid: start // BLOCK_Q + seq)
    lo = 0
    hi = num_seqs
    while lo < hi:
        mid = (lo + hi) // 2
        val = gl.load(cu_q_ptr + mid) // BLOCK_Q + mid
        if val <= qb:
            lo = mid + 1
        else:
            hi = mid
    seq = lo - 1
    q_start = gl.load(cu_q_ptr + seq)
    q_len = gl.load(cu_q_ptr + seq + 1) - q_start
    qb_local = qb - (q_start // BLOCK_Q + seq)
    if qb_local * BLOCK_Q < q_len:
        seq_len = gl.load(seq_lens_ptr + seq)
        ctx = seq_len - q_len

        offs_qm = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, DOT_Q))
        offs_qd = gl.arange(0, HEAD, layout=gl.SliceLayout(0, DOT_Q))
        q_row = qb_local * BLOCK_Q + offs_qm // NUM_QPK
        q_off = (
            (q_start + q_row)[:, None] * q_stride0
            + (kv_head * NUM_QPK + offs_qm % NUM_QPK)[:, None] * q_stride1
            + offs_qd[None, :]
        )
        Q = gl.amd.cdna3.buffer_load(
            q_ptr, q_off, mask=(q_row < q_len)[:, None], other=0.0
        )

        RCP_LN2: gl.constexpr = 1.4426950408889634
        qk_scale = scale * RCP_LN2 * gl.load(q_descale_ptr) * gl.load(k_descale_ptr)
        v_scale = gl.load(v_descale_ptr)

        offs_m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, MFMA))
        qpos = qb_local * BLOCK_Q + offs_m // NUM_QPK
        mask_lim = ctx + qpos + 1
        offs_tn = gl.arange(0, TILE, layout=gl.SliceLayout(0, MFMA))

        M = gl.full(
            [BLOCK_M], float("-inf"), gl.float32, layout=gl.SliceLayout(1, MFMA)
        )
        L = gl.zeros([BLOCK_M], gl.float32, layout=gl.SliceLayout(1, MFMA))
        acc = gl.zeros([BLOCK_M, HEAD], gl.float32, layout=MFMA)

        # tiles every row of the block sees whole, then the diagonal ones
        first_lim = ctx + qb_local * BLOCK_Q + 1
        last_lim = gl.minimum(ctx + qb_local * BLOCK_Q + BLOCK_Q, seq_len)
        n_full = first_lim // TILE
        n_all = gl.cdiv(last_lim, TILE)

        offs_kd = gl.arange(0, HEAD, layout=gl.SliceLayout(1, K_LOAD))
        offs_kt = gl.arange(0, TILE, layout=gl.SliceLayout(0, K_LOAD))
        k_off = offs_kd[:, None] + offs_kt[None, :] * k_stride1
        offs_vt = gl.arange(0, TILE, layout=gl.SliceLayout(1, V_LOAD))
        offs_vd = gl.arange(0, HEAD, layout=gl.SliceLayout(0, V_LOAD))
        v_off = offs_vt[:, None] * v_stride1 + offs_vd[None, :]

        k_bufs = gl.allocate_shared_memory(
            k_ptr.dtype.element_ty, [2, HEAD, TILE], K_SMEM
        )
        v_buf = gl.allocate_shared_memory(v_ptr.dtype.element_ty, [TILE, HEAD], V_SMEM)

        bt_row = bt_ptr + seq * bt_stride
        k_head = k_ptr + kv_head * k_stride2
        v_head = v_ptr + kv_head * v_stride2

        if n_full > 0:
            last = n_full - 1
            k_bufs.index(0).store(
                _kv_load(k_head, bt_row, 0, k_off, k_stride0, k_stride1, TPB, TILE)
            )
            k_bufs.index(1).store(
                _kv_load(
                    k_head,
                    bt_row,
                    gl.minimum(1, last),
                    k_off,
                    k_stride0,
                    k_stride1,
                    TPB,
                    TILE,
                )
            )
            v_buf.store(
                _kv_load(v_head, bt_row, 0, v_off, v_stride0, v_stride1, TPB, TILE)
            )
            k_regs = _kv_load(
                k_head,
                bt_row,
                gl.minimum(2, last),
                k_off,
                k_stride0,
                k_stride1,
                TPB,
                TILE,
            )
            v_regs = _kv_load(
                v_head,
                bt_row,
                gl.minimum(1, last),
                v_off,
                v_stride0,
                v_stride1,
                TPB,
                TILE,
            )
            gl.barrier()
            S = _qk(Q, k_bufs.index(0).load(DOT_K), qk_scale, MFMA, BLOCK_M, TILE)
            for j in range(0, n_full):
                gl.barrier()
                # K(j) was read in iteration j-1: its buffer takes K(j+2)
                k_bufs.index(j % 2).store(k_regs)
                k_regs = _kv_load(
                    k_head,
                    bt_row,
                    gl.minimum(j + 3, last),
                    k_off,
                    k_stride0,
                    k_stride1,
                    TPB,
                    TILE,
                )
                P, acc, M, L = _softmax(S, acc, M, L)
                S = _qk(
                    Q,
                    k_bufs.index((j + 1) % 2).load(DOT_K),
                    qk_scale,
                    MFMA,
                    BLOCK_M,
                    TILE,
                )
                v = v_buf.load(DOT_V)
                gl.barrier()
                v_buf.store(v_regs)
                v_regs = _kv_load(
                    v_head,
                    bt_row,
                    gl.minimum(j + 2, last),
                    v_off,
                    v_stride0,
                    v_stride1,
                    TPB,
                    TILE,
                )
                p8 = gl.convert_layout(P.to(v.dtype), DOT_P)
                acc = gl.amd.cdna3.mfma(p8, v, acc)
        for j in range(n_full, n_all):
            gl.barrier()
            blk = gl.load(bt_row + j // TPB).to(gl.int64)
            in_blk = (j % TPB) * TILE
            kv_ok_k = (j * TILE + offs_kt) < last_lim
            kv_ok_v = (j * TILE + offs_vt) < last_lim
            k_regs = gl.load(
                k_head + blk * k_stride0 + in_blk * k_stride1 + k_off,
                mask=kv_ok_k[None, :],
                other=0.0,
            )
            v_regs = gl.load(
                v_head + blk * v_stride0 + in_blk * v_stride1 + v_off,
                mask=kv_ok_v[:, None],
                other=0.0,
            )
            k_bufs.index(0).store(k_regs)
            v_buf.store(v_regs)
            gl.barrier()
            S = _qk(Q, k_bufs.index(0).load(DOT_K), qk_scale, MFMA, BLOCK_M, TILE)
            S = gl.where(
                (j * TILE + offs_tn)[None, :] < mask_lim[:, None], S, float("-inf")
            )
            P, acc, M, L = _softmax(S, acc, M, L)
            v = v_buf.load(DOT_V)
            p8 = gl.convert_layout(P.to(v.dtype), DOT_P)
            acc = gl.amd.cdna3.mfma(p8, v, acc)

        acc = acc * (v_scale / L)[:, None]
        offs_od = gl.arange(0, HEAD, layout=gl.SliceLayout(0, MFMA))
        qhead = kv_head * NUM_QPK + offs_m % NUM_QPK
        o_off = (
            (q_start + qpos)[:, None] * o_stride0
            + qhead[:, None] * o_stride1
            + offs_od[None, :]
        )
        gl.amd.cdna3.buffer_store(
            acc.to(out_ptr.dtype.element_ty),
            out_ptr,
            o_off,
            mask=(qpos < q_len)[:, None],
        )
