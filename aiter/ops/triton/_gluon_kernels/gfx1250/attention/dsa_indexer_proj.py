# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import math

import triton.experimental.gluon.language as gl
from triton.experimental import gluon

from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

_dsa_indexer_proj_repr = make_kernel_repr(
    "_dsa_indexer_proj_kernel",
    ["BM_Q", "BN_Q", "BK_Q", "KS_Q", "BM_KV", "BN_KV", "BK_KV", "KS_KV"],
)


def sliced_layouts(BM, BN, BK, KS, num_warps):
    """Layouts of one [KS, BM, BN] K-sliced tile: slice s holds K columns [s * BK / KS,
    (s + 1) * BK / KS) of every BK stage, the slices are summed once at the end (the
    reduction order of the a16w16 cluster / SLICED_K kernels; KS = 1 is the plain K chain
    of the bandwidth_bound / compute_bound ones). Warps take slices first, then N, then M."""
    # warp bases count 16 x 16 WMMA tiles along M and N
    bases, n_w, m_w = [], 1, 1
    for i in range(int(math.log2(num_warps))):
        if (1 << i) < KS:
            bases.append([1 << i, 0, 0])
        elif BN >= 32 * n_w:
            bases.append([0, 0, n_w])
            n_w *= 2
        elif BM >= 32 * m_w:
            bases.append([0, m_w, 0])
            m_w *= 2
        else:  # the tile is smaller than the warps: replicate
            bases.append([0, 0, 0])
    wmma = gl.amd.AMDWMMALayout(
        version=3,
        transposed=True,
        warp_bases=bases,
        reg_bases=[],
        instr_shape=[16, 16, 32],
        rank=3,
    )
    op_a = gl.DotOperandLayout(operand_index=0, parent=wmma, k_width=8)
    op_b = gl.DotOperandLayout(operand_index=1, parent=wmma, k_width=8)
    pad = [[min(BK, 512), 8]]
    sh_a = gl.PaddedSharedLayout.with_identity_for(pad, [BM, BK], [1, 0])
    sh_b = gl.PaddedSharedLayout.with_identity_for(pad, [BN, BK], [1, 0])
    red_smem = gl.PaddedSharedLayout.with_identity_for(
        [[BN, 4]], [KS, BM, BN], [2, 1, 0]
    )
    tn = min(32, BN // 4)
    red_reg = gl.BlockedLayout(
        [KS, 1, 4], [1, 32 // tn, tn], [1, num_warps, 1], [2, 1, 0]
    )
    return sh_a, sh_b, wmma, op_a, op_b, red_smem, red_reg


@gluon.jit
def _sliced_tile(
    a_ptr,
    b_ptr,
    c_ptr,
    M,
    N,
    K,
    stride_am,
    stride_bn,
    stride_cm,
    pid_m,
    pid_n,
    BM: gl.constexpr,
    BN: gl.constexpr,
    BK: gl.constexpr,
    KS: gl.constexpr,
    NB: gl.constexpr,
    SH_A: gl.constexpr,
    SH_B: gl.constexpr,
    WMMA: gl.constexpr,
    OP_A: gl.constexpr,
    OP_B: gl.constexpr,
    RED_SMEM: gl.constexpr,
    RED_REG: gl.constexpr,
    EPI: gl.constexpr = 0,
    pay_ptr=None,
    sc_ptr=None,
    w_ptr=None,
    weight_scale=1.0,
    softmax_scale=1.0,
):
    """C[BM, BN] tile of A[M, K] @ B[N, K]^T (row-major bf16), K-sliced as sliced_layouts."""
    a_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=a_ptr + (pid_m * BM).to(gl.int64) * stride_am,
        shape=(M - pid_m * BM, K),
        strides=(stride_am, 1),
        block_shape=(BM, BK),
        layout=SH_A,
    )
    b_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=b_ptr + (pid_n * BN).to(gl.int64) * stride_bn,
        shape=(N - pid_n * BN, K),
        strides=(stride_bn, 1),
        block_shape=(BN, BK),
        layout=SH_B,
    )
    a_buf = gl.allocate_shared_memory(a_ptr.type.element_ty, [NB, BM, BK], SH_A)
    b_buf = gl.allocate_shared_memory(b_ptr.type.element_ty, [NB, BN, BK], SH_B)
    nk = gl.cdiv(K, BK)
    for s in gl.static_range(NB - 1):
        gl.amd.gfx1250.tdm.async_load(a_desc, [0, s * BK], a_buf.index(s), pred=s < nk)
        gl.amd.gfx1250.tdm.async_load(b_desc, [0, s * BK], b_buf.index(s), pred=s < nk)
    acc = gl.zeros((KS, BM, BN), dtype=gl.float32, layout=WMMA)
    for i in range(nk):
        nxt = i + NB - 1
        # every wave is past its reads of slot nxt % NB (stage i - 1)
        gl.barrier()
        gl.amd.gfx1250.tdm.async_load(
            a_desc, [0, nxt * BK], a_buf.index(nxt % NB), pred=nxt < nk
        )
        gl.amd.gfx1250.tdm.async_load(
            b_desc, [0, nxt * BK], b_buf.index(nxt % NB), pred=nxt < nk
        )
        gl.amd.gfx1250.tdm.async_wait((NB - 1) * 2)
        gl.barrier()
        a = a_buf.index(i % NB).reshape([BM, KS, BK // KS]).permute([1, 0, 2])
        b = b_buf.index(i % NB).reshape([BN, KS, BK // KS]).permute([1, 2, 0])
        x = gl.amd.cdna4.async_copy.load_shared_relaxed(a, OP_A)
        y = gl.amd.cdna4.async_copy.load_shared_relaxed(b, OP_B)
        acc = gl.amd.gfx1250.wmma(x, y, acc)
    gl.amd.gfx1250.tdm.async_wait(0)
    gl.barrier()
    red = gl.allocate_shared_memory(gl.float32, [KS, BM, BN], RED_SMEM)
    red.store(acc)
    gl.barrier()
    out = gl.sum(red.load(RED_REG), axis=0)
    OUT: gl.constexpr = gl.SliceLayout(0, RED_REG)
    offs_m = pid_m * BM + gl.arange(0, BM, layout=gl.SliceLayout(1, OUT))
    offs_n = pid_n * BN + gl.arange(0, BN, layout=gl.SliceLayout(0, OUT))
    gl.store(
        c_ptr + offs_m[:, None].to(gl.int64) * stride_cm + offs_n[None, :],
        out.to(c_ptr.type.element_ty),
        mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
    )
    if EPI == 1:
        # MXFP4 of the bf16 C, natural [M, N / 128, 64] e2m1 + [M, N / 128, 4] e8m0 (the
        # vLLM prologue's _quantize): one e8m0 scale a 32-column group
        G: gl.constexpr = BN // 32
        QL: gl.constexpr = gl.BlockedLayout([1, 32], [32, 1], [gl.num_warps(), 1], [1, 0])
        v = gl.convert_layout(out.to(gl.bfloat16).to(gl.float32), QL)
        rows = gl.arange(0, BM, layout=gl.SliceLayout(1, QL))[:, None] + pid_m * BM
        cols = gl.arange(0, BN, layout=gl.SliceLayout(0, QL))[None, :] + pid_n * BN
        live = (rows < M) & (cols < N)
        p_off = gl.where(live, rows * (N // 2) + cols // 2, -1)
        v = gl.reshape(v, [BM, G, 32])
        scale = gl.maximum(gl.max(gl.abs(v), 2) / 6.0, 1.0e-4)
        bits = scale.to(gl.int32, bitcast=True)
        expo = gl.minimum(((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0), 254)
        scale = (expo << 23).to(gl.float32, bitcast=True)
        xq = v / gl.expand_dims(scale, 2)
        a = gl.abs(xq)
        code = (a > 0.25).to(gl.uint8)
        code += (a >= 0.75).to(gl.uint8)
        code += (a > 1.25).to(gl.uint8)
        code += (a >= 1.75).to(gl.uint8)
        code += (a > 2.5).to(gl.uint8)
        code += (a >= 3.5).to(gl.uint8)
        code += (a > 5.0).to(gl.uint8)
        code |= ((xq < 0) & (code != 0)).to(gl.uint8) << 3
        lo, hi = gl.split(gl.reshape(code, [BM, G, 16, 2]))
        p_lo, p_hi = gl.split(gl.reshape(p_off, [BM, G, 16, 2]))
        gl.store(pay_ptr + p_lo, lo | (hi << 4), mask=p_lo >= 0)
        # the group's scale byte: payload offset / 16 (64 bytes a head, 4 groups)
        s_off = gl.max(gl.reshape(p_off, [BM, G, 32]), 2)
        s_off = gl.where(s_off >= 0, s_off // 16, -1)
        gl.store(sc_ptr + s_off, expo.to(gl.uint8), mask=s_off >= 0)
    if EPI == 2:
        # head weights from columns N - H.. of the bf16 C (the vLLM prologue's)
        H: gl.constexpr = 32
        v = (out.to(gl.bfloat16).to(gl.float32) * weight_scale).to(gl.bfloat16)
        w = v.to(gl.float32) * softmax_scale
        cw = offs_n[None, :] - (N - H)
        gl.store(
            w_ptr + offs_m[:, None] * H + cw,
            w,
            mask=(offs_m[:, None] < M) & (cw >= 0) & (offs_n[None, :] < N),
        )


@gluon.jit(repr=_dsa_indexer_proj_repr)
def _dsa_indexer_proj_kernel(
    qa_ptr,  # bf16 [M, KQ] (row stride stride_qa)
    wq_ptr,  # bf16 [NQ, KQ]
    q_ptr,  # bf16 [M, NQ] out
    x_ptr,  # bf16 [M, KKV]
    wkv_ptr,  # bf16 [NKV, KKV]
    kv_ptr,  # bf16 [M, NKV] out
    pay_ptr,  # uint8 [M, NQ / 128, 64] e2m1 out (FUSED)
    sc_ptr,  # uint8 [M, NQ / 128, 4] e8m0 out (FUSED)
    w_ptr,  # fp32 [M, 32] head weights out (FUSED)
    weight_scale,
    softmax_scale,
    M,
    stride_qa,
    stride_x,
    stride_q,
    stride_kv,
    NQ: gl.constexpr,
    KQ: gl.constexpr,
    NKV: gl.constexpr,
    KKV: gl.constexpr,
    BM_Q: gl.constexpr,
    BN_Q: gl.constexpr,
    BK_Q: gl.constexpr,
    KS_Q: gl.constexpr,
    NB_Q: gl.constexpr,
    SH_A_Q: gl.constexpr,
    SH_B_Q: gl.constexpr,
    WMMA_Q: gl.constexpr,
    OP_A_Q: gl.constexpr,
    OP_B_Q: gl.constexpr,
    RED_SMEM_Q: gl.constexpr,
    RED_REG_Q: gl.constexpr,
    BM_KV: gl.constexpr,
    BN_KV: gl.constexpr,
    BK_KV: gl.constexpr,
    KS_KV: gl.constexpr,
    NB_KV: gl.constexpr,
    SH_A_KV: gl.constexpr,
    SH_B_KV: gl.constexpr,
    WMMA_KV: gl.constexpr,
    OP_A_KV: gl.constexpr,
    OP_B_KV: gl.constexpr,
    RED_SMEM_KV: gl.constexpr,
    RED_REG_KV: gl.constexpr,
    FUSED: gl.constexpr = False,
):
    """wq_index(q_a) and wkv_index(x) in one launch: the wkv tiles (longer K) first, then
    the wq tiles; each problem keeps the K-slice reduction of its a16w16 config. FUSED
    also writes the MXFP4 q and the head weights of the vLLM indexer prologue."""
    pid = gl.program_id(0)
    m_kv = gl.cdiv(M, BM_KV)
    tiles_kv = m_kv * gl.cdiv(NKV, BN_KV)
    if pid < tiles_kv:
        _sliced_tile(
            x_ptr,
            wkv_ptr,
            kv_ptr,
            M,
            NKV,
            KKV,
            stride_x,
            KKV,
            stride_kv,
            pid % m_kv,
            pid // m_kv,
            BM_KV,
            BN_KV,
            BK_KV,
            KS_KV,
            NB_KV,
            SH_A_KV,
            SH_B_KV,
            WMMA_KV,
            OP_A_KV,
            OP_B_KV,
            RED_SMEM_KV,
            RED_REG_KV,
            2 if FUSED else 0,
            pay_ptr,
            sc_ptr,
            w_ptr,
            weight_scale,
            softmax_scale,
        )
    else:
        p = pid - tiles_kv
        m_q = gl.cdiv(M, BM_Q)
        _sliced_tile(
            qa_ptr,
            wq_ptr,
            q_ptr,
            M,
            NQ,
            KQ,
            stride_qa,
            KQ,
            stride_q,
            p % m_q,
            p // m_q,
            BM_Q,
            BN_Q,
            BK_Q,
            KS_Q,
            NB_Q,
            SH_A_Q,
            SH_B_Q,
            WMMA_Q,
            OP_A_Q,
            OP_B_Q,
            RED_SMEM_Q,
            RED_REG_Q,
            1 if FUSED else 0,
            pay_ptr,
            sc_ptr,
            w_ptr,
            weight_scale,
            softmax_scale,
        )
