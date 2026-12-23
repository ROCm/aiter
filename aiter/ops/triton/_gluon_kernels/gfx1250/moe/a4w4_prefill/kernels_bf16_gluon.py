"""Gluon gfx1250 TDM Compute-Bound Fused Mixed-Dtype Front GEMM & Fused RMSNorm+UpProj+Residual Tail GEMM (v2: with SPLIT_TAIL!).

Clones aiter's gfx1250 compute_bound TDM + ds_read/wmma pipelined BF16 GEMM mainloop + SPLIT_TAIL ragged-wave splitter:
  1. Single-Launch Mixed-Dtype Fused Front GEMM (h_in [M,7168] -> s_act [M,1536] BF16 post-SiTUv2 +
     routed_in [M,3584] BF16 + logits [M,896] EXACT FP32!):
     - Reads h_in ONCE instead of 3x; ZERO 216 MB FP32 intermediate buffer!
     - Collapses 4 launches (w_sgu + SiTUv2 + w_gate FP32 + w_down) into 1 SINGLE LAUNCH!
     - Writes EXACT FP32 for the 896 router columns (0/M top-16 mismatches per X #0208!).
     - SPLIT_TAIL splits ragged trailing wave tiles into 2x2 / 2x1 / 1x2 sub-tiles across all 256 CUs!
  2. Fused RMSNorm + Up-Proj + Residual Add Tail GEMM ([M,3584] @ [3584, N_up]):
     - Scales acc * inv_rms[:, None] (+ optional y_shared) in the compute_bound TDM BF16 epilogue!
     - Eliminates the entire 102 MB RMSNorm BF16 round-trip AND the separate residual add launch!
"""
from __future__ import annotations

import torch
import triton
import triton.experimental.gluon.language as gl
from triton.experimental import gluon

from aiter.ops.triton._gluon_kernels.gfx1250.gemm.basic.gemm_a16w16 import (
    _load_operand_a,
    _load_operand_b,
    _tile_coords,
    create_shared_layout_c,
    create_shared_layouts,
    create_store_layout,
    create_wmma_layouts,
)
from aiter.ops.triton.gemm.basic.gemm_a16w16 import _split_tail_plan
from aiter.ops.triton._triton_kernels.moe.activations import _situ
from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr


@gluon.jit
def _compute_bound_mainloop_tn(
    pid_m, pid_n,
    a_ptr, b_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    SHARED_LAYOUT_A: gl.constexpr,
    SHARED_LAYOUT_B: gl.constexpr,
    WMMA_LAYOUT: gl.constexpr,
    OPERAND_LAYOUT_A: gl.constexpr,
    OPERAND_LAYOUT_B: gl.constexpr,
):
    LAYOUT: gl.constexpr = "TN"
    a_base = a_ptr + (pid_m * BLOCK_M).to(gl.int64) * stride_am
    b_base = b_ptr + (pid_n * BLOCK_N).to(gl.int64) * stride_bn

    a_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=a_base, shape=(M - pid_m * BLOCK_M, K), strides=(stride_am, stride_ak),
        block_shape=(BLOCK_M, BLOCK_K), layout=SHARED_LAYOUT_A,
    )
    b_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=b_base, shape=(N - pid_n * BLOCK_N, K), strides=(stride_bn, stride_bk),
        block_shape=(BLOCK_N, BLOCK_K), layout=SHARED_LAYOUT_B,
    )

    a_buffer = gl.allocate_shared_memory(a_ptr.type.element_ty, shape=[NUM_BUFFERS, BLOCK_M, BLOCK_K], layout=SHARED_LAYOUT_A)
    b_buffer = gl.allocate_shared_memory(b_ptr.type.element_ty, shape=[NUM_BUFFERS, BLOCK_N, BLOCK_K], layout=SHARED_LAYOUT_B)

    load_idx = 0
    compute_idx = 0
    acc = gl.zeros((BLOCK_M, BLOCK_N), dtype=gl.float32, layout=WMMA_LAYOUT)

    for _ in gl.static_range(NUM_BUFFERS - 1):
        gl.amd.gfx1250.tdm.async_load(a_desc, [0, 0], a_buffer.index(load_idx % NUM_BUFFERS))
        gl.amd.gfx1250.tdm.async_load(b_desc, [0, 0], b_buffer.index(load_idx % NUM_BUFFERS))
        a_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(a_desc, add_offsets=[0, BLOCK_K])
        b_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(b_desc, add_offsets=[0, BLOCK_K])
        load_idx += 1

    num_k_tiles = gl.cdiv(K, BLOCK_K)
    gl.amd.gfx1250.tdm.async_wait((NUM_BUFFERS - 2) * 2)
    cur_a = _load_operand_a(a_buffer.index(0), LAYOUT, OPERAND_LAYOUT_A, 0)
    cur_b = _load_operand_b(b_buffer.index(0), LAYOUT, OPERAND_LAYOUT_B, 0)

    for _ in range(num_k_tiles - (NUM_BUFFERS - 1)):
        acc = gl.amd.gfx1250.wmma(cur_a, cur_b, acc)
        gl.amd.gfx1250.tdm.async_load(a_desc, [0, 0], a_buffer.index(load_idx % NUM_BUFFERS))
        gl.amd.gfx1250.tdm.async_load(b_desc, [0, 0], b_buffer.index(load_idx % NUM_BUFFERS))
        a_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(a_desc, add_offsets=[0, BLOCK_K])
        b_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(b_desc, add_offsets=[0, BLOCK_K])
        gl.amd.gfx1250.tdm.async_wait((NUM_BUFFERS - 2) * 2)
        load_idx += 1
        cur_a = _load_operand_a(a_buffer.index((compute_idx + 1) % NUM_BUFFERS), LAYOUT, OPERAND_LAYOUT_A, 0)
        cur_b = _load_operand_b(b_buffer.index((compute_idx + 1) % NUM_BUFFERS), LAYOUT, OPERAND_LAYOUT_B, 0)
        compute_idx += 1

    for rem in gl.static_range(NUM_BUFFERS - 2):
        gl.amd.gfx1250.tdm.async_wait((NUM_BUFFERS - 3 - rem) * 2)
        next_a = _load_operand_a(a_buffer.index((compute_idx + 1) % NUM_BUFFERS), LAYOUT, OPERAND_LAYOUT_A, 0)
        next_b = _load_operand_b(b_buffer.index((compute_idx + 1) % NUM_BUFFERS), LAYOUT, OPERAND_LAYOUT_B, 0)
        acc = gl.amd.gfx1250.wmma(cur_a, cur_b, acc)
        cur_a = next_a
        cur_b = next_b
        compute_idx += 1

    acc = gl.amd.gfx1250.wmma(cur_a, cur_b, acc)
    return acc


@gluon.jit
def _front_mixed_tile(
    pid_m, pid_n,
    H, W, OutSgu, OutRtd, OutLog,
    M,
    stride_hm, stride_hk, stride_wn, stride_wk,
    stride_sm, stride_sn, stride_rm, stride_rn, stride_lm, stride_ln,
    K: gl.constexpr, N_SGU: gl.constexpr, N_RTD: gl.constexpr, N_GATE: gl.constexpr,
    BLOCK_M: gl.constexpr, BLOCK_N: gl.constexpr, BLOCK_K: gl.constexpr, NUM_BUFFERS: gl.constexpr,
    FUSED_SITU: gl.constexpr,
    SHARED_LAYOUT_A: gl.constexpr, SHARED_LAYOUT_B: gl.constexpr,
    SHARED_LAYOUT_C_BF16: gl.constexpr, SHARED_LAYOUT_C_SITU: gl.constexpr,
    WMMA_LAYOUT: gl.constexpr, OPERAND_LAYOUT_A: gl.constexpr, OPERAND_LAYOUT_B: gl.constexpr,
    STORE_LAYOUT_F32: gl.constexpr,
):
    N_TOT: gl.constexpr = N_SGU + N_RTD + N_GATE
    N_GATE_START: gl.constexpr = N_SGU + N_RTD
    acc = _compute_bound_mainloop_tn(
        pid_m, pid_n, H, W, M, N_TOT, K,
        stride_hm, stride_hk, stride_wk, stride_wn,
        BLOCK_M, BLOCK_N, BLOCK_K, NUM_BUFFERS,
        SHARED_LAYOUT_A, SHARED_LAYOUT_B, WMMA_LAYOUT, OPERAND_LAYOUT_A, OPERAND_LAYOUT_B,
    )
    n0 = pid_n * BLOCK_N
    m0 = pid_m * BLOCK_M
    if n0 < N_SGU:
        if FUSED_SITU:
            s_out = _situ(acc, 4.0, 25.0).to(gl.bfloat16)
            c_buf = gl.allocate_shared_memory(gl.bfloat16, shape=[BLOCK_M, BLOCK_N // 2], layout=SHARED_LAYOUT_C_SITU)
            c_buf.store(s_out)
            gl.barrier()
            c_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
                base=OutSgu, shape=(M, N_SGU // 2), strides=(stride_sm, stride_sn),
                block_shape=(BLOCK_M, BLOCK_N // 2), layout=SHARED_LAYOUT_C_SITU,
            )
            gl.amd.gfx1250.tdm.async_store(c_desc, [m0, n0 // 2], c_buf)
            gl.amd.gfx1250.tdm.async_wait(0)
        else:
            c_buf = gl.allocate_shared_memory(gl.bfloat16, shape=[BLOCK_M, BLOCK_N], layout=SHARED_LAYOUT_C_BF16)
            c_buf.store(acc.to(gl.bfloat16))
            gl.barrier()
            c_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
                base=OutSgu, shape=(M, N_SGU), strides=(stride_sm, stride_sn),
                block_shape=(BLOCK_M, BLOCK_N), layout=SHARED_LAYOUT_C_BF16,
            )
            gl.amd.gfx1250.tdm.async_store(c_desc, [m0, n0], c_buf)
            gl.amd.gfx1250.tdm.async_wait(0)
    elif n0 < N_GATE_START:
        c_buf = gl.allocate_shared_memory(gl.bfloat16, shape=[BLOCK_M, BLOCK_N], layout=SHARED_LAYOUT_C_BF16)
        c_buf.store(acc.to(gl.bfloat16))
        gl.barrier()
        c_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
            base=OutRtd, shape=(M, N_RTD), strides=(stride_rm, stride_rn),
            block_shape=(BLOCK_M, BLOCK_N), layout=SHARED_LAYOUT_C_BF16,
        )
        gl.amd.gfx1250.tdm.async_store(c_desc, [m0, n0 - N_SGU], c_buf)
        gl.amd.gfx1250.tdm.async_wait(0)
    else:
        g0 = n0 - N_GATE_START
        out_f32 = gl.convert_layout(acc, STORE_LAYOUT_F32)
        offs_m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, STORE_LAYOUT_F32))
        offs_n = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, STORE_LAYOUT_F32))
        base_g = OutLog + m0.to(gl.int64) * stride_lm + g0.to(gl.int64) * stride_ln
        gl.amd.gfx1250.buffer_store(
            out_f32, base_g,
            offs_m[:, None] * stride_lm + offs_n[None, :] * stride_ln,
            mask=((m0 + offs_m) < M)[:, None] & ((g0 + offs_n) < N_GATE)[None, :],
        )


_front_gluon_repr = make_kernel_repr(
    "_gluon_bf16_front_mixed_kernel",
    ["BLOCK_M", "BLOCK_N", "BLOCK_K", "NUM_BUFFERS", "GROUP_SIZE_M", "B2B_WMMA", "FUSED_SITU", "TAIL_SPLIT_M", "TAIL_SPLIT_N", "num_warps"],
)


@gluon.jit(repr=_front_gluon_repr)
def _gluon_bf16_front_mixed_kernel(
    H, W, OutSgu, OutRtd, OutLog, M, NUM_FULL,
    stride_hm, stride_hk, stride_wn, stride_wk,
    stride_sm, stride_sn, stride_rm, stride_rn, stride_lm, stride_ln,
    K: gl.constexpr, N_SGU: gl.constexpr, N_RTD: gl.constexpr, N_GATE: gl.constexpr,
    BLOCK_M: gl.constexpr, BLOCK_N: gl.constexpr, BLOCK_K: gl.constexpr, NUM_BUFFERS: gl.constexpr,
    GROUP_SIZE_M: gl.constexpr, B2B_WMMA: gl.constexpr, FUSED_SITU: gl.constexpr,
    TAIL_SPLIT_M: gl.constexpr, TAIL_SPLIT_N: gl.constexpr,
    SHARED_LAYOUT_A: gl.constexpr, SHARED_LAYOUT_B: gl.constexpr,
    SHARED_LAYOUT_C_BF16: gl.constexpr, SHARED_LAYOUT_C_SITU: gl.constexpr,
    SHARED_LAYOUT_A_TAIL: gl.constexpr, SHARED_LAYOUT_B_TAIL: gl.constexpr,
    SHARED_LAYOUT_C_BF16_TAIL: gl.constexpr, SHARED_LAYOUT_C_SITU_TAIL: gl.constexpr,
    WMMA_LAYOUT: gl.constexpr, OPERAND_LAYOUT_A: gl.constexpr, OPERAND_LAYOUT_B: gl.constexpr,
    STORE_LAYOUT_F32: gl.constexpr, STORE_LAYOUT_F32_TAIL: gl.constexpr,
    num_warps: gl.constexpr,
):
    N_TOT: gl.constexpr = N_SGU + N_RTD + N_GATE
    if B2B_WMMA:
        gl.inline_asm_elementwise(
            "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 2, 1), 1; v_mov_b32 $0, 0;",
            constraints="=v", args=[], dtype=gl.int32, is_pure=False, pack=1,
        )

    pid = gl.program_id(axis=0)
    if (TAIL_SPLIT_M * TAIL_SPLIT_N == 1) or (pid < NUM_FULL):
        pid_m, pid_n = _tile_coords(pid, M, N_TOT, BLOCK_M, BLOCK_N, GROUP_SIZE_M)
        _front_mixed_tile(
            pid_m, pid_n, H, W, OutSgu, OutRtd, OutLog, M,
            stride_hm, stride_hk, stride_wn, stride_wk,
            stride_sm, stride_sn, stride_rm, stride_rn, stride_lm, stride_ln,
            K, N_SGU, N_RTD, N_GATE, BLOCK_M, BLOCK_N, BLOCK_K, NUM_BUFFERS, FUSED_SITU,
            SHARED_LAYOUT_A, SHARED_LAYOUT_B, SHARED_LAYOUT_C_BF16, SHARED_LAYOUT_C_SITU,
            WMMA_LAYOUT, OPERAND_LAYOUT_A, OPERAND_LAYOUT_B, STORE_LAYOUT_F32,
        )
    else:
        SPLIT: gl.constexpr = TAIL_SPLIT_M * TAIL_SPLIT_N
        SUB_M: gl.constexpr = BLOCK_M // TAIL_SPLIT_M
        SUB_N: gl.constexpr = BLOCK_N // TAIL_SPLIT_N
        q = pid - NUM_FULL
        sub = q % SPLIT
        pid_m, pid_n = _tile_coords(NUM_FULL + q // SPLIT, M, N_TOT, BLOCK_M, BLOCK_N, GROUP_SIZE_M)
        sub_m = pid_m * TAIL_SPLIT_M + sub % TAIL_SPLIT_M
        sub_n = pid_n * TAIL_SPLIT_N + sub // TAIL_SPLIT_M
        if (sub_m * SUB_M < M) & (sub_n * SUB_N < N_TOT):
            _front_mixed_tile(
                sub_m, sub_n, H, W, OutSgu, OutRtd, OutLog, M,
                stride_hm, stride_hk, stride_wn, stride_wk,
                stride_sm, stride_sn, stride_rm, stride_rn, stride_lm, stride_ln,
                K, N_SGU, N_RTD, N_GATE, SUB_M, SUB_N, BLOCK_K, NUM_BUFFERS, FUSED_SITU,
                SHARED_LAYOUT_A_TAIL, SHARED_LAYOUT_B_TAIL, SHARED_LAYOUT_C_BF16_TAIL, SHARED_LAYOUT_C_SITU_TAIL,
                WMMA_LAYOUT, OPERAND_LAYOUT_A, OPERAND_LAYOUT_B, STORE_LAYOUT_F32_TAIL,
            )


def launch_gluon_front_mixed(
    h_in, w_front_reord, *,
    fused_situ: bool = True,
    bm: int = 256, bn: int = 128, bk: int = 128, num_buffers: int = 3,
    group_m: int = 0, nw: int = 4, b2b_wmma: int = 0, waves_per_eu: int = 1,
    split_tail: bool = True,
):
    M, K = h_in.shape
    assert K == 7168 and w_front_reord.shape == (7552, 7168)
    out_sgu = torch.empty((M, 1536 if fused_situ else 3072), dtype=torch.bfloat16, device=h_in.device)
    out_rtd = torch.empty((M, 3584), dtype=torch.bfloat16, device=h_in.device)
    out_log = torch.empty((M, 896), dtype=torch.float32, device=h_in.device)

    wmma_l, op_a, op_b = create_wmma_layouts(nw)
    sh_a, sh_b = create_shared_layouts(bm, bn, bk, "TN", elem_bits=16)
    sh_c = create_shared_layout_c(bm, bn)
    sh_c_situ = create_shared_layout_c(bm, bn // 2)
    st_f32 = create_store_layout(bn, nw, elem_bits=32)

    num_tiles = triton.cdiv(M, bm) * triton.cdiv(7552, bn)
    plan = _split_tail_plan(num_tiles, 256, bm, bn, min_sub=64) if split_tail else None
    if plan is not None:
        num_full, sm, sn = plan
        sub_m, sub_n = bm // sm, bn // sn
        sh_at, sh_bt = create_shared_layouts(sub_m, sub_n, bk, "TN", elem_bits=16)
        sh_ct = create_shared_layout_c(sub_m, sub_n)
        sh_ct_situ = create_shared_layout_c(sub_m, sub_n // 2)
        st_f32t = create_store_layout(sub_n, nw, elem_bits=32)
        grid = (num_full + (num_tiles - num_full) * sm * sn,)
    else:
        num_full, sm, sn = 0, 1, 1
        sh_at, sh_bt, sh_ct, sh_ct_situ, st_f32t = sh_a, sh_b, sh_c, sh_c_situ, st_f32
        grid = (num_tiles,)

    extra = {"waves_per_eu": waves_per_eu} if waves_per_eu > 0 else {}
    _gluon_bf16_front_mixed_kernel[grid](
        h_in, w_front_reord, out_sgu, out_rtd, out_log, M, num_full,
        h_in.stride(0), h_in.stride(1),
        w_front_reord.stride(0), w_front_reord.stride(1),
        out_sgu.stride(0), out_sgu.stride(1),
        out_rtd.stride(0), out_rtd.stride(1),
        out_log.stride(0), out_log.stride(1),
        K=7168, N_SGU=3072, N_RTD=3584, N_GATE=896,
        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, NUM_BUFFERS=num_buffers,
        GROUP_SIZE_M=group_m, B2B_WMMA=int(b2b_wmma), FUSED_SITU=fused_situ,
        TAIL_SPLIT_M=sm, TAIL_SPLIT_N=sn,
        SHARED_LAYOUT_A=sh_a, SHARED_LAYOUT_B=sh_b,
        SHARED_LAYOUT_C_BF16=sh_c, SHARED_LAYOUT_C_SITU=sh_c_situ,
        SHARED_LAYOUT_A_TAIL=sh_at, SHARED_LAYOUT_B_TAIL=sh_bt,
        SHARED_LAYOUT_C_BF16_TAIL=sh_ct, SHARED_LAYOUT_C_SITU_TAIL=sh_ct_situ,
        WMMA_LAYOUT=wmma_l, OPERAND_LAYOUT_A=op_a, OPERAND_LAYOUT_B=op_b,
        STORE_LAYOUT_F32=st_f32, STORE_LAYOUT_F32_TAIL=st_f32t,
        num_warps=nw, **extra,
    )
    return out_sgu, out_log, out_rtd


@gluon.jit
def _tail_fused_tile(
    pid_m, pid_n,
    X, W, InvRms, Res, Out,
    M, N, K,
    stride_xm, stride_xk, stride_wn, stride_wk,
    stride_rm, stride_rn, stride_om, stride_on,
    BLOCK_M: gl.constexpr, BLOCK_N: gl.constexpr, BLOCK_K: gl.constexpr, NUM_BUFFERS: gl.constexpr,
    HAS_RES: gl.constexpr,
    SHARED_LAYOUT_A: gl.constexpr, SHARED_LAYOUT_B: gl.constexpr, SHARED_LAYOUT_C: gl.constexpr,
    WMMA_LAYOUT: gl.constexpr, OPERAND_LAYOUT_A: gl.constexpr, OPERAND_LAYOUT_B: gl.constexpr,
):
    acc = _compute_bound_mainloop_tn(
        pid_m, pid_n, X, W, M, N, K,
        stride_xm, stride_xk, stride_wk, stride_wn,
        BLOCK_M, BLOCK_N, BLOCK_K, NUM_BUFFERS,
        SHARED_LAYOUT_A, SHARED_LAYOUT_B, WMMA_LAYOUT, OPERAND_LAYOUT_A, OPERAND_LAYOUT_B,
    )
    m0 = pid_m * BLOCK_M
    n0 = pid_n * BLOCK_N
    offs_m = m0 + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, WMMA_LAYOUT))
    ir = gl.amd.gfx1250.buffer_load(InvRms, offs_m, mask=offs_m < M, other=0.0)
    acc = acc * ir[:, None]
    if HAS_RES:
        offs_n = n0 + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, WMMA_LAYOUT))
        r_base = Res + m0.to(gl.int64) * stride_rm + n0.to(gl.int64) * stride_rn
        offs_r = (offs_m - m0)[:, None] * stride_rm + (offs_n - n0)[None, :] * stride_rn
        res = gl.amd.gfx1250.buffer_load(r_base, offs_r, mask=(offs_m < M)[:, None] & (offs_n < N)[None, :], other=0.0)
        acc = acc + res.to(gl.float32)

    c_buf = gl.allocate_shared_memory(gl.bfloat16, shape=[BLOCK_M, BLOCK_N], layout=SHARED_LAYOUT_C)
    c_buf.store(acc.to(gl.bfloat16))
    gl.barrier()
    c_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=Out, shape=(M, N), strides=(stride_om, stride_on),
        block_shape=(BLOCK_M, BLOCK_N), layout=SHARED_LAYOUT_C,
    )
    gl.amd.gfx1250.tdm.async_store(c_desc, [m0, n0], c_buf)
    gl.amd.gfx1250.tdm.async_wait(0)


_tail_gluon_repr = make_kernel_repr(
    "_gluon_bf16_tail_fused_kernel",
    ["BLOCK_M", "BLOCK_N", "BLOCK_K", "NUM_BUFFERS", "GROUP_SIZE_M", "B2B_WMMA", "HAS_RES", "TAIL_SPLIT_M", "TAIL_SPLIT_N", "num_warps"],
)


@gluon.jit(repr=_tail_gluon_repr)
def _gluon_bf16_tail_fused_kernel(
    X, W, InvRms, Res, Out, M, N, K, NUM_FULL,
    stride_xm, stride_xk, stride_wn, stride_wk,
    stride_rm, stride_rn, stride_om, stride_on,
    BLOCK_M: gl.constexpr, BLOCK_N: gl.constexpr, BLOCK_K: gl.constexpr, NUM_BUFFERS: gl.constexpr,
    GROUP_SIZE_M: gl.constexpr, B2B_WMMA: gl.constexpr, HAS_RES: gl.constexpr,
    TAIL_SPLIT_M: gl.constexpr, TAIL_SPLIT_N: gl.constexpr,
    SHARED_LAYOUT_A: gl.constexpr, SHARED_LAYOUT_B: gl.constexpr, SHARED_LAYOUT_C: gl.constexpr,
    SHARED_LAYOUT_A_TAIL: gl.constexpr, SHARED_LAYOUT_B_TAIL: gl.constexpr, SHARED_LAYOUT_C_TAIL: gl.constexpr,
    WMMA_LAYOUT: gl.constexpr, OPERAND_LAYOUT_A: gl.constexpr, OPERAND_LAYOUT_B: gl.constexpr,
    num_warps: gl.constexpr,
):
    if B2B_WMMA:
        gl.inline_asm_elementwise(
            "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 2, 1), 1; v_mov_b32 $0, 0;",
            constraints="=v", args=[], dtype=gl.int32, is_pure=False, pack=1,
        )

    pid = gl.program_id(axis=0)
    if (TAIL_SPLIT_M * TAIL_SPLIT_N == 1) or (pid < NUM_FULL):
        pid_m, pid_n = _tile_coords(pid, M, N, BLOCK_M, BLOCK_N, GROUP_SIZE_M)
        _tail_fused_tile(
            pid_m, pid_n, X, W, InvRms, Res, Out, M, N, K,
            stride_xm, stride_xk, stride_wn, stride_wk,
            stride_rm, stride_rn, stride_om, stride_on,
            BLOCK_M, BLOCK_N, BLOCK_K, NUM_BUFFERS, HAS_RES,
            SHARED_LAYOUT_A, SHARED_LAYOUT_B, SHARED_LAYOUT_C,
            WMMA_LAYOUT, OPERAND_LAYOUT_A, OPERAND_LAYOUT_B,
        )
    else:
        SPLIT: gl.constexpr = TAIL_SPLIT_M * TAIL_SPLIT_N
        SUB_M: gl.constexpr = BLOCK_M // TAIL_SPLIT_M
        SUB_N: gl.constexpr = BLOCK_N // TAIL_SPLIT_N
        q = pid - NUM_FULL
        sub = q % SPLIT
        pid_m, pid_n = _tile_coords(NUM_FULL + q // SPLIT, M, N, BLOCK_M, BLOCK_N, GROUP_SIZE_M)
        sub_m = pid_m * TAIL_SPLIT_M + sub % TAIL_SPLIT_M
        sub_n = pid_n * TAIL_SPLIT_N + sub // TAIL_SPLIT_M
        if (sub_m * SUB_M < M) & (sub_n * SUB_N < N):
            _tail_fused_tile(
                sub_m, sub_n, X, W, InvRms, Res, Out, M, N, K,
                stride_xm, stride_xk, stride_wn, stride_wk,
                stride_rm, stride_rn, stride_om, stride_on,
                SUB_M, SUB_N, BLOCK_K, NUM_BUFFERS, HAS_RES,
                SHARED_LAYOUT_A_TAIL, SHARED_LAYOUT_B_TAIL, SHARED_LAYOUT_C_TAIL,
                WMMA_LAYOUT, OPERAND_LAYOUT_A, OPERAND_LAYOUT_B,
            )


def launch_gluon_tail_fused(
    x, w_eff, inv_rms, res=None, *,
    bm: int = 256, bn: int = 256, bk: int = 64, num_buffers: int = 4,
    group_m: int = 0, nw: int = 4, b2b_wmma: int = 0, waves_per_eu: int = 1,
    split_tail: bool = True,
):
    M, K = x.shape
    N, K2 = w_eff.shape
    assert K == K2
    out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    wmma_l, op_a, op_b = create_wmma_layouts(nw)
    sh_a, sh_b = create_shared_layouts(bm, bn, bk, "TN", elem_bits=16)
    sh_c = create_shared_layout_c(bm, bn)

    num_tiles = triton.cdiv(M, bm) * triton.cdiv(N, bn)
    plan = _split_tail_plan(num_tiles, 256, bm, bn, min_sub=64) if split_tail else None
    if plan is not None:
        num_full, sm, sn = plan
        sub_m, sub_n = bm // sm, bn // sn
        sh_at, sh_bt = create_shared_layouts(sub_m, sub_n, bk, "TN", elem_bits=16)
        sh_ct = create_shared_layout_c(sub_m, sub_n)
        grid = (num_full + (num_tiles - num_full) * sm * sn,)
    else:
        num_full, sm, sn = 0, 1, 1
        sh_at, sh_bt, sh_ct = sh_a, sh_b, sh_c
        grid = (num_tiles,)

    extra = {"waves_per_eu": waves_per_eu} if waves_per_eu > 0 else {}
    _gluon_bf16_tail_fused_kernel[grid](
        x, w_eff, inv_rms, res if res is not None else out, out, M, N, K, num_full,
        x.stride(0), x.stride(1),
        w_eff.stride(0), w_eff.stride(1),
        res.stride(0) if res is not None else 0,
        res.stride(1) if res is not None else 0,
        out.stride(0), out.stride(1),
        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, NUM_BUFFERS=num_buffers,
        GROUP_SIZE_M=group_m, B2B_WMMA=int(b2b_wmma), HAS_RES=(res is not None),
        TAIL_SPLIT_M=sm, TAIL_SPLIT_N=sn,
        SHARED_LAYOUT_A=sh_a, SHARED_LAYOUT_B=sh_b, SHARED_LAYOUT_C=sh_c,
        SHARED_LAYOUT_A_TAIL=sh_at, SHARED_LAYOUT_B_TAIL=sh_bt, SHARED_LAYOUT_C_TAIL=sh_ct,
        WMMA_LAYOUT=wmma_l, OPERAND_LAYOUT_A=op_a, OPERAND_LAYOUT_B=op_b,
        num_warps=nw, **extra,
    )
    return out
