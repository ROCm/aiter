"""TRUE Split-K-by-2 (Full-Width X Gather + Split-K2 W/Register-Prefetch + Overlapped Prologue) for MI455X gfx1250!

Key breakthrough vs naive K=128:
- KEEPS x_desc at FULL BLOCK_K (128B for BK=256, 256B for BK=512 -> ZERO extra async_gather instructions,
  ZERO extra s_barriers!) and slices x_buf/xs_buf in LDS (.slice(0, HALF_K_X, 1) and .slice(HALF_K_X, HALF_K_X, 1)).
- Stores W & WS in [NUM_BUFFERS, 2, ...] sub-slots (.index(s).index(0/1)) -> ZERO MLIR SharedLinearEncodingAttr slice bugs!
- Overlapped Prologue: issues x[0], xs[0], w[0][0], ws[0][0] (Batch A0), then w[0][1], ws[0][1] (Batch B0),
  waits ONLY for Batch A0 (async_wait(2)), starts wmma(0.h0) IMMEDIATELY while Batch B0 & Batch A1 are in flight!
- True Register Prefetch: ds_load(h1) runs during wmma(h0), ds_load(next.h0) runs during wmma(h1)!
- Cuts cur_x/cur_w VGPRs in HALF -> unlocks 3 WGs/CU on b64+FOLD_TAIL=32 with ZERO spills!
- Supports NW=8 warp_mode=1 (warp_bases=[[0,1],[0,2],[0,4]], 8 warps on N!) -> drops BM=128+f32 VGPRs 511->~230 (16 waves/CU)!
"""
from __future__ import annotations

import functools
import torch
import triton
import triton.experimental.gluon.language as gl
from triton.experimental import gluon

from aiter.ops.triton._triton_kernels.common.pid_preprocessing import pid_grid, remap_xcd
from aiter.ops.triton._triton_kernels.moe.activations import _situ
from aiter.ops.triton.moe.reduce import reduce_grouped, validate_reduce_out
from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

from .kernels import (
    _fp4_wmma_m,
    _kimi_roundup_fp4,
    unshuffle_weights_gfx1250,
    unswizzle_scales_gfx1250,
)


@functools.lru_cache(maxsize=None)
def get_true_sk2_layouts(
    BLOCK_M: int,
    FOLD_TAIL: int,
    BLOCK_N: int,
    BLOCK_K: int,
    num_warps: int,
    has_gather: bool,
    gather_idx_bitwidth: int,
    warp_mode: int = 0,
    x_pad: int = 16,
):
    PACKED_BLOCK_K_X = BLOCK_K // 2
    MX_SCALE_BLOCK_K = BLOCK_K // 32
    HALF_MX_K = MX_SCALE_BLOCK_K // 2
    wmma_m = _fp4_wmma_m()  # 32

    if num_warps == 4:
        warp_bases = [[0, 1], [0, 2]] if warp_mode == 0 else [[0, 1], [1, 0]]
    elif num_warps == 8:
        # warp_mode=1: ALL 8 warps on N ([[0,1],[0,2],[0,4]]) -> halves VGPRs for BM=128+FOLD_TAIL!
        warp_bases = [[1, 0], [0, 1], [0, 2]] if warp_mode == 0 else [[0, 1], [0, 2], [0, 4]]
    else:
        raise ValueError(num_warps)

    WMMA_LAYOUT = gl.amd.AMDWMMALayout(
        version=3, transposed=True, warp_bases=warp_bases, reg_bases=[], instr_shape=[wmma_m, 16, 128]
    )
    WMMA_LAYOUT_PACKED = gl.amd.AMDWMMALayout(
        version=3, transposed=True, warp_bases=warp_bases, reg_bases=[], instr_shape=[wmma_m, 16, 64]
    )
    DOT_LAYOUT_X = gl.DotOperandLayout(operand_index=0, parent=WMMA_LAYOUT_PACKED, k_width=16)
    DOT_LAYOUT_W = gl.DotOperandLayout(operand_index=1, parent=WMMA_LAYOUT_PACKED, k_width=16)
    DOT_LAYOUT_X_SCALES_HALF = gl.amd.gfx1250.get_wmma_scale_layout(DOT_LAYOUT_X, [BLOCK_M, HALF_MX_K])
    DOT_LAYOUT_W_SCALES_HALF = gl.amd.gfx1250.get_wmma_scale_layout(DOT_LAYOUT_W, [BLOCK_N, HALF_MX_K])

    GATHER_IDX_LAYOUT = None
    if has_gather:
        GATHER_IDX_LAYOUT = gl.SliceLayout(
            0,
            gl.BlockedLayout(
                size_per_thread=[1, 256 // gather_idx_bitwidth],
                threads_per_warp=[32, 1],
                warps_per_cta=[1, num_warps],
                order=[0, 1],
            ),
        )

    if x_pad > 0:
        SHARED_LAYOUT_X = gl.PaddedSharedLayout.with_identity_for(
            interval_padding_pairs=[[PACKED_BLOCK_K_X, x_pad]],
            shape=[BLOCK_M, PACKED_BLOCK_K_X],
            order=[1, 0],
        )
    else:
        SHARED_LAYOUT_X = gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[1, 0])
    SHARED_LAYOUT_W = gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[1, 0])
    SHARED_LAYOUT_W_SCALES = gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[1, 0])
    # Swizzled(1,1,1) allows clean 4-byte or 8-byte K-half slicing of xs_buf with zero PaddedShared alignment error!
    SHARED_LAYOUT_X_SCALES = gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[1, 0])

    if FOLD_TAIL > 0:
        DOT_LAYOUT_XT_SCALES_HALF = gl.amd.gfx1250.get_wmma_scale_layout(DOT_LAYOUT_X, [FOLD_TAIL, HALF_MX_K])
        if x_pad > 0:
            SHARED_LAYOUT_XT = gl.PaddedSharedLayout.with_identity_for(
                interval_padding_pairs=[[PACKED_BLOCK_K_X, x_pad]],
                shape=[FOLD_TAIL, PACKED_BLOCK_K_X],
                order=[1, 0],
            )
        else:
            SHARED_LAYOUT_XT = gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[1, 0])
        SHARED_LAYOUT_XT_SCALES = gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[1, 0])
    else:
        DOT_LAYOUT_XT_SCALES_HALF = DOT_LAYOUT_X_SCALES_HALF
        SHARED_LAYOUT_XT = SHARED_LAYOUT_X
        SHARED_LAYOUT_XT_SCALES = SHARED_LAYOUT_X_SCALES

    return dict(
        WMMA_LAYOUT=WMMA_LAYOUT,
        DOT_LAYOUT_X=DOT_LAYOUT_X,
        DOT_LAYOUT_W=DOT_LAYOUT_W,
        DOT_LAYOUT_X_SCALES_HALF=DOT_LAYOUT_X_SCALES_HALF,
        DOT_LAYOUT_W_SCALES_HALF=DOT_LAYOUT_W_SCALES_HALF,
        DOT_LAYOUT_XT_SCALES_HALF=DOT_LAYOUT_XT_SCALES_HALF,
        GATHER_IDX_LAYOUT=GATHER_IDX_LAYOUT,
        SHARED_LAYOUT_X=SHARED_LAYOUT_X,
        SHARED_LAYOUT_W=SHARED_LAYOUT_W,
        SHARED_LAYOUT_X_SCALES=SHARED_LAYOUT_X_SCALES,
        SHARED_LAYOUT_W_SCALES=SHARED_LAYOUT_W_SCALES,
        SHARED_LAYOUT_XT=SHARED_LAYOUT_XT,
        SHARED_LAYOUT_XT_SCALES=SHARED_LAYOUT_XT_SCALES,
    )


_true_sk2_repr = make_kernel_repr(
    "_moe_gemm_a4w4_true_sk2",
    [
        "BLOCK_M", "FOLD_TAIL", "BLOCK_N", "BLOCK_K", "NUM_BUFFERS",
        "SCHED_MODE", "XCD_SWIZZLE", "L2_PF", "HAS_MX_OUT", "EPILOGUE_MODE",
        "PREFETCH_GAMMA", "SCHED_BAR", "num_warps",
    ],
)


@gluon.jit(repr=_true_sk2_repr)
def _moe_gemm_a4w4_true_sk2(
    Y, stride_y_m, stride_y_n,
    X, stride_x_m, stride_x_k,
    XMxScale, stride_x_mx_m, stride_x_mx_k,
    W, stride_w_e, stride_w_k, stride_w_n,
    WMxScale, stride_w_mx_e, stride_w_mx_k, stride_w_mx_n,
    Gammas,
    num_tokens,
    N: gl.constexpr,
    K: gl.constexpr,
    GatherIndx,
    ExptHist,
    ExptOffs,
    ExptOffsSum,
    ExptData,
    grid_m,
    grid_n,
    N_EXPTS_ACT: gl.constexpr,
    ACTIVATION_REDUCTION_N: gl.constexpr,
    BLOCK_M: gl.constexpr,
    FOLD_TAIL: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    SCHED_MODE: gl.constexpr,  # 0=BatchA/B interleaved overlapped prologue + both-half reg prefetch; 1=full-tile TDM + half-K reg prefetch
    XCD_SWIZZLE: gl.constexpr,
    UPCAST_INDICES: gl.constexpr,
    L2_PF: gl.constexpr,
    EPILOGUE_MODE: gl.constexpr,
    PREFETCH_GAMMA: gl.constexpr,
    SCHED_BAR: gl.constexpr,
    WMMA_LAYOUT: gl.constexpr,
    DOT_LAYOUT_X: gl.constexpr,
    DOT_LAYOUT_W: gl.constexpr,
    DOT_LAYOUT_X_SCALES_HALF: gl.constexpr,
    DOT_LAYOUT_W_SCALES_HALF: gl.constexpr,
    DOT_LAYOUT_XT_SCALES_HALF: gl.constexpr,
    GATHER_IDX_LAYOUT: gl.constexpr,
    SHARED_LAYOUT_X: gl.constexpr,
    SHARED_LAYOUT_W: gl.constexpr,
    SHARED_LAYOUT_X_SCALES: gl.constexpr,
    SHARED_LAYOUT_W_SCALES: gl.constexpr,
    SHARED_LAYOUT_XT: gl.constexpr,
    SHARED_LAYOUT_XT_SCALES: gl.constexpr,
    num_warps: gl.constexpr,
    YMxScale=None,
    stride_y_mx_m=0,
    stride_y_mx_n=0,
    HAS_MX_OUT: gl.constexpr = False,
):
    gl.static_assert(K % BLOCK_K == 0)
    gl.static_assert(NUM_BUFFERS == 2)
    MX_PACK_DIVISOR: gl.constexpr = 32
    PACKED_BLOCK_K_X: gl.constexpr = BLOCK_K // 2
    HALF_K_X: gl.constexpr = PACKED_BLOCK_K_X // 2
    MX_SCALE_BLOCK_K: gl.constexpr = BLOCK_K // MX_PACK_DIVISOR
    HALF_K_XS: gl.constexpr = MX_SCALE_BLOCK_K // 2
    SHUFFLED_HALF_K_W: gl.constexpr = HALF_K_X * 16
    SHUFFLED_BLOCK_N_W: gl.constexpr = BLOCK_N // 16
    SHUFFLED_HALF_K_WS: gl.constexpr = HALF_K_XS * 32
    SHUFFLED_BLOCK_N_WS: gl.constexpr = BLOCK_N // 32
    OUT_BLOCK_N: gl.constexpr = BLOCK_N // ACTIVATION_REDUCTION_N
    yN: gl.constexpr = N // ACTIVATION_REDUCTION_N
    GATHER: gl.constexpr = GatherIndx is not None
    index_type: gl.constexpr = gl.int64 if UPCAST_INDICES else gl.int32
    T_A: gl.constexpr = 6 if FOLD_TAIL > 0 else 4  # x + xs (+ xt + xst) + w_h0 + ws_h0
    T_B: gl.constexpr = 2                           # w_h1 + ws_h1
    T_ALL: gl.constexpr = T_A + T_B
    num_k_iter: gl.constexpr = K // BLOCK_K
    LAST_S: gl.constexpr = (num_k_iter - 1) % 2
    PREV_S: gl.constexpr = 1 - LAST_S

    pid = gl.program_id(0)
    if XCD_SWIZZLE != 1:
        unpadded_m = gl.load(ExptOffsSum)
        total_actual = unpadded_m * grid_n
        if pid >= total_actual:
            return
        pid = remap_xcd(pid, total_actual, XCD_SWIZZLE)
    else:
        unpadded_m = grid_m
    pid_m, pid_n = pid_grid(pid, unpadded_m, grid_n, 1)

    expt_data = gl.load(ExptData + pid_m)
    if XCD_SWIZZLE == 1 and expt_data == -1:
        return
    expt_id = expt_data & 0x0000FFFF
    block_id = expt_data >> 16
    M = gl.load(ExptHist + expt_id)
    start_m = gl.load(ExptOffs + expt_id)

    off_m0 = BLOCK_M * block_id
    if FOLD_TAIL > 0:
        tail_m0 = off_m0 + BLOCK_M
        tail_rem = M - tail_m0
        has_tail = (tail_rem > 0) & (tail_rem <= FOLD_TAIL)
    else:
        tail_m0 = 0
        has_tail = False

    if GATHER:
        if GatherIndx.dtype.element_ty == gl.uint16:
            oob_idx = num_tokens.to(gl.uint16)
        else:
            oob_idx = num_tokens
        GatherIndx += start_m
        offs_x_m = off_m0 + gl.arange(0, BLOCK_M, layout=GATHER_IDX_LAYOUT)
        mask_x = offs_x_m < M
        offs_x_m = gl.load(GatherIndx + (offs_x_m % M)) // N_EXPTS_ACT
        offs_x_m = gl.where(mask_x, offs_x_m, oob_idx)
        if FOLD_TAIL > 0:
            offs_xt_m = tail_m0 + gl.arange(0, FOLD_TAIL, layout=GATHER_IDX_LAYOUT)
            mask_xt = (offs_xt_m < M) & has_tail
            offs_xt_m = gl.load(GatherIndx + (offs_xt_m % M)) // N_EXPTS_ACT
            offs_xt_m = gl.where(mask_xt, offs_xt_m, oob_idx)
        x_base = X
        xs_base = XMxScale
        x_rows = num_tokens
    else:
        offs_x_m = off_m0
        offs_xt_m = tail_m0
        x_base = X + start_m.to(index_type) * stride_x_m
        xs_base = XMxScale + start_m.to(index_type) * stride_x_mx_m
        x_rows = M

    W += expt_id.to(index_type) * stride_w_e
    WMxScale += expt_id.to(index_type) * stride_w_mx_e
    offs_w_n = pid_n * SHUFFLED_BLOCK_N_W
    offs_w_n_scale = pid_n * SHUFFLED_BLOCK_N_WS

    # X & XS descriptors are FULL BLOCK_K (1 gather per BLOCK_K -> ZERO extra gathers!)
    x_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=x_base, shape=(x_rows, K // 2), strides=(stride_x_m, stride_x_k),
        block_shape=(BLOCK_M, PACKED_BLOCK_K_X), layout=SHARED_LAYOUT_X,
    )
    xs_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=xs_base, shape=(x_rows, K // MX_PACK_DIVISOR), strides=(stride_x_mx_m, stride_x_mx_k),
        block_shape=(BLOCK_M, MX_SCALE_BLOCK_K), layout=SHARED_LAYOUT_X_SCALES,
    )
    # W & WS descriptors are HALF BLOCK_K (2D async_load into [2, 2, ...] sub-slots -> ZERO MLIR slice bugs!)
    w_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=W, shape=(N // 16, (K // 2) * 16), strides=(stride_w_n, stride_w_k),
        block_shape=(SHUFFLED_BLOCK_N_W, SHUFFLED_HALF_K_W), layout=SHARED_LAYOUT_W,
    )
    ws_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=WMxScale, shape=(N // 32, (K // MX_PACK_DIVISOR) * 32), strides=(stride_w_mx_n, stride_w_mx_k),
        block_shape=(SHUFFLED_BLOCK_N_WS, SHUFFLED_HALF_K_WS), layout=SHARED_LAYOUT_W_SCALES,
    )
    if FOLD_TAIL > 0:
        xt_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
            base=x_base, shape=(x_rows, K // 2), strides=(stride_x_m, stride_x_k),
            block_shape=(FOLD_TAIL, PACKED_BLOCK_K_X), layout=SHARED_LAYOUT_XT,
        )
        xst_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
            base=xs_base, shape=(x_rows, K // MX_PACK_DIVISOR), strides=(stride_x_mx_m, stride_x_mx_k),
            block_shape=(FOLD_TAIL, MX_SCALE_BLOCK_K), layout=SHARED_LAYOUT_XT_SCALES,
        )

    x_buf = gl.allocate_shared_memory(x_desc.dtype, shape=[2, BLOCK_M, PACKED_BLOCK_K_X], layout=SHARED_LAYOUT_X)
    xs_buf = gl.allocate_shared_memory(xs_desc.dtype, shape=[2, BLOCK_M, MX_SCALE_BLOCK_K], layout=SHARED_LAYOUT_X_SCALES)
    w_buf = gl.allocate_shared_memory(w_desc.dtype, shape=[4, SHUFFLED_BLOCK_N_W, SHUFFLED_HALF_K_W], layout=SHARED_LAYOUT_W)
    ws_buf = gl.allocate_shared_memory(ws_desc.dtype, shape=[4, SHUFFLED_BLOCK_N_WS, SHUFFLED_HALF_K_WS], layout=SHARED_LAYOUT_W_SCALES)
    if FOLD_TAIL > 0:
        xt_buf = gl.allocate_shared_memory(x_desc.dtype, shape=[2, FOLD_TAIL, PACKED_BLOCK_K_X], layout=SHARED_LAYOUT_XT)
        xst_buf = gl.allocate_shared_memory(xs_desc.dtype, shape=[2, FOLD_TAIL, MX_SCALE_BLOCK_K], layout=SHARED_LAYOUT_XT_SCALES)

    acc = gl.zeros((BLOCK_M, BLOCK_N), dtype=gl.float32, layout=WMMA_LAYOUT)
    if FOLD_TAIL > 0:
        acc_t = gl.zeros((FOLD_TAIL, BLOCK_N), dtype=gl.float32, layout=WMMA_LAYOUT)

    # =========================================================================
    # SCHED_MODE == 0: Overlapped Prologue + Batch A/B Interleaved Split-K-by-2 + 100% Reg Prefetch!
    # =========================================================================
    if SCHED_MODE == 0:
        # Prologue: Issue Batch A(0) [x0, xs0, w0_h0, ws0_h0] + Batch B(0) [w0_h1, ws0_h1]
        if GATHER:
            gl.amd.gfx1250.tdm.async_gather(x_desc, offs_x_m, x_buf.index(0))
            gl.amd.gfx1250.tdm.async_gather(xs_desc, offs_x_m, xs_buf.index(0))
            if FOLD_TAIL > 0:
                gl.amd.gfx1250.tdm.async_gather(gl.amd.gfx1250.tdm.update_tensor_descriptor(xt_desc, pred=has_tail), offs_xt_m, xt_buf.index(0))
                gl.amd.gfx1250.tdm.async_gather(gl.amd.gfx1250.tdm.update_tensor_descriptor(xst_desc, pred=has_tail), offs_xt_m, xst_buf.index(0))
        else:
            gl.amd.gfx1250.tdm.async_load(x_desc, [offs_x_m, 0], x_buf.index(0))
            gl.amd.gfx1250.tdm.async_load(xs_desc, [offs_x_m, 0], xs_buf.index(0))
            if FOLD_TAIL > 0:
                gl.amd.gfx1250.tdm.async_load(xt_desc, [offs_xt_m, 0], xt_buf.index(0), pred=has_tail)
                gl.amd.gfx1250.tdm.async_load(xst_desc, [offs_xt_m, 0], xst_buf.index(0), pred=has_tail)
        gl.amd.gfx1250.tdm.async_load(w_desc, [offs_w_n, 0], w_buf.index(0))
        gl.amd.gfx1250.tdm.async_load(ws_desc, [offs_w_n_scale, 0], ws_buf.index(0))
        w_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(w_desc, add_offsets=[0, SHUFFLED_HALF_K_W], clamp_bounds=False)
        ws_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(ws_desc, add_offsets=[0, SHUFFLED_HALF_K_WS], clamp_bounds=False)

        # Batch B(0)
        gl.amd.gfx1250.tdm.async_load(w_desc, [offs_w_n, 0], w_buf.index(1))
        gl.amd.gfx1250.tdm.async_load(ws_desc, [offs_w_n_scale, 0], ws_buf.index(1))

        x_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(x_desc, add_offsets=[0, PACKED_BLOCK_K_X], clamp_bounds=False)
        xs_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xs_desc, add_offsets=[0, MX_SCALE_BLOCK_K], clamp_bounds=False)
        w_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(w_desc, add_offsets=[0, SHUFFLED_HALF_K_W], clamp_bounds=False)
        ws_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(ws_desc, add_offsets=[0, SHUFFLED_HALF_K_WS], clamp_bounds=False)
        if FOLD_TAIL > 0:
            xt_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xt_desc, add_offsets=[0, PACKED_BLOCK_K_X], clamp_bounds=False)
            xst_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xst_desc, add_offsets=[0, MX_SCALE_BLOCK_K], clamp_bounds=False)

        if L2_PF > 0:
            for pf_j in gl.static_range(L2_PF):
                gl.amd.gfx1250.tdm.prefetch(w_desc, [offs_w_n, pf_j * 2 * SHUFFLED_HALF_K_W])

        # Wait ONLY for Batch A(0) (leave Batch B(0) in flight!) -> immediately load Half 0 into a!
        gl.amd.gfx1250.tdm.async_wait(T_B)
        ax = x_buf.index(0).slice(0, HALF_K_X, 1).load(layout=DOT_LAYOUT_X)
        aw = unshuffle_weights_gfx1250(w_buf.index(0), BLOCK_N, HALF_K_X).permute((1, 0)).load(layout=DOT_LAYOUT_W)
        axs = xs_buf.index(0).slice(0, HALF_K_XS, 1).load(layout=DOT_LAYOUT_X_SCALES_HALF)
        aws = unswizzle_scales_gfx1250(ws_buf.index(0), BLOCK_N, HALF_K_XS, 32, 4).load(layout=DOT_LAYOUT_W_SCALES_HALF)

        for k_it in range(num_k_iter - 1):
            rs = k_it % 2
            ns = 1 - rs
            ws0 = rs * 2
            ws1 = ws0 + 1
            nws0 = ns * 2
            nws1 = nws0 + 1

            # --- Half-step 0: Issue Batch A(k+1) -> wait Batch B(k) -> prefetch rs.h1 -> wmma(a)! ---
            if GATHER:
                gl.amd.gfx1250.tdm.async_gather(x_desc, offs_x_m, x_buf.index(ns))
                gl.amd.gfx1250.tdm.async_gather(xs_desc, offs_x_m, xs_buf.index(ns))
                if FOLD_TAIL > 0:
                    gl.amd.gfx1250.tdm.async_gather(gl.amd.gfx1250.tdm.update_tensor_descriptor(xt_desc, pred=has_tail), offs_xt_m, xt_buf.index(ns))
                    gl.amd.gfx1250.tdm.async_gather(gl.amd.gfx1250.tdm.update_tensor_descriptor(xst_desc, pred=has_tail), offs_xt_m, xst_buf.index(ns))
            else:
                gl.amd.gfx1250.tdm.async_load(x_desc, [offs_x_m, 0], x_buf.index(ns))
                gl.amd.gfx1250.tdm.async_load(xs_desc, [offs_x_m, 0], xs_buf.index(ns))
                if FOLD_TAIL > 0:
                    gl.amd.gfx1250.tdm.async_load(xt_desc, [offs_xt_m, 0], xt_buf.index(ns), pred=has_tail)
                    gl.amd.gfx1250.tdm.async_load(xst_desc, [offs_xt_m, 0], xst_buf.index(ns), pred=has_tail)
            gl.amd.gfx1250.tdm.async_load(w_desc, [offs_w_n, 0], w_buf.index(nws0))
            gl.amd.gfx1250.tdm.async_load(ws_desc, [offs_w_n_scale, 0], ws_buf.index(nws0))
            x_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(x_desc, add_offsets=[0, PACKED_BLOCK_K_X], clamp_bounds=False)
            xs_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xs_desc, add_offsets=[0, MX_SCALE_BLOCK_K], clamp_bounds=False)
            w_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(w_desc, add_offsets=[0, SHUFFLED_HALF_K_W], clamp_bounds=False)
            ws_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(ws_desc, add_offsets=[0, SHUFFLED_HALF_K_WS], clamp_bounds=False)
            if FOLD_TAIL > 0:
                xt_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xt_desc, add_offsets=[0, PACKED_BLOCK_K_X], clamp_bounds=False)
                xst_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xst_desc, add_offsets=[0, MX_SCALE_BLOCK_K], clamp_bounds=False)

            gl.amd.gfx1250.tdm.async_wait(T_A)
            bx = x_buf.index(rs).slice(HALF_K_X, HALF_K_X, 1).load(layout=DOT_LAYOUT_X)
            bw = unshuffle_weights_gfx1250(w_buf.index(ws1), BLOCK_N, HALF_K_X).permute((1, 0)).load(layout=DOT_LAYOUT_W)
            bxs = xs_buf.index(rs).slice(HALF_K_XS, HALF_K_XS, 1).load(layout=DOT_LAYOUT_X_SCALES_HALF)
            bws = unswizzle_scales_gfx1250(ws_buf.index(ws1), BLOCK_N, HALF_K_XS, 32, 4).load(layout=DOT_LAYOUT_W_SCALES_HALF)
            if SCHED_BAR:
                gl.amd.hint.sched_barrier()
            acc = gl.amd.gfx1250.wmma_scaled(ax, axs, "e2m1", aw, aws, "e2m1", acc)
            if FOLD_TAIL > 0:
                if has_tail:
                    axt = xt_buf.index(rs).slice(0, HALF_K_X, 1).load(layout=DOT_LAYOUT_X)
                    axst = xst_buf.index(rs).slice(0, HALF_K_XS, 1).load(layout=DOT_LAYOUT_XT_SCALES_HALF)
                    acc_t = gl.amd.gfx1250.wmma_scaled(axt, axst, "e2m1", aw, aws, "e2m1", acc_t)

            # --- Half-step 1: Issue Batch B(k+1) -> wait Batch A(k+1) -> prefetch ns.h0 -> wmma(b)! ---
            gl.amd.gfx1250.tdm.async_load(w_desc, [offs_w_n, 0], w_buf.index(nws1))
            gl.amd.gfx1250.tdm.async_load(ws_desc, [offs_w_n_scale, 0], ws_buf.index(nws1))
            w_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(w_desc, add_offsets=[0, SHUFFLED_HALF_K_W], clamp_bounds=False)
            ws_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(ws_desc, add_offsets=[0, SHUFFLED_HALF_K_WS], clamp_bounds=False)

            gl.amd.gfx1250.tdm.async_wait(T_B)
            ax = x_buf.index(ns).slice(0, HALF_K_X, 1).load(layout=DOT_LAYOUT_X)
            aw = unshuffle_weights_gfx1250(w_buf.index(nws0), BLOCK_N, HALF_K_X).permute((1, 0)).load(layout=DOT_LAYOUT_W)
            axs = xs_buf.index(ns).slice(0, HALF_K_XS, 1).load(layout=DOT_LAYOUT_X_SCALES_HALF)
            aws = unswizzle_scales_gfx1250(ws_buf.index(nws0), BLOCK_N, HALF_K_XS, 32, 4).load(layout=DOT_LAYOUT_W_SCALES_HALF)
            if SCHED_BAR:
                gl.amd.hint.sched_barrier()
            acc = gl.amd.gfx1250.wmma_scaled(bx, bxs, "e2m1", bw, bws, "e2m1", acc)
            if FOLD_TAIL > 0:
                if has_tail:
                    bxt = xt_buf.index(rs).slice(HALF_K_X, HALF_K_X, 1).load(layout=DOT_LAYOUT_X)
                    bxst = xst_buf.index(rs).slice(HALF_K_XS, HALF_K_XS, 1).load(layout=DOT_LAYOUT_XT_SCALES_HALF)
                    acc_t = gl.amd.gfx1250.wmma_scaled(bxt, bxst, "e2m1", bw, bws, "e2m1", acc_t)
                    gl.barrier()

        # Final tile (LAST_S)
        gl.amd.gfx1250.tdm.async_wait(0)
        bx = x_buf.index(LAST_S).slice(HALF_K_X, HALF_K_X, 1).load(layout=DOT_LAYOUT_X)
        bw = unshuffle_weights_gfx1250(w_buf.index(LAST_S * 2 + 1), BLOCK_N, HALF_K_X).permute((1, 0)).load(layout=DOT_LAYOUT_W)
        bxs = xs_buf.index(LAST_S).slice(HALF_K_XS, HALF_K_XS, 1).load(layout=DOT_LAYOUT_X_SCALES_HALF)
        bws = unswizzle_scales_gfx1250(ws_buf.index(LAST_S * 2 + 1), BLOCK_N, HALF_K_XS, 32, 4).load(layout=DOT_LAYOUT_W_SCALES_HALF)
        acc = gl.amd.gfx1250.wmma_scaled(ax, axs, "e2m1", aw, aws, "e2m1", acc)
        if FOLD_TAIL > 0:
            if has_tail:
                axt = xt_buf.index(LAST_S).slice(0, HALF_K_X, 1).load(layout=DOT_LAYOUT_X)
                axst = xst_buf.index(LAST_S).slice(0, HALF_K_XS, 1).load(layout=DOT_LAYOUT_XT_SCALES_HALF)
                acc_t = gl.amd.gfx1250.wmma_scaled(axt, axst, "e2m1", aw, aws, "e2m1", acc_t)
        if (not HAS_MX_OUT) and (Gammas is not None) and PREFETCH_GAMMA:
            offs_gm = off_m0 + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, WMMA_LAYOUT))
            g_main = gl.amd.gfx1250.buffer_load(Gammas + start_m, offs_gm, mask=offs_gm < M, other=0.0)
        acc = gl.amd.gfx1250.wmma_scaled(bx, bxs, "e2m1", bw, bws, "e2m1", acc)
        if FOLD_TAIL > 0:
            if has_tail:
                bxt = xt_buf.index(LAST_S).slice(HALF_K_X, HALF_K_X, 1).load(layout=DOT_LAYOUT_X)
                bxst = xst_buf.index(LAST_S).slice(HALF_K_XS, HALF_K_XS, 1).load(layout=DOT_LAYOUT_XT_SCALES_HALF)
                acc_t = gl.amd.gfx1250.wmma_scaled(bxt, bxst, "e2m1", bw, bws, "e2m1", acc_t)

    # =========================================================================
    # SCHED_MODE == 1: Full-tile 2-buffer TDM (256-K in flight = 1 full tile hidden across BOTH halves!)
    #                  + Half-K Register Prefetch (ds_load(h1) hidden behind wmma(h0), half cur_x/w VGPRs!)
    # =========================================================================
    else:
        for s_p in gl.static_range(2):
            if GATHER:
                gl.amd.gfx1250.tdm.async_gather(x_desc, offs_x_m, x_buf.index(s_p))
                gl.amd.gfx1250.tdm.async_gather(xs_desc, offs_x_m, xs_buf.index(s_p))
                if FOLD_TAIL > 0:
                    gl.amd.gfx1250.tdm.async_gather(gl.amd.gfx1250.tdm.update_tensor_descriptor(xt_desc, pred=has_tail), offs_xt_m, xt_buf.index(s_p))
                    gl.amd.gfx1250.tdm.async_gather(gl.amd.gfx1250.tdm.update_tensor_descriptor(xst_desc, pred=has_tail), offs_xt_m, xst_buf.index(s_p))
            else:
                gl.amd.gfx1250.tdm.async_load(x_desc, [offs_x_m, 0], x_buf.index(s_p))
                gl.amd.gfx1250.tdm.async_load(xs_desc, [offs_x_m, 0], xs_buf.index(s_p))
                if FOLD_TAIL > 0:
                    gl.amd.gfx1250.tdm.async_load(xt_desc, [offs_xt_m, 0], xt_buf.index(s_p), pred=has_tail)
                    gl.amd.gfx1250.tdm.async_load(xst_desc, [offs_xt_m, 0], xst_buf.index(s_p), pred=has_tail)
            gl.amd.gfx1250.tdm.async_load(w_desc, [offs_w_n, 0], w_buf.index(s_p * 2))
            gl.amd.gfx1250.tdm.async_load(ws_desc, [offs_w_n_scale, 0], ws_buf.index(s_p * 2))
            w_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(w_desc, add_offsets=[0, SHUFFLED_HALF_K_W], clamp_bounds=False)
            ws_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(ws_desc, add_offsets=[0, SHUFFLED_HALF_K_WS], clamp_bounds=False)
            gl.amd.gfx1250.tdm.async_load(w_desc, [offs_w_n, 0], w_buf.index(s_p * 2 + 1))
            gl.amd.gfx1250.tdm.async_load(ws_desc, [offs_w_n_scale, 0], ws_buf.index(s_p * 2 + 1))

            x_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(x_desc, add_offsets=[0, PACKED_BLOCK_K_X], clamp_bounds=False)
            xs_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xs_desc, add_offsets=[0, MX_SCALE_BLOCK_K], clamp_bounds=False)
            w_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(w_desc, add_offsets=[0, SHUFFLED_HALF_K_W], clamp_bounds=False)
            ws_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(ws_desc, add_offsets=[0, SHUFFLED_HALF_K_WS], clamp_bounds=False)
            if FOLD_TAIL > 0:
                xt_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xt_desc, add_offsets=[0, PACKED_BLOCK_K_X], clamp_bounds=False)
                xst_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xst_desc, add_offsets=[0, MX_SCALE_BLOCK_K], clamp_bounds=False)

        if L2_PF > 0:
            for pf_j in gl.static_range(L2_PF):
                gl.amd.gfx1250.tdm.prefetch(w_desc, [offs_w_n, pf_j * 2 * SHUFFLED_HALF_K_W])

        # Wait for slot 0 (slot 1 stays in flight!), load Half 0 of slot 0!
        gl.amd.gfx1250.tdm.async_wait(T_ALL)
        ax = x_buf.index(0).slice(0, HALF_K_X, 1).load(layout=DOT_LAYOUT_X)
        aw = unshuffle_weights_gfx1250(w_buf.index(0), BLOCK_N, HALF_K_X).permute((1, 0)).load(layout=DOT_LAYOUT_W)
        axs = xs_buf.index(0).slice(0, HALF_K_XS, 1).load(layout=DOT_LAYOUT_X_SCALES_HALF)
        aws = unswizzle_scales_gfx1250(ws_buf.index(0), BLOCK_N, HALF_K_XS, 32, 4).load(layout=DOT_LAYOUT_W_SCALES_HALF)

        for k_it in range(num_k_iter - 2):
            rs = k_it % 2
            ns = 1 - rs
            # Prefetch Half 1 of rs BEFORE wmma(h0) -> hidden behind wmma(h0)!
            bx = x_buf.index(rs).slice(HALF_K_X, HALF_K_X, 1).load(layout=DOT_LAYOUT_X)
            bw = unshuffle_weights_gfx1250(w_buf.index(rs * 2 + 1), BLOCK_N, HALF_K_X).permute((1, 0)).load(layout=DOT_LAYOUT_W)
            bxs = xs_buf.index(rs).slice(HALF_K_XS, HALF_K_XS, 1).load(layout=DOT_LAYOUT_X_SCALES_HALF)
            bws = unswizzle_scales_gfx1250(ws_buf.index(rs * 2 + 1), BLOCK_N, HALF_K_XS, 32, 4).load(layout=DOT_LAYOUT_W_SCALES_HALF)
            if SCHED_BAR:
                gl.amd.hint.sched_barrier()

            acc = gl.amd.gfx1250.wmma_scaled(ax, axs, "e2m1", aw, aws, "e2m1", acc)
            if FOLD_TAIL > 0:
                if has_tail:
                    axt = xt_buf.index(rs).slice(0, HALF_K_X, 1).load(layout=DOT_LAYOUT_X)
                    axst = xst_buf.index(rs).slice(0, HALF_K_XS, 1).load(layout=DOT_LAYOUT_XT_SCALES_HALF)
                    acc_t = gl.amd.gfx1250.wmma_scaled(axt, axst, "e2m1", aw, aws, "e2m1", acc_t)

            # Now rs is ONLY used by bxt if has_tail; load bxt before TDM rewrites rs!
            acc = gl.amd.gfx1250.wmma_scaled(bx, bxs, "e2m1", bw, bws, "e2m1", acc)
            if FOLD_TAIL > 0:
                if has_tail:
                    bxt = xt_buf.index(rs).slice(HALF_K_X, HALF_K_X, 1).load(layout=DOT_LAYOUT_X)
                    bxst = xst_buf.index(rs).slice(HALF_K_XS, HALF_K_XS, 1).load(layout=DOT_LAYOUT_XT_SCALES_HALF)
                    acc_t = gl.amd.gfx1250.wmma_scaled(bxt, bxst, "e2m1", bw, bws, "e2m1", acc_t)
                    gl.barrier()

            # Issue tile k+2 into rs!
            if GATHER:
                gl.amd.gfx1250.tdm.async_gather(x_desc, offs_x_m, x_buf.index(rs))
                gl.amd.gfx1250.tdm.async_gather(xs_desc, offs_x_m, xs_buf.index(rs))
                if FOLD_TAIL > 0:
                    gl.amd.gfx1250.tdm.async_gather(gl.amd.gfx1250.tdm.update_tensor_descriptor(xt_desc, pred=has_tail), offs_xt_m, xt_buf.index(rs))
                    gl.amd.gfx1250.tdm.async_gather(gl.amd.gfx1250.tdm.update_tensor_descriptor(xst_desc, pred=has_tail), offs_xt_m, xst_buf.index(rs))
            else:
                gl.amd.gfx1250.tdm.async_load(x_desc, [offs_x_m, 0], x_buf.index(rs))
                gl.amd.gfx1250.tdm.async_load(xs_desc, [offs_x_m, 0], xs_buf.index(rs))
                if FOLD_TAIL > 0:
                    gl.amd.gfx1250.tdm.async_load(xt_desc, [offs_xt_m, 0], xt_buf.index(rs), pred=has_tail)
                    gl.amd.gfx1250.tdm.async_load(xst_desc, [offs_xt_m, 0], xst_buf.index(rs), pred=has_tail)
            gl.amd.gfx1250.tdm.async_load(w_desc, [offs_w_n, 0], w_buf.index(rs * 2))
            gl.amd.gfx1250.tdm.async_load(ws_desc, [offs_w_n_scale, 0], ws_buf.index(rs * 2))
            w_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(w_desc, add_offsets=[0, SHUFFLED_HALF_K_W], clamp_bounds=False)
            ws_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(ws_desc, add_offsets=[0, SHUFFLED_HALF_K_WS], clamp_bounds=False)
            gl.amd.gfx1250.tdm.async_load(w_desc, [offs_w_n, 0], w_buf.index(rs * 2 + 1))
            gl.amd.gfx1250.tdm.async_load(ws_desc, [offs_w_n_scale, 0], ws_buf.index(rs * 2 + 1))

            x_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(x_desc, add_offsets=[0, PACKED_BLOCK_K_X], clamp_bounds=False)
            xs_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xs_desc, add_offsets=[0, MX_SCALE_BLOCK_K], clamp_bounds=False)
            w_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(w_desc, add_offsets=[0, SHUFFLED_HALF_K_W], clamp_bounds=False)
            ws_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(ws_desc, add_offsets=[0, SHUFFLED_HALF_K_WS], clamp_bounds=False)
            if FOLD_TAIL > 0:
                xt_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xt_desc, add_offsets=[0, PACKED_BLOCK_K_X], clamp_bounds=False)
                xst_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xst_desc, add_offsets=[0, MX_SCALE_BLOCK_K], clamp_bounds=False)

            gl.amd.gfx1250.tdm.async_wait(T_ALL)
            ax = x_buf.index(ns).slice(0, HALF_K_X, 1).load(layout=DOT_LAYOUT_X)
            aw = unshuffle_weights_gfx1250(w_buf.index(ns * 2), BLOCK_N, HALF_K_X).permute((1, 0)).load(layout=DOT_LAYOUT_W)
            axs = xs_buf.index(ns).slice(0, HALF_K_XS, 1).load(layout=DOT_LAYOUT_X_SCALES_HALF)
            aws = unswizzle_scales_gfx1250(ws_buf.index(ns * 2), BLOCK_N, HALF_K_XS, 32, 4).load(layout=DOT_LAYOUT_W_SCALES_HALF)

        # Drain second-to-last tile (slot PREV_S)
        bx = x_buf.index(PREV_S).slice(HALF_K_X, HALF_K_X, 1).load(layout=DOT_LAYOUT_X)
        bw = unshuffle_weights_gfx1250(w_buf.index(PREV_S * 2 + 1), BLOCK_N, HALF_K_X).permute((1, 0)).load(layout=DOT_LAYOUT_W)
        bxs = xs_buf.index(PREV_S).slice(HALF_K_XS, HALF_K_XS, 1).load(layout=DOT_LAYOUT_X_SCALES_HALF)
        bws = unswizzle_scales_gfx1250(ws_buf.index(PREV_S * 2 + 1), BLOCK_N, HALF_K_XS, 32, 4).load(layout=DOT_LAYOUT_W_SCALES_HALF)
        acc = gl.amd.gfx1250.wmma_scaled(ax, axs, "e2m1", aw, aws, "e2m1", acc)
        if FOLD_TAIL > 0:
            if has_tail:
                axt = xt_buf.index(PREV_S).slice(0, HALF_K_X, 1).load(layout=DOT_LAYOUT_X)
                axst = xst_buf.index(PREV_S).slice(0, HALF_K_XS, 1).load(layout=DOT_LAYOUT_XT_SCALES_HALF)
                acc_t = gl.amd.gfx1250.wmma_scaled(axt, axst, "e2m1", aw, aws, "e2m1", acc_t)
        acc = gl.amd.gfx1250.wmma_scaled(bx, bxs, "e2m1", bw, bws, "e2m1", acc)
        if FOLD_TAIL > 0:
            if has_tail:
                bxt = xt_buf.index(PREV_S).slice(HALF_K_X, HALF_K_X, 1).load(layout=DOT_LAYOUT_X)
                bxst = xst_buf.index(PREV_S).slice(HALF_K_XS, HALF_K_XS, 1).load(layout=DOT_LAYOUT_XT_SCALES_HALF)
                acc_t = gl.amd.gfx1250.wmma_scaled(bxt, bxst, "e2m1", bw, bws, "e2m1", acc_t)

        # Last tile (slot LAST_S)
        gl.amd.gfx1250.tdm.async_wait(0)
        ax = x_buf.index(LAST_S).slice(0, HALF_K_X, 1).load(layout=DOT_LAYOUT_X)
        aw = unshuffle_weights_gfx1250(w_buf.index(LAST_S * 2), BLOCK_N, HALF_K_X).permute((1, 0)).load(layout=DOT_LAYOUT_W)
        axs = xs_buf.index(LAST_S).slice(0, HALF_K_XS, 1).load(layout=DOT_LAYOUT_X_SCALES_HALF)
        aws = unswizzle_scales_gfx1250(ws_buf.index(LAST_S * 2), BLOCK_N, HALF_K_XS, 32, 4).load(layout=DOT_LAYOUT_W_SCALES_HALF)
        bx = x_buf.index(LAST_S).slice(HALF_K_X, HALF_K_X, 1).load(layout=DOT_LAYOUT_X)
        bw = unshuffle_weights_gfx1250(w_buf.index(LAST_S * 2 + 1), BLOCK_N, HALF_K_X).permute((1, 0)).load(layout=DOT_LAYOUT_W)
        bxs = xs_buf.index(LAST_S).slice(HALF_K_XS, HALF_K_XS, 1).load(layout=DOT_LAYOUT_X_SCALES_HALF)
        bws = unswizzle_scales_gfx1250(ws_buf.index(LAST_S * 2 + 1), BLOCK_N, HALF_K_XS, 32, 4).load(layout=DOT_LAYOUT_W_SCALES_HALF)
        acc = gl.amd.gfx1250.wmma_scaled(ax, axs, "e2m1", aw, aws, "e2m1", acc)
        if FOLD_TAIL > 0:
            if has_tail:
                axt = xt_buf.index(LAST_S).slice(0, HALF_K_X, 1).load(layout=DOT_LAYOUT_X)
                axst = xst_buf.index(LAST_S).slice(0, HALF_K_XS, 1).load(layout=DOT_LAYOUT_XT_SCALES_HALF)
                acc_t = gl.amd.gfx1250.wmma_scaled(axt, axst, "e2m1", aw, aws, "e2m1", acc_t)
        if (not HAS_MX_OUT) and (Gammas is not None) and PREFETCH_GAMMA:
            offs_gm = off_m0 + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, WMMA_LAYOUT))
            g_main = gl.amd.gfx1250.buffer_load(Gammas + start_m, offs_gm, mask=offs_gm < M, other=0.0)
        acc = gl.amd.gfx1250.wmma_scaled(bx, bxs, "e2m1", bw, bws, "e2m1", acc)
        if FOLD_TAIL > 0:
            if has_tail:
                bxt = xt_buf.index(LAST_S).slice(HALF_K_X, HALF_K_X, 1).load(layout=DOT_LAYOUT_X)
                bxst = xst_buf.index(LAST_S).slice(HALF_K_XS, HALF_K_XS, 1).load(layout=DOT_LAYOUT_XT_SCALES_HALF)
                acc_t = gl.amd.gfx1250.wmma_scaled(bxt, bxst, "e2m1", bw, bws, "e2m1", acc_t)

    # =========================================================================
    # Epilogue
    # =========================================================================
    if HAS_MX_OUT:
        NUM_QB: gl.constexpr = OUT_BLOCK_N // 32
        COL_LANES: gl.constexpr = min(NUM_QB, 32)
        if EPILOGUE_MODE == 2:
            Q_LAYOUT: gl.constexpr = gl.BlockedLayout([1, 32], [32, 1], [1, num_warps], [1, 0])
            PST_LAYOUT: gl.constexpr = gl.BlockedLayout([1, 16], [32 // COL_LANES, COL_LANES], [num_warps, 1], [1, 0])
            SST_LAYOUT: gl.constexpr = gl.BlockedLayout([1, 1], [32 // COL_LANES, COL_LANES], [num_warps, 1], [1, 0])
            out = gl.convert_layout(_situ(acc, 4.0, 25.0), Q_LAYOUT)
            packed, bs_e8m0 = _kimi_roundup_fp4(out, BLOCK_M, OUT_BLOCK_N, True)
            packed = gl.convert_layout(packed, PST_LAYOUT)
            bs_e8m0 = gl.convert_layout(bs_e8m0, SST_LAYOUT)
            y_base = Y + start_m.to(gl.int64) * stride_y_m
            ys_base = YMxScale + start_m.to(gl.int64) * stride_y_mx_m
            offs_m_p = off_m0 + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, PST_LAYOUT))
            offs_n_p = pid_n * (OUT_BLOCK_N // 2) + gl.arange(0, OUT_BLOCK_N // 2, layout=gl.SliceLayout(0, PST_LAYOUT))
            gl.amd.gfx1250.buffer_store(
                packed, y_base,
                offs_m_p[:, None] * stride_y_m + offs_n_p[None, :] * stride_y_n,
                mask=(offs_m_p[:, None] < M) & (offs_n_p[None, :] < yN // 2),
            )
            offs_m_s = off_m0 + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, SST_LAYOUT))
            offs_n_s = pid_n * NUM_QB + gl.arange(0, NUM_QB, layout=gl.SliceLayout(0, SST_LAYOUT))
            gl.amd.gfx1250.buffer_store(
                bs_e8m0, ys_base,
                offs_m_s[:, None] * stride_y_mx_m + offs_n_s[None, :] * stride_y_mx_n,
                mask=(offs_m_s[:, None] < M) & (offs_n_s[None, :] < (yN // 32)),
            )
            if FOLD_TAIL > 0:
                if has_tail:
                    out_t = gl.convert_layout(_situ(acc_t, 4.0, 25.0), Q_LAYOUT)
                    packed_t, bs_t = _kimi_roundup_fp4(out_t, FOLD_TAIL, OUT_BLOCK_N, True)
                    packed_t = gl.convert_layout(packed_t, PST_LAYOUT)
                    bs_t = gl.convert_layout(bs_t, SST_LAYOUT)
                    offs_mt_p = tail_m0 + gl.arange(0, FOLD_TAIL, layout=gl.SliceLayout(1, PST_LAYOUT))
                    gl.amd.gfx1250.buffer_store(
                        packed_t, y_base,
                        offs_mt_p[:, None] * stride_y_m + offs_n_p[None, :] * stride_y_n,
                        mask=(offs_mt_p[:, None] < M) & (offs_n_p[None, :] < yN // 2),
                    )
                    offs_mt_s = tail_m0 + gl.arange(0, FOLD_TAIL, layout=gl.SliceLayout(1, SST_LAYOUT))
                    gl.amd.gfx1250.buffer_store(
                        bs_t, ys_base,
                        offs_mt_s[:, None] * stride_y_mx_m + offs_n_s[None, :] * stride_y_mx_n,
                        mask=(offs_mt_s[:, None] < M) & (offs_n_s[None, :] < (yN // 32)),
                    )
        else:
            ST_LAYOUT: gl.constexpr = gl.BlockedLayout([1, 32], [32 // COL_LANES, COL_LANES], [num_warps, 1], [1, 0])
            out = gl.convert_layout(_situ(acc, 4.0, 25.0), ST_LAYOUT)
            packed, bs_e8m0 = _kimi_roundup_fp4(out, BLOCK_M, OUT_BLOCK_N, True)
            offs_m_p = off_m0 + gl.arange(0, BLOCK_M)
            offs_n_p = pid_n * (OUT_BLOCK_N // 2) + gl.arange(0, OUT_BLOCK_N // 2)
            gl.store(
                Y + (start_m + offs_m_p).to(index_type)[:, None] * stride_y_m + offs_n_p[None, :] * stride_y_n,
                packed, mask=(offs_m_p[:, None] < M) & (offs_n_p[None, :] < yN // 2),
            )
            offs_m_s = off_m0 + gl.arange(0, BLOCK_M)
            offs_n_s = pid_n * NUM_QB + gl.arange(0, NUM_QB)
            gl.store(
                YMxScale + (start_m + offs_m_s).to(index_type)[:, None] * stride_y_mx_m + offs_n_s[None, :] * stride_y_mx_n,
                bs_e8m0, mask=(offs_m_s[:, None] < M) & (offs_n_s[None, :] < (yN // 32)),
            )
            if FOLD_TAIL > 0:
                if has_tail:
                    out_t = gl.convert_layout(_situ(acc_t, 4.0, 25.0), ST_LAYOUT)
                    packed_t, bs_t = _kimi_roundup_fp4(out_t, FOLD_TAIL, OUT_BLOCK_N, True)
                    offs_mt_p = tail_m0 + gl.arange(0, FOLD_TAIL)
                    gl.store(
                        Y + (start_m + offs_mt_p).to(index_type)[:, None] * stride_y_m + offs_n_p[None, :] * stride_y_n,
                        packed_t, mask=(offs_mt_p[:, None] < M) & (offs_n_p[None, :] < yN // 2),
                    )
                    offs_mt_s = tail_m0 + gl.arange(0, FOLD_TAIL)
                    gl.store(
                        YMxScale + (start_m + offs_mt_s).to(index_type)[:, None] * stride_y_mx_m + offs_n_s[None, :] * stride_y_mx_n,
                        bs_t, mask=(offs_mt_s[:, None] < M) & (offs_n_s[None, :] < (yN // 32)),
                    )
    else:
        if Gammas is not None:
            if not PREFETCH_GAMMA:
                offs_gm = off_m0 + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, WMMA_LAYOUT))
                g_main = gl.amd.gfx1250.buffer_load(Gammas + start_m, offs_gm, mask=offs_gm < M, other=0.0)
            acc = acc * g_main[:, None]
        out_bf16 = acc.to(gl.bfloat16)
        ST_TPW_N: gl.constexpr = min(OUT_BLOCK_N // 8, 32)
        ST_LAYOUT: gl.constexpr = gl.BlockedLayout([1, 8], [32 // ST_TPW_N, ST_TPW_N], [num_warps, 1], [1, 0])
        out_st = gl.convert_layout(out_bf16, ST_LAYOUT)
        offs_on = OUT_BLOCK_N * pid_n + gl.arange(0, OUT_BLOCK_N, layout=gl.SliceLayout(0, ST_LAYOUT))
        mask_on = offs_on < yN
        y_base = Y + start_m.to(gl.int64) * stride_y_m
        offs_om = off_m0 + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, ST_LAYOUT))
        mask_om = offs_om < M
        gl.amd.gfx1250.buffer_store(
            out_st, y_base,
            offs_om[:, None] * stride_y_m + offs_on[None, :] * stride_y_n,
            mask=mask_om[:, None] & mask_on[None, :],
        )
        if FOLD_TAIL > 0:
            if has_tail:
                if Gammas is not None:
                    offs_gmt = tail_m0 + gl.arange(0, FOLD_TAIL, layout=gl.SliceLayout(1, WMMA_LAYOUT))
                    g_tail = gl.amd.gfx1250.buffer_load(Gammas + start_m, offs_gmt, mask=offs_gmt < M, other=0.0)
                    acc_t = acc_t * g_tail[:, None]
                out_t_st = gl.convert_layout(acc_t.to(gl.bfloat16), ST_LAYOUT)
                offs_omt = tail_m0 + gl.arange(0, FOLD_TAIL, layout=gl.SliceLayout(1, ST_LAYOUT))
                mask_omt = offs_omt < M
                gl.amd.gfx1250.buffer_store(
                    out_t_st, y_base,
                    offs_omt[:, None] * stride_y_m + offs_on[None, :] * stride_y_n,
                    mask=mask_omt[:, None] & mask_on[None, :],
                )


def launch_true_sk2(
    x, xs, w, ws, route_fold, *, is_w13: bool,
    fold_tail: int = 0, bn: int = 256, bk: int = 256, nb: int = 2, nw: int = 4,
    sched_mode: int = 0, xcd: int = 16, l2_pf: int = 0, warp_mode: int = 0,
    epilogue_mode: int = 0, prefetch_gamma: bool = False, sched_bar: bool = False,
    x_pad: int = 16, do_reduce: bool = True, return_ck: bool = False,
):
    rd, gi, si, n_tiles = route_fold
    bm = rd.block_m
    ed = rd.expt_data
    num_tokens = x.shape[0]
    M = gi.shape[0] if is_w13 else x.shape[0]
    K = x.shape[1] * 2
    N = w.shape[-1] * 16
    red_n = 2 if is_w13 else 1
    if is_w13:
        y = torch.empty((1, M, N // 4), dtype=torch.uint8, device=x.device)
        ys = torch.empty((M, N // 64), dtype=torch.uint8, device=x.device)
        gammas, gi_arg = None, gi
        g_bw = 16 if gi.dtype == torch.uint16 else 32
    else:
        y = torch.empty((1, M, N), dtype=torch.bfloat16, device=x.device)
        ys = None
        gammas, gi_arg, g_bw = rd.gate_scal, None, 0

    grid_m = n_tiles
    grid_n = triton.cdiv(N, bn)
    lays = get_true_sk2_layouts(bm, fold_tail, bn, bk, nw, is_w13, g_bw, warp_mode, x_pad=x_pad)
    upcast = (M * max(y.stride(1), K // 2) > (1 << 30)) or (w.numel() > (1 << 30))
    nki = K // bk
    if l2_pf > 0 and (1 if sched_mode == 0 else nb) + l2_pf >= nki:
        l2_pf = max(0, nki - (1 if sched_mode == 0 else nb) - 1)

    ck = _moe_gemm_a4w4_true_sk2[(grid_m * grid_n,)](
        y, y.stride(1), y.stride(2),
        x, x.stride(0), x.stride(1),
        xs, xs.stride(0), xs.stride(1),
        w, w.stride(0), w.stride(1), w.stride(2),
        ws, ws.stride(0), ws.stride(1), ws.stride(2),
        gammas, num_tokens, N, K,
        gi_arg, ed.hist, ed.token_offs_raw, ed.token_offs_pad[-1], ed.block_pid_map,
        grid_m, grid_n,
        N_EXPTS_ACT=16, ACTIVATION_REDUCTION_N=red_n,
        BLOCK_M=bm, FOLD_TAIL=fold_tail, BLOCK_N=bn, BLOCK_K=bk,
        NUM_BUFFERS=nb, SCHED_MODE=sched_mode, XCD_SWIZZLE=xcd,
        UPCAST_INDICES=upcast, L2_PF=l2_pf,
        EPILOGUE_MODE=epilogue_mode, PREFETCH_GAMMA=prefetch_gamma, SCHED_BAR=sched_bar,
        **lays,
        YMxScale=ys, stride_y_mx_m=(ys.stride(0) if ys is not None else 0),
        stride_y_mx_n=(ys.stride(1) if ys is not None else 0),
        HAS_MX_OUT=is_w13,
        num_warps=nw,
    )
    if return_ck:
        return (y.squeeze(0), ys, ck) if is_w13 else (y, ck)
    if is_w13:
        return y.squeeze(0), ys
    if not do_reduce:
        return y
    y_rows = si.shape[0] // 16
    y_fin = validate_reduce_out(None, (y_rows, N), torch.bfloat16, x.device)
    return reduce_grouped(y, si.view(-1, 16), y_fin, False, 1.0, 1.0, 1, out_dtype=torch.bfloat16)
