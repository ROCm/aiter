"""Split-K-by-2 + Register-Prefetch + Overlapped-Prologue A4W4 MoE GEMM1/GEMM2 Kernels (`gfx1250`).

Flat @gluon.jit kernel (zero helper-function SGPR spills, direct buffer_store epilogue, 4N-warp layout, optional FOLD_TAIL):
- PIPE_MODE=0 (BK=256, TRUE Interleaved Split-K-by-2: Batch A=[x,xs,w_h0,ws_h0] + Batch B=[w_h1,ws_h1]):
    w_buf = [2, 2, N//16, 1024], ws_buf = [2, 2, N//32, 128] (peel outer dim via .index(s).index(0/1) -> 0 MLIR slice bugs!).
    Overlapped prologue starts wmma(0.h0) as soon as Batch A(0) lands while Batch B(0) is in flight!
    Mainloop overlaps 100% of ds_load (BOTH h0 & h1!) AND overlaps Batch A(k+1)/B(k+1) with wmma(h0)/wmma(h1)!
    Max in-flight TDM = 6+2 = 8 hw ops (< 10 queue limit -> ZERO s_wait_tensorcnt 0xa stall!).
- PIPE_MODE=1 (BK=256, Split-K-by-2 with full 16-WMMA TDM hide: waits for ns AFTER wmma(b), hides h1 ds_load behind wmma(a))
- PIPE_MODE=2 (BK=128, NB=3/4, 4 WGs/CU! + 2-tile-in-flight TDM + 100% Register Prefetch + overlapped prologue)
- PIPE_MODE=3 (BK=128, NB=2, 46 KB LDS -> 4 WGs/CU, 1-tile-in-flight = 0 TDM queue stall!)
- PIPE_MODE=4 (BK=256, NB=2, clean flat monolithic baseline with Bug A + Bug B + Zero-LDS epilogue fixed)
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
def get_splitk2_layouts(
    BLOCK_M: int,
    FOLD_TAIL: int,
    BLOCK_N: int,
    BLOCK_K: int,
    SPLIT_K2: bool,
    num_warps: int,
    has_gather: bool,
    gather_idx_bitwidth: int,
    warp_mode: int = 0,
):
    PACKED_BLOCK_K_X = BLOCK_K // 2
    MX_SCALE_BLOCK_K = BLOCK_K // 32
    SUB_K = BLOCK_K // 2 if SPLIT_K2 else BLOCK_K
    MX_SCALE_SUB_K = SUB_K // 32
    wmma_m = _fp4_wmma_m()  # 32

    if num_warps == 4:
        warp_bases = [[0, 1], [0, 2]] if warp_mode == 0 else [[0, 1], [1, 0]]
    elif num_warps == 8:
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
    DOT_LAYOUT_X_SCALES = gl.amd.gfx1250.get_wmma_scale_layout(DOT_LAYOUT_X, [BLOCK_M, MX_SCALE_SUB_K])
    DOT_LAYOUT_W_SCALES = gl.amd.gfx1250.get_wmma_scale_layout(DOT_LAYOUT_W, [BLOCK_N, MX_SCALE_SUB_K])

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

    # For SPLIT_K2, x_buf uses [NUM_BUFFERS, 2, BLOCK_M, 64] so .index(s).index(0/1) never needs memdesc_subslice!
    X_SLOT_K = PACKED_BLOCK_K_X // 2 if SPLIT_K2 else PACKED_BLOCK_K_X
    XS_SLOT_K = MX_SCALE_BLOCK_K // 2 if SPLIT_K2 else MX_SCALE_BLOCK_K

    SHARED_LAYOUT_X = gl.PaddedSharedLayout.with_identity_for(
        interval_padding_pairs=[[X_SLOT_K, 16]],
        shape=[BLOCK_M, X_SLOT_K],
        order=[1, 0],
    )
    SHARED_LAYOUT_W = gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[1, 0])
    SHARED_LAYOUT_W_SCALES = gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[1, 0])
    if XS_SLOT_K < 8:
        SHARED_LAYOUT_X_SCALES = gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[1, 0])
    else:
        SHARED_LAYOUT_X_SCALES = gl.PaddedSharedLayout.with_identity_for(
            interval_padding_pairs=[[XS_SLOT_K, 16]],
            shape=[BLOCK_M, XS_SLOT_K],
            order=[1, 0],
        )

    if FOLD_TAIL > 0:
        DOT_LAYOUT_XT_SCALES = gl.amd.gfx1250.get_wmma_scale_layout(DOT_LAYOUT_X, [FOLD_TAIL, MX_SCALE_SUB_K])
        SHARED_LAYOUT_XT = gl.PaddedSharedLayout.with_identity_for(
            interval_padding_pairs=[[X_SLOT_K, 16]],
            shape=[FOLD_TAIL, X_SLOT_K],
            order=[1, 0],
        )
        if XS_SLOT_K < 8:
            SHARED_LAYOUT_XT_SCALES = gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[1, 0])
        else:
            SHARED_LAYOUT_XT_SCALES = gl.PaddedSharedLayout.with_identity_for(
                interval_padding_pairs=[[XS_SLOT_K, 16]],
                shape=[FOLD_TAIL, XS_SLOT_K],
                order=[1, 0],
            )
    else:
        DOT_LAYOUT_XT_SCALES = DOT_LAYOUT_X_SCALES
        SHARED_LAYOUT_XT = SHARED_LAYOUT_X
        SHARED_LAYOUT_XT_SCALES = SHARED_LAYOUT_X_SCALES

    return dict(
        WMMA_LAYOUT=WMMA_LAYOUT,
        DOT_LAYOUT_X=DOT_LAYOUT_X,
        DOT_LAYOUT_W=DOT_LAYOUT_W,
        DOT_LAYOUT_X_SCALES=DOT_LAYOUT_X_SCALES,
        DOT_LAYOUT_W_SCALES=DOT_LAYOUT_W_SCALES,
        DOT_LAYOUT_XT_SCALES=DOT_LAYOUT_XT_SCALES,
        GATHER_IDX_LAYOUT=GATHER_IDX_LAYOUT,
        SHARED_LAYOUT_X=SHARED_LAYOUT_X,
        SHARED_LAYOUT_W=SHARED_LAYOUT_W,
        SHARED_LAYOUT_X_SCALES=SHARED_LAYOUT_X_SCALES,
        SHARED_LAYOUT_W_SCALES=SHARED_LAYOUT_W_SCALES,
        SHARED_LAYOUT_XT=SHARED_LAYOUT_XT,
        SHARED_LAYOUT_XT_SCALES=SHARED_LAYOUT_XT_SCALES,
    )


_sk2_repr = make_kernel_repr(
    "_moe_gemm_a4w4_splitk2",
    [
        "BLOCK_M", "FOLD_TAIL", "BLOCK_N", "BLOCK_K", "NUM_BUFFERS",
        "PIPE_MODE", "XCD_SWIZZLE", "L2_PF", "HAS_MX_OUT", "EPILOGUE_MODE",
        "PREFETCH_GAMMA", "SCHED_BAR", "num_warps",
    ],
)


@gluon.jit(repr=_sk2_repr)
def _moe_gemm_a4w4_splitk2(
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
    PIPE_MODE: gl.constexpr,
    XCD_SWIZZLE: gl.constexpr,
    UPCAST_INDICES: gl.constexpr,
    L2_PF: gl.constexpr,
    EPILOGUE_MODE: gl.constexpr,
    PREFETCH_GAMMA: gl.constexpr,
    SCHED_BAR: gl.constexpr,
    WMMA_LAYOUT: gl.constexpr,
    DOT_LAYOUT_X: gl.constexpr,
    DOT_LAYOUT_W: gl.constexpr,
    DOT_LAYOUT_X_SCALES: gl.constexpr,
    DOT_LAYOUT_W_SCALES: gl.constexpr,
    DOT_LAYOUT_XT_SCALES: gl.constexpr,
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
    SPLIT_K2: gl.constexpr = (PIPE_MODE == 0) or (PIPE_MODE == 1)
    MX_PACK_DIVISOR: gl.constexpr = 32
    PACKED_BLOCK_K_X: gl.constexpr = BLOCK_K // 2
    PACKED_BLOCK_K_W: gl.constexpr = BLOCK_K // 2
    MX_SCALE_BLOCK_K: gl.constexpr = BLOCK_K // MX_PACK_DIVISOR
    SUB_K_X: gl.constexpr = PACKED_BLOCK_K_X // 2 if SPLIT_K2 else PACKED_BLOCK_K_X
    SUB_K_XS: gl.constexpr = MX_SCALE_BLOCK_K // 2 if SPLIT_K2 else MX_SCALE_BLOCK_K
    SHUFFLED_SUB_K_W: gl.constexpr = SUB_K_X * 16
    SHUFFLED_BLOCK_N_W: gl.constexpr = BLOCK_N // 16
    SHUFFLED_SUB_K_WS: gl.constexpr = SUB_K_XS * 32
    SHUFFLED_BLOCK_N_WS: gl.constexpr = BLOCK_N // 32
    OUT_BLOCK_N: gl.constexpr = BLOCK_N // ACTIVATION_REDUCTION_N
    yN: gl.constexpr = N // ACTIVATION_REDUCTION_N
    GATHER: gl.constexpr = GatherIndx is not None
    index_type: gl.constexpr = gl.int64 if UPCAST_INDICES else gl.int32
    NUM_TDM_OPS: gl.constexpr = 6 if FOLD_TAIL > 0 else 4
    num_k_iter: gl.constexpr = K // BLOCK_K
    LAST_S2: gl.constexpr = (num_k_iter - 1) % 2
    LS0: gl.constexpr = LAST_S2 * 2
    LS1: gl.constexpr = LS0 + 1
    LAST_SNB: gl.constexpr = (num_k_iter - 1) % NUM_BUFFERS
    S_LAST_P: gl.constexpr = NUM_BUFFERS - 1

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

    # Descriptors have block_shape = (..., SUB_K_*) so every .index() sub-buffer is 100% full-buffer aligned!
    x_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=x_base, shape=(x_rows, K // 2), strides=(stride_x_m, stride_x_k),
        block_shape=(BLOCK_M, SUB_K_X), layout=SHARED_LAYOUT_X,
    )
    xs_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=xs_base, shape=(x_rows, K // MX_PACK_DIVISOR), strides=(stride_x_mx_m, stride_x_mx_k),
        block_shape=(BLOCK_M, SUB_K_XS), layout=SHARED_LAYOUT_X_SCALES,
    )
    w_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=W, shape=(N // 16, (K // 2) * 16), strides=(stride_w_n, stride_w_k),
        block_shape=(SHUFFLED_BLOCK_N_W, SHUFFLED_SUB_K_W), layout=SHARED_LAYOUT_W,
    )
    ws_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=WMxScale, shape=(N // 32, (K // MX_PACK_DIVISOR) * 32), strides=(stride_w_mx_n, stride_w_mx_k),
        block_shape=(SHUFFLED_BLOCK_N_WS, SHUFFLED_SUB_K_WS), layout=SHARED_LAYOUT_W_SCALES,
    )
    if FOLD_TAIL > 0:
        xt_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
            base=x_base, shape=(x_rows, K // 2), strides=(stride_x_m, stride_x_k),
            block_shape=(FOLD_TAIL, SUB_K_X), layout=SHARED_LAYOUT_XT,
        )
        xst_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
            base=xs_base, shape=(x_rows, K // MX_PACK_DIVISOR), strides=(stride_x_mx_m, stride_x_mx_k),
            block_shape=(FOLD_TAIL, SUB_K_XS), layout=SHARED_LAYOUT_XT_SCALES,
        )

    # For SPLIT_K2, allocate 2*NUM_BUFFERS half-K slots (slots 0..3 for NB=2 -> 2 full BK=256 tiles = 4 half-K slots!)
    N_SLOTS: gl.constexpr = NUM_BUFFERS * 2 if SPLIT_K2 else NUM_BUFFERS
    x_buf = gl.allocate_shared_memory(x_desc.dtype, shape=[N_SLOTS, BLOCK_M, SUB_K_X], layout=SHARED_LAYOUT_X)
    xs_buf = gl.allocate_shared_memory(xs_desc.dtype, shape=[N_SLOTS, BLOCK_M, SUB_K_XS], layout=SHARED_LAYOUT_X_SCALES)
    w_buf = gl.allocate_shared_memory(w_desc.dtype, shape=[N_SLOTS, SHUFFLED_BLOCK_N_W, SHUFFLED_SUB_K_W], layout=SHARED_LAYOUT_W)
    ws_buf = gl.allocate_shared_memory(ws_desc.dtype, shape=[N_SLOTS, SHUFFLED_BLOCK_N_WS, SHUFFLED_SUB_K_WS], layout=SHARED_LAYOUT_W_SCALES)
    if FOLD_TAIL > 0:
        xt_buf = gl.allocate_shared_memory(x_desc.dtype, shape=[N_SLOTS, FOLD_TAIL, SUB_K_X], layout=SHARED_LAYOUT_XT)
        xst_buf = gl.allocate_shared_memory(xs_desc.dtype, shape=[N_SLOTS, FOLD_TAIL, SUB_K_XS], layout=SHARED_LAYOUT_XT_SCALES)

    acc = gl.zeros((BLOCK_M, BLOCK_N), dtype=gl.float32, layout=WMMA_LAYOUT)
    if FOLD_TAIL > 0:
        acc_t = gl.zeros((FOLD_TAIL, BLOCK_N), dtype=gl.float32, layout=WMMA_LAYOUT)

    # =========================================================================
    # PIPE_MODE == 0 or 1: TRUE Split-K-by-2 (unrolled 2x half-K ping-pong!) + Overlapped Prologue + 100% Reg Prefetch!
    # With NUM_BUFFERS=2 -> 4 half-K slots (0, 1, 2, 3), 2 half-K tiles in flight = 128-K each!
    # Every iteration handles 2 half-K tiles (h0 and h1) unrolled 2x with ZERO modulo arithmetic in the loop!
    # =========================================================================
    if PIPE_MODE == 0 or PIPE_MODE == 1:
        gl.static_assert(NUM_BUFFERS == 2)
        # Overlapped Prologue:
        #   Issue slot 0 (h0 of tile 0) and slot 1 (h1 of tile 0) -> wait ONLY for slot 0!
        #   Load slot 0 -> a, THEN enter mainloop overlapping slot 1 (and slot 2) with wmma(a)!
        for sp in gl.static_range(2):
            if GATHER:
                gl.amd.gfx1250.tdm.async_gather(x_desc, offs_x_m, x_buf.index(sp))
                gl.amd.gfx1250.tdm.async_gather(xs_desc, offs_x_m, xs_buf.index(sp))
                if FOLD_TAIL > 0:
                    gl.amd.gfx1250.tdm.async_gather(gl.amd.gfx1250.tdm.update_tensor_descriptor(xt_desc, pred=has_tail), offs_xt_m, xt_buf.index(sp))
                    gl.amd.gfx1250.tdm.async_gather(gl.amd.gfx1250.tdm.update_tensor_descriptor(xst_desc, pred=has_tail), offs_xt_m, xst_buf.index(sp))
            else:
                gl.amd.gfx1250.tdm.async_load(x_desc, [offs_x_m, 0], x_buf.index(sp))
                gl.amd.gfx1250.tdm.async_load(xs_desc, [offs_x_m, 0], xs_buf.index(sp))
                if FOLD_TAIL > 0:
                    gl.amd.gfx1250.tdm.async_load(xt_desc, [offs_xt_m, 0], xt_buf.index(sp), pred=has_tail)
                    gl.amd.gfx1250.tdm.async_load(xst_desc, [offs_xt_m, 0], xst_buf.index(sp), pred=has_tail)
            gl.amd.gfx1250.tdm.async_load(w_desc, [offs_w_n, 0], w_buf.index(sp))
            gl.amd.gfx1250.tdm.async_load(ws_desc, [offs_w_n_scale, 0], ws_buf.index(sp))
            x_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(x_desc, add_offsets=[0, SUB_K_X], clamp_bounds=False)
            xs_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xs_desc, add_offsets=[0, SUB_K_XS], clamp_bounds=False)
            w_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(w_desc, add_offsets=[0, SHUFFLED_SUB_K_W], clamp_bounds=False)
            ws_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(ws_desc, add_offsets=[0, SHUFFLED_SUB_K_WS], clamp_bounds=False)
            if FOLD_TAIL > 0:
                xt_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xt_desc, add_offsets=[0, SUB_K_X], clamp_bounds=False)
                xst_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xst_desc, add_offsets=[0, SUB_K_XS], clamp_bounds=False)

        if L2_PF > 0:
            for pf_j in gl.static_range(L2_PF):
                gl.amd.gfx1250.tdm.prefetch(w_desc, [offs_w_n, pf_j * SHUFFLED_SUB_K_W])

        # Wait ONLY for slot 0 (slot 1 stays in flight!) and prefetch slot 0 into registers a!
        gl.amd.gfx1250.tdm.async_wait(NUM_TDM_OPS)
        ax = x_buf.index(0).load(layout=DOT_LAYOUT_X)
        aw = unshuffle_weights_gfx1250(w_buf.index(0), BLOCK_N, SUB_K_X).permute((1, 0)).load(layout=DOT_LAYOUT_W)
        axs = xs_buf.index(0).load(layout=DOT_LAYOUT_X_SCALES)
        aws = unswizzle_scales_gfx1250(ws_buf.index(0), BLOCK_N, SUB_K_XS, 32, 4).load(layout=DOT_LAYOUT_W_SCALES)

        # Unrolled 2x half-K mainloop over k_it = 0 .. num_k_iter - 2 (processes 2 half-K tiles per iter = 256 K!)
        # Slot mapping per iter k_it (even/odd full tile -> slots 0,1 vs 2,3):
        #   s0 = (k_it % 2) * 2, s1 = s0 + 1, ns0 = 2 - s0, ns1 = ns0 + 1
        # Entering iter k_it: a holds s0; s1 is in flight (1 * NUM_TDM_OPS outstanding!).
        for k_it in range(num_k_iter - 1):
            s0 = (k_it % 2) * 2
            s1 = s0 + 1
            ns0 = 2 - s0
            ns1 = ns0 + 1

            # --- Half-step 0: issue ns0 TDM -> wait s1 (leaving ns0 in flight!) -> reg-prefetch s1->b -> wmma(a)! ---
            if GATHER:
                gl.amd.gfx1250.tdm.async_gather(x_desc, offs_x_m, x_buf.index(ns0))
                gl.amd.gfx1250.tdm.async_gather(xs_desc, offs_x_m, xs_buf.index(ns0))
                if FOLD_TAIL > 0:
                    gl.amd.gfx1250.tdm.async_gather(gl.amd.gfx1250.tdm.update_tensor_descriptor(xt_desc, pred=has_tail), offs_xt_m, xt_buf.index(ns0))
                    gl.amd.gfx1250.tdm.async_gather(gl.amd.gfx1250.tdm.update_tensor_descriptor(xst_desc, pred=has_tail), offs_xt_m, xst_buf.index(ns0))
            else:
                gl.amd.gfx1250.tdm.async_load(x_desc, [offs_x_m, 0], x_buf.index(ns0))
                gl.amd.gfx1250.tdm.async_load(xs_desc, [offs_x_m, 0], xs_buf.index(ns0))
                if FOLD_TAIL > 0:
                    gl.amd.gfx1250.tdm.async_load(xt_desc, [offs_xt_m, 0], xt_buf.index(ns0), pred=has_tail)
                    gl.amd.gfx1250.tdm.async_load(xst_desc, [offs_xt_m, 0], xst_buf.index(ns0), pred=has_tail)
            gl.amd.gfx1250.tdm.async_load(w_desc, [offs_w_n, 0], w_buf.index(ns0))
            gl.amd.gfx1250.tdm.async_load(ws_desc, [offs_w_n_scale, 0], ws_buf.index(ns0))
            x_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(x_desc, add_offsets=[0, SUB_K_X], clamp_bounds=False)
            xs_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xs_desc, add_offsets=[0, SUB_K_XS], clamp_bounds=False)
            w_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(w_desc, add_offsets=[0, SHUFFLED_SUB_K_W], clamp_bounds=False)
            ws_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(ws_desc, add_offsets=[0, SHUFFLED_SUB_K_WS], clamp_bounds=False)
            if FOLD_TAIL > 0:
                xt_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xt_desc, add_offsets=[0, SUB_K_X], clamp_bounds=False)
                xst_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xst_desc, add_offsets=[0, SUB_K_XS], clamp_bounds=False)

            if PIPE_MODE == 0:
                # True overlapped reg-prefetch: wait for s1 BEFORE wmma(a) so ds_load(s1->b) overlaps wmma(a)!
                gl.amd.gfx1250.tdm.async_wait(NUM_TDM_OPS)
                bx = x_buf.index(s1).load(layout=DOT_LAYOUT_X)
                bw = unshuffle_weights_gfx1250(w_buf.index(s1), BLOCK_N, SUB_K_X).permute((1, 0)).load(layout=DOT_LAYOUT_W)
                bxs = xs_buf.index(s1).load(layout=DOT_LAYOUT_X_SCALES)
                bws = unswizzle_scales_gfx1250(ws_buf.index(s1), BLOCK_N, SUB_K_XS, 32, 4).load(layout=DOT_LAYOUT_W_SCALES)
                if SCHED_BAR:
                    gl.amd.hint.sched_barrier()
                acc = gl.amd.gfx1250.wmma_scaled(ax, axs, "e2m1", aw, aws, "e2m1", acc)
                if FOLD_TAIL > 0:
                    if has_tail:
                        axt = xt_buf.index(s0).load(layout=DOT_LAYOUT_X)
                        axst = xst_buf.index(s0).load(layout=DOT_LAYOUT_XT_SCALES)
                        acc_t = gl.amd.gfx1250.wmma_scaled(axt, axst, "e2m1", aw, aws, "e2m1", acc_t)
            else:
                # PIPE_MODE == 1: wmma(a) FIRST (hides s1 TDM longer!), then wait s1 + load b!
                acc = gl.amd.gfx1250.wmma_scaled(ax, axs, "e2m1", aw, aws, "e2m1", acc)
                if FOLD_TAIL > 0:
                    if has_tail:
                        axt = xt_buf.index(s0).load(layout=DOT_LAYOUT_X)
                        axst = xst_buf.index(s0).load(layout=DOT_LAYOUT_XT_SCALES)
                        acc_t = gl.amd.gfx1250.wmma_scaled(axt, axst, "e2m1", aw, aws, "e2m1", acc_t)
                gl.amd.gfx1250.tdm.async_wait(NUM_TDM_OPS)
                bx = x_buf.index(s1).load(layout=DOT_LAYOUT_X)
                bw = unshuffle_weights_gfx1250(w_buf.index(s1), BLOCK_N, SUB_K_X).permute((1, 0)).load(layout=DOT_LAYOUT_W)
                bxs = xs_buf.index(s1).load(layout=DOT_LAYOUT_X_SCALES)
                bws = unswizzle_scales_gfx1250(ws_buf.index(s1), BLOCK_N, SUB_K_XS, 32, 4).load(layout=DOT_LAYOUT_W_SCALES)

            # --- Half-step 1: issue ns1 TDM -> wait ns0 (leaving ns1 in flight!) -> reg-prefetch ns0->a -> wmma(b)! ---
            if GATHER:
                gl.amd.gfx1250.tdm.async_gather(x_desc, offs_x_m, x_buf.index(ns1))
                gl.amd.gfx1250.tdm.async_gather(xs_desc, offs_x_m, xs_buf.index(ns1))
                if FOLD_TAIL > 0:
                    gl.amd.gfx1250.tdm.async_gather(gl.amd.gfx1250.tdm.update_tensor_descriptor(xt_desc, pred=has_tail), offs_xt_m, xt_buf.index(ns1))
                    gl.amd.gfx1250.tdm.async_gather(gl.amd.gfx1250.tdm.update_tensor_descriptor(xst_desc, pred=has_tail), offs_xt_m, xst_buf.index(ns1))
            else:
                gl.amd.gfx1250.tdm.async_load(x_desc, [offs_x_m, 0], x_buf.index(ns1))
                gl.amd.gfx1250.tdm.async_load(xs_desc, [offs_x_m, 0], xs_buf.index(ns1))
                if FOLD_TAIL > 0:
                    gl.amd.gfx1250.tdm.async_load(xt_desc, [offs_xt_m, 0], xt_buf.index(ns1), pred=has_tail)
                    gl.amd.gfx1250.tdm.async_load(xst_desc, [offs_xt_m, 0], xst_buf.index(ns1), pred=has_tail)
            gl.amd.gfx1250.tdm.async_load(w_desc, [offs_w_n, 0], w_buf.index(ns1))
            gl.amd.gfx1250.tdm.async_load(ws_desc, [offs_w_n_scale, 0], ws_buf.index(ns1))
            x_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(x_desc, add_offsets=[0, SUB_K_X], clamp_bounds=False)
            xs_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xs_desc, add_offsets=[0, SUB_K_XS], clamp_bounds=False)
            w_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(w_desc, add_offsets=[0, SHUFFLED_SUB_K_W], clamp_bounds=False)
            ws_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(ws_desc, add_offsets=[0, SHUFFLED_SUB_K_WS], clamp_bounds=False)
            if FOLD_TAIL > 0:
                xt_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xt_desc, add_offsets=[0, SUB_K_X], clamp_bounds=False)
                xst_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xst_desc, add_offsets=[0, SUB_K_XS], clamp_bounds=False)

            if PIPE_MODE == 0:
                gl.amd.gfx1250.tdm.async_wait(NUM_TDM_OPS)
                ax = x_buf.index(ns0).load(layout=DOT_LAYOUT_X)
                aw = unshuffle_weights_gfx1250(w_buf.index(ns0), BLOCK_N, SUB_K_X).permute((1, 0)).load(layout=DOT_LAYOUT_W)
                axs = xs_buf.index(ns0).load(layout=DOT_LAYOUT_X_SCALES)
                aws = unswizzle_scales_gfx1250(ws_buf.index(ns0), BLOCK_N, SUB_K_XS, 32, 4).load(layout=DOT_LAYOUT_W_SCALES)
                if SCHED_BAR:
                    gl.amd.hint.sched_barrier()
                acc = gl.amd.gfx1250.wmma_scaled(bx, bxs, "e2m1", bw, bws, "e2m1", acc)
                if FOLD_TAIL > 0:
                    if has_tail:
                        bxt = xt_buf.index(s1).load(layout=DOT_LAYOUT_X)
                        bxst = xst_buf.index(s1).load(layout=DOT_LAYOUT_XT_SCALES)
                        acc_t = gl.amd.gfx1250.wmma_scaled(bxt, bxst, "e2m1", bw, bws, "e2m1", acc_t)
            else:
                acc = gl.amd.gfx1250.wmma_scaled(bx, bxs, "e2m1", bw, bws, "e2m1", acc)
                if FOLD_TAIL > 0:
                    if has_tail:
                        bxt = xt_buf.index(s1).load(layout=DOT_LAYOUT_X)
                        bxst = xst_buf.index(s1).load(layout=DOT_LAYOUT_XT_SCALES)
                        acc_t = gl.amd.gfx1250.wmma_scaled(bxt, bxst, "e2m1", bw, bws, "e2m1", acc_t)
                gl.amd.gfx1250.tdm.async_wait(NUM_TDM_OPS)
                ax = x_buf.index(ns0).load(layout=DOT_LAYOUT_X)
                aw = unshuffle_weights_gfx1250(w_buf.index(ns0), BLOCK_N, SUB_K_X).permute((1, 0)).load(layout=DOT_LAYOUT_W)
                axs = xs_buf.index(ns0).load(layout=DOT_LAYOUT_X_SCALES)
                aws = unswizzle_scales_gfx1250(ws_buf.index(ns0), BLOCK_N, SUB_K_XS, 32, 4).load(layout=DOT_LAYOUT_W_SCALES)

        # Final tile (slots LS0, LS1; a holds LS0, LS1 is in flight!)
        gl.amd.gfx1250.tdm.async_wait(0)
        bx = x_buf.index(LS1).load(layout=DOT_LAYOUT_X)
        bw = unshuffle_weights_gfx1250(w_buf.index(LS1), BLOCK_N, SUB_K_X).permute((1, 0)).load(layout=DOT_LAYOUT_W)
        bxs = xs_buf.index(LS1).load(layout=DOT_LAYOUT_X_SCALES)
        bws = unswizzle_scales_gfx1250(ws_buf.index(LS1), BLOCK_N, SUB_K_XS, 32, 4).load(layout=DOT_LAYOUT_W_SCALES)
        acc = gl.amd.gfx1250.wmma_scaled(ax, axs, "e2m1", aw, aws, "e2m1", acc)
        if FOLD_TAIL > 0:
            if has_tail:
                axt = xt_buf.index(LS0).load(layout=DOT_LAYOUT_X)
                axst = xst_buf.index(LS0).load(layout=DOT_LAYOUT_XT_SCALES)
                acc_t = gl.amd.gfx1250.wmma_scaled(axt, axst, "e2m1", aw, aws, "e2m1", acc_t)
        if (not HAS_MX_OUT) and (Gammas is not None) and PREFETCH_GAMMA:
            offs_gm = off_m0 + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, WMMA_LAYOUT))
            g_main = gl.amd.gfx1250.buffer_load(Gammas + start_m, offs_gm, mask=offs_gm < M, other=0.0)
        acc = gl.amd.gfx1250.wmma_scaled(bx, bxs, "e2m1", bw, bws, "e2m1", acc)
        if FOLD_TAIL > 0:
            if has_tail:
                bxt = xt_buf.index(LS1).load(layout=DOT_LAYOUT_X)
                bxst = xst_buf.index(LS1).load(layout=DOT_LAYOUT_XT_SCALES)
                acc_t = gl.amd.gfx1250.wmma_scaled(bxt, bxst, "e2m1", bw, bws, "e2m1", acc_t)

    # =========================================================================
    # PIPE_MODE == 2: BK=128, NUM_BUFFERS=3/4 (4 WGs/CU!) + 100% Register Prefetch + Overlapped Prologue!
    # =========================================================================
    elif PIPE_MODE == 2:
        gl.static_assert(NUM_BUFFERS >= 3)
        for s_p in gl.static_range(NUM_BUFFERS - 1):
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
            gl.amd.gfx1250.tdm.async_load(w_desc, [offs_w_n, 0], w_buf.index(s_p))
            gl.amd.gfx1250.tdm.async_load(ws_desc, [offs_w_n_scale, 0], ws_buf.index(s_p))
            x_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(x_desc, add_offsets=[0, SUB_K_X], clamp_bounds=False)
            xs_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xs_desc, add_offsets=[0, SUB_K_XS], clamp_bounds=False)
            w_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(w_desc, add_offsets=[0, SHUFFLED_SUB_K_W], clamp_bounds=False)
            ws_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(ws_desc, add_offsets=[0, SHUFFLED_SUB_K_WS], clamp_bounds=False)
            if FOLD_TAIL > 0:
                xt_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xt_desc, add_offsets=[0, SUB_K_X], clamp_bounds=False)
                xst_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xst_desc, add_offsets=[0, SUB_K_XS], clamp_bounds=False)

        if L2_PF > 0:
            for pf_j in gl.static_range(L2_PF):
                gl.amd.gfx1250.tdm.prefetch(w_desc, [offs_w_n, pf_j * SHUFFLED_SUB_K_W])

        gl.amd.gfx1250.tdm.async_wait((NUM_BUFFERS - 2) * NUM_TDM_OPS)
        cur_x = x_buf.index(0).load(layout=DOT_LAYOUT_X)
        cur_w = unshuffle_weights_gfx1250(w_buf.index(0), BLOCK_N, SUB_K_X).permute((1, 0)).load(layout=DOT_LAYOUT_W)
        cur_xs = xs_buf.index(0).load(layout=DOT_LAYOUT_X_SCALES)
        cur_ws = unswizzle_scales_gfx1250(ws_buf.index(0), BLOCK_N, SUB_K_XS, 32, 4).load(layout=DOT_LAYOUT_W_SCALES)

        if GATHER:
            gl.amd.gfx1250.tdm.async_gather(x_desc, offs_x_m, x_buf.index(S_LAST_P))
            gl.amd.gfx1250.tdm.async_gather(xs_desc, offs_x_m, xs_buf.index(S_LAST_P))
            if FOLD_TAIL > 0:
                gl.amd.gfx1250.tdm.async_gather(gl.amd.gfx1250.tdm.update_tensor_descriptor(xt_desc, pred=has_tail), offs_xt_m, xt_buf.index(S_LAST_P))
                gl.amd.gfx1250.tdm.async_gather(gl.amd.gfx1250.tdm.update_tensor_descriptor(xst_desc, pred=has_tail), offs_xt_m, xst_buf.index(S_LAST_P))
        else:
            gl.amd.gfx1250.tdm.async_load(x_desc, [offs_x_m, 0], x_buf.index(S_LAST_P))
            gl.amd.gfx1250.tdm.async_load(xs_desc, [offs_x_m, 0], xs_buf.index(S_LAST_P))
            if FOLD_TAIL > 0:
                gl.amd.gfx1250.tdm.async_load(xt_desc, [offs_xt_m, 0], xt_buf.index(S_LAST_P), pred=has_tail)
                gl.amd.gfx1250.tdm.async_load(xst_desc, [offs_xt_m, 0], xst_buf.index(S_LAST_P), pred=has_tail)
        gl.amd.gfx1250.tdm.async_load(w_desc, [offs_w_n, 0], w_buf.index(S_LAST_P))
        gl.amd.gfx1250.tdm.async_load(ws_desc, [offs_w_n_scale, 0], ws_buf.index(S_LAST_P))
        x_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(x_desc, add_offsets=[0, SUB_K_X], clamp_bounds=False)
        xs_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xs_desc, add_offsets=[0, SUB_K_XS], clamp_bounds=False)
        w_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(w_desc, add_offsets=[0, SHUFFLED_SUB_K_W], clamp_bounds=False)
        ws_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(ws_desc, add_offsets=[0, SHUFFLED_SUB_K_WS], clamp_bounds=False)
        if FOLD_TAIL > 0:
            xt_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xt_desc, add_offsets=[0, SUB_K_X], clamp_bounds=False)
            xst_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xst_desc, add_offsets=[0, SUB_K_XS], clamp_bounds=False)

        for k_it in range(num_k_iter - NUM_BUFFERS):
            cs = k_it % NUM_BUFFERS
            ns = (k_it + 1) % NUM_BUFFERS
            gl.amd.gfx1250.tdm.async_wait((NUM_BUFFERS - 2) * NUM_TDM_OPS)
            nxt_x = x_buf.index(ns).load(layout=DOT_LAYOUT_X)
            nxt_w = unshuffle_weights_gfx1250(w_buf.index(ns), BLOCK_N, SUB_K_X).permute((1, 0)).load(layout=DOT_LAYOUT_W)
            nxt_xs = xs_buf.index(ns).load(layout=DOT_LAYOUT_X_SCALES)
            nxt_ws = unswizzle_scales_gfx1250(ws_buf.index(ns), BLOCK_N, SUB_K_XS, 32, 4).load(layout=DOT_LAYOUT_W_SCALES)
            if SCHED_BAR:
                gl.amd.hint.sched_barrier()

            acc = gl.amd.gfx1250.wmma_scaled(cur_x, cur_xs, "e2m1", cur_w, cur_ws, "e2m1", acc)
            if FOLD_TAIL > 0:
                if has_tail:
                    cur_xt = xt_buf.index(cs).load(layout=DOT_LAYOUT_X)
                    cur_xst = xst_buf.index(cs).load(layout=DOT_LAYOUT_XT_SCALES)
                    acc_t = gl.amd.gfx1250.wmma_scaled(cur_xt, cur_xst, "e2m1", cur_w, cur_ws, "e2m1", acc_t)
                    gl.barrier()

            if GATHER:
                gl.amd.gfx1250.tdm.async_gather(x_desc, offs_x_m, x_buf.index(cs))
                gl.amd.gfx1250.tdm.async_gather(xs_desc, offs_x_m, xs_buf.index(cs))
                if FOLD_TAIL > 0:
                    gl.amd.gfx1250.tdm.async_gather(gl.amd.gfx1250.tdm.update_tensor_descriptor(xt_desc, pred=has_tail), offs_xt_m, xt_buf.index(cs))
                    gl.amd.gfx1250.tdm.async_gather(gl.amd.gfx1250.tdm.update_tensor_descriptor(xst_desc, pred=has_tail), offs_xt_m, xst_buf.index(cs))
            else:
                gl.amd.gfx1250.tdm.async_load(x_desc, [offs_x_m, 0], x_buf.index(cs))
                gl.amd.gfx1250.tdm.async_load(xs_desc, [offs_x_m, 0], xs_buf.index(cs))
                if FOLD_TAIL > 0:
                    gl.amd.gfx1250.tdm.async_load(xt_desc, [offs_xt_m, 0], xt_buf.index(cs), pred=has_tail)
                    gl.amd.gfx1250.tdm.async_load(xst_desc, [offs_xt_m, 0], xst_buf.index(cs), pred=has_tail)
            gl.amd.gfx1250.tdm.async_load(w_desc, [offs_w_n, 0], w_buf.index(cs))
            gl.amd.gfx1250.tdm.async_load(ws_desc, [offs_w_n_scale, 0], ws_buf.index(cs))
            x_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(x_desc, add_offsets=[0, SUB_K_X], clamp_bounds=False)
            xs_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xs_desc, add_offsets=[0, SUB_K_XS], clamp_bounds=False)
            w_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(w_desc, add_offsets=[0, SHUFFLED_SUB_K_W], clamp_bounds=False)
            ws_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(ws_desc, add_offsets=[0, SHUFFLED_SUB_K_WS], clamp_bounds=False)
            if FOLD_TAIL > 0:
                xt_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xt_desc, add_offsets=[0, SUB_K_X], clamp_bounds=False)
                xst_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xst_desc, add_offsets=[0, SUB_K_XS], clamp_bounds=False)

            cur_x, cur_w, cur_xs, cur_ws = nxt_x, nxt_w, nxt_xs, nxt_ws

        for k_ep in gl.static_range(NUM_BUFFERS - 1):
            cs_ep = (num_k_iter - NUM_BUFFERS + k_ep) % NUM_BUFFERS
            ns_ep = (num_k_iter - NUM_BUFFERS + k_ep + 1) % NUM_BUFFERS
            gl.amd.gfx1250.tdm.async_wait((NUM_BUFFERS - 2 - k_ep) * NUM_TDM_OPS)
            nxt_x = x_buf.index(ns_ep).load(layout=DOT_LAYOUT_X)
            nxt_w = unshuffle_weights_gfx1250(w_buf.index(ns_ep), BLOCK_N, SUB_K_X).permute((1, 0)).load(layout=DOT_LAYOUT_W)
            nxt_xs = xs_buf.index(ns_ep).load(layout=DOT_LAYOUT_X_SCALES)
            nxt_ws = unswizzle_scales_gfx1250(ws_buf.index(ns_ep), BLOCK_N, SUB_K_XS, 32, 4).load(layout=DOT_LAYOUT_W_SCALES)
            acc = gl.amd.gfx1250.wmma_scaled(cur_x, cur_xs, "e2m1", cur_w, cur_ws, "e2m1", acc)
            if FOLD_TAIL > 0:
                if has_tail:
                    cur_xt = xt_buf.index(cs_ep).load(layout=DOT_LAYOUT_X)
                    cur_xst = xst_buf.index(cs_ep).load(layout=DOT_LAYOUT_XT_SCALES)
                    acc_t = gl.amd.gfx1250.wmma_scaled(cur_xt, cur_xst, "e2m1", cur_w, cur_ws, "e2m1", acc_t)
            cur_x, cur_w, cur_xs, cur_ws = nxt_x, nxt_w, nxt_xs, nxt_ws

        if (not HAS_MX_OUT) and (Gammas is not None) and PREFETCH_GAMMA:
            offs_gm = off_m0 + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, WMMA_LAYOUT))
            g_main = gl.amd.gfx1250.buffer_load(Gammas + start_m, offs_gm, mask=offs_gm < M, other=0.0)
        acc = gl.amd.gfx1250.wmma_scaled(cur_x, cur_xs, "e2m1", cur_w, cur_ws, "e2m1", acc)
        if FOLD_TAIL > 0:
            if has_tail:
                cur_xt = xt_buf.index(LAST_SNB).load(layout=DOT_LAYOUT_X)
                cur_xst = xst_buf.index(LAST_SNB).load(layout=DOT_LAYOUT_XT_SCALES)
                acc_t = gl.amd.gfx1250.wmma_scaled(cur_xt, cur_xst, "e2m1", cur_w, cur_ws, "e2m1", acc_t)

    # =========================================================================
    # PIPE_MODE == 3: BK=128, NUM_BUFFERS=2 (46 KB LDS, 1-in-flight = 0 TDM queue stall, 4 WGs/CU!)
    # =========================================================================
    elif PIPE_MODE == 3:
        gl.static_assert(NUM_BUFFERS == 2)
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
        x_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(x_desc, add_offsets=[0, SUB_K_X], clamp_bounds=False)
        xs_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xs_desc, add_offsets=[0, SUB_K_XS], clamp_bounds=False)
        w_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(w_desc, add_offsets=[0, SHUFFLED_SUB_K_W], clamp_bounds=False)
        ws_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(ws_desc, add_offsets=[0, SHUFFLED_SUB_K_WS], clamp_bounds=False)
        if FOLD_TAIL > 0:
            xt_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xt_desc, add_offsets=[0, SUB_K_X], clamp_bounds=False)
            xst_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xst_desc, add_offsets=[0, SUB_K_XS], clamp_bounds=False)

        if L2_PF > 0:
            for pf_j in gl.static_range(L2_PF):
                gl.amd.gfx1250.tdm.prefetch(w_desc, [offs_w_n, pf_j * SHUFFLED_SUB_K_W])

        gl.amd.gfx1250.tdm.async_wait(0)
        cur_x = x_buf.index(0).load(layout=DOT_LAYOUT_X)
        cur_w = unshuffle_weights_gfx1250(w_buf.index(0), BLOCK_N, SUB_K_X).permute((1, 0)).load(layout=DOT_LAYOUT_W)
        cur_xs = xs_buf.index(0).load(layout=DOT_LAYOUT_X_SCALES)
        cur_ws = unswizzle_scales_gfx1250(ws_buf.index(0), BLOCK_N, SUB_K_XS, 32, 4).load(layout=DOT_LAYOUT_W_SCALES)

        for k_it in range(num_k_iter - 1):
            cs = k_it % 2
            ns = 1 - cs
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
            gl.amd.gfx1250.tdm.async_load(w_desc, [offs_w_n, 0], w_buf.index(ns))
            gl.amd.gfx1250.tdm.async_load(ws_desc, [offs_w_n_scale, 0], ws_buf.index(ns))
            x_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(x_desc, add_offsets=[0, SUB_K_X], clamp_bounds=False)
            xs_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xs_desc, add_offsets=[0, SUB_K_XS], clamp_bounds=False)
            w_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(w_desc, add_offsets=[0, SHUFFLED_SUB_K_W], clamp_bounds=False)
            ws_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(ws_desc, add_offsets=[0, SHUFFLED_SUB_K_WS], clamp_bounds=False)
            if FOLD_TAIL > 0:
                xt_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xt_desc, add_offsets=[0, SUB_K_X], clamp_bounds=False)
                xst_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xst_desc, add_offsets=[0, SUB_K_XS], clamp_bounds=False)

            acc = gl.amd.gfx1250.wmma_scaled(cur_x, cur_xs, "e2m1", cur_w, cur_ws, "e2m1", acc)
            if FOLD_TAIL > 0:
                if has_tail:
                    cur_xt = xt_buf.index(cs).load(layout=DOT_LAYOUT_X)
                    cur_xst = xst_buf.index(cs).load(layout=DOT_LAYOUT_XT_SCALES)
                    acc_t = gl.amd.gfx1250.wmma_scaled(cur_xt, cur_xst, "e2m1", cur_w, cur_ws, "e2m1", acc_t)

            gl.amd.gfx1250.tdm.async_wait(0)
            cur_x = x_buf.index(ns).load(layout=DOT_LAYOUT_X)
            cur_w = unshuffle_weights_gfx1250(w_buf.index(ns), BLOCK_N, SUB_K_X).permute((1, 0)).load(layout=DOT_LAYOUT_W)
            cur_xs = xs_buf.index(ns).load(layout=DOT_LAYOUT_X_SCALES)
            cur_ws = unswizzle_scales_gfx1250(ws_buf.index(ns), BLOCK_N, SUB_K_XS, 32, 4).load(layout=DOT_LAYOUT_W_SCALES)

        if (not HAS_MX_OUT) and (Gammas is not None) and PREFETCH_GAMMA:
            offs_gm = off_m0 + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, WMMA_LAYOUT))
            g_main = gl.amd.gfx1250.buffer_load(Gammas + start_m, offs_gm, mask=offs_gm < M, other=0.0)
        acc = gl.amd.gfx1250.wmma_scaled(cur_x, cur_xs, "e2m1", cur_w, cur_ws, "e2m1", acc)
        if FOLD_TAIL > 0:
            if has_tail:
                cur_xt = xt_buf.index(LAST_S2).load(layout=DOT_LAYOUT_X)
                cur_xst = xst_buf.index(LAST_S2).load(layout=DOT_LAYOUT_XT_SCALES)
                acc_t = gl.amd.gfx1250.wmma_scaled(cur_xt, cur_xst, "e2m1", cur_w, cur_ws, "e2m1", acc_t)

    # =========================================================================
    # PIPE_MODE == 4: Flat standard NB-buffered pipeline (no helper SGPR spills!)
    # =========================================================================
    else:
        load_idx = 0
        wmma_idx = 0
        for _ in gl.static_range(NUM_BUFFERS):
            s = load_idx % NUM_BUFFERS
            if GATHER:
                gl.amd.gfx1250.tdm.async_gather(x_desc, offs_x_m, x_buf.index(s))
                gl.amd.gfx1250.tdm.async_gather(xs_desc, offs_x_m, xs_buf.index(s))
                if FOLD_TAIL > 0:
                    gl.amd.gfx1250.tdm.async_gather(gl.amd.gfx1250.tdm.update_tensor_descriptor(xt_desc, pred=has_tail), offs_xt_m, xt_buf.index(s))
                    gl.amd.gfx1250.tdm.async_gather(gl.amd.gfx1250.tdm.update_tensor_descriptor(xst_desc, pred=has_tail), offs_xt_m, xst_buf.index(s))
            else:
                gl.amd.gfx1250.tdm.async_load(x_desc, [offs_x_m, 0], x_buf.index(s))
                gl.amd.gfx1250.tdm.async_load(xs_desc, [offs_x_m, 0], xs_buf.index(s))
                if FOLD_TAIL > 0:
                    gl.amd.gfx1250.tdm.async_load(xt_desc, [offs_xt_m, 0], xt_buf.index(s), pred=has_tail)
                    gl.amd.gfx1250.tdm.async_load(xst_desc, [offs_xt_m, 0], xst_buf.index(s), pred=has_tail)
            gl.amd.gfx1250.tdm.async_load(w_desc, [offs_w_n, 0], w_buf.index(s))
            gl.amd.gfx1250.tdm.async_load(ws_desc, [offs_w_n_scale, 0], ws_buf.index(s))
            x_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(x_desc, add_offsets=[0, SUB_K_X], clamp_bounds=False)
            xs_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xs_desc, add_offsets=[0, SUB_K_XS], clamp_bounds=False)
            w_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(w_desc, add_offsets=[0, SHUFFLED_SUB_K_W], clamp_bounds=False)
            ws_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(ws_desc, add_offsets=[0, SHUFFLED_SUB_K_WS], clamp_bounds=False)
            if FOLD_TAIL > 0:
                xt_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xt_desc, add_offsets=[0, SUB_K_X], clamp_bounds=False)
                xst_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xst_desc, add_offsets=[0, SUB_K_XS], clamp_bounds=False)
            load_idx += 1

        if L2_PF > 0:
            for pf_j in gl.static_range(L2_PF):
                gl.amd.gfx1250.tdm.prefetch(w_desc, [offs_w_n, pf_j * SHUFFLED_SUB_K_W])

        gl.amd.gfx1250.tdm.async_wait((NUM_BUFFERS - 1) * NUM_TDM_OPS)
        cur_x = x_buf.index(0).load(layout=DOT_LAYOUT_X)
        cur_w = unshuffle_weights_gfx1250(w_buf.index(0), BLOCK_N, SUB_K_X).permute((1, 0)).load(layout=DOT_LAYOUT_W)
        cur_xs = xs_buf.index(0).load(layout=DOT_LAYOUT_X_SCALES)
        cur_ws = unswizzle_scales_gfx1250(ws_buf.index(0), BLOCK_N, SUB_K_XS, 32, 4).load(layout=DOT_LAYOUT_W_SCALES)
        cur_s = 0
        wmma_idx += 1

        for _ in range(num_k_iter - NUM_BUFFERS):
            acc = gl.amd.gfx1250.wmma_scaled(cur_x, cur_xs, "e2m1", cur_w, cur_ws, "e2m1", acc)
            if FOLD_TAIL > 0:
                if has_tail:
                    cur_xt = xt_buf.index(cur_s).load(layout=DOT_LAYOUT_X)
                    cur_xst = xst_buf.index(cur_s).load(layout=DOT_LAYOUT_XT_SCALES)
                    acc_t = gl.amd.gfx1250.wmma_scaled(cur_xt, cur_xst, "e2m1", cur_w, cur_ws, "e2m1", acc_t)
                    gl.barrier()

            s = load_idx % NUM_BUFFERS
            if GATHER:
                gl.amd.gfx1250.tdm.async_gather(x_desc, offs_x_m, x_buf.index(s))
                gl.amd.gfx1250.tdm.async_gather(xs_desc, offs_x_m, xs_buf.index(s))
                if FOLD_TAIL > 0:
                    gl.amd.gfx1250.tdm.async_gather(gl.amd.gfx1250.tdm.update_tensor_descriptor(xt_desc, pred=has_tail), offs_xt_m, xt_buf.index(s))
                    gl.amd.gfx1250.tdm.async_gather(gl.amd.gfx1250.tdm.update_tensor_descriptor(xst_desc, pred=has_tail), offs_xt_m, xst_buf.index(s))
            else:
                gl.amd.gfx1250.tdm.async_load(x_desc, [offs_x_m, 0], x_buf.index(s))
                gl.amd.gfx1250.tdm.async_load(xs_desc, [offs_x_m, 0], xs_buf.index(s))
                if FOLD_TAIL > 0:
                    gl.amd.gfx1250.tdm.async_load(xt_desc, [offs_xt_m, 0], xt_buf.index(s), pred=has_tail)
                    gl.amd.gfx1250.tdm.async_load(xst_desc, [offs_xt_m, 0], xst_buf.index(s), pred=has_tail)
            gl.amd.gfx1250.tdm.async_load(w_desc, [offs_w_n, 0], w_buf.index(s))
            gl.amd.gfx1250.tdm.async_load(ws_desc, [offs_w_n_scale, 0], ws_buf.index(s))
            x_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(x_desc, add_offsets=[0, SUB_K_X], clamp_bounds=False)
            xs_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xs_desc, add_offsets=[0, SUB_K_XS], clamp_bounds=False)
            w_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(w_desc, add_offsets=[0, SHUFFLED_SUB_K_W], clamp_bounds=False)
            ws_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(ws_desc, add_offsets=[0, SHUFFLED_SUB_K_WS], clamp_bounds=False)
            if FOLD_TAIL > 0:
                xt_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xt_desc, add_offsets=[0, SUB_K_X], clamp_bounds=False)
                xst_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xst_desc, add_offsets=[0, SUB_K_XS], clamp_bounds=False)
            load_idx += 1

            gl.amd.gfx1250.tdm.async_wait((NUM_BUFFERS - 1) * NUM_TDM_OPS)
            rs = wmma_idx % NUM_BUFFERS
            cur_x = x_buf.index(rs).load(layout=DOT_LAYOUT_X)
            cur_w = unshuffle_weights_gfx1250(w_buf.index(rs), BLOCK_N, SUB_K_X).permute((1, 0)).load(layout=DOT_LAYOUT_W)
            cur_xs = xs_buf.index(rs).load(layout=DOT_LAYOUT_X_SCALES)
            cur_ws = unswizzle_scales_gfx1250(ws_buf.index(rs), BLOCK_N, SUB_K_XS, 32, 4).load(layout=DOT_LAYOUT_W_SCALES)
            cur_s = rs
            wmma_idx += 1

        for k_ep in gl.static_range(NUM_BUFFERS - 1):
            acc = gl.amd.gfx1250.wmma_scaled(cur_x, cur_xs, "e2m1", cur_w, cur_ws, "e2m1", acc)
            if FOLD_TAIL > 0:
                if has_tail:
                    cur_xt = xt_buf.index(cur_s).load(layout=DOT_LAYOUT_X)
                    cur_xst = xst_buf.index(cur_s).load(layout=DOT_LAYOUT_XT_SCALES)
                    acc_t = gl.amd.gfx1250.wmma_scaled(cur_xt, cur_xst, "e2m1", cur_w, cur_ws, "e2m1", acc_t)
            gl.amd.gfx1250.tdm.async_wait((NUM_BUFFERS - 2 - k_ep) * NUM_TDM_OPS)
            rs = wmma_idx % NUM_BUFFERS
            cur_x = x_buf.index(rs).load(layout=DOT_LAYOUT_X)
            cur_w = unshuffle_weights_gfx1250(w_buf.index(rs), BLOCK_N, SUB_K_X).permute((1, 0)).load(layout=DOT_LAYOUT_W)
            cur_xs = xs_buf.index(rs).load(layout=DOT_LAYOUT_X_SCALES)
            cur_ws = unswizzle_scales_gfx1250(ws_buf.index(rs), BLOCK_N, SUB_K_XS, 32, 4).load(layout=DOT_LAYOUT_W_SCALES)
            cur_s = rs
            wmma_idx += 1

        if (not HAS_MX_OUT) and (Gammas is not None) and PREFETCH_GAMMA:
            offs_gm = off_m0 + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, WMMA_LAYOUT))
            g_main = gl.amd.gfx1250.buffer_load(Gammas + start_m, offs_gm, mask=offs_gm < M, other=0.0)
        acc = gl.amd.gfx1250.wmma_scaled(cur_x, cur_xs, "e2m1", cur_w, cur_ws, "e2m1", acc)
        if FOLD_TAIL > 0:
            if has_tail:
                cur_xt = xt_buf.index(cur_s).load(layout=DOT_LAYOUT_X)
                cur_xst = xst_buf.index(cur_s).load(layout=DOT_LAYOUT_XT_SCALES)
                acc_t = gl.amd.gfx1250.wmma_scaled(cur_xt, cur_xst, "e2m1", cur_w, cur_ws, "e2m1", acc_t)

    # =========================================================================
    # Epilogue (Bug A fixed for W2; Zero-LDS FP32 quant EPILOGUE_MODE=2 for W13!)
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
        if EPILOGUE_MODE == 1:
            ST_TPW_N: gl.constexpr = min((OUT_BLOCK_N // num_warps) // 8, 32)
            ST_LAYOUT: gl.constexpr = gl.BlockedLayout([1, 8], [32 // ST_TPW_N, ST_TPW_N], [1, num_warps], [1, 0])
        else:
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


def launch_splitk2(
    x, xs, w, ws, route_fold, *, is_w13: bool,
    fold_tail: int = 0, bn: int = 256, bk: int = 256, nb: int = 2, nw: int = 4,
    pipe_mode: int = 0, xcd: int = 16, l2_pf: int = 0, warp_mode: int = 0,
    epilogue_mode: int = 0, prefetch_gamma: bool = False, sched_bar: bool = False,
    do_reduce: bool = True, return_ck: bool = False,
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
    split_k2 = pipe_mode in (0, 1)
    lays = get_splitk2_layouts(bm, fold_tail, bn, bk, split_k2, nw, is_w13, g_bw, warp_mode)
    upcast = (M * max(y.stride(1), K // 2) > (1 << 30)) or (w.numel() > (1 << 30))
    nki = K // bk
    if l2_pf > 0 and (1 if pipe_mode in (0, 1, 3) else nb - 1) + l2_pf >= nki:
        l2_pf = max(0, nki - (1 if pipe_mode in (0, 1, 3) else nb - 1) - 1)

    ck = _moe_gemm_a4w4_splitk2[(grid_m * grid_n,)](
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
        NUM_BUFFERS=nb, PIPE_MODE=pipe_mode, XCD_SWIZZLE=xcd,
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
