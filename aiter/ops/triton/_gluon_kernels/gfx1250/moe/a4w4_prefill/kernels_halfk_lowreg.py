"""Low-VGPR Serial Half-K v2 (`K=128` at a time + 2-tile TDM overlap + uint16 gather + 4-way fused W/WS TDM + Early Refill) for gfx1250!

Implements big_C (#0190, #0194) + our ATT v2 findings:
1. CAST_U16_GATHER: casts post-//16 row ids to uint16 when num_tokens < 65535 & BLOCK_M >= 64 -> halves gather TDM ops!
   (Keeps int32 GATHER_IDX_TAIL_LAYOUT when FOLD_TAIL == 32 & nw == 4 so 4 warps never duplicate 16-id slices.)
2. FUSE_W_TDM: 4-way tdm.async_load_fused([(w0,1), (ws0,1), (w1,1), (ws1,1)]) across 4 warps ->
   4 W/WS loads collapse to 1 TDM op/wave! T_ALL drops to 3 (f0) / 5 (f32) -> ZERO 0xa TDM queue stalls!
3. EARLY_REFILL: loads h1 (+xt1) into VGPRs -> barrier -> issues TDM(k+2) BEFORE wmma(h1) ->
   hides TDM(k+2) behind Half 1 WMMA as well as next Half 0 WMMA!
4. TAIL_FIRST_EPI: stores & kills acc_t BEFORE _situ(acc) -> frees 64..128 VGPRs in epilogue!
5. SCHED_BAR: 1=between load(h0) & wmma(h0); 2=after wmma(h0) before load(h1) (enforces strict 1-half VGPR reuse -> b128_f32 <= 512 VGPR!).
"""
from __future__ import annotations

import torch
import triton
import triton.experimental.gluon.language as gl
from triton.experimental import gluon
from triton.experimental.gluon.language.amd.gfx1250 import async_copy

from aiter.ops.triton._triton_kernels.common.pid_preprocessing import pid_grid, remap_xcd
from aiter.ops.triton._triton_kernels.moe.activations import _situ
from aiter.ops.triton.moe.reduce import reduce_grouped, validate_reduce_out
from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

from .kernels import (
    _kimi_roundup_fp4,
    unshuffle_weights_gfx1250,
    unswizzle_scales_gfx1250,
)
from .kernels_sk2_true import get_true_sk2_layouts


_lowreg_repr = make_kernel_repr(
    "_moe_gemm_a4w4_halfk_lowreg",
    [
        "BLOCK_M", "FOLD_TAIL", "BLOCK_N", "BLOCK_K", "XCD_SWIZZLE",
        "L2_PF", "HAS_MX_OUT", "PREFETCH_GAMMA", "SCHED_BAR",
        "REG_PREFETCH_H1", "CAST_U16_GATHER", "FUSE_W_TDM", "EARLY_REFILL",
        "TAIL_FIRST_EPI", "X_SCALE_RES", "IN_LOOP_PF", "SPLIT_M128",
        "CONTIG_GATHER", "B2B_WMMA", "num_warps",
    ],
)


@gluon.jit(repr=_lowreg_repr)
def _moe_gemm_a4w4_halfk_lowreg(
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
    XCD_SWIZZLE: gl.constexpr,
    UPCAST_INDICES: gl.constexpr,
    L2_PF: gl.constexpr,
    PREFETCH_GAMMA: gl.constexpr,
    SCHED_BAR: gl.constexpr,
    REG_PREFETCH_H1: gl.constexpr,
    CAST_U16_GATHER: gl.constexpr,
    CAST_U16_TAIL: gl.constexpr,
    FUSE_W_TDM: gl.constexpr,
    EARLY_REFILL: gl.constexpr,
    TAIL_FIRST_EPI: gl.constexpr,
    SKIP_FW_BAR: gl.constexpr,
    X_SCALE_RES: gl.constexpr,
    XS_KT_POW2: gl.constexpr,
    IN_LOOP_PF: gl.constexpr,
    SPLIT_M128: gl.constexpr,
    CONTIG_GATHER: gl.constexpr,
    WMMA_LAYOUT: gl.constexpr,
    DOT_LAYOUT_X: gl.constexpr,
    DOT_LAYOUT_W: gl.constexpr,
    DOT_LAYOUT_X_SCALES_HALF: gl.constexpr,
    DOT_LAYOUT_W_SCALES_HALF: gl.constexpr,
    DOT_LAYOUT_XT_SCALES_HALF: gl.constexpr,
    GATHER_IDX_LAYOUT: gl.constexpr,
    GATHER_IDX_TAIL_LAYOUT: gl.constexpr,
    X_SCALES_LOAD_LAYOUT: gl.constexpr,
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
    B2B_WMMA: gl.constexpr = 0,
):
    if B2B_WMMA:
        gl.inline_asm_elementwise(
            "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 2, 1), 1; v_mov_b32 $0, 0;",
            constraints="=v", args=[], dtype=gl.int32, is_pure=False, pack=1,
        )
    gl.static_assert(K % BLOCK_K == 0)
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
    W_OPS: gl.constexpr = 1 if FUSE_W_TDM else 4
    X_PER_TILE: gl.constexpr = 1 if X_SCALE_RES else 2
    X_OPS: gl.constexpr = (2 * X_PER_TILE) if FOLD_TAIL > 0 else X_PER_TILE
    T_ALL: gl.constexpr = X_OPS + W_OPS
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

    if SPLIT_M128:
        off_m0 = (2 * BLOCK_M) * block_id
        tail_m0 = off_m0 + BLOCK_M
        has_tail = M > tail_m0
    else:
        off_m0 = BLOCK_M * block_id
        if FOLD_TAIL > 0:
            tail_m0 = off_m0 + BLOCK_M
            tail_rem = M - tail_m0
            has_tail = (tail_rem > 0) & (tail_rem <= FOLD_TAIL)
        else:
            tail_m0 = 0
            has_tail = False

    if GATHER:
        GatherIndx += start_m
        offs_x_m = off_m0 + gl.arange(0, BLOCK_M, layout=GATHER_IDX_LAYOUT)
        mask_x = offs_x_m < M
        if CONTIG_GATHER:
            raw_x_ld = gl.load(GatherIndx + offs_x_m)
        else:
            raw_x_ld = gl.load(GatherIndx + (offs_x_m % M))
        if FOLD_TAIL > 0:
            offs_xt_m = tail_m0 + gl.arange(0, FOLD_TAIL, layout=GATHER_IDX_TAIL_LAYOUT)
            mask_xt = (offs_xt_m < M) & has_tail
            if CONTIG_GATHER:
                raw_xt_ld = gl.load(GatherIndx + offs_xt_m)
            else:
                raw_xt_ld = gl.load(GatherIndx + (offs_xt_m % M))
        if X_SCALE_RES:
            offs_xs_m = off_m0 + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, X_SCALES_LOAD_LAYOUT))
            if CONTIG_GATHER:
                raw_xs_ld = gl.load(GatherIndx + offs_xs_m)
            else:
                raw_xs_ld = gl.load(GatherIndx + (offs_xs_m % M))
            if FOLD_TAIL > 0:
                offs_xst_m = tail_m0 + gl.arange(0, FOLD_TAIL, layout=gl.SliceLayout(1, X_SCALES_LOAD_LAYOUT))
                if CONTIG_GATHER:
                    raw_xst_ld = gl.load(GatherIndx + offs_xst_m)
                else:
                    raw_xst_ld = gl.load(GatherIndx + (offs_xst_m % M))

        raw_x = raw_x_ld // N_EXPTS_ACT
        if CAST_U16_GATHER:
            offs_x_m = gl.where(mask_x, raw_x.to(gl.uint16), num_tokens.to(gl.uint16))
        else:
            if GatherIndx.dtype.element_ty == gl.uint16:
                offs_x_m = gl.where(mask_x, raw_x, num_tokens.to(gl.uint16))
            else:
                offs_x_m = gl.where(mask_x, raw_x, num_tokens)
        if FOLD_TAIL > 0:
            raw_xt = raw_xt_ld // N_EXPTS_ACT
            if CAST_U16_TAIL:
                offs_xt_m = gl.where(mask_xt, raw_xt.to(gl.uint16), num_tokens.to(gl.uint16))
            else:
                if GatherIndx.dtype.element_ty == gl.uint16:
                    offs_xt_m = gl.where(mask_xt, raw_xt, num_tokens.to(gl.uint16))
                else:
                    offs_xt_m = gl.where(mask_xt, raw_xt, num_tokens)
        x_base = X
        xs_base = XMxScale
        x_rows = num_tokens
        if X_SCALE_RES:
            xs_row = gl.where(offs_xs_m < M, raw_xs_ld // N_EXPTS_ACT, 0)
            offs_xs_k = gl.arange(0, MX_SCALE_BLOCK_K, layout=gl.SliceLayout(0, X_SCALES_LOAD_LAYOUT))
            xs_ptrs = XMxScale + xs_row.to(index_type)[:, None] * stride_x_mx_m + offs_xs_k.to(index_type)[None, :]
            xs_ptrs = gl.max_contiguous(gl.multiple_of(xs_ptrs, (1, MX_SCALE_BLOCK_K)), (1, MX_SCALE_BLOCK_K))
            if FOLD_TAIL > 0:
                xst_row = gl.where((offs_xst_m < M) & has_tail, raw_xst_ld // N_EXPTS_ACT, 0)
                xst_ptrs = XMxScale + xst_row.to(index_type)[:, None] * stride_x_mx_m + offs_xs_k.to(index_type)[None, :]
                xst_ptrs = gl.max_contiguous(gl.multiple_of(xst_ptrs, (1, MX_SCALE_BLOCK_K)), (1, MX_SCALE_BLOCK_K))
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

    x_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=x_base, shape=(x_rows, K // 2), strides=(stride_x_m, stride_x_k),
        block_shape=(BLOCK_M, PACKED_BLOCK_K_X), layout=SHARED_LAYOUT_X,
    )
    xs_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=xs_base, shape=(x_rows, K // MX_PACK_DIVISOR), strides=(stride_x_mx_m, stride_x_mx_k),
        block_shape=(BLOCK_M, MX_SCALE_BLOCK_K), layout=SHARED_LAYOUT_X_SCALES,
    )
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
    if X_SCALE_RES:
        xs_buf = gl.allocate_shared_memory(gl.uint8, shape=[XS_KT_POW2, BLOCK_M, MX_SCALE_BLOCK_K], layout=SHARED_LAYOUT_X_SCALES)
    else:
        xs_buf = gl.allocate_shared_memory(xs_desc.dtype, shape=[2, BLOCK_M, MX_SCALE_BLOCK_K], layout=SHARED_LAYOUT_X_SCALES)
    w_buf = gl.allocate_shared_memory(w_desc.dtype, shape=[4, SHUFFLED_BLOCK_N_W, SHUFFLED_HALF_K_W], layout=SHARED_LAYOUT_W)
    ws_buf = gl.allocate_shared_memory(ws_desc.dtype, shape=[4, SHUFFLED_BLOCK_N_WS, SHUFFLED_HALF_K_WS], layout=SHARED_LAYOUT_W_SCALES)
    if FOLD_TAIL > 0:
        xt_buf = gl.allocate_shared_memory(x_desc.dtype, shape=[2, FOLD_TAIL, PACKED_BLOCK_K_X], layout=SHARED_LAYOUT_XT)
        if X_SCALE_RES:
            xst_buf = gl.allocate_shared_memory(gl.uint8, shape=[XS_KT_POW2, FOLD_TAIL, MX_SCALE_BLOCK_K], layout=SHARED_LAYOUT_XT_SCALES)
        else:
            xst_buf = gl.allocate_shared_memory(xs_desc.dtype, shape=[2, FOLD_TAIL, MX_SCALE_BLOCK_K], layout=SHARED_LAYOUT_XT_SCALES)

    acc = gl.zeros((BLOCK_M, BLOCK_N), dtype=gl.float32, layout=WMMA_LAYOUT)
    if FOLD_TAIL > 0:
        acc_t = gl.zeros((FOLD_TAIL, BLOCK_N), dtype=gl.float32, layout=WMMA_LAYOUT)

    if X_SCALE_RES:
        # Fire X-scale async_copy BEFORE TDM prologue so Group 0 (kt=0) overlaps with TDM prologue!
        async_copy.global_to_shared(xs_buf.index(0), xs_ptrs)
        if FOLD_TAIL > 0:
            if has_tail:
                async_copy.global_to_shared(xst_buf.index(0), xst_ptrs)
        async_copy.commit_group()
        for kt in gl.static_range(1, num_k_iter):
            async_copy.global_to_shared(xs_buf.index(kt), xs_ptrs + kt * MX_SCALE_BLOCK_K)
        if FOLD_TAIL > 0:
            if has_tail:
                for kt in gl.static_range(1, num_k_iter):
                    async_copy.global_to_shared(xst_buf.index(kt), xst_ptrs + kt * MX_SCALE_BLOCK_K)
        async_copy.commit_group()

    # Prologue: fill slots 0 & 1 (2 full 256-K tiles in flight!)
    for s_p in gl.static_range(2):
        if GATHER:
            gl.amd.gfx1250.tdm.async_gather(x_desc, offs_x_m, x_buf.index(s_p))
            if not X_SCALE_RES:
                gl.amd.gfx1250.tdm.async_gather(xs_desc, offs_x_m, xs_buf.index(s_p))
            if FOLD_TAIL > 0:
                gl.amd.gfx1250.tdm.async_gather(gl.amd.gfx1250.tdm.update_tensor_descriptor(xt_desc, pred=has_tail), offs_xt_m, xt_buf.index(s_p))
                if not X_SCALE_RES:
                    gl.amd.gfx1250.tdm.async_gather(gl.amd.gfx1250.tdm.update_tensor_descriptor(xst_desc, pred=has_tail), offs_xt_m, xst_buf.index(s_p))
        else:
            gl.amd.gfx1250.tdm.async_load(x_desc, [offs_x_m, 0], x_buf.index(s_p))
            if not X_SCALE_RES:
                gl.amd.gfx1250.tdm.async_load(xs_desc, [offs_x_m, 0], xs_buf.index(s_p))
            if FOLD_TAIL > 0:
                gl.amd.gfx1250.tdm.async_load(xt_desc, [offs_xt_m, 0], xt_buf.index(s_p), pred=has_tail)
                if not X_SCALE_RES:
                    gl.amd.gfx1250.tdm.async_load(xst_desc, [offs_xt_m, 0], xst_buf.index(s_p), pred=has_tail)
        if FUSE_W_TDM:
            gl.amd.gfx1250.tdm.async_load_fused([
                (gl.amd.gfx1250.tdm.update_tensor_descriptor(w_desc, add_offsets=[offs_w_n, 0], clamp_bounds=True), w_buf.index(s_p * 2), 1),
                (gl.amd.gfx1250.tdm.update_tensor_descriptor(ws_desc, add_offsets=[offs_w_n_scale, 0], clamp_bounds=True), ws_buf.index(s_p * 2), 2),
                (gl.amd.gfx1250.tdm.update_tensor_descriptor(w_desc, add_offsets=[offs_w_n, SHUFFLED_HALF_K_W], clamp_bounds=True), w_buf.index(s_p * 2 + 1), 4),
                (gl.amd.gfx1250.tdm.update_tensor_descriptor(ws_desc, add_offsets=[offs_w_n_scale, SHUFFLED_HALF_K_WS], clamp_bounds=True), ws_buf.index(s_p * 2 + 1), 8),
            ])
            w_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(w_desc, add_offsets=[0, 2 * SHUFFLED_HALF_K_W], clamp_bounds=False)
            ws_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(ws_desc, add_offsets=[0, 2 * SHUFFLED_HALF_K_WS], clamp_bounds=False)
        else:
            gl.amd.gfx1250.tdm.async_load(w_desc, [offs_w_n, 0], w_buf.index(s_p * 2))
            gl.amd.gfx1250.tdm.async_load(ws_desc, [offs_w_n_scale, 0], ws_buf.index(s_p * 2))
            w_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(w_desc, add_offsets=[0, SHUFFLED_HALF_K_W], clamp_bounds=False)
            ws_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(ws_desc, add_offsets=[0, SHUFFLED_HALF_K_WS], clamp_bounds=False)
            gl.amd.gfx1250.tdm.async_load(w_desc, [offs_w_n, 0], w_buf.index(s_p * 2 + 1))
            gl.amd.gfx1250.tdm.async_load(ws_desc, [offs_w_n_scale, 0], ws_buf.index(s_p * 2 + 1))
            w_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(w_desc, add_offsets=[0, SHUFFLED_HALF_K_W], clamp_bounds=False)
            ws_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(ws_desc, add_offsets=[0, SHUFFLED_HALF_K_WS], clamp_bounds=False)

        x_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(x_desc, add_offsets=[0, PACKED_BLOCK_K_X], clamp_bounds=False)
        xs_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xs_desc, add_offsets=[0, MX_SCALE_BLOCK_K], clamp_bounds=False)
        if FOLD_TAIL > 0:
            xt_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xt_desc, add_offsets=[0, PACKED_BLOCK_K_X], clamp_bounds=False)
            xst_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xst_desc, add_offsets=[0, MX_SCALE_BLOCK_K], clamp_bounds=False)

    if IN_LOOP_PF > 0:
        for pf_j in gl.static_range(IN_LOOP_PF):
            gl.amd.gfx1250.tdm.prefetch(w_desc, [offs_w_n, pf_j * 2 * SHUFFLED_HALF_K_W])
            gl.amd.gfx1250.tdm.prefetch(w_desc, [offs_w_n, (pf_j * 2 + 1) * SHUFFLED_HALF_K_W])
    elif L2_PF > 0:
        for pf_j in gl.static_range(L2_PF):
            gl.amd.gfx1250.tdm.prefetch(w_desc, [offs_w_n, pf_j * 2 * SHUFFLED_HALF_K_W])

    if X_SCALE_RES:
        async_copy.wait_group(1)
        gl.barrier()

    # Mainloop: strictly ONE K=128 half live in VGPRs at a time!
    for k_it in range(num_k_iter - 2):
        rs = k_it % 2
        xs_idx = k_it if X_SCALE_RES else rs
        if X_SCALE_RES:
            if k_it == 1:
                async_copy.wait_group(0)
                gl.barrier()
        gl.amd.gfx1250.tdm.async_wait(T_ALL)
        if FUSE_W_TDM and (not SKIP_FW_BAR):
            # Each warp waited only for its own fused member; CTA barrier ensures all 4 members are visible in LDS!
            gl.barrier()

        # Half 0 (K=0..127)
        x0 = x_buf.index(rs).slice(0, HALF_K_X, 1).load(layout=DOT_LAYOUT_X)
        w0 = unshuffle_weights_gfx1250(w_buf.index(rs * 2), BLOCK_N, HALF_K_X).permute((1, 0)).load(layout=DOT_LAYOUT_W)
        xs0 = xs_buf.index(xs_idx).slice(0, HALF_K_XS, 1).load(layout=DOT_LAYOUT_X_SCALES_HALF)
        ws0 = unswizzle_scales_gfx1250(ws_buf.index(rs * 2), BLOCK_N, HALF_K_XS, 32, 4).load(layout=DOT_LAYOUT_W_SCALES_HALF)
        if REG_PREFETCH_H1:
            x1 = x_buf.index(rs).slice(HALF_K_X, HALF_K_X, 1).load(layout=DOT_LAYOUT_X)
            w1 = unshuffle_weights_gfx1250(w_buf.index(rs * 2 + 1), BLOCK_N, HALF_K_X).permute((1, 0)).load(layout=DOT_LAYOUT_W)
            xs1 = xs_buf.index(xs_idx).slice(HALF_K_XS, HALF_K_XS, 1).load(layout=DOT_LAYOUT_X_SCALES_HALF)
            ws1 = unswizzle_scales_gfx1250(ws_buf.index(rs * 2 + 1), BLOCK_N, HALF_K_XS, 32, 4).load(layout=DOT_LAYOUT_W_SCALES_HALF)
        if SCHED_BAR == 1:
            gl.amd.hint.sched_barrier()
        acc = gl.amd.gfx1250.wmma_scaled(x0, xs0, "e2m1", w0, ws0, "e2m1", acc)
        if FOLD_TAIL > 0:
            if has_tail:
                xt0 = xt_buf.index(rs).slice(0, HALF_K_X, 1).load(layout=DOT_LAYOUT_X)
                xst0 = xst_buf.index(xs_idx).slice(0, HALF_K_XS, 1).load(layout=DOT_LAYOUT_XT_SCALES_HALF)
                acc_t = gl.amd.gfx1250.wmma_scaled(xt0, xst0, "e2m1", w0, ws0, "e2m1", acc_t)
        if SCHED_BAR == 2:
            gl.amd.hint.sched_barrier()

        # Half 1 (K=128..255)
        if not REG_PREFETCH_H1:
            x1 = x_buf.index(rs).slice(HALF_K_X, HALF_K_X, 1).load(layout=DOT_LAYOUT_X)
            w1 = unshuffle_weights_gfx1250(w_buf.index(rs * 2 + 1), BLOCK_N, HALF_K_X).permute((1, 0)).load(layout=DOT_LAYOUT_W)
            xs1 = xs_buf.index(xs_idx).slice(HALF_K_XS, HALF_K_XS, 1).load(layout=DOT_LAYOUT_X_SCALES_HALF)
            ws1 = unswizzle_scales_gfx1250(ws_buf.index(rs * 2 + 1), BLOCK_N, HALF_K_XS, 32, 4).load(layout=DOT_LAYOUT_W_SCALES_HALF)

        if EARLY_REFILL:
            # Load xt1 unconditionally from valid LDS BEFORE barrier + refill so slot rs is 100% done!
            if FOLD_TAIL > 0:
                xt1 = xt_buf.index(rs).slice(HALF_K_X, HALF_K_X, 1).load(layout=DOT_LAYOUT_X)
                xst1 = xst_buf.index(xs_idx).slice(HALF_K_XS, HALF_K_XS, 1).load(layout=DOT_LAYOUT_XT_SCALES_HALF)
            gl.barrier()
            if GATHER:
                gl.amd.gfx1250.tdm.async_gather(x_desc, offs_x_m, x_buf.index(rs))
                if not X_SCALE_RES:
                    gl.amd.gfx1250.tdm.async_gather(xs_desc, offs_x_m, xs_buf.index(rs))
                if FOLD_TAIL > 0:
                    gl.amd.gfx1250.tdm.async_gather(gl.amd.gfx1250.tdm.update_tensor_descriptor(xt_desc, pred=has_tail), offs_xt_m, xt_buf.index(rs))
                    if not X_SCALE_RES:
                        gl.amd.gfx1250.tdm.async_gather(gl.amd.gfx1250.tdm.update_tensor_descriptor(xst_desc, pred=has_tail), offs_xt_m, xst_buf.index(rs))
            else:
                gl.amd.gfx1250.tdm.async_load(x_desc, [offs_x_m, 0], x_buf.index(rs))
                if not X_SCALE_RES:
                    gl.amd.gfx1250.tdm.async_load(xs_desc, [offs_x_m, 0], xs_buf.index(rs))
                if FOLD_TAIL > 0:
                    gl.amd.gfx1250.tdm.async_load(xt_desc, [offs_xt_m, 0], xt_buf.index(rs), pred=has_tail)
                    if not X_SCALE_RES:
                        gl.amd.gfx1250.tdm.async_load(xst_desc, [offs_xt_m, 0], xst_buf.index(rs), pred=has_tail)
            if FUSE_W_TDM:
                gl.amd.gfx1250.tdm.async_load_fused([
                    (gl.amd.gfx1250.tdm.update_tensor_descriptor(w_desc, add_offsets=[offs_w_n, 0], clamp_bounds=True), w_buf.index(rs * 2), 1),
                    (gl.amd.gfx1250.tdm.update_tensor_descriptor(ws_desc, add_offsets=[offs_w_n_scale, 0], clamp_bounds=True), ws_buf.index(rs * 2), 2),
                    (gl.amd.gfx1250.tdm.update_tensor_descriptor(w_desc, add_offsets=[offs_w_n, SHUFFLED_HALF_K_W], clamp_bounds=True), w_buf.index(rs * 2 + 1), 4),
                    (gl.amd.gfx1250.tdm.update_tensor_descriptor(ws_desc, add_offsets=[offs_w_n_scale, SHUFFLED_HALF_K_WS], clamp_bounds=True), ws_buf.index(rs * 2 + 1), 8),
                ])
                w_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(w_desc, add_offsets=[0, 2 * SHUFFLED_HALF_K_W], clamp_bounds=False)
                ws_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(ws_desc, add_offsets=[0, 2 * SHUFFLED_HALF_K_WS], clamp_bounds=False)
            else:
                gl.amd.gfx1250.tdm.async_load(w_desc, [offs_w_n, 0], w_buf.index(rs * 2))
                gl.amd.gfx1250.tdm.async_load(ws_desc, [offs_w_n_scale, 0], ws_buf.index(rs * 2))
                w_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(w_desc, add_offsets=[0, SHUFFLED_HALF_K_W], clamp_bounds=False)
                ws_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(ws_desc, add_offsets=[0, SHUFFLED_HALF_K_WS], clamp_bounds=False)
                gl.amd.gfx1250.tdm.async_load(w_desc, [offs_w_n, 0], w_buf.index(rs * 2 + 1))
                gl.amd.gfx1250.tdm.async_load(ws_desc, [offs_w_n_scale, 0], ws_buf.index(rs * 2 + 1))
                w_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(w_desc, add_offsets=[0, SHUFFLED_HALF_K_W], clamp_bounds=False)
                ws_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(ws_desc, add_offsets=[0, SHUFFLED_HALF_K_WS], clamp_bounds=False)
            acc = gl.amd.gfx1250.wmma_scaled(x1, xs1, "e2m1", w1, ws1, "e2m1", acc)
            if FOLD_TAIL > 0:
                if has_tail:
                    acc_t = gl.amd.gfx1250.wmma_scaled(xt1, xst1, "e2m1", w1, ws1, "e2m1", acc_t)
        else:
            acc = gl.amd.gfx1250.wmma_scaled(x1, xs1, "e2m1", w1, ws1, "e2m1", acc)
            if FOLD_TAIL > 0:
                if has_tail:
                    xt1 = xt_buf.index(rs).slice(HALF_K_X, HALF_K_X, 1).load(layout=DOT_LAYOUT_X)
                    xst1 = xst_buf.index(xs_idx).slice(HALF_K_XS, HALF_K_XS, 1).load(layout=DOT_LAYOUT_XT_SCALES_HALF)
                    acc_t = gl.amd.gfx1250.wmma_scaled(xt1, xst1, "e2m1", w1, ws1, "e2m1", acc_t)
            if FUSE_W_TDM or FOLD_TAIL > 0:
                gl.barrier()
            if GATHER:
                gl.amd.gfx1250.tdm.async_gather(x_desc, offs_x_m, x_buf.index(rs))
                if not X_SCALE_RES:
                    gl.amd.gfx1250.tdm.async_gather(xs_desc, offs_x_m, xs_buf.index(rs))
                if FOLD_TAIL > 0:
                    gl.amd.gfx1250.tdm.async_gather(gl.amd.gfx1250.tdm.update_tensor_descriptor(xt_desc, pred=has_tail), offs_xt_m, xt_buf.index(rs))
                    if not X_SCALE_RES:
                        gl.amd.gfx1250.tdm.async_gather(gl.amd.gfx1250.tdm.update_tensor_descriptor(xst_desc, pred=has_tail), offs_xt_m, xst_buf.index(rs))
            else:
                gl.amd.gfx1250.tdm.async_load(x_desc, [offs_x_m, 0], x_buf.index(rs))
                if not X_SCALE_RES:
                    gl.amd.gfx1250.tdm.async_load(xs_desc, [offs_x_m, 0], xs_buf.index(rs))
                if FOLD_TAIL > 0:
                    gl.amd.gfx1250.tdm.async_load(xt_desc, [offs_xt_m, 0], xt_buf.index(rs), pred=has_tail)
                    if not X_SCALE_RES:
                        gl.amd.gfx1250.tdm.async_load(xst_desc, [offs_xt_m, 0], xst_buf.index(rs), pred=has_tail)
            if FUSE_W_TDM:
                gl.amd.gfx1250.tdm.async_load_fused([
                    (gl.amd.gfx1250.tdm.update_tensor_descriptor(w_desc, add_offsets=[offs_w_n, 0], clamp_bounds=True), w_buf.index(rs * 2), 1),
                    (gl.amd.gfx1250.tdm.update_tensor_descriptor(ws_desc, add_offsets=[offs_w_n_scale, 0], clamp_bounds=True), ws_buf.index(rs * 2), 2),
                    (gl.amd.gfx1250.tdm.update_tensor_descriptor(w_desc, add_offsets=[offs_w_n, SHUFFLED_HALF_K_W], clamp_bounds=True), w_buf.index(rs * 2 + 1), 4),
                    (gl.amd.gfx1250.tdm.update_tensor_descriptor(ws_desc, add_offsets=[offs_w_n_scale, SHUFFLED_HALF_K_WS], clamp_bounds=True), ws_buf.index(rs * 2 + 1), 8),
                ])
                w_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(w_desc, add_offsets=[0, 2 * SHUFFLED_HALF_K_W], clamp_bounds=False)
                ws_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(ws_desc, add_offsets=[0, 2 * SHUFFLED_HALF_K_WS], clamp_bounds=False)
            else:
                gl.amd.gfx1250.tdm.async_load(w_desc, [offs_w_n, 0], w_buf.index(rs * 2))
                gl.amd.gfx1250.tdm.async_load(ws_desc, [offs_w_n_scale, 0], ws_buf.index(rs * 2))
                w_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(w_desc, add_offsets=[0, SHUFFLED_HALF_K_W], clamp_bounds=False)
                ws_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(ws_desc, add_offsets=[0, SHUFFLED_HALF_K_WS], clamp_bounds=False)
                gl.amd.gfx1250.tdm.async_load(w_desc, [offs_w_n, 0], w_buf.index(rs * 2 + 1))
                gl.amd.gfx1250.tdm.async_load(ws_desc, [offs_w_n_scale, 0], ws_buf.index(rs * 2 + 1))
                w_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(w_desc, add_offsets=[0, SHUFFLED_HALF_K_W], clamp_bounds=False)
                ws_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(ws_desc, add_offsets=[0, SHUFFLED_HALF_K_WS], clamp_bounds=False)

        x_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(x_desc, add_offsets=[0, PACKED_BLOCK_K_X], clamp_bounds=False)
        if not X_SCALE_RES:
            xs_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xs_desc, add_offsets=[0, MX_SCALE_BLOCK_K], clamp_bounds=False)
        if FOLD_TAIL > 0:
            xt_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xt_desc, add_offsets=[0, PACKED_BLOCK_K_X], clamp_bounds=False)
            if not X_SCALE_RES:
                xst_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xst_desc, add_offsets=[0, MX_SCALE_BLOCK_K], clamp_bounds=False)
        if IN_LOOP_PF > 0:
            # w_desc now points to tile k_it + 3 -> tile k_it + 2 + IN_LOOP_PF is at offset (IN_LOOP_PF - 1)*2*HALF!
            if k_it < num_k_iter - 2 - IN_LOOP_PF:
                PF_OFF0: gl.constexpr = (IN_LOOP_PF - 1) * 2 * SHUFFLED_HALF_K_W
                PF_OFF1: gl.constexpr = ((IN_LOOP_PF - 1) * 2 + 1) * SHUFFLED_HALF_K_W
                gl.amd.gfx1250.tdm.prefetch(w_desc, [offs_w_n, PF_OFF0])
                gl.amd.gfx1250.tdm.prefetch(w_desc, [offs_w_n, PF_OFF1])

    # Drain tile num_k_iter - 2 (PREV_S)
    PREV_XS: gl.constexpr = (num_k_iter - 2) if X_SCALE_RES else PREV_S
    LAST_XS: gl.constexpr = (num_k_iter - 1) if X_SCALE_RES else LAST_S
    gl.amd.gfx1250.tdm.async_wait(T_ALL)
    if FUSE_W_TDM and (not SKIP_FW_BAR):
        gl.barrier()
    x0 = x_buf.index(PREV_S).slice(0, HALF_K_X, 1).load(layout=DOT_LAYOUT_X)
    w0 = unshuffle_weights_gfx1250(w_buf.index(PREV_S * 2), BLOCK_N, HALF_K_X).permute((1, 0)).load(layout=DOT_LAYOUT_W)
    xs0 = xs_buf.index(PREV_XS).slice(0, HALF_K_XS, 1).load(layout=DOT_LAYOUT_X_SCALES_HALF)
    ws0 = unswizzle_scales_gfx1250(ws_buf.index(PREV_S * 2), BLOCK_N, HALF_K_XS, 32, 4).load(layout=DOT_LAYOUT_W_SCALES_HALF)
    acc = gl.amd.gfx1250.wmma_scaled(x0, xs0, "e2m1", w0, ws0, "e2m1", acc)
    if FOLD_TAIL > 0:
        if has_tail:
            xt0 = xt_buf.index(PREV_S).slice(0, HALF_K_X, 1).load(layout=DOT_LAYOUT_X)
            xst0 = xst_buf.index(PREV_XS).slice(0, HALF_K_XS, 1).load(layout=DOT_LAYOUT_XT_SCALES_HALF)
            acc_t = gl.amd.gfx1250.wmma_scaled(xt0, xst0, "e2m1", w0, ws0, "e2m1", acc_t)
    if SCHED_BAR == 2:
        gl.amd.hint.sched_barrier()
    x1 = x_buf.index(PREV_S).slice(HALF_K_X, HALF_K_X, 1).load(layout=DOT_LAYOUT_X)
    w1 = unshuffle_weights_gfx1250(w_buf.index(PREV_S * 2 + 1), BLOCK_N, HALF_K_X).permute((1, 0)).load(layout=DOT_LAYOUT_W)
    xs1 = xs_buf.index(PREV_XS).slice(HALF_K_XS, HALF_K_XS, 1).load(layout=DOT_LAYOUT_X_SCALES_HALF)
    ws1 = unswizzle_scales_gfx1250(ws_buf.index(PREV_S * 2 + 1), BLOCK_N, HALF_K_XS, 32, 4).load(layout=DOT_LAYOUT_W_SCALES_HALF)
    acc = gl.amd.gfx1250.wmma_scaled(x1, xs1, "e2m1", w1, ws1, "e2m1", acc)
    if FOLD_TAIL > 0:
        if has_tail:
            xt1 = xt_buf.index(PREV_S).slice(HALF_K_X, HALF_K_X, 1).load(layout=DOT_LAYOUT_X)
            xst1 = xst_buf.index(PREV_XS).slice(HALF_K_XS, HALF_K_XS, 1).load(layout=DOT_LAYOUT_XT_SCALES_HALF)
            acc_t = gl.amd.gfx1250.wmma_scaled(xt1, xst1, "e2m1", w1, ws1, "e2m1", acc_t)

    # Drain final tile (LAST_S)
    gl.amd.gfx1250.tdm.async_wait(0)
    if FUSE_W_TDM and (not SKIP_FW_BAR):
        gl.barrier()
    x0 = x_buf.index(LAST_S).slice(0, HALF_K_X, 1).load(layout=DOT_LAYOUT_X)
    w0 = unshuffle_weights_gfx1250(w_buf.index(LAST_S * 2), BLOCK_N, HALF_K_X).permute((1, 0)).load(layout=DOT_LAYOUT_W)
    xs0 = xs_buf.index(LAST_XS).slice(0, HALF_K_XS, 1).load(layout=DOT_LAYOUT_X_SCALES_HALF)
    ws0 = unswizzle_scales_gfx1250(ws_buf.index(LAST_S * 2), BLOCK_N, HALF_K_XS, 32, 4).load(layout=DOT_LAYOUT_W_SCALES_HALF)
    acc = gl.amd.gfx1250.wmma_scaled(x0, xs0, "e2m1", w0, ws0, "e2m1", acc)
    if FOLD_TAIL > 0:
        if has_tail:
            xt0 = xt_buf.index(LAST_S).slice(0, HALF_K_X, 1).load(layout=DOT_LAYOUT_X)
            xst0 = xst_buf.index(LAST_XS).slice(0, HALF_K_XS, 1).load(layout=DOT_LAYOUT_XT_SCALES_HALF)
            acc_t = gl.amd.gfx1250.wmma_scaled(xt0, xst0, "e2m1", w0, ws0, "e2m1", acc_t)
    if (not HAS_MX_OUT) and (Gammas is not None) and PREFETCH_GAMMA:
        offs_gm = off_m0 + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, WMMA_LAYOUT))
        g_main = gl.amd.gfx1250.buffer_load(Gammas + start_m, offs_gm, mask=offs_gm < M, other=0.0)
    if SCHED_BAR == 2:
        gl.amd.hint.sched_barrier()
    x1 = x_buf.index(LAST_S).slice(HALF_K_X, HALF_K_X, 1).load(layout=DOT_LAYOUT_X)
    w1 = unshuffle_weights_gfx1250(w_buf.index(LAST_S * 2 + 1), BLOCK_N, HALF_K_X).permute((1, 0)).load(layout=DOT_LAYOUT_W)
    xs1 = xs_buf.index(LAST_XS).slice(HALF_K_XS, HALF_K_XS, 1).load(layout=DOT_LAYOUT_X_SCALES_HALF)
    ws1 = unswizzle_scales_gfx1250(ws_buf.index(LAST_S * 2 + 1), BLOCK_N, HALF_K_XS, 32, 4).load(layout=DOT_LAYOUT_W_SCALES_HALF)
    acc = gl.amd.gfx1250.wmma_scaled(x1, xs1, "e2m1", w1, ws1, "e2m1", acc)
    if FOLD_TAIL > 0:
        if has_tail:
            xt1 = xt_buf.index(LAST_S).slice(HALF_K_X, HALF_K_X, 1).load(layout=DOT_LAYOUT_X)
            xst1 = xst_buf.index(LAST_XS).slice(HALF_K_XS, HALF_K_XS, 1).load(layout=DOT_LAYOUT_XT_SCALES_HALF)
            acc_t = gl.amd.gfx1250.wmma_scaled(xt1, xst1, "e2m1", w1, ws1, "e2m1", acc_t)

    # --- Epilogue ---
    if HAS_MX_OUT:
        NUM_QB: gl.constexpr = OUT_BLOCK_N // 32
        COL_LANES: gl.constexpr = min(NUM_QB, 32)
        ST_LAYOUT: gl.constexpr = gl.BlockedLayout([1, 32], [32 // COL_LANES, COL_LANES], [num_warps, 1], [1, 0])
        offs_n_p = pid_n * (OUT_BLOCK_N // 2) + gl.arange(0, OUT_BLOCK_N // 2)
        offs_n_s = pid_n * NUM_QB + gl.arange(0, NUM_QB)
        if TAIL_FIRST_EPI and FOLD_TAIL > 0:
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
        out = gl.convert_layout(_situ(acc, 4.0, 25.0), ST_LAYOUT)
        packed, bs_e8m0 = _kimi_roundup_fp4(out, BLOCK_M, OUT_BLOCK_N, True)
        offs_m_p = off_m0 + gl.arange(0, BLOCK_M)
        gl.store(
            Y + (start_m + offs_m_p).to(index_type)[:, None] * stride_y_m + offs_n_p[None, :] * stride_y_n,
            packed, mask=(offs_m_p[:, None] < M) & (offs_n_p[None, :] < yN // 2),
        )
        offs_m_s = off_m0 + gl.arange(0, BLOCK_M)
        gl.store(
            YMxScale + (start_m + offs_m_s).to(index_type)[:, None] * stride_y_mx_m + offs_n_s[None, :] * stride_y_mx_n,
            bs_e8m0, mask=(offs_m_s[:, None] < M) & (offs_n_s[None, :] < (yN // 32)),
        )
        if (not TAIL_FIRST_EPI) and FOLD_TAIL > 0:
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
        ST_TPW_N: gl.constexpr = min(OUT_BLOCK_N // 8, 32)
        ST_LAYOUT: gl.constexpr = gl.BlockedLayout([1, 8], [32 // ST_TPW_N, ST_TPW_N], [num_warps, 1], [1, 0])
        offs_on = OUT_BLOCK_N * pid_n + gl.arange(0, OUT_BLOCK_N, layout=gl.SliceLayout(0, ST_LAYOUT))
        mask_on = offs_on < yN
        y_base = Y + start_m.to(gl.int64) * stride_y_m
        if TAIL_FIRST_EPI and FOLD_TAIL > 0:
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
        if Gammas is not None:
            if not PREFETCH_GAMMA:
                offs_gm = off_m0 + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, WMMA_LAYOUT))
                g_main = gl.amd.gfx1250.buffer_load(Gammas + start_m, offs_gm, mask=offs_gm < M, other=0.0)
            acc = acc * g_main[:, None]
        out_bf16 = acc.to(gl.bfloat16)
        out_st = gl.convert_layout(out_bf16, ST_LAYOUT)
        offs_om = off_m0 + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, ST_LAYOUT))
        mask_om = offs_om < M
        gl.amd.gfx1250.buffer_store(
            out_st, y_base,
            offs_om[:, None] * stride_y_m + offs_on[None, :] * stride_y_n,
            mask=mask_om[:, None] & mask_on[None, :],
        )
        if (not TAIL_FIRST_EPI) and FOLD_TAIL > 0:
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


def launch_halfk_lowreg(
    x, xs, w, ws, route_fold, *, is_w13: bool,
    fold_tail: int = 32, bn: int = 256, bk: int = 256, nw: int = 4,
    xcd: int = 16, l2_pf: int = 0, warp_mode: int = 0,
    prefetch_gamma: bool = True, sched_bar: int = 0, reg_prefetch_h1: bool = False,
    cast_u16_gather: bool = False, fuse_w_tdm: bool = False, early_refill: bool = False,
    tail_first_epi: bool = False, skip_fw_bar: bool = False, x_scale_res: bool = False,
    in_loop_pf: int = 0, split_m128: bool = False, contig_gather: bool = True,
    b2b_wmma: int = 0, waves_per_eu: int = 0, do_reduce: bool = True, return_ck: bool = False,
):
    rd, gi, si, n_tiles = route_fold
    if split_m128:
        assert rd.block_m == 128, f"split_m128 requires rd.block_m==128, got {rd.block_m}"
        bm = 64
        fold_tail = 64
    else:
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
        can_u16_main = cast_u16_gather and (num_tokens < 65535) and (bm >= 16 * nw)
        can_u16_tail = cast_u16_gather and (num_tokens < 65535) and (fold_tail >= 16 * nw)
        g_bw = 16 if (can_u16_main or gi.dtype == torch.uint16) else 32
        gt_bw = 16 if (can_u16_tail or (gi.dtype == torch.uint16 and fold_tail >= 16 * nw)) else 32
    else:
        y = torch.empty((1, M, N), dtype=torch.bfloat16, device=x.device)
        ys = None
        gammas, gi_arg = rd.gate_scal, None
        can_u16_main, can_u16_tail = False, False
        g_bw, gt_bw = 0, 0

    grid_m = n_tiles
    grid_n = triton.cdiv(N, bn)
    lays = get_true_sk2_layouts(bm, fold_tail, bn, bk, nw, is_w13, g_bw, warp_mode)
    if is_w13 and fold_tail > 0:
        lays = dict(lays)
        lays["GATHER_IDX_TAIL_LAYOUT"] = gl.SliceLayout(
            0,
            gl.BlockedLayout(
                size_per_thread=[1, 256 // gt_bw],
                threads_per_warp=[32, 1],
                warps_per_cta=[1, nw],
                order=[0, 1],
            ),
        )
    else:
        lays = dict(lays)
        lays["GATHER_IDX_TAIL_LAYOUT"] = lays["GATHER_IDX_LAYOUT"]

    lays["X_SCALES_LOAD_LAYOUT"] = gl.BlockedLayout([1, bk // 32], [32, 1], [nw, 1], [1, 0])
    upcast = (M * max(y.stride(1), K // 2) > (1 << 30)) or (w.numel() > (1 << 30))
    nki = K // bk
    xs_kt_pow2 = triton.next_power_of_2(nki)
    if l2_pf > 0 and 2 + l2_pf >= nki:
        l2_pf = max(0, nki - 3)
    extra = {"waves_per_eu": waves_per_eu} if waves_per_eu > 0 else {}

    if is_w13 and contig_gather:
        avail_elems = (gi.untyped_storage().nbytes() // gi.element_size()) - gi.storage_offset()
        use_contig_gather = (gi.stride(0) == 1) and (avail_elems >= (M + bm + fold_tail))
    else:
        use_contig_gather = False

    ck = _moe_gemm_a4w4_halfk_lowreg[(grid_m * grid_n,)](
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
        XCD_SWIZZLE=xcd, UPCAST_INDICES=upcast, L2_PF=l2_pf,
        PREFETCH_GAMMA=prefetch_gamma, SCHED_BAR=int(sched_bar),
        REG_PREFETCH_H1=reg_prefetch_h1,
        CAST_U16_GATHER=can_u16_main,
        CAST_U16_TAIL=can_u16_tail,
        FUSE_W_TDM=(fuse_w_tdm and nw == 4),
        EARLY_REFILL=early_refill,
        TAIL_FIRST_EPI=tail_first_epi,
        SKIP_FW_BAR=skip_fw_bar,
        X_SCALE_RES=(x_scale_res and is_w13),
        XS_KT_POW2=xs_kt_pow2,
        IN_LOOP_PF=in_loop_pf,
        SPLIT_M128=split_m128,
        CONTIG_GATHER=use_contig_gather,
        **lays,
        YMxScale=ys, stride_y_mx_m=(ys.stride(0) if ys is not None else 0),
        stride_y_mx_n=(ys.stride(1) if ys is not None else 0),
        HAS_MX_OUT=is_w13,
        B2B_WMMA=int(b2b_wmma),
        num_warps=nw,
        **extra,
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
