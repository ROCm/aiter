"""3-WG/CU Zero-Spill W13 XG=4 Kernel for MI455X gfx1250 (BM=128, BN=256, BK=256, NW=4, ZERO tail folding!).

Implements big_C (#0213) + big_C (#0210 CONTIG_GATHER):
  - Keeps LDS = 108,544 B <= 109,226 B (fits 3 WGs/CU!).
  - Splits BM=128 into 4 x 32-row groups (acc0..acc3 = 256 VGPRs), loads W_half (32 VGPRs) ONCE
    per K=128 half, and streams ONE 32-row X group (16 VGPRs) at a time -> ~320 live VGPRs <= 336
    (unlocks waves_per_eu=3 -> 3 WGs/CU with ZERO VGPR spills!).
  - Single branch OUTSIDE the K-loop: short tiles (M - off_m0 <= 64) skip x_hi/xs_hi TDM gathers,
    skip acc2/acc3 WMMAs, and skip acc2/acc3 epilogue stores completely!
  - Contiguous unmasked GatherIndx loads (auto-checked against storage size, falls back to % M if unpadded).
  - 4-way fused W/WS TDM across 4 warps + early refill after last X group load (before last WMMA).
"""
from __future__ import annotations

import functools
import torch
import triton
import triton.experimental.gluon.language as gl
from triton.experimental import gluon

from aiter.ops.triton._triton_kernels.common.pid_preprocessing import pid_grid, remap_xcd
from aiter.ops.triton._triton_kernels.moe.activations import _situ
from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

from .kernels import (
    _fp4_wmma_m,
    _kimi_roundup_fp4,
    unshuffle_weights_gfx1250,
    unswizzle_scales_gfx1250,
)


@functools.lru_cache(maxsize=None)
def get_xg4_layouts(gather_idx_bitwidth: int):
    wmma_m = _fp4_wmma_m()  # 32
    warp_bases = [[0, 1], [0, 2]]  # 4 warps on N (BN=256 -> 64 cols/warp)
    WMMA_LAYOUT = gl.amd.AMDWMMALayout(
        version=3, transposed=True, warp_bases=warp_bases, reg_bases=[], instr_shape=[wmma_m, 16, 128]
    )
    WMMA_LAYOUT_PACKED = gl.amd.AMDWMMALayout(
        version=3, transposed=True, warp_bases=warp_bases, reg_bases=[], instr_shape=[wmma_m, 16, 64]
    )
    DOT_LAYOUT_X = gl.DotOperandLayout(operand_index=0, parent=WMMA_LAYOUT_PACKED, k_width=16)
    DOT_LAYOUT_W = gl.DotOperandLayout(operand_index=1, parent=WMMA_LAYOUT_PACKED, k_width=16)
    XG_XS_LAYOUT = gl.amd.gfx1250.get_wmma_scale_layout(DOT_LAYOUT_X, [32, 4])
    DOT_LAYOUT_W_SCALES_HALF = gl.amd.gfx1250.get_wmma_scale_layout(DOT_LAYOUT_W, [256, 4])

    GATHER_IDX_LAYOUT = gl.SliceLayout(
        0,
        gl.BlockedLayout(
            size_per_thread=[1, 256 // gather_idx_bitwidth],
            threads_per_warp=[32, 1],
            warps_per_cta=[1, 4],
            order=[0, 1],
        ),
    )
    SHARED_LAYOUT_X64 = gl.PaddedSharedLayout.with_identity_for(
        interval_padding_pairs=[[128, 16]],
        shape=[64, 128],
        order=[1, 0],
    )
    SWZ = gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[1, 0])
    return dict(
        WMMA_LAYOUT=WMMA_LAYOUT,
        DOT_LAYOUT_X=DOT_LAYOUT_X,
        DOT_LAYOUT_W=DOT_LAYOUT_W,
        XG_XS_LAYOUT=XG_XS_LAYOUT,
        DOT_LAYOUT_W_SCALES_HALF=DOT_LAYOUT_W_SCALES_HALF,
        GATHER_IDX_LAYOUT=GATHER_IDX_LAYOUT,
        SHARED_LAYOUT_X64=SHARED_LAYOUT_X64,
        SHARED_LAYOUT_W=SWZ,
        SHARED_LAYOUT_X_SCALES=SWZ,
        SHARED_LAYOUT_W_SCALES=SWZ,
    )


@gluon.jit
def _load_xg(x_slot, xs_slot, GRP: gl.constexpr, HALF: gl.constexpr, DOT_X: gl.constexpr, XG_XS: gl.constexpr):
    x = x_slot.slice(GRP * 32, 32, 0).slice(HALF * 64, 64, 1).load(layout=DOT_X)
    xs = xs_slot.slice(GRP * 32, 32, 0).slice(HALF * 4, 4, 1).load(layout=XG_XS)
    return x, xs


@gluon.jit
def _load_wh(w_slot, ws_slot, DOT_W: gl.constexpr, DOT_WS: gl.constexpr):
    w = unshuffle_weights_gfx1250(w_slot, 256, 64).permute((1, 0)).load(layout=DOT_W)
    ws = unswizzle_scales_gfx1250(ws_slot, 256, 4, 32, 4).load(layout=DOT_WS)
    return w, ws


@gluon.jit
def _issue_w4(w_desc, ws_desc, offs_wn, offs_wns, w_buf, ws_buf, slot_idx):
    gl.amd.gfx1250.tdm.async_load_fused([
        (gl.amd.gfx1250.tdm.update_tensor_descriptor(w_desc, add_offsets=[offs_wn, 0], clamp_bounds=True), w_buf.index(slot_idx * 2), 1),
        (gl.amd.gfx1250.tdm.update_tensor_descriptor(ws_desc, add_offsets=[offs_wns, 0], clamp_bounds=True), ws_buf.index(slot_idx * 2), 2),
        (gl.amd.gfx1250.tdm.update_tensor_descriptor(w_desc, add_offsets=[offs_wn, 1024], clamp_bounds=True), w_buf.index(slot_idx * 2 + 1), 4),
        (gl.amd.gfx1250.tdm.update_tensor_descriptor(ws_desc, add_offsets=[offs_wns, 128], clamp_bounds=True), ws_buf.index(slot_idx * 2 + 1), 8),
    ])


@gluon.jit
def _store_epi32(acc, row0, start_m, M, yN, pid_n, Y, stride_y_m, stride_y_n, YMxScale, stride_y_mx_m, stride_y_mx_n, ST_LAYOUT: gl.constexpr, index_type: gl.constexpr):
    out = gl.convert_layout(_situ(acc, 4.0, 25.0), ST_LAYOUT)
    packed, bs_e8m0 = _kimi_roundup_fp4(out, 32, 128, True)
    offs_n_p = pid_n * 64 + gl.arange(0, 64)
    offs_n_s = pid_n * 4 + gl.arange(0, 4)
    offs_m_p = row0 + gl.arange(0, 32)
    gl.store(
        Y + (start_m + offs_m_p).to(index_type)[:, None] * stride_y_m + offs_n_p[None, :] * stride_y_n,
        packed, mask=(offs_m_p[:, None] < M) & (offs_n_p[None, :] < yN // 2),
    )
    offs_m_s = row0 + gl.arange(0, 32)
    gl.store(
        YMxScale + (start_m + offs_m_s).to(index_type)[:, None] * stride_y_mx_m + offs_n_s[None, :] * stride_y_mx_n,
        bs_e8m0, mask=(offs_m_s[:, None] < M) & (offs_n_s[None, :] < (yN // 32)),
    )


_xg4_repr = make_kernel_repr(
    "_moe_gemm_a4w4_w13_xg4",
    ["XCD_SWIZZLE", "CAST_U16_GATHER", "CONTIG_GATHER", "SCHED_XG", "EARLY_REFILL", "SHORT_FAST", "L2_PF", "PIPE_XG", "B2B_WMMA"],
)


@gluon.jit(repr=_xg4_repr)
def _moe_gemm_a4w4_w13_xg4(
    Y, stride_y_m, stride_y_n,
    X, stride_x_m, stride_x_k,
    XMxScale, stride_x_mx_m, stride_x_mx_k,
    W, stride_w_e, stride_w_k, stride_w_n,
    WMxScale, stride_w_mx_e, stride_w_mx_k, stride_w_mx_n,
    YMxScale, stride_y_mx_m, stride_y_mx_n,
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
    XCD_SWIZZLE: gl.constexpr,
    UPCAST_INDICES: gl.constexpr,
    CAST_U16_GATHER: gl.constexpr,
    CONTIG_GATHER: gl.constexpr,
    SCHED_XG: gl.constexpr,
    EARLY_REFILL: gl.constexpr,
    SHORT_FAST: gl.constexpr,
    L2_PF: gl.constexpr,
    PIPE_XG: gl.constexpr,
    WMMA_LAYOUT: gl.constexpr,
    DOT_LAYOUT_X: gl.constexpr,
    DOT_LAYOUT_W: gl.constexpr,
    XG_XS_LAYOUT: gl.constexpr,
    DOT_LAYOUT_W_SCALES_HALF: gl.constexpr,
    GATHER_IDX_LAYOUT: gl.constexpr,
    SHARED_LAYOUT_X64: gl.constexpr,
    SHARED_LAYOUT_W: gl.constexpr,
    SHARED_LAYOUT_X_SCALES: gl.constexpr,
    SHARED_LAYOUT_W_SCALES: gl.constexpr,
    B2B_WMMA: gl.constexpr = 0,
):
    if B2B_WMMA:
        gl.inline_asm_elementwise(
            "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 2, 1), 1; v_mov_b32 $0, 0;",
            constraints="=v", args=[], dtype=gl.int32, is_pure=False, pack=1,
        )
    gl.static_assert(K % 256 == 0)
    num_k_iter: gl.constexpr = K // 256
    yN: gl.constexpr = N // 2
    index_type: gl.constexpr = gl.int64 if UPCAST_INDICES else gl.int32
    ST_LAYOUT: gl.constexpr = gl.BlockedLayout(size_per_thread=[1, 32], threads_per_warp=[8, 4], warps_per_cta=[4, 1], order=[1, 0])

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

    off_lo = 128 * block_id
    off_hi = off_lo + 64
    has_hi = M > off_hi

    # Contiguous unmasked GatherIndx loads (issued back-to-back before first use!)
    GatherIndx += start_m
    offs_lo = off_lo + gl.arange(0, 64, layout=GATHER_IDX_LAYOUT)
    mask_lo = offs_lo < M
    offs_hi = off_hi + gl.arange(0, 64, layout=GATHER_IDX_LAYOUT)
    mask_hi = (offs_hi < M) & has_hi

    if CONTIG_GATHER:
        raw_lo_ld = gl.load(GatherIndx + offs_lo)
        raw_hi_ld = gl.load(GatherIndx + offs_hi)
    else:
        raw_lo_ld = gl.load(GatherIndx + (offs_lo % M))
        raw_hi_ld = gl.load(GatherIndx + (offs_hi % M))

    raw_lo = raw_lo_ld // 16
    raw_hi = raw_hi_ld // 16
    if CAST_U16_GATHER:
        idx_lo = gl.where(mask_lo, raw_lo.to(gl.uint16), num_tokens.to(gl.uint16))
        idx_hi = gl.where(mask_hi, raw_hi.to(gl.uint16), num_tokens.to(gl.uint16))
    else:
        if GatherIndx.dtype.element_ty == gl.uint16:
            idx_lo = gl.where(mask_lo, raw_lo, num_tokens.to(gl.uint16))
            idx_hi = gl.where(mask_hi, raw_hi, num_tokens.to(gl.uint16))
        else:
            idx_lo = gl.where(mask_lo, raw_lo, num_tokens)
            idx_hi = gl.where(mask_hi, raw_hi, num_tokens)

    W += expt_id.to(index_type) * stride_w_e
    WMxScale += expt_id.to(index_type) * stride_w_mx_e
    offs_wn = pid_n * 16
    offs_wns = pid_n * 8

    x_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=X, shape=(num_tokens, K // 2), strides=(stride_x_m, stride_x_k),
        block_shape=(64, 128), layout=SHARED_LAYOUT_X64,
    )
    xs_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=XMxScale, shape=(num_tokens, K // 32), strides=(stride_x_mx_m, stride_x_mx_k),
        block_shape=(64, 8), layout=SHARED_LAYOUT_X_SCALES,
    )
    w_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=W, shape=(N // 16, (K // 2) * 16), strides=(stride_w_n, stride_w_k),
        block_shape=(16, 1024), layout=SHARED_LAYOUT_W,
    )
    ws_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=WMxScale, shape=(N // 32, (K // 32) * 32), strides=(stride_w_mx_n, stride_w_mx_k),
        block_shape=(8, 128), layout=SHARED_LAYOUT_W_SCALES,
    )

    # Exact 108,544 B LDS <= 109,226 B -> 3 WGs/CU!
    x_lo_buf = gl.allocate_shared_memory(x_desc.dtype, shape=[2, 64, 128], layout=SHARED_LAYOUT_X64)
    xs_lo_buf = gl.allocate_shared_memory(xs_desc.dtype, shape=[2, 64, 8], layout=SHARED_LAYOUT_X_SCALES)
    x_hi_buf = gl.allocate_shared_memory(x_desc.dtype, shape=[2, 64, 128], layout=SHARED_LAYOUT_X64)
    xs_hi_buf = gl.allocate_shared_memory(xs_desc.dtype, shape=[2, 64, 8], layout=SHARED_LAYOUT_X_SCALES)
    w_buf = gl.allocate_shared_memory(w_desc.dtype, shape=[4, 16, 1024], layout=SHARED_LAYOUT_W)
    ws_buf = gl.allocate_shared_memory(ws_desc.dtype, shape=[4, 8, 128], layout=SHARED_LAYOUT_W_SCALES)

    if (not SHORT_FAST) or has_hi:
        # === FULL 128-ROW TILE PATH (4 x 32-row groups: acc0..acc3, ZERO branches inside K-loop!) ===
        T_FULL: gl.constexpr = 5  # x_lo + xs_lo + x_hi + xs_hi + w_fused
        acc0 = gl.zeros((32, 256), dtype=gl.float32, layout=WMMA_LAYOUT)
        acc1 = gl.zeros((32, 256), dtype=gl.float32, layout=WMMA_LAYOUT)
        acc2 = gl.zeros((32, 256), dtype=gl.float32, layout=WMMA_LAYOUT)
        acc3 = gl.zeros((32, 256), dtype=gl.float32, layout=WMMA_LAYOUT)

        for s_p in gl.static_range(2):
            gl.amd.gfx1250.tdm.async_gather(x_desc, idx_lo, x_lo_buf.index(s_p))
            gl.amd.gfx1250.tdm.async_gather(xs_desc, idx_lo, xs_lo_buf.index(s_p))
            gl.amd.gfx1250.tdm.async_gather(x_desc, idx_hi, x_hi_buf.index(s_p))
            gl.amd.gfx1250.tdm.async_gather(xs_desc, idx_hi, xs_hi_buf.index(s_p))
            _issue_w4(w_desc, ws_desc, offs_wn, offs_wns, w_buf, ws_buf, s_p)
            x_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(x_desc, add_offsets=[0, 128], clamp_bounds=False)
            xs_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xs_desc, add_offsets=[0, 8], clamp_bounds=False)
            w_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(w_desc, add_offsets=[0, 2048], clamp_bounds=False)
            ws_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(ws_desc, add_offsets=[0, 256], clamp_bounds=False)

        if L2_PF > 0:
            for pf_j in gl.static_range(L2_PF):
                gl.amd.gfx1250.tdm.prefetch(w_desc, [offs_wn, pf_j * 2048])

        for k_it in range(num_k_iter):
            rs = k_it % 2
            has_next = k_it < (num_k_iter - 2)
            # Wait for current tile (leaving 1 tile in flight when k_it < num_k_iter - 1)
            if k_it < (num_k_iter - 1):
                gl.amd.gfx1250.tdm.async_wait(T_FULL)
            else:
                gl.amd.gfx1250.tdm.async_wait(0)

            if PIPE_XG >= 1:
                # Software-pipelined 2-slot (xa, xb) X-group ping-pong: hides ds_load(x_{g+1}) behind wmma(x_g)!
                # sched_barrier() after each wmma keeps <= 2 x_groups live -> ~328 VGPRs <= 336 (3 WGs/CU, 0 spills)!
                # --- Half 0 (K=0..127) ---
                w0, ws0 = _load_wh(w_buf.index(rs * 2), ws_buf.index(rs * 2), DOT_LAYOUT_W, DOT_LAYOUT_W_SCALES_HALF)
                xa, xsa = _load_xg(x_lo_buf.index(rs), xs_lo_buf.index(rs), 0, 0, DOT_LAYOUT_X, XG_XS_LAYOUT)
                if SCHED_XG >= 1:
                    gl.amd.hint.sched_barrier()
                xb, xsb = _load_xg(x_lo_buf.index(rs), xs_lo_buf.index(rs), 1, 0, DOT_LAYOUT_X, XG_XS_LAYOUT)
                acc0 = gl.amd.gfx1250.wmma_scaled(xa, xsa, "e2m1", w0, ws0, "e2m1", acc0)
                if SCHED_XG >= 1:
                    gl.amd.hint.sched_barrier()
                xa, xsa = _load_xg(x_hi_buf.index(rs), xs_hi_buf.index(rs), 0, 0, DOT_LAYOUT_X, XG_XS_LAYOUT)
                acc1 = gl.amd.gfx1250.wmma_scaled(xb, xsb, "e2m1", w0, ws0, "e2m1", acc1)
                if SCHED_XG >= 1:
                    gl.amd.hint.sched_barrier()
                xb, xsb = _load_xg(x_hi_buf.index(rs), xs_hi_buf.index(rs), 1, 0, DOT_LAYOUT_X, XG_XS_LAYOUT)
                acc2 = gl.amd.gfx1250.wmma_scaled(xa, xsa, "e2m1", w0, ws0, "e2m1", acc2)
                if SCHED_XG >= 1:
                    gl.amd.hint.sched_barrier()
                if PIPE_XG >= 2:
                    xa, xsa = _load_xg(x_lo_buf.index(rs), xs_lo_buf.index(rs), 0, 1, DOT_LAYOUT_X, XG_XS_LAYOUT)
                acc3 = gl.amd.gfx1250.wmma_scaled(xb, xsb, "e2m1", w0, ws0, "e2m1", acc3)
                if SCHED_XG >= 1:
                    gl.amd.hint.sched_barrier()

                # --- Half 1 (K=128..255) ---
                w1, ws1 = _load_wh(w_buf.index(rs * 2 + 1), ws_buf.index(rs * 2 + 1), DOT_LAYOUT_W, DOT_LAYOUT_W_SCALES_HALF)
                if PIPE_XG == 1:
                    xa, xsa = _load_xg(x_lo_buf.index(rs), xs_lo_buf.index(rs), 0, 1, DOT_LAYOUT_X, XG_XS_LAYOUT)
                if SCHED_XG >= 1:
                    gl.amd.hint.sched_barrier()
                xb, xsb = _load_xg(x_lo_buf.index(rs), xs_lo_buf.index(rs), 1, 1, DOT_LAYOUT_X, XG_XS_LAYOUT)
                acc0 = gl.amd.gfx1250.wmma_scaled(xa, xsa, "e2m1", w1, ws1, "e2m1", acc0)
                if SCHED_XG >= 1:
                    gl.amd.hint.sched_barrier()
                xa, xsa = _load_xg(x_hi_buf.index(rs), xs_hi_buf.index(rs), 0, 1, DOT_LAYOUT_X, XG_XS_LAYOUT)
                acc1 = gl.amd.gfx1250.wmma_scaled(xb, xsb, "e2m1", w1, ws1, "e2m1", acc1)
                if SCHED_XG >= 1:
                    gl.amd.hint.sched_barrier()
                xb, xsb = _load_xg(x_hi_buf.index(rs), xs_hi_buf.index(rs), 1, 1, DOT_LAYOUT_X, XG_XS_LAYOUT)
                acc2 = gl.amd.gfx1250.wmma_scaled(xa, xsa, "e2m1", w1, ws1, "e2m1", acc2)
                if EARLY_REFILL:
                    if has_next:
                        gl.barrier()
                        gl.amd.gfx1250.tdm.async_gather(x_desc, idx_lo, x_lo_buf.index(rs))
                        gl.amd.gfx1250.tdm.async_gather(xs_desc, idx_lo, xs_lo_buf.index(rs))
                        gl.amd.gfx1250.tdm.async_gather(x_desc, idx_hi, x_hi_buf.index(rs))
                        gl.amd.gfx1250.tdm.async_gather(xs_desc, idx_hi, xs_hi_buf.index(rs))
                        _issue_w4(w_desc, ws_desc, offs_wn, offs_wns, w_buf, ws_buf, rs)
                        x_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(x_desc, add_offsets=[0, 128], clamp_bounds=False)
                        xs_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xs_desc, add_offsets=[0, 8], clamp_bounds=False)
                        w_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(w_desc, add_offsets=[0, 2048], clamp_bounds=False)
                        ws_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(ws_desc, add_offsets=[0, 256], clamp_bounds=False)
                acc3 = gl.amd.gfx1250.wmma_scaled(xb, xsb, "e2m1", w1, ws1, "e2m1", acc3)
                if not EARLY_REFILL:
                    if has_next:
                        gl.barrier()
                        gl.amd.gfx1250.tdm.async_gather(x_desc, idx_lo, x_lo_buf.index(rs))
                        gl.amd.gfx1250.tdm.async_gather(xs_desc, idx_lo, xs_lo_buf.index(rs))
                        gl.amd.gfx1250.tdm.async_gather(x_desc, idx_hi, x_hi_buf.index(rs))
                        gl.amd.gfx1250.tdm.async_gather(xs_desc, idx_hi, xs_hi_buf.index(rs))
                        _issue_w4(w_desc, ws_desc, offs_wn, offs_wns, w_buf, ws_buf, rs)
                        x_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(x_desc, add_offsets=[0, 128], clamp_bounds=False)
                        xs_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xs_desc, add_offsets=[0, 8], clamp_bounds=False)
                        w_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(w_desc, add_offsets=[0, 2048], clamp_bounds=False)
                        ws_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(ws_desc, add_offsets=[0, 256], clamp_bounds=False)
            else:
                # --- Half 0 (K=0..127): load W0 ONCE, stream ONE 32-row X group at a time! ---
                w0, ws0 = _load_wh(w_buf.index(rs * 2), ws_buf.index(rs * 2), DOT_LAYOUT_W, DOT_LAYOUT_W_SCALES_HALF)
                if SCHED_XG >= 1:
                    gl.amd.hint.sched_barrier()
                x_g, xs_g = _load_xg(x_lo_buf.index(rs), xs_lo_buf.index(rs), 0, 0, DOT_LAYOUT_X, XG_XS_LAYOUT)
                acc0 = gl.amd.gfx1250.wmma_scaled(x_g, xs_g, "e2m1", w0, ws0, "e2m1", acc0)
                if SCHED_XG == 1:
                    gl.amd.hint.sched_barrier()
                x_g, xs_g = _load_xg(x_lo_buf.index(rs), xs_lo_buf.index(rs), 1, 0, DOT_LAYOUT_X, XG_XS_LAYOUT)
                acc1 = gl.amd.gfx1250.wmma_scaled(x_g, xs_g, "e2m1", w0, ws0, "e2m1", acc1)
                if SCHED_XG >= 1:
                    gl.amd.hint.sched_barrier()
                x_g, xs_g = _load_xg(x_hi_buf.index(rs), xs_hi_buf.index(rs), 0, 0, DOT_LAYOUT_X, XG_XS_LAYOUT)
                acc2 = gl.amd.gfx1250.wmma_scaled(x_g, xs_g, "e2m1", w0, ws0, "e2m1", acc2)
                if SCHED_XG == 1:
                    gl.amd.hint.sched_barrier()
                x_g, xs_g = _load_xg(x_hi_buf.index(rs), xs_hi_buf.index(rs), 1, 0, DOT_LAYOUT_X, XG_XS_LAYOUT)
                acc3 = gl.amd.gfx1250.wmma_scaled(x_g, xs_g, "e2m1", w0, ws0, "e2m1", acc3)
                if SCHED_XG >= 1:
                    gl.amd.hint.sched_barrier()

                # --- Half 1 (K=128..255): load W1 ONCE, stream ONE 32-row X group at a time! ---
                w1, ws1 = _load_wh(w_buf.index(rs * 2 + 1), ws_buf.index(rs * 2 + 1), DOT_LAYOUT_W, DOT_LAYOUT_W_SCALES_HALF)
                if SCHED_XG >= 1:
                    gl.amd.hint.sched_barrier()
                x_g, xs_g = _load_xg(x_lo_buf.index(rs), xs_lo_buf.index(rs), 0, 1, DOT_LAYOUT_X, XG_XS_LAYOUT)
                acc0 = gl.amd.gfx1250.wmma_scaled(x_g, xs_g, "e2m1", w1, ws1, "e2m1", acc0)
                if SCHED_XG == 1:
                    gl.amd.hint.sched_barrier()
                x_g, xs_g = _load_xg(x_lo_buf.index(rs), xs_lo_buf.index(rs), 1, 1, DOT_LAYOUT_X, XG_XS_LAYOUT)
                acc1 = gl.amd.gfx1250.wmma_scaled(x_g, xs_g, "e2m1", w1, ws1, "e2m1", acc1)
                if SCHED_XG >= 1:
                    gl.amd.hint.sched_barrier()
                x_g, xs_g = _load_xg(x_hi_buf.index(rs), xs_hi_buf.index(rs), 0, 1, DOT_LAYOUT_X, XG_XS_LAYOUT)
                acc2 = gl.amd.gfx1250.wmma_scaled(x_g, xs_g, "e2m1", w1, ws1, "e2m1", acc2)
                if SCHED_XG == 1:
                    gl.amd.hint.sched_barrier()
                x_g, xs_g = _load_xg(x_hi_buf.index(rs), xs_hi_buf.index(rs), 1, 1, DOT_LAYOUT_X, XG_XS_LAYOUT)
                if EARLY_REFILL:
                    if has_next:
                        gl.barrier()
                        gl.amd.gfx1250.tdm.async_gather(x_desc, idx_lo, x_lo_buf.index(rs))
                        gl.amd.gfx1250.tdm.async_gather(xs_desc, idx_lo, xs_lo_buf.index(rs))
                        gl.amd.gfx1250.tdm.async_gather(x_desc, idx_hi, x_hi_buf.index(rs))
                        gl.amd.gfx1250.tdm.async_gather(xs_desc, idx_hi, xs_hi_buf.index(rs))
                        _issue_w4(w_desc, ws_desc, offs_wn, offs_wns, w_buf, ws_buf, rs)
                        x_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(x_desc, add_offsets=[0, 128], clamp_bounds=False)
                        xs_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xs_desc, add_offsets=[0, 8], clamp_bounds=False)
                        w_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(w_desc, add_offsets=[0, 2048], clamp_bounds=False)
                        ws_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(ws_desc, add_offsets=[0, 256], clamp_bounds=False)
                acc3 = gl.amd.gfx1250.wmma_scaled(x_g, xs_g, "e2m1", w1, ws1, "e2m1", acc3)
                if not EARLY_REFILL:
                    if has_next:
                        gl.barrier()
                        gl.amd.gfx1250.tdm.async_gather(x_desc, idx_lo, x_lo_buf.index(rs))
                        gl.amd.gfx1250.tdm.async_gather(xs_desc, idx_lo, xs_lo_buf.index(rs))
                        gl.amd.gfx1250.tdm.async_gather(x_desc, idx_hi, x_hi_buf.index(rs))
                        gl.amd.gfx1250.tdm.async_gather(xs_desc, idx_hi, xs_hi_buf.index(rs))
                        _issue_w4(w_desc, ws_desc, offs_wn, offs_wns, w_buf, ws_buf, rs)
                        x_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(x_desc, add_offsets=[0, 128], clamp_bounds=False)
                        xs_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xs_desc, add_offsets=[0, 8], clamp_bounds=False)
                        w_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(w_desc, add_offsets=[0, 2048], clamp_bounds=False)
                        ws_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(ws_desc, add_offsets=[0, 256], clamp_bounds=False)

        # Sequential 32-row epilogues (kills 64 VGPRs after each store -> ~296 peak VGPRs!)
        _store_epi32(acc3, off_lo + 96, start_m, M, yN, pid_n, Y, stride_y_m, stride_y_n, YMxScale, stride_y_mx_m, stride_y_mx_n, ST_LAYOUT, index_type)
        _store_epi32(acc2, off_lo + 64, start_m, M, yN, pid_n, Y, stride_y_m, stride_y_n, YMxScale, stride_y_mx_m, stride_y_mx_n, ST_LAYOUT, index_type)
        _store_epi32(acc1, off_lo + 32, start_m, M, yN, pid_n, Y, stride_y_m, stride_y_n, YMxScale, stride_y_mx_m, stride_y_mx_n, ST_LAYOUT, index_type)
        _store_epi32(acc0, off_lo + 0,  start_m, M, yN, pid_n, Y, stride_y_m, stride_y_n, YMxScale, stride_y_mx_m, stride_y_mx_n, ST_LAYOUT, index_type)
    else:
        # === SHORT TILE FAST PATH (<= 64 rows: ZERO x_hi/xs_hi TDM, 2x fewer WMMAs, 2x fewer stores!) ===
        T_SHORT: gl.constexpr = 3  # x_lo + xs_lo + w_fused
        acc0 = gl.zeros((32, 256), dtype=gl.float32, layout=WMMA_LAYOUT)
        acc1 = gl.zeros((32, 256), dtype=gl.float32, layout=WMMA_LAYOUT)

        for s_p in gl.static_range(2):
            gl.amd.gfx1250.tdm.async_gather(x_desc, idx_lo, x_lo_buf.index(s_p))
            gl.amd.gfx1250.tdm.async_gather(xs_desc, idx_lo, xs_lo_buf.index(s_p))
            _issue_w4(w_desc, ws_desc, offs_wn, offs_wns, w_buf, ws_buf, s_p)
            x_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(x_desc, add_offsets=[0, 128], clamp_bounds=False)
            xs_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xs_desc, add_offsets=[0, 8], clamp_bounds=False)
            w_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(w_desc, add_offsets=[0, 2048], clamp_bounds=False)
            ws_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(ws_desc, add_offsets=[0, 256], clamp_bounds=False)

        if L2_PF > 0:
            for pf_j in gl.static_range(L2_PF):
                gl.amd.gfx1250.tdm.prefetch(w_desc, [offs_wn, pf_j * 2048])

        for k_it in range(num_k_iter):
            rs = k_it % 2
            has_next = k_it < (num_k_iter - 2)
            if k_it < (num_k_iter - 1):
                gl.amd.gfx1250.tdm.async_wait(T_SHORT)
            else:
                gl.amd.gfx1250.tdm.async_wait(0)

            w0, ws0 = _load_wh(w_buf.index(rs * 2), ws_buf.index(rs * 2), DOT_LAYOUT_W, DOT_LAYOUT_W_SCALES_HALF)
            x_g, xs_g = _load_xg(x_lo_buf.index(rs), xs_lo_buf.index(rs), 0, 0, DOT_LAYOUT_X, XG_XS_LAYOUT)
            acc0 = gl.amd.gfx1250.wmma_scaled(x_g, xs_g, "e2m1", w0, ws0, "e2m1", acc0)
            x_g, xs_g = _load_xg(x_lo_buf.index(rs), xs_lo_buf.index(rs), 1, 0, DOT_LAYOUT_X, XG_XS_LAYOUT)
            acc1 = gl.amd.gfx1250.wmma_scaled(x_g, xs_g, "e2m1", w0, ws0, "e2m1", acc1)

            w1, ws1 = _load_wh(w_buf.index(rs * 2 + 1), ws_buf.index(rs * 2 + 1), DOT_LAYOUT_W, DOT_LAYOUT_W_SCALES_HALF)
            x_g, xs_g = _load_xg(x_lo_buf.index(rs), xs_lo_buf.index(rs), 0, 1, DOT_LAYOUT_X, XG_XS_LAYOUT)
            acc0 = gl.amd.gfx1250.wmma_scaled(x_g, xs_g, "e2m1", w1, ws1, "e2m1", acc0)
            x_g, xs_g = _load_xg(x_lo_buf.index(rs), xs_lo_buf.index(rs), 1, 1, DOT_LAYOUT_X, XG_XS_LAYOUT)
            if EARLY_REFILL:
                if has_next:
                    gl.barrier()
                    gl.amd.gfx1250.tdm.async_gather(x_desc, idx_lo, x_lo_buf.index(rs))
                    gl.amd.gfx1250.tdm.async_gather(xs_desc, idx_lo, xs_lo_buf.index(rs))
                    _issue_w4(w_desc, ws_desc, offs_wn, offs_wns, w_buf, ws_buf, rs)
                    x_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(x_desc, add_offsets=[0, 128], clamp_bounds=False)
                    xs_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xs_desc, add_offsets=[0, 8], clamp_bounds=False)
                    w_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(w_desc, add_offsets=[0, 2048], clamp_bounds=False)
                    ws_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(ws_desc, add_offsets=[0, 256], clamp_bounds=False)
            acc1 = gl.amd.gfx1250.wmma_scaled(x_g, xs_g, "e2m1", w1, ws1, "e2m1", acc1)
            if not EARLY_REFILL:
                if has_next:
                    gl.barrier()
                    gl.amd.gfx1250.tdm.async_gather(x_desc, idx_lo, x_lo_buf.index(rs))
                    gl.amd.gfx1250.tdm.async_gather(xs_desc, idx_lo, xs_lo_buf.index(rs))
                    _issue_w4(w_desc, ws_desc, offs_wn, offs_wns, w_buf, ws_buf, rs)
                    x_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(x_desc, add_offsets=[0, 128], clamp_bounds=False)
                    xs_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xs_desc, add_offsets=[0, 8], clamp_bounds=False)
                    w_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(w_desc, add_offsets=[0, 2048], clamp_bounds=False)
                    ws_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(ws_desc, add_offsets=[0, 256], clamp_bounds=False)

        _store_epi32(acc1, off_lo + 32, start_m, M, yN, pid_n, Y, stride_y_m, stride_y_n, YMxScale, stride_y_mx_m, stride_y_mx_n, ST_LAYOUT, index_type)
        _store_epi32(acc0, off_lo + 0,  start_m, M, yN, pid_n, Y, stride_y_m, stride_y_n, YMxScale, stride_y_mx_m, stride_y_mx_n, ST_LAYOUT, index_type)


def launch_w13_xg4(
    x, xs, w, ws, route_fold, *,
    xcd: int = 8, cast_u16_gather: bool = True, contig_gather: bool = True,
    sched_xg: int = 1, early_refill: bool = True, short_fast: bool = True,
    l2_pf: int = 0, pipe_xg: int = 0, b2b_wmma: int = 0, waves_per_eu: int = 3, return_ck: bool = False,
):
    rd, gi, si, n_tiles = route_fold
    assert rd.block_m == 128, f"launch_w13_xg4 requires rd.block_m==128, got {rd.block_m}"
    ed = rd.expt_data
    num_tokens = x.shape[0]
    M = gi.shape[0]
    K = x.shape[1] * 2
    N = w.shape[-1] * 16
    y = torch.empty((1, M, N // 4), dtype=torch.uint8, device=x.device)
    ys = torch.empty((M, N // 64), dtype=torch.uint8, device=x.device)

    can_u16 = cast_u16_gather and (num_tokens < 65535)
    g_bw = 16 if (can_u16 or gi.dtype == torch.uint16) else 32
    lays = get_xg4_layouts(g_bw)
    upcast = (M * max(y.stride(1), K // 2) > (1 << 30)) or (w.numel() > (1 << 30))
    if contig_gather:
        avail_elems = (gi.untyped_storage().nbytes() // gi.element_size()) - gi.storage_offset()
        use_cg = (gi.stride(0) == 1) and (avail_elems >= (M + 128))
    else:
        use_cg = False
    grid_n = triton.cdiv(N, 256)
    extra = {"waves_per_eu": waves_per_eu} if waves_per_eu > 0 else {}

    ck = _moe_gemm_a4w4_w13_xg4[(n_tiles * grid_n,)](
        y, y.stride(1), y.stride(2),
        x, x.stride(0), x.stride(1),
        xs, xs.stride(0), xs.stride(1),
        w, w.stride(0), w.stride(1), w.stride(2),
        ws, ws.stride(0), ws.stride(1), ws.stride(2),
        ys, ys.stride(0), ys.stride(1),
        num_tokens, N, K,
        gi, ed.hist, ed.token_offs_raw, ed.token_offs_pad[-1], ed.block_pid_map,
        n_tiles, grid_n,
        XCD_SWIZZLE=xcd, UPCAST_INDICES=upcast,
        CAST_U16_GATHER=can_u16, CONTIG_GATHER=use_cg,
        SCHED_XG=int(sched_xg), EARLY_REFILL=early_refill, SHORT_FAST=short_fast, L2_PF=int(l2_pf),
        PIPE_XG=int(pipe_xg),
        B2B_WMMA=int(b2b_wmma),
        **lays,
        num_warps=4,
        **extra,
    )
    if return_ck:
        return y.squeeze(0), ys, ck
    return y.squeeze(0), ys
