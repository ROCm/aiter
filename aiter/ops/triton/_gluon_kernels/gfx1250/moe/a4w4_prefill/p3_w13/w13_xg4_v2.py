"""Phase 3 Wave 5 — ATT-Driven W13 A4W4 Kernels (NW=4, BM=128, BN=256, BK=256, 100% Bitwise Exact Kimi-K3.1).

Directly attacks the 3 ATT-proven stall killers in `xg4_locked` (54.6% of total runtime in dispatch_46):
  - WAIT_DSCNT (24.1%): Full `xa/xb` (+ `w0/w1` at 2 WGs/CU) software-pipelined LDS->VGPR double-buffering
                        in BOTH FULL (128-row) and SHORT (<=64-row) paths!
  - BARRIER    (21.2%): `xg4_nb3` uses FlyDSL's 3-buffer ring (`L=159.0K <= 160K`, 2 WGs/CU) with ONLY 1 barrier
                        per K-step (eliminating 100% of the second `gl.barrier()` = 83K stall cycles!) and full
                        2-tile TDM overlap!
  - WAIT_MEM   ( 9.3%): (a) Overlaps `W(0)` TDM prologue + `acc` zero-init ahead of `GatherIndx` wait (hiding 37K
                            L201 `s_wait_loadcnt` stalls!),
                        (b) Persistent `NT` N-tiles/WG (`NT=2, 3, 6`) loads `ExptData/Hist/Offs/GatherIndx` ONCE,
                            keeps 229 KB of gathered `X` 100% L2-hot on the XCD, uses `.cs` L2-bypass stores on
                            `Y`/`YMxScale`, AND in `xg4_nb2_persist` (`L=122K <= 160K`) overlaps N-tile `j+1`'s
                            `k=0, 1` TDM prologue completely behind N-tile `j`'s entire epilogue!
"""
from __future__ import annotations

import torch
import triton
import triton.experimental.gluon.language as gl
from triton.experimental import gluon

from aiter.ops.triton._triton_kernels.common.pid_preprocessing import pid_grid, remap_xcd
from aiter.ops.triton._triton_kernels.moe.activations import _situ
from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

from ..kernels import _kimi_roundup_fp4
from ..kernels_w13_xg4 import get_xg4_layouts, _load_xg, _load_wh


@gluon.jit
def _issue_w4_k(w_desc, ws_desc, offs_wn, offs_wns, k_step, w_buf, ws_buf, slot_idx):
    k_w = k_step * 2048
    k_ws = k_step * 256
    gl.amd.gfx1250.tdm.async_load_fused([
        (gl.amd.gfx1250.tdm.update_tensor_descriptor(w_desc, add_offsets=[offs_wn, k_w], clamp_bounds=True), w_buf.index(slot_idx * 2), 1),
        (gl.amd.gfx1250.tdm.update_tensor_descriptor(ws_desc, add_offsets=[offs_wns, k_ws], clamp_bounds=True), ws_buf.index(slot_idx * 2), 2),
        (gl.amd.gfx1250.tdm.update_tensor_descriptor(w_desc, add_offsets=[offs_wn, k_w + 1024], clamp_bounds=True), w_buf.index(slot_idx * 2 + 1), 4),
        (gl.amd.gfx1250.tdm.update_tensor_descriptor(ws_desc, add_offsets=[offs_wns, k_ws + 128], clamp_bounds=True), ws_buf.index(slot_idx * 2 + 1), 8),
    ])


@gluon.jit
def _issue_x_full_k(x_desc, xs_desc, idx_lo, idx_hi, k_step, x_lo_buf, xs_lo_buf, x_hi_buf, xs_hi_buf, slot_idx):
    xd = gl.amd.gfx1250.tdm.update_tensor_descriptor(x_desc, add_offsets=[0, k_step * 128], clamp_bounds=False)
    xsd = gl.amd.gfx1250.tdm.update_tensor_descriptor(xs_desc, add_offsets=[0, k_step * 8], clamp_bounds=False)
    gl.amd.gfx1250.tdm.async_gather(xd, idx_lo, x_lo_buf.index(slot_idx))
    gl.amd.gfx1250.tdm.async_gather(xsd, idx_lo, xs_lo_buf.index(slot_idx))
    gl.amd.gfx1250.tdm.async_gather(xd, idx_hi, x_hi_buf.index(slot_idx))
    gl.amd.gfx1250.tdm.async_gather(xsd, idx_hi, xs_hi_buf.index(slot_idx))


@gluon.jit
def _issue_x_short_k(x_desc, xs_desc, idx_lo, k_step, x_lo_buf, xs_lo_buf, slot_idx):
    xd = gl.amd.gfx1250.tdm.update_tensor_descriptor(x_desc, add_offsets=[0, k_step * 128], clamp_bounds=False)
    xsd = gl.amd.gfx1250.tdm.update_tensor_descriptor(xs_desc, add_offsets=[0, k_step * 8], clamp_bounds=False)
    gl.amd.gfx1250.tdm.async_gather(xd, idx_lo, x_lo_buf.index(slot_idx))
    gl.amd.gfx1250.tdm.async_gather(xsd, idx_lo, xs_lo_buf.index(slot_idx))


@gluon.jit
def _store_epi32_v2(
    acc, row0, start_m, M, yN, pid_n,
    Y, stride_y_m, stride_y_n, YMxScale, stride_y_mx_m, stride_y_mx_n,
    ST_LAYOUT: gl.constexpr, STORE_CACHE: gl.constexpr, index_type: gl.constexpr,
):
    out = gl.convert_layout(_situ(acc, 4.0, 25.0), ST_LAYOUT)
    packed, bs_e8m0 = _kimi_roundup_fp4(out, 32, 128, True)
    offs_n_p = pid_n * 64 + gl.arange(0, 64)
    offs_n_s = pid_n * 4 + gl.arange(0, 4)
    offs_m_p = row0 + gl.arange(0, 32)
    gl.store(
        Y + (start_m + offs_m_p).to(index_type)[:, None] * stride_y_m + offs_n_p[None, :] * stride_y_n,
        packed,
        mask=(offs_m_p[:, None] < M) & (offs_n_p[None, :] < yN // 2),
        cache_modifier=STORE_CACHE,
    )
    offs_m_s = row0 + gl.arange(0, 32)
    gl.store(
        YMxScale + (start_m + offs_m_s).to(index_type)[:, None] * stride_y_mx_m + offs_n_s[None, :] * stride_y_mx_n,
        bs_e8m0,
        mask=(offs_m_s[:, None] < M) & (offs_n_s[None, :] < (yN // 32)),
        cache_modifier=STORE_CACHE,
    )


@gluon.jit
def _compute_full_pipe_xw(
    rs, x_lo_buf, xs_lo_buf, x_hi_buf, xs_hi_buf, w_buf, ws_buf,
    acc0, acc1, acc2, acc3,
    DOT_LAYOUT_X: gl.constexpr, DOT_LAYOUT_W: gl.constexpr,
    XG_XS_LAYOUT: gl.constexpr, DOT_LAYOUT_W_SCALES_HALF: gl.constexpr,
):
    """Full xa/xb + w0/w1 double-buffered K=256 step (2 WGs/CU, V~392 <= 512, 9/10 ds_loads hidden!)."""
    w0, ws0 = _load_wh(w_buf.index(rs * 2), ws_buf.index(rs * 2), DOT_LAYOUT_W, DOT_LAYOUT_W_SCALES_HALF)
    xa, xsa = _load_xg(x_lo_buf.index(rs), xs_lo_buf.index(rs), 0, 0, DOT_LAYOUT_X, XG_XS_LAYOUT)
    gl.amd.hint.sched_barrier()
    xb, xsb = _load_xg(x_lo_buf.index(rs), xs_lo_buf.index(rs), 1, 0, DOT_LAYOUT_X, XG_XS_LAYOUT)
    acc0 = gl.amd.gfx1250.wmma_scaled(xa, xsa, "e2m1", w0, ws0, "e2m1", acc0)
    gl.amd.hint.sched_barrier()
    xa, xsa = _load_xg(x_hi_buf.index(rs), xs_hi_buf.index(rs), 0, 0, DOT_LAYOUT_X, XG_XS_LAYOUT)
    acc1 = gl.amd.gfx1250.wmma_scaled(xb, xsb, "e2m1", w0, ws0, "e2m1", acc1)
    gl.amd.hint.sched_barrier()
    xb, xsb = _load_xg(x_hi_buf.index(rs), xs_hi_buf.index(rs), 1, 0, DOT_LAYOUT_X, XG_XS_LAYOUT)
    acc2 = gl.amd.gfx1250.wmma_scaled(xa, xsa, "e2m1", w0, ws0, "e2m1", acc2)
    gl.amd.hint.sched_barrier()
    # Hide w1 + ws1 + xa(0,1) ds_loads behind acc3(half 0) WMMA!
    w1, ws1 = _load_wh(w_buf.index(rs * 2 + 1), ws_buf.index(rs * 2 + 1), DOT_LAYOUT_W, DOT_LAYOUT_W_SCALES_HALF)
    xa, xsa = _load_xg(x_lo_buf.index(rs), xs_lo_buf.index(rs), 0, 1, DOT_LAYOUT_X, XG_XS_LAYOUT)
    acc3 = gl.amd.gfx1250.wmma_scaled(xb, xsb, "e2m1", w0, ws0, "e2m1", acc3)
    gl.amd.hint.sched_barrier()

    xb, xsb = _load_xg(x_lo_buf.index(rs), xs_lo_buf.index(rs), 1, 1, DOT_LAYOUT_X, XG_XS_LAYOUT)
    acc0 = gl.amd.gfx1250.wmma_scaled(xa, xsa, "e2m1", w1, ws1, "e2m1", acc0)
    gl.amd.hint.sched_barrier()
    xa, xsa = _load_xg(x_hi_buf.index(rs), xs_hi_buf.index(rs), 0, 1, DOT_LAYOUT_X, XG_XS_LAYOUT)
    acc1 = gl.amd.gfx1250.wmma_scaled(xb, xsb, "e2m1", w1, ws1, "e2m1", acc1)
    gl.amd.hint.sched_barrier()
    xb, xsb = _load_xg(x_hi_buf.index(rs), xs_hi_buf.index(rs), 1, 1, DOT_LAYOUT_X, XG_XS_LAYOUT)
    acc2 = gl.amd.gfx1250.wmma_scaled(xa, xsa, "e2m1", w1, ws1, "e2m1", acc2)
    gl.amd.hint.sched_barrier()
    acc3 = gl.amd.gfx1250.wmma_scaled(xb, xsb, "e2m1", w1, ws1, "e2m1", acc3)
    gl.amd.hint.sched_barrier()
    return acc0, acc1, acc2, acc3


@gluon.jit
def _compute_short_pipe_xw(
    rs, x_lo_buf, xs_lo_buf, w_buf, ws_buf,
    acc0, acc1,
    DOT_LAYOUT_X: gl.constexpr, DOT_LAYOUT_W: gl.constexpr,
    XG_XS_LAYOUT: gl.constexpr, DOT_LAYOUT_W_SCALES_HALF: gl.constexpr,
):
    w0, ws0 = _load_wh(w_buf.index(rs * 2), ws_buf.index(rs * 2), DOT_LAYOUT_W, DOT_LAYOUT_W_SCALES_HALF)
    xa, xsa = _load_xg(x_lo_buf.index(rs), xs_lo_buf.index(rs), 0, 0, DOT_LAYOUT_X, XG_XS_LAYOUT)
    gl.amd.hint.sched_barrier()
    xb, xsb = _load_xg(x_lo_buf.index(rs), xs_lo_buf.index(rs), 1, 0, DOT_LAYOUT_X, XG_XS_LAYOUT)
    acc0 = gl.amd.gfx1250.wmma_scaled(xa, xsa, "e2m1", w0, ws0, "e2m1", acc0)
    gl.amd.hint.sched_barrier()
    w1, ws1 = _load_wh(w_buf.index(rs * 2 + 1), ws_buf.index(rs * 2 + 1), DOT_LAYOUT_W, DOT_LAYOUT_W_SCALES_HALF)
    xa, xsa = _load_xg(x_lo_buf.index(rs), xs_lo_buf.index(rs), 0, 1, DOT_LAYOUT_X, XG_XS_LAYOUT)
    acc1 = gl.amd.gfx1250.wmma_scaled(xb, xsb, "e2m1", w0, ws0, "e2m1", acc1)
    gl.amd.hint.sched_barrier()
    xb, xsb = _load_xg(x_lo_buf.index(rs), xs_lo_buf.index(rs), 1, 1, DOT_LAYOUT_X, XG_XS_LAYOUT)
    acc0 = gl.amd.gfx1250.wmma_scaled(xa, xsa, "e2m1", w1, ws1, "e2m1", acc0)
    gl.amd.hint.sched_barrier()
    acc1 = gl.amd.gfx1250.wmma_scaled(xb, xsb, "e2m1", w1, ws1, "e2m1", acc1)
    gl.amd.hint.sched_barrier()
    return acc0, acc1


@gluon.jit
def _nb3_body_after_w0(
    has_hi, pid_n, off_lo, start_m, M, yN,
    x_desc, xs_desc, w_desc, ws_desc, idx_lo, idx_hi,
    x_lo_buf, xs_lo_buf, x_hi_buf, xs_hi_buf, w_buf, ws_buf,
    Y, stride_y_m, stride_y_n, YMxScale, stride_y_mx_m, stride_y_mx_n,
    num_k_iter: gl.constexpr, L2_PF: gl.constexpr, STORE_CACHE: gl.constexpr,
    index_type: gl.constexpr, WMMA_LAYOUT: gl.constexpr, ST_LAYOUT: gl.constexpr,
    DOT_LAYOUT_X: gl.constexpr, DOT_LAYOUT_W: gl.constexpr,
    XG_XS_LAYOUT: gl.constexpr, DOT_LAYOUT_W_SCALES_HALF: gl.constexpr,
):
    offs_wn = pid_n * 16
    offs_wns = pid_n * 8
    if has_hi:
        T_FULL: gl.constexpr = 5
        _issue_x_full_k(x_desc, xs_desc, idx_lo, idx_hi, 0, x_lo_buf, xs_lo_buf, x_hi_buf, xs_hi_buf, 0)
        _issue_w4_k(w_desc, ws_desc, offs_wn, offs_wns, 1, w_buf, ws_buf, 1)
        _issue_x_full_k(x_desc, xs_desc, idx_lo, idx_hi, 1, x_lo_buf, xs_lo_buf, x_hi_buf, xs_hi_buf, 1)
        if L2_PF > 0:
            for pf_j in gl.static_range(L2_PF):
                gl.amd.gfx1250.tdm.prefetch(w_desc, [offs_wn, (2 + pf_j) * 2048])

        acc0 = gl.zeros((32, 256), dtype=gl.float32, layout=WMMA_LAYOUT)
        acc1 = gl.zeros((32, 256), dtype=gl.float32, layout=WMMA_LAYOUT)
        acc2 = gl.zeros((32, 256), dtype=gl.float32, layout=WMMA_LAYOUT)
        acc3 = gl.zeros((32, 256), dtype=gl.float32, layout=WMMA_LAYOUT)

        for k_it in range(num_k_iter):
            rs = k_it % 3
            ws = (k_it + 2) % 3
            # SINGLE BARRIER PER K-STEP! (tdm.async_wait emits s_wait_tensorcnt + s_barrier_signal/wait!)
            if k_it < (num_k_iter - 1):
                gl.amd.gfx1250.tdm.async_wait(T_FULL)
            else:
                gl.amd.gfx1250.tdm.async_wait(0)
            if k_it < (num_k_iter - 2):
                # Slot ws == (k_it - 1) % 3 (or 2 at k_it==0) is 100% free after the barrier above!
                _issue_w4_k(w_desc, ws_desc, offs_wn, offs_wns, k_it + 2, w_buf, ws_buf, ws)
                _issue_x_full_k(x_desc, xs_desc, idx_lo, idx_hi, k_it + 2, x_lo_buf, xs_lo_buf, x_hi_buf, xs_hi_buf, ws)
                gl.amd.hint.sched_barrier()

            acc0, acc1, acc2, acc3 = _compute_full_pipe_xw(
                rs, x_lo_buf, xs_lo_buf, x_hi_buf, xs_hi_buf, w_buf, ws_buf,
                acc0, acc1, acc2, acc3,
                DOT_LAYOUT_X, DOT_LAYOUT_W, XG_XS_LAYOUT, DOT_LAYOUT_W_SCALES_HALF,
            )

        _store_epi32_v2(acc3, off_lo + 96, start_m, M, yN, pid_n, Y, stride_y_m, stride_y_n, YMxScale, stride_y_mx_m, stride_y_mx_n, ST_LAYOUT, STORE_CACHE, index_type)
        _store_epi32_v2(acc2, off_lo + 64, start_m, M, yN, pid_n, Y, stride_y_m, stride_y_n, YMxScale, stride_y_mx_m, stride_y_mx_n, ST_LAYOUT, STORE_CACHE, index_type)
        _store_epi32_v2(acc1, off_lo + 32, start_m, M, yN, pid_n, Y, stride_y_m, stride_y_n, YMxScale, stride_y_mx_m, stride_y_mx_n, ST_LAYOUT, STORE_CACHE, index_type)
        _store_epi32_v2(acc0, off_lo + 0,  start_m, M, yN, pid_n, Y, stride_y_m, stride_y_n, YMxScale, stride_y_mx_m, stride_y_mx_n, ST_LAYOUT, STORE_CACHE, index_type)
    else:
        T_SHORT: gl.constexpr = 3
        _issue_x_short_k(x_desc, xs_desc, idx_lo, 0, x_lo_buf, xs_lo_buf, 0)
        _issue_w4_k(w_desc, ws_desc, offs_wn, offs_wns, 1, w_buf, ws_buf, 1)
        _issue_x_short_k(x_desc, xs_desc, idx_lo, 1, x_lo_buf, xs_lo_buf, 1)
        if L2_PF > 0:
            for pf_j in gl.static_range(L2_PF):
                gl.amd.gfx1250.tdm.prefetch(w_desc, [offs_wn, (2 + pf_j) * 2048])

        acc0 = gl.zeros((32, 256), dtype=gl.float32, layout=WMMA_LAYOUT)
        acc1 = gl.zeros((32, 256), dtype=gl.float32, layout=WMMA_LAYOUT)

        for k_it in range(num_k_iter):
            rs = k_it % 3
            ws = (k_it + 2) % 3
            if k_it < (num_k_iter - 1):
                gl.amd.gfx1250.tdm.async_wait(T_SHORT)
            else:
                gl.amd.gfx1250.tdm.async_wait(0)
            if k_it < (num_k_iter - 2):
                _issue_w4_k(w_desc, ws_desc, offs_wn, offs_wns, k_it + 2, w_buf, ws_buf, ws)
                _issue_x_short_k(x_desc, xs_desc, idx_lo, k_it + 2, x_lo_buf, xs_lo_buf, ws)
                gl.amd.hint.sched_barrier()

            acc0, acc1 = _compute_short_pipe_xw(
                rs, x_lo_buf, xs_lo_buf, w_buf, ws_buf,
                acc0, acc1,
                DOT_LAYOUT_X, DOT_LAYOUT_W, XG_XS_LAYOUT, DOT_LAYOUT_W_SCALES_HALF,
            )

        _store_epi32_v2(acc1, off_lo + 32, start_m, M, yN, pid_n, Y, stride_y_m, stride_y_n, YMxScale, stride_y_mx_m, stride_y_mx_n, ST_LAYOUT, STORE_CACHE, index_type)
        _store_epi32_v2(acc0, off_lo + 0,  start_m, M, yN, pid_n, Y, stride_y_m, stride_y_n, YMxScale, stride_y_mx_m, stride_y_mx_n, ST_LAYOUT, STORE_CACHE, index_type)


# ===========================================================================
# 1. `xg4_nb3` — FlyDSL 1-Barrier NB=3 Ring (L=159.0K <= 160K, 2 WGs/CU, V<=512)
# ===========================================================================
_xg4_nb3_repr = make_kernel_repr(
    "_moe_gemm_a4w4_w13_xg4_nb3",
    ["NT_UNROLL", "XCD_SWIZZLE", "N_OUTER", "L2_PF", "STORE_CACHE", "CAST_U16_GATHER", "CONTIG_GATHER"],
)


@gluon.jit(repr=_xg4_nb3_repr)
def _moe_gemm_a4w4_w13_xg4_nb3(
    Y, stride_y_m, stride_y_n,
    X, stride_x_m, stride_x_k,
    XMxScale, stride_x_mx_m, stride_x_mx_k,
    W, stride_w_e, stride_w_k, stride_w_n,
    WMxScale, stride_w_mx_e, stride_w_mx_k, stride_w_mx_n,
    YMxScale, stride_y_mx_m, stride_y_mx_n,
    num_tokens,
    N: gl.constexpr,
    K: gl.constexpr,
    GatherIndx, ExptHist, ExptOffs, ExptOffsSum, ExptData,
    grid_n_chunks,
    NT_UNROLL: gl.constexpr,     # 1, 2, or 3
    XCD_SWIZZLE: gl.constexpr,
    N_OUTER: gl.constexpr,
    L2_PF: gl.constexpr,
    STORE_CACHE: gl.constexpr,
    UPCAST_INDICES: gl.constexpr,
    CAST_U16_GATHER: gl.constexpr,
    CONTIG_GATHER: gl.constexpr,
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
):
    gl.static_assert(K % 256 == 0)
    num_k_iter: gl.constexpr = K // 256
    yN: gl.constexpr = N // 2
    index_type: gl.constexpr = gl.int64 if UPCAST_INDICES else gl.int32
    ST_LAYOUT: gl.constexpr = gl.BlockedLayout(size_per_thread=[1, 32], threads_per_warp=[8, 4], warps_per_cta=[4, 1], order=[1, 0])

    pid = gl.program_id(0)
    unpadded_m = gl.load(ExptOffsSum)
    total_actual = unpadded_m * grid_n_chunks
    if pid >= total_actual:
        return
    if XCD_SWIZZLE != 1:
        pid = remap_xcd(pid, total_actual, XCD_SWIZZLE)
    if N_OUTER == 1:
        pid_nc = pid // unpadded_m
        pid_m = pid % unpadded_m
    else:
        pid_m, pid_nc = pid_grid(pid, unpadded_m, grid_n_chunks, 1)

    expt_data = gl.load(ExptData + pid_m)
    expt_id = expt_data & 0x0000FFFF
    block_id = expt_data >> 16
    M = gl.load(ExptHist + expt_id)
    start_m = gl.load(ExptOffs + expt_id)

    off_lo = 128 * block_id
    off_hi = off_lo + 64
    has_hi = M > off_hi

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

    W += expt_id.to(index_type) * stride_w_e
    WMxScale += expt_id.to(index_type) * stride_w_mx_e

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

    n0 = pid_nc * NT_UNROLL

    # --- N-tile 0: allocate 159 KB ring -> issue W(n0, 0) ahead of GatherIndx wait -> body + epilogue ---
    x_lo_buf0 = gl.allocate_shared_memory(x_desc.dtype, shape=[3, 64, 128], layout=SHARED_LAYOUT_X64)
    xs_lo_buf0 = gl.allocate_shared_memory(xs_desc.dtype, shape=[3, 64, 8], layout=SHARED_LAYOUT_X_SCALES)
    x_hi_buf0 = gl.allocate_shared_memory(x_desc.dtype, shape=[3, 64, 128], layout=SHARED_LAYOUT_X64)
    xs_hi_buf0 = gl.allocate_shared_memory(xs_desc.dtype, shape=[3, 64, 8], layout=SHARED_LAYOUT_X_SCALES)
    w_buf0 = gl.allocate_shared_memory(w_desc.dtype, shape=[6, 16, 1024], layout=SHARED_LAYOUT_W)
    ws_buf0 = gl.allocate_shared_memory(ws_desc.dtype, shape=[6, 8, 128], layout=SHARED_LAYOUT_W_SCALES)

    _issue_w4_k(w_desc, ws_desc, n0 * 16, n0 * 8, 0, w_buf0, ws_buf0, 0)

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

    _nb3_body_after_w0(
        has_hi, n0, off_lo, start_m, M, yN,
        x_desc, xs_desc, w_desc, ws_desc, idx_lo, idx_hi,
        x_lo_buf0, xs_lo_buf0, x_hi_buf0, xs_hi_buf0, w_buf0, ws_buf0,
        Y, stride_y_m, stride_y_n, YMxScale, stride_y_mx_m, stride_y_mx_n,
        num_k_iter, L2_PF, STORE_CACHE, index_type, WMMA_LAYOUT, ST_LAYOUT,
        DOT_LAYOUT_X, DOT_LAYOUT_W, XG_XS_LAYOUT, DOT_LAYOUT_W_SCALES_HALF,
    )

    # --- Subsequent unrolled N-tiles (1..NT_UNROLL-1): fresh alloc aliases onto dead N-tile 0 LDS (stays 159.0 KB!) ---
    for nt_i in gl.static_range(1, NT_UNROLL):
        pid_n = n0 + nt_i
        x_lo_buf = gl.allocate_shared_memory(x_desc.dtype, shape=[3, 64, 128], layout=SHARED_LAYOUT_X64)
        xs_lo_buf = gl.allocate_shared_memory(xs_desc.dtype, shape=[3, 64, 8], layout=SHARED_LAYOUT_X_SCALES)
        x_hi_buf = gl.allocate_shared_memory(x_desc.dtype, shape=[3, 64, 128], layout=SHARED_LAYOUT_X64)
        xs_hi_buf = gl.allocate_shared_memory(xs_desc.dtype, shape=[3, 64, 8], layout=SHARED_LAYOUT_X_SCALES)
        w_buf = gl.allocate_shared_memory(w_desc.dtype, shape=[6, 16, 1024], layout=SHARED_LAYOUT_W)
        ws_buf = gl.allocate_shared_memory(ws_desc.dtype, shape=[6, 8, 128], layout=SHARED_LAYOUT_W_SCALES)
        _issue_w4_k(w_desc, ws_desc, pid_n * 16, pid_n * 8, 0, w_buf, ws_buf, 0)
        _nb3_body_after_w0(
            has_hi, pid_n, off_lo, start_m, M, yN,
            x_desc, xs_desc, w_desc, ws_desc, idx_lo, idx_hi,
            x_lo_buf, xs_lo_buf, x_hi_buf, xs_hi_buf, w_buf, ws_buf,
            Y, stride_y_m, stride_y_n, YMxScale, stride_y_mx_m, stride_y_mx_n,
            num_k_iter, L2_PF, STORE_CACHE, index_type, WMMA_LAYOUT, ST_LAYOUT,
            DOT_LAYOUT_X, DOT_LAYOUT_W, XG_XS_LAYOUT, DOT_LAYOUT_W_SCALES_HALF,
        )


# ===========================================================================
# 2. `xg4_nb2_persist` — Persistent-N (NT=2, 3, 6) with FULL Epilogue-Prologue Overlap!
#    NB=2 (106 KB) + 16 KB epilogue = 122 KB <= 160 KB -> 2 WGs/CU, V<=420 <= 512!
# ===========================================================================
_xg4_pers_repr = make_kernel_repr(
    "_moe_gemm_a4w4_w13_xg4_nb2_persist",
    ["N_TILES_PER_WG", "XCD_SWIZZLE", "N_OUTER", "L2_PF", "STORE_CACHE", "CAST_U16_GATHER", "CONTIG_GATHER"],
)


@gluon.jit(repr=_xg4_pers_repr)
def _moe_gemm_a4w4_w13_xg4_nb2_persist(
    Y, stride_y_m, stride_y_n,
    X, stride_x_m, stride_x_k,
    XMxScale, stride_x_mx_m, stride_x_mx_k,
    W, stride_w_e, stride_w_k, stride_w_n,
    WMxScale, stride_w_mx_e, stride_w_mx_k, stride_w_mx_n,
    YMxScale, stride_y_mx_m, stride_y_mx_n,
    num_tokens,
    N: gl.constexpr,
    K: gl.constexpr,
    GatherIndx, ExptHist, ExptOffs, ExptOffsSum, ExptData,
    grid_n_chunks,
    N_TILES_PER_WG: gl.constexpr,  # 2, 3, or 6
    XCD_SWIZZLE: gl.constexpr,
    N_OUTER: gl.constexpr,
    L2_PF: gl.constexpr,
    STORE_CACHE: gl.constexpr,
    UPCAST_INDICES: gl.constexpr,
    CAST_U16_GATHER: gl.constexpr,
    CONTIG_GATHER: gl.constexpr,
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
):
    gl.static_assert(K % 256 == 0)
    num_k_iter: gl.constexpr = K // 256
    yN: gl.constexpr = N // 2
    index_type: gl.constexpr = gl.int64 if UPCAST_INDICES else gl.int32
    ST_LAYOUT: gl.constexpr = gl.BlockedLayout(size_per_thread=[1, 32], threads_per_warp=[8, 4], warps_per_cta=[4, 1], order=[1, 0])

    pid = gl.program_id(0)
    unpadded_m = gl.load(ExptOffsSum)
    total_actual = unpadded_m * grid_n_chunks
    if pid >= total_actual:
        return
    if XCD_SWIZZLE != 1:
        pid = remap_xcd(pid, total_actual, XCD_SWIZZLE)
    if N_OUTER == 1:
        pid_nc = pid // unpadded_m
        pid_m = pid % unpadded_m
    else:
        pid_m, pid_nc = pid_grid(pid, unpadded_m, grid_n_chunks, 1)

    expt_data = gl.load(ExptData + pid_m)
    expt_id = expt_data & 0x0000FFFF
    block_id = expt_data >> 16
    M = gl.load(ExptHist + expt_id)
    start_m = gl.load(ExptOffs + expt_id)

    off_lo = 128 * block_id
    off_hi = off_lo + 64
    has_hi = M > off_hi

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

    W += expt_id.to(index_type) * stride_w_e
    WMxScale += expt_id.to(index_type) * stride_w_mx_e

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

    x_lo_buf = gl.allocate_shared_memory(x_desc.dtype, shape=[2, 64, 128], layout=SHARED_LAYOUT_X64)
    xs_lo_buf = gl.allocate_shared_memory(xs_desc.dtype, shape=[2, 64, 8], layout=SHARED_LAYOUT_X_SCALES)
    x_hi_buf = gl.allocate_shared_memory(x_desc.dtype, shape=[2, 64, 128], layout=SHARED_LAYOUT_X64)
    xs_hi_buf = gl.allocate_shared_memory(xs_desc.dtype, shape=[2, 64, 8], layout=SHARED_LAYOUT_X_SCALES)
    w_buf = gl.allocate_shared_memory(w_desc.dtype, shape=[4, 16, 1024], layout=SHARED_LAYOUT_W)
    ws_buf = gl.allocate_shared_memory(ws_desc.dtype, shape=[4, 8, 128], layout=SHARED_LAYOUT_W_SCALES)

    n0 = pid_nc * N_TILES_PER_WG
    _issue_w4_k(w_desc, ws_desc, n0 * 16, n0 * 8, 0, w_buf, ws_buf, 0)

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

    if has_hi:
        T_FULL: gl.constexpr = 5
        _issue_x_full_k(x_desc, xs_desc, idx_lo, idx_hi, 0, x_lo_buf, xs_lo_buf, x_hi_buf, xs_hi_buf, 0)
        _issue_w4_k(w_desc, ws_desc, n0 * 16, n0 * 8, 1, w_buf, ws_buf, 1)
        _issue_x_full_k(x_desc, xs_desc, idx_lo, idx_hi, 1, x_lo_buf, xs_lo_buf, x_hi_buf, xs_hi_buf, 1)

        for nt_i in range(N_TILES_PER_WG):
            pid_n = n0 + nt_i
            offs_wn = pid_n * 16
            offs_wns = pid_n * 8
            has_next_n = (nt_i + 1) < N_TILES_PER_WG
            next_wn = (pid_n + 1) * 16
            next_wns = (pid_n + 1) * 8

            if L2_PF > 0:
                for pf_j in gl.static_range(L2_PF):
                    gl.amd.gfx1250.tdm.prefetch(w_desc, [offs_wn, (2 + pf_j) * 2048])

            acc0 = gl.zeros((32, 256), dtype=gl.float32, layout=WMMA_LAYOUT)
            acc1 = gl.zeros((32, 256), dtype=gl.float32, layout=WMMA_LAYOUT)
            acc2 = gl.zeros((32, 256), dtype=gl.float32, layout=WMMA_LAYOUT)
            acc3 = gl.zeros((32, 256), dtype=gl.float32, layout=WMMA_LAYOUT)

            for k_it in range(num_k_iter):
                rs = k_it % 2
                if (k_it < (num_k_iter - 1)) or has_next_n:
                    gl.amd.gfx1250.tdm.async_wait(T_FULL)
                else:
                    gl.amd.gfx1250.tdm.async_wait(0)

                w0, ws0 = _load_wh(w_buf.index(rs * 2), ws_buf.index(rs * 2), DOT_LAYOUT_W, DOT_LAYOUT_W_SCALES_HALF)
                xa, xsa = _load_xg(x_lo_buf.index(rs), xs_lo_buf.index(rs), 0, 0, DOT_LAYOUT_X, XG_XS_LAYOUT)
                gl.amd.hint.sched_barrier()
                xb, xsb = _load_xg(x_lo_buf.index(rs), xs_lo_buf.index(rs), 1, 0, DOT_LAYOUT_X, XG_XS_LAYOUT)
                acc0 = gl.amd.gfx1250.wmma_scaled(xa, xsa, "e2m1", w0, ws0, "e2m1", acc0)
                gl.amd.hint.sched_barrier()
                xa, xsa = _load_xg(x_hi_buf.index(rs), xs_hi_buf.index(rs), 0, 0, DOT_LAYOUT_X, XG_XS_LAYOUT)
                acc1 = gl.amd.gfx1250.wmma_scaled(xb, xsb, "e2m1", w0, ws0, "e2m1", acc1)
                gl.amd.hint.sched_barrier()
                xb, xsb = _load_xg(x_hi_buf.index(rs), xs_hi_buf.index(rs), 1, 0, DOT_LAYOUT_X, XG_XS_LAYOUT)
                acc2 = gl.amd.gfx1250.wmma_scaled(xa, xsa, "e2m1", w0, ws0, "e2m1", acc2)
                gl.amd.hint.sched_barrier()
                w1, ws1 = _load_wh(w_buf.index(rs * 2 + 1), ws_buf.index(rs * 2 + 1), DOT_LAYOUT_W, DOT_LAYOUT_W_SCALES_HALF)
                xa, xsa = _load_xg(x_lo_buf.index(rs), xs_lo_buf.index(rs), 0, 1, DOT_LAYOUT_X, XG_XS_LAYOUT)
                acc3 = gl.amd.gfx1250.wmma_scaled(xb, xsb, "e2m1", w0, ws0, "e2m1", acc3)
                gl.amd.hint.sched_barrier()

                xb, xsb = _load_xg(x_lo_buf.index(rs), xs_lo_buf.index(rs), 1, 1, DOT_LAYOUT_X, XG_XS_LAYOUT)
                acc0 = gl.amd.gfx1250.wmma_scaled(xa, xsa, "e2m1", w1, ws1, "e2m1", acc0)
                gl.amd.hint.sched_barrier()
                xa, xsa = _load_xg(x_hi_buf.index(rs), xs_hi_buf.index(rs), 0, 1, DOT_LAYOUT_X, XG_XS_LAYOUT)
                acc1 = gl.amd.gfx1250.wmma_scaled(xb, xsb, "e2m1", w1, ws1, "e2m1", acc1)
                gl.amd.hint.sched_barrier()
                xb, xsb = _load_xg(x_hi_buf.index(rs), xs_hi_buf.index(rs), 1, 1, DOT_LAYOUT_X, XG_XS_LAYOUT)
                acc2 = gl.amd.gfx1250.wmma_scaled(xa, xsa, "e2m1", w1, ws1, "e2m1", acc2)
                if k_it < (num_k_iter - 2):
                    gl.barrier()
                    _issue_w4_k(w_desc, ws_desc, offs_wn, offs_wns, k_it + 2, w_buf, ws_buf, rs)
                    _issue_x_full_k(x_desc, xs_desc, idx_lo, idx_hi, k_it + 2, x_lo_buf, xs_lo_buf, x_hi_buf, xs_hi_buf, rs)
                else:
                    if has_next_n:
                        gl.barrier()
                        nk = k_it - (num_k_iter - 2)
                        _issue_w4_k(w_desc, ws_desc, next_wn, next_wns, nk, w_buf, ws_buf, rs)
                        _issue_x_full_k(x_desc, xs_desc, idx_lo, idx_hi, nk, x_lo_buf, xs_lo_buf, x_hi_buf, xs_hi_buf, rs)
                acc3 = gl.amd.gfx1250.wmma_scaled(xb, xsb, "e2m1", w1, ws1, "e2m1", acc3)

            _store_epi32_v2(acc3, off_lo + 96, start_m, M, yN, pid_n, Y, stride_y_m, stride_y_n, YMxScale, stride_y_mx_m, stride_y_mx_n, ST_LAYOUT, STORE_CACHE, index_type)
            _store_epi32_v2(acc2, off_lo + 64, start_m, M, yN, pid_n, Y, stride_y_m, stride_y_n, YMxScale, stride_y_mx_m, stride_y_mx_n, ST_LAYOUT, STORE_CACHE, index_type)
            _store_epi32_v2(acc1, off_lo + 32, start_m, M, yN, pid_n, Y, stride_y_m, stride_y_n, YMxScale, stride_y_mx_m, stride_y_mx_n, ST_LAYOUT, STORE_CACHE, index_type)
            _store_epi32_v2(acc0, off_lo + 0,  start_m, M, yN, pid_n, Y, stride_y_m, stride_y_n, YMxScale, stride_y_mx_m, stride_y_mx_n, ST_LAYOUT, STORE_CACHE, index_type)
    else:
        T_SHORT: gl.constexpr = 3
        _issue_x_short_k(x_desc, xs_desc, idx_lo, 0, x_lo_buf, xs_lo_buf, 0)
        _issue_w4_k(w_desc, ws_desc, n0 * 16, n0 * 8, 1, w_buf, ws_buf, 1)
        _issue_x_short_k(x_desc, xs_desc, idx_lo, 1, x_lo_buf, xs_lo_buf, 1)

        for nt_i in range(N_TILES_PER_WG):
            pid_n = n0 + nt_i
            offs_wn = pid_n * 16
            offs_wns = pid_n * 8
            has_next_n = (nt_i + 1) < N_TILES_PER_WG
            next_wn = (pid_n + 1) * 16
            next_wns = (pid_n + 1) * 8

            if L2_PF > 0:
                for pf_j in gl.static_range(L2_PF):
                    gl.amd.gfx1250.tdm.prefetch(w_desc, [offs_wn, (2 + pf_j) * 2048])

            acc0 = gl.zeros((32, 256), dtype=gl.float32, layout=WMMA_LAYOUT)
            acc1 = gl.zeros((32, 256), dtype=gl.float32, layout=WMMA_LAYOUT)

            for k_it in range(num_k_iter):
                rs = k_it % 2
                if (k_it < (num_k_iter - 1)) or has_next_n:
                    gl.amd.gfx1250.tdm.async_wait(T_SHORT)
                else:
                    gl.amd.gfx1250.tdm.async_wait(0)

                w0, ws0 = _load_wh(w_buf.index(rs * 2), ws_buf.index(rs * 2), DOT_LAYOUT_W, DOT_LAYOUT_W_SCALES_HALF)
                xa, xsa = _load_xg(x_lo_buf.index(rs), xs_lo_buf.index(rs), 0, 0, DOT_LAYOUT_X, XG_XS_LAYOUT)
                gl.amd.hint.sched_barrier()
                xb, xsb = _load_xg(x_lo_buf.index(rs), xs_lo_buf.index(rs), 1, 0, DOT_LAYOUT_X, XG_XS_LAYOUT)
                acc0 = gl.amd.gfx1250.wmma_scaled(xa, xsa, "e2m1", w0, ws0, "e2m1", acc0)
                gl.amd.hint.sched_barrier()
                w1, ws1 = _load_wh(w_buf.index(rs * 2 + 1), ws_buf.index(rs * 2 + 1), DOT_LAYOUT_W, DOT_LAYOUT_W_SCALES_HALF)
                xa, xsa = _load_xg(x_lo_buf.index(rs), xs_lo_buf.index(rs), 0, 1, DOT_LAYOUT_X, XG_XS_LAYOUT)
                acc1 = gl.amd.gfx1250.wmma_scaled(xb, xsb, "e2m1", w0, ws0, "e2m1", acc1)
                gl.amd.hint.sched_barrier()
                xb, xsb = _load_xg(x_lo_buf.index(rs), xs_lo_buf.index(rs), 1, 1, DOT_LAYOUT_X, XG_XS_LAYOUT)
                acc0 = gl.amd.gfx1250.wmma_scaled(xa, xsa, "e2m1", w1, ws1, "e2m1", acc0)
                if k_it < (num_k_iter - 2):
                    gl.barrier()
                    _issue_w4_k(w_desc, ws_desc, offs_wn, offs_wns, k_it + 2, w_buf, ws_buf, rs)
                    _issue_x_short_k(x_desc, xs_desc, idx_lo, k_it + 2, x_lo_buf, xs_lo_buf, rs)
                else:
                    if has_next_n:
                        gl.barrier()
                        nk = k_it - (num_k_iter - 2)
                        _issue_w4_k(w_desc, ws_desc, next_wn, next_wns, nk, w_buf, ws_buf, rs)
                        _issue_x_short_k(x_desc, xs_desc, idx_lo, nk, x_lo_buf, xs_lo_buf, rs)
                acc1 = gl.amd.gfx1250.wmma_scaled(xb, xsb, "e2m1", w1, ws1, "e2m1", acc1)

            _store_epi32_v2(acc1, off_lo + 32, start_m, M, yN, pid_n, Y, stride_y_m, stride_y_n, YMxScale, stride_y_mx_m, stride_y_mx_n, ST_LAYOUT, STORE_CACHE, index_type)
            _store_epi32_v2(acc0, off_lo + 0,  start_m, M, yN, pid_n, Y, stride_y_m, stride_y_n, YMxScale, stride_y_mx_m, stride_y_mx_n, ST_LAYOUT, STORE_CACHE, index_type)


# ===========================================================================
# 3. `xg4_w3_opt` — 3 WGs/CU (L=106.0K <= 106.67K, V<=336) ATT-Fixed XG=4!
# ===========================================================================
@gluon.jit
def _w3_body_after_w0(
    has_hi, pid_n, off_lo, start_m, M, yN,
    x_desc, xs_desc, w_desc, ws_desc, idx_lo, idx_hi,
    x_lo_buf, xs_lo_buf, x_hi_buf, xs_hi_buf, w_buf, ws_buf,
    Y, stride_y_m, stride_y_n, YMxScale, stride_y_mx_m, stride_y_mx_n,
    num_k_iter: gl.constexpr, L2_PF: gl.constexpr, PIPE_XG: gl.constexpr,
    STORE_CACHE: gl.constexpr, index_type: gl.constexpr, WMMA_LAYOUT: gl.constexpr,
    ST_LAYOUT: gl.constexpr, DOT_LAYOUT_X: gl.constexpr, DOT_LAYOUT_W: gl.constexpr,
    XG_XS_LAYOUT: gl.constexpr, DOT_LAYOUT_W_SCALES_HALF: gl.constexpr,
):
    offs_wn = pid_n * 16
    offs_wns = pid_n * 8
    if has_hi:
        T_FULL: gl.constexpr = 5
        _issue_x_full_k(x_desc, xs_desc, idx_lo, idx_hi, 0, x_lo_buf, xs_lo_buf, x_hi_buf, xs_hi_buf, 0)
        _issue_w4_k(w_desc, ws_desc, offs_wn, offs_wns, 1, w_buf, ws_buf, 1)
        _issue_x_full_k(x_desc, xs_desc, idx_lo, idx_hi, 1, x_lo_buf, xs_lo_buf, x_hi_buf, xs_hi_buf, 1)
        if L2_PF > 0:
            for pf_j in gl.static_range(L2_PF):
                gl.amd.gfx1250.tdm.prefetch(w_desc, [offs_wn, (2 + pf_j) * 2048])

        acc0 = gl.zeros((32, 256), dtype=gl.float32, layout=WMMA_LAYOUT)
        acc1 = gl.zeros((32, 256), dtype=gl.float32, layout=WMMA_LAYOUT)
        acc2 = gl.zeros((32, 256), dtype=gl.float32, layout=WMMA_LAYOUT)
        acc3 = gl.zeros((32, 256), dtype=gl.float32, layout=WMMA_LAYOUT)

        for k_it in range(num_k_iter):
            rs = k_it % 2
            has_next = k_it < (num_k_iter - 2)
            if k_it < (num_k_iter - 1):
                gl.amd.gfx1250.tdm.async_wait(T_FULL)
            else:
                gl.amd.gfx1250.tdm.async_wait(0)

            w0, ws0 = _load_wh(w_buf.index(rs * 2), ws_buf.index(rs * 2), DOT_LAYOUT_W, DOT_LAYOUT_W_SCALES_HALF)
            xa, xsa = _load_xg(x_lo_buf.index(rs), xs_lo_buf.index(rs), 0, 0, DOT_LAYOUT_X, XG_XS_LAYOUT)
            gl.amd.hint.sched_barrier()
            xb, xsb = _load_xg(x_lo_buf.index(rs), xs_lo_buf.index(rs), 1, 0, DOT_LAYOUT_X, XG_XS_LAYOUT)
            acc0 = gl.amd.gfx1250.wmma_scaled(xa, xsa, "e2m1", w0, ws0, "e2m1", acc0)
            gl.amd.hint.sched_barrier()
            xa, xsa = _load_xg(x_hi_buf.index(rs), xs_hi_buf.index(rs), 0, 0, DOT_LAYOUT_X, XG_XS_LAYOUT)
            acc1 = gl.amd.gfx1250.wmma_scaled(xb, xsb, "e2m1", w0, ws0, "e2m1", acc1)
            gl.amd.hint.sched_barrier()
            xb, xsb = _load_xg(x_hi_buf.index(rs), xs_hi_buf.index(rs), 1, 0, DOT_LAYOUT_X, XG_XS_LAYOUT)
            acc2 = gl.amd.gfx1250.wmma_scaled(xa, xsa, "e2m1", w0, ws0, "e2m1", acc2)
            gl.amd.hint.sched_barrier()
            if PIPE_XG >= 2:
                xa, xsa = _load_xg(x_lo_buf.index(rs), xs_lo_buf.index(rs), 0, 1, DOT_LAYOUT_X, XG_XS_LAYOUT)
            acc3 = gl.amd.gfx1250.wmma_scaled(xb, xsb, "e2m1", w0, ws0, "e2m1", acc3)
            gl.amd.hint.sched_barrier()

            w1, ws1 = _load_wh(w_buf.index(rs * 2 + 1), ws_buf.index(rs * 2 + 1), DOT_LAYOUT_W, DOT_LAYOUT_W_SCALES_HALF)
            if PIPE_XG == 1:
                xa, xsa = _load_xg(x_lo_buf.index(rs), xs_lo_buf.index(rs), 0, 1, DOT_LAYOUT_X, XG_XS_LAYOUT)
            gl.amd.hint.sched_barrier()
            xb, xsb = _load_xg(x_lo_buf.index(rs), xs_lo_buf.index(rs), 1, 1, DOT_LAYOUT_X, XG_XS_LAYOUT)
            acc0 = gl.amd.gfx1250.wmma_scaled(xa, xsa, "e2m1", w1, ws1, "e2m1", acc0)
            gl.amd.hint.sched_barrier()
            xa, xsa = _load_xg(x_hi_buf.index(rs), xs_hi_buf.index(rs), 0, 1, DOT_LAYOUT_X, XG_XS_LAYOUT)
            acc1 = gl.amd.gfx1250.wmma_scaled(xb, xsb, "e2m1", w1, ws1, "e2m1", acc1)
            gl.amd.hint.sched_barrier()
            xb, xsb = _load_xg(x_hi_buf.index(rs), xs_hi_buf.index(rs), 1, 1, DOT_LAYOUT_X, XG_XS_LAYOUT)
            acc2 = gl.amd.gfx1250.wmma_scaled(xa, xsa, "e2m1", w1, ws1, "e2m1", acc2)
            if has_next:
                gl.barrier()
                _issue_w4_k(w_desc, ws_desc, offs_wn, offs_wns, k_it + 2, w_buf, ws_buf, rs)
                _issue_x_full_k(x_desc, xs_desc, idx_lo, idx_hi, k_it + 2, x_lo_buf, xs_lo_buf, x_hi_buf, xs_hi_buf, rs)
            acc3 = gl.amd.gfx1250.wmma_scaled(xb, xsb, "e2m1", w1, ws1, "e2m1", acc3)

        _store_epi32_v2(acc3, off_lo + 96, start_m, M, yN, pid_n, Y, stride_y_m, stride_y_n, YMxScale, stride_y_mx_m, stride_y_mx_n, ST_LAYOUT, STORE_CACHE, index_type)
        _store_epi32_v2(acc2, off_lo + 64, start_m, M, yN, pid_n, Y, stride_y_m, stride_y_n, YMxScale, stride_y_mx_m, stride_y_mx_n, ST_LAYOUT, STORE_CACHE, index_type)
        _store_epi32_v2(acc1, off_lo + 32, start_m, M, yN, pid_n, Y, stride_y_m, stride_y_n, YMxScale, stride_y_mx_m, stride_y_mx_n, ST_LAYOUT, STORE_CACHE, index_type)
        _store_epi32_v2(acc0, off_lo + 0,  start_m, M, yN, pid_n, Y, stride_y_m, stride_y_n, YMxScale, stride_y_mx_m, stride_y_mx_n, ST_LAYOUT, STORE_CACHE, index_type)
    else:
        T_SHORT: gl.constexpr = 3
        _issue_x_short_k(x_desc, xs_desc, idx_lo, 0, x_lo_buf, xs_lo_buf, 0)
        _issue_w4_k(w_desc, ws_desc, offs_wn, offs_wns, 1, w_buf, ws_buf, 1)
        _issue_x_short_k(x_desc, xs_desc, idx_lo, 1, x_lo_buf, xs_lo_buf, 1)
        if L2_PF > 0:
            for pf_j in gl.static_range(L2_PF):
                gl.amd.gfx1250.tdm.prefetch(w_desc, [offs_wn, (2 + pf_j) * 2048])

        acc0 = gl.zeros((32, 256), dtype=gl.float32, layout=WMMA_LAYOUT)
        acc1 = gl.zeros((32, 256), dtype=gl.float32, layout=WMMA_LAYOUT)

        for k_it in range(num_k_iter):
            rs = k_it % 2
            has_next = k_it < (num_k_iter - 2)
            if k_it < (num_k_iter - 1):
                gl.amd.gfx1250.tdm.async_wait(T_SHORT)
            else:
                gl.amd.gfx1250.tdm.async_wait(0)

            w0, ws0 = _load_wh(w_buf.index(rs * 2), ws_buf.index(rs * 2), DOT_LAYOUT_W, DOT_LAYOUT_W_SCALES_HALF)
            xa, xsa = _load_xg(x_lo_buf.index(rs), xs_lo_buf.index(rs), 0, 0, DOT_LAYOUT_X, XG_XS_LAYOUT)
            gl.amd.hint.sched_barrier()
            xb, xsb = _load_xg(x_lo_buf.index(rs), xs_lo_buf.index(rs), 1, 0, DOT_LAYOUT_X, XG_XS_LAYOUT)
            acc0 = gl.amd.gfx1250.wmma_scaled(xa, xsa, "e2m1", w0, ws0, "e2m1", acc0)
            gl.amd.hint.sched_barrier()
            w1, ws1 = _load_wh(w_buf.index(rs * 2 + 1), ws_buf.index(rs * 2 + 1), DOT_LAYOUT_W, DOT_LAYOUT_W_SCALES_HALF)
            xa, xsa = _load_xg(x_lo_buf.index(rs), xs_lo_buf.index(rs), 0, 1, DOT_LAYOUT_X, XG_XS_LAYOUT)
            acc1 = gl.amd.gfx1250.wmma_scaled(xb, xsb, "e2m1", w0, ws0, "e2m1", acc1)
            gl.amd.hint.sched_barrier()
            xb, xsb = _load_xg(x_lo_buf.index(rs), xs_lo_buf.index(rs), 1, 1, DOT_LAYOUT_X, XG_XS_LAYOUT)
            acc0 = gl.amd.gfx1250.wmma_scaled(xa, xsa, "e2m1", w1, ws1, "e2m1", acc0)
            if has_next:
                gl.barrier()
                _issue_w4_k(w_desc, ws_desc, offs_wn, offs_wns, k_it + 2, w_buf, ws_buf, rs)
                _issue_x_short_k(x_desc, xs_desc, idx_lo, k_it + 2, x_lo_buf, xs_lo_buf, rs)
            acc1 = gl.amd.gfx1250.wmma_scaled(xb, xsb, "e2m1", w1, ws1, "e2m1", acc1)

        _store_epi32_v2(acc1, off_lo + 32, start_m, M, yN, pid_n, Y, stride_y_m, stride_y_n, YMxScale, stride_y_mx_m, stride_y_mx_n, ST_LAYOUT, STORE_CACHE, index_type)
        _store_epi32_v2(acc0, off_lo + 0,  start_m, M, yN, pid_n, Y, stride_y_m, stride_y_n, YMxScale, stride_y_mx_m, stride_y_mx_n, ST_LAYOUT, STORE_CACHE, index_type)


_xg4_w3_repr = make_kernel_repr(
    "_moe_gemm_a4w4_w13_xg4_w3_opt",
    ["NT_UNROLL", "XCD_SWIZZLE", "L2_PF", "PIPE_XG", "STORE_CACHE", "CAST_U16_GATHER", "CONTIG_GATHER"],
)


@gluon.jit(repr=_xg4_w3_repr)
def _moe_gemm_a4w4_w13_xg4_w3_opt(
    Y, stride_y_m, stride_y_n,
    X, stride_x_m, stride_x_k,
    XMxScale, stride_x_mx_m, stride_x_mx_k,
    W, stride_w_e, stride_w_k, stride_w_n,
    WMxScale, stride_w_mx_e, stride_w_mx_k, stride_w_mx_n,
    YMxScale, stride_y_mx_m, stride_y_mx_n,
    num_tokens,
    N: gl.constexpr,
    K: gl.constexpr,
    GatherIndx, ExptHist, ExptOffs, ExptOffsSum, ExptData,
    grid_n_chunks,
    NT_UNROLL: gl.constexpr,   # 1 or 2 (unrolled allocs alias -> stays 106.0 KB <= 106.67 KB!)
    XCD_SWIZZLE: gl.constexpr,
    L2_PF: gl.constexpr,
    PIPE_XG: gl.constexpr,     # 1 or 2
    STORE_CACHE: gl.constexpr,
    UPCAST_INDICES: gl.constexpr,
    CAST_U16_GATHER: gl.constexpr,
    CONTIG_GATHER: gl.constexpr,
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
):
    gl.static_assert(K % 256 == 0)
    num_k_iter: gl.constexpr = K // 256
    yN: gl.constexpr = N // 2
    index_type: gl.constexpr = gl.int64 if UPCAST_INDICES else gl.int32
    ST_LAYOUT: gl.constexpr = gl.BlockedLayout(size_per_thread=[1, 32], threads_per_warp=[8, 4], warps_per_cta=[4, 1], order=[1, 0])

    pid = gl.program_id(0)
    unpadded_m = gl.load(ExptOffsSum)
    total_actual = unpadded_m * grid_n_chunks
    if pid >= total_actual:
        return
    if XCD_SWIZZLE != 1:
        pid = remap_xcd(pid, total_actual, XCD_SWIZZLE)
    pid_m, pid_nc = pid_grid(pid, unpadded_m, grid_n_chunks, 1)

    expt_data = gl.load(ExptData + pid_m)
    expt_id = expt_data & 0x0000FFFF
    block_id = expt_data >> 16
    M = gl.load(ExptHist + expt_id)
    start_m = gl.load(ExptOffs + expt_id)

    off_lo = 128 * block_id
    off_hi = off_lo + 64
    has_hi = M > off_hi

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

    W += expt_id.to(index_type) * stride_w_e
    WMxScale += expt_id.to(index_type) * stride_w_mx_e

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

    n0 = pid_nc * NT_UNROLL

    x_lo_buf0 = gl.allocate_shared_memory(x_desc.dtype, shape=[2, 64, 128], layout=SHARED_LAYOUT_X64)
    xs_lo_buf0 = gl.allocate_shared_memory(xs_desc.dtype, shape=[2, 64, 8], layout=SHARED_LAYOUT_X_SCALES)
    x_hi_buf0 = gl.allocate_shared_memory(x_desc.dtype, shape=[2, 64, 128], layout=SHARED_LAYOUT_X64)
    xs_hi_buf0 = gl.allocate_shared_memory(xs_desc.dtype, shape=[2, 64, 8], layout=SHARED_LAYOUT_X_SCALES)
    w_buf0 = gl.allocate_shared_memory(w_desc.dtype, shape=[4, 16, 1024], layout=SHARED_LAYOUT_W)
    ws_buf0 = gl.allocate_shared_memory(ws_desc.dtype, shape=[4, 8, 128], layout=SHARED_LAYOUT_W_SCALES)

    _issue_w4_k(w_desc, ws_desc, n0 * 16, n0 * 8, 0, w_buf0, ws_buf0, 0)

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

    _w3_body_after_w0(
        has_hi, n0, off_lo, start_m, M, yN,
        x_desc, xs_desc, w_desc, ws_desc, idx_lo, idx_hi,
        x_lo_buf0, xs_lo_buf0, x_hi_buf0, xs_hi_buf0, w_buf0, ws_buf0,
        Y, stride_y_m, stride_y_n, YMxScale, stride_y_mx_m, stride_y_mx_n,
        num_k_iter, L2_PF, PIPE_XG, STORE_CACHE, index_type, WMMA_LAYOUT, ST_LAYOUT,
        DOT_LAYOUT_X, DOT_LAYOUT_W, XG_XS_LAYOUT, DOT_LAYOUT_W_SCALES_HALF,
    )

    for nt_i in gl.static_range(1, NT_UNROLL):
        pid_n = n0 + nt_i
        x_lo_buf = gl.allocate_shared_memory(x_desc.dtype, shape=[2, 64, 128], layout=SHARED_LAYOUT_X64)
        xs_lo_buf = gl.allocate_shared_memory(xs_desc.dtype, shape=[2, 64, 8], layout=SHARED_LAYOUT_X_SCALES)
        x_hi_buf = gl.allocate_shared_memory(x_desc.dtype, shape=[2, 64, 128], layout=SHARED_LAYOUT_X64)
        xs_hi_buf = gl.allocate_shared_memory(xs_desc.dtype, shape=[2, 64, 8], layout=SHARED_LAYOUT_X_SCALES)
        w_buf = gl.allocate_shared_memory(w_desc.dtype, shape=[4, 16, 1024], layout=SHARED_LAYOUT_W)
        ws_buf = gl.allocate_shared_memory(ws_desc.dtype, shape=[4, 8, 128], layout=SHARED_LAYOUT_W_SCALES)
        _issue_w4_k(w_desc, ws_desc, pid_n * 16, pid_n * 8, 0, w_buf, ws_buf, 0)
        _w3_body_after_w0(
            has_hi, pid_n, off_lo, start_m, M, yN,
            x_desc, xs_desc, w_desc, ws_desc, idx_lo, idx_hi,
            x_lo_buf, xs_lo_buf, x_hi_buf, xs_hi_buf, w_buf, ws_buf,
            Y, stride_y_m, stride_y_n, YMxScale, stride_y_mx_m, stride_y_mx_n,
            num_k_iter, L2_PF, PIPE_XG, STORE_CACHE, index_type, WMMA_LAYOUT, ST_LAYOUT,
            DOT_LAYOUT_X, DOT_LAYOUT_W, XG_XS_LAYOUT, DOT_LAYOUT_W_SCALES_HALF,
        )


# ===========================================================================
# Python Launchers
# ===========================================================================
def _prep_xg4_args(x, xs, w, ws, route_fold, cast_u16_gather: bool, contig_gather: bool):
    rd, gi, si, n_tiles = route_fold
    assert rd.block_m == 128
    ed = rd.expt_data
    num_tokens, M, K, N = x.shape[0], gi.shape[0], x.shape[1] * 2, w.shape[-1] * 16
    y = torch.empty((1, M, N // 4), dtype=torch.uint8, device=x.device)
    ys = torch.empty((M, N // 64), dtype=torch.uint8, device=x.device)
    can_u16 = cast_u16_gather and (num_tokens < 65535)
    g_bw = 16 if (can_u16 or gi.dtype == torch.uint16) else 32
    lays = get_xg4_layouts(g_bw)
    upcast = (M * max(y.stride(1), K // 2) > (1 << 30)) or (w.numel() > (1 << 30))
    use_cg = contig_gather and (gi.stride(0) == 1) and (((gi.untyped_storage().nbytes() // gi.element_size()) - gi.storage_offset()) >= (M + 128))
    return ed, gi, n_tiles, num_tokens, M, K, N, y, ys, can_u16, lays, upcast, use_cg


def launch_w13_xg4_nb3(
    x, xs, w, ws, route_fold, *,
    nt_unroll: int = 1, xcd: int = 8, n_outer: int = 0, l2_pf: int = 2,
    store_cache: str = ".cs", cast_u16_gather: bool = True, contig_gather: bool = True,
    waves_per_eu: int = 2, return_ck: bool = False,
):
    ed, gi, n_tiles, num_tokens, M, K, N, y, ys, can_u16, lays, upcast, use_cg = _prep_xg4_args(
        x, xs, w, ws, route_fold, cast_u16_gather, contig_gather
    )
    grid_n = triton.cdiv(N, 256)
    assert grid_n % nt_unroll == 0
    grid_n_chunks = grid_n // nt_unroll
    extra = {"waves_per_eu": waves_per_eu} if waves_per_eu > 0 else {}
    ck = _moe_gemm_a4w4_w13_xg4_nb3[(n_tiles * grid_n_chunks,)](
        y, y.stride(1), y.stride(2), x, x.stride(0), x.stride(1),
        xs, xs.stride(0), xs.stride(1), w, w.stride(0), w.stride(1), w.stride(2),
        ws, ws.stride(0), ws.stride(1), ws.stride(2), ys, ys.stride(0), ys.stride(1),
        num_tokens, N, K, gi, ed.hist, ed.token_offs_raw, ed.token_offs_pad[-1], ed.block_pid_map,
        grid_n_chunks, NT_UNROLL=int(nt_unroll), XCD_SWIZZLE=int(xcd), N_OUTER=int(n_outer),
        L2_PF=int(l2_pf), STORE_CACHE=store_cache, UPCAST_INDICES=upcast,
        CAST_U16_GATHER=can_u16, CONTIG_GATHER=use_cg, **lays, num_warps=4, **extra,
    )
    return (y.squeeze(0), ys, ck) if return_ck else (y.squeeze(0), ys)


def launch_w13_xg4_nb2_persist(
    x, xs, w, ws, route_fold, *,
    n_tiles_per_wg: int = 3, xcd: int = 8, n_outer: int = 0, l2_pf: int = 2,
    store_cache: str = ".cs", cast_u16_gather: bool = True, contig_gather: bool = True,
    waves_per_eu: int = 2, return_ck: bool = False,
):
    ed, gi, n_tiles, num_tokens, M, K, N, y, ys, can_u16, lays, upcast, use_cg = _prep_xg4_args(
        x, xs, w, ws, route_fold, cast_u16_gather, contig_gather
    )
    grid_n = triton.cdiv(N, 256)
    assert grid_n % n_tiles_per_wg == 0
    grid_n_chunks = grid_n // n_tiles_per_wg
    extra = {"waves_per_eu": waves_per_eu} if waves_per_eu > 0 else {}
    ck = _moe_gemm_a4w4_w13_xg4_nb2_persist[(n_tiles * grid_n_chunks,)](
        y, y.stride(1), y.stride(2), x, x.stride(0), x.stride(1),
        xs, xs.stride(0), xs.stride(1), w, w.stride(0), w.stride(1), w.stride(2),
        ws, ws.stride(0), ws.stride(1), ws.stride(2), ys, ys.stride(0), ys.stride(1),
        num_tokens, N, K, gi, ed.hist, ed.token_offs_raw, ed.token_offs_pad[-1], ed.block_pid_map,
        grid_n_chunks, N_TILES_PER_WG=int(n_tiles_per_wg), XCD_SWIZZLE=int(xcd), N_OUTER=int(n_outer),
        L2_PF=int(l2_pf), STORE_CACHE=store_cache, UPCAST_INDICES=upcast,
        CAST_U16_GATHER=can_u16, CONTIG_GATHER=use_cg, **lays, num_warps=4, **extra,
    )
    return (y.squeeze(0), ys, ck) if return_ck else (y.squeeze(0), ys)


def launch_w13_xg4_w3_opt(
    x, xs, w, ws, route_fold, *,
    nt_unroll: int = 1, xcd: int = 8, l2_pf: int = 2, pipe_xg: int = 2,
    store_cache: str = ".cs", cast_u16_gather: bool = True, contig_gather: bool = True,
    waves_per_eu: int = 3, return_ck: bool = False,
):
    ed, gi, n_tiles, num_tokens, M, K, N, y, ys, can_u16, lays, upcast, use_cg = _prep_xg4_args(
        x, xs, w, ws, route_fold, cast_u16_gather, contig_gather
    )
    grid_n = triton.cdiv(N, 256)
    assert grid_n % nt_unroll == 0
    grid_n_chunks = grid_n // nt_unroll
    extra = {"waves_per_eu": waves_per_eu} if waves_per_eu > 0 else {}
    ck = _moe_gemm_a4w4_w13_xg4_w3_opt[(n_tiles * grid_n_chunks,)](
        y, y.stride(1), y.stride(2), x, x.stride(0), x.stride(1),
        xs, xs.stride(0), xs.stride(1), w, w.stride(0), w.stride(1), w.stride(2),
        ws, ws.stride(0), ws.stride(1), ws.stride(2), ys, ys.stride(0), ys.stride(1),
        num_tokens, N, K, gi, ed.hist, ed.token_offs_raw, ed.token_offs_pad[-1], ed.block_pid_map,
        grid_n_chunks, NT_UNROLL=int(nt_unroll), XCD_SWIZZLE=int(xcd), L2_PF=int(l2_pf),
        PIPE_XG=int(pipe_xg), STORE_CACHE=store_cache, UPCAST_INDICES=upcast,
        CAST_U16_GATHER=can_u16, CONTIG_GATHER=use_cg, **lays, num_warps=4, **extra,
    )
    return (y.squeeze(0), ys, ck) if return_ck else (y.squeeze(0), ys)
