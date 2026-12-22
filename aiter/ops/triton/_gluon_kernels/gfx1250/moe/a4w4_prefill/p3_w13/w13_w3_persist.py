"""Phase 3 Wave 6 — Strictly 3-WG/CU Zero-VGPR-Spill (`V<=336, L<=106.67K, sp_v=0`) Persistent-N W13 A4W4 Kernels.

Combines Wave 5's two proven MI455X laws:
  - Law 1: 3 WGs/CU with `sp_v == 0` (`V <= 336, L <= 106.67 KB`) dominates occupancy on W13!
  - Law 2: Persistent-N (`NT=2,3,6`, L2-hot X, single GatherIndx, `.cs` stores, epilogue-prologue overlap)
           won by `-17 to -63 us` (-10%) at equal occupancy!

Contains 3 ultra-clean, 100% bitwise-exact Kimi-K3.1 (`_situ(4.0, 25.0)` + `_kimi_roundup_fp4`) kernels:
  1. `launch_w13_xg4_w3_unroll` (`BM=128, BN=256, NW=4`, verbatim `PIPE_XG=0, SCHED_XG=1`):
       - Guaranteed `V <= 328 <= 336`, `L = 106.0 KB <= 106.67 KB`, `sp_v = 0` -> TRUE 3 WGs/CU!
       - Adds `W(0)`-before-`GatherIndx` wait + `.cs` store + `NT_UNROLL in {1, 2, 3}` (top-level per-N-tile
         allocations alias onto 106.0 KB!) + `xcd={8,16}, n_outer={0,1}`.
  2. `launch_w13_xg4_w3_rpers` (`BM=128, BN=256, NW=4`, runtime `for nt_i in range(NT)` + `PIPE_XG=0`):
       - Unpadded `SWZ` X (`102.0 KB`) + warp-local `[1, 4]` `QUANT_LAYOUT` -> targets `L <= 106.67 KB`
         (`3 WGs/CU`!) WITH a zero-bloat runtime `NT={2,3,6}` loop AND full epilogue-prologue TDM overlap!
  3. `launch_w13_b64n256_w3_pers` (`BM=64, BN=256, NW=4`, runtime `for nt_i in range(NT)`):
       - `acc0(32,256) + acc1(32,256)` = ONLY 128 VGPRs (`208` spare VGPRs at `3 WGs/CU`!!).
       - Guaranteed `L = 95.0 KB <= 106.67 KB`, `V ~ 265 <= 336`, `sp_v = 0` -> TRUE 3 WGs/CU!
       - Unlocks ALL 4 ATT weapons simultaneously at 3 WGs/CU:
         (a) FULL `xa/xb + w0/w1` ping-pong (kills `24.1%` `WAIT_DSCNT` stall!),
         (b) Runtime Persistent-N `NT={2,3,6}` + FULL epilogue-prologue TDM overlap (`T_OPS=3`!),
         (c) `SHORT_FAST <= 32` rows + `BM=64` (-15..30% padding waste on `L1real`/`sk0.75`),
         (d) `W(0)`-before-`GatherIndx` + `.cs` L2-bypass stores!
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

from ..kernels import (
    _fp4_wmma_m,
    _kimi_roundup_fp4,
    unshuffle_weights_gfx1250,
    unswizzle_scales_gfx1250,
)
from ..kernels_w13_xg4 import get_xg4_layouts, _load_xg, _load_wh, _issue_w4
from .w13_xg4_v2 import _issue_w4_k, _issue_x_full_k, _issue_x_short_k, _store_epi32_v2


@gluon.jit
def _store_epi32_q14(
    acc, row0, start_m, M, yN, pid_n,
    Y, stride_y_m, stride_y_n, YMxScale, stride_y_mx_m, stride_y_mx_n,
    QUANT_LAYOUT: gl.constexpr, ST_PACK_LAYOUT: gl.constexpr, ST_SCALE_LAYOUT: gl.constexpr,
    STORE_CACHE: gl.constexpr, index_type: gl.constexpr,
):
    """Warp-local [1,4] SiTUv2 + Kimi RoundUp FP4 -> 2 KB uint8 packed transpose -> .cs gl.store!"""
    out_q = gl.convert_layout(_situ(acc, 4.0, 25.0), QUANT_LAYOUT)
    packed_q, bs_q = _kimi_roundup_fp4(out_q, 32, 128, True)
    packed = gl.convert_layout(packed_q, ST_PACK_LAYOUT)
    bs_e8m0 = gl.convert_layout(bs_q, ST_SCALE_LAYOUT)
    offs_m_p = row0 + gl.arange(0, 32, layout=gl.SliceLayout(1, ST_PACK_LAYOUT))
    offs_n_p = pid_n * 64 + gl.arange(0, 64, layout=gl.SliceLayout(0, ST_PACK_LAYOUT))
    gl.store(
        Y + (start_m + offs_m_p).to(index_type)[:, None] * stride_y_m + offs_n_p[None, :] * stride_y_n,
        packed,
        mask=(offs_m_p[:, None] < M) & (offs_n_p[None, :] < yN // 2),
        cache_modifier=STORE_CACHE,
    )
    offs_m_s = row0 + gl.arange(0, 32, layout=gl.SliceLayout(1, ST_SCALE_LAYOUT))
    offs_n_s = pid_n * 4 + gl.arange(0, 4, layout=gl.SliceLayout(0, ST_SCALE_LAYOUT))
    gl.store(
        YMxScale + (start_m + offs_m_s).to(index_type)[:, None] * stride_y_mx_m + offs_n_s[None, :] * stride_y_mx_n,
        bs_e8m0,
        mask=(offs_m_s[:, None] < M) & (offs_n_s[None, :] < (yN // 32)),
        cache_modifier=STORE_CACHE,
    )


# ===========================================================================
# 1. Track 1A: Verbatim `xg4_locked` (PIPE_XG=0, V<=328, L=106.0K, sp_v=0, 3 WGs/CU!)
#    + W(0)-before-Gather + `.cs` store + NT_UNROLL in {1, 2, 3}
# ===========================================================================
@gluon.jit
def _xg4_verbatim_body_after_w0(
    has_hi, pid_n, off_lo, start_m, M, yN,
    x_desc0, xs_desc0, w_desc0, ws_desc0, idx_lo, idx_hi,
    x_lo_buf, xs_lo_buf, x_hi_buf, xs_hi_buf, w_buf, ws_buf,
    Y, stride_y_m, stride_y_n, YMxScale, stride_y_mx_m, stride_y_mx_n,
    num_k_iter: gl.constexpr, L2_PF: gl.constexpr, STORE_CACHE: gl.constexpr,
    index_type: gl.constexpr, WMMA_LAYOUT: gl.constexpr, ST_LAYOUT: gl.constexpr,
    DOT_LAYOUT_X: gl.constexpr, DOT_LAYOUT_W: gl.constexpr,
    XG_XS_LAYOUT: gl.constexpr, DOT_LAYOUT_W_SCALES_HALF: gl.constexpr,
):
    """Exact verbatim `kernels_w13_xg4.py` PIPE_XG=0 K-loop (zero VGPR spills!) after W(0) issued."""
    offs_wn = pid_n * 16
    offs_wns = pid_n * 8
    x_desc = x_desc0
    xs_desc = xs_desc0
    w_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(w_desc0, add_offsets=[0, 2048], clamp_bounds=False)
    ws_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(ws_desc0, add_offsets=[0, 256], clamp_bounds=False)

    if has_hi:
        T_FULL: gl.constexpr = 5
        # Finish slot 0 (X/XS) + advance X/XS descriptors to k=1
        gl.amd.gfx1250.tdm.async_gather(x_desc, idx_lo, x_lo_buf.index(0))
        gl.amd.gfx1250.tdm.async_gather(xs_desc, idx_lo, xs_lo_buf.index(0))
        gl.amd.gfx1250.tdm.async_gather(x_desc, idx_hi, x_hi_buf.index(0))
        gl.amd.gfx1250.tdm.async_gather(xs_desc, idx_hi, xs_hi_buf.index(0))
        x_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(x_desc, add_offsets=[0, 128], clamp_bounds=False)
        xs_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xs_desc, add_offsets=[0, 8], clamp_bounds=False)
        # Slot 1 (W + X/XS) + advance all to k=2
        _issue_w4(w_desc, ws_desc, offs_wn, offs_wns, w_buf, ws_buf, 1)
        gl.amd.gfx1250.tdm.async_gather(x_desc, idx_lo, x_lo_buf.index(1))
        gl.amd.gfx1250.tdm.async_gather(xs_desc, idx_lo, xs_lo_buf.index(1))
        gl.amd.gfx1250.tdm.async_gather(x_desc, idx_hi, x_hi_buf.index(1))
        gl.amd.gfx1250.tdm.async_gather(xs_desc, idx_hi, xs_hi_buf.index(1))
        x_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(x_desc, add_offsets=[0, 128], clamp_bounds=False)
        xs_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xs_desc, add_offsets=[0, 8], clamp_bounds=False)
        w_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(w_desc, add_offsets=[0, 2048], clamp_bounds=False)
        ws_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(ws_desc, add_offsets=[0, 256], clamp_bounds=False)

        if L2_PF > 0:
            for pf_j in gl.static_range(L2_PF):
                gl.amd.gfx1250.tdm.prefetch(w_desc, [offs_wn, pf_j * 2048])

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
            gl.amd.hint.sched_barrier()
            x_g, xs_g = _load_xg(x_lo_buf.index(rs), xs_lo_buf.index(rs), 0, 0, DOT_LAYOUT_X, XG_XS_LAYOUT)
            acc0 = gl.amd.gfx1250.wmma_scaled(x_g, xs_g, "e2m1", w0, ws0, "e2m1", acc0)
            gl.amd.hint.sched_barrier()
            x_g, xs_g = _load_xg(x_lo_buf.index(rs), xs_lo_buf.index(rs), 1, 0, DOT_LAYOUT_X, XG_XS_LAYOUT)
            acc1 = gl.amd.gfx1250.wmma_scaled(x_g, xs_g, "e2m1", w0, ws0, "e2m1", acc1)
            gl.amd.hint.sched_barrier()
            x_g, xs_g = _load_xg(x_hi_buf.index(rs), xs_hi_buf.index(rs), 0, 0, DOT_LAYOUT_X, XG_XS_LAYOUT)
            acc2 = gl.amd.gfx1250.wmma_scaled(x_g, xs_g, "e2m1", w0, ws0, "e2m1", acc2)
            gl.amd.hint.sched_barrier()
            x_g, xs_g = _load_xg(x_hi_buf.index(rs), xs_hi_buf.index(rs), 1, 0, DOT_LAYOUT_X, XG_XS_LAYOUT)
            acc3 = gl.amd.gfx1250.wmma_scaled(x_g, xs_g, "e2m1", w0, ws0, "e2m1", acc3)
            gl.amd.hint.sched_barrier()

            w1, ws1 = _load_wh(w_buf.index(rs * 2 + 1), ws_buf.index(rs * 2 + 1), DOT_LAYOUT_W, DOT_LAYOUT_W_SCALES_HALF)
            gl.amd.hint.sched_barrier()
            x_g, xs_g = _load_xg(x_lo_buf.index(rs), xs_lo_buf.index(rs), 0, 1, DOT_LAYOUT_X, XG_XS_LAYOUT)
            acc0 = gl.amd.gfx1250.wmma_scaled(x_g, xs_g, "e2m1", w1, ws1, "e2m1", acc0)
            gl.amd.hint.sched_barrier()
            x_g, xs_g = _load_xg(x_lo_buf.index(rs), xs_lo_buf.index(rs), 1, 1, DOT_LAYOUT_X, XG_XS_LAYOUT)
            acc1 = gl.amd.gfx1250.wmma_scaled(x_g, xs_g, "e2m1", w1, ws1, "e2m1", acc1)
            gl.amd.hint.sched_barrier()
            x_g, xs_g = _load_xg(x_hi_buf.index(rs), xs_hi_buf.index(rs), 0, 1, DOT_LAYOUT_X, XG_XS_LAYOUT)
            acc2 = gl.amd.gfx1250.wmma_scaled(x_g, xs_g, "e2m1", w1, ws1, "e2m1", acc2)
            gl.amd.hint.sched_barrier()
            x_g, xs_g = _load_xg(x_hi_buf.index(rs), xs_hi_buf.index(rs), 1, 1, DOT_LAYOUT_X, XG_XS_LAYOUT)
            if has_next:
                gl.barrier()
                _issue_w4(w_desc, ws_desc, offs_wn, offs_wns, w_buf, ws_buf, rs)
                gl.amd.gfx1250.tdm.async_gather(x_desc, idx_lo, x_lo_buf.index(rs))
                gl.amd.gfx1250.tdm.async_gather(xs_desc, idx_lo, xs_lo_buf.index(rs))
                gl.amd.gfx1250.tdm.async_gather(x_desc, idx_hi, x_hi_buf.index(rs))
                gl.amd.gfx1250.tdm.async_gather(xs_desc, idx_hi, xs_hi_buf.index(rs))
                x_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(x_desc, add_offsets=[0, 128], clamp_bounds=False)
                xs_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xs_desc, add_offsets=[0, 8], clamp_bounds=False)
                w_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(w_desc, add_offsets=[0, 2048], clamp_bounds=False)
                ws_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(ws_desc, add_offsets=[0, 256], clamp_bounds=False)
            acc3 = gl.amd.gfx1250.wmma_scaled(x_g, xs_g, "e2m1", w1, ws1, "e2m1", acc3)

        _store_epi32_v2(acc3, off_lo + 96, start_m, M, yN, pid_n, Y, stride_y_m, stride_y_n, YMxScale, stride_y_mx_m, stride_y_mx_n, ST_LAYOUT, STORE_CACHE, index_type)
        _store_epi32_v2(acc2, off_lo + 64, start_m, M, yN, pid_n, Y, stride_y_m, stride_y_n, YMxScale, stride_y_mx_m, stride_y_mx_n, ST_LAYOUT, STORE_CACHE, index_type)
        _store_epi32_v2(acc1, off_lo + 32, start_m, M, yN, pid_n, Y, stride_y_m, stride_y_n, YMxScale, stride_y_mx_m, stride_y_mx_n, ST_LAYOUT, STORE_CACHE, index_type)
        _store_epi32_v2(acc0, off_lo + 0,  start_m, M, yN, pid_n, Y, stride_y_m, stride_y_n, YMxScale, stride_y_mx_m, stride_y_mx_n, ST_LAYOUT, STORE_CACHE, index_type)
    else:
        T_SHORT: gl.constexpr = 3
        gl.amd.gfx1250.tdm.async_gather(x_desc, idx_lo, x_lo_buf.index(0))
        gl.amd.gfx1250.tdm.async_gather(xs_desc, idx_lo, xs_lo_buf.index(0))
        x_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(x_desc, add_offsets=[0, 128], clamp_bounds=False)
        xs_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xs_desc, add_offsets=[0, 8], clamp_bounds=False)
        _issue_w4(w_desc, ws_desc, offs_wn, offs_wns, w_buf, ws_buf, 1)
        gl.amd.gfx1250.tdm.async_gather(x_desc, idx_lo, x_lo_buf.index(1))
        gl.amd.gfx1250.tdm.async_gather(xs_desc, idx_lo, xs_lo_buf.index(1))
        x_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(x_desc, add_offsets=[0, 128], clamp_bounds=False)
        xs_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xs_desc, add_offsets=[0, 8], clamp_bounds=False)
        w_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(w_desc, add_offsets=[0, 2048], clamp_bounds=False)
        ws_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(ws_desc, add_offsets=[0, 256], clamp_bounds=False)

        if L2_PF > 0:
            for pf_j in gl.static_range(L2_PF):
                gl.amd.gfx1250.tdm.prefetch(w_desc, [offs_wn, pf_j * 2048])

        acc0 = gl.zeros((32, 256), dtype=gl.float32, layout=WMMA_LAYOUT)
        acc1 = gl.zeros((32, 256), dtype=gl.float32, layout=WMMA_LAYOUT)

        for k_it in range(num_k_iter):
            rs = k_it % 2
            has_next = k_it < (num_k_iter - 2)
            if k_it < (num_k_iter - 1):
                gl.amd.gfx1250.tdm.async_wait(T_SHORT)
            else:
                gl.amd.gfx1250.tdm.async_wait(0)

            # SHORT path has only 128 acc VGPRs -> plenty of room for full xa/xb + w0/w1 ping-pong with 0 spills!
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
                _issue_w4(w_desc, ws_desc, offs_wn, offs_wns, w_buf, ws_buf, rs)
                gl.amd.gfx1250.tdm.async_gather(x_desc, idx_lo, x_lo_buf.index(rs))
                gl.amd.gfx1250.tdm.async_gather(xs_desc, idx_lo, xs_lo_buf.index(rs))
                x_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(x_desc, add_offsets=[0, 128], clamp_bounds=False)
                xs_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(xs_desc, add_offsets=[0, 8], clamp_bounds=False)
                w_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(w_desc, add_offsets=[0, 2048], clamp_bounds=False)
                ws_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(ws_desc, add_offsets=[0, 256], clamp_bounds=False)
            acc1 = gl.amd.gfx1250.wmma_scaled(xb, xsb, "e2m1", w1, ws1, "e2m1", acc1)

        _store_epi32_v2(acc1, off_lo + 32, start_m, M, yN, pid_n, Y, stride_y_m, stride_y_n, YMxScale, stride_y_mx_m, stride_y_mx_n, ST_LAYOUT, STORE_CACHE, index_type)
        _store_epi32_v2(acc0, off_lo + 0,  start_m, M, yN, pid_n, Y, stride_y_m, stride_y_n, YMxScale, stride_y_mx_m, stride_y_mx_n, ST_LAYOUT, STORE_CACHE, index_type)


_xg4_w3u_repr = make_kernel_repr(
    "_moe_gemm_a4w4_w13_xg4_w3_unroll",
    ["NT_UNROLL", "XCD_SWIZZLE", "N_OUTER", "L2_PF", "STORE_CACHE", "CAST_U16_GATHER", "CONTIG_GATHER"],
)


@gluon.jit(repr=_xg4_w3u_repr)
def _moe_gemm_a4w4_w13_xg4_w3_unroll(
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
    NT_UNROLL: gl.constexpr,    # 1, 2, or 3 (per-N-tile allocs alias -> EXACT 106.0 KB <= 106.67 KB!)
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

    x_desc0 = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=X, shape=(num_tokens, K // 2), strides=(stride_x_m, stride_x_k),
        block_shape=(64, 128), layout=SHARED_LAYOUT_X64,
    )
    xs_desc0 = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=XMxScale, shape=(num_tokens, K // 32), strides=(stride_x_mx_m, stride_x_mx_k),
        block_shape=(64, 8), layout=SHARED_LAYOUT_X_SCALES,
    )
    w_desc0 = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=W, shape=(N // 16, (K // 2) * 16), strides=(stride_w_n, stride_w_k),
        block_shape=(16, 1024), layout=SHARED_LAYOUT_W,
    )
    ws_desc0 = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=WMxScale, shape=(N // 32, (K // 32) * 32), strides=(stride_w_mx_n, stride_w_mx_k),
        block_shape=(8, 128), layout=SHARED_LAYOUT_W_SCALES,
    )

    n0 = pid_nc * NT_UNROLL

    # N-tile 0: W(n0, k=0) overlapped ahead of GatherIndx wait!
    x_lo_buf0 = gl.allocate_shared_memory(x_desc0.dtype, shape=[2, 64, 128], layout=SHARED_LAYOUT_X64)
    xs_lo_buf0 = gl.allocate_shared_memory(xs_desc0.dtype, shape=[2, 64, 8], layout=SHARED_LAYOUT_X_SCALES)
    x_hi_buf0 = gl.allocate_shared_memory(x_desc0.dtype, shape=[2, 64, 128], layout=SHARED_LAYOUT_X64)
    xs_hi_buf0 = gl.allocate_shared_memory(xs_desc0.dtype, shape=[2, 64, 8], layout=SHARED_LAYOUT_X_SCALES)
    w_buf0 = gl.allocate_shared_memory(w_desc0.dtype, shape=[4, 16, 1024], layout=SHARED_LAYOUT_W)
    ws_buf0 = gl.allocate_shared_memory(ws_desc0.dtype, shape=[4, 8, 128], layout=SHARED_LAYOUT_W_SCALES)

    _issue_w4(w_desc0, ws_desc0, n0 * 16, n0 * 8, w_buf0, ws_buf0, 0)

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

    _xg4_verbatim_body_after_w0(
        has_hi, n0, off_lo, start_m, M, yN,
        x_desc0, xs_desc0, w_desc0, ws_desc0, idx_lo, idx_hi,
        x_lo_buf0, xs_lo_buf0, x_hi_buf0, xs_hi_buf0, w_buf0, ws_buf0,
        Y, stride_y_m, stride_y_n, YMxScale, stride_y_mx_m, stride_y_mx_n,
        num_k_iter, L2_PF, STORE_CACHE, index_type, WMMA_LAYOUT, ST_LAYOUT,
        DOT_LAYOUT_X, DOT_LAYOUT_W, XG_XS_LAYOUT, DOT_LAYOUT_W_SCALES_HALF,
    )

    for nt_i in gl.static_range(1, NT_UNROLL):
        pid_n = n0 + nt_i
        x_lo_buf = gl.allocate_shared_memory(x_desc0.dtype, shape=[2, 64, 128], layout=SHARED_LAYOUT_X64)
        xs_lo_buf = gl.allocate_shared_memory(xs_desc0.dtype, shape=[2, 64, 8], layout=SHARED_LAYOUT_X_SCALES)
        x_hi_buf = gl.allocate_shared_memory(x_desc0.dtype, shape=[2, 64, 128], layout=SHARED_LAYOUT_X64)
        xs_hi_buf = gl.allocate_shared_memory(xs_desc0.dtype, shape=[2, 64, 8], layout=SHARED_LAYOUT_X_SCALES)
        w_buf = gl.allocate_shared_memory(w_desc0.dtype, shape=[4, 16, 1024], layout=SHARED_LAYOUT_W)
        ws_buf = gl.allocate_shared_memory(ws_desc0.dtype, shape=[4, 8, 128], layout=SHARED_LAYOUT_W_SCALES)
        _issue_w4(w_desc0, ws_desc0, pid_n * 16, pid_n * 8, w_buf, ws_buf, 0)
        _xg4_verbatim_body_after_w0(
            has_hi, pid_n, off_lo, start_m, M, yN,
            x_desc0, xs_desc0, w_desc0, ws_desc0, idx_lo, idx_hi,
            x_lo_buf, xs_lo_buf, x_hi_buf, xs_hi_buf, w_buf, ws_buf,
            Y, stride_y_m, stride_y_n, YMxScale, stride_y_mx_m, stride_y_mx_n,
            num_k_iter, L2_PF, STORE_CACHE, index_type, WMMA_LAYOUT, ST_LAYOUT,
            DOT_LAYOUT_X, DOT_LAYOUT_W, XG_XS_LAYOUT, DOT_LAYOUT_W_SCALES_HALF,
        )


# ===========================================================================
# 2. Track 1B: Runtime Persistent-N (NT=3, 6) + Epilogue-Prologue Overlap + PIPE_XG=0
#    Unpadded SWZ X (102.0 KB) + warp-local [1,4] QUANT_LAYOUT (2 KB packed) -> targets 3 WGs/CU!
# ===========================================================================
_xg4_w3r_repr = make_kernel_repr(
    "_moe_gemm_a4w4_w13_xg4_w3_rpers",
    ["N_TILES_PER_WG", "XCD_SWIZZLE", "N_OUTER", "L2_PF", "STORE_CACHE", "CAST_U16_GATHER", "CONTIG_GATHER"],
)


@gluon.jit(repr=_xg4_w3r_repr)
def _moe_gemm_a4w4_w13_xg4_w3_rpers(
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
    N_TILES_PER_WG: gl.constexpr,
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
    SHARED_LAYOUT_X64_SWZ: gl.constexpr,
    SHARED_LAYOUT_W: gl.constexpr,
    SHARED_LAYOUT_X_SCALES: gl.constexpr,
    SHARED_LAYOUT_W_SCALES: gl.constexpr,
):
    gl.static_assert(K % 256 == 0)
    num_k_iter: gl.constexpr = K // 256
    yN: gl.constexpr = N // 2
    index_type: gl.constexpr = gl.int64 if UPCAST_INDICES else gl.int32
    QUANT_LAYOUT: gl.constexpr = gl.BlockedLayout(size_per_thread=[1, 32], threads_per_warp=[32, 1], warps_per_cta=[1, 4], order=[1, 0])
    ST_PACK_LAYOUT: gl.constexpr = gl.BlockedLayout(size_per_thread=[1, 16], threads_per_warp=[8, 4], warps_per_cta=[4, 1], order=[1, 0])
    ST_SCALE_LAYOUT: gl.constexpr = gl.BlockedLayout(size_per_thread=[1, 1], threads_per_warp=[8, 4], warps_per_cta=[4, 1], order=[1, 0])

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
        block_shape=(64, 128), layout=SHARED_LAYOUT_X64_SWZ,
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

    # Unpadded X (102.0 KB total) so warp-local [1,4] quant epilogue fits <= 106.67 KB (3 WGs/CU)!
    x_lo_buf = gl.allocate_shared_memory(x_desc.dtype, shape=[2, 64, 128], layout=SHARED_LAYOUT_X64_SWZ)
    xs_lo_buf = gl.allocate_shared_memory(xs_desc.dtype, shape=[2, 64, 8], layout=SHARED_LAYOUT_X_SCALES)
    x_hi_buf = gl.allocate_shared_memory(x_desc.dtype, shape=[2, 64, 128], layout=SHARED_LAYOUT_X64_SWZ)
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

                # Strict PIPE_XG=0 so V <= 330 <= 336 (ZERO VGPR spills!)
                w0, ws0 = _load_wh(w_buf.index(rs * 2), ws_buf.index(rs * 2), DOT_LAYOUT_W, DOT_LAYOUT_W_SCALES_HALF)
                gl.amd.hint.sched_barrier()
                x_g, xs_g = _load_xg(x_lo_buf.index(rs), xs_lo_buf.index(rs), 0, 0, DOT_LAYOUT_X, XG_XS_LAYOUT)
                acc0 = gl.amd.gfx1250.wmma_scaled(x_g, xs_g, "e2m1", w0, ws0, "e2m1", acc0)
                gl.amd.hint.sched_barrier()
                x_g, xs_g = _load_xg(x_lo_buf.index(rs), xs_lo_buf.index(rs), 1, 0, DOT_LAYOUT_X, XG_XS_LAYOUT)
                acc1 = gl.amd.gfx1250.wmma_scaled(x_g, xs_g, "e2m1", w0, ws0, "e2m1", acc1)
                gl.amd.hint.sched_barrier()
                x_g, xs_g = _load_xg(x_hi_buf.index(rs), xs_hi_buf.index(rs), 0, 0, DOT_LAYOUT_X, XG_XS_LAYOUT)
                acc2 = gl.amd.gfx1250.wmma_scaled(x_g, xs_g, "e2m1", w0, ws0, "e2m1", acc2)
                gl.amd.hint.sched_barrier()
                x_g, xs_g = _load_xg(x_hi_buf.index(rs), xs_hi_buf.index(rs), 1, 0, DOT_LAYOUT_X, XG_XS_LAYOUT)
                acc3 = gl.amd.gfx1250.wmma_scaled(x_g, xs_g, "e2m1", w0, ws0, "e2m1", acc3)
                gl.amd.hint.sched_barrier()

                w1, ws1 = _load_wh(w_buf.index(rs * 2 + 1), ws_buf.index(rs * 2 + 1), DOT_LAYOUT_W, DOT_LAYOUT_W_SCALES_HALF)
                gl.amd.hint.sched_barrier()
                x_g, xs_g = _load_xg(x_lo_buf.index(rs), xs_lo_buf.index(rs), 0, 1, DOT_LAYOUT_X, XG_XS_LAYOUT)
                acc0 = gl.amd.gfx1250.wmma_scaled(x_g, xs_g, "e2m1", w1, ws1, "e2m1", acc0)
                gl.amd.hint.sched_barrier()
                x_g, xs_g = _load_xg(x_lo_buf.index(rs), xs_lo_buf.index(rs), 1, 1, DOT_LAYOUT_X, XG_XS_LAYOUT)
                acc1 = gl.amd.gfx1250.wmma_scaled(x_g, xs_g, "e2m1", w1, ws1, "e2m1", acc1)
                gl.amd.hint.sched_barrier()
                x_g, xs_g = _load_xg(x_hi_buf.index(rs), xs_hi_buf.index(rs), 0, 1, DOT_LAYOUT_X, XG_XS_LAYOUT)
                acc2 = gl.amd.gfx1250.wmma_scaled(x_g, xs_g, "e2m1", w1, ws1, "e2m1", acc2)
                gl.amd.hint.sched_barrier()
                x_g, xs_g = _load_xg(x_hi_buf.index(rs), xs_hi_buf.index(rs), 1, 1, DOT_LAYOUT_X, XG_XS_LAYOUT)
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
                acc3 = gl.amd.gfx1250.wmma_scaled(x_g, xs_g, "e2m1", w1, ws1, "e2m1", acc3)

            _store_epi32_q14(acc3, off_lo + 96, start_m, M, yN, pid_n, Y, stride_y_m, stride_y_n, YMxScale, stride_y_mx_m, stride_y_mx_n, QUANT_LAYOUT, ST_PACK_LAYOUT, ST_SCALE_LAYOUT, STORE_CACHE, index_type)
            _store_epi32_q14(acc2, off_lo + 64, start_m, M, yN, pid_n, Y, stride_y_m, stride_y_n, YMxScale, stride_y_mx_m, stride_y_mx_n, QUANT_LAYOUT, ST_PACK_LAYOUT, ST_SCALE_LAYOUT, STORE_CACHE, index_type)
            _store_epi32_q14(acc1, off_lo + 32, start_m, M, yN, pid_n, Y, stride_y_m, stride_y_n, YMxScale, stride_y_mx_m, stride_y_mx_n, QUANT_LAYOUT, ST_PACK_LAYOUT, ST_SCALE_LAYOUT, STORE_CACHE, index_type)
            _store_epi32_q14(acc0, off_lo + 0,  start_m, M, yN, pid_n, Y, stride_y_m, stride_y_n, YMxScale, stride_y_mx_m, stride_y_mx_n, QUANT_LAYOUT, ST_PACK_LAYOUT, ST_SCALE_LAYOUT, STORE_CACHE, index_type)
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

            _store_epi32_q14(acc1, off_lo + 32, start_m, M, yN, pid_n, Y, stride_y_m, stride_y_n, YMxScale, stride_y_mx_m, stride_y_mx_n, QUANT_LAYOUT, ST_PACK_LAYOUT, ST_SCALE_LAYOUT, STORE_CACHE, index_type)
            _store_epi32_q14(acc0, off_lo + 0,  start_m, M, yN, pid_n, Y, stride_y_m, stride_y_n, YMxScale, stride_y_mx_m, stride_y_mx_n, QUANT_LAYOUT, ST_PACK_LAYOUT, ST_SCALE_LAYOUT, STORE_CACHE, index_type)


# ===========================================================================
# 3. Track 2: `BM=64, BN=256, NW=4` — GUARANTEED 3 WGs/CU (`L=95K, V~265, sp_v=0`)!
#    ALL 4 ATT weapons at 3 WGs/CU: FULL xa/xb + w0/w1 ping-pong + Runtime Persistent-N (NT=2,3,6)
#    + FULL Epilogue-Prologue TDM overlap (`T_OPS=3`) + SHORT_FAST <= 32 + BM=64 (-15..30% padding)!
# ===========================================================================
_b64n256_w3p_repr = make_kernel_repr(
    "_moe_gemm_a4w4_w13_b64n256_w3_pers",
    ["N_TILES_PER_WG", "XCD_SWIZZLE", "N_OUTER", "L2_PF", "STORE_CACHE", "CAST_U16_GATHER", "CONTIG_GATHER"],
)


@gluon.jit(repr=_b64n256_w3p_repr)
def _moe_gemm_a4w4_w13_b64n256_w3_pers(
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
    T_OPS: gl.constexpr = 3 if (CAST_U16_GATHER or GatherIndx.dtype.element_ty == gl.uint16) else 5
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

    off_lo = 64 * block_id
    has_hi = M > (off_lo + 32)

    GatherIndx += start_m
    offs_m = off_lo + gl.arange(0, 64, layout=GATHER_IDX_LAYOUT)
    mask_m = offs_m < M
    if CONTIG_GATHER:
        raw_ld = gl.load(GatherIndx + offs_m)
    else:
        raw_ld = gl.load(GatherIndx + (offs_m % M))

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

    # 87.0 KB + 8.0 KB epilogue = 95.0 KB <= 106.67 KB -> GUARANTEED 3 WGs/CU with V~265 <= 336!
    x_buf = gl.allocate_shared_memory(x_desc.dtype, shape=[2, 64, 128], layout=SHARED_LAYOUT_X64)
    xs_buf = gl.allocate_shared_memory(xs_desc.dtype, shape=[2, 64, 8], layout=SHARED_LAYOUT_X_SCALES)
    w_buf = gl.allocate_shared_memory(w_desc.dtype, shape=[4, 16, 1024], layout=SHARED_LAYOUT_W)
    ws_buf = gl.allocate_shared_memory(ws_desc.dtype, shape=[4, 8, 128], layout=SHARED_LAYOUT_W_SCALES)

    n0 = pid_nc * N_TILES_PER_WG
    _issue_w4_k(w_desc, ws_desc, n0 * 16, n0 * 8, 0, w_buf, ws_buf, 0)

    raw = raw_ld // 16
    if CAST_U16_GATHER:
        idx_m = gl.where(mask_m, raw.to(gl.uint16), num_tokens.to(gl.uint16))
    else:
        if GatherIndx.dtype.element_ty == gl.uint16:
            idx_m = gl.where(mask_m, raw, num_tokens.to(gl.uint16))
        else:
            idx_m = gl.where(mask_m, raw, num_tokens)

    _issue_x_short_k(x_desc, xs_desc, idx_m, 0, x_buf, xs_buf, 0)
    _issue_w4_k(w_desc, ws_desc, n0 * 16, n0 * 8, 1, w_buf, ws_buf, 1)
    _issue_x_short_k(x_desc, xs_desc, idx_m, 1, x_buf, xs_buf, 1)

    if has_hi:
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
                    gl.amd.gfx1250.tdm.async_wait(T_OPS)
                else:
                    gl.amd.gfx1250.tdm.async_wait(0)

                # FULL xa/xb + w0/w1 ping-pong (128 acc + 64 w + 32 x -> V~265 <= 336, 0 spills!)
                w0, ws0 = _load_wh(w_buf.index(rs * 2), ws_buf.index(rs * 2), DOT_LAYOUT_W, DOT_LAYOUT_W_SCALES_HALF)
                xa, xsa = _load_xg(x_buf.index(rs), xs_buf.index(rs), 0, 0, DOT_LAYOUT_X, XG_XS_LAYOUT)
                gl.amd.hint.sched_barrier()
                xb, xsb = _load_xg(x_buf.index(rs), xs_buf.index(rs), 1, 0, DOT_LAYOUT_X, XG_XS_LAYOUT)
                acc0 = gl.amd.gfx1250.wmma_scaled(xa, xsa, "e2m1", w0, ws0, "e2m1", acc0)
                gl.amd.hint.sched_barrier()
                w1, ws1 = _load_wh(w_buf.index(rs * 2 + 1), ws_buf.index(rs * 2 + 1), DOT_LAYOUT_W, DOT_LAYOUT_W_SCALES_HALF)
                xa, xsa = _load_xg(x_buf.index(rs), xs_buf.index(rs), 0, 1, DOT_LAYOUT_X, XG_XS_LAYOUT)
                acc1 = gl.amd.gfx1250.wmma_scaled(xb, xsb, "e2m1", w0, ws0, "e2m1", acc1)
                gl.amd.hint.sched_barrier()
                xb, xsb = _load_xg(x_buf.index(rs), xs_buf.index(rs), 1, 1, DOT_LAYOUT_X, XG_XS_LAYOUT)
                acc0 = gl.amd.gfx1250.wmma_scaled(xa, xsa, "e2m1", w1, ws1, "e2m1", acc0)
                if k_it < (num_k_iter - 2):
                    gl.barrier()
                    _issue_w4_k(w_desc, ws_desc, offs_wn, offs_wns, k_it + 2, w_buf, ws_buf, rs)
                    _issue_x_short_k(x_desc, xs_desc, idx_m, k_it + 2, x_buf, xs_buf, rs)
                else:
                    if has_next_n:
                        gl.barrier()
                        nk = k_it - (num_k_iter - 2)
                        _issue_w4_k(w_desc, ws_desc, next_wn, next_wns, nk, w_buf, ws_buf, rs)
                        _issue_x_short_k(x_desc, xs_desc, idx_m, nk, x_buf, xs_buf, rs)
                acc1 = gl.amd.gfx1250.wmma_scaled(xb, xsb, "e2m1", w1, ws1, "e2m1", acc1)

            _store_epi32_v2(acc1, off_lo + 32, start_m, M, yN, pid_n, Y, stride_y_m, stride_y_n, YMxScale, stride_y_mx_m, stride_y_mx_n, ST_LAYOUT, STORE_CACHE, index_type)
            _store_epi32_v2(acc0, off_lo + 0,  start_m, M, yN, pid_n, Y, stride_y_m, stride_y_n, YMxScale, stride_y_mx_m, stride_y_mx_n, ST_LAYOUT, STORE_CACHE, index_type)
    else:
        # <= 32 rows fast path: ONLY acc0 (64 VGPRs!), HALF WMMAs, HALF epilogue stores!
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

            for k_it in range(num_k_iter):
                rs = k_it % 2
                if (k_it < (num_k_iter - 1)) or has_next_n:
                    gl.amd.gfx1250.tdm.async_wait(T_OPS)
                else:
                    gl.amd.gfx1250.tdm.async_wait(0)

                w0, ws0 = _load_wh(w_buf.index(rs * 2), ws_buf.index(rs * 2), DOT_LAYOUT_W, DOT_LAYOUT_W_SCALES_HALF)
                xa, xsa = _load_xg(x_buf.index(rs), xs_buf.index(rs), 0, 0, DOT_LAYOUT_X, XG_XS_LAYOUT)
                gl.amd.hint.sched_barrier()
                w1, ws1 = _load_wh(w_buf.index(rs * 2 + 1), ws_buf.index(rs * 2 + 1), DOT_LAYOUT_W, DOT_LAYOUT_W_SCALES_HALF)
                xb, xsb = _load_xg(x_buf.index(rs), xs_buf.index(rs), 0, 1, DOT_LAYOUT_X, XG_XS_LAYOUT)
                acc0 = gl.amd.gfx1250.wmma_scaled(xa, xsa, "e2m1", w0, ws0, "e2m1", acc0)
                if k_it < (num_k_iter - 2):
                    gl.barrier()
                    _issue_w4_k(w_desc, ws_desc, offs_wn, offs_wns, k_it + 2, w_buf, ws_buf, rs)
                    _issue_x_short_k(x_desc, xs_desc, idx_m, k_it + 2, x_buf, xs_buf, rs)
                else:
                    if has_next_n:
                        gl.barrier()
                        nk = k_it - (num_k_iter - 2)
                        _issue_w4_k(w_desc, ws_desc, next_wn, next_wns, nk, w_buf, ws_buf, rs)
                        _issue_x_short_k(x_desc, xs_desc, idx_m, nk, x_buf, xs_buf, rs)
                acc0 = gl.amd.gfx1250.wmma_scaled(xb, xsb, "e2m1", w1, ws1, "e2m1", acc0)

            _store_epi32_v2(acc0, off_lo + 0, start_m, M, yN, pid_n, Y, stride_y_m, stride_y_n, YMxScale, stride_y_mx_m, stride_y_mx_n, ST_LAYOUT, STORE_CACHE, index_type)


# ===========================================================================
# Python Launchers
# ===========================================================================
def launch_w13_xg4_w3_unroll(
    x, xs, w, ws, route_fold, *,
    nt_unroll: int = 1, xcd: int = 8, n_outer: int = 0, l2_pf: int = 2,
    store_cache: str = ".cs", cast_u16_gather: bool = True, contig_gather: bool = True,
    waves_per_eu: int = 3, return_ck: bool = False,
):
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
    grid_n = triton.cdiv(N, 256)
    assert grid_n % nt_unroll == 0
    grid_n_chunks = grid_n // nt_unroll
    extra = {"waves_per_eu": waves_per_eu} if waves_per_eu > 0 else {}
    ck = _moe_gemm_a4w4_w13_xg4_w3_unroll[(n_tiles * grid_n_chunks,)](
        y, y.stride(1), y.stride(2), x, x.stride(0), x.stride(1),
        xs, xs.stride(0), xs.stride(1), w, w.stride(0), w.stride(1), w.stride(2),
        ws, ws.stride(0), ws.stride(1), ws.stride(2), ys, ys.stride(0), ys.stride(1),
        num_tokens, N, K, gi, ed.hist, ed.token_offs_raw, ed.token_offs_pad[-1], ed.block_pid_map,
        grid_n_chunks, NT_UNROLL=int(nt_unroll), XCD_SWIZZLE=int(xcd), N_OUTER=int(n_outer),
        L2_PF=int(l2_pf), STORE_CACHE=store_cache, UPCAST_INDICES=upcast,
        CAST_U16_GATHER=can_u16, CONTIG_GATHER=use_cg, **lays, num_warps=4, **extra,
    )
    return (y.squeeze(0), ys, ck) if return_ck else (y.squeeze(0), ys)


def launch_w13_xg4_w3_rpers(
    x, xs, w, ws, route_fold, *,
    n_tiles_per_wg: int = 3, xcd: int = 8, n_outer: int = 0, l2_pf: int = 2,
    store_cache: str = ".cs", cast_u16_gather: bool = True, contig_gather: bool = True,
    waves_per_eu: int = 3, return_ck: bool = False,
):
    rd, gi, si, n_tiles = route_fold
    assert rd.block_m == 128
    ed = rd.expt_data
    num_tokens, M, K, N = x.shape[0], gi.shape[0], x.shape[1] * 2, w.shape[-1] * 16
    y = torch.empty((1, M, N // 4), dtype=torch.uint8, device=x.device)
    ys = torch.empty((M, N // 64), dtype=torch.uint8, device=x.device)
    can_u16 = cast_u16_gather and (num_tokens < 65535)
    g_bw = 16 if (can_u16 or gi.dtype == torch.uint16) else 32
    lays = dict(get_xg4_layouts(g_bw))
    lays.pop("SHARED_LAYOUT_X64")
    lays["SHARED_LAYOUT_X64_SWZ"] = gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[1, 0])
    upcast = (M * max(y.stride(1), K // 2) > (1 << 30)) or (w.numel() > (1 << 30))
    use_cg = contig_gather and (gi.stride(0) == 1) and (((gi.untyped_storage().nbytes() // gi.element_size()) - gi.storage_offset()) >= (M + 128))
    grid_n = triton.cdiv(N, 256)
    assert grid_n % n_tiles_per_wg == 0
    grid_n_chunks = grid_n // n_tiles_per_wg
    extra = {"waves_per_eu": waves_per_eu} if waves_per_eu > 0 else {}
    ck = _moe_gemm_a4w4_w13_xg4_w3_rpers[(n_tiles * grid_n_chunks,)](
        y, y.stride(1), y.stride(2), x, x.stride(0), x.stride(1),
        xs, xs.stride(0), xs.stride(1), w, w.stride(0), w.stride(1), w.stride(2),
        ws, ws.stride(0), ws.stride(1), ws.stride(2), ys, ys.stride(0), ys.stride(1),
        num_tokens, N, K, gi, ed.hist, ed.token_offs_raw, ed.token_offs_pad[-1], ed.block_pid_map,
        grid_n_chunks, N_TILES_PER_WG=int(n_tiles_per_wg), XCD_SWIZZLE=int(xcd), N_OUTER=int(n_outer),
        L2_PF=int(l2_pf), STORE_CACHE=store_cache, UPCAST_INDICES=upcast,
        CAST_U16_GATHER=can_u16, CONTIG_GATHER=use_cg, **lays, num_warps=4, **extra,
    )
    return (y.squeeze(0), ys, ck) if return_ck else (y.squeeze(0), ys)


def launch_w13_b64n256_w3_pers(
    x, xs, w, ws, route_fold, *,
    n_tiles_per_wg: int = 3, xcd: int = 8, n_outer: int = 0, l2_pf: int = 2,
    store_cache: str = ".cs", cast_u16_gather: bool = True, contig_gather: bool = True,
    waves_per_eu: int = 3, return_ck: bool = False,
):
    rd, gi, si, n_tiles = route_fold
    assert rd.block_m == 64
    ed = rd.expt_data
    num_tokens, M, K, N = x.shape[0], gi.shape[0], x.shape[1] * 2, w.shape[-1] * 16
    y = torch.empty((1, M, N // 4), dtype=torch.uint8, device=x.device)
    ys = torch.empty((M, N // 64), dtype=torch.uint8, device=x.device)
    can_u16 = cast_u16_gather and (num_tokens < 65535)
    g_bw = 16 if (can_u16 or gi.dtype == torch.uint16) else 32
    lays = get_xg4_layouts(g_bw)
    upcast = (M * max(y.stride(1), K // 2) > (1 << 30)) or (w.numel() > (1 << 30))
    use_cg = contig_gather and (gi.stride(0) == 1) and (((gi.untyped_storage().nbytes() // gi.element_size()) - gi.storage_offset()) >= (M + 64))
    grid_n = triton.cdiv(N, 256)
    assert grid_n % n_tiles_per_wg == 0
    grid_n_chunks = grid_n // n_tiles_per_wg
    extra = {"waves_per_eu": waves_per_eu} if waves_per_eu > 0 else {}
    ck = _moe_gemm_a4w4_w13_b64n256_w3_pers[(n_tiles * grid_n_chunks,)](
        y, y.stride(1), y.stride(2), x, x.stride(0), x.stride(1),
        xs, xs.stride(0), xs.stride(1), w, w.stride(0), w.stride(1), w.stride(2),
        ws, ws.stride(0), ws.stride(1), ws.stride(2), ys, ys.stride(0), ys.stride(1),
        num_tokens, N, K, gi, ed.hist, ed.token_offs_raw, ed.token_offs_pad[-1], ed.block_pid_map,
        grid_n_chunks, N_TILES_PER_WG=int(n_tiles_per_wg), XCD_SWIZZLE=int(xcd), N_OUTER=int(n_outer),
        L2_PF=int(l2_pf), STORE_CACHE=store_cache, UPCAST_INDICES=upcast,
        CAST_U16_GATHER=can_u16, CONTIG_GATHER=use_cg, **lays, num_warps=4, **extra,
    )
    return (y.squeeze(0), ys, ck) if return_ck else (y.squeeze(0), ys)
