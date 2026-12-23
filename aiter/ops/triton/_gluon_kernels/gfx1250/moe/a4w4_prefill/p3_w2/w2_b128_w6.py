"""Phase 3 Wave 6 Polish (`w2_b128_w6.py`):
1. `_moe_gemm_a4w4_w2_b128_tdm_v2`: Upgrades Wave 5 champion `b128_nw4_tdm` (`V=436, L=158.0K, sp=0/0`, 2 WGs/CU!) with:
   - `STAGGER_HI=1`: **Eliminates 100% of synchronous `STORE(lo)` waits!** Keeps `hi_bf16 = (acc1*g1).to(bf16)`
     in 64 VGPRs across the N-tile boundary, overlapping `STORE(lo)` behind **2 FULL WMMAs (`acc1(k=2)` +
     `acc0(next, k=0)`)**, then draining & issuing `STORE(hi)` BEFORE `acc1(next, k=0)` is born (net ZERO
     extra LDS `158.0K` and `V <= 512` -> STILL 2 WGs/CU!).
   - `EARLY_W_REFILL=1`: Issues next `W/WS` TDM load immediately AFTER `acc0` WMMA and BEFORE `acc1` WMMA at
     `k=0, 1` (`cw/cws` are already in VGPRs -> hides `W` HBM latency behind an entire extra `acc1` WMMA!).
   - `SCHED_SEP=1`: Explicit `gl.amd.hint.sched_barrier()` separating `ds_load` bursts from `wmma_scaled`.
   - Supports `N_TILES_PER_WG` in `{2, 7, 14}`, `N_OUTER` in `{0, 1}`, `XCD_SWIZZLE`, `STORE_CACHE`, `W_L2_PF`.
2. `_moe_gemm_a4w4_w2_b128_buf_nt`: Clean `b128_v1` `buffer_store` (`L=133.0K`, 2 WGs/CU) extended with `HAS_ODD`
   (`nt=7` + `N_OUTER=1`) and `EARLY_W_REFILL=1` for definitive `tdm.async_store` vs `buffer_store` head-to-head.
"""
from __future__ import annotations

import torch
import triton
import triton.experimental.gluon.language as gl
from triton.experimental import gluon

from aiter.ops.triton._triton_kernels.common.pid_preprocessing import pid_grid, remap_xcd
from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

from ..kernels import unshuffle_weights_gfx1250, unswizzle_scales_gfx1250
from ..kernels_splitk2 import get_splitk2_layouts


@gluon.jit
def _issue_pair4(desc_a, desc_b, off_a0, off_a1, off_b0, off_b1, slot_a, slot_b):
    gl.amd.gfx1250.tdm.async_load_fused([
        (gl.amd.gfx1250.tdm.update_tensor_descriptor(desc_a, add_offsets=[off_a0, off_a1], clamp_bounds=True), slot_a, 3),
        (gl.amd.gfx1250.tdm.update_tensor_descriptor(desc_b, add_offsets=[off_b0, off_b1], clamp_bounds=True), slot_b, 12),
    ])


# ===========================================================================
# Kernel 1: BM=128, BN=256, NW=4, W_SLOTS=2, STAGGER_HI + EARLY_W_REFILL + SCHED_SEP
# LDS = 158.0 KB <= 160.0 KB -> 2 WGs/CU!
# ===========================================================================
_b128tdmv2_repr = make_kernel_repr(
    "_moe_gemm_a4w4_w2_b128_tdm_v2",
    ["N_TILES_PER_WG", "XCD_SWIZZLE", "N_OUTER", "STORE_CACHE", "W_L2_PF", "STAGGER_HI", "EARLY_W_REFILL", "SCHED_SEP"],
)


@gluon.jit(repr=_b128tdmv2_repr)
def _moe_gemm_a4w4_w2_b128_tdm_v2(
    Y, stride_y_m, stride_y_n,
    X, stride_x_m, stride_x_k,
    XMxScale, stride_x_mx_m, stride_x_mx_k,
    W, stride_w_e, stride_w_k, stride_w_n,
    WMxScale, stride_w_mx_e, stride_w_mx_k, stride_w_mx_n,
    Gammas,
    N: gl.constexpr,
    ExptHist,
    ExptOffs,
    ExptOffsSum,
    ExptData,
    grid_n_chunks,
    N_TILES_PER_WG: gl.constexpr,  # 2, 7, or 14
    XCD_SWIZZLE: gl.constexpr,
    N_OUTER: gl.constexpr,
    STORE_CACHE: gl.constexpr,
    W_L2_PF: gl.constexpr,
    STAGGER_HI: gl.constexpr,      # 0: Wave 5 exact; 1: ZERO synchronous STORE(lo) wait!
    EARLY_W_REFILL: gl.constexpr,  # 1: refill W before acc1 WMMA at k=0,1!
    SCHED_SEP: gl.constexpr,       # 1: sched_barrier between ds_load and wmma!
    WMMA_LAYOUT: gl.constexpr,
    DOT_LAYOUT_X: gl.constexpr,
    DOT_LAYOUT_W: gl.constexpr,
    DOT_LAYOUT_X_SCALES: gl.constexpr,
    DOT_LAYOUT_W_SCALES: gl.constexpr,
    SHARED_LAYOUT_X: gl.constexpr,
    SHARED_LAYOUT_W: gl.constexpr,
    SHARED_LAYOUT_X_SCALES: gl.constexpr,
    SHARED_LAYOUT_W_SCALES: gl.constexpr,
    SHARED_LAYOUT_C: gl.constexpr,
):
    BLOCK_N: gl.constexpr = 256
    K: gl.constexpr = 768
    PACKED_K: gl.constexpr = 128
    MX_K: gl.constexpr = 8
    SHUF_K_W: gl.constexpr = 128 * 16
    SHUF_N_W: gl.constexpr = 16
    SHUF_K_WS: gl.constexpr = 8 * 32
    SHUF_N_WS: gl.constexpr = 8
    N_PAIRS: gl.constexpr = N_TILES_PER_WG // 2
    HAS_ODD: gl.constexpr = (N_TILES_PER_WG % 2) == 1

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
    off_m0 = 128 * block_id
    off_m1 = off_m0 + 64
    has_hi = off_m1 < M

    x_base = X + start_m.to(gl.int64) * stride_x_m
    xs_base = XMxScale + start_m.to(gl.int64) * stride_x_mx_m
    y_base = Y + start_m.to(gl.int64) * stride_y_m
    W += expt_id.to(gl.int64) * stride_w_e
    WMxScale += expt_id.to(gl.int64) * stride_w_mx_e

    x_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=x_base, shape=(M, K // 2), strides=(stride_x_m, stride_x_k),
        block_shape=(64, PACKED_K), layout=SHARED_LAYOUT_X,
    )
    xs_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=xs_base, shape=(M, K // 32), strides=(stride_x_mx_m, stride_x_mx_k),
        block_shape=(64, MX_K), layout=SHARED_LAYOUT_X_SCALES,
    )
    w_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=W, shape=(N // 16, (K // 2) * 16), strides=(stride_w_n, stride_w_k),
        block_shape=(SHUF_N_W, SHUF_K_W), layout=SHARED_LAYOUT_W,
    )
    ws_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=WMxScale, shape=(N // 32, (K // 32) * 32), strides=(stride_w_mx_n, stride_w_mx_k),
        block_shape=(SHUF_N_WS, SHUF_K_WS), layout=SHARED_LAYOUT_W_SCALES,
    )
    y_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=y_base, shape=(M, N), strides=(stride_y_m, stride_y_n),
        block_shape=(64, BLOCK_N), layout=SHARED_LAYOUT_C,
    )

    x_lo = gl.allocate_shared_memory(x_desc.dtype, shape=[3, 64, PACKED_K], layout=SHARED_LAYOUT_X)
    x_hi = gl.allocate_shared_memory(x_desc.dtype, shape=[3, 64, PACKED_K], layout=SHARED_LAYOUT_X)
    xs_lo = gl.allocate_shared_memory(xs_desc.dtype, shape=[3, 64, MX_K], layout=SHARED_LAYOUT_X_SCALES)
    xs_hi = gl.allocate_shared_memory(xs_desc.dtype, shape=[3, 64, MX_K], layout=SHARED_LAYOUT_X_SCALES)
    w_buf = gl.allocate_shared_memory(w_desc.dtype, shape=[2, SHUF_N_W, SHUF_K_W], layout=SHARED_LAYOUT_W)
    ws_buf = gl.allocate_shared_memory(ws_desc.dtype, shape=[2, SHUF_N_WS, SHUF_K_WS], layout=SHARED_LAYOUT_W_SCALES)
    c_buf = gl.allocate_shared_memory(gl.bfloat16, shape=[64, BLOCK_N], layout=SHARED_LAYOUT_C)

    for ks in gl.static_range(3):
        _issue_pair4(x_desc, xs_desc, off_m0, ks * PACKED_K, off_m0, ks * MX_K, x_lo.index(ks), xs_lo.index(ks))
    if has_hi:
        for ks in gl.static_range(3):
            _issue_pair4(x_desc, xs_desc, off_m1, ks * PACKED_K, off_m1, ks * MX_K, x_hi.index(ks), xs_hi.index(ks))

    n0 = pid_nc * N_TILES_PER_WG
    _issue_pair4(w_desc, ws_desc, n0 * SHUF_N_W, 0, n0 * SHUF_N_WS, 0, w_buf.index(0), ws_buf.index(0))
    _issue_pair4(w_desc, ws_desc, n0 * SHUF_N_W, SHUF_K_W, n0 * SHUF_N_WS, SHUF_K_WS, w_buf.index(1), ws_buf.index(1))
    if W_L2_PF >= 1:
        gl.amd.gfx1250.tdm.prefetch(w_desc, [n0 * SHUF_N_W, 2 * SHUF_K_W])

    offs_gm_base = gl.arange(0, 64, layout=gl.SliceLayout(1, WMMA_LAYOUT))
    offs_gm0 = off_m0 + offs_gm_base
    g0 = gl.amd.gfx1250.buffer_load(Gammas + start_m, offs_gm0, mask=offs_gm0 < M, other=0.0)
    offs_gm1 = off_m1 + offs_gm_base
    g1 = gl.amd.gfx1250.buffer_load(Gammas + start_m, offs_gm1, mask=offs_gm1 < M, other=0.0)

    if STAGGER_HI == 1:
        hi_bf16 = gl.zeros((64, BLOCK_N), dtype=gl.bfloat16, layout=WMMA_LAYOUT)

        for n_pair in range(N_PAIRS):
            ne = n0 + n_pair * 2
            no = ne + 1
            ne_wn = ne * SHUF_N_W
            ne_wns = ne * SHUF_N_WS
            no_wn = no * SHUF_N_W
            no_wns = no * SHUF_N_WS
            has_prev = n_pair > 0
            prev_n = ne - 1

            # === n_even ===
            # k=0: entry [W(ne,0), STORE(prev_lo), W(ne,1)] (if has_prev) or [..., W(ne,0), W(ne,1)]
            if has_prev:
                gl.amd.gfx1250.tdm.async_wait(2)
            else:
                gl.amd.gfx1250.tdm.async_wait(1)
            cw = unshuffle_weights_gfx1250(w_buf.index(0), BLOCK_N, PACKED_K).permute((1, 0)).load(layout=DOT_LAYOUT_W)
            cws = unswizzle_scales_gfx1250(ws_buf.index(0), BLOCK_N, MX_K, 32, 4).load(layout=DOT_LAYOUT_W_SCALES)
            cx0 = x_lo.index(0).load(layout=DOT_LAYOUT_X)
            cxs0 = xs_lo.index(0).load(layout=DOT_LAYOUT_X_SCALES)
            if SCHED_SEP == 1:
                gl.amd.hint.sched_barrier()
            acc0 = gl.zeros((64, BLOCK_N), dtype=gl.float32, layout=WMMA_LAYOUT)
            acc0 = gl.amd.gfx1250.wmma_scaled(cx0, cxs0, "e2m1", cw, cws, "e2m1", acc0)
            if has_prev:
                if has_hi:
                    # Drain STORE(prev_lo) (already overlapped acc1(prev,k=2) + acc0(ne,k=0)!), launch STORE(prev_hi)!
                    gl.amd.gfx1250.tdm.async_wait(1)
                    c_buf.store(hi_bf16)
                    gl.barrier()
                    gl.amd.gfx1250.tdm.async_store(y_desc, [off_m1, BLOCK_N * prev_n], c_buf, cache_modifier=STORE_CACHE)
            if EARLY_W_REFILL == 1:
                gl.amd.hint.sched_barrier()
                if has_prev:
                    gl.amd.gfx1250.tdm.async_wait(2)
                else:
                    gl.amd.gfx1250.tdm.async_wait(1)
                _issue_pair4(w_desc, ws_desc, ne_wn, 2 * SHUF_K_W, ne_wns, 2 * SHUF_K_WS, w_buf.index(0), ws_buf.index(0))
                if W_L2_PF >= 1:
                    gl.amd.gfx1250.tdm.prefetch(w_desc, [no_wn, 2 * SHUF_K_W])
            acc1 = gl.zeros((64, BLOCK_N), dtype=gl.float32, layout=WMMA_LAYOUT)
            if has_hi:
                cx1 = x_hi.index(0).load(layout=DOT_LAYOUT_X)
                cxs1 = xs_hi.index(0).load(layout=DOT_LAYOUT_X_SCALES)
                if SCHED_SEP == 1:
                    gl.amd.hint.sched_barrier()
                acc1 = gl.amd.gfx1250.wmma_scaled(cx1, cxs1, "e2m1", cw, cws, "e2m1", acc1)
            if EARLY_W_REFILL == 0:
                gl.amd.hint.sched_barrier()
                if has_prev:
                    gl.amd.gfx1250.tdm.async_wait(2)
                else:
                    gl.amd.gfx1250.tdm.async_wait(1)
                _issue_pair4(w_desc, ws_desc, ne_wn, 2 * SHUF_K_W, ne_wns, 2 * SHUF_K_WS, w_buf.index(0), ws_buf.index(0))
                if W_L2_PF >= 1:
                    gl.amd.gfx1250.tdm.prefetch(w_desc, [no_wn, 2 * SHUF_K_W])

            # k=1: drains W(ne,1) AND STORE(prev_hi/lo) -> c_buf 100% free!
            gl.amd.gfx1250.tdm.async_wait(1)
            cw = unshuffle_weights_gfx1250(w_buf.index(1), BLOCK_N, PACKED_K).permute((1, 0)).load(layout=DOT_LAYOUT_W)
            cws = unswizzle_scales_gfx1250(ws_buf.index(1), BLOCK_N, MX_K, 32, 4).load(layout=DOT_LAYOUT_W_SCALES)
            cx0 = x_lo.index(1).load(layout=DOT_LAYOUT_X)
            cxs0 = xs_lo.index(1).load(layout=DOT_LAYOUT_X_SCALES)
            if SCHED_SEP == 1:
                gl.amd.hint.sched_barrier()
            acc0 = gl.amd.gfx1250.wmma_scaled(cx0, cxs0, "e2m1", cw, cws, "e2m1", acc0)
            if EARLY_W_REFILL == 1:
                gl.amd.hint.sched_barrier()
                gl.amd.gfx1250.tdm.async_wait(1)
                _issue_pair4(w_desc, ws_desc, no_wn, 0, no_wns, 0, w_buf.index(1), ws_buf.index(1))
            if has_hi:
                cx1 = x_hi.index(1).load(layout=DOT_LAYOUT_X)
                cxs1 = xs_hi.index(1).load(layout=DOT_LAYOUT_X_SCALES)
                if SCHED_SEP == 1:
                    gl.amd.hint.sched_barrier()
                acc1 = gl.amd.gfx1250.wmma_scaled(cx1, cxs1, "e2m1", cw, cws, "e2m1", acc1)
            if EARLY_W_REFILL == 0:
                gl.amd.hint.sched_barrier()
                gl.amd.gfx1250.tdm.async_wait(1)
                _issue_pair4(w_desc, ws_desc, no_wn, 0, no_wns, 0, w_buf.index(1), ws_buf.index(1))

            # k=2: store acc0, refill W(no,1), convert acc1->hi_bf16 with ZERO wait!
            gl.amd.gfx1250.tdm.async_wait(1)
            cw = unshuffle_weights_gfx1250(w_buf.index(0), BLOCK_N, PACKED_K).permute((1, 0)).load(layout=DOT_LAYOUT_W)
            cws = unswizzle_scales_gfx1250(ws_buf.index(0), BLOCK_N, MX_K, 32, 4).load(layout=DOT_LAYOUT_W_SCALES)
            cx0 = x_lo.index(2).load(layout=DOT_LAYOUT_X)
            cxs0 = xs_lo.index(2).load(layout=DOT_LAYOUT_X_SCALES)
            if SCHED_SEP == 1:
                gl.amd.hint.sched_barrier()
            acc0 = gl.amd.gfx1250.wmma_scaled(cx0, cxs0, "e2m1", cw, cws, "e2m1", acc0)
            c_buf.store((acc0 * g0[:, None]).to(gl.bfloat16))
            gl.barrier()
            gl.amd.gfx1250.tdm.async_store(y_desc, [off_m0, BLOCK_N * ne], c_buf, cache_modifier=STORE_CACHE)
            _issue_pair4(w_desc, ws_desc, no_wn, SHUF_K_W, no_wns, SHUF_K_WS, w_buf.index(0), ws_buf.index(0))
            if has_hi:
                cx1 = x_hi.index(2).load(layout=DOT_LAYOUT_X)
                cxs1 = xs_hi.index(2).load(layout=DOT_LAYOUT_X_SCALES)
                if SCHED_SEP == 1:
                    gl.amd.hint.sched_barrier()
                acc1 = gl.amd.gfx1250.wmma_scaled(cx1, cxs1, "e2m1", cw, cws, "e2m1", acc1)
                hi_bf16 = (acc1 * g1[:, None]).to(gl.bfloat16)

            # === n_odd ===
            has_more = (n_pair + 1) < N_PAIRS if (not HAS_ODD) else True
            nn_wn = (ne + 2) * SHUF_N_W
            nn_wns = (ne + 2) * SHUF_N_WS

            # k=0: entry [W(no,0), STORE(ne_lo), W(no,1)] (3)
            gl.amd.gfx1250.tdm.async_wait(2)
            cw = unshuffle_weights_gfx1250(w_buf.index(1), BLOCK_N, PACKED_K).permute((1, 0)).load(layout=DOT_LAYOUT_W)
            cws = unswizzle_scales_gfx1250(ws_buf.index(1), BLOCK_N, MX_K, 32, 4).load(layout=DOT_LAYOUT_W_SCALES)
            cx0 = x_lo.index(0).load(layout=DOT_LAYOUT_X)
            cxs0 = xs_lo.index(0).load(layout=DOT_LAYOUT_X_SCALES)
            if SCHED_SEP == 1:
                gl.amd.hint.sched_barrier()
            acc0 = gl.zeros((64, BLOCK_N), dtype=gl.float32, layout=WMMA_LAYOUT)
            acc0 = gl.amd.gfx1250.wmma_scaled(cx0, cxs0, "e2m1", cw, cws, "e2m1", acc0)
            if has_hi:
                gl.amd.gfx1250.tdm.async_wait(1)
                c_buf.store(hi_bf16)
                gl.barrier()
                gl.amd.gfx1250.tdm.async_store(y_desc, [off_m1, BLOCK_N * ne], c_buf, cache_modifier=STORE_CACHE)
            if EARLY_W_REFILL == 1:
                gl.amd.hint.sched_barrier()
                gl.amd.gfx1250.tdm.async_wait(2)
                _issue_pair4(w_desc, ws_desc, no_wn, 2 * SHUF_K_W, no_wns, 2 * SHUF_K_WS, w_buf.index(1), ws_buf.index(1))
                if W_L2_PF >= 1:
                    if has_more:
                        gl.amd.gfx1250.tdm.prefetch(w_desc, [nn_wn, 2 * SHUF_K_W])
            acc1 = gl.zeros((64, BLOCK_N), dtype=gl.float32, layout=WMMA_LAYOUT)
            if has_hi:
                cx1 = x_hi.index(0).load(layout=DOT_LAYOUT_X)
                cxs1 = xs_hi.index(0).load(layout=DOT_LAYOUT_X_SCALES)
                if SCHED_SEP == 1:
                    gl.amd.hint.sched_barrier()
                acc1 = gl.amd.gfx1250.wmma_scaled(cx1, cxs1, "e2m1", cw, cws, "e2m1", acc1)
            if EARLY_W_REFILL == 0:
                gl.amd.hint.sched_barrier()
                gl.amd.gfx1250.tdm.async_wait(2)
                _issue_pair4(w_desc, ws_desc, no_wn, 2 * SHUF_K_W, no_wns, 2 * SHUF_K_WS, w_buf.index(1), ws_buf.index(1))
                if W_L2_PF >= 1:
                    if has_more:
                        gl.amd.gfx1250.tdm.prefetch(w_desc, [nn_wn, 2 * SHUF_K_W])

            # k=1
            gl.amd.gfx1250.tdm.async_wait(1)
            cw = unshuffle_weights_gfx1250(w_buf.index(0), BLOCK_N, PACKED_K).permute((1, 0)).load(layout=DOT_LAYOUT_W)
            cws = unswizzle_scales_gfx1250(ws_buf.index(0), BLOCK_N, MX_K, 32, 4).load(layout=DOT_LAYOUT_W_SCALES)
            cx0 = x_lo.index(1).load(layout=DOT_LAYOUT_X)
            cxs0 = xs_lo.index(1).load(layout=DOT_LAYOUT_X_SCALES)
            if SCHED_SEP == 1:
                gl.amd.hint.sched_barrier()
            acc0 = gl.amd.gfx1250.wmma_scaled(cx0, cxs0, "e2m1", cw, cws, "e2m1", acc0)
            if EARLY_W_REFILL == 1:
                if has_more:
                    gl.amd.hint.sched_barrier()
                    gl.amd.gfx1250.tdm.async_wait(1)
                    _issue_pair4(w_desc, ws_desc, nn_wn, 0, nn_wns, 0, w_buf.index(0), ws_buf.index(0))
            if has_hi:
                cx1 = x_hi.index(1).load(layout=DOT_LAYOUT_X)
                cxs1 = xs_hi.index(1).load(layout=DOT_LAYOUT_X_SCALES)
                if SCHED_SEP == 1:
                    gl.amd.hint.sched_barrier()
                acc1 = gl.amd.gfx1250.wmma_scaled(cx1, cxs1, "e2m1", cw, cws, "e2m1", acc1)
            if EARLY_W_REFILL == 0:
                if has_more:
                    gl.amd.hint.sched_barrier()
                    gl.amd.gfx1250.tdm.async_wait(1)
                    _issue_pair4(w_desc, ws_desc, nn_wn, 0, nn_wns, 0, w_buf.index(0), ws_buf.index(0))

            # k=2
            if has_more:
                gl.amd.gfx1250.tdm.async_wait(1)
            else:
                gl.amd.gfx1250.tdm.async_wait(0)
            cw = unshuffle_weights_gfx1250(w_buf.index(1), BLOCK_N, PACKED_K).permute((1, 0)).load(layout=DOT_LAYOUT_W)
            cws = unswizzle_scales_gfx1250(ws_buf.index(1), BLOCK_N, MX_K, 32, 4).load(layout=DOT_LAYOUT_W_SCALES)
            cx0 = x_lo.index(2).load(layout=DOT_LAYOUT_X)
            cxs0 = xs_lo.index(2).load(layout=DOT_LAYOUT_X_SCALES)
            if SCHED_SEP == 1:
                gl.amd.hint.sched_barrier()
            acc0 = gl.amd.gfx1250.wmma_scaled(cx0, cxs0, "e2m1", cw, cws, "e2m1", acc0)
            c_buf.store((acc0 * g0[:, None]).to(gl.bfloat16))
            gl.barrier()
            gl.amd.gfx1250.tdm.async_store(y_desc, [off_m0, BLOCK_N * no], c_buf, cache_modifier=STORE_CACHE)
            if has_more:
                _issue_pair4(w_desc, ws_desc, nn_wn, SHUF_K_W, nn_wns, SHUF_K_WS, w_buf.index(1), ws_buf.index(1))
            if has_hi:
                cx1 = x_hi.index(2).load(layout=DOT_LAYOUT_X)
                cxs1 = xs_hi.index(2).load(layout=DOT_LAYOUT_X_SCALES)
                if SCHED_SEP == 1:
                    gl.amd.hint.sched_barrier()
                acc1 = gl.amd.gfx1250.wmma_scaled(cx1, cxs1, "e2m1", cw, cws, "e2m1", acc1)
                if has_more:
                    hi_bf16 = (acc1 * g1[:, None]).to(gl.bfloat16)
                else:
                    gl.amd.gfx1250.tdm.async_wait(0)
                    c_buf.store((acc1 * g1[:, None]).to(gl.bfloat16))
                    gl.barrier()
                    gl.amd.gfx1250.tdm.async_store(y_desc, [off_m1, BLOCK_N * no], c_buf, cache_modifier=STORE_CACHE)

        if HAS_ODD:
            nl = n0 + N_PAIRS * 2
            prev_n = nl - 1
            nl_wn = nl * SHUF_N_W
            nl_wns = nl * SHUF_N_WS

            gl.amd.gfx1250.tdm.async_wait(2)
            cw = unshuffle_weights_gfx1250(w_buf.index(0), BLOCK_N, PACKED_K).permute((1, 0)).load(layout=DOT_LAYOUT_W)
            cws = unswizzle_scales_gfx1250(ws_buf.index(0), BLOCK_N, MX_K, 32, 4).load(layout=DOT_LAYOUT_W_SCALES)
            cx0 = x_lo.index(0).load(layout=DOT_LAYOUT_X)
            cxs0 = xs_lo.index(0).load(layout=DOT_LAYOUT_X_SCALES)
            if SCHED_SEP == 1:
                gl.amd.hint.sched_barrier()
            acc0 = gl.zeros((64, BLOCK_N), dtype=gl.float32, layout=WMMA_LAYOUT)
            acc0 = gl.amd.gfx1250.wmma_scaled(cx0, cxs0, "e2m1", cw, cws, "e2m1", acc0)
            if has_hi:
                gl.amd.gfx1250.tdm.async_wait(1)
                c_buf.store(hi_bf16)
                gl.barrier()
                gl.amd.gfx1250.tdm.async_store(y_desc, [off_m1, BLOCK_N * prev_n], c_buf, cache_modifier=STORE_CACHE)
            if EARLY_W_REFILL == 1:
                gl.amd.hint.sched_barrier()
                gl.amd.gfx1250.tdm.async_wait(2)
                _issue_pair4(w_desc, ws_desc, nl_wn, 2 * SHUF_K_W, nl_wns, 2 * SHUF_K_WS, w_buf.index(0), ws_buf.index(0))
            acc1 = gl.zeros((64, BLOCK_N), dtype=gl.float32, layout=WMMA_LAYOUT)
            if has_hi:
                cx1 = x_hi.index(0).load(layout=DOT_LAYOUT_X)
                cxs1 = xs_hi.index(0).load(layout=DOT_LAYOUT_X_SCALES)
                if SCHED_SEP == 1:
                    gl.amd.hint.sched_barrier()
                acc1 = gl.amd.gfx1250.wmma_scaled(cx1, cxs1, "e2m1", cw, cws, "e2m1", acc1)
            if EARLY_W_REFILL == 0:
                gl.amd.hint.sched_barrier()
                gl.amd.gfx1250.tdm.async_wait(2)
                _issue_pair4(w_desc, ws_desc, nl_wn, 2 * SHUF_K_W, nl_wns, 2 * SHUF_K_WS, w_buf.index(0), ws_buf.index(0))

            gl.amd.gfx1250.tdm.async_wait(1)
            cw = unshuffle_weights_gfx1250(w_buf.index(1), BLOCK_N, PACKED_K).permute((1, 0)).load(layout=DOT_LAYOUT_W)
            cws = unswizzle_scales_gfx1250(ws_buf.index(1), BLOCK_N, MX_K, 32, 4).load(layout=DOT_LAYOUT_W_SCALES)
            cx0 = x_lo.index(1).load(layout=DOT_LAYOUT_X)
            cxs0 = xs_lo.index(1).load(layout=DOT_LAYOUT_X_SCALES)
            if SCHED_SEP == 1:
                gl.amd.hint.sched_barrier()
            acc0 = gl.amd.gfx1250.wmma_scaled(cx0, cxs0, "e2m1", cw, cws, "e2m1", acc0)
            if has_hi:
                cx1 = x_hi.index(1).load(layout=DOT_LAYOUT_X)
                cxs1 = xs_hi.index(1).load(layout=DOT_LAYOUT_X_SCALES)
                if SCHED_SEP == 1:
                    gl.amd.hint.sched_barrier()
                acc1 = gl.amd.gfx1250.wmma_scaled(cx1, cxs1, "e2m1", cw, cws, "e2m1", acc1)

            gl.amd.gfx1250.tdm.async_wait(0)
            cw = unshuffle_weights_gfx1250(w_buf.index(0), BLOCK_N, PACKED_K).permute((1, 0)).load(layout=DOT_LAYOUT_W)
            cws = unswizzle_scales_gfx1250(ws_buf.index(0), BLOCK_N, MX_K, 32, 4).load(layout=DOT_LAYOUT_W_SCALES)
            cx0 = x_lo.index(2).load(layout=DOT_LAYOUT_X)
            cxs0 = xs_lo.index(2).load(layout=DOT_LAYOUT_X_SCALES)
            if SCHED_SEP == 1:
                gl.amd.hint.sched_barrier()
            acc0 = gl.amd.gfx1250.wmma_scaled(cx0, cxs0, "e2m1", cw, cws, "e2m1", acc0)
            c_buf.store((acc0 * g0[:, None]).to(gl.bfloat16))
            gl.barrier()
            gl.amd.gfx1250.tdm.async_store(y_desc, [off_m0, BLOCK_N * nl], c_buf, cache_modifier=STORE_CACHE)
            if has_hi:
                cx1 = x_hi.index(2).load(layout=DOT_LAYOUT_X)
                cxs1 = xs_hi.index(2).load(layout=DOT_LAYOUT_X_SCALES)
                if SCHED_SEP == 1:
                    gl.amd.hint.sched_barrier()
                acc1 = gl.amd.gfx1250.wmma_scaled(cx1, cxs1, "e2m1", cw, cws, "e2m1", acc1)
                gl.amd.gfx1250.tdm.async_wait(0)
                c_buf.store((acc1 * g1[:, None]).to(gl.bfloat16))
                gl.barrier()
                gl.amd.gfx1250.tdm.async_store(y_desc, [off_m1, BLOCK_N * nl], c_buf, cache_modifier=STORE_CACHE)

        gl.amd.gfx1250.tdm.async_wait(0)
        return

    # === STAGGER_HI == 0 (Wave 5 proven schedule + optional EARLY_W_REFILL & SCHED_SEP) ===
    for n_pair in range(N_PAIRS):
        ne = n0 + n_pair * 2
        no = ne + 1
        ne_wn = ne * SHUF_N_W
        ne_wns = ne * SHUF_N_WS
        no_wn = no * SHUF_N_W
        no_wns = no * SHUF_N_WS
        has_prev = n_pair > 0

        # === n_even ===
        if has_prev:
            gl.amd.gfx1250.tdm.async_wait(2)
        else:
            gl.amd.gfx1250.tdm.async_wait(1)
        cw = unshuffle_weights_gfx1250(w_buf.index(0), BLOCK_N, PACKED_K).permute((1, 0)).load(layout=DOT_LAYOUT_W)
        cws = unswizzle_scales_gfx1250(ws_buf.index(0), BLOCK_N, MX_K, 32, 4).load(layout=DOT_LAYOUT_W_SCALES)
        cx0 = x_lo.index(0).load(layout=DOT_LAYOUT_X)
        cxs0 = xs_lo.index(0).load(layout=DOT_LAYOUT_X_SCALES)
        if SCHED_SEP == 1:
            gl.amd.hint.sched_barrier()
        acc0 = gl.zeros((64, BLOCK_N), dtype=gl.float32, layout=WMMA_LAYOUT)
        acc1 = gl.zeros((64, BLOCK_N), dtype=gl.float32, layout=WMMA_LAYOUT)
        acc0 = gl.amd.gfx1250.wmma_scaled(cx0, cxs0, "e2m1", cw, cws, "e2m1", acc0)
        if EARLY_W_REFILL == 1:
            gl.amd.hint.sched_barrier()
            if has_prev:
                gl.amd.gfx1250.tdm.async_wait(2)
            else:
                gl.amd.gfx1250.tdm.async_wait(1)
            _issue_pair4(w_desc, ws_desc, ne_wn, 2 * SHUF_K_W, ne_wns, 2 * SHUF_K_WS, w_buf.index(0), ws_buf.index(0))
            if W_L2_PF >= 1:
                gl.amd.gfx1250.tdm.prefetch(w_desc, [no_wn, 2 * SHUF_K_W])
        if has_hi:
            cx1 = x_hi.index(0).load(layout=DOT_LAYOUT_X)
            cxs1 = xs_hi.index(0).load(layout=DOT_LAYOUT_X_SCALES)
            if SCHED_SEP == 1:
                gl.amd.hint.sched_barrier()
            acc1 = gl.amd.gfx1250.wmma_scaled(cx1, cxs1, "e2m1", cw, cws, "e2m1", acc1)
        if EARLY_W_REFILL == 0:
            gl.amd.hint.sched_barrier()
            if has_prev:
                gl.amd.gfx1250.tdm.async_wait(2)
            else:
                gl.amd.gfx1250.tdm.async_wait(1)
            _issue_pair4(w_desc, ws_desc, ne_wn, 2 * SHUF_K_W, ne_wns, 2 * SHUF_K_WS, w_buf.index(0), ws_buf.index(0))
            if W_L2_PF >= 1:
                gl.amd.gfx1250.tdm.prefetch(w_desc, [no_wn, 2 * SHUF_K_W])

        gl.amd.gfx1250.tdm.async_wait(1)
        cw = unshuffle_weights_gfx1250(w_buf.index(1), BLOCK_N, PACKED_K).permute((1, 0)).load(layout=DOT_LAYOUT_W)
        cws = unswizzle_scales_gfx1250(ws_buf.index(1), BLOCK_N, MX_K, 32, 4).load(layout=DOT_LAYOUT_W_SCALES)
        cx0 = x_lo.index(1).load(layout=DOT_LAYOUT_X)
        cxs0 = xs_lo.index(1).load(layout=DOT_LAYOUT_X_SCALES)
        if SCHED_SEP == 1:
            gl.amd.hint.sched_barrier()
        acc0 = gl.amd.gfx1250.wmma_scaled(cx0, cxs0, "e2m1", cw, cws, "e2m1", acc0)
        if EARLY_W_REFILL == 1:
            gl.amd.hint.sched_barrier()
            gl.amd.gfx1250.tdm.async_wait(1)
            _issue_pair4(w_desc, ws_desc, no_wn, 0, no_wns, 0, w_buf.index(1), ws_buf.index(1))
        if has_hi:
            cx1 = x_hi.index(1).load(layout=DOT_LAYOUT_X)
            cxs1 = xs_hi.index(1).load(layout=DOT_LAYOUT_X_SCALES)
            if SCHED_SEP == 1:
                gl.amd.hint.sched_barrier()
            acc1 = gl.amd.gfx1250.wmma_scaled(cx1, cxs1, "e2m1", cw, cws, "e2m1", acc1)
        if EARLY_W_REFILL == 0:
            gl.amd.hint.sched_barrier()
            gl.amd.gfx1250.tdm.async_wait(1)
            _issue_pair4(w_desc, ws_desc, no_wn, 0, no_wns, 0, w_buf.index(1), ws_buf.index(1))

        gl.amd.gfx1250.tdm.async_wait(1)
        cw = unshuffle_weights_gfx1250(w_buf.index(0), BLOCK_N, PACKED_K).permute((1, 0)).load(layout=DOT_LAYOUT_W)
        cws = unswizzle_scales_gfx1250(ws_buf.index(0), BLOCK_N, MX_K, 32, 4).load(layout=DOT_LAYOUT_W_SCALES)
        cx0 = x_lo.index(2).load(layout=DOT_LAYOUT_X)
        cxs0 = xs_lo.index(2).load(layout=DOT_LAYOUT_X_SCALES)
        if SCHED_SEP == 1:
            gl.amd.hint.sched_barrier()
        acc0 = gl.amd.gfx1250.wmma_scaled(cx0, cxs0, "e2m1", cw, cws, "e2m1", acc0)
        c_buf.store((acc0 * g0[:, None]).to(gl.bfloat16))
        gl.barrier()
        gl.amd.gfx1250.tdm.async_store(y_desc, [off_m0, BLOCK_N * ne], c_buf, cache_modifier=STORE_CACHE)
        _issue_pair4(w_desc, ws_desc, no_wn, SHUF_K_W, no_wns, SHUF_K_WS, w_buf.index(0), ws_buf.index(0))
        if has_hi:
            cx1 = x_hi.index(2).load(layout=DOT_LAYOUT_X)
            cxs1 = xs_hi.index(2).load(layout=DOT_LAYOUT_X_SCALES)
            if SCHED_SEP == 1:
                gl.amd.hint.sched_barrier()
            acc1 = gl.amd.gfx1250.wmma_scaled(cx1, cxs1, "e2m1", cw, cws, "e2m1", acc1)
            gl.amd.gfx1250.tdm.async_wait(1)
            c_buf.store((acc1 * g1[:, None]).to(gl.bfloat16))
            gl.barrier()
            gl.amd.gfx1250.tdm.async_store(y_desc, [off_m1, BLOCK_N * ne], c_buf, cache_modifier=STORE_CACHE)

        # === n_odd ===
        has_more = (n_pair + 1) < N_PAIRS if (not HAS_ODD) else True
        nn_wn = (ne + 2) * SHUF_N_W
        nn_wns = (ne + 2) * SHUF_N_WS

        gl.amd.gfx1250.tdm.async_wait(2)
        cw = unshuffle_weights_gfx1250(w_buf.index(1), BLOCK_N, PACKED_K).permute((1, 0)).load(layout=DOT_LAYOUT_W)
        cws = unswizzle_scales_gfx1250(ws_buf.index(1), BLOCK_N, MX_K, 32, 4).load(layout=DOT_LAYOUT_W_SCALES)
        cx0 = x_lo.index(0).load(layout=DOT_LAYOUT_X)
        cxs0 = xs_lo.index(0).load(layout=DOT_LAYOUT_X_SCALES)
        if SCHED_SEP == 1:
            gl.amd.hint.sched_barrier()
        acc0 = gl.zeros((64, BLOCK_N), dtype=gl.float32, layout=WMMA_LAYOUT)
        acc1 = gl.zeros((64, BLOCK_N), dtype=gl.float32, layout=WMMA_LAYOUT)
        acc0 = gl.amd.gfx1250.wmma_scaled(cx0, cxs0, "e2m1", cw, cws, "e2m1", acc0)
        if EARLY_W_REFILL == 1:
            gl.amd.hint.sched_barrier()
            gl.amd.gfx1250.tdm.async_wait(2)
            _issue_pair4(w_desc, ws_desc, no_wn, 2 * SHUF_K_W, no_wns, 2 * SHUF_K_WS, w_buf.index(1), ws_buf.index(1))
            if W_L2_PF >= 1:
                if has_more:
                    gl.amd.gfx1250.tdm.prefetch(w_desc, [nn_wn, 2 * SHUF_K_W])
        if has_hi:
            cx1 = x_hi.index(0).load(layout=DOT_LAYOUT_X)
            cxs1 = xs_hi.index(0).load(layout=DOT_LAYOUT_X_SCALES)
            if SCHED_SEP == 1:
                gl.amd.hint.sched_barrier()
            acc1 = gl.amd.gfx1250.wmma_scaled(cx1, cxs1, "e2m1", cw, cws, "e2m1", acc1)
        if EARLY_W_REFILL == 0:
            gl.amd.hint.sched_barrier()
            gl.amd.gfx1250.tdm.async_wait(2)
            _issue_pair4(w_desc, ws_desc, no_wn, 2 * SHUF_K_W, no_wns, 2 * SHUF_K_WS, w_buf.index(1), ws_buf.index(1))
            if W_L2_PF >= 1:
                if has_more:
                    gl.amd.gfx1250.tdm.prefetch(w_desc, [nn_wn, 2 * SHUF_K_W])

        gl.amd.gfx1250.tdm.async_wait(1)
        cw = unshuffle_weights_gfx1250(w_buf.index(0), BLOCK_N, PACKED_K).permute((1, 0)).load(layout=DOT_LAYOUT_W)
        cws = unswizzle_scales_gfx1250(ws_buf.index(0), BLOCK_N, MX_K, 32, 4).load(layout=DOT_LAYOUT_W_SCALES)
        cx0 = x_lo.index(1).load(layout=DOT_LAYOUT_X)
        cxs0 = xs_lo.index(1).load(layout=DOT_LAYOUT_X_SCALES)
        if SCHED_SEP == 1:
            gl.amd.hint.sched_barrier()
        acc0 = gl.amd.gfx1250.wmma_scaled(cx0, cxs0, "e2m1", cw, cws, "e2m1", acc0)
        if EARLY_W_REFILL == 1:
            if has_more:
                gl.amd.hint.sched_barrier()
                gl.amd.gfx1250.tdm.async_wait(1)
                _issue_pair4(w_desc, ws_desc, nn_wn, 0, nn_wns, 0, w_buf.index(0), ws_buf.index(0))
        if has_hi:
            cx1 = x_hi.index(1).load(layout=DOT_LAYOUT_X)
            cxs1 = xs_hi.index(1).load(layout=DOT_LAYOUT_X_SCALES)
            if SCHED_SEP == 1:
                gl.amd.hint.sched_barrier()
            acc1 = gl.amd.gfx1250.wmma_scaled(cx1, cxs1, "e2m1", cw, cws, "e2m1", acc1)
        if EARLY_W_REFILL == 0:
            if has_more:
                gl.amd.hint.sched_barrier()
                gl.amd.gfx1250.tdm.async_wait(1)
                _issue_pair4(w_desc, ws_desc, nn_wn, 0, nn_wns, 0, w_buf.index(0), ws_buf.index(0))

        if has_more:
            gl.amd.gfx1250.tdm.async_wait(1)
        else:
            gl.amd.gfx1250.tdm.async_wait(0)
        cw = unshuffle_weights_gfx1250(w_buf.index(1), BLOCK_N, PACKED_K).permute((1, 0)).load(layout=DOT_LAYOUT_W)
        cws = unswizzle_scales_gfx1250(ws_buf.index(1), BLOCK_N, MX_K, 32, 4).load(layout=DOT_LAYOUT_W_SCALES)
        cx0 = x_lo.index(2).load(layout=DOT_LAYOUT_X)
        cxs0 = xs_lo.index(2).load(layout=DOT_LAYOUT_X_SCALES)
        if SCHED_SEP == 1:
            gl.amd.hint.sched_barrier()
        acc0 = gl.amd.gfx1250.wmma_scaled(cx0, cxs0, "e2m1", cw, cws, "e2m1", acc0)
        c_buf.store((acc0 * g0[:, None]).to(gl.bfloat16))
        gl.barrier()
        gl.amd.gfx1250.tdm.async_store(y_desc, [off_m0, BLOCK_N * no], c_buf, cache_modifier=STORE_CACHE)
        if has_more:
            _issue_pair4(w_desc, ws_desc, nn_wn, SHUF_K_W, nn_wns, SHUF_K_WS, w_buf.index(1), ws_buf.index(1))
        if has_hi:
            cx1 = x_hi.index(2).load(layout=DOT_LAYOUT_X)
            cxs1 = xs_hi.index(2).load(layout=DOT_LAYOUT_X_SCALES)
            if SCHED_SEP == 1:
                gl.amd.hint.sched_barrier()
            acc1 = gl.amd.gfx1250.wmma_scaled(cx1, cxs1, "e2m1", cw, cws, "e2m1", acc1)
            if has_more:
                gl.amd.gfx1250.tdm.async_wait(1)
            else:
                gl.amd.gfx1250.tdm.async_wait(0)
            c_buf.store((acc1 * g1[:, None]).to(gl.bfloat16))
            gl.barrier()
            gl.amd.gfx1250.tdm.async_store(y_desc, [off_m1, BLOCK_N * no], c_buf, cache_modifier=STORE_CACHE)

    if HAS_ODD:
        nl = n0 + N_PAIRS * 2
        nl_wn = nl * SHUF_N_W
        nl_wns = nl * SHUF_N_WS

        gl.amd.gfx1250.tdm.async_wait(2)
        cw = unshuffle_weights_gfx1250(w_buf.index(0), BLOCK_N, PACKED_K).permute((1, 0)).load(layout=DOT_LAYOUT_W)
        cws = unswizzle_scales_gfx1250(ws_buf.index(0), BLOCK_N, MX_K, 32, 4).load(layout=DOT_LAYOUT_W_SCALES)
        cx0 = x_lo.index(0).load(layout=DOT_LAYOUT_X)
        cxs0 = xs_lo.index(0).load(layout=DOT_LAYOUT_X_SCALES)
        if SCHED_SEP == 1:
            gl.amd.hint.sched_barrier()
        acc0 = gl.zeros((64, BLOCK_N), dtype=gl.float32, layout=WMMA_LAYOUT)
        acc1 = gl.zeros((64, BLOCK_N), dtype=gl.float32, layout=WMMA_LAYOUT)
        acc0 = gl.amd.gfx1250.wmma_scaled(cx0, cxs0, "e2m1", cw, cws, "e2m1", acc0)
        if EARLY_W_REFILL == 1:
            gl.amd.hint.sched_barrier()
            gl.amd.gfx1250.tdm.async_wait(2)
            _issue_pair4(w_desc, ws_desc, nl_wn, 2 * SHUF_K_W, nl_wns, 2 * SHUF_K_WS, w_buf.index(0), ws_buf.index(0))
        if has_hi:
            cx1 = x_hi.index(0).load(layout=DOT_LAYOUT_X)
            cxs1 = xs_hi.index(0).load(layout=DOT_LAYOUT_X_SCALES)
            if SCHED_SEP == 1:
                gl.amd.hint.sched_barrier()
            acc1 = gl.amd.gfx1250.wmma_scaled(cx1, cxs1, "e2m1", cw, cws, "e2m1", acc1)
        if EARLY_W_REFILL == 0:
            gl.amd.hint.sched_barrier()
            gl.amd.gfx1250.tdm.async_wait(2)
            _issue_pair4(w_desc, ws_desc, nl_wn, 2 * SHUF_K_W, nl_wns, 2 * SHUF_K_WS, w_buf.index(0), ws_buf.index(0))

        gl.amd.gfx1250.tdm.async_wait(1)
        cw = unshuffle_weights_gfx1250(w_buf.index(1), BLOCK_N, PACKED_K).permute((1, 0)).load(layout=DOT_LAYOUT_W)
        cws = unswizzle_scales_gfx1250(ws_buf.index(1), BLOCK_N, MX_K, 32, 4).load(layout=DOT_LAYOUT_W_SCALES)
        cx0 = x_lo.index(1).load(layout=DOT_LAYOUT_X)
        cxs0 = xs_lo.index(1).load(layout=DOT_LAYOUT_X_SCALES)
        if SCHED_SEP == 1:
            gl.amd.hint.sched_barrier()
        acc0 = gl.amd.gfx1250.wmma_scaled(cx0, cxs0, "e2m1", cw, cws, "e2m1", acc0)
        if has_hi:
            cx1 = x_hi.index(1).load(layout=DOT_LAYOUT_X)
            cxs1 = xs_hi.index(1).load(layout=DOT_LAYOUT_X_SCALES)
            if SCHED_SEP == 1:
                gl.amd.hint.sched_barrier()
            acc1 = gl.amd.gfx1250.wmma_scaled(cx1, cxs1, "e2m1", cw, cws, "e2m1", acc1)

        gl.amd.gfx1250.tdm.async_wait(0)
        cw = unshuffle_weights_gfx1250(w_buf.index(0), BLOCK_N, PACKED_K).permute((1, 0)).load(layout=DOT_LAYOUT_W)
        cws = unswizzle_scales_gfx1250(ws_buf.index(0), BLOCK_N, MX_K, 32, 4).load(layout=DOT_LAYOUT_W_SCALES)
        cx0 = x_lo.index(2).load(layout=DOT_LAYOUT_X)
        cxs0 = xs_lo.index(2).load(layout=DOT_LAYOUT_X_SCALES)
        if SCHED_SEP == 1:
            gl.amd.hint.sched_barrier()
        acc0 = gl.amd.gfx1250.wmma_scaled(cx0, cxs0, "e2m1", cw, cws, "e2m1", acc0)
        c_buf.store((acc0 * g0[:, None]).to(gl.bfloat16))
        gl.barrier()
        gl.amd.gfx1250.tdm.async_store(y_desc, [off_m0, BLOCK_N * nl], c_buf, cache_modifier=STORE_CACHE)
        if has_hi:
            cx1 = x_hi.index(2).load(layout=DOT_LAYOUT_X)
            cxs1 = xs_hi.index(2).load(layout=DOT_LAYOUT_X_SCALES)
            if SCHED_SEP == 1:
                gl.amd.hint.sched_barrier()
            acc1 = gl.amd.gfx1250.wmma_scaled(cx1, cxs1, "e2m1", cw, cws, "e2m1", acc1)
            gl.amd.gfx1250.tdm.async_wait(0)
            c_buf.store((acc1 * g1[:, None]).to(gl.bfloat16))
            gl.barrier()
            gl.amd.gfx1250.tdm.async_store(y_desc, [off_m1, BLOCK_N * nl], c_buf, cache_modifier=STORE_CACHE)

    gl.amd.gfx1250.tdm.async_wait(0)


def launch_w2_b128_tdm_v2(
    x, xs, w, ws, route_fold_128, *,
    n_tiles_per_wg: int = 7, xcd: int = 8, n_outer: int = 1,
    store_cache: str = ".cs", w_l2_pf: int = 1,
    stagger_hi: int = 0, early_w_refill: int = 0, sched_sep: int = 0,
    return_ck: bool = False, y_out=None,
):
    rd, _, _, n_tiles = route_fold_128
    assert rd.block_m == 128
    ed = rd.expt_data
    M = x.shape[0]
    N = w.shape[-1] * 16
    grid_n = N // 256
    assert grid_n % n_tiles_per_wg == 0
    grid_n_chunks = grid_n // n_tiles_per_wg

    y = y_out if y_out is not None else torch.empty((1, M, N), dtype=torch.bfloat16, device=x.device)
    lays = dict(get_splitk2_layouts(64, 0, 256, 256, False, 4, False, 0, 0))
    lays["SHARED_LAYOUT_X_SCALES"] = gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[1, 0])
    shared_c = gl.PaddedSharedLayout.with_identity_for([[256, 8]], [64, 256], [1, 0])

    ck = _moe_gemm_a4w4_w2_b128_tdm_v2[(n_tiles * grid_n_chunks,)](
        y, y.stride(1), y.stride(2),
        x, x.stride(0), x.stride(1),
        xs, xs.stride(0), xs.stride(1),
        w, w.stride(0), w.stride(1), w.stride(2),
        ws, ws.stride(0), ws.stride(1), ws.stride(2),
        rd.gate_scal, N,
        ed.hist, ed.token_offs_raw, ed.token_offs_pad[-1], ed.block_pid_map,
        grid_n_chunks,
        N_TILES_PER_WG=n_tiles_per_wg, XCD_SWIZZLE=xcd, N_OUTER=n_outer,
        STORE_CACHE=store_cache, W_L2_PF=int(w_l2_pf),
        STAGGER_HI=int(stagger_hi), EARLY_W_REFILL=int(early_w_refill), SCHED_SEP=int(sched_sep),
        WMMA_LAYOUT=lays["WMMA_LAYOUT"],
        DOT_LAYOUT_X=lays["DOT_LAYOUT_X"],
        DOT_LAYOUT_W=lays["DOT_LAYOUT_W"],
        DOT_LAYOUT_X_SCALES=lays["DOT_LAYOUT_X_SCALES"],
        DOT_LAYOUT_W_SCALES=lays["DOT_LAYOUT_W_SCALES"],
        SHARED_LAYOUT_X=lays["SHARED_LAYOUT_X"],
        SHARED_LAYOUT_W=lays["SHARED_LAYOUT_W"],
        SHARED_LAYOUT_X_SCALES=lays["SHARED_LAYOUT_X_SCALES"],
        SHARED_LAYOUT_W_SCALES=lays["SHARED_LAYOUT_W_SCALES"],
        SHARED_LAYOUT_C=shared_c,
        num_warps=4,
    )
    return (y, ck) if return_ck else y


def launch_w2_b128_tdm_auto(
    mid_q, mid_s, w2, w2_scale, rf128, num_tokens: int | None = None, *,
    return_ck: bool = False, y_out=None,
):
    """Locked Phase 3 production W2 A4W4 launcher (100% BITWISE_EXACT, 0 CPU syncs, single BM=128 map).

    Selects between the two Wave 6 GPU 0-verified `b128_nw4_tdm_v2` champions (`V<=502, L=158.0K, sp=0/0`):
      - `tdm7_l2_x16` (`nt=7, stagger_hi=0, early_w_refill=0, xcd=16, n_outer=1, .cs`):
          `3200 < num_tokens < 3800` (M=3500: 120.5 us = 90.0%) and
          `4608 < num_tokens < 12000` (M=7147..8192 uniform & skewed/L1real: 70-84.4% roof).
      - `tdm14_stag`  (`nt=14, stagger_hi=1, early_w_refill=1, xcd=8, n_outer=0, .cs`):
          `num_tokens <= 3200` (M=1707..2906: 90.5-94.4% roof),
          `3800 <= num_tokens <= 4608` (M=4096: 126.2 us = 89.5% roof), and
          `num_tokens >= 12000` (M=16384: 300.6 us = 68.5% roof, -25.2 us vs baseline).
    """
    if num_tokens is None:
        num_tokens = mid_q.shape[0] // 16
    if (3200 < num_tokens < 3800) or (4608 < num_tokens < 12000):
        return launch_w2_b128_tdm_v2(
            mid_q, mid_s, w2, w2_scale, rf128,
            n_tiles_per_wg=7, xcd=16, n_outer=1, store_cache=".cs",
            w_l2_pf=1, stagger_hi=0, early_w_refill=0, sched_sep=0,
            return_ck=return_ck, y_out=y_out,
        )
    return launch_w2_b128_tdm_v2(
        mid_q, mid_s, w2, w2_scale, rf128,
        n_tiles_per_wg=14, xcd=8, n_outer=0, store_cache=".cs",
        w_l2_pf=1, stagger_hi=1, early_w_refill=1, sched_sep=0,
        return_ck=return_ck, y_out=y_out,
    )


# ===========================================================================
# Kernel 2: Clean BM=128 buffer_store (`L=133K`, 2 WGs/CU) with `HAS_ODD` (`nt=7`) + `EARLY_W_REFILL`!
# Direct head-to-head vs `tdm.async_store` at `nt=7, N_OUTER=1`!
# ===========================================================================
_b128buf_repr = make_kernel_repr(
    "_moe_gemm_a4w4_w2_b128_buf_nt",
    ["N_TILES_PER_WG", "XCD_SWIZZLE", "N_OUTER", "STORE_CACHE", "W_L2_PF", "EARLY_W_REFILL"],
)


@gluon.jit(repr=_b128buf_repr)
def _moe_gemm_a4w4_w2_b128_buf_nt(
    Y, stride_y_m, stride_y_n,
    X, stride_x_m, stride_x_k,
    XMxScale, stride_x_mx_m, stride_x_mx_k,
    W, stride_w_e, stride_w_k, stride_w_n,
    WMxScale, stride_w_mx_e, stride_w_mx_k, stride_w_mx_n,
    Gammas,
    N: gl.constexpr,
    ExptHist,
    ExptOffs,
    ExptOffsSum,
    ExptData,
    grid_n_chunks,
    N_TILES_PER_WG: gl.constexpr,  # 2, 7, or 14
    XCD_SWIZZLE: gl.constexpr,
    N_OUTER: gl.constexpr,
    STORE_CACHE: gl.constexpr,
    W_L2_PF: gl.constexpr,
    EARLY_W_REFILL: gl.constexpr,
    WMMA_LAYOUT: gl.constexpr,
    DOT_LAYOUT_X: gl.constexpr,
    DOT_LAYOUT_W: gl.constexpr,
    DOT_LAYOUT_X_SCALES: gl.constexpr,
    DOT_LAYOUT_W_SCALES: gl.constexpr,
    SHARED_LAYOUT_X: gl.constexpr,
    SHARED_LAYOUT_W: gl.constexpr,
    SHARED_LAYOUT_X_SCALES: gl.constexpr,
    SHARED_LAYOUT_W_SCALES: gl.constexpr,
):
    BLOCK_N: gl.constexpr = 256
    K: gl.constexpr = 768
    PACKED_K: gl.constexpr = 128
    MX_K: gl.constexpr = 8
    SHUF_K_W: gl.constexpr = 128 * 16
    SHUF_N_W: gl.constexpr = 16
    SHUF_K_WS: gl.constexpr = 8 * 32
    SHUF_N_WS: gl.constexpr = 8
    N_PAIRS: gl.constexpr = N_TILES_PER_WG // 2
    HAS_ODD: gl.constexpr = (N_TILES_PER_WG % 2) == 1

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
    off_m0 = 128 * block_id
    off_m1 = off_m0 + 64
    has_hi = off_m1 < M

    x_base = X + start_m.to(gl.int64) * stride_x_m
    xs_base = XMxScale + start_m.to(gl.int64) * stride_x_mx_m
    y_base = Y + start_m.to(gl.int64) * stride_y_m
    W += expt_id.to(gl.int64) * stride_w_e
    WMxScale += expt_id.to(gl.int64) * stride_w_mx_e

    x_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=x_base, shape=(M, K // 2), strides=(stride_x_m, stride_x_k),
        block_shape=(64, PACKED_K), layout=SHARED_LAYOUT_X,
    )
    xs_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=xs_base, shape=(M, K // 32), strides=(stride_x_mx_m, stride_x_mx_k),
        block_shape=(64, MX_K), layout=SHARED_LAYOUT_X_SCALES,
    )
    w_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=W, shape=(N // 16, (K // 2) * 16), strides=(stride_w_n, stride_w_k),
        block_shape=(SHUF_N_W, SHUF_K_W), layout=SHARED_LAYOUT_W,
    )
    ws_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=WMxScale, shape=(N // 32, (K // 32) * 32), strides=(stride_w_mx_n, stride_w_mx_k),
        block_shape=(SHUF_N_WS, SHUF_K_WS), layout=SHARED_LAYOUT_W_SCALES,
    )

    x_lo = gl.allocate_shared_memory(x_desc.dtype, shape=[3, 64, PACKED_K], layout=SHARED_LAYOUT_X)
    x_hi = gl.allocate_shared_memory(x_desc.dtype, shape=[3, 64, PACKED_K], layout=SHARED_LAYOUT_X)
    xs_lo = gl.allocate_shared_memory(xs_desc.dtype, shape=[3, 64, MX_K], layout=SHARED_LAYOUT_X_SCALES)
    xs_hi = gl.allocate_shared_memory(xs_desc.dtype, shape=[3, 64, MX_K], layout=SHARED_LAYOUT_X_SCALES)
    w_buf = gl.allocate_shared_memory(w_desc.dtype, shape=[2, SHUF_N_W, SHUF_K_W], layout=SHARED_LAYOUT_W)
    ws_buf = gl.allocate_shared_memory(ws_desc.dtype, shape=[2, SHUF_N_WS, SHUF_K_WS], layout=SHARED_LAYOUT_W_SCALES)

    for ks in gl.static_range(3):
        _issue_pair4(x_desc, xs_desc, off_m0, ks * PACKED_K, off_m0, ks * MX_K, x_lo.index(ks), xs_lo.index(ks))
    if has_hi:
        for ks in gl.static_range(3):
            _issue_pair4(x_desc, xs_desc, off_m1, ks * PACKED_K, off_m1, ks * MX_K, x_hi.index(ks), xs_hi.index(ks))

    n0 = pid_nc * N_TILES_PER_WG
    _issue_pair4(w_desc, ws_desc, n0 * SHUF_N_W, 0, n0 * SHUF_N_WS, 0, w_buf.index(0), ws_buf.index(0))
    _issue_pair4(w_desc, ws_desc, n0 * SHUF_N_W, SHUF_K_W, n0 * SHUF_N_WS, SHUF_K_WS, w_buf.index(1), ws_buf.index(1))
    if W_L2_PF >= 1:
        gl.amd.gfx1250.tdm.prefetch(w_desc, [n0 * SHUF_N_W, 2 * SHUF_K_W])

    offs_gm_base = gl.arange(0, 64, layout=gl.SliceLayout(1, WMMA_LAYOUT))
    offs_gm0 = off_m0 + offs_gm_base
    g0 = gl.amd.gfx1250.buffer_load(Gammas + start_m, offs_gm0, mask=offs_gm0 < M, other=0.0)
    offs_gm1 = off_m1 + offs_gm_base
    g1 = gl.amd.gfx1250.buffer_load(Gammas + start_m, offs_gm1, mask=offs_gm1 < M, other=0.0)

    ST_LAYOUT: gl.constexpr = gl.BlockedLayout([1, 8], [1, 32], [4, 1], [1, 0])
    offs_om_base = gl.arange(0, 64, layout=gl.SliceLayout(1, ST_LAYOUT))
    offs_om0 = off_m0 + offs_om_base
    offs_om1 = off_m1 + offs_om_base
    mask_om0 = (offs_om0 < M)[:, None]
    mask_om1 = (offs_om1 < M)[:, None]
    offs_on_base = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, ST_LAYOUT))

    for n_pair in range(N_PAIRS):
        ne = n0 + n_pair * 2
        no = ne + 1
        ne_wn = ne * SHUF_N_W
        ne_wns = ne * SHUF_N_WS
        no_wn = no * SHUF_N_W
        no_wns = no * SHUF_N_WS

        # === n_even ===
        gl.amd.gfx1250.tdm.async_wait(1)
        cw = unshuffle_weights_gfx1250(w_buf.index(0), BLOCK_N, PACKED_K).permute((1, 0)).load(layout=DOT_LAYOUT_W)
        cws = unswizzle_scales_gfx1250(ws_buf.index(0), BLOCK_N, MX_K, 32, 4).load(layout=DOT_LAYOUT_W_SCALES)
        cx0 = x_lo.index(0).load(layout=DOT_LAYOUT_X)
        cxs0 = xs_lo.index(0).load(layout=DOT_LAYOUT_X_SCALES)
        acc0 = gl.zeros((64, BLOCK_N), dtype=gl.float32, layout=WMMA_LAYOUT)
        acc1 = gl.zeros((64, BLOCK_N), dtype=gl.float32, layout=WMMA_LAYOUT)
        acc0 = gl.amd.gfx1250.wmma_scaled(cx0, cxs0, "e2m1", cw, cws, "e2m1", acc0)
        if EARLY_W_REFILL == 1:
            gl.amd.hint.sched_barrier()
            gl.amd.gfx1250.tdm.async_wait(1)
            _issue_pair4(w_desc, ws_desc, ne_wn, 2 * SHUF_K_W, ne_wns, 2 * SHUF_K_WS, w_buf.index(0), ws_buf.index(0))
            if W_L2_PF >= 1:
                gl.amd.gfx1250.tdm.prefetch(w_desc, [no_wn, 2 * SHUF_K_W])
        if has_hi:
            cx1 = x_hi.index(0).load(layout=DOT_LAYOUT_X)
            cxs1 = xs_hi.index(0).load(layout=DOT_LAYOUT_X_SCALES)
            acc1 = gl.amd.gfx1250.wmma_scaled(cx1, cxs1, "e2m1", cw, cws, "e2m1", acc1)
        if EARLY_W_REFILL == 0:
            gl.amd.hint.sched_barrier()
            gl.amd.gfx1250.tdm.async_wait(1)
            _issue_pair4(w_desc, ws_desc, ne_wn, 2 * SHUF_K_W, ne_wns, 2 * SHUF_K_WS, w_buf.index(0), ws_buf.index(0))
            if W_L2_PF >= 1:
                gl.amd.gfx1250.tdm.prefetch(w_desc, [no_wn, 2 * SHUF_K_W])

        gl.amd.gfx1250.tdm.async_wait(1)
        cw = unshuffle_weights_gfx1250(w_buf.index(1), BLOCK_N, PACKED_K).permute((1, 0)).load(layout=DOT_LAYOUT_W)
        cws = unswizzle_scales_gfx1250(ws_buf.index(1), BLOCK_N, MX_K, 32, 4).load(layout=DOT_LAYOUT_W_SCALES)
        cx0 = x_lo.index(1).load(layout=DOT_LAYOUT_X)
        cxs0 = xs_lo.index(1).load(layout=DOT_LAYOUT_X_SCALES)
        acc0 = gl.amd.gfx1250.wmma_scaled(cx0, cxs0, "e2m1", cw, cws, "e2m1", acc0)
        if EARLY_W_REFILL == 1:
            gl.amd.hint.sched_barrier()
            gl.amd.gfx1250.tdm.async_wait(1)
            _issue_pair4(w_desc, ws_desc, no_wn, 0, no_wns, 0, w_buf.index(1), ws_buf.index(1))
        if has_hi:
            cx1 = x_hi.index(1).load(layout=DOT_LAYOUT_X)
            cxs1 = xs_hi.index(1).load(layout=DOT_LAYOUT_X_SCALES)
            acc1 = gl.amd.gfx1250.wmma_scaled(cx1, cxs1, "e2m1", cw, cws, "e2m1", acc1)
        if EARLY_W_REFILL == 0:
            gl.amd.hint.sched_barrier()
            gl.amd.gfx1250.tdm.async_wait(1)
            _issue_pair4(w_desc, ws_desc, no_wn, 0, no_wns, 0, w_buf.index(1), ws_buf.index(1))

        gl.amd.gfx1250.tdm.async_wait(1)
        cw = unshuffle_weights_gfx1250(w_buf.index(0), BLOCK_N, PACKED_K).permute((1, 0)).load(layout=DOT_LAYOUT_W)
        cws = unswizzle_scales_gfx1250(ws_buf.index(0), BLOCK_N, MX_K, 32, 4).load(layout=DOT_LAYOUT_W_SCALES)
        cx0 = x_lo.index(2).load(layout=DOT_LAYOUT_X)
        cxs0 = xs_lo.index(2).load(layout=DOT_LAYOUT_X_SCALES)
        acc0 = gl.amd.gfx1250.wmma_scaled(cx0, cxs0, "e2m1", cw, cws, "e2m1", acc0)
        if EARLY_W_REFILL == 1:
            gl.amd.hint.sched_barrier()
            gl.amd.gfx1250.tdm.async_wait(1)
            _issue_pair4(w_desc, ws_desc, no_wn, SHUF_K_W, no_wns, SHUF_K_WS, w_buf.index(0), ws_buf.index(0))
        if has_hi:
            cx1 = x_hi.index(2).load(layout=DOT_LAYOUT_X)
            cxs1 = xs_hi.index(2).load(layout=DOT_LAYOUT_X_SCALES)
            acc1 = gl.amd.gfx1250.wmma_scaled(cx1, cxs1, "e2m1", cw, cws, "e2m1", acc1)
        if EARLY_W_REFILL == 0:
            gl.amd.hint.sched_barrier()
            gl.amd.gfx1250.tdm.async_wait(1)
            _issue_pair4(w_desc, ws_desc, no_wn, SHUF_K_W, no_wns, SHUF_K_WS, w_buf.index(0), ws_buf.index(0))

        offs_on_e = BLOCK_N * ne + offs_on_base
        out_st_e0 = gl.convert_layout((acc0 * g0[:, None]).to(gl.bfloat16), ST_LAYOUT)
        gl.amd.gfx1250.buffer_store(
            out_st_e0, y_base, offs_om0[:, None] * stride_y_m + offs_on_e[None, :] * stride_y_n,
            mask=mask_om0, cache=STORE_CACHE,
        )
        if has_hi:
            out_st_e1 = gl.convert_layout((acc1 * g1[:, None]).to(gl.bfloat16), ST_LAYOUT)
            gl.amd.gfx1250.buffer_store(
                out_st_e1, y_base, offs_om1[:, None] * stride_y_m + offs_on_e[None, :] * stride_y_n,
                mask=mask_om1, cache=STORE_CACHE,
            )

        # === n_odd ===
        has_more = (n_pair + 1) < N_PAIRS if (not HAS_ODD) else True
        nn_wn = (ne + 2) * SHUF_N_W
        nn_wns = (ne + 2) * SHUF_N_WS

        gl.amd.gfx1250.tdm.async_wait(1)
        cw = unshuffle_weights_gfx1250(w_buf.index(1), BLOCK_N, PACKED_K).permute((1, 0)).load(layout=DOT_LAYOUT_W)
        cws = unswizzle_scales_gfx1250(ws_buf.index(1), BLOCK_N, MX_K, 32, 4).load(layout=DOT_LAYOUT_W_SCALES)
        cx0 = x_lo.index(0).load(layout=DOT_LAYOUT_X)
        cxs0 = xs_lo.index(0).load(layout=DOT_LAYOUT_X_SCALES)
        acc0 = gl.zeros((64, BLOCK_N), dtype=gl.float32, layout=WMMA_LAYOUT)
        acc1 = gl.zeros((64, BLOCK_N), dtype=gl.float32, layout=WMMA_LAYOUT)
        acc0 = gl.amd.gfx1250.wmma_scaled(cx0, cxs0, "e2m1", cw, cws, "e2m1", acc0)
        if EARLY_W_REFILL == 1:
            gl.amd.hint.sched_barrier()
            gl.amd.gfx1250.tdm.async_wait(1)
            _issue_pair4(w_desc, ws_desc, no_wn, 2 * SHUF_K_W, no_wns, 2 * SHUF_K_WS, w_buf.index(1), ws_buf.index(1))
            if W_L2_PF >= 1:
                if has_more:
                    gl.amd.gfx1250.tdm.prefetch(w_desc, [nn_wn, 2 * SHUF_K_W])
        if has_hi:
            cx1 = x_hi.index(0).load(layout=DOT_LAYOUT_X)
            cxs1 = xs_hi.index(0).load(layout=DOT_LAYOUT_X_SCALES)
            acc1 = gl.amd.gfx1250.wmma_scaled(cx1, cxs1, "e2m1", cw, cws, "e2m1", acc1)
        if EARLY_W_REFILL == 0:
            gl.amd.hint.sched_barrier()
            gl.amd.gfx1250.tdm.async_wait(1)
            _issue_pair4(w_desc, ws_desc, no_wn, 2 * SHUF_K_W, no_wns, 2 * SHUF_K_WS, w_buf.index(1), ws_buf.index(1))
            if W_L2_PF >= 1:
                if has_more:
                    gl.amd.gfx1250.tdm.prefetch(w_desc, [nn_wn, 2 * SHUF_K_W])

        gl.amd.gfx1250.tdm.async_wait(1)
        cw = unshuffle_weights_gfx1250(w_buf.index(0), BLOCK_N, PACKED_K).permute((1, 0)).load(layout=DOT_LAYOUT_W)
        cws = unswizzle_scales_gfx1250(ws_buf.index(0), BLOCK_N, MX_K, 32, 4).load(layout=DOT_LAYOUT_W_SCALES)
        cx0 = x_lo.index(1).load(layout=DOT_LAYOUT_X)
        cxs0 = xs_lo.index(1).load(layout=DOT_LAYOUT_X_SCALES)
        acc0 = gl.amd.gfx1250.wmma_scaled(cx0, cxs0, "e2m1", cw, cws, "e2m1", acc0)
        if EARLY_W_REFILL == 1:
            if has_more:
                gl.amd.hint.sched_barrier()
                gl.amd.gfx1250.tdm.async_wait(1)
                _issue_pair4(w_desc, ws_desc, nn_wn, 0, nn_wns, 0, w_buf.index(0), ws_buf.index(0))
        if has_hi:
            cx1 = x_hi.index(1).load(layout=DOT_LAYOUT_X)
            cxs1 = xs_hi.index(1).load(layout=DOT_LAYOUT_X_SCALES)
            acc1 = gl.amd.gfx1250.wmma_scaled(cx1, cxs1, "e2m1", cw, cws, "e2m1", acc1)
        if EARLY_W_REFILL == 0:
            if has_more:
                gl.amd.hint.sched_barrier()
                gl.amd.gfx1250.tdm.async_wait(1)
                _issue_pair4(w_desc, ws_desc, nn_wn, 0, nn_wns, 0, w_buf.index(0), ws_buf.index(0))

        if has_more:
            gl.amd.gfx1250.tdm.async_wait(1)
        else:
            gl.amd.gfx1250.tdm.async_wait(0)
        cw = unshuffle_weights_gfx1250(w_buf.index(1), BLOCK_N, PACKED_K).permute((1, 0)).load(layout=DOT_LAYOUT_W)
        cws = unswizzle_scales_gfx1250(ws_buf.index(1), BLOCK_N, MX_K, 32, 4).load(layout=DOT_LAYOUT_W_SCALES)
        cx0 = x_lo.index(2).load(layout=DOT_LAYOUT_X)
        cxs0 = xs_lo.index(2).load(layout=DOT_LAYOUT_X_SCALES)
        acc0 = gl.amd.gfx1250.wmma_scaled(cx0, cxs0, "e2m1", cw, cws, "e2m1", acc0)
        if EARLY_W_REFILL == 1:
            if has_more:
                gl.amd.hint.sched_barrier()
                gl.amd.gfx1250.tdm.async_wait(1)
                _issue_pair4(w_desc, ws_desc, nn_wn, SHUF_K_W, nn_wns, SHUF_K_WS, w_buf.index(1), ws_buf.index(1))
        if has_hi:
            cx1 = x_hi.index(2).load(layout=DOT_LAYOUT_X)
            cxs1 = xs_hi.index(2).load(layout=DOT_LAYOUT_X_SCALES)
            acc1 = gl.amd.gfx1250.wmma_scaled(cx1, cxs1, "e2m1", cw, cws, "e2m1", acc1)
        if EARLY_W_REFILL == 0:
            if has_more:
                gl.amd.hint.sched_barrier()
                gl.amd.gfx1250.tdm.async_wait(1)
                _issue_pair4(w_desc, ws_desc, nn_wn, SHUF_K_W, nn_wns, SHUF_K_WS, w_buf.index(1), ws_buf.index(1))

        offs_on = BLOCK_N * no + offs_on_base
        out_st0 = gl.convert_layout((acc0 * g0[:, None]).to(gl.bfloat16), ST_LAYOUT)
        gl.amd.gfx1250.buffer_store(
            out_st0, y_base, offs_om0[:, None] * stride_y_m + offs_on[None, :] * stride_y_n,
            mask=mask_om0, cache=STORE_CACHE,
        )
        if has_hi:
            out_st1 = gl.convert_layout((acc1 * g1[:, None]).to(gl.bfloat16), ST_LAYOUT)
            gl.amd.gfx1250.buffer_store(
                out_st1, y_base, offs_om1[:, None] * stride_y_m + offs_on[None, :] * stride_y_n,
                mask=mask_om1, cache=STORE_CACHE,
            )

    if HAS_ODD:
        nl = n0 + N_PAIRS * 2
        nl_wn = nl * SHUF_N_W
        nl_wns = nl * SHUF_N_WS

        gl.amd.gfx1250.tdm.async_wait(1)
        cw = unshuffle_weights_gfx1250(w_buf.index(0), BLOCK_N, PACKED_K).permute((1, 0)).load(layout=DOT_LAYOUT_W)
        cws = unswizzle_scales_gfx1250(ws_buf.index(0), BLOCK_N, MX_K, 32, 4).load(layout=DOT_LAYOUT_W_SCALES)
        cx0 = x_lo.index(0).load(layout=DOT_LAYOUT_X)
        cxs0 = xs_lo.index(0).load(layout=DOT_LAYOUT_X_SCALES)
        acc0 = gl.zeros((64, BLOCK_N), dtype=gl.float32, layout=WMMA_LAYOUT)
        acc1 = gl.zeros((64, BLOCK_N), dtype=gl.float32, layout=WMMA_LAYOUT)
        acc0 = gl.amd.gfx1250.wmma_scaled(cx0, cxs0, "e2m1", cw, cws, "e2m1", acc0)
        if EARLY_W_REFILL == 1:
            gl.amd.hint.sched_barrier()
            gl.amd.gfx1250.tdm.async_wait(1)
            _issue_pair4(w_desc, ws_desc, nl_wn, 2 * SHUF_K_W, nl_wns, 2 * SHUF_K_WS, w_buf.index(0), ws_buf.index(0))
        if has_hi:
            cx1 = x_hi.index(0).load(layout=DOT_LAYOUT_X)
            cxs1 = xs_hi.index(0).load(layout=DOT_LAYOUT_X_SCALES)
            acc1 = gl.amd.gfx1250.wmma_scaled(cx1, cxs1, "e2m1", cw, cws, "e2m1", acc1)
        if EARLY_W_REFILL == 0:
            gl.amd.hint.sched_barrier()
            gl.amd.gfx1250.tdm.async_wait(1)
            _issue_pair4(w_desc, ws_desc, nl_wn, 2 * SHUF_K_W, nl_wns, 2 * SHUF_K_WS, w_buf.index(0), ws_buf.index(0))

        gl.amd.gfx1250.tdm.async_wait(1)
        cw = unshuffle_weights_gfx1250(w_buf.index(1), BLOCK_N, PACKED_K).permute((1, 0)).load(layout=DOT_LAYOUT_W)
        cws = unswizzle_scales_gfx1250(ws_buf.index(1), BLOCK_N, MX_K, 32, 4).load(layout=DOT_LAYOUT_W_SCALES)
        cx0 = x_lo.index(1).load(layout=DOT_LAYOUT_X)
        cxs0 = xs_lo.index(1).load(layout=DOT_LAYOUT_X_SCALES)
        acc0 = gl.amd.gfx1250.wmma_scaled(cx0, cxs0, "e2m1", cw, cws, "e2m1", acc0)
        if has_hi:
            cx1 = x_hi.index(1).load(layout=DOT_LAYOUT_X)
            cxs1 = xs_hi.index(1).load(layout=DOT_LAYOUT_X_SCALES)
            acc1 = gl.amd.gfx1250.wmma_scaled(cx1, cxs1, "e2m1", cw, cws, "e2m1", acc1)

        gl.amd.gfx1250.tdm.async_wait(0)
        cw = unshuffle_weights_gfx1250(w_buf.index(0), BLOCK_N, PACKED_K).permute((1, 0)).load(layout=DOT_LAYOUT_W)
        cws = unswizzle_scales_gfx1250(ws_buf.index(0), BLOCK_N, MX_K, 32, 4).load(layout=DOT_LAYOUT_W_SCALES)
        cx0 = x_lo.index(2).load(layout=DOT_LAYOUT_X)
        cxs0 = xs_lo.index(2).load(layout=DOT_LAYOUT_X_SCALES)
        acc0 = gl.amd.gfx1250.wmma_scaled(cx0, cxs0, "e2m1", cw, cws, "e2m1", acc0)
        if has_hi:
            cx1 = x_hi.index(2).load(layout=DOT_LAYOUT_X)
            cxs1 = xs_hi.index(2).load(layout=DOT_LAYOUT_X_SCALES)
            acc1 = gl.amd.gfx1250.wmma_scaled(cx1, cxs1, "e2m1", cw, cws, "e2m1", acc1)

        offs_on_l = BLOCK_N * nl + offs_on_base
        out_st_l0 = gl.convert_layout((acc0 * g0[:, None]).to(gl.bfloat16), ST_LAYOUT)
        gl.amd.gfx1250.buffer_store(
            out_st_l0, y_base, offs_om0[:, None] * stride_y_m + offs_on_l[None, :] * stride_y_n,
            mask=mask_om0, cache=STORE_CACHE,
        )
        if has_hi:
            out_st_l1 = gl.convert_layout((acc1 * g1[:, None]).to(gl.bfloat16), ST_LAYOUT)
            gl.amd.gfx1250.buffer_store(
                out_st_l1, y_base, offs_om1[:, None] * stride_y_m + offs_on_l[None, :] * stride_y_n,
                mask=mask_om1, cache=STORE_CACHE,
            )


def launch_w2_b128_buf_nt(
    x, xs, w, ws, route_fold_128, *,
    n_tiles_per_wg: int = 7, xcd: int = 8, n_outer: int = 1,
    store_cache: str = ".cs", w_l2_pf: int = 1, early_w_refill: int = 1,
    return_ck: bool = False, y_out=None,
):
    rd, _, _, n_tiles = route_fold_128
    assert rd.block_m == 128
    ed = rd.expt_data
    M = x.shape[0]
    N = w.shape[-1] * 16
    grid_n = N // 256
    assert grid_n % n_tiles_per_wg == 0
    grid_n_chunks = grid_n // n_tiles_per_wg

    y = y_out if y_out is not None else torch.empty((1, M, N), dtype=torch.bfloat16, device=x.device)
    lays = dict(get_splitk2_layouts(64, 0, 256, 256, False, 4, False, 0, 0))
    lays["SHARED_LAYOUT_X_SCALES"] = gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[1, 0])

    ck = _moe_gemm_a4w4_w2_b128_buf_nt[(n_tiles * grid_n_chunks,)](
        y, y.stride(1), y.stride(2),
        x, x.stride(0), x.stride(1),
        xs, xs.stride(0), xs.stride(1),
        w, w.stride(0), w.stride(1), w.stride(2),
        ws, ws.stride(0), ws.stride(1), ws.stride(2),
        rd.gate_scal, N,
        ed.hist, ed.token_offs_raw, ed.token_offs_pad[-1], ed.block_pid_map,
        grid_n_chunks,
        N_TILES_PER_WG=n_tiles_per_wg, XCD_SWIZZLE=xcd, N_OUTER=n_outer,
        STORE_CACHE=store_cache, W_L2_PF=int(w_l2_pf), EARLY_W_REFILL=int(early_w_refill),
        WMMA_LAYOUT=lays["WMMA_LAYOUT"],
        DOT_LAYOUT_X=lays["DOT_LAYOUT_X"],
        DOT_LAYOUT_W=lays["DOT_LAYOUT_W"],
        DOT_LAYOUT_X_SCALES=lays["DOT_LAYOUT_X_SCALES"],
        DOT_LAYOUT_W_SCALES=lays["DOT_LAYOUT_W_SCALES"],
        SHARED_LAYOUT_X=lays["SHARED_LAYOUT_X"],
        SHARED_LAYOUT_W=lays["SHARED_LAYOUT_W"],
        SHARED_LAYOUT_X_SCALES=lays["SHARED_LAYOUT_X_SCALES"],
        SHARED_LAYOUT_W_SCALES=lays["SHARED_LAYOUT_W_SCALES"],
        num_warps=4,
    )
    return (y, ck) if return_ck else y
