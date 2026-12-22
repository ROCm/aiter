"""W2 Persistent-N v2: Adds odd N_TILES_PER_WG (e.g. 7 = 3 pairs + 1 odd tile!), W2 L2 prefetch,
X-res register prefetch (using 16 of our 39 free VGPRs under 336!), and store_cache ablation."""
from __future__ import annotations

import torch
import triton
import triton.experimental.gluon.language as gl
from triton.experimental import gluon

from aiter.ops.triton._triton_kernels.common.pid_preprocessing import pid_grid, remap_xcd
from aiter.ops.triton.moe.reduce import reduce_grouped, validate_reduce_out
from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

from .kernels import unshuffle_weights_gfx1250, unswizzle_scales_gfx1250
from .kernels_splitk2 import get_splitk2_layouts


_pw2v2_repr = make_kernel_repr(
    "_moe_gemm_a4w4_w2_persist_v2",
    [
        "BLOCK_M", "BLOCK_N", "N_TILES_PER_WG",
        "XCD_SWIZZLE", "NO_STORE_WAIT", "STORE_CACHE", "W_L2_PF", "PRELOAD_X", "B2B_WMMA", "num_warps",
    ],
)


@gluon.jit
def _issue_w2_fused(w_desc, ws_desc, off_wn, off_wns, off_wk, off_wsk, w_slot, ws_slot):
    gl.amd.gfx1250.tdm.async_load_fused([
        (gl.amd.gfx1250.tdm.update_tensor_descriptor(w_desc, add_offsets=[off_wn, off_wk], clamp_bounds=True), w_slot, 3),
        (gl.amd.gfx1250.tdm.update_tensor_descriptor(ws_desc, add_offsets=[off_wns, off_wsk], clamp_bounds=True), ws_slot, 12),
    ])


@gluon.jit(repr=_pw2v2_repr)
def _moe_gemm_a4w4_w2_persist_v2(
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
    grid_m,
    grid_n_chunks,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    N_TILES_PER_WG: gl.constexpr,  # Supports 2, 7, 14 (any >= 1)!
    XCD_SWIZZLE: gl.constexpr,
    NO_STORE_WAIT: gl.constexpr,   # 2 (k0/k1 nsw, k2 early) or 3 (all nsw, stw=0, V=297)
    STORE_CACHE: gl.constexpr,     # "", ".cs", ".cg", ".wt"
    W_L2_PF: gl.constexpr,         # 0=none, 1=prefetch k=2 of next N tile, 2=prefetch k=0,1,2 of next+1
    PRELOAD_X: gl.constexpr,       # 0=normal, 1=preload next x_res during wmma
    WMMA_LAYOUT: gl.constexpr,
    DOT_LAYOUT_X: gl.constexpr,
    DOT_LAYOUT_W: gl.constexpr,
    DOT_LAYOUT_X_SCALES: gl.constexpr,
    DOT_LAYOUT_W_SCALES: gl.constexpr,
    SHARED_LAYOUT_X: gl.constexpr,
    SHARED_LAYOUT_W: gl.constexpr,
    SHARED_LAYOUT_X_SCALES: gl.constexpr,
    SHARED_LAYOUT_W_SCALES: gl.constexpr,
    num_warps: gl.constexpr,
    B2B_WMMA: gl.constexpr = 0,
):
    if B2B_WMMA:
        gl.inline_asm_elementwise(
            "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 2, 1), 1; v_mov_b32 $0, 0;",
            constraints="=v", args=[], dtype=gl.int32, is_pure=False, pack=1,
        )
    K: gl.constexpr = 768
    PACKED_K: gl.constexpr = 128
    MX_K: gl.constexpr = 8
    SHUF_K_W: gl.constexpr = 128 * 16
    SHUF_N_W: gl.constexpr = BLOCK_N // 16
    SHUF_K_WS: gl.constexpr = 8 * 32
    SHUF_N_WS: gl.constexpr = BLOCK_N // 32
    W_OPS: gl.constexpr = 1
    N_PAIRS: gl.constexpr = N_TILES_PER_WG // 2
    HAS_ODD: gl.constexpr = (N_TILES_PER_WG % 2) == 1

    pid = gl.program_id(0)
    if XCD_SWIZZLE != 1:
        unpadded_m = gl.load(ExptOffsSum)
        total_actual = unpadded_m * grid_n_chunks
        if pid >= total_actual:
            return
        pid = remap_xcd(pid, total_actual, XCD_SWIZZLE)
    else:
        unpadded_m = grid_m
    pid_m, pid_nc = pid_grid(pid, unpadded_m, grid_n_chunks, 1)

    expt_data = gl.load(ExptData + pid_m)
    if XCD_SWIZZLE == 1 and expt_data == -1:
        return
    expt_id = expt_data & 0x0000FFFF
    block_id = expt_data >> 16
    M = gl.load(ExptHist + expt_id)
    start_m = gl.load(ExptOffs + expt_id)
    off_m0 = BLOCK_M * block_id

    x_base = X + start_m.to(gl.int64) * stride_x_m
    xs_base = XMxScale + start_m.to(gl.int64) * stride_x_mx_m
    W += expt_id.to(gl.int64) * stride_w_e
    WMxScale += expt_id.to(gl.int64) * stride_w_mx_e

    x_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=x_base, shape=(M, K // 2), strides=(stride_x_m, stride_x_k),
        block_shape=(BLOCK_M, PACKED_K), layout=SHARED_LAYOUT_X,
    )
    xs_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=xs_base, shape=(M, K // 32), strides=(stride_x_mx_m, stride_x_mx_k),
        block_shape=(BLOCK_M, MX_K), layout=SHARED_LAYOUT_X_SCALES,
    )
    w_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=W, shape=(N // 16, (K // 2) * 16), strides=(stride_w_n, stride_w_k),
        block_shape=(SHUF_N_W, SHUF_K_W), layout=SHARED_LAYOUT_W,
    )
    ws_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=WMxScale, shape=(N // 32, (K // 32) * 32), strides=(stride_w_mx_n, stride_w_mx_k),
        block_shape=(SHUF_N_WS, SHUF_K_WS), layout=SHARED_LAYOUT_W_SCALES,
    )

    x_res = gl.allocate_shared_memory(x_desc.dtype, shape=[3, BLOCK_M, PACKED_K], layout=SHARED_LAYOUT_X)
    xs_res = gl.allocate_shared_memory(xs_desc.dtype, shape=[3, BLOCK_M, MX_K], layout=SHARED_LAYOUT_X_SCALES)
    w_buf = gl.allocate_shared_memory(w_desc.dtype, shape=[2, SHUF_N_W, SHUF_K_W], layout=SHARED_LAYOUT_W)
    ws_buf = gl.allocate_shared_memory(ws_desc.dtype, shape=[2, SHUF_N_WS, SHUF_K_WS], layout=SHARED_LAYOUT_W_SCALES)

    for ks in gl.static_range(3):
        gl.amd.gfx1250.tdm.async_load(x_desc, [off_m0, ks * PACKED_K], x_res.index(ks))
        gl.amd.gfx1250.tdm.async_load(xs_desc, [off_m0, ks * MX_K], xs_res.index(ks))

    n0 = pid_nc * N_TILES_PER_WG
    _issue_w2_fused(w_desc, ws_desc, n0 * SHUF_N_W, n0 * SHUF_N_WS, 0, 0, w_buf.index(0), ws_buf.index(0))
    _issue_w2_fused(w_desc, ws_desc, n0 * SHUF_N_W, n0 * SHUF_N_WS, SHUF_K_W, SHUF_K_WS, w_buf.index(1), ws_buf.index(1))
    if W_L2_PF >= 1:
        gl.amd.gfx1250.tdm.prefetch(w_desc, [n0 * SHUF_N_W, 2 * SHUF_K_W])

    if Gammas is not None:
        offs_gm = off_m0 + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, WMMA_LAYOUT))
        g_main = gl.amd.gfx1250.buffer_load(Gammas + start_m, offs_gm, mask=offs_gm < M, other=0.0)

    ST_TPW_N: gl.constexpr = min(BLOCK_N // 8, 32)
    ST_LAYOUT: gl.constexpr = gl.BlockedLayout([1, 8], [32 // ST_TPW_N, ST_TPW_N], [num_warps, 1], [1, 0])
    y_base = Y + start_m.to(gl.int64) * stride_y_m
    offs_om = off_m0 + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, ST_LAYOUT))
    mask_om = offs_om < M
    offs_on_base = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, ST_LAYOUT))

    for n_pair in range(N_PAIRS):
        ne = n0 + n_pair * 2
        no = ne + 1
        ne_wn = ne * SHUF_N_W
        ne_wns = ne * SHUF_N_WS
        no_wn = no * SHUF_N_W
        no_wns = no * SHUF_N_WS

        # === n_even (k=0 slot 0, k=1 slot 1, k=2 slot 0) ===
        gl.amd.gfx1250.tdm.async_wait(W_OPS)
        cx = x_res.index(0).load(layout=DOT_LAYOUT_X)
        cxs = xs_res.index(0).load(layout=DOT_LAYOUT_X_SCALES)
        cw = unshuffle_weights_gfx1250(w_buf.index(0), BLOCK_N, PACKED_K).permute((1, 0)).load(layout=DOT_LAYOUT_W)
        cws = unswizzle_scales_gfx1250(ws_buf.index(0), BLOCK_N, MX_K, 32, 4).load(layout=DOT_LAYOUT_W_SCALES)
        if PRELOAD_X:
            cx_n = x_res.index(1).load(layout=DOT_LAYOUT_X)
            cxs_n = xs_res.index(1).load(layout=DOT_LAYOUT_X_SCALES)
        acc = gl.zeros((BLOCK_M, BLOCK_N), dtype=gl.float32, layout=WMMA_LAYOUT)
        acc = gl.amd.gfx1250.wmma_scaled(cx, cxs, "e2m1", cw, cws, "e2m1", acc)
        gl.amd.hint.sched_barrier()
        gl.amd.gfx1250.tdm.async_wait(W_OPS)
        _issue_w2_fused(w_desc, ws_desc, ne_wn, ne_wns, 2 * SHUF_K_W, 2 * SHUF_K_WS, w_buf.index(0), ws_buf.index(0))
        if W_L2_PF >= 1:
            gl.amd.gfx1250.tdm.prefetch(w_desc, [no_wn, 2 * SHUF_K_W])

        # k=1 (slot 1) -> refill slot 1 with (no, k=0)
        gl.amd.gfx1250.tdm.async_wait(W_OPS)
        if PRELOAD_X:
            cx, cxs = cx_n, cxs_n
            cx_n = x_res.index(2).load(layout=DOT_LAYOUT_X)
            cxs_n = xs_res.index(2).load(layout=DOT_LAYOUT_X_SCALES)
        else:
            cx = x_res.index(1).load(layout=DOT_LAYOUT_X)
            cxs = xs_res.index(1).load(layout=DOT_LAYOUT_X_SCALES)
        cw = unshuffle_weights_gfx1250(w_buf.index(1), BLOCK_N, PACKED_K).permute((1, 0)).load(layout=DOT_LAYOUT_W)
        cws = unswizzle_scales_gfx1250(ws_buf.index(1), BLOCK_N, MX_K, 32, 4).load(layout=DOT_LAYOUT_W_SCALES)
        acc = gl.amd.gfx1250.wmma_scaled(cx, cxs, "e2m1", cw, cws, "e2m1", acc)
        gl.amd.hint.sched_barrier()
        gl.amd.gfx1250.tdm.async_wait(W_OPS)
        _issue_w2_fused(w_desc, ws_desc, no_wn, no_wns, 0, 0, w_buf.index(1), ws_buf.index(1))

        # k=2 (slot 0) -> refill slot 0 with (no, k=1)
        gl.amd.gfx1250.tdm.async_wait(W_OPS)
        if PRELOAD_X:
            cx, cxs = cx_n, cxs_n
        else:
            cx = x_res.index(2).load(layout=DOT_LAYOUT_X)
            cxs = xs_res.index(2).load(layout=DOT_LAYOUT_X_SCALES)
        cw = unshuffle_weights_gfx1250(w_buf.index(0), BLOCK_N, PACKED_K).permute((1, 0)).load(layout=DOT_LAYOUT_W)
        cws = unswizzle_scales_gfx1250(ws_buf.index(0), BLOCK_N, MX_K, 32, 4).load(layout=DOT_LAYOUT_W_SCALES)
        if NO_STORE_WAIT < 3:
            gl.barrier()
            _issue_w2_fused(w_desc, ws_desc, no_wn, no_wns, SHUF_K_W, SHUF_K_WS, w_buf.index(0), ws_buf.index(0))
        acc = gl.amd.gfx1250.wmma_scaled(cx, cxs, "e2m1", cw, cws, "e2m1", acc)
        if NO_STORE_WAIT >= 3:
            gl.amd.hint.sched_barrier()
            gl.amd.gfx1250.tdm.async_wait(W_OPS)
            _issue_w2_fused(w_desc, ws_desc, no_wn, no_wns, SHUF_K_W, SHUF_K_WS, w_buf.index(0), ws_buf.index(0))

        # Epilogue n_even
        offs_on_e = BLOCK_N * ne + offs_on_base
        if Gammas is not None:
            acc = acc * g_main[:, None]
        out_st_e = gl.convert_layout(acc.to(gl.bfloat16), ST_LAYOUT)
        gl.amd.gfx1250.buffer_store(
            out_st_e, y_base,
            offs_om[:, None] * stride_y_m + offs_on_e[None, :] * stride_y_n,
            mask=mask_om[:, None] & (offs_on_e < N)[None, :],
            cache=STORE_CACHE,
        )

        # === n_odd (k=0 slot 1, k=1 slot 0, k=2 slot 1) ===
        has_more = (n_pair + 1) < N_PAIRS if (not HAS_ODD) else True
        nn_wn = (ne + 2) * SHUF_N_W
        nn_wns = (ne + 2) * SHUF_N_WS

        gl.amd.gfx1250.tdm.async_wait(W_OPS)
        cx = x_res.index(0).load(layout=DOT_LAYOUT_X)
        cxs = xs_res.index(0).load(layout=DOT_LAYOUT_X_SCALES)
        cw = unshuffle_weights_gfx1250(w_buf.index(1), BLOCK_N, PACKED_K).permute((1, 0)).load(layout=DOT_LAYOUT_W)
        cws = unswizzle_scales_gfx1250(ws_buf.index(1), BLOCK_N, MX_K, 32, 4).load(layout=DOT_LAYOUT_W_SCALES)
        if PRELOAD_X:
            cx_n = x_res.index(1).load(layout=DOT_LAYOUT_X)
            cxs_n = xs_res.index(1).load(layout=DOT_LAYOUT_X_SCALES)
        acc = gl.zeros((BLOCK_M, BLOCK_N), dtype=gl.float32, layout=WMMA_LAYOUT)
        acc = gl.amd.gfx1250.wmma_scaled(cx, cxs, "e2m1", cw, cws, "e2m1", acc)
        gl.amd.hint.sched_barrier()
        gl.amd.gfx1250.tdm.async_wait(W_OPS)
        _issue_w2_fused(w_desc, ws_desc, no_wn, no_wns, 2 * SHUF_K_W, 2 * SHUF_K_WS, w_buf.index(1), ws_buf.index(1))
        if W_L2_PF >= 1:
            if has_more:
                gl.amd.gfx1250.tdm.prefetch(w_desc, [nn_wn, 2 * SHUF_K_W])

        # k=1 (slot 0) -> refill slot 0 with (ne+2, k=0) if has_more
        gl.amd.gfx1250.tdm.async_wait(W_OPS)
        if PRELOAD_X:
            cx, cxs = cx_n, cxs_n
            cx_n = x_res.index(2).load(layout=DOT_LAYOUT_X)
            cxs_n = xs_res.index(2).load(layout=DOT_LAYOUT_X_SCALES)
        else:
            cx = x_res.index(1).load(layout=DOT_LAYOUT_X)
            cxs = xs_res.index(1).load(layout=DOT_LAYOUT_X_SCALES)
        cw = unshuffle_weights_gfx1250(w_buf.index(0), BLOCK_N, PACKED_K).permute((1, 0)).load(layout=DOT_LAYOUT_W)
        cws = unswizzle_scales_gfx1250(ws_buf.index(0), BLOCK_N, MX_K, 32, 4).load(layout=DOT_LAYOUT_W_SCALES)
        acc = gl.amd.gfx1250.wmma_scaled(cx, cxs, "e2m1", cw, cws, "e2m1", acc)
        if has_more:
            gl.amd.hint.sched_barrier()
            gl.amd.gfx1250.tdm.async_wait(W_OPS)
            _issue_w2_fused(w_desc, ws_desc, nn_wn, nn_wns, 0, 0, w_buf.index(0), ws_buf.index(0))

        # k=2 (slot 1) -> refill slot 1 with (ne+2, k=1) if has_more
        if has_more:
            gl.amd.gfx1250.tdm.async_wait(W_OPS)
        else:
            gl.amd.gfx1250.tdm.async_wait(0)
        if PRELOAD_X:
            cx, cxs = cx_n, cxs_n
        else:
            cx = x_res.index(2).load(layout=DOT_LAYOUT_X)
            cxs = xs_res.index(2).load(layout=DOT_LAYOUT_X_SCALES)
        cw = unshuffle_weights_gfx1250(w_buf.index(1), BLOCK_N, PACKED_K).permute((1, 0)).load(layout=DOT_LAYOUT_W)
        cws = unswizzle_scales_gfx1250(ws_buf.index(1), BLOCK_N, MX_K, 32, 4).load(layout=DOT_LAYOUT_W_SCALES)
        if NO_STORE_WAIT < 3:
            if has_more:
                gl.barrier()
                _issue_w2_fused(w_desc, ws_desc, nn_wn, nn_wns, SHUF_K_W, SHUF_K_WS, w_buf.index(1), ws_buf.index(1))
        acc = gl.amd.gfx1250.wmma_scaled(cx, cxs, "e2m1", cw, cws, "e2m1", acc)
        if NO_STORE_WAIT >= 3:
            if has_more:
                gl.amd.hint.sched_barrier()
                gl.amd.gfx1250.tdm.async_wait(W_OPS)
                _issue_w2_fused(w_desc, ws_desc, nn_wn, nn_wns, SHUF_K_W, SHUF_K_WS, w_buf.index(1), ws_buf.index(1))

        # Epilogue n_odd
        offs_on = BLOCK_N * no + offs_on_base
        if Gammas is not None:
            acc = acc * g_main[:, None]
        out_st = gl.convert_layout(acc.to(gl.bfloat16), ST_LAYOUT)
        gl.amd.gfx1250.buffer_store(
            out_st, y_base,
            offs_om[:, None] * stride_y_m + offs_on[None, :] * stride_y_n,
            mask=mask_om[:, None] & (offs_on < N)[None, :],
            cache=STORE_CACHE,
        )

    # === Optional trailing odd N-tile (for N_TILES_PER_WG=7: k=0 in slot 0, k=1 in slot 1, k=2 in slot 0) ===
    if HAS_ODD:
        nl = n0 + N_PAIRS * 2
        nl_wn = nl * SHUF_N_W
        nl_wns = nl * SHUF_N_WS

        gl.amd.gfx1250.tdm.async_wait(W_OPS)
        cx = x_res.index(0).load(layout=DOT_LAYOUT_X)
        cxs = xs_res.index(0).load(layout=DOT_LAYOUT_X_SCALES)
        cw = unshuffle_weights_gfx1250(w_buf.index(0), BLOCK_N, PACKED_K).permute((1, 0)).load(layout=DOT_LAYOUT_W)
        cws = unswizzle_scales_gfx1250(ws_buf.index(0), BLOCK_N, MX_K, 32, 4).load(layout=DOT_LAYOUT_W_SCALES)
        acc = gl.zeros((BLOCK_M, BLOCK_N), dtype=gl.float32, layout=WMMA_LAYOUT)
        acc = gl.amd.gfx1250.wmma_scaled(cx, cxs, "e2m1", cw, cws, "e2m1", acc)
        gl.amd.hint.sched_barrier()
        gl.amd.gfx1250.tdm.async_wait(W_OPS)
        _issue_w2_fused(w_desc, ws_desc, nl_wn, nl_wns, 2 * SHUF_K_W, 2 * SHUF_K_WS, w_buf.index(0), ws_buf.index(0))

        gl.amd.gfx1250.tdm.async_wait(W_OPS)
        cx = x_res.index(1).load(layout=DOT_LAYOUT_X)
        cxs = xs_res.index(1).load(layout=DOT_LAYOUT_X_SCALES)
        cw = unshuffle_weights_gfx1250(w_buf.index(1), BLOCK_N, PACKED_K).permute((1, 0)).load(layout=DOT_LAYOUT_W)
        cws = unswizzle_scales_gfx1250(ws_buf.index(1), BLOCK_N, MX_K, 32, 4).load(layout=DOT_LAYOUT_W_SCALES)
        acc = gl.amd.gfx1250.wmma_scaled(cx, cxs, "e2m1", cw, cws, "e2m1", acc)

        gl.amd.gfx1250.tdm.async_wait(0)
        cx = x_res.index(2).load(layout=DOT_LAYOUT_X)
        cxs = xs_res.index(2).load(layout=DOT_LAYOUT_X_SCALES)
        cw = unshuffle_weights_gfx1250(w_buf.index(0), BLOCK_N, PACKED_K).permute((1, 0)).load(layout=DOT_LAYOUT_W)
        cws = unswizzle_scales_gfx1250(ws_buf.index(0), BLOCK_N, MX_K, 32, 4).load(layout=DOT_LAYOUT_W_SCALES)
        acc = gl.amd.gfx1250.wmma_scaled(cx, cxs, "e2m1", cw, cws, "e2m1", acc)

        offs_on_l = BLOCK_N * nl + offs_on_base
        if Gammas is not None:
            acc = acc * g_main[:, None]
        out_st_l = gl.convert_layout(acc.to(gl.bfloat16), ST_LAYOUT)
        gl.amd.gfx1250.buffer_store(
            out_st_l, y_base,
            offs_om[:, None] * stride_y_m + offs_on_l[None, :] * stride_y_n,
            mask=mask_om[:, None] & (offs_on_l < N)[None, :],
            cache=STORE_CACHE,
        )


def launch_w2_persist_v2(
    x, xs, w, ws, route_fold, *,
    bn: int = 256, nw: int = 4, n_tiles_per_wg: int = 14,
    xcd: int = 8, no_store_wait: int = 3, store_cache: str = "",
    w_l2_pf: int = 0, preload_x: int = 0, b2b_wmma: int = 0,
    do_reduce: bool = True, return_ck: bool = False, y_out=None,
):
    rd, _, si, n_tiles = route_fold
    bm = rd.block_m
    ed = rd.expt_data
    M = x.shape[0]
    N = w.shape[-1] * 16
    assert x.shape[1] * 2 == 768
    grid_n = triton.cdiv(N, bn)
    assert grid_n % n_tiles_per_wg == 0, f"grid_n={grid_n} not divisible by {n_tiles_per_wg}"
    grid_n_chunks = grid_n // n_tiles_per_wg

    y = y_out if y_out is not None else torch.empty((1, M, N), dtype=torch.bfloat16, device=x.device)
    lays = dict(get_splitk2_layouts(bm, 0, bn, 256, False, nw, False, 0, 0))
    swz = gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[1, 0])
    lays["SHARED_LAYOUT_X_SCALES"] = swz

    ck = _moe_gemm_a4w4_w2_persist_v2[(n_tiles * grid_n_chunks,)](
        y, y.stride(1), y.stride(2),
        x, x.stride(0), x.stride(1),
        xs, xs.stride(0), xs.stride(1),
        w, w.stride(0), w.stride(1), w.stride(2),
        ws, ws.stride(0), ws.stride(1), ws.stride(2),
        rd.gate_scal, N,
        ed.hist, ed.token_offs_raw, ed.token_offs_pad[-1], ed.block_pid_map,
        n_tiles, grid_n_chunks,
        BLOCK_M=bm, BLOCK_N=bn, N_TILES_PER_WG=n_tiles_per_wg,
        XCD_SWIZZLE=xcd, NO_STORE_WAIT=int(no_store_wait),
        STORE_CACHE=store_cache, W_L2_PF=int(w_l2_pf), PRELOAD_X=int(preload_x),
        WMMA_LAYOUT=lays["WMMA_LAYOUT"],
        DOT_LAYOUT_X=lays["DOT_LAYOUT_X"],
        DOT_LAYOUT_W=lays["DOT_LAYOUT_W"],
        DOT_LAYOUT_X_SCALES=lays["DOT_LAYOUT_X_SCALES"],
        DOT_LAYOUT_W_SCALES=lays["DOT_LAYOUT_W_SCALES"],
        SHARED_LAYOUT_X=lays["SHARED_LAYOUT_X"],
        SHARED_LAYOUT_W=lays["SHARED_LAYOUT_W"],
        SHARED_LAYOUT_X_SCALES=lays["SHARED_LAYOUT_X_SCALES"],
        SHARED_LAYOUT_W_SCALES=lays["SHARED_LAYOUT_W_SCALES"],
        B2B_WMMA=int(b2b_wmma),
        num_warps=nw,
    )
    if return_ck:
        return y, ck
    if not do_reduce:
        return y
    y_rows = si.shape[0] // 16
    y_fin = validate_reduce_out(None, (y_rows, N), torch.bfloat16, x.device)
    return reduce_grouped(y, si.view(-1, 16), y_fin, False, 1.0, 1.0, 1, out_dtype=torch.bfloat16)
