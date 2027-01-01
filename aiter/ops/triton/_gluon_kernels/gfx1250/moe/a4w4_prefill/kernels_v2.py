"""High-roofline A4W4 MoE Gluon kernels for AMD MI455X (gfx1250) — agy GPU 0 sprint.

Engineered directly from baseline ATT + ISA diagnostics:
1. _moe_gemm_a4w4_prefill_v2:
   - Half-K register ping-pong (_load_k_half_a4w4 + gl.amd.hint.sched_barrier())
     with tdm.async_load_fused splitting W into two K-halves: cuts live operand
     VGPRs from 328 -> <256 (2x occupancy!) and unlocks BN=512, NW=4!
   - X_SCALES_TDM=True always (eliminates W13's 23.1% s_wait_asynccnt stall).
   - Persistent N-loop walking N_ITERS consecutive N-tiles per WG:
     * Decodes ExptData/ExptHist/ExptOffs/GatherIndx/Gammas ONCE per WG
       (eliminates W2's 22.5% s_wait_kmcnt + 7.6% Gammas s_wait_loadcnt stalls).
     * Issues next N-tile's TDM prologue BEFORE current tile's SiTUv2/FP4 quant
       or Gammas+BF16 buffer_store epilogue (hides epilogue latency!).
   - X_RESIDENT mode (e.g. W2 K=768 where all X+XS = 25.5 KB for BM=64!):
     loads all K-stages of X and X_scales ONCE into LDS and reuses them across
     all N_ITERS N-tiles (only W & W_scales stream via TDM -> 2 TDM ops/stage!).
   - Direct buffer_store everywhere (100% eliminates tdm.async_store rel=inf bug!).

2. _moe_gemm_a4w4_decode_v2:
   - Supports num_warps=2 (warp_bases=[[0,1]]) and num_warps=4.
   - Persistent N-loop walking N_ITERS N-tiles per WG with epilogue overlap.
   - Optional X_RESIDENT mode (for BM=16: W2 X+XS = 6.4 KB, W13 X+XS = 29.8 KB!).
   - Direct buffer_store for both W13 MXFP4 and W2 BF16.
"""

from __future__ import annotations

import functools
import torch
import triton
import triton.experimental.gluon.language as gl
from triton.experimental import gluon

from aiter.ops.triton._triton_kernels.common.pid_preprocessing import (
    pid_grid,
    remap_xcd,
)
from aiter.ops.triton._triton_kernels.moe.activations import _situ
from aiter.ops.triton._triton_kernels.quant.quant import _mxfp4_ceil_scale_from_amax
from aiter.ops.triton.utils._triton.arch_info import get_arch
from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr
from aiter.ops.triton.moe.reduce import reduce_grouped, validate_reduce_out

from .kernels import (
    _fp4_wmma_m,
    _kimi_roundup_fp4,
    unshuffle_weights_gfx1250,
    unswizzle_scales_gfx1250,
)


@functools.lru_cache(maxsize=None)
def get_v2_layouts(
    BLOCK_M: int,
    BLOCK_N: int,
    BLOCK_K: int,
    num_warps: int,
    has_gather: bool,
    gather_idx_bitwidth: int,
    warp_layout_mode: int = 0,
):
    """Build gfx1250 Gluon layouts for Half-K ping-pong A4W4 prefill/decode v2."""
    PACKED_BLOCK_K_X = BLOCK_K // 2
    MX_SCALE_BLOCK_K = BLOCK_K // 32

    wmma_m = _fp4_wmma_m()  # 32 on gfx1250
    if num_warps == 2:
        warp_bases = [[0, 1]]
    elif num_warps == 4:
        if BLOCK_M <= 32 or warp_layout_mode == 1:
            warp_bases = [[0, 1], [0, 2]]
        else:
            warp_bases = [[0, 1], [1, 0]]
    elif num_warps == 8:
        if BLOCK_M <= 32:
            warp_bases = [[0, 1], [0, 2], [0, 4]]
        elif BLOCK_M == 64:
            # 2 warps on M (2*32=64), 4 warps on N (ZERO redundant M work!)
            warp_bases = [[1, 0], [0, 1], [0, 2]]
        else:
            # BLOCK_M == 128: 4 warps on M or 2x4
            warp_bases = (
                [[1, 0], [0, 1], [0, 2]]
                if warp_layout_mode == 0
                else [[1, 0], [2, 0], [0, 1]]
            )
    else:
        raise ValueError(f"Unsupported num_warps={num_warps}")

    WMMA_LAYOUT = gl.amd.AMDWMMALayout(
        version=3,
        transposed=True,
        warp_bases=warp_bases,
        reg_bases=[],
        instr_shape=[wmma_m, 16, 128],
    )
    WMMA_LAYOUT_PACKED = gl.amd.AMDWMMALayout(
        version=3,
        transposed=True,
        warp_bases=warp_bases,
        reg_bases=[],
        instr_shape=[wmma_m, 16, 64],
    )
    DOT_LAYOUT_X = gl.DotOperandLayout(
        operand_index=0, parent=WMMA_LAYOUT_PACKED, k_width=16
    )
    DOT_LAYOUT_W = gl.DotOperandLayout(
        operand_index=1, parent=WMMA_LAYOUT_PACKED, k_width=16
    )

    # Half-K scale layouts (MX_SCALE_BLOCK_K // 2 = 4 scales for BK=256)
    DOT_LAYOUT_X_SCALES_HALF = gl.amd.gfx1250.get_wmma_scale_layout(
        DOT_LAYOUT_X, [BLOCK_M, MX_SCALE_BLOCK_K // 2]
    )
    DOT_LAYOUT_W_SCALES_HALF = gl.amd.gfx1250.get_wmma_scale_layout(
        DOT_LAYOUT_W, [BLOCK_N, MX_SCALE_BLOCK_K // 2]
    )
    # Full-K scale layouts (for decode full-K mode)
    DOT_LAYOUT_X_SCALES_FULL = gl.amd.gfx1250.get_wmma_scale_layout(
        DOT_LAYOUT_X, [BLOCK_M, MX_SCALE_BLOCK_K]
    )
    DOT_LAYOUT_W_SCALES_FULL = gl.amd.gfx1250.get_wmma_scale_layout(
        DOT_LAYOUT_W, [BLOCK_N, MX_SCALE_BLOCK_K]
    )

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

    SHARED_LAYOUT_X = gl.PaddedSharedLayout.with_identity_for(
        interval_padding_pairs=[[PACKED_BLOCK_K_X, 16]],
        shape=[BLOCK_M, PACKED_BLOCK_K_X],
        order=[1, 0],
    )
    SHARED_LAYOUT_W = gl.SwizzledSharedLayout(
        vec=1, per_phase=1, max_phase=1, order=[1, 0]
    )
    SHARED_LAYOUT_W_SCALES = gl.SwizzledSharedLayout(
        vec=1, per_phase=1, max_phase=1, order=[1, 0]
    )
    SHARED_LAYOUT_X_SCALES = gl.PaddedSharedLayout.with_identity_for(
        interval_padding_pairs=[[MX_SCALE_BLOCK_K, 16]],
        shape=[BLOCK_M, MX_SCALE_BLOCK_K],
        order=[1, 0],
    )
    return {
        "WMMA_LAYOUT": WMMA_LAYOUT,
        "DOT_LAYOUT_X": DOT_LAYOUT_X,
        "DOT_LAYOUT_W": DOT_LAYOUT_W,
        "DOT_LAYOUT_X_SCALES_HALF": DOT_LAYOUT_X_SCALES_HALF,
        "DOT_LAYOUT_W_SCALES_HALF": DOT_LAYOUT_W_SCALES_HALF,
        "DOT_LAYOUT_X_SCALES_FULL": DOT_LAYOUT_X_SCALES_FULL,
        "DOT_LAYOUT_W_SCALES_FULL": DOT_LAYOUT_W_SCALES_FULL,
        "GATHER_IDX_LAYOUT": GATHER_IDX_LAYOUT,
        "SHARED_LAYOUT_X": SHARED_LAYOUT_X,
        "SHARED_LAYOUT_W": SHARED_LAYOUT_W,
        "SHARED_LAYOUT_X_SCALES": SHARED_LAYOUT_X_SCALES,
        "SHARED_LAYOUT_W_SCALES": SHARED_LAYOUT_W_SCALES,
    }


@gluon.jit
def _load_k_half_a4w4(
    x_slot,
    w_slot,
    ws_slot,
    xs_slot,
    HALF: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    MX_SCALE_BLOCK_K: gl.constexpr,
    DOT_LAYOUT_X: gl.constexpr,
    DOT_LAYOUT_W: gl.constexpr,
    W_SCALES_HALF_LAYOUT: gl.constexpr,
    X_SCALES_HALF_LAYOUT: gl.constexpr,
):
    """Load one K half (HALF_K = BLOCK_K // 2 FP4 elems = BLOCK_K // 4 packed bytes)."""
    HALF_PK: gl.constexpr = BLOCK_K // 4  # packed bytes per half-K (64B for BK=256)
    MX_HALF: gl.constexpr = MX_SCALE_BLOCK_K // 2  # 4 scales for BK=256
    x = x_slot.slice(HALF * HALF_PK, HALF_PK, dim=1).load(layout=DOT_LAYOUT_X)
    w_view = unshuffle_weights_gfx1250(w_slot, BLOCK_N, HALF_PK)
    w = w_view.permute((1, 0)).load(layout=DOT_LAYOUT_W)
    ws_view = unswizzle_scales_gfx1250(ws_slot, BLOCK_N, MX_SCALE_BLOCK_K, 32, 4)
    ws = ws_view.slice(HALF * MX_HALF, MX_HALF, dim=1).load(layout=W_SCALES_HALF_LAYOUT)
    xs = xs_slot.slice(HALF * MX_HALF, MX_HALF, dim=1).load(layout=X_SCALES_HALF_LAYOUT)
    return x, w, ws, xs


@gluon.jit
def _issue_stage_a4w4(
    x_desc,
    w_desc,
    ws_desc,
    xs_desc,
    offs_x_m,
    off_x_m,
    off_w_n,
    off_w_n_scale,
    x_slot,
    w_slot_lo,
    w_slot_hi,
    ws_slot,
    xs_slot,
    pred,
    GATHER: gl.constexpr,
    W_BOX_K: gl.constexpr,
    W_WARPS: gl.constexpr,
    WS_WARPS: gl.constexpr,
    LOAD_X: gl.constexpr,
    FUSE_WS: gl.constexpr = False,
    WS3_WARPS: gl.constexpr = 0,
):
    """Issue TDM loads for one K stage (optionally skipping X/XS when X_RESIDENT)."""
    if LOAD_X:
        if GATHER:
            gl.amd.gfx1250.tdm.async_gather(
                gl.amd.gfx1250.tdm.update_tensor_descriptor(x_desc, pred=pred),
                offs_x_m,
                x_slot,
            )
            gl.amd.gfx1250.tdm.async_gather(
                gl.amd.gfx1250.tdm.update_tensor_descriptor(xs_desc, pred=pred),
                offs_x_m,
                xs_slot,
            )
        else:
            gl.amd.gfx1250.tdm.async_load(x_desc, [off_x_m, 0], x_slot, pred=pred)
            gl.amd.gfx1250.tdm.async_load(xs_desc, [off_x_m, 0], xs_slot, pred=pred)
    if FUSE_WS:
        gl.amd.gfx1250.tdm.async_load_fused(
            [
                (
                    gl.amd.gfx1250.tdm.update_tensor_descriptor(
                        w_desc, add_offsets=[off_w_n, 0], pred=pred, clamp_bounds=True
                    ),
                    w_slot_lo,
                    W_WARPS,
                ),
                (
                    gl.amd.gfx1250.tdm.update_tensor_descriptor(
                        w_desc,
                        add_offsets=[off_w_n, W_BOX_K],
                        pred=pred,
                        clamp_bounds=True,
                    ),
                    w_slot_hi,
                    WS_WARPS,
                ),
                (
                    gl.amd.gfx1250.tdm.update_tensor_descriptor(
                        ws_desc,
                        add_offsets=[off_w_n_scale, 0],
                        pred=pred,
                        clamp_bounds=True,
                    ),
                    ws_slot,
                    WS3_WARPS,
                ),
            ]
        )
    else:
        gl.amd.gfx1250.tdm.async_load_fused(
            [
                (
                    gl.amd.gfx1250.tdm.update_tensor_descriptor(
                        w_desc, add_offsets=[off_w_n, 0], pred=pred, clamp_bounds=True
                    ),
                    w_slot_lo,
                    W_WARPS,
                ),
                (
                    gl.amd.gfx1250.tdm.update_tensor_descriptor(
                        w_desc,
                        add_offsets=[off_w_n, W_BOX_K],
                        pred=pred,
                        clamp_bounds=True,
                    ),
                    w_slot_hi,
                    WS_WARPS,
                ),
            ]
        )
        gl.amd.gfx1250.tdm.async_load(ws_desc, [off_w_n_scale, 0], ws_slot, pred=pred)


@gluon.jit
def _advance_stage_a4w4(
    x_desc,
    w_desc,
    ws_desc,
    xs_desc,
    PACKED_BLOCK_K_X: gl.constexpr,
    SHUFFLED_BLOCK_K_W: gl.constexpr,
    SHUFFLED_BLOCK_K_WS: gl.constexpr,
    MX_SCALE_BLOCK_K: gl.constexpr,
    CLAMP_BOUNDS: gl.constexpr,
    ADVANCE_X: gl.constexpr,
):
    if ADVANCE_X:
        x_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
            x_desc, add_offsets=[0, PACKED_BLOCK_K_X], clamp_bounds=CLAMP_BOUNDS
        )
        xs_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
            xs_desc, add_offsets=[0, MX_SCALE_BLOCK_K], clamp_bounds=CLAMP_BOUNDS
        )
    w_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
        w_desc, add_offsets=[0, SHUFFLED_BLOCK_K_W], clamp_bounds=CLAMP_BOUNDS
    )
    ws_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
        ws_desc, add_offsets=[0, SHUFFLED_BLOCK_K_WS], clamp_bounds=CLAMP_BOUNDS
    )
    return x_desc, w_desc, ws_desc, xs_desc


_prefill_v2_repr = make_kernel_repr(
    "_moe_gemm_a4w4_prefill_v2",
    [
        "BLOCK_M",
        "BLOCK_N",
        "BLOCK_K",
        "NUM_BUFFERS",
        "N_ITERS",
        "X_RESIDENT",
        "KIMI_EPILOGUE",
        "HAS_MX_OUT",
        "XCD_SWIZZLE",
        "num_warps",
    ],
)


@gluon.jit(repr=_prefill_v2_repr)
def _moe_gemm_a4w4_prefill_v2(
    Y,
    stride_y_m,
    stride_y_n,
    X,
    stride_x_m,
    stride_x_k,
    XMxScale,
    stride_x_mx_m,
    stride_x_mx_k,
    W,
    stride_w_e,
    stride_w_k,
    stride_w_n,
    WMxScale,
    stride_w_mx_e,
    stride_w_mx_k,
    stride_w_mx_n,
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
    num_blocks_n,
    # MoE config
    N_EXPTS_ACT: gl.constexpr,
    ACTIVATION_REDUCTION_N: gl.constexpr,
    # tile/pipeline config
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    N_ITERS: gl.constexpr,
    X_RESIDENT: gl.constexpr,
    XCD_SWIZZLE: gl.constexpr,
    UPCAST_INDICES: gl.constexpr,
    CLAMP_BOUNDS: gl.constexpr,
    FUSE_WS: gl.constexpr,
    # layouts
    WMMA_LAYOUT: gl.constexpr,
    DOT_LAYOUT_X: gl.constexpr,
    DOT_LAYOUT_W: gl.constexpr,
    DOT_LAYOUT_X_SCALES_HALF: gl.constexpr,
    DOT_LAYOUT_W_SCALES_HALF: gl.constexpr,
    GATHER_IDX_LAYOUT: gl.constexpr,
    SHARED_LAYOUT_X: gl.constexpr,
    SHARED_LAYOUT_W: gl.constexpr,
    SHARED_LAYOUT_X_SCALES: gl.constexpr,
    SHARED_LAYOUT_W_SCALES: gl.constexpr,
    num_warps: gl.constexpr,
    # output quant / epilogue
    YMxScale=None,
    stride_y_mx_m=0,
    stride_y_mx_n=0,
    HAS_MX_OUT: gl.constexpr = False,
    KIMI_EPILOGUE: gl.constexpr = 0,
):
    gl.static_assert(BLOCK_K % 256 == 0, "Half-K ping-pong requires BLOCK_K % 256 == 0")
    gl.static_assert(K % BLOCK_K == 0, "K must be multiple of BLOCK_K for v2")
    NUM_K_ITER: gl.constexpr = K // BLOCK_K
    gl.static_assert(NUM_K_ITER >= NUM_BUFFERS, "NUM_K_ITER >= NUM_BUFFERS required")
    gl.static_assert(num_warps >= 2, "fused W load needs >= 2 warps")

    MX_PACK_DIVISOR: gl.constexpr = 32
    PACKED_BLOCK_K_X: gl.constexpr = BLOCK_K // 2
    PACKED_BLOCK_K_W: gl.constexpr = BLOCK_K // 2
    MX_SCALE_BLOCK_K: gl.constexpr = BLOCK_K // MX_PACK_DIVISOR
    PRESHUFFLE_FACTOR_W: gl.constexpr = 16
    SHUFFLED_BLOCK_K_W: gl.constexpr = PACKED_BLOCK_K_W * PRESHUFFLE_FACTOR_W
    SHUFFLED_BLOCK_N_W: gl.constexpr = BLOCK_N // PRESHUFFLE_FACTOR_W
    W_BOX_K: gl.constexpr = SHUFFLED_BLOCK_K_W // 2
    PRESHUFFLE_FACTOR_WS: gl.constexpr = 32
    SHUFFLED_BLOCK_K_WS: gl.constexpr = MX_SCALE_BLOCK_K * PRESHUFFLE_FACTOR_WS
    SHUFFLED_BLOCK_N_WS: gl.constexpr = BLOCK_N // PRESHUFFLE_FACTOR_WS
    OUT_BLOCK_N: gl.constexpr = BLOCK_N // ACTIVATION_REDUCTION_N
    yN: gl.constexpr = N // ACTIVATION_REDUCTION_N
    GATHER: gl.constexpr = GatherIndx is not None
    index_type: gl.constexpr = gl.int64 if UPCAST_INDICES else gl.int32

    if FUSE_WS and num_warps >= 4:
        # 4 warps: warp 0 -> w_lo, warp 1 -> w_hi, warp 2 -> ws (all in 1 fused op!)
        W_WARPS: gl.constexpr = 1
        WS_WARPS: gl.constexpr = 2
        WS3_WARPS: gl.constexpr = 4
        W_TDM_OPS: gl.constexpr = 1
    else:
        HALF_WARPS: gl.constexpr = num_warps // 2
        W_WARPS: gl.constexpr = (1 << HALF_WARPS) - 1
        WS_WARPS: gl.constexpr = W_WARPS << HALF_WARPS
        WS3_WARPS: gl.constexpr = 0
        W_TDM_OPS: gl.constexpr = 2
    X_TDM_OPS: gl.constexpr = 0 if X_RESIDENT else 2
    TDM_OPS_TILE: gl.constexpr = W_TDM_OPS + X_TDM_OPS

    # Grid: (unpadded_m * grid_n_groups,), where grid_n_groups = cdiv(num_blocks_n, N_ITERS)
    pid = gl.program_id(0)
    grid_n_groups = (num_blocks_n + N_ITERS - 1) // N_ITERS
    if XCD_SWIZZLE != 1:
        padding_m = grid_m - gl.load(ExptOffsSum)
        unpadded_m = grid_m - padding_m
        total_actual = unpadded_m * grid_n_groups
        if padding_m > 0 and pid >= total_actual:
            return
        pid = remap_xcd(pid, total_actual, XCD_SWIZZLE)
    else:
        unpadded_m = grid_m
    pid_m, n_grp = pid_grid(pid, unpadded_m, grid_n_groups, 1)

    expt_data = gl.load(ExptData + pid_m)
    if XCD_SWIZZLE == 1 and expt_data == -1:
        return
    expt_id = expt_data & 0x0000FFFF
    block_id = expt_data >> 16
    M = gl.load(ExptHist + expt_id)
    start_m = gl.load(ExptOffs + expt_id)
    off_x_m = BLOCK_M * block_id

    # Allocate LDS buffers
    X_SLOTS: gl.constexpr = NUM_K_ITER if X_RESIDENT else NUM_BUFFERS
    x_buffer = gl.allocate_shared_memory(
        X.dtype.element_ty,
        shape=[X_SLOTS, BLOCK_M, PACKED_BLOCK_K_X],
        layout=SHARED_LAYOUT_X,
    )
    xs_buffer = gl.allocate_shared_memory(
        XMxScale.dtype.element_ty,
        shape=[X_SLOTS, BLOCK_M, MX_SCALE_BLOCK_K],
        layout=SHARED_LAYOUT_X_SCALES,
    )
    w_buffer = gl.allocate_shared_memory(
        W.dtype.element_ty,
        shape=[NUM_BUFFERS * 2, SHUFFLED_BLOCK_N_W, W_BOX_K],
        layout=SHARED_LAYOUT_W,
    )
    ws_buffer = gl.allocate_shared_memory(
        WMxScale.dtype.element_ty,
        shape=[NUM_BUFFERS, SHUFFLED_BLOCK_N_WS, SHUFFLED_BLOCK_K_WS],
        layout=SHARED_LAYOUT_W_SCALES,
    )

    # Set up X & gather indices ONCE for all N_ITERS tiles!
    if GATHER:
        if GatherIndx.dtype.element_ty == gl.uint16:
            oob_idx = num_tokens.to(gl.uint16)
        else:
            oob_idx = num_tokens
        offs_x_m = off_x_m + gl.arange(0, BLOCK_M, layout=GATHER_IDX_LAYOUT)
        mask_idx = offs_x_m < M
        offs_x_m = gl.load(GatherIndx + start_m + (offs_x_m % M)) // N_EXPTS_ACT
        offs_x_m = gl.where(mask_idx, offs_x_m, oob_idx)
        x_base = X
        xs_base = XMxScale
        x_rows = num_tokens
    else:
        offs_x_m = off_x_m
        x_base = X + start_m.to(index_type) * stride_x_m
        xs_base = XMxScale + start_m.to(index_type) * stride_x_mx_m
        x_rows = M

    w_base = W + expt_id.to(index_type) * stride_w_e
    ws_base = WMxScale + expt_id.to(index_type) * stride_w_mx_e

    x_desc_init = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=x_base,
        shape=(x_rows, K // 2),
        strides=(stride_x_m, stride_x_k),
        block_shape=(BLOCK_M, PACKED_BLOCK_K_X),
        layout=SHARED_LAYOUT_X,
    )
    xs_desc_init = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=xs_base,
        shape=(x_rows, K // MX_PACK_DIVISOR),
        strides=(stride_x_mx_m, stride_x_mx_k),
        block_shape=(BLOCK_M, MX_SCALE_BLOCK_K),
        layout=SHARED_LAYOUT_X_SCALES,
    )
    w_desc_init = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=w_base,
        shape=(N // PRESHUFFLE_FACTOR_W, (K // 2) * PRESHUFFLE_FACTOR_W),
        strides=(stride_w_n, stride_w_k),
        block_shape=(SHUFFLED_BLOCK_N_W, W_BOX_K),
        layout=SHARED_LAYOUT_W,
    )
    ws_desc_init = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=ws_base,
        shape=(
            N // PRESHUFFLE_FACTOR_WS,
            (K // MX_PACK_DIVISOR) * PRESHUFFLE_FACTOR_WS,
        ),
        strides=(stride_w_mx_n, stride_w_mx_k),
        block_shape=(SHUFFLED_BLOCK_N_WS, SHUFFLED_BLOCK_K_WS),
        layout=SHARED_LAYOUT_W_SCALES,
    )

    # Pre-compute store layout & load Gammas ONCE across all N_ITERS!
    if HAS_MX_OUT:
        NUM_QB: gl.constexpr = OUT_BLOCK_N // 32
        ST_TPW_N: gl.constexpr = min(NUM_QB, 32)
        ST_LAYOUT: gl.constexpr = gl.BlockedLayout(
            [1, 32], [32 // ST_TPW_N, ST_TPW_N], [num_warps, 1], [1, 0]
        )
    else:
        ST_TPW_N: gl.constexpr = min(OUT_BLOCK_N // 8, 32)
        ST_LAYOUT: gl.constexpr = gl.BlockedLayout(
            [1, 8], [32 // ST_TPW_N, ST_TPW_N], [num_warps, 1], [1, 0]
        )
    offs_om = BLOCK_M * block_id + gl.arange(
        0, BLOCK_M, layout=gl.SliceLayout(1, ST_LAYOUT)
    )
    mask_om = offs_om < M
    if Gammas is not None:
        offs_gm = BLOCK_M * block_id + gl.arange(
            0, BLOCK_M, layout=gl.SliceLayout(1, WMMA_LAYOUT)
        )
        gammas_reg = gl.amd.gfx1250.buffer_load(
            Gammas + start_m, offs_gm, mask=offs_gm < M, other=0.0
        )

    # If X_RESIDENT: issue ALL NUM_K_ITER loads of X & XS into LDS ONCE before the N-loop!
    if X_RESIDENT:
        xd = x_desc_init
        xsd = xs_desc_init
        for ks in gl.static_range(NUM_K_ITER):
            if GATHER:
                gl.amd.gfx1250.tdm.async_gather(xd, offs_x_m, x_buffer.index(ks))
                gl.amd.gfx1250.tdm.async_gather(xsd, offs_x_m, xs_buffer.index(ks))
            else:
                gl.amd.gfx1250.tdm.async_load(xd, [off_x_m, 0], x_buffer.index(ks))
                gl.amd.gfx1250.tdm.async_load(xsd, [off_x_m, 0], xs_buffer.index(ks))
            xd = gl.amd.gfx1250.tdm.update_tensor_descriptor(
                xd, add_offsets=[0, PACKED_BLOCK_K_X], clamp_bounds=CLAMP_BOUNDS
            )
            xsd = gl.amd.gfx1250.tdm.update_tensor_descriptor(
                xsd, add_offsets=[0, MX_SCALE_BLOCK_K], clamp_bounds=CLAMP_BOUNDS
            )
        if NUM_K_ITER > 4:
            gl.amd.gfx1250.tdm.async_wait(0)

    # First N-tile setup & prologue
    pid_n0 = n_grp * N_ITERS
    n_tiles_here = gl.minimum(N_ITERS, num_blocks_n - pid_n0)
    if n_tiles_here <= 0:
        if X_RESIDENT:
            gl.amd.gfx1250.tdm.async_wait(0)
        return

    pid_n = pid_n0
    x_desc = x_desc_init
    xs_desc = xs_desc_init
    w_desc = w_desc_init
    ws_desc = ws_desc_init
    off_w_n = pid_n * SHUFFLED_BLOCK_N_W
    off_w_n_scale = pid_n * SHUFFLED_BLOCK_N_WS

    for s in gl.static_range(NUM_BUFFERS):
        _issue_stage_a4w4(
            x_desc,
            w_desc,
            ws_desc,
            xs_desc,
            offs_x_m,
            off_x_m,
            off_w_n,
            off_w_n_scale,
            x_buffer.index(s),
            w_buffer.index(s * 2),
            w_buffer.index(s * 2 + 1),
            ws_buffer.index(s),
            xs_buffer.index(s),
            True,
            GATHER,
            W_BOX_K,
            W_WARPS,
            WS_WARPS,
            LOAD_X=not X_RESIDENT,
            FUSE_WS=FUSE_WS,
            WS3_WARPS=WS3_WARPS,
        )
        x_desc, w_desc, ws_desc, xs_desc = _advance_stage_a4w4(
            x_desc,
            w_desc,
            ws_desc,
            xs_desc,
            PACKED_BLOCK_K_X,
            SHUFFLED_BLOCK_K_W,
            SHUFFLED_BLOCK_K_WS,
            MX_SCALE_BLOCK_K,
            CLAMP_BOUNDS,
            ADVANCE_X=not X_RESIDENT,
        )

    for tile in range(n_tiles_here):
        # Wait for first K stage of this N-tile (and all resident X on tile 0)
        gl.amd.gfx1250.tdm.async_wait((NUM_BUFFERS - 1) * TDM_OPS_TILE)
        read_idx = 0
        write_idx = NUM_BUFFERS
        ha_x, ha_w, ha_ws, ha_xs = _load_k_half_a4w4(
            x_buffer.index(0),
            w_buffer.index(0),
            ws_buffer.index(0),
            xs_buffer.index(0),
            0,
            BLOCK_N,
            BLOCK_K,
            MX_SCALE_BLOCK_K,
            DOT_LAYOUT_X,
            DOT_LAYOUT_W,
            DOT_LAYOUT_W_SCALES_HALF,
            DOT_LAYOUT_X_SCALES_HALF,
        )
        read_idx += 1
        acc = gl.zeros((BLOCK_M, BLOCK_N), dtype=gl.float32, layout=WMMA_LAYOUT)

        # Steady-state K loop with Half-K ping-pong + sched_barrier
        for _ in range(NUM_K_ITER - NUM_BUFFERS):
            cs = (read_idx - 1) % NUM_BUFFERS
            x_cs = (read_idx - 1) if X_RESIDENT else cs
            hb_x, hb_w, hb_ws, hb_xs = _load_k_half_a4w4(
                x_buffer.index(x_cs),
                w_buffer.index(cs * 2 + 1),
                ws_buffer.index(cs),
                xs_buffer.index(x_cs),
                1,
                BLOCK_N,
                BLOCK_K,
                MX_SCALE_BLOCK_K,
                DOT_LAYOUT_X,
                DOT_LAYOUT_W,
                DOT_LAYOUT_W_SCALES_HALF,
                DOT_LAYOUT_X_SCALES_HALF,
            )
            gl.amd.hint.sched_barrier()
            acc = gl.amd.gfx1250.wmma_scaled(
                ha_x, ha_xs, "e2m1", ha_w, ha_ws, "e2m1", acc
            )
            ws_ = write_idx % NUM_BUFFERS
            _issue_stage_a4w4(
                x_desc,
                w_desc,
                ws_desc,
                xs_desc,
                offs_x_m,
                off_x_m,
                off_w_n,
                off_w_n_scale,
                x_buffer.index(ws_),
                w_buffer.index(ws_ * 2),
                w_buffer.index(ws_ * 2 + 1),
                ws_buffer.index(ws_),
                xs_buffer.index(ws_),
                True,
                GATHER,
                W_BOX_K,
                W_WARPS,
                WS_WARPS,
                LOAD_X=not X_RESIDENT,
                FUSE_WS=FUSE_WS,
                WS3_WARPS=WS3_WARPS,
            )
            x_desc, w_desc, ws_desc, xs_desc = _advance_stage_a4w4(
                x_desc,
                w_desc,
                ws_desc,
                xs_desc,
                PACKED_BLOCK_K_X,
                SHUFFLED_BLOCK_K_W,
                SHUFFLED_BLOCK_K_WS,
                MX_SCALE_BLOCK_K,
                CLAMP_BOUNDS,
                ADVANCE_X=not X_RESIDENT,
            )
            write_idx += 1
            gl.amd.gfx1250.tdm.async_wait((NUM_BUFFERS - 1) * TDM_OPS_TILE)
            ns = read_idx % NUM_BUFFERS
            x_ns = read_idx if X_RESIDENT else ns
            ha_x, ha_w, ha_ws, ha_xs = _load_k_half_a4w4(
                x_buffer.index(x_ns),
                w_buffer.index(ns * 2),
                ws_buffer.index(ns),
                xs_buffer.index(x_ns),
                0,
                BLOCK_N,
                BLOCK_K,
                MX_SCALE_BLOCK_K,
                DOT_LAYOUT_X,
                DOT_LAYOUT_W,
                DOT_LAYOUT_W_SCALES_HALF,
                DOT_LAYOUT_X_SCALES_HALF,
            )
            gl.amd.hint.sched_barrier()
            acc = gl.amd.gfx1250.wmma_scaled(
                hb_x, hb_xs, "e2m1", hb_w, hb_ws, "e2m1", acc
            )
            read_idx += 1

        # Drain remaining NUM_BUFFERS - 1 stages
        for k_ep in gl.static_range(NUM_BUFFERS - 1):
            cs = (read_idx - 1) % NUM_BUFFERS
            x_cs = (read_idx - 1) if X_RESIDENT else cs
            hb_x, hb_w, hb_ws, hb_xs = _load_k_half_a4w4(
                x_buffer.index(x_cs),
                w_buffer.index(cs * 2 + 1),
                ws_buffer.index(cs),
                xs_buffer.index(x_cs),
                1,
                BLOCK_N,
                BLOCK_K,
                MX_SCALE_BLOCK_K,
                DOT_LAYOUT_X,
                DOT_LAYOUT_W,
                DOT_LAYOUT_W_SCALES_HALF,
                DOT_LAYOUT_X_SCALES_HALF,
            )
            gl.amd.hint.sched_barrier()
            acc = gl.amd.gfx1250.wmma_scaled(
                ha_x, ha_xs, "e2m1", ha_w, ha_ws, "e2m1", acc
            )
            gl.amd.gfx1250.tdm.async_wait((NUM_BUFFERS - 2 - k_ep) * TDM_OPS_TILE)
            ns = read_idx % NUM_BUFFERS
            x_ns = read_idx if X_RESIDENT else ns
            ha_x, ha_w, ha_ws, ha_xs = _load_k_half_a4w4(
                x_buffer.index(x_ns),
                w_buffer.index(ns * 2),
                ws_buffer.index(ns),
                xs_buffer.index(x_ns),
                0,
                BLOCK_N,
                BLOCK_K,
                MX_SCALE_BLOCK_K,
                DOT_LAYOUT_X,
                DOT_LAYOUT_W,
                DOT_LAYOUT_W_SCALES_HALF,
                DOT_LAYOUT_X_SCALES_HALF,
            )
            gl.amd.hint.sched_barrier()
            acc = gl.amd.gfx1250.wmma_scaled(
                hb_x, hb_xs, "e2m1", hb_w, hb_ws, "e2m1", acc
            )
            read_idx += 1

        # Final stage half 1 + last two WMMAs
        cs = (read_idx - 1) % NUM_BUFFERS
        x_cs = (read_idx - 1) if X_RESIDENT else cs
        hb_x, hb_w, hb_ws, hb_xs = _load_k_half_a4w4(
            x_buffer.index(x_cs),
            w_buffer.index(cs * 2 + 1),
            ws_buffer.index(cs),
            xs_buffer.index(x_cs),
            1,
            BLOCK_N,
            BLOCK_K,
            MX_SCALE_BLOCK_K,
            DOT_LAYOUT_X,
            DOT_LAYOUT_W,
            DOT_LAYOUT_W_SCALES_HALF,
            DOT_LAYOUT_X_SCALES_HALF,
        )
        gl.amd.hint.sched_barrier()
        acc = gl.amd.gfx1250.wmma_scaled(ha_x, ha_xs, "e2m1", ha_w, ha_ws, "e2m1", acc)
        acc = gl.amd.gfx1250.wmma_scaled(hb_x, hb_xs, "e2m1", hb_w, hb_ws, "e2m1", acc)

        cur_pid_n = pid_n
        nxt_tile = tile + 1
        has_next = nxt_tile < n_tiles_here
        pid_n = pid_n0 + gl.minimum(nxt_tile, n_tiles_here - 1)
        off_w_n = pid_n * SHUFFLED_BLOCK_N_W
        off_w_n_scale = pid_n * SHUFFLED_BLOCK_N_WS
        x_desc = x_desc_init
        xs_desc = xs_desc_init
        w_desc = w_desc_init
        ws_desc = ws_desc_init

        # Epilogue part 1 (uses LDS for convert_layout BEFORE next tile overwrites LDS!)
        if KIMI_EPILOGUE == 5:
            out = _situ(acc, 4.0, 25.0)
            out = gl.convert_layout(out, ST_LAYOUT)
        else:
            out = gl.convert_layout(acc, ST_LAYOUT)

        # Ensure all waves finished convert_layout LDS reads before next tile TDM writes LDS
        if N_ITERS > 1:
            gl.barrier()
            for s in gl.static_range(NUM_BUFFERS):
                _issue_stage_a4w4(
                    x_desc,
                    w_desc,
                    ws_desc,
                    xs_desc,
                    offs_x_m,
                    off_x_m,
                    off_w_n,
                    off_w_n_scale,
                    x_buffer.index(s),
                    w_buffer.index(s * 2),
                    w_buffer.index(s * 2 + 1),
                    ws_buffer.index(s),
                    xs_buffer.index(s),
                    has_next,
                    GATHER,
                    W_BOX_K,
                    W_WARPS,
                    WS_WARPS,
                    LOAD_X=not X_RESIDENT,
                    FUSE_WS=FUSE_WS,
                    WS3_WARPS=WS3_WARPS,
                )
                x_desc, w_desc, ws_desc, xs_desc = _advance_stage_a4w4(
                    x_desc,
                    w_desc,
                    ws_desc,
                    xs_desc,
                    PACKED_BLOCK_K_X,
                    SHUFFLED_BLOCK_K_W,
                    SHUFFLED_BLOCK_K_WS,
                    MX_SCALE_BLOCK_K,
                    CLAMP_BOUNDS,
                    ADVANCE_X=not X_RESIDENT,
                )

        # Epilogue part 2 (register-only math + direct buffer_store — overlaps next tile's TDM!)
        if Gammas is not None:
            out = out * gammas_reg[:, None]
        if HAS_MX_OUT:
            packed, bs_e8m0 = _kimi_roundup_fp4(out, BLOCK_M, OUT_BLOCK_N, True)
            offs_m_p = BLOCK_M * block_id + gl.arange(0, BLOCK_M)
            offs_n_p = cur_pid_n * (OUT_BLOCK_N // 2) + gl.arange(0, OUT_BLOCK_N // 2)
            gl.store(
                Y
                + (start_m + offs_m_p).to(index_type)[:, None] * stride_y_m
                + offs_n_p[None, :] * stride_y_n,
                packed,
                mask=(offs_m_p[:, None] < M) & (offs_n_p[None, :] < yN // 2),
            )
            offs_m_s = BLOCK_M * block_id + gl.arange(0, BLOCK_M)
            offs_n_s = cur_pid_n * NUM_QB + gl.arange(0, NUM_QB)
            gl.store(
                YMxScale
                + (start_m + offs_m_s).to(index_type)[:, None] * stride_y_mx_m
                + offs_n_s[None, :] * stride_y_mx_n,
                bs_e8m0,
                mask=(offs_m_s[:, None] < M) & (offs_n_s[None, :] < (yN // 32)),
            )
        else:
            offs_on = OUT_BLOCK_N * cur_pid_n + gl.arange(
                0, OUT_BLOCK_N, layout=gl.SliceLayout(0, ST_LAYOUT)
            )
            gl.amd.gfx1250.buffer_store(
                out.to(gl.bfloat16),
                Y + start_m.to(gl.int64) * stride_y_m,
                offs_om[:, None] * stride_y_m + offs_on[None, :] * stride_y_n,
                mask=mask_om[:, None] & (offs_on < yN)[None, :],
            )

    if N_ITERS > 1:
        gl.amd.gfx1250.tdm.async_wait(0)


_decode_v2_repr = make_kernel_repr(
    "_moe_gemm_a4w4_decode_v2",
    [
        "BLOCK_M",
        "BLOCK_N",
        "BLOCK_K",
        "NUM_BUFFERS",
        "N_ITERS",
        "X_RESIDENT",
        "KIMI_EPILOGUE",
        "HAS_MX_OUT",
        "XCD_SWIZZLE",
        "num_warps",
    ],
)


@gluon.jit(repr=_decode_v2_repr)
def _moe_gemm_a4w4_decode_v2(
    Y,
    stride_y_m,
    stride_y_n,
    X,
    stride_x_m,
    stride_x_k,
    XMxScale,
    stride_x_mx_m,
    stride_x_mx_k,
    W,
    stride_w_e,
    stride_w_k,
    stride_w_n,
    WMxScale,
    stride_w_mx_e,
    stride_w_mx_k,
    stride_w_mx_n,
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
    num_blocks_n,
    N_EXPTS_ACT: gl.constexpr,
    ACTIVATION_REDUCTION_N: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    N_ITERS: gl.constexpr,
    X_RESIDENT: gl.constexpr,
    XCD_SWIZZLE: gl.constexpr,
    UPCAST_INDICES: gl.constexpr,
    CLAMP_BOUNDS: gl.constexpr,
    WMMA_LAYOUT: gl.constexpr,
    DOT_LAYOUT_X: gl.constexpr,
    DOT_LAYOUT_W: gl.constexpr,
    DOT_LAYOUT_X_SCALES_FULL: gl.constexpr,
    DOT_LAYOUT_W_SCALES_FULL: gl.constexpr,
    GATHER_IDX_LAYOUT: gl.constexpr,
    SHARED_LAYOUT_X: gl.constexpr,
    SHARED_LAYOUT_W: gl.constexpr,
    SHARED_LAYOUT_X_SCALES: gl.constexpr,
    SHARED_LAYOUT_W_SCALES: gl.constexpr,
    num_warps: gl.constexpr,
    YMxScale=None,
    stride_y_mx_m=0,
    stride_y_mx_n=0,
    HAS_MX_OUT: gl.constexpr = False,
    KIMI_EPILOGUE: gl.constexpr = 0,
    # cache hint of the weight loads: ".cs" = read once, do not keep them in the L2
    W_CACHE: gl.constexpr = "",
):
    """Persistent N-loop A4W4 decode kernel: supports num_warps=2/4, N_ITERS, X_RESIDENT, direct buffer_store."""
    gl.static_assert(K % BLOCK_K == 0, "K must be multiple of BLOCK_K")
    NUM_K_ITER: gl.constexpr = K // BLOCK_K
    MX_PACK_DIVISOR: gl.constexpr = 32
    PACKED_BLOCK_K_X: gl.constexpr = BLOCK_K // 2
    PACKED_BLOCK_K_W: gl.constexpr = BLOCK_K // 2
    MX_SCALE_BLOCK_K: gl.constexpr = BLOCK_K // MX_PACK_DIVISOR
    PRESHUFFLE_FACTOR_W: gl.constexpr = 16
    SHUFFLED_BLOCK_K_W: gl.constexpr = PACKED_BLOCK_K_W * PRESHUFFLE_FACTOR_W
    SHUFFLED_BLOCK_N_W: gl.constexpr = BLOCK_N // PRESHUFFLE_FACTOR_W
    PRESHUFFLE_FACTOR_WS: gl.constexpr = 32
    SHUFFLED_BLOCK_K_WS: gl.constexpr = MX_SCALE_BLOCK_K * PRESHUFFLE_FACTOR_WS
    SHUFFLED_BLOCK_N_WS: gl.constexpr = BLOCK_N // PRESHUFFLE_FACTOR_WS
    OUT_BLOCK_N: gl.constexpr = BLOCK_N // ACTIVATION_REDUCTION_N
    yN: gl.constexpr = N // ACTIVATION_REDUCTION_N
    GATHER: gl.constexpr = GatherIndx is not None
    index_type: gl.constexpr = gl.int64 if UPCAST_INDICES else gl.int32
    TDM_OPS_TILE: gl.constexpr = 2 if X_RESIDENT else 4

    pid = gl.program_id(0)
    grid_n_groups = (num_blocks_n + N_ITERS - 1) // N_ITERS
    if XCD_SWIZZLE != 1:
        padding_m = grid_m - gl.load(ExptOffsSum)
        unpadded_m = grid_m - padding_m
        total_actual = unpadded_m * grid_n_groups
        if padding_m > 0 and pid >= total_actual:
            return
        pid = remap_xcd(pid, total_actual, XCD_SWIZZLE)
    else:
        unpadded_m = grid_m
    pid_m, n_grp = pid_grid(pid, unpadded_m, grid_n_groups, 1)

    expt_data = gl.load(ExptData + pid_m)
    if XCD_SWIZZLE == 1 and expt_data == -1:
        return
    expt_id = expt_data & 0x0000FFFF
    block_id = expt_data >> 16
    M = gl.load(ExptHist + expt_id)
    start_m = gl.load(ExptOffs + expt_id)
    off_x_m = BLOCK_M * block_id

    X_SLOTS: gl.constexpr = NUM_K_ITER if X_RESIDENT else NUM_BUFFERS
    x_buffer = gl.allocate_shared_memory(
        X.dtype.element_ty,
        shape=[X_SLOTS, BLOCK_M, PACKED_BLOCK_K_X],
        layout=SHARED_LAYOUT_X,
    )
    xs_buffer = gl.allocate_shared_memory(
        XMxScale.dtype.element_ty,
        shape=[X_SLOTS, BLOCK_M, MX_SCALE_BLOCK_K],
        layout=SHARED_LAYOUT_X_SCALES,
    )
    w_buffer = gl.allocate_shared_memory(
        W.dtype.element_ty,
        shape=[NUM_BUFFERS, SHUFFLED_BLOCK_N_W, SHUFFLED_BLOCK_K_W],
        layout=SHARED_LAYOUT_W,
    )
    ws_buffer = gl.allocate_shared_memory(
        WMxScale.dtype.element_ty,
        shape=[NUM_BUFFERS, SHUFFLED_BLOCK_N_WS, SHUFFLED_BLOCK_K_WS],
        layout=SHARED_LAYOUT_W_SCALES,
    )

    if GATHER:
        if GatherIndx.dtype.element_ty == gl.uint16:
            oob_idx = num_tokens.to(gl.uint16)
        else:
            oob_idx = num_tokens
        offs_x_m = off_x_m + gl.arange(0, BLOCK_M, layout=GATHER_IDX_LAYOUT)
        mask_idx = offs_x_m < M
        offs_x_m = gl.load(GatherIndx + start_m + (offs_x_m % M)) // N_EXPTS_ACT
        offs_x_m = gl.where(mask_idx, offs_x_m, oob_idx)
        x_base = X
        xs_base = XMxScale
        x_rows = num_tokens
    else:
        offs_x_m = off_x_m
        x_base = X + start_m.to(index_type) * stride_x_m
        xs_base = XMxScale + start_m.to(index_type) * stride_x_mx_m
        x_rows = M

    w_base = W + expt_id.to(index_type) * stride_w_e
    ws_base = WMxScale + expt_id.to(index_type) * stride_w_mx_e

    x_desc_init = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=x_base,
        shape=(x_rows, K // 2),
        strides=(stride_x_m, stride_x_k),
        block_shape=(BLOCK_M, PACKED_BLOCK_K_X),
        layout=SHARED_LAYOUT_X,
    )
    xs_desc_init = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=xs_base,
        shape=(x_rows, K // MX_PACK_DIVISOR),
        strides=(stride_x_mx_m, stride_x_mx_k),
        block_shape=(BLOCK_M, MX_SCALE_BLOCK_K),
        layout=SHARED_LAYOUT_X_SCALES,
    )
    w_desc_init = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=w_base,
        shape=(N // PRESHUFFLE_FACTOR_W, (K // 2) * PRESHUFFLE_FACTOR_W),
        strides=(stride_w_n, stride_w_k),
        block_shape=(SHUFFLED_BLOCK_N_W, SHUFFLED_BLOCK_K_W),
        layout=SHARED_LAYOUT_W,
    )
    ws_desc_init = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=ws_base,
        shape=(
            N // PRESHUFFLE_FACTOR_WS,
            (K // MX_PACK_DIVISOR) * PRESHUFFLE_FACTOR_WS,
        ),
        strides=(stride_w_mx_n, stride_w_mx_k),
        block_shape=(SHUFFLED_BLOCK_N_WS, SHUFFLED_BLOCK_K_WS),
        layout=SHARED_LAYOUT_W_SCALES,
    )

    if HAS_MX_OUT:
        NUM_QB: gl.constexpr = OUT_BLOCK_N // 32
        ST_TPW_N: gl.constexpr = min(NUM_QB, 32)
        ST_LAYOUT: gl.constexpr = gl.BlockedLayout(
            [1, 32], [32 // ST_TPW_N, ST_TPW_N], [num_warps, 1], [1, 0]
        )
    else:
        ST_TPW_N: gl.constexpr = min(OUT_BLOCK_N // 8, 32)
        ST_LAYOUT: gl.constexpr = gl.BlockedLayout(
            [1, 8], [32 // ST_TPW_N, ST_TPW_N], [num_warps, 1], [1, 0]
        )
    offs_om = BLOCK_M * block_id + gl.arange(
        0, BLOCK_M, layout=gl.SliceLayout(1, ST_LAYOUT)
    )
    mask_om = offs_om < M
    if Gammas is not None:
        offs_gm = BLOCK_M * block_id + gl.arange(
            0, BLOCK_M, layout=gl.SliceLayout(1, WMMA_LAYOUT)
        )
        gammas_reg = gl.amd.gfx1250.buffer_load(
            Gammas + start_m, offs_gm, mask=offs_gm < M, other=0.0
        )

    if X_RESIDENT:
        xd = x_desc_init
        xsd = xs_desc_init
        for ks in gl.static_range(NUM_K_ITER):
            if GATHER:
                gl.amd.gfx1250.tdm.async_gather(xd, offs_x_m, x_buffer.index(ks))
                gl.amd.gfx1250.tdm.async_gather(xsd, offs_x_m, xs_buffer.index(ks))
            else:
                gl.amd.gfx1250.tdm.async_load(xd, [off_x_m, 0], x_buffer.index(ks))
                gl.amd.gfx1250.tdm.async_load(xsd, [off_x_m, 0], xs_buffer.index(ks))
            xd = gl.amd.gfx1250.tdm.update_tensor_descriptor(
                xd, add_offsets=[0, PACKED_BLOCK_K_X], clamp_bounds=CLAMP_BOUNDS
            )
            xsd = gl.amd.gfx1250.tdm.update_tensor_descriptor(
                xsd, add_offsets=[0, MX_SCALE_BLOCK_K], clamp_bounds=CLAMP_BOUNDS
            )
        if NUM_K_ITER > 4:
            gl.amd.gfx1250.tdm.async_wait(0)

    pid_n0 = n_grp * N_ITERS
    n_tiles_here = gl.minimum(N_ITERS, num_blocks_n - pid_n0)
    if n_tiles_here <= 0:
        if X_RESIDENT:
            gl.amd.gfx1250.tdm.async_wait(0)
        return

    for tile in range(n_tiles_here):
        pid_n = pid_n0 + tile
        off_w_n = pid_n * SHUFFLED_BLOCK_N_W
        off_w_n_scale = pid_n * SHUFFLED_BLOCK_N_WS
        x_desc = x_desc_init
        xs_desc = xs_desc_init
        w_desc = w_desc_init
        ws_desc = ws_desc_init

        load_idx = 0
        wmma_idx = 0

        # Prologue: fill NUM_BUFFERS - 1 slots
        for _ in gl.static_range(NUM_BUFFERS - 1):
            gl.amd.gfx1250.tdm.async_load(
                w_desc,
                [off_w_n, 0],
                w_buffer.index(load_idx % NUM_BUFFERS),
                cache_modifier=W_CACHE,
            )
            gl.amd.gfx1250.tdm.async_load(
                ws_desc,
                [off_w_n_scale, 0],
                ws_buffer.index(load_idx % NUM_BUFFERS),
                cache_modifier=W_CACHE,
            )
            if not X_RESIDENT:
                if GATHER:
                    gl.amd.gfx1250.tdm.async_gather(
                        x_desc, offs_x_m, x_buffer.index(load_idx % NUM_BUFFERS)
                    )
                    gl.amd.gfx1250.tdm.async_gather(
                        xs_desc, offs_x_m, xs_buffer.index(load_idx % NUM_BUFFERS)
                    )
                else:
                    gl.amd.gfx1250.tdm.async_load(
                        x_desc, [off_x_m, 0], x_buffer.index(load_idx % NUM_BUFFERS)
                    )
                    gl.amd.gfx1250.tdm.async_load(
                        xs_desc, [off_x_m, 0], xs_buffer.index(load_idx % NUM_BUFFERS)
                    )
                x_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
                    x_desc, add_offsets=[0, PACKED_BLOCK_K_X], clamp_bounds=CLAMP_BOUNDS
                )
                xs_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
                    xs_desc,
                    add_offsets=[0, MX_SCALE_BLOCK_K],
                    clamp_bounds=CLAMP_BOUNDS,
                )
            w_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
                w_desc, add_offsets=[0, SHUFFLED_BLOCK_K_W], clamp_bounds=CLAMP_BOUNDS
            )
            ws_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
                ws_desc, add_offsets=[0, SHUFFLED_BLOCK_K_WS], clamp_bounds=CLAMP_BOUNDS
            )
            load_idx += 1

        acc = gl.zeros((BLOCK_M, BLOCK_N), dtype=gl.float32, layout=WMMA_LAYOUT)

        for _ in range(NUM_K_ITER - (NUM_BUFFERS - 1)):
            gl.amd.gfx1250.tdm.async_load(
                w_desc,
                [off_w_n, 0],
                w_buffer.index(load_idx % NUM_BUFFERS),
                cache_modifier=W_CACHE,
            )
            gl.amd.gfx1250.tdm.async_load(
                ws_desc,
                [off_w_n_scale, 0],
                ws_buffer.index(load_idx % NUM_BUFFERS),
                cache_modifier=W_CACHE,
            )
            if not X_RESIDENT:
                if GATHER:
                    gl.amd.gfx1250.tdm.async_gather(
                        x_desc, offs_x_m, x_buffer.index(load_idx % NUM_BUFFERS)
                    )
                    gl.amd.gfx1250.tdm.async_gather(
                        xs_desc, offs_x_m, xs_buffer.index(load_idx % NUM_BUFFERS)
                    )
                else:
                    gl.amd.gfx1250.tdm.async_load(
                        x_desc, [off_x_m, 0], x_buffer.index(load_idx % NUM_BUFFERS)
                    )
                    gl.amd.gfx1250.tdm.async_load(
                        xs_desc, [off_x_m, 0], xs_buffer.index(load_idx % NUM_BUFFERS)
                    )
                x_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
                    x_desc, add_offsets=[0, PACKED_BLOCK_K_X], clamp_bounds=CLAMP_BOUNDS
                )
                xs_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
                    xs_desc,
                    add_offsets=[0, MX_SCALE_BLOCK_K],
                    clamp_bounds=CLAMP_BOUNDS,
                )
            w_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
                w_desc, add_offsets=[0, SHUFFLED_BLOCK_K_W], clamp_bounds=CLAMP_BOUNDS
            )
            ws_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
                ws_desc, add_offsets=[0, SHUFFLED_BLOCK_K_WS], clamp_bounds=CLAMP_BOUNDS
            )
            load_idx += 1

            gl.amd.gfx1250.tdm.async_wait((NUM_BUFFERS - 1) * TDM_OPS_TILE)
            ws_slot = wmma_idx % NUM_BUFFERS
            x_slot_i = wmma_idx if X_RESIDENT else ws_slot
            cur_w = (
                unshuffle_weights_gfx1250(
                    w_buffer.index(ws_slot), BLOCK_N, PACKED_BLOCK_K_W
                )
                .permute((1, 0))
                .load(layout=DOT_LAYOUT_W)
            )
            cur_x = x_buffer.index(x_slot_i).load(layout=DOT_LAYOUT_X)
            cur_ws = unswizzle_scales_gfx1250(
                ws_buffer.index(ws_slot), BLOCK_N, MX_SCALE_BLOCK_K, 32, 4
            ).load(layout=DOT_LAYOUT_W_SCALES_FULL)
            cur_xs = xs_buffer.index(x_slot_i).load(layout=DOT_LAYOUT_X_SCALES_FULL)
            wmma_idx += 1
            acc = gl.amd.gfx1250.wmma_scaled(
                cur_x, cur_xs, "e2m1", cur_w, cur_ws, "e2m1", acc
            )

        for k_ep in gl.static_range(NUM_BUFFERS - 1):
            gl.amd.gfx1250.tdm.async_wait((NUM_BUFFERS - 2 - k_ep) * TDM_OPS_TILE)
            ws_slot = wmma_idx % NUM_BUFFERS
            x_slot_i = wmma_idx if X_RESIDENT else ws_slot
            cur_w = (
                unshuffle_weights_gfx1250(
                    w_buffer.index(ws_slot), BLOCK_N, PACKED_BLOCK_K_W
                )
                .permute((1, 0))
                .load(layout=DOT_LAYOUT_W)
            )
            cur_x = x_buffer.index(x_slot_i).load(layout=DOT_LAYOUT_X)
            cur_ws = unswizzle_scales_gfx1250(
                ws_buffer.index(ws_slot), BLOCK_N, MX_SCALE_BLOCK_K, 32, 4
            ).load(layout=DOT_LAYOUT_W_SCALES_FULL)
            cur_xs = xs_buffer.index(x_slot_i).load(layout=DOT_LAYOUT_X_SCALES_FULL)
            wmma_idx += 1
            acc = gl.amd.gfx1250.wmma_scaled(
                cur_x, cur_xs, "e2m1", cur_w, cur_ws, "e2m1", acc
            )

        if KIMI_EPILOGUE == 5:
            out = _situ(acc, 4.0, 25.0)
            out = gl.convert_layout(out, ST_LAYOUT)
        else:
            if Gammas is not None:
                acc = acc * gammas_reg[:, None]
            out = gl.convert_layout(acc.to(gl.bfloat16), ST_LAYOUT)

        if HAS_MX_OUT:
            packed, bs_e8m0 = _kimi_roundup_fp4(out, BLOCK_M, OUT_BLOCK_N, True)
            offs_m_p = BLOCK_M * block_id + gl.arange(0, BLOCK_M)
            offs_n_p = pid_n * (OUT_BLOCK_N // 2) + gl.arange(0, OUT_BLOCK_N // 2)
            gl.store(
                Y
                + (start_m + offs_m_p).to(index_type)[:, None] * stride_y_m
                + offs_n_p[None, :] * stride_y_n,
                packed,
                mask=(offs_m_p[:, None] < M) & (offs_n_p[None, :] < yN // 2),
            )
            offs_m_s = BLOCK_M * block_id + gl.arange(0, BLOCK_M)
            offs_n_s = pid_n * NUM_QB + gl.arange(0, NUM_QB)
            gl.store(
                YMxScale
                + (start_m + offs_m_s).to(index_type)[:, None] * stride_y_mx_m
                + offs_n_s[None, :] * stride_y_mx_n,
                bs_e8m0,
                mask=(offs_m_s[:, None] < M) & (offs_n_s[None, :] < (yN // 32)),
            )
        else:
            offs_on = OUT_BLOCK_N * pid_n + gl.arange(
                0, OUT_BLOCK_N, layout=gl.SliceLayout(0, ST_LAYOUT)
            )
            gl.amd.gfx1250.buffer_store(
                out,
                Y + start_m.to(gl.int64) * stride_y_m,
                offs_om[:, None] * stride_y_m + offs_on[None, :] * stride_y_n,
                mask=mask_om[:, None] & (offs_on < yN)[None, :],
            )
        if N_ITERS > 1:
            gl.barrier()


def launch_w13_v2(
    x,
    x_scales,
    w13,
    w13_scales,
    route,
    *,
    block_n: int = 512,
    block_k: int = 256,
    num_buffers: int = 2,
    n_iters: int = 3,
    x_resident: bool = False,
    num_warps: int = 4,
    xcd_swizzle: int = 1,
    fuse_ws: bool = False,
    warp_layout_mode: int = 0,
    use_decode: bool = False,
):
    rd, gi, _ = route
    bm = rd.block_m
    num_tokens = x.shape[0]
    M = gi.shape[0]
    K = x.shape[1] * 2
    N = w13.shape[-1] * 16
    y_packed = torch.empty((M, N // 4), dtype=torch.uint8, device=x.device)
    y_scale = torch.empty((M, N // 64), dtype=torch.uint8, device=x.device)

    expt_data = rd.expt_data
    grid_m = rd.n_blocks(M, bm)
    num_blocks_n = triton.cdiv(N, block_n)
    grid_n_groups = triton.cdiv(num_blocks_n, n_iters)
    grid = (grid_m * grid_n_groups,)
    g_bw = 16 if gi.dtype == torch.uint16 else 32
    lays = get_v2_layouts(bm, block_n, block_k, num_warps, True, g_bw, warp_layout_mode)
    upcast = (M * max(y_packed.stride(0), K // 2) > (1 << 30)) or (
        w13.numel() > (1 << 30)
    )

    if use_decode:
        _moe_gemm_a4w4_decode_v2[grid](
            y_packed,
            y_packed.stride(0),
            y_packed.stride(1),
            x,
            x.stride(0),
            x.stride(1),
            x_scales,
            x_scales.stride(0),
            x_scales.stride(1),
            w13,
            w13.stride(0),
            w13.stride(1),
            w13.stride(2),
            w13_scales,
            w13_scales.stride(0),
            w13_scales.stride(1),
            w13_scales.stride(2),
            None,
            num_tokens,
            N,
            K,
            gi,
            expt_data.hist,
            expt_data.token_offs_raw,
            expt_data.token_offs_pad[-1],
            expt_data.block_pid_map,
            grid_m,
            num_blocks_n,
            N_EXPTS_ACT=16,
            ACTIVATION_REDUCTION_N=2,
            BLOCK_M=bm,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            NUM_BUFFERS=num_buffers,
            N_ITERS=n_iters,
            X_RESIDENT=x_resident,
            XCD_SWIZZLE=xcd_swizzle,
            UPCAST_INDICES=upcast,
            CLAMP_BOUNDS=False,
            WMMA_LAYOUT=lays["WMMA_LAYOUT"],
            DOT_LAYOUT_X=lays["DOT_LAYOUT_X"],
            DOT_LAYOUT_W=lays["DOT_LAYOUT_W"],
            DOT_LAYOUT_X_SCALES_FULL=lays["DOT_LAYOUT_X_SCALES_FULL"],
            DOT_LAYOUT_W_SCALES_FULL=lays["DOT_LAYOUT_W_SCALES_FULL"],
            GATHER_IDX_LAYOUT=lays["GATHER_IDX_LAYOUT"],
            SHARED_LAYOUT_X=lays["SHARED_LAYOUT_X"],
            SHARED_LAYOUT_W=lays["SHARED_LAYOUT_W"],
            SHARED_LAYOUT_X_SCALES=lays["SHARED_LAYOUT_X_SCALES"],
            SHARED_LAYOUT_W_SCALES=lays["SHARED_LAYOUT_W_SCALES"],
            YMxScale=y_scale,
            stride_y_mx_m=y_scale.stride(0),
            stride_y_mx_n=y_scale.stride(1),
            HAS_MX_OUT=True,
            KIMI_EPILOGUE=5,
            num_warps=num_warps,
        )
    else:
        _moe_gemm_a4w4_prefill_v2[grid](
            y_packed,
            y_packed.stride(0),
            y_packed.stride(1),
            x,
            x.stride(0),
            x.stride(1),
            x_scales,
            x_scales.stride(0),
            x_scales.stride(1),
            w13,
            w13.stride(0),
            w13.stride(1),
            w13.stride(2),
            w13_scales,
            w13_scales.stride(0),
            w13_scales.stride(1),
            w13_scales.stride(2),
            None,
            num_tokens,
            N,
            K,
            gi,
            expt_data.hist,
            expt_data.token_offs_raw,
            expt_data.token_offs_pad[-1],
            expt_data.block_pid_map,
            grid_m,
            num_blocks_n,
            N_EXPTS_ACT=16,
            ACTIVATION_REDUCTION_N=2,
            BLOCK_M=bm,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            NUM_BUFFERS=num_buffers,
            N_ITERS=n_iters,
            X_RESIDENT=x_resident,
            XCD_SWIZZLE=xcd_swizzle,
            UPCAST_INDICES=upcast,
            CLAMP_BOUNDS=False,
            FUSE_WS=fuse_ws,
            WMMA_LAYOUT=lays["WMMA_LAYOUT"],
            DOT_LAYOUT_X=lays["DOT_LAYOUT_X"],
            DOT_LAYOUT_W=lays["DOT_LAYOUT_W"],
            DOT_LAYOUT_X_SCALES_HALF=lays["DOT_LAYOUT_X_SCALES_HALF"],
            DOT_LAYOUT_W_SCALES_HALF=lays["DOT_LAYOUT_W_SCALES_HALF"],
            GATHER_IDX_LAYOUT=lays["GATHER_IDX_LAYOUT"],
            SHARED_LAYOUT_X=lays["SHARED_LAYOUT_X"],
            SHARED_LAYOUT_W=lays["SHARED_LAYOUT_W"],
            SHARED_LAYOUT_X_SCALES=lays["SHARED_LAYOUT_X_SCALES"],
            SHARED_LAYOUT_W_SCALES=lays["SHARED_LAYOUT_W_SCALES"],
            YMxScale=y_scale,
            stride_y_mx_m=y_scale.stride(0),
            stride_y_mx_n=y_scale.stride(1),
            HAS_MX_OUT=True,
            KIMI_EPILOGUE=5,
            num_warps=num_warps,
        )
    return y_packed, y_scale


def launch_w2_v2(
    x,
    x_scales,
    w2,
    w2_scales,
    route,
    *,
    block_n: int = 512,
    block_k: int = 256,
    num_buffers: int = 2,
    n_iters: int = 7,
    x_resident: bool = True,
    num_warps: int = 4,
    xcd_swizzle: int = 1,
    fuse_ws: bool = False,
    warp_layout_mode: int = 0,
    use_decode: bool = False,
    do_reduce: bool = True,
    y_out=None,
    w_cache: str = "",
):
    rd, _, si = route
    bm = rd.block_m
    M = x.shape[0]
    K = x.shape[1] * 2
    N = w2.shape[-1] * 16
    y_mat = (
        y_out
        if y_out is not None
        else torch.empty((1, M, N), dtype=torch.bfloat16, device=x.device)
    )

    expt_data = rd.expt_data
    grid_m = rd.n_blocks(M, bm)
    num_blocks_n = triton.cdiv(N, block_n)
    grid_n_groups = triton.cdiv(num_blocks_n, n_iters)
    grid = (grid_m * grid_n_groups,)
    lays = get_v2_layouts(bm, block_n, block_k, num_warps, False, 0, warp_layout_mode)
    upcast = (M * N > (1 << 30)) or (w2.numel() > (1 << 30))

    if use_decode:
        _moe_gemm_a4w4_decode_v2[grid](
            y_mat,
            y_mat.stride(1),
            y_mat.stride(2),
            x,
            x.stride(0),
            x.stride(1),
            x_scales,
            x_scales.stride(0),
            x_scales.stride(1),
            w2,
            w2.stride(0),
            w2.stride(1),
            w2.stride(2),
            w2_scales,
            w2_scales.stride(0),
            w2_scales.stride(1),
            w2_scales.stride(2),
            rd.gate_scal,
            M,
            N,
            K,
            None,
            expt_data.hist,
            expt_data.token_offs_raw,
            expt_data.token_offs_pad[-1],
            expt_data.block_pid_map,
            grid_m,
            num_blocks_n,
            N_EXPTS_ACT=16,
            ACTIVATION_REDUCTION_N=1,
            BLOCK_M=bm,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            NUM_BUFFERS=num_buffers,
            N_ITERS=n_iters,
            X_RESIDENT=x_resident,
            XCD_SWIZZLE=xcd_swizzle,
            UPCAST_INDICES=upcast,
            CLAMP_BOUNDS=False,
            WMMA_LAYOUT=lays["WMMA_LAYOUT"],
            DOT_LAYOUT_X=lays["DOT_LAYOUT_X"],
            DOT_LAYOUT_W=lays["DOT_LAYOUT_W"],
            DOT_LAYOUT_X_SCALES_FULL=lays["DOT_LAYOUT_X_SCALES_FULL"],
            DOT_LAYOUT_W_SCALES_FULL=lays["DOT_LAYOUT_W_SCALES_FULL"],
            GATHER_IDX_LAYOUT=None,
            SHARED_LAYOUT_X=lays["SHARED_LAYOUT_X"],
            SHARED_LAYOUT_W=lays["SHARED_LAYOUT_W"],
            SHARED_LAYOUT_X_SCALES=lays["SHARED_LAYOUT_X_SCALES"],
            SHARED_LAYOUT_W_SCALES=lays["SHARED_LAYOUT_W_SCALES"],
            HAS_MX_OUT=False,
            KIMI_EPILOGUE=0,
            num_warps=num_warps,
            W_CACHE=w_cache,
        )
    else:
        _moe_gemm_a4w4_prefill_v2[grid](
            y_mat,
            y_mat.stride(1),
            y_mat.stride(2),
            x,
            x.stride(0),
            x.stride(1),
            x_scales,
            x_scales.stride(0),
            x_scales.stride(1),
            w2,
            w2.stride(0),
            w2.stride(1),
            w2.stride(2),
            w2_scales,
            w2_scales.stride(0),
            w2_scales.stride(1),
            w2_scales.stride(2),
            rd.gate_scal,
            M,
            N,
            K,
            None,
            expt_data.hist,
            expt_data.token_offs_raw,
            expt_data.token_offs_pad[-1],
            expt_data.block_pid_map,
            grid_m,
            num_blocks_n,
            N_EXPTS_ACT=16,
            ACTIVATION_REDUCTION_N=1,
            BLOCK_M=bm,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            NUM_BUFFERS=num_buffers,
            N_ITERS=n_iters,
            X_RESIDENT=x_resident,
            XCD_SWIZZLE=xcd_swizzle,
            UPCAST_INDICES=upcast,
            CLAMP_BOUNDS=False,
            FUSE_WS=fuse_ws,
            WMMA_LAYOUT=lays["WMMA_LAYOUT"],
            DOT_LAYOUT_X=lays["DOT_LAYOUT_X"],
            DOT_LAYOUT_W=lays["DOT_LAYOUT_W"],
            DOT_LAYOUT_X_SCALES_HALF=lays["DOT_LAYOUT_X_SCALES_HALF"],
            DOT_LAYOUT_W_SCALES_HALF=lays["DOT_LAYOUT_W_SCALES_HALF"],
            GATHER_IDX_LAYOUT=None,
            SHARED_LAYOUT_X=lays["SHARED_LAYOUT_X"],
            SHARED_LAYOUT_W=lays["SHARED_LAYOUT_W"],
            SHARED_LAYOUT_X_SCALES=lays["SHARED_LAYOUT_X_SCALES"],
            SHARED_LAYOUT_W_SCALES=lays["SHARED_LAYOUT_W_SCALES"],
            HAS_MX_OUT=False,
            KIMI_EPILOGUE=0,
            num_warps=num_warps,
        )
    if not do_reduce:
        return y_mat
    y_rows = si.shape[0] // 16
    y_final = validate_reduce_out(None, (y_rows, N), torch.bfloat16, x.device)
    return reduce_grouped(
        y_mat, si.view(-1, 16), y_final, False, 1.0, 1.0, 1, out_dtype=torch.bfloat16
    )
