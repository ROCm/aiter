# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Fused MXFP4 MoE MLP (moe1 + swiglu + MXFP4 requant + moe2) decode kernel for gfx1250.

One launch replaces the pair  moe_gemm_a4w4(out_mx_quant=True) -> moe_gemm_a4w4(scatter).

Work split. The intermediate (post-swiglu) width K2 = N1 // 2 is cut into
S = N1 // BLOCK_N1 slices of NI = BLOCK_N1 // 2 columns. One program owns one
(expert, m-block, slice) triple:

  1. GEMM1:  acc1[BLOCK_M, BLOCK_N1] = X[rows, K1] @ W1[e][:, slice]   (K1 loop, TDM ring)
  2. bias1 + swiglu + MXFP4 requant -> [BLOCK_M, NI] e2m1 + e8m0 scales, kept in LDS
  3. GEMM2:  for every N2 chunk: P[BLOCK_M, BLOCK_N2] = A2[BLOCK_M, NI] @ W2[e][slice, chunk]
     (K2 of this program is exactly its slice, so one WMMA K-pass per chunk)
  4. epilogue: (+ bias2 on slice 0) * gammas, store the bf16 partial to Y[slice, row, :]

The S partials of a row are summed by the grouped reduce that follows (reduce_grouped,
which also folds the top-k gates of a token). The weights of an expert are read exactly
once; the intermediate never leaves the chip.
"""

import functools

import torch
import triton
import triton.language as tl
import triton.experimental.gluon.language as gl
from triton.experimental import gluon

from aiter.ops.triton._gluon_kernels.gfx1250.moe.moe_op_gemm_a4w4 import (
    _fp4_wmma_m,
    unshuffle_weights_gfx1250,
    unswizzle_scales_gfx1250,
)
from aiter.ops.triton._gluon_kernels.gfx1250.quant.fused_mxfp4_quant import (
    _mxfp4_quant_op,
)
from aiter.ops.triton._triton_kernels.moe.activations import _swiglu
from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

_FUSED_REPR_KEYS = [
    "BLOCK_M",
    "BLOCK_N1",
    "BLOCK_N2",
    "NUM_BUFFERS",
    "num_warps",
]
_moe_mlp_a4w4_fused_decode_repr = make_kernel_repr(
    "_moe_mlp_a4w4_fused_decode", _FUSED_REPR_KEYS
)

MXFP4_QUANT_BLOCK_SIZE = 32
PRESHUFFLE_FACTOR_W = 16
PRESHUFFLE_FACTOR_WS = 32
SCALE_KWIDTH = 4


# -----------------------------------------------------------------------------
# Tile configuration
# -----------------------------------------------------------------------------


def fused_decode_config(n_rows, N1, K1, N2):
    """Tile configuration of the fused decode kernel for `n_rows` gate rows.

    BLOCK_N1 // 2 = NI is the width of the intermediate slice one program owns; it is also the
    K tile of GEMM1 and the whole K of that program's GEMM2, so it must be a multiple of 128
    (one WMMA K pass). The number of slices is S = N1 // BLOCK_N1. BLOCK_N1 == BLOCK_N2 and
    NUM_BUFFERS slots of one shared ring serve both GEMMs. The ring is small on purpose: the
    fewer LDS bytes a program holds, the more programs are resident per CU (320 KB LDS).
    """
    # tuned on gfx1250 (Muse Spark TP4: N1 = 2048, K1 = 4096, N2 = 4096, 256 experts, top-8)
    if n_rows <= 64:
        # batch <= 8: 64 blocks x S = 4 slices = at most 256 programs (~232 live), i.e. one program per CU, so
        # the LDS of the CU is half idle: a third ring slot (~221 KB per program) keeps 2-3 weight stages
        # in flight per CU instead of 1-2 at no occupancy cost (and two programs can no longer share a CU)
        return {"BLOCK_N1": 512, "BLOCK_N2": 512, "NUM_BUFFERS": 3, "num_warps": 8}
    if 176 < n_rows <= 224:  # batch 23..28: more, smaller programs balance the CUs best
        return {"BLOCK_N1": 256, "BLOCK_N2": 256, "NUM_BUFFERS": 3, "num_warps": 4}
    return {"BLOCK_N1": 512, "BLOCK_N2": 512, "NUM_BUFFERS": 2, "num_warps": 8}


def fused_decode_unsupported_reason(cfg, N1, K1, N2, block_m):
    """None when `cfg` can run a problem of this shape, else a short reason."""
    bn1, bn2, nb = cfg["BLOCK_N1"], cfg["BLOCK_N2"], cfg["NUM_BUFFERS"]
    nw = cfg["num_warps"]
    if block_m != 16:
        return f"block_m {block_m} != 16"
    if bn1 != bn2:
        return f"BLOCK_N1 {bn1} != BLOCK_N2 {bn2} (one ring serves both GEMMs)"
    ni = bn1 // 2
    if ni % 128 != 0:
        return f"BLOCK_N1 // 2 = {ni} must be a multiple of 128"
    if N1 % bn1 != 0:
        return f"N1 {N1} not divisible by BLOCK_N1 {bn1}"
    if K1 % ni != 0:
        return f"K1 {K1} not divisible by the K tile {ni}"
    if N2 % bn2 != 0:
        return f"N2 {N2} not divisible by BLOCK_N2 {bn2}"
    if bn1 < 16 * nw:
        return f"{nw} warps need BLOCK_N1 >= {16 * nw}"
    if nb < 2 or K1 // ni < nb or N2 // bn2 < nb:
        return "NUM_BUFFERS must be >= 2 and <= the number of GEMM1 / GEMM2 stages"
    return None


# -----------------------------------------------------------------------------
# Layouts
# -----------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)  # noqa: UP033
def get_moe_mlp_a4w4_fused_layouts(
    BLOCK_M,
    BLOCK_N1,
    num_warps,
    gather_idx_bitwidth,
):
    NI = BLOCK_N1 // 2
    BLOCK_K1 = NI  # GEMM1 K tile
    BLOCK_K2 = NI  # K of this program's GEMM2
    BLOCK_N2 = BLOCK_N1  # one ring serves both GEMMs
    warp_bases = [[0, 1 << i] for i in range(num_warps.bit_length() - 1)]

    def wmma(instr_k):
        return gl.amd.AMDWMMALayout(
            version=3,
            transposed=True,
            warp_bases=warp_bases,
            reg_bases=[],
            instr_shape=[_fp4_wmma_m(), 16, instr_k],
        )

    WMMA_LAYOUT1 = wmma(128)
    WMMA_LAYOUT2 = wmma(128)
    WMMA_PACKED = wmma(64)
    DOT_LAYOUT_X1 = gl.DotOperandLayout(
        operand_index=0, parent=WMMA_PACKED, k_width=16
    )
    DOT_LAYOUT_W1 = gl.DotOperandLayout(
        operand_index=1, parent=WMMA_PACKED, k_width=16
    )
    DOT_LAYOUT_X2 = DOT_LAYOUT_X1
    DOT_LAYOUT_W2 = DOT_LAYOUT_W1
    MX1 = BLOCK_K1 // MXFP4_QUANT_BLOCK_SIZE
    MX2 = BLOCK_K2 // MXFP4_QUANT_BLOCK_SIZE
    DOT_LAYOUT_X1_SCALES = gl.amd.gfx1250.get_wmma_scale_layout(
        DOT_LAYOUT_X1, [BLOCK_M, MX1]
    )
    DOT_LAYOUT_W1_SCALES = gl.amd.gfx1250.get_wmma_scale_layout(
        DOT_LAYOUT_W1, [BLOCK_N1, MX1]
    )
    DOT_LAYOUT_X2_SCALES = gl.amd.gfx1250.get_wmma_scale_layout(
        DOT_LAYOUT_X2, [BLOCK_M, MX2]
    )
    DOT_LAYOUT_W2_SCALES = gl.amd.gfx1250.get_wmma_scale_layout(
        DOT_LAYOUT_W2, [BLOCK_N2, MX2]
    )

    GATHER_IDX_LAYOUT = gl.SliceLayout(
        0,
        gl.BlockedLayout(
            size_per_thread=[1, 256 // gather_idx_bitwidth],
            threads_per_warp=[32, 1],
            warps_per_cta=[1, num_warps],
            order=[0, 1],
        ),
    )

    # partial stores (fp32): 4 values (16 B) per lane, a warp covers whole 128-column row segments
    store_wm = min(num_warps, BLOCK_M)
    STORE_LAYOUT = gl.BlockedLayout(
        size_per_thread=[1, 4],
        threads_per_warp=[1, 32],
        warps_per_cta=[store_wm, num_warps // store_wm],
        order=[1, 0],
    )

    flat = gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[1, 0])
    SHARED_LAYOUT_X1 = gl.PaddedSharedLayout.with_identity_for(
        interval_padding_pairs=[[BLOCK_K1 // 2, 16]],
        shape=[BLOCK_M, BLOCK_K1 // 2],
        order=[1, 0],
    )
    SHARED_LAYOUT_X2 = gl.PaddedSharedLayout.with_identity_for(
        interval_padding_pairs=[[NI // 2, 16]],
        shape=[BLOCK_M, NI // 2],
        order=[1, 0],
    )
    return {
        "WMMA_LAYOUT1": WMMA_LAYOUT1,
        "WMMA_LAYOUT2": WMMA_LAYOUT2,
        "DOT_LAYOUT_X1": DOT_LAYOUT_X1,
        "DOT_LAYOUT_W1": DOT_LAYOUT_W1,
        "DOT_LAYOUT_X1_SCALES": DOT_LAYOUT_X1_SCALES,
        "DOT_LAYOUT_W1_SCALES": DOT_LAYOUT_W1_SCALES,
        "DOT_LAYOUT_X2": DOT_LAYOUT_X2,
        "DOT_LAYOUT_W2": DOT_LAYOUT_W2,
        "DOT_LAYOUT_X2_SCALES": DOT_LAYOUT_X2_SCALES,
        "DOT_LAYOUT_W2_SCALES": DOT_LAYOUT_W2_SCALES,
        "GATHER_IDX_LAYOUT": GATHER_IDX_LAYOUT,
        "STORE_LAYOUT": STORE_LAYOUT,
        "SHARED_LAYOUT_X1": SHARED_LAYOUT_X1,
        "SHARED_LAYOUT_X2": SHARED_LAYOUT_X2,
        "SHARED_LAYOUT_XS": flat,
        "SHARED_LAYOUT_W": flat,
        "SHARED_LAYOUT_WS": flat,
    }


# -----------------------------------------------------------------------------
# Kernel
# -----------------------------------------------------------------------------


@gluon.jit(
    do_not_specialize=["num_tokens"],
    repr=_moe_mlp_a4w4_fused_decode_repr,
)
def _moe_mlp_a4w4_fused_decode(
    Y,
    stride_y_s,
    stride_y_m,
    stride_y_n,
    X,
    stride_x_m,
    stride_x_k,
    XMxScale,
    stride_x_mx_m,
    stride_x_mx_k,
    W1,
    stride_w1_e,
    stride_w1_k,
    stride_w1_n,
    W1MxScale,
    stride_w1_mx_e,
    stride_w1_mx_k,
    stride_w1_mx_n,
    B1,
    stride_b1_e,
    W2,
    stride_w2_e,
    stride_w2_k,
    stride_w2_n,
    W2MxScale,
    stride_w2_mx_e,
    stride_w2_mx_k,
    stride_w2_mx_n,
    B2,
    stride_b2_e,
    Gammas,
    num_tokens,
    N1: gl.constexpr,
    K1: gl.constexpr,
    N2: gl.constexpr,
    GatherIndx,
    ExptHist,
    ExptOffs,
    ExptData,
    grid_m,
    alpha,
    limit,
    ADD_RESIDUAL: gl.constexpr,
    N_EXPTS_ACT: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N1: gl.constexpr,
    BLOCK_N2: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    UPCAST_INDICES: gl.constexpr,
    # layouts
    WMMA_LAYOUT1: gl.constexpr,
    WMMA_LAYOUT2: gl.constexpr,
    DOT_LAYOUT_X1: gl.constexpr,
    DOT_LAYOUT_W1: gl.constexpr,
    DOT_LAYOUT_X1_SCALES: gl.constexpr,
    DOT_LAYOUT_W1_SCALES: gl.constexpr,
    DOT_LAYOUT_X2: gl.constexpr,
    DOT_LAYOUT_W2: gl.constexpr,
    DOT_LAYOUT_X2_SCALES: gl.constexpr,
    DOT_LAYOUT_W2_SCALES: gl.constexpr,
    GATHER_IDX_LAYOUT: gl.constexpr,
    STORE_LAYOUT: gl.constexpr,
    SHARED_LAYOUT_X1: gl.constexpr,
    SHARED_LAYOUT_X2: gl.constexpr,
    SHARED_LAYOUT_XS: gl.constexpr,
    SHARED_LAYOUT_W: gl.constexpr,
    SHARED_LAYOUT_WS: gl.constexpr,
    num_warps: gl.constexpr,
):
    MX: gl.constexpr = 32
    PRESHUFFLE_FACTOR_WS: gl.constexpr = 32
    SCALE_KWIDTH: gl.constexpr = 4
    NB: gl.constexpr = NUM_BUFFERS
    # weights are read exactly once per call: streaming (non-temporal) cache policy for every weight TDM load,
    # so they do not evict the re-read x tiles / routing data / partials from L2
    W_CM: gl.constexpr = ".cs"
    NI: gl.constexpr = BLOCK_N1 // 2  # intermediate columns owned by this program
    # GEMM1 K tile == GEMM2 K slice == NI, and BLOCK_N1 == BLOCK_N2: a W1 tile, a W1 scale tile,
    # a W2 chunk and a W2 scale chunk each have ONE shape, so a single ring serves both GEMMs and the
    # TDM stream runs without a bubble from the last W1 tile into the first W2 chunk.
    BLOCK_K: gl.constexpr = NI
    K2: gl.constexpr = N1 // 2  # full intermediate width
    OPS1: gl.constexpr = 4  # TDM ops per GEMM1 stage: w, x, w scales, x scales
    OPS2: gl.constexpr = 2  # TDM ops per GEMM2 stage: w, w scales
    NT1: gl.constexpr = K1 // BLOCK_K  # GEMM1 stages
    NT2: gl.constexpr = N2 // BLOCK_N2  # GEMM2 stages
    PACKED_BLOCK_K: gl.constexpr = BLOCK_K // 2
    MX_SCALE_BLOCK_K: gl.constexpr = BLOCK_K // MX
    SHUF_N_W: gl.constexpr = BLOCK_N1 // 16
    SHUF_K_W: gl.constexpr = PACKED_BLOCK_K * 16
    SHUF_N_WS: gl.constexpr = BLOCK_N1 // 32
    SHUF_K_WS: gl.constexpr = MX_SCALE_BLOCK_K * 32

    gl.static_assert(W1.dtype.element_ty == gl.uint8, "Weights must be uint8")
    gl.static_assert(X.dtype.element_ty == gl.uint8, "Activations must be uint8")
    gl.static_assert(NB >= 2, "the ring needs at least 2 slots")
    gl.static_assert(NI % 128 == 0, "BLOCK_N1 // 2 must be a multiple of 128")
    gl.static_assert(BLOCK_N1 == BLOCK_N2, "one ring serves both GEMMs: BLOCK_N1 == BLOCK_N2")
    gl.static_assert(NT1 >= NB and NT2 >= NB, "fewer stages than ring slots")

    pid = gl.program_id(0)
    index_type: gl.constexpr = gl.int64 if UPCAST_INDICES else gl.int32
    # n-major block order: all experts of slice 0 first, then slice 1, ...
    pid_m = pid % grid_m
    pid_s = pid // grid_m

    expt_data = gl.load(ExptData + pid_m)
    if expt_data == -1:
        return
    expt_id = expt_data & 0x0000FFFF
    block_id = expt_data >> 16

    # ------------------------------------------------ descriptors and ALL LDS buffers (up front)
    W1 += expt_id.to(index_type) * stride_w1_e
    W1MxScale += expt_id.to(index_type) * stride_w1_mx_e
    W2 += expt_id.to(index_type) * stride_w2_e
    W2MxScale += expt_id.to(index_type) * stride_w2_mx_e
    offs_w_n = pid_s * SHUF_N_W  # W1: this program's row block
    offs_ws_n = pid_s * SHUF_N_WS
    offs_k_w2 = pid_s * SHUF_K_W  # W2: this program's K slice
    offs_k_w2s = pid_s * SHUF_K_WS

    w_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=W1,
        shape=(N1 // 16, K1 // 2 * 16),
        strides=(stride_w1_n, stride_w1_k),
        block_shape=(SHUF_N_W, SHUF_K_W),
        layout=SHARED_LAYOUT_W,
    )
    ws_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=W1MxScale,
        shape=(N1 // 32, K1 // MX * 32),
        strides=(stride_w1_mx_n, stride_w1_mx_k),
        block_shape=(SHUF_N_WS, SHUF_K_WS),
        layout=SHARED_LAYOUT_WS,
    )
    w2_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=W2,
        shape=(N2 // 16, K2 // 2 * 16),
        strides=(stride_w2_n, stride_w2_k),
        block_shape=(SHUF_N_W, SHUF_K_W),
        layout=SHARED_LAYOUT_W,
    )
    w2s_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=W2MxScale,
        shape=(N2 // 32, K2 // MX * 32),
        strides=(stride_w2_mx_n, stride_w2_mx_k),
        block_shape=(SHUF_N_WS, SHUF_K_WS),
        layout=SHARED_LAYOUT_WS,
    )
    x_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=X,
        shape=(num_tokens, K1 // 2),
        strides=(stride_x_m, stride_x_k),
        block_shape=(BLOCK_M, PACKED_BLOCK_K),
        layout=SHARED_LAYOUT_X1,
    )
    xs_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=XMxScale,
        shape=(num_tokens, K1 // MX),
        strides=(stride_x_mx_m, stride_x_mx_k),
        block_shape=(BLOCK_M, MX_SCALE_BLOCK_K),
        layout=SHARED_LAYOUT_XS,
    )

    w_buffer = gl.allocate_shared_memory(
        w_desc.dtype, shape=[NB] + w_desc.block_shape, layout=w_desc.layout
    )
    ws_buffer = gl.allocate_shared_memory(
        ws_desc.dtype, shape=[NB] + ws_desc.block_shape, layout=ws_desc.layout
    )
    x_buffer = gl.allocate_shared_memory(
        x_desc.dtype, shape=[NB] + x_desc.block_shape, layout=x_desc.layout
    )
    xs_buffer = gl.allocate_shared_memory(
        xs_desc.dtype, shape=[NB] + xs_desc.block_shape, layout=xs_desc.layout
    )
    x2_buffer = gl.allocate_shared_memory(
        gl.uint8, shape=[BLOCK_M, NI // 2], layout=SHARED_LAYOUT_X2
    )
    x2_scales_buffer = gl.allocate_shared_memory(
        gl.uint8, shape=[BLOCK_M, NI // MX], layout=SHARED_LAYOUT_XS
    )

    # ------------------------------------------------ first TDM ops, before the routing chain
    # bias1 first: the oldest op, so it never lengthens a later wait. Then W / W-scales of stage 0:
    # they need only expt_id, so they are in flight while M, start_m and the gather indices (three
    # dependent global loads, ~2 us) are still being resolved.
    if B1 is not None:
        B1 += expt_id * stride_b1_e
        SHARED_LAYOUT_BIAS: gl.constexpr = gl.SwizzledSharedLayout(
            vec=1, per_phase=1, max_phase=1, order=[1, 0]
        )
        bias_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
            base=B1,
            shape=(1, N1),
            strides=(stride_b1_e, 1),
            block_shape=(1, BLOCK_N1),
            layout=SHARED_LAYOUT_BIAS,
        )
        bias_buffer = gl.allocate_shared_memory(
            bias_desc.dtype, shape=[1, BLOCK_N1], layout=bias_desc.layout
        )
        gl.amd.gfx1250.tdm.async_load(bias_desc, [0, pid_s * BLOCK_N1], bias_buffer)
    gl.amd.gfx1250.tdm.async_load(
        w_desc, [offs_w_n, 0], w_buffer.index(0), cache_modifier=W_CM
    )
    gl.amd.gfx1250.tdm.async_load(
        ws_desc, [offs_ws_n, 0], ws_buffer.index(0), cache_modifier=W_CM
    )

    M = gl.load(ExptHist + expt_id)
    start_m = gl.load(ExptOffs + expt_id)
    if GatherIndx.dtype.element_ty == gl.uint16:
        oob_idx = num_tokens.to(gl.uint16)
    else:
        oob_idx = num_tokens
    offs_x_m = BLOCK_M * block_id + gl.arange(0, BLOCK_M, layout=GATHER_IDX_LAYOUT)
    mask_idx = offs_x_m < M
    offs_x_m = offs_x_m % M
    GatherIndx += start_m
    offs_x_m = gl.load(GatherIndx + offs_x_m) // N_EXPTS_ACT
    offs_x_m = gl.where(mask_idx, offs_x_m, oob_idx)

    gl.amd.gfx1250.tdm.async_gather(x_desc, offs_x_m, x_buffer.index(0))
    gl.amd.gfx1250.tdm.async_gather(xs_desc, offs_x_m, xs_buffer.index(0))
    # destination rows of the partials: the flat (token * top-k + k) position of each gate row of this
    # block (GatherIndx was advanced by start_m above). The reduce then reads Y[s, g * K + k] directly,
    # with no scatter-index load in front of its data loads. Issued here so it is long done at the first store.
    offs_m_st = BLOCK_M * block_id + gl.arange(
        0, BLOCK_M, layout=gl.SliceLayout(1, STORE_LAYOUT)
    )
    row_st = gl.load(GatherIndx + offs_m_st, mask=offs_m_st < M, other=0)
    w_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
        w_desc, add_offsets=[0, SHUF_K_W]
    )
    ws_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
        ws_desc, add_offsets=[0, SHUF_K_WS]
    )
    x_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
        x_desc, add_offsets=[0, PACKED_BLOCK_K]
    )
    xs_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
        xs_desc, add_offsets=[0, MX_SCALE_BLOCK_K]
    )
    load_idx = 1

    # prologue: stages 1 .. NB-2 (stage 0 is already in flight)
    for _ in gl.static_range(NB - 2):
        gl.amd.gfx1250.tdm.async_load(
            w_desc, [offs_w_n, 0], w_buffer.index(load_idx % NB), cache_modifier=W_CM
        )
        gl.amd.gfx1250.tdm.async_gather(
            x_desc, offs_x_m, x_buffer.index(load_idx % NB)
        )
        gl.amd.gfx1250.tdm.async_load(
            ws_desc,
            [offs_ws_n, 0],
            ws_buffer.index(load_idx % NB),
            cache_modifier=W_CM,
        )
        gl.amd.gfx1250.tdm.async_gather(
            xs_desc, offs_x_m, xs_buffer.index(load_idx % NB)
        )
        w_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
            w_desc, add_offsets=[0, SHUF_K_W]
        )
        ws_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
            ws_desc, add_offsets=[0, SHUF_K_WS]
        )
        x_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
            x_desc, add_offsets=[0, PACKED_BLOCK_K]
        )
        xs_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
            xs_desc, add_offsets=[0, MX_SCALE_BLOCK_K]
        )
        load_idx += 1

    # epilogue operands of GEMM2 (gammas of this row block, bias2 of chunk 0): they depend only on M,
    # start_m, block_id and expt_id, so they are issued here and their global-load latency is hidden
    # behind GEMM1 instead of sitting between the requant and the first GEMM2 WMMA
    offs_m = BLOCK_M * block_id + gl.arange(
        0, BLOCK_M, layout=gl.SliceLayout(1, WMMA_LAYOUT2)
    )
    mask_m = offs_m < M
    if Gammas is not None:
        gammas = gl.amd.gfx1250.buffer_load(
            Gammas + start_m, offs_m, mask=mask_m, other=0.0
        )
    offs_n0 = gl.arange(0, BLOCK_N2, layout=gl.SliceLayout(0, WMMA_LAYOUT2))
    if B2 is not None:
        B2 += expt_id * stride_b2_e
        # bias2 of the NEXT chunk is loaded one chunk ahead in the GEMM2 loop (bias2 is added once,
        # by slice 0 only)
        bias2_cur = gl.amd.gfx1250.buffer_load(
            B2, offs_n0, mask=(offs_n0 < N2) & (pid_s == 0), other=0.0
        )

    acc = gl.zeros((BLOCK_M, BLOCK_N1), dtype=gl.float32, layout=WMMA_LAYOUT1)
    wmma_idx = 0

    # ------------------------------------------------ GEMM1 main loop: issue stage k+NB-1, consume k
    for _ in range(NT1 - (NB - 1)):
        gl.amd.gfx1250.tdm.async_load(
            w_desc, [offs_w_n, 0], w_buffer.index(load_idx % NB), cache_modifier=W_CM
        )
        gl.amd.gfx1250.tdm.async_gather(
            x_desc, offs_x_m, x_buffer.index(load_idx % NB)
        )
        gl.amd.gfx1250.tdm.async_load(
            ws_desc,
            [offs_ws_n, 0],
            ws_buffer.index(load_idx % NB),
            cache_modifier=W_CM,
        )
        gl.amd.gfx1250.tdm.async_gather(
            xs_desc, offs_x_m, xs_buffer.index(load_idx % NB)
        )
        w_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
            w_desc, add_offsets=[0, SHUF_K_W]
        )
        ws_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
            ws_desc, add_offsets=[0, SHUF_K_WS]
        )
        x_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
            x_desc, add_offsets=[0, PACKED_BLOCK_K]
        )
        xs_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
            xs_desc, add_offsets=[0, MX_SCALE_BLOCK_K]
        )
        load_idx += 1

        # w is the first op of a stage: wait for it alone, read it while the rest lands
        gl.amd.gfx1250.tdm.async_wait(NB * OPS1 - 1)
        cur_w = (
            unshuffle_weights_gfx1250(
                w_buffer.index(wmma_idx % NB), BLOCK_N1, PACKED_BLOCK_K
            )
            .permute((1, 0))
            .load(layout=DOT_LAYOUT_W1)
        )
        gl.amd.gfx1250.tdm.async_wait((NB - 1) * OPS1)
        cur_x = x_buffer.index(wmma_idx % NB).load(layout=DOT_LAYOUT_X1)
        cur_x_scales = xs_buffer.index(wmma_idx % NB).load(
            layout=DOT_LAYOUT_X1_SCALES
        )
        cur_w_scales = (
            unswizzle_scales_gfx1250(
                ws_buffer.index(wmma_idx % NB),
                BLOCK_N1,
                MX_SCALE_BLOCK_K,
                PRESHUFFLE_FACTOR_WS,
                SCALE_KWIDTH,
            )
        ).load(layout=DOT_LAYOUT_W1_SCALES)
        wmma_idx += 1
        acc = gl.amd.gfx1250.wmma_scaled(
            cur_x, cur_x_scales, "e2m1", cur_w, cur_w_scales, "e2m1", acc
        )

    # ------------------------------------------------ GEMM1 drain: the freed slots take W2 chunks
    # Stage NT1+i is W2 chunk i. After consuming the last W1 stage the NB-1 first chunks are in
    # flight, so GEMM2 starts with a full ring and the stream never idles across the swiglu/requant.
    # ops younger than W1 stage k are: 4 per W1 stage still unconsumed, 2 per W2 chunk issued.
    for i in gl.static_range(NB - 1):
        gl.amd.gfx1250.tdm.async_load(
            w2_desc,
            [i * SHUF_N_W, offs_k_w2],
            w_buffer.index(load_idx % NB),
            cache_modifier=W_CM,
        )
        gl.amd.gfx1250.tdm.async_load(
            w2s_desc,
            [i * SHUF_N_WS, offs_k_w2s],
            ws_buffer.index(load_idx % NB),
            cache_modifier=W_CM,
        )
        load_idx += 1
        gl.amd.gfx1250.tdm.async_wait((NB - 2 - i) * OPS1 + (i + 1) * OPS2 + 3)
        cur_w = (
            unshuffle_weights_gfx1250(
                w_buffer.index(wmma_idx % NB), BLOCK_N1, PACKED_BLOCK_K
            )
            .permute((1, 0))
            .load(layout=DOT_LAYOUT_W1)
        )
        gl.amd.gfx1250.tdm.async_wait((NB - 2 - i) * OPS1 + (i + 1) * OPS2)
        cur_x = x_buffer.index(wmma_idx % NB).load(layout=DOT_LAYOUT_X1)
        cur_x_scales = xs_buffer.index(wmma_idx % NB).load(
            layout=DOT_LAYOUT_X1_SCALES
        )
        cur_w_scales = (
            unswizzle_scales_gfx1250(
                ws_buffer.index(wmma_idx % NB),
                BLOCK_N1,
                MX_SCALE_BLOCK_K,
                PRESHUFFLE_FACTOR_WS,
                SCALE_KWIDTH,
            )
        ).load(layout=DOT_LAYOUT_W1_SCALES)
        wmma_idx += 1
        acc = gl.amd.gfx1250.wmma_scaled(
            cur_x, cur_x_scales, "e2m1", cur_w, cur_w_scales, "e2m1", acc
        )

    # ------------------------------------------------ bias1 + swiglu + MXFP4 requant -> LDS
    if B1 is not None:
        gl.amd.gfx1250.tdm.async_wait((NB - 1) * OPS2)  # bias1 is the oldest op: long done
        bias = bias_buffer.reshape((BLOCK_N1,)).load(
            layout=gl.SliceLayout(0, WMMA_LAYOUT1)
        )
        acc = acc + bias[None, :]
    out = _swiglu(acc, alpha, limit, ADD_RESIDUAL)
    out = gl.convert_layout(out, WMMA_LAYOUT1)
    # same rounding as the unfused path: bf16 first, then the MXFP4 quantizer
    packed, bs_e8m0 = _mxfp4_quant_op(
        out.to(gl.bfloat16).to(gl.float32), NI, BLOCK_M, MX
    )
    x2_buffer.store(packed)
    x2_scales_buffer.store(bs_e8m0)
    gl.barrier()
    a2 = x2_buffer.load(layout=DOT_LAYOUT_X2)
    a2_scales = x2_scales_buffer.load(layout=DOT_LAYOUT_X2_SCALES)

    # ------------------------------------------------ GEMM2 epilogue operands
    # (gammas / bias2 of chunk 0 were loaded before GEMM1)
    Y += pid_s.to(index_type) * stride_y_s
    # partials leave through a blocked layout (16 B per lane, whole row segments per warp): storing
    # straight from the WMMA layout is 1.3-1.6x slower end to end
    offs_n_st = gl.arange(0, BLOCK_N2, layout=gl.SliceLayout(0, STORE_LAYOUT))
    mask_st = (offs_m_st < M)[:, None] & (offs_n_st >= 0)[None, :]
    y_ptrs = (
        Y
        + row_st.to(index_type)[:, None] * stride_y_m
        + offs_n_st[None, :] * stride_y_n
    )

    # ------------------------------------------------ GEMM2 main loop: issue chunk c+NB-1, consume c
    ld2 = NB - 1
    for c in range(NT2 - (NB - 1)):
        gl.amd.gfx1250.tdm.async_load(
            w2_desc,
            [ld2 * SHUF_N_W, offs_k_w2],
            w_buffer.index(load_idx % NB),
            cache_modifier=W_CM,
        )
        gl.amd.gfx1250.tdm.async_load(
            w2s_desc,
            [ld2 * SHUF_N_WS, offs_k_w2s],
            ws_buffer.index(load_idx % NB),
            cache_modifier=W_CM,
        )
        load_idx += 1
        ld2 += 1
        if B2 is not None:
            offs_nb = (c + 1) * BLOCK_N2 + offs_n0
            bias2_nxt = gl.amd.gfx1250.buffer_load(
                B2, offs_nb, mask=(offs_nb < N2) & (pid_s == 0), other=0.0
            )
        gl.amd.gfx1250.tdm.async_wait((NB - 1) * OPS2)
        cur_w = (
            unshuffle_weights_gfx1250(
                w_buffer.index(wmma_idx % NB), BLOCK_N2, PACKED_BLOCK_K
            )
            .permute((1, 0))
            .load(layout=DOT_LAYOUT_W2)
        )
        cur_w_scales = (
            unswizzle_scales_gfx1250(
                ws_buffer.index(wmma_idx % NB),
                BLOCK_N2,
                MX_SCALE_BLOCK_K,
                PRESHUFFLE_FACTOR_WS,
                SCALE_KWIDTH,
            )
        ).load(layout=DOT_LAYOUT_W2_SCALES)
        wmma_idx += 1
        acc2 = gl.zeros((BLOCK_M, BLOCK_N2), dtype=gl.float32, layout=WMMA_LAYOUT2)
        acc2 = gl.amd.gfx1250.wmma_scaled(
            a2, a2_scales, "e2m1", cur_w, cur_w_scales, "e2m1", acc2
        )
        if B2 is not None:
            acc2 = acc2 + bias2_cur[None, :]
            bias2_cur = bias2_nxt
        if Gammas is not None:
            acc2 = acc2 * gammas[:, None]
        gl.store(
            y_ptrs + c * (BLOCK_N2 * stride_y_n),
            gl.convert_layout(acc2.to(Y.dtype.element_ty), STORE_LAYOUT),
            mask=mask_st,
        )

    for k_ep in gl.static_range(NB - 1):
        gl.amd.gfx1250.tdm.async_wait((NB - 2 - k_ep) * OPS2)
        cur_w = (
            unshuffle_weights_gfx1250(
                w_buffer.index(wmma_idx % NB), BLOCK_N2, PACKED_BLOCK_K
            )
            .permute((1, 0))
            .load(layout=DOT_LAYOUT_W2)
        )
        cur_w_scales = (
            unswizzle_scales_gfx1250(
                ws_buffer.index(wmma_idx % NB),
                BLOCK_N2,
                MX_SCALE_BLOCK_K,
                PRESHUFFLE_FACTOR_WS,
                SCALE_KWIDTH,
            )
        ).load(layout=DOT_LAYOUT_W2_SCALES)
        wmma_idx += 1
        acc2 = gl.zeros((BLOCK_M, BLOCK_N2), dtype=gl.float32, layout=WMMA_LAYOUT2)
        acc2 = gl.amd.gfx1250.wmma_scaled(
            a2, a2_scales, "e2m1", cur_w, cur_w_scales, "e2m1", acc2
        )
        c_last = NT2 - (NB - 1) + k_ep
        if B2 is not None:
            offs_nb = (c_last + 1) * BLOCK_N2 + offs_n0
            bias2_nxt = gl.amd.gfx1250.buffer_load(
                B2, offs_nb, mask=(offs_nb < N2) & (pid_s == 0), other=0.0
            )
            acc2 = acc2 + bias2_cur[None, :]
            bias2_cur = bias2_nxt
        if Gammas is not None:
            acc2 = acc2 * gammas[:, None]
        gl.store(
            y_ptrs + c_last * (BLOCK_N2 * stride_y_n),
            gl.convert_layout(acc2.to(Y.dtype.element_ty), STORE_LAYOUT),
            mask=mask_st,
        )


# -----------------------------------------------------------------------------
# Launcher
# -----------------------------------------------------------------------------


def _gather_idx_bitwidth(gather_indx):
    assert gather_indx.dtype == torch.uint16 or gather_indx.dtype == torch.int32
    return 16 if gather_indx.dtype == torch.uint16 else 32


def _can_overflow_int32(tensor):
    offset = 0
    for i in range(tensor.ndim):
        offset += (tensor.shape[i] - 1) * tensor.stride(i)
    return offset > (1 << 31) - 1


def fused_mlp_a4w4_decode_unsupported_reason(
    x, w1, w2, routing_data, gather_indx, scatter_indx, swizzle_mx_scale1,
    swizzle_mx_scale2, preshuffle_weights, apply_swiglu,
):
    """None when the fused decode kernel can run this call, else the reason it cannot."""
    if not preshuffle_weights:
        return "weights are not preshuffled"
    if swizzle_mx_scale1 != "GFX1250_SCALE" or swizzle_mx_scale2 != "GFX1250_SCALE":
        return "scales are not GFX1250_SCALE"
    if not apply_swiglu:
        return "no swiglu between the GEMMs"
    if gather_indx is None or scatter_indx is None:
        return "gather/scatter indices missing"
    if routing_data.block_m != 16:
        return f"block_m {routing_data.block_m} != 16"
    N1 = w1.shape[-1] * PRESHUFFLE_FACTOR_W
    K1 = x.shape[-1] * 2
    N2 = w2.shape[-1] * PRESHUFFLE_FACTOR_W
    if w2.shape[-2] != (N1 // 2) // 2 * PRESHUFFLE_FACTOR_W:
        return "W2 K does not match the swiglu output width"
    n_rows = gather_indx.shape[0]
    if scatter_indx.shape[0] != n_rows:
        return "gather / scatter index lengths differ"
    cfg = fused_decode_config(n_rows, N1, K1, N2)
    return fused_decode_unsupported_reason(cfg, N1, K1, N2, routing_data.block_m)


def launch_fused_mlp_a4w4_decode(
    x,
    w1,
    x_scales,
    w1_scales,
    bias1,
    w2,
    w2_scales,
    bias2,
    routing_data,
    gather_indx,
    gammas,
    alpha,
    limit,
    swiglu_add_residual,
    out_dtype,
):
    """Run the fused kernel; returns the partials [S, gate_rows, N2] (to be reduced).

    Row f of every slice holds the partial of the gate row whose flat index is f = token * top_k + k
    (the value of gather_indx at that sorted row), so the reduce needs no index load.
    """
    N1 = w1.shape[-1] * PRESHUFFLE_FACTOR_W
    K1 = x.shape[-1] * 2
    N2 = w2.shape[-1] * PRESHUFFLE_FACTOR_W
    n_rows = gather_indx.shape[0]
    cfg = fused_decode_config(n_rows, N1, K1, N2)
    block_m = routing_data.block_m
    S = N1 // cfg["BLOCK_N1"]
    # fp32 partials: the S slice partials are summed in fp32 by the reduce, so the result is
    # rounded to out_dtype once (bf16 partials would add S more roundings per output element)
    y = torch.empty((S, n_rows, N2), device=x.device, dtype=torch.float32)

    layouts = get_moe_mlp_a4w4_fused_layouts(
        block_m,
        cfg["BLOCK_N1"],
        cfg["num_warps"],
        _gather_idx_bitwidth(gather_indx),
    )
    expt_data = routing_data.expt_data
    grid_m = routing_data.n_blocks(n_rows, block_m)
    num_tokens = x.shape[-2]
    _moe_mlp_a4w4_fused_decode[(grid_m * S,)](
        y,
        y.stride(0),
        y.stride(1),
        y.stride(2),
        x,
        x.stride(0),
        x.stride(1),
        x_scales,
        x_scales.stride(0),
        x_scales.stride(1),
        w1,
        w1.stride(0),
        w1.stride(1),
        w1.stride(2),
        w1_scales,
        w1_scales.stride(0),
        w1_scales.stride(1),
        w1_scales.stride(2),
        bias1,
        None if bias1 is None else bias1.stride(0),
        w2,
        w2.stride(0),
        w2.stride(1),
        w2.stride(2),
        w2_scales,
        w2_scales.stride(0),
        w2_scales.stride(1),
        w2_scales.stride(2),
        bias2,
        None if bias2 is None else bias2.stride(0),
        gammas,
        num_tokens,
        N1,
        K1,
        N2,
        gather_indx,
        expt_data.hist,
        expt_data.token_offs_raw,
        expt_data.block_pid_map,
        grid_m,
        alpha,
        limit,
        swiglu_add_residual,
        routing_data.n_expts_act,
        block_m,
        cfg["BLOCK_N1"],
        cfg["BLOCK_N2"],
        cfg["NUM_BUFFERS"],
        any(_can_overflow_int32(t) for t in (x, w1, w2, y)),
        **layouts,
        num_warps=cfg["num_warps"],
    )
    return y


# -----------------------------------------------------------------------------
# Reduce of the S slice partials and the top-k gates
# -----------------------------------------------------------------------------


def fused_reduce_config(num_groups, N2):
    """Tile configuration of the partial reduce."""
    return {"BLOCK_N": 128 if num_groups >= 32 else 64, "num_warps": 4}


@triton.jit
def _reduce_partials(
    Y,
    stride_ys,
    stride_ym,
    Out,
    stride_om,
    N,
    S: tl.constexpr,
    K: tl.constexpr,
    SK_PAD: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Out[g, :] = sum_{s, k} Y[s, g * K + k, :]  -- one wide tile load (no index load), one tile sum."""
    g = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    r = tl.arange(0, SK_PAD)
    valid = r < S * K
    s = (r // K).to(tl.int64)
    k = r % K
    row = g.to(tl.int64) * K + k.to(tl.int64)
    ptrs = Y + s[:, None] * stride_ys + row[:, None] * stride_ym + offs_n[None, :]
    mask = valid[:, None] & (offs_n[None, :] < N)
    # every partial is read exactly once: streaming (non-temporal) load hint
    acc = tl.sum(
        tl.load(ptrs, mask=mask, other=0.0, cache_modifier=".cs").to(tl.float32),
        axis=0,
    )
    tl.store(
        Out + g.to(tl.int64) * stride_om + offs_n,
        acc.to(Out.dtype.element_ty),
        mask=offs_n < N,
    )


def reduce_fused_partials(y, group_indx, out):
    """Sum the S partials y[S, rows, N] and the K gates of every group into out[groups, N]."""
    S, _, N = y.shape
    num_groups, K = group_indx.shape
    cfg = fused_reduce_config(num_groups, N)
    _reduce_partials[(num_groups, triton.cdiv(N, cfg["BLOCK_N"]))](
        y,
        y.stride(0),
        y.stride(1),
        out,
        out.stride(0),
        N,
        S,
        K,
        triton.next_power_of_2(S * K),
        cfg["BLOCK_N"],
        num_warps=cfg["num_warps"],
    )
    return out
