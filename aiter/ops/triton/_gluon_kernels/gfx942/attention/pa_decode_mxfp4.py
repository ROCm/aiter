# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Gluon kernels for sparse MXFP4 paged-attention decode on gfx942."""

import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.language.extra.hip import libdevice as hip_libdevice

from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr


@gluon.jit
def _fused_max_combine(a1, a2, b1, b2):
    return tl.maximum(a1, b1), tl.maximum(a2, b2)


@gluon.jit
def _perm(hi, lo, sel):
    """v_perm_b32: byte i of the result = byte sel[i] of the 8-byte {hi, lo}."""
    return gl.inline_asm_elementwise(
        "v_perm_b32 $0, $1, $2, $3",
        "=v,v,v,v",
        [hi, lo, sel],
        dtype=gl.int32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _dec_dword(d, lo, hi):
    """Decode 8 packed e2m1 nibbles to two fp8 dwords (even/odd elements).

    The LUT maps magnitude 0 to 0x01 (2^-10) instead of 0x00, so OR-ing the
    sign bit never produces FNUZ NaN (0x80).
    """
    me = _perm(hi, lo, d & 0x07070707)
    mo = _perm(hi, lo, (d >> 4) & 0x07070707)
    return me | ((d << 4) & -0x7F7F7F80), mo | (d & -0x7F7F7F80)


@gluon.jit
def _cvt_pk4(a, b, c, d):
    """Pack four f32 values into one e4m3fnuz dword (RNE, saturating)."""
    return gl.inline_asm_elementwise(
        "v_cvt_pk_fp8_f32 $0, $1, $2\nv_cvt_pk_fp8_f32 $0, $3, $4 op_sel:[0,0,1]",
        "=&v,v,v,v,v",
        [a, b, c, d],
        dtype=gl.int32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _e2m1_lut(k):
    """Build e4m3fnuz LUT words for e2m1 magnitudes scaled by 2^-k.

    Each entry is floored at 2^-10 (byte 0x01) so sign OR never forms FNUZ
    NaN (0x80), even when a chunk exponent sits >= 10 binades below emax.
    """
    sc = ((127 - gl.minimum(k, 100)) << 23).to(gl.float32, bitcast=True)
    eps = gl.full(k.shape, 0.0009765625, gl.float32, k.type.layout)
    lo = _cvt_pk4(
        eps,
        gl.maximum(sc * 0.5, eps),
        gl.maximum(sc, eps),
        gl.maximum(sc * 1.5, eps),
    )
    hi = _cvt_pk4(
        gl.maximum(sc * 2.0, eps),
        gl.maximum(sc * 3.0, eps),
        gl.maximum(sc * 4.0, eps),
        gl.maximum(sc * 6.0, eps),
    )
    return lo, hi


@gluon.jit
def _lut_words(w, shift):
    """Compute per-(token, chunk) LUT words relative to token max exponent."""
    emax = gl.maximum(
        gl.maximum(w & 255, (w >> 8) & 255),
        gl.maximum((w >> 16) & 255, (w >> 24) & 255),
    )
    emax = gl.minimum(emax, 254)
    ec = (w >> shift) & 255
    return _e2m1_lut(gl.maximum(emax - ec, 0))


@gluon.jit
def _spread4(x, layout: gl.constexpr):
    """Replicate per-chunk LUT words across the 4 dwords of each chunk."""
    x = gl.join(gl.join(x, x), gl.join(x, x))
    return gl.convert_layout(gl.reshape(x, [x.shape[0], x.shape[1], 16, 16]), layout)


@gluon.jit
def _decode_v(raw, lo, hi, NW: gl.constexpr, SPW: gl.constexpr):
    """Decode packed e2m1 V dwords to uint8 [NW, SPW * 16, 128] e4m3fnuz."""
    o0, o1 = _dec_dword(raw, lo, hi)
    d = gl.join(o0, o1)
    b0 = d.to(gl.uint8)
    b1 = (d >> 8).to(gl.uint8)
    b2 = (d >> 16).to(gl.uint8)
    b3 = (d >> 24).to(gl.uint8)
    x = gl.reshape(gl.join(gl.join(b0, b2), gl.join(b1, b3)), [NW, SPW, 16, 16, 8])
    x = gl.permute(x, [0, 1, 2, 4, 3])
    return gl.reshape(x, [NW, SPW * 16, 128])


@gluon.jit
def _decode_k(raw, w, shift):
    """Decode packed e2m1 K dword pairs to uint8 [128, PART] e4m3fnuz."""
    emax = gl.maximum(
        gl.maximum(w & 255, (w >> 8) & 255),
        gl.maximum((w >> 16) & 255, (w >> 24) & 255),
    )
    emax = gl.minimum(emax, 254)
    ec = (w >> shift) & 255
    lo, hi = _e2m1_lut(gl.maximum(emax - ec, 0))
    o0, o1 = _dec_dword(raw, lo, hi)
    d = gl.join(o0, o1)
    b0 = d.to(gl.uint8)
    b1 = (d >> 8).to(gl.uint8)
    b2 = (d >> 16).to(gl.uint8)
    b3 = (d >> 24).to(gl.uint8)
    x = gl.reshape(gl.join(gl.join(b0, b2), gl.join(b1, b3)), [8, raw.shape[1], 16])
    x = gl.permute(x, [0, 2, 1])
    return gl.reshape(x, [128, raw.shape[1]])


@gluon.jit
def _token_scale(w):
    """Return 2^(emax - 127) as fp32 from a packed 4-byte e8m0 scale word."""
    emax = gl.maximum(
        gl.maximum(w & 255, (w >> 8) & 255),
        gl.maximum((w >> 16) & 255, (w >> 24) & 255),
    )
    return (gl.minimum(emax, 254) << 23).to(gl.float32, bitcast=True)


@gluon.jit
def _page_entries(bt_ptr, bt_off, start, idx, max_nb):
    """Load page-16 table entries clamped to the row's valid range."""
    return gl.load(bt_ptr + bt_off + gl.minimum(start + idx, max_nb - 1))


@gluon.jit
def _entry_bases(e, stride_kv_block, NUM_KV_HEADS: gl.constexpr):
    """Map a page-16 table entry to (byte offset of page, first token row)."""
    e = e.to(gl.uint32)
    h = (e % NUM_KV_HEADS).to(gl.int32)
    j = ((e // NUM_KV_HEADS) % 8).to(gl.int32)
    blk = (e // (8 * NUM_KV_HEADS)).to(gl.int32)
    base = blk.to(gl.int64) * stride_kv_block + h * 8704
    return base, j * 16


_pa_decode_mxfp4_kernel_repr = make_kernel_repr(
    "pa_decode_mxfp4_kernel",
    ["NUM_KV_HEADS", "CDNA_VERSION", "ONE_SHOT", "NUM_WARPS", "PART"],
)


@gluon.jit(repr=_pa_decode_mxfp4_kernel_repr)
def pa_decode_mxfp4_kernel(
    exp_sums_ptr,
    max_logits_ptr,
    output_ptr,
    query_ptr,
    kv_i32_ptr,
    block_tables_ptr,
    context_lengths_ptr,
    softmax_scale,
    stride_ml_seq,
    stride_ml_part,
    stride_out_seq,
    stride_out_part,
    stride_out_group,
    stride_q_seq,
    stride_q_group,
    stride_kv_block,
    stride_bt_seq,
    bt_cols,
    NUM_KV_HEADS: gl.constexpr,
    CDNA_VERSION: gl.constexpr,
    ONE_SHOT: gl.constexpr,
    NUM_WARPS: gl.constexpr = 4,
    PART: gl.constexpr = 256,
):
    GROUP: gl.constexpr = 16
    HEAD: gl.constexpr = 128
    NB: gl.constexpr = PART // 16
    COMPUTE_TYPE: gl.constexpr = gl.float8e4b8
    FP8_MAX: gl.constexpr = 240.0
    LOG2_E: gl.constexpr = 1.4426950408889634
    V_OFF: gl.constexpr = NUM_KV_HEADS * 8704

    NW: gl.constexpr = NUM_WARPS
    gl.static_assert(
        (NW == 1) or (NW == 2) or (NW == 4), "NUM_WARPS must be 1, 2, or 4"
    )
    gl.static_assert((NW != 1) or (PART == 32), "1 warp: 32-token partitions")
    gl.static_assert((NW != 2) or (PART == 64), "2 warps: 64-token partitions")
    gl.static_assert(
        (NW != 4) or (PART == 128) or (PART == 256),
        "4 warps: 128- or 256-token partitions",
    )

    seq = gl.program_id(0)
    split = gl.program_id(2)

    blocked_query_layout: gl.constexpr = gl.BlockedLayout(
        size_per_thread=[1, 8],
        threads_per_warp=[4, 16],
        warps_per_cta=[1, NW],
        order=[1, 0],
    )
    mfma_layout: gl.constexpr = gl.amd.AMDMFMALayout(
        version=CDNA_VERSION,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[1, NW],
    )
    lhs_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=mfma_layout, k_width=16
    )
    rhs_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=1, parent=mfma_layout, k_width=16
    )
    qk_linear_layout: gl.constexpr = mfma_layout

    # PV runs as a batched MFMA where each warp owns a token slice and all 128
    # output columns; per-warp accumulators are summed once in the epilogue.
    TPW: gl.constexpr = PART // NW
    SPW: gl.constexpr = TPW // 16
    pv3_layout: gl.constexpr = gl.amd.AMDMFMALayout(
        version=CDNA_VERSION,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[NW, 1, 1],
    )
    p3_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=pv3_layout, k_width=8
    )
    v3_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=1, parent=pv3_layout, k_width=8
    )

    if NW == 1:
        vload_layout: gl.constexpr = gl.DistributedLinearLayout(
            reg_bases=[[0, 0, 1, 0], [0, 0, 2, 0], [0, 0, 4, 0]],
            lane_bases=[
                [0, 0, 0, 1],
                [0, 0, 0, 2],
                [0, 0, 0, 4],
                [0, 0, 0, 8],
                [0, 0, 8, 0],
                [0, 1, 0, 0],
            ],
            warp_bases=[],
            block_bases=[],
            shape=[NW, SPW, 16, 16],
        )
        kload_layout: gl.constexpr = gl.DistributedLinearLayout(
            reg_bases=[[0, 0, 1], [4, 0, 0], [0, 16, 0]],
            lane_bases=[
                [0, 1, 0],
                [0, 2, 0],
                [0, 4, 0],
                [0, 8, 0],
                [1, 0, 0],
                [2, 0, 0],
            ],
            warp_bases=[],
            block_bases=[],
            shape=[8, 32, 2],
        )
        vlut_layout: gl.constexpr = gl.DistributedLinearLayout(
            reg_bases=[[0, 0, 1, 0]],
            lane_bases=[
                [0, 0, 0, 1],
                [0, 0, 0, 2],
                [0, 0, 2, 0],
                [0, 0, 4, 0],
                [0, 0, 8, 0],
                [0, 1, 0, 0],
            ],
            warp_bases=[],
            block_bases=[],
            shape=[NW, SPW, 16, 4],
        )
    elif NW == 2:
        vload_layout: gl.constexpr = gl.DistributedLinearLayout(
            reg_bases=[[0, 0, 1, 0], [0, 0, 2, 0], [0, 0, 4, 0]],
            lane_bases=[
                [0, 0, 0, 1],
                [0, 0, 0, 2],
                [0, 0, 0, 4],
                [0, 0, 0, 8],
                [0, 0, 8, 0],
                [0, 1, 0, 0],
            ],
            warp_bases=[[1, 0, 0, 0]],
            block_bases=[],
            shape=[NW, SPW, 16, 16],
        )
        kload_layout: gl.constexpr = gl.DistributedLinearLayout(
            reg_bases=[[0, 0, 1], [4, 0, 0], [0, 32, 0]],
            lane_bases=[
                [0, 1, 0],
                [0, 2, 0],
                [0, 4, 0],
                [0, 8, 0],
                [1, 0, 0],
                [2, 0, 0],
            ],
            warp_bases=[[0, 16, 0]],
            block_bases=[],
            shape=[8, 64, 2],
        )
        vlut_layout: gl.constexpr = gl.DistributedLinearLayout(
            reg_bases=[[0, 0, 1, 0]],
            lane_bases=[
                [0, 0, 0, 1],
                [0, 0, 0, 2],
                [0, 0, 2, 0],
                [0, 0, 4, 0],
                [0, 0, 8, 0],
                [0, 1, 0, 0],
            ],
            warp_bases=[[1, 0, 0, 0]],
            block_bases=[],
            shape=[NW, SPW, 16, 4],
        )
    else:
        if PART == 256:
            vload_layout: gl.constexpr = gl.DistributedLinearLayout(
                reg_bases=[[0, 0, 1, 0], [0, 0, 2, 0], [0, 0, 4, 0], [0, 2, 0, 0]],
                lane_bases=[
                    [0, 0, 0, 1],
                    [0, 0, 0, 2],
                    [0, 0, 0, 4],
                    [0, 0, 0, 8],
                    [0, 0, 8, 0],
                    [0, 1, 0, 0],
                ],
                warp_bases=[[1, 0, 0, 0], [2, 0, 0, 0]],
                block_bases=[],
                shape=[NW, SPW, 16, 16],
            )
            kload_layout: gl.constexpr = gl.DistributedLinearLayout(
                reg_bases=[[0, 0, 1], [4, 0, 0], [0, 64, 0], [0, 128, 0]],
                lane_bases=[
                    [0, 1, 0],
                    [0, 2, 0],
                    [0, 4, 0],
                    [0, 8, 0],
                    [1, 0, 0],
                    [2, 0, 0],
                ],
                warp_bases=[[0, 16, 0], [0, 32, 0]],
                block_bases=[],
                shape=[8, 256, 2],
            )
            vlut_layout: gl.constexpr = gl.DistributedLinearLayout(
                reg_bases=[[0, 0, 1, 0], [0, 2, 0, 0]],
                lane_bases=[
                    [0, 0, 0, 1],
                    [0, 0, 0, 2],
                    [0, 0, 2, 0],
                    [0, 0, 4, 0],
                    [0, 0, 8, 0],
                    [0, 1, 0, 0],
                ],
                warp_bases=[[1, 0, 0, 0], [2, 0, 0, 0]],
                block_bases=[],
                shape=[NW, SPW, 16, 4],
            )
        else:
            vload_layout: gl.constexpr = gl.DistributedLinearLayout(
                reg_bases=[[0, 0, 1, 0], [0, 0, 2, 0], [0, 0, 4, 0]],
                lane_bases=[
                    [0, 0, 0, 1],
                    [0, 0, 0, 2],
                    [0, 0, 0, 4],
                    [0, 0, 0, 8],
                    [0, 0, 8, 0],
                    [0, 1, 0, 0],
                ],
                warp_bases=[[1, 0, 0, 0], [2, 0, 0, 0]],
                block_bases=[],
                shape=[NW, SPW, 16, 16],
            )
            kload_layout: gl.constexpr = gl.DistributedLinearLayout(
                reg_bases=[[0, 0, 1], [4, 0, 0], [0, 64, 0]],
                lane_bases=[
                    [0, 1, 0],
                    [0, 2, 0],
                    [0, 4, 0],
                    [0, 8, 0],
                    [1, 0, 0],
                    [2, 0, 0],
                ],
                warp_bases=[[0, 16, 0], [0, 32, 0]],
                block_bases=[],
                shape=[8, 128, 2],
            )
            vlut_layout: gl.constexpr = gl.DistributedLinearLayout(
                reg_bases=[[0, 0, 1, 0]],
                lane_bases=[
                    [0, 0, 0, 1],
                    [0, 0, 0, 2],
                    [0, 0, 2, 0],
                    [0, 0, 4, 0],
                    [0, 0, 8, 0],
                    [0, 1, 0, 0],
                ],
                warp_bases=[[1, 0, 0, 0], [2, 0, 0, 0]],
                block_bases=[],
                shape=[NW, SPW, 16, 4],
            )

    shared_p3_layout: gl.constexpr = gl.SwizzledSharedLayout(8, 1, 8, order=[2, 1, 0])
    lw_idx = gl.arange(
        0,
        NW,
        layout=gl.SliceLayout(1, gl.SliceLayout(2, gl.SliceLayout(3, vlut_layout))),
    )
    lsp_idx = gl.arange(
        0,
        SPW,
        layout=gl.SliceLayout(0, gl.SliceLayout(2, gl.SliceLayout(3, vlut_layout))),
    )
    lt_idx = gl.arange(
        0,
        16,
        layout=gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(3, vlut_layout))),
    )
    lc_idx = gl.arange(
        0,
        4,
        layout=gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(2, vlut_layout))),
    )
    l_sub = lw_idx[:, None] * SPW + lsp_idx[None, :]
    l_shift = (lc_idx * 8)[None, None, None, :]

    col_layout: gl.constexpr = gl.SliceLayout(0, qk_linear_layout)
    row_layout: gl.constexpr = gl.SliceLayout(1, qk_linear_layout)

    vw_idx = gl.arange(
        0,
        NW,
        layout=gl.SliceLayout(1, gl.SliceLayout(2, gl.SliceLayout(3, vload_layout))),
    )
    vsp_idx = gl.arange(
        0,
        SPW,
        layout=gl.SliceLayout(0, gl.SliceLayout(2, gl.SliceLayout(3, vload_layout))),
    )
    vt_idx = gl.arange(
        0,
        16,
        layout=gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(3, vload_layout))),
    )
    vg_idx = gl.arange(
        0,
        16,
        layout=gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(2, vload_layout))),
    )
    v_sub = vw_idx[:, None] * SPW + vsp_idx[None, :]
    v_tok_dw = vt_idx[None, None, :, None] * 16 + vg_idx[None, None, None, :]

    kqp_idx = gl.arange(0, 8, layout=gl.SliceLayout(1, gl.SliceLayout(2, kload_layout)))
    kn_idx = gl.arange(
        0, PART, layout=gl.SliceLayout(0, gl.SliceLayout(2, kload_layout))
    )
    kh_idx = gl.arange(0, 2, layout=gl.SliceLayout(0, gl.SliceLayout(1, kload_layout)))
    k_dw = (kqp_idx * 2)[:, None, None] + kh_idx[None, None, :]
    k_shift = ((kqp_idx // 2) * 8)[:, None, None]

    context_length = gl.load(context_lengths_ptr + seq)
    num_splits = gl.num_programs(2)
    bt_off = seq * stride_bt_seq
    # Split s owns partitions s, s + S, ... so its first table entries can load
    # alongside context_length.
    k_ent0 = gl.load(
        block_tables_ptr + bt_off + gl.minimum(split * NB + kn_idx // 16, bt_cols - 1)
    )
    v_ent0 = gl.load(
        block_tables_ptr + bt_off + gl.minimum(split * NB + v_sub, bt_cols - 1)
    )
    l_ent0 = gl.load(
        block_tables_ptr + bt_off + gl.minimum(split * NB + l_sub, bt_cols - 1)
    )
    ent_first = gl.load(block_tables_ptr + bt_off)
    qg = gl.arange(0, GROUP, layout=gl.SliceLayout(1, lhs_layout))
    qd = gl.arange(0, HEAD, layout=gl.SliceLayout(0, lhs_layout))
    q = gl.load(
        query_ptr + seq * stride_q_seq + qg[:, None] * stride_q_group + qd[None, :],
    )
    num_parts = gl.cdiv(context_length, PART)
    max_nb = gl.minimum(gl.cdiv(context_length, 16), bt_cols)

    g_offs = gl.arange(0, GROUP, layout=gl.SliceLayout(1, blocked_query_layout))
    d_offs = gl.arange(0, HEAD, layout=gl.SliceLayout(0, blocked_query_layout))
    out_g = gl.arange(0, GROUP, layout=gl.SliceLayout(1, mfma_layout))
    out_d = gl.arange(0, HEAD, layout=gl.SliceLayout(0, mfma_layout))

    max_logits = gl.full((GROUP,), float("-inf"), dtype=gl.float32, layout=row_layout)
    exp_sums = gl.full((GROUP,), 0.0, dtype=gl.float32, layout=row_layout)
    acc3 = gl.zeros((NW, GROUP, HEAD), dtype=gl.float32, layout=pv3_layout)

    if ONE_SHOT:
        out_offsets = (
            seq * stride_out_seq + g_offs[:, None] * stride_out_group + d_offs[None, :]
        )
    else:
        out_offsets = (
            seq * stride_out_seq
            + split * stride_out_part
            + out_g[:, None] * stride_out_group
            + out_d[None, :]
        )
        ml_offsets = (
            seq * stride_ml_seq
            + split * stride_ml_part
            + gl.arange(0, GROUP, layout=row_layout)
        )

    if split >= num_parts:
        if ONE_SHOT:
            gl.store(
                output_ptr + out_offsets,
                gl.zeros((GROUP, HEAD), dtype=gl.bfloat16, layout=blocked_query_layout),
            )
        else:
            gl.store(max_logits_ptr + ml_offsets, max_logits)
            gl.store(exp_sums_ptr + ml_offsets, exp_sums)
            gl.store(
                output_ptr + out_offsets,
                gl.zeros((GROUP, HEAD), dtype=gl.bfloat16, layout=mfma_layout),
            )
        return

    k_ent = gl.where(split * NB + kn_idx // 16 < max_nb, k_ent0, ent_first)
    v_ent = gl.where(split * NB + v_sub < max_nb, v_ent0, ent_first)
    l_ent = gl.where(split * NB + l_sub < max_nb, l_ent0, ent_first)
    # Match the K decode byte order (even/odd nibble split) in registers.
    q = gl.reshape(
        gl.permute(gl.reshape(q, [GROUP, 16, 4, 2]), [0, 1, 3, 2]), [GROUP, HEAD]
    )
    query_op = gl.convert_layout(q.to(COMPUTE_TYPE), lhs_layout)
    probs_shared = gl.allocate_shared_memory(
        COMPUTE_TYPE, [NW, GROUP, TPW], shared_p3_layout
    )
    col_idx = gl.arange(0, PART, layout=col_layout)

    for p in range(split, num_parts, num_splits):
        kbase, krow = _entry_bases(k_ent, stride_kv_block, NUM_KV_HEADS)
        k_tok = kbase // 4 + krow * 16 + (kn_idx % 16) * 16
        k_raw = gl.load(kv_i32_ptr + (k_tok[None, :, None] + k_dw))
        k_w = gl.load(kv_i32_ptr + (kbase // 4 + 2048 + krow + kn_idx % 16))[
            None, :, None
        ]
        vbase, vrow = _entry_bases(v_ent, stride_kv_block, NUM_KV_HEADS)
        v_dw = vbase // 4 + V_OFF // 4 + vrow * 16
        v_raw = gl.load(kv_i32_ptr + (v_dw[:, :, None, None] + v_tok_dw))

        k_ent = _page_entries(
            block_tables_ptr, bt_off, (p + num_splits) * NB, kn_idx // 16, max_nb
        )
        lbase, lrow = _entry_bases(l_ent, stride_kv_block, NUM_KV_HEADS)
        l_w = gl.load(
            kv_i32_ptr
            + (
                (lbase // 4 + V_OFF // 4 + 2048 + lrow)[:, :, None, None]
                + lt_idx[None, None, :, None]
            )
        )
        v_ent = _page_entries(
            block_tables_ptr, bt_off, (p + num_splits) * NB, v_sub, max_nb
        )
        l_ent = _page_entries(
            block_tables_ptr, bt_off, (p + num_splits) * NB, l_sub, max_nb
        )

        k_op = _decode_k(k_raw, k_w, k_shift)
        k_op = gl.convert_layout(k_op.to(COMPUTE_TYPE, bitcast=True), rhs_layout)
        scores = gl.amd.cdna3.mfma(
            query_op,
            k_op,
            gl.zeros((GROUP, PART), dtype=gl.float32, layout=mfma_layout),
        )

        v_lo, v_hi = _lut_words(l_w, l_shift)
        v_op = _decode_v(
            v_raw, _spread4(v_lo, vload_layout), _spread4(v_hi, vload_layout), NW, SPW
        )
        v_op = gl.convert_layout(v_op.to(COMPUTE_TYPE, bitcast=True), v3_layout)

        k_scale = gl.convert_layout(_token_scale(gl.reshape(k_w, [PART])), col_layout)
        v_scale = gl.convert_layout(
            _token_scale(gl.reshape(gl.max(l_w, axis=3), [PART])), col_layout
        )

        scores = gl.convert_layout(scores, layout=qk_linear_layout)
        scores = ((softmax_scale * LOG2_E) * k_scale[None, :]) * scores
        if p * PART + PART > context_length:
            cols = p * PART + col_idx
            mask = (cols < context_length)[None, :]
            scores = gl.where(mask, scores, -3.4e38)
            v_scale = gl.where(cols < context_length, v_scale, 0.0)

        v_scale_b = tl.broadcast_to(v_scale[None, :], scores.shape)
        cur_max, v_scale_max_2d = gl.reduce(
            (scores, v_scale_b), axis=1, combine_fn=_fused_max_combine
        )
        v_scale_max = gl.max(v_scale_max_2d, axis=0)
        new_max = gl.maximum(max_logits, cur_max)
        alpha = tl.math.exp2(max_logits - new_max)
        probs = tl.math.exp2(scores - new_max[:, None])
        exp_sums = alpha * exp_sums + gl.sum(probs, axis=1)

        inv_vmax = hip_libdevice.fast_dividef(1.0, v_scale_max + 1e-30)
        probs = (v_scale_b * (FP8_MAX * inv_vmax)) * probs
        prob_scale = v_scale_max * (1.0 / FP8_MAX)
        p3 = gl.permute(gl.reshape(probs.to(COMPUTE_TYPE), [GROUP, NW, TPW]), [1, 0, 2])
        probs_shared.store(p3)
        probs_op = probs_shared.load(p3_layout)
        alpha3 = gl.convert_layout(
            alpha, gl.SliceLayout(0, gl.SliceLayout(2, pv3_layout))
        )
        acc3 = acc3 * alpha3[None, :, None]
        pv = gl.amd.cdna3.mfma(
            probs_op,
            v_op,
            gl.zeros((NW, GROUP, HEAD), dtype=gl.float32, layout=pv3_layout),
        )
        acc3 += prob_scale * pv
        max_logits = new_max

    safe = gl.where(exp_sums > 0, exp_sums, 1.0)
    red_layout: gl.constexpr = gl.BlockedLayout(
        size_per_thread=[NW, 1, 1, 8],
        threads_per_warp=[1, 4, 16, 1],
        warps_per_cta=[1, NW, 1, 1],
        order=[3, 2, 1, 0],
    )
    acc_smem = gl.allocate_shared_memory(
        gl.float32,
        [NW, GROUP, 8, 16],
        gl.SwizzledSharedLayout(1, 1, 1, order=[3, 2, 1, 0]),
    )
    acc_smem.store(gl.reshape(acc3, [NW, GROUP, 8, 16]))
    acc4 = acc_smem.permute([0, 1, 3, 2]).load(red_layout)
    accf = gl.sum(acc4, axis=0)
    out_l: gl.constexpr = gl.SliceLayout(0, red_layout)
    inv = gl.convert_layout(1.0 / safe, gl.SliceLayout(1, gl.SliceLayout(2, out_l)))
    accf = (accf * inv[:, None, None]).to(gl.bfloat16)
    # Restore natural head-dim order from V decode's even/odd nibble order.
    accf = gl.convert_layout(
        gl.reshape(
            gl.permute(gl.reshape(accf, [GROUP, 16, 2, 4]), [0, 1, 3, 2]),
            [GROUP, 16, 8],
        ),
        out_l,
    )
    a_g3 = gl.arange(0, GROUP, layout=gl.SliceLayout(1, gl.SliceLayout(2, out_l)))
    a_q = gl.arange(0, 16, layout=gl.SliceLayout(0, gl.SliceLayout(2, out_l)))
    a_e = gl.arange(0, 8, layout=gl.SliceLayout(0, gl.SliceLayout(1, out_l)))
    a_g = a_g3[:, None, None]
    a_d = a_q[None, :, None] * 8 + a_e[None, None, :]
    if ONE_SHOT:
        a_off = seq * stride_out_seq + a_g * stride_out_group + a_d
    else:
        a_off = (
            seq * stride_out_seq
            + split * stride_out_part
            + a_g * stride_out_group
            + a_d
        )
        gl.store(max_logits_ptr + ml_offsets, max_logits)
        gl.store(exp_sums_ptr + ml_offsets, exp_sums)
    gl.store(output_ptr + a_off, accf)


_pa_decode_mxfp4_reduce_kernel_repr = make_kernel_repr(
    "_pa_decode_mxfp4_reduce_kernel",
    ["NSPLIT", "NSPLIT_POW2", "G", "D"],
)


@triton.jit(repr=_pa_decode_mxfp4_reduce_kernel_repr)
def _pa_decode_mxfp4_reduce_kernel(
    out_ptr,
    max_logits_ptr,
    exp_sums_ptr,
    tmp_ptr,
    stride_out_seq,
    stride_out_group,
    NSPLIT: tl.constexpr,
    NSPLIT_POW2: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
):
    """Merge per-split (max, sum, normalized partial output) for one (row, head)."""
    s = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1)
    sp = tl.arange(0, NSPLIT_POW2)
    d = tl.arange(0, D)
    valid = sp < NSPLIT
    ml_off = s * (NSPLIT * G) + sp * G + g
    m = tl.load(max_logits_ptr + ml_off, mask=valid, other=float("-inf"))
    e = tl.load(exp_sums_ptr + ml_off, mask=valid, other=0.0)
    m_all = tl.max(m, axis=0)
    m_all = tl.where(m_all == float("-inf"), 0.0, m_all)
    w = e * tl.exp2(m - m_all)
    w_sum = tl.sum(w, axis=0)
    w = w / tl.where(w_sum > 0, w_sum, 1.0)
    o = tl.load(
        tmp_ptr + ml_off[:, None] * D + d[None, :], mask=valid[:, None], other=0.0
    )
    r = tl.sum(o.to(tl.float32) * w[:, None], axis=0)
    tl.store(
        out_ptr + s * stride_out_seq + g * stride_out_group + d,
        r.to(out_ptr.dtype.element_ty),
    )
