# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""HSTU attention forward, Gluon on gfx1250.

Same math and masking as the Triton `_hstu_attn_fwd`. K and V tiles are streamed
global -> LDS with the Tensor Data Mover (double buffered) and feed WMMA from LDS.
A descriptor per sequence zero-fills rows past `seq_len`, so a tile never reads
the next sequence of the jagged batch.
"""

import triton.experimental.gluon.language as gl
from triton.experimental import gluon

from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr
from aiter.ops.triton.utils.config_utils import load_config_json, resolve_config_dir

_LOG2E = gl.constexpr(1.4426950408889634)

_hstu_attn_fwd_gluon_repr = make_kernel_repr(
    "_hstu_attn_fwd_gluon",
    [
        "CAUSAL",
        "HAS_MULTIPLE_TARGETS",
        "HAS_CONTEXTUAL_SEQ_LEN",
        "HAS_MAX_ATTN_LEN",
        "HAS_SORT_BY_LENGTH_INDICES",
        "BLOCK_D_Q",
        "BLOCK_D_V",
        "BLOCK_M",
        "BLOCK_N",
        "num_warps",
    ],
)


def _get_gluon_fwd_config() -> dict:
    cfg_dir = resolve_config_dir("attention", "HSTU_ATTN_FWD", backend="gluon")
    return dict(load_config_json(f"{cfg_dir}/DEFAULT.json")["any"])


@gluon.jit
def _hstu_valid_mask(
    offs_m,
    offs_n,
    seq_len,
    n_targets,
    contextual_seq_len,
    max_attn_len,
    CAUSAL: gl.constexpr,
    HAS_MULTIPLE_TARGETS: gl.constexpr,
    HAS_CONTEXTUAL_SEQ_LEN: gl.constexpr,
    HAS_MAX_ATTN_LEN: gl.constexpr,
):
    valid = offs_m[:, None] == offs_n[None, :]
    max_ids = seq_len
    if HAS_CONTEXTUAL_SEQ_LEN:
        offs_m = gl.maximum(offs_m - contextual_seq_len + 1, 0)
        offs_n = gl.maximum(offs_n - contextual_seq_len + 1, 0)
        max_ids = max_ids - contextual_seq_len + 1
    if HAS_MULTIPLE_TARGETS:
        max_ids = max_ids - n_targets
        offs_m = gl.minimum(offs_m, max_ids)
        offs_n = gl.minimum(offs_n, max_ids)
    diff = offs_m[:, None] - offs_n[None, :]
    if not CAUSAL:
        diff = gl.abs(diff)
    valid = valid | (diff > 0)
    if HAS_MAX_ATTN_LEN:
        valid = valid & (diff <= max_attn_len)
    if HAS_CONTEXTUAL_SEQ_LEN:
        valid = valid | ((offs_m[:, None] == 0) & (offs_n[None, :] < max_ids))
    return valid


@gluon.jit
def _hstu_block(
    q,
    k,
    v,
    acc,
    start_m,
    start_n,
    seq_len,
    n_targets,
    alpha,
    inv_n,
    contextual_seq_len,
    max_attn_len,
    CAUSAL: gl.constexpr,
    HAS_MULTIPLE_TARGETS: gl.constexpr,
    HAS_CONTEXTUAL_SEQ_LEN: gl.constexpr,
    HAS_MAX_ATTN_LEN: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    QK_LAYOUT: gl.constexpr,
    P_DOT: gl.constexpr,
):
    qk = gl.zeros([BLOCK_M, BLOCK_N], dtype=gl.float32, layout=QK_LAYOUT)
    qk = gl.amd.gfx1250.wmma(q, k, qk) * alpha

    offs_m = start_m + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, QK_LAYOUT))
    offs_n = start_n + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, QK_LAYOUT))
    valid = _hstu_valid_mask(
        offs_m,
        offs_n,
        seq_len,
        n_targets,
        contextual_seq_len,
        max_attn_len,
        CAUSAL,
        HAS_MULTIPLE_TARGETS,
        HAS_CONTEXTUAL_SEQ_LEN,
        HAS_MAX_ATTN_LEN,
    )

    silu = qk / (1.0 + gl.exp2(-qk * _LOG2E)) * inv_n
    silu = gl.where(valid, silu, 0.0)
    p = gl.convert_layout(silu.to(v.dtype), P_DOT)
    return gl.amd.gfx1250.wmma(p, v, acc)


@gluon.jit(repr=_hstu_attn_fwd_gluon_repr)
def _hstu_attn_fwd_gluon(
    Q,
    K,
    V,
    sort_by_length_indices,
    seq_offsets,
    num_targets,
    Out,
    stride_qm,
    stride_qh,
    stride_kn,
    stride_kh,
    stride_vn,
    stride_vh,
    stride_om,
    stride_oh,
    alpha,
    H,
    MAX_SEQ_LEN,
    contextual_seq_len,
    max_attn_len,
    CAUSAL: gl.constexpr,
    HAS_MULTIPLE_TARGETS: gl.constexpr,
    HAS_CONTEXTUAL_SEQ_LEN: gl.constexpr,
    HAS_MAX_ATTN_LEN: gl.constexpr,
    HAS_SORT_BY_LENGTH_INDICES: gl.constexpr,
    BLOCK_D_Q: gl.constexpr,
    BLOCK_D_V: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    QK_LAYOUT: gl.constexpr,
    PV_LAYOUT: gl.constexpr,
    SMEM_K: gl.constexpr,
    SMEM_V: gl.constexpr,
    Q_DOT: gl.constexpr,
    K_DOT: gl.constexpr,
    P_DOT: gl.constexpr,
    V_DOT: gl.constexpr,
):
    off_hz = gl.program_id(1)
    off_z = off_hz // H
    if HAS_SORT_BY_LENGTH_INDICES:
        off_z = gl.load(sort_by_length_indices + off_z)
    off_h = (off_hz % H).to(gl.int64)
    pid = gl.program_id(0)

    seq_start = gl.load(seq_offsets + off_z).to(gl.int64)
    seq_end = gl.load(seq_offsets + off_z + 1)
    seq_len = (seq_end - seq_start).to(gl.int32)
    start_m = pid * BLOCK_M

    k_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=K + off_h * stride_kh + seq_start * stride_kn,
        shape=(seq_len, BLOCK_D_Q),
        strides=(stride_kn, 1),
        block_shape=(BLOCK_N, BLOCK_D_Q),
        layout=SMEM_K,
    )
    v_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=V + off_h * stride_vh + seq_start * stride_vn,
        shape=(seq_len, BLOCK_D_V),
        strides=(stride_vn, 1),
        block_shape=(BLOCK_N, BLOCK_D_V),
        layout=SMEM_V,
    )
    k_smem = gl.allocate_shared_memory(
        k_desc.dtype, shape=[2] + k_desc.block_shape, layout=k_desc.layout
    )
    v_smem = gl.allocate_shared_memory(
        v_desc.dtype, shape=[2] + v_desc.block_shape, layout=v_desc.layout
    )

    if start_m < seq_len:
        if HAS_MULTIPLE_TARGETS:
            n_targets = gl.load(num_targets + off_z).to(gl.int32)
        else:
            n_targets = 0
        inv_n = 1.0 / MAX_SEQ_LEN

        offs_qm = start_m + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, Q_DOT))
        offs_qd = gl.arange(0, BLOCK_D_Q, layout=gl.SliceLayout(0, Q_DOT))
        q_ptrs = (
            Q
            + off_h * stride_qh
            + seq_start * stride_qm
            + offs_qm[:, None] * stride_qm
            + offs_qd[None, :]
        )
        q = gl.load(q_ptrs, mask=(offs_qm < seq_len)[:, None], other=0.0)

        acc = gl.zeros([BLOCK_M, BLOCK_D_V], dtype=gl.float32, layout=PV_LAYOUT)

        if CAUSAL:
            if HAS_MULTIPLE_TARGETS:
                uih_end = seq_len - n_targets
            else:
                uih_end = seq_len
            if HAS_CONTEXTUAL_SEQ_LEN and start_m < contextual_seq_len:
                low = 0
                high = seq_len
            else:
                low = 0
                high = start_m + BLOCK_M
                if HAS_MAX_ATTN_LEN:
                    if start_m > uih_end:
                        low = uih_end - max_attn_len
                    else:
                        low = start_m - max_attn_len
                    if HAS_CONTEXTUAL_SEQ_LEN:
                        low = gl.where(low > contextual_seq_len, low, 0)
                    else:
                        low = gl.maximum(0, low)
                if HAS_MULTIPLE_TARGETS:
                    uih_end = (uih_end + BLOCK_N - 1) // BLOCK_N * BLOCK_N
                    if uih_end < start_m:
                        high = seq_len - n_targets
        else:
            low = 0
            high = seq_len

        n_iters = gl.cdiv(high - low, BLOCK_N)
        if n_iters > 0:
            gl.amd.gfx1250.tdm.async_load(k_desc, [low, 0], k_smem.index(0))
            gl.amd.gfx1250.tdm.async_load(v_desc, [low, 0], v_smem.index(0))

        for i in range(n_iters):
            start_n = low + i * BLOCK_N
            buf = i % 2
            if i + 1 < n_iters:
                nxt = 1 - buf
                gl.amd.gfx1250.tdm.async_load(
                    k_desc, [start_n + BLOCK_N, 0], k_smem.index(nxt)
                )
                gl.amd.gfx1250.tdm.async_load(
                    v_desc, [start_n + BLOCK_N, 0], v_smem.index(nxt)
                )
                gl.amd.gfx1250.tdm.async_wait(2)
            else:
                gl.amd.gfx1250.tdm.async_wait(0)
            k = k_smem.index(buf).permute([1, 0]).load(layout=K_DOT)
            v = v_smem.index(buf).load(layout=V_DOT)
            acc = _hstu_block(
                q,
                k,
                v,
                acc,
                start_m,
                start_n,
                seq_len,
                n_targets,
                alpha,
                inv_n,
                contextual_seq_len,
                max_attn_len,
                CAUSAL,
                HAS_MULTIPLE_TARGETS,
                HAS_CONTEXTUAL_SEQ_LEN,
                HAS_MAX_ATTN_LEN,
                BLOCK_M,
                BLOCK_N,
                QK_LAYOUT,
                P_DOT,
            )

        # Target tokens: the diagonal block after the history keys.
        if HAS_MULTIPLE_TARGETS and CAUSAL and uih_end < start_m:
            for start_n in range(start_m, start_m + BLOCK_M, BLOCK_N):
                gl.amd.gfx1250.tdm.async_load(k_desc, [start_n, 0], k_smem.index(0))
                gl.amd.gfx1250.tdm.async_load(v_desc, [start_n, 0], v_smem.index(0))
                gl.amd.gfx1250.tdm.async_wait(0)
                k = k_smem.index(0).permute([1, 0]).load(layout=K_DOT)
                v = v_smem.index(0).load(layout=V_DOT)
                acc = _hstu_block(
                    q,
                    k,
                    v,
                    acc,
                    start_m,
                    start_n,
                    seq_len,
                    n_targets,
                    alpha,
                    inv_n,
                    contextual_seq_len,
                    max_attn_len,
                    CAUSAL,
                    HAS_MULTIPLE_TARGETS,
                    HAS_CONTEXTUAL_SEQ_LEN,
                    HAS_MAX_ATTN_LEN,
                    BLOCK_M,
                    BLOCK_N,
                    QK_LAYOUT,
                    P_DOT,
                )

        offs_om = start_m + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, PV_LAYOUT))
        offs_ov = gl.arange(0, BLOCK_D_V, layout=gl.SliceLayout(0, PV_LAYOUT))
        out_ptrs = (
            Out
            + off_h * stride_oh
            + seq_start * stride_om
            + offs_om[:, None] * stride_om
            + offs_ov[None, :]
        )
        gl.store(
            out_ptrs,
            acc.to(Out.dtype.element_ty),
            mask=(offs_om < seq_len)[:, None],
        )
