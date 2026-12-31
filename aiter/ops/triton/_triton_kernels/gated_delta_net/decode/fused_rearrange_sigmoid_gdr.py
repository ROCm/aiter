# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Songlin Yang, Yu Zhang
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
#
# This file contains code copied from the flash-linear-attention project.
# The original source code was licensed under the MIT license and included
# the following copyright notice:
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang

import triton
import triton.language as tl


@triton.jit
def _store_cast(x, ELEM_TY: tl.constexpr, FAST_BF16: tl.constexpr):
    # Quiet sNaNs via v_max_f32 (0x7f800001 -> 0x7fc00001) and truncate to bf16
    # via v_perm_b32 without +0x8000 carry so qNaNs (0x7fffffff -> 0x7fff) never
    # turn into Inf or +/-0.0, using 1.5 VALU/elem with zero vcc clobbers.
    if FAST_BF16 and ELEM_TY == tl.bfloat16:
        quiet = tl.inline_asm_elementwise(
            "v_max_f32 $0, $1, $1",
            "=v,v",
            [x],
            dtype=tl.int32,
            is_pure=True,
            pack=1,
        )
        return tl.inline_asm_elementwise(
            "v_perm_b32 $0, $2, $1, 0x07060302",
            "=v,v,v",
            [quiet],
            dtype=tl.bfloat16,
            is_pure=True,
            pack=2,
        )
    else:
        return x.to(ELEM_TY)


@triton.jit
def _ld(p, m, EVEN: tl.constexpr):
    # Tile fits the tensor exactly -> no mask (drops the per-lane select work).
    if EVEN:
        return tl.load(p)
    else:
        return tl.load(p, mask=m, other=0)


@triton.jit
def _st(p, x, m, EVEN: tl.constexpr):
    if EVEN:
        tl.store(p, x)
    else:
        tl.store(p, x, mask=m)


@triton.heuristics(
    {
        "USE_INITIAL_STATE": lambda args: args["h0"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        "IS_CONTINUOUS_BATCHING": lambda args: args["ssm_state_indices"] is not None,
        "IS_SPEC_DECODING": lambda args: args["num_accepted_tokens"] is not None,
    }
)
@triton.jit(do_not_specialize=["N", "T"])
def fused_rearrange_sigmoid_gated_delta_rule_update_kernel(
    A_log,
    a,
    b,
    dt_bias,
    beta,
    threshold,
    qkv,
    o,
    h0,
    ht,
    cu_seqlens,
    ssm_state_indices,
    num_accepted_tokens,
    scale,
    N: tl.int64,  # num of sequences
    T: tl.int64,  # num of tokens
    B: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    stride_qkv_l: tl.constexpr,
    stride_qkv_hd: tl.constexpr,
    stride_init_state_token: tl.constexpr,
    stride_final_state_token: tl.constexpr,
    stride_indices_seq: tl.constexpr,
    stride_indices_tok: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,  # whether to use initial state
    INPLACE_FINAL_STATE: tl.constexpr,  # whether to store final state inplace
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    IS_CONTINUOUS_BATCHING: tl.constexpr,
    IS_SPEC_DECODING: tl.constexpr,
    IS_KDA: tl.constexpr,
    FAST_BF16: tl.constexpr = False,
    USE_PIPELINED_BODY: tl.constexpr = False,
):
    i_k, i_v, i_nh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)
    if IS_VARLEN:
        bos, eos = (
            tl.load(cu_seqlens + i_n).to(tl.int64),
            tl.load(cu_seqlens + i_n + 1).to(tl.int64),
        )
        all = T
        T = eos - bos
    else:
        bos, eos = i_n * T, i_n * T + T
        all = B * T

    if T == 0:
        return

    o_k = i_k * BK + tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)

    p_q = qkv + bos * stride_qkv_l + ((i_h * K) + o_k) * stride_qkv_hd
    p_k = qkv + bos * stride_qkv_l + (H * K + (i_h * K) + o_k) * stride_qkv_hd
    p_v = qkv + bos * stride_qkv_l + (2 * H * K + (i_hv * V) + o_v) * stride_qkv_hd

    p_A_log = A_log + i_hv
    if not IS_KDA:
        p_a = a + bos * HV + i_hv
        p_dt_bias = dt_bias + i_hv
    else:
        p_a = a + (bos * HV + i_hv) * K + o_k
        p_dt_bias = dt_bias + i_hv * K + o_k

    p_b = b + bos * HV + i_hv
    p_o = o + ((i_k * all + bos) * HV + i_hv) * V + o_v

    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_v[:, None] & mask_k[None, :]

    if USE_PIPELINED_BODY:
        EVEN_K: tl.constexpr = K == BK
        EVEN_V: tl.constexpr = V % BV == 0
        EVEN_H: tl.constexpr = EVEN_K and EVEN_V

        # Issue token 0 operand loads before the long-latency state load.
        b_A = tl.load(p_A_log).to(tl.float32)
        b_dt = tl.load(p_dt_bias).to(tl.float32)
        n_q = _ld(p_q, mask_k, EVEN_K)
        n_k = _ld(p_k, mask_k, EVEN_K)
        n_v = _ld(p_v, mask_v, EVEN_V)
        n_b = tl.load(p_b)
        n_a = tl.load(p_a)

        b_h = tl.zeros([BV, BK], dtype=tl.float32)
        if USE_INITIAL_STATE:
            if IS_CONTINUOUS_BATCHING:
                if IS_SPEC_DECODING:
                    i_t = tl.load(num_accepted_tokens + i_n).to(tl.int64) - 1
                else:
                    i_t = 0
                state_idx = tl.load(
                    ssm_state_indices
                    + i_n * stride_indices_seq
                    + i_t * stride_indices_tok
                ).to(tl.int64)
                if state_idx < 0:
                    return
                p_h0 = h0 + state_idx * stride_init_state_token
            else:
                p_h0 = h0 + bos * HV * V * K
            p_h0 = p_h0 + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
            b_h = _ld(p_h0, mask_h, EVEN_H).to(tl.float32)

        for i_t in range(T):
            b_q = n_q.to(tl.float32)
            b_k = n_k.to(tl.float32)
            b_v = n_v.to(tl.float32)
            b_b = n_b.to(tl.float32)
            x = n_a.to(tl.float32) + b_dt

            # Prefetch next token; on the last token, keep pointers valid.
            has_next = (i_t + 1 < T).to(tl.int32)
            p_q += has_next * stride_qkv_l
            p_k += has_next * stride_qkv_l
            p_v += has_next * stride_qkv_l
            p_b += has_next * HV
            if not IS_KDA:
                p_a += has_next * HV
            else:
                p_a += has_next * (HV * K)
            n_q = _ld(p_q, mask_k, EVEN_K)
            n_k = _ld(p_k, mask_k, EVEN_K)
            n_v = _ld(p_v, mask_v, EVEN_V)
            n_b = tl.load(p_b)
            n_a = tl.load(p_a)

            softplus_x = tl.where(
                beta * x <= threshold, (1 / beta) * tl.log(1 + tl.exp(beta * x)), x
            )
            b_g = -tl.exp(b_A) * softplus_x

            b_beta = tl.sigmoid(b_b.to(tl.float32))

            if USE_QK_L2NORM_IN_KERNEL:
                b_q = b_q * tl.rsqrt(tl.sum(b_q * b_q) + 1e-6)
                b_k = b_k * tl.rsqrt(tl.sum(b_k * b_k) + 1e-6)
            b_q = b_q * scale
            if not IS_KDA:
                b_h *= tl.exp(b_g)
            else:
                b_h *= tl.exp(b_g[None, :])
            b_v -= tl.sum(b_h * b_k[None, :], 1)
            b_v *= b_beta
            b_h += b_v[:, None] * b_k[None, :]
            b_o = tl.sum(b_h * b_q[None, :], 1)
            _st(p_o, b_o.to(p_o.dtype.element_ty), mask_v, EVEN_V)

            if INPLACE_FINAL_STATE:
                final_state_idx = tl.load(
                    ssm_state_indices
                    + i_n * stride_indices_seq
                    + i_t * stride_indices_tok
                ).to(tl.int64)
                if final_state_idx >= 0:
                    p_ht = ht + final_state_idx * stride_final_state_token
                    p_ht = p_ht + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
                    _st(
                        p_ht,
                        _store_cast(b_h, p_ht.dtype.element_ty, FAST_BF16),
                        mask_h,
                        EVEN_H,
                    )
            else:
                p_ht = ht + (bos + i_t) * stride_final_state_token
                p_ht = p_ht + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
                _st(
                    p_ht,
                    _store_cast(b_h, p_ht.dtype.element_ty, FAST_BF16),
                    mask_h,
                    EVEN_H,
                )

            p_o += HV * V
    else:
        b_h = tl.zeros([BV, BK], dtype=tl.float32)
        if USE_INITIAL_STATE:
            if IS_CONTINUOUS_BATCHING:
                if IS_SPEC_DECODING:
                    i_t = tl.load(num_accepted_tokens + i_n).to(tl.int64) - 1
                else:
                    i_t = 0
                state_idx = tl.load(
                    ssm_state_indices
                    + i_n * stride_indices_seq
                    + i_t * stride_indices_tok
                ).to(tl.int64)
                if state_idx < 0:
                    return
                p_h0 = h0 + state_idx * stride_init_state_token
            else:
                p_h0 = h0 + bos * HV * V * K
            p_h0 = p_h0 + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
            b_h += tl.load(p_h0, mask=mask_h, other=0).to(tl.float32)

        for i_t in range(T):
            b_q = tl.load(p_q, mask=mask_k, other=0).to(tl.float32)
            b_k = tl.load(p_k, mask=mask_k, other=0).to(tl.float32)
            b_v = tl.load(p_v, mask=mask_v, other=0).to(tl.float32)
            b_b = tl.load(p_b).to(tl.float32)

            x = tl.load(p_a).to(tl.float32) + tl.load(p_dt_bias).to(tl.float32)
            softplus_x = tl.where(
                beta * x <= threshold, (1 / beta) * tl.log(1 + tl.exp(beta * x)), x
            )
            b_g = -tl.exp(tl.load(p_A_log).to(tl.float32)) * softplus_x

            b_beta = tl.sigmoid(b_b.to(tl.float32))

            if USE_QK_L2NORM_IN_KERNEL:
                b_q = b_q * tl.rsqrt(tl.sum(b_q * b_q) + 1e-6)
                b_k = b_k * tl.rsqrt(tl.sum(b_k * b_k) + 1e-6)
            b_q = b_q * scale
            if not IS_KDA:
                b_h *= tl.exp(b_g)
            else:
                b_h *= tl.exp(b_g[None, :])
            b_v -= tl.sum(b_h * b_k[None, :], 1)
            b_v *= b_beta
            b_h += b_v[:, None] * b_k[None, :]
            b_o = tl.sum(b_h * b_q[None, :], 1)
            tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)

            if INPLACE_FINAL_STATE:
                final_state_idx = tl.load(
                    ssm_state_indices
                    + i_n * stride_indices_seq
                    + i_t * stride_indices_tok
                ).to(tl.int64)
                if final_state_idx >= 0:
                    p_ht = ht + final_state_idx * stride_final_state_token
                    p_ht = p_ht + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
                    tl.store(
                        p_ht,
                        _store_cast(b_h, p_ht.dtype.element_ty, FAST_BF16),
                        mask=mask_h,
                    )
            else:
                p_ht = ht + (bos + i_t) * stride_final_state_token
                p_ht = p_ht + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
                tl.store(
                    p_ht,
                    _store_cast(b_h, p_ht.dtype.element_ty, FAST_BF16),
                    mask=mask_h,
                )

            p_q += stride_qkv_l
            p_k += stride_qkv_l
            p_v += stride_qkv_l
            p_o += HV * V
            p_b += HV
            if not IS_KDA:
                p_a += HV
            else:
                p_a += HV * K
