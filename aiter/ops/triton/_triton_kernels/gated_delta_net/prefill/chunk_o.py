# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Adapted from flash-linear-attention: Copyright (c) 2023-2025, Songlin Yang, Yu Zhang

"""
Chunk-based output computation (Forward only).

This module provides functions for computing the final output in chunk mode.
"""

import torch
import triton
import triton.language as tl

from aiter.ops.triton._triton_kernels.gated_delta_net.gated_delta_rule_utils import (
    GATED_DELTA_RULE_TRITON_AUTOTUNE,
    IS_NVIDIA_HOPPER,
    autotune_cache_kwargs,
    check_shared_mem,
)
from aiter.ops.triton._triton_kernels.gated_delta_net.utils import (
    GatedDeltaRulePrefillMetadata,
    prepare_chunk_indices,
    prepare_rebased_cu_seqlens,
)
from aiter.ops.triton._triton_kernels.gated_delta_net.utils.op import exp
from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr
from aiter.ops.triton.utils.config_utils import (
    DEVICE_CU_NUM,
    load_config_json,
    resolve_config_dir,
)
from aiter.ops.triton.utils.logger import AiterTritonLogger
from aiter.ops.triton.utils.tuned_config_utils import (
    autotune_configs,
    config_from_entry,
)

BKV_LIST = [64, 128] if check_shared_mem() else [32, 64]
NUM_WARPS = [2, 4] if IS_NVIDIA_HOPPER else [2, 4, 8]

_OPT_VK_SHAPE_KEYS = ("H", "Hg", "K", "V", "BT")


def _opt_vk_shape_tiles(arch=None, cu_num=DEVICE_CU_NUM) -> dict:
    """Return ``{shape: (tile, min_programs)}`` from the gated_delta_rule "dispatch"
    rules for this device (or ``arch``/``cu_num``). Return no tiles if there are no
    rules. A launch with fewer than ``min_programs`` tile programs keeps the
    autotuned kernel (0 when the rule has no ``min_programs``). A malformed rule
    raises."""
    try:
        cfg_dir = resolve_config_dir(
            "attention", "GATED_DELTA_RULE", arch=arch, cu_num=cu_num
        )
    except (RuntimeError, ImportError):  # no device: the arch cannot be probed
        AiterTritonLogger().get_logger().warning(
            "No device to resolve the chunk_fwd_kernel_o_opt_vk tiles; using none",
            exc_info=True,
        )
        return {}
    table = load_config_json(f"{cfg_dir}/DEFAULT.json", required=False) or {}
    return {
        tuple(rule[name] for name in _OPT_VK_SHAPE_KEYS): (
            config_from_entry(rule["config"]),
            int(rule.get("min_programs", 0)),
        )
        for rule in table.get("chunk_fwd_kernel_o_opt_vk", {}).get("dispatch", ())
    }


_OPT_VK_SHAPE_TILES = _opt_vk_shape_tiles()


def _opt_vk_published_tile(H, Hg, K, V, BT, num_programs):
    """The published tile of this exact shape for a launch of ``num_programs`` tile
    programs, or None (also while autotuning)."""
    rule = _OPT_VK_SHAPE_TILES.get((H, Hg, K, V, BT))
    if GATED_DELTA_RULE_TRITON_AUTOTUNE or rule is None or num_programs < rule[1]:
        return None
    return rule[0]


# tl.make_block_ptr was removed in Triton 3.8 ("Block pointers have been removed
# in favor of the tensor descriptor API"), so the block loads/stores below are
# expressed as plain pointer arithmetic with explicit bounds masks. Both strides
# are passed so the transposed views (stride (1, H * K)) map over unchanged.
@triton.jit
def _bp_ld1d(base, N, stride, off, BL: tl.constexpr):
    o = off + tl.arange(0, BL)
    return tl.load(base + o * stride, mask=o < N, other=0.0)


@triton.jit
def _bp_st1d(base, N, stride, off, val, BL: tl.constexpr):
    o = off + tl.arange(0, BL)
    tl.store(base + o * stride, val, mask=o < N)


@triton.jit
def _bp_ld2d(base, R, C, rs, cs, r0, c0, BR: tl.constexpr, BC: tl.constexpr):
    r = r0 + tl.arange(0, BR)
    c = c0 + tl.arange(0, BC)
    return tl.load(
        base + r[:, None] * rs + c[None, :] * cs,
        mask=(r < R)[:, None] & (c < C)[None, :],
        other=0.0,
    )


@triton.jit
def _bp_st2d(base, R, C, rs, cs, r0, c0, val, BR: tl.constexpr, BC: tl.constexpr):
    r = r0 + tl.arange(0, BR)
    c = c0 + tl.arange(0, BC)
    tl.store(
        base + r[:, None] * rs + c[None, :] * cs,
        val,
        mask=(r < R)[:, None] & (c < C)[None, :],
    )


@triton.heuristics(
    {
        "USE_G": lambda args: args["g"] is not None,
        "USE_G_GAMMA": lambda args: args["g_gamma"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.autotune(
    configs=autotune_configs(
        "GATED_DELTA_RULE",
        [
            triton.Config({"BK": 128, "BV": 128}, num_warps=8, num_stages=3),
            triton.Config({"BK": 64, "BV": 64}, num_warps=4, num_stages=3),
            triton.Config({"BK": 32, "BV": 32}, num_warps=2, num_stages=3),
        ],
    ),
    key=["H", "K", "V", "BT"],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=["T"])
def chunk_fwd_kernel_o(
    q,
    k,
    v,
    h,
    g,
    g_gamma,
    o,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    USE_G_GAMMA: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_v, i_t, i_bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_b, i_h = i_bh // H, i_bh % H

    if IS_VARLEN:
        i_tg = i_t
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(
            chunk_indices + i_t * 2 + 1
        ).to(tl.int32)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int32), tl.load(
            cu_seqlens + i_n + 1
        ).to(tl.int32)
        T = eos - bos
        NT = tl.cdiv(T, BT)
    else:
        NT = tl.cdiv(T, BT)
        i_tg = i_b * NT + i_t
        bos, eos = i_b * T, i_b * T + T

    # offset calculation
    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    v += (bos * H + i_h) * V
    o += (bos * H + i_h) * V
    h += (i_tg * H + i_h).to(tl.int64) * K * V

    b_o = tl.zeros([BT, BV], dtype=tl.float32)
    b_A = tl.zeros([BT, BT], dtype=tl.float32)

    for i_k in range(tl.cdiv(K, BK)):
        # [BT, BK]
        b_q = _bp_ld2d(q, T, K, H * K, 1, i_t * BT, i_k * BK, BT, BK)
        # [BK, BT]
        b_k = _bp_ld2d(k, K, T, 1, H * K, i_k * BK, i_t * BT, BK, BT)
        # [BK, BV]
        b_h = _bp_ld2d(h, K, V, V, 1, i_k * BK, i_v * BV, BK, BV)

        # [BT, BK] @ [BK, BV] -> [BT, BV]
        b_o = tl.dot(b_q, b_h, acc=b_o)
        # [BT, BK] @ [BK, BT] -> [BT, BT]
        b_A = tl.dot(b_q, b_k, acc=b_A)

    if USE_G:
        g += bos * H + i_h
        b_g = _bp_ld1d(g, T, H, i_t * BT, BT)
        b_o = b_o * exp(b_g)[:, None]
        b_A = b_A * exp(b_g[:, None] - b_g[None, :])

    if USE_G_GAMMA:
        b_gamma = tl.load(g_gamma + i_h)
        b_g = b_gamma * (tl.arange(0, BT) + 1)
        b_o = b_o * exp(b_g)[:, None]
        b_A = b_A * exp(b_g[:, None] - b_g[None, :])

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    m_A = (o_t[:, None] >= o_t[None, :]) & (m_t[:, None] & m_t)
    b_A = tl.where(m_A, b_A, 0)

    b_v = _bp_ld2d(v, T, V, H * V, 1, i_t * BT, i_v * BV, BT, BV)
    # to fix mma -> mma layout conversion
    # already solved by triton v3.2 or higher
    b_o = b_o * scale + tl.dot(b_A.to(b_v.dtype), b_v) * scale
    _bp_st2d(
        o,
        T,
        V,
        H * V,
        1,
        i_t * BT,
        i_v * BV,
        b_o.to(o.dtype.element_ty),
        BT,
        BV,
    )


@triton.heuristics(
    {
        "USE_G": lambda args: args["g"] is not None,
        "USE_G_GAMMA": lambda args: args["g_gamma"] is not None,
        "USE_DW": lambda args: args["dw"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.autotune(
    configs=autotune_configs(
        "GATED_DELTA_RULE",
        [
            triton.Config({}, num_warps=num_warps, num_stages=num_stages)
            for num_warps in NUM_WARPS
            for num_stages in [2, 3, 4]
        ],
    ),
    key=["H", "K", "V", "BT", "BK", "BV", "USE_G", "USE_G_GAMMA", "USE_DW"],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=["T"])
def chunk_bwd_kernel_dqkwg(
    q,
    k,
    v,
    g,
    g_gamma,
    h,
    do,
    dh,
    dq,
    dk,
    dw,
    dv,
    dg,
    cu_seqlens,
    chunk_indices,
    scale,
    B: tl.constexpr,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    USE_G_GAMMA: tl.constexpr,
    USE_DW: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_k, i_t, i_bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_b, i_h = i_bh // H, i_bh % H

    all = B * T
    if IS_VARLEN:
        i_tg = i_t
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(
            chunk_indices + i_t * 2 + 1
        ).to(tl.int32)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int32), tl.load(
            cu_seqlens + i_n + 1
        ).to(tl.int32)
        T = eos - bos
        NT = tl.cdiv(T, BT)
    else:
        NT = tl.cdiv(T, BT)
        i_tg = i_b * NT + i_t
        bos, eos = i_b * T, i_b * T + T

    # offset calculation
    v += (bos * H + i_h) * V
    do += (bos * H + i_h) * V
    h += (i_tg * H + i_h).to(tl.int64) * K * V
    dh += (i_tg * H + i_h).to(tl.int64) * K * V
    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    dq += (bos * H + i_h) * K
    dk += (bos * H + i_h) * K

    # for delta rule only
    if USE_DW:
        dw += (bos * H + i_h) * K
        dv += (bos * H + i_h) * V

    if USE_G:
        dg += i_k * all * H
        b_dg_last = tl.zeros([1], dtype=tl.float32) if USE_G else None
    if USE_G_GAMMA:
        b_gamma = tl.load(g_gamma + i_h)
        b_g = b_gamma * (tl.arange(0, BT) + 1)
        b_g_last = b_gamma * min(BT, T - i_t * BT)
    b_dq = tl.zeros([BT, BK], dtype=tl.float32)
    b_dk = tl.zeros([BT, BK], dtype=tl.float32)
    b_ds = tl.zeros([BT, BT], dtype=tl.float32)
    b_dw = tl.zeros([BT, BK], dtype=tl.float32) if USE_DW else None

    for i_v in range(tl.cdiv(V, BV)):
        # [BT, BV]
        b_v = _bp_ld2d(v, T, V, H * V, 1, i_t * BT, i_v * BV, BT, BV)
        b_do = _bp_ld2d(do, T, V, H * V, 1, i_t * BT, i_v * BV, BT, BV)
        # [BV, BK]
        b_h = _bp_ld2d(h, V, K, 1, V, i_v * BV, i_k * BK, BV, BK)
        b_dh = _bp_ld2d(dh, V, K, 1, V, i_v * BV, i_k * BK, BV, BK)
        if USE_G:
            b_dg_last += tl.sum(b_h * b_dh)
        # [BT, BV] @ [BV, BT] -> [BT, BT]
        b_ds = tl.dot(b_do, tl.trans(b_v), acc=b_ds)
        # [BT, BV] @ [BV, BK] -> [BT, BK]
        b_dq = tl.dot(b_do, b_h.to(b_do.dtype), acc=b_dq)
        # [BT, BV] @ [BV, BK] -> [BT, BK]
        b_dk = tl.dot(b_v, b_dh.to(b_v.dtype), acc=b_dk)
        if USE_DW:
            b_dv = _bp_ld2d(dv, T, V, H * V, 1, i_t * BT, i_v * BV, BT, BV)
            b_dw = tl.dot(b_dv.to(b_v.dtype), b_h.to(b_v.dtype), acc=b_dw)

    if USE_DW:
        _bp_st2d(
            dw,
            T,
            K,
            H * K,
            1,
            i_t * BT,
            i_k * BK,
            -b_dw.to(dw.dtype.element_ty),
            BT,
            BK,
        )

    tl.debug_barrier()
    b_q = _bp_ld2d(q, T, K, H * K, 1, i_t * BT, i_k * BK, BT, BK)
    b_k = _bp_ld2d(k, T, K, H * K, 1, i_t * BT, i_k * BK, BT, BK)

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    m_A = (o_t[:, None] >= o_t[None, :]) & (m_t[:, None] & m_t)
    if USE_G:
        b_dg = tl.zeros([BT], dtype=tl.float32)
        g += bos * H + i_h
        dg += bos * H + i_h
        b_g = _bp_ld1d(g, T, H, i_t * BT, BT)
        b_g_last = tl.load(g + (min(i_t * BT + BT, T) - 1) * H)
        b_dg_last *= exp(b_g_last)

        b_dq = b_dq * exp(b_g)[:, None] * scale
        b_dg += tl.sum(b_dq * b_q, axis=1)

        b_dk = b_dk * tl.where(m_t, exp(-b_g + b_g_last), 0)[:, None]
        b_dg -= tl.sum(b_k * b_dk, axis=1)
        b_dg_last += tl.sum(b_dk * b_k)

        b_ds = tl.where(m_A, b_ds * exp(b_g[:, None] - b_g[None, :]), 0) * scale
        b_ds2 = b_ds * tl.dot(b_q, tl.trans(b_k))
        b_dg += tl.sum(b_ds2, axis=1)
        b_dg -= tl.sum(b_ds2, axis=0)

        b_ds = b_ds.to(b_k.dtype)
        # [BT, BK]
        b_dq = tl.dot(b_ds, b_k, acc=b_dq)
        b_dk = tl.dot(tl.trans(b_ds), b_q, acc=b_dk)
        # (SY 09/21) revcumsum in a separate kernel due to strange triton compiler issue
        # b_dg = tl.dot(tl.where(o_t[:, None] <= o_t[None, :], 1., 0.), b_dg, allow_tf32=False) + b_dg_last)
        b_dg = tl.where(o_t < min(i_t * BT + BT, T) - 1, b_dg, b_dg + b_dg_last)
        _bp_st2d(
            dq, T, K, H * K, 1, i_t * BT, i_k * BK, b_dq.to(dq.dtype.element_ty), BT, BK
        )
        _bp_st2d(
            dk, T, K, H * K, 1, i_t * BT, i_k * BK, b_dk.to(dk.dtype.element_ty), BT, BK
        )
        _bp_st1d(dg, T, H, i_t * BT, b_dg.to(dg.dtype.element_ty), BT)

    elif USE_G_GAMMA:
        b_dq = b_dq * exp(b_g)[:, None] * scale
        b_dk = b_dk * tl.where(m_t, exp(-b_g + b_g_last), 0)[:, None]
        b_ds = tl.where(m_A, b_ds * exp(b_g[:, None] - b_g[None, :]), 0) * scale
        b_ds = b_ds.to(b_k.dtype)
        # [BT, BK]
        b_dq = tl.dot(b_ds, b_k, acc=b_dq)
        b_dk = tl.dot(tl.trans(b_ds), b_q, acc=b_dk)
        _bp_st2d(
            dq, T, K, H * K, 1, i_t * BT, i_k * BK, b_dq.to(dq.dtype.element_ty), BT, BK
        )
        _bp_st2d(
            dk, T, K, H * K, 1, i_t * BT, i_k * BK, b_dk.to(dk.dtype.element_ty), BT, BK
        )

    else:
        b_ds = tl.where(m_A, b_ds, 0)
        b_ds = b_ds.to(b_k.dtype)
        b_dq = tl.dot(b_ds, b_k, acc=b_dq)
        b_dk += tl.dot(tl.trans(b_ds), b_q) * scale
        b_dq *= scale
        _bp_st2d(
            dq, T, K, H * K, 1, i_t * BT, i_k * BK, b_dq.to(dq.dtype.element_ty), BT, BK
        )
        _bp_st2d(
            dk, T, K, H * K, 1, i_t * BT, i_k * BK, b_dk.to(dk.dtype.element_ty), BT, BK
        )


@triton.heuristics(
    {
        "USE_G": lambda args: args["g"] is not None,
        "USE_G_GAMMA": lambda args: args["g_gamma"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.autotune(
    configs=autotune_configs(
        "GATED_DELTA_RULE",
        [
            triton.Config({}, num_warps=num_warps, num_stages=num_stages)
            for num_warps in NUM_WARPS
            for num_stages in [2, 3, 4]
        ],
    ),
    key=["H", "K", "V", "BT", "BK", "BV", "USE_G", "USE_G_GAMMA"],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=["T"])
def chunk_bwd_kernel_dv(
    q,
    k,
    g,
    g_gamma,
    do,
    dv,
    dh,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    USE_G_GAMMA: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_v, i_t, i_bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_tg = i_t
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(
            chunk_indices + i_t * 2 + 1
        ).to(tl.int32)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int32), tl.load(
            cu_seqlens + i_n + 1
        ).to(tl.int32)
        T = eos - bos
        NT = tl.cdiv(T, BT)
    else:
        NT = tl.cdiv(T, BT)
        i_tg = i_b * NT + i_t
        bos, eos = i_b * T, i_b * T + T

    b_dv = tl.zeros([BT, BV], dtype=tl.float32)

    # offset calculation
    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    do += (bos * H + i_h) * V
    dv += (bos * H + i_h) * V
    dh += (i_tg * H + i_h).to(tl.int64) * K * V

    b_A = tl.zeros([BT, BT], dtype=tl.float32)
    for i_k in range(tl.cdiv(K, BK)):
        b_q = _bp_ld2d(q, K, T, 1, H * K, i_k * BK, i_t * BT, BK, BT)
        b_k = _bp_ld2d(k, T, K, H * K, 1, i_t * BT, i_k * BK, BT, BK)
        b_A = tl.dot(b_k, b_q, acc=b_A)
        b_dh = _bp_ld2d(dh, K, V, V, 1, i_k * BK, i_v * BV, BK, BV)
        b_dv = tl.dot(b_k, b_dh.to(b_k.dtype), acc=b_dv)

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    if USE_G:
        g += bos * H + i_h
        b_g = _bp_ld1d(g, T, H, i_t * BT, BT)
        b_g_last = tl.load(g + (min(i_t * BT + BT, T) - 1) * H)
    if USE_G_GAMMA:
        b_gamma = tl.load(g_gamma + i_h)
        b_g = b_gamma * (tl.arange(0, BT) + 1)
        b_g_last = b_gamma * min(BT, T - i_t * BT)

    m_A = (o_t[:, None] <= o_t[None, :]) & (m_t[:, None] & m_t)
    if USE_G or USE_G_GAMMA:
        b_A = tl.where(m_A, b_A * exp(b_g[None, :] - b_g[:, None]) * scale, 0).to(
            do.dtype.element_ty
        )
        b_dv *= tl.where(m_t, exp(-b_g + b_g_last), 0)[:, None]
    else:
        b_A = tl.where(m_A, b_A * scale, 0).to(do.dtype.element_ty)
    b_do = _bp_ld2d(do, T, V, H * V, 1, i_t * BT, i_v * BV, BT, BV)
    b_dv = tl.dot(b_A.to(b_do.dtype), b_do, acc=b_dv)
    _bp_st2d(
        dv, T, V, H * V, 1, i_t * BT, i_v * BV, b_dv.to(dv.dtype.element_ty), BT, BV
    )


@triton.heuristics(
    {
        "USE_G": lambda args: args["g"] is not None,
        "USE_G_GAMMA": lambda args: args["g_gamma"] is not None,
        "USE_A": lambda args: args["A"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.autotune(
    configs=autotune_configs(
        "GATED_DELTA_RULE",
        [
            triton.Config({}, num_warps=num_warps, num_stages=num_stages)
            for num_warps in NUM_WARPS
            for num_stages in [2, 3, 4]
        ],
    ),
    key=["H", "K", "V", "BT", "BK", "BV", "USE_G"],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=["T"])
def chunk_bwd_kernel_dv_local(
    q,
    k,
    g,
    g_gamma,
    A,
    do,
    dv,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    USE_G_GAMMA: tl.constexpr,
    USE_A: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_t, i_bh = tl.program_id(0), tl.program_id(1)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(
            chunk_indices + i_t * 2 + 1
        ).to(tl.int32)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int32), tl.load(
            cu_seqlens + i_n + 1
        ).to(tl.int32)
        T = eos - bos
    else:
        bos, eos = i_b * T, i_b * T + T

    # offset calculation
    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    do += (bos * H + i_h) * V
    dv += (bos * H + i_h) * V

    if USE_A:
        b_A = _bp_ld2d(A + (bos * H + i_h) * BT, BT, T, 1, H * BT, 0, i_t * BT, BT, BT)
    else:
        if USE_G:
            g += bos * H + i_h
            b_g = _bp_ld1d(g, T, H, i_t * BT, BT)
        if USE_G_GAMMA:
            b_gamma = tl.load(g_gamma + i_h)
            b_g = b_gamma * (tl.arange(0, BT) + 1)

        b_A = tl.zeros([BT, BT], dtype=tl.float32)
        for i_k in range(tl.cdiv(K, BK)):
            b_k = _bp_ld2d(k, T, K, H * K, 1, i_t * BT, i_k * BK, BT, BK)
            b_q = _bp_ld2d(q, K, T, 1, H * K, i_k * BK, i_t * BT, BK, BT)
            b_A += tl.dot(b_k, b_q) * scale
        if USE_G or USE_G_GAMMA:
            b_A *= exp(b_g[None, :] - b_g[:, None])

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    m_A = (o_t[:, None] <= o_t[None, :]) & (m_t[:, None] & m_t)
    b_A = tl.where(m_A, b_A, 0).to(do.dtype.element_ty)

    for i_v in range(tl.cdiv(V, BV)):
        b_do = _bp_ld2d(do, T, V, H * V, 1, i_t * BT, i_v * BV, BT, BV)
        b_dv = tl.dot(b_A.to(b_do.dtype), b_do)
        _bp_st2d(
            dv, T, V, H * V, 1, i_t * BT, i_v * BV, b_dv.to(dv.dtype.element_ty), BT, BV
        )


def chunk_fwd_o(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    h: torch.Tensor,
    g: torch.Tensor | None = None,
    g_gamma: torch.Tensor | None = None,
    scale: float | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
) -> torch.Tensor:
    B, T, H, K, V = *q.shape, v.shape[-1]
    BT = chunk_size
    chunk_indices = (
        prepare_chunk_indices(cu_seqlens, BT) if cu_seqlens is not None else None
    )
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    if scale is None:
        scale = k.shape[-1] ** -0.5

    o = torch.empty_like(v)

    def grid(meta):
        return (triton.cdiv(V, meta["BV"]), NT, B * H)

    chunk_fwd_kernel_o[grid](
        q=q,
        k=k,
        v=v,
        h=h,
        g=g,
        g_gamma=g_gamma,
        o=o,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        scale=scale,
        T=T,
        H=H,
        K=K,
        V=V,
        BT=BT,
    )
    return o


@triton.heuristics(
    {
        "USE_G": lambda args: args["g"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.autotune(
    configs=autotune_configs(
        "GATED_DELTA_RULE",
        [
            triton.Config(
                {"BK": BK, "BV": BV}, num_warps=num_warps, num_stages=num_stages
            )
            for BK in BKV_LIST
            for BV in BKV_LIST
            for num_warps in NUM_WARPS
            for num_stages in [2, 3, 4]
        ],
    ),
    key=["H", "K", "V", "BT", "IS_VARLEN"],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=["T", "T_flat"])
def chunk_fwd_kernel_o_opt(
    q,
    k,
    v,
    h,
    g,
    o,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    T_flat,
    H: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_v, i_t, i_bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_b, i_h = i_bh // H, i_bh % H

    if IS_VARLEN:
        i_tg = i_t
        i_n, i_t = (
            tl.load(chunk_indices + i_t * 2).to(tl.int32),
            tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32),
        )
        bos, eos = (
            tl.load(cu_seqlens + i_n).to(tl.int32),
            tl.load(cu_seqlens + i_n + 1).to(tl.int32),
        )
        T = eos - bos
        NT = tl.cdiv(T, BT)
    else:
        NT = tl.cdiv(T, BT)
        i_tg = i_b * NT + i_t
        bos = i_b * T

    q += (bos * Hg + i_h // (H // Hg)) * K
    k += (bos * Hg + i_h // (H // Hg)) * K
    if IS_VARLEN:
        v += ((i_h * T_flat + bos) * V).to(tl.int64)
        o += ((bos * H + i_h) * V).to(tl.int64)
    else:
        v += (((i_b * H + i_h) * T_flat) * V).to(tl.int64)
        o += ((i_b * T * H + i_h) * V).to(tl.int64)
    h += (i_tg * H + i_h).to(tl.int64) * K * V

    b_o = tl.zeros([BT, BV], dtype=tl.float32)
    b_A = tl.zeros([BT, BT], dtype=tl.float32)

    for i_k in range(tl.cdiv(K, BK)):
        b_q = _bp_ld2d(q, T, K, Hg * K, 1, i_t * BT, i_k * BK, BT, BK)
        b_k = _bp_ld2d(k, K, T, 1, Hg * K, i_k * BK, i_t * BT, BK, BT)
        b_h = _bp_ld2d(h, K, V, V, 1, i_k * BK, i_v * BV, BK, BV)

        b_o = tl.dot(b_q, b_h, acc=b_o)
        b_A = tl.dot(b_q, b_k, acc=b_A)

    if USE_G:
        g += bos * H + i_h
        b_g = _bp_ld1d(g, T, H, i_t * BT, BT)
        b_o = b_o * exp(b_g)[:, None]
        b_A = b_A * exp(b_g[:, None] - b_g[None, :])

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    m_A = (o_t[:, None] >= o_t[None, :]) & (m_t[:, None] & m_t)
    b_A = tl.where(m_A, b_A, 0)

    b_v = _bp_ld2d(v, T, V, V, 1, i_t * BT, i_v * BV, BT, BV)

    b_o = b_o * scale + tl.dot(b_A.to(b_v.dtype), b_v) * scale
    _bp_st2d(o, T, V, H * V, 1, i_t * BT, i_v * BV, b_o.to(o.dtype.element_ty), BT, BV)


def chunk_fwd_o_opt(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    h: torch.Tensor,
    g: torch.Tensor | None = None,
    scale: float | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
) -> torch.Tensor:
    """
    Optimized output forward with transposed v layout and Hg-aware q/k strides.

    Args:
        q: [B, T, Hg, K]
        k: [B, T, Hg, K]
        v: [B, H, T, V]
        h: [B, NT, H, K, V]
        g: [B*T, H] FP32
        scale: float
        cu_seqlens: [N+1]
        chunk_size: int

    Returns:
        o: [B, T, H, V]
    """
    B, T, Hg, K = q.shape
    H = v.shape[1]
    T_flat = v.shape[2]
    V = v.shape[-1]
    BT = chunk_size
    chunk_indices = (
        prepare_chunk_indices(cu_seqlens, BT) if cu_seqlens is not None else None
    )
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    if scale is None:
        scale = k.shape[-1] ** -0.5

    o = v.new_empty(B, T, H, V)

    def grid(meta):
        return (triton.cdiv(V, meta["BV"]), NT, B * H)

    chunk_fwd_kernel_o_opt[grid](
        q=q,
        k=k,
        v=v,
        h=h,
        g=g,
        o=o,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        scale=scale,
        T=T,
        T_flat=T_flat,
        H=H,
        Hg=Hg,
        K=K,
        V=V,
        BT=BT,
    )
    return o


# =====================================================================
# opt_vk variant: h layout [V, K] (transposed from opt's [K, V])
# All other layouts identical to opt.
# =====================================================================


_OPT_VK_HEURISTICS = {
    "USE_G": lambda args: args["g"] is not None,
    "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
}


_chunk_fwd_kernel_o_opt_vk_repr = make_kernel_repr(
    "chunk_fwd_kernel_o_opt_vk",
    ["H", "Hg", "K", "V", "BT", "BK", "BV", "IS_VARLEN", "H_IS_FP32"],
)


@triton.jit(do_not_specialize=["T", "T_flat"], repr=_chunk_fwd_kernel_o_opt_vk_repr)
def _chunk_fwd_kernel_o_opt_vk_jit(
    q,
    k,
    v,
    h,
    g,
    o,
    cu_seqlens,
    sequence_ids,
    chunk_ids,
    scale,
    T,
    T_flat,
    H: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    INDEX_STRIDE: tl.constexpr,
    H_IS_FP32: tl.constexpr,
    USE_EXP2: tl.constexpr = False,
):
    i_v, i_t, i_bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_b, i_h = i_bh // H, i_bh % H

    if IS_VARLEN:
        i_tg = i_t
        i_n, i_t = (
            tl.load(sequence_ids + i_t * INDEX_STRIDE).to(tl.int32),
            tl.load(chunk_ids + i_t * INDEX_STRIDE).to(tl.int32),
        )
        bos, eos = (
            tl.load(cu_seqlens + i_n).to(tl.int32),
            tl.load(cu_seqlens + i_n + 1).to(tl.int32),
        )
        T = eos - bos
        NT = tl.cdiv(T, BT)
    else:
        NT = tl.cdiv(T, BT)
        i_tg = i_b * NT + i_t
        bos = i_b * T

    q += (bos * Hg + i_h // (H // Hg)) * K
    k += (bos * Hg + i_h // (H // Hg)) * K
    if IS_VARLEN:
        v += ((i_h * T_flat + bos) * V).to(tl.int64)
        o += ((bos * H + i_h) * V).to(tl.int64)
    else:
        v += (((i_b * H + i_h) * T_flat) * V).to(tl.int64)
        o += ((i_b * T * H + i_h) * V).to(tl.int64)
    h += (i_tg * H + i_h).to(tl.int64) * V * K

    if USE_G:
        if IS_VARLEN:
            g += (i_h * T_flat + bos).to(tl.int64)
        else:
            g += ((i_b * H + i_h) * T_flat).to(tl.int64)

    b_o = tl.zeros([BT, BV], dtype=tl.float32)
    b_A = tl.zeros([BT, BT], dtype=tl.float32)

    for i_k in range(tl.cdiv(K, BK)):
        b_q = _bp_ld2d(q, T, K, Hg * K, 1, i_t * BT, i_k * BK, BT, BK)
        b_k = _bp_ld2d(k, K, T, 1, Hg * K, i_k * BK, i_t * BT, BK, BT)
        b_h = _bp_ld2d(h, V, K, K, 1, i_v * BV, i_k * BK, BV, BK)

        # K6 requires matching tl.dot operand dtypes. This handles every
        # supported input/snapshot combination (FP16/BF16 input with
        # BF16/FP32 snapshots); same-dtype casts are eliminated by Triton.
        b_h = b_h.to(b_q.dtype)
        b_o = tl.dot(b_q, tl.trans(b_h), acc=b_o)
        b_A = tl.dot(b_q, b_k, acc=b_A)

    if USE_G:
        b_g = _bp_ld1d(g, T, 1, i_t * BT, BT)
        if USE_EXP2:
            b_o = b_o * tl.math.exp2(b_g)[:, None]
            b_A = b_A * tl.math.exp2(b_g[:, None] - b_g[None, :])
        else:
            b_o = b_o * exp(b_g)[:, None]
            b_A = b_A * exp(b_g[:, None] - b_g[None, :])

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    m_A = (o_t[:, None] >= o_t[None, :]) & (m_t[:, None] & m_t)
    b_A = tl.where(m_A, b_A, 0)

    b_v = _bp_ld2d(v, T, V, V, 1, i_t * BT, i_v * BV, BT, BV)

    b_o = b_o * scale + tl.dot(b_A.to(b_v.dtype), b_v) * scale
    _bp_st2d(o, T, V, H * V, 1, i_t * BT, i_v * BV, b_o.to(o.dtype.element_ty), BT, BV)


_chunk_fwd_kernel_o_opt_vk_tuner = triton.autotune(
    # the published tiles of this device come last: candidates while tuning,
    # dropped with the rest when autotune_configs keeps only the first
    configs=autotune_configs(
        "GATED_DELTA_RULE",
        [
            triton.Config(
                {"BK": BK, "BV": BV}, num_warps=num_warps, num_stages=num_stages
            )
            for BK in BKV_LIST
            for BV in BKV_LIST
            for num_warps in NUM_WARPS
            for num_stages in [2, 3, 4]
        ]
        + list(dict.fromkeys(tile for tile, _ in _OPT_VK_SHAPE_TILES.values())),
    ),
    # Hg too: the published tiles are per (H, Hg), so a tuned choice must be too
    key=["H", "Hg", "K", "V", "BT", "IS_VARLEN"],
    **autotune_cache_kwargs,
)(_chunk_fwd_kernel_o_opt_vk_jit)
chunk_fwd_kernel_o_opt_vk = triton.heuristics(_OPT_VK_HEURISTICS)(
    _chunk_fwd_kernel_o_opt_vk_tuner
)

# The same kernel without the autotuner, launched with a published tile: no tuning
# bookkeeping (Triton < 3.8 benchmarks even a single pruned config) and no log.
_chunk_fwd_kernel_o_opt_vk_tile = triton.heuristics(_OPT_VK_HEURISTICS)(
    _chunk_fwd_kernel_o_opt_vk_jit
)


def chunk_fwd_o_opt_vk(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    o: torch.Tensor,
    h: torch.Tensor,
    g: torch.Tensor | None = None,
    scale: float | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    use_exp2: bool = True,
    num_decodes: int = 0,
    num_decode_tokens: int = 0,
    prefill_metadata: GatedDeltaRulePrefillMetadata | None = None,
) -> torch.Tensor:
    """
    Optimized output forward with h layout [V, K].

    Args:
        q: [B, T, Hg, K]
        k: [B, T, Hg, K]
        v: [B, H, T, V]  (token-major from opt_vk)
        h: [B, NT, H, V, K]  (h layout [V, K])
        g: [B, H, T] FP32 cumulative gate tensor
        scale: float
        cu_seqlens: [N+1]
        chunk_size: int
        use_exp2: when True, interpret g in log2 space

    Returns:
        o: [B, T, H, V]
    """
    B, T, Hg, K = q.shape
    H = v.shape[1]
    T_flat = v.shape[2]
    V = v.shape[-1]
    BT = chunk_size
    # Chunk indices from the ORIGINAL (cache-stable) cu_seqlens + decode ints
    # (cached, no per-forward D2H); the kernel walks pre-sliced prefill data
    # via the rebased cu_seqlens.
    if cu_seqlens is not None:
        if prefill_metadata is not None:
            prefill_metadata.validate(
                cu_seqlens=cu_seqlens,
                chunk_size=BT,
                num_decodes=num_decodes,
                num_decode_tokens=num_decode_tokens,
                total_prefill_tokens=T,
                num_sequences=len(cu_seqlens) - 1,
            )
            schedule = prefill_metadata.get_chunk_schedule(
                BT,
                num_decodes=num_decodes,
                num_decode_tokens=num_decode_tokens,
            )
            sequence_ids = schedule.sequence_ids
            chunk_ids = schedule.chunk_ids
            kernel_cu_seqlens = schedule.kernel_cu_seqlens
            index_stride = 1
        else:
            chunk_indices = prepare_chunk_indices(
                cu_seqlens, BT, num_decodes, num_decode_tokens
            )
            flat_chunk_indices = chunk_indices.reshape(-1)
            sequence_ids = flat_chunk_indices
            chunk_ids = flat_chunk_indices[1:]
            kernel_cu_seqlens = prepare_rebased_cu_seqlens(
                cu_seqlens, num_decodes, num_decode_tokens
            )
            index_stride = 2
    else:
        sequence_ids = None
        chunk_ids = None
        kernel_cu_seqlens = None
        index_stride = 1
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(sequence_ids) // index_stride
    if scale is None:
        scale = k.shape[-1] ** -0.5

    # o = v.new_empty(B, T, H, V)

    def grid(meta):
        return (triton.cdiv(V, meta["BV"]), NT, B * H)

    # An exact shape with a published tile (80-CU gfx942: the Qwen3.8 head counts)
    # launches that tile (BV = V: one program per chunk and head); any other shape,
    # a launch below the rule's min_programs, and every shape while autotuning, the
    # autotuned kernel.
    tile = _opt_vk_published_tile(H, Hg, K, V, BT, NT * B * H)
    kernel = (
        chunk_fwd_kernel_o_opt_vk if tile is None else _chunk_fwd_kernel_o_opt_vk_tile
    )
    kernel[grid](
        q=q,
        k=k,
        v=v,
        h=h,
        g=g,
        o=o,
        cu_seqlens=kernel_cu_seqlens,
        sequence_ids=sequence_ids,
        chunk_ids=chunk_ids,
        scale=scale,
        T=T,
        T_flat=T_flat,
        H=H,
        Hg=Hg,
        K=K,
        V=V,
        BT=BT,
        INDEX_STRIDE=index_stride,
        H_IS_FP32=h.dtype == torch.float32,
        USE_EXP2=use_exp2,
        **({} if tile is None else tile.all_kwargs()),
    )
    return o


def chunk_bwd_dv(
    q: torch.Tensor,
    k: torch.Tensor,
    do: torch.Tensor,
    dh: torch.Tensor,
    g: torch.Tensor | None = None,
    g_gamma: torch.Tensor | None = None,
    scale: float | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
) -> torch.Tensor:
    B, T, H, K, V = *k.shape, do.shape[-1]
    BT = chunk_size
    chunk_indices = (
        prepare_chunk_indices(cu_seqlens, BT) if cu_seqlens is not None else None
    )
    # H100 can have larger block size
    if check_shared_mem("hopper", k.device.index):
        CONST_TILING = 128
    elif check_shared_mem():
        CONST_TILING = 64
    else:
        CONST_TILING = 32
    BK = min(max(triton.next_power_of_2(K), 16), CONST_TILING)
    BV = min(max(triton.next_power_of_2(V), 16), CONST_TILING)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    NV = triton.cdiv(V, BV)
    if scale is None:
        scale = k.shape[-1] ** -0.5

    dv = torch.empty_like(do)
    grid = (NV, NT, B * H)
    chunk_bwd_kernel_dv[grid](
        q=q,
        k=k,
        g=g,
        g_gamma=g_gamma,
        do=do,
        dv=dv,
        dh=dh,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        scale=scale,
        T=T,
        H=H,
        K=K,
        V=V,
        BT=BT,
        BK=BK,
        BV=BV,
    )
    return dv


def chunk_bwd_dv_local(
    q: torch.Tensor,
    k: torch.Tensor,
    do: torch.Tensor,
    g: torch.Tensor | None = None,
    g_gamma: torch.Tensor | None = None,
    A: torch.Tensor | None = None,
    scale: float | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
) -> torch.Tensor:
    B, T, H, K, V = *k.shape, do.shape[-1]
    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    # H100 can have larger block size
    if check_shared_mem("hopper", k.device.index):
        CONST_TILING = 128
    elif check_shared_mem():
        CONST_TILING = 64
    else:
        CONST_TILING = 32
    BK = min(max(triton.next_power_of_2(K), 16), CONST_TILING)
    BV = min(max(triton.next_power_of_2(V), 16), CONST_TILING)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    dv = torch.empty_like(do)
    grid = (NT, B * H)
    chunk_bwd_kernel_dv_local[grid](
        q=q,
        k=k,
        g=g,
        g_gamma=g_gamma,
        A=A,
        do=do,
        dv=dv,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        scale=scale,
        T=T,
        H=H,
        K=K,
        V=V,
        BT=BT,
        BK=BK,
        BV=BV,
    )
    return dv


def chunk_bwd_dqkwg(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    do: torch.Tensor,
    h: torch.Tensor,
    dh: torch.Tensor,
    w: torch.Tensor | None = None,
    g: torch.Tensor | None = None,
    g_gamma: torch.Tensor | None = None,
    dv: torch.Tensor | None = None,
    scale: float | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

    B, T, H, K, V = *k.shape, v.shape[-1]
    BT = chunk_size
    chunk_indices = (
        prepare_chunk_indices(cu_seqlens, BT) if cu_seqlens is not None else None
    )
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    CONST_TILING = 64 if check_shared_mem() else 32
    BK = min(max(triton.next_power_of_2(K), 16), CONST_TILING)
    BV = min(max(triton.next_power_of_2(V), 16), CONST_TILING)
    NK = triton.cdiv(K, BK)
    dq = torch.empty_like(q)
    dk = torch.empty_like(k)
    dg = (
        torch.empty(NK, *g.shape, dtype=torch.float32, device=g.device)
        if g is not None
        else None
    )
    dw = torch.empty_like(w) if w is not None else None

    grid = (NK, NT, B * H)
    chunk_bwd_kernel_dqkwg[grid](
        q=q,
        k=k,
        v=v,
        g=g,
        g_gamma=g_gamma,
        h=h,
        do=do,
        dh=dh,
        dw=dw,
        dq=dq,
        dk=dk,
        dv=dv,
        dg=dg,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        scale=scale,
        B=B,
        T=T,
        H=H,
        K=K,
        V=V,
        BT=BT,
        BK=BK,
        BV=BV,
    )

    if dg is not None:
        dg = dg.sum(0)
    return dq, dk, dw, dg
