# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Triton flash-style 3D neighborhood attention.

Each query token attends to the (KT x KH x KW) neighborhood centered on its
(t, h, w) grid position, with inward border-shift so every window has the full
KT x KH x KW keys.

Algorithm:
- Unified forward kernel (_na3d_flash_fwd) with two compile-time tiling modes:
  - 1D W-strip mode (USE_3D_TILE=False): grid (T * H * ceil(W / BW), B * NH)
    with a flat KT * KH loop over (t_kv, h_kv) rows.
  - 3D patch mode (USE_3D_TILE=True): grid (B * NH, spatial blocks) with
    (BT, BH, BW) query patches, optional (SWIZZLE_T, SWIZZLE_H) swizzling, and
    a compact 2D (H_UNION x W_UNION) KV union per temporal offset dt.
- Running online softmax in log2 space (exp2, log2(e) folded into scale).
- Tile parameters are read from the per-arch config
  configs/<arch>/triton/attention/na3d_flash/DEFAULT.json (no runtime autotune).
"""

import functools

import triton
import triton.language as tl

from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr
from aiter.ops.triton.utils.config_utils import (
    load_config_json,
    resolve_config_dir,
    select_leq_config,
)


@functools.cache
def _get_config(KT: int, KH: int, KW: int, HD: int) -> dict:
    """Load the per-arch tile from configs/<arch>/triton/attention/na3d_flash/DEFAULT.json."""
    cfg_dir = resolve_config_dir("attention", "NA3D_FLASH", backend="triton")
    config = load_config_json(f"{cfg_dir}/DEFAULT.json")
    if "any" in config:
        return select_leq_config(
            config,
            axes=("HD", "KT", "KH", "KW"),
            HD=HD,
            KT=KT,
            KH=KH,
            KW=KW,
        )
    return config["na3d_flash_small_kw" if KW <= 17 else "na3d_flash_large_kw"]


_na3d_flash_fwd_repr = make_kernel_repr(
    "_na3d_flash_fwd",
    [
        "BT",
        "BH",
        "BW",
        "BLOCK_KV",
        "KT",
        "KH",
        "KW",
        "HD",
        "SWIZZLE_T",
        "SWIZZLE_H",
        "USE_3D_TILE",
        "LINEAR_KV_HW",
        "USE_I32_REL",
        "NO_DIVMOD_2D",
    ],
)


@triton.jit(repr=_na3d_flash_fwd_repr)
def _na3d_flash_fwd(
    Q_ptr,
    K_ptr,
    V_ptr,
    Out_ptr,
    q_stride_b: tl.int64,
    q_stride_t: tl.int64,
    q_stride_h: tl.int64,
    q_stride_w: tl.int64,
    q_stride_nh: tl.int64,
    k_stride_b: tl.int64,
    k_stride_t: tl.int64,
    k_stride_h: tl.int64,
    k_stride_w: tl.int64,
    k_stride_nh: tl.int64,
    v_stride_b: tl.int64,
    v_stride_t: tl.int64,
    v_stride_h: tl.int64,
    v_stride_w: tl.int64,
    v_stride_nh: tl.int64,
    NH,
    T,
    H,
    W,
    HD: tl.constexpr,
    KT: tl.constexpr,
    KH: tl.constexpr,
    KW: tl.constexpr,
    BT: tl.constexpr,
    BH: tl.constexpr,
    BW: tl.constexpr,
    BLOCK_KV: tl.constexpr,
    SWIZZLE_T: tl.constexpr = 1,
    SWIZZLE_H: tl.constexpr = 1,
    USE_3D_TILE: tl.constexpr = False,
    LINEAR_KV_HW: tl.constexpr = True,
    USE_I32_REL: tl.constexpr = False,
    NO_DIVMOD_2D: tl.constexpr = False,
):
    """Unified 3D neighborhood flash-attention forward kernel.

    Supports two compile-time tiling modes:
    - USE_3D_TILE=False (1D W-strip mode, BT=BH=1, BW=BLOCK_Q): grid
      (T * H * cdiv(W, BW), B * NH) with a flat KT * KH loop.
    - USE_3D_TILE=True (3D patch mode, (BT, BH, BW)): grid
      (B * NH, cdiv(T, BT) * cdiv(H, BH) * cdiv(W, BW)) with optional
      (SWIZZLE_T, SWIZZLE_H) swizzling and a compact 2D (H_UNION x W_UNION) KV union.
    """
    hd_offs = tl.arange(0, HD)
    kv_offs = tl.arange(0, BLOCK_KV)

    if USE_3D_TILE:
        pid_bnh = tl.program_id(0)
        pid_spatial = tl.program_id(1)

        t_blocks = (T + BT - 1) // BT
        h_blocks = (H + BH - 1) // BH
        w_blocks = (W + BW - 1) // BW

        if SWIZZLE_T > 1:
            t_group_id = pid_spatial // (SWIZZLE_T * h_blocks * w_blocks)
            rem_t = pid_spatial % (SWIZZLE_T * h_blocks * w_blocks)
            t_group_size = tl.minimum(SWIZZLE_T, t_blocks - t_group_id * SWIZZLE_T)
            h_group_id = rem_t // (t_group_size * SWIZZLE_H * w_blocks)
            rem_h = rem_t % (t_group_size * SWIZZLE_H * w_blocks)
            h_group_size = tl.minimum(SWIZZLE_H, h_blocks - h_group_id * SWIZZLE_H)
            w_bid = rem_h // (t_group_size * h_group_size)
            rem_th = rem_h % (t_group_size * h_group_size)
            t_bid = t_group_id * SWIZZLE_T + (rem_th // h_group_size)
            h_bid = h_group_id * SWIZZLE_H + (rem_th % h_group_size)
        elif SWIZZLE_H > 1:
            hw_blocks = h_blocks * w_blocks
            t_bid = pid_spatial // hw_blocks
            rem_hw = pid_spatial % hw_blocks
            h_group_id = rem_hw // (SWIZZLE_H * w_blocks)
            rem_h = rem_hw % (SWIZZLE_H * w_blocks)
            h_group_size = tl.minimum(SWIZZLE_H, h_blocks - h_group_id * SWIZZLE_H)
            w_bid = rem_h // h_group_size
            h_bid = h_group_id * SWIZZLE_H + (rem_h % h_group_size)
        else:
            w_bid = pid_spatial % w_blocks
            rem_th = pid_spatial // w_blocks
            h_bid = rem_th % h_blocks
            t_bid = rem_th // h_blocks

        BLOCK_Q: tl.constexpr = BT * BH * BW
        q_lin = tl.arange(0, BLOCK_Q)
        q_dw = q_lin % BW
        q_dh = (q_lin // BW) % BH
        q_dt = q_lin // (BH * BW)

        q_t = t_bid * BT + q_dt
        q_h = h_bid * BH + q_dh
        q_w = w_bid * BW + q_dw
        q_mask = (q_t < T) & (q_h < H) & (q_w < W)

        t_lo = tl.minimum(tl.maximum(t_bid * BT - KT // 2, 0), T - KT)
        h_lo = tl.minimum(tl.maximum(h_bid * BH - KH // 2, 0), H - KH)
        w_lo = tl.minimum(tl.maximum(w_bid * BW - KW // 2, 0), W - KW)

        q_t_rws = tl.minimum(tl.maximum(q_t - KT // 2, 0), T - KT) - t_lo
        q_h_rws = tl.minimum(tl.maximum(q_h - KH // 2, 0), H - KH) - h_lo
        q_w_rws = tl.where(
            q_mask,
            tl.minimum(tl.maximum(q_w - KW // 2, 0), W - KW) - w_lo,
            1048576,
        )

        t_lim = T - t_lo
        h_lim = H - h_lo
        w_lim = W - w_lo

        b_idx = (pid_bnh // NH).to(tl.int64)
        nh_idx = (pid_bnh % NH).to(tl.int64)
        q_t0_i64 = (t_bid * BT).to(tl.int64)
        q_h0_i64 = (h_bid * BH).to(tl.int64)
        q_w0_i64 = (w_bid * BW).to(tl.int64)
        Q_base_ptr = Q_ptr + (
            b_idx * q_stride_b
            + nh_idx * q_stride_nh
            + q_t0_i64 * q_stride_t
            + q_h0_i64 * q_stride_h
            + q_w0_i64 * q_stride_w
        )
        t_lo_i64 = t_lo.to(tl.int64)
        h_lo_i64 = h_lo.to(tl.int64)
        w_lo_i64 = w_lo.to(tl.int64)
        K_base_ptr = K_ptr + (
            b_idx * k_stride_b
            + nh_idx * k_stride_nh
            + t_lo_i64 * k_stride_t
            + h_lo_i64 * k_stride_h
            + w_lo_i64 * k_stride_w
        )
        V_base_ptr = V_ptr + (
            b_idx * v_stride_b
            + nh_idx * v_stride_nh
            + t_lo_i64 * v_stride_t
            + h_lo_i64 * v_stride_h
            + w_lo_i64 * v_stride_w
        )

        if USE_I32_REL:
            q_off = (
                q_dt * tl.cast(q_stride_t, tl.int32)
                + q_dh * tl.cast(q_stride_h, tl.int32)
                + q_dw * tl.cast(q_stride_w, tl.int32)
            )
            k_stride_h_rel = tl.cast(k_stride_h, tl.int32)
            k_stride_w_rel = tl.cast(k_stride_w, tl.int32)
            v_stride_h_rel = tl.cast(v_stride_h, tl.int32)
            v_stride_w_rel = tl.cast(v_stride_w, tl.int32)
            w_rel = tl.cast(W, tl.int32)
        else:
            q_off = (
                q_dt.to(tl.int64) * q_stride_t
                + q_dh.to(tl.int64) * q_stride_h
                + q_dw.to(tl.int64) * q_stride_w
            )
            k_stride_h_rel = tl.cast(k_stride_h, tl.int64)
            k_stride_w_rel = tl.cast(k_stride_w, tl.int64)
            v_stride_h_rel = tl.cast(v_stride_h, tl.int64)
            v_stride_w_rel = tl.cast(v_stride_w, tl.int64)
            w_rel = tl.cast(W, tl.int64)

        Q_tile = tl.load(
            Q_base_ptr + q_off[:, None] + hd_offs[None, :],
            mask=q_mask[:, None],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.bfloat16)

        m_i = tl.full((BLOCK_Q,), -3e38, dtype=tl.float32)
        l_i = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_Q, HD), dtype=tl.float32)

        T_UNION: tl.constexpr = BT + KT - 1
        H_UNION: tl.constexpr = BH + KH - 1
        W_UNION: tl.constexpr = BW + KW - 1
        HW_UNION: tl.constexpr = H_UNION * W_UNION
        N_HW_ITERS: tl.constexpr = (HW_UNION + BLOCK_KV - 1) // BLOCK_KV
        STEP_DH: tl.constexpr = BLOCK_KV // W_UNION
        STEP_DW: tl.constexpr = BLOCK_KV % W_UNION

        h_bound = tl.minimum(h_lim, H_UNION)

        for dt in range(T_UNION):
            if dt < t_lim:
                K_t_ptr = K_base_ptr + dt * k_stride_t
                V_t_ptr = V_base_ptr + dt * v_stride_t
                if BT > 1:
                    valid_t = ((dt - q_t_rws).to(tl.uint32) < KT) & q_mask
                else:
                    valid_t = q_mask
                q_w_rws_t = tl.where(valid_t, q_w_rws, 1048576)

                if NO_DIVMOD_2D:
                    kv_dw = kv_offs % W_UNION
                    kv_dh = kv_offs // W_UNION

                for it in range(N_HW_ITERS):
                    if not NO_DIVMOD_2D:
                        kv_lin = it * BLOCK_KV + kv_offs
                        kv_dw = kv_lin % W_UNION
                        kv_dh = kv_lin // W_UNION

                    kv_ok = (kv_dh < h_bound) & (kv_dw < w_lim)
                    if LINEAR_KV_HW:
                        kv_linear_off = kv_dh * w_rel + kv_dw
                        k_off = kv_linear_off * k_stride_w_rel
                    else:
                        k_off = kv_dh * k_stride_h_rel + kv_dw * k_stride_w_rel

                    K_tile = tl.load(
                        K_t_ptr + k_off[:, None] + hd_offs[None, :],
                        mask=kv_ok[:, None],
                        other=0.0,
                    ).to(tl.bfloat16)

                    scores = (
                        tl.dot(Q_tile, tl.trans(K_tile), out_dtype=tl.float32)
                        * 1.4426950408889634
                    )

                    # Load V after Q@K^T so K_tile VGPRs can be reused while V load
                    # latency overlaps the masking and online-softmax instructions.
                    if LINEAR_KV_HW:
                        v_off = kv_linear_off * v_stride_w_rel
                    else:
                        v_off = kv_dh * v_stride_h_rel + kv_dw * v_stride_w_rel
                    V_tile = tl.load(
                        V_t_ptr + v_off[:, None] + hd_offs[None, :],
                        mask=kv_ok[:, None],
                        other=0.0,
                    ).to(tl.bfloat16)

                    kv_dw_masked = tl.where(kv_ok, kv_dw, 2097152)
                    valid = (kv_dw_masked[None, :] - q_w_rws_t[:, None]).to(
                        tl.uint32
                    ) < KW
                    if BH > 1:
                        valid = valid & (
                            (kv_dh[None, :] - q_h_rws[:, None]).to(tl.uint32) < KH
                        )
                    scores = tl.where(valid, scores, float("-inf"))

                    m_new = tl.maximum(m_i, tl.max(scores, axis=1))
                    exp_s = tl.exp2(scores - m_new[:, None])
                    exp_diff = tl.exp2(m_i - m_new)
                    l_i = l_i * exp_diff + tl.sum(exp_s, axis=1)
                    acc = acc * exp_diff[:, None] + tl.dot(
                        exp_s.to(tl.bfloat16), V_tile, out_dtype=tl.float32
                    )
                    m_i = m_new

                    if NO_DIVMOD_2D:
                        kv_dw = kv_dw + STEP_DW
                        wrap_w = kv_dw >= W_UNION
                        kv_dw = tl.where(wrap_w, kv_dw - W_UNION, kv_dw)
                        kv_dh = kv_dh + STEP_DH + wrap_w.to(tl.int32)

        safe_l = tl.where(l_i > 0, l_i, 1.0)
        acc = acc / safe_l[:, None]

        # Recompute contiguous output offsets at epilogue so no output strides stay live.
        w_i64 = tl.cast(W, tl.int64)
        hw_i64 = tl.cast(H, tl.int64) * w_i64
        o_stride_seq = tl.cast(NH, tl.int64) * HD
        o_base = b_idx * (tl.cast(T, tl.int64) * hw_i64 * o_stride_seq) + nh_idx * HD
        o_seq = (
            (t_bid * BT + q_dt) * hw_i64
            + (h_bid * BH + q_dh) * w_i64
            + (w_bid * BW + q_dw)
        )
        tl.store(
            Out_ptr + o_base + o_seq[:, None] * o_stride_seq + hd_offs[None, :],
            acc.to(tl.bfloat16),
            mask=q_mask[:, None],
            eviction_policy="evict_first",
        )
    else:
        pid_q = tl.program_id(0)
        pid_bnh = tl.program_id(1)

        w_blocks = (W + BW - 1) // BW
        row_idx = pid_q // w_blocks
        w_bid = pid_q % w_blocks

        prog_t = row_idx // H
        prog_h = row_idx % H

        q_offs = tl.arange(0, BW)
        q_w = w_bid * BW + q_offs
        q_mask = q_w < W

        q_w_ws = tl.minimum(tl.maximum(q_w - KW // 2, 0), W - KW)
        t_ws = tl.minimum(tl.maximum(prog_t - KT // 2, 0), T - KT)
        h_ws = tl.minimum(tl.maximum(prog_h - KH // 2, 0), H - KH)
        w_lo = tl.min(tl.where(q_mask, q_w_ws, W))

        b_idx = (pid_bnh // NH).to(tl.int64)
        nh_idx = (pid_bnh % NH).to(tl.int64)
        q_row_base = (
            b_idx * q_stride_b
            + nh_idx * q_stride_nh
            + prog_t.to(tl.int64) * q_stride_t
            + prog_h.to(tl.int64) * q_stride_h
        )
        k_base = b_idx * k_stride_b + nh_idx * k_stride_nh
        v_base = b_idx * v_stride_b + nh_idx * v_stride_nh

        kv_w = w_lo + kv_offs
        kv_ok = kv_w < W
        kv_w_i64 = kv_w.to(tl.int64)

        Q_tile = tl.load(
            Q_ptr
            + q_row_base
            + q_w.to(tl.int64)[:, None] * q_stride_w
            + hd_offs[None, :],
            mask=q_mask[:, None],
            other=0.0,
        ).to(tl.bfloat16)

        m_i = tl.full((BW,), -3e38, dtype=tl.float32)
        l_i = tl.zeros((BW,), dtype=tl.float32)
        acc = tl.zeros((BW, HD), dtype=tl.float32)

        for kv_idx in range(KT * KH):
            dt = kv_idx // KH
            dh = kv_idx % KH
            t_kv = (t_ws + dt).to(tl.int64)
            h_kv = (h_ws + dh).to(tl.int64)

            k_row_base = k_base + t_kv * k_stride_t + h_kv * k_stride_h
            v_row_base = v_base + t_kv * v_stride_t + h_kv * v_stride_h

            K_T = tl.load(
                K_ptr + k_row_base + kv_w_i64[None, :] * k_stride_w + hd_offs[:, None],
                mask=kv_ok[None, :],
                other=0.0,
            ).to(tl.bfloat16)

            V_tile = tl.load(
                V_ptr + v_row_base + kv_w_i64[:, None] * v_stride_w + hd_offs[None, :],
                mask=kv_ok[:, None],
                other=0.0,
            ).to(tl.bfloat16)

            scores = tl.dot(Q_tile, K_T, out_dtype=tl.float32) * 1.4426950408889634

            valid_w = (kv_w[None, :] >= q_w_ws[:, None]) & (
                kv_w[None, :] < q_w_ws[:, None] + KW
            )
            scores = tl.where(
                valid_w & kv_ok[None, :] & q_mask[:, None], scores, float("-inf")
            )

            m_new = tl.maximum(m_i, tl.max(scores, axis=1))
            exp_s = tl.exp2(scores - m_new[:, None])
            exp_diff = tl.exp2(m_i - m_new)
            l_i = l_i * exp_diff + tl.sum(exp_s, axis=1)
            acc = acc * exp_diff[:, None] + tl.dot(
                exp_s.to(tl.bfloat16), V_tile, out_dtype=tl.float32
            )
            m_i = m_new

        safe_l = tl.where(l_i > 0, l_i, 1.0)
        acc = acc / safe_l[:, None]

        w_i64 = tl.cast(W, tl.int64)
        hw_i64 = tl.cast(H, tl.int64) * w_i64
        o_stride_seq = tl.cast(NH, tl.int64) * HD
        o_base = b_idx * (tl.cast(T, tl.int64) * hw_i64 * o_stride_seq) + nh_idx * HD
        o_seq = (
            prog_t.to(tl.int64) * hw_i64
            + prog_h.to(tl.int64) * w_i64
            + q_w.to(tl.int64)
        )
        tl.store(
            Out_ptr + o_base + o_seq[:, None] * o_stride_seq + hd_offs[None, :],
            acc.to(tl.bfloat16),
            mask=q_mask[:, None],
        )
