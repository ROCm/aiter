# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import os

import torch
import triton

from aiter.ops.triton._triton_kernels.attention.mha_v4 import _mha_v4_bf16_fwd
from aiter.ops.triton.attention.sol_tilt import _TILT_LOGIT_UNIT
from aiter.ops.triton.attention.utils import SOL_ATTN_FP8_VAR_DIVISOR
from aiter.ops.triton.utils.config_utils import load_config_json, resolve_config_dir
from aiter.ops.triton.utils.types import get_fp8_e4m3_dtype


def _launch_bf16(
    q,
    k,
    v,
    out,
    lse,
    softmax_scale,
    *,
    qk_scales=None,
    v_scale=None,
    seqlens_k=None,
    cu_seqlens=None,
    max_seqlen=None,
    causal_block=0,
    kv_splits=1,
    lut=None,
    q_tile=0,
    kv_tile=64,
    order=None,
    pooled=None,
    tilt_shift=None,
    range_cols=0,
    mean_k_var=None,
):
    """Launch gfx1201 BF16 MHA v4 for dense or block-sparse BSHD or packed THD."""
    batch, m, hq, d = q.shape
    n, hk = k.shape[1:3]
    thd = cu_seqlens is not None
    if causal_block < 0 or (thd and causal_block > 1):
        raise ValueError(
            "Invalid causal block size. THD accepts only a per-token mask."
        )
    causal_block = min(causal_block, n)
    if not q.is_cuda or any(t.device != q.device for t in (k, v, out)):
        raise ValueError("MHA v4 requires tensors on the same GPU")
    if kv_splits < 1 or (kv_splits > 1 and (lut is not None or lse is None)):
        raise ValueError("KV splits require dense attention and partial LSE")
    output_dtype = torch.float32 if kv_splits > 1 else torch.bfloat16
    if out.dtype != output_dtype or not out.is_contiguous():
        raise ValueError("Expected contiguous BF16 output or FP32 split partials")
    fp8_v = v_scale is not None
    scaled_qk = qk_scales is not None
    qk_dtype = q.dtype if scaled_qk else torch.bfloat16
    if scaled_qk and qk_dtype not in (torch.int8, torch.float8_e4m3fn):
        raise ValueError("Expected INT8 or E4M3 Q/K with per-tensor scales")
    if any(t.dtype != qk_dtype or not t.is_contiguous() for t in (q, k)):
        raise ValueError("Expected contiguous Q and K matching the selected format")
    if scaled_qk and not fp8_v:
        raise ValueError("gfx1201 quantized Q/K require FP8 V")
    if fp8_v and (d != 128 or thd):
        raise ValueError("gfx1201 FP8 V requires BSHD with D=128")
    if not v.is_contiguous() or v.dtype != (
        get_fp8_e4m3_dtype() if fp8_v else torch.bfloat16
    ):
        raise ValueError("Expected contiguous V matching the selected format")
    if d not in (128, 256) or min(batch, m, n, hq, hk) <= 0:
        raise ValueError("gfx1201 MHA v4 requires nonempty tensors with D=128 or D=256")
    if d == 256 and lut is not None:
        raise ValueError("gfx1201 MHA v4 head dimension 256 is dense-only")
    if (
        k.shape != (batch, n, hk, d)
        or k.shape != v.shape
        or hq % hk
        or out.shape != (batch * kv_splits, m, hq, d)
    ):
        raise ValueError("Incompatible MHA v4 shapes")
    if lse is not None and (
        lse.shape != (batch * kv_splits, hq, m)
        or lse.device != q.device
        or lse.dtype != torch.float32
        or not lse.is_contiguous()
    ):
        raise ValueError(
            "Expected contiguous FP32 LSE with shape [batch, heads, query]"
        )
    # Opt in per mode because their approximation errors differ.
    if pooled is not None:
        fused_flag = "AITER_MHA_V4_SOL_FUSED_SOFTMAX"
    elif lut is not None:
        fused_flag = "AITER_MHA_V4_SPARSE_FUSED_SOFTMAX"
    else:
        fused_flag = "AITER_MHA_V4_FUSED_SOFTMAX"
    fused_softmax = (
        fp8_v
        and tilt_shift is None
        and not range_cols
        and kv_splits == 1
        and seqlens_k is None
        and not causal_block
        and not thd
        and os.getenv(fused_flag) == "1"
    )
    # Amortize one BF16 rounding of Q over long self-attention rows.
    # Custom scales keep the original Q for rollback and LSE accuracy.
    prescale_q = (
        fused_softmax
        and lut is None
        and not scaled_qk
        and m == n
        and n >= 4096
        and softmax_scale == d**-0.5
    )
    if fused_softmax and q_tile == 64 and hk % 32 == 0:
        # Long 64x64 masks can be slower than the online reduction on gfx1201.
        fused_softmax = n < (24576 if scaled_qk else 12288)
    with torch.cuda.device(q.device):
        folder = resolve_config_dir("attention", "MHA_V4", arch="gfx1201")
        table = load_config_json(f"{folder}/DEFAULT.json")
        config = table["fwd"]
        # Extra query tiles help fill the GPU just above the 1K boundary.
        narrow = (
            m == n
            and batch * hq == table["narrow_batch_heads"]
            and table["narrow_min"] <= n <= table["narrow_max"]
        )
        # Keep the K/V tile small when the head width doubles.
        if fused_softmax:
            config = table["fused_fp8"]
        elif d == 256:
            config = table["short"]
            # Split small dense grids into more workgroups to fill the GPU.
            if (
                m == n
                and not thd
                and not causal_block
                and kv_splits == 1
                and seqlens_k is None
                and n % config["BLOCK_M"] == 0
                and table["dense_d256_min"] <= n <= table["dense_d256_max"]
                and batch * hq * m <= table["dense_d256_max_rows"]
            ):
                config = table["dense_d256_small"]
        elif n % config["BLOCK_N"] or narrow:
            config = table["narrow"]
        elif n <= table["short_max"]:
            config = table["short"]
        if lut is not None:
            config = table["sparse"]
            # Keep logical mask tiles fixed. Shorter KV steps benefit BF16
            # at moderate lengths. Long 256x128 masks favor more query rows
            # per workgroup only when there is no pooled pass.
            if (
                not fp8_v
                and m == n
                and hq == hk
                and not range_cols
                and tilt_shift is None
                and mean_k_var is None
            ):
                plain_wide = kv_tile == 128 and pooled is None
                # The extra pooled pass favors smaller KV steps on short rows.
                if (
                    pooled is not None
                    and q_tile == 64
                    and n % kv_tile == 0
                    and table["sol_short_min"] <= n <= table["sol_short_max"]
                ):
                    config = table["sparse_bf16"]
                elif (
                    plain_wide
                    and table["sparse_long_min"] <= n <= table["sparse_long_max"]
                ):
                    config = table["sparse_long"]
                elif (
                    (q_tile == 64 or kv_tile == 128)
                    and table["sparse_bf16_min"] <= n <= table["sparse_bf16_max"]
                    and (not plain_wide or n >= table["sparse_wide_min"])
                ):
                    config = table["sparse_bf16"]
        indices, starts, counts = lut if lut is not None else (None, None, None)
        tiles = triton.cdiv(m, config["BLOCK_M"])
        if thd:
            tiles = (cu_seqlens.numel() - 1) * triton.cdiv(
                max_seqlen, config["BLOCK_M"]
            )
            if tiles >= 2**31:
                raise ValueError("THD grid exceeds the gfx1201 launch limit")
        if order is not None:
            tiles = triton.cdiv(m, q_tile) * (q_tile // config["BLOCK_M"])
        grid = (tiles, batch * hq, kv_splits)
        _mha_v4_bf16_fwd[grid](
            q,
            k,
            v,
            v_scale,
            *(qk_scales if scaled_qk else (None, None)),
            out,
            lse,
            cu_seqlens if thd else seqlens_k,
            order,
            indices,
            starts,
            counts,
            *(pooled if pooled is not None else (None, None, None)),
            mean_k_var,
            tilt_shift,
            pooled[0].shape[0] - 1 if tilt_shift is not None else 0,
            pooled[0].stride(0) if tilt_shift is not None else 0,
            indices.numel() if indices is not None else 0,
            m,
            max_seqlen if thd else n,
            hq,
            hq // hk,
            softmax_scale,
            SORTED=order is not None,
            JENSEN=mean_k_var is not None,
            SOL=pooled is not None,
            TILT_UNIT=_TILT_LOGIT_UNIT,
            RANGE_COLS=range_cols,
            D=d,
            FP8_V=fp8_v,
            FUSED_SOFTMAX=fused_softmax,
            PRESCALE_Q=prescale_q,
            SCALED_QK=scaled_qk,
            VAR_DIVISOR=(
                SOL_ATTN_FP8_VAR_DIVISOR
                if scaled_qk and mean_k_var is not None
                else 1.0
            ),
            Q_TILE=q_tile,
            KV_TILE=kv_tile if lut is not None else config["BLOCK_N"],
            THD=thd,
            CAUSAL_BLOCK=causal_block,
            SPLITS=kv_splits,
            FULL_N=kv_splits == 1
            and not thd
            and seqlens_k is None
            and n % (kv_tile if lut is not None else config["BLOCK_N"]) == 0,
            WIDE=thd or kv_splits > 1 or max(q.numel(), k.numel()) >= 2**31,
            WRITE_LSE=lse is not None,
            HAS_LENGTHS=seqlens_k is not None,
            **config,
        )
