# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Launch BF16 MHA v4 on gfx1201 with optional block-sparse indices."""

import os
from functools import lru_cache

import torch

from aiter.ops.triton.attention.sol_tilt import _TILT_LOGIT_UNIT
from aiter.ops.triton.attention.utils import SOL_ATTN_FP8_VAR_DIVISOR

from .kernels.mha_v4_gfx1201 import build_mha_v4
from .kernels.tensor_shim import _run_compiled, ptr_arg


@lru_cache(maxsize=64)
def _get_kernel(
    device,
    heads,
    kv_heads,
    head_dim,
    tile,
    scale,
    tail,
    q_tile,
    kv_tile,
    write_lse,
    buffer_v,
    heads_per_group,
    sol,
    has_lengths,
    ordered,
    jensen,
    thd,
    causal_block,
    kv_splits,
    fp8_v,
    int8_qk,
    fp8_qk,
    range_cols,
    tilt,
    fused_softmax,
    prescale_q,
):
    # Keep compiled handles local to the device that compiled them.
    return build_mha_v4(
        heads,
        kv_heads,
        head_dim,
        *tile,
        scale,
        tail,
        q_tile,
        kv_tile,
        write_lse,
        buffer_v,
        heads_per_group,
        sol,
        has_lengths,
        ordered,
        jensen,
        thd,
        causal_block,
        kv_splits,
        fp8_v,
        int8_qk,
        fp8_qk,
        SOL_ATTN_FP8_VAR_DIVISOR,
        range_cols,
        tilt,
        _TILT_LOGIT_UNIT,
        fused_softmax,
        prescale_q,
    )


def _tile(batch_heads, m, n, q_tile, kv_tile, head_dim):
    """Query rows, KV columns, LDS load width and waves per EU."""
    if q_tile:
        # Two workgroups share each 256-row LUT entry for 128-key columns.
        return (128 if kv_tile == 128 else q_tile), 64, 16, 2
    # A 64-key tile with two padded 256-wide LDS regions exceeds 64 KiB.
    if head_dim == 256:
        return 128, 32, 16, 1
    if m == n and batch_heads == 8:
        if n <= 512:
            return 64, 32, 16, 4
        if n <= 1024:
            return (192 if n <= 768 else 256), 32, 16, 4
        # Use smaller blocks for aligned keys that fit in twelve 96-row tiles.
        if n <= 1152 and n % 64 == 0:
            return 96, 32, 8, 2
        if n <= 1232 or (n > 4096 and n % 64):
            return 176, 64, 8, 2
        if n <= 1536:
            return 128, 64, 16, 2
    if n >= 1792 and n % 64 == 0:
        return 256, 64, 16, 2
    return 128, 32, 16, 1


def _launch_mha_v4_bf16(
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
    tilt_shift=None,
    range_cols=0,
    mean_k_var=None,
    pooled=None
):
    """Dense or block-sparse gfx1201 MHA v4 with optional LSE."""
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
        torch.float8_e4m3fn if fp8_v else torch.bfloat16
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
    if (lut is None) != (q_tile == 0) or (
        q_tile and (q_tile, kv_tile) not in ((64, 64), (256, 64), (256, 128))
    ):
        raise ValueError("Unexpected sparse MHA v4 tile or missing LUT")
    # Select compute tiles independently of the caller's sparse mask.
    # Keep the previous tiles for unmeasured formats and Sol extensions.
    short_sparse = (
        q_tile == 64
        and 128 <= n <= 2048
        and n % kv_tile == 0
        and 8 <= hq <= 24
        and (pooled is not None or lse is not None)
    )
    regular_sparse = (
        q_tile
        and m == n
        and hq == hk
        and not range_cols
        and tilt_shift is None
        and mean_k_var is None
    )
    tuned_sparse = regular_sparse and (
        short_sparse
        or (not fp8_v and 1536 <= n <= 75600)
        or (q_tile == 64 and 4096 <= n <= 8192)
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
        # The 256-row tile for aligned keys regresses with prescaling.
        and n % 64 != 0
        and n >= 6144
        and softmax_scale == d**-0.5
    )
    # The pooled pass increases register pressure. With many heads,
    # smaller workgroups can reuse LDS for both K and V.
    if fused_softmax and lut is not None:
        # A workgroup must not span two logical mask rows.
        width = (
            32
            if mean_k_var is not None
            or (q_tile == 64 and (not scaled_qk or n >= 24576))
            else 64
        )
        tile = (min(q_tile, 128 if n % 64 else 256), width, 16, 2)
    elif fused_softmax:
        tile = (128 if n % 64 else 256, 64, 16, 2)
    elif (
        d == 256
        and m == n
        and 512 <= n <= 2048
        and n % 128 == 0
        and not thd
        and not causal_block
        and kv_splits == 1
        and seqlens_k is None
    ):
        tile = (128, 32, 8, 2)
    elif tuned_sparse and q_tile == 64:
        tile = (64, 32, 16, 2)
    elif tuned_sparse and kv_tile == 128:
        if n > 32768 or (pooled is not None and hq >= 32):
            tile = (64, 32, 16, 2)
        else:
            tile = (128, 32, 16, 1)
    elif pooled is not None and hq >= 32:
        tile = (64, 64, 16, 2)
    else:
        tile = _tile(batch * hq, m, n, q_tile, kv_tile, d)
    rows = max_seqlen if thd else m
    batch = cu_seqlens.numel() - 1 if thd else batch
    groups = (rows + tile[0] - 1) // tile[0]
    if order is not None:
        groups = ((m + q_tile - 1) // q_tile) * (q_tile // tile[0])
    if max(m, n, batch * hq * groups * kv_splits) >= 2**31:
        raise ValueError("MHA v4 dimensions exceed the gfx1201 launch limits")
    with torch.cuda.device(q.device):
        # Fully contiguous slices can still have a misaligned storage offset.
        q, k, v = (t if t.data_ptr() % 16 == 0 else t.clone() for t in (q, k, v))
        dst = out if out.data_ptr() % 16 == 0 else torch.empty_like(out)
        # Preserve the caller's work order and the GQA layout.
        long_sparse = (
            regular_sparse
            and q_tile == 64
            and 12288 <= n <= 24576
            and order is None
            and seqlens_k is None
        )
        grouped_sparse = (
            long_sparse
            and pooled is None
            and 48 <= hq <= 64
            and hq % 4 == 0
            # On full tiles only the wider, 16-head-aligned strides
            # consistently benefit from interleaving.
            and (n % kv_tile != 0 or hq % 16 == 0)
        )
        # Each descriptor covers one batch. Allow room for a partial last
        # tile and the dense path's lookahead in the 32-bit byte offsets.
        buffer_v = (
            not fp8_v
            and (lut is None or grouped_sparse)
            and (n + 2 * tile[1]) * hk * d * 2 < 2**32
        )
        # FP8 V uses regular loads. Interleave heads independently of
        # buffer loads so the compute tile and reduction order stay intact.
        heads_per_group = 1
        if buffer_v and lut is not None:
            heads_per_group = 8 if hq == 64 else 4
        elif fp8_v and long_sparse and hq in (32, 64):
            heads_per_group = 8
        exe = _get_kernel(
            q.device.index,
            hq,
            hk,
            d,
            tile,
            softmax_scale,
            n % (kv_tile if lut is not None else tile[1]) != 0,
            q_tile,
            kv_tile if lut is not None else tile[1],
            lse is not None,
            buffer_v,
            heads_per_group,
            pooled is not None,
            seqlens_k is not None,
            order is not None,
            mean_k_var is not None,
            thd,
            causal_block,
            kv_splits,
            fp8_v,
            scaled_qk and q.dtype == torch.int8,
            scaled_qk and q.dtype == torch.float8_e4m3fn,
            range_cols,
            tilt_shift is not None,
            fused_softmax,
            prescale_q,
        )
        # A zero-capacity LUT has no columns and never dereferences indices.
        dummy = dst
        indices, starts, counts = lut if lut is not None else (dummy, dummy, dummy)
        mean_k, mean_v, bitmap = pooled if pooled is not None else (dummy, dummy, dummy)
        if pooled is not None:
            mean_k, mean_v = (
                x if x.data_ptr() % 16 == 0 else x.clone() for x in (mean_k, mean_v)
            )
        if mean_k_var is not None and mean_k_var.data_ptr() % 16:
            mean_k_var = mean_k_var.clone()
        lengths = cu_seqlens if thd else seqlens_k
        _run_compiled(
            exe,
            ptr_arg(q),
            ptr_arg(k),
            ptr_arg(v),
            ptr_arg(v_scale if fp8_v else dummy),
            ptr_arg(qk_scales[0] if scaled_qk else dummy),
            ptr_arg(qk_scales[1] if scaled_qk else dummy),
            ptr_arg(dst),
            ptr_arg(lse if lse is not None else dummy),
            ptr_arg(indices if indices.numel() else dummy),
            ptr_arg(lengths if lengths is not None else dummy),
            ptr_arg(order if order is not None else dummy),
            ptr_arg(starts),
            ptr_arg(counts),
            ptr_arg(mean_k),
            ptr_arg(mean_v),
            ptr_arg(bitmap),
            ptr_arg(mean_k_var if mean_k_var is not None else dummy),
            ptr_arg(tilt_shift if tilt_shift is not None else dummy),
            mean_k.shape[0] - 1 if tilt_shift is not None else 0,
            mean_k.stride(0) if tilt_shift is not None else 0,
            indices.numel() if lut is not None else 0,
            batch,
            m,
            max_seqlen if thd else n,
            torch.cuda.current_stream(q.device),
        )
        if dst is not out:
            out.copy_(dst)
