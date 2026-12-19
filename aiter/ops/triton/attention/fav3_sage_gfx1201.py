# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Eager gfx1201 Sage integration for both public Triton entry points."""

import importlib.util
import os

import torch

from aiter.ops.triton.utils._triton import arch_info


def _prefer_flydsl(q, k, v, layout, scales, policy, block_m, block_n):
    # Use metadata only so views and their contiguous copies agree.
    if layout != "bshd" or q.shape[1] != k.shape[1]:
        return False
    seq, heads, dim = q.shape[1:]
    if heads < policy["min_heads"] or seq > policy["max_seq"]:
        return False
    if scales is None:
        if any(t.dtype != torch.bfloat16 for t in (q, k, v)):
            return False
        tile = policy["wrapper"]
        return (
            block_m == tile["BLOCK_M"]
            and block_n == tile["BLOCK_N"]
            and seq >= tile["min_seq"][str(dim)]
        )
    # Prequantized Q/K fix the scale groups. Include the V transpose cost.
    for tile in policy["prequantized"]:
        if (block_m, block_n) == (tile["BLOCK_M"], tile["BLOCK_N"]):
            lower = tile["min_seq"].get(str(dim))
            return lower is not None and seq >= lower and seq % tile["alignment"] == 0
    return False


def _supported(q, k, v, layout, causal, block_m, block_n):
    if layout not in ("bshd", "bhsd") or k.shape != v.shape:
        return False
    if q.shape[0] != k.shape[0] or min(*q.shape, *k.shape) <= 0:
        return False
    seq, heads = (1, 2) if layout == "bshd" else (2, 1)
    dim = q.shape[-1]
    if (
        dim not in (64, 96, 128)
        or dim != k.shape[-1]
        or q.shape[heads] % k.shape[heads]
    ):
        return False
    if causal and q.shape[seq] != k.shape[seq]:
        return False
    # The default two row groups per wave use block_m threads.
    if block_m > 1024 or any(n < 32 or n & (n - 1) for n in (block_m, block_n)):
        return False

    from aiter.jit.utils.chip_info import get_lds_capacity_bytes
    from aiter.ops.flydsl.fmha_utils import GFX1201_BUFFER_MAX_BYTES
    from aiter.ops.flydsl.sage_attn_gfx1201 import get_sage_attn_lds_bytes

    # BF16 output and padded FP8 V bound the other descriptor sizes.
    padded = (k.shape[seq] + block_n - 1) // block_n * block_n
    v_bytes = k.shape[0] * k.shape[heads] * dim * padded
    if max(2 * q.numel(), v_bytes) >= GFX1201_BUFFER_MAX_BYTES:
        return False
    return get_sage_attn_lds_bytes(dim, block_n) <= get_lds_capacity_bytes("gfx1201")


def try_flydsl_sage(
    q,
    k,
    v,
    *,
    layout,
    causal,
    return_lse,
    v_dtype,
    config,
    scales=None,
    sm_scale=None,
    smooth_k=True,
):
    """Return None to run Triton. Force only the performance choice with 1."""
    if torch.compiler.is_compiling() or arch_info.get_arch() != "gfx1201":
        return None
    mode = os.environ.get("AITER_SAGE_GFX1201_FLYDSL", "auto")
    if mode == "0" or v_dtype != torch.float8_e4m3fn:
        return None
    if scales is None:
        if q.shape[-1] not in (64, 128):
            return None
    elif any(t is None or t.dtype != torch.float32 for t in scales):
        return None
    if importlib.util.find_spec("flydsl") is None:
        return None

    from aiter.ops.triton.quant.sage_quant_gfx1201 import get_sage_quant_gfx1201_config

    policy = get_sage_quant_gfx1201_config()["flydsl"]
    # Only the high-precision wrapper can choose its own scale groups.
    if config is None:
        config = policy["wrapper"]
    block_m, block_n = config["BLOCK_M"], config["BLOCK_N"]
    if mode != "1" and not _prefer_flydsl(
        q, k, v, layout, scales, policy, block_m, block_n
    ):
        return None
    if not _supported(q, k, v, layout, causal, block_m, block_n):
        return None

    from aiter.ops.flydsl.sage_attn_gfx1201 import (
        flydsl_sage_attn_gfx1201,
        sage_v_transposed,
    )

    correction = None
    if scales is None:
        from aiter.ops.triton.quant.sage_quant_gfx1201 import sage_quant_gfx1201

        quant = sage_quant_gfx1201(
            q,
            k,
            v,
            BLKQ=block_m,
            BLKK=block_n,
            sm_scale=sm_scale,
            layout=layout,
            smooth_k=smooth_k,
            v_dtype=v_dtype,
            return_lse=return_lse,
        )
        q, qs, k, ks, v_t, vs = quant[:6]
        if return_lse:
            correction = quant[6]
    else:
        qs, ks, vs = (t.contiguous() for t in scales)
        v_t = sage_v_transposed(v, block_n, layout)

    result = flydsl_sage_attn_gfx1201(
        q.contiguous(),
        qs,
        k.contiguous(),
        ks,
        v_t,
        vs,
        causal=causal,
        block_m=block_m,
        block_n=block_n,
        waves_per_eu=int(config.get("waves_per_eu", policy["waves_per_eu"])),
        v_transposed=True,
        layout=layout,
        return_lse=return_lse,
    )
    if correction is not None:
        # Restore the row shift from centering K.
        out, lse = result
        return out, lse + correction
    return result
