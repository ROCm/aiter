# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Complete PS nopost mHC with the main ASM29 call and workspace contract."""

from functools import cache

import torch
from torch import Tensor

from .kernels.tensor_shim import _run_compiled, current_stream_arg, ptr_arg

PS_ROWS = frozenset(
    (768, 896, 1024, 1408, 1536, 1920, 2048, 2176, 2304, 2688, 2944, 3072)
)


def supports_mhc_pre_ps_nopost_api(*, rows, tile_tokens, partial_words):
    return tile_tokens == 64 and rows in PS_ROWS and partial_words >= 16 * rows * 33


@cache
def _launcher(device, clusters):
    from .kernels.mhc_ps_nopost_api import build_mhc_ps_nopost_api

    return build_mhc_ps_nopost_api(device, max_clusters=clusters)


def _check(tensor, ref, dtype, size, name):
    if (
        tensor is None
        or tensor.device != ref.device
        or tensor.dtype != dtype
        or not tensor.is_contiguous()
        or tensor.numel() < size
        or tensor.data_ptr() % 16
    ):
        raise ValueError(f"{name} must have the main dtype, layout, size and device")


def main_asm_packed_launch(
    residual_out: Tensor,
    post_out: Tensor,
    comb_out: Tensor,
    layer_input: Tensor,
    quant_out: Tensor | None,
    quant_scale: Tensor | None,
    next_pre: Tensor,
    residual: Tensor,
    fn_packed: Tensor,
    hc_scale: Tensor,
    hc_base: Tensor,
    pre_mix: Tensor | None,
    sublayer_out: Tensor | None,
    post_mix: Tensor | None,
    comb_mix: Tensor | None,
    norm_weight: Tensor,
    partials: Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult: float,
    norm_eps: float,
    sinkhorn_repeat: int,
    tile_tokens: int,
    mxfp8: bool,
    scale_row_major: bool,
    has_post: bool,
    identity_pre: bool,
    cs: int,
) -> None:
    """Same complete lower call as main; all 29 GPU arguments stay explicit."""
    rows, hc, hidden = residual.shape
    if (
        hc != 4
        or hidden != 5120
        or sinkhorn_repeat != 20
        or cs != 2
        or not mxfp8
        or not scale_row_major
        or has_post
        or identity_pre
        or not supports_mhc_pre_ps_nopost_api(
            rows=rows, tile_tokens=tile_tokens, partial_words=partials.numel()
        )
    ):
        raise ValueError("Unsupported PS nopost specialization")
    if residual_out is not residual or pre_mix is None:
        raise ValueError("Nopost preserves the original residual and needs pre_mix")
    _check(residual, residual, torch.bfloat16, rows * 4 * hidden, "residual")
    _check(fn_packed, residual, torch.int32, 491520, "fn_packed")
    _check(pre_mix, residual, torch.float32, rows * 4, "pre_mix")
    _check(hc_scale, residual, torch.float32, 3, "hc_scale")
    _check(hc_base, residual, torch.float32, 24, "hc_base")
    _check(norm_weight, residual, torch.bfloat16, hidden, "norm_weight")
    _check(post_out, residual, torch.float32, rows * 4, "post_out")
    _check(comb_out, residual, torch.float32, rows * 16, "comb_out")
    _check(next_pre, residual, torch.float32, rows * 4, "next_pre")
    _check(layer_input, residual, torch.bfloat16, rows * hidden, "layer_input")
    _check(quant_out, residual, torch.float8_e4m3fn, rows * hidden, "quant_out")
    _check(quant_scale, residual, torch.uint8, rows * hidden // 32, "quant_scale")
    _check(partials, residual, torch.float32, 16 * rows * 33, "partials")
    from .kernels.mhc_ps_nopost_api import MAIN_FIELDS

    pointers = {
        "residual": residual,
        "sublayer": residual,
        "post_mix": hc_base,
        "comb_mix": hc_base,
        "pre_mix": pre_mix,
        "fn_packed": fn_packed,
        "residual_out": residual_out,
        "post_out": post_out,
        "comb_out": comb_out,
        "layer_input": layer_input,
        "next_pre": next_pre,
        "hc_scale": hc_scale,
        "hc_base": hc_base,
        "norm_weight": norm_weight,
        "partials": partials,
        "counters": hc_base,
        "quant_out": quant_out,
        "quant_scale": quant_scale,
    }
    scalars = {
        "tokens": rows,
        "split_arg": 16,
        "hidden_arg": hidden,
        "rms_eps": float(rms_eps),
        "pre_eps": float(hc_pre_eps),
        "sinkhorn_eps": float(hc_sinkhorn_eps),
        "post_mult": float(hc_post_mult),
        "norm_eps": float(norm_eps),
        "sinkhorn_repeat": sinkhorn_repeat,
        "tail_token0": rows,
        "scale_row_major": 1,
    }
    arguments = [
        ptr_arg(pointers[name]) if name in pointers else scalars[name]
        for name in MAIN_FIELDS
    ]
    clusters = min(16, (rows + 63) // 64)
    _run_compiled(
        _launcher(residual.device.index, clusters),
        *arguments,
        current_stream_arg(residual.device),
    )
