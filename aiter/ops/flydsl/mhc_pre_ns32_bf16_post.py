# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Complete BF16/post NS32 replacement with the native ASM29 lower interface.

The public main caller owns validation, output allocation and scratch lifetime.
This wrapper preserves its argument order, active inputs, dummy pointers and
scalar values. The kernel uses the ordinary FlyDSL compiler and runtime path.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor


def supports_mhc_pre_ns32_bf16_post(
    residual, pre_mix, sinkhorn_repeat, has_post, identity_pre, mxfp8,
    res_preshuffle, scale_row_major,
):
    import torch

    if type(residual).__name__ == "FakeTensor" or pre_mix is None:
        return False
    return (
        residual.ndim == 3
        and tuple(residual.shape[1:]) == (4, 5120)
        and residual.shape[0] in (384, 512)
        and residual.dtype == torch.bfloat16
        and residual.is_contiguous()
        and pre_mix.dtype == torch.float32
        and pre_mix.is_contiguous()
        and type(sinkhorn_repeat) is int and sinkhorn_repeat == 20
        and has_post is True and identity_pre is False and mxfp8 is False
        and res_preshuffle is False and scale_row_major is False
    )


def main_asm_packed_launch(
    residual_out: Tensor, post_out: Tensor, comb_out: Tensor, layer_input: Tensor,
    quant_out: Tensor | None, quant_scale: Tensor | None, next_pre: Tensor,
    residual: Tensor, fn_packed: Tensor, hc_scale: Tensor, hc_base: Tensor,
    pre_mix: Tensor | None, sublayer_out: Tensor | None, post_mix: Tensor | None,
    comb_mix: Tensor | None, norm_weight: Tensor, partials: Tensor,
    rms_eps: float, hc_pre_eps: float, hc_sinkhorn_eps: float, hc_post_mult: float,
    norm_eps: float, sinkhorn_repeat: int, tile_tokens: int, mxfp8: bool,
    scale_row_major: bool, has_post: bool, identity_pre: bool, cs: int,
) -> None:
    import flydsl.expr as fx
    import torch
    from aiter.ops.flydsl.kernels.mhc_pre_ns32_bf16_post import build_main_full_packed192, MAIN_FIELDS
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled, current_stream_arg, ptr_arg

    rows, hc, hidden = residual.shape
    assert rows in (384, 512) and hc == 4 and hidden == 5120
    assert residual.dtype == torch.bfloat16 and residual.is_contiguous()
    assert sinkhorn_repeat == 20 and tile_tokens == 32 and cs == 2
    assert has_post and not identity_pre and not mxfp8 and not scale_row_major
    assert pre_mix is not None and sublayer_out is not None
    assert post_mix is not None and comb_mix is not None
    assert quant_out is None and quant_scale is None
    assert residual_out.data_ptr() != residual.data_ptr()
    assert partials.dtype == torch.float32 and partials.is_contiguous()
    assert partials.numel() >= 16 * rows * 33

    # The frozen builder expresses the expected row count in units of 64.
    # The actual native NS32 launch has rows/32 clusters of sixteen workgroups.
    launcher = build_main_full_packed192(
        residual.device.index, hidden, sinkhorn_repeat, False, True, False,
        False, rows // 64,
    )
    fields = MAIN_FIELDS
    # asm_mega_mhc.cu uses hc_base as all three unread BF16 dummy pointers.
    pointers = {
        "residual": residual, "sublayer": sublayer_out,
        "post_mix": post_mix, "comb_mix": comb_mix, "pre_mix": pre_mix,
        "fn_packed": fn_packed, "residual_out": residual_out,
        "post_out": post_out, "comb_out": comb_out, "layer_input": layer_input,
        "next_pre": next_pre, "hc_scale": hc_scale, "hc_base": hc_base,
        "norm_weight": norm_weight, "partials": partials, "counters": hc_base,
        "quant_out": hc_base, "quant_scale": hc_base,
    }
    scalars = {
        "tokens": rows, "split_arg": 16, "hidden_arg": hidden,
        "rms_eps": float(rms_eps), "pre_eps": float(hc_pre_eps),
        "sinkhorn_eps": float(hc_sinkhorn_eps), "post_mult": float(hc_post_mult),
        "norm_eps": float(norm_eps), "sinkhorn_repeat": sinkhorn_repeat,
        "tail_token0": rows, "scale_row_major": 0,
    }
    ordered = [
        ptr_arg(pointers[name], fx.Uint8) if name in pointers else scalars[name]
        for name in fields
    ]
    stream = current_stream_arg(residual.device)
    _run_compiled(launcher, *ordered, stream)
