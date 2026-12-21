# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Accepted gfx1250 mHC decode-chain launch wrapper."""

import torch

from .kernels.mhc_pre_decode import build_mhc
from .kernels.tensor_shim import _run_compiled, current_stream_arg


def run_pre_decode(
    residual,
    fn,
    hc_scale,
    hc_base,
    rms_eps,
    hc_pre_eps,
    hc_sinkhorn_eps,
    hc_post_mult_value,
    sinkhorn_repeat,
    pre_mix,
    norm_weight,
    norm_eps,
    residual_out,
    sublayer_out,
    post_layer_mix,
    comb_res_mix,
    fuse_post,
    quantize,
):
    """Called after mega_mhc has checked device, dtype, layout and aliasing."""
    rows, _, width = residual.shape
    device = residual.device
    sums = hc_base.new_empty((rows, 25))
    compact = rows == 128 and quantize and not fuse_post
    parts = hc_base.new_empty((rows, 16, 32 if compact else 36))
    gates = hc_base.new_empty((rows, 4))
    matrix = hc_base.new_empty((rows, 16))
    next_pre = hc_base.new_empty((rows, 4))
    norm = residual.new_empty((rows, width))
    collapsed = norm if compact else residual.new_empty((rows, width))
    quant = (
        norm.new_empty((rows, width), dtype=torch.float8_e4m3fn) if quantize else norm
    )
    scales = (
        norm.new_empty((rows, width // 32), dtype=torch.uint8) if quantize else norm
    )
    _run_compiled(
        build_mhc(
            device.index,
            width,
            sinkhorn_repeat,
            quantize,
            fuse_post,
            16,
            shape_rows=rows,
        ),
        residual_out,
        fn.view(torch.bfloat16),
        sums,
        hc_scale,
        hc_base,
        gates,
        matrix,
        next_pre,
        pre_mix,
        norm_weight,
        norm,
        quant,
        scales,
        float(rms_eps),
        float(hc_pre_eps),
        float(hc_sinkhorn_eps),
        float(hc_post_mult_value),
        float(norm_eps),
        parts,
        rows,
        residual,
        sublayer_out if fuse_post else norm,
        post_layer_mix.view(rows, 4) if fuse_post else gates,
        comb_res_mix if fuse_post else matrix.view(rows, 4, 4),
        collapsed,
        current_stream_arg(device),
    )
    layer_input = (norm, quant, scales) if quantize else norm
    return (
        residual_out,
        gates.unsqueeze(-1),
        matrix.view(rows, 4, 4),
        layer_input,
        next_pre,
    )
