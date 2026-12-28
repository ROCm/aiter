# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Tensor-call wrapper preserving the complete native NS32 launch interface."""

from .kernels.mhc_ns32_api_b import MAIN_FIELDS, build_ns32_api


def main_api29_launch(
    residual_out,
    post_out,
    comb_out,
    layer_input,
    quant_out,
    quant_scale,
    next_pre,
    residual,
    fn_packed,
    hc_scale,
    hc_base,
    pre_mix,
    sublayer_out,
    post_mix,
    comb_mix,
    norm_weight,
    partials,
    rms_eps,
    hc_pre_eps,
    hc_sinkhorn_eps,
    hc_post_mult,
    norm_eps,
    sinkhorn_repeat,
    tile_tokens,
    mxfp8,
    scale_row_major,
    has_post,
    identity_pre,
    cs,
):
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels.tensor_shim import (
        _run_compiled,
        ptr_arg,
        current_stream_arg,
    )

    rows, hc, hidden = residual.shape
    if (rows, hc, hidden, sinkhorn_repeat, tile_tokens, identity_pre, cs) != (
        512,
        4,
        5120,
        20,
        32,
        False,
        2,
    ):
        raise ValueError("Outside the captured N512 NS32 main29 contract")
    if partials.numel() != 16 * rows * 33 or pre_mix is None:
        raise ValueError("Incomplete native workspace or pre_mix")
    if bool(mxfp8) != bool(scale_row_major):
        raise ValueError("The captured MXFP8 specialization uses row-major scales")
    if has_post == (residual_out.data_ptr() == residual.data_ptr()):
        raise ValueError("Post must not alias residual; no-post must return residual")
    dummy = hc_base
    pointers = dict(
        residual=residual,
        sublayer=sublayer_out if has_post else residual,
        post_mix=post_mix if has_post else dummy,
        comb_mix=comb_mix if has_post else dummy,
        pre_mix=pre_mix,
        fn_packed=fn_packed,
        residual_out=residual_out,
        post_out=post_out,
        comb_out=comb_out,
        layer_input=layer_input,
        next_pre=next_pre,
        hc_scale=hc_scale,
        hc_base=hc_base,
        norm_weight=norm_weight,
        partials=partials,
        counters=dummy,
        quant_out=quant_out if mxfp8 else dummy,
        quant_scale=quant_scale if mxfp8 else dummy,
    )
    scalars = dict(
        tokens=rows,
        split_arg=16,
        hidden_arg=hidden,
        rms_eps=float(rms_eps),
        pre_eps=float(hc_pre_eps),
        sinkhorn_eps=float(hc_sinkhorn_eps),
        post_mult=float(hc_post_mult),
        norm_eps=float(norm_eps),
        sinkhorn_repeat=sinkhorn_repeat,
        tail_token0=rows,
        scale_row_major=int(mxfp8 and scale_row_major),
    )
    ordered = [
        ptr_arg(pointers[name], fx.Uint8) if name in pointers else scalars[name]
        for name in MAIN_FIELDS
    ]
    executable = build_ns32_api(residual.device.index, bool(mxfp8), bool(has_post))
    _run_compiled(executable, *ordered, current_stream_arg(residual.device))
