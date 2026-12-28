# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""PS nopost compatibility entry for the complete FlyDSL API kernel."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor


def supports_mhc_pre_asm(*, rows, tile_tokens, partial_words):
    """Admit only metadata supported by the verified API specialization."""
    from .mhc_pre_ps_nopost_api import supports_mhc_pre_ps_nopost_api

    return supports_mhc_pre_ps_nopost_api(
        rows=rows, tile_tokens=tile_tokens, partial_words=partial_words
    )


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
    """Retain the full lower interface and dispatch to the API implementation."""
    from .mhc_pre_ps_nopost_api import main_asm_packed_launch as launch_api

    return launch_api(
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
    )
