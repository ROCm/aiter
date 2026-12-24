# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Full main ASM29 lower for captured NS16 scenarios, without tuning env."""
from functools import cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor


@cache
def _launcher(device, mxfp8, has_post):
    from .kernels.mhc_ns16_main_abi import build_ns16_main_abi
    return build_ns16_main_abi(device, mxfp8, has_post)


def main_asm_launch(
    residual_out: 'Tensor', post_out: 'Tensor', comb_out: 'Tensor', layer_input: 'Tensor',
    quant_out: 'Tensor | None', quant_scale: 'Tensor | None', next_pre: 'Tensor',
    residual: 'Tensor', fn_packed: 'Tensor', hc_scale: 'Tensor', hc_base: 'Tensor',
    pre_mix: 'Tensor | None', sublayer_out: 'Tensor | None', post_mix: 'Tensor | None',
    comb_mix: 'Tensor | None', norm_weight: 'Tensor', partials: 'Tensor',
    rms_eps: float, hc_pre_eps: float, hc_sinkhorn_eps: float, hc_post_mult: float,
    norm_eps: float, sinkhorn_repeat: int, tile_tokens: int, mxfp8: bool,
    scale_row_major: bool, has_post: bool, identity_pre: bool, cs: int,
) -> None:
    # The public mega_mhc caller retains native Tensor/layout/alias validation.
    import flydsl.expr as fx
    from .kernels.tensor_shim import _run_compiled, current_stream_arg, ptr_arg

    rows, hc, hidden = residual.shape
    assert 0 < rows <= 256 and hc == 4 and hidden == 5120 and tile_tokens == 16
    assert sinkhorn_repeat == 20 and cs == 2 and not identity_pre and pre_mix is not None
    assert has_post or mxfp8
    assert not mxfp8 or scale_row_major
    assert partials.is_contiguous() and partials.numel() >= 16 * rows * 33
    dummy = hc_base
    pointers = dict(
        residual=residual, sublayer=sublayer_out if has_post else residual,
        post_mix=post_mix if has_post else dummy, comb_mix=comb_mix if has_post else dummy,
        pre_mix=pre_mix, fn_packed=fn_packed, residual_out=residual_out,
        post_out=post_out, comb_out=comb_out, layer_input=layer_input,
        next_pre=next_pre, hc_scale=hc_scale, hc_base=hc_base, norm_weight=norm_weight,
        partials=partials, counters=dummy,
        quant_out=quant_out if mxfp8 else dummy, quant_scale=quant_scale if mxfp8 else dummy,
    )
    scalars = dict(tokens=rows, split_arg=16, hidden_arg=hidden,
                   rms_eps=float(rms_eps), pre_eps=float(hc_pre_eps),
                   sinkhorn_eps=float(hc_sinkhorn_eps), post_mult=float(hc_post_mult),
                   norm_eps=float(norm_eps), sinkhorn_repeat=sinkhorn_repeat,
                   tail_token0=rows, scale_row_major=int(mxfp8 and scale_row_major))
    from .kernels.mhc_ns16_main_abi import MAIN_FIELDS
    ordered = [ptr_arg(pointers[name], fx.Uint8) if name in pointers else scalars[name]
               for name in MAIN_FIELDS]
    _run_compiled(_launcher(residual.device.index, mxfp8, has_post),
                  *ordered, current_stream_arg(residual.device))
