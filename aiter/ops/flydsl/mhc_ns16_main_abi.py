# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Full main ASM29 lower for captured NS16 scenarios, without tuning env."""
from functools import cache
from typing import TYPE_CHECKING

import torch
import flydsl.expr as fx
from flydsl.compiler import from_c_void_p
from .kernels import tensor_shim as _tensor_shim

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
    rows, hc, hidden = residual.shape
    assert 0 < rows <= 256 and hc == 4 and hidden == 5120 and tile_tokens == 16
    assert sinkhorn_repeat == 20 and cs == 2 and not identity_pre and pre_mix is not None
    assert has_post or mxfp8
    assert not mxfp8 or scale_row_major
    assert partials.is_contiguous() and partials.numel() >= 16 * rows * 33
    dummy = hc_base
    # Keep the raw29 order; avoid dictionaries on the eager launch path.
    tensor_type, dtype = torch.Tensor, fx.Uint8
    wrap_pointer, ptr_arg = from_c_void_p, _tensor_shim.ptr_arg
    # Public validation is unchanged; only Python pointer conversion is thinner.
    ordered = (
        wrap_pointer(dtype, (residual).data_ptr(), assumed_align=1) if type((residual)) is tensor_type else ptr_arg((residual), dtype),
        wrap_pointer(dtype, (sublayer_out if has_post else residual).data_ptr(), assumed_align=1) if type((sublayer_out if has_post else residual)) is tensor_type else ptr_arg((sublayer_out if has_post else residual), dtype),
        wrap_pointer(dtype, (post_mix if has_post else dummy).data_ptr(), assumed_align=1) if type((post_mix if has_post else dummy)) is tensor_type else ptr_arg((post_mix if has_post else dummy), dtype),
        wrap_pointer(dtype, (comb_mix if has_post else dummy).data_ptr(), assumed_align=1) if type((comb_mix if has_post else dummy)) is tensor_type else ptr_arg((comb_mix if has_post else dummy), dtype),
        wrap_pointer(dtype, (pre_mix).data_ptr(), assumed_align=1) if type((pre_mix)) is tensor_type else ptr_arg((pre_mix), dtype),
        wrap_pointer(dtype, (fn_packed).data_ptr(), assumed_align=1) if type((fn_packed)) is tensor_type else ptr_arg((fn_packed), dtype),
        rows,
        16,
        wrap_pointer(dtype, (residual_out).data_ptr(), assumed_align=1) if type((residual_out)) is tensor_type else ptr_arg((residual_out), dtype),
        wrap_pointer(dtype, (post_out).data_ptr(), assumed_align=1) if type((post_out)) is tensor_type else ptr_arg((post_out), dtype),
        wrap_pointer(dtype, (comb_out).data_ptr(), assumed_align=1) if type((comb_out)) is tensor_type else ptr_arg((comb_out), dtype),
        wrap_pointer(dtype, (layer_input).data_ptr(), assumed_align=1) if type((layer_input)) is tensor_type else ptr_arg((layer_input), dtype),
        wrap_pointer(dtype, (next_pre).data_ptr(), assumed_align=1) if type((next_pre)) is tensor_type else ptr_arg((next_pre), dtype),
        wrap_pointer(dtype, (hc_scale).data_ptr(), assumed_align=1) if type((hc_scale)) is tensor_type else ptr_arg((hc_scale), dtype),
        wrap_pointer(dtype, (hc_base).data_ptr(), assumed_align=1) if type((hc_base)) is tensor_type else ptr_arg((hc_base), dtype),
        wrap_pointer(dtype, (norm_weight).data_ptr(), assumed_align=1) if type((norm_weight)) is tensor_type else ptr_arg((norm_weight), dtype),
        wrap_pointer(dtype, (partials).data_ptr(), assumed_align=1) if type((partials)) is tensor_type else ptr_arg((partials), dtype),
        wrap_pointer(dtype, (dummy).data_ptr(), assumed_align=1) if type((dummy)) is tensor_type else ptr_arg((dummy), dtype),
        hidden,
        float(rms_eps),
        float(hc_pre_eps),
        float(hc_sinkhorn_eps),
        float(hc_post_mult),
        float(norm_eps),
        sinkhorn_repeat,
        rows,
        wrap_pointer(dtype, (quant_out if mxfp8 else dummy).data_ptr(), assumed_align=1) if type((quant_out if mxfp8 else dummy)) is tensor_type else ptr_arg((quant_out if mxfp8 else dummy), dtype),
        wrap_pointer(dtype, (quant_scale if mxfp8 else dummy).data_ptr(), assumed_align=1) if type((quant_scale if mxfp8 else dummy)) is tensor_type else ptr_arg((quant_scale if mxfp8 else dummy), dtype),
        int(mxfp8 and scale_row_major),
    )
    _tensor_shim._run_compiled(_launcher(residual.device.index, mxfp8, has_post),
                              *ordered, _tensor_shim.current_stream_arg(residual.device))
