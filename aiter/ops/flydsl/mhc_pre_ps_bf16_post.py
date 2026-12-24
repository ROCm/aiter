# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Complete BF16 post PS replacement with the native ASM29 lower interface.

The main public caller owns validation, output allocation and scratch lifetime.
Pointer order, unread BF16 dummy pointers and runtime scalars match that caller.
The ordinary FlyDSL compiler builds the complete measured mnemonic schedule.
"""

from functools import cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor


@cache
def launch_plan(device):
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels import tensor_shim
    from aiter.ops.flydsl.kernels.mhc_pre_ps_bf16_post import build_main_full_physical29

    launcher = build_main_full_physical29(device, 5120, 20, False, True, False, False, 16)
    assert launcher.main_physical_arguments == 29
    assert launcher.main_argument_passing == "separate/physical29"
    return launcher, tensor_shim, fx.Uint8


def main_asm_packed_launch(
    residual_out: 'Tensor', post_out: 'Tensor', comb_out: 'Tensor', layer_input: 'Tensor',
    quant_out: 'Tensor | None', quant_scale: 'Tensor | None', next_pre: 'Tensor',
    residual: 'Tensor', fn_packed: 'Tensor', hc_scale: 'Tensor', hc_base: 'Tensor',
    pre_mix: 'Tensor | None', sublayer_out: 'Tensor | None', post_mix: 'Tensor | None',
    comb_mix: 'Tensor | None', norm_weight: 'Tensor', partials: 'Tensor',
    rms_eps: float, hc_pre_eps: float, hc_sinkhorn_eps: float, hc_post_mult: float,
    norm_eps: float, sinkhorn_repeat: int, tile_tokens: int, mxfp8: bool,
    scale_row_major: bool, has_post: bool, identity_pre: bool, cs: int,
) -> None:
    import torch
    assert (tile_tokens, mxfp8, has_post, identity_pre, cs, sinkhorn_repeat) == (64, False, True, False, 2, 20)
    rows, hc, hidden = residual.shape
    assert 384 <= rows <= 16384 and rows % 128 == 0 and hc == 4 and hidden == 5120
    assert residual.dtype == torch.bfloat16 and residual_out.data_ptr() != residual.data_ptr()
    assert pre_mix is not None and sublayer_out is not None and post_mix is not None and comb_mix is not None
    assert partials.dtype == torch.float32 and partials.is_contiguous()
    assert partials.storage_offset() == 0 and partials.numel() == 16 * rows * 33
    launcher, shim, byte = launch_plan(residual.device.index)
    ptr = shim.ptr_arg
    dummy = ptr(hc_base, byte)
    ordered = (
        ptr(residual, byte), ptr(sublayer_out, byte), ptr(post_mix, byte),
        ptr(comb_mix, byte), ptr(pre_mix, byte), ptr(fn_packed, byte), rows, 16,
        ptr(residual_out, byte), ptr(post_out, byte), ptr(comb_out, byte),
        ptr(layer_input, byte), ptr(next_pre, byte), ptr(hc_scale, byte), dummy,
        ptr(norm_weight, byte), ptr(partials, byte), dummy, hidden,
        float(rms_eps), float(hc_pre_eps), float(hc_sinkhorn_eps), float(hc_post_mult),
        float(norm_eps), sinkhorn_repeat, rows, dummy, dummy, 0,
    )
    stream = shim.current_stream_arg(residual.device)
    shim._run_compiled(launcher, *ordered, stream)
