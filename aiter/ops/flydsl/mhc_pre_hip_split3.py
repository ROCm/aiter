# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Complete HIP31 bridge for the accepted gfx1250 MXFP8/nopost split3 calls.

The public caller retains its gfx1250 architecture and packed-weight gates.
This bridge uses the original HIP parameter names, order, workspace and
stream. The supported path is selected by default without tuning envs.
"""

import torch
from torch import Tensor


def supports_mhc_pre_hip_split3(
    residual: Tensor, pre_mix: Tensor | None, sinkhorn_repeat: int,
    has_post: bool, identity_pre: bool, mxfp8: bool,
    res_preshuffle: bool, scale_row_major: bool,
    split_k: int = 3, variant: int = 23,
) -> bool:
    """Exact accepted shape/layout predicate; the caller owns the arch gate."""
    return bool(
        residual.ndim == 3 and residual.shape[0] in (1152, 1280)
        and residual.shape[1:] == (4, 5120)
        and residual.dtype == torch.bfloat16 and residual.is_contiguous()
        and pre_mix is not None and pre_mix.shape == (residual.shape[0], 4)
        and pre_mix.dtype == torch.float32 and pre_mix.is_contiguous()
        and sinkhorn_repeat == 20 and not has_post and not identity_pre
        and mxfp8 and not res_preshuffle and scale_row_major
        and split_k == 3 and variant == 23
    )


def main_hip_packed_launch(
    residual_out: Tensor, post_out: Tensor, comb_out: Tensor, layer_input: Tensor,
    quant_out: Tensor | None, quant_scale: Tensor | None, next_pre: Tensor,
    residual: Tensor, fn_packed: Tensor, hc_scale: Tensor, hc_base: Tensor,
    pre_mix: Tensor | None, sublayer_out: Tensor | None, post_mix: Tensor | None,
    comb_mix: Tensor | None, norm_weight: Tensor, partials: Tensor, counters: Tensor,
    rms_eps: float, hc_pre_eps: float, hc_sinkhorn_eps: float, hc_post_mult: float,
    norm_eps: float, sinkhorn_repeat: int, split_k: int, has_post: bool,
    identity_pre: bool, variant: int, mxfp8: bool, res_preshuffle: bool,
    scale_row_major: bool,
) -> None:
    assert supports_mhc_pre_hip_split3(
        residual, pre_mix, sinkhorn_repeat, has_post, identity_pre, mxfp8,
        res_preshuffle, scale_row_major, split_k, variant)
    assert fn_packed.dtype == torch.int32 and fn_packed.is_contiguous()
    assert fn_packed.shape == (160, 4, 3, 4, 16, 4)
    assert partials.dtype == torch.float32 and partials.is_contiguous()
    assert partials.storage_offset() == 0 and partials.numel() >= residual.shape[0] * 3 * 32
    assert counters.dtype == torch.int32 and counters.is_contiguous()
    assert residual_out.data_ptr() == residual.data_ptr()
    assert quant_out is not None and quant_scale is not None

    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels.mhc_pre_hip_split3 import build_main_full_packed192
    from aiter.ops.flydsl.kernels.mhc_pre_hip_split3_abi import MAIN_FIELDS
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled, current_stream_arg, ptr_arg

    rows, _, hidden = residual.shape
    launcher = build_main_full_packed192(
        residual.device.index, hidden, sinkhorn_repeat, True, False, False, True, 1)
    pointers = {
        'residual': residual, 'sublayer': residual,
        'post_mix': hc_base, 'comb_mix': hc_base,
        'pre_mix': pre_mix, 'fn_packed': fn_packed,
        'residual_out': residual_out, 'post_out': post_out, 'comb_out': comb_out,
        'layer_input': layer_input, 'next_pre': next_pre, 'hc_scale': hc_scale,
        'hc_base': hc_base, 'norm_weight': norm_weight, 'partials': partials,
        'counters': counters, 'quant_out': quant_out, 'quant_scale': quant_scale,
    }
    scalars = {
        'tokens': rows, 'split_arg': split_k, 'hidden_arg': hidden,
        'rms_eps': float(rms_eps), 'pre_eps': float(hc_pre_eps),
        'sinkhorn_eps': float(hc_sinkhorn_eps), 'post_mult': float(hc_post_mult),
        'norm_eps': float(norm_eps), 'sinkhorn_repeat': sinkhorn_repeat,
        'tail_token0': rows, 'scale_row_major': int(scale_row_major),
        # Both accepted native variant23 calls publish this HIP30 field.
        'map_xcds': 8,
    }
    fields = MAIN_FIELDS + ('map_xcds',)
    ordered = [ptr_arg(pointers[name], fx.Uint8) if name in pointers else scalars[name]
               for name in fields]
    assert launcher.main_logical_fields == len(ordered) == 30
    assert launcher.expected_main_kernarg_bytes == 192
    _run_compiled(launcher, *ordered, current_stream_arg(residual.device))
