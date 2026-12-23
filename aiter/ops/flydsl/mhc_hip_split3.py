# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Independent raw31 lower for the natural physical30 HIP_split3 kernel.

No workspace, output, weight pack or counter is allocated or initialized here.
The normal Mega-MHC caller owns them and serializes calls on its current stream.
This module does not import an experimental adapter, oracle or runtime receipt.
"""

from __future__ import annotations

from functools import cache
import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor

__all__ = ["is_supported_signature", "main_hip_packed_launch"]

RAW31_NAMES = (
    "residual_out", "post_out", "comb_out", "layer_input", "quant_out", "quant_scale",
    "next_pre", "residual", "fn_packed", "hc_scale", "hc_base", "pre_mix",
    "sublayer_out", "post_mix", "comb_mix", "norm_weight", "partials", "counters",
    "rms_eps", "hc_pre_eps", "hc_sinkhorn_eps", "hc_post_mult", "norm_eps",
    "sinkhorn_repeat", "split_k", "has_post", "identity_pre", "variant", "mxfp8",
    "res_preshuffle", "scale_row_major",
)
ACCEPTED_SIGNATURES = {
    1152: "e2728e3a4d9657dd296e4efe732c94480489ec77c59964e8a2ed12d4c370f87d",
    1280: "5307d973a265392b5ac1ba9a11f19e4e6276a7201397c1966bba28f4c332e4fc",
}


def _tensor_matches(tensor, shape, stride, dtype, device):
    import torch

    return (
        isinstance(tensor, torch.Tensor)
        and type(tensor).__name__ != "FakeTensor"
        and tensor.is_cuda
        and tensor.device == device
        and tensor.dtype == dtype
        and tuple(tensor.shape) == shape
        and tuple(tensor.stride()) == stride
    )


def _inputs_match(residual, fn_packed, hc_scale, hc_base, pre_mix, sublayer_out,
                  post_mix, comb_mix, norm_weight):
    import torch

    if not isinstance(residual, torch.Tensor) or residual.ndim != 3:
        return False
    rows, hc, hidden = residual.shape
    if rows not in ACCEPTED_SIGNATURES or (hc, hidden) != (4, 5120):
        return False
    device = residual.device
    specifications = (
        (residual, (rows, 4, 5120), (20480, 5120, 1), torch.bfloat16),
        (fn_packed, (160, 4, 3, 4, 16, 4), (3072, 768, 256, 64, 4, 1), torch.int32),
        (hc_scale, (3,), (1,), torch.float32),
        (hc_base, (24,), (1,), torch.float32),
        (pre_mix, (rows, 4), (4, 1), torch.float32),
        (sublayer_out, (rows, 5120), (5120, 1), torch.bfloat16),
        (post_mix, (rows, 4), (4, 1), torch.float32),
        (comb_mix, (rows, 4, 4), (16, 4, 1), torch.float32),
        (norm_weight, (5120,), (1,), torch.bfloat16),
    )
    return all(_tensor_matches(tensor, shape, stride, dtype, device)
               for tensor, shape, stride, dtype in specifications)


def _scalars_match(rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult, norm_eps,
                   sinkhorn_repeat, mxfp8, res_preshuffle, scale_row_major):
    return (
        rms_eps == norm_eps == 1e-20
        and hc_pre_eps == hc_sinkhorn_eps == 1e-6
        and hc_post_mult == 2.0
        and type(sinkhorn_repeat) is int and sinkhorn_repeat == 20
        and mxfp8 is True and res_preshuffle is False and scale_row_major is True
    )


@cache
def _device_configuration(device_index):
    """Read actual target-device attributes once; never assume an XCC count."""
    import torch
    from aiter.jit.utils.chip_info import get_gfx_runtime, get_num_xcds

    # The public helper follows the current HIP device, so select the target.
    # default=None makes an unavailable/failed attribute query propagate.
    with torch.cuda.device(device_index):
        if get_gfx_runtime() != "gfx1250":
            return None
        cus = torch.cuda.get_device_properties(device_index).multi_processor_count
        if cus != 256:
            return None
        xccs = get_num_xcds(default=None)
    return (cus, xccs) if xccs == 8 else None


def _eager_configuration(device):
    import torch

    if torch.compiler.is_compiling() or torch.jit.is_tracing():
        return None
    if any(name in os.environ for name in ("HSA_CU_MASK", "ROC_GLOBAL_CU_MASK")):
        return None
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            return None
        return _device_configuration(device.index)


def _native_split3_map(rows, cus, xccs):
    """Original CLUSTER1/void-tail/RAGGED split3 mapping, using actual attributes."""
    grid = ((rows + 15) // 16) * 3
    map_xcds = 0
    if xccs > 1:
        unit = xccs * 3
        padded = (grid + unit - 1) // unit * unit
        if padded <= cus:
            grid = padded
        else:
            # H5120 is ragged for split3/KC64.
            even = (grid + xccs - 1) // xccs * xccs
            if even <= cus:
                grid = even
        if grid % xccs == 0:
            map_xcds = xccs
    return map_xcds, grid


def is_supported_signature(
    residual: Tensor, fn_packed: Tensor, hc_scale: Tensor, hc_base: Tensor,
    pre_mix: Tensor | None, sublayer_out: Tensor | None, post_mix: Tensor | None,
    comb_mix: Tensor | None, norm_weight: Tensor | None,
    rms_eps: float, hc_pre_eps: float, hc_sinkhorn_eps: float, hc_post_mult: float,
    norm_eps: float, sinkhorn_repeat: int, *, w_preshuffle_bf16: bool,
    out_dtype: str, res_preshuffle: bool, scale_row_major: bool, workspace=None,
) -> bool:
    """Match the complete captured input signature before normal allocations.

    A supplied workspace must retain the original split3 configuration.
    Device attribute errors propagate instead of substituting hardware values.
    The normal caller must also validate an explicit workspace's device/stream.
    """
    if w_preshuffle_bf16 is not True or out_dtype != "mxfp8":
        return False
    if not _scalars_match(rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult,
                          norm_eps, sinkhorn_repeat, True, res_preshuffle, scale_row_major):
        return False
    if not _inputs_match(residual, fn_packed, hc_scale, hc_base, pre_mix,
                         sublayer_out, post_mix, comb_mix, norm_weight):
        return False
    if workspace is not None and (
        workspace.variant != "gfx1250_split3" or workspace.split_k != 3
        or workspace.tokens != residual.shape[0] or workspace.hidden != 5120
    ):
        return False
    return _eager_configuration(residual.device) is not None


def _outputs_match(residual_out, post_out, comb_out, layer_input, quant_out,
                   quant_scale, next_pre, residual, partials, counters):
    import torch

    rows = residual.shape[0]
    device = residual.device
    specifications = (
        (residual_out, (rows, 4, 5120), (20480, 5120, 1), torch.bfloat16),
        (post_out, (rows, 4, 1), (4, 1, 1), torch.float32),
        (comb_out, (rows, 4, 4), (16, 4, 1), torch.float32),
        (layer_input, (rows, 5120), (5120, 1), torch.bfloat16),
        (quant_out, (rows, 5120), (5120, 1), torch.float8_e4m3fn),
        (quant_scale, (rows, 160), (160, 1), torch.uint8),
        (next_pre, (rows, 4), (4, 1), torch.float32),
        (partials, (rows * 96,), (1,), torch.float32),
        (counters, (rows * 2,), (1,), torch.int32),
    )
    if not all(_tensor_matches(tensor, shape, stride, dtype, device)
               for tensor, shape, stride, dtype in specifications):
        return False
    # Tagged counters can be a slice of the original two-protocol allocation.
    # Preserve that view; 64-bit atomic state only requires an aligned address.
    return (
        partials.storage_offset() == 0
        and counters.data_ptr() % 8 == 0
        and residual_out.untyped_storage().data_ptr() != residual.untyped_storage().data_ptr()
    )


def _ordered_arguments(raw31, *, map_xcds):
    """Order raw31 as the original 29+map_xcds direct physical fields."""
    import flydsl.expr as fx
    from .kernels.tensor_shim import ptr_arg

    (residual_out, post_out, comb_out, layer_input, quant_out, quant_scale,
     next_pre, residual, fn_packed, hc_scale, hc_base, pre_mix, sublayer_out,
     post_mix, comb_mix, norm_weight, partials, counters, rms_eps, hc_pre_eps,
     hc_sinkhorn_eps, hc_post_mult, norm_eps, sinkhorn_repeat, split_k, has_post,
     identity_pre, variant, mxfp8, res_preshuffle, scale_row_major) = raw31
    rows, _, hidden = residual.shape
    return (
        ptr_arg(residual, fx.Uint8), ptr_arg(sublayer_out, fx.Uint8),
        ptr_arg(post_mix, fx.Uint8), ptr_arg(comb_mix, fx.Uint8),
        ptr_arg(pre_mix, fx.Uint8), ptr_arg(fn_packed, fx.Uint8),
        rows, split_k, ptr_arg(residual_out, fx.Uint8), ptr_arg(post_out, fx.Uint8),
        ptr_arg(comb_out, fx.Uint8), ptr_arg(layer_input, fx.Uint8),
        ptr_arg(next_pre, fx.Uint8), ptr_arg(hc_scale, fx.Uint8),
        ptr_arg(hc_base, fx.Uint8), ptr_arg(norm_weight, fx.Uint8),
        ptr_arg(partials, fx.Uint8), ptr_arg(counters, fx.Uint8), hidden,
        float(rms_eps), float(hc_pre_eps), float(hc_sinkhorn_eps),
        float(hc_post_mult), float(norm_eps), sinkhorn_repeat,
        rows, ptr_arg(quant_out, fx.Uint8), ptr_arg(quant_scale, fx.Uint8),
        int(scale_row_major), map_xcds,
    )


def main_hip_packed_launch(
    residual_out: Tensor, post_out: Tensor, comb_out: Tensor, layer_input: Tensor,
    quant_out: Tensor, quant_scale: Tensor, next_pre: Tensor, residual: Tensor,
    fn_packed: Tensor, hc_scale: Tensor, hc_base: Tensor, pre_mix: Tensor,
    sublayer_out: Tensor, post_mix: Tensor, comb_mix: Tensor, norm_weight: Tensor,
    partials: Tensor, counters: Tensor, rms_eps: float, hc_pre_eps: float,
    hc_sinkhorn_eps: float, hc_post_mult: float, norm_eps: float,
    sinkhorn_repeat: int, split_k: int, has_post: bool, identity_pre: bool,
    variant: int, mxfp8: bool, res_preshuffle: bool, scale_row_major: bool,
) -> None:
    """Launch one complete R6 kernel with the unchanged public raw31 lower.

    Returns None and writes all seven supplied tensors that form the five public
    results: R, post, comb, (norm, quant_out, quant_scale), and next_pre.
    Unsupported contracts raise before compilation or dispatch.
    """
    if not (type(split_k) is int and split_k == 3 and type(variant) is int
            and variant == 23 and has_post is True and identity_pre is False):
        raise ValueError("HIP_split3 requires split_k=3, variant=23, post and explicit pre_mix")
    if not _scalars_match(rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult,
                          norm_eps, sinkhorn_repeat, mxfp8, res_preshuffle, scale_row_major):
        raise ValueError("HIP_split3 scalars/flags differ from the two accepted signatures")
    if not _inputs_match(residual, fn_packed, hc_scale, hc_base, pre_mix,
                         sublayer_out, post_mix, comb_mix, norm_weight):
        raise ValueError("HIP_split3 inputs differ from the accepted N1152/N1280 layouts")
    if not _outputs_match(residual_out, post_out, comb_out, layer_input, quant_out,
                          quant_scale, next_pre, residual, partials, counters):
        raise ValueError("HIP_split3 requires the original outputs, logical scratch and residual alias contract")

    import torch
    from .kernels.mhc_hip_split3 import build_main_full_physical30
    from .kernels.tensor_shim import _run_compiled, current_stream_arg

    with torch.cuda.device(residual.device):
        configuration = _eager_configuration(residual.device)
        if configuration is None:
            raise ValueError("HIP_split3 requires eager gfx1250 CU256/XCC8 without a CU mask")
        rows = residual.shape[0]
        map_xcds, grid = _native_split3_map(rows, *configuration)
        if map_xcds != 8 or grid != rows // 16 * 3:
            raise ValueError("HIP_split3 actual device mapping differs from the accepted grid")
        raw31 = (
            residual_out, post_out, comb_out, layer_input, quant_out, quant_scale,
            next_pre, residual, fn_packed, hc_scale, hc_base, pre_mix, sublayer_out,
            post_mix, comb_mix, norm_weight, partials, counters, rms_eps, hc_pre_eps,
            hc_sinkhorn_eps, hc_post_mult, norm_eps, sinkhorn_repeat, split_k,
            has_post, identity_pre, variant, mxfp8, res_preshuffle, scale_row_major,
        )
        ordered = _ordered_arguments(raw31, map_xcds=map_xcds)
        launcher = build_main_full_physical30(
            residual.device.index, 5120, 20, True, True, False, True, 3)
        _run_compiled(launcher, *ordered, current_stream_arg(residual.device))


def _main_hip_packed_launch_prevalidated(
    residual_out: Tensor, post_out: Tensor, comb_out: Tensor, layer_input: Tensor,
    quant_out: Tensor, quant_scale: Tensor, next_pre: Tensor, residual: Tensor,
    fn_packed: Tensor, hc_scale: Tensor, hc_base: Tensor, pre_mix: Tensor,
    sublayer_out: Tensor, post_mix: Tensor, comb_mix: Tensor, norm_weight: Tensor,
    partials: Tensor, counters: Tensor, rms_eps: float, hc_pre_eps: float,
    hc_sinkhorn_eps: float, hc_post_mult: float, norm_eps: float,
    sinkhorn_repeat: int, split_k: int, has_post: bool, identity_pre: bool,
    variant: int, mxfp8: bool, res_preshuffle: bool, scale_row_major: bool,
) -> None:
    """Internal raw31 launch after the normal Mega-MHC caller's validation.

    The caller has checked all input/output layouts and devices, selected the
    post rank-2 signature, and entered its eager target-device context without
    capture or a CU mask. Scratch comes from its unchanged split3 allocation.
    Independent callers must use the checked main_hip_packed_launch API.
    """
    if not (type(split_k) is int and split_k == 3 and type(variant) is int
            and variant == 23 and has_post is True and identity_pre is False):
        raise ValueError("HIP_split3 requires split_k=3, variant=23, post and explicit pre_mix")
    if not _scalars_match(rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult,
                          norm_eps, sinkhorn_repeat, mxfp8, res_preshuffle, scale_row_major):
        raise ValueError("HIP_split3 scalars/flags differ from the two accepted signatures")
    rows, hc, hidden = residual.shape
    if rows not in ACCEPTED_SIGNATURES or (hc, hidden) != (4, 5120):
        raise ValueError("HIP_split3 inputs differ from the accepted N1152/N1280 layouts")
    if not (partials.storage_offset() == 0 and counters.data_ptr() % 8 == 0
            and residual_out.untyped_storage().data_ptr() != residual.untyped_storage().data_ptr()):
        raise ValueError("HIP_split3 requires logical scratch alignment and the residual alias contract")

    from .kernels.mhc_hip_split3 import build_main_full_physical30
    from .kernels.tensor_shim import _run_compiled, current_stream_arg

    configuration = _device_configuration(residual.device.index)
    if configuration is None:
        raise ValueError("HIP_split3 requires eager gfx1250 CU256/XCC8 without a CU mask")
    map_xcds, grid = _native_split3_map(rows, *configuration)
    if map_xcds != 8 or grid != rows // 16 * 3:
        raise ValueError("HIP_split3 actual device mapping differs from the accepted grid")
    raw31 = (
        residual_out, post_out, comb_out, layer_input, quant_out, quant_scale,
        next_pre, residual, fn_packed, hc_scale, hc_base, pre_mix, sublayer_out,
        post_mix, comb_mix, norm_weight, partials, counters, rms_eps, hc_pre_eps,
        hc_sinkhorn_eps, hc_post_mult, norm_eps, sinkhorn_repeat, split_k,
        has_post, identity_pre, variant, mxfp8, res_preshuffle, scale_row_major,
    )
    ordered = _ordered_arguments(raw31, map_xcds=map_xcds)
    launcher = build_main_full_physical30(
        residual.device.index, 5120, 20, True, True, False, True, 3)
    _run_compiled(launcher, *ordered, current_stream_arg(residual.device))
