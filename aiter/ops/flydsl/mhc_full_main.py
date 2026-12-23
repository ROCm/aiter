# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Complete main ASM29/HIP31 lower calls using the packed192 FlyDSL kernel."""
from __future__ import annotations
from functools import cache
from typing import TYPE_CHECKING
from .main_contract_device import device_attributes
if TYPE_CHECKING:
    from torch import Tensor

SLOT_WORDS = 16 * 64 * 33

@cache
def prepare_modules():
    from .kernels import _rank1_fullscope_main
    return _rank1_fullscope_main

def compact_clusters(rows, partial_words):
    result = min(16, (rows + 63) // 64, partial_words // SLOT_WORDS)
    if result < 1:
        raise ValueError("The main logical partial view cannot hold one compact slot")
    return result

@cache
def hip_tail_token0(rows, variant, device):
    if variant == 23:
        return rows
    _, cus, _ = device_attributes(device)
    blocks = (rows + 15) // 16
    rest = blocks % cus if blocks > cus else 0
    tail_split = next((s for s in (32, 16, 8, 4, 2) if rest > 0 and rest * s <= cus), 0)
    return (blocks - rest) * 16 if tail_split else rows

@cache
def _native_map_xcds(rows, split_k, variant, device):
    if variant == 19:
        return 0
    xccs, cus, _ = device_attributes(device)
    grid = ((rows + 15) // 16) * split_k
    if xccs > 1:
        padded = (grid + xccs * split_k - 1) // (xccs * split_k) * (xccs * split_k)
        if padded <= cus:
            grid = padded
        elif 5120 % (split_k * 64):
            even = (grid + xccs - 1) // xccs * xccs
            if even <= cus:
                grid = even
        if grid % xccs == 0:
            return xccs
    return 0

def _execute(
    residual_out, post_out, comb_out, layer_input, quant_out, quant_scale, next_pre,
    residual, fn_packed, hc_scale, hc_base, pre_mix, sublayer_out, post_mix,
    comb_mix, norm_weight, partials, counters, rms_eps, hc_pre_eps, hc_sinkhorn_eps,
    hc_post_mult, norm_eps, sinkhorn_repeat, native_split, has_post, identity_pre,
    mxfp8, scale_row_major, native_hip, tail_token0, native_map_xcds,
):
    import flydsl.expr as fx
    import torch
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled, current_stream_arg, ptr_arg

    rows, hc, hidden = residual.shape
    assert 384 <= rows <= 16384 and rows % 128 == 0
    assert hc == 4 and hidden == 5120 and residual.dtype == torch.bfloat16
    assert sinkhorn_repeat == 20 and not identity_pre and pre_mix is not None
    assert not mxfp8 or scale_row_major
    assert partials.dtype == torch.float32 and partials.is_contiguous()
    assert partials.storage_offset() == 0
    if has_post:
        assert sublayer_out is not None and post_mix is not None and comb_mix is not None
        assert residual_out.data_ptr() != residual.data_ptr()
    else:
        assert residual_out.data_ptr() == residual.data_ptr()
    clusters = compact_clusters(rows, partials.numel())
    module = prepare_modules()
    launcher = module.build_main_full_packed192(
        residual.device.index, hidden, sinkhorn_repeat, mxfp8, has_post,
        identity_pre, native_hip, clusters)
    assert launcher.main_logical_fields == (30 if native_hip else 29)
    assert launcher.expected_main_kernarg_bytes == 192
    dummy = hc_base
    pointers = {
        'residual': residual, 'sublayer': sublayer_out if has_post else residual,
        'post_mix': post_mix if has_post else dummy, 'comb_mix': comb_mix if has_post else dummy,
        'pre_mix': pre_mix, 'fn_packed': fn_packed,
        'residual_out': residual_out, 'post_out': post_out, 'comb_out': comb_out,
        'layer_input': layer_input, 'next_pre': next_pre, 'hc_scale': hc_scale,
        'hc_base': hc_base, 'norm_weight': norm_weight, 'partials': partials,
        'counters': counters if native_hip else dummy,
        'quant_out': quant_out if mxfp8 else dummy,
        'quant_scale': quant_scale if mxfp8 else dummy,
    }
    scalars = {
        'tokens': rows, 'split_arg': native_split, 'hidden_arg': hidden,
        'rms_eps': float(rms_eps), 'pre_eps': float(hc_pre_eps),
        'sinkhorn_eps': float(hc_sinkhorn_eps), 'post_mult': float(hc_post_mult),
        'norm_eps': float(norm_eps), 'sinkhorn_repeat': sinkhorn_repeat,
        'tail_token0': tail_token0,
        'scale_row_major': int(scale_row_major) if native_hip else int(mxfp8 and scale_row_major),
        # Preserve the original HIP30 field value without changing R1 scheduling.
        'map_xcds': native_map_xcds,
    }
    fields = module.MAIN_FIELDS + (('map_xcds',) if native_hip else ())
    ordered = [ptr_arg(pointers[name], fx.Uint8) if name in pointers else scalars[name]
               for name in fields]
    assert len(ordered) == launcher.main_logical_fields
    stream = current_stream_arg(residual.device)
    _run_compiled(launcher, *ordered, stream)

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
    assert tile_tokens in (32, 64) and cs == 2
    _execute(
        residual_out, post_out, comb_out, layer_input, quant_out, quant_scale, next_pre,
        residual, fn_packed, hc_scale, hc_base, pre_mix, sublayer_out, post_mix,
        comb_mix, norm_weight, partials, hc_base, rms_eps, hc_pre_eps, hc_sinkhorn_eps,
        hc_post_mult, norm_eps, sinkhorn_repeat, 16, has_post, identity_pre,
        mxfp8, scale_row_major, False, residual.shape[0], 0)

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
    assert not res_preshuffle
    assert (variant, split_k) in ((23, 3), (19, 1))
    _execute(
        residual_out, post_out, comb_out, layer_input, quant_out, quant_scale, next_pre,
        residual, fn_packed, hc_scale, hc_base, pre_mix, sublayer_out, post_mix,
        comb_mix, norm_weight, partials, counters, rms_eps, hc_pre_eps, hc_sinkhorn_eps,
        hc_post_mult, norm_eps, sinkhorn_repeat, split_k, has_post, identity_pre,
        mxfp8, scale_row_major, True, hip_tail_token0(residual.shape[0], variant, residual.device.index),
        _native_map_xcds(residual.shape[0], split_k, variant, residual.device.index))
