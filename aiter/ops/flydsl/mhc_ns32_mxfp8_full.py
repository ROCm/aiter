# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Saved full-contract MXFP8-post NS32 candidate from the R36 paired5 sweep.

The lower call retains the tested 29-slot interface and logical workspace view.
Inputs must satisfy the normal mega_mhc validation contract; the recorded
specializations are N384 and N512. This experimental entry is not selected by
mega_mhc's production dispatch. Metadata188 is not a kernelParams buffer size.
"""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING

from aiter.jit.utils.chip_info import get_gfx_runtime

if TYPE_CHECKING:
    from torch import Tensor


SLOT_WORDS = 16 * 64 * 33
_PACKED_ARGUMENT_OBSERVER = None
_STORAGE_SCOPE_FACTORY = None


@cache
def prepare_modules():
    if get_gfx_runtime() != "gfx1250":
        raise RuntimeError("The full MXFP8-post NS32 candidate requires gfx1250")
    from .kernels import mhc_ns32_mxfp8_full

    return mhc_ns32_mxfp8_full


def compact_clusters(rows, partial_words):
    """Use only the logical view supplied by main, never hidden backing storage."""
    result = min(16, (rows + 63) // 64, partial_words // SLOT_WORDS)
    if result < 1:
        raise ValueError('The native logical partial view cannot hold one compact slot')
    assert result * SLOT_WORDS <= partial_words
    return result


def argument_observer_active():
    return _PACKED_ARGUMENT_OBSERVER is not None


def set_untimed_argument_observer(observer):
    """No private mathematical callable or compiled-function cache is changed."""
    global _PACKED_ARGUMENT_OBSERVER
    assert observer is None or callable(observer)
    if observer is not None:
        assert _PACKED_ARGUMENT_OBSERVER is None
    _PACKED_ARGUMENT_OBSERVER = observer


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
    logical_words = getattr(launcher, 'logical_partial_words_per_row', None)
    if logical_words is not None:
        assert native_hip and partials.numel() >= rows * logical_words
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
        # Preserve the actual native HIP30 field value for the candidate schedule.
        'map_xcds': native_map_xcds,
    }
    fields = module.MAIN_FIELDS + (('map_xcds',) if native_hip else ())
    ordered = [ptr_arg(pointers[name], fx.Uint8) if name in pointers else scalars[name]
               for name in fields]
    assert len(ordered) == launcher.main_logical_fields
    stream = current_stream_arg(residual.device)
    observer = _PACKED_ARGUMENT_OBSERVER
    if observer is not None:
        observer(launcher, fields, pointers, scalars, ordered, stream)
    if _STORAGE_SCOPE_FACTORY is None:
        _run_compiled(launcher, *ordered, stream)
    else:
        with _STORAGE_SCOPE_FACTORY(launcher, fields, pointers, scalars, ordered, stream):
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


def set_untimed_storage_scope_factory(factory):
    global _STORAGE_SCOPE_FACTORY
    assert factory is None or callable(factory)
    if factory is not None:
        assert _STORAGE_SCOPE_FACTORY is None
    _STORAGE_SCOPE_FACTORY = factory
