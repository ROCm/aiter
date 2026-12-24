# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Saved full-contract MXFP8-post PS candidate from the R36 paired5 sweep.

The lower call retains the tested argument marshalling and pointer lifetimes.
Inputs satisfy the normal mega_mhc validation contract. Production dispatch
selects this implementation for the recorded complete MXFP8-post PS scopes.
"""

from __future__ import annotations

from contextlib import nullcontext
from functools import cache
from typing import TYPE_CHECKING

import flydsl.expr as fx
import flydsl.compiler as flyc
import torch

from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.kernels import tensor_shim as _tensor_shim

if TYPE_CHECKING:
    from torch import Tensor


_ARGUMENT_OBSERVER = None
_UNTIMED_STORAGE_SCOPE = None


@cache
def prepare_modules():
    if get_gfx_runtime() != "gfx1250":
        raise RuntimeError("The full MXFP8-post PS candidate requires gfx1250")
    from .kernels import mhc_ps_mxfp8_full

    return mhc_ps_mxfp8_full


def argument_observer_active():
    return _ARGUMENT_OBSERVER is not None


def set_untimed_argument_observer(observer):
    global _ARGUMENT_OBSERVER
    assert observer is None or callable(observer)
    if observer is not None:
        assert _ARGUMENT_OBSERVER is None
    _ARGUMENT_OBSERVER = observer


def set_untimed_storage_scope_factory(factory):
    global _UNTIMED_STORAGE_SCOPE
    assert factory is None or callable(factory)
    if factory is not None:
        assert _UNTIMED_STORAGE_SCOPE is None
    _UNTIMED_STORAGE_SCOPE = factory


def main_asm_physical29_launch(
    residual_out: Tensor, post_out: Tensor, comb_out: Tensor, layer_input: Tensor,
    quant_out: Tensor | None, quant_scale: Tensor | None, next_pre: Tensor,
    residual: Tensor, fn_packed: Tensor, hc_scale: Tensor, hc_base: Tensor,
    pre_mix: Tensor | None, sublayer_out: Tensor | None, post_mix: Tensor | None,
    comb_mix: Tensor | None, norm_weight: Tensor, partials: Tensor,
    rms_eps: float, hc_pre_eps: float, hc_sinkhorn_eps: float, hc_post_mult: float,
    norm_eps: float, sinkhorn_repeat: int, tile_tokens: int, mxfp8: bool,
    scale_row_major: bool, has_post: bool, identity_pre: bool, cs: int,
) -> None:
    # Resolve the live shim hooks on every call, including untimed observation.
    _run_compiled = _tensor_shim._run_compiled
    current_stream_arg = _tensor_shim.current_stream_arg
    ptr_arg = _tensor_shim.ptr_arg

    rows, hc, hidden = residual.shape
    assert 640 <= rows <= 16384 and rows % 128 == 0 and hc == 4 and hidden == 5120
    assert residual.dtype == torch.bfloat16 and sinkhorn_repeat == 20
    assert tile_tokens == 64 and cs == 2 and mxfp8 and scale_row_major
    assert has_post and not identity_pre and pre_mix is not None
    assert all(value is not None for value in (sublayer_out, post_mix, comb_mix, quant_out, quant_scale))
    assert residual_out.data_ptr() != residual.data_ptr()
    assert partials.dtype == torch.float32 and partials.is_contiguous() and partials.storage_offset() == 0
    assert partials.numel() == rows * 16 * 33
    module = prepare_modules()
    launcher = module.build_main_full_physical29(
        residual.device.index, hidden, sinkhorn_repeat, True, True, False, False, 16)
    assert launcher.max_clusters == 16 and launcher.main_physical_arguments == launcher.main_logical_fields == 29
    assert launcher.main_argument_passing == "separate/physical29"
    if _ARGUMENT_OBSERVER is not None or _UNTIMED_STORAGE_SCOPE is not None:
        pointers = {
            "residual": residual, "sublayer": sublayer_out, "post_mix": post_mix,
            "comb_mix": comb_mix, "pre_mix": pre_mix, "fn_packed": fn_packed,
            "residual_out": residual_out, "post_out": post_out, "comb_out": comb_out,
            "layer_input": layer_input, "next_pre": next_pre, "hc_scale": hc_scale,
            "hc_base": hc_base, "norm_weight": norm_weight, "partials": partials,
            "counters": hc_base, "quant_out": quant_out, "quant_scale": quant_scale,
        }
        scalars = {
            "tokens": rows, "split_arg": 16, "hidden_arg": hidden,
            "rms_eps": float(rms_eps), "pre_eps": float(hc_pre_eps),
            "sinkhorn_eps": float(hc_sinkhorn_eps), "post_mult": float(hc_post_mult),
            "norm_eps": float(norm_eps), "sinkhorn_repeat": sinkhorn_repeat,
            "tail_token0": rows, "scale_row_major": int(mxfp8 and scale_row_major),
        }
        fields = module.MAIN_FIELDS
        ordered = [ptr_arg(pointers[name], fx.Uint8) if name in pointers else scalars[name] for name in fields]
    else:
        rms_arg = float(rms_eps)
        pre_arg = float(hc_pre_eps)
        sinkhorn_arg = float(hc_sinkhorn_eps)
        post_arg = float(hc_post_mult)
        norm_arg = float(norm_eps)
        scale_arg = int(mxfp8 and scale_row_major)
        # Preserve the ordinary Tensor address and the original subclass/FakeTensor path.
        # Keep all 18 wrappers live; Uint8 already has trivial alignment1.
        tensor_type = torch.Tensor
        pointer_type = fx.Uint8
        wrap_pointer = flyc.from_c_void_p
        ordered = (wrap_pointer(pointer_type, residual.data_ptr(), assumed_align=1) if type(residual) is tensor_type else ptr_arg(residual, pointer_type), wrap_pointer(pointer_type, sublayer_out.data_ptr(), assumed_align=1) if type(sublayer_out) is tensor_type else ptr_arg(sublayer_out, pointer_type), wrap_pointer(pointer_type, post_mix.data_ptr(), assumed_align=1) if type(post_mix) is tensor_type else ptr_arg(post_mix, pointer_type), wrap_pointer(pointer_type, comb_mix.data_ptr(), assumed_align=1) if type(comb_mix) is tensor_type else ptr_arg(comb_mix, pointer_type), wrap_pointer(pointer_type, pre_mix.data_ptr(), assumed_align=1) if type(pre_mix) is tensor_type else ptr_arg(pre_mix, pointer_type), wrap_pointer(pointer_type, fn_packed.data_ptr(), assumed_align=1) if type(fn_packed) is tensor_type else ptr_arg(fn_packed, pointer_type), rows, 16, wrap_pointer(pointer_type, residual_out.data_ptr(), assumed_align=1) if type(residual_out) is tensor_type else ptr_arg(residual_out, pointer_type), wrap_pointer(pointer_type, post_out.data_ptr(), assumed_align=1) if type(post_out) is tensor_type else ptr_arg(post_out, pointer_type), wrap_pointer(pointer_type, comb_out.data_ptr(), assumed_align=1) if type(comb_out) is tensor_type else ptr_arg(comb_out, pointer_type), wrap_pointer(pointer_type, layer_input.data_ptr(), assumed_align=1) if type(layer_input) is tensor_type else ptr_arg(layer_input, pointer_type), wrap_pointer(pointer_type, next_pre.data_ptr(), assumed_align=1) if type(next_pre) is tensor_type else ptr_arg(next_pre, pointer_type), wrap_pointer(pointer_type, hc_scale.data_ptr(), assumed_align=1) if type(hc_scale) is tensor_type else ptr_arg(hc_scale, pointer_type), wrap_pointer(pointer_type, hc_base.data_ptr(), assumed_align=1) if type(hc_base) is tensor_type else ptr_arg(hc_base, pointer_type), wrap_pointer(pointer_type, norm_weight.data_ptr(), assumed_align=1) if type(norm_weight) is tensor_type else ptr_arg(norm_weight, pointer_type), wrap_pointer(pointer_type, partials.data_ptr(), assumed_align=1) if type(partials) is tensor_type else ptr_arg(partials, pointer_type), wrap_pointer(pointer_type, hc_base.data_ptr(), assumed_align=1) if type(hc_base) is tensor_type else ptr_arg(hc_base, pointer_type), hidden, rms_arg, pre_arg, sinkhorn_arg, post_arg, norm_arg, sinkhorn_repeat, rows, wrap_pointer(pointer_type, quant_out.data_ptr(), assumed_align=1) if type(quant_out) is tensor_type else ptr_arg(quant_out, pointer_type), wrap_pointer(pointer_type, quant_scale.data_ptr(), assumed_align=1) if type(quant_scale) is tensor_type else ptr_arg(quant_scale, pointer_type), scale_arg)
        # The fixed tuple already has the 29 user arguments. The normal
        # public path needs neither observer callbacks nor a nullcontext.
        _run_compiled(launcher, *ordered, current_stream_arg(residual.device))
        return
    assert len(ordered) == 29
    stream = current_stream_arg(residual.device)
    if _ARGUMENT_OBSERVER is not None:
        _ARGUMENT_OBSERVER(launcher, fields, pointers, scalars, ordered, stream)
    context = _UNTIMED_STORAGE_SCOPE(launcher, fields, pointers, scalars, ordered, stream) if (
        _UNTIMED_STORAGE_SCOPE is not None) else nullcontext()
    with context:
        # Use the stock normal executor. Never load a saved CO as a callable.
        _run_compiled(launcher, *ordered, stream)
