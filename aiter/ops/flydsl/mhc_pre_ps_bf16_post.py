# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Complete BF16 post PS replacement with the native ASM29 lower interface.

The main public caller owns validation, output allocation and scratch lifetime.
Pointer order, unread BF16 dummy pointers and runtime scalars match that caller.
The ordinary FlyDSL compiler builds the complete measured mnemonic schedule.
"""

from functools import cache, lru_cache
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from torch import Tensor


@lru_cache(maxsize=4096)
def _pointer_value(dtype, address):
    # PointerJitArg contains only this address, element type and alignment.
    # No Tensor, storage or stream lifetime is retained in the cache.
    from flydsl.compiler import from_c_void_p

    return from_c_void_p(dtype, address)


def _live_pointer(tensor, dtype):
    tensor_type = type(tensor)
    if tensor_type is torch.Tensor or tensor_type is torch.nn.Parameter:
        return _pointer_value(dtype, tensor.data_ptr())
    from aiter.ops.flydsl.kernels.tensor_shim import ptr_arg

    return ptr_arg(tensor, dtype)


@lru_cache(maxsize=128)
def _stream_value(raw_stream):
    import flydsl.expr as fx

    return fx.Stream(raw_stream)


@lru_cache(maxsize=1024)
def _pointer_tuple(dtype, addresses):
    # Only scalar addresses and their element type identify cached wrappers.
    # A later call rereads every Tensor's address; no Tensor/storage is retained.
    return tuple(_pointer_value(dtype, address) for address in addresses)


def _runtime_pointer_tuple(tensors, dtype):
    if all(type(t) is torch.Tensor or type(t) is torch.nn.Parameter for t in tensors):
        return _pointer_tuple(dtype, tuple(t.data_ptr() for t in tensors))
    # Preserve subclass and FakeTensor validation/pointer extraction.
    return tuple(_live_pointer(t, dtype) for t in tensors)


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
    assert (tile_tokens, mxfp8, has_post, identity_pre, cs, sinkhorn_repeat) == (64, False, True, False, 2, 20)
    rows, hc, hidden = residual.shape
    assert 384 <= rows <= 16384 and rows % 128 == 0 and hc == 4 and hidden == 5120
    assert residual.dtype == torch.bfloat16 and residual_out.data_ptr() != residual.data_ptr()
    assert pre_mix is not None and sublayer_out is not None and post_mix is not None and comb_mix is not None
    assert partials.dtype == torch.float32 and partials.is_contiguous()
    assert partials.storage_offset() == 0 and partials.numel() == 16 * rows * 33
    launcher, shim, byte = launch_plan(residual.device.index)
    pointers = _runtime_pointer_tuple((
        residual, sublayer_out, post_mix, comb_mix, pre_mix, fn_packed,
        residual_out, post_out, comb_out, layer_input, next_pre, hc_scale,
        hc_base, norm_weight, partials,
    ), byte)
    dummy = pointers[12]
    ordered = (
        pointers[0], pointers[1], pointers[2], pointers[3], pointers[4], pointers[5], rows, 16,
        pointers[6], pointers[7], pointers[8], pointers[9], pointers[10], pointers[11], dummy,
        pointers[13], pointers[14], dummy, hidden,
        float(rms_eps), float(hc_pre_eps), float(hc_sinkhorn_eps), float(hc_post_mult),
        float(norm_eps), sinkhorn_repeat, rows, dummy, dummy, 0,
    )
    stream = _stream_value(shim.current_raw_stream(residual.device))
    shim._run_compiled(launcher, *ordered, stream)
