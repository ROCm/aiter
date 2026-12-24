# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Complete MXFP8 nopost HIP-large leaf with a prevalidated native raw31 lower.

The shared public caller keeps its Tensor/workspace validation and native raw31
call. Select this lower only after the live eager/CU256 gate succeeds. The lower
does not repeat Tensor, capture or device-context validation, allocate scratch,
reset counters, or cache the current Stream.
"""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor

ACTIVE97_ROWS = frozenset((3200, 3456, 3584, 3712, 3840, 3968, 4096, 4224, 4352, 4480, 4608, 4736, 4864, 4992, 5120, 5248, 5376, 5504, 5632, 5760, 5888, 6016, 6144, 6272, 6400, 6528, 6656, 6784, 6912, 7040, 7296, 7424, 7552, 7680, 7808, 7936, 8064, 8192, 8320, 8448, 8576, 8704, 8832, 8960, 9088, 9216, 9344, 9472, 9600, 9856, 9984, 10112, 10240, 10368, 10496, 10624, 10752, 11136, 11264, 11392, 11520, 11648, 11776, 11904, 12032, 12160, 12288, 12416, 12544, 12800, 12928, 13056, 13184, 13312, 13440, 13696, 13824, 13952, 14080, 14208, 14336, 14464, 14592, 14720, 14848, 14976, 15104, 15232, 15360, 15488, 15616, 15744, 15872, 16000, 16128, 16256, 16384))
USER_EXCLUDED_ROWS = frozenset((9728, 11008, 13568))
HIDDEN = 5120
HC = 4
NATIVE_CU = 256
RAW31_NAMES = (
    'residual_out', 'post_out', 'comb_out', 'layer_input', 'quant_out', 'quant_scale',
    'next_pre', 'residual', 'fn_packed', 'hc_scale', 'hc_base', 'pre_mix',
    'sublayer_out', 'post_mix', 'comb_mix', 'norm_weight', 'partials', 'counters',
    'rms_eps', 'hc_pre_eps', 'hc_sinkhorn_eps', 'hc_post_mult', 'norm_eps',
    'sinkhorn_repeat', 'split_k', 'has_post', 'identity_pre', 'variant', 'mxfp8',
    'res_preshuffle', 'scale_row_major',
)
_PACKED_ARGUMENT_OBSERVER = None


def supports_mhc_pre_hip_large_metadata(
    *, rows, hc, hidden, arch, compute_units, actual_capture_active,
    current_device_is_target, workspace_is_none, w_preshuffle_bf16,
    explicit_pre_mix, explicit_norm_weight, has_post, identity_pre, mxfp8,
    res_preshuffle, scale_row_major, sinkhorn_repeat, rms_eps, hc_pre_eps,
    hc_sinkhorn_eps, hc_post_mult, norm_eps,
):
    """Pure gate for an already validated public Tensor contract.

    ``actual_capture_active`` must come from the live current stream on the
    target device, rather than a recorded mode label. Hardware values may be
    cached by device; capture state must be observed for every public call.
    """
    return (
        type(rows) is int and rows in ACTIVE97_ROWS
        and hc == HC and hidden == HIDDEN and arch == 'gfx1250'
        and compute_units == NATIVE_CU and current_device_is_target
        and actual_capture_active is False and workspace_is_none
        and w_preshuffle_bf16 is True and explicit_pre_mix and explicit_norm_weight
        and not has_post and not identity_pre and mxfp8 is True
        and not res_preshuffle and scale_row_major is True
        and sinkhorn_repeat == 20 and rms_eps == norm_eps == 1e-20
        and hc_pre_eps == hc_sinkhorn_eps == 1e-6 and hc_post_mult == 2.0
    )


@cache
def cached_device_scope(device_index):
    """Read architecture and CU once for each logical device, without a guard."""
    import torch
    from aiter.jit.utils.chip_info import get_gfx_runtime
    props = torch.cuda.get_device_properties(device_index)
    return get_gfx_runtime(), props.multi_processor_count


def supports_mhc_pre_hip_large(
    residual: Tensor, pre_mix: Tensor | None, sinkhorn_repeat: int,
    has_post: bool, identity_pre: bool, mxfp8: bool,
    res_preshuffle: bool, scale_row_major: bool,
    *, rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult, norm_eps,
    workspace_is_none, w_preshuffle_bf16, explicit_norm_weight,
):
    """Convenience gate when the caller has not already observed capture/hardware.

    The shared caller can use the metadata gate with its existing validated
    shape, cached hardware and live capture observation to avoid duplicate work.
    """
    import torch
    if (
        not residual.is_cuda or residual.ndim != 3
        or residual.dtype != torch.bfloat16 or not residual.is_contiguous()
        or type(residual).__name__ == 'FakeTensor'
        or 'fake_tensor' in type(residual).__module__
    ):
        return False
    rows, hc, hidden = residual.shape
    if rows not in ACTIVE97_ROWS or hc != HC or hidden != HIDDEN:
        return False
    if (
        pre_mix is None or not pre_mix.is_cuda or pre_mix.device != residual.device
        or pre_mix.dtype != torch.float32 or pre_mix.shape != (rows, HC)
        or not pre_mix.is_contiguous()
    ):
        return False
    device = residual.device.index
    # Check the actual current device before the capture API, without entering
    # a torch.cuda.device context. Other current-device callers keep native.
    if device is None or torch.cuda.current_device() != device:
        return False
    capturing = torch.cuda.is_current_stream_capturing()
    if capturing:
        return False
    arch, cus = cached_device_scope(device)
    return supports_mhc_pre_hip_large_metadata(
        rows=rows, hc=hc, hidden=hidden, arch=arch, compute_units=cus,
        actual_capture_active=capturing, current_device_is_target=True,
        workspace_is_none=workspace_is_none, w_preshuffle_bf16=w_preshuffle_bf16,
        explicit_pre_mix=True, explicit_norm_weight=explicit_norm_weight,
        has_post=has_post, identity_pre=identity_pre, mxfp8=mxfp8,
        res_preshuffle=res_preshuffle, scale_row_major=scale_row_major,
        sinkhorn_repeat=sinkhorn_repeat, rms_eps=rms_eps, hc_pre_eps=hc_pre_eps,
        hc_sinkhorn_eps=hc_sinkhorn_eps, hc_post_mult=hc_post_mult, norm_eps=norm_eps,
    )


def native_body_tail(rows):
    """Frozen variant19/split1 body-tail rule for the validated CU256 scope."""
    if rows not in ACTIVE97_ROWS:
        raise ValueError('MXFP8 nopost HIP-large rows are outside the accepted eager scope')
    blocks = (rows + 15) // 16
    rest = blocks % NATIVE_CU if blocks > NATIVE_CU else 0
    split = next((value for value in (32, 16, 8, 4, 2)
                  if rest > 0 and rest * value <= NATIVE_CU), 0)
    body = blocks - rest if split else blocks
    return body * 16 if split else rows, split


@cache
def _launch_plan(device, rows):
    tail_token0, tail_split = native_body_tail(rows)
    from .kernels.mhc_pre_hip_large import build_hip_large
    return build_hip_large(device, tail_split), tail_token0


def prepare_specialization(device, tail_split):
    """Build one of the six factory launchers for fresh CPU/AOT validation."""
    if tail_split not in (0, 2, 4, 8, 16, 32):
        raise ValueError('Unsupported HIP-large tail specialization')
    from .kernels.mhc_pre_hip_large import build_hip_large
    return build_hip_large(device, tail_split)


def argument_observer_active():
    return _PACKED_ARGUMENT_OBSERVER is not None


def set_untimed_argument_observer(observer):
    """Observe the real ordered launch in untimed validation only."""
    global _PACKED_ARGUMENT_OBSERVER
    assert observer is None or callable(observer)
    if observer is not None:
        assert _PACKED_ARGUMENT_OBSERVER is None
    _PACKED_ARGUMENT_OBSERVER = observer


def main_hip_packed_launch_prevalidated(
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
    """Preserve native HIP31 inputs and emit one HIP30/192B packed launch."""
    import flydsl.expr as fx
    from .kernels import mhc_pre_hip_large as math
    from .kernels.tensor_shim import _run_compiled, current_stream_arg, ptr_arg

    # These scalar preconditions do not repeat public Tensor/capture checks.
    assert (variant, split_k, has_post, identity_pre, mxfp8,
            res_preshuffle, scale_row_major, sinkhorn_repeat) == (
                19, 1, False, False, True, False, True, 20)
    rows, _, hidden = residual.shape
    launcher, tail_token0 = _launch_plan(residual.device.index, rows)
    residual_pointer = ptr_arg(residual, fx.Uint8)
    base_pointer = ptr_arg(hc_base, fx.Uint8)
    ordered = (
        residual_pointer, residual_pointer, base_pointer, base_pointer,
        ptr_arg(pre_mix, fx.Uint8), ptr_arg(fn_packed, fx.Uint8), rows, split_k,
        ptr_arg(residual_out, fx.Uint8), ptr_arg(post_out, fx.Uint8),
        ptr_arg(comb_out, fx.Uint8), ptr_arg(layer_input, fx.Uint8),
        ptr_arg(next_pre, fx.Uint8), ptr_arg(hc_scale, fx.Uint8), base_pointer,
        ptr_arg(norm_weight, fx.Uint8), ptr_arg(partials, fx.Uint8),
        ptr_arg(counters, fx.Uint8), hidden, float(rms_eps), float(hc_pre_eps),
        float(hc_sinkhorn_eps), float(hc_post_mult), float(norm_eps),
        sinkhorn_repeat, tail_token0, ptr_arg(quant_out, fx.Uint8),
        ptr_arg(quant_scale, fx.Uint8), int(scale_row_major), 0,
    )
    stream = current_stream_arg(residual.device)
    observer = _PACKED_ARGUMENT_OBSERVER
    if observer is not None:
        pointers = {
            'residual': residual, 'sublayer': residual, 'post_mix': hc_base,
            'comb_mix': hc_base, 'pre_mix': pre_mix, 'fn_packed': fn_packed,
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
            'tail_token0': tail_token0, 'scale_row_major': int(scale_row_major),
            'map_xcds': 0,
        }
        observer(launcher, math.MAIN_FIELDS, pointers, scalars, ordered, stream)
    _run_compiled(launcher, *ordered, stream)


# The shared caller should select the prevalidated symbol after its gate.
# This alias retains the conventional raw31 leaf name for existing adapters.
main_hip_packed_launch = main_hip_packed_launch_prevalidated
