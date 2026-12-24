# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Full raw31 public lower to independent historical HIP30 device arguments.

The public caller retains validation, output allocation, scratch selection,
alias handling and the current-stream contract. This bridge covers the real
106 HIP source signatures, including all 100 large rows. Capture uses the same
prewarmed specialization and workspace, with no eager-only dispatch gate.
"""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING

from .main_contract_device import device_attributes

if TYPE_CHECKING:
    from torch import Tensor

RAW31_NAMES = (
    "residual_out", "post_out", "comb_out", "layer_input", "quant_out", "quant_scale",
    "next_pre", "residual", "fn_packed", "hc_scale", "hc_base", "pre_mix", "sublayer_out",
    "post_mix", "comb_mix", "norm_weight", "partials", "counters", "rms_eps", "hc_pre_eps",
    "hc_sinkhorn_eps", "hc_post_mult", "norm_eps", "sinkhorn_repeat", "split_k", "has_post",
    "identity_pre", "variant", "mxfp8", "res_preshuffle", "scale_row_major",
)
GPU30_NAMES = (
    "residual", "sublayer", "post_mix", "comb_mix", "pre_mix", "fn_packed", "tokens",
    "split_arg", "residual_out", "post_out", "comb_out", "layer_input", "next_pre",
    "hc_scale", "hc_base", "norm_weight", "partials", "counters", "hidden_arg", "rms_eps",
    "pre_eps", "sinkhorn_eps", "post_mult", "norm_eps", "sinkhorn_repeat", "tail_token0",
    "quant_out", "quant_scale", "scale_row_major", "map_xcds",
)
GPU30_OFFSETS = (0, 8, 16, 24, 32, 40, 48, 52, 56, 64, 72, 80, 88, 96,
                 104, 112, 120, 128, 136, 140, 144, 148, 152, 156, 160, 164,
                 168, 176, 184, 188)
GPU30_SIZES = (8,) * 6 + (4, 4) + (8,) * 10 + (4,) * 8 + (8, 8, 1, 4)
_UNTIMED_OBSERVER = None


def supports_metadata(*, rows, hidden, arch, cus, xccs, has_post, identity_pre,
                       mxfp8, scale_row_major, res_preshuffle, sinkhorn_repeat,
                       w_preshuffle_bf16=True):
    """Call after original public validation and original ASM availability.

    No mode, workspace-presence or positive epsilon restriction is added to
    the historical HIP domain. The caller still owns its workspace validation.
    """
    if not (arch == "gfx1250" and cus == 256 and xccs > 0 and hidden == 5120
            and w_preshuffle_bf16 and not res_preshuffle and not identity_pre
            and type(sinkhorn_repeat) is int and sinkhorn_repeat == 20):
        return False
    if rows in (1152, 1280):
        return (has_post and ((mxfp8 and scale_row_major) or
                             (not mxfp8 and not scale_row_major))) or (
                                 not has_post and mxfp8 and scale_row_major)
    return (3200 <= rows <= 16384 and rows % 128 == 0 and not has_post
            and mxfp8 and scale_row_major)


def native_split3_map(rows, split, xccs, cus):
    """Historical C++ plain/ragged split padding and map_xcds value."""
    grid = ((rows + 15) // 16) * split
    if xccs > 1:
        unit = xccs * split
        padded = (grid + unit - 1) // unit * unit
        if padded <= cus:
            grid = padded
        elif 5120 % (64 * split):
            even = (grid + xccs - 1) // xccs * xccs
            if even <= cus:
                grid = even
        if grid % xccs == 0:
            return xccs, grid
    return 0, grid


def native_body_tail(rows, cus):
    """Historical LARGE_VARIANT first-fitting distributed tail split."""
    blocks = (rows + 15) // 16
    rest = blocks % cus if blocks > cus else 0
    tail = next((s for s in (32, 16, 8, 4, 2) if rest and rest * s <= cus), 0)
    body = blocks - rest if tail else blocks
    return (body * 16 if tail else rows), tail


@cache
def prepare_specialization(device, has_post, mxfp8, tail_split=0):
    if not has_post and tail_split >= 0:
        from .kernels.mhc_pre_hip_large import build_hip_large
        return build_hip_large(device, tail_split)
    if not has_post:
        from .kernels.mhc_pre_hip_split3 import build_main_split3
        return build_main_split3(device)
    if mxfp8:
        from .kernels.mhc_hip_split3 import build_main_full_physical30
        return build_main_full_physical30(device, 5120, 20, True, True, False, True, 3)
    from .kernels.mhc_pre_hip_bf16_post import build_main_full_packed192
    return build_main_full_packed192(device, 5120, 20, False, True, False, True, 1)


@cache
def _plan(device, rows, has_post, mxfp8):
    xccs, cus, _ = device_attributes(device)
    if cus != 256:
        raise ValueError("The complete HIP contract requires the selected CU256 specialization")
    if rows in (1152, 1280):
        mapping, grid = native_split3_map(rows, 3, xccs, cus)
        return prepare_specialization(device, has_post, mxfp8, -1), rows, mapping, grid
    first, tail = native_body_tail(rows, cus)
    grid = first // 16 + ((rows + 15) // 16 - first // 16) * tail if tail else (rows + 15) // 16
    return prepare_specialization(device, False, True, tail), first, 0, grid


def set_untimed_argument_observer(observer):
    global _UNTIMED_OBSERVER
    if observer is not None and _UNTIMED_OBSERVER is not None:
        raise RuntimeError("An HIP argument observer is already installed")
    _UNTIMED_OBSERVER = observer


def main_hip_contract_launch(
    residual_out: Tensor, post_out: Tensor, comb_out: Tensor, layer_input: Tensor,
    quant_out: Tensor, quant_scale: Tensor, next_pre: Tensor, residual: Tensor,
    fn_packed: Tensor, hc_scale: Tensor, hc_base: Tensor, pre_mix: Tensor,
    sublayer_out: Tensor, post_mix: Tensor, comb_mix: Tensor, norm_weight: Tensor,
    partials: Tensor, counters: Tensor, rms_eps: float, hc_pre_eps: float,
    hc_sinkhorn_eps: float, hc_post_mult: float, norm_eps: float,
    sinkhorn_repeat: int, split_k: int, has_post: bool, identity_pre: bool,
    variant: int, mxfp8: bool, res_preshuffle: bool, scale_row_major: bool,
) -> None:
    """Use only after the normal public/native HIP classification succeeds."""
    import flydsl.expr as fx
    from .kernels.tensor_shim import _run_compiled, current_stream_arg, ptr_arg

    rows, hc, hidden = residual.shape
    xccs, cus, _ = device_attributes(residual.device.index)
    if hc != 4 or not supports_metadata(
        rows=rows, hidden=hidden, arch="gfx1250", cus=cus, xccs=xccs,
        has_post=has_post, identity_pre=identity_pre, mxfp8=mxfp8,
        scale_row_major=scale_row_major, res_preshuffle=res_preshuffle,
        sinkhorn_repeat=sinkhorn_repeat,
    ):
        raise ValueError("Raw31 call lies outside the complete HIP contract specialization")
    expected = (23, 3) if rows in (1152, 1280) else (19, 1)
    if (variant, split_k) != expected:
        raise ValueError(f"Historical HIP variant/split expected {expected}, got {(variant, split_k)}")
    launcher, tail_token0, mapping, native_grid = _plan(residual.device.index, rows, has_post, mxfp8)
    # The normal caller already forwards the historical dummy tensor addresses.
    # Preserve every supplied raw pointer, including unused BF16 quant pointers.
    pointers = {"residual": residual, "sublayer": sublayer_out, "post_mix": post_mix,
                "comb_mix": comb_mix, "pre_mix": pre_mix, "fn_packed": fn_packed,
                "residual_out": residual_out, "post_out": post_out, "comb_out": comb_out,
                "layer_input": layer_input, "next_pre": next_pre, "hc_scale": hc_scale,
                "hc_base": hc_base, "norm_weight": norm_weight, "partials": partials,
                "counters": counters, "quant_out": quant_out, "quant_scale": quant_scale}
    scalars = {"tokens": rows, "split_arg": split_k, "hidden_arg": hidden,
               "rms_eps": float(rms_eps), "pre_eps": float(hc_pre_eps),
               "sinkhorn_eps": float(hc_sinkhorn_eps), "post_mult": float(hc_post_mult),
               "norm_eps": float(norm_eps), "sinkhorn_repeat": sinkhorn_repeat,
               "tail_token0": tail_token0, "scale_row_major": int(scale_row_major),
               "map_xcds": mapping}
    ordered = tuple(ptr_arg(pointers[name], fx.Uint8) if name in pointers else scalars[name]
                    for name in GPU30_NAMES)
    stream = current_stream_arg(residual.device)
    if _UNTIMED_OBSERVER is not None:
        _UNTIMED_OBSERVER(launcher, GPU30_NAMES, pointers, scalars, ordered, stream,
                          {"native_grid": native_grid, "raw31": RAW31_NAMES})
    _run_compiled(launcher, *ordered, stream)
