# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Gated DeltaNet decode in one launch for gfx942; the arguments are those of ``fused_gdn_decode_qkvz``."""

import ctypes
import os

import torch

from aiter.jit.core import AITER_ASM_DIR
from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime
from aiter.ops.asm.asm_utils import (
    current_raw_stream,
    device_guard,
    get_function,
    launch_co,
)

_NAME = "fused_gdn_decode"
_CO = os.path.join(AITER_ASM_DIR, "gfx942", _NAME, f"{_NAME}.co")
_CUS = 304
_K_HEADS, _V_HEADS, _HEAD = 16, 64, 128
_QKV = (2 * _K_HEADS + _V_HEADS) * _HEAD
_QKVZ = _QKV + _V_HEADS * _HEAD


class _Args(ctypes.Structure):
    _fields_ = [
        (name, ctypes.c_void_p)
        for name in (
            "qkvz",
            "ba",
            "conv_state",
            "ssm_state",
            "indices",
            "query_start_loc",
            "conv_weight",
            "a_log",
            "dt_bias",
            "norm_weight",
            "out",
            "reserved0",
            "reserved1",
        )
    ] + [
        ("conv_slot_stride", ctypes.c_int64),
        ("ssm_slot_stride", ctypes.c_int64),
        ("scale", ctypes.c_float),
        ("norm_eps", ctypes.c_float),
        ("norm_rows", ctypes.c_int32),
        ("qkvz_stride", ctypes.c_int32),
        ("ba_stride", ctypes.c_int32),
        ("reserved2", ctypes.c_void_p),
        ("reserved3", ctypes.c_void_p),
    ]


def fused_gdn_decode_available() -> bool:
    return get_gfx_runtime() == "gfx942" and get_cu_num() == _CUS


def _norm_rows(tokens: int) -> int:
    rows = -(-_V_HEADS * tokens // (2 * _CUS))
    return 1 if rows <= 1 else 2 if rows == 2 else 4


def fused_gdn_decode_supported(
    projected_qkvz: torch.Tensor,
    projected_ba: torch.Tensor,
    conv_state: torch.Tensor,
    ssm_state: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor | None,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_weight: torch.Tensor,
    quant_dtype: torch.dtype | None = None,
    qkvz_layout: str = "flat",
    query_start_loc: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> tuple[bool, str]:
    if not fused_gdn_decode_available():
        return False, f"needs gfx942 with {_CUS} compute units"
    if qkvz_layout != "flat" or quant_dtype is not None or conv_bias is not None:
        return False, "needs the flat layout, BF16 output and no conv bias"
    if query_start_loc is None:
        return False, "query_start_loc is required"
    tokens, bf16 = projected_qkvz.shape[0], torch.bfloat16
    slots = ssm_state.shape[0]
    specs = {
        "projected_qkvz": (projected_qkvz, (tokens, _QKVZ), bf16),
        "projected_ba": (projected_ba, (tokens, 2 * _V_HEADS), bf16),
        "conv_state": (conv_state, (slots, _QKV, 3), bf16),
        "ssm_state": (ssm_state, (slots, _V_HEADS, _HEAD, _HEAD), torch.float32),
        "ssm_state_indices": (ssm_state_indices, (tokens,), torch.int32),
        "query_start_loc": (query_start_loc, (tokens + 1,), torch.int32),
        "conv_weight": (conv_weight, (_QKV, 4), bf16),
        "A_log": (A_log, (_V_HEADS,), torch.float32),
        "dt_bias": (dt_bias, (_V_HEADS,), bf16),
        "norm_weight": (norm_weight, (_HEAD,), bf16),
    }
    if out is not None:
        specs["out"] = (out, (tokens, _V_HEADS, _HEAD), bf16)
    strided = {
        "projected_qkvz": (1,),
        "projected_ba": (1,),
        "conv_state": (1, _QKV),
        "ssm_state": (_HEAD * _HEAD, _HEAD, 1),
    }
    device = projected_qkvz.device
    for name, (tensor, shape, dtype) in specs.items():
        if tuple(tensor.shape) != shape or tensor.dtype != dtype:
            got = f"{tensor.dtype} {tuple(tensor.shape)}"
            return False, f"{name} must be {dtype} {shape}, got {got}"
        if not tensor.is_cuda or tensor.device != device:
            return False, "every tensor must be on one GPU"
        if name in strided:
            dense = tensor.stride()[1:] == strided[name]
        else:
            dense = tensor.is_contiguous()
        if not dense:
            return False, f"{name} has unsupported strides {tensor.stride()}"
    return True, ""


def fused_gdn_decode(
    projected_qkvz: torch.Tensor,
    projected_ba: torch.Tensor,
    conv_state: torch.Tensor,
    ssm_state: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor | None,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    scale: float,
    norm_eps: float,
    quant_dtype: torch.dtype | None = None,
    qkvz_layout: str = "flat",
    query_start_loc: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, None, None]:
    ok, reason = fused_gdn_decode_supported(
        projected_qkvz,
        projected_ba,
        conv_state,
        ssm_state,
        ssm_state_indices,
        conv_weight,
        conv_bias,
        A_log,
        dt_bias,
        norm_weight,
        quant_dtype,
        qkvz_layout,
        query_start_loc,
        out,
    )
    if not ok:
        raise ValueError(f"fused_gdn_decode: {reason}")
    tokens, device = projected_qkvz.shape[0], projected_qkvz.device
    if out is None:
        out = projected_qkvz.new_empty(tokens, _V_HEADS, _HEAD)
    args = _Args(
        qkvz=projected_qkvz.data_ptr(),
        ba=projected_ba.data_ptr(),
        conv_state=conv_state.data_ptr(),
        ssm_state=ssm_state.data_ptr(),
        indices=ssm_state_indices.data_ptr(),
        query_start_loc=query_start_loc.data_ptr(),
        conv_weight=conv_weight.data_ptr(),
        a_log=A_log.data_ptr(),
        dt_bias=dt_bias.data_ptr(),
        norm_weight=norm_weight.data_ptr(),
        out=out.data_ptr(),
        conv_slot_stride=conv_state.stride(0),
        ssm_slot_stride=ssm_state.stride(0),
        scale=scale,
        norm_eps=norm_eps,
        norm_rows=_norm_rows(tokens),
        qkvz_stride=projected_qkvz.stride(0),
        ba_stride=projected_ba.stride(0),
    )
    with device_guard(device.index):
        launch_co(
            get_function(_CO, "fused_gdn_decode_gfx942_n4", device.index),
            (tokens * _K_HEADS, 1, 1),
            (512, 1, 1),
            args,
            stream=current_raw_stream(device.index),
        )
    return out, None, None
