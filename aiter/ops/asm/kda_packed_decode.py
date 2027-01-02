# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import ctypes
import os

import torch

from aiter.jit.core import AITER_ASM_DIR
from aiter.ops.asm.asm_utils import (
    current_raw_stream,
    device_guard,
    get_function,
    launch_co,
    register_asm_custom_op,
)

_CO = os.path.join(AITER_ASM_DIR, "gfx942", "kda_packed_decode", "kda_packed_decode.co")
_NORM = {torch.bfloat16: "norm_bf16", torch.float32: "norm_fp32"}
_D = 128


class _Args(ctypes.Structure):
    _fields_ = [
        ("ptr", ctypes.c_void_p * 18),
        ("lower_bound", ctypes.c_float),
        ("scale", ctypes.c_float),
        ("norm_eps", ctypes.c_float),
        ("_pad", ctypes.c_uint32),
        ("stride", ctypes.c_int64 * 6),
    ]


assert ctypes.sizeof(_Args) == 208


def _rows(t: torch.Tensor, *shape: int) -> bool:
    if t.shape != shape:
        return False
    return t.shape[0] == 0 or t[0].is_contiguous()


def kda_packed_decode(
    mixed_qkv: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float | None,
    initial_state: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weight: torch.Tensor,
    out_gate: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    out: torch.Tensor,
) -> torch.Tensor:
    """One KDA decode step with bf16 states on gfx942: conv1d, recurrence, gated norm."""
    if torch.compiler.is_dynamo_compiling():
        _compiled_decode(
            mixed_qkv,
            g,
            beta,
            A_log,
            dt_bias,
            lower_bound,
            initial_state,
            ssm_state_indices,
            conv_state,
            conv_weight,
            out_gate,
            norm_weight,
            norm_eps,
            out,
        )
        return out
    n, h = g.shape[:2]
    dim = h * _D
    bf16 = (mixed_qkv, g, beta, initial_state, conv_state, out_gate, out)
    fp32 = (A_log, dt_bias, conv_weight)
    packed = (g, A_log, dt_bias, ssm_state_indices, conv_weight, norm_weight, out)
    if not (
        lower_bound is not None
        and all(t.dtype == torch.bfloat16 for t in bf16)
        and all(t.dtype == torch.float32 for t in fp32)
        and norm_weight.dtype in _NORM
        and ssm_state_indices.dtype == torch.int32
        and all(
            t.is_cuda and t.device == g.device
            for t in (*bf16, *fp32, norm_weight, ssm_state_indices)
        )
        and all(t.is_contiguous() for t in packed)
        and g.shape == out.shape == (n, h, _D)
        and _rows(mixed_qkv, n, 3 * dim)
        and _rows(beta, n, h)
        and _rows(out_gate, n, h, _D)
        and _rows(initial_state, initial_state.shape[0], h, _D, _D)
        and _rows(conv_state.transpose(-1, -2), conv_state.shape[0], 3, 3 * dim)
        and conv_weight.shape == (3, 4, dim)
        and (A_log.numel(), dt_bias.numel(), norm_weight.numel()) == (h, dim, _D)
        and ssm_state_indices.shape == (n,)
    ):
        raise RuntimeError(
            "KDA decode on gfx942 takes a bf16 state, head_dim 128, a packed fp32 "
            "[3, 4, H * 128] conv_weight, a lower_bound and packed rows; got state "
            f"{tuple(initial_state.shape)} {initial_state.dtype}, conv_weight "
            f"{tuple(conv_weight.shape)} {conv_weight.dtype}"
        )
    if n == 0:
        return out
    q, w, c = mixed_qkv.data_ptr(), conv_weight.data_ptr(), conv_state.data_ptr()
    args = _Args(
        ptr=(
            *(q + 2 * i * dim for i in range(3)),
            *(w + 16 * i * dim for i in range(3)),
            *(c + 2 * i * dim for i in range(3)),
            A_log.data_ptr(),
            g.data_ptr(),
            dt_bias.data_ptr(),
            beta.data_ptr(),
            out_gate.data_ptr(),
            norm_weight.data_ptr(),
            ssm_state_indices.data_ptr(),
            initial_state.data_ptr(),
            out.data_ptr(),
        ),
        lower_bound=lower_bound,
        scale=_D**-0.5,
        norm_eps=norm_eps,
        stride=(
            mixed_qkv.stride(0),
            beta.stride(0),
            out_gate.stride(0),
            conv_state.stride(0),
            initial_state.stride(0),
            dim,
        ),
    )
    dev = g.device.index
    with device_guard(dev):
        launch_co(
            get_function(_CO, f"kda_packed_decode_{_NORM[norm_weight.dtype]}", dev),
            (h, n, 1),
            (512, 1, 1),
            args,
            stream=current_raw_stream(dev),
        )
    return out


def _decode(
    mixed_qkv: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float | None,
    initial_state: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weight: torch.Tensor,
    out_gate: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    out: torch.Tensor,
) -> None:
    kda_packed_decode(
        mixed_qkv,
        g,
        beta,
        A_log,
        dt_bias,
        lower_bound,
        initial_state,
        ssm_state_indices,
        conv_state,
        conv_weight,
        out_gate,
        norm_weight,
        norm_eps,
        out,
    )


_compiled_decode = register_asm_custom_op(
    "kda_packed_decode",
    _decode,
    mutates_args=["initial_state", "conv_state", "out"],
)
