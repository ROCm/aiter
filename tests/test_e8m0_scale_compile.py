# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""E8M0 scale outputs remain writable under torch.compile."""

import pytest
import torch
from torch import Tensor

fqk = pytest.importorskip("aiter.ops.fused_qk_rmsnorm_group_quant")
irgq = pytest.importorskip("aiter.ops.inverse_rope_group_quant")
from aiter.jit.utils.torch_guard import torch_compile_guard
from aiter.utility import dtypes

pytestmark = pytest.mark.skipif(
    not hasattr(torch, "float8_e8m0fnu"), reason="needs torch.float8_e8m0fnu"
)

_SCALE_BYTE = 127


@torch_compile_guard(mutates_args=["scale"], device="cpu")
def _write_scale(scale: Tensor) -> None:
    """Minimal mutable custom op: only the scale argument matters here."""
    scale.view(torch.uint8).fill_(_SCALE_BYTE)


def _fused_kernel_stub(_out, scale, *_args, **_kwargs):
    _write_scale(scale)


def _inverse_kernel_stub(_o, _out, scale, *_args, **_kwargs):
    _write_scale(scale)


def _fused_model(x):
    out = torch.empty_like(x, dtype=dtypes.fp8)
    scale = torch.empty((x.shape[0], x.shape[1] // 32), dtype=dtypes.fp8_e8m0)
    fqk.fused_qk_rmsnorm_group_quant(
        out,
        scale,
        x,
        torch.ones(x.shape[1], dtype=x.dtype),
        group_size=32,
    )
    return scale


def _inverse_model(o, positions, cos, sin):
    s, h, head_dim = o.shape
    groups = 2
    width = h * head_dim // groups
    out = torch.empty((s, groups, width), dtype=dtypes.fp8)
    scale = torch.empty((s, groups, width // 32), dtype=dtypes.fp8_e8m0)
    return irgq.inverse_rope_group_quant(
        o,
        positions,
        cos,
        sin,
        num_groups=groups,
        quant_group_size=32,
        x_fp8=out,
        x_scale=scale,
    )[1]


def _compile_and_run(model, *args):
    torch._dynamo.reset()
    return torch.compile(model, backend="inductor", fullgraph=True, dynamic=False)(
        *args
    )


def _assert_scale_written(scale):
    assert scale.dtype == torch.float8_e8m0fnu
    assert torch.all(scale.view(torch.uint8) == _SCALE_BYTE)


def test_fused_qk_e8m0_scale_compiles(monkeypatch):
    monkeypatch.setattr(fqk, "_fused_qk_rmsnorm_group_quant_kernel", _fused_kernel_stub)
    _assert_scale_written(
        _compile_and_run(_fused_model, torch.randn(2, 64, dtype=torch.bfloat16))
    )


def test_inverse_rope_e8m0_scale_compiles(monkeypatch):
    monkeypatch.setattr(irgq, "_inverse_rope_group_quant_kernel", _inverse_kernel_stub)
    _assert_scale_written(
        _compile_and_run(
            _inverse_model,
            torch.randn(2, 2, 32, dtype=torch.bfloat16),
            torch.arange(2),
            torch.randn(4, 16),
            torch.randn(4, 16),
        )
    )
