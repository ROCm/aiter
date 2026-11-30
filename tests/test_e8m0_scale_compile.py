# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU-only: ops that write an E8M0 scale, under torch.compile (inductor).

Each kernel is swapped for a CPU stand-in registered through the same
torch_compile_guard, so the op keeps the real schema: its tensors are mutable,
the scale included. Inductor does not decompose a mutating op whose mutated
input is float8_e8m0fnu; without the wrappers' uint8 view the compile fails
with "auto_functionalized_v2 was not removed".
"""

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


def _test_fused_qk_rmsnorm_group_quant_cpu_standin(
    q_out_quantized: Tensor | None = None,
    q_out_scale: Tensor | None = None,
    q: Tensor | None = None,
    q_weight: Tensor | None = None,
    q_epsilon: float = 1e-6,
    q_out_unquantized: Tensor | None = None,
    k_out: Tensor | None = None,
    q_res_out: Tensor | None = None,
    k: Tensor | None = None,
    k_weight: Tensor | None = None,
    k_epsilon: float | None = None,
    q_residual: Tensor | None = None,
    group_size: int = 128,
    transpose_scale: bool = False,
    gemma_norm: bool = False,
) -> None:
    """Writes every output the native MXFP8 mode writes, as plain bytes."""
    s = q.float() + q_residual.float()
    q_res_out.copy_(s)
    y = s * torch.rsqrt(s.pow(2).mean(-1, keepdim=True) + q_epsilon)
    y = y * (1.0 + q_weight.float())
    if q_out_unquantized is not None:
        q_out_unquantized.copy_(y)
    amax = y.view(y.shape[0], -1, group_size).abs().amax(-1).clamp_min(1e-10)
    codes = (torch.log2(amax).ceil() + 127).clamp(0, 254).to(torch.uint8)
    q_out_scale.view(torch.uint8).copy_(codes)
    values = (y * 16).round().to(torch.int32).bitwise_and(255).to(torch.uint8)
    q_out_quantized.view(torch.uint8).copy_(values)


_cpu_kernel = torch_compile_guard(device="cpu")(
    _test_fused_qk_rmsnorm_group_quant_cpu_standin
)


def _norm_quant(x, residual, weight, emit_bf16):
    out = torch.empty(x.shape, dtype=dtypes.fp8)
    scale = torch.empty((x.shape[0], x.shape[1] // 32), dtype=dtypes.fp8_e8m0)
    res_out = torch.empty_like(x)
    row = torch.empty_like(x) if emit_bf16 else None
    fqk.fused_qk_rmsnorm_group_quant(
        out,
        scale,
        x,
        weight,
        1e-6,
        q_out_unquantized=row,
        q_res_out=res_out,
        q_residual=residual,
        group_size=32,
        gemma_norm=True,
    )
    return (out, scale, res_out) + ((row,) if emit_bf16 else ())


@pytest.mark.parametrize("emit_bf16", [False, True])
def test_fused_qk_e8m0_scale_compiles_and_matches_eager(monkeypatch, emit_bf16):
    monkeypatch.setattr(fqk, "_fused_qk_rmsnorm_group_quant_kernel", _cpu_kernel)
    torch.manual_seed(0)
    x = torch.randn(4, 256, dtype=torch.bfloat16) * 3
    residual = torch.randn_like(x)
    weight = torch.randn(256, dtype=torch.bfloat16) * 0.1

    eager = _norm_quant(x, residual, weight, emit_bf16)
    torch._dynamo.reset()
    compiled = torch.compile(
        _norm_quant, backend="inductor", fullgraph=True, dynamic=False
    )(x, residual, weight, emit_bf16)

    assert eager[1].dtype == compiled[1].dtype == torch.float8_e8m0fnu
    assert len(compiled) == len(eager)
    for got, ref in zip(compiled, eager):
        assert torch.equal(got.view(torch.uint8), ref.view(torch.uint8))


def _test_inverse_rope_group_quant_cpu_standin(
    o: Tensor,
    x_fp8: Tensor,
    x_scale: Tensor,
    positions: Tensor,
    cos_cache: Tensor,
    sin_cache: Tensor,
    num_groups: int,
    quant_group_size: int = 128,
    scale_layout: int = 0,
) -> None:
    """Writes the row-layout values and scales as plain bytes (no rotation)."""
    v = o.float().reshape(o.shape[0], num_groups, -1)
    amax = v.unflatten(-1, (-1, quant_group_size)).abs().amax(-1).clamp_min(1e-10)
    codes = (torch.log2(amax).ceil() + 127).clamp(0, 254).to(torch.uint8)
    x_scale.view(torch.uint8).copy_(codes)
    values = (v * 16).round().to(torch.int32).bitwise_and(255).to(torch.uint8)
    x_fp8.view(torch.uint8).copy_(values)


_cpu_irgq_kernel = torch_compile_guard(device="cpu")(
    _test_inverse_rope_group_quant_cpu_standin
)


def test_inverse_rope_e8m0_scale_compiles_and_matches_eager(monkeypatch):
    monkeypatch.setattr(irgq, "_inverse_rope_group_quant_kernel", _cpu_irgq_kernel)
    torch.manual_seed(0)
    o = torch.randn(4, 8, 64, dtype=torch.bfloat16) * 3
    positions = torch.arange(4)
    cos = torch.randn(16, 32, dtype=torch.float32)
    sin = torch.randn(16, 32, dtype=torch.float32)

    def project(o, positions, cos, sin):
        # x_scale left to the op: it allocates the E8M0 buffer itself
        return irgq.inverse_rope_group_quant(
            o, positions, cos, sin, num_groups=2, quant_group_size=32
        )

    eager = project(o, positions, cos, sin)
    torch._dynamo.reset()
    compiled = torch.compile(
        project, backend="inductor", fullgraph=True, dynamic=False
    )(o, positions, cos, sin)

    assert eager[1].dtype == compiled[1].dtype == torch.float8_e8m0fnu
    for got, ref in zip(compiled, eager):
        assert torch.equal(got.view(torch.uint8), ref.view(torch.uint8))
