# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What a ``torch_compile_guard`` wrapper owes its callers.

Two invariants, both about the wrapper rather than any kernel:

* A compiled op's public signature must be its own. ``torch_compile_guard``
  returns a ``(*args, **kwargs)`` closure, so without ``__wrapped__`` every
  ``@compile_ops`` function reports that as its signature. Anything reading the
  public surface sees no parameter names and no defaults -- including the kernel
  provider interface, which captures the signature as the op contract and cannot
  apply defaults it cannot see.
* An op that hands an E8M0 scale to a kernel must pass it as ``uint8``.
  Inductor treats ``float8_e8m0fnu`` as an unsupported dtype, so it skips any
  mutating-schema op carrying one -- in an argument or in a result -- and then
  fails with "auto_functionalized_v2 was not removed". ``@compile_ops`` leaves
  ``mutates_args`` at ``"unknown"``, which marks every tensor argument mutable,
  so this reaches any such op an E8M0 tensor is passed to.

Needs a built AITER, so it is not part of the CPU-only gate.
"""

from __future__ import annotations

import inspect

import pytest
import torch
from conftest import requires_built_aiter
from torch import Tensor

requires_built_aiter()

from aiter.jit.utils.torch_guard import torch_compile_guard
from aiter.utility import dtypes


def test_a_compiled_op_reports_its_own_parameters():
    from aiter.ops.rmsnorm import rmsnorm

    parameters = inspect.signature(rmsnorm).parameters

    assert list(parameters) == ["out", "input", "weight", "epsilon", "gemma_norm"]
    assert parameters["gemma_norm"].default is False


def test_legacy_schema_receives_explicit_mutations(monkeypatch):
    from torch._custom_op import impl

    from aiter.jit.utils.torch_guard import generate_schema
    from aiter.ops.rmsnorm import rmsnorm

    def legacy_schema(func, mutations):
        assert mutations == ["out"]
        return generate_schema(func, mutations)

    monkeypatch.delattr(torch.library, "infer_schema", raising=False)
    monkeypatch.setattr(impl, "infer_schema", legacy_schema, raising=False)
    torch_compile_guard(mutates_args=["out"])(rmsnorm.__wrapped__)


def test_a_compiled_op_can_be_routed_without_the_generic_binder():
    """The contract is only usable if a binder can be generated against it."""

    from aiter.ops.rmsnorm import rmsnorm
    from aiter.plugin import _build_canonicalizer, _canonicalizer_source

    contract = inspect.signature(rmsnorm)
    assert _canonicalizer_source(contract) is not None, (
        "a (*args, **kwargs) signature falls back to Signature.bind, which is "
        "sixty times more expensive and cannot apply the op's defaults"
    )

    canonicalize = _build_canonicalizer(contract)
    args, kwargs = canonicalize("out", "input", "weight", 1e-6)

    assert args == ("out", "input", "weight", 1e-6, False), "the default is applied"
    assert kwargs == {}


_SCALE_BYTE = 127

e8m0 = pytest.mark.skipif(
    not hasattr(torch, "float8_e8m0fnu"), reason="needs torch.float8_e8m0fnu"
)


@torch_compile_guard(mutates_args=["scale"], device="cpu")
def _write_scale(scale: Tensor) -> None:
    """Stands in for a kernel: the only argument that matters here is the scale."""
    scale.view(torch.uint8).fill_(_SCALE_BYTE)


def _compiled_scale(model, *args):
    torch._dynamo.reset()
    scale = torch.compile(model, backend="inductor", fullgraph=True, dynamic=False)(
        *args
    )
    assert scale.dtype == torch.float8_e8m0fnu
    assert torch.all(scale.view(torch.uint8) == _SCALE_BYTE)


@e8m0
def test_fused_qk_rmsnorm_group_quant_compiles_with_an_e8m0_scale(monkeypatch):
    from aiter.ops import fused_qk_rmsnorm_group_quant as fqk

    monkeypatch.setattr(
        fqk,
        "_fused_qk_rmsnorm_group_quant_kernel",
        lambda _out, scale, *_a, **_kw: _write_scale(scale),
    )
    # No kernel runs here, so the FP8 output needs no FP8 conversion hardware.
    monkeypatch.setattr(dtypes, "require_hw_fp8_cvt", lambda *_a, **_kw: None)

    def model(x):
        scale = torch.empty((2, 2), dtype=dtypes.fp8_e8m0)
        fqk.fused_qk_rmsnorm_group_quant(
            torch.empty_like(x, dtype=dtypes.fp8),
            scale,
            x,
            torch.ones(64, dtype=x.dtype),
            group_size=32,
        )
        return scale

    _compiled_scale(model, torch.randn(2, 64, dtype=torch.bfloat16))


@e8m0
def test_inverse_rope_group_quant_compiles_with_an_e8m0_scale(monkeypatch):
    from aiter.ops import inverse_rope_group_quant as irgq

    monkeypatch.setattr(
        irgq,
        "_inverse_rope_group_quant_kernel",
        lambda _o, _out, scale, *_a, **_kw: _write_scale(scale),
    )
    # No kernel runs here, so the FP8 output needs no FP8 conversion hardware.
    monkeypatch.setattr(dtypes, "require_hw_fp8_cvt", lambda *_a, **_kw: None)

    def model(o, positions, cos, sin):
        # Pass the buffers explicitly: omitting them routes to the v2 contract,
        # which declares mutates_args=[] and is therefore opaque to inductor,
        # so it never reaches the failing path. Allocating the scale inside the
        # graph does NOT make it safe.
        return irgq.inverse_rope_group_quant(
            o,
            positions,
            cos,
            sin,
            num_groups=2,
            quant_group_size=32,
            x_fp8=torch.empty((2, 2, 32), dtype=dtypes.fp8),
            x_scale=torch.empty((2, 2, 1), dtype=dtypes.fp8_e8m0),
        )[1]

    _compiled_scale(
        model,
        torch.randn(2, 2, 32, dtype=torch.bfloat16),
        torch.arange(2),
        torch.randn(4, 16),
        torch.randn(4, 16),
    )
