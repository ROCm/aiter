# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Tensor roles on operation inputs, and the standard tests that use them."""

from __future__ import annotations

import unittest
from dataclasses import dataclass

import pytest
import torch
from conftest import requires_built_aiter

requires_built_aiter()

from aiter.catalog import registry
from aiter.catalog.registry import (
    DeviceInfo,
    NoTunables,
    _registry,
    fields_with_roles,
    op_input_dataclass,
    tensor_field,
    tensor_roles,
)
from aiter.catalog.testing import standard_tests as st
from aiter.catalog.testing.pytest_class import to_pytest_class


@op_input_dataclass
class ScaleIntoInput:
    x: torch.Tensor
    factor: float = 2.0
    out: torch.Tensor | None = tensor_field("out", default=None)


@dataclass(frozen=True)
class ScaleIntoCase:
    n: int
    given_buffer: bool = True

    def make_input(self, *, seed: int, device: str) -> ScaleIntoInput:
        x = torch.arange(self.n, dtype=torch.float32)
        out = torch.empty(self.n) if self.given_buffer else None
        return ScaleIntoInput(x, 2.0, out)


def scale_into(
    x: torch.Tensor, factor: float = 2.0, out: torch.Tensor | None = None
) -> torch.Tensor:
    result = x * factor
    if out is None:
        return result
    return out.copy_(result)


def writes_its_buffer(i: ScaleIntoInput, _) -> torch.Tensor:
    return scale_into(i.x, i.factor, i.out)


def ignores_its_buffer(i: ScaleIntoInput, _) -> torch.Tensor:
    return i.x * i.factor


def writes_its_input(i: ScaleIntoInput, _) -> torch.Tensor:
    return scale_into(i.x.mul_(i.factor), 1.0, i.out)


def compare(case, op_input, actual, expected):
    torch.testing.assert_close(actual, expected)


DEFAULT_CASE = ScaleIntoCase(8)


def suite_for(monkeypatch, run, case=DEFAULT_CASE):
    monkeypatch.setattr(_registry, "_operations", {})
    op = registry.register_operation(
        scale_into,
        lambda i: scale_into(i.x, i.factor, i.out),
        input_type=ScaleIntoInput,
        shape_type=int,
        input_to_shape=lambda i: i.x.numel(),
        reference=lambda i: i.x * i.factor,
    )
    kernel = op.register_kernel(
        run,
        run,
        backend="test",
        instance_type=NoTunables,
        available_instances=lambda shape, device: [NoTunables()],
    )
    tests = op.operation_tests(
        cases=[case],
        compare_outputs=compare,
        kernel_tests=[
            st.leaves_inputs_unchanged,
            st.does_not_alias_inputs,
            st.writes_into_given_outputs,
        ],
    )
    return kernel, to_pytest_class(tests, DeviceInfo("gfx950", 256))()


def test_fields_without_a_role_are_inputs():
    assert tensor_roles(ScaleIntoInput) == {"x": "in", "factor": "in", "out": "out"}
    value = ScaleIntoCase(4).make_input(seed=0, device="cpu")
    assert fields_with_roles(value, ["out"]) == [value.out]


def test_a_role_on_a_field_that_is_not_a_tensor_is_rejected():
    with pytest.raises(TypeError, match="has the tensor role 'out'"):

        @op_input_dataclass
        class Wrong:
            factor: float = tensor_field("out", default=1.0)


def test_an_unknown_role_is_rejected():
    with pytest.raises(ValueError, match="is not one of"):
        tensor_field("output")  # ty: ignore[invalid-argument-type]


def test_a_kernel_that_writes_its_buffer_passes_every_test(monkeypatch):
    kernel, suite = suite_for(monkeypatch, writes_its_buffer)
    suite.test_leaves_inputs_unchanged(kernel, ScaleIntoCase(8))
    suite.test_does_not_alias_inputs(kernel, ScaleIntoCase(8))
    suite.test_writes_into_given_outputs(kernel, ScaleIntoCase(8))


def test_a_kernel_that_ignores_its_buffer_fails(monkeypatch):
    kernel, suite = suite_for(monkeypatch, ignores_its_buffer)
    with pytest.raises(AssertionError, match="not the output returned"):
        suite.test_writes_into_given_outputs(kernel, ScaleIntoCase(8))


def test_a_kernel_that_writes_an_input_fails(monkeypatch):
    kernel, suite = suite_for(monkeypatch, writes_its_input)
    with pytest.raises(AssertionError, match="wrote to its input"):
        suite.test_leaves_inputs_unchanged(kernel, ScaleIntoCase(8))


def test_a_case_without_a_buffer_skips_the_buffer_test(monkeypatch):
    case = ScaleIntoCase(8, given_buffer=False)
    kernel, suite = suite_for(monkeypatch, writes_its_buffer, case)
    with pytest.raises(unittest.SkipTest, match="no output buffer"):
        suite.test_writes_into_given_outputs(kernel, case)
