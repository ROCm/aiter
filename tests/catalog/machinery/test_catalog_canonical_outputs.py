# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Outputs with regions the contract leaves unspecified."""

from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch
from conftest import requires_built_aiter

requires_built_aiter()

from aiter.catalog import registry
from aiter.catalog.registry import NoTunables, _registry
from aiter.catalog.testing import standard_tests as st
from aiter.catalog.testing.pytest_class import to_pytest_class

TAIL = 4


@dataclass(frozen=True)
class PaddedInput:
    x: torch.Tensor


@dataclass(frozen=True)
class PaddedCase:
    n: int

    def make_input(self, *, seed: int, device: str) -> PaddedInput:
        return PaddedInput(torch.arange(self.n, dtype=torch.float32))


def padded(x: torch.Tensor) -> torch.Tensor:
    return torch.cat([x * 2, torch.zeros(TAIL)])


def leaves_garbage_in_the_padding(i: PaddedInput, _) -> torch.Tensor:
    return torch.cat([i.x * 2, torch.rand(TAIL)])


received: list[int] = []


def compare(case, op_input, actual, expected):
    received.append(actual.numel())
    n = op_input.x.numel()
    torch.testing.assert_close(actual[:n], expected[:n])


def register(monkeypatch, canonical_outputs):
    monkeypatch.setattr(_registry, "_operations", {})
    op = registry.register_operation(
        padded,
        lambda i: padded(i.x),
        input_type=PaddedInput,
        shape_type=int,
        input_to_shape=lambda i: i.x.numel(),
        reference=lambda i: padded(i.x),
        canonical_outputs=canonical_outputs,
    )
    kernel = op.register_kernel(
        leaves_garbage_in_the_padding,
        leaves_garbage_in_the_padding,
        backend="test",
        instance_type=NoTunables,
        available_instances=lambda shape, device: [NoTunables()],
    )
    tests = op.operation_tests(
        cases=[PaddedCase(8)],
        compare_outputs=compare,
        kernel_tests=[st.matches_reference, st.is_deterministic],
    )
    return kernel, to_pytest_class(tests, registry.DeviceInfo("gfx950", 256))()


def test_compare_outputs_receives_raw_outputs(monkeypatch):
    received.clear()
    kernel, suite = register(monkeypatch, lambda i, out: out[: i.x.numel()])
    suite.test_matches_reference(kernel, PaddedCase(8))
    assert received == [8 + TAIL]


def test_bit_exact_tests_compare_canonical_outputs(monkeypatch):
    kernel, suite = register(monkeypatch, lambda i, out: out[: i.x.numel()])
    suite.test_is_deterministic(kernel, PaddedCase(8))


def test_without_canonical_outputs_bit_exact_tests_compare_the_whole_output(
    monkeypatch,
):
    kernel, suite = register(monkeypatch, None)
    with pytest.raises(AssertionError, match="two launches"):
        suite.test_is_deterministic(kernel, PaddedCase(8))
