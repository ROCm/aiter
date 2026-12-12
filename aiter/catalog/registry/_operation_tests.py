# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Generic, Protocol, TypeVar

if TYPE_CHECKING:
    from aiter.catalog.registry._common import DeviceInfo
    from aiter.catalog.registry._operation import OperationEntry
    from aiter.catalog.testing.signatures import KernelTest, OpTest

R = TypeVar("R")
Input = TypeVar("Input")
Input_co = TypeVar("Input_co", covariant=True)


class OperationCase(Protocol[Input_co]):
    def make_input(self, *, seed: int, device: str) -> Input_co: ...


# A bound cannot mention Input, so make_input's result is not tied to the
# operation's input statically; the test runner checks it instead.
Case = TypeVar("Case", bound=OperationCase[Any])


@dataclass(frozen=True)
class OperationTestsEntry(Generic[Input, R, Case]):
    """The tests an operation opts into and what they judge outputs against."""

    op: OperationEntry[..., R, Input, Any]
    """The operation under test."""

    cases: tuple[Case, ...]
    """The inputs to test with; each makes an input with ``make_input``."""

    compare_outputs: Callable[[Case, Input, R, R], None]
    """``compare_outputs(case, op_input, actual, expected)`` raises unless the raw
    ``actual`` is acceptable given the reference's raw ``expected``."""

    kernel_tests: tuple[KernelTest[Any, Case, Input, R], ...]
    """Run against every kernel, once per available instance."""

    op_tests: tuple[OpTest[Case, Input, R], ...]
    """Run against the public operation."""

    max_instances: int | None
    """How many of a kernel's instances to test per case, evenly spaced; None for all."""

    timeout: float | None
    """Seconds one test may take, first-call compilation included, before the
    process is ended; None for no limit."""

    def to_pytest_class(self, device: DeviceInfo) -> type:
        """See ``aiter.catalog.testing.pytest_class.to_pytest_class``."""
        # Imported here so the registry does not import pytest.
        from aiter.catalog.testing.pytest_class import to_pytest_class

        return to_pytest_class(self, device)
