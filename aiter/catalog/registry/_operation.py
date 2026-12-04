# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Generic, ParamSpec, TypeVar

from aiter.catalog.registry._common import (
    DeviceInfo,
    Func,
    _function_name,
    _key,
)
from aiter.catalog.registry._instance_names import instance_names
from aiter.catalog.registry._kernel import KERNEL_SEPARATOR, KernelEntry
from aiter.catalog.registry._operation_tests import Case, OperationTestsEntry

if TYPE_CHECKING:
    from aiter.catalog.testing.signatures import KernelTest, OpTest

P = ParamSpec("P")
R = TypeVar("R")
Input = TypeVar("Input")
Shape = TypeVar("Shape")
Instance = TypeVar("Instance")


def whole_output(op_input: Any, output: Any) -> Any:
    """The default ``canonical_outputs``: every part of the output is specified."""
    return output


@dataclass(frozen=True)
class OperationEntry(Generic[P, R, Input, Shape]):
    """A public aiter function, registered with ``register_operation``."""

    func: Callable[P, R]
    """The public function itself; its signature is the operation's contract."""

    run: Callable[[Input], R]
    """Calls ``func`` with the input's fields."""

    name: str
    """Unique among registered operations."""

    input_type: Callable[P, Input]
    """Builds the input from the operation's own arguments, so it shares the signature P."""

    shape_type: type[Shape]
    """The type of an input's shape, as kernels need it to say what they support."""

    input_to_shape: Callable[[Input], Shape]
    """The shape of an input."""

    reference: Callable[[Input], R]
    """What the operation computes, written independently of its kernels."""

    canonical_outputs: Callable[[Input, R], Any] = whole_output
    """The output with every region the contract leaves unspecified removed or
    normalised (padding, capacity past a valid count). Tests that compare an
    implementation's outputs with each other bit for bit compare these;
    ``compare_outputs`` receives raw outputs and may call it itself."""

    kernels: dict[str, KernelEntry[Any, Input, Shape, R]] = field(default_factory=dict)
    """The registered kernels, by name."""

    tests: OperationTestsEntry[Input, R, Any] | None = None
    """The tests the operation declared with ``operation_tests``, if any."""

    def register_kernel(
        self,
        func: Callable[..., Any],
        run: Callable[[Input, Instance], R],
        /,
        *,
        name: str | None = None,
        backend: str,
        instance_type: type[Instance],
        available_instances: Callable[[Shape, DeviceInfo], Iterable[Instance]],
    ) -> KernelEntry[Instance, Input, Shape, R]:
        # Fails here, at declaration, for an instance type without names.
        instance_names(instance_type)
        entry = KernelEntry(
            func,
            run,
            name or _function_name(func),
            self,
            backend,
            instance_type,
            available_instances,
        )
        if entry.name in self.kernels:
            raise ValueError(
                f"kernel {entry.name} is already registered for {self.name}"
            )
        if KERNEL_SEPARATOR in entry.name:
            raise ValueError(
                f"kernel name {entry.name!r} contains {KERNEL_SEPARATOR!r}, "
                "which separates it from instance names"
            )

        self.kernels[entry.name] = entry
        return entry

    def operation_tests(
        self,
        *,
        cases: Iterable[Case],
        compare_outputs: Callable[[Case, Input, R, R], None],
        kernel_tests: Sequence[KernelTest[Any, Case, Input, R]] = (),
        op_tests: Sequence[OpTest[Case, Input, R]] = (),
        max_instances: int | None = None,
        timeout: float | None = 900.0,
    ) -> OperationTestsEntry[Input, R, Case]:
        if self.tests is not None:
            raise ValueError(f"tests are already declared for {self.name}")

        entry = OperationTestsEntry(
            self,
            tuple(cases),
            compare_outputs,
            tuple(kernel_tests),
            tuple(op_tests),
            max_instances,
            timeout,
        )
        # The entry is frozen; tests are declared after the operation is registered.
        object.__setattr__(self, "tests", entry)
        return entry

    def instance_from_str(
        self, name: str
    ) -> tuple[KernelEntry[Any, Input, Shape, R], Any]:
        """The kernel and instance a stored instance name refers to."""
        prefix = name.partition(KERNEL_SEPARATOR)[0]
        kernel = self.kernels.get(prefix)
        if (
            kernel is not None
            and not instance_names(kernel.instance_type).identifies_kernel
        ):
            return kernel, kernel.instance_from_str(name)

        matches = []
        for candidate in self.kernels.values():
            if not instance_names(candidate.instance_type).identifies_kernel:
                continue
            try:
                matches.append((candidate, candidate.instance_from_str(name)))
            except (ValueError, KeyError):
                continue
        if len(matches) != 1:
            found = [k.name for k, _ in matches] or "no kernel"
            raise ValueError(f"{name!r} names an instance of {found} in {self.name}")
        return matches[0]

    def get_kernel(self, kernel: str | Func, /) -> KernelEntry[Any, Input, Shape, R]:
        key = _key(kernel)
        try:
            return self.kernels[key]
        except KeyError:
            raise ValueError(f"{key} is not a registered kernel for {self.name}")


AnyOperationEntry = OperationEntry[..., Any, Any, Any]
