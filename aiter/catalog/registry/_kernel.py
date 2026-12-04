# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.


from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Generic, TypeVar

from aiter.catalog.registry._common import DeviceInfo
from aiter.catalog.registry._instance_names import instance_names

if TYPE_CHECKING:
    from aiter.catalog.registry._operation import OperationEntry

KERNEL_SEPARATOR = ":"

R = TypeVar("R")
Input = TypeVar("Input")
Shape = TypeVar("Shape")
Instance = TypeVar("Instance")


@dataclass(frozen=True)
class KernelEntry(Generic[Instance, Input, Shape, R]):
    """One backend implementation of an operation, registered with ``op.register_kernel``."""

    func: Callable[..., Any]
    """The kernel's own binding; it gives the kernel its default name."""

    # Taking the instance as a parameter pins Instance to instance_type; with
    # Instance only in yielded positions, mismatched available_instances widen it
    # to a union.
    run: Callable[[Input, Instance], R]
    """Launches the binding on the operation's input with one instance."""

    name: str
    """Unique within the operation; the prefix of stored instance names."""

    op: OperationEntry[..., R, Input, Shape]
    """The operation this kernel implements."""

    backend: str
    """Descriptive only, such as ``"hip"`` or ``"flydsl"``; not part of identity."""

    instance_type: type[Instance]
    """The type of one configuration of the kernel; ``NoTunables`` if there is none."""

    available_instances: Callable[[Shape, DeviceInfo], Iterable[Instance]]
    """The instances the kernel supports for a shape on a device; never compiles, may over-claim."""

    def instance_to_str(self, instance: Instance) -> str:
        """The name tuned configuration files store ``instance`` under.

        ``kernel:instance``, or the kernel's name alone for an instance whose
        name is empty; the instance type's own name when it identifies the
        kernel already.
        """
        names = instance_names(self.instance_type)
        text = names.to_str(instance)
        if names.identifies_kernel:
            return text
        return f"{self.name}{KERNEL_SEPARATOR}{text}" if text else self.name

    def instance_from_str(self, name: str) -> Instance:
        names = instance_names(self.instance_type)
        if names.identifies_kernel:
            return names.from_str(name)

        kernel, _, text = name.partition(KERNEL_SEPARATOR)
        if kernel != self.name:
            raise ValueError(f"{name!r} names kernel {kernel!r}, not {self.name!r}")
        return names.from_str(text)


AnyKernelEntry = KernelEntry[Any, Any, Any, Any]
