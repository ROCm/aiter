# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Every instance a registered kernel offers has a name that reads back as itself.

Names are distinct across all kernels of an operation, so a name alone finds
its kernel and instance.

Instances are collected from each kernel's available_instances for every case
of its operation, on every known architecture, with inputs built on the CPU.
"""

from __future__ import annotations

import pytest
from conftest import requires_built_aiter

requires_built_aiter()

from aiter.catalog import registry
from aiter.catalog.registry import DeviceInfo
from aiter.jit.utils.build_targets import GFX_CU_NUMS_MAP

OPS = [op for op in registry.operations() if op.tests is not None]
KERNELS = [kernel for op in OPS for kernel in op.kernels.values()]
DEVICES = [
    DeviceInfo(arch, cu_num) for arch, cus in GFX_CU_NUMS_MAP.items() for cu_num in cus
]


def _available_instances(kernel) -> list:
    op = kernel.op
    instances = []
    for case in op.tests.cases:
        try:
            op_input = case.make_input(seed=0, device="cpu")
        except (RuntimeError, AssertionError) as e:
            pytest.skip(f"{case} cannot build its input on the CPU: {e}")
        shape = op.input_to_shape(op_input)
        for device in DEVICES:
            instances.extend(kernel.available_instances(shape, device))
    return instances


@pytest.mark.parametrize(
    "kernel", KERNELS, ids=[f"{k.op.name}-{k.name}" for k in KERNELS]
)
def test_instance_names_round_trip(kernel):
    for instance in _available_instances(kernel):
        name = kernel.instance_to_str(instance)
        assert kernel.instance_from_str(name) == instance, (name, instance)
        assert kernel.op.instance_from_str(name) == (kernel, instance), name


@pytest.mark.parametrize("op", OPS, ids=[op.name for op in OPS])
def test_instance_names_are_distinct_across_the_operation(op):
    seen: dict[str, tuple[str, object]] = {}
    for kernel in op.kernels.values():
        for instance in _available_instances(kernel):
            owner = (kernel.name, instance)
            name = kernel.instance_to_str(instance)
            assert (
                seen.setdefault(name, owner) == owner
            ), f"{seen[name]} and {owner} are both named {name!r}"
