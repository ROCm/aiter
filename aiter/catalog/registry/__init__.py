# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The catalog of aiter operations and the kernels that implement them.

Importing ``aiter.catalog`` registers every declaration module listed here.
``aiter`` itself does not import it, so nothing on the hot path depends on it.
"""

from ._common import DeviceInfo, NoTunables, Unsupported
from ._input import (
    TensorRole,
    fields_with_roles,
    op_input_dataclass,
    tensor_field,
    tensor_roles,
)
from ._instance_names import InstanceNames, instance_names
from ._kernel import AnyKernelEntry, KernelEntry
from ._operation import AnyOperationEntry, OperationEntry
from ._operation_tests import OperationCase, OperationTestsEntry
from ._registry import (
    get_operation,
    operations,
    register_operation,
)

__all__ = [
    "AnyKernelEntry",
    "AnyOperationEntry",
    "DeviceInfo",
    "InstanceNames",
    "KernelEntry",
    "NoTunables",
    "OperationCase",
    "OperationEntry",
    "OperationTestsEntry",
    "TensorRole",
    "Unsupported",
    "fields_with_roles",
    "get_operation",
    "instance_names",
    "op_input_dataclass",
    "operations",
    "register_operation",
    "tensor_field",
    "tensor_roles",
]
