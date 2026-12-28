# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Shared storage validation retained for the split primary.

The copied main112/S1 factories and dispatch have been removed. This
module retains the metadata helper imported by the main144 path.
"""

_MAIN112_ADDRESS_END = 1 << 64


def _main112_storage_contains(tensor):
    """Validate the metadata envelope without reading any device values."""
    if tensor.numel() == 0:
        return True
    if any(type(value) is not int or value < 0 for value in (*tensor.shape, *tensor.stride())):
        return False
    size = tensor.element_size()
    address = tensor.data_ptr()
    extent = 1 + sum((dim - 1) * stride for dim, stride in zip(tensor.shape, tensor.stride()))
    storage = tensor.untyped_storage()
    base = storage.data_ptr()
    return (0 < address < _MAIN112_ADDRESS_END and address % size == 0
            and base <= address <= address + extent * size <= base + storage.nbytes()
            and address + extent * size <= _MAIN112_ADDRESS_END)
