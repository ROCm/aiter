# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Normal package bridge for the complete unsplit H64 OPUS primary.

The enclosing route must retain its existing architecture/entry gate and the
original split helper's actual S1 decision. This bridge adds no tuning env.
"""

import torch

from .sparse_mla_main112_s1_launch import (
    _launch_main112_s1_validated,
    _validated_main112_s1_metadata,
    can_use_sparse_mla_main112_s1,
    sparse_mla_main112_s1_fwd,
    sparse_mla_main112_s1_native_fwd,
)

# Preserve the existing bridge's exported ten-argument name without a wrapper.
native_h64_main112_s1_fwd = sparse_mla_main112_s1_fwd


def try_prefill(
    query,
    prefix,
    prefix_ids,
    prefix_ptr,
    extend,
    extend_ids,
    extend_ptr,
    sink,
    output,
    scale,
):
    """Check once, then launch under the normal route's existing device guard.

    A structural miss returns None for the original native fallthrough.
    """
    addresses = []
    metadata = _validated_main112_s1_metadata(
        query,
        prefix,
        prefix_ids,
        prefix_ptr,
        extend,
        extend_ids,
        extend_ptr,
        sink,
        output,
        scale,
        _launch_addresses=addresses,
    )
    if metadata is None:
        return None
    if output is None:
        output = torch.empty_like(query)
        addresses[4] = output.data_ptr()
    _launch_main112_s1_validated(
        query,
        prefix,
        prefix_ids,
        prefix_ptr,
        extend,
        extend_ids,
        extend_ptr,
        sink,
        output,
        scale,
        metadata=metadata,
        _launch_addresses=addresses,
    )
    return output


def _try_prefill_query_validated(
    query,
    prefix,
    prefix_ids,
    prefix_ptr,
    extend,
    extend_ids,
    extend_ptr,
    sink,
    output,
    scale,
    *,
    query_metadata,
):
    """Private normal route entry after its existing query gate and device guard.

    Reuse only this invocation's query shape/device/dtype. Every other tensor's
    metadata, all pointers, scalar values, alias ranges and stream remain live.
    The public ten-argument bridge and Python14 adapter keep full validation.
    """
    addresses = []
    metadata = _validated_main112_s1_metadata(
        query,
        prefix,
        prefix_ids,
        prefix_ptr,
        extend,
        extend_ids,
        extend_ptr,
        sink,
        output,
        scale,
        _query_metadata=query_metadata,
        _launch_addresses=addresses,
    )
    if metadata is None:
        return None
    if output is None:
        output = torch.empty_like(query)
        addresses[4] = output.data_ptr()
    _launch_main112_s1_validated(
        query,
        prefix,
        prefix_ids,
        prefix_ptr,
        extend,
        extend_ids,
        extend_ptr,
        sink,
        output,
        scale,
        metadata=metadata,
        _launch_addresses=addresses,
    )
    return output


__all__ = [
    "can_use_sparse_mla_main112_s1",
    "sparse_mla_main112_s1_fwd",
    "sparse_mla_main112_s1_native_fwd",
    "try_prefill",
]
