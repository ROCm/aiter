# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Normal main144 producer followed by the separate original reduce17 boundary."""

import torch

from .sparse_mla_main144_launch import launch_validated, validated_metadata
from .sparse_mla_primary_dispatch import main144_default_api_enabled
from .sparse_mla_reduce17 import sparse_mla_reduce17_contiguous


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
    num_splits,
    *,
    query_metadata
):
    if not main144_default_api_enabled(query_metadata[0][0], num_splits):
        return None
    metadata = validated_metadata(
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
        num_splits,
        None,
        None,
        None,
        query_metadata=query_metadata,
        validate_partials=False,
    )
    if metadata is None:
        return None
    n, h, d = metadata[0]
    device = metadata[-1]
    if output is None:
        output = torch.empty_like(query)
    if n == 0:
        return output
    partial_o = torch.empty((n, num_splits, h, d), dtype=torch.float32, device=device)
    partial_max = torch.empty((n, num_splits, h), dtype=torch.float32, device=device)
    partial_sum = torch.empty_like(partial_max)
    launch_validated(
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
        num_splits,
        partial_o,
        partial_max,
        partial_sum,
        metadata=metadata,
    )
    sparse_mla_reduce17_contiguous(partial_o, partial_max, partial_sum, output, sink)
    return output
