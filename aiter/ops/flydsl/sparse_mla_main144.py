# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Normal main144 producer followed by the separate original reduce17 boundary."""

import torch
from .kernels.sparse_mla_main144_fwd import validated_metadata, launch_validated
from .sparse_mla_reduce17 import sparse_mla_reduce17_contiguous

def try_prefill(query, prefix, prefix_ids, prefix_ptr, extend, extend_ids, extend_ptr,
                sink, output, scale, num_splits, *, query_metadata):
    metadata = validated_metadata(query, prefix, prefix_ids, prefix_ptr, extend,
        extend_ids, extend_ptr, sink, output, scale, num_splits, None, None, None,
        query_metadata=query_metadata, validate_partials=False)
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
    launch_validated(query, prefix, prefix_ids, prefix_ptr, extend, extend_ids, extend_ptr,
        sink, output, scale, num_splits, partial_o, partial_max, partial_sum, metadata=metadata)
    sparse_mla_reduce17_contiguous(partial_o, partial_max, partial_sum, output, sink)
    return output
