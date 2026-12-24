# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Host range policy for the actual main112/S1 primary's output writer.

The two indptr inputs are read-only and may overlap each other. The actual S1
primary writes only output globally; its three split partials are ignored.
This policy does not inspect CSR values, query a GPU, or inspect other streams.
"""

_MAX_ADDRESS = (1 << 64) - 1


def _byte_range(address, size):
    """Return a checked start/length pair, allowing an endpoint at 2**64."""
    if type(address) is not int or type(size) is not int:
        return None
    if not 0 <= address <= _MAX_ADDRESS or not 0 <= size <= _MAX_ADDRESS:
        return None
    if size and (address == 0 or size - 1 > _MAX_ADDRESS - address):
        return None
    return address, size


def _intersects(left, right):
    # Ordered-start subtraction keeps the half-open endpoint from wrapping.
    left_start, left_size = left
    right_start, right_size = right
    if not left_size or not right_size:
        return False
    if left_start <= right_start:
        return right_start - left_start < left_size
    return left_start - right_start < right_size


def metadata_reads_disjoint_from_output(
    prefix_ptr, extend_ptr, output_ptr, tokens, heads, width, qo_n, qo_h
):
    """Choose the metadata schedule only when its actual write range is safe.

    Invalid or unprovable ranges return False and select the complete raw
    primary. This helper adds no input rejection and no external-writer API.
    """
    dimensions = (tokens, heads, width, qo_n, qo_h)
    if any(type(value) is not int for value in dimensions):
        return False
    if tokens < 256 or (heads, width) != (64, 512) or min(qo_n, qo_h) < 0:
        return False
    metadata_bytes = 4 * (tokens + 1)
    # Include stride holes; comparing only starts or out.numel() is insufficient.
    output_bytes = 2 * ((tokens - 1) * qo_n + (heads - 1) * qo_h + width)
    prefix = _byte_range(prefix_ptr, metadata_bytes)
    extend = _byte_range(extend_ptr, metadata_bytes)
    output = _byte_range(output_ptr, output_bytes)
    if prefix is None or extend is None or output is None:
        return False
    return not _intersects(prefix, output) and not _intersects(extend, output)
