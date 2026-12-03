# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Compact grouped MXFP4 routing metadata tests."""

import pytest
import torch

from aiter.ops.triton.utils.mxfp4_wgrad import (
    build_mxfp4_wgrad_metadata,
    validate_mxfp4_wgrad_metadata,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_compact_blocks_encode_direct_tile_routes():
    counts = (0, 1, 31, 33, 513)
    metadata = build_mxfp4_wgrad_metadata(counts, "cuda", 256)

    assert metadata.compact_blocks.tolist() == [
        [0, 1, 0],
        [1, 32, 256],
        [32, 65, 512],
        [65, 578, 768],
        [321, 578, 1024],
        [577, 578, 1280],
    ]
    assert metadata.compact_blocks.dtype == torch.int32
    assert metadata.compact_blocks.is_contiguous()
    assert metadata.compact_blocks.untyped_storage().data_ptr() == metadata.storage_base
    # The H2D transfer lands on the indexed current device, so a consumer must
    # validate against that and not against a bare torch.device("cuda").
    device = metadata.compact_blocks.device
    assert device == torch.device("cuda", torch.cuda.current_device())
    validate_mxfp4_wgrad_metadata(metadata, counts, device, 32)
