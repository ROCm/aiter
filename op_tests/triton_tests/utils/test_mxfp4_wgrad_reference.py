# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Decoding contract of the shared Wgrad numerical reference."""

import pytest
import torch

from op_tests.triton_tests.utils.mxfp4_wgrad_reference import decode_columnwise

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_decode_columnwise_applies_each_rows_own_scale():
    # 0x27 is the nibble pair (7, 2), which decodes low-first to (6.0, 1.0).
    payload = torch.full((2, 16), 0x27, dtype=torch.uint8, device="cuda")
    scales = torch.tensor([[127], [128]], dtype=torch.uint8, device="cuda")

    decoded = decode_columnwise((payload, scales))

    assert decoded.shape == (2, 32)
    torch.testing.assert_close(decoded[0, :2], torch.tensor([6.0, 1.0], device="cuda"))
    torch.testing.assert_close(decoded[1, :2], torch.tensor([12.0, 2.0], device="cuda"))


def test_decode_columnwise_maps_the_e8m0_nan_scale_to_nan():
    payload = torch.full((1, 16), 0x27, dtype=torch.uint8, device="cuda")
    payload[0, 0] = 0x00  # zero nibbles, which exp2(128) would leave as NaN anyway
    scales = torch.full((1, 1), 0xFF, dtype=torch.uint8, device="cuda")

    decoded = decode_columnwise((payload, scales))

    assert bool(decoded.isnan().all()), decoded
