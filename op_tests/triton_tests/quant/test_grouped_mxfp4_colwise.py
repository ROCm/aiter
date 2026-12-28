# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Columnwise packs match the runtime's exact MXFP4 quantization recipe."""

import pytest
import torch

from aiter.ops.triton.quant.grouped_mxfp4_colwise import quantize_grouped_mxfp4_colwise
from aiter.ops.triton.utils._triton.arch_info import get_arch
from aiter.ops.triton.utils.mxfp4_wgrad import build_mxfp4_wgrad_metadata
from op_tests.triton_tests.utils.mxfp4_quant_ref import torch_dynamic_mxfp4_quant
from op_tests.triton_tests.utils.mxfp4_wgrad_reference import decode_columnwise

# The consumer K tile. The pack layout only needs the metadata to agree with it,
# so it is stated here instead of read back from a Wgrad GEMM config.
PAD_MULTIPLE = 128

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
    pytest.mark.skipif(
        torch.cuda.is_available() and get_arch() != "gfx950", reason="gfx950 only"
    ),
]


def generate_grouped_mxfp4_colwise_inputs(counts, features, zeros=False):
    """Grouped activation rows as the op sees them, shared with the benchmark."""
    generator = torch.Generator(device="cuda").manual_seed(sum(counts) * 31 + features)
    x = torch.randn(
        (sum(counts), features),
        dtype=torch.bfloat16,
        device="cuda",
        generator=generator,
    )
    if zeros:
        x.zero_()
    return (x,)


# Along the feature axis the kernel has two paths, full BLOCK_SIZE_F blocks and
# a masked tail, so 65 and 128 reach both and further sizes add nothing.
@pytest.mark.parametrize(
    "counts, features, zeros",
    [
        ((0, 1, 31, 33, 129), 65, False),
        ((0, 1, 31, 33, 129), 128, False),
        ((128, 256), 65, False),
        ((128, 256), 128, False),
        ((0, 0), 65, False),
        ((0, 0), 128, False),
        ((0, 1, 31, 33, 129), 65, True),
    ],
)
def test_grouped_mxfp4_colwise_byte_exact(counts, features, zeros):
    (x,) = generate_grouped_mxfp4_colwise_inputs(counts, features, zeros)
    meta = build_mxfp4_wgrad_metadata(counts, x.device, PAD_MULTIPLE)
    actual = quantize_grouped_mxfp4_colwise(x, meta)
    real, padded = 0, 0
    decoded = decode_columnwise(actual)
    for count in counts:
        length = (
            (count + meta.pad_multiple - 1) // meta.pad_multiple
        ) * meta.pad_multiple
        if length:
            reference = torch.zeros(
                (features, length), dtype=torch.bfloat16, device="cuda"
            )
            reference[:, :count] = x[real : real + count].T
            payload, scales = torch_dynamic_mxfp4_quant(reference)
            assert torch.equal(
                actual[0][:, padded // 2 : (padded + length) // 2], payload
            )
            assert torch.equal(
                actual[1][:, padded // 32 : (padded + length) // 32], scales
            )
            assert (
                torch.count_nonzero(decoded[:, padded + count : padded + length]) == 0
            )
        real += count
        padded += length
    assert actual[0].is_contiguous() and actual[1].is_contiguous()


def test_grouped_mxfp4_colwise_independent_expert_scales():
    x = torch.full((65, 63), 0.125, dtype=torch.bfloat16, device="cuda")
    x[33:] = 256.0
    meta = build_mxfp4_wgrad_metadata((33, 32), x.device, PAD_MULTIPLE)
    payload, scales = quantize_grouped_mxfp4_colwise(x, meta)
    assert torch.all(scales[:, 0] != scales[:, meta.pad_multiple // 32])
    assert torch.isfinite(decode_columnwise((payload, scales))).all()
