# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Byte-exact contract of the one-read dual-orientation MXFP4 weight pack."""

import pytest
import torch

from aiter.ops.triton.quant.dual_mxfp4_weight_pack import quantize_mxfp4_weight_dual
from aiter.ops.triton.quant.quant import dynamic_mxfp4_quant
from aiter.ops.triton.utils._triton.arch_info import get_arch

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
    pytest.mark.skipif(
        torch.cuda.is_available() and get_arch() != "gfx950", reason="gfx950 only"
    ),
]


def generate_dual_mxfp4_weight_pack_inputs(e, m, n, seed=20261122):
    """Expert weights as the pre-routed pack sees them, shared with the benchmark."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    weight = torch.randn(
        (e, m, n), dtype=torch.bfloat16, device="cuda", generator=generator
    )
    return (weight * 0.02,)


def _assert_packs_equal(actual, expected):
    for (a_payload, a_scales), (e_payload, e_scales) in zip(actual, expected):
        assert a_payload.is_contiguous() and a_scales.is_contiguous()
        assert torch.equal(a_payload, e_payload)
        assert torch.equal(a_scales, e_scales)


def _single_orientation(weight):
    rows = weight.reshape(-1, weight.shape[-1])
    payload, scales = dynamic_mxfp4_quant(rows)
    return (
        payload.reshape(*weight.shape[:-1], weight.shape[-1] // 2),
        scales.reshape(*weight.shape[:-1], weight.shape[-1] // 32),
    )


def _reference(weight):
    return (
        _single_orientation(weight),
        _single_orientation(weight.transpose(1, 2).contiguous()),
    )


@pytest.mark.parametrize(
    "e,h,i",
    [(32, 2048, 768), (2, 128, 64)],
)
def test_pre_routed_dual_pack_matches_four_pack_loop(e, h, i):
    (w1,) = generate_dual_mxfp4_weight_pack_inputs(e, h, 2 * i)
    (w2,) = generate_dual_mxfp4_weight_pack_inputs(e, i, h, seed=20261123)
    _assert_packs_equal(quantize_mxfp4_weight_dual(w1), _reference(w1))
    _assert_packs_equal(quantize_mxfp4_weight_dual(w2), _reference(w2))


def test_dual_pack_edge_values_match_single_orientation_quant():
    torch.manual_seed(7)
    weight = torch.randn((3, 128, 256), dtype=torch.float32, device="cuda")
    weight[0] = 0.0
    weight[1, :, :64] = -0.0
    weight[1, :32, 64:] *= 1e30
    weight[1, 32:64, 64:] *= 1e-30
    weight = weight.to(torch.bfloat16)
    row, col = quantize_mxfp4_weight_dual(weight)
    _assert_packs_equal((row, col), _reference(weight))


def test_dual_pack_matches_single_orientation_at_max_finite_bf16():
    """Largest finite BF16 drives the E8M0 scale to its 254 endpoint.

    ``_mxfp4_quant_op`` then applies ``exp2(-127)``, which gfx950 flushes to
    zero, so both packers currently emit a zero payload. The contract under
    test is that the dual pack agrees with ``dynamic_mxfp4_quant``, which keeps
    holding once the shared quant op stops flushing.
    """
    weight = torch.full(
        (2, 64, 128), torch.finfo(torch.bfloat16).max, dtype=torch.bfloat16, device="cuda"
    )
    weight[1, ::2] *= -1
    _assert_packs_equal(quantize_mxfp4_weight_dual(weight), _reference(weight))


def test_dual_pack_indexes_past_the_int32_offset_limit():
    """``M * N`` beyond 2**31 wraps an int32 row offset into negative addresses."""
    m, n = 65536, 32768
    try:
        weight = torch.zeros((1, m, n), dtype=torch.bfloat16, device="cuda")
    except torch.OutOfMemoryError:
        pytest.skip("needs ~13 GiB of free VRAM")
    assert m * n >= 2**31
    probe = torch.randn((4, n), dtype=torch.bfloat16, device="cuda")
    weight[0, m - 4 :] = probe

    (payload, scales), _ = quantize_mxfp4_weight_dual(weight)
    expected_payload, expected_scales = dynamic_mxfp4_quant(probe, backend="triton")
    assert torch.equal(payload[0, m - 4 :], expected_payload)
    assert torch.equal(scales[0, m - 4 :], expected_scales)


def test_dual_pack_saturates_non_finite_values():
    """The tuned gfx950 pack saturates +-inf to +-6.0 with the correct sign.

    The native downcast sends +inf to the negative endpoint, so the kernel
    re-signs it. ``dynamic_mxfp4_quant`` packs in software and emits other
    nibbles for non-finite inputs, so only the E8M0 scales are comparable.
    """
    pos_max, neg_max = 0x7, 0xF  # E2M1 +-6.0
    torch.manual_seed(7)
    weight = torch.randn((1, 128, 256), dtype=torch.float32, device="cuda")
    expected = {}
    for row_idx, col_idx, value, nibble in (
        (0, 0, float("inf"), pos_max),
        (1, 5, float("-inf"), neg_max),
        (40, 200, float("nan"), pos_max),
        # +inf next to NaN, next to -inf, and on an odd (high-nibble) column.
        (70, 33, float("inf"), pos_max),
        (70, 34, float("nan"), pos_max),
        (90, 96, float("inf"), pos_max),
        (90, 97, float("-inf"), neg_max),
        (100, 129, float("inf"), pos_max),
    ):
        weight[0, row_idx, col_idx] = value
        expected[(row_idx, col_idx)] = nibble
    weight = weight.to(torch.bfloat16)

    (payload, scales), _ = quantize_mxfp4_weight_dual(weight)
    _, reference_scales = _single_orientation(weight)
    assert torch.equal(scales, reference_scales)

    for (row_idx, col_idx), nibble in expected.items():
        byte = int(payload[0, row_idx, col_idx // 2])
        got = (byte >> 4) if col_idx % 2 else (byte & 0xF)
        assert got == nibble, (row_idx, col_idx, hex(got), hex(nibble))


def test_dual_pack_leaves_input_unchanged():
    weight = torch.randn((2, 128, 128), dtype=torch.bfloat16, device="cuda")
    before = weight.clone()
    quantize_mxfp4_weight_dual(weight)
    assert torch.equal(weight, before)


@pytest.mark.parametrize(
    "make",
    [
        lambda: torch.randn((2, 128, 128), dtype=torch.float16, device="cuda"),
        lambda: torch.randn(
            (2, 128, 128), dtype=torch.bfloat16, device="cuda"
        ).transpose(1, 2),
        lambda: torch.randn((128, 128), dtype=torch.bfloat16, device="cuda"),
        lambda: torch.randn((2, 48, 128), dtype=torch.bfloat16, device="cuda"),
        lambda: torch.randn((2, 128, 160), dtype=torch.bfloat16, device="cuda"),
    ],
)
def test_dual_pack_rejects_unsupported_inputs(make):
    with pytest.raises(ValueError):
        quantize_mxfp4_weight_dual(make())
