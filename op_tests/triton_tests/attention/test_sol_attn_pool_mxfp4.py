# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""
Pooling MHA v4's packed MXFP4 Q, K and FP6-P V from their codes, for Sol-Attn on operands that
arrive quantized: the dequantizers against the packers, and the pooling kernels against the
dequantizers. MXFP4 packing is gfx950-only.
"""

import pytest
import torch

from aiter.jit.utils.chip_info import get_gfx
from aiter.ops.mha_v4 import (
    mxfp4_k_view,
    mxfp4_v_view,
    quantize_mxfp4_k,
    quantize_mxfp4_q,
    quantize_v_mxfp4_fp6_p,
)
from aiter.ops.mha_v4_quant import rotate_activation_hd128
from aiter.ops.triton.attention.sol_attn_pool_mxfp4 import (
    _fp6_p_v_tokens,
    dequantize_mxfp4_fp6_p_v,
    dequantize_mxfp4_k,
    dequantize_mxfp4_q,
    sol_attn_pool_mxfp4_fp6_p_v,
    sol_attn_pool_mxfp4_k,
    sol_attn_pool_mxfp4_q,
    sol_attn_pool_mxfp4_qkv,
)
from aiter.ops.triton.attention.utils import _sol_attn_block_mean

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_gfx() != "gfx950",
    reason="MHA v4's MXFP4 packers are gfx950-only",
)

_GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0])


def _on_grid(shape, exponents, generator):
    """Values on the E2M1 grid times 2^exponent, signs random, every 32-value group of the last dim
    peaking at exactly 4 * 2^exponent: the packers' RoundUp scale is then 2^exponent and every
    value is exact."""
    magnitude = _GRID[torch.randint(0, len(_GRID), shape, generator=generator)]
    magnitude.view(*shape[:-1], -1, 32)[..., 0] = 4.0
    sign = torch.randint(0, 2, shape, generator=generator) * 2 - 1
    return magnitude * sign * torch.exp2(exponents)


def _rotate(x):
    out = torch.empty_like(x)
    rotate_activation_hd128(out, x.contiguous())
    return out


def _row_exponents(shape, generator):
    """One exponent per token and head: the packer rotates the row it is handed back to these
    values, with an error of up to ~0.09 of the row's largest scale, which a smaller group's grid
    would not survive."""
    return torch.randint(-6, 4, (*shape[:-1], 1), generator=generator).float()


@pytest.mark.parametrize("seqlen", [256, 1001])
def test_q_dequantizes_to_what_was_packed(seqlen):
    generator = torch.Generator().manual_seed(0)
    shape = (2, seqlen, 3, 128)
    values = _on_grid(shape, _row_exponents(shape, generator), generator).cuda()
    # The packer rotates; the normalized Hadamard is its own inverse.
    q, q_scale = quantize_mxfp4_q(_rotate(values.to(torch.bfloat16)), 1.0)
    assert torch.equal(dequantize_mxfp4_q(q, q_scale), values)


@pytest.mark.parametrize("seqlen", [128, 1001])
def test_k_dequantizes_to_what_was_packed(seqlen):
    generator = torch.Generator().manual_seed(1)
    shape = (2, seqlen, 3, 128)
    values = _on_grid(shape, _row_exponents(shape, generator), generator).cuda()
    raw, k_scale = quantize_mxfp4_k(_rotate(values.to(torch.bfloat16)))
    assert torch.equal(dequantize_mxfp4_k(mxfp4_k_view(raw, k_scale), k_scale), values)


def test_fp6_p_v_token_order_is_a_permutation_of_each_half():
    tokens = _fp6_p_v_tokens(torch.device("cuda"))
    assert torch.equal(
        tokens[0].flatten().sort().values, torch.arange(64, device="cuda")
    )
    assert torch.equal(
        tokens[1].flatten().sort().values, torch.arange(64, 128, device="cuda")
    )


@pytest.mark.parametrize("seqlen", [128, 1001])
def test_fp6_p_v_dequantizes_to_what_was_packed(seqlen):
    """V is not rotated, and its scales run along the tokens: one per channel and 32-token block of
    the FP6-P order, so each such block gets a peak of its own."""
    generator = torch.Generator().manual_seed(2)
    batch, heads = 2, 3
    tiles = -(-seqlen // 128)
    padded = tiles * 128
    magnitude = _GRID[
        torch.randint(0, len(_GRID), (batch, padded, heads, 128), generator=generator)
    ]
    # Every (tile, half, token block) group's first column peaks; its exponent is per channel.
    first = _fp6_p_v_tokens(torch.device("cpu"))[:, :, 0].flatten()
    peaks = (torch.arange(tiles).view(-1, 1) * 128 + first.view(1, -1)).flatten()
    magnitude[:, peaks] = 4.0
    exponents = torch.randint(
        -6, 4, (batch, padded // 32, heads, 128), generator=generator
    ).float()
    group_of_token = torch.empty(padded, dtype=torch.long)
    slots = _fp6_p_v_tokens(
        torch.device("cpu")
    )  # (half, block, column) -> token in tile
    for tile in range(tiles):
        for half in range(2):
            for block in range(2):
                group_of_token[tile * 128 + slots[half, block]] = (
                    tile * 4 + half * 2 + block
                )
    sign = torch.randint(0, 2, magnitude.shape, generator=generator) * 2 - 1
    values = (magnitude * sign * torch.exp2(exponents[:, group_of_token]))[
        :, :seqlen
    ].cuda()
    raw, v_scale = quantize_v_mxfp4_fp6_p(values.to(torch.bfloat16))
    v = mxfp4_v_view(raw, v_scale, seqlen)
    assert torch.equal(dequantize_mxfp4_fp6_p_v(v, v_scale), values)


def _operands(seqlen, seed):
    torch.manual_seed(seed)
    walk = torch.randn(1, seqlen, 5, 128, device="cuda").cumsum(1) / seqlen**0.5
    return [
        (torch.randn(1, seqlen, 5, 128, device="cuda") + 3 * walk + shift).to(
            torch.bfloat16
        )
        for shift in (0.0, 0.5, -0.2)
    ]


def _close(pooled, reference):
    # The sums run in another order; each term is exact (E2M1 times a power of two).
    torch.testing.assert_close(pooled, reference, rtol=2e-6, atol=1e-7)


@pytest.mark.parametrize("seqlen", [256, 75348])
@pytest.mark.parametrize("block", [64, 256])
def test_q_pool_is_the_mean_of_the_dequantized_q(seqlen, block):
    q, _, _ = _operands(seqlen, 3)
    codes, scale = quantize_mxfp4_q(q, 0.1275)
    _close(
        sol_attn_pool_mxfp4_q(codes, scale, block),
        _sol_attn_block_mean(dequantize_mxfp4_q(codes, scale), block),
    )


@pytest.mark.parametrize("seqlen", [128, 1001, 75348])
@pytest.mark.parametrize("block", [64, 128])
def test_k_pool_is_the_mean_of_the_dequantized_k(seqlen, block):
    _, k, _ = _operands(seqlen, 4)
    raw, scale = quantize_mxfp4_k(k)
    view = mxfp4_k_view(raw, scale)
    _close(
        sol_attn_pool_mxfp4_k(view, scale, block),
        _sol_attn_block_mean(dequantize_mxfp4_k(view, scale), block),
    )


@pytest.mark.parametrize("seqlen", [128, 1001, 75348])
@pytest.mark.parametrize("block", [64, 128])
def test_fp6_p_v_pool_is_the_mean_of_the_dequantized_v(seqlen, block):
    _, _, v = _operands(seqlen, 5)
    raw, scale = quantize_v_mxfp4_fp6_p(v)
    view = mxfp4_v_view(raw, scale, seqlen)
    _close(
        sol_attn_pool_mxfp4_fp6_p_v(view, scale, block),
        _sol_attn_block_mean(dequantize_mxfp4_fp6_p_v(view, scale), block),
    )


@pytest.mark.parametrize("seqlen", [1001, 75348])
@pytest.mark.parametrize("q_block, kv_block", [(256, 128), (128, 64)])
def test_one_launch_pools_q_k_and_v_to_their_means(seqlen, q_block, kv_block):
    q, k, v = _operands(seqlen, 7)
    q_codes, q_scale = quantize_mxfp4_q(q, 0.1275)
    k_raw, k_scale = quantize_mxfp4_k(k)
    v_raw, v_scale = quantize_v_mxfp4_fp6_p(v)
    k_view = mxfp4_k_view(k_raw, k_scale)
    v_view = mxfp4_v_view(v_raw, v_scale, seqlen)
    q_mean, k_mean, v_mean = sol_attn_pool_mxfp4_qkv(
        q_codes, q_scale, k_view, k_scale, v_view, v_scale, q_block, kv_block
    )
    _close(q_mean, _sol_attn_block_mean(dequantize_mxfp4_q(q_codes, q_scale), q_block))
    _close(k_mean, _sol_attn_block_mean(dequantize_mxfp4_k(k_view, k_scale), kv_block))
    _close(
        v_mean,
        _sol_attn_block_mean(dequantize_mxfp4_fp6_p_v(v_view, v_scale), kv_block),
    )


def test_the_pools_ignore_what_lies_past_the_sequence():
    """The packers leave K's bytes past seqlen unwritten; the hop repeats V's last token there."""
    _, k, v = _operands(1001, 6)
    raw, k_scale = quantize_mxfp4_k(k)
    view = mxfp4_k_view(raw, k_scale)
    expected_k = sol_attn_pool_mxfp4_k(view, k_scale, 128)
    raw.view(1, 5, 8, 4, 128, 16)[:, :, -1, :, 1001 - 7 * 128 :] = 0x77
    torch.testing.assert_close(
        sol_attn_pool_mxfp4_k(view, k_scale, 128), expected_k, rtol=0, atol=0
    )
    raw_v, v_scale = quantize_v_mxfp4_fp6_p(v)
    view_v = mxfp4_v_view(raw_v, v_scale, 1001)
    expected_v = sol_attn_pool_mxfp4_fp6_p_v(view_v, v_scale, 128)
    tail = torch.zeros(128, dtype=torch.bool, device="cuda")
    tail[_fp6_p_v_tokens(torch.device("cuda")).flatten() >= 1001 - 7 * 128] = True
    records = raw_v[: 5 * 8 * 8192].view(1, 5, 8, 4, 2, 2, 32, 16)
    slots = tail.view(2, 2, 32)
    records[:, :, -1].permute(0, 1, 3, 4, 5, 2, 6)[:, :, slots] = 0x77
    torch.testing.assert_close(
        sol_attn_pool_mxfp4_fp6_p_v(view_v, v_scale, 128), expected_v, rtol=0, atol=0
    )
