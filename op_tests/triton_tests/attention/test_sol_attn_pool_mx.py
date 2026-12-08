# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""
Pooling MHA v4's packed MXFP4 and MXFP6 Q, K and FP6-P V from their codes, for Sol-Attn on operands
that arrive quantized: the dequantizers against the packers, and the pooling kernels against the
dequantizers. MX packing is gfx950-only.
"""

import pytest
import torch

from aiter.jit.utils.chip_info import get_gfx
from aiter.ops.mha_v4 import (
    mxfp4_k_view,
    mxfp4_v_view,
    mxfp6_k_view,
    quantize_mxfp4_k,
    quantize_mxfp4_q,
    quantize_mxfp6_k,
    quantize_mxfp6_q,
    quantize_v_mxfp4_fp6_p,
    quantize_v_mxfp6_fp6_p,
)
from aiter.ops.mha_v4_quant import rotate_activation_hd128
from aiter.ops.triton.attention.sol_attn_pool_mx import (
    _fp6_fields,
    _fp6_p_v_mxfp6_tokens,
    _fp6_p_v_tokens,
    _records,
    dequantize_mxfp4_fp6_p_v,
    dequantize_mxfp4_k,
    dequantize_mxfp4_q,
    dequantize_mxfp6_fp6_p_v,
    dequantize_mxfp6_k,
    dequantize_mxfp6_q,
    sol_attn_pool_mx_qkv,
    sol_attn_pool_mxfp4_fp6_p_v,
    sol_attn_pool_mxfp4_k,
    sol_attn_pool_mxfp4_q,
    sol_attn_pool_mxfp6_fp6_p_v,
    sol_attn_pool_mxfp6_k,
    sol_attn_pool_mxfp6_q,
)
from aiter.ops.triton.attention.utils import _sol_attn_block_mean
from aiter.ops.triton.quant.mxfp6_fmha_pack import (
    _k_lds_order_gather_index,
    _k_scale_tail_index,
    quantize_fp6_lastdim_torch,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_gfx() != "gfx950",
    reason="MHA v4's MX packers are gfx950-only",
)

_GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0])
# Every E2M3 magnitude.
_GRID6 = torch.tensor(
    [m / 8 for m in range(8)]
    + [2.0 ** (e - 1) * (1 + m / 8) for e in (1, 2, 3) for m in range(8)]
)


def _on_grid(shape, exponents, generator):
    """Values on the E2M1 grid times 2^exponent, signs random, every 32-value group of the last dim
    peaking at exactly 4 * 2^exponent: the packers' RoundUp scale is then 2^exponent and every
    value is exact."""
    magnitude = _GRID[torch.randint(0, len(_GRID), shape, generator=generator)]
    magnitude.view(*shape[:-1], -1, 32)[..., 0] = 4.0
    sign = torch.randint(0, 2, shape, generator=generator) * 2 - 1
    return magnitude * sign * torch.exp2(exponents)


def _on_grid6(shape, exponents, generator):
    """Values on the E2M3 grid times 2^exponent, signs random. Whatever a scale group's peak, every
    value of a group sharing one exponent is then exact under the packers' scale."""
    magnitude = _GRID6[torch.randint(0, len(_GRID6), shape, generator=generator)]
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


def _fp6_pack(codes):
    """(..., 32) six-bit codes -> (..., 24) bytes, as the MXFP6 packers pack them."""
    c = codes.to(torch.int32).unflatten(-1, (8, 4))
    word = c[..., 0] | (c[..., 1] << 6) | (c[..., 2] << 12) | (c[..., 3] << 18)
    return (
        torch.stack((word & 255, (word >> 8) & 255, (word >> 16) & 255), dim=-1)
        .flatten(-2)
        .to(torch.uint8)
    )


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


@pytest.mark.parametrize("seqlen", [256, 1001])
def test_mxfp6_q_dequantizes_to_what_was_packed(seqlen):
    """Against the reference packer, which does not rotate, exactly; and the production packer's
    codes decode back to its rotated input within MXFP6's rounding."""
    generator = torch.Generator().manual_seed(10)
    shape = (2, seqlen, 3, 128)
    exponents = torch.randint(-6, 4, (*shape[:-1], 4, 1), generator=generator).float()
    values = _on_grid6((*shape[:-1], 4, 32), exponents, generator).flatten(-2).cuda()
    q, q_scale = quantize_fp6_lastdim_torch(values)
    assert torch.equal(dequantize_mxfp6_q(q, q_scale), values)

    source = torch.randn(shape, device="cuda").to(torch.bfloat16)
    q, q_scale = quantize_mxfp6_q(source, 1.0)
    rotated = _rotate(source).float()
    error = (dequantize_mxfp6_q(q, q_scale) - rotated).norm() / rotated.norm()
    # E2M3 rounds to ~4 % of a Gaussian's norm; a misplaced code is ~140 %.
    assert error.item() < 0.1


@pytest.mark.parametrize("seqlen", [128, 1001])
def test_mxfp6_k_dequantizes_to_the_row_major_packing_of_the_same_k(seqlen):
    """quantize_mxfp6_k is the row-major MXFP6 packing (quantize_mxfp6_q's, without a multiplier)
    reordered into the kernel's LDS order, its scales copied into each tile's tail
    (test_mha_v4_mxfp6_k_raw_views): read back, it is the same values."""
    torch.manual_seed(seqlen)
    source = torch.randn((2, seqlen, 3, 128), device="cuda").to(torch.bfloat16)
    dense, dense_scale = quantize_mxfp6_q(source, 1.0)
    raw, scale_raw = quantize_mxfp6_k(source)
    k, _ = mxfp6_k_view(raw, scale_raw, 2, seqlen, 3)
    assert torch.equal(dequantize_mxfp6_k(k), dequantize_mxfp6_q(dense, dense_scale))


def test_mxfp6_fp6_p_v_token_order_is_a_permutation_of_each_half():
    """Per channel, a half's two rows cover its 64 tokens once."""
    tokens = _fp6_p_v_mxfp6_tokens(torch.device("cuda"))
    for half in range(2):
        for channel in range(32):
            covered = tokens[half, [channel, channel + 32]].flatten().sort().values
            assert torch.equal(covered, torch.arange(64, device="cuda") + 64 * half)


@pytest.mark.parametrize("seqlen, per_group", [(256, True), (1001, False)])
def test_mxfp6_fp6_p_v_dequantizes_to_what_was_packed(seqlen, per_group):
    """V is not rotated, so the production packer's codes decode exactly. One scale per channel,
    half and row of 32 tokens: with per_group, each such group gets an exponent of its own, so a
    scale read from the wrong slot shows. A short last tile is padded with the last token, which
    would mix exponents in its groups, so that case has one exponent per channel."""
    generator = torch.Generator().manual_seed(11)
    batch, heads = 2, 3
    tiles = -(-seqlen // 128)
    padded = tiles * 128
    # The row (of the two per channel and half) each token of a half sits in.
    rows = _fp6_p_v_mxfp6_tokens(torch.device("cpu"))[0]
    row_of_token = torch.empty(64, dtype=torch.long)
    row_of_token[rows[0]] = 0
    row_of_token[rows[32]] = 1
    token = torch.arange(padded)
    group = (token // 64) * 2 + row_of_token[token % 64]
    groups = padded // 32 if per_group else 1
    exponents = torch.randint(-6, 4, (batch, groups, heads, 128), generator=generator)
    exponents = exponents[:, group if per_group else torch.zeros_like(group)].float()
    values = _on_grid6((batch, padded, heads, 128), exponents, generator)
    values = values[:, :seqlen].cuda()
    v, v_scale = quantize_v_mxfp6_fp6_p(values.to(torch.bfloat16))
    assert torch.equal(dequantize_mxfp6_fp6_p_v(v, v_scale), values)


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
    # The sums run in another order; each term is exact (E2M1 or E2M3 times a power of two).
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


@pytest.mark.parametrize("seqlen", [256, 75348])
@pytest.mark.parametrize("block", [64, 256])
def test_mxfp6_q_pool_is_the_mean_of_the_dequantized_q(seqlen, block):
    q, _, _ = _operands(seqlen, 13)
    codes, scale = quantize_mxfp6_q(q, 0.1275)
    _close(
        sol_attn_pool_mxfp6_q(codes, scale, block),
        _sol_attn_block_mean(dequantize_mxfp6_q(codes, scale), block),
    )


@pytest.mark.parametrize("seqlen", [128, 1001, 75348])
@pytest.mark.parametrize("block", [64, 128])
def test_mxfp6_k_pool_is_the_mean_of_the_dequantized_k(seqlen, block):
    _, k, _ = _operands(seqlen, 14)
    raw, scale_raw = quantize_mxfp6_k(k)
    view, _ = mxfp6_k_view(raw, scale_raw, *k.shape[:3])
    _close(
        sol_attn_pool_mxfp6_k(view, block),
        _sol_attn_block_mean(dequantize_mxfp6_k(view), block),
    )


@pytest.mark.parametrize("seqlen", [128, 1001, 75348])
@pytest.mark.parametrize("block", [64, 128])
def test_mxfp6_fp6_p_v_pool_is_the_mean_of_the_dequantized_v(seqlen, block):
    _, _, v = _operands(seqlen, 15)
    view, scale = quantize_v_mxfp6_fp6_p(v)
    _close(
        sol_attn_pool_mxfp6_fp6_p_v(view, scale, block),
        _sol_attn_block_mean(dequantize_mxfp6_fp6_p_v(view, scale), block),
    )


def _pack_q(fmt, q):
    """(codes, scale, values) of Q packed in `fmt`, or the BF16 Q itself for None."""
    if fmt == "mxfp4":
        codes, scale = quantize_mxfp4_q(q, 0.1275)
        return codes, scale, dequantize_mxfp4_q(codes, scale)
    if fmt == "mxfp6":
        codes, scale = quantize_mxfp6_q(q, 0.1275)
        return codes, scale, dequantize_mxfp6_q(codes, scale)
    return q, None, None


def _pack_k(fmt, k):
    if fmt == "mxfp4":
        raw, scale = quantize_mxfp4_k(k)
        view = mxfp4_k_view(raw, scale)
        return view, scale, dequantize_mxfp4_k(view, scale)
    if fmt == "mxfp6":
        raw, scale_raw = quantize_mxfp6_k(k)
        view, scale = mxfp6_k_view(raw, scale_raw, *k.shape[:3])
        return view, scale, dequantize_mxfp6_k(view)
    return k, None, None


def _pack_v(fmt, v):
    if fmt == "mxfp4":
        raw, scale = quantize_v_mxfp4_fp6_p(v)
        view = mxfp4_v_view(raw, scale, v.shape[1])
        return view, scale, dequantize_mxfp4_fp6_p_v(view, scale)
    if fmt == "mxfp6":
        view, scale = quantize_v_mxfp6_fp6_p(v)
        return view, scale, dequantize_mxfp6_fp6_p_v(view, scale)
    return v, None, None


# The operand formats mha_v4_sol_prequantized pools in one launch: MXFP4, MXFP6, f6f4, f6f8 (its
# FP8 V pooled as stored) and f8f6 (its FP8 Q and K pooled as stored).
_RECIPE_FORMATS = [
    pytest.param(("mxfp4", "mxfp4", "mxfp4"), id="mxfp4"),
    pytest.param(("mxfp6", "mxfp6", "mxfp6"), id="mxfp6"),
    pytest.param(("mxfp6", "mxfp6", "mxfp4"), id="f6f4"),
    pytest.param(("mxfp6", "mxfp6", None), id="f6f8"),
    pytest.param((None, None, "mxfp6"), id="f8f6"),
]


@pytest.mark.parametrize("formats", _RECIPE_FORMATS)
@pytest.mark.parametrize("seqlen", [1001, 75348])
@pytest.mark.parametrize("q_block, kv_block", [(256, 128), (128, 64)])
def test_one_launch_pools_each_operand_in_its_format(
    formats, seqlen, q_block, kv_block
):
    q_format, k_format, v_format = formats
    q, k, v = _operands(seqlen, 7)
    q, q_scale, q_values = _pack_q(q_format, q)
    k, k_scale, k_values = _pack_k(k_format, k)
    v, v_scale, v_values = _pack_v(v_format, v)
    means = sol_attn_pool_mx_qkv(
        q,
        q_scale,
        k,
        k_scale,
        v,
        v_scale,
        q_block,
        kv_block,
        q_format=q_format,
        k_format=k_format,
        v_format=v_format,
    )
    for mean, values, block in zip(
        means, (q_values, k_values, v_values), (q_block, kv_block, kv_block)
    ):
        if values is None:
            assert mean is None
        else:
            _close(mean, _sol_attn_block_mean(values, block))


@pytest.mark.parametrize("formats", _RECIPE_FORMATS[3:])
def test_one_launch_compiles_to_the_same_means(formats):
    """Under torch.compile the launch is a custom op, and an operand it skips still has to pass
    through it."""
    q_format, k_format, v_format = formats
    q, k, v = _operands(1001, 8)
    q, q_scale, _ = _pack_q(q_format, q)
    k, k_scale, _ = _pack_k(k_format, k)
    v, v_scale, _ = _pack_v(v_format, v)

    def pool(*operands):
        return sol_attn_pool_mx_qkv(
            *operands,
            256,
            128,
            q_format=q_format,
            k_format=k_format,
            v_format=v_format,
        )

    operands = (q, q_scale, k, k_scale, v, v_scale)
    eager = pool(*operands)
    compiled = torch.compile(pool, fullgraph=True)(*operands)
    for wanted, got in zip(eager, compiled):
        if wanted is None:
            assert got is None
        else:
            torch.testing.assert_close(got, wanted, rtol=0, atol=0)


def test_one_launch_rejects_an_unknown_format():
    q, k, v = _operands(256, 9)
    with pytest.raises(ValueError, match="k_format must be"):
        sol_attn_pool_mx_qkv(q, None, k, None, v, None, 256, 128, k_format="mxfp8")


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


def test_the_mxfp6_pools_ignore_what_lies_past_the_sequence():
    """Whatever K's last tile and V's codes hold for tokens past seqlen, the pools leave it out:
    K's bytes and scale-tail slots of those tokens, and the copy of the scales a shifted read
    takes, which the pool does not read at all; V's codes of those tokens, whose scales are
    shared with real tokens."""
    seqlen, last = 1001, 1001 - 7 * 128
    _, k, v = _operands(seqlen, 12)
    raw, scale_raw = quantize_mxfp6_k(k)
    view, _ = mxfp6_k_view(raw, scale_raw, 1, seqlen, 5)
    expected_k = sol_attn_pool_mxfp6_k(view, 128)
    records = raw[: 5 * 8 * 17408].view(1, 5, 8, 17408)
    gather = torch.as_tensor(_k_lds_order_gather_index(), device="cuda")
    records[:, :, -1, :12288][:, :, gather // 96 >= last] = 0x77
    held, _ = _k_scale_tail_index(1, 128, 1, torch.device("cuda"))
    records[:, :, -1, 16384:16896][:, :, held.view(-1)[:512] // 4 >= last] = 0x77
    records[:, :, -1, 16896:] = 0x77
    torch.testing.assert_close(
        sol_attn_pool_mxfp6_k(view, 128), expected_k, rtol=0, atol=0
    )

    view_v, v_scale = quantize_v_mxfp6_fp6_p(v)
    expected_v = sol_attn_pool_mxfp6_fp6_p_v(view_v, v_scale, 128)
    tile = _records(view_v, (1, 5, 8, 4, 2, 64, 24))[:, :, -1]
    codes = _fp6_fields(tile)
    codes[:, :, :, _fp6_p_v_mxfp6_tokens(torch.device("cuda")) >= last] = 43
    tile.copy_(_fp6_pack(codes))
    torch.testing.assert_close(
        sol_attn_pool_mxfp6_fp6_p_v(view_v, v_scale, 128), expected_v, rtol=0, atol=0
    )
