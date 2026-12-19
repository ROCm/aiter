# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""
Pooling MHA v4's packed MXFP4 and MXFP6 Q, K and FP6-P V from their codes, for Sol-Attn on operands
that arrive quantized: reference dequantizers of the packed layouts against the packers, and the
pooling kernel against the dequantizers. MX packing is gfx950-only.
"""

import math

import pytest
import torch

from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.mha_v4 import (
    mxfp4_k_view,
    mxfp6_k_view,
    quantize_mxfp4_k,
    quantize_mxfp4_q,
    quantize_mxfp6_k,
    quantize_mxfp6_q,
    quantize_v_mxfp4_fp6_p,
    quantize_v_mxfp6_fp6_p,
)
from aiter.ops.mha_v4_quant import rotate_activation_hd128
from aiter.ops.triton.attention import sol_attn_pool_mx
from aiter.ops.triton.attention.sol_attn_pool_mx import (
    packed_kv_records,
    sol_attn_pool_mx_qkv,
)
from aiter.ops.triton.attention.utils import _e2m3_decode, _sol_attn_block_mean
from aiter.ops.triton.quant.mxfp6_fmha_pack import (
    _k_lds_order_gather_index,
    _k_scale_tail_index,
    _qk_field_perm,
    _v_direct_kvtab,
    quantize_fp6_lastdim_torch,
)
from aiter.utility.fp4_utils import e8m0_to_f32, mxfp4_to_f32

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_gfx_runtime() != "gfx950",
    reason="MHA v4's MX packers and the MX pooling kernel are gfx950-only",
)

_TILE = 128
_MXFP6_K_RECORD = 17408
_MXFP6_V_RECORD = 12288

_GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0])
# Every E2M3 magnitude.
_GRID6 = torch.tensor(
    [m / 8 for m in range(8)]
    + [2.0 ** (e - 1) * (1 + m / 8) for e in (1, 2, 3) for m in range(8)]
)


def _fp6_fields(raw):
    """(..., 24) packed bytes -> (..., 32) six-bit codes in the order packed, four per 3 bytes,
    little endian."""
    group = raw.unflatten(-1, (8, 3)).to(torch.int32)
    word = group[..., 0] | (group[..., 1] << 8) | (group[..., 2] << 16)
    shift = torch.arange(0, 24, 6, dtype=torch.int32, device=raw.device)
    return ((word.unsqueeze(-1) >> shift) & 63).flatten(-2)


def _fp6_pack(codes):
    """(..., 32) six-bit codes -> (..., 24) bytes, as the MXFP6 packers pack them."""
    c = codes.to(torch.int32).unflatten(-1, (8, 4))
    word = c[..., 0] | (c[..., 1] << 6) | (c[..., 2] << 12) | (c[..., 3] << 18)
    return (
        torch.stack((word & 255, (word >> 8) & 255, (word >> 16) & 255), dim=-1)
        .flatten(-2)
        .to(torch.uint8)
    )


def _fp6_channels(raw):
    """(..., 24) packed bytes of a row-major MXFP6 run -> (..., 32) codes in channel order."""
    fields = _fp6_fields(raw)
    perm = torch.as_tensor(_qk_field_perm(), dtype=torch.long, device=raw.device)
    return torch.empty_like(fields).index_copy_(fields.dim() - 1, perm, fields)


def _records(raw, shape):
    """The tile records at the start of a raw K or V buffer, as a view of `shape`."""
    return raw[: math.prod(shape)].view(shape)


def _fp6_p_v_tokens(device):
    """(2, 2, 32) int64: the token within its tile each (half, 32-token block, column) of an FP6-P
    V record holds."""
    column = torch.arange(64, device=device)
    token = (
        (column & 0x23)
        | ((column & 0x10) >> 2)
        | ((column & 0x04) << 1)
        | ((column & 0x08) << 1)
    )
    token = (token & ~0x24) | ((token & 0x04) << 3) | ((token & 0x20) >> 3)
    return (torch.arange(2, device=device).view(2, 1) * 64 + token.view(1, 64)).view(
        2, 2, 32
    )


def _fp6_p_v_mxfp6_tokens(device):
    """(2, 64, 32) int64: the token within its tile each (half, row, code) of an FP6-P MXFP6 V
    record holds. quantize_v_mxfp6_fp6_p packs the canonical MXFP6 V layout, whose (row, code)
    slots the direct table maps to tokens, over the tokens in the FP6-P order, which swaps bits 2
    and 5 of the token within its half."""
    slot = torch.as_tensor(_v_direct_kvtab(), dtype=torch.long, device=device)
    token = (slot & ~0x24) | ((slot & 0x04) << 3) | ((slot & 0x20) >> 3)
    return torch.arange(2, device=device).view(2, 1, 1) * 64 + token


def dequantize_mxfp4_q(q, q_scale):
    """fp32 (batch, seqlen, heads, 128) values of a row-major MXFP4 Q, as quantize_mxfp4_q packs
    it."""
    return mxfp4_to_f32(q) * e8m0_to_f32(q_scale).repeat_interleave(32, dim=-1)


def dequantize_mxfp4_k(raw, k_scale):
    """fp32 (batch, seqlen, heads, 128) values of a coalesced MXFP4 K, as quantize_mxfp4_k packs
    it into `raw`, its (batch, seqlen, heads, 4) scales k_scale."""
    batch, seqlen, heads, _ = k_scale.shape
    tiles = -(-seqlen // _TILE)
    # (batch, head, tile, chunk, token, 32)
    values = mxfp4_to_f32(_records(raw, (batch, heads, tiles, 4, _TILE, 16)))
    scale = torch.nn.functional.pad(k_scale, (0, 0, 0, 0, 0, tiles * _TILE - seqlen))
    scale = scale.view(batch, tiles, _TILE, heads, 4).permute(0, 3, 1, 4, 2)
    values = values * e8m0_to_f32(scale).unsqueeze(-1)
    values = values.permute(0, 2, 4, 1, 3, 5).reshape(batch, tiles * _TILE, heads, 128)
    return values[:, :seqlen]


def dequantize_mxfp4_fp6_p_v(raw, v_scale, seqlen):
    """fp32 (batch, seqlen, heads, 128) values of an MXFP4 V packed for the FP6-P rows, as
    quantize_v_mxfp4_fp6_p packs it into `raw`, its scale records v_scale."""
    batch, heads, _ = v_scale.shape
    tiles = -(-seqlen // _TILE)
    records = _records(raw, (batch, heads, tiles, 4, 2, 2, 32, 16))
    # (batch, head, tile, channel block, half, token block, column, pair, nibble)
    values = mxfp4_to_f32(records).unflatten(-1, (16, 2))
    scale = v_scale.view(batch, heads, tiles, 2, 2, 16, 2, 4).permute(
        0, 1, 2, 7, 3, 4, 5, 6
    )
    values = values * e8m0_to_f32(scale).unsqueeze(6)
    # (batch, head, tile, half, token block, column, channel block, pair, nibble)
    values = values.permute(0, 1, 2, 4, 5, 6, 3, 7, 8).reshape(
        batch, heads, tiles, _TILE, 128
    )
    tiled = torch.empty_like(values).index_copy_(
        3, _fp6_p_v_tokens(raw.device).flatten(), values
    )
    tiled = tiled.view(batch, heads, tiles * _TILE, 128).transpose(1, 2)
    return tiled[:, :seqlen]


def dequantize_mxfp6_q(q, q_scale):
    """fp32 (batch, seqlen, heads, 128) values of a row-major MXFP6 Q, as quantize_mxfp6_q packs
    it."""
    codes = _fp6_channels(q.unflatten(-1, (4, 24)))
    return (_e2m3_decode(codes) * e8m0_to_f32(q_scale).unsqueeze(-1)).flatten(-2)


def dequantize_mxfp6_k(raw, shape):
    """fp32 (batch, seqlen, heads, 128) values of an LDS-order MXFP6 K of `shape` (batch, seqlen,
    heads), as quantize_mxfp6_k packs it into `raw`. The scales are read from its tiles' scale
    tails, as the attention kernel reads them; the separate scale image is a copy."""
    batch, seqlen, heads = shape
    tiles = -(-seqlen // _TILE)
    device = raw.device
    records = _records(raw, (batch, heads, tiles, _MXFP6_K_RECORD))
    image = records[..., : _TILE * 96]
    # The packer put token-major row byte gather[p] at position p of the image.
    gather = torch.as_tensor(_k_lds_order_gather_index(), device=device)
    rows = image.new_empty(image.shape).index_copy_(3, gather, image)
    rows = rows.view(batch, heads, tiles, _TILE, 4, 24)
    # The tail's first 512 bytes hold the tile's own scales; the packer's index gives, per byte,
    # the token * 4 + group it holds.
    held, _ = _k_scale_tail_index(1, _TILE, 1, device)
    slot = torch.empty(512, dtype=torch.long, device=device)
    slot[held.view(-1)[:512]] = torch.arange(512, device=device)
    tail = 16384 + slot.view(_TILE, 4)
    scale = e8m0_to_f32(records[..., tail])
    values = _e2m3_decode(_fp6_channels(rows)) * scale.unsqueeze(-1)
    values = values.flatten(-2).permute(0, 2, 3, 1, 4)
    return values.reshape(batch, tiles * _TILE, heads, 128)[:, :seqlen]


def dequantize_mxfp6_fp6_p_v(raw, v_scale, seqlen):
    """fp32 (batch, seqlen, heads, 128) values of an MXFP6 V packed for the FP6-P rows, as
    quantize_v_mxfp6_fp6_p packs it into `raw`, its scale records v_scale."""
    batch, heads, _ = v_scale.shape
    tiles = -(-seqlen // _TILE)
    device = raw.device
    # (batch, head, tile, channel group, half, row, code)
    codes = _fp6_fields(_records(raw, (batch, heads, tiles, 4, 2, 64, 24)))
    scale = v_scale.unflatten(-1, (tiles, 2, 64, 4)).permute(0, 1, 2, 5, 3, 4)
    values = _e2m3_decode(codes) * e8m0_to_f32(scale).unsqueeze(-1)
    # Row L of channel group n is channel 32n + L % 32 over the tokens of its codes.
    row = torch.arange(64, device=device)
    channel = torch.arange(4, device=device).view(4, 1) * 32 + row % 32
    index = _fp6_p_v_mxfp6_tokens(device).unsqueeze(0) * 128 + channel.view(4, 1, 64, 1)
    tiled = values.new_empty(batch, heads, tiles, _TILE * 128)
    tiled.index_copy_(3, index.flatten(), values.flatten(3))
    tiled = tiled.view(batch, heads, tiles * _TILE, 128).transpose(1, 2)
    return tiled[:, :seqlen]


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
    assert torch.equal(dequantize_mxfp4_k(raw, k_scale), values)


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
    assert torch.equal(dequantize_mxfp4_fp6_p_v(raw, v_scale, seqlen), values)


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
    raw, _ = quantize_mxfp6_k(source)
    assert torch.equal(
        dequantize_mxfp6_k(raw, (2, seqlen, 3)), dequantize_mxfp6_q(dense, dense_scale)
    )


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
    raw = packed_kv_records(v, "v", "mxfp6")
    assert torch.equal(dequantize_mxfp6_fp6_p_v(raw, v_scale, seqlen), values)


def _operands(seqlen, seed, batch=1, heads_q=5, heads_kv=5):
    torch.manual_seed(seed)

    def operand(heads, shift):
        shape = (batch, seqlen, heads, 128)
        walk = torch.randn(shape, device="cuda").cumsum(1) / seqlen**0.5
        return (torch.randn(shape, device="cuda") + 3 * walk + shift).to(torch.bfloat16)

    return operand(heads_q, 0.0), operand(heads_kv, 0.5), operand(heads_kv, -0.2)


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
    """(raw buffer, scale, values) of K packed in `fmt`, or the BF16 K itself for None. An MXFP6
    K's scales are in its tiles."""
    if fmt == "mxfp4":
        raw, scale = quantize_mxfp4_k(k)
        return raw, scale, dequantize_mxfp4_k(raw, scale)
    if fmt == "mxfp6":
        raw, _ = quantize_mxfp6_k(k)
        return raw, None, dequantize_mxfp6_k(raw, k.shape[:3])
    return k, None, None


def _pack_v(fmt, v):
    if fmt == "mxfp4":
        raw, scale = quantize_v_mxfp4_fp6_p(v)
        return raw, scale, dequantize_mxfp4_fp6_p_v(raw, scale, v.shape[1])
    if fmt == "mxfp6":
        view, scale = quantize_v_mxfp6_fp6_p(v)
        raw = packed_kv_records(view, "v", "mxfp6")
        return raw, scale, dequantize_mxfp6_fp6_p_v(raw, scale, v.shape[1])
    return v, None, None


def _packed(formats, q, k, v):
    """sol_attn_pool_mx_qkv's (q, k, v, q_scale, k_scale, v_scale) for Q, K and V packed in
    `formats`, and the values they dequantize to (None for an operand not packed)."""
    q_format, k_format, v_format = formats
    q, q_scale, q_values = _pack_q(q_format, q)
    k, k_scale, k_values = _pack_k(k_format, k)
    v, v_scale, v_values = _pack_v(v_format, v)
    return (q, k, v, q_scale, k_scale, v_scale), (q_values, k_values, v_values)


def _pool(formats, operands, q_block, kv_block, kv_shape):
    q_format, k_format, v_format = formats
    return sol_attn_pool_mx_qkv(
        *operands,
        q_block,
        kv_block,
        kv_shape=kv_shape,
        q_format=q_format,
        k_format=k_format,
        v_format=v_format,
    )


def _close(pooled, reference):
    # The sums run in another order; each term is exact (E2M1 or E2M3 times a power of two).
    torch.testing.assert_close(pooled, reference, rtol=2e-6, atol=1e-7)


@pytest.mark.parametrize("fmt", ["mxfp4", "mxfp6"])
@pytest.mark.parametrize("seqlen", [256, 75348])
@pytest.mark.parametrize("block", [64, 256])
def test_q_pool_is_the_mean_of_the_dequantized_q(fmt, seqlen, block):
    q, _, _ = _operands(seqlen, 3)
    operands, (values, _, _) = _packed((fmt, None, None), q, None, None)
    mean, _, _ = _pool((fmt, None, None), operands, block, 128, None)
    _close(mean, _sol_attn_block_mean(values, block))


@pytest.mark.parametrize("fmt", ["mxfp4", "mxfp6"])
@pytest.mark.parametrize("seqlen", [128, 937, 1001, 75348])
@pytest.mark.parametrize("block", [64, 128])
def test_k_pool_is_the_mean_of_the_dequantized_k(fmt, seqlen, block):
    _, k, _ = _operands(seqlen, 4)
    operands, (_, values, _) = _packed((None, fmt, None), None, k, None)
    _, mean, _ = _pool((None, fmt, None), operands, 256, block, k.shape[:3])
    _close(mean, _sol_attn_block_mean(values, block))


@pytest.mark.parametrize("fmt", ["mxfp4", "mxfp6"])
@pytest.mark.parametrize("seqlen", [128, 937, 1001, 75348])
@pytest.mark.parametrize("block", [64, 128])
def test_fp6_p_v_pool_is_the_mean_of_the_dequantized_v(fmt, seqlen, block):
    """937 ends in its last tile's first half, 1001 in its second."""
    _, _, v = _operands(seqlen, 5)
    operands, (_, _, values) = _packed((None, None, fmt), None, None, v)
    _, _, mean = _pool((None, None, fmt), operands, 256, block, v.shape[:3])
    _close(mean, _sol_attn_block_mean(values, block))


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
@pytest.mark.parametrize("q_block, kv_block", [(256, 128), (128, 64)])
@pytest.mark.parametrize(
    "batch, seqlen, heads_q, heads_kv",
    [
        pytest.param(1, 1001, 5, 5, id="b1"),
        pytest.param(1, 75348, 5, 5, id="wan"),
        pytest.param(2, 1001, 3, 3, id="b2"),
        pytest.param(2, 937, 4, 2, id="b2-gqa"),
    ],
)
def test_one_launch_pools_each_operand_in_its_format(
    formats, batch, seqlen, heads_q, heads_kv, q_block, kv_block
):
    q, k, v = _operands(seqlen, 7, batch, heads_q, heads_kv)
    operands, values = _packed(formats, q, k, v)
    means = _pool(formats, operands, q_block, kv_block, k.shape[:3])
    for mean, value, block in zip(means, values, (q_block, kv_block, kv_block)):
        if value is None:
            assert mean is None
        else:
            _close(mean, _sol_attn_block_mean(value, block))


def _assert_same_means(got, wanted):
    for mean, expected in zip(got, wanted):
        if expected is None:
            assert mean is None
        else:
            torch.testing.assert_close(mean, expected, rtol=0, atol=0)


@pytest.mark.parametrize("formats", _RECIPE_FORMATS)
def test_one_launch_compiles_to_the_same_means(formats):
    """Under torch.compile the launch is a custom op, and an operand it skips still has to pass
    through it."""
    q, k, v = _operands(1001, 8)
    operands, _ = _packed(formats, q, k, v)

    def pool(*operands):
        return _pool(formats, operands, 256, 128, (1, 1001, 5))

    _assert_same_means(torch.compile(pool, fullgraph=True)(*operands), pool(*operands))


@pytest.mark.parametrize("formats", _RECIPE_FORMATS)
def test_one_launch_replays_in_a_cuda_graph_tree(formats):
    """torch.compile's "reduce-overhead" copies each graph input's view extent into the graph's
    own buffers before a replay. The raw K and V buffers cover their last, partial tile's record,
    so every call on new data, replays included, matches eager."""

    def pool(*operands):
        return _pool(formats, operands, 256, 128, (2, 1001, 2))

    compiled = torch.compile(pool, mode="reduce-overhead", fullgraph=True)
    for seed in range(4):
        operands, _ = _packed(formats, *_operands(1001, 20 + seed, 2, 2, 2))
        _assert_same_means(compiled(*operands), pool(*operands))


def test_one_launch_rejects_an_unknown_format():
    q, k, v = _operands(256, 9)
    with pytest.raises(ValueError, match="k_format must be"):
        sol_attn_pool_mx_qkv(q, k, v, None, None, None, 256, 128, k_format="mxfp8")


def test_packed_kv_records_takes_only_a_producers_view():
    """A view that keeps the producer's strides but starts within a batch's records, or whose
    buffer stops short of its last record, would pool the wrong records."""
    _, k, _ = _operands(1001, 30, 2, 2, 2)
    raw, scale_raw = quantize_mxfp6_k(k)
    view, _ = mxfp6_k_view(raw, scale_raw, 2, 1001, 2)
    batch_bytes = 2 * 8 * _MXFP6_K_RECORD
    assert torch.equal(packed_kv_records(view, "k", "mxfp6"), raw[: 2 * batch_bytes])
    assert torch.equal(
        packed_kv_records(view[1:], "k", "mxfp6"), raw[batch_bytes : 2 * batch_bytes]
    )
    for sliced in (view[:, 1:], view[:, 5:1000]):
        with pytest.raises(ValueError, match="first tile record"):
            packed_kv_records(sliced, "k", "mxfp6")
    with pytest.raises(ValueError, match="strides"):
        packed_kv_records(view[:, :, 1:], "k", "mxfp6")
    with pytest.raises(ValueError, match="strides"):
        packed_kv_records(view.contiguous(), "k", "mxfp6")

    raw, k_scale = quantize_mxfp4_k(k)
    short = mxfp4_k_view(raw[: raw.numel() - 1].clone(), k_scale)
    with pytest.raises(ValueError, match="must hold"):
        packed_kv_records(short, "k", "mxfp4")


def test_the_pool_takes_only_its_layouts():
    q, _, v = _operands(1001, 31, 2, 2, 2)
    raw, v_scale = quantize_v_mxfp4_fp6_p(v)
    size = 2 * 2 * 8 * 8192

    def pool_v(raw, v_scale, kv_shape=(2, 1001, 2)):
        _pool(
            (None, None, "mxfp4"),
            (None, None, raw, None, None, v_scale),
            256,
            128,
            kv_shape,
        )

    pool_v(raw[:size], v_scale)
    with pytest.raises(ValueError, match="must hold"):
        pool_v(raw[: size - 1], v_scale)
    with pytest.raises(ValueError, match="raw buffer"):
        pool_v(raw[:size].view(2, -1), v_scale)
    heads = torch.zeros(2, 4, v_scale.shape[-1], dtype=torch.uint8, device="cuda")
    heads[:, ::2] = v_scale
    with pytest.raises(ValueError, match="contiguous"):
        pool_v(raw, heads[:, ::2])
    with pytest.raises(ValueError, match="kv_shape"):
        pool_v(raw, v_scale, kv_shape=None)

    codes, q_scale = quantize_mxfp4_q(q, 0.1275)
    q_operands = (codes, None, None, q_scale, None, None)
    for block in (0, 96):
        with pytest.raises(ValueError, match="power-of-two"):
            _pool(("mxfp4", None, None), q_operands, block, 128, None)
    shifted = torch.zeros(*codes.shape[:3], 68, dtype=torch.uint8, device="cuda")
    shifted = shifted[..., 1:65]
    shifted.copy_(codes)
    with pytest.raises(ValueError, match="4-byte boundary"):
        _pool(
            ("mxfp4", None, None),
            (shifted, None, None, q_scale, None, None),
            64,
            128,
            None,
        )


def test_the_pool_runs_only_on_gfx950(monkeypatch):
    q, _, _ = _operands(256, 32)
    operands, _ = _packed(("mxfp4", None, None), q, None, None)
    monkeypatch.setattr(sol_attn_pool_mx, "get_gfx_runtime", lambda: "gfx942")
    with pytest.raises(RuntimeError, match="gfx950"):
        _pool(("mxfp4", None, None), operands, 64, 128, None)


_SCALE_BYTES = (0, 1, 2, 126, 127, 253, 254)


def _nonzero_codes(fmt, shape, generator):
    """Packed codes of random nonzero values, either sign: (..., 64) E2M1 or (..., 96) E2M3 bytes
    for each (..., 128) of shape."""
    if fmt == "mxfp4":
        nibble = torch.randint(1, 15, shape, generator=generator)
        nibble = nibble + (nibble >= 8).long()  # code 8 is -0
        return (nibble[..., 0::2] | (nibble[..., 1::2] << 4)).to(torch.uint8)
    field = torch.randint(1, 63, shape, generator=generator)
    field = field + (field >= 32).long()  # code 32 is -0
    return _fp6_pack(field.unflatten(-1, (-1, 32))).flatten(-2)


@pytest.mark.parametrize("fmt", ["mxfp4", "mxfp6"])
@pytest.mark.parametrize("scale_byte", _SCALE_BYTES)
def test_q_pool_decodes_every_scale_byte_as_the_dequantizer(fmt, scale_byte):
    """One-token blocks, so each mean is one decoded value: the scale 2^-127 of byte 0 (whose fp32
    image has an empty exponent field), fp32 denormals near it, and values past fp32's range near
    byte 254, which are inf."""
    generator = torch.Generator().manual_seed(scale_byte)
    codes = _nonzero_codes(fmt, (2, 64, 3, 128), generator).cuda()
    scale = torch.full((2, 64, 3, 4), scale_byte, dtype=torch.uint8, device="cuda")
    dequantize = dequantize_mxfp4_q if fmt == "mxfp4" else dequantize_mxfp6_q
    mean, _, _ = _pool(
        (fmt, None, None), (codes, None, None, scale, None, None), 1, 128, None
    )
    torch.testing.assert_close(
        mean.cpu(), dequantize(codes.cpu(), scale.cpu()), rtol=0, atol=0
    )


@pytest.mark.parametrize("operand", ["k", "v"])
@pytest.mark.parametrize("fmt", ["mxfp4", "mxfp6"])
@pytest.mark.parametrize("scale_byte", _SCALE_BYTES[:5])
def test_kv_pools_decode_the_low_scale_bytes_as_the_dequantizer(
    operand, fmt, scale_byte
):
    """Two full tiles of nonzero codes under one scale byte: every block sum is exact, in any order,
    down to fp32's denormals. Near byte 254 a 64-token sum would leave fp32's range, so the high
    bytes are test_q_pool_decodes_every_scale_byte_as_the_dequantizer's."""
    generator = torch.Generator().manual_seed(scale_byte)
    batch, seqlen, heads, tiles = 2, 256, 3, 2
    records = batch * heads * tiles
    if fmt == "mxfp4":
        raw = _nonzero_codes(fmt, (records * 8192 * 2,), generator)
    elif operand == "k":
        raw = torch.full((records, _MXFP6_K_RECORD), scale_byte, dtype=torch.uint8)
        raw[:, 12288:16384] = 0
        raw[:, :12288] = _nonzero_codes(fmt, (records, 128 * 128), generator)
        raw = raw.flatten()
    else:
        raw = _nonzero_codes(fmt, (records * _MXFP6_V_RECORD * 4 // 3,), generator)
    raw = raw.cuda()
    if operand == "v":
        scale = torch.full((batch, heads, tiles * 512), scale_byte, dtype=torch.uint8)
        dequantize = (
            dequantize_mxfp4_fp6_p_v if fmt == "mxfp4" else dequantize_mxfp6_fp6_p_v
        )
        values = dequantize(raw.cpu(), scale, seqlen)
        operands = (None, None, raw, None, None, scale.cuda())
        formats = (None, None, fmt)
    else:
        scale = torch.full((batch, seqlen, heads, 4), scale_byte, dtype=torch.uint8)
        if fmt == "mxfp4":
            values = dequantize_mxfp4_k(raw.cpu(), scale)
        else:
            values = dequantize_mxfp6_k(raw.cpu(), (batch, seqlen, heads))
        operands = (
            None,
            raw,
            None,
            None,
            scale.cuda() if fmt == "mxfp4" else None,
            None,
        )
        formats = (None, fmt, None)
    means = _pool(formats, operands, 256, 64, (batch, seqlen, heads))
    mean = means[1] if operand == "k" else means[2]
    torch.testing.assert_close(
        mean.cpu(), _sol_attn_block_mean(values, 64), rtol=0, atol=0
    )


@pytest.mark.parametrize("seqlen", [937, 1001])
@pytest.mark.parametrize("block", [64, 128])
def test_the_pools_ignore_what_lies_past_the_sequence(seqlen, block):
    """The packers leave K's bytes past seqlen unwritten; the hop repeats V's last token there.
    Another producer may leave anything there, E8M0 255 included in the scales of a V group with
    no token before seqlen (937's last half), which a zeroed code would turn into NaN.
    """
    tiles = -(-seqlen // 128)
    last = seqlen - (tiles - 1) * 128
    _, k, v = _operands(seqlen, 6)

    def pool(formats, operands):
        return _pool(formats, operands, 256, block, k.shape[:3])

    raw, k_scale = quantize_mxfp4_k(k)
    k_operands = (None, raw, None, None, k_scale, None)
    expected = pool((None, "mxfp4", None), k_operands)
    raw.view(1, 5, tiles, 4, 128, 16)[:, :, -1, :, last:] = 0x77
    _assert_same_means(pool((None, "mxfp4", None), k_operands), expected)

    raw_v, v_scale = quantize_v_mxfp4_fp6_p(v)
    v_operands = (None, None, raw_v, None, None, v_scale)
    expected = pool((None, None, "mxfp4"), v_operands)
    tail = torch.zeros(128, dtype=torch.bool, device="cuda")
    tail[_fp6_p_v_tokens(torch.device("cuda")).flatten() >= last] = True
    records = _records(raw_v, (1, 5, tiles, 4, 2, 2, 32, 16))
    slots = tail.view(2, 2, 32)
    records[:, :, -1].permute(0, 1, 3, 4, 5, 2, 6)[:, :, slots] = 0x77
    # A half's second 32-token group starts 4 tokens into it.
    pad_groups = [g for g in range(4) if (g // 2) * 64 + 4 * (g % 2) >= last]
    v_scale.view(1, 5, tiles, 4, 128)[:, :, -1, pad_groups] = 0xFF
    _assert_same_means(pool((None, None, "mxfp4"), v_operands), expected)


@pytest.mark.parametrize("seqlen", [937, 1001])
@pytest.mark.parametrize("block", [64, 128])
def test_the_mxfp6_pools_ignore_what_lies_past_the_sequence(seqlen, block):
    """Whatever K's last tile and V's codes hold for tokens past seqlen, the pools leave it out:
    K's bytes and scale-tail slots of those tokens (E8M0 255 there, NaN times a zeroed code), and
    the copy of the scales a shifted read takes, which the pool does not read at all; V's codes of
    those tokens, whose scales are shared with real tokens."""
    tiles = -(-seqlen // 128)
    last = seqlen - (tiles - 1) * 128
    _, k, v = _operands(seqlen, 12)

    def pool(formats, operands):
        return _pool(formats, operands, 256, block, k.shape[:3])

    raw, _ = quantize_mxfp6_k(k)
    k_operands = (None, raw, None, None, None, None)
    expected = pool((None, "mxfp6", None), k_operands)
    records = _records(raw, (1, 5, tiles, _MXFP6_K_RECORD))
    gather = torch.as_tensor(_k_lds_order_gather_index(), device="cuda")
    records[:, :, -1, :12288][:, :, gather // 96 >= last] = 0x77
    held, _ = _k_scale_tail_index(1, 128, 1, torch.device("cuda"))
    records[:, :, -1, 16384:16896][:, :, held.view(-1)[:512] // 4 >= last] = 0xFF
    records[:, :, -1, 16896:] = 0xFF
    _assert_same_means(pool((None, "mxfp6", None), k_operands), expected)

    view_v, v_scale = quantize_v_mxfp6_fp6_p(v)
    raw_v = packed_kv_records(view_v, "v", "mxfp6")
    v_operands = (None, None, raw_v, None, None, v_scale)
    expected = pool((None, None, "mxfp6"), v_operands)
    tile = _records(raw_v, (1, 5, tiles, 4, 2, 64, 24))[:, :, -1]
    codes = _fp6_fields(tile)
    codes[:, :, :, _fp6_p_v_mxfp6_tokens(torch.device("cuda")) >= last] = 43
    tile.copy_(_fp6_pack(codes))
    _assert_same_means(pool((None, None, "mxfp6"), v_operands), expected)
