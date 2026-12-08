# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""
Pool MHA v4's packed MXFP4 and MXFP6 Q, K and FP6-P V along the sequence axis into one row per block
of tokens, for Sol-Attn's pooled operands where only the codes are at hand, as on a receiver of
Attention A2A's input hop: the mean of the dequantized values. Also the dequantizers of the same
layouts, the references the kernels are tested against.

The packers rotate Q and K before quantizing (and fold the softmax multiplier into Q), so their
pooled means are in that rotated basis, which routing does not see: the proxy q_mean . k_mean is
invariant to a positive scale and to the shared orthogonal rotation.
"""

from __future__ import annotations

import torch
import triton

from aiter.ops.triton._triton_kernels.attention.sol_attn_pool_mx import (
    MXFP4_V_SCALE_TILE_BYTES,
    MXFP6_K_TILE_BYTES,
    MXFP6_V_SCALE_TILE_BYTES,
    MXFP6_V_TILE_BYTES,
    _sol_attn_pool_mx_qkv_kernel,
    _sol_attn_pool_mxfp4_fp6_p_v_kernel,
    _sol_attn_pool_mxfp4_k_kernel,
    _sol_attn_pool_mxfp4_rows_kernel,
    _sol_attn_pool_mxfp6_fp6_p_v_kernel,
    _sol_attn_pool_mxfp6_k_kernel,
    _sol_attn_pool_mxfp6_rows_kernel,
)
from aiter.ops.triton.quant.mxfp6_fmha_pack import (
    _k_lds_order_gather_index,
    _k_scale_tail_index,
    _qk_field_perm,
    _v_direct_kvtab,
)

__all__ = [
    "dequantize_mxfp4_fp6_p_v",
    "dequantize_mxfp4_k",
    "dequantize_mxfp4_q",
    "dequantize_mxfp6_fp6_p_v",
    "dequantize_mxfp6_k",
    "dequantize_mxfp6_q",
    "sol_attn_pool_mx_qkv",
    "sol_attn_pool_mxfp4_fp6_p_v",
    "sol_attn_pool_mxfp4_k",
    "sol_attn_pool_mxfp4_q",
    "sol_attn_pool_mxfp6_fp6_p_v",
    "sol_attn_pool_mxfp6_k",
    "sol_attn_pool_mxfp6_q",
]

_HEAD_DIM = 128
_TILE_TOKENS = 128
_MXFP6_ROW_BYTES = _HEAD_DIM // 32 * 24
# Tokens per step of each kernel's walk through its block, and warps per program; measured on
# gfx950 at Wan2.2 I2V's shard (75k tokens, 5 heads).
_LAUNCH = {
    "q": {"ROWS": 16, "num_warps": 1},
    "k": {"ROWS": 16, "num_warps": 1},
    "v": {"ROWS": 16, "num_warps": 1},
    "q6": {"ROWS": 16, "num_warps": 1},
    "k6": {"ROWS": 16, "num_warps": 1},
    "v6": {"num_warps": 1},
    "qkv": {"Q_ROWS": 16, "KV_ROWS": 8, "num_warps": 1},
    # The one launch when it pools an MXFP6 operand (f6f4: 37 against 57 us with KV_ROWS 8).
    "qkv_mxfp6": {"Q_ROWS": 16, "KV_ROWS": 16, "num_warps": 1},
}
# The formats sol_attn_pool_mx_qkv pools, by the code its kernel takes; 0 is an operand it skips.
_FORMATS = {None: 0, "mxfp4": 4, "mxfp6": 6}
_E2M1_VALUES = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


def _e2m1(codes: torch.Tensor) -> torch.Tensor:
    table = torch.tensor(_E2M1_VALUES, dtype=torch.float32, device=codes.device)
    return table[codes.long()]


def _e2m3(codes: torch.Tensor) -> torch.Tensor:
    """fp32 values of E2M3 codes: sign in bit 5, a 2-bit exponent of bias 1 and 3 mantissa bits,
    mantissa / 8 for exponent 0."""
    code = codes.to(torch.int32)
    exponent = (code >> 3) & 3
    mantissa = (code & 7).to(torch.float32)
    magnitude = torch.where(
        exponent == 0,
        mantissa / 8,
        torch.exp2(exponent.to(torch.float32) - 1) * (1 + mantissa / 8),
    )
    return torch.where(code >= 32, -magnitude, magnitude)


def _e8m0_factor(scale: torch.Tensor) -> torch.Tensor:
    """2^(scale - 127) per E8M0 byte, 2^-127 for the code 0 as the kernels' decode has it."""
    return torch.exp2(scale.to(torch.float32) - 127.0)


def _nibbles(raw: torch.Tensor) -> torch.Tensor:
    """(..., n) packed bytes -> (..., n, 2) E2M1 codes, the low nibble first."""
    return torch.stack((raw & 15, raw >> 4), dim=-1)


def _fp6_fields(raw: torch.Tensor) -> torch.Tensor:
    """(..., 24) packed bytes -> (..., 32) six-bit codes in the order packed, four per 3 bytes,
    little endian."""
    group = raw.unflatten(-1, (8, 3)).to(torch.int32)
    word = group[..., 0] | (group[..., 1] << 8) | (group[..., 2] << 16)
    shift = torch.arange(0, 24, 6, dtype=torch.int32, device=raw.device)
    return ((word.unsqueeze(-1) >> shift) & 63).flatten(-2)


def _fp6_channels(raw: torch.Tensor) -> torch.Tensor:
    """(..., 24) packed bytes of a row-major MXFP6 run -> (..., 32) codes in channel order."""
    fields = _fp6_fields(raw)
    perm = torch.as_tensor(_qk_field_perm(), dtype=torch.long, device=raw.device)
    return torch.empty_like(fields).index_copy_(fields.dim() - 1, perm, fields)


def _records(view: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
    """The packed backing buffer under an MHA v4 K or V view, as contiguous records of `shape`."""
    strides, stride = [], 1
    for size in reversed(shape):
        strides.append(stride)
        stride *= size
    return torch.as_strided(
        view, shape, tuple(reversed(strides)), view.storage_offset()
    )


def _fp6_p_v_tokens(device: torch.device) -> torch.Tensor:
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


def _fp6_p_v_mxfp6_tokens(device: torch.device) -> torch.Tensor:
    """(2, 64, 32) int64: the token within its tile each (half, row, code) of an FP6-P MXFP6 V
    record holds. quantize_v_mxfp6_fp6_p packs the canonical MXFP6 V layout, whose (row, code)
    slots the direct table maps to tokens, over the tokens in the FP6-P order, which swaps bits 2
    and 5 of the token within its half."""
    slot = torch.as_tensor(_v_direct_kvtab(), dtype=torch.long, device=device)
    token = (slot & ~0x24) | ((slot & 0x04) << 3) | ((slot & 0x20) >> 3)
    return torch.arange(2, device=device).view(2, 1, 1) * 64 + token


def _check_codes(name: str, tensor: torch.Tensor, scale: torch.Tensor) -> None:
    if tensor.dtype != torch.uint8 or scale.dtype != torch.uint8:
        raise ValueError(
            f"{name}: MX codes and E8M0 scales are uint8, got {tensor.dtype} and {scale.dtype}"
        )
    if not tensor.is_cuda:
        raise ValueError(f"{name}: the packed operand must be on a GPU")


def _check_q(q: torch.Tensor, q_scale: torch.Tensor) -> None:
    _check_codes("MXFP4 Q", q, q_scale)
    if q.dim() != 4 or q.shape[-1] != _HEAD_DIM // 2 or q.stride(-1) != 1:
        raise ValueError(
            f"MXFP4 Q must be (batch, seqlen, heads, 64) bytes with a contiguous last dim, got {tuple(q.shape)}"
        )
    if tuple(q_scale.shape) != (*q.shape[:3], _HEAD_DIM // 32):
        raise ValueError(
            f"MXFP4 Q scale must be {(*q.shape[:3], 4)}, got {tuple(q_scale.shape)}"
        )


def _check_k(k: torch.Tensor, k_scale: torch.Tensor) -> None:
    _check_codes("MXFP4 K", k, k_scale)
    if k_scale.dim() != 4 or k_scale.shape[-1] != _HEAD_DIM // 32:
        raise ValueError(
            f"MXFP4 K scale must be (batch, seqlen, heads, 4), got {tuple(k_scale.shape)}"
        )
    if tuple(k.shape) != (*k_scale.shape[:3], _HEAD_DIM // 2):
        raise ValueError(
            f"MXFP4 K must be mxfp4_k_view's (batch, seqlen, heads, 64), got {tuple(k.shape)}"
        )


def _check_v(v: torch.Tensor, v_scale: torch.Tensor) -> tuple[int, int, int, int]:
    """(batch, seqlen, heads, tiles) of an FP6-P MXFP4 V view and its scale image."""
    _check_codes("FP6-P MXFP4 V", v, v_scale)
    if v.dim() != 4 or v.shape[-1] != _HEAD_DIM or v_scale.dim() != 3:
        raise ValueError(
            f"FP6-P MXFP4 V must be mxfp4_v_view's (batch, seqlen, heads, 128) with a (batch, heads, "
            f"tiles * 512) scale, got {tuple(v.shape)} and {tuple(v_scale.shape)}"
        )
    batch, seqlen, heads, _ = v.shape
    tiles = triton.cdiv(seqlen, _TILE_TOKENS)
    if tuple(v_scale.shape) != (batch, heads, tiles * MXFP4_V_SCALE_TILE_BYTES):
        raise ValueError(
            f"FP6-P MXFP4 V scale must be {(batch, heads, tiles * 512)}, got {tuple(v_scale.shape)}"
        )
    return batch, seqlen, heads, tiles


def _check_q6(q: torch.Tensor, q_scale: torch.Tensor) -> None:
    _check_codes("MXFP6 Q", q, q_scale)
    if q.dim() != 4 or q.shape[-1] != _MXFP6_ROW_BYTES or q.stride(-1) != 1:
        raise ValueError(
            f"MXFP6 Q must be (batch, seqlen, heads, 96) bytes with a contiguous last dim, got {tuple(q.shape)}"
        )
    if tuple(q_scale.shape) != (*q.shape[:3], _HEAD_DIM // 32):
        raise ValueError(
            f"MXFP6 Q scale must be {(*q.shape[:3], 4)}, got {tuple(q_scale.shape)}"
        )


def _check_k6(k: torch.Tensor) -> tuple[int, int, int, int]:
    """(batch, seqlen, heads, tiles) of an LDS-order MXFP6 K view."""
    if k.dtype != torch.uint8 or not k.is_cuda:
        raise ValueError(f"MXFP6 K must be uint8 codes on a GPU, got {k.dtype}")
    if k.dim() != 4 or k.shape[-1] != _MXFP6_ROW_BYTES:
        raise ValueError(
            f"MXFP6 K must be mxfp6_k_view's (batch, seqlen, heads, 96), got {tuple(k.shape)}"
        )
    batch, seqlen, heads, _ = k.shape
    tiles = triton.cdiv(seqlen, _TILE_TOKENS)
    record = MXFP6_K_TILE_BYTES
    expected = (heads * tiles * record, record // _TILE_TOKENS, tiles * record, 1)
    if k.stride() != expected:
        raise ValueError(
            f"MXFP6 K must be mxfp6_k_view's view, strides {expected}, got {k.stride()}"
        )
    return batch, seqlen, heads, tiles


def _check_v6(v: torch.Tensor, v_scale: torch.Tensor) -> tuple[int, int, int, int]:
    """(batch, seqlen, heads, tiles) of an FP6-P MXFP6 V view and its scale image."""
    _check_codes("FP6-P MXFP6 V", v, v_scale)
    if v.dim() != 4 or v.shape[-1] != _HEAD_DIM or v_scale.dim() != 3:
        raise ValueError(
            f"FP6-P MXFP6 V must be quantize_v_mxfp6_fp6_p's (batch, seqlen, heads, 128) with a "
            f"(batch, heads, tiles * 512) scale, got {tuple(v.shape)} and {tuple(v_scale.shape)}"
        )
    batch, seqlen, heads, _ = v.shape
    tiles = triton.cdiv(seqlen, _TILE_TOKENS)
    record = MXFP6_V_TILE_BYTES
    expected = (heads * tiles * record, record // _TILE_TOKENS, tiles * record, 1)
    if v.stride() != expected:
        raise ValueError(
            f"FP6-P MXFP6 V must be quantize_v_mxfp6_fp6_p's view, strides {expected}, got "
            f"{v.stride()}"
        )
    if tuple(v_scale.shape) != (batch, heads, tiles * MXFP6_V_SCALE_TILE_BYTES):
        raise ValueError(
            f"FP6-P MXFP6 V scale must be {(batch, heads, tiles * 512)}, got {tuple(v_scale.shape)}"
        )
    return batch, seqlen, heads, tiles


def _check_kv_block(block: int) -> None:
    if block not in (64, _TILE_TOKENS):
        raise ValueError(
            f"packed MX K/V pool in blocks of 64 or 128 tokens, got {block}"
        )


def dequantize_mxfp4_q(q: torch.Tensor, q_scale: torch.Tensor) -> torch.Tensor:
    """fp32 (batch, seqlen, heads, 128) values of a row-major MXFP4 Q, as quantize_mxfp4_q packs it."""
    _check_q(q, q_scale)
    values = _e2m1(_nibbles(q)).flatten(-2)
    return values * _e8m0_factor(q_scale).repeat_interleave(32, dim=-1)


def dequantize_mxfp4_k(k: torch.Tensor, k_scale: torch.Tensor) -> torch.Tensor:
    """fp32 (batch, seqlen, heads, 128) values of a coalesced MXFP4 K, as quantize_mxfp4_k packs it."""
    _check_k(k, k_scale)
    batch, seqlen, heads, _ = k_scale.shape
    tiles = triton.cdiv(seqlen, _TILE_TOKENS)
    records = _records(k, (batch, heads, tiles, 4, _TILE_TOKENS, 16))
    values = _e2m1(_nibbles(records)).flatten(
        -2
    )  # (batch, heads, tile, chunk, token, 32)
    scale = torch.nn.functional.pad(
        k_scale, (0, 0, 0, 0, 0, tiles * _TILE_TOKENS - seqlen)
    )
    scale = scale.view(batch, tiles, _TILE_TOKENS, heads, 4).permute(0, 3, 1, 4, 2)
    values = values * _e8m0_factor(scale).unsqueeze(-1)
    values = values.permute(0, 2, 4, 1, 3, 5).reshape(
        batch, tiles * _TILE_TOKENS, heads, _HEAD_DIM
    )
    return values[:, :seqlen]


def dequantize_mxfp4_fp6_p_v(v: torch.Tensor, v_scale: torch.Tensor) -> torch.Tensor:
    """fp32 (batch, seqlen, heads, 128) values of an MXFP4 V packed for the FP6-P rows, as
    quantize_v_mxfp4_fp6_p packs it."""
    batch, seqlen, heads, tiles = _check_v(v, v_scale)
    records = _records(v, (batch, heads, tiles, 4, 2, 2, 32, 16))
    values = _e2m1(
        _nibbles(records)
    )  # (batch, heads, tile, channel block, half, token block, column, pair, nibble)
    scale = v_scale.view(batch, heads, tiles, 2, 2, 16, 2, 4).permute(
        0, 1, 2, 7, 3, 4, 5, 6
    )
    values = values * _e8m0_factor(scale).unsqueeze(6)
    # (batch, heads, tile, half, token block, column, channel block, pair, nibble)
    values = values.permute(0, 1, 2, 4, 5, 6, 3, 7, 8).reshape(
        batch, heads, tiles, _TILE_TOKENS, _HEAD_DIM
    )
    tiled = torch.empty_like(values).index_copy_(
        3, _fp6_p_v_tokens(v.device).flatten(), values
    )
    tiled = tiled.view(batch, heads, tiles * _TILE_TOKENS, _HEAD_DIM).transpose(1, 2)
    return tiled[:, :seqlen]


def dequantize_mxfp6_q(q: torch.Tensor, q_scale: torch.Tensor) -> torch.Tensor:
    """fp32 (batch, seqlen, heads, 128) values of a row-major MXFP6 Q, as quantize_mxfp6_q packs it."""
    _check_q6(q, q_scale)
    codes = _fp6_channels(q.unflatten(-1, (_HEAD_DIM // 32, 24)))
    return (_e2m3(codes) * _e8m0_factor(q_scale).unsqueeze(-1)).flatten(-2)


def dequantize_mxfp6_k(k: torch.Tensor) -> torch.Tensor:
    """fp32 (batch, seqlen, heads, 128) values of an LDS-order MXFP6 K, as quantize_mxfp6_k packs it:
    k is mxfp6_k_view's view. The scales are read from its tiles' scale tails, as the attention
    kernel reads them; the separate scale image is a copy."""
    batch, seqlen, heads, tiles = _check_k6(k)
    device = k.device
    records = _records(k, (batch, heads, tiles, MXFP6_K_TILE_BYTES))
    image = records[..., : _TILE_TOKENS * _MXFP6_ROW_BYTES]
    # The packer put token-major row byte gather[p] at position p of the image.
    gather = torch.as_tensor(_k_lds_order_gather_index(), device=device)
    rows = image.new_empty(image.shape).index_copy_(3, gather, image)
    rows = rows.view(batch, heads, tiles, _TILE_TOKENS, _HEAD_DIM // 32, 24)
    # The tail's first 512 bytes hold the tile's own scales; the packer's index gives, per byte,
    # the token * 4 + group it holds.
    held, _ = _k_scale_tail_index(1, _TILE_TOKENS, 1, device)
    slot = torch.empty(512, dtype=torch.long, device=device)
    slot[held.view(-1)[:512]] = torch.arange(512, device=device)
    tail = 16384 + slot.view(_TILE_TOKENS, _HEAD_DIM // 32)
    values = _e2m3(_fp6_channels(rows)) * _e8m0_factor(records[..., tail]).unsqueeze(-1)
    values = values.flatten(-2).permute(0, 2, 3, 1, 4)
    return values.reshape(batch, tiles * _TILE_TOKENS, heads, _HEAD_DIM)[:, :seqlen]


def dequantize_mxfp6_fp6_p_v(v: torch.Tensor, v_scale: torch.Tensor) -> torch.Tensor:
    """fp32 (batch, seqlen, heads, 128) values of an MXFP6 V packed for the FP6-P rows, as
    quantize_v_mxfp6_fp6_p packs it."""
    batch, seqlen, heads, tiles = _check_v6(v, v_scale)
    device = v.device
    # (batch, heads, tile, channel group, half, row, code)
    codes = _fp6_fields(_records(v, (batch, heads, tiles, 4, 2, 64, 24)))
    scale = v_scale.unflatten(-1, (tiles, 2, 64, 4)).permute(0, 1, 2, 5, 3, 4)
    values = _e2m3(codes) * _e8m0_factor(scale).unsqueeze(-1)
    # Row L of channel group n is channel 32n + L % 32 over the tokens of its codes.
    row = torch.arange(64, device=device)
    channel = torch.arange(4, device=device).view(4, 1) * 32 + row % 32
    index = _fp6_p_v_mxfp6_tokens(device).unsqueeze(0) * _HEAD_DIM + channel.view(
        4, 1, 64, 1
    )
    tiled = values.new_empty(batch, heads, tiles, _TILE_TOKENS * _HEAD_DIM)
    tiled.index_copy_(3, index.flatten(), values.flatten(3))
    tiled = tiled.view(batch, heads, tiles * _TILE_TOKENS, _HEAD_DIM).transpose(1, 2)
    return tiled[:, :seqlen]


def _pooled(
    batch: int, num_blocks: int, heads: int, device: torch.device
) -> torch.Tensor:
    return torch.empty(
        (batch, num_blocks, heads, _HEAD_DIM), dtype=torch.float32, device=device
    )


def _q_rows(block: int, rows: int) -> int:
    """Tokens per step of the Q kernel's walk through a block of `block` tokens."""
    if block < 1 or block & (block - 1):
        raise ValueError(f"MX Q pools in power-of-two blocks, got {block}")
    return min(rows, block)


def sol_attn_pool_mxfp4_q(
    q: torch.Tensor, q_scale: torch.Tensor, block: int
) -> torch.Tensor:
    """
    The mean of a row-major MXFP4 Q's dequantized values over each `block` tokens, fp32 (batch,
    ceil(seqlen / block), heads, 128), a short last block divided by its real token count. In the
    packer's basis: rotated, and scaled by any multiplier it folded in.
    """
    _check_q(q, q_scale)
    batch, seqlen, heads, _ = q.shape
    rows = _q_rows(block, _LAUNCH["q"]["ROWS"])
    num_blocks = triton.cdiv(seqlen, block)
    mean = _pooled(batch, num_blocks, heads, q.device)
    _sol_attn_pool_mxfp4_rows_kernel[(batch * num_blocks * heads,)](
        q,
        q_scale,
        mean,
        seqlen,
        heads,
        num_blocks,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q_scale.stride(0),
        q_scale.stride(1),
        q_scale.stride(2),
        q_scale.stride(3),
        BLOCK=block,
        ROWS=rows,
        num_warps=_LAUNCH["q"]["num_warps"],
    )
    return mean


def sol_attn_pool_mxfp4_k(
    k: torch.Tensor, k_scale: torch.Tensor, block: int
) -> torch.Tensor:
    """
    The mean of a coalesced MXFP4 K's dequantized values over each `block` (64 or 128) tokens, fp32
    (batch, ceil(seqlen / block), heads, 128), a short last block divided by its real token count.
    In the packer's rotated basis. k is mxfp4_k_view's view; seqlen is its logical length.
    """
    _check_k(k, k_scale)
    _check_kv_block(block)
    batch, seqlen, heads, _ = k_scale.shape
    tiles = triton.cdiv(seqlen, _TILE_TOKENS)
    num_blocks = triton.cdiv(seqlen, block)
    mean = _pooled(batch, num_blocks, heads, k.device)
    _sol_attn_pool_mxfp4_k_kernel[(batch * num_blocks * heads,)](
        k,
        k_scale,
        mean,
        seqlen,
        heads,
        tiles,
        num_blocks,
        k_scale.stride(0),
        k_scale.stride(1),
        k_scale.stride(2),
        k_scale.stride(3),
        BLOCK=block,
        **_LAUNCH["k"],
    )
    return mean


def sol_attn_pool_mxfp4_fp6_p_v(
    v: torch.Tensor, v_scale: torch.Tensor, block: int
) -> torch.Tensor:
    """
    The mean of an FP6-P MXFP4 V's dequantized values over each `block` (64 or 128) tokens, fp32
    (batch, ceil(seqlen / block), heads, 128), a short last block divided by its real token count.
    v is mxfp4_v_view's view; seqlen is its logical length.
    """
    batch, seqlen, heads, tiles = _check_v(v, v_scale)
    _check_kv_block(block)
    num_blocks = triton.cdiv(seqlen, block)
    mean = _pooled(batch, num_blocks, heads, v.device)
    _sol_attn_pool_mxfp4_fp6_p_v_kernel[(batch * num_blocks * heads,)](
        v,
        v_scale,
        mean,
        seqlen,
        heads,
        tiles,
        num_blocks,
        BLOCK=block,
        **_LAUNCH["v"],
    )
    return mean


def sol_attn_pool_mxfp6_q(
    q: torch.Tensor, q_scale: torch.Tensor, block: int
) -> torch.Tensor:
    """sol_attn_pool_mxfp4_q for a row-major MXFP6 Q, as quantize_mxfp6_q packs it."""
    _check_q6(q, q_scale)
    batch, seqlen, heads, _ = q.shape
    rows = _q_rows(block, _LAUNCH["q6"]["ROWS"])
    num_blocks = triton.cdiv(seqlen, block)
    mean = _pooled(batch, num_blocks, heads, q.device)
    _sol_attn_pool_mxfp6_rows_kernel[(batch * num_blocks * heads,)](
        q,
        q_scale,
        mean,
        seqlen,
        heads,
        num_blocks,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q_scale.stride(0),
        q_scale.stride(1),
        q_scale.stride(2),
        q_scale.stride(3),
        BLOCK=block,
        ROWS=rows,
        num_warps=_LAUNCH["q6"]["num_warps"],
    )
    return mean


def sol_attn_pool_mxfp6_k(k: torch.Tensor, block: int) -> torch.Tensor:
    """sol_attn_pool_mxfp4_k for an LDS-order MXFP6 K: k is mxfp6_k_view's view, whose tiles hold
    the scales the pool reads."""
    batch, seqlen, heads, tiles = _check_k6(k)
    _check_kv_block(block)
    num_blocks = triton.cdiv(seqlen, block)
    mean = _pooled(batch, num_blocks, heads, k.device)
    _sol_attn_pool_mxfp6_k_kernel[(batch * num_blocks * heads,)](
        k, mean, seqlen, heads, tiles, num_blocks, BLOCK=block, **_LAUNCH["k6"]
    )
    return mean


def sol_attn_pool_mxfp6_fp6_p_v(
    v: torch.Tensor, v_scale: torch.Tensor, block: int
) -> torch.Tensor:
    """sol_attn_pool_mxfp4_fp6_p_v for an FP6-P MXFP6 V, as quantize_v_mxfp6_fp6_p packs it."""
    batch, seqlen, heads, tiles = _check_v6(v, v_scale)
    _check_kv_block(block)
    num_blocks = triton.cdiv(seqlen, block)
    mean = _pooled(batch, num_blocks, heads, v.device)
    _sol_attn_pool_mxfp6_fp6_p_v_kernel[(batch * num_blocks * heads,)](
        v, v_scale, mean, seqlen, heads, tiles, num_blocks, BLOCK=block, **_LAUNCH["v6"]
    )
    return mean


def sol_attn_pool_mx_qkv(
    q: torch.Tensor | None,
    q_scale: torch.Tensor | None,
    k: torch.Tensor | None,
    k_scale: torch.Tensor | None,
    v: torch.Tensor | None,
    v_scale: torch.Tensor | None,
    q_block: int,
    kv_block: int,
    q_format: str | None = "mxfp4",
    k_format: str | None = "mxfp4",
    v_format: str | None = "mxfp4",
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """
    The per-operand pools in one launch: Q over `q_block` tokens and K and the FP6-P V over
    `kv_block`, each in its format, "mxfp4" or "mxfp6", or None for an operand pooled elsewhere,
    whose tensors are not read and whose mean is None. An MXFP6 K takes no k_scale (its scales are
    in its tiles). The same means as the per-operand functions.

    Under torch.compile this is a custom op, so that the kernel keeps Triton's own launch: Inductor
    recompiles a traced Triton kernel without the JIT's 32-bit pointer-range hints, and without
    them gfx950 addresses every load in 64 bits and this kernel spills (twice as slow in Wan).
    """
    codes = []
    for operand, fmt in (("q", q_format), ("k", k_format), ("v", v_format)):
        if fmt not in _FORMATS:
            raise ValueError(
                f"{operand}_format must be 'mxfp4', 'mxfp6' or None, got {fmt!r}"
            )
        codes.append(_FORMATS[fmt])
    if not any(codes):
        raise ValueError("sol_attn_pool_mx_qkv needs at least one operand to pool")
    # The kernel takes a pointer for every operand; one it skips gets any tensor that is pooled.
    present = q if codes[0] else k if codes[1] else v
    tensors = [
        present if t is None else t for t in (q, q_scale, k, k_scale, v, v_scale)
    ]
    pool = _pool_qkv_op if torch.compiler.is_compiling() else _pool_qkv
    means = pool(*tensors, q_block, kv_block, *codes)
    return tuple([mean if code else None for mean, code in zip(means, codes)])


@torch.library.custom_op("aiter::sol_attn_pool_mx_qkv", mutates_args=())
def _pool_qkv_op(
    q: torch.Tensor,
    q_scale: torch.Tensor,
    k: torch.Tensor,
    k_scale: torch.Tensor,
    v: torch.Tensor,
    v_scale: torch.Tensor,
    q_block: int,
    kv_block: int,
    q_format: int,
    k_format: int,
    v_format: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _pool_qkv(
        q,
        q_scale,
        k,
        k_scale,
        v,
        v_scale,
        q_block,
        kv_block,
        q_format,
        k_format,
        v_format,
    )


@_pool_qkv_op.register_fake
def _pool_qkv_op_fake(
    q: torch.Tensor,
    q_scale: torch.Tensor,
    k: torch.Tensor,
    k_scale: torch.Tensor,
    v: torch.Tensor,
    v_scale: torch.Tensor,
    q_block: int,
    kv_block: int,
    q_format: int,
    k_format: int,
    v_format: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    def mean(x: torch.Tensor, code: int, block: int) -> torch.Tensor:
        if not code:
            return x.new_empty((0,), dtype=torch.float32)
        batch, seqlen, heads = x.shape[:3]
        blocks = -(-seqlen // block)
        return x.new_empty((batch, blocks, heads, _HEAD_DIM), dtype=torch.float32)

    return (
        mean(q, q_format, q_block),
        mean(k, k_format, kv_block),
        mean(v, v_format, kv_block),
    )


def _pool_qkv(
    q: torch.Tensor,
    q_scale: torch.Tensor,
    k: torch.Tensor,
    k_scale: torch.Tensor,
    v: torch.Tensor,
    v_scale: torch.Tensor,
    q_block: int,
    kv_block: int,
    q_format: int,
    k_format: int,
    v_format: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if q_format == 4:
        _check_q(q, q_scale)
    elif q_format == 6:
        _check_q6(q, q_scale)
    if k_format == 4:
        _check_k(k, k_scale)
    elif k_format == 6:
        _check_k6(k)
    if v_format == 4:
        _check_v(v, v_scale)
    elif v_format == 6:
        _check_v6(v, v_scale)
    kv = [x.shape[:3] for x, code in ((k, k_format), (v, v_format)) if code]
    if kv:
        _check_kv_block(kv_block)
    if len(kv) == 2 and kv[0] != kv[1]:
        raise ValueError(
            f"K and V must share the batch, key length and heads, got {tuple(kv[0])} and "
            f"{tuple(kv[1])}"
        )
    batch_seen = {
        x.shape[0] for x, code in zip((q, k, v), (q_format, k_format, v_format)) if code
    }
    if len(batch_seen) != 1:
        raise ValueError(f"Q, K and V must share the batch, got {sorted(batch_seen)}")
    device = (q if q_format else k if k_format else v).device
    batch = batch_seen.pop()
    _, seqlen_q, heads_q = q.shape[:3] if q_format else (batch, 0, 0)
    _, seqlen_kv, heads_kv = kv[0] if kv else (batch, 0, 0)
    q_blocks = triton.cdiv(seqlen_q, q_block) if q_format else 0
    kv_blocks = triton.cdiv(seqlen_kv, kv_block) if kv else 0
    tiles = triton.cdiv(seqlen_kv, _TILE_TOKENS)
    q_programs = batch * q_blocks * heads_q
    kv_programs = batch * kv_blocks * heads_kv
    k_programs = kv_programs if k_format else 0
    v_programs = kv_programs if v_format else 0

    def mean(code: int, blocks: int, heads: int) -> torch.Tensor:
        if not code:
            # A custom op's outputs may not alias each other, so each skipped one gets its own.
            return torch.empty((0,), dtype=torch.float32, device=device)
        return _pooled(batch, blocks, heads, device)

    q_mean = mean(q_format, q_blocks, heads_q)
    k_mean = mean(k_format, kv_blocks, heads_kv)
    v_mean = mean(v_format, kv_blocks, heads_kv)
    present = q_mean if q_format else k_mean if k_format else v_mean
    launch = _LAUNCH["qkv_mxfp6" if 6 in (q_format, k_format, v_format) else "qkv"]
    _sol_attn_pool_mx_qkv_kernel[(q_programs + k_programs + v_programs,)](
        q,
        q_scale,
        q_mean if q_format else present,
        k,
        k_scale,
        k_mean if k_format else present,
        v,
        v_scale,
        v_mean if v_format else present,
        seqlen_q,
        seqlen_kv,
        heads_q,
        heads_kv,
        q_blocks,
        kv_blocks,
        tiles,
        q_programs,
        k_programs,
        *(q.stride()[:3] if q_format else (0, 0, 0)),
        *(q_scale.stride() if q_format else (0, 0, 0, 0)),
        *(k_scale.stride() if k_format == 4 else (0, 0, 0, 0)),
        Q_FORMAT=q_format,
        K_FORMAT=k_format,
        V_FORMAT=v_format,
        Q_BLOCK=q_block,
        KV_BLOCK=kv_block,
        Q_ROWS=_q_rows(q_block, launch["Q_ROWS"]) if q_format else 1,
        KV_ROWS=launch["KV_ROWS"],
        num_warps=launch["num_warps"],
    )
    return q_mean, k_mean, v_mean
