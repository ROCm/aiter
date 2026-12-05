# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""
Pool MHA v4's packed MXFP4 Q, K and FP6-P V along the sequence axis into one row per block of
tokens, for Sol-Attn's pooled operands where only the codes are at hand, as on a receiver of
Attention A2A's input hop: the mean of the dequantized values. Also the dequantizers of the same
layouts, the references the kernels are tested against.

The packers rotate Q and K before quantizing (and fold the softmax multiplier into Q), so their
pooled means are in that rotated basis, which routing does not see: the proxy q_mean . k_mean is
invariant to a positive scale and to the shared orthogonal rotation.
"""

from __future__ import annotations

import torch
import triton

from aiter.ops.triton._triton_kernels.attention.sol_attn_pool_mxfp4 import (
    MXFP4_V_SCALE_TILE_BYTES,
    _sol_attn_pool_mxfp4_fp6_p_v_kernel,
    _sol_attn_pool_mxfp4_k_kernel,
    _sol_attn_pool_mxfp4_qkv_kernel,
    _sol_attn_pool_mxfp4_rows_kernel,
)

__all__ = [
    "dequantize_mxfp4_fp6_p_v",
    "dequantize_mxfp4_k",
    "dequantize_mxfp4_q",
    "sol_attn_pool_mxfp4_fp6_p_v",
    "sol_attn_pool_mxfp4_k",
    "sol_attn_pool_mxfp4_q",
    "sol_attn_pool_mxfp4_qkv",
]

_HEAD_DIM = 128
_TILE_TOKENS = 128
# Tokens per step of each kernel's walk through its block, and warps per program; measured on
# gfx950 at Wan2.2 I2V's shard (75k tokens, 5 heads).
_LAUNCH = {
    "q": {"ROWS": 16, "num_warps": 1},
    "k": {"ROWS": 16, "num_warps": 1},
    "v": {"ROWS": 16, "num_warps": 1},
    "qkv": {"Q_ROWS": 16, "KV_ROWS": 8, "num_warps": 1},
}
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


def _e8m0_factor(scale: torch.Tensor) -> torch.Tensor:
    """2^(scale - 127) per E8M0 byte, 2^-127 for the code 0 as the kernels' decode has it."""
    return torch.exp2(scale.to(torch.float32) - 127.0)


def _nibbles(raw: torch.Tensor) -> torch.Tensor:
    """(..., n) packed bytes -> (..., n, 2) E2M1 codes, the low nibble first."""
    return torch.stack((raw & 15, raw >> 4), dim=-1)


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


def _check_codes(name: str, tensor: torch.Tensor, scale: torch.Tensor) -> None:
    if tensor.dtype != torch.uint8 or scale.dtype != torch.uint8:
        raise ValueError(
            f"{name}: MXFP4 codes and E8M0 scales are uint8, got {tensor.dtype} and {scale.dtype}"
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


def _check_kv_block(block: int) -> None:
    if block not in (64, _TILE_TOKENS):
        raise ValueError(
            f"packed MXFP4 K/V pool in blocks of 64 or 128 tokens, got {block}"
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


def _pooled(
    batch: int, num_blocks: int, heads: int, device: torch.device
) -> torch.Tensor:
    return torch.empty(
        (batch, num_blocks, heads, _HEAD_DIM), dtype=torch.float32, device=device
    )


def _q_rows(block: int, rows: int) -> int:
    """Tokens per step of the Q kernel's walk through a block of `block` tokens."""
    if block < 1 or block & (block - 1):
        raise ValueError(f"MXFP4 Q pools in power-of-two blocks, got {block}")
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


def sol_attn_pool_mxfp4_qkv(
    q: torch.Tensor,
    q_scale: torch.Tensor,
    k: torch.Tensor,
    k_scale: torch.Tensor,
    v: torch.Tensor,
    v_scale: torch.Tensor,
    q_block: int,
    kv_block: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    sol_attn_pool_mxfp4_q over `q_block` tokens and sol_attn_pool_mxfp4_k and
    sol_attn_pool_mxfp4_fp6_p_v over `kv_block` in one launch: the same three means.

    Under torch.compile this is a custom op, so that the kernel keeps Triton's own launch: Inductor
    recompiles a traced Triton kernel without the JIT's 32-bit pointer-range hints, and without
    them gfx950 addresses every load in 64 bits and this kernel spills (twice as slow in Wan).
    """
    if torch.compiler.is_compiling():
        return _pool_qkv_op(q, q_scale, k, k_scale, v, v_scale, q_block, kv_block)
    return _pool_qkv(q, q_scale, k, k_scale, v, v_scale, q_block, kv_block)


@torch.library.custom_op("aiter::sol_attn_pool_mxfp4_qkv", mutates_args=())
def _pool_qkv_op(
    q: torch.Tensor,
    q_scale: torch.Tensor,
    k: torch.Tensor,
    k_scale: torch.Tensor,
    v: torch.Tensor,
    v_scale: torch.Tensor,
    q_block: int,
    kv_block: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _pool_qkv(q, q_scale, k, k_scale, v, v_scale, q_block, kv_block)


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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch, seqlen_q, heads_q, _ = q.shape
    _, seqlen_kv, heads_kv, _ = k_scale.shape
    q_blocks = -(-seqlen_q // q_block)
    kv_blocks = -(-seqlen_kv // kv_block)
    return (
        q.new_empty((batch, q_blocks, heads_q, _HEAD_DIM), dtype=torch.float32),
        q.new_empty((batch, kv_blocks, heads_kv, _HEAD_DIM), dtype=torch.float32),
        q.new_empty((batch, kv_blocks, heads_kv, _HEAD_DIM), dtype=torch.float32),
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _check_q(q, q_scale)
    _check_k(k, k_scale)
    batch, seqlen_kv, heads_kv, tiles = _check_v(v, v_scale)
    if tuple(k_scale.shape[:3]) != (batch, seqlen_kv, heads_kv) or q.shape[0] != batch:
        raise ValueError(
            f"Q, K and V must share the batch and K and V the key length and heads, got Q "
            f"{tuple(q.shape[:3])}, K {tuple(k_scale.shape[:3])} and V {(batch, seqlen_kv, heads_kv)}"
        )
    _check_kv_block(kv_block)
    q_rows = _q_rows(q_block, _LAUNCH["qkv"]["Q_ROWS"])
    _, seqlen_q, heads_q, _ = q.shape
    q_blocks = triton.cdiv(seqlen_q, q_block)
    kv_blocks = triton.cdiv(seqlen_kv, kv_block)
    q_mean = _pooled(batch, q_blocks, heads_q, q.device)
    k_mean = _pooled(batch, kv_blocks, heads_kv, q.device)
    v_mean = _pooled(batch, kv_blocks, heads_kv, q.device)
    q_programs = batch * q_blocks * heads_q
    kv_programs = batch * kv_blocks * heads_kv
    _sol_attn_pool_mxfp4_qkv_kernel[(q_programs + 2 * kv_programs,)](
        q,
        q_scale,
        q_mean,
        k,
        k_scale,
        k_mean,
        v,
        v_scale,
        v_mean,
        seqlen_q,
        seqlen_kv,
        heads_q,
        heads_kv,
        q_blocks,
        kv_blocks,
        tiles,
        q_programs,
        kv_programs,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q_scale.stride(0),
        q_scale.stride(1),
        q_scale.stride(2),
        q_scale.stride(3),
        k_scale.stride(0),
        k_scale.stride(1),
        k_scale.stride(2),
        k_scale.stride(3),
        Q_BLOCK=q_block,
        KV_BLOCK=kv_block,
        Q_ROWS=q_rows,
        KV_ROWS=_LAUNCH["qkv"]["KV_ROWS"],
        num_warps=_LAUNCH["qkv"]["num_warps"],
    )
    return q_mean, k_mean, v_mean
