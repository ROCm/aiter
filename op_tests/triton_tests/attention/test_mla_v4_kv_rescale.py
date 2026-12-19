# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aiter.ops.triton.attention.mla_v4_kv_rescale import (
    SUPPORTED_ARCHS,
    to_dma_kv_layout,
)
from aiter.ops.triton.utils._triton import arch_info

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or arch_info.get_arch() not in SUPPORTED_ARCHS,
    reason=f"to_dma_kv_layout requires one of {SUPPORTED_ARCHS}",
)

_D_NOPE = 448
_D_PADDED = 512
_D_ROPE = 64
_BLK = 32
_NBLK = _D_NOPE // _BLK
_FP8_MAX = 448.0


def _pack_served_nope(real: torch.Tensor) -> torch.Tensor:
    """Pack ``[rows, 448]`` fp32 values into ``[rows, 512]`` served MXFP8 rows."""
    rows = real.shape[0]
    blk = real.reshape(rows, _NBLK, _BLK)
    amax = blk.abs().amax(dim=-1)

    e_unbiased = torch.ceil(torch.log2(amax.clamp(min=1e-30) / _FP8_MAX)).to(
        torch.int32
    )
    e_unbiased = torch.where(amax == 0, torch.zeros_like(e_unbiased), e_unbiased)
    e_byte = (e_unbiased + 127).clamp(0, 255).to(torch.uint8)
    scale = torch.exp2(e_unbiased.to(torch.float32)).unsqueeze(-1)
    q = (blk / scale).to(torch.float8_e4m3fn).reshape(rows, _D_NOPE)

    packed = torch.full((rows, _D_PADDED), 0xFF, dtype=torch.uint8, device=real.device)
    packed[:, :_D_NOPE] = q.view(torch.uint8)
    packed[:, _D_NOPE : _D_NOPE + _NBLK] = e_byte
    return packed.view(torch.float8_e4m3fn)


def generate_mla_v4_kv_rescale_inputs(
    rows: int, seed: int | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate served ``(kv_nope, kv_rope)`` tensors on GPU for tests and benchmarks."""
    gen = None
    if seed is not None:
        gen = torch.Generator(device="cuda")
        gen.manual_seed(seed)

    nope_real = (
        torch.randn((rows, _D_NOPE), generator=gen, dtype=torch.float32, device="cuda")
        * 0.5
    )
    kv_nope = _pack_served_nope(nope_real)
    kv_rope = (
        torch.randn((rows, _D_ROPE), generator=gen, dtype=torch.float32, device="cuda")
        * 0.5
    ).to(torch.bfloat16)
    return kv_nope, kv_rope


def _reference_to_dma_kv_layout(
    kv_nope: torch.Tensor, kv_rope: torch.Tensor
) -> torch.Tensor:
    """PyTorch reference matching ``to_dma_kv_layout``."""
    rows = kv_nope.shape[0]
    q = kv_nope[:, :_D_NOPE].to(torch.float32).reshape(rows, _NBLK, _BLK)
    e = kv_nope.view(torch.uint8)[:, _D_NOPE : _D_NOPE + _NBLK].to(torch.float32)
    deq = (q * torch.exp2(e - 127.0).unsqueeze(-1)).reshape(rows, _D_NOPE)
    combined = torch.cat([deq, kv_rope.to(torch.float32)], dim=1)
    return combined.clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn)


@pytest.mark.parametrize("rows", [0, 1, 63, 64, 65, 512, 65536])
def test_to_dma_kv_layout_matches_reference(rows):
    kv_nope, kv_rope = generate_mla_v4_kv_rescale_inputs(rows, seed=rows)
    nope_before = kv_nope.view(torch.uint8).clone()
    rope_before = kv_rope.clone()

    out = to_dma_kv_layout(kv_nope, kv_rope)
    ref = _reference_to_dma_kv_layout(kv_nope, kv_rope)

    assert out.shape == (rows, _D_PADDED)
    assert out.dtype == torch.float8_e4m3fn
    assert out.device == kv_nope.device
    assert torch.equal(out.view(torch.uint8), ref.view(torch.uint8))
    assert torch.equal(kv_nope.view(torch.uint8), nope_before)
    assert torch.equal(kv_rope, rope_before)


def test_to_dma_kv_layout_saturation_and_underflow():
    """Values outside [-448, 448] saturate and magnitudes below 2^-9 flush to zero."""
    rows = 4
    kv_nope = torch.zeros((rows, _D_PADDED), dtype=torch.float8_e4m3fn, device="cuda")
    kv_nope_u8 = kv_nope.view(torch.uint8)
    kv_nope_u8[:, _D_NOPE : _D_NOPE + _NBLK] = 127

    # Row 0: positive saturation via E8M0 scale 2^1 (448 * 2 = 896 -> 448).
    kv_nope[0, :_D_NOPE] = 448.0
    kv_nope_u8[0, _D_NOPE : _D_NOPE + _NBLK] = 128

    # Row 1: negative saturation via E8M0 scale 2^2 (-256 * 4 = -1024 -> -448).
    kv_nope[1, :_D_NOPE] = -256.0
    kv_nope_u8[1, _D_NOPE : _D_NOPE + _NBLK] = 129

    # Row 2: underflow below 2^-9 via E8M0 scale 2^-12 (1.0 * 2^-12 -> 0.0).
    kv_nope[2, :_D_NOPE] = 1.0
    kv_nope_u8[2, _D_NOPE : _D_NOPE + _NBLK] = 115

    # Row 3: mixed per-block scales across the 14 blocks.
    kv_nope[3, :_D_NOPE] = 1.5
    kv_nope_u8[3, _D_NOPE : _D_NOPE + _NBLK] = torch.arange(
        120, 120 + _NBLK, dtype=torch.uint8, device="cuda"
    )

    kv_rope = torch.zeros((rows, _D_ROPE), dtype=torch.bfloat16, device="cuda")
    kv_rope[0] = 1000.0
    kv_rope[1] = -1000.0
    kv_rope[2] = 2.0**-12
    kv_rope[3] = 3.25

    out = to_dma_kv_layout(kv_nope, kv_rope)
    ref = _reference_to_dma_kv_layout(kv_nope, kv_rope)

    assert torch.equal(out.view(torch.uint8), ref.view(torch.uint8))
    assert (out[0].to(torch.float32) == 448.0).all()
    assert (out[1].to(torch.float32) == -448.0).all()
    assert (out[2].to(torch.float32) == 0.0).all()


def test_to_dma_kv_layout_strided_views():
    """Row-strided inputs with contiguous last dim must match the reference."""
    rows = 70
    nope_full, rope_full = generate_mla_v4_kv_rescale_inputs(rows * 2, seed=42)
    kv_nope = nope_full[::2]
    kv_rope = rope_full[1::2]
    assert kv_nope.stride(0) > _D_PADDED and kv_nope.stride(1) == 1
    assert kv_rope.stride(0) > _D_ROPE and kv_rope.stride(1) == 1

    out = to_dma_kv_layout(kv_nope, kv_rope)
    ref = _reference_to_dma_kv_layout(kv_nope, kv_rope)

    assert out.is_contiguous()
    assert torch.equal(out.view(torch.uint8), ref.view(torch.uint8))
