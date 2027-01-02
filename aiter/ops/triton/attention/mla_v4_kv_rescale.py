# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Convert served MLA v4 KV caches into the unit-scale DMA layout.

In the served MXFP8 v4 cache, each 512-byte NoPE row holds 448 e4m3 values and
14 per-row E8M0 block scales (one per 32 elements) at bytes [448, 462). The
opt-in DMA prefill kernel stages each 512-byte V row with ``global_load_lds``
and uses a fixed 2^0 scale for K and V.

:func:`to_dma_kv_layout` converts a served ``(kv_nope, kv_rope)`` pair out of
place in one pass for callers opting into ``kv_dma_layout=True`` in
``mla_sparse_prefill_v4`` or ``pa_sparse_prefill_fp8_opus``.
"""

import functools

import torch
import triton

from aiter.ops.triton._triton_kernels.attention.mla_v4_kv_rescale import (
    _to_dma_layout_kernel,
)
from aiter.ops.triton.utils._triton import arch_info
from aiter.ops.triton.utils.config_utils import load_config_json, resolve_config_dir

SUPPORTED_ARCHS = ("gfx950", "gfx1250")

_D_NOPE = 448
_D_PADDED = 512
_D_ROPE = _D_PADDED - _D_NOPE
_BLK = 32
_NBLK = _D_NOPE // _BLK  # 14


@functools.cache
def _get_block_rows() -> int:
    cfg_dir = resolve_config_dir("attention", "MLA_V4_KV_RESCALE")
    return load_config_json(f"{cfg_dir}/DEFAULT.json")["BLOCK_ROWS"]


def to_dma_kv_layout(kv_nope: torch.Tensor, kv_rope: torch.Tensor) -> torch.Tensor:
    """Convert served v4 KV rows into the 512-byte unit-scale DMA layout.

    Each output row stores the dequantized NoPE values at fixed scale 2^0 in
    ``[0, 448)`` and the RoPE values quantized to e4m3 in ``[448, 512)``. The
    input tensors are not modified.

    Args:
      kv_nope: ``[rows, 512]`` ``float8_e4m3fn`` served cache with 448 NoPE
        values in ``[0, 448)`` and 14 E8M0 block exponents in ``[448, 462)``.
        The last dimension must be contiguous.
      kv_rope: ``[rows, 64]`` ``bfloat16`` RoPE tensor with contiguous last
        dimension.

    Returns:
      A new ``[rows, 512]`` ``float8_e4m3fn`` tensor on ``kv_nope.device`` in
      the layout consumed by ``kv_dma_layout=True``.

    Limits:
      * Values outside ``[-448, 448]`` saturate to ``+-448``.
      * Magnitudes below ``2^-9`` flush to zero because the scale is fixed at
        ``2^0`` instead of keeping per-block E8M0 exponents.
      * RoPE values written to ``[448, 512)`` are rounded to ``e4m3``, so the
        consumer's output RoPE columns carry e4m3 rounding of V's RoPE (while
        ``QK^T`` still reads bf16 RoPE from ``kv_rope``, and the DMA kernel
        also rounds attention weights ``P`` to ``e4m3``).
    """
    arch = arch_info.get_arch()
    if arch not in SUPPORTED_ARCHS:
        raise NotImplementedError(
            f"to_dma_kv_layout supports only {SUPPORTED_ARCHS}, got {arch}"
        )
    assert kv_nope.dtype == torch.float8_e4m3fn, kv_nope.dtype
    assert (
        kv_nope.dim() == 2 and kv_nope.shape[1] == _D_PADDED and kv_nope.stride(1) == 1
    )
    assert kv_rope.dtype == torch.bfloat16, kv_rope.dtype
    assert kv_rope.shape == (kv_nope.shape[0], _D_ROPE) and kv_rope.stride(1) == 1
    rows = kv_nope.shape[0]
    out = torch.empty((rows, _D_PADDED), dtype=kv_nope.dtype, device=kv_nope.device)
    if rows:
        block_rows = _get_block_rows()
        _to_dma_layout_kernel[(triton.cdiv(rows, block_rows),)](
            kv_nope,
            kv_nope.view(torch.uint8),
            kv_rope,
            out,
            rows,
            kv_nope.stride(0),
            kv_rope.stride(0),
            BLOCK_ROWS=block_rows,
            NBLK=_NBLK,
            BLK=_BLK,
            D_NOPE=_D_NOPE,
            D_PADDED=_D_PADDED,
            D_ROPE=_D_ROPE,
        )
    return out
