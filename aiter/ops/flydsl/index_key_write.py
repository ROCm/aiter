# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Fused index-key norm + RoPE + FP8 quant + paged scatter (FlyDSL, gfx1250).

``index_key_write`` replaces the DeepSeek-V4.1 indexer's FP8 index-key path
(``Indexer.write_keys`` with the FP8 plane)

    index = rmsnorm2d_fwd(keys, k_norm.weight, k_norm.eps)        # k_norm
    rope_cached_positions_fwd_inplace(index[..., -rope_dim:], ...)  # GPT-J
    write_index_rows(index, plane, plan, block_tables, per_page,   # ATOM triton
                     ratio=ratio, rows_per_block=8, scale_fmt="ue8m0")

with one launch that leaves the plane bit-identical to those three; ``keys`` is
not modified and no bf16 index tensor is materialized. The norm is the one
``rmsnorm2d_fwd`` runs by default (the HIP kernel); a caller that routes
``k_norm`` elsewhere (``ATOM_USE_MODEL_SENSITIVE_RMSNORM=1``) is not matched.
"""

import struct

import flydsl.expr as fx
import torch

from aiter.jit.utils.build_targets import is_gfx1250_family
from aiter.jit.utils.chip_info import get_gfx_runtime

from .kernels.index_key_write_gfx1250 import (
    HEAD_DIM,
    build_index_key_write_gfx1250,
    geometry_supported,
)
from .kernels.tensor_shim import _run_compiled

__all__ = ["index_key_write", "index_key_write_supported"]

_I32_MAX = (1 << 31) - 1


def _freq_table(cache: torch.Tensor) -> torch.Tensor:
    """``[max_pos, rope_dim / 2]`` view of a ``[max_pos, (1, 1,) rope_dim / 2]`` table."""
    return cache.reshape(cache.shape[0], cache.shape[-1])


def index_key_write_supported(
    keys: torch.Tensor,
    norm_weight: torch.Tensor,
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
    plane: torch.Tensor,
    plan: torch.Tensor,
    block_tables: torch.Tensor,
    *,
    rows_per_block: int = 8,
    scale_fmt: str = "ue8m0",
) -> bool:
    """Whether ``index_key_write`` takes these arguments (dtype/shape/layout)
    on this GPU (the gfx1250 family only: OCP e4m3 via ``v_cvt_pk_fp8_f32``)."""
    if not keys.is_cuda or not is_gfx1250_family(get_gfx_runtime()):
        return False
    tensors = (norm_weight, cos_cache, sin_cache, plane, plan, block_tables)
    if any(t.device != keys.device for t in tensors):
        return False
    if scale_fmt != "ue8m0":
        return False
    if keys.dim() != 2 or keys.dtype != torch.bfloat16 or keys.stride(1) != 1:
        return False
    if keys.shape[1] != HEAD_DIM or keys.stride(0) > _I32_MAX:
        return False
    if (
        norm_weight.dtype != torch.bfloat16
        or tuple(norm_weight.shape) != (HEAD_DIM,)
        or not norm_weight.is_contiguous()
    ):
        return False
    if cos_cache.dtype != torch.bfloat16 or sin_cache.dtype != torch.bfloat16:
        return False
    if cos_cache.shape != sin_cache.shape or cos_cache.numel() == 0:
        return False
    if cos_cache.numel() != cos_cache.shape[0] * cos_cache.shape[-1]:
        return False
    if not (cos_cache.is_contiguous() and sin_cache.is_contiguous()):
        return False
    if not geometry_supported(HEAD_DIM, cos_cache.shape[-1] * 2, rows_per_block):
        return False
    if plan.dim() != 2 or plan.shape[1] != 4 or plan.dtype != torch.int32:
        return False
    if not plan.is_contiguous() or plan.shape[0] > keys.shape[0]:
        return False
    if plan.shape[0] * 16 > _I32_MAX:
        return False
    if block_tables.dim() != 2 or block_tables.dtype != torch.int32:
        return False
    if block_tables.stride(1) != 1 or block_tables.stride(0) > _I32_MAX:
        return False
    # bytes, [..., row's share of a block]: a block is rows_per_block of those
    if plane.dim() < 2 or plane.element_size() != 1 or not plane.is_contiguous():
        return False
    block_bytes = rows_per_block * plane.shape[-1]
    # a block holds its rows' fp8 data and then their (aligned) fp32 scales
    return (
        rows_per_block * (HEAD_DIM + 4) <= block_bytes <= _I32_MAX
        and block_bytes % 4 == 0
    )


def index_key_write(
    keys: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
    plane: torch.Tensor,
    plan: torch.Tensor,
    block_tables: torch.Tensor,
    per_page: int,
    *,
    ratio: int,
    rows_per_block: int = 8,
    scale_fmt: str = "ue8m0",
) -> None:
    """Norm, rotate, quantize and scatter index keys into the FP8 plane, in one launch.

    Args:
        keys: [rows, 128] bf16 index keys before ``k_norm`` (the ``wk`` output);
            row ``r`` belongs to ``plan[r]``. Rows past ``plan`` are ignored.
        norm_weight: [128] bf16 RMSNorm weight; ``norm_eps`` its epsilon.
        cos_cache, sin_cache: [max_pos, rope_dim / 2] bf16 (or ``[max_pos, 1, 1,
            rope_dim / 2]`` views), GPT-J pairs on the last ``rope_dim`` dims
            (``reuse_freqs_front_part=True``, ``nope_first=False``); ``rope_dim``
            is twice the table width, so a full-width table is not accepted
            as such.
        plane: the owner's FP8 index plane, contiguous bytes (uint8 / fp8)
            whose last axis is one row's share of a block, so a block is
            ``rows_per_block * plane.shape[-1]`` bytes (8 x 132 in V4.1).
        plan: [rows, 4] int32 compression plan ``[ragged, batch, position, -]``;
            a negative batch is a sentinel row that writes nothing. A row's
            compressed row is ``position // ratio``, rotated at that times
            ``ratio`` (the plan's ``key_rope_positions``).
        block_tables: [batch, pages] int32 page table; ``per_page`` index rows
            a page.
        ratio: the compression ratio.
        rows_per_block: rows a block of the plane holds (the scorer's
            ``KVBlockSize``); the data is preshuffled in groups of
            ``min(rows_per_block, 16)`` rows.
        scale_fmt: ``"ue8m0"`` (power-of-two scales) only.
    """
    if not index_key_write_supported(
        keys,
        norm_weight,
        cos_cache,
        sin_cache,
        plane,
        plan,
        block_tables,
        rows_per_block=rows_per_block,
        scale_fmt=scale_fmt,
    ):
        raise ValueError(
            "index_key_write: unsupported arguments "
            f"keys={tuple(keys.shape)}/{keys.dtype}/{keys.stride()}, "
            f"weight={tuple(norm_weight.shape)}/{norm_weight.dtype}, "
            f"cos={tuple(cos_cache.shape)}/{cos_cache.dtype}, "
            f"plane={tuple(plane.shape)}/{plane.dtype}, "
            f"plan={tuple(plan.shape)}/{plan.dtype}, "
            f"block_tables={tuple(block_tables.shape)}/{block_tables.dtype}, "
            f"rows_per_block={rows_per_block}, scale_fmt={scale_fmt!r}"
        )
    if not 0 < per_page <= _I32_MAX:
        raise ValueError(f"index_key_write: per_page must be positive, got {per_page}")
    rows = plan.shape[0]
    if rows == 0:
        return
    device = keys.device
    cos = _freq_table(cos_cache)
    sin = _freq_table(sin_cache)
    eps_bits = struct.unpack("<q", struct.pack("<d", float(norm_eps)))[0]
    with torch.cuda.device(device):
        _run_compiled(
            build_index_key_write_gfx1250(cos.shape[1] * 2, int(ratio), rows_per_block),
            keys.data_ptr(),
            norm_weight.data_ptr(),
            cos.data_ptr(),
            sin.data_ptr(),
            plane.data_ptr(),
            plan.data_ptr(),
            block_tables.data_ptr(),
            rows,
            keys.stride(0),
            int(per_page),
            block_tables.stride(0),
            rows_per_block * plane.shape[-1],
            eps_bits,
            fx.Stream(torch.cuda.current_stream(device)),
            # one compiled handle per device (a handle does not launch on another)
            specialization_key=(device.index,),
        )
