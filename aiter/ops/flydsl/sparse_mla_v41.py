# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL backend of ``mla_sparse_prefill_v41`` (MXFP8 Q and KV) on gfx950.

Opt-in: ``AITER_FLYDSL_MLA_SPARSE_V41=1`` makes the OPUS path of
:func:`aiter.ops.mla_sparse_prefill.mla_sparse_prefill_v41` run this kernel for
the calls :func:`flydsl_mla_sparse_prefill_v41_supported` accepts; any other call
keeps OPUS. Same contract as OPUS: bf16 ``[T, H, 512]`` output, the sink in the
denominator only, ``num_kv_splits`` honoured (its partials are internal).

The planner reads host sizes only (``nnz`` from the index tensors' sizes), so a
captured graph's choice is its shape's.
"""

from __future__ import annotations

import functools
import math

import torch

from aiter.jit.utils.chip_info import get_gfx_runtime

from .kernels.sparse_mla_v41 import (
    HEAD_DIM,
    HEAD_TILE,
    MAX_HEADS,
    PART_ROW,
    SCALE_BYTES,
    build_sparse_mla_v41_attn,
    build_sparse_mla_v41_reduce,
)
from .kernels.tensor_shim import _run_compiled, current_stream_arg, ptr_arg

__all__ = [
    "flydsl_mla_sparse_prefill_v41",
    "flydsl_mla_sparse_prefill_v41_supported",
]

_E8M0 = (torch.uint8, getattr(torch, "float8_e8m0fnu", torch.uint8))
_MAX_SPLITS = 32
#: Split-K cost in KV rows walked: the fixed cost of splitting (the reduce launch
#: and the partial round trip) and the cost per (row, head, split) of the partials.
_SPLIT_C0, _SPLIT_C1 = 76.0, 0.006
#: The walk is part whole tiles, part the exact share: a batch of mixed lengths
#: gains from splits that the mean length rounds away.
_SPLIT_EXACT = 0.75
#: A split walked in this many tiles or fewer guards its next-tile prefetch.
_SHORT_ROW_TILES = 3
#: 128-row tiles a CTA must walk before the widest tile pays.
_WIDE_TILE_TILES = 5


@functools.cache
def _num_cus(index: int) -> int:
    return torch.cuda.get_device_properties(index).multi_processor_count


def _ceil(a: int, b: int) -> int:
    return (a + b - 1) // b


def _head_groups(heads: int, head_tiles: int) -> int:
    return max(1, heads // (HEAD_TILE * head_tiles))


def _plan_splits(
    rows: int, heads: int, ctas_per_row: int, nnz: int, kv_tile: int, cus: int
) -> int:
    """How many CTAs each row's KV is split across: at most one wave of CTAs, and
    no more splits than the mean row has tiles."""
    if rows == 0 or nnz == 0:
        return 1
    keys = nnz / rows
    max_splits = min(
        _MAX_SPLITS, cus // (rows * ctas_per_row), math.ceil(keys / kv_tile)
    )

    def cost(splits: int) -> float:
        whole = _ceil(math.ceil(keys / splits), kv_tile) * kv_tile
        walk = (1 - _SPLIT_EXACT) * whole + _SPLIT_EXACT * keys / splits
        return walk + (
            _SPLIT_C0 + _SPLIT_C1 * rows * heads * splits if splits > 1 else 0
        )

    return min(range(1, max(1, max_splits) + 1), key=cost)


def _plan(rows: int, heads: int, nnz: int, cus: int, num_kv_splits):
    """(head_tiles, kv_tile, splits) for a call.

    While the grid of 16-head CTAs fits the CUs (decode) it is kept: the most CTAs
    walk the shortest rows, and a row's head groups share its KV through one XCD's
    L2. Past that, 32-head CTAs gather and dequantize each KV row half as often."""
    groups = max(1, heads // HEAD_TILE)
    head_tiles = 2 if groups % 2 == 0 and rows * groups > cus else 1
    hg = _head_groups(heads, head_tiles)
    ctas = rows * hg
    if head_tiles > 1:
        kv_tile = 64
    elif ctas >= 2 * cus:
        kv_tile = 32
    else:
        kv_tile = 64
        if ctas <= cus and num_kv_splits is None:
            splits = _plan_splits(rows, heads, hg, nnz, 128, cus)
            if _ceil(math.ceil(nnz / rows / splits), 128) >= _WIDE_TILE_TILES:
                kv_tile = 128
    if num_kv_splits is None:
        splits = _plan_splits(rows, heads, hg, nnz, kv_tile, cus)
    else:
        splits = num_kv_splits
    return head_tiles, kv_tile, splits


def _is_mx_plane(values: torch.Tensor, scales: torch.Tensor) -> bool:
    """512 e4m3 values and 16 E8M0 scales a row, each with unit inner stride and
    16-byte aligned rows (separate planes or one packed 528-byte row)."""
    return (
        values.dim() == 2
        and scales.dim() == 2
        and values.shape[1] == HEAD_DIM
        and tuple(scales.shape) == (values.shape[0], SCALE_BYTES)
        and values.dtype == torch.float8_e4m3fn
        and scales.dtype in _E8M0
        and values.stride(1) == 1
        and scales.stride(1) == 1
        and values.stride(0) % 16 == 0
        and scales.stride(0) % 16 == 0
        and values.data_ptr() % 16 == 0
        and scales.data_ptr() % 16 == 0
    )


def _is_csr(indices: torch.Tensor, indptr: torch.Tensor, rows: int) -> bool:
    return (
        indices.dtype == torch.int32
        and indptr.dtype == torch.int32
        and indices.dim() == 1
        and indptr.dim() == 1
        and indptr.numel() >= rows + 1
        and indices.is_contiguous()
        and indptr.is_contiguous()
    )


def flydsl_mla_sparse_prefill_v41_supported(
    q,
    q_scale,
    unified_kv,
    unified_kv_scale,
    kv_indices_prefix,
    kv_indptr_prefix,
    kv,
    kv_scale,
    kv_indices_extend,
    kv_indptr_extend,
    attn_sink,
    softmax_scale,
    num_kv_splits=None,
    out=None,
) -> bool:
    """Whether the FlyDSL kernel serves this call; reads metadata only, never raises.

    Declined (OPUS serves them): anything not gfx950; NVFP4 prefix; heads other
    than 1..16 or a multiple of 16 up to 64; non-contiguous Q / scales; KV planes
    without 16-byte aligned rows; no sink or a non-fp32 sink; a tensor
    softmax_scale; a device other than the current one; a non-contiguous ``out``."""
    try:
        if not q.is_cuda or get_gfx_runtime() != "gfx950":
            return False
        if q.device.index != torch.cuda.current_device():
            return False
        if q.dim() != 3 or q.shape[2] != HEAD_DIM:
            return False
        rows, heads = q.shape[0], q.shape[1]
        if heads < 1 or not (
            heads <= HEAD_TILE or (heads % HEAD_TILE == 0 and heads <= MAX_HEADS)
        ):
            return False
        if q.dtype != torch.float8_e4m3fn or not q.is_contiguous() or q.data_ptr() % 16:
            return False
        if (
            q_scale.dtype not in _E8M0
            or not q_scale.is_contiguous()
            or q_scale.data_ptr() % 16
        ):
            return False
        if tuple(q_scale.shape) != (rows, heads, SCALE_BYTES):
            return False
        if not _is_mx_plane(unified_kv, unified_kv_scale) or not _is_mx_plane(
            kv, kv_scale
        ):
            return False
        # A CTA prefetches row 0 of a source before it knows its walk is empty.
        if unified_kv.shape[0] == 0 or kv.shape[0] == 0:
            return False
        if not _is_csr(kv_indices_prefix, kv_indptr_prefix, rows):
            return False
        if not _is_csr(kv_indices_extend, kv_indptr_extend, rows):
            return False
        if attn_sink is None or attn_sink.dtype != torch.float32:
            return False
        if (
            attn_sink.dim() != 1
            or attn_sink.shape[0] != heads
            or not attn_sink.is_contiguous()
        ):
            return False
        if isinstance(softmax_scale, bool) or not isinstance(
            softmax_scale, (int, float)
        ):
            return False
        # The scale becomes an fp32 constant of the kernel.
        if not math.isfinite(softmax_scale) or abs(softmax_scale) > 3.0e38:
            return False
        if num_kv_splits is not None and not 1 <= num_kv_splits <= _MAX_SPLITS:
            return False
        if out is not None and (
            tuple(out.shape) != (rows, heads, HEAD_DIM)
            or out.dtype != torch.bfloat16
            or not out.is_contiguous()
            or out.data_ptr() % 16
            or out.device != q.device
        ):
            return False
        tensors = (
            q_scale,
            unified_kv,
            unified_kv_scale,
            kv_indices_prefix,
            kv_indptr_prefix,
            kv,
            kv_scale,
            kv_indices_extend,
            kv_indptr_extend,
            attn_sink,
        )
        return all(t.device == q.device for t in tensors)
    except (AttributeError, IndexError, OverflowError, RuntimeError, TypeError):
        return False


def flydsl_mla_sparse_prefill_v41(
    q,
    q_scale,
    unified_kv,
    unified_kv_scale,
    kv_indices_prefix,
    kv_indptr_prefix,
    kv,
    kv_scale,
    kv_indices_extend,
    kv_indptr_extend,
    attn_sink,
    softmax_scale,
    out,
    num_kv_splits=None,
):
    """Run the call (checked by :func:`flydsl_mla_sparse_prefill_v41_supported`)
    into ``out`` (bf16 ``[T, H, 512]``) and return it."""
    rows, heads = q.shape[0], q.shape[1]
    if rows == 0:
        return out
    device = q.device
    nnz_prefix = kv_indices_prefix.numel()
    nnz_extend = kv_indices_extend.numel()
    # A source that selects nothing is left out: the two-source kernel decides per
    # tile which list and which pool a tile reads.
    if nnz_prefix == 0:
        srcs = ((kv, kv_scale, kv_indices_extend, kv_indptr_extend),)
    elif nnz_extend == 0:
        srcs = ((unified_kv, unified_kv_scale, kv_indices_prefix, kv_indptr_prefix),)
    else:
        srcs = (
            (unified_kv, unified_kv_scale, kv_indices_prefix, kv_indptr_prefix),
            (kv, kv_scale, kv_indices_extend, kv_indptr_extend),
        )
    two = len(srcs) == 2
    (kv0, kv0_s, idx0, ip0), (kv1, kv1_s, idx1, ip1) = srcs[0], srcs[-1]
    nnz = nnz_prefix + nnz_extend
    head_tiles, kv_tile, splits = _plan(
        rows, heads, nnz, _num_cus(device.index), num_kv_splits
    )
    single = splits == 1
    short_rows = (
        rows > 0
        and nnz > 0
        and _ceil(_ceil(nnz, rows * splits), kv_tile) <= _SHORT_ROW_TILES
    )
    if single:
        pm = pl = po = out
    else:
        parts = rows * splits * heads
        pm = torch.empty(parts, dtype=torch.float32, device=device)
        pl = torch.empty(parts, dtype=torch.float32, device=device)
        po = torch.empty(parts, PART_ROW, dtype=torch.float16, device=device)
    attn = build_sparse_mla_v41_attn(
        heads=heads,
        head_tiles=head_tiles,
        two_sources=two,
        single_split=single,
        softmax_scale=float(softmax_scale),
        kv_tile=kv_tile,
        short_rows=short_rows,
        kv0_strides=(kv0.stride(0), kv0_s.stride(0)),
        kv1_strides=(kv1.stride(0), kv1_s.stride(0)),
    )
    stream = current_stream_arg()
    _run_compiled(
        attn,
        ptr_arg(q),
        ptr_arg(q_scale),
        ptr_arg(kv0),
        ptr_arg(kv0_s),
        ptr_arg(kv1),
        ptr_arg(kv1_s),
        ptr_arg(idx0),
        ptr_arg(ip0),
        ptr_arg(idx1),
        ptr_arg(ip1),
        ptr_arg(out),
        ptr_arg(pm),
        ptr_arg(pl),
        ptr_arg(po),
        ptr_arg(attn_sink),
        rows,
        splits,
        stream,
        specialization_key=(device.index,),
    )
    if not single:
        _run_compiled(
            build_sparse_mla_v41_reduce(heads=heads, num_splits=splits),
            ptr_arg(pm),
            ptr_arg(pl),
            ptr_arg(po),
            ptr_arg(attn_sink),
            ptr_arg(out),
            rows,
            stream,
            specialization_key=(device.index,),
        )
    return out
