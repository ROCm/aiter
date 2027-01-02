# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Sparse paged-attention decode over an MXFP4 K/V cache (gfx942 Gluon).

Decodes OCP e2m1 K/V nibbles and per-32 e8m0 scales in registers into fp8
(e4m3fnuz) MFMA operand layouts on gfx942, runs online softmax per partition,
and merges split partials with a small reduce kernel.
"""

import torch
import triton

from aiter.ops.triton._gluon_kernels.gfx942.attention.pa_decode_mxfp4 import (
    _pa_decode_mxfp4_reduce_kernel,
    pa_decode_mxfp4_kernel,
)
from aiter.ops.triton.utils._triton import arch_info
from aiter.ops.triton.utils.fast_launch import fast_launch

PAGE_TOKENS = 128
HEAD_DIM = 128
GROUP_SIZE = 16
PAGE_BYTES = PAGE_TOKENS * (HEAD_DIM // 2 + HEAD_DIM // 32)  # 8704
_CDNA3_VERSION = 3

_VALID_PART_WARPS = {
    32: 1,
    64: 2,
    128: 4,
    256: 4,
}
_SMALL1 = 2
_SMALL2 = 8

_PARTIALS: dict = {}
_RETAINED_PARTIALS: list = []

_pa_decode_mxfp4_launch = fast_launch(pa_decode_mxfp4_kernel, by_specialization=True)
_pa_decode_mxfp4_reduce_launch = fast_launch(
    _pa_decode_mxfp4_reduce_kernel, by_specialization=True
)


def _partials(
    device: torch.device,
    num_seqs: int,
    splits: int,
    group: int,
    head: int,
    dtype: torch.dtype,
):
    n = num_seqs * splits * group
    if torch.compiler.is_compiling():
        return (
            torch.empty((num_seqs, splits, group), dtype=torch.float32, device=device),
            torch.empty((num_seqs, splits, group), dtype=torch.float32, device=device),
            torch.empty((num_seqs, splits, group, head), dtype=dtype, device=device),
        )
    key = (device, dtype)
    buf = _PARTIALS.get(key)
    if buf is None or buf[0].numel() < n:
        if buf is not None:
            # Keep replaced buffers alive so previously captured CUDA graphs
            # do not replay into recycled allocator storage.
            _RETAINED_PARTIALS.append(buf)
        cap = max(n, 1 << 16)
        buf = (
            torch.empty(cap, dtype=torch.float32, device=device),
            torch.empty(cap, dtype=torch.float32, device=device),
            torch.empty(cap * head, dtype=dtype, device=device),
        )
        _PARTIALS[key] = buf
    return (
        buf[0][:n].view(num_seqs, splits, group),
        buf[1][:n].view(num_seqs, splits, group),
        buf[2][: n * head].view(num_seqs, splits, group, head),
    )


def _recommended_config(num_seqs: int) -> tuple[int, int, int]:
    """Return ``(splits, partition_size, num_warps)`` for ``num_seqs = rows * H``.

    Small grids use smaller partitions and more splits to shorten per-program
    latency; larger grids use fewer splits so each program streams multiple
    partitions and the split reduce shrinks. Tuned on gfx942.
    """
    if num_seqs <= _SMALL1:
        return (64, 32, 1)
    if num_seqs <= _SMALL2:
        return (32, 64, 2)
    if num_seqs <= 16:
        return (16, 128, 4)
    if num_seqs <= 32:
        return (8, 128, 4)
    if num_seqs <= 128:
        return (4, 256, 4)
    return (2, 256, 4)


def pa_decode_mxfp4_gluon(
    output: torch.Tensor,
    query: torch.Tensor,
    kv_cache: torch.Tensor,
    context_lengths: torch.Tensor,
    block_tables: torch.Tensor,
    softmax_scale: float,
    num_kv_heads: int,
    max_context_partition_num: int | None = None,
    num_warps: int | None = None,
    partition_size: int | None = None,
) -> torch.Tensor:
    """Sparse MXFP4 paged-attention decode on gfx942.

    Computes scaled dot-product attention over a paged MXFP4 KV cache using
    register-level e2m1-to-e4m3fnuz decoding and CDNA3 fp8 MFMAs. Row
    ``r * num_kv_heads + h`` of ``block_tables`` and ``context_lengths`` drives
    query row ``r`` and KV head ``h`` (query heads ``h * 16 .. h * 16 + 15``).

    Args:
        output: Output tensor of shape ``[rows, Hq, 128]``, ``bfloat16``, contiguous.
        query: Query tensor of shape ``[rows, Hq, 128]``, ``bfloat16``, contiguous.
        kv_cache: Paged MXFP4 cache of shape ``[num_blocks, 2 * H, 128, 68]``,
            ``uint8``, with contiguous per-block storage (8704 B per page).
        context_lengths: Contiguous ``int32`` tensor with at least ``rows * H``
            entries giving visible token counts per ``(row, kv_head)``
            (must satisfy ``context_lengths[i] <= 16 * bt_cols``).
        block_tables: ``int32`` 2D tensor with contiguous rows, at least
            ``rows * H`` rows, and ``bt_cols > 0`` page-16 entries per row.
        softmax_scale: Attention scale factor.
        num_kv_heads: Number of KV heads ``H`` (must satisfy ``Hq == 16 * H``).
        max_context_partition_num: Optional number of KV splits per row. ``1``
            writes ``output`` directly without a reduce launch.
        num_warps: Optional warp count (must match ``partition_size``:
            ``32 -> 1``, ``64 -> 2``, ``128/256 -> 4``).
        partition_size: Optional tokens per partition step (32, 64, 128, or 256).

    Returns:
        ``output`` written in place.

    Limits:
        Requires ``gfx942``, ``bfloat16`` query and output, ``head_dim == 128``,
        and GQA group size ``16``.
    """
    arch = arch_info.get_arch()
    if arch != "gfx942":
        raise RuntimeError(f"pa_decode_mxfp4_gluon requires gfx942, got {arch}")

    if query.ndim != 3 or output.ndim != 3:
        raise ValueError("query and output must be 3D [rows, Hq, 128]")
    if output.shape != query.shape:
        raise ValueError(
            f"output shape {tuple(output.shape)} does not match query {tuple(query.shape)}"
        )
    if query.dtype != torch.bfloat16 or output.dtype != torch.bfloat16:
        raise ValueError("query and output must be bfloat16")
    if not (query.is_contiguous() and output.is_contiguous()):
        raise ValueError("query and output must be contiguous")
    if not query.is_cuda:
        raise ValueError("query must be on a CUDA/HIP device")
    if not (
        output.device == query.device
        and kv_cache.device == query.device
        and context_lengths.device == query.device
        and block_tables.device == query.device
    ):
        raise ValueError("all tensors must be on the same device as query")

    rows, num_q_heads, head = query.shape
    H = int(num_kv_heads)
    if H <= 0 or head != HEAD_DIM or num_q_heads != H * GROUP_SIZE:
        raise ValueError("pa_decode_mxfp4_gluon: head_dim 128 and GQA group 16 only")
    group = GROUP_SIZE

    if (
        kv_cache.ndim != 4
        or kv_cache.dtype != torch.uint8
        or kv_cache.shape[1:] != (2 * H, PAGE_TOKENS, 68)
    ):
        raise ValueError("MXFP4 K/V cache must be uint8 [blocks, 2H, 128, 68]")
    if (
        kv_cache.stride(-1) != 1
        or kv_cache.stride(0) % 4 != 0
        or (kv_cache.shape[0] > 0 and not kv_cache[0].is_contiguous())
    ):
        raise ValueError(
            "MXFP4 K/V cache blocks must be contiguous with 4-byte-aligned block stride"
        )

    if context_lengths.dtype != torch.int32 or not context_lengths.is_contiguous():
        raise ValueError("context_lengths must be contiguous int32")
    if (
        block_tables.ndim != 2
        or block_tables.dtype != torch.int32
        or block_tables.stride(1) != 1
    ):
        raise ValueError("block_tables must be 2D int32 with contiguous rows")

    num_seqs = rows * H
    if num_seqs == 0:
        return output

    if context_lengths.numel() < num_seqs:
        raise ValueError(
            f"context_lengths has {context_lengths.numel()} elements, need >= {num_seqs}"
        )
    if block_tables.shape[0] < num_seqs or block_tables.shape[1] <= 0:
        raise ValueError(
            f"block_tables shape {tuple(block_tables.shape)} must have >= {num_seqs} rows and > 0 columns"
        )
    if kv_cache.shape[0] <= 0:
        raise ValueError("kv_cache must have at least 1 block when num_seqs > 0")

    if max_context_partition_num is not None:
        if max_context_partition_num < 1:
            raise ValueError("max_context_partition_num must be >= 1")
        splits = int(max_context_partition_num)
        part = int(partition_size) if partition_size is not None else 256
        expected_nw = _VALID_PART_WARPS.get(part)
        if expected_nw is None:
            raise ValueError(
                f"partition_size must be one of {tuple(_VALID_PART_WARPS)}, got {part}"
            )
        nw = int(num_warps) if num_warps is not None else expected_nw
    else:
        splits, part, nw = _recommended_config(num_seqs)
        if partition_size is not None or num_warps is not None:
            if partition_size is not None:
                part = int(partition_size)
            expected_nw = _VALID_PART_WARPS.get(part)
            if expected_nw is None:
                raise ValueError(
                    f"partition_size must be one of {tuple(_VALID_PART_WARPS)}, got {part}"
                )
            nw = int(num_warps) if num_warps is not None else expected_nw

    if nw not in (1, 2, 4) or _VALID_PART_WARPS.get(part) != nw:
        raise ValueError(
            f"invalid (partition_size={part}, num_warps={nw}); valid pairs are "
            f"{list(_VALID_PART_WARPS.items())}"
        )

    q_view = query.view(num_seqs, group, head)
    out_view = output.view(num_seqs, group, head)
    one_shot = splits <= 1
    if one_shot:
        exp_sums = max_logits = out_k = out_view
        so_seq, so_part, so_group = out_view.stride(0), 0, out_view.stride(1)
        ml_seq = ml_part = 0
    else:
        max_logits, exp_sums, out_k = _partials(
            query.device, num_seqs, splits, group, head, query.dtype
        )
        so_seq, so_part, so_group = out_k.stride(0), out_k.stride(1), out_k.stride(2)
        ml_seq, ml_part = exp_sums.stride(0), exp_sums.stride(1)

    _pa_decode_mxfp4_launch[(num_seqs, 1, splits)](
        exp_sums,
        max_logits,
        out_k,
        q_view,
        kv_cache.view(torch.int32),
        block_tables,
        context_lengths,
        float(softmax_scale),
        ml_seq,
        ml_part,
        so_seq,
        so_part,
        so_group,
        q_view.stride(0),
        q_view.stride(1),
        kv_cache.stride(0),
        block_tables.stride(0),
        block_tables.shape[1],
        NUM_KV_HEADS=H,
        CDNA_VERSION=_CDNA3_VERSION,
        ONE_SHOT=one_shot,
        NUM_WARPS=nw,
        PART=part,
        num_warps=nw,
    )

    if not one_shot:
        _pa_decode_mxfp4_reduce_launch[(num_seqs, group)](
            out_view,
            max_logits,
            exp_sums,
            out_k,
            out_view.stride(0),
            out_view.stride(1),
            NSPLIT=splits,
            NSPLIT_POW2=triton.next_power_of_2(splits),
            G=group,
            D=head,
            num_warps=1,
        )

    return output
