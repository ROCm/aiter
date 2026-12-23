# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Gated DeltaNet prefill front end on gfx942 (FlyDSL).

One launch reads the in_proj rows in the flat layout of Qwen3.5 / Qwen3.8
(``qkvz`` = [q | k | v | z]) and runs the varlen causal conv1d (width 4) + SiLU, the
q/k/v split and the q/k L2 norm. It replaces a conv + split kernel and two L2 norm
kernels, and updates the conv state pool in place. Callers pass the returned q/k to
the chunked delta rule with ``use_qk_l2norm_in_kernel=False``.

Callers gate on :func:`gdn_prefill_front_supported`. The interleaved Qwen3-Next
layout (``qkvz_layout="interleaved"``) has the same shapes and is rejected.
"""

from __future__ import annotations

import dataclasses
import functools

import torch

from aiter.jit.utils.chip_info import get_gfx_runtime_device

from ..prefill_batch_metadata import (
    CausalConvPrefillMetadata,
    ChunkGrid,
    build_causal_conv_prefill_metadata,
)
from .kernels.gdn.prefill_front import CHUNK_TOKENS, create_gdn_prefill_front_kernel
from .kernels.tensor_shim import _run_compiled

__all__ = ["CHUNK_TOKENS", "flydsl_gdn_prefill_front", "gdn_prefill_front_supported"]

_HEAD_DIM = 128
_CONV_WIDTH = 4
_QKVZ_LAYOUT = "flat"
# Per-rank (k heads, v heads) of Qwen3.8 GDN (16/48 heads) at TP1 and TP2: the only
# head counts this kernel is tested and timed for. TP4 (4/12) is left out on purpose:
# with its 8 KiB qkvz rows the time is 133 or 210 us on MI308X depending on where
# qkvz and q/k/v sit relative to each other; 16 and 32 KiB rows (TP2, TP1) are stable.
_QWEN38_HEADS = ((16, 48), (8, 24))
# HIP grid limit of the y dimension (one row per 128-token chunk of the batch)
_MAX_GRID_Y = 65535


def _span_bytes(t: torch.Tensor) -> int:
    """Bytes from element 0 to the end of the last element (the last row included)."""
    if t.numel() == 0:
        return 0
    return (
        sum((n - 1) * st for n, st in zip(t.shape, t.stride())) + 1
    ) * t.element_size()


def gdn_prefill_front_supported(
    qkvz: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_state: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    *,
    qkvz_layout: str,
) -> bool:
    """True when :func:`flydsl_gdn_prefill_front` can serve these tensors.

    Requires gfx942, the Qwen3.8 per-rank head counts (``num_k_heads``,
    ``num_v_heads``) of ``(16, 48)`` or ``(8, 24)`` (TP1/TP2), the flat ``[q|k|v|z]``
    in_proj layout, bf16 activations, weights and conv state, 128-wide heads, width-4
    conv weights ``[2HD + HVD, 4]``, a conv state pool ``[slots, conv_dim, 3]`` with
    contiguous slot rows that do not overlap, 16-byte aligned rows, less than 2 GiB of
    ``qkvz`` and of ``v``, and all tensors on one GPU. Callers keep their unfused path
    when this returns False.

    ``qkvz_layout`` has no default: the interleaved Qwen3-Next layout has the same
    shapes, and other aiter ops that take this keyword (the Triton
    ``fused_gdn_decode_qkvz``) default it to "interleaved". "flat" is accepted;
    "interleaved" returns False.
    """
    if qkvz_layout != _QKVZ_LAYOUT:
        return False
    D, H, HV = _HEAD_DIM, num_k_heads, num_v_heads
    if (H, HV) not in _QWEN38_HEADS:
        return False
    if not qkvz.is_cuda or get_gfx_runtime_device(qkvz.device.index) != "gfx942":
        return False
    C = 2 * H * D + HV * D
    return (
        conv_weight.device == conv_state.device == qkvz.device
        and qkvz.dim() == 2
        and qkvz.dtype == conv_weight.dtype == conv_state.dtype == torch.bfloat16
        and qkvz.stride(-1) == 1
        and qkvz.stride(0) % 8 == 0
        and qkvz.data_ptr() % 16 == 0
        and qkvz.shape[-1] >= C
        # 32-bit buffer offsets: the qkvz span read (to the end of the last row) and
        # the v output written (the largest of q, k, v) must each stay below 2 GiB
        and _span_bytes(qkvz) < 2**31
        and qkvz.shape[0] * HV * D * qkvz.element_size() < 2**31
        and conv_weight.is_contiguous()
        and conv_weight.data_ptr() % 16 == 0
        and tuple(conv_weight.shape) == (C, _CONV_WIDTH)
        and conv_state.dim() == 3
        and conv_state.shape[1:] == (C, _CONV_WIDTH - 1)
        and conv_state.stride()[1:] == (_CONV_WIDTH - 1, 1)
        and conv_state.data_ptr() % 16 == 0
        and conv_state.stride(0) % 8 == 0
        # slots must not overlap: each sequence writes its own slot in place
        and conv_state.stride(0) >= C * (_CONV_WIDTH - 1)
    )


@functools.cache
def _launcher(device_index: int, num_k_heads: int, num_v_heads: int, flag_bytes: bool):
    """One launcher per GPU: a compiled handle built on one device does not launch
    on another, and ``_run_compiled`` caches the first handle it builds."""
    return create_gdn_prefill_front_kernel(
        num_k_heads, num_v_heads, flag_bytes=flag_bytes
    )


def _chunk_grid(
    metadata, query_start_loc: torch.Tensor, num_seqs: int, num_rows: int
) -> ChunkGrid:
    """The flattened (sequence, 128-token chunk) grid of this batch."""
    if metadata is None:
        seq_lens = query_start_loc.diff().tolist()  # one device-to-host copy
        metadata = build_causal_conv_prefill_metadata(
            seq_lens, query_start_loc=query_start_loc, block_sizes=(CHUNK_TOKENS,)
        )
    _require(
        isinstance(metadata, CausalConvPrefillMetadata),
        "metadata must come from build_causal_conv_prefill_metadata",
    )
    # bound to this query_start_loc and batch; qkvz may have padding rows after it
    metadata.layout.validate(query_start_loc, num_sequences=num_seqs)
    _require(
        sum(metadata.layout.seq_lens_cpu) <= num_rows,
        "metadata describes more tokens than qkvz has rows",
    )
    if CHUNK_TOKENS not in metadata.chunk_grids:
        metadata = build_causal_conv_prefill_metadata(
            metadata.layout.seq_lens_cpu,
            query_start_loc=query_start_loc,
            block_sizes=(CHUNK_TOKENS,),
        )
    grid = metadata.get_chunk_grid(CHUNK_TOKENS)
    # the kernel reads both arrays as dense int32 [total_chunks] on this device; a
    # grid shared by the caller may be a strided view
    for name in ("sequence_ids", "chunk_ids"):
        t = getattr(grid, name)
        _require(
            t.dtype == torch.int32
            and t.dim() == 1
            and t.numel() == grid.total_chunks
            and t.device == query_start_loc.device,
            f"metadata {name} must be int32 [{grid.total_chunks}] on "
            f"{query_start_loc.device}",
        )
    return dataclasses.replace(
        grid,
        sequence_ids=grid.sequence_ids.contiguous(),
        chunk_ids=grid.chunk_ids.contiguous(),
    )


def _require(ok: bool, msg: str):
    # Raised, not asserted: python -O strips an assert.
    if not ok:
        raise ValueError(f"flydsl_gdn_prefill_front: {msg}")


def flydsl_gdn_prefill_front(
    qkvz: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_state: torch.Tensor,
    cache_indices: torch.Tensor,
    has_initial_state: torch.Tensor | None,
    query_start_loc: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    metadata: CausalConvPrefillMetadata | None = None,
    *,
    qkvz_layout: str,
    cache_indices_in: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Conv + SiLU + split + q/k L2 norm of a varlen prefill batch.

    ``qkvz`` [T, >= 2HD + HVD] holds the packed sequences given by ``query_start_loc``
    [N + 1]; ``cache_indices`` [N] picks each sequence's destination conv state slot.
    ``cache_indices_in`` [N] optionally picks separate source slots, defaulting to
    ``cache_indices``. A negative source slot denotes padding: no output or state
    update. A negative destination with a valid source computes the output and
    writes no state. ``has_initial_state`` [N] says whether the source holds earlier
    tokens. Every non-negative slot in either table must be below the number of
    slots, and live destinations must be unique within the batch. A destination
    must not be another sequence's source: shared read-only checkpoints are
    allowed, but another sequence must not overwrite them during this launch.
    In-place read/write for the same sequence remains supported.
    ``metadata`` is the batch's
    ``build_causal_conv_prefill_metadata`` built from this ``query_start_loc``, with
    ``CHUNK_TOKENS`` (128) in its ``block_sizes``: the grid has one row per 128-token
    chunk of each sequence (no empty rows for a ragged batch). Without it, the op
    builds one (a device-to-host copy of the sequence lengths); without the 128 grid,
    it builds that grid from the metadata's host lengths (a host-to-device copy).

    Returns q, k (L2-normalised) ``[1, T, H, 128]`` and v ``[1, T, HV, 128]``, bf16,
    contiguous. Each live destination is updated in the same conv state pool;
    separate source slots are not modified.
    """
    D, H, HV = _HEAD_DIM, num_k_heads, num_v_heads
    _require(
        qkvz_layout == _QKVZ_LAYOUT,
        f"reads the flat [q|k|v|z] layout (Qwen3.5/3.8), got qkvz_layout={qkvz_layout!r}",
    )
    _require(
        gdn_prefill_front_supported(
            qkvz, conv_weight, conv_state, H, HV, qkvz_layout=qkvz_layout
        ),
        "unsupported arch or tensors; gate on gdn_prefill_front_supported()",
    )

    def _index(t: torch.Tensor, name: str, slots: bool = False) -> torch.Tensor:
        _require(
            t.dtype in (torch.int32, torch.int64) and t.dim() == 1,
            f"{name} must be a 1-D int32 or int64 tensor",
        )
        _require(t.device == qkvz.device, f"{name} must be on {qkvz.device}")
        if slots and t.dtype == torch.int64:
            # a cast to int32 keeps the low bits: -2**32 + 1 would become slot 1
            t = t.clamp(min=-1)
        return t.to(torch.int32).contiguous()

    cache_indices = _index(cache_indices, "cache_indices", slots=True)
    cache_indices_in = (
        cache_indices
        if cache_indices_in is None
        else _index(cache_indices_in, "cache_indices_in", slots=True)
    )
    qsl_in = query_start_loc
    query_start_loc = _index(query_start_loc, "query_start_loc")
    N = cache_indices.numel()
    _require(cache_indices_in.numel() == N, "cache_indices_in must have N entries")
    _require(
        query_start_loc.numel() == N + 1, "query_start_loc must have N + 1 entries"
    )
    T = qkvz.shape[0]
    q = qkvz.new_empty(1, T, H, D)
    k = qkvz.new_empty(1, T, H, D)
    v = qkvz.new_empty(1, T, HV, D)
    if T == 0 or N == 0:
        return q, k, v
    grid = _chunk_grid(metadata, qsl_in, N, T)
    _require(
        grid.total_chunks <= _MAX_GRID_Y,
        f"at most {_MAX_GRID_Y} chunks of 128 tokens, got {grid.total_chunks}",
    )
    flag_bytes = False
    if has_initial_state is None:
        has_init = torch.zeros(N, dtype=torch.int32, device=qkvz.device)
    else:
        _require(
            has_initial_state.dim() == 1 and has_initial_state.numel() == N,
            "has_initial_state must be a 1-D tensor of N entries",
        )
        _require(
            has_initial_state.dtype
            in (torch.bool, torch.uint8, torch.int32, torch.int64),
            "has_initial_state must be bool, uint8, int32 or int64",
        )
        _require(
            has_initial_state.device == qkvz.device,
            f"has_initial_state must be on {qkvz.device}",
        )
        # bool/uint8 is read as bytes by the kernel: no conversion launch. int64 is
        # tested against zero (a cast to int32 would drop high bits, e.g. 2**32).
        flags = has_initial_state
        if flags.dtype == torch.int64:
            flags = flags != 0
        flag_bytes = flags.dtype in (torch.bool, torch.uint8)
        if flag_bytes:
            has_init = flags.contiguous().view(torch.uint8)
        else:
            has_init = flags.contiguous()
    if grid.total_chunks == 0:
        return q, k, v
    with torch.cuda.device(qkvz.device):
        exe = _launcher(torch.cuda.current_device(), H, HV, flag_bytes)
        _run_compiled(
            exe,
            qkvz,
            conv_weight,
            conv_state,
            cache_indices,
            cache_indices_in,
            has_init,
            query_start_loc,
            grid.sequence_ids,
            grid.chunk_ids,
            q.view(-1),
            k.view(-1),
            v.view(-1),
            qkvz.stride(0) // 8,
            conv_state.stride(0) * conv_state.element_size(),
            grid.total_chunks,
            torch.cuda.current_stream(),
        )
    return q, k, v
