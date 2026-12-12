# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Adapted from flash-linear-attention: Copyright (c) 2023-2025, Songlin Yang, Yu Zhang

"""Index preparation utilities for variable-length sequence processing."""

import torch
import triton

from aiter.ops.triton._triton_kernels.kimi_delta_attn.chunk_delta_attn_utils import (
    tensor_cache,
)


@tensor_cache
def prepare_chunk_indices(
    cu_seqlens: torch.LongTensor,
    chunk_size: int,
) -> torch.LongTensor:
    """
    Prepare chunk indices for variable-length sequences.

    Args:
        cu_seqlens: Cumulative sequence lengths [N+1]
        chunk_size: Size of each chunk

    Returns:
        Tensor of shape [num_chunks, 2] where each row is
        [sequence_id, chunk_idx_in_seq]. An empty sequence has no rows and keeps
        its place in the numbering.

    Building this reads ``cu_seqlens`` back to the host and ships a new tensor
    out, so it is cached on the argument identity; see ``tensor_cache``.
    """
    lens = torch.diff(cu_seqlens)
    counts = triton.cdiv(lens, chunk_size)
    indices = torch.cat(
        [
            torch.arange(n, dtype=cu_seqlens.dtype, device=cu_seqlens.device)
            for n in counts.tolist()
        ]
    )
    # Numbering the sequences by counting first chunks would give the chunks
    # after an empty sequence the empty one's id. output_size spares the
    # device-to-host read that sizing the result would take.
    seq_ids = torch.repeat_interleave(
        torch.arange(len(lens), dtype=cu_seqlens.dtype, device=cu_seqlens.device),
        counts,
        output_size=indices.numel(),
    )
    return torch.stack([seq_ids, indices], 1).to(cu_seqlens)
