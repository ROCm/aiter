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
    # Built on the host from one read of cu_seqlens and uploaded once, so no
    # PyTorch kernel runs on the device. Each chunk takes the id of its own
    # sequence. A cumulative count of first chunks would give the chunks after
    # an empty sequence the id of the empty sequence.
    counts = triton.cdiv(torch.diff(cu_seqlens.cpu()), chunk_size)
    seq_ids = torch.repeat_interleave(
        torch.arange(len(counts), device=counts.device), counts
    )
    firsts = torch.repeat_interleave(torch.cumsum(counts, 0) - counts, counts)
    chunk_ids = torch.arange(len(seq_ids), device=counts.device) - firsts
    return torch.stack([seq_ids, chunk_ids], 1).to(
        device=cu_seqlens.device, dtype=cu_seqlens.dtype
    )
