# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import math

import pytest
import torch

from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.triton.attention.pa_mqa_logits import deepgemm_fp8_paged_mqa_logits
from aiter.utility import dtypes

DEV = "cuda"
BATCH = 4
NEXT_N = 1
HEADS = 64
HEAD_DIM = 128
BLOCK_SIZE = 64
MAX_MODEL_LEN = 2048
SEED = 1234


def _make_inputs(context_lens: list[int], reverse_page_order: bool):
    torch.manual_seed(SEED)
    fp8_dtype = dtypes.fp8
    max_context_len = max(context_lens)
    max_pages = math.ceil(max_context_len / BLOCK_SIZE)
    num_blocks = BATCH * max_pages

    q = torch.randn(
        BATCH, NEXT_N, HEADS, HEAD_DIM, dtype=torch.bfloat16, device=DEV
    ).to(fp8_dtype)
    weights = torch.rand((BATCH * NEXT_N, HEADS), dtype=torch.float32, device=DEV)
    context_lens_tensor = torch.tensor(context_lens, dtype=torch.int32, device=DEV)

    block_tables = torch.full((BATCH, max_pages), -1, dtype=torch.int32, device=DEV)
    for batch_idx in range(BATCH):
        pages = torch.arange(
            batch_idx * max_pages,
            (batch_idx + 1) * max_pages,
            dtype=torch.int32,
            device=DEV,
        )
        if reverse_page_order:
            pages = torch.flip(pages, dims=[0])
        block_tables[batch_idx, :max_pages] = pages

    values = torch.randn(
        num_blocks, BLOCK_SIZE, HEAD_DIM, dtype=torch.bfloat16, device=DEV
    ).to(fp8_dtype)
    scales = torch.rand((num_blocks, BLOCK_SIZE), dtype=torch.float32, device=DEV)
    scales = scales.clamp_min(1e-3)

    kv_cache = torch.empty(
        num_blocks, BLOCK_SIZE, 1, HEAD_DIM + 4, dtype=torch.uint8, device=DEV
    )
    kv_flat = kv_cache.view(num_blocks, -1)
    scale_off = BLOCK_SIZE * HEAD_DIM
    kv_flat[:, :scale_off] = values.reshape(num_blocks, -1).view(torch.uint8)
    kv_flat[:, scale_off:] = scales.contiguous().view(torch.uint8).view(num_blocks, -1)

    return q, values, scales, kv_cache, weights, context_lens_tensor, block_tables


def _ref_logits(q, values, scales, weights, context_lens, block_tables):
    out = torch.full(
        (BATCH * NEXT_N, MAX_MODEL_LEN), float("-inf"), dtype=torch.float32, device=DEV
    )
    qf = q.float()
    kvf = values.float()

    for batch_idx in range(BATCH):
        ctx = int(context_lens[batch_idx].item())
        q_row = qf[batch_idx, 0]
        weight_row = weights[batch_idx]
        for pos in range(ctx):
            block_idx = int(block_tables[batch_idx, pos // BLOCK_SIZE].item())
            tok = pos % BLOCK_SIZE
            k_row = kvf[block_idx, tok] * scales[block_idx, tok]
            logits_per_head = torch.sum(q_row * k_row[None, :], dim=-1)
            out[batch_idx, pos] = torch.sum(torch.relu(logits_per_head) * weight_row)
    return out


def _run_case(context_lens: list[int], reverse_page_order: bool):
    q, values, scales, kv_cache, weights, context_lens_tensor, block_tables = (
        _make_inputs(context_lens, reverse_page_order)
    )
    ref = _ref_logits(q, values, scales, weights, context_lens_tensor, block_tables)
    out = torch.full(
        (BATCH * NEXT_N, MAX_MODEL_LEN), float("-inf"), dtype=torch.float32, device=DEV
    )

    deepgemm_fp8_paged_mqa_logits(
        q,
        kv_cache,
        weights,
        out,
        context_lens_tensor,
        block_tables,
        MAX_MODEL_LEN,
        Preshuffle=False,
        KVBlockSize=BLOCK_SIZE,
    )
    torch.cuda.synchronize()

    active_cols = max(context_lens)
    torch.testing.assert_close(
        out[:, :active_cols], ref[:, :active_cols], atol=1e-3, rtol=1e-3
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a ROCm GPU")
@torch.inference_mode()
def test_pa_mqa_logits_block_paged_gfx1151_matches_ref():
    if get_gfx_runtime() != "gfx1151":
        pytest.skip("gfx1151-only regression")

    _run_case([MAX_MODEL_LEN] * BATCH, reverse_page_order=False)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a ROCm GPU")
@torch.inference_mode()
def test_pa_mqa_logits_block_paged_gfx1151_noncontiguous_pages_match_ref():
    if get_gfx_runtime() != "gfx1151":
        pytest.skip("gfx1151-only regression")

    _run_case([31, 33, 65, MAX_MODEL_LEN - 1], reverse_page_order=True)
