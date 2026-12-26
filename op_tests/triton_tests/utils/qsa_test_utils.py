# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Shared inputs and config setup for QSA tests and benchmarks."""

from contextlib import contextmanager

import torch
import triton


def _make_bf16_gqa_metadata(batch, query_tokens, heads, page_size, context, pages):
    """Make paged, causal selections shared by BF16 GQA tests and benchmarks."""
    rows = batch * query_tokens
    table_width = triton.cdiv(context, page_size)
    table = torch.randperm(pages, device="cuda")[: batch * table_width]
    table = table.reshape(batch, table_width).to(torch.int32)
    requests = torch.arange(batch, dtype=torch.int32, device="cuda")
    requests = requests.repeat_interleave(query_tokens)
    q = torch.randn(rows, heads, 256, dtype=torch.bfloat16, device="cuda")
    blocks = torch.rand(batch, context // 4, dtype=torch.float32, device="cuda")
    blocks = blocks.argsort(dim=-1)[:, :512].to(torch.int32)
    offsets = torch.arange(4, dtype=torch.int32, device="cuda")
    selected = (blocks[:, :, None] * 4 + offsets).reshape(batch, -1)
    selected = selected.repeat_interleave(query_tokens, dim=0)
    tail = torch.full((rows, 3), -1, dtype=torch.int32, device="cuda")
    selected = torch.cat((selected, tail), dim=1)
    visible = (
        context
        - query_tokens
        + 1
        + torch.arange(query_tokens, dtype=torch.int32, device="cuda").repeat(batch)
    )
    selected.masked_fill_(selected >= visible[:, None], -1)
    return q, selected, table, requests


@contextmanager
def qsa_config_device(monkeypatch, arch="gfx942", cu_count=80):
    """Select a packaged device config without leaking cached test overrides."""
    from aiter.ops.triton.utils import config_utils, qsa_config_utils

    with monkeypatch.context() as patch:
        patch.setattr(config_utils.arch_info, "get_arch", lambda: arch)
        patch.setattr(config_utils, "get_config_cu_num", lambda: cu_count)
        qsa_config_utils.get_qsa_gqa_config.cache_clear()
        try:
            yield
        finally:
            qsa_config_utils.get_qsa_gqa_config.cache_clear()
