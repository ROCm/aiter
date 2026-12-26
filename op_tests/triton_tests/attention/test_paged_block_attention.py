# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aiter.ops.triton.attention.paged_block_attention import paged_block_attention
from aiter.ops.triton.utils._triton.arch_info import get_arch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_arch() != "gfx1250",
    reason="paged_block_attention has a gfx1250 config only",
)

# Muse Spark DFlash2 on one TP4 rank.
_ROWS, _Q_HEADS, _KV_HEADS, _DIM, _PAGE, _WINDOW = 8, 16, 2, 128, 64, 2048


def generate_paged_block_attention_inputs(prefix_lens, max_pages=None):
    """Random inputs. Cache rows and table entries that no request owns are
    NaN and -1, so a read of them fails the comparison."""
    batch = len(prefix_lens)
    opts = {"dtype": torch.bfloat16, "device": "cuda"}
    owned = [(n + _PAGE - 1) // _PAGE for n in prefix_lens]
    max_pages = max_pages or max(max(owned), 1)
    # Only the pages that a window can reach get storage.
    reach = [max(n - _WINDOW + 1, 0) // _PAGE for n in prefix_lens]
    total = sum(o - r for o, r in zip(owned, reach))
    pages = torch.randperm(total + 1, dtype=torch.int32, device="cuda")
    caches = torch.full((2, total + 1, _PAGE, _KV_HEADS, _DIM), torch.nan, **opts)
    tables = torch.full((batch, max_pages), -1, dtype=torch.int32, device="cuda")
    used = 0
    for b, n in enumerate(prefix_lens):
        ids = pages[used : used + owned[b] - reach[b]]
        used += len(ids)
        tables[b, reach[b] : owned[b]] = ids
        for i, page in enumerate(ids.tolist()):
            live = min(n - (reach[b] + i) * _PAGE, _PAGE)
            caches[:, page, :live] = torch.randn(2, live, _KV_HEADS, _DIM, **opts)

    # q, k and v are slices of one QKV projection, as in the model.
    heads = _Q_HEADS + 2 * _KV_HEADS
    qkv = torch.randn(batch * _ROWS, heads, _DIM, **opts)
    qkv[:, :_Q_HEADS] *= 2
    q, k, v = qkv.split([_Q_HEADS, _KV_HEADS, _KV_HEADS], dim=1)
    positions = torch.tensor(prefix_lens, device="cuda")[:, None] + torch.arange(
        _ROWS, device="cuda"
    )
    return {
        "q": q,
        "k": k,
        "v": v,
        "k_cache": caches[0],
        "v_cache": caches[1],
        "prefix_lens": positions.flatten()[::_ROWS],
        "block_tables": tables,
    }


def _reference(q, k, v, k_cache, v_cache, prefix_lens, block_tables):
    out = []
    for b, prefix in enumerate(prefix_lens.tolist()):
        block = slice(b * _ROWS, (b + 1) * _ROWS)
        for r in range(_ROWS):
            pos = torch.arange(max(prefix + r - _WINDOW + 1, 0), prefix, device="cuda")
            page = block_tables[b, pos // _PAGE].long()
            keys = torch.cat([k_cache[page, pos % _PAGE], k[block]]).float()
            values = torch.cat([v_cache[page, pos % _PAGE], v[block]]).float()
            query = q[b * _ROWS + r].float().view(_KV_HEADS, -1, _DIM)
            scores = torch.einsum("hgd,khd->hgk", query, keys) * _DIM**-0.5
            out.append(torch.einsum("hgk,khd->hgd", scores.softmax(-1), values))
    return torch.stack(out).flatten(1, 2)


def _check(inputs):
    caches = inputs["k_cache"].clone(), inputs["v_cache"].clone()
    got = paged_block_attention(**inputs, block_rows=_ROWS, window=_WINDOW)
    torch.testing.assert_close(
        got.float(), _reference(**inputs), atol=0.012, rtol=0.012
    )
    for cache, before in zip((inputs["k_cache"], inputs["v_cache"]), caches):
        assert torch.equal(cache.view(torch.int16), before.view(torch.int16))


_EDGE_LENS = [0, 1, 7, 8, 63, 64, 65, 129, 2039, 2040, 2047, 2048, 2049, 4097, 100003]


@pytest.mark.parametrize("batch", [1, 2, 4, 8, 16, 32, 48, 64])
def test_matches_reference(batch):
    torch.manual_seed(batch)
    if batch < 8:
        # Small batches cannot hold all edge lengths at once.
        for start in range(0, len(_EDGE_LENS), batch):
            lens = (_EDGE_LENS * 2)[start : start + batch]
            _check(generate_paged_block_attention_inputs(lens))
    else:
        lens = (_EDGE_LENS * 5)[:batch]
        _check(generate_paged_block_attention_inputs(lens))


@pytest.mark.parametrize("batch", [1, 64])
def test_block_is_bidirectional_and_window_moves_with_row(batch):
    # Zero logits make each output the mean of its visible values.
    inputs = generate_paged_block_attention_inputs([_WINDOW - 1] * batch)
    for name in ("q", "k", "v", "k_cache", "v_cache"):
        inputs[name] = torch.zeros_like(inputs[name])

    # Only the last row of the block has a value: a causal mask hides it.
    inputs["v"][_ROWS - 1 :: _ROWS] = 1024.0
    got = paged_block_attention(**inputs, block_rows=_ROWS, window=_WINDOW)
    visible = _WINDOW + _ROWS - 1 - torch.arange(_ROWS, device="cuda")
    expected = (1024.0 / visible).repeat(batch)[:, None, None].expand_as(got)
    torch.testing.assert_close(got.float(), expected, atol=0, rtol=0.005)

    # Only the oldest key has a value: it is in the window of row 0 only.
    inputs["v"].zero_()
    inputs["v_cache"][inputs["block_tables"][:, 0].long(), 0] = 1024.0
    got = paged_block_attention(**inputs, block_rows=_ROWS, window=_WINDOW)
    expected = torch.zeros_like(got, dtype=torch.float32)
    expected[::_ROWS] = 1024.0 / visible[0]
    torch.testing.assert_close(got.float(), expected, atol=0, rtol=0.005)


def test_graph_replay_reads_new_lengths():
    torch.manual_seed(7)
    lens = [[0, 2049, 65, 300], [4097, 3, 2040, 64]]
    first, second = (
        generate_paged_block_attention_inputs(n, max_pages=65) for n in lens
    )
    pages = max(first["k_cache"].shape[0], second["k_cache"].shape[0])
    live = {
        name: t.new_zeros((pages, *t.shape[1:])) if "cache" in name else t.clone()
        for name, t in first.items()
    }

    def load(inputs):
        for name, t in inputs.items():
            live[name][: t.shape[0]].copy_(t)

    load(first)
    paged_block_attention(**live, block_rows=_ROWS, window=_WINDOW)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = paged_block_attention(**live, block_rows=_ROWS, window=_WINDOW)
    for inputs in (second, first):
        load(inputs)
        graph.replay()
        torch.testing.assert_close(
            out.float(), _reference(**inputs), atol=0.012, rtol=0.012
        )
