# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The gfx950 Gluon kernel of `qsa_sparse_paged_gqa` against a torch reference."""

import pytest
import torch

from aiter.ops.triton.attention import qsa
from aiter.ops.triton.utils._triton import arch_info


def _gluon_runtime_ok():
    try:
        from aiter.ops.triton._gluon_kernels.gfx950.attention import qsa as gluon
    except (ImportError, AttributeError):
        return False
    return gluon.GLUON_RUNTIME_OK


pytestmark = pytest.mark.skipif(
    arch_info.get_arch() != "gfx950", reason="the Gluon QSA kernels need gfx950"
)


def test_gluon_api_is_present():
    """CI on gfx950 has the Gluon CDNA4 API, so the other tests run there."""
    assert _gluon_runtime_ok()


def _attn_case(tokens, requests, context, width, invalid, heads, seed, page=16):
    num_heads, num_kv_heads = heads
    g = torch.Generator(device="cuda").manual_seed(seed)
    pages_per_request = (context + page - 1) // page
    pages = requests * pages_per_request + 5
    shape = (pages, page, num_kv_heads, 256)
    k = (
        torch.randn(shape, dtype=torch.float32, device="cuda", generator=g) * 0.5
    ).bfloat16()
    v = (
        torch.randn(shape, dtype=torch.float32, device="cuda", generator=g) * 0.5
    ).bfloat16()
    q = torch.randn(
        (tokens, num_heads, 256), dtype=torch.float32, device="cuda", generator=g
    ).bfloat16()
    order = torch.randperm(pages, device="cuda", generator=g)
    table = order[: requests * pages_per_request].view(requests, pages_per_request)
    table = table.to(torch.int32)
    t2r = (torch.arange(tokens, device="cuda") * requests // tokens).to(torch.int32)
    # Each row selects distinct tokens of its context; some become padding.
    keys = torch.rand((tokens, context), device="cuda", generator=g)
    n = min(width, context)
    idx = torch.full((tokens, width), -1, dtype=torch.int32, device="cuda")
    idx[:, :n] = keys.argsort(dim=1)[:, :n].to(torch.int32)
    drop = torch.rand((tokens, width), device="cuda", generator=g) < invalid
    idx[drop] = -1
    return q, k, v, idx, table, t2r


def _fp8_rows(cache):
    scale = cache.float().abs().amax(-1).clamp_min(1e-12) / qsa.FP8_MAX
    rows = (cache.float() / scale[..., None]).clamp(-qsa.FP8_MAX, qsa.FP8_MAX)
    return rows.to(qsa.FP8_DTYPE), scale.contiguous()


def _reference(q, k, v, idx, table, t2r, scale, k_scale=None, v_scale=None):
    """Sparse paged GQA in torch, FP32. A slot is valid when its logical page is
    in the table row of a valid request and maps to a page of the cache. A row
    without valid slots gives zeros."""
    tokens, num_heads, dim = q.shape
    pages, page, num_kv_heads, _ = k.shape
    group = num_heads // num_kv_heads
    k_rows = k.float().reshape(pages * page, num_kv_heads, dim)
    v_rows = v.float().reshape(pages * page, num_kv_heads, dim)
    if k_scale is not None:
        k_rows = k_rows * k_scale.reshape(-1, num_kv_heads, 1)
        v_rows = v_rows * v_scale.reshape(-1, num_kv_heads, 1)
    out = torch.zeros((tokens, num_heads, dim), dtype=torch.float32, device="cuda")
    for start in range(0, tokens, 128):
        rows = slice(start, min(tokens, start + 128))
        logical = idx[rows].long()
        request = t2r[rows].long()
        lpage = logical.clamp_min(0) // page
        ok = (logical >= 0) & (lpage < table.shape[1])
        ok &= ((request >= 0) & (request < table.shape[0]))[:, None]
        safe_request = request.clamp(0, table.shape[0] - 1)[:, None]
        phys = table.long()[safe_request, lpage.clamp_max(table.shape[1] - 1)]
        ok &= (phys >= 0) & (phys < pages)
        slots = torch.where(ok, phys * page + logical.clamp_min(0) % page, 0)
        q_rows = q[rows].float().view(-1, num_kv_heads, group, dim)
        scores = torch.einsum("tkgd,twkd->tkgw", q_rows, k_rows[slots]) * scale
        scores = scores.masked_fill(~ok[:, None, None, :], float("-inf"))
        probs = torch.nan_to_num(scores.softmax(-1), nan=0.0)
        rows_out = torch.einsum("tkgw,twkd->tkgd", probs, v_rows[slots])
        out[rows] = rows_out.reshape(-1, num_heads, dim)
    return out


_ATTN_CASES = [
    # tokens, requests, context, width, invalid fraction, (q heads, kv heads)
    (64, 16, 8192, 2051, 0.02, (12, 1)),  # MTP verify, 16 requests: split
    (288, 72, 16384, 2051, 0.02, (12, 1)),  # MTP verify, 72 requests
    (8, 2, 100, 103, 0.1, (12, 1)),  # short context: head and tail widths
    (4, 1, 30, 31, 0.0, (24, 2)),  # selection narrower than one tile
    (2100, 1, 4096, 2051, 0.0, (12, 1)),  # prefill chunk: no split
    (64, 16, 8192, 2051, 0.02, (6, 1)),  # 6 query heads: masked MFMA rows
    (64, 16, 8192, 2051, 0.02, (3, 1)),  # 3 query heads
    (2100, 1, 4096, 2051, 0.0, (3, 1)),  # 3 query heads, prefill chunk
]


@pytest.mark.parametrize("page", [16, 64])
@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("case", _ATTN_CASES)
def test_gluon_gqa_matches_reference(case, fp8, page):
    *shape, heads = case
    q, k, v, idx, table, t2r = _attn_case(
        *shape, heads, seed=shape[0] + shape[3], page=page
    )
    pad = min(1, q.shape[0] - 1)
    t2r[pad] = -1  # A row without a request gives zeros.
    scale = 256**-0.5
    kwargs = {}
    if fp8:
        k, kwargs["k_scale"] = _fp8_rows(k)
        v, kwargs["v_scale"] = _fp8_rows(v)
    out = qsa.qsa_sparse_paged_gqa(
        q, k, v, idx, table, t2r, softmax_scale=scale, backend="gluon", **kwargs
    )
    ref = _reference(q, k, v, idx, table, t2r, scale, **kwargs)
    assert not out[pad].any()
    torch.testing.assert_close(out.float(), ref, rtol=1e-2, atol=2e-3)


@pytest.mark.parametrize("tokens", [4, 64])
def test_gluon_gqa_drops_pages_outside_the_table_row(tokens):
    # Three table columns of page 16: logical tokens 48 to 63 are in the
    # power-of-two bucket of the table width, but not in the table.
    q, k, v, idx, table, t2r = _attn_case(tokens, 2, 48, 64, 0.0, (12, 1), seed=11)
    idx = torch.randperm(64, device="cuda").to(torch.int32).repeat(tokens, 1)
    table = table.contiguous()
    assert table.shape[1] == 3
    scale = 256**-0.5
    out = qsa.qsa_sparse_paged_gqa(
        q, k, v, idx, table, t2r, softmax_scale=scale, backend="gluon"
    )
    ref = _reference(q, k, v, idx, table, t2r, scale)
    torch.testing.assert_close(out.float(), ref, rtol=1e-2, atol=2e-3)


@pytest.mark.parametrize("tokens", [4, 64])
def test_gluon_gqa_int64_request_ids_outside_the_int32_range(tokens):
    q, k, v, idx, table, t2r = _attn_case(tokens, 2, 256, 259, 0.0, (12, 1), seed=12)
    t2r = t2r.long()
    t2r[0] = -(2**32)  # 0 after a cast to int32
    t2r[1] = 2**32
    out = qsa.qsa_sparse_paged_gqa(q, k, v, idx, table, t2r, backend="gluon")
    assert not out[:2].any()
    ref = _reference(q, k, v, idx, table, t2r, 256**-0.5)
    torch.testing.assert_close(out.float(), ref, rtol=1e-2, atol=2e-3)


def test_gluon_gqa_takes_no_tokens():
    q, k, v, idx, table, t2r = _attn_case(4, 1, 256, 259, 0.0, (12, 1), seed=2)
    out = qsa.qsa_sparse_paged_gqa(
        q[:0], k, v, idx[:0], table, t2r[:0], backend="gluon"
    )
    assert out.shape == (0, 12, 256)


# -- paired tiles ------------------------------------------------------------

# Calls without a split (paired tiles apply to them only): the two prefill
# chunks of _ATTN_CASES, several requests, a group of 6 query heads, a short
# tail width.
_NO_SPLIT_CASES = [
    (2100, 1, 4096, 2051, 0.0, (12, 1)),
    (2100, 1, 4096, 2051, 0.0, (3, 1)),
    (2048, 8, 4096, 2051, 0.02, (12, 1)),
    (1100, 4, 8192, 2051, 0.02, (6, 1)),
    (2100, 3, 1000, 257, 0.1, (12, 1)),
]


def _paired_against_reference(q, k, v, idx, table, t2r):
    k, k_scale = _fp8_rows(k)
    v, v_scale = _fp8_rows(v)
    scale = 256**-0.5
    out = qsa.qsa_sparse_paged_gqa(
        q,
        k,
        v,
        idx,
        table,
        t2r,
        scale,
        k_scale=k_scale,
        v_scale=v_scale,
        backend="gluon",
        paired_tiles=True,
    )
    ref = _reference(q, k, v, idx, table, t2r, scale, k_scale, v_scale)
    torch.testing.assert_close(out.float(), ref, rtol=1e-2, atol=2e-3)
    return out


@pytest.mark.parametrize("page", [16, 64])
@pytest.mark.parametrize("case", _NO_SPLIT_CASES)
def test_paired_tiles_match_reference(case, page):
    """Paired tiles, also for an odd tile count and a padding row."""
    *shape, heads = case
    q, k, v, idx, table, t2r = _attn_case(
        *shape, heads, seed=shape[0] + shape[3] + 1, page=page
    )
    pad = min(1, q.shape[0] - 1)
    t2r[pad] = -1
    out = _paired_against_reference(q, k, v, idx, table, t2r)
    assert not out[pad].any()


def test_paired_tiles_drop_selections_outside_the_table():
    q, k, v, idx, table, t2r = _attn_case(2100, 1, 4096, 2051, 0.0, (12, 1), seed=9)
    # Positions after the 4096 / 16 pages of the table, and negative ones.
    idx[:, :64] = 4096 + torch.arange(64, device="cuda", dtype=torch.int32) * 16
    idx[:, 64:96] = -5
    _paired_against_reference(q, k, v, idx, table, t2r)


@pytest.mark.parametrize("page", [16, 64])
def test_paired_tiles_read_only_the_real_table_width(page):
    """A table of 63 columns: selections on page 63 are after the real
    columns, but in the power-of-two bucket of the width."""
    q, k, v, idx, table, t2r = _attn_case(
        2100, 3, 63 * page, 257, 0.02, (12, 1), seed=11, page=page
    )
    assert table.shape[1] == 63
    idx[:, :page] = 63 * page + torch.arange(page, device="cuda", dtype=torch.int32)
    _paired_against_reference(q, k, v, idx, table, t2r)


@pytest.mark.parametrize("table_shape", [(0, 256), (1, 0)])
def test_paired_tiles_with_an_empty_table(table_shape):
    """A table without rows or columns has no valid page, so each row is 0."""
    q, k, v, idx, _, t2r = _attn_case(2100, 1, 4096, 2051, 0.0, (12, 1), seed=12)
    k, k_scale = _fp8_rows(k)
    v, v_scale = _fp8_rows(v)
    table = torch.empty(table_shape, dtype=torch.int32, device="cuda")
    out = qsa.qsa_sparse_paged_gqa(
        q,
        k,
        v,
        idx,
        table,
        torch.zeros_like(t2r),
        k_scale=k_scale,
        v_scale=v_scale,
        backend="gluon",
        paired_tiles=True,
    )
    assert not out.any()
