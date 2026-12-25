# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The gfx950 Gluon QSA indexer (block scores and top-k) and its selection in
`qsa_select_paged_tokens`, against PyTorch references."""

import pytest
import torch

import aiter.ops.qsa as qsa_ops
from aiter.ops.triton.attention import qsa_indexer
from aiter.ops.triton.utils._triton import arch_info


def _gluon_runtime_ok():
    try:
        from aiter.ops.triton._gluon_kernels.gfx950.attention import (
            qsa_indexer as kernels,
        )
    except (ImportError, AttributeError):
        return False
    return kernels.GLUON_RUNTIME_OK


pytestmark = pytest.mark.skipif(
    arch_info.get_arch() != "gfx950", reason="the Gluon QSA indexer needs gfx950"
)

RATIO = 4


def test_gluon_api_is_present():
    """CI on gfx950 has the Gluon CDNA4 API, so the other tests run there."""
    assert _gluon_runtime_ok()


def _index_case(rows, requests, heads, page, pages_per_request, seed, pad_rows=0):
    """Index queries, a BF16 compressed cache and the metadata of a batch. Each
    request has a contiguous run of rows near the end of its context."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    pages = requests * pages_per_request + 3
    cache = torch.randn(
        (pages, page, 1, 128), dtype=torch.float32, device="cuda", generator=g
    ).bfloat16()
    q = torch.randn(
        (rows, heads, 128), dtype=torch.float32, device="cuda", generator=g
    ).bfloat16()
    order = torch.randperm(pages, device="cuda", generator=g)
    table = order[: requests * pages_per_request].view(requests, pages_per_request)
    table = table.to(torch.int32).contiguous()
    groups = pages_per_request * page
    lens = torch.randint(
        groups * RATIO // 2, groups * RATIO, (requests,), device="cuda", generator=g
    ).to(torch.int32)
    t2r = (torch.arange(rows, device="cuda") * requests // rows).to(torch.int32)
    back = torch.randint(0, 64, (rows,), device="cuda", generator=g)
    pos = (lens[t2r.long()] - 1 - back).clamp_min(0).to(torch.int32)
    if pad_rows:
        t2r[-pad_rows:] = -1
    return q, cache, table, t2r, pos, lens


def _reference_scores(q, cache, table, t2r, pos, lens):
    """FP32 scores, -inf after the visible groups of each row."""
    requests = table.shape[0]
    page = cache.shape[1]
    slots = table.long()[:, :, None] * page + torch.arange(page, device="cuda")
    keys = cache.view(-1, cache.shape[-1]).float()[slots.view(requests, -1)]
    valid = (t2r >= 0) & (t2r < requests)
    req = torch.where(valid, t2r, 0).long()
    scores = torch.relu(torch.einsum("rhd,rcd->rhc", q.float(), keys[req])).sum(1)
    scores = scores / q.shape[2] ** 0.5
    visible = torch.minimum((pos + 1) // RATIO, lens[req] // RATIO).clamp_min(0)
    visible = torch.where(valid, visible, 0)
    columns = torch.arange(scores.shape[1], device="cuda")
    return torch.where(columns < visible[:, None], scores, float("-inf")), visible


_SCORE_CASES = [
    # rows, requests, index heads, page, pages per request, padding rows
    (64, 2, 4, 64, 160, 1),
    (7, 3, 16, 16, 600, 0),
    (600, 1, 8, 64, 256, 0),  # large-batch tile
    (33, 5, 1, 4, 2048, 2),
]


@pytest.mark.parametrize("case", _SCORE_CASES)
def test_gluon_scores_match_reference(case):
    rows, requests, heads, page, pages_per_request, pad = case
    q, cache, table, t2r, pos, lens = _index_case(
        rows, requests, heads, page, pages_per_request, seed=rows, pad_rows=pad
    )
    ref, visible = _reference_scores(q, cache, table, t2r, pos, lens)
    logits = torch.full(ref.shape, float("nan"), dtype=torch.float32, device="cuda")
    qsa_indexer.qsa_index_scores(q, cache, table, t2r, pos, lens, logits, RATIO)
    mask = torch.arange(ref.shape[1], device="cuda") < visible[:, None]
    torch.testing.assert_close(logits[mask], ref[mask], rtol=1e-5, atol=1e-5)
    # The columns after the visible groups keep their values.
    assert bool(logits[~mask].isnan().all())


def test_gluon_scores_of_requests_in_separate_runs():
    """The rows of each request are not contiguous. Each run of rows has its
    own visible count, and a run must not write the columns of another run."""
    q, cache, table, _, _, lens = _index_case(48, 3, 4, 64, 160, seed=5)
    g = torch.Generator(device="cuda").manual_seed(5)
    t2r = (torch.arange(48, device="cuda") % 3).to(torch.int32)
    span = lens[t2r.long()]
    pos = (torch.rand(48, device="cuda", generator=g) * span).to(torch.int32)
    ref, visible = _reference_scores(q, cache, table, t2r, pos, lens)
    logits = torch.full(ref.shape, float("nan"), dtype=torch.float32, device="cuda")
    qsa_indexer.qsa_index_scores(q, cache, table, t2r, pos, lens, logits, RATIO)
    mask = torch.arange(ref.shape[1], device="cuda") < visible[:, None]
    torch.testing.assert_close(logits[mask], ref[mask], rtol=1e-5, atol=1e-5)
    assert bool(logits[~mask].isnan().all())


def test_gluon_scores_of_pages_outside_the_cache_are_zero():
    q, cache, table, t2r, pos, lens = _index_case(16, 1, 4, 64, 160, seed=3)
    pos.fill_(int(lens[0]) - 1)
    table[0, 3] = -1
    table[0, 10] = cache.shape[0]
    table[0, 50] = 1 << 30
    logits = torch.full(
        (16, 160 * 64), float("nan"), dtype=torch.float32, device="cuda"
    )
    qsa_indexer.qsa_index_scores(q, cache, table, t2r, pos, lens, logits, RATIO)
    for page in (3, 10, 50):
        assert bool((logits[:, page * 64 : (page + 1) * 64] == 0).all())
    assert bool((logits[:, : 3 * 64] != 0).any())


@pytest.mark.parametrize("rows", [1, 300, 1100])
@pytest.mark.parametrize("topk", [16, 512, 2048, 8192])
def test_gluon_topk_matches_torch(rows, topk):
    g = torch.Generator(device="cuda").manual_seed(rows + topk)
    columns = 16384
    logits = torch.randn(
        (rows, columns), dtype=torch.float32, device="cuda", generator=g
    )
    lens = torch.tensor([columns * RATIO], dtype=torch.int32, device="cuda")
    t2r = torch.zeros(rows, dtype=torch.int32, device="cuda")
    # Rows see from 0 to all columns.
    pos = torch.randint(
        0, columns * RATIO, (rows,), device="cuda", generator=g, dtype=torch.int32
    )
    out = torch.empty((rows, topk), dtype=torch.int32, device="cuda")
    qsa_indexer.qsa_index_topk(logits, t2r, pos, lens, out, RATIO)
    visible = torch.minimum((pos + 1) // RATIO, lens[0] // RATIO)
    assert torch.equal(out, _reference_topk(logits, visible, topk))


def _reference_topk(logits, visible, topk):
    """The ids of the `min(visible, topk)` highest visible scores of each row,
    in ascending order, then -1."""
    columns = torch.arange(logits.shape[1], device="cuda")
    masked = logits.masked_fill(columns >= visible[:, None], float("-inf"))
    ids = masked.topk(topk, dim=1).indices
    count = torch.clamp(visible, max=topk)
    used = torch.arange(topk, device="cuda") < count[:, None]
    ids = torch.where(used, ids, logits.shape[1]).sort(dim=1).values
    return torch.where(ids == logits.shape[1], -1, ids).int()


def test_gluon_topk_signed_zeros_tie():
    """-0.0 and +0.0 are equal scores, so the smaller ids win the tie."""
    logits = torch.full((1, 64), -1.0, dtype=torch.float32, device="cuda")
    logits[0, :16] = -0.0
    logits[0, 16:32] = 0.0
    t2r = torch.zeros(1, dtype=torch.int32, device="cuda")
    pos = torch.full((1,), 64 * RATIO - 1, dtype=torch.int32, device="cuda")
    lens = torch.tensor([64 * RATIO], dtype=torch.int32, device="cuda")
    out = torch.empty((1, 16), dtype=torch.int32, device="cuda")
    qsa_indexer.qsa_index_topk(logits, t2r, pos, lens, out, RATIO)
    assert torch.equal(out[0], torch.arange(16, dtype=torch.int32, device="cuda"))


@pytest.mark.parametrize("distinct", [1, 3, 1000])
def test_gluon_topk_ties_keep_smaller_ids(distinct):
    """Few distinct scores fill the candidate list, so the kernel reads the
    full row again (the path for long candidate lists)."""
    rows, columns, topk = 4, 12288, 512
    g = torch.Generator(device="cuda").manual_seed(distinct)
    values = torch.randint(
        0, distinct, (rows, columns), device="cuda", generator=g
    ).float()
    lens = torch.tensor([columns * RATIO], dtype=torch.int32, device="cuda")
    t2r = torch.zeros(rows, dtype=torch.int32, device="cuda")
    pos = torch.full((rows,), columns * RATIO - 1, dtype=torch.int32, device="cuda")
    out = torch.empty((rows, topk), dtype=torch.int32, device="cuda")
    qsa_indexer.qsa_index_topk(values, t2r, pos, lens, out, RATIO)
    # A stable sort on the negated score puts the smaller ids first among ties.
    expect = torch.sort(-values, dim=1, stable=True).indices[:, :topk]
    assert torch.equal(out, expect.sort(dim=1).values.int())


def test_gluon_topk_skips_padding_rows():
    logits = torch.randn((3, 8192), dtype=torch.float32, device="cuda")
    t2r = torch.tensor([0, -1, 5], dtype=torch.int32, device="cuda")
    pos = torch.full((3,), 8192 * RATIO - 1, dtype=torch.int32, device="cuda")
    lens = torch.tensor([8192 * RATIO], dtype=torch.int32, device="cuda")
    out = torch.zeros((3, 64), dtype=torch.int32, device="cuda")
    qsa_indexer.qsa_index_topk(logits, t2r, pos, lens, out, RATIO)
    assert bool((out[1:] == -1).all())
    assert bool((out[0] >= 0).all())


def _select(case, token_topk=2048, **kwargs):
    q, cache, table, t2r, pos, lens = case
    return qsa_ops.qsa_select_paged_tokens(
        q, cache, table, t2r, pos, lens, token_topk, RATIO, backend="gluon", **kwargs
    )


def _check_selection(out, case, block_topk=2048 // RATIO):
    """Check all rows of `qsa_select_paged_tokens` against the reference
    scores: the selected groups, their expansion and the causal tail."""
    t2r, pos, lens = case[3:]
    ref, visible = _reference_scores(*case)
    rows = out.shape[0]
    valid = (t2r >= 0) & (t2r < lens.numel())
    length = torch.where(valid, pos.long() + 1, 0)
    count = torch.clamp(visible, max=block_topk)
    used = torch.arange(block_topk, device="cuda") < count[:, None]
    tokens = out[:, : block_topk * RATIO].view(rows, block_topk, RATIO).long()
    groups = tokens[:, :, 0] // RATIO
    # Each selected group is visible and expands to its RATIO tokens, and the
    # groups are in ascending order.
    expanded = groups[:, :, None] * RATIO + torch.arange(RATIO, device="cuda")
    assert bool((tokens == expanded)[used].all())
    assert bool(((groups >= 0) & (groups < visible[:, None]))[used].all())
    assert bool((groups[:, 1:] > groups[:, :-1])[used[:, 1:]].all())
    # No visible group outside the selection has a higher reference score.
    # The scores of the kernel and the reference differ only in rounding.
    safe = torch.where(used, groups, 0)
    chosen = torch.zeros(ref.shape, dtype=torch.int32, device="cuda")
    chosen.scatter_add_(1, safe, used.int())
    selected_min = ref.gather(1, safe).masked_fill(~used, float("inf")).amin(1)
    unselected_max = ref.masked_fill(chosen > 0, float("-inf")).amax(1)
    assert bool((unselected_max <= selected_min + 1e-4).all())
    # The causal tail: the tokens of the last, incomplete group, then -1.
    tail_start = length // RATIO * RATIO
    offset = torch.arange(out.shape[1], device="cuda") - (count * RATIO)[:, None]
    in_tail = (offset >= 0) & (offset < (length - tail_start)[:, None])
    want = torch.where(in_tail, tail_start[:, None] + offset, -1)
    assert torch.equal(out.long()[offset >= 0], want[offset >= 0])


_SELECT_CASES = [
    # rows, requests, index heads, page, pages per request
    (64, 16, 4, 64, 160),  # MTP verify: 4 rows per request
    (8, 8, 4, 64, 160),  # decode: one row per request
    (520, 2, 4, 64, 256),  # prefill
]


@pytest.mark.parametrize("case", _SELECT_CASES)
def test_select_paged_tokens_gluon_matches_reference(case):
    rows, requests, heads, page, pages_per_request = case
    data = _index_case(rows, requests, heads, page, pages_per_request, seed=rows)
    _check_selection(_select(data), data)


def test_select_paged_tokens_gluon_is_causal():
    """A verify batch: each row sees only the tokens up to its position."""
    q, cache, table, t2r, pos, lens = _index_case(4, 1, 4, 64, 160, seed=11)
    start = int(lens[0]) - 4
    pos = torch.arange(start, start + 4, dtype=torch.int32, device="cuda")
    data = (q, cache, table, t2r, pos, lens)
    out = _select(data)
    _check_selection(out, data)
    assert bool((out.amax(1) <= pos).all())
    ids = out.sort(dim=1).values
    assert bool(((ids[:, 1:] > ids[:, :-1]) | (ids[:, 1:] < 0)).all())


def test_select_paged_tokens_gluon_in_several_chunks():
    """A small workspace splits 100 rows into chunks of 32 rows and a last
    chunk of 4 rows."""
    data = _index_case(100, 4, 4, 64, 160, seed=13)
    out = _select(data, logits_workspace_bytes=32 * 160 * 64 * 4)
    _check_selection(out, data)


def test_select_paged_tokens_gluon_with_few_columns():
    """The 80 columns limit the top-k to 80 groups, not a power of two."""
    data = _index_case(16, 2, 4, 16, 5, seed=14)
    _check_selection(_select(data), data, block_topk=80)


def test_select_paged_tokens_gluon_with_max_seq_len():
    """max_seq_len limits the scores to 256 columns and the top-k to 256."""
    q, cache, table, t2r, _, _ = _index_case(32, 2, 4, 64, 160, seed=15)
    lens = torch.tensor([700, 450], dtype=torch.int32, device="cuda")
    back = torch.arange(32, device="cuda") % 16
    pos = (lens[t2r.long()] - 1 - back).to(torch.int32)
    data = (q, cache, table, t2r, pos, lens)
    _check_selection(_select(data, max_seq_len=700), data, block_topk=256)


def test_gluon_int64_request_ids_outside_the_int32_range():
    """Request ids of +-2**32 are padding rows in the scores and the top-k.
    Truncated to 32 bits, they would be request 0. A context length of 2**32
    does not limit the visible groups. Truncated, it would be 0."""
    q, cache, table, t2r, pos, lens = _index_case(64, 16, 4, 64, 160, seed=12)
    t2r = t2r.long()
    t2r[3] = 2**32
    t2r[40] = -(2**32)
    pos = pos.long()
    lens = lens.long()
    lens[0] = 2**32
    ref, visible = _reference_scores(q, cache, table, t2r, pos, lens)
    assert int(visible[3]) == int(visible[40]) == 0
    assert int(visible[0]) == (int(pos[0]) + 1) // RATIO
    logits = torch.full(ref.shape, float("nan"), dtype=torch.float32, device="cuda")
    qsa_indexer.qsa_index_scores(q, cache, table, t2r, pos, lens, logits, RATIO)
    mask = torch.arange(ref.shape[1], device="cuda") < visible[:, None]
    torch.testing.assert_close(logits[mask], ref[mask], rtol=1e-5, atol=1e-5)
    assert bool(logits[3].isnan().all()) and bool(logits[40].isnan().all())
    out = torch.zeros((64, 512), dtype=torch.int32, device="cuda")
    qsa_indexer.qsa_index_topk(logits.nan_to_num(0.0), t2r, pos, lens, out, RATIO)
    assert bool((out[3] == -1).all()) and bool((out[40] == -1).all())
