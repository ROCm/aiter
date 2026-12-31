# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The v1_0 (intra-batch) and v1_2 (fast) MLA metadata must cover every key of every batch exactly once."""

import os
from itertools import pairwise
from unittest import mock

import pytest
import torch

import aiter
from aiter import dtypes

NAMES = (
    "work_meta_data",
    "work_indptr",
    "work_info_set",
    "reduce_indptr",
    "reduce_final_map",
    "reduce_partial_map",
)


# (fast_mode, intra_batch_mode, env): v1_0 is the "fake non-persistent" planner, v1_2 the
# fast one, run through both its parallel and serial planners.
PLANNERS = {
    "v1_0": (False, True, {}),
    "v1_2": (True, False, {"AITER_MLA_META_USE_PARALLEL": "1"}),
    "v1_2_serial": (True, False, {"AITER_MLA_META_USE_PARALLEL": "0"}),
}


def _covered_ranges(kv_lens, kv_start=0, kv_granularity=16, nhead=16, planner="v1_0"):
    fast_mode, intra_batch_mode, env = PLANNERS[planner]
    batch = len(kv_lens)
    kv_indptr = torch.full((batch + 1,), kv_start, dtype=torch.int32, device="cuda")
    kv_indptr[1:] += torch.tensor(kv_lens, device="cuda").cumsum(0).int()
    qo_indptr = torch.arange(batch + 1, dtype=torch.int32, device="cuda")
    last_page_lens = torch.ones(batch, dtype=torch.int32, device="cuda")
    info = aiter.get_mla_metadata_info_v1(
        batch,
        1,
        nhead,
        dtypes.bf16,
        dtypes.fp8,
        is_sparse=False,
        fast_mode=fast_mode,
        num_kv_splits=64,
        intra_batch_mode=intra_batch_mode,
    )
    meta = {
        name: torch.empty(shape, dtype=dtype, device="cuda")
        for name, (shape, dtype) in zip(NAMES, info)
    }
    with mock.patch.dict(os.environ, env):
        aiter.get_mla_metadata_v1(
            qo_indptr,
            kv_indptr,
            last_page_lens,
            nhead,
            1,
            False,
            meta["work_meta_data"],
            meta["work_info_set"],
            meta["work_indptr"],
            meta["reduce_indptr"],
            meta["reduce_final_map"],
            meta["reduce_partial_map"],
            page_size=1,
            kv_granularity=kv_granularity,
            max_seqlen_qo=1,
            uni_seqlen_qo=1,
            fast_mode=fast_mode,
            topk=-1,
            max_split_per_batch=64,
            intra_batch_mode=intra_batch_mode,
            dtype_q=dtypes.bf16,
            dtype_kv=dtypes.fp8,
        )
    num_works = meta["work_indptr"][-1].item()
    works = meta["work_info_set"][:num_works].tolist()
    ranges = {b: [] for b in range(batch)}
    for batch_idx, _, _, _, kv_begin, kv_end, *_ in works:
        ranges[batch_idx].append((kv_begin, kv_end))
    return kv_indptr.tolist(), ranges


def _assert_exact_cover(kv_indptr, ranges):
    for b, spans in ranges.items():
        spans.sort()
        assert spans[0][0] == kv_indptr[b], (b, spans, kv_indptr[b])
        assert spans[-1][1] == kv_indptr[b + 1], (b, spans, kv_indptr[b + 1])
        for (_, end), (start, _) in pairwise(spans):
            assert end == start, (b, spans)


@pytest.mark.parametrize("planner", list(PLANNERS))
@pytest.mark.parametrize("kv_granularity", [16, 32, 64])
def test_every_key_length_is_fully_covered(planner, kv_granularity):
    # v1_0 used to drop a 1-4 key tail folded into the only remaining split.
    _assert_exact_cover(
        *_covered_ranges(list(range(1, 401)), 0, kv_granularity, planner=planner)
    )


@pytest.mark.parametrize("planner", list(PLANNERS))
def test_tail_folded_into_the_only_split_is_covered(planner):
    # At granularity 256 the 1-4 key tail folds into a single split for 257-260 keys
    # on gfx942 and for 513-516 keys on gfx950, where splits follow the row length.
    lens = [257, 258, 259, 260, 513, 514, 515, 516]
    _assert_exact_cover(*_covered_ranges(lens, 0, 256, planner=planner))


@pytest.mark.parametrize("planner", list(PLANNERS))
@pytest.mark.parametrize("batches", [1, 3, 10, 240, 1100])
def test_ranges_start_at_the_indptr_base(planner, batches):
    # v1_0 started batch 0 at key 0, v1_2 started every batch there, instead of at
    # kv_indptr[0].
    lens = [(7 * i) % 300 + 1 for i in range(batches)]
    _assert_exact_cover(*_covered_ranges(lens, kv_start=1000, planner=planner))


def _work_ranges(
    kv_lens,
    kv_start=0,
    nhead=16,
    num_qo=1,
    kv_granularity=16,
    planner="v1_0",
    dtype_q=dtypes.bf16,
):
    # Works as (batch_idx, qo_start, kv_begin, kv_end) for a batch where every
    # request has num_qo query tokens. With more than one query token the
    # planners fold heads or query tokens into the batch index, so batch_idx is
    # not the request index.
    fast_mode, intra_batch_mode, env = PLANNERS[planner]
    batch = len(kv_lens)
    kv_indptr = torch.full((batch + 1,), kv_start, dtype=torch.int32, device="cuda")
    kv_indptr[1:] += torch.tensor(kv_lens, device="cuda").cumsum(0).int()
    qo_indptr = torch.arange(batch + 1, dtype=torch.int32, device="cuda") * num_qo
    last_page_lens = torch.ones(batch, dtype=torch.int32, device="cuda")
    info = aiter.get_mla_metadata_info_v1(
        batch,
        num_qo,
        nhead,
        dtype_q,
        dtypes.fp8,
        is_sparse=False,
        fast_mode=fast_mode,
        num_kv_splits=64,
        intra_batch_mode=intra_batch_mode,
    )
    meta = {
        name: torch.empty(shape, dtype=dtype, device="cuda")
        for name, (shape, dtype) in zip(NAMES, info)
    }
    with mock.patch.dict(os.environ, env):
        aiter.get_mla_metadata_v1(
            qo_indptr,
            kv_indptr,
            last_page_lens,
            nhead,
            num_qo,
            False,
            meta["work_meta_data"],
            meta["work_info_set"],
            meta["work_indptr"],
            meta["reduce_indptr"],
            meta["reduce_final_map"],
            meta["reduce_partial_map"],
            page_size=1,
            kv_granularity=kv_granularity,
            max_seqlen_qo=num_qo,
            uni_seqlen_qo=num_qo,
            fast_mode=fast_mode,
            topk=-1,
            max_split_per_batch=64,
            intra_batch_mode=intra_batch_mode,
            dtype_q=dtype_q,
            dtype_kv=dtypes.fp8,
        )
    num_works = meta["work_indptr"][-1].item()
    works = [
        (batch_idx, qo_start, kv_begin, kv_end)
        for batch_idx, _, qo_start, _, kv_begin, kv_end, *_ in (
            meta["work_info_set"][:num_works].tolist()
        )
    ]
    return kv_indptr.tolist(), works


def _assert_covers_request(kv_indptr, spans, r):
    # The spans may overlap, and a group may end early: v1_0 shortens the range
    # of all but the last query tile of a 128-head FP8 request. Each span must
    # lie inside its request, and together the spans must leave no key out.
    assert spans, (r, kv_indptr)
    spans.sort()
    assert spans[0][0] == kv_indptr[r], (r, spans, kv_indptr[r])
    for kv_begin, kv_end in spans:
        assert kv_indptr[r] <= kv_begin < kv_end <= kv_indptr[r + 1], (
            r,
            spans,
            kv_indptr,
        )
    for (_, end), (start, _) in pairwise(spans):
        assert start <= end, (r, spans)
    return spans[-1][1]


def _assert_exact_cover_per_request(kv_indptr, works):
    # Every planner emits at least one work for each of its batch indices, and
    # it folds the same number of heads or query tokens into each one. So the
    # number of batch indices per request is their count divided by the
    # number of requests.
    requests = len(kv_indptr) - 1
    fold = len({batch_idx for batch_idx, _, _, _ in works}) // requests
    assert fold >= 1, works
    ranges = {r: [] for r in range(requests)}
    tiles = {}
    for batch_idx, qo_start, kv_begin, kv_end in works:
        ranges[batch_idx // fold].append((kv_begin, kv_end))
        tiles.setdefault((batch_idx // fold, batch_idx, qo_start), []).append(
            (kv_begin, kv_end)
        )
    for r in range(requests):
        end = _assert_covers_request(kv_indptr, ranges[r], r)
        assert end == kv_indptr[r + 1], (r, ranges[r], kv_indptr[r + 1])
    for (r, _, _), spans in tiles.items():
        _assert_covers_request(kv_indptr, spans, r)


@pytest.mark.parametrize("planner", list(PLANNERS))
@pytest.mark.parametrize(("nhead", "dtype_q"), [(16, dtypes.bf16), (128, dtypes.fp8)])
def test_ranges_start_at_the_indptr_base_with_query_tokens(planner, nhead, dtype_q):
    # With two query tokens the planners take paths that one query token per
    # request never reaches: v1_0 folds the query tokens of a 128-head FP8
    # request into the batch index and reads batch 0 from p_lds_kv_seqlen[0],
    # and v1_2 on gfx950 uses its XCD planner. On main both start request 0 at
    # key 0 when kv_indptr[0] is not 0.
    lens = [48, 300, 7, 65]
    kv_indptr, works = _work_ranges(
        lens, kv_start=1000, nhead=nhead, num_qo=2, planner=planner, dtype_q=dtype_q
    )
    _assert_exact_cover_per_request(kv_indptr, works)


if __name__ == "__main__":
    for planner in PLANNERS:
        for granularity in (16, 32, 64):
            test_every_key_length_is_fully_covered(planner, granularity)
        test_tail_folded_into_the_only_split_is_covered(planner)
        for batches in (1, 3, 10, 240, 1100):
            test_ranges_start_at_the_indptr_base(planner, batches)
        for nhead, dtype_q in ((16, dtypes.bf16), (128, dtypes.fp8)):
            test_ranges_start_at_the_indptr_base_with_query_tokens(
                planner, nhead, dtype_q
            )
    print("MLA metadata kv ranges: OK")
