# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Correctness tests for QSA scoring, selection and sparse paged GQA."""

import functools

import pytest
import torch
import triton

from op_tests.triton_tests.utils.qsa_test_utils import (
    _make_bf16_gqa_metadata,
    qsa_config_device,
)

E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _make_paged_scenario(
    rows,
    pages,
    block,
    ratio,
    index_heads,
    index_dim,
    query_heads,
    query_dim,
    kv_heads,
    start=0,
    dtype=torch.bfloat16,
):
    device = "cuda"
    positions = torch.arange(start, start + rows, device=device, dtype=torch.int32)
    tables = torch.randperm(pages, device=device).to(torch.int32)[None]
    requests = torch.zeros(rows, dtype=torch.int32, device=device)
    lengths = torch.tensor([start + rows], dtype=torch.int32, device=device)
    index_q = torch.randn(rows, index_heads, index_dim, dtype=dtype, device=device)
    compressed = torch.randn(
        pages,
        block // ratio,
        1,
        index_dim,
        dtype=dtype,
        device=device,
    )
    query = torch.randn(rows, query_heads, query_dim, dtype=dtype, device=device)
    keys = torch.randn(pages, block, kv_heads, query_dim, dtype=dtype, device=device)
    values = torch.randn_like(keys)
    return {
        "positions": positions,
        "tables": tables,
        "requests": requests,
        "lengths": lengths,
        "index_q": index_q,
        "compressed": compressed,
        "query": query,
        "keys": keys,
        "values": values,
    }


@pytest.mark.parametrize("k", [1, 2, 3])
@pytest.mark.parametrize("start", [15, 2047, 2063])
def test_qsa_verification_is_causal_and_matches_individual_queries(k, start):
    """Future draft keys must not enter an earlier query's selected context."""
    from aiter.ops.qsa import qsa_select_paged_tokens
    from aiter.ops.triton.attention.qsa import qsa_sparse_paged_gqa

    torch.manual_seed(93)
    block, ratio, budget = 16, 4, 2048
    rows, pages = k + 1, 132
    s = _make_paged_scenario(
        rows,
        pages,
        block,
        ratio,
        index_heads=4,
        index_dim=128,
        query_heads=24,
        query_dim=256,
        kv_heads=2,
        start=start,
    )
    selected = qsa_select_paged_tokens(
        s["index_q"],
        s["compressed"],
        s["tables"],
        s["requests"],
        s["positions"],
        s["lengths"],
        budget,
        ratio,
    )
    batched = qsa_sparse_paged_gqa(
        s["query"],
        s["keys"],
        s["values"],
        selected,
        s["tables"],
        s["requests"],
        num_decode_requests=1,
    )
    for row in range(rows):
        visible = selected[row][selected[row] >= 0]
        expected_count = (
            min((start + row + 1) // ratio * ratio, budget) + (start + row + 1) % ratio
        )
        assert visible.numel() == expected_count
        assert visible.unique().numel() == visible.numel()
        assert int(visible.max()) <= start + row

        individual = qsa_select_paged_tokens(
            s["index_q"][row : row + 1],
            s["compressed"],
            s["tables"],
            s["requests"][row : row + 1],
            s["positions"][row : row + 1],
            s["lengths"].new_tensor([start + row + 1]),
            budget,
            ratio,
        )
        torch.testing.assert_close(individual, selected[row : row + 1])

        reference = qsa_sparse_paged_gqa(
            s["query"][row : row + 1],
            s["keys"],
            s["values"],
            individual,
            s["tables"],
            s["requests"][row : row + 1],
            num_decode_requests=1,
        )
        torch.testing.assert_close(
            batched[row : row + 1],
            reference,
            rtol=0.001,
            atol=0.001,
        )


@pytest.mark.parametrize("rows", [512, 1024])
def test_qsa_mfma_scorer_matches_vector_path(rows):
    """The MFMA scorer (rows > 256) must match the vector-path scorer row for row."""
    from aiter.ops.triton.attention.qsa import qsa_paged_mqa_logits

    torch.manual_seed(7)
    block, ratio, pages = 64, 4, 128
    index_heads, index_dim = 4, 128
    compressed_page_size = block // ratio

    positions = torch.arange(rows, dtype=torch.int32, device="cuda")
    tables = torch.randperm(pages, device="cuda").to(torch.int32)[None]
    requests = torch.zeros(rows, dtype=torch.int32, device="cuda")
    lengths = torch.tensor([rows], dtype=torch.int32, device="cuda")
    index_q = torch.randn(
        rows, index_heads, index_dim, dtype=torch.bfloat16, device="cuda"
    )
    compressed = torch.randn(
        pages, compressed_page_size, 1, index_dim, dtype=torch.bfloat16, device="cuda"
    )

    # Vector path: score in chunks of 256 to stay on the non-MFMA kernel
    ref_logits_parts = []
    ref_visible_parts = []
    chunk = 256
    for start in range(0, rows, chunk):
        end = min(start + chunk, rows)
        sl = slice(start, end)
        part_lengths = torch.tensor([end], dtype=torch.int32, device="cuda")
        logits_part, visible_part = qsa_paged_mqa_logits(
            index_q[sl],
            compressed,
            tables,
            requests[sl],
            positions[sl],
            part_lengths,
            ratio,
        )
        ref_logits_parts.append(logits_part)
        ref_visible_parts.append(visible_part)
    ref_logits = torch.cat(ref_logits_parts, dim=0)
    ref_visible = torch.cat(ref_visible_parts, dim=0)

    # MFMA path: rows > 256 triggers the MFMA kernel
    mfma_logits, mfma_visible = qsa_paged_mqa_logits(
        index_q,
        compressed,
        tables,
        requests,
        positions,
        lengths,
        ratio,
    )

    torch.testing.assert_close(mfma_visible, ref_visible)
    for row in range(rows):
        vis = int(ref_visible[row])
        if vis > 0:
            torch.testing.assert_close(
                mfma_logits[row, :vis],
                ref_logits[row, :vis],
                rtol=0.01,
                atol=0.01,
            )


# -- quantized caches and the stacked decode scorer -----------------------


def _planes(fmt, pages, page_size=4, heads=2, dim=256):
    """Zeroed cache and scale planes of `fmt` (no scale when unquantized)."""
    from aiter.ops.qsa import qsa_cache_row_layout

    layout = qsa_cache_row_layout(fmt, dim)
    shape = (pages, page_size, heads)
    cache = torch.zeros(*shape, layout.dim, device="cuda", dtype=layout.dtype)
    if layout.scale_tail is None:
        return cache, None
    scale_shape = (*shape, *layout.scale_tail)
    return cache, torch.zeros(scale_shape, device="cuda", dtype=layout.scale_dtype)


def _store(fmt, values, page_rows):
    """Write `values` `[rows, heads, dim]` into a fresh paged cache of `fmt`."""
    from aiter.ops.qsa import qsa_store_quantized_rows

    rows, heads, dim = values.shape
    cache, scale = _planes(fmt, -(-rows // page_rows), page_rows, heads, dim)
    if scale is None:
        cache.view(-1, heads, dim)[:rows] = values
    else:
        qsa_store_quantized_rows(
            cache, scale, torch.arange(rows, device="cuda"), values
        )
    return cache, scale


def _dequant(fmt, cache, scale):
    from aiter.ops.qsa import FP4_GROUP
    from aiter.utility.fp4_utils import e8m0_to_f32, mxfp4_to_f32

    if scale is None:
        return cache.float()
    if fmt == "fp8":
        return cache.float() * scale.unsqueeze(-1)
    return mxfp4_to_f32(cache) * e8m0_to_f32(scale).repeat_interleave(FP4_GROUP, dim=-1)


def _rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def test_qsa_fp8_writer_never_saturates():
    from aiter.ops.qsa import FP8_DTYPE, qsa_store_quantized_rows

    torch.manual_seed(0)
    rows = 2048
    magnitude = torch.logspace(-4, 4, rows, dtype=torch.float32, device="cuda")
    magnitude = magnitude[:, None, None]
    key = (
        torch.randn(rows, 2, 256, dtype=torch.float32, device="cuda") * magnitude
    ).bfloat16()
    value = (
        torch.randn(rows, 2, 256, dtype=torch.float32, device="cuda") * magnitude
    ).bfloat16()
    caches = [torch.zeros(rows // 16, 16, 2, 256, device="cuda", dtype=FP8_DTYPE)]
    caches.append(torch.zeros_like(caches[0]))
    scales = [
        torch.zeros(rows // 16, 16, 2, dtype=torch.float32, device="cuda")
        for _ in range(2)
    ]
    slots = torch.arange(rows, device="cuda")
    slots[5] = -1
    qsa_store_quantized_rows(
        caches[0], scales[0], slots, key, caches[1], scales[1], value
    )
    for cache, scale, source in zip(caches, scales, (key, value)):
        restored = _dequant("fp8", cache, scale).view(rows, 2, 256)
        assert torch.isfinite(restored).all()
        per_row = (restored - source.float()).norm(dim=-1) / source.float().norm(dim=-1)
        assert per_row[slots >= 0].max() < 0.06
        assert not restored[5].any()


def test_qsa_fp4_writer_is_exact_on_the_grid_and_close_off_it():
    from aiter.ops.qsa import FP4_GROUP

    torch.manual_seed(1)
    rows = 512
    grid = torch.tensor(
        E2M1 + tuple(-x for x in E2M1), dtype=torch.float32, device="cuda"
    )
    # Each 32-dim group holds +-6 so the shared exponent is the group's own.
    codes = torch.randint(0, 16, (rows, 1, 128), device="cuda")
    exact = grid[codes]
    exact[..., ::FP4_GROUP] = 6.0
    exact *= torch.exp2(
        torch.randint(-20, 20, (rows, 1, 4), device="cuda")
    ).repeat_interleave(FP4_GROUP, -1)
    cache, scale = _store("fp4", exact.bfloat16(), 4)
    torch.testing.assert_close(
        _dequant("fp4", cache, scale).view(-1, 1, 128)[:rows], exact, rtol=0, atol=0
    )
    noisy = torch.randn(rows, 1, 128, dtype=torch.float32, device="cuda").bfloat16()
    cache, scale = _store("fp4", noisy, 4)
    restored = _dequant("fp4", cache, scale).view(-1, 1, 128)[:rows]
    per_row = (restored - noisy.float()).norm(dim=-1) / noisy.float().norm(dim=-1)
    assert per_row.mean() < 0.15


def test_qsa_fp4_writer_rounds_ties_away_from_zero():
    from aiter.ops.qsa import FP4_GROUP

    torch.manual_seed(2)
    rows = 64
    ties = torch.tensor(
        [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=torch.float32, device="cuda"
    )
    up = torch.tensor(
        [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32, device="cuda"
    )
    pick = torch.randint(0, len(ties), (rows, 1, 128), device="cuda")
    sign = torch.randint(0, 2, (rows, 1, 128), device="cuda") * 2.0 - 1.0
    values, expected = ties[pick] * sign, up[pick] * sign
    # 6 fixes each group's exponent, so every other value is a tie.
    values[..., ::FP4_GROUP] = expected[..., ::FP4_GROUP] = 6.0
    exponent = torch.randint(-20, 20, (rows, 1, 4), device="cuda")
    magnitude = torch.exp2(exponent.float()).repeat_interleave(FP4_GROUP, -1)
    cache, scale = _store("fp4", (values * magnitude).bfloat16(), 4)
    assert torch.equal(scale.view(-1, 1, 4)[:rows].long(), exponent + 127)
    torch.testing.assert_close(
        _dequant("fp4", cache, scale).view(-1, 1, 128)[:rows],
        expected * magnitude,
        rtol=0,
        atol=0,
    )


def test_qsa_fp4_writer_caps_the_scale_for_the_fp16_decode():
    # E8M0 240 (2^113) is the largest scale the readers decode exactly.
    top = 6.0 * 2.0**113
    values = torch.zeros(2, 1, 128, dtype=torch.float32, device="cuda")
    values[0, 0, :32] = top
    values[0, 0, 32:35] = torch.tensor(
        [4 * top, -4 * top, top / 2], dtype=torch.float32, device="cuda"
    )
    values[1, 0, 64:80] = (
        torch.tensor(E2M1 + tuple(-x for x in E2M1), dtype=torch.float32, device="cuda")
        * 2.0**-90
    )
    values = values.bfloat16()
    cache, scale = _store("fp4", values, 4)
    assert scale.view(-1, 4)[0, :2].tolist() == [240, 240]
    torch.testing.assert_close(
        _dequant("fp4", cache, scale).view(-1, 1, 128)[:2],
        values.float().clamp(-top, top),
        rtol=0,
        atol=0,
    )


def test_qsa_writer_rejects_bad_slots_and_planes():
    from aiter.ops.qsa import FP8_DTYPE, qsa_store_quantized_rows

    values = torch.randn(4, 2, 256, dtype=torch.float32, device="cuda").bfloat16()
    backing = torch.arange(8, device="cuda")
    # The writers read slots[row] without a stride.
    for fmt in ("fp8", "fp4"):
        cache, scale = _planes(fmt, 2)
        for slots in (backing[::2], backing[:4].float(), backing[:4].view(2, 2)):
            with pytest.raises(ValueError):
                qsa_store_quantized_rows(cache, scale, slots, values)

    # Planes with fewer pages can have the same strides as the first cache.
    cache, scale = _planes("fp8", 2)
    small_cache, small_scale = _planes("fp8", 1)
    assert small_cache.stride() == cache.stride()
    assert small_scale.stride() == scale.stride()
    slots = backing[:4] + 4
    bad = [
        (cache, small_scale, (cache.clone(), scale.clone())),
        (cache, scale, (small_cache, scale.clone())),
        (cache, scale, (cache.clone(), small_scale)),
    ]
    for first_cache, first_scale, (second_cache, second_scale) in bad:
        with pytest.raises(ValueError):
            qsa_store_quantized_rows(
                first_cache,
                first_scale,
                slots,
                values,
                second_cache,
                second_scale,
                values,
            )
    second_cache, second_scale = _planes("fp8", 2)
    qsa_store_quantized_rows(
        cache, scale, slots, values, second_cache, second_scale, values
    )
    assert cache.dtype == FP8_DTYPE
    assert torch.equal(cache.view(torch.uint8), second_cache.view(torch.uint8))
    assert torch.equal(scale, second_scale)
    assert scale[1].all() and not scale[0].any()

    # A second tensor comes with its scale plane and values, or not at all.
    for fmt in ("fp8", "fp4"):
        first_cache, first_scale = _planes(fmt, 2)
        other_cache, other_scale = _planes(fmt, 2)
        for partial in (
            (other_cache, None, None),
            (other_cache, other_scale, None),
            (None, other_scale, values),
            (None, None, values),
        ):
            with pytest.raises(ValueError):
                qsa_store_quantized_rows(
                    first_cache, first_scale, slots, values, *partial
                )
        assert not first_scale.any() and not other_scale.any()


def test_qsa_writer_rejects_wrong_scale_dtypes_and_pool_slices():
    from aiter.ops.qsa import qsa_store_quantized_rows

    values = torch.randn(4, 2, 256, dtype=torch.float32, device="cuda").bfloat16()
    slots = torch.arange(4, device="cuda")
    for fmt, wrong_dtype in (("fp8", torch.float64), ("fp4", torch.int8)):
        cache, scale = _planes(fmt, 2)
        with pytest.raises(ValueError, match="plane of the cache"):
            qsa_store_quantized_rows(cache, scale.to(wrong_dtype), slots, values)
        # The first 4 of 8 slots of each page of a larger pool.
        pool, pool_scale = _planes(fmt, 2, page_size=8)
        for sliced_cache, sliced_scale in (
            (pool[:, :4], scale),
            (cache, pool_scale[:, :4]),
        ):
            with pytest.raises(ValueError, match="back to back"):
                qsa_store_quantized_rows(sliced_cache, sliced_scale, slots, values)
        assert not scale.any() and not pool_scale.any()
        qsa_store_quantized_rows(cache, scale, slots, values)
        assert scale[0].all()

    unquantized = torch.zeros(2, 4, 2, 256, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="FP8 or FP4"):
        qsa_store_quantized_rows(unquantized, None, slots, values)


def test_qsa_scorers_reject_scale_planes_that_do_not_match_the_cache():
    from aiter.ops.qsa import FP8_DTYPE, qsa_paged_mqa_logits, qsa_sparse_paged_gqa

    q, keys, table, t2r, positions, lens = _case([256], 4, 16)
    args = (table, t2r, positions, lens, _RATIO)
    for fmt in ("fp8", "fp4"):
        cache, scale = _store(fmt, keys.flatten(0, 1), 16)
        qsa_paged_mqa_logits(q, cache, *args, compressed_k_scale=scale)
        if fmt == "fp8":
            bad = [scale[..., None].repeat(1, 1, 1, 4), scale.double()]
        else:
            # Three of the four groups: the kernel would read past each row.
            bad = [scale[..., :3].contiguous(), scale.view(torch.int8)]
        for wrong in bad:
            with pytest.raises(ValueError):
                qsa_paged_mqa_logits(q, cache, *args, compressed_k_scale=wrong)

    shape = (4, 16, 2, 256)
    k_cache, v_cache = (
        torch.zeros(shape, device="cuda", dtype=FP8_DTYPE) for _ in "kv"
    )
    scale = torch.ones(shape[:3], dtype=torch.float32, device="cuda")
    q = torch.zeros(1, 4, 256, dtype=torch.bfloat16, device="cuda")
    selected = torch.zeros(1, 16, dtype=torch.int32, device="cuda")
    table = torch.arange(4, dtype=torch.int32, device="cuda")[None]
    t2r = torch.zeros(1, dtype=torch.int32, device="cuda")
    args = (selected, table, t2r, 1 / 16)
    qsa_sparse_paged_gqa(q, k_cache, v_cache, *args, k_scale=scale, v_scale=scale)
    # Fewer pages with the same strides as the K scale.
    assert scale[:2].stride() == scale.stride()
    with pytest.raises(ValueError):
        qsa_sparse_paged_gqa(
            q, k_cache, v_cache, *args, k_scale=scale, v_scale=scale[:2]
        )
    as_int = scale.view(torch.int32)
    for k_scale, v_scale in ((as_int, as_int), (scale, scale.half())):
        with pytest.raises(ValueError, match="float32"):
            qsa_sparse_paged_gqa(
                q, k_cache, v_cache, *args, k_scale=k_scale, v_scale=v_scale
            )
    bf16 = torch.zeros(shape, dtype=torch.bfloat16, device="cuda")
    qsa_sparse_paged_gqa(q, bf16, bf16, *args)
    with pytest.raises(ValueError):
        qsa_sparse_paged_gqa(q, bf16, bf16, *args, v_scale=scale)
    with pytest.raises(ValueError, match="no scale plane"):
        qsa_sparse_paged_gqa(q, bf16, bf16, *args, k_scale=scale, v_scale=scale)


_RATIO = 4


def _case(
    contexts, rows_per_request, page_size, heads=4, dim=128, padded_rows=0, seed=0
):
    """Q, BF16 keys `[pages, page_size, 1, dim]` behind a shuffled page table,
    and the last `rows_per_request` positions of each context, plus
    `padded_rows` rows of no request."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    used = [-(-(ctx // _RATIO) // page_size) for ctx in contexts]
    width = max(used) + 2
    pages = len(contexts) * width + 5
    table = torch.full((len(contexts), width), -1, dtype=torch.int32, device="cuda")
    order = torch.randperm(pages, generator=g, device="cuda").to(torch.int32)
    for req, n in enumerate(used):
        table[req, :n] = order[req * width : req * width + n]
    keys = torch.randn(
        pages, page_size, 1, dim, generator=g, dtype=torch.float32, device="cuda"
    )
    requests, positions = [], []
    for req, ctx in enumerate(contexts):
        requests += [req] * rows_per_request
        positions += range(ctx - rows_per_request, ctx)
    requests += [-1] * padded_rows
    positions += [0] * padded_rows
    q = torch.randn(
        len(requests), heads, dim, generator=g, dtype=torch.float32, device="cuda"
    )
    return (
        q.bfloat16(),
        keys.bfloat16(),
        table,
        torch.tensor(requests, dtype=torch.int32, device="cuda"),
        torch.tensor(positions, dtype=torch.int64, device="cuda"),
        torch.tensor(contexts, dtype=torch.int32, device="cuda"),
    )


def _reference(q, keys, table, t2r, positions, lens):
    """FP32 logits against `keys` (`-inf` past each row's visible groups) and
    the visible group counts."""
    page_size = keys.shape[1]
    groups = torch.arange(table.shape[1] * page_size, device="cuda")
    logits = torch.full((q.shape[0], groups.numel()), -float("inf"), device="cuda")
    visible = torch.zeros(q.shape[0], dtype=torch.int32, device="cuda")
    for req in range(table.shape[0]):
        rows = t2r == req
        n = torch.minimum((positions[rows] + 1) // _RATIO, lens[req] // _RATIO)
        k = keys[table[req, groups // page_size].long(), groups % page_size, 0]
        scores = torch.relu(q[rows].float() @ k.float().T).sum(1) / q.shape[2] ** 0.5
        logits[rows] = torch.where(groups < n[:, None], scores, -float("inf"))
        visible[rows] = n.to(torch.int32)
    return logits, visible


@pytest.mark.parametrize("fmt", ["fp8", "fp4"])
@pytest.mark.parametrize(
    ("rows_per_request", "stacked", "page_rows"),
    [(4, True, 4), (4, False, 4), (4, True, 16), (256, True, 4), (256, True, 16)],
)
@pytest.mark.parametrize(
    ("heads", "dim"), [(4, 128), (4, 32), (4, 64), (4, 256), (1, 128), (2, 128)]
)
def test_qsa_quantized_index_scores_match_dequantized_keys(
    fmt, rows_per_request, stacked, page_rows, heads, dim
):
    """Every scorer (stacked decode, CUDA-core decode, prefill MFMA) scores a
    quantized page as FP32 math on its dequantized keys would."""
    from aiter.ops.qsa import qsa_paged_mqa_logits

    requests = 9 if rows_per_request == 4 else 2
    q, keys, table, t2r, positions, lens = _case(
        [8192] * requests, rows_per_request, page_rows, heads, dim, seed=2
    )
    cache, scale = _store(fmt, keys.flatten(0, 1), page_rows)
    out, visible = qsa_paged_mqa_logits(
        q,
        cache,
        table,
        t2r,
        positions,
        lens,
        _RATIO,
        compressed_k_scale=scale,
        stacked_decode=stacked,
    )
    restored = _dequant(fmt, cache, scale)
    ref, ref_visible = _reference(q, restored, table, t2r, positions, lens)
    assert torch.equal(visible, ref_visible)
    torch.testing.assert_close(
        _seen(out, visible), _seen(ref, visible), rtol=1e-4, atol=1e-4
    )


@pytest.mark.parametrize("fmt", ["bf16", "fp8", "fp4"])
@pytest.mark.parametrize("rows_per_request", [4, 300])
@pytest.mark.parametrize("stacked", [True, False])
def test_qsa_quantized_index_topk_matches_reference(fmt, rows_per_request, stacked):
    """Selection over a quantized index cache keeps groups the FP32 reference
    ranks in its top-k (up to near ties) and appends the causal tail."""
    from aiter.ops.qsa import qsa_select_paged_tokens

    ratio, budget, page_rows = _RATIO, 512, 16
    requests = 9 if rows_per_request == 4 else 1
    q, keys, table, t2r, positions, lens = _case(
        [4096] * requests, rows_per_request, page_rows, seed=5
    )
    cache, scale = _store(fmt, keys.flatten(0, 1), page_rows)
    selected = qsa_select_paged_tokens(
        q,
        cache,
        table,
        t2r,
        positions,
        lens,
        budget,
        ratio,
        compressed_k_scale=scale,
        stacked_decode=stacked,
    )
    ref, _ = _reference(q, _dequant(fmt, cache, scale), table, t2r, positions, lens)
    block_topk = budget // ratio
    for row in range(q.shape[0]):
        length = int(positions[row]) + 1
        visible = length // ratio
        tokens = selected[row][selected[row] >= 0]
        history = tokens[tokens < visible * ratio]
        tail = tokens[tokens >= visible * ratio]
        assert torch.equal(
            tail.sort().values,
            torch.arange(visible * ratio, length, device="cuda", dtype=tail.dtype),
        )
        groups = (history // ratio).unique()
        keep = min(block_topk, visible)
        assert groups.numel() == keep
        assert history.numel() == keep * ratio
        scores = ref[row, :visible]
        threshold = scores.topk(keep).values[-1]
        assert (scores[groups.long()] >= threshold - 1e-3 * threshold.abs()).all()


@pytest.fixture
def without_qsa_config(monkeypatch):
    """Run as on an arch with no `configs/<arch>/triton/attention/qsa`."""
    from aiter.ops.triton.attention import qsa
    from aiter.ops.triton.utils.config_utils import resolve_config_dir

    # gfx1100 has Triton attention configs, but none for QSA.
    monkeypatch.setattr(
        qsa, "resolve_config_dir", functools.partial(resolve_config_dir, arch="gfx1100")
    )
    qsa._tuned_tile.cache_clear()
    assert qsa._tuned_tile("gqa_fp8", "decode") is None
    yield
    qsa._tuned_tile.cache_clear()


@pytest.mark.parametrize("config", ["arch", "missing"])
@pytest.mark.parametrize(("tokens", "requests"), [(36, 9), (1024, 1)])
def test_qsa_fp8_sparse_gqa_matches_dequantized_kv(tokens, requests, config, request):
    """Also without a QSA config for the arch: FP8 K/V then use `_kernel_config`."""
    if config == "missing":
        request.getfixturevalue("without_qsa_config")
    from aiter.ops.qsa import (
        FP8_DTYPE,
        qsa_sparse_paged_gqa,
        qsa_store_quantized_rows,
    )

    g = torch.Generator(device="cuda").manual_seed(3)
    pages_per_request, page_rows = 64, 16
    pages = requests * pages_per_request + 2
    order = torch.randperm(pages, device="cuda", generator=g).to(torch.int32)
    table = order[: requests * pages_per_request].view(requests, pages_per_request)
    shape = (pages, page_rows, 2, 256)
    key = torch.randn(shape, dtype=torch.float32, device="cuda", generator=g).bfloat16()
    value = (
        torch.randn(shape, dtype=torch.float32, device="cuda", generator=g) * 3
    ).bfloat16()
    q = torch.randn(
        tokens, 24, 256, dtype=torch.float32, device="cuda", generator=g
    ).bfloat16()
    context = pages_per_request * page_rows
    selected = torch.randint(0, context, (tokens, 515), device="cuda", generator=g)
    selected = selected.to(torch.int32)
    selected[:, -3:] = -1
    t2r = (torch.arange(tokens, device="cuda") * requests // tokens).to(torch.int32)

    caches = [torch.empty(shape, device="cuda", dtype=FP8_DTYPE) for _ in "kv"]
    scales = [torch.empty(shape[:3], dtype=torch.float32, device="cuda") for _ in "kv"]
    flat = pages * page_rows
    qsa_store_quantized_rows(
        caches[0],
        scales[0],
        torch.arange(flat, device="cuda"),
        key.view(flat, 2, 256),
        caches[1],
        scales[1],
        value.view(flat, 2, 256),
    )
    decode = requests if tokens == 36 else None
    out = qsa_sparse_paged_gqa(
        q,
        caches[0],
        caches[1],
        selected,
        table,
        t2r,
        1 / 16,
        num_decode_requests=decode,
        k_scale=scales[0],
        v_scale=scales[1],
    )
    ref = qsa_sparse_paged_gqa(
        q,
        _dequant("fp8", caches[0], scales[0]).bfloat16(),
        _dequant("fp8", caches[1], scales[1]).bfloat16(),
        selected,
        table,
        t2r,
        1 / 16,
        num_decode_requests=decode,
    )
    assert torch.isfinite(out).all()
    assert _rel(out, ref) < 1e-2


def _seen(logits, visible):
    # Top-k reads a row only up to its visible count; nothing past it is kept.
    columns = torch.arange(logits.shape[1], device="cuda")
    return logits[columns[None, :] < visible[:, None]]


def _launched_kernels(fn, *args, **kwargs):
    """Return `fn(*args, **kwargs)` and the names of the GPU kernels that it
    launched."""
    activities = [torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=activities) as prof:
        result = fn(*args, **kwargs)
        torch.cuda.synchronize()
    return result, {event.name for event in prof.events()}


@pytest.mark.parametrize("page_size", [4, 16])
@pytest.mark.parametrize("rows_per_request", [1, 4])
def test_qsa_stacked_scorer_matches_cuda_core(page_size, rows_per_request):
    from aiter.ops.qsa import qsa_paged_mqa_logits

    # Uneven contexts: a block of stacked rows spans requests and the widest
    # row sets the tile count, the narrower ones must still mask their tails.
    case = _case(
        [4103, 37, 1990, 8, 12288, 515], rows_per_request, page_size, padded_rows=3
    )
    ref, ref_visible = _reference(*case)
    out = {}
    for stacked in (True, False):
        row_starts = torch.full(
            (case[0].shape[0],), 7, dtype=torch.int32, device="cuda"
        )
        (logits, visible), kernels = _launched_kernels(
            qsa_paged_mqa_logits,
            *case,
            compress_ratio=_RATIO,
            row_starts=row_starts,
            stacked_decode=stacked,
        )
        assert torch.equal(visible, ref_visible)
        assert not row_starts.any()
        used = any("_qsa_paged_mqa_logits_stacked" in name for name in kernels)
        assert used == stacked, sorted(kernels)
        out[stacked] = _seen(logits, visible)
        torch.testing.assert_close(
            out[stacked], _seen(ref, visible), rtol=1e-4, atol=1e-4
        )
    torch.testing.assert_close(out[True], out[False], rtol=5e-5, atol=5e-5)


def test_qsa_stacked_decode_falls_back_without_a_tile(without_qsa_config):
    from aiter.ops.qsa import qsa_paged_mqa_logits

    case = _case([4103, 37, 1990], 4, 16, padded_rows=3)
    ref, ref_visible = _reference(*case)
    (logits, visible), kernels = _launched_kernels(
        qsa_paged_mqa_logits, *case, compress_ratio=_RATIO, stacked_decode=True
    )
    assert not any("_stacked" in name for name in kernels), sorted(kernels)
    assert torch.equal(visible, ref_visible)
    torch.testing.assert_close(
        _seen(logits, visible), _seen(ref, visible), rtol=1e-4, atol=1e-4
    )


def test_qsa_stacked_scorer_respects_max_columns():
    from aiter.ops.qsa import qsa_paged_mqa_logits

    case = _case([9000, 600], 4, 16, padded_rows=3)
    ref, _ = _reference(*case)
    logits, visible = qsa_paged_mqa_logits(
        *case, compress_ratio=_RATIO, max_columns=1000, stacked_decode=True
    )
    assert logits.shape[1] == 1000
    visible = visible.clamp(max=1000)
    torch.testing.assert_close(
        _seen(logits, visible), _seen(ref[:, :1000], visible), rtol=1e-4, atol=1e-4
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_qsa_takes_unquantized_fp16_and_fp32_caches(dtype):
    from aiter.ops.qsa import qsa_paged_mqa_logits, qsa_sparse_paged_gqa

    # FP32 dots may run as xf32 (gfx942).
    tol = 1e-4 if dtype == torch.float16 else 1e-2
    for rows_per_request, stacked in ((4, True), (4, False), (300, False)):
        q, keys, *rest = _case([4103, 1990], rows_per_request, 16, padded_rows=3)
        q, keys = q.to(dtype), keys.to(dtype)
        ref, ref_visible = _reference(q, keys, *rest)
        (logits, visible), kernels = _launched_kernels(
            qsa_paged_mqa_logits,
            q,
            keys,
            *rest,
            compress_ratio=_RATIO,
            stacked_decode=stacked,
        )
        assert any("_stacked" in name for name in kernels) == stacked
        assert torch.equal(visible, ref_visible)
        torch.testing.assert_close(
            _seen(logits, visible), _seen(ref, visible), rtol=tol, atol=tol
        )

    g = torch.Generator(device="cuda").manual_seed(4)
    k, v = (
        torch.randn(8, 16, 2, 128, generator=g, dtype=torch.float32, device="cuda")
        for _ in "kv"
    )
    q = torch.randn(4, 8, 128, generator=g, dtype=torch.float32, device="cuda")
    q, k, v = q.to(dtype), k.to(dtype), v.to(dtype)
    selected = torch.randint(
        0, 128, (4, 64), generator=g, dtype=torch.int32, device="cuda"
    )
    table = torch.arange(8, dtype=torch.int32, device="cuda")[None]
    t2r = torch.zeros(4, dtype=torch.int32, device="cuda")
    out = qsa_sparse_paged_gqa(q, k, v, selected, table, t2r, num_decode_requests=1)
    keys = k.view(-1, 2, 128)[selected.long()].float()
    values = v.view(-1, 2, 128)[selected.long()].float()
    scores = torch.einsum("thgd,tnhd->thgn", q.float().view(4, 2, 4, 128), keys)
    probs = (scores / 128**0.5).softmax(-1)
    ref = torch.einsum("thgn,tnhd->thgd", probs, values).reshape(q.shape)
    torch.testing.assert_close(out.float(), ref, rtol=5e-3, atol=5e-3)


@pytest.mark.parametrize("fmt", ["bf16", "fp8", "fp4"])
@pytest.mark.parametrize("rows", [4, 300])
def test_qsa_scorers_stay_inside_a_narrow_page_table(fmt, rows):
    from aiter.ops.qsa import qsa_paged_mqa_logits

    # The kernels round the width of a [1, 3] table up to 4. With page size 4
    # the 12 columns of the three pages must still score right.
    q, keys, _, t2r, _, lens = _case([48], rows, 4, seed=3)
    table = torch.tensor([[2, 0, 3]], dtype=torch.int32, device="cuda")
    positions = torch.full((rows,), 47, dtype=torch.int64, device="cuda")
    cache, scale = _store(fmt, keys.flatten(0, 1), 4)
    restored = _dequant(fmt, cache, scale)
    ref, ref_visible = _reference(q, restored, table, t2r, positions, lens)
    assert ref_visible.eq(12).all()
    for stacked in (True, False):
        logits, visible = qsa_paged_mqa_logits(
            q,
            cache,
            table,
            t2r,
            positions,
            lens,
            compress_ratio=_RATIO,
            compressed_k_scale=scale,
            stacked_decode=stacked,
        )
        assert logits.shape == (rows, 12)
        assert torch.equal(visible, ref_visible)
        torch.testing.assert_close(logits, ref, rtol=1e-4, atol=1e-4)


def test_qsa_imports_without_a_gpu():
    import os
    import subprocess
    import sys

    # Without a visible GPU, aiter.dtypes.fp8 is a uint8 placeholder.
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="")
    env.pop("AITER_AOT_REPLAY", None)
    code = (
        "import torch\n"
        "assert not torch.cuda.is_available()\n"
        "import aiter.ops.qsa as qsa\n"
        "import aiter.ops.triton.attention.qsa\n"
        "assert qsa.FP8_MAX is None\n"
        "assert qsa.qsa_cache_row_layout('fp4', 128).dim == 64\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-4000:]


# Qwen4 per-rank Q/KV heads for TP1, TP2 and TP4.
_QWEN4_GQA_HEADS = [(16, 2), (8, 1), (4, 1)]


def _bf16_gqa_reference(q, k, v, selected, table, requests):
    """FP32 attention over the valid physical slots of each query."""
    if q.shape[0] == 0 or selected.shape[1] == 0 or 0 in table.shape or k.shape[0] == 0:
        return torch.zeros(q.shape, dtype=torch.float32, device="cuda")

    logical = selected.long()
    pages = logical // k.shape[1]
    valid = (
        (requests[:, None] >= 0)
        & (requests[:, None] < table.shape[0])
        & (logical >= 0)
        & (pages < table.shape[1])
    )
    physical = table[
        requests.long().clamp(0, table.shape[0] - 1)[:, None],
        pages.clamp(0, table.shape[1] - 1),
    ].long()
    valid &= (physical >= 0) & (physical < k.shape[0])
    physical = physical.clamp(0, k.shape[0] - 1)
    offsets = logical % k.shape[1]
    kv_mask = valid[:, :, None, None]
    keys = k[physical, offsets].float().masked_fill(~kv_mask, 0.0)
    values = v[physical, offsets].float().masked_fill(~kv_mask, 0.0)

    # Keep the KV-head axis separate so shared K/V are not repeated per Q head.
    group = q.shape[1] // k.shape[2]
    query = q.float().reshape(q.shape[0], k.shape[2], group, q.shape[2])
    scores = torch.einsum("thgd,tnhd->thgn", query, keys) / 16
    score_mask = valid[:, None, None, :]
    scores = scores.masked_fill(~score_mask, -float("inf"))
    # Give empty rows a finite softmax input, then zero all their weights.
    scores = torch.where(valid.any(dim=-1)[:, None, None, None], scores, 0.0)
    probabilities = scores.softmax(-1).masked_fill(~score_mask, 0.0)
    return torch.einsum("thgn,tnhd->thgd", probabilities, values).reshape(q.shape)


@pytest.mark.parametrize("heads,kv_heads", _QWEN4_GQA_HEADS)
@pytest.mark.parametrize(
    "batch,query_tokens", [(1, 1), (8, 1), (32, 1), (1, 4), (8, 4), (32, 4)]
)
@pytest.mark.parametrize("page_size", [1, 16, 64])
def test_qsa_bf16_gqa_reference(heads, kv_heads, batch, query_tokens, page_size):
    from aiter.ops.triton.attention.qsa import qsa_sparse_paged_gqa

    torch.manual_seed(321)
    pages = batch * triton.cdiv(8000, page_size)
    q, selected, table, requests = _make_bf16_gqa_metadata(
        batch, query_tokens, heads, page_size, 8000, pages
    )
    k = torch.randn(
        pages, page_size, kv_heads, 256, dtype=torch.bfloat16, device="cuda"
    )
    v = torch.randn_like(k)
    actual = qsa_sparse_paged_gqa(q, k, v, selected, table, requests)
    expected = _bf16_gqa_reference(q, k, v, selected, table, requests)
    torch.testing.assert_close(actual.float(), expected, atol=3e-3, rtol=2e-2)


@pytest.mark.parametrize("heads,kv_heads", _QWEN4_GQA_HEADS)
@pytest.mark.parametrize("query_tokens", [1, 4], ids=["decode", "verify"])
@pytest.mark.parametrize("page_size", [1])
def test_qsa_bf16_gqa_prefetch_reference(
    heads, kv_heads, query_tokens, page_size, monkeypatch
):
    from aiter.ops.triton.attention import qsa

    if not torch.cuda.is_available() or not torch.version.hip:
        pytest.skip("the packaged prefetch configuration requires gfx942")
    from aiter.jit.utils.chip_info import get_gfx_runtime_for_device

    if get_gfx_runtime_for_device() != "gfx942":
        pytest.skip("the packaged prefetch configuration requires gfx942")

    torch.manual_seed(321)
    batch, context = 8, 8000
    pages = batch * triton.cdiv(context, page_size)
    q, selected, table, requests = _make_bf16_gqa_metadata(
        batch, query_tokens, heads, page_size, context, pages
    )
    k = torch.randn(
        pages, page_size, kv_heads, 256, dtype=torch.bfloat16, device="cuda"
    )
    v = torch.randn_like(k)
    launches = []

    def observe_prefetch(*args, **kwargs):
        launches.append((kwargs["PREFETCH_INDICES"], kwargs["PRELOAD_WIDTH"]))

    # Observe the real launch without replacing the kernel or stopping execution.
    kernel = qsa._qsa_sparse_paged_gqa_kernel
    kernel.add_pre_run_hook(observe_prefetch)
    try:
        # Use the shipped 80-CU config on any gfx942 CI GPU; keep its real ISA.
        with qsa_config_device(monkeypatch):
            actual = qsa.qsa_sparse_paged_gqa(q, k, v, selected, table, requests)
            torch.cuda.synchronize()
    finally:
        kernel.pre_run_hooks.remove(observe_prefetch)

    assert len(launches) == 1
    prefetch, preload_width = launches[0]
    assert prefetch is True
    assert preload_width > 0
    expected = _bf16_gqa_reference(q, k, v, selected, table, requests)
    torch.testing.assert_close(actual.float(), expected, atol=3e-3, rtol=2e-2)


@pytest.mark.parametrize("heads,kv_heads", _QWEN4_GQA_HEADS)
@pytest.mark.parametrize("splits", [1, 2, 4, 8, 16, 32, 64])
def test_qsa_bf16_gqa_splits_and_masks(heads, kv_heads, splits):
    from aiter.ops.triton.attention.qsa import qsa_sparse_paged_gqa

    torch.manual_seed(321)
    q, selected, table, requests = _make_bf16_gqa_metadata(8, 1, heads, 1, 8000, 64000)
    k = torch.randn(64000, 1, kv_heads, 256, dtype=torch.bfloat16, device="cuda")
    v = torch.randn_like(k)
    requests = requests.to(torch.int64)
    table = table.to(torch.int64)
    requests[0] = -1
    requests[1] = table.shape[0]
    selected[2].fill_(-1)
    table[:, 0] = 2**40
    selected[:, 0] = 0
    actual = qsa_sparse_paged_gqa(q, k, v, selected, table, requests, kv_splits=splits)
    expected = _bf16_gqa_reference(q, k, v, selected, table, requests)
    torch.testing.assert_close(actual.float(), expected, atol=3e-3, rtol=2e-2)
    assert torch.count_nonzero(actual[:3]) == 0


@pytest.mark.parametrize("heads,kv_heads", _QWEN4_GQA_HEADS)
def test_qsa_bf16_gqa_graph_refreshes_strided_inputs(heads, kv_heads):
    from aiter.ops.triton.attention.qsa import qsa_sparse_paged_gqa

    torch.manual_seed(321)
    q, selected, table, requests = _make_bf16_gqa_metadata(8, 4, heads, 16, 8000, 4000)
    k = torch.randn(4000, 16, kv_heads, 512, dtype=torch.bfloat16, device="cuda")[
        ..., ::2
    ]
    v = torch.randn_like(k.transpose(-1, -2)).transpose(-1, -2)
    q = q.transpose(0, 1).contiguous().transpose(0, 1)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            qsa_sparse_paged_gqa(q, k, v, selected, table, requests)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output = qsa_sparse_paged_gqa(q, k, v, selected, table, requests)
    for turn in range(3):
        selected.copy_(selected.roll(1, dims=0))
        table.copy_(table.roll(1, dims=0))
        if turn == 1:
            selected[0].fill_(-1)
        graph.replay()
        expected = _bf16_gqa_reference(q, k, v, selected, table, requests)
        torch.testing.assert_close(output.float(), expected, atol=3e-3, rtol=2e-2)


@pytest.mark.parametrize("heads,kv_heads", _QWEN4_GQA_HEADS)
def test_qsa_bf16_gqa_large_offsets(heads, kv_heads):
    from aiter.ops.triton.attention.qsa import qsa_sparse_paged_gqa

    if torch.cuda.mem_get_info()[0] < 10 * 1024**3:
        pytest.skip("needs two KV buffers larger than 4 GiB")
    torch.manual_seed(321)
    first = 2**32 // (kv_heads * 256 * 2)
    k = torch.empty(first + 8000, 1, kv_heads, 256, dtype=torch.bfloat16, device="cuda")
    v = torch.empty_like(k)
    k[first:].normal_()
    v[first:].normal_()
    q, selected, _, requests = _make_bf16_gqa_metadata(1, 4, heads, 1, 8000, 8000)
    table = (first + torch.arange(8000, device="cuda")).int()[None, :]
    actual = qsa_sparse_paged_gqa(q, k, v, selected, table, requests)
    expected = _bf16_gqa_reference(q, k, v, selected, table, requests)
    torch.testing.assert_close(actual.float(), expected, atol=3e-3, rtol=2e-2)


@pytest.mark.parametrize(
    "heads,page_size,rows,width",
    [
        (12, 1, 8, 2051),
        (8, 8, 8, 2051),
        (8, 1, 129, 2051),
        (8, 1, 8, 2048),
        (8, 1, 0, 2051),
    ],
)
def test_qsa_bf16_gqa_untuned_shapes(heads, page_size, rows, width):
    from aiter.ops.triton.attention.qsa import qsa_sparse_paged_gqa

    torch.manual_seed(321)
    pages = triton.cdiv(8000, page_size)
    q, selected, table, requests = _make_bf16_gqa_metadata(
        1, rows, heads, page_size, 8000, pages
    )
    selected = selected[:, :width]
    k = torch.randn(pages, page_size, 1, 256, dtype=torch.bfloat16, device="cuda")
    v = torch.randn_like(k)
    actual = qsa_sparse_paged_gqa(q, k, v, selected, table, requests)
    expected = _bf16_gqa_reference(q, k, v, selected, table, requests)
    torch.testing.assert_close(actual.float(), expected, atol=3e-3, rtol=2e-2)


class _QsaLaunchCaptured(Exception):
    def __init__(self, grid, options):
        super().__init__("QSA launch captured")
        self.grid = grid
        self.options = options


class _CaptureQsaLaunch:
    def __getitem__(self, grid):
        def capture(*args, **options):
            # Stop before either GPU kernel runs; only host dispatch is tested.
            raise _QsaLaunchCaptured(grid, options)

        return capture


@pytest.fixture
def _bf16_gqa_dispatch(monkeypatch):
    from aiter.ops.triton.attention import qsa
    from aiter.ops.triton.utils import config_utils

    with qsa_config_device(monkeypatch):
        monkeypatch.setattr(qsa, "get_cu_num", lambda: 80)
        monkeypatch.setattr(qsa, "_qsa_sparse_paged_gqa_kernel", _CaptureQsaLaunch())
        folder = config_utils.resolve_config_dir("attention", "QSA", backend="triton")
        yield qsa, config_utils.load_config_json(f"{folder}/QSA-GQA-BF16.json")


def _capture_gqa_dispatch(
    qsa,
    *,
    rows=8,
    heads=8,
    kv_heads=1,
    head_dim=256,
    width=2051,
    page_size=1,
    dtype=torch.bfloat16,
    cache_dtype=None,
    kv_splits=None,
):
    q = torch.empty(rows, heads, head_dim, dtype=dtype, device="cuda")
    k = torch.empty(
        2, page_size, kv_heads, head_dim, dtype=cache_dtype or dtype, device="cuda"
    )
    v = torch.empty_like(k)
    selected = torch.empty(rows, width, dtype=torch.int32, device="cuda")
    table = torch.empty(1, 17, dtype=torch.int32, device="cuda")
    requests = torch.empty(rows, dtype=torch.int32, device="cuda")
    scales = {}
    if cache_dtype == qsa.FP8_DTYPE:
        scale = torch.empty(k.shape[:3], dtype=torch.float32, device="cuda")
        scales = {"k_scale": scale, "v_scale": scale}
    with pytest.raises(_QsaLaunchCaptured) as captured:
        qsa.qsa_sparse_paged_gqa(
            q, k, v, selected, table, requests, kv_splits=kv_splits, **scales
        )
    return captured.value


@pytest.mark.parametrize(
    "rows,heads,kv_heads,bucket,preload_width",
    [
        (8, 16, 2, "N_LEQ_20", 128),
        (8, 8, 1, "N_LEQ_8", 128),
        (8, 4, 1, "N_LEQ_8", 128),
        (32, 8, 1, "N_LEQ_40", 256),
    ],
)
def test_qsa_bf16_gqa_auto_dispatch(
    rows, heads, kv_heads, bucket, preload_width, _bf16_gqa_dispatch
):
    qsa, config = _bf16_gqa_dispatch
    launch = _capture_gqa_dispatch(qsa, rows=rows, heads=heads, kv_heads=kv_heads)
    tile = config["tiles"][bucket]
    for key in ("KV_SPLITS", "BLOCK_N", "num_warps", "num_stages", "waves_per_eu"):
        assert launch.options[key] == tile[key]
    assert launch.grid == (rows, kv_heads, tile["KV_SPLITS"])
    assert launch.options["PREFETCH_INDICES"] is True
    assert launch.options["PRELOAD_WIDTH"] == preload_width
    assert launch.options["PAGE_TABLE_WIDTH"] == 17
    assert launch.options["kpack"] == tile["kpack"]


@pytest.mark.parametrize(
    "splits,preload_width",
    [(1, 0), (2, 0), (4, 0), (8, 512), (16, 256), (32, 128), (64, 64)],
)
def test_qsa_bf16_gqa_explicit_split_dispatch(
    splits, preload_width, _bf16_gqa_dispatch
):
    qsa, config = _bf16_gqa_dispatch
    launch = _capture_gqa_dispatch(qsa, kv_splits=splits)
    assert launch.grid == (8, 1, splits)
    assert launch.options["KV_SPLITS"] == splits
    original_tile = qsa._kernel_config(8, 1, splits, 8)
    for key, value in zip(
        ("BLOCK_N", "num_warps", "num_stages", "waves_per_eu"), original_tile
    ):
        assert launch.options[key] == value
    assert launch.options["PREFETCH_INDICES"] is (preload_width > 0)
    assert launch.options["PRELOAD_WIDTH"] == preload_width
    if preload_width:
        assert launch.options["kpack"] == config["tiles"]["N_LEQ_8"]["kpack"]
    else:
        assert "kpack" not in launch.options


@pytest.mark.parametrize(
    "change",
    [
        {"rows": 129},
        {"heads": 12},
        {"kv_heads": 2},
        {"head_dim": 128},
        {"width": 2048},
        {"page_size": 8},
        {"dtype": torch.float16},
        {"dtype": torch.float32},
    ],
)
def test_qsa_bf16_gqa_untuned_dispatch(change, _bf16_gqa_dispatch):
    qsa, _ = _bf16_gqa_dispatch
    launch = _capture_gqa_dispatch(qsa, **change)
    assert launch.options["PREFETCH_INDICES"] is False
    assert launch.options["PRELOAD_WIDTH"] == 0
    assert "kpack" not in launch.options


def test_qsa_bf16_gqa_dispatch_excludes_fp8(_bf16_gqa_dispatch):
    qsa, _ = _bf16_gqa_dispatch
    launch = _capture_gqa_dispatch(qsa, cache_dtype=qsa.FP8_DTYPE)
    assert launch.options["KV_FP8"] is True
    assert launch.options["PREFETCH_INDICES"] is False
    assert launch.options["PRELOAD_WIDTH"] == 0
    assert "kpack" not in launch.options
