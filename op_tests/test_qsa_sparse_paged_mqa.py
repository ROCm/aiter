# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""`qsa_sparse_paged_mqa` against a torch reference, and its time next to the two
kernels of `qsa_sparse_paged_gqa`, which take the same arguments.

    python3 op_tests/test_qsa_sparse_paged_mqa.py
    python3 op_tests/test_qsa_sparse_paged_mqa.py --heads 16 -s 1,4096,8192
"""

import argparse
import itertools

import pandas as pd
import pytest
import torch

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.qsa import (
    qsa_sparse_paged_gqa,
    qsa_sparse_paged_mqa,
    qsa_sparse_paged_mqa_supported,
)
from aiter.ops.triton.attention.qsa import qsa_sparse_paged_gqa_gluon_supports
from aiter.test_common import benchmark, checkAllclose, run_perftest

SUPPORTED_GFX = ["gfx950"]
DIM, WIDTH = 256, 2048
SCALE = DIM**-0.5

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_gfx_runtime() not in SUPPORTED_GFX,
    reason="qsa_sparse_paged_mqa runs on gfx950",
)


def make_cache(pages, page, generator, joint=True):
    """K and V of `[pages, page, 1, 256]`: two views of one cache, which is how
    the serving engines store them, or K in a dense cache of its own."""
    shape = (pages, page, 1, 2 * DIM)
    cache = torch.randn(shape, device="cuda", generator=generator).to(dtypes.bf16)
    k, v = cache[..., :DIM], cache[..., DIM:]
    return (k, v) if joint else (k.contiguous(), v)


def make_case(requests, tokens, cached, heads, page=64, seed=0, spare=3):
    """`tokens` new tokens of each request after `cached` older ones. Each token
    selects its best positions up to itself. Most of them are common to the
    tokens of a request, as in a prefill. The pages lie at random places of a
    cache that has `spare` more pages."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    context, rows = cached + tokens, requests * tokens
    pages = -(-context // page)
    k, v = make_cache(requests * pages + spare, page, g)
    table = torch.randperm(len(k), device="cuda", generator=g)[: requests * pages]
    t2r = torch.arange(requests, device="cuda").repeat_interleave(tokens)
    visible = torch.arange(cached + 1, context + 1, device="cuda").repeat(requests)
    position = torch.arange(context, device="cuda")
    common = torch.rand((requests, context), device="cuda", generator=g)
    indices = torch.full((rows, WIDTH), -1, dtype=torch.int32, device="cuda")
    for part in torch.arange(rows, device="cuda").split(max(1, 2**28 // context)):
        own = torch.rand((len(part), context), device="cuda", generator=g)
        score = common[t2r[part]] + 0.12 * own
        score.masked_fill_(position >= visible[part, None], -1.0)
        best = score.topk(min(WIDTH, context), dim=1).indices.sort(dim=1).values
        best = torch.where(best < visible[part, None], best, -1)
        indices[part, : best.shape[1]] = best.to(torch.int32)
    return {
        "q": torch.randn((rows, heads, DIM), device="cuda", generator=g).to(
            dtypes.bf16
        ),
        "k_cache": k,
        "v_cache": v,
        "logical_indices": indices,
        "block_table": table.view(requests, pages).to(torch.int32),
        "token_to_request": t2r.to(torch.int32),
    }


def run_torch(q, k_cache, v_cache, logical_indices, block_table, token_to_request):
    """The reference in fp32."""
    pages, page = k_cache.shape[:2]
    k, v = (x.reshape(pages * page, DIM) for x in (k_cache, v_cache))
    out = torch.zeros(q.shape, dtype=torch.float32, device=q.device)
    for start in range(0, len(q), 64):
        rows = slice(start, start + 64)
        at, request = logical_indices[rows].long(), token_to_request[rows].long()
        ok = (at >= 0) & (at < block_table.shape[1] * page)
        ok &= ((request >= 0) & (request < len(block_table)))[:, None]
        at, request = at.where(ok, 0), request.clamp(0, len(block_table) - 1)
        block = block_table[request[:, None], at // page].long()
        ok &= (block >= 0) & (block < pages)
        slot = (block * page + at % page).where(ok, 0)
        score = q[rows].float() @ k[slot].float().mT.nan_to_num() * SCALE
        weight = score.masked_fill(~ok[:, None], float("-inf")).softmax(-1)
        out[rows] = weight.nan_to_num() @ v[slot].float().masked_fill(~ok[..., None], 0)
    return out


def mismatch(out, ref, msg):
    """Fraction of wrong elements, after each (token, head) row is divided by the
    norm of its reference. An element of such a row is about 1/16. A row without
    entries must be exactly zero."""
    norm = ref.norm(dim=-1, keepdim=True)
    norm = torch.where(norm > 0, norm, 1e-20)
    return checkAllclose(ref / norm, out.float() / norm, rtol=0, atol=2e-3, msg=msg)


@benchmark()
def run_case(requests, tokens, cached, heads):
    case = make_case(requests, tokens, cached, heads)
    ref = run_torch(**case)
    candidates = {
        "mqa": lambda: qsa_sparse_paged_mqa(**case),
        "gqa triton": lambda: qsa_sparse_paged_gqa(**case, backend="triton"),
    }
    gluon_case = {k: v for k, v in case.items() if k != "token_to_request"}
    if qsa_sparse_paged_gqa_gluon_supports(**gluon_case):  # at most 16 heads
        candidates["gqa gluon"] = lambda: qsa_sparse_paged_gqa(**case, backend="gluon")
    entries = int((case["logical_indices"] >= 0).sum())
    flops = 2 * entries * heads * 2 * DIM
    nbytes = entries * (2 * DIM * 2 + 4) + 2 * case["q"].nbytes
    ret = {"gfx": get_gfx_runtime()}
    for name, fn in candidates.items():
        out, us = run_perftest(fn)
        err = mismatch(out, ref, f"{name}: ")
        assert err == 0, f"{name}: {err:.2%} of the elements are wrong"
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err
    return ret


@pytest.mark.parametrize("heads", [16, 32])
@pytest.mark.parametrize("joint", [True, False])
@pytest.mark.parametrize("page", [1, 16, 256])
def test_entries_that_do_not_count(page, joint, heads):
    """Each token has another defect. No valid entry selects a cache row that is
    NaN, so one that leaks into a result shows."""
    g = torch.Generator(device="cuda").manual_seed(page + heads)
    requests, context = 3, 4096
    table_pages = context // page
    k, v = make_cache(requests * table_pages + 5, page, g, joint)
    table = torch.randperm(len(k) - 1, device="cuda", generator=g) + 1
    table = table[: requests * table_pages].view(requests, -1).to(torch.int32)
    table[2, ::3] = -1
    table[2, 1::3] = len(k)
    tokens = 14
    at = torch.rand((tokens, context), device="cuda", generator=g)
    at = at.topk(WIDTH, dim=1).indices.sort(dim=1).values.to(torch.int32)
    t2r = torch.arange(tokens, device="cuda") % 2
    at[1] = -1  # no entries
    t2r[2], t2r[3] = -1, requests  # no request
    at[4, torch.rand(WIDTH, device="cuda", generator=g) < 0.2] = -1
    at[5, :100] = -1  # nothing in the first steps
    at[6, 100:] = -1  # a short context
    at[7, ::5] += context  # behind the last page of the request
    t2r[8] = 2  # pages that are not in the cache
    at[9, :-1] = -1  # only the last entry
    at[10] = at[10].flip(0)
    at[11, 1:] = at[11, :1]  # one position, 2,048 times
    at[12, :33] = torch.iinfo(torch.int32).min
    used = torch.zeros(len(k) * page, dtype=torch.bool, device="cuda")
    for row, request in zip(at.long(), t2r.tolist()):
        if 0 <= request < requests:
            row = row[(row >= 0) & (row < context)]
            block = table[request, row // page].long()
            ok = (block >= 0) & (block < len(k))
            used[(block * page + row % page)[ok]] = True
    for cache in (k, v):
        cache.masked_fill_(~used.view(len(k), page, 1, 1), float("nan"))
    case = {
        "q": torch.randn((tokens, heads, DIM), device="cuda", generator=g).bfloat16(),
        "k_cache": k,
        "v_cache": v,
        "logical_indices": at,
        "block_table": table,
        "token_to_request": t2r,
    }
    out = qsa_sparse_paged_mqa(**case)
    assert not out[1:4].any()
    assert mismatch(out, run_torch(**case), "entries that do not count: ") == 0


@pytest.mark.parametrize("heads", [16, 32])
def test_range_of_scores(heads):
    """The kernel takes its reference score from the first 32 entries. The best
    score can be far above it. Without a first entry it can be far below."""
    case = make_case(1, 12, 4096, heads, seed=1)
    size = torch.tensor([1.0, 8.0, 64.0, 512.0], device="cuda").repeat(3)
    case["q"] = (case["q"].float() * size[:, None, None]).bfloat16()
    k = case["k_cache"].reshape(-1, DIM).float()
    at = case["logical_indices"].long()
    page = case["k_cache"].shape[1]
    slot = case["block_table"][0, at // page].long() * page + at % page
    # By the score of head 0: the best entry last, the best entry first, and the
    # worst entry alone in the last place.
    order = (k[slot] @ case["q"][:, 0, :, None].float())[..., 0].argsort(dim=1)
    order[4:] = order[4:].flip(1)
    at = at.gather(1, order)
    at[8:, :-1] = -1
    case["logical_indices"] = at.to(torch.int32)
    out = qsa_sparse_paged_mqa(**case)
    assert mismatch(out, run_torch(**case), "range of scores: ") == 0


def test_cache_above_4_gib():
    """Rows before and behind the offsets 2^31 and 2^32, with request ids that are
    a valid int32 only after a cast."""
    page, edge = 64, 2**21 // 64  # rows of 1 KiB: 2^31 bytes are 2^21 rows
    cache = torch.empty((2 * edge + 32, page, 1, 2 * DIM), dtype=dtypes.bf16).cuda()
    table = torch.cat([torch.arange(x - 16, x + 16) for x in (edge, 2 * edge)])
    table = table[torch.randperm(64, generator=torch.Generator().manual_seed(0))].cuda()
    g = torch.Generator(device="cuda").manual_seed(0)
    cache[table] = torch.randn((64, page, 1, 2 * DIM), device="cuda", generator=g).to(
        dtypes.bf16
    )
    case = {
        "q": torch.randn((4, 16, DIM), device="cuda", generator=g).bfloat16(),
        "k_cache": cache[..., :DIM],
        "v_cache": cache[..., DIM:],
        "logical_indices": torch.arange(4096, device="cuda")
        .view(2, WIDTH)
        .repeat(2, 1)
        .to(torch.int32),
        "block_table": table[None].to(torch.int32),
        "token_to_request": torch.tensor([0, 0, 2**32, -(2**32)], device="cuda"),
    }
    out = qsa_sparse_paged_mqa(**case)
    assert not out[2:].any()
    assert mismatch(out, run_torch(**case), "cache above 4 GiB: ") == 0


def test_cache_rows_and_views_with_gaps():
    """The same result with an identity table, which makes cache rows of the
    indices, and from views with space between their rows."""
    case = make_case(2, 40, 3000, 16)
    out = qsa_sparse_paged_mqa(**case)
    page, at = case["k_cache"].shape[1], case["logical_indices"]
    block = case["block_table"][
        case["token_to_request"][:, None], at.clamp_min(0) // page
    ]
    rows = qsa_sparse_paged_mqa(
        case["q"],
        case["k_cache"],
        case["v_cache"],
        torch.where(at >= 0, block * page + at % page, -1),
        torch.arange(len(case["k_cache"]), dtype=torch.int32, device="cuda")[None],
        torch.zeros(len(at), dtype=torch.int64, device="cuda"),
        softmax_scale=SCALE,
    )
    assert torch.equal(out, rows)
    for name in ("q", "logical_indices", "block_table"):
        x = case[name]
        case[name] = torch.cat([x, x[:, :4]], dim=1)[:, : x.shape[1]]
    assert torch.equal(out, qsa_sparse_paged_mqa(**case))


def test_no_tokens_and_unsupported_calls():
    case = make_case(1, 4, 100, 16)
    none = {k: x[:0] for k, x in case.items() if k not in ("k_cache", "v_cache")}
    none["block_table"] = case["block_table"]
    out = qsa_sparse_paged_mqa(k_cache=case["k_cache"], v_cache=case["v_cache"], **none)
    assert out.shape == (0, 16, DIM)
    checked = ("q", "k_cache", "v_cache", "logical_indices", "block_table")
    assert qsa_sparse_paged_mqa_supported(*(case[x] for x in checked))
    k = case["k_cache"]
    for change in (
        {"q": case["q"][:, :12]},
        {"q": case["q"].float()},
        {"k_cache": k.float()},
        {"v_cache": k[1:]},
        {"k_cache": k[:, :48], "v_cache": k[:, :48]},  # page size, and gaps
        {"logical_indices": case["logical_indices"][:, 1:]},
        {"logical_indices": case["logical_indices"].long()},
        {"block_table": case["block_table"].long()},
    ):
        bad = {**case, **change}
        assert not qsa_sparse_paged_mqa_supported(*(bad[x] for x in checked))
        with pytest.raises(RuntimeError):
            qsa_sparse_paged_mqa(**bad)
    # The checks of the C++ entry point.
    with pytest.raises(RuntimeError):
        qsa_sparse_paged_mqa(**{**case, "token_to_request": torch.zeros(4).cuda()})
    with pytest.raises(RuntimeError):
        qsa_sparse_paged_mqa(**case, softmax_scale=-SCALE)


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "qsa_sparse_paged_mqa unsupported on %s; skipping", get_gfx_runtime()
        )
        return
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="qsa_sparse_paged_mqa against torch, and its time",
    )
    parser.add_argument(
        "-s",
        "--shapes",
        type=dtypes.str2tuple,
        nargs="*",
        default=[
            (1, 16384, 0),
            (1, 16384, 98304),
            (1, 4096, 8192),
            (1, 1024, 8192),
            (4, 4096, 0),
            (16, 1024, 0),
            (1, 256, 8192),
            (256, 1, 8192),
        ],
        help="requests, new tokens of each and cached tokens of each",
    )
    parser.add_argument("--heads", type=int, nargs="*", default=[16, 32])
    args = parser.parse_args()

    rows = [
        run_case(*shape, heads)
        for heads, shape in itertools.product(args.heads, args.shapes)
    ]
    aiter.logger.info(
        "qsa_sparse_paged_mqa summary (markdown):\n%s",
        pd.DataFrame(rows).to_markdown(index=False),
    )
    for page, joint, heads in itertools.product((1, 16, 256), (True, False), (16, 32)):
        test_entries_that_do_not_count(page, joint, heads)
    for heads in (16, 32):
        test_range_of_scores(heads)
    test_cache_above_4_gib()
    test_cache_rows_and_views_with_gaps()
    test_no_tokens_and_unsupported_calls()


if __name__ == "__main__":
    main()
