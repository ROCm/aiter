# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL QSA paged MQA logits (prefill indexer scorer) vs a torch reference.

Per query row ``t`` of request ``r`` and compressed group ``c``::

    logits[t, c] = sum_h ReLU(<q[t, h, :], K_r[c, :]>) / divisor

where ``K_r`` is request ``r``'s compressed key cache gathered through its page
table (16 compressed rows per page). Row ``t`` sees groups
``[0, min((pos_t + 1) // 4, ctx_r // 4))``; only that window is checked, as
top-k reads nothing past it. ``visible_groups`` must match exactly and
``row_starts`` must be zeroed.

Cases cover prefill-sized inputs (the kernel serves > 256 query rows): a fresh
prefill, chunked prefill against a long cached context, unaligned multi-request
batches with padded rows, a column count that is not a tile multiple, and int64
metadata.
Public-dispatch cases additionally compare real FlyDSL/Triton execution on
257 rows, including unsupported geometries and a strided page-table view.

Usage:
    python op_tests/test_flydsl_qsa_paged_mqa_logits.py
    python op_tests/test_flydsl_qsa_paged_mqa_logits.py -c chunked_8192
    python op_tests/test_flydsl_qsa_paged_mqa_logits.py -c --dispatch-case supported strided_page_table
"""

import argparse
from unittest.mock import patch

import pandas as pd
import torch

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops import qsa as qsa_ops
from aiter.ops.flydsl.kernels.mqa_logits.qsa_flydsl_layout import (
    COMPRESS_RATIO,
    HDIMS,
    PAGE_SIZE,
    Q_HEADS,
    qsa_paged_mqa_logits_flydsl,
)
from aiter.test_common import benchmark, checkAllclose, run_perftest

torch.set_default_device("cuda")

SUPPORTED_GFX = ["gfx942", "gfx950"]

# name -> (requests as (cached_tokens, new_tokens), padded rows, extra columns,
#          int64 metadata). Padded rows carry request id -1 and must see nothing.
CASES = {
    "fresh_1040": ([(0, 1040)], 0, 0, False),
    "chunked_1040": ([(32256 - 1040, 1040)], 0, 0, False),
    "chunked_8192": ([(32256 - 8192, 8192)], 0, 0, False),
    "multi_req_unaligned": (
        [(0, 300), (517, 129), (4093, 1001), (0, 63), (12345, 700)],
        37,
        5,
        False,
    ),
    "multi_req_4x2048": ([(0, 2048)] * 4, 0, 0, False),
    "int64_metadata": ([(1000, 777), (0, 513)], 0, 0, True),
}

# heads, head dimension, compression ratio, strided page table, expected backend.
DISPATCH_CASES = {
    "supported": (4, 128, 4, False, "flydsl"),
    "strided_page_table": (4, 128, 4, True, "triton"),
    "8_heads": (8, 128, 4, False, "triton"),
    "dim_64": (4, 64, 4, False, "triton"),
    "ratio_2": (4, 128, 2, False, "triton"),
}


def make_inputs(reqs, padded_rows, extra_columns, int64_meta, seed):
    torch.manual_seed(seed)
    ctx = [c + n for c, n in reqs]
    pages_per_req = [-(-(c // COMPRESS_RATIO) // PAGE_SIZE) for c in ctx]
    # One spare logical page per request, left unmapped (-1).
    width = max(pages_per_req) + 1
    total_pages = sum(pages_per_req) + 3
    perm = torch.randperm(total_pages, device="cpu").to(dtypes.i32)
    page_table = torch.full((len(reqs), width), -1, dtype=dtypes.i32, device="cpu")
    o = 0
    for r, n in enumerate(pages_per_req):
        page_table[r, :n] = perm[o : o + n]
        o += n

    # Row t sees the complete groups up to its own position (pos < ctx).
    t2r, pos, visible = [], [], []
    for r, (c, n) in enumerate(reqs):
        t2r += [r] * n
        pos += list(range(c, c + n))
        visible += [(p + 1) // COMPRESS_RATIO for p in range(c, c + n)]
    t2r += [-1] * padded_rows
    pos += [0] * padded_rows
    visible += [0] * padded_rows
    rows = len(t2r)

    meta = dtypes.i64 if int64_meta else dtypes.i32
    q = torch.randn(rows, Q_HEADS, HDIMS, dtype=dtypes.bf16)
    k = torch.randn(total_pages, PAGE_SIZE, 1, HDIMS, dtype=dtypes.bf16)
    page_table = page_table.to("cuda", meta)
    token_to_request = torch.tensor(t2r, dtype=meta)
    query_positions = torch.tensor(pos, dtype=meta)
    context_lens = torch.tensor(ctx, dtype=meta)

    visible = torch.tensor(visible, dtype=dtypes.i32)
    columns = int(visible.max().item()) + extra_columns
    assert columns <= width * PAGE_SIZE
    return (
        q,
        k,
        page_table,
        token_to_request,
        query_positions,
        context_lens,
        visible,
        columns,
    )


def run_torch(q, k, page_table, token_to_request, columns, divisor):
    out = torch.zeros(q.shape[0], columns, dtype=dtypes.fp32)
    for r in range(page_table.shape[0]):
        rows = (token_to_request == r).nonzero().squeeze(1)
        if rows.numel() == 0:
            continue
        pages = page_table[r].long().clamp(min=0)
        kr = k[pages, :, 0, :].reshape(-1, q.shape[2])[:columns].float()
        qr = q[rows].float()
        acc = torch.zeros(rows.numel(), columns, dtype=dtypes.fp32)
        for h in range(q.shape[1]):
            acc += (qr[:, h, :] @ kr.T).relu()
        out[rows] = acc / divisor
    return out


@benchmark()
def test_qsa_paged_mqa_logits(case):
    reqs, padded_rows, extra_columns, int64_meta = CASES[case]
    seed = list(CASES).index(case)
    (
        q,
        k,
        page_table,
        token_to_request,
        query_positions,
        context_lens,
        ref_visible,
        columns,
    ) = make_inputs(reqs, padded_rows, extra_columns, int64_meta, seed)
    divisor = HDIMS**0.5
    rows = q.shape[0]

    logits = torch.empty(rows, columns, dtype=dtypes.fp32)
    visible = torch.full((rows,), -7, dtype=dtypes.i32)
    row_starts = torch.full((rows,), -7, dtype=dtypes.i32)

    def launch():
        qsa_paged_mqa_logits_flydsl(
            q,
            k,
            page_table,
            token_to_request,
            query_positions,
            context_lens,
            COMPRESS_RATIO,
            divisor,
            logits,
            visible,
            row_starts,
        )
        return logits

    _, us = run_perftest(launch)

    assert torch.equal(visible, ref_visible), f"{case}: visible_groups mismatch"
    assert bool((row_starts == 0).all()), f"{case}: row_starts not zeroed"

    ref = run_torch(q, k, page_table, token_to_request, columns, divisor)
    mask = torch.arange(columns)[None, :] < ref_visible[:, None]
    err = checkAllclose(
        ref, logits, rtol=1e-3, atol=1e-3, mask=mask, msg=f"{case}: logits"
    )
    assert err == 0, f"{case}: logits mismatch ratio {err}"

    live = int(ref_visible.sum().item())
    return {
        "gfx": get_gfx_runtime(),
        "rows": rows,
        "columns": columns,
        "flydsl us": us,
        # Useful work only: the causal window each row actually scores.
        "TFLOPS": 2 * Q_HEADS * HDIMS * live / us / 1e6,
        "err": err,
    }


@benchmark()
def test_public_scorer_dispatch(case):
    """Real 257-row public calls, including the consumer-visible stride policy.

    Route observation wraps the real backends; no output is fabricated. Timing
    runs without instrumentation and both candidates are checked against torch.
    """
    heads, dim, ratio, strided_table, expected_backend = DISPATCH_CASES[case]
    torch.manual_seed(42)
    rows, context, page = 257, 385, 16
    width = -(-(context // ratio) // page) + 1
    q = torch.randn(rows, heads, dim, dtype=dtypes.bf16)
    k = torch.randn(width, page, 1, dim, dtype=dtypes.bf16)
    page_table = torch.arange(width, dtype=dtypes.i32)[None, :]
    if strided_table:
        backing = torch.full((1, 2 * width), -1, dtype=dtypes.i32)
        backing[:, ::2] = page_table
        page_table = backing[:, ::2]
        assert page_table.stride(1) == 2
    token_to_request = torch.zeros(rows, dtype=dtypes.i32)
    query_positions = torch.arange(context - rows, context, dtype=dtypes.i32)
    context_lens = torch.tensor([context], dtype=dtypes.i32)
    ref_visible = (query_positions + 1) // ratio
    columns = int(ref_visible.max().item()) + 3
    # Deliberately not sqrt(dim): cover the caller's custom divisor contract.
    divisor = 7.0
    row_starts = torch.full((rows,), -7, dtype=dtypes.i32)

    assert qsa_ops.qsa_paged_mqa_logits_supports_flydsl(q, k, page_table, ratio) == (
        expected_backend == "flydsl"
    )

    def launch(allow_flydsl):
        return qsa_ops.qsa_paged_mqa_logits(
            q,
            k,
            page_table,
            token_to_request,
            query_positions,
            context_lens,
            compress_ratio=ratio,
            score_divisor=divisor,
            max_columns=columns,
            row_starts=row_starts,
            allow_flydsl=allow_flydsl,
        )

    with (
        patch.object(
            qsa_ops,
            "qsa_paged_mqa_logits_flydsl",
            wraps=qsa_ops.qsa_paged_mqa_logits_flydsl,
        ) as flydsl,
        patch.object(
            qsa_ops,
            "_triton_qsa_paged_mqa_logits",
            wraps=qsa_ops._triton_qsa_paged_mqa_logits,
        ) as triton,
    ):
        launch(True)
        assert flydsl.call_count == int(expected_backend == "flydsl")
        assert triton.call_count == int(expected_backend == "triton")

    ref = run_torch(q, k, page_table, token_to_request, columns, divisor)
    mask = torch.arange(columns)[None, :] < ref_visible[:, None]
    live = int(ref_visible.sum().item())
    flops = 2 * heads * dim * live
    nbytes = (q.numel() + k.numel()) * q.element_size() + rows * columns * 4
    ret = {"gfx": get_gfx_runtime(), "rows": rows, "columns": columns}
    candidates = {
        "native": lambda: launch(False),
        "dispatch": lambda: launch(True),
    }
    if expected_backend == "flydsl":
        bound = qsa_ops.bind_qsa_paged_mqa_logits_flydsl(q[::2], k, ratio)
        assert not bound.supports(q[::2], page_table)
        assert bound.supports(q, page_table)
        bound_logits = torch.empty(rows, columns, dtype=dtypes.fp32)
        bound_visible = torch.empty(rows, dtype=dtypes.i32)

        def launch_bound():
            assert bound(
                q,
                page_table,
                token_to_request,
                query_positions,
                context_lens,
                divisor,
                bound_logits,
                bound_visible,
                row_starts,
            )
            return bound_logits, bound_visible

        with patch.object(
            qsa_ops,
            "_flydsl_geometry_problem",
            side_effect=AssertionError("bound launch repeated static capability"),
        ):
            launch_bound()
        candidates["bound"] = launch_bound
    native_logits = None
    for name, candidate in candidates.items():
        row_starts.fill_(-7)
        (logits, visible), us = run_perftest(candidate)
        assert logits.shape == (rows, columns) and logits.dtype == dtypes.fp32
        assert torch.equal(visible, ref_visible), f"{case}/{name}: visibility"
        assert bool((row_starts == 0).all()), f"{case}/{name}: row_starts"
        err = checkAllclose(
            ref, logits, rtol=1e-3, atol=1e-3, mask=mask, msg=f"{case}/{name}"
        )
        assert err == 0, f"{case}/{name}: logits mismatch ratio {err}"
        if name == "native":
            native_logits = logits
        else:
            backend_err = checkAllclose(
                native_logits,
                logits,
                rtol=1e-3,
                atol=1e-3,
                mask=mask,
                msg=f"{case}: dispatch vs native",
            )
            assert backend_err == 0, f"{case}: dispatch differs from native"
            ret["dispatch vs native max abs"] = float(
                (logits[mask] - native_logits[mask]).abs().max().item()
            )
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err
    return ret


def test_public_empty_columns():
    """Both allocating paths initialize empty-capacity metadata without scoring."""
    rows = 257
    q = torch.empty(rows, 4, 128, dtype=dtypes.bf16)
    cache = torch.empty(8, 16, 1, 128, dtype=dtypes.bf16)
    table = torch.empty(1, 0, dtype=dtypes.i32)
    requests = torch.zeros(rows, dtype=dtypes.i32)
    positions = torch.arange(rows, dtype=dtypes.i32)
    contexts = torch.tensor([rows], dtype=dtypes.i32)
    starts = torch.empty(rows, dtype=dtypes.i32)
    for allow_flydsl in (False, True):
        starts.fill_(-7)
        logits, visible = qsa_ops.qsa_paged_mqa_logits(
            q,
            cache,
            table,
            requests,
            positions,
            contexts,
            row_starts=starts,
            allow_flydsl=allow_flydsl,
        )
        assert logits.shape == (rows, 0)
        torch.testing.assert_close(visible, torch.zeros_like(visible), rtol=0, atol=0)
        torch.testing.assert_close(starts, torch.zeros_like(starts), rtol=0, atol=0)


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "qsa_paged_mqa_logits_flydsl unsupported on %s; skipping", get_gfx_runtime()
        )
        return

    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="config input of test",
    )
    parser.add_argument(
        "-c",
        "--case",
        type=str,
        nargs="*",
        choices=list(CASES),
        default=list(CASES),
        help="input cases to run",
    )
    parser.add_argument(
        "--dispatch-case",
        type=str,
        nargs="*",
        choices=list(DISPATCH_CASES),
        default=list(DISPATCH_CASES),
        help="257-row public-dispatch layouts to compare with native Triton",
    )
    args = parser.parse_args()
    test_public_empty_columns()

    df = pd.DataFrame([test_qsa_paged_mqa_logits(case) for case in args.case])
    aiter.logger.info(
        "qsa_paged_mqa_logits_flydsl summary (markdown):\n%s",
        df.to_markdown(index=False),
    )
    dispatch_df = pd.DataFrame(
        [test_public_scorer_dispatch(case) for case in args.dispatch_case]
    )
    aiter.logger.info(
        "qsa public dispatch summary (markdown):\n%s",
        dispatch_df.to_markdown(index=False),
    )


if __name__ == "__main__":
    main()
