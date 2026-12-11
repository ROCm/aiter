# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""markov_argmax_chain against a float64 torch reference.

Every step is checked on the kernel's own previous id, so one near-tie cannot
cascade: the W1 row must be the gathered row bit for bit, and the chosen id
must reach the exact maximum of the biased logits within the fp32
accumulation bound, and be torch.argmax wherever the top two are further
apart than that. Also covered: K changing between launches on one workspace
(including a full wrap of the 14-bit launch tag), int32 and int64 ids, strided
ids / logits / output rows, a smaller grid, and NaN and -inf steps.
Last, the op is timed against the same chain as K unfused torch steps with an
fp32 bias, checked against the same reference first.
"""

import argparse
import sys

import pandas as pd
import torch

from aiter import logger
from aiter.ops.markov_argmax_chain import (
    markov_argmax_chain,
    markov_argmax_chain_supported,
    markov_argmax_chain_workspace,
)
from aiter.test_common import benchmark, run_perftest

DEV = "cuda"
TAG_PERIOD = 1 << 14  # launch tags the slots tell apart


def make_inputs(V, R, K, seed, id_dtype=torch.int32):
    g = torch.Generator(device=DEV).manual_seed(seed)
    scale = R**-0.25  # the bias about as wide as the base logits
    w1 = (torch.randn(V, R, generator=g, device=DEV) * scale).bfloat16()
    w2 = (torch.randn(V, R, generator=g, device=DEV) * scale).bfloat16()
    base = torch.randn(K, V, generator=g, device=DEV).bfloat16()
    ids = torch.zeros(K + 1, dtype=id_dtype, device=DEV)
    ids[0] = int(torch.randint(0, V, (1,), generator=g, device=DEV))
    return base, ids, w1, w2


def check_chain(base, ids, w1, w2, rows, what):
    """Return the number of near-tie steps; raise on a wrong one."""
    K, V = base.shape
    R = w1.shape[1]
    w2d = w2.double()
    ids_h = ids.long().tolist()
    near = 0
    for k in range(K):
        x, y = ids_h[k], ids_h[k + 1]
        assert 0 <= y < V, f"{what} step {k}: id {y} out of range"
        assert torch.equal(rows[k], w1[x]), f"{what} step {k}: rows_out != W1[x_k]"
        row = w1[x].double()
        b = base[k].double()
        exact = b + w2d @ row
        exact = torch.where(torch.isnan(exact), -torch.inf, exact)  # NaN never wins
        if bool(torch.isneginf(exact).all()) and bool(torch.isnan(b).all()):
            assert y == 0, f"{what} step {k}: an all-NaN step answered {y}, not 0"
            continue
        # fp32 sum of R exact bf16 products, then + base: |fp32 - exact| <= tol
        mag = (b.abs().nan_to_num(0, 0, 0) + w2d.abs() @ row.abs()).max().item()
        tol = (R + 2) * 2.0**-24 * mag
        top2 = torch.topk(exact, 2).values.tolist()
        best = top2[0]
        assert (
            exact[y].item() >= best - 2 * tol
        ), f"{what} step {k}: id {y} logit {exact[y].item()} vs max {best} (tol {tol})"
        if top2[0] - top2[1] > 2 * tol:
            want = int(torch.argmax(exact))
            assert y == want, f"{what} step {k}: id {y}, torch.argmax {want}"
        else:
            near += 1
    return near


def run(base, ids, w1, w2, ws, rows=None):
    rows = markov_argmax_chain(base, ids, w1, w2, ws, rows)
    torch.cuda.synchronize()
    return rows


def test_shapes(cus):
    # (V, R, K, id dtype): a 200K vocabulary at rank 256, 129280 / 152064 ids,
    # a 32000-id vocabulary at rank 128, one 16-id tile, and the most ids 256
    # workgroups hold at either rank.
    shapes = [
        (200064, 256, 7, torch.int32),
        (129280, 256, 4, torch.int64),
        (152064, 128, 3, torch.int32),
        (32000, 128, 8, torch.int64),
        (16, 256, 2, torch.int32),
        (16 * (54 * cus - 1), 256, 8, torch.int32),
        (min(16 * (64 * cus - 1), (1 << 18) - 16), 128, 5, torch.int64),
    ]
    near = 0
    for i, (V, R, K, id_dtype) in enumerate(shapes):
        assert markov_argmax_chain_supported(V, R, K, id_dtype=id_dtype), (V, R, K)
        base, ids, w1, w2 = make_inputs(V, R, K, 100 + i, id_dtype)
        ws = markov_argmax_chain_workspace(K)
        rows = run(base, ids, w1, w2, ws)
        near += check_chain(base, ids, w1, w2, rows, f"V={V} R={R} K={K}")
        assert ws.err.item() == 0
    print(f"shapes: {len(shapes)} passed ({near} near-tie steps)")


def test_strided_and_small_grid():
    V, R, K = 16 * 347, 256, 6  # 347 tiles: a ragged split over 7 and 64 workgroups
    base, ids, w1, w2 = make_inputs(V, R, K, 7, torch.int64)
    wide = torch.full((K, V + 48), float("nan"), dtype=torch.bfloat16, device=DEV)
    wide[:, :V] = base
    ids2 = torch.zeros(K + 1, 2, dtype=torch.int64, device=DEV)
    ids2[0, 0] = ids[0]
    rows_buf = torch.zeros(K, R + 64, dtype=torch.bfloat16, device=DEV)
    for ncta in (7, 64):
        assert markov_argmax_chain_supported(V, R, K, num_workgroups=ncta)
        ws = markov_argmax_chain_workspace(K, num_workgroups=ncta)
        run(wide[:, :V], ids2[:, 0], w1, w2, ws, rows_buf[:, :R])
        check_chain(base, ids2[:, 0], w1, w2, rows_buf[:, :R], f"grid {ncta}")
    print("strided operands, grids of 7 and 64 workgroups: passed")


def test_nan_and_inf_steps():
    V, R, K = 129280, 256, 4
    base, ids, w1, w2 = make_inputs(V, R, K, 11)
    base[0, 1000:2000] = float("nan")  # some NaN: never chosen
    base[0, 5] = 1e4  # ... and an obvious winner beside them
    base[1] = float("nan")  # no non-NaN logit: id 0
    base[2] = float("-inf")
    base[2, V - 1] = 0  # the one finite logit, in the last tile
    ws = markov_argmax_chain_workspace(K)
    rows = run(base, ids, w1, w2, ws)
    check_chain(base, ids, w1, w2, rows, "NaN/-inf")
    assert ids[1:4].tolist() == [5, 0, V - 1], ids.tolist()
    print("NaN / -inf steps: passed")


def test_steps_change_between_launches():
    """One workspace, K changing launch to launch, then a full wrap of the
    launch tag with the rows past K left alone for 2**14 - 1 launches: a slot
    of an old launch must never pass for one of the current launch."""
    V, R = 32000, 128
    ws = markov_argmax_chain_workspace(8)
    for i, K in enumerate((7, 3, 8, 1, 5, 8, 2)):
        base, ids, w1, w2 = make_inputs(V, R, K, 200 + i)
        rows = run(base, ids, w1, w2, ws)
        check_chain(base, ids, w1, w2, rows, f"K={K} (launch {i})")
    # The 8-step launch leaves every row of the workspace holding large maxima
    # (a stale one would win every step's reduction). Then K = 1 until the
    # next launch's tag equals that launch's.
    base, ids, w1, w2 = make_inputs(V, R, 8, 300)
    base[:, ::97] += 1000
    run(base, ids, w1, w2, ws)
    b1, i1, _, _ = make_inputs(V, R, 1, 301)
    for _ in range(TAG_PERIOD - 1):
        markov_argmax_chain(b1, i1, w1, w2, ws)
    base, ids, w1, w2 = make_inputs(V, R, 8, 302)
    rows = run(base, ids, w1, w2, ws)
    check_chain(base, ids, w1, w2, rows, "after a tag wrap")
    assert ws.err.item() == 0
    print("K changing between launches, tag wrap: passed")


def _mm_has_out_dtype():
    """Whether torch.mm here returns fp32 from bf16 operands (out_dtype)."""
    a = torch.ones(1, 32, dtype=torch.bfloat16, device=DEV)
    try:
        return torch.mm(a, a.T, out_dtype=torch.float32).dtype == torch.float32
    except (TypeError, RuntimeError, NotImplementedError):
        return False


def run_torch_chain(base, ids, w1, w2, fp32_out_mm=True):
    """The chain as K unfused torch steps, each reading all of W2: the
    baseline the op is timed against (check_chain is the reference).

    The bias stays fp32 as in the kernel: rounding ``row @ w2.T`` to bf16
    before the fp32 add can pick another id. With ``fp32_out_mm`` the bf16
    products accumulate into an fp32 result (torch.mm ``out_dtype``); without
    it the step upcasts W2 to fp32 first.
    """
    for k in range(base.shape[0]):
        row = w1.index_select(0, ids[k : k + 1])  # W1[x_k], no host sync
        if fp32_out_mm:
            bias = torch.mm(row, w2.T, out_dtype=torch.float32)
        else:
            bias = row.float() @ w2.float().T
        ids[k + 1 : k + 2] = torch.argmax(base[k].float() + bias[0], dim=-1)
    return ids


@benchmark()
def test_perf(V, R, K, fp32_out_mm):
    assert markov_argmax_chain_supported(V, R, K), (V, R, K)
    base, ids, w1, w2 = make_inputs(V, R, K, 500)
    ws = markov_argmax_chain_workspace(K)
    # The baseline must compute the same chain before it is timed.
    ids_t = run_torch_chain(base, ids.clone(), w1, w2, fp32_out_mm)
    torch.cuda.synchronize()
    check_chain(base, ids_t, w1, w2, w1[ids_t[:-1].long()], f"torch chain V={V}")
    _, us = run_perftest(markov_argmax_chain, base, ids, w1, w2, ws)
    _, torch_us = run_perftest(run_torch_chain, base, ids.clone(), w1, w2, fp32_out_mm)
    return {
        "markov_argmax_chain us": us,
        "torch K steps us": torch_us,
        "torch bias": "mm out_dtype=fp32" if fp32_out_mm else "fp32 W2",
    }


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    if (
        torch.version.hip is None
        or not torch.cuda.is_available()
        or not markov_argmax_chain_supported(32000, 128, 1)
    ):
        print("markov_argmax_chain: gfx1250 only, skipped")
        return 0
    cus = torch.cuda.get_device_properties(DEV).multi_processor_count
    test_shapes(cus)
    test_strided_and_small_grid()
    test_nan_and_inf_steps()
    test_steps_change_between_launches()
    print("markov_argmax_chain: all passed")
    # One request of a 200K vocabulary at rank 256 (the PR's shape), and rank 128.
    fp32_out_mm = _mm_has_out_dtype()
    perf = [test_perf(V, R, 7, fp32_out_mm) for V, R in ((200064, 256), (152064, 128))]
    logger.info(
        "markov_argmax_chain timing:\n%s", pd.DataFrame(perf).to_markdown(index=False)
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
