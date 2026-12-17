# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import argparse
import itertools

import pandas as pd
import torch

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.moe_op import topk_softmax
from aiter.test_common import (
    benchmark,
    checkAllclose,
    run_perftest,
)

torch.set_default_device("cuda")

SUPPORTED_GFX = ["gfx942", "gfx950"]


def run_torch(gating_output, topk, need_renorm):
    """Reference: full fp32 softmax, then top-k."""
    probs = torch.nn.functional.softmax(gating_output.float(), dim=-1)
    topk_weights, topk_ids = probs.topk(k=topk, dim=-1, largest=True, sorted=True)
    if need_renorm:
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    return probs, topk_weights, topk_ids.to(torch.int32)


def run_topk_softmax(gating_output, topk, need_renorm):
    num_tokens = gating_output.shape[0]
    topk_weights = torch.empty(num_tokens, topk, dtype=dtypes.fp32)
    topk_indices = torch.empty(num_tokens, topk, dtype=dtypes.i32)
    token_expert_indices = torch.empty(num_tokens, topk, dtype=dtypes.i32)
    topk_softmax(
        topk_weights,
        topk_indices,
        token_expert_indices,
        gating_output,
        need_renorm,
    )
    return topk_weights, topk_indices


def _nbytes(gating_output, topk):
    # logits in; weights, ids and token-expert ids out (4 bytes each)
    return (
        gating_output.numel() * gating_output.element_size()
        + 3 * 4 * gating_output.shape[0] * topk
    )


@benchmark()
def test_topk_softmax(num_tokens, num_experts, topk, need_renorm, dtype):
    torch.manual_seed(42)
    gating_output = torch.randn(num_tokens, num_experts, dtype=dtypes.fp32).to(dtype)
    probs, weights_ref, _ = run_torch(gating_output, topk, need_renorm)

    candidates = {"hip": lambda: run_topk_softmax(gating_output, topk, need_renorm)}
    tol = 1e-4 if dtype == dtypes.fp32 else 2e-3
    ret = {"gfx": get_gfx_runtime()}
    for name, fn in candidates.items():
        (weights, ids), us = run_perftest(fn)
        err = checkAllclose(
            weights_ref,
            weights,
            rtol=tol,
            atol=tol,
            msg=f"{name}: topk_softmax weights",
        )
        assert err == 0, f"{name}: {err:.2%} of weights outside rtol/atol"
        # The selected experts' probabilities must be the top-k ones; comparing
        # values rather than ids keeps a tie between equal logits legal.
        picked = probs.gather(1, ids.long()).sort(dim=-1, descending=True).values
        best = probs.topk(k=topk, dim=-1).values
        id_err = checkAllclose(
            best, picked, rtol=0, atol=0, msg=f"{name}: topk_softmax ids"
        )
        assert id_err == 0, f"{name}: {id_err:.2%} of rows picked a non-top-k expert"
        ret[f"{name} us"] = us
        ret[f"{name} TB/s"] = _nbytes(gating_output, topk) / us / 1e6
        ret[f"{name} err"] = err
    return ret


def _boundary_rows(num_experts, topk):
    """Rows with fewer valid experts than topk, and finite rows at the bottom
    of the fp32 range. Returns the logits and, per row, what it must route to.

    0: all NaN, 1: all -inf -- no valid expert: weight 0 on topk distinct ids.
    2: NaN with topk - 1 valid experts, 3: -inf with one valid expert -- only
       those carry weight, which sums to 1 (renormalized or not).
    4: all -FLT_MAX -- a constant finite row: uniform weights.
    5, 6: one -FLT_MAX expert among -inf / NaN ones -- it takes weight 1.
    """
    fmin = torch.finfo(dtypes.fp32).min
    torch.manual_seed(42)
    g = torch.randn(7, num_experts, dtype=dtypes.fp32)
    g[0] = float("nan")
    g[1] = float("-inf")
    valid = list(range(5, 5 + topk - 1))
    g[2] = float("nan")
    g[2, valid] = torch.arange(topk - 1, dtype=dtypes.fp32) + 1.0
    g[3] = float("-inf")
    g[3, 3] = 0.0
    g[4] = fmin
    g[5] = float("-inf")
    g[6] = float("nan")
    g[5:, 3] = fmin
    weighted = {0: set(), 1: set(), 2: set(valid), 3: {3}, 5: {3}, 6: {3}}
    return g, weighted


def _boundary_failures(weights, ids, num_experts, topk, need_renorm, weighted):
    fails = []
    if not weights.isfinite().all():
        fails.append(f"non-finite weights {weights}")
    for row in range(weights.shape[0]):
        row_ids = ids[row].tolist()
        if len(set(row_ids)) != topk:
            fails.append(f"row {row}: repeated ids {row_ids}")
        if not all(0 <= i < num_experts for i in row_ids):
            fails.append(f"row {row}: ids out of range {row_ids}")
    for row, experts in weighted.items():
        held = {i for i, w in zip(ids[row].tolist(), weights[row].tolist()) if w != 0}
        if held != experts:
            fails.append(
                f"row {row}: weight on {sorted(held)}, expected {sorted(experts)}"
            )
        total = weights[row].sum().item()
        if experts and abs(total - 1.0) > 1e-5:
            fails.append(f"row {row}: weights sum to {total}")
    uniform = 1.0 / (topk if need_renorm else num_experts)
    if not torch.allclose(
        weights[4], torch.full((topk,), uniform), rtol=1e-5, atol=1e-6
    ):
        fails.append(f"row 4 (all -FLT_MAX): {weights[4].tolist()}, expected {uniform}")
    return fails


@benchmark()
def test_topk_softmax_boundary_rows(num_experts, topk, need_renorm):
    """A row short of valid experts still gets topk distinct ids: the fused MoE
    kernels queue every (token, expert) pair, weight 0 or not. A row with none
    routes nowhere, as in topk_gating. -FLT_MAX is a finite logit, not an
    invalid one. Fails on the kernels before AITER#8385 (repeated ids, 1/E or
    NaN weights) and on its first marker (-FLT_MAX rows dropped)."""
    gating_output, weighted = _boundary_rows(num_experts, topk)
    candidates = {"hip": lambda: run_topk_softmax(gating_output, topk, need_renorm)}
    n_checks = 3 * gating_output.shape[0] + 2 * len(weighted) + 1
    ret = {"gfx": get_gfx_runtime()}
    for name, fn in candidates.items():
        (weights, ids), us = run_perftest(fn)
        fails = _boundary_failures(
            weights, ids, num_experts, topk, need_renorm, weighted
        )
        assert not fails, f"{name}: " + "; ".join(fails)
        ret[f"{name} us"] = us
        ret[f"{name} TB/s"] = _nbytes(gating_output, topk) / us / 1e6
        ret[f"{name} err"] = len(fails) / n_checks
    return ret


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "topk_softmax test unsupported on %s; skipping", get_gfx_runtime()
        )
        return

    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="config input of test",
    )
    parser.add_argument(
        "-d",
        "--dtype",
        type=dtypes.str2Dtype,
        nargs="*",
        default=[dtypes.fp32, dtypes.bf16],
        help="Logit dtypes (default: fp32 bf16)",
    )
    parser.add_argument(
        "-t",
        "--num-tokens",
        type=int,
        nargs="*",
        default=[1, 32, 512, 4096],
        help="Token counts (default: 1 32 512 4096)",
    )
    parser.add_argument(
        "-e",
        "--num-experts",
        type=int,
        nargs="*",
        default=[8, 64, 128, 160, 256, 512],
        help="Expert counts; 160 takes the moeSoftmax + moeTopK fallback, the "
        "others the fused kernel (default: 8 64 128 160 256 512)",
    )
    parser.add_argument(
        "-k",
        "--topk",
        type=int,
        nargs="*",
        default=[1, 2, 8],
        help="topk values (default: 1 2 8)",
    )
    args = parser.parse_args()

    df = []
    for dtype, num_experts, num_tokens, topk, need_renorm in itertools.product(
        args.dtype, args.num_experts, args.num_tokens, args.topk, [True, False]
    ):
        if topk <= num_experts:
            df.append(
                test_topk_softmax(num_tokens, num_experts, topk, need_renorm, dtype)
            )
    df = pd.DataFrame(df)
    aiter.logger.info(
        "topk_softmax summary (markdown):\n%s", df.to_markdown(index=False)
    )

    df = []
    for num_experts, topk, need_renorm in itertools.product(
        args.num_experts, args.topk, [True, False]
    ):
        # Row 2 places topk - 1 valid experts from id 5 on.
        if 5 + topk - 1 <= num_experts:
            df.append(test_topk_softmax_boundary_rows(num_experts, topk, need_renorm))
    df = pd.DataFrame(df)
    aiter.logger.info(
        "topk_softmax boundary rows summary (markdown):\n%s",
        df.to_markdown(index=False),
    )


if __name__ == "__main__":
    main()
