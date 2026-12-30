# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""
Test topk_gating (topk_sigmoid / topk_softplus / topk_softmax) operations with
various configurations.

Usage:
  python test_moe_topk_gating.py --num-experts 64,128 --topk 2,4,8 --dtype fp16
  python test_moe_topk_gating.py --section softmax --topk 8
  python test_moe_topk_gating.py --section sigmoid,softmax --num-tokens 64,1024
  python test_moe_topk_gating.py --section ties,eplb
  python test_moe_topk_gating.py --section m31-router --num-tokens 8,16,24,40,48,58,64,89,99,120
  python test_moe_topk_gating.py --section rounded-grouped --num-tokens 1,2048,12288
  python test_moe_topk_gating.py --section biased-sigmoid --num-experts 896 \
      --num-tokens 1,8,32,128 --topk 16 --dtype bf16
"""

import argparse
import itertools
import math
import os
import signal
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import pandas as pd
import torch

import aiter
from aiter.jit.utils.chip_info import get_gfx, get_gfx_runtime
from aiter.ops.topk import (
    biased_grouped_topk,
    biased_grouped_topk_hip,
    biased_grouped_topk_torch,
    grouped_topk,
    topk_gating_fwd,
)
from aiter.ops.triton.moe.moe_routing.topk_gating import exact_sigmoid_biased_topk
from aiter.test_common import (
    benchmark,
    checkAllclose,
    run_perftest,
)
from aiter.utility.dtypes import str2Dtype, str2tuple

torch.set_default_device("cuda")

# NOTE on correctness metrics by score function:
# - sigmoid uses element-wise comparison (score_err/idx_err) because both
#   torch and the fused kernel return sorted top-K.
# - softplus/softmax use set-based ID matching (err/max_weight_err) because
#   torch references intentionally use `topk(..., sorted=False)` to mirror
#   routing behavior where top-K order is not semantically required.
#
# Tie-aware selection: the fused kernel scores experts with hardware-approximate
# math (exp2f/log2f, ~1e-6 ULP), while the torch reference uses exact libm. When
# two experts straddle the top-K cutoff with biased selection scores closer than
# this noise, which one wins is a genuine tie and the choice is semantically
# irrelevant (the swapped experts carry near-identical weights). We must NOT flag
# such boundary ties as errors, otherwise tiny token counts (e.g. 64) make a
# single harmless flip exceed the 1% threshold. `_count_routing_mismatches`
# excuses a token iff every kernel-only expert sits within `tol` below the cutoff
# and every reference-only expert sits within `tol` above it.

_TIE_TOL = 1e-4

_WEIGHT_TOL = 1e-4
# sigmoid of a low-precision logit is computed in fp32 on both sides, but the
# legacy launcher is allowed bf16/fp16 rounding on the stored weight.
_SHARED_ATOL = {torch.float16: 2e-2, torch.bfloat16: 2e-2, torch.float32: 1e-4}


def _renorm_err(topk_weights):
    """Max |sum(weights) - 1| per row, with non-finite mapped to a failing value.

    A NaN weight makes the raw error NaN, and `NaN > _WEIGHT_TOL` is false, so
    reporting it unmapped would let invalid weights pass as success.
    """
    err = float((topk_weights.sum(-1) - 1.0).abs().max())
    return err if math.isfinite(err) else float("inf")


# EP world size assumed by the eplb section; experts are sharded contiguously,
# so rank r owns [r * num_experts / _EPLB_EP_SIZE, (r + 1) * ...).
_EPLB_EP_SIZE = 4

# prefill_n expert counts that CI must hit for softmax. Not in the global
# default: putting them there also ran sigmoid and nan, where E=640 bf16
# already mismatches indices and the large-T smem fallback fails the
# starved-row check (T=4096/16384 sit above the E=512/640 prefill_n gates).
_SOFTMAX_PREFILL_N_EXPERTS = [512, 640]

SUPPORTED_GFX = ["gfx942", "gfx950", "gfx1250"]


def _selection_scores(
    gating_output: torch.Tensor, bias: torch.Tensor, score_func: str
) -> torch.Tensor:
    """Reference biased selection scores [num_tokens, num_experts] in fp32."""
    g = gating_output.float()
    if score_func == "softplus":
        scores = torch.nn.functional.softplus(g).sqrt()
    elif score_func == "softmax":
        scores = torch.softmax(g, dim=-1)
    else:
        raise ValueError(f"unsupported score_func: {score_func}")
    if bias is not None and bias.numel() > 0:
        scores = scores + bias.float()
    return scores


def _count_routing_mismatches(
    i_fused: torch.Tensor,
    i_torch: torch.Tensor,
    sel_scores: torch.Tensor,
    topk: int,
    tol: float = _TIE_TOL,
    *,
    bias: torch.Tensor = None,
    label: str = "",
) -> int:
    """Number of tokens whose selected expert set differs from the reference in
    a way NOT explained by a near-tie at the top-K selection boundary."""
    T, E = sel_scores.shape
    dev = sel_scores.device
    sel = sel_scores.to(torch.float32)
    i_fused = i_fused.long()
    i_torch = i_torch.long()

    cutoff = sel.topk(topk, dim=-1).values.amin(dim=-1, keepdim=True)

    fused_mask = torch.zeros((T, E), dtype=torch.bool, device=dev)
    fused_mask.scatter_(1, i_fused, True)
    ref_mask = torch.zeros((T, E), dtype=torch.bool, device=dev)
    ref_mask.scatter_(1, i_torch, True)

    fused_full = fused_mask.sum(dim=1) == topk
    ref_full = ref_mask.sum(dim=1) == topk
    match = (fused_mask == ref_mask).all(dim=1) & fused_full

    extra = fused_mask & ~ref_mask
    missing = ref_mask & ~fused_mask
    extra_ok = ((~extra) | (sel >= (cutoff - tol))).all(dim=1)
    missing_ok = ((~missing) | (sel <= (cutoff + tol))).all(dim=1)
    excused = fused_full & ref_full & extra_ok & missing_ok

    bad = (~match) & (~excused)
    mism = int(bad.sum().item())

    if os.environ.get("TOPK_TIE_DEBUG", "0") != "0":
        has_bias = bias is not None and bias.numel() > 0
        bias_cpu = bias.float().cpu() if has_bias else None
        sel_cpu = sel.cpu()
        cut_cpu = cutoff.squeeze(1).cpu()
        extra_cpu, missing_cpu, bad_cpu = extra.cpu(), missing.cpu(), bad.cpu()
        for t in (~match).cpu().nonzero(as_tuple=True)[0].tolist():
            thr = float(cut_cpu[t])

            def _fmt(e, t=t, thr=thr):
                s = float(sel_cpu[t, e])
                b = float(bias_cpu[e]) if has_bias else 0.0
                return (
                    f"      expert {e:4d}: f(x)={s - b:+.7f}  bias={b:+.7f}  "
                    f"f(x)+bias={s:+.7f}  gap_to_cutoff={s - thr:+.2e}"
                )

            tag = "REAL MISMATCH" if bool(bad_cpu[t]) else "TIE (excused)"
            print(
                f"[TIE_DEBUG]{(' ' + label) if label else ''} token {t}: {tag}  "
                f"cutoff(k={topk})={thr:+.7f}"
            )
            print("    kernel-only (picked by fused, not ref):")
            for e in extra_cpu[t].nonzero(as_tuple=True)[0].tolist():
                print(_fmt(e))
            print("    ref-only (picked by torch, not fused):")
            for e in missing_cpu[t].nonzero(as_tuple=True)[0].tolist():
                print(_fmt(e))
    return mism


def _make_gating(num_experts, num_tokens, dtype):
    """Shuffled uniform gating output -- each row has unique values."""
    gating_output = (
        torch.arange(-1, 1, 2.0 / num_experts)
        .repeat((num_tokens, 1))
        .to(dtype=dtype, device="cuda")
    )
    permutation = torch.argsort(torch.rand_like(gating_output), dim=-1)
    return torch.gather(gating_output, dim=-1, index=permutation).contiguous()


def _torch_weight_aligned_to_fused(w_fused, i_fused, w_torch, i_torch):
    """Scatter the torch (ref) weights into a dense [T, E] map, then gather them
    back in the fused id order."""
    T = w_fused.shape[0]
    dev = w_fused.device
    E = int(max(int(i_fused.max()), int(i_torch.max())) + 1)
    dense = torch.zeros((T, E), dtype=torch.float32, device=dev)
    mask = torch.zeros((T, E), dtype=torch.bool, device=dev)
    dense.scatter_(1, i_torch.long(), w_torch.to(torch.float32))
    mask.scatter_(1, i_torch.long(), True)
    ref = dense.gather(1, i_fused.long())
    matched = mask.gather(1, i_fused.long())
    return ref, matched


def _max_weight_error(w_fused, i_fused, w_torch, i_torch):
    """Max absolute weight error, restricted to tokens whose fused and torch
    selected SETS are identical."""
    T = w_fused.shape[0]
    dev = w_fused.device
    E = int(max(int(i_fused.max()), int(i_torch.max())) + 1)
    fused_mask = torch.zeros((T, E), dtype=torch.bool, device=dev)
    fused_mask.scatter_(1, i_fused.long(), True)
    torch_mask = torch.zeros((T, E), dtype=torch.bool, device=dev)
    torch_mask.scatter_(1, i_torch.long(), True)
    same_set = (fused_mask == torch_mask).all(dim=1)

    ref, matched = _torch_weight_aligned_to_fused(w_fused, i_fused, w_torch, i_torch)
    use = matched & same_set.unsqueeze(1)
    if not bool(use.any()):
        return 0.0
    diff = (w_fused.to(torch.float32) - ref).abs()
    return float(diff[use].max())


# ---------------------------------------------------------------------------
# torch references (fp32, untimed -- never enter the perf table)
# ---------------------------------------------------------------------------


def ref_sigmoid(gating_output: torch.Tensor, topk: int):
    """Llama4 routing: select top-K by raw logit, weight = sigmoid(selected)."""
    scores, indices = torch.topk(gating_output, topk, dim=-1)
    return torch.sigmoid(scores.float()), indices.to(torch.int32)


def ref_softplus(
    gating_output: torch.Tensor,
    bias: torch.Tensor,
    topk: int,
    renormalize: bool,
    route_scale: float,
):
    scores = torch.nn.functional.softplus(gating_output.float()).sqrt()
    scores_biased = scores + bias.float()
    topk_ids = scores_biased.topk(topk, dim=-1, sorted=False)[1]
    topk_weights = scores.gather(1, topk_ids)
    if renormalize:
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    topk_weights = topk_weights * route_scale
    return topk_weights, topk_ids.to(torch.int32)


def ref_softmax(
    gating_output: torch.Tensor,
    bias: torch.Tensor,
    topk: int,
    route_scale: float,
    renormalize: bool = False,
):
    scores = torch.softmax(gating_output.float(), dim=-1)
    scores_biased = scores + bias.float() if bias.numel() > 0 else scores
    topk_ids = scores_biased.topk(topk, dim=-1, sorted=False)[1]
    topk_weights = scores.gather(1, topk_ids)
    if renormalize:
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    topk_weights = topk_weights * route_scale
    return topk_weights, topk_ids.to(torch.int32)


def _ref_selection_with_nan(gating_output, bias, score_func):
    """fp32 reference selection score matching the kernel's non-finite handling."""
    gf = gating_output.float()
    nan = torch.isnan(gf)
    b = bias.float() if (bias is not None and bias.numel() > 0) else 0.0
    if score_func == "softmax":
        gf_masked = gf.masked_fill(nan, float("-inf"))
        row_max = gf_masked.max(dim=-1, keepdim=True).values
        diff = gf_masked - row_max
        exp = torch.where(torch.isnan(diff), torch.ones_like(diff), torch.exp(diff))
        row_sum = exp.sum(dim=-1, keepdim=True).clamp(min=1e-20)
        s = exp / row_sum
        sel = s + b
        exclude = nan
    elif score_func == "sigmoid":
        sel = torch.sigmoid(gf) + b
        exclude = nan
    else:  # sqrtsoftplus
        sel = torch.sqrt(torch.nn.functional.softplus(torch.clamp(gf, max=1.0e30))) + b
        exclude = nan
    return sel.masked_fill(exclude, float("-inf"))


def _starved_rows_ok(num_experts, num_tokens, topk, score_func, dtype):
    """Does a row the kernel cannot fill degrade the documented way?

    Such a row cannot fill every slot, so the kernel elects a sentinel for the
    remainder, and what that sentinel is worth decides how far the damage goes.
    Reaching the renorm sum, it drops the sum to RENORM_SUM_FLOOR and rescales
    the row's *valid* weights by ~1e20, so one starved row corrupts the experts
    it did resolve. Keeping a weight of its own is worse: the slot becomes a
    real routing decision for a token that has none to make.

    Three poisoned rows. Rows 0 and 2 have no valid expert at all and must come
    out all-zero. They reach that state by different routes -- a NaN is scrubbed
    out of the selection score, a -Inf is already the bottom of it -- and since
    masking an expert out with -Inf is a normal thing for a caller to do, both
    are real inputs rather than one being a theoretical variant of the other.
    Row 1 is short by exactly one slot and must weight precisely its valid
    experts: an id set, so a sentinel that either takes a slot or duplicates a
    real expert fails. Every row must also hold topk distinct ids, dead rows
    included: a zero weight does not make a repeated id inert, because the
    fused MoE kernels still queue every (token, expert) pair, and the
    persistent-queue ones (EMSORT) size each expert's queue for at most one
    entry per token. Reuses the sweep's token count to keep the same dispatch
    path as the measured case.
    """
    gating_output = _make_gating(num_experts, num_tokens, dtype)
    gating_output[0, :] = float("nan")  # no valid expert at all
    dead_rows = [0]
    starved_row = 1 if (num_tokens > 1 and topk > 1) else None
    valid_experts = []
    if starved_row is not None:
        # Short by one slot. Distinct logits, so no tie-break is involved.
        valid_experts = [(5 + i) % num_experts for i in range(topk - 1)]
        gating_output[starved_row, :] = float("nan")
        for i, e in enumerate(valid_experts):
            gating_output[starved_row, e] = 1.0 + 0.5 * i
    if num_tokens > 2:
        gating_output[2, :] = float("-inf")  # masked out rather than invalid
        dead_rows.append(2)

    topk_weights = torch.empty((num_tokens, topk), dtype=torch.float32, device="cuda")
    topk_ids = torch.empty((num_tokens, topk), dtype=torch.int32, device="cuda")
    aiter.topk_gating(
        topk_weights,
        topk_ids,
        gating_output,
        None,
        need_renorm=score_func != "softmax",
        routed_scaling_factor=2.5,
        score_func=score_func,
    )

    if not topk_weights.isfinite().all().item():
        return False
    if ((topk_ids < 0) | (topk_ids >= num_experts)).any().item():
        return False
    sorted_ids = topk_ids.sort(dim=-1).values
    if (sorted_ids[:, 1:] == sorted_ids[:, :-1]).any().item():
        return False
    for row in dead_rows:
        if (topk_weights[row] != 0.0).any().item():
            return False
    if starved_row is not None:
        held = topk_ids[starved_row][topk_weights[starved_row] != 0.0]
        if sorted(held.tolist()) != sorted(valid_experts):
            return False
    return True


def _finite_min_rows_ok(num_experts, num_tokens, topk, score_func, dtype):
    """Is a finite selection score of -FLT_MAX still a valid expert?

    Row 0 has one valid expert, the last, and a correction bias of -FLT_MAX
    puts its selection score at the bottom of the finite range; every other
    expert is NaN. The kernels keep an invalid expert above the marker of a
    selected one, so that marker must not be a finite value, or this expert
    ties with the NaN ones and loses the slot to expert 0. It must be selected,
    and only it may carry weight. Reuses the sweep's token count to keep the
    same dispatch path as the measured case.
    """
    last = num_experts - 1
    gating_output = _make_gating(num_experts, num_tokens, dtype)
    gating_output[0, :] = float("nan")
    gating_output[0, last] = 0.0
    bias = torch.zeros(num_experts, dtype=torch.float32, device="cuda")
    bias[last] = torch.finfo(torch.float32).min

    topk_weights = torch.empty((num_tokens, topk), dtype=torch.float32, device="cuda")
    topk_ids = torch.empty((num_tokens, topk), dtype=torch.int32, device="cuda")
    aiter.topk_gating(
        topk_weights,
        topk_ids,
        gating_output,
        bias,
        need_renorm=score_func != "softmax",
        routed_scaling_factor=2.5,
        score_func=score_func,
    )

    if not topk_weights.isfinite().all().item():
        return False
    ids = topk_ids[0].tolist()
    if last not in ids or len(set(ids)) != topk:
        return False
    others = topk_weights[0][topk_ids[0] != last]
    return not (others != 0.0).any().item()


# ---------------------------------------------------------------------------
# topk_sigmoid (Llama4 routing, via topk_gating score_func="sigmoid")
# ---------------------------------------------------------------------------


@benchmark()
def bench_topk_sigmoid(num_experts, num_tokens, topk, dtype):
    """Single fused candidate. Both torch and the fused kernel return
    sorted-descending top-K here, so scores/indices compare element-wise."""
    torch.random.manual_seed(0)
    gating_output = _make_gating(num_experts, num_tokens, dtype)
    ref_scores, ref_idx = ref_sigmoid(gating_output, topk)

    def run_fused():
        topk_weights = torch.empty(
            (num_tokens, topk), dtype=torch.float32, device="cuda"
        )
        topk_ids = torch.empty((num_tokens, topk), dtype=torch.int32, device="cuda")
        aiter.topk_gating(
            topk_weights,
            topk_ids,
            gating_output,
            score_func="sigmoid",
            need_renorm=False,
        )
        return topk_weights, topk_ids

    candidates = {"fused": run_fused}

    nbytes = (
        num_tokens * num_experts * gating_output.element_size()
        + num_tokens * topk * (4 + 4)
    )
    ret = {"gfx": get_gfx()}
    for name, fn in candidates.items():
        (w, ids), us = run_perftest(fn)
        ret[f"{name} us"] = us
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} score_err"] = checkAllclose(
            ref_scores,
            w.to(torch.float32),
            tol_err_ratio=0.01,
            msg=f"{name}: sigmoid scores",
        )
        ret[f"{name} idx_err"] = checkAllclose(
            ref_idx, ids, tol_err_ratio=0.01, msg=f"{name}: sigmoid indices"
        )
    return ret


@benchmark()
def bench_biased_grouped_sigmoid(
    num_experts, num_tokens, topk, dtype, renormalize=True, route_scale=1.0
):
    """Compare the gfx1250 Triton sigmoid top-k with biased_grouped_topk_hip."""
    torch.random.manual_seed(0)
    gating_output = _make_gating(num_experts, num_tokens, dtype)
    correction_bias = (torch.randn(num_experts) * 0.1).to(torch.bfloat16)
    triton_weights = torch.empty((num_tokens, topk), dtype=torch.float32)
    triton_ids = torch.empty((num_tokens, topk), dtype=torch.int32)
    hip_weights = torch.empty_like(triton_weights)
    hip_ids = torch.empty_like(triton_ids)

    def run_triton():
        # biased_grouped_topk sends these rows to the HIP kernel except at E=900.
        exact_sigmoid_biased_topk(
            gating_output,
            correction_bias,
            triton_weights,
            triton_ids,
            renormalize,
            route_scale,
            None,
        )
        return triton_weights, triton_ids

    def run_hip():
        biased_grouped_topk_hip(
            gating_output,
            correction_bias,
            hip_weights,
            hip_ids,
            1,
            1,
            renormalize,
            route_scale,
        )
        return hip_weights, hip_ids

    run_hip()
    ref_weights = hip_weights.clone()
    ref_ids = hip_ids.clone()
    nbytes = (
        num_tokens * num_experts * gating_output.element_size()
        + num_experts * correction_bias.element_size()
        + num_tokens * topk * 8
    )
    ret = {"gfx": get_gfx()}
    for name, fn in {"triton": run_triton, "hip": run_hip}.items():
        (weights, ids), us = run_perftest(fn)
        ret[f"{name} us"] = us
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} weight_err"] = float((weights - ref_weights).abs().max())
        ret[f"{name} id_err"] = float((ids != ref_ids).float().mean())
    return ret


# ---------------------------------------------------------------------------
# topk_softplus (DeepSeek V4-Pro sqrtsoftplus routing, via topk_gating)
# ---------------------------------------------------------------------------


@benchmark()
def bench_topk_softplus(
    num_experts,
    num_tokens,
    topk,
    dtype,
    bias_dtype=torch.float32,
    renormalize=True,
    route_scale=2.5,
):
    """Single fused candidate. Default bias_dtype=fp32 matches DeepSeek-V4."""
    torch.random.manual_seed(0)
    gating_output = _make_gating(num_experts, num_tokens, dtype)
    bias = (torch.randn(num_experts, dtype=torch.float32, device="cuda") * 0.1).to(
        bias_dtype
    )

    w_torch, i_torch = ref_softplus(gating_output, bias, topk, renormalize, route_scale)

    def run_fused():
        topk_weights = torch.empty(
            (num_tokens, topk), dtype=torch.float32, device="cuda"
        )
        topk_ids = torch.empty((num_tokens, topk), dtype=torch.int32, device="cuda")
        aiter.topk_gating(
            topk_weights,
            topk_ids,
            gating_output,
            bias,
            need_renorm=renormalize,
            routed_scaling_factor=route_scale,
            score_func="sqrtsoftplus",
        )
        return topk_weights, topk_ids

    candidates = {"fused": run_fused}

    sel = _selection_scores(gating_output, bias, "softplus")
    nbytes = (
        num_tokens * num_experts * gating_output.element_size()
        + num_tokens * topk * (4 + 4)
    )
    ret = {"gfx": get_gfx()}
    for name, fn in candidates.items():
        (w, ids), us = run_perftest(fn)
        n_mism = _count_routing_mismatches(
            ids,
            i_torch,
            sel,
            topk,
            bias=bias,
            label=f"softplus {name} E={num_experts} T={num_tokens} k={topk} {dtype}",
        )
        ret[f"{name} us"] = us
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = n_mism / num_tokens
        ret[f"{name} max_weight_err"] = _max_weight_error(w, ids, w_torch, i_torch)
    return ret


# ---------------------------------------------------------------------------
# topk_softmax (classic MoE softmax routing, via topk_gating + vLLM-adapted
# topk_softmax kernel as a second candidate)
# ---------------------------------------------------------------------------


@benchmark()
def bench_topk_softmax(
    num_experts,
    num_tokens,
    topk,
    dtype,
    bias_dtype=torch.float32,
    use_bias=False,
    renormalize=False,
    route_scale=1.0,
):
    """Two candidates: aiter's fused topk_gating (bias-capable) and the
    vLLM-adapted topk_softmax kernel (no bias support)."""
    torch.random.manual_seed(0)
    gating_output = _make_gating(num_experts, num_tokens, dtype)
    bias = (
        (torch.randn(num_experts, dtype=torch.float32, device="cuda") * 0.1).to(
            bias_dtype
        )
        if use_bias
        else torch.empty(0, device="cuda")
    )

    w_torch, i_torch = ref_softmax(gating_output, bias, topk, route_scale, renormalize)
    w_torch_nobias, i_torch_nobias = ref_softmax(
        gating_output, torch.empty(0, device="cuda"), topk, route_scale, renormalize
    )

    def run_fused():
        topk_weights = torch.empty(
            (num_tokens, topk), dtype=torch.float32, device="cuda"
        )
        topk_ids = torch.empty((num_tokens, topk), dtype=torch.int32, device="cuda")
        aiter.topk_gating(
            topk_weights,
            topk_ids,
            gating_output,
            bias,
            need_renorm=renormalize,
            routed_scaling_factor=route_scale,
            score_func="softmax",
        )
        return topk_weights, topk_ids

    def run_vllm():
        topk_weights = torch.empty(
            (num_tokens, topk), dtype=torch.float32, device="cuda"
        )
        topk_ids = torch.empty((num_tokens, topk), dtype=torch.int32, device="cuda")
        token_expert_indices = torch.empty(
            (num_tokens, topk), dtype=torch.int32, device="cuda"
        )
        aiter.topk_softmax(
            topk_weights,
            topk_ids,
            token_expert_indices,
            gating_output,
            False,
        )
        if renormalize:
            topk_weights.div_(topk_weights.sum(dim=-1, keepdim=True))
        if route_scale != 1.0:
            topk_weights.mul_(route_scale)
        return topk_weights, topk_ids

    candidates = {"fused": run_fused, "vllm": run_vllm}
    refs = {
        "fused": (
            w_torch,
            i_torch,
            bias,
            _selection_scores(gating_output, bias, "softmax"),
        ),
        "vllm": (
            w_torch_nobias,
            i_torch_nobias,
            None,
            _selection_scores(gating_output, torch.empty(0, device="cuda"), "softmax"),
        ),
    }

    nbytes = (
        num_tokens * num_experts * gating_output.element_size()
        + num_tokens * topk * (4 + 4)
    )
    ret = {"gfx": get_gfx()}
    for name, fn in candidates.items():
        w_ref, i_ref, ref_bias, sel = refs[name]
        (w, ids), us = run_perftest(fn)
        n_mism = _count_routing_mismatches(
            ids,
            i_ref,
            sel,
            topk,
            bias=ref_bias,
            label=f"softmax/{name} E={num_experts} T={num_tokens} k={topk} {dtype}",
        )
        ret[f"{name} us"] = us
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = n_mism / num_tokens
        ret[f"{name} max_weight_err"] = _max_weight_error(w, ids, w_ref, i_ref)
    return ret


# ---------------------------------------------------------------------------
# NaN/Inf robustness (topk_gating, all score functions)
# ---------------------------------------------------------------------------


@benchmark()
def bench_topk_gating_nan(num_experts, num_tokens, topk, score_func, dtype):
    """NaN/Inf robustness benchmark. Injects NaN, +Inf and -Inf experts
    scattered per token and checks the routed top-k SET against a reference."""
    torch.random.manual_seed(0)
    gating_output = _make_gating(num_experts, num_tokens, dtype)
    bias = torch.randn(num_experts, dtype=torch.float32, device="cuda") * 0.1

    tok = torch.arange(num_tokens, device="cuda")
    for j in range(4):
        gating_output[tok, (tok * (7 * j + 3) + j) % num_experts] = float("nan")
    gating_output[tok, (tok * 11 + 2) % num_experts] = float("-inf")
    gating_output[tok, (tok * 5 + 1) % num_experts] = float("inf")

    topk_weights = torch.empty((num_tokens, topk), dtype=torch.float32, device="cuda")
    topk_ids = torch.empty((num_tokens, topk), dtype=torch.int32, device="cuda")
    need_renorm = score_func != "softmax"

    _, us = run_perftest(
        aiter.topk_gating,
        topk_weights,
        topk_ids,
        gating_output,
        bias,
        need_renorm=need_renorm,
        routed_scaling_factor=2.5,
        score_func=score_func,
    )

    sel = _ref_selection_with_nan(gating_output, bias, score_func)
    i_ref = sel.topk(topk, dim=-1, sorted=False)[1].to(torch.int32)
    n_mism = _count_routing_mismatches(
        topk_ids,
        i_ref,
        sel,
        topk,
        bias=bias,
        label=f"nan {score_func} E={num_experts} T={num_tokens} k={topk}",
    )
    nan_leak = bool(topk_weights.isnan().any().item())
    inf_leak = bool(topk_weights.isinf().any().item())
    starved_ok = _starved_rows_ok(num_experts, num_tokens, topk, score_func, dtype)
    finite_min_ok = _finite_min_rows_ok(
        num_experts, num_tokens, topk, score_func, dtype
    )

    nbytes = (
        num_tokens * num_experts * gating_output.element_size()
        + num_tokens * topk * (4 + 4)
    )
    ret = {"gfx": get_gfx()}
    ret["fused us"] = us
    ret["fused TB/s"] = nbytes / us / 1e6
    ret["fused err"] = n_mism / num_tokens
    ret["nan_leak"] = nan_leak
    ret["inf_leak"] = inf_leak
    ret["starved ok"] = starved_ok
    ret["finite min ok"] = finite_min_ok
    return ret


@benchmark()
def bench_topk_gating_ties(num_experts, num_tokens, topk, score_func, dtype):
    """Exact-tie benchmark. The other cases build rows of distinct values, but
    real gating output repeats, and lanes that disagree about which of two equal
    experts won consume two selection slots while recording one.

    Scored on dropped slots rather than set equality: any expert whose score
    equals the reference's k-th pick is a valid choice, so the failure to catch
    is picking one strictly below it.
    """
    torch.random.manual_seed(0)
    # Quantise hard so each row holds many exactly-equal values.
    gating_output = (torch.randn(num_tokens, num_experts, device="cuda") * 2).round()
    gating_output = gating_output.to(dtype)

    topk_weights = torch.empty((num_tokens, topk), dtype=torch.float32, device="cuda")
    topk_ids = torch.empty((num_tokens, topk), dtype=torch.int32, device="cuda")

    _, us = run_perftest(
        aiter.topk_gating,
        topk_weights,
        topk_ids,
        gating_output,
        None,
        need_renorm=True,
        score_func=score_func,
    )

    g = gating_output.float()
    if score_func == "softmax":
        sel = torch.softmax(g, dim=-1)
    elif score_func == "sigmoid":
        sel = torch.sigmoid(g)
    else:
        sel = torch.nn.functional.softplus(g).sqrt()

    kth = sel.topk(topk, dim=-1).values.amin(dim=-1, keepdim=True)
    dropped = int(((kth - sel.gather(1, topk_ids.long())) > _TIE_TOL).any(dim=1).sum())
    ids_sorted = topk_ids.sort(dim=-1).values
    dup = int((ids_sorted.diff(dim=-1) == 0).any(dim=1).sum())

    nbytes = (
        num_tokens * num_experts * gating_output.element_size()
        + num_tokens * topk * (4 + 4)
    )
    ret = {"gfx": get_gfx()}
    ret["fused us"] = us
    ret["fused TB/s"] = nbytes / us / 1e6
    ret["fused err"] = dropped / num_tokens
    ret["dup ids"] = dup
    ret["renorm err"] = _renorm_err(topk_weights)
    return ret


# ---------------------------------------------------------------------------
# EP load balance on fake-eplb balance-router logits
# ---------------------------------------------------------------------------


def _eplb_gating(num_experts, num_tokens, topk, ep_size, dtype, logit=10.0):
    """Synthetic balance-router logits, as fake-eplb substitutes them.

    A flat ring walks position p = t * topk + j across EP ranks, so consecutive
    picks step the rank by one and rank load is even over the batch. The chosen
    experts sit at +logit and everything else at -logit, which makes the top-K
    set unique while every pair inside it -- and every pair outside -- ties
    exactly. That is the densest tie pattern a router can hand the kernel.
    """
    experts_per_rank = num_experts // ep_size
    p = torch.arange(num_tokens, device="cuda").unsqueeze(1) * topk + torch.arange(
        topk, device="cuda"
    ).unsqueeze(0)
    expert_ids = (p % ep_size) * experts_per_rank + (p // ep_size) % experts_per_rank
    gating_output = torch.full(
        (num_tokens, num_experts), -logit, dtype=dtype, device="cuda"
    )
    gating_output.scatter_(1, expert_ids, logit)
    return gating_output, expert_ids.to(torch.int32)


@benchmark()
def bench_topk_gating_eplb(
    num_experts, num_tokens, topk, score_func, dtype, ep_size=_EPLB_EP_SIZE
):
    """EP load-balance benchmark on tie-dense balance-router logits.

    The ties section perturbs otherwise-distinct rows; here every selected
    expert ties with every other one, which is what turns a slot drop into a
    routing collapse: retiring several tied experts while recording one frees
    slots that refill from the rejected pool, and those sit low in the index
    space, so the batch piles onto the first EP rank instead of spreading.

    Scored on exact set equality -- unlike the ties section, the reference set
    here is unambiguous, since every selected expert outscores every rejected
    one -- plus the resulting EP rank load.
    """
    torch.random.manual_seed(0)
    gating_output, i_ref = _eplb_gating(num_experts, num_tokens, topk, ep_size, dtype)

    topk_weights = torch.empty((num_tokens, topk), dtype=torch.float32, device="cuda")
    topk_ids = torch.empty((num_tokens, topk), dtype=torch.int32, device="cuda")

    _, us = run_perftest(
        aiter.topk_gating,
        topk_weights,
        topk_ids,
        gating_output,
        None,
        need_renorm=True,
        score_func=score_func,
    )

    ids_sorted = topk_ids.sort(dim=-1).values
    mism = int((ids_sorted != i_ref.sort(dim=-1).values).any(dim=1).sum())
    dup = int((ids_sorted.diff(dim=-1) == 0).any(dim=1).sum())

    experts_per_rank = num_experts // ep_size

    def max_rank_share(ids):
        ranks = ids.reshape(-1).long() // experts_per_rank
        counts = torch.bincount(ranks, minlength=ep_size)
        return float(counts.max()) / ids.numel()

    nbytes = (
        num_tokens * num_experts * gating_output.element_size()
        + num_tokens * topk * (4 + 4)
    )
    ret = {"gfx": get_gfx()}
    ret["fused us"] = us
    ret["fused TB/s"] = nbytes / us / 1e6
    ret["fused err"] = mism / num_tokens
    ret["dup ids"] = dup
    ret["ep max share"] = max_rank_share(topk_ids)
    ret["ref ep max share"] = max_rank_share(i_ref)
    ret["renorm err"] = _renorm_err(topk_weights)
    return ret


# ---------------------------------------------------------------------------
# main() -- argparse + sweep, one table per score function
# ---------------------------------------------------------------------------


# Shared-expert suffix: (E, T, topk, num_shared, dtype, renormalize). The E=512
# rows are the Qwen3.8 FSE launch across the prefill_n gate (T<=1024) and the
# smem fallback above it. num_shared=1 rows also time the legacy launcher.
_SHARED_CONFIGS = [
    (512, T, 10, 1, torch.bfloat16, True) for T in (1, 4, 16, 64, 256, 1024, 2048, 4096)
] + [
    (64, 16, 8, 1, torch.bfloat16, True),
    (128, 1, 8, 1, torch.float32, False),
    (32, 3, 4, 2, torch.float32, True),
]


@benchmark()
def bench_topk_gating_shared(
    num_experts, num_tokens, topk, num_shared, dtype, renormalize
):
    """Softmax top-k over the routed prefix plus sigmoid on trailing shared
    columns, in one launch.

    The shared experts are appended after top-k. A large shared logit must not
    enter the routed set, and the prefilled shared ids must stay put.
    Candidates: topk_gating(num_shared_experts=...) and, for one shared expert,
    the legacy topk_softmax fused-sigmoid launcher that vLLM calls today."""
    torch.random.manual_seed(0)
    routed = _make_gating(num_experts, num_tokens, dtype)
    shared = torch.randn(num_tokens, num_shared, dtype=dtype, device="cuda")
    shared[0, 0] = torch.tensor(40, dtype=dtype, device="cuda")
    gating = torch.cat([routed, shared], dim=-1).contiguous()
    width = topk + num_shared
    shared_ids = torch.arange(
        num_experts, num_experts + num_shared, device="cuda", dtype=torch.int32
    )

    def buffers():
        ids = torch.full((num_tokens, width), -1, dtype=torch.int32, device="cuda")
        ids[:, topk:] = shared_ids
        weights = torch.empty((num_tokens, width), dtype=torch.float32, device="cuda")
        return weights, ids

    w_fused, ids_fused = buffers()
    w_legacy, ids_legacy = buffers()
    token_expert_indices = torch.empty(
        (num_tokens, topk), dtype=torch.int32, device="cuda"
    )

    def run_fused():
        aiter.topk_gating(
            w_fused,
            ids_fused[:, :topk],
            gating,
            None,
            need_renorm=renormalize,
            score_func="softmax",
            num_shared_experts=num_shared,
        )
        return w_fused, ids_fused

    def run_legacy():
        aiter.topk_softmax(
            w_legacy,
            ids_legacy[:, :topk],
            token_expert_indices,
            gating,
            renormalize,
            num_shared,
            "sigmoid",
        )
        return w_legacy, ids_legacy

    candidates = {"fused": run_fused}
    if num_shared == 1:
        candidates["legacy"] = run_legacy

    w_ref, i_ref = ref_softmax(
        routed, torch.empty(0, device="cuda"), topk, 1.0, renormalize
    )
    sel = torch.softmax(routed.float(), dim=-1)
    shared_ref = torch.sigmoid(shared.float())
    ret = {"gfx": get_gfx()}
    for name, fn in candidates.items():
        (w, ids), us = run_perftest(fn)
        n_mism = _count_routing_mismatches(
            ids[:, :topk],
            i_ref,
            sel,
            topk,
            label=(
                f"shared/{name} E={num_experts} T={num_tokens} k={topk} "
                f"S={num_shared} {dtype} renorm={renormalize}"
            ),
        )
        ret[f"{name} us"] = us
        ret[f"{name} err"] = n_mism / num_tokens
        ret[f"{name} max_weight_err"] = _max_weight_error(
            w[:, :topk], ids[:, :topk], w_ref, i_ref
        )
        ret[f"{name} shared_err"] = float((w[:, topk:] - shared_ref).abs().max())
        ret[f"{name} ids_kept"] = bool(
            torch.equal(ids[:, topk:], shared_ids.expand_as(ids[:, topk:]))
        )
    return ret


@benchmark()
def bench_topk_gating_pad_rows(num_experts, num_tokens, topk, score_func, dtype):
    """num_valid_rows: rows below the count must match an unmasked launch bit
    for bit; rows at or past it must carry id -1 and weight 0. The count is
    swept over none, some and all rows of the same launch."""
    torch.random.manual_seed(0)
    gating_output = _make_gating(num_experts, num_tokens, dtype)
    bias = torch.randn(num_experts, dtype=torch.float32, device="cuda") * 0.1
    need_renorm = score_func != "softmax"

    def run(num_valid_rows):
        weights = torch.full(
            (num_tokens, topk), float("nan"), dtype=torch.float32, device="cuda"
        )
        ids = torch.full((num_tokens, topk), 7, dtype=torch.int32, device="cuda")
        aiter.topk_gating(
            weights,
            ids,
            gating_output,
            bias,
            need_renorm=need_renorm,
            routed_scaling_factor=2.5,
            score_func=score_func,
            num_valid_rows=num_valid_rows,
        )
        return weights, ids

    w_all, ids_all = run(None)
    bad = 0
    for n in sorted({0, num_tokens // 2, num_tokens}):
        count = torch.tensor([n], dtype=torch.int32, device="cuda")
        w, ids = run(count)
        bad += not torch.equal(ids[:n], ids_all[:n])
        bad += not torch.equal(w[:n].view(torch.int32), w_all[:n].view(torch.int32))
        bad += not bool((ids[n:] == -1).all() and (w[n:] == 0).all())
    count = torch.tensor([num_tokens // 2], dtype=torch.int32, device="cuda")
    _, us = run_perftest(run, count)
    return {"gfx": get_gfx(), "fused us": us, "pad bad": bad}


def bench_topk_gating_unaligned(num_experts, num_tokens, topk, score_func, dtype):
    """Logits one element past an aligned base (odd row stride), aligned logits
    with an odd row stride, and a bias one element past an aligned base must
    route bit for bit as the contiguous aligned launch: these take the
    scalar-load path where the aligned launch takes vector loads."""
    torch.random.manual_seed(0)
    gating_output = _make_gating(num_experts, num_tokens, dtype)
    bias = torch.randn(num_experts, dtype=torch.float32, device="cuda") * 0.1
    need_renorm = score_func != "softmax"

    def run(logits, b):
        weights = torch.empty((num_tokens, topk), dtype=torch.float32, device="cuda")
        ids = torch.empty((num_tokens, topk), dtype=torch.int32, device="cuda")
        aiter.topk_gating(
            weights,
            ids,
            logits,
            b,
            need_renorm=need_renorm,
            routed_scaling_factor=2.5,
            score_func=score_func,
        )
        return weights, ids

    wide = torch.empty((num_tokens, num_experts + 1), dtype=dtype, device="cuda").fill_(
        float("nan")
    )
    offset_logits = wide[:, 1:]
    offset_logits.copy_(gating_output)
    wide2 = torch.empty_like(wide).fill_(float("nan"))
    strided_logits = wide2[:, :num_experts]
    strided_logits.copy_(gating_output)
    bias_buf = torch.empty(num_experts + 1, dtype=torch.float32, device="cuda")
    offset_bias = bias_buf[1:]
    offset_bias.copy_(bias)

    w_ref, ids_ref = run(gating_output, bias)
    bad = 0
    for logits, b in (
        (offset_logits, bias),
        (strided_logits, bias),
        (gating_output, offset_bias),
    ):
        w, ids = run(logits, b)
        bad += not torch.equal(ids, ids_ref)
        bad += not torch.equal(w.view(torch.int32), w_ref.view(torch.int32))
    return {"gfx": get_gfx(), "unaligned bad": bad}


# ---------------------------------------------------------------------------
# FlyDSL sqrtsoftplus router (gfx950, E=384 top-6 / E=128 top-3) vs HIP
# ---------------------------------------------------------------------------

_FLYDSL_SQRTSOFTPLUS_SHAPES = ((384, 6), (128, 3))
_FLYDSL_SQRTSOFTPLUS_TOKENS = (1, 2, 5, 8, 16, 18, 24, 30, 42, 64, 96, 128, 256, 4096)


def _sqrtsoftplus_logits(kind, num_experts, num_tokens):
    g = torch.Generator(device="cuda").manual_seed(num_experts * 7919 + num_tokens)
    x = torch.randn(num_tokens, num_experts, device="cuda", generator=g) * 3
    if kind == "ties":
        # many exactly-equal scores in every row, at and across the top-k cutoff
        x = (x * 0.5).round()
    elif kind == "special":
        tok = torch.arange(num_tokens, device="cuda")
        x[tok, (tok * 7 + 3) % num_experts] = float("nan")
        x[tok, (tok * 11 + 2) % num_experts] = float("inf")
        x[tok, (tok * 5 + 1) % num_experts] = float("-inf")
        # rows with fewer than top-k experts above -inf
        x[::5] = float("nan")
        x[1::7] = -1e30
        x[1::7, :2] = 1.0
    return x.to(torch.bfloat16)


def bench_topk_gating_flydsl_sqrtsoftplus(num_experts, topk, num_tokens, kind):
    """aiter.topk_gating (the FlyDSL kernel on these shapes) against the HIP
    topk_gating_kernel_opt it replaces: ids, weights and pad rows must be equal
    bit for bit, with and without num_valid_rows, scale and renorm swept."""
    from aiter.ops.flydsl.sqrtsoftplus_topk import sqrtsoftplus_topk_supported

    logits = _sqrtsoftplus_logits(kind, num_experts, num_tokens)
    g = torch.Generator(device="cuda").manual_seed(num_tokens)
    bias = torch.randn(num_experts, device="cuda", generator=g) * 0.1

    def outputs():
        return (
            torch.full((num_tokens, topk), float("nan"), device="cuda"),
            torch.full((num_tokens, topk), 7, dtype=torch.int32, device="cuda"),
        )

    bad = 0
    taken = True
    for scale, renorm, valid in (
        (1.0, True, None),
        (1.5, True, num_tokens // 2),
        (2.5, False, None),
        (1.5, True, num_tokens),
    ):
        nvr = (
            None
            if valid is None
            else torch.tensor([valid], dtype=torch.int32, device="cuda")
        )
        w_fly, i_fly = outputs()
        w_hip, i_hip = outputs()
        taken &= sqrtsoftplus_topk_supported(
            w_fly, i_fly, logits, bias, renorm, scale, "sqrtsoftplus", 0, nvr
        )
        aiter.topk_gating(
            w_fly,
            i_fly,
            logits,
            bias,
            need_renorm=renorm,
            routed_scaling_factor=scale,
            score_func="sqrtsoftplus",
            num_valid_rows=nvr,
        )
        topk_gating_fwd(
            w_hip, i_hip, logits, bias, renorm, scale, "sqrtsoftplus", 0, nvr
        )
        bad += not torch.equal(i_fly, i_hip)
        bad += not torch.equal(w_fly.view(torch.int32), w_hip.view(torch.int32))

    w, i = outputs()
    _, us_fly = run_perftest(
        aiter.topk_gating, w, i, logits, bias, True, 1.5, "sqrtsoftplus"
    )
    _, us_hip = run_perftest(
        topk_gating_fwd, w, i, logits, bias, True, 1.5, "sqrtsoftplus", 0, None
    )
    return {
        "E": num_experts,
        "k": topk,
        "T": num_tokens,
        "input": kind,
        "flydsl taken": taken,
        "flydsl us": us_fly,
        "hip us": us_hip,
        "bad": bad,
    }


# routed_scaling_factor is a runtime FP32 argument of the FlyDSL kernel: every
# value, the signed zeros, +-Inf and NaN included, must match HIP bit for bit
# and share one build. +0.0 runs before -0.0 on purpose.
_FLYDSL_SQRTSOFTPLUS_SCALES = (
    1.0,
    2.5,
    0.0,
    -0.0,
    float("inf"),
    float("-inf"),
    float("nan"),
)


def _flydsl_sqrtsoftplus_build(num_experts, topk, renorm, device):
    from aiter.ops.flydsl.kernels.topk.sqrtsoftplus_topk import (
        build_sqrtsoftplus_topk_module,
    )
    from aiter.ops.flydsl.kernels.topk.topk_launch import _launcher_on

    exe = _launcher_on(
        build_sqrtsoftplus_topk_module(num_experts, topk, False, renorm), device
    )
    return exe, getattr(exe, "_cf", None), len(getattr(exe, "_mem_cache", {}))


def bench_topk_gating_flydsl_sqrtsoftplus_scale(num_experts, topk, num_tokens, renorm):
    """Every routed_scaling_factor in _FLYDSL_SQRTSOFTPLUS_SCALES against HIP, bit
    for bit (NaN weights compared as bits), and the FlyDSL build is the same
    compiled kernel before and after the sweep."""
    logits = _sqrtsoftplus_logits("special", num_experts, num_tokens)
    g = torch.Generator(device="cuda").manual_seed(num_tokens + 1)
    bias = torch.randn(num_experts, device="cuda", generator=g) * 0.1
    device = logits.device.index
    bad = 0
    builds = set()
    for scale in _FLYDSL_SQRTSOFTPLUS_SCALES:
        w_fly = torch.full((num_tokens, topk), 7.0, device="cuda")
        i_fly = torch.full((num_tokens, topk), 7, dtype=torch.int32, device="cuda")
        w_hip, i_hip = w_fly.clone(), i_fly.clone()
        aiter.topk_gating(
            w_fly,
            i_fly,
            logits,
            bias,
            need_renorm=renorm,
            routed_scaling_factor=scale,
            score_func="sqrtsoftplus",
        )
        topk_gating_fwd(
            w_hip, i_hip, logits, bias, renorm, scale, "sqrtsoftplus", 0, None
        )
        bad += not torch.equal(i_fly, i_hip)
        bad += not torch.equal(w_fly.view(torch.int32), w_hip.view(torch.int32))
        exe, cf, n_mem = _flydsl_sqrtsoftplus_build(num_experts, topk, renorm, device)
        builds.add((id(exe), id(cf), n_mem))
    return {
        "E": num_experts,
        "k": topk,
        "T": num_tokens,
        "renorm": renorm,
        "builds": len(builds),
        "bad": bad,
    }


def bench_topk_gating_flydsl_sqrtsoftplus_device(num_experts, topk, num_tokens):
    """The current device is cuda:0 and every tensor is on cuda:1: the FlyDSL
    call (its first build included, eager and in a CUDA graph) matches HIP on
    cuda:1 bit for bit and leaves cuda:0 current."""
    dev = torch.device("cuda", 1)
    with torch.cuda.device(dev):
        logits = _sqrtsoftplus_logits("special", num_experts, num_tokens)
        g = torch.Generator(device=dev).manual_seed(num_tokens + 2)
        bias = torch.randn(num_experts, device=dev, generator=g) * 0.1
    nvr = torch.tensor([max(1, num_tokens - 1)], dtype=torch.int32, device=dev)
    bad = 0
    torch.cuda.set_device(0)
    for scale, renorm, valid in ((1.5, True, None), (2.5, False, nvr)):
        w_fly = torch.full((num_tokens, topk), 7.0, device=dev)
        i_fly = torch.full((num_tokens, topk), 7, dtype=torch.int32, device=dev)
        w_hip, i_hip = w_fly.clone(), i_fly.clone()
        args = (logits, bias, renorm, scale, "sqrtsoftplus")
        aiter.topk_gating(w_fly, i_fly, *args, num_valid_rows=valid)
        topk_gating_fwd(w_hip, i_hip, *args, 0, valid)
        torch.cuda.synchronize(dev)
        bad += not torch.equal(i_fly, i_hip)
        bad += not torch.equal(w_fly.view(torch.int32), w_hip.view(torch.int32))
        bad += torch.cuda.current_device() != 0
        # captured on cuda:1, replayed with cuda:0 current
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.device(dev):
            w_fly.fill_(7.0)
            i_fly.fill_(7)
            with torch.cuda.graph(graph):
                aiter.topk_gating(w_fly, i_fly, *args, num_valid_rows=valid)
        graph.replay()
        torch.cuda.synchronize(dev)
        bad += not torch.equal(i_fly, i_hip)
        bad += not torch.equal(w_fly.view(torch.int32), w_hip.view(torch.int32))
    return {"E": num_experts, "k": topk, "T": num_tokens, "bad": bad}


def _placement_copies(num_experts, layout, seed):
    """Copies of each logical expert (int32 [experts]) for a placement layout:
    ``single``, one each (no redundancy); ``eplb``, one each and a second copy
    of 8 (384 experts) or 4 (128 experts) of them, as an EPLB with a few
    redundant slots lays them out; ``mixed``, 1, 2 or 3 each, so that many
    experts -- and so many selected, forced-remote ones -- have 2 and 3 real
    copies."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    copies = torch.ones(num_experts, dtype=torch.int32, device="cpu")
    if layout == "eplb":
        redundant = 8 if num_experts == 384 else 4
        copies[torch.randperm(num_experts, generator=g, device="cpu")[:redundant]] = 2
    elif layout == "mixed":
        copies = torch.randint(
            1, 4, (num_experts,), generator=g, dtype=torch.int32, device="cpu"
        )
    return copies


def _placement_tables(copies, ep, rank, seed):
    """An expert placement over ``ep`` ranks: logical expert ``e`` gets
    ``copies[e]`` physical slots, all slots shuffled; rank ``q`` owns slots
    ``[q * per_rank, (q + 1) * per_rank)``. Returns ``dispatch`` (this rank's
    slot of each expert, -1 where it holds none: forced remote), ``replicas``
    (int32 [experts, max copies]: ``e``'s slots in slot order, -1 padded),
    ``replica_count`` (= ``copies``) and the slot count."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    num_experts = copies.numel()
    num_physical = int(copies.sum())
    per_rank = num_physical // ep
    p2l = torch.repeat_interleave(torch.arange(num_experts, device="cpu"), copies)
    p2l = p2l[torch.randperm(num_physical, generator=g, device="cpu")]
    width = int(copies.max())
    l2p = torch.full((num_experts, width), -1, dtype=torch.int32, device="cpu")
    cnt = torch.zeros(num_experts, dtype=torch.int32, device="cpu")
    for slot, e in enumerate(p2l.tolist()):
        l2p[e, cnt[e]] = slot
        cnt[e] += 1
    dispatch = torch.full((num_experts,), -1, dtype=torch.int32, device="cpu")
    for e in range(num_experts):
        for r in range(int(cnt[e])):
            if rank * per_rank <= l2p[e, r] < (rank + 1) * per_rank:
                dispatch[e] = l2p[e, r]
                break
    return dispatch.cuda(), l2p.cuda(), cnt.cuda(), num_physical


def _placed_reference(ids, dispatch, l2p, cnt, dp_size, dp_rank, num_physical):
    """The physical slots and load counts the placement defines, in torch, and
    the (replica count, replica index) pairs the forced-remote picks of live
    rows took."""
    rows = ids.shape[0]
    live = ids >= 0
    e = ids.clamp(min=0).long()
    token = torch.arange(rows, device=ids.device).long() * dp_size + dp_rank
    hashed = (token * 2654435769) & 0xFFFFFFFF
    count = cnt.long()[e].clamp(min=1)
    replica = hashed.view(rows, 1) % count
    remote = l2p.long()[e, replica]
    local = dispatch.long()[e]
    phys = torch.where(local >= 0, local, remote)
    phys = torch.where(live, phys, ids.long()).to(torch.int32)
    counted = phys[(phys >= 0) & (phys < num_physical)].long()
    load = torch.bincount(counted, minlength=num_physical).to(torch.int32)
    picked = live & (local < 0)
    picks = set(zip(count[picked].tolist(), replica[picked].tolist()))
    return phys, load, picks


# (placement layout, (dp_size, dp_rank), pad 3 rows): the EPLB-like layout, and
# mixed 1/2/3-copy layouts under an even dp_size with an odd rank (odd tokens
# only), an odd dp_size (both parities) and no DP (token = row), so that a
# replica pick other than h % count -- the last replica, the token without the
# hash, h & 1, another multiplier -- writes a different slot somewhere.
_PLACEMENT_CASES = (
    ("eplb", (4, 1), False),
    ("mixed", (8, 7), True),
    ("mixed", (3, 2), False),
    ("mixed", (1, 0), True),
    ("single", (1, 0), False),
)
# Every replica of a 2- and a 3-copy expert is picked by some forced-remote row
# of the cases above, from this many rows on.
_PLACEMENT_PICKS = {(2, 0), (2, 1), (3, 0), (3, 1), (3, 2)}
_PLACEMENT_PICKS_MIN_ROWS = 100


def bench_topk_gating_flydsl_sqrtsoftplus_placement(
    num_experts, topk, num_tokens, kind
):
    """The FlyDSL router with an expert placement (``ExpertPlacement``), through
    ``sqrtsoftplus_topk`` and the public ``aiter.topk_gating_placed``: the
    weights are those without it bit for bit, the ids are the physical slots
    the placement defines and the load counts are theirs; with the record flag
    off, or no load buffer, nothing is counted. From
    ``_PLACEMENT_PICKS_MIN_ROWS`` rows on, the forced-remote rows must have
    picked every replica of a 2- and a 3-copy expert (``_PLACEMENT_PICKS``), so
    that a wrong replica pick cannot pass. Also in a CUDA graph that follows
    the flag, and the time against the unplaced launch. ``kind``: the logits
    (``_sqrtsoftplus_logits``; ``special`` holds NaN and +-Inf rows)."""
    from aiter.ops.flydsl.sqrtsoftplus_topk import (
        ExpertPlacement,
        expert_placement_supported,
        sqrtsoftplus_topk,
    )

    logits = _sqrtsoftplus_logits(kind, num_experts, num_tokens)
    g = torch.Generator(device="cuda").manual_seed(num_tokens + 3)
    bias = torch.randn(num_experts, device="cuda", generator=g) * 0.1
    bad = 0
    picks = set()

    def outputs():
        return (
            torch.full((num_tokens, topk), 7.0, device="cuda"),
            torch.full((num_tokens, topk), 7, dtype=torch.int32, device="cuda"),
        )

    for n, (layout, (dp_size, dp_rank), pad) in enumerate(_PLACEMENT_CASES):
        seed = num_tokens * 16 + n
        dispatch, l2p, cnt, num_physical = _placement_tables(
            _placement_copies(num_experts, layout, seed), 4, dp_rank % 4, seed
        )
        nvr = (
            torch.tensor([max(1, num_tokens - 3)], dtype=torch.int32, device="cuda")
            if pad
            else None
        )
        w_ref, i_ref = outputs()
        sqrtsoftplus_topk(w_ref, i_ref, logits, bias, True, 2.5, nvr)
        phys_ref, load_ref, case_picks = _placed_reference(
            i_ref, dispatch, l2p, cnt, dp_size, dp_rank, num_physical
        )
        picks |= case_picks
        for record, flag in ((True, 1), (True, 0), (False, 0)):
            load = torch.zeros(num_physical, dtype=torch.int32, device="cuda")
            on = torch.tensor([flag], dtype=torch.int32, device="cuda")
            placement = ExpertPlacement(
                dispatch,
                cnt,
                l2p,
                load if record else None,
                on if record else None,
                dp_size,
                dp_rank,
            )
            bad += not expert_placement_supported(placement, logits)
            w, i = outputs()
            sqrtsoftplus_topk(w, i, logits, bias, True, 2.5, nvr, placement)
            bad += not torch.equal(i, phys_ref)
            bad += not torch.equal(w.view(torch.int32), w_ref.view(torch.int32))
            want = load_ref if record and flag else torch.zeros_like(load_ref)
            bad += not torch.equal(load, want)
            # The public entry: the same query answer, ids, weights and counts.
            tables = (logits, bias, dispatch, cnt, l2p)
            entry_kw = {
                "load": load if record else None,
                "record_on": on if record else None,
                "dp_size": dp_size,
                "dp_rank": dp_rank,
                "routed_scaling_factor": 2.5,
                "num_valid_rows": nvr,
            }
            w, i = outputs()
            load.zero_()
            bad += not aiter.topk_gating_placed_supported(w, i, *tables, **entry_kw)
            aiter.topk_gating_placed(w, i, *tables, **entry_kw)
            bad += not torch.equal(i, phys_ref)
            bad += not torch.equal(w.view(torch.int32), w_ref.view(torch.int32))
            bad += not torch.equal(load, want)
    picks_ok = num_tokens < _PLACEMENT_PICKS_MIN_ROWS or _PLACEMENT_PICKS <= picks
    bad += not picks_ok

    # A captured graph (of the public entry) follows the record flag.
    dispatch, l2p, cnt, num_physical = _placement_tables(
        _placement_copies(num_experts, "mixed", 1), 4, 1, 1
    )
    load = torch.zeros(num_physical, dtype=torch.int32, device="cuda")
    on = torch.ones(1, dtype=torch.int32, device="cuda")
    placement = ExpertPlacement(dispatch, cnt, l2p, load, on, 4, 1)
    w, i = outputs()
    entry = (w, i, logits, bias, dispatch, cnt, l2p, load, on, 4, 1, True, 2.5)
    aiter.topk_gating_placed(*entry)
    torch.cuda.synchronize()
    load.zero_()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        aiter.topk_gating_placed(*entry)
    counts = []
    for flag in (1, 0, 1):
        on.fill_(flag)
        graph.replay()
        torch.cuda.synchronize()
        counts.append(int(load.sum()))
    per_pass = num_tokens * topk
    bad += counts != [per_pass, per_pass, 2 * per_pass]

    w, i = outputs()
    _, us_plain = run_perftest(sqrtsoftplus_topk, w, i, logits, bias, True, 2.5)
    on.fill_(1)
    _, us_rec = run_perftest(
        sqrtsoftplus_topk, w, i, logits, bias, True, 2.5, None, placement
    )
    on.fill_(0)
    _, us_off = run_perftest(
        sqrtsoftplus_topk, w, i, logits, bias, True, 2.5, None, placement
    )
    return {
        "E": num_experts,
        "k": topk,
        "T": num_tokens,
        "input": kind,
        "plain us": us_plain,
        "placed+record us": us_rec,
        "placed, record off us": us_off,
        "replica picks": " ".join(f"{c}:{r}" for c, r in sorted(picks) if c > 1),
        "picks ok": picks_ok,
        "bad": bad,
    }


def check_flydsl_sqrtsoftplus_placement_rejects():
    """Calls the placed kernel cannot serve raise ValueError before any launch,
    through ``sqrtsoftplus_topk`` and the public ``aiter.topk_gating_placed``
    (whose ``topk_gating_placed_supported`` says False), and leave the outputs
    untouched: other (experts, top-k) shapes, and placements
    ``expert_placement_supported`` rejects, lazy negative and sparse tables
    included. Nothing is compiled."""
    from aiter.ops.flydsl.sqrtsoftplus_topk import ExpertPlacement, sqrtsoftplus_topk

    def placement(experts, **kw):
        t = {
            "dispatch": torch.full((experts,), -1, dtype=torch.int32, device="cuda"),
            "replica_count": torch.ones(experts, dtype=torch.int32, device="cuda"),
            "replicas": torch.arange(experts, dtype=torch.int32, device="cuda").view(
                experts, 1
            ),
            "load": torch.zeros(experts, dtype=torch.int32, device="cuda"),
            "record_on": torch.ones(1, dtype=torch.int32, device="cuda"),
        }
        t.update(kw)
        return ExpertPlacement(**t)

    cases = []
    # (experts, top-k) the kernel has no build for, placed and recording
    for experts, topk in ((384, 8), (256, 6), (128, 6), (384, 3)):
        cases.append((f"shape {experts}/{topk}", experts, topk, placement(experts)))
    E = 384
    cases += [
        (
            "int64 dispatch",
            E,
            6,
            placement(E, dispatch=torch.full((E,), -1, device="cuda")),
        ),
        (
            "int64 replicas",
            E,
            6,
            placement(E, replicas=torch.zeros(E, 1, dtype=torch.int64, device="cuda")),
        ),
        ("tables for 128 experts", E, 6, placement(128)),
        (
            "cpu tables",
            E,
            6,
            placement(
                E, dispatch=torch.full((E,), -1, dtype=torch.int32, device="cpu")
            ),
        ),
        (
            "non-contiguous replicas",
            E,
            6,
            placement(
                E, replicas=torch.zeros(2, E, dtype=torch.int32, device="cuda").t()
            ),
        ),
        (
            "zero replica columns",
            E,
            6,
            placement(E, replicas=torch.zeros(E, 0, dtype=torch.int32, device="cuda")),
        ),
        ("load without record_on", E, 6, placement(E, record_on=None)),
        ("dp_rank >= dp_size", E, 6, placement(E, dp_size=4, dp_rank=4)),
        ("dp_size 0", E, 6, placement(E, dp_size=0, dp_rank=0)),
    ]
    # Tables whose data_ptr() does not hold their values: a lazy negative view
    # is contiguous int32 (the kernel would read +1 where it means -1), and a
    # sparse one has no strided data at all; both must be rejected, not raise.
    # Only the query and sqrtsoftplus_topk see them as passed: at the registered
    # aiter.topk_gating_placed op, torch's dispatcher handles them before any
    # AITER code runs (as for topk_gating), so the entry call is skipped below.
    unwrapped = len(cases)
    ones = torch.ones(E, dtype=torch.int32, device="cuda")
    for field, table in (
        ("dispatch", ones),
        ("replica_count", ones),
        ("replicas", ones.view(E, 1)),
        ("load", torch.zeros(E, dtype=torch.int32, device="cuda")),
        ("record_on", torch.ones(1, dtype=torch.int32, device="cuda")),
    ):
        cases.append(
            (
                f"_neg_view {field}",
                E,
                6,
                placement(E, **{field: torch._neg_view(table)}),
            )
        )
    for field, table in (("dispatch", -ones), ("replicas", ones.view(E, 1))):
        cases.append(
            (f"sparse {field}", E, 6, placement(E, **{field: table.to_sparse()}))
        )

    def outcome_of(call, *args, **kwargs):
        try:
            call(*args, **kwargs)
            return "no error"
        except ValueError:
            return "ValueError"
        # What a wrong accept raises before or at launch, recorded as a bad row
        # so the table still covers every case: a None table read
        # (AttributeError), a sparse table's data_ptr() or another torch
        # / HIP error (RuntimeError; c10::Error and AcceleratorError are
        # subclasses), a bad argument type or shape (TypeError, IndexError,
        # NotImplementedError). Any other exception stops the test.
        except (
            AttributeError,
            IndexError,
            NotImplementedError,
            RuntimeError,
            TypeError,
        ) as e:
            return type(e).__name__

    rows = []
    for n, (name, experts, topk, pl) in enumerate(cases):
        logits = torch.randn(16, experts, device="cuda").to(torch.bfloat16)
        bias = torch.zeros(experts, device="cuda")
        w = torch.full((16, topk), 7.0, device="cuda")
        i = torch.full((16, topk), 7, dtype=torch.int32, device="cuda")
        outcome = outcome_of(sqrtsoftplus_topk, w, i, logits, bias, True, 1.0, None, pl)
        # The public entry: its query says no, and the call raises.
        entry = (w, i, logits, bias, pl.dispatch, pl.replica_count, pl.replicas)
        entry += (pl.load, pl.record_on, pl.dp_size, pl.dp_rank)
        supported = outcome_of(aiter.topk_gating_placed_supported, *entry)
        if supported == "no error":
            supported = aiter.topk_gating_placed_supported(*entry)
        entry_outcome = "not called"
        if n < unwrapped:
            entry_outcome = outcome_of(aiter.topk_gating_placed, *entry)
        torch.cuda.synchronize()
        untouched = bool((i == 7).all()) and bool((w == 7.0).all())
        rows.append(
            {
                "case": name,
                "outcome": outcome,
                "entry supported": supported,
                "entry outcome": entry_outcome,
                "outputs untouched": untouched,
                "bad": int(
                    outcome != "ValueError"
                    or supported is not False
                    or entry_outcome not in ("ValueError", "not called")
                    or not untouched
                ),
            }
        )
    return rows


def _grouped_round_reference(x, bias, scale):
    weights, ids = biased_grouped_topk_torch(x, bias, 8, True, 8, 4)
    ids, order = ids.sort(dim=-1)
    return weights.gather(1, order) * scale, ids


def _grouped_round_inputs(rows, valid):
    x = torch.randn(rows, 256, device="cuda", dtype=torch.bfloat16)
    # Separate group and expert cutoffs to keep the independent reference
    # insensitive to ties. The unbiased scores still depend on the logits.
    bias = torch.zeros(8, 32, device=x.device, dtype=x.dtype)
    bias[:, :2] = (2 + 2 * torch.arange(8, device=x.device))[:, None]
    count = torch.tensor([valid], device=x.device, dtype=torch.int32)
    return x, bias.flatten(), count


def _grouped_round_buffers(x, pitch):
    shape = (x.shape[0], pitch)
    weights = torch.full(shape, -0.1234567, device=x.device, dtype=torch.float32)
    ids = torch.full(shape, -77, device=x.device, dtype=torch.int32)
    return weights, ids


def _grouped_round(x, bias, count, weights, ids, scale=2.5):
    biased_grouped_topk(x, bias, weights[:, :8], ids[:, :8], 8, 4, True, scale, count)
    return weights, ids


@benchmark()
def bench_grouped_round(rows, pitch):
    # DeepSeek-R1 selects 8 of 256 experts in 4 of 8 groups. The views
    # may be followed by a shared expert and an EP sentinel column.
    torch.manual_seed(4567)
    valid = rows - min(3, rows // 2)
    x, bias, count = _grouped_round_inputs(rows, valid)
    ref, selected = _grouped_round_reference(x[:valid], bias, 2.5)
    buffers = _grouped_round_buffers(x, pitch)
    rounded = os.environ.get("AITER_R1_TOPK_BF16_ROUND") == "1"
    mode = "round" if rounded else "fp32"
    (w, ids), us = run_perftest(lambda: _grouped_round(x, bias, count, *buffers))
    actual, order = ids[:valid, :8].sort(dim=-1)
    assert torch.equal(actual, selected)
    got = w[:valid, :8].gather(1, order)
    # BF16 has at most 2^-8 relative rounding error for normal values.
    err = checkAllclose(ref, got, rtol=4e-3 if rounded else 1e-4, atol=5e-6, msg=mode)
    assert err == 0, f"{mode}: {err:.2%} invalid routed weights"
    assert torch.equal(got, got.bfloat16().float()) == rounded
    assert (w[valid:, :8] == 0).all() and (ids[valid:, :8] == -1).all()
    assert (w[:, 8:] == -0.1234567).all() and (ids[:, 8:] == -77).all()
    nbytes = (
        (valid + 1) * 256 * x.element_size()
        + rows * 8 * (w.element_size() + ids.element_size())
        + count.element_size()
    )
    # Logical sigmoid, bias, group sums and normalization / scaling.
    flops = valid * (5 * 256 + 8 + 7 + 2 * 8)
    return {
        "gfx": get_gfx_runtime(),
        f"{mode} us": us,
        f"{mode} TFLOPS": flops / us / 1e6,
        f"{mode} TB/s": nbytes / us / 1e6,
        f"{mode} err": err,
    }


def _check_grouped_strides(x, bias):
    # Compare independently pitched views with packed rows, including the
    # pad-row stores. The extra row catches a write past a shorter pitch.
    x = x[:4]
    count = torch.tensor([2], device=x.device, dtype=torch.int32)

    def check(logits, b, groups, selected):
        def run(w, ids):
            if b is None:
                grouped_topk(logits, w, ids, groups, selected, True, True, 2.5, count)
            else:
                biased_grouped_topk_hip(
                    logits, b, w, ids, groups, selected, True, 2.5, count
                )

        ref, indices = _grouped_round_buffers(logits, 8)
        run(ref, indices)
        assert (ref[2:] == 0).all() and (indices[2:] == -1).all()
        for wp, ip in ((9, 8), (8, 9)):
            w = ref.new_full((5, wp), -0.1234567)
            ids = indices.new_full((5, ip), -77)
            run(w[:4, :8], ids[:4, :8])
            assert torch.equal(w[:4, :8], ref) and torch.equal(ids[:4, :8], indices)
            assert (w[:, 8:] == -0.1234567).all() and (w[4] == -0.1234567).all()
            assert (ids[:, 8:] == -77).all() and (ids[4] == -77).all()

        return ref, indices

    check(x, bias, 8, 4)  # wave64 opt-sort or wave32 register path
    # Four BF16 elements of offset force the wave32 grouped fallback.
    fallback = check(torch.nn.functional.pad(x, (4, 0))[:, 4:], bias, 8, 4)
    check(x.repeat(1, 2), bias.repeat(2), 1, 1)  # wave32 multi-wave
    check(x, None, 8, 4)  # unbiased grouped
    check(x, None, 1, 1)  # unbiased register
    # 256 tied scores exceed the 64-candidate limit in topk_reg_kernel.
    # Row 1 takes the fallback at a nonzero offset, where the pitches differ.
    tied = x.clone()
    tied[1].zero_()
    check(tied, None, 1, 1)
    return tuple(t.cpu() for t in fallback)


def _check_grouped_views(x, bias):
    # Broadcast and overlapping logit rows are read-only. A single output
    # row does not need a pitch. The trailing bias values are unused.
    for logits, b, pitch in (
        (x, bias[None, :], 8),
        (x[:1].expand(4, -1), bias, 8),
        (x.as_strided((4, 256), (128, 1)), bias, 8),
        (x, torch.nn.functional.pad(bias, (0, 1)), 8),
        (x[:1], bias, 9),
        (x.as_strided((1, 256), (0, 1)), bias, 9),
        (x[:0], bias, 9),
    ):
        ref, ids = _grouped_round_buffers(logits, 8)
        _grouped_round(logits.contiguous(), bias, None, ref, ids)
        w, _ = _grouped_round_buffers(logits, pitch)
        out = torch.empty_like(ids)
        _grouped_round(logits, b, None, w, out)
        assert torch.equal(w[:, :8], ref) and torch.equal(ids, out)
        assert (w[:, 8:] == -0.1234567).all()

    ref, ids = _grouped_round_buffers(x[:2], 8)
    _grouped_round(x[:2], bias, None, ref, ids)
    packed = ref.new_empty((3, 16))
    left, right = packed[:2, :8], packed.view(torch.int32)[:2, 8:]
    _grouped_round(x[:2], bias, None, left, right)
    assert torch.equal(left, ref) and torch.equal(right, ids)
    w, idx = _grouped_round_buffers(x, 9)
    gap = idx[0, 8:9].fill_(1)
    _grouped_round(x, bias, gap, w, idx)
    assert torch.equal(w[0, :8], ref[0]) and torch.equal(idx[0, :8], ids[0])
    assert (w[1:, :8] == 0).all() and (idx[1:, :8] == -1).all() and gap.item() == 1

    if torch.cuda.device_count() > 1:
        other = (x.device.index + 1) % torch.cuda.device_count()
        for route in (biased_grouped_topk, biased_grouped_topk_hip):
            out, indices = _grouped_round_buffers(x[:2], 8)
            with torch.cuda.device(other), torch.cuda.stream(
                torch.cuda.default_stream(other)
            ):
                route(x[:2], bias, out, indices, 8, 4, True, 2.5)
                assert torch.cuda.current_device() == other
            assert torch.equal(out, ref) and torch.equal(indices, ids)


def _grouped_round_samples(rounded):
    torch.manual_seed(4567)
    x, bias, count = _grouped_round_inputs(64, 64)
    bias.normal_(std=0.01)
    w, ids = _grouped_round_buffers(x, 9)
    _grouped_round(x, bias, count, w, ids)
    assert torch.equal(w[:, :8], w[:, :8].bfloat16().float()) == rounded
    fallback = _check_grouped_strides(x, bias)
    _check_grouped_views(x, bias)

    y, idx = _grouped_round_buffers(x, 9)
    torch.compile(_grouped_round, backend="inductor", fullgraph=True)(
        x, bias, count, y, idx
    )
    assert torch.equal(y, w) and torch.equal(idx, ids)
    samples = [(w[:, :8].cpu(), ids[:, :8].cpu()), fallback]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _grouped_round(x, bias, count, y, idx, 1.3125)
    for valid in (64, 13, 0):
        count.fill_(valid)
        x.normal_()
        graph.replay()
        _grouped_round(x, bias, count, w, ids, 1.3125)
        assert torch.equal(y, w) and torch.equal(idx, ids)
        assert (y[:, 8] == -0.1234567).all() and (idx[:, 8] == -77).all()
        assert (y[valid:, :8] == 0).all() and (idx[valid:, :8] == -1).all()
        samples.append((w[:, :8].cpu(), ids[:, :8].cpu()))

    # Supported controls stay FP32. Mixed dtypes are checked separately.
    controls = []
    for logits, b, groups, selected, norm, k, scale in (
        (x.half(), bias.half(), 8, 4, True, 8, 2.5),
        (x.repeat(1, 2), bias.repeat(2), 8, 4, True, 8, 2.5),
        (x, bias, 8, 2, True, 8, 2.5),
        (x, bias, 4, 4, True, 8, 2.5),
        (x, bias, 8, 4, False, 8, 2.5),
        (x, bias, 8, 4, True, 4, 2.5),
        (x, bias, 8, 4, True, 8, -1.25),
    ):
        biased_grouped_topk(
            logits, b, w[:, :k], ids[:, :k], groups, selected, norm, scale
        )
        assert not torch.equal(w[:, :k], w[:, :k].bfloat16().float())
        controls.append((w[:, :k].cpu(), ids[:, :k].cpu()))
    return samples, controls


def _mixed_grouped_call(device, flag, logits_dtype, bias_dtype, error_path):
    import resource

    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with open(error_path, "w") as err:
        os.dup2(err.fileno(), 2)
    os.environ["AITER_R1_TOPK_BF16_ROUND"] = flag
    torch.cuda.set_device(device)
    x, bias, _ = _grouped_round_inputs(1, 1)
    w, ids = _grouped_round_buffers(x, 8)
    biased_grouped_topk_hip(
        x.to(logits_dtype), bias.to(bias_dtype), w, ids, 8, 4, True, 2.5
    )


def _check_mixed_grouped_dtypes():
    # The native grouped path aborts on mixed dtypes. Dropping either BF16
    # check would let the rounded specialization bypass that rejection.
    ctx = get_context("spawn")
    pairs = ((torch.float16, torch.bfloat16), (torch.bfloat16, torch.float32))
    for flag, (logits, bias) in itertools.product(("0", "1"), pairs):
        with tempfile.NamedTemporaryFile() as err:
            child = ctx.Process(
                target=_mixed_grouped_call,
                args=(torch.cuda.current_device(), flag, logits, bias, err.name),
            )
            child.start()
            child.join(120)
            if child.is_alive():
                child.kill()
                child.join()
                raise TimeoutError(f"Mixed Top-K timed out: {flag}, {logits}, {bias}")
            message = err.read().decode(errors="replace")
            assert child.exitcode == -signal.SIGABRT and (
                "Mixed bias dtype requires the register top-k path" in message
            ), (flag, logits, bias, child.exitcode, message)


def _other_grouped_mode(rounded, device):
    os.environ["AITER_R1_TOPK_BF16_ROUND"] = "1" if rounded else "0"
    torch.cuda.set_device(device)
    return _grouped_round_samples(rounded)


def check_grouped_round():
    # HIP caches the selection on first use. Run the other precision in a
    # fresh interpreter and compare identical inputs without changing this one.
    enabled = os.environ.get("AITER_R1_TOPK_BF16_ROUND") == "1"
    here = _grouped_round_samples(enabled)
    with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as pool:
        other = pool.submit(
            _other_grouped_mode, not enabled, torch.cuda.current_device()
        ).result()
    (fp, control), (rounded, unchanged) = (other, here) if enabled else (here, other)
    for (w, ids), (y, idx) in zip(fp, rounded):
        assert torch.equal(y.view(torch.int32), w.bfloat16().float().view(torch.int32))
        assert torch.equal(ids, idx)
    for (w, ids), (y, idx) in zip(control, unchanged):
        assert torch.equal(w, y) and torch.equal(ids, idx)
    _check_mixed_grouped_dtypes()


def _m31_pair(x, w, bias, weights, ids, scale=1.0, nvr=None):
    from aiter.tuned_gemm import tgemm

    logits = tgemm.mm(x, w, None, otype=torch.bfloat16)
    aiter.topk_gating(
        weights,
        ids,
        logits,
        bias,
        need_renorm=True,
        routed_scaling_factor=scale,
        score_func="sigmoid",
        num_valid_rows=nvr,
    )
    return logits


def _check_m31_rounding():
    """Near ties where scalar conversion of the split sum changed the top four."""
    from aiter.ops.flydsl.moe_front_gfx1250 import flydsl_moe_router_topk

    torch.manual_seed(701)
    w = (torch.randn(16, 128, 6144, device="cuda") / math.sqrt(6144)).bfloat16()
    bias = torch.rand(16, 128, device="cuda") * 0.001
    for b in bias:
        b -= (
            (torch.randperm(128, device="cuda").float() + 1).log()
            * 0.16
            / math.log(128)
        )
    x = torch.empty(89, 6144, dtype=torch.bfloat16, device="cuda").normal_()
    rw = torch.empty(89, 4, dtype=torch.float32, device="cuda")
    ri = torch.empty_like(rw, dtype=torch.int32)
    bad = torch.zeros((), dtype=torch.int64, device="cuda")
    for i in range(512):
        x.normal_()
        j = i % 16
        _m31_pair(x, w[j], bias[j], rw, ri)
        for chains in (1, 2):
            weights, ids = flydsl_moe_router_topk(x, w[j], bias[j], 4, 8, chains=chains)
            bad += (ids != ri).sum()
            bad += (weights.view(torch.int32) != rw.view(torch.int32)).sum()
    assert bad.item() == 0, "split-K BF16 rounding changed routing"


@benchmark()
def bench_m31_router(rows, scale):
    from aiter.ops.flydsl.moe_front_gfx1250 import (
        flydsl_moe_router_topk,
        router_group_counts_shape,
    )

    torch.manual_seed(7919 * rows)
    x = torch.randn(rows, 6144, device="cuda").bfloat16()
    w = (torch.randn(128, 6144, device="cuda") * 0.02).bfloat16()
    bias = torch.randn(128, device="cuda", dtype=torch.float32) * 0.05
    rw = torch.empty(rows, 4, device="cuda", dtype=torch.float32)
    ri = torch.empty_like(rw, dtype=torch.int32)
    tw = torch.empty_like(rw)
    ti = torch.empty_like(ri)

    def run(nvr=None, counts=None):
        return flydsl_moe_router_topk(
            x,
            w,
            bias,
            4,
            8,
            routed_scaling_factor=scale,
            topk_weights=tw,
            topk_ids=ti,
            num_valid_rows=nvr,
            group_counts=counts,
        )

    def pair():
        return _m31_pair(x, w, bias, rw, ri, scale)

    def check(valid, counts=None):
        nvr = (
            None
            if valid == rows
            else torch.tensor([valid], dtype=torch.int32, device="cuda")
        )
        logits = _m31_pair(x, w, bias, rw, ri, scale, nvr)
        tw.fill_(float("nan"))
        ti.fill_(-2)
        run(nvr, counts)
        assert torch.equal(ri, ti) and torch.equal(
            rw.view(torch.int32), tw.view(torch.int32)
        )
        assert (ti[valid:] == -1).all() and (tw[valid:] == 0).all()
        # Independently recompute the unbiased scores of the winning experts.
        scores = logits[:valid].float().sigmoid().gather(1, ri[:valid].long())
        ref = scores * (scale / scores.sum(1, keepdim=True).clamp_min(1e-20))
        err = checkAllclose(ref, tw[:valid], rtol=2e-6, atol=1e-7, msg="M3.1 router")
        assert err == 0
        return err

    err = check(rows)
    _, pair_us = run_perftest(pair, testGraph=True)
    _, us = run_perftest(run, testGraph=True)
    check(rows - 2)
    counts = torch.full(
        router_group_counts_shape(rows), -1, device="cuda", dtype=torch.int32
    )
    check(rows - 2, counts)
    padded = torch.full((counts.size(0) * 8, 4), 128, dtype=torch.int64, device="cuda")
    padded[: rows - 2] = ri[: rows - 2]
    group = padded.view(-1, 32)
    hist = torch.zeros(counts.size(0), 129, dtype=torch.int32, device="cuda")
    hist.scatter_add_(1, group, torch.ones_like(group, dtype=torch.int32))
    assert torch.equal(hist[:, :128], counts)
    # Equal logits within and across lanes, then many scores saturated at 1.
    bias.zero_()
    w[1:].copy_(w[0:1].expand_as(w[1:]))
    check(rows)
    w.normal_(std=1.2)
    check(rows)
    nbytes = 2 * (x.numel() + w.numel()) + 4 * (bias.numel() + tw.numel() + ti.numel())
    return {
        "gfx": get_gfx_runtime(),
        "pair us": pair_us,
        "fused us": us,
        "GEMM TFLOPS": 2 * rows * 128 * 6144 / us / 1e6,
        "TB/s": nbytes / us / 1e6,
        "err": err,
    }


def check_m31_router(num_tokens):
    from aiter.ops.flydsl.moe_front_gfx1250 import router_split_k

    def split(m, n=128, k=6144, dtype=torch.bfloat16):
        return router_split_k(m, n, k, str(dtype), str(torch.bfloat16))

    assert all(split(m) is None for m in (0, 7, 121, 16384))
    assert split(64, n=64) is None and split(64, k=4096) is None
    assert split(64, dtype=torch.float16) is None
    rows = [m for m in num_tokens if split(m) == 8]
    if not rows:
        raise ValueError(
            "m31-router requires an M3.1 BF16 split-K 8 tuned row in [8, 120]"
        )
    if 89 in rows:
        _check_m31_rounding()
    results = [bench_m31_router(m, s) for m in rows for s in (1.0, 2.0)]
    aiter.logger.info(
        "M3.1 router (markdown)\n%s", pd.DataFrame(results).to_markdown(index=False)
    )


def main():
    arch = get_gfx_runtime()
    if arch not in SUPPORTED_GFX:
        aiter.logger.warning("topk_gating unsupported on %s; skipping", arch)
        return

    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="config input of test",
    )
    parser.add_argument(
        "--num-experts",
        type=str2tuple,
        default=[64, 128, 256, 384],
        help="Comma-separated list of number of experts (default: 64,128,256,384). "
        "The softmax section also sweeps 512,640 so CI hits those prefill_n paths.",
    )
    parser.add_argument(
        "--num-tokens",
        type=str2tuple,
        default=[16384, 4096, 2048, 1024, 256, 64, 1],
        help="Comma-separated list of number of tokens "
        "(default: 16384,4096,2048,1024,256,64,1)",
    )
    parser.add_argument(
        "--topk",
        type=str2tuple,
        default=[1, 2, 4, 6, 8],
        help="Comma-separated list of topk values (default: 1,2,4,6,8)",
    )
    parser.add_argument(
        "-d",
        "--dtype",
        type=str2Dtype,
        nargs="*",
        default=[torch.float16, torch.bfloat16, torch.float32],
        help="Comma-separated list of dtypes: fp16, bf16, fp32 (default: fp16,bf16,fp32)",
    )
    parser.add_argument(
        "--section",
        "--score-func",
        dest="section",
        type=lambda s: [x.strip() for x in s.split(",")],
        default=[
            "sigmoid",
            "rounded-grouped",
            "softplus",
            "softmax",
            "nan",
            "ties",
            "eplb",
            "shared",
            "pad-rows",
            "unaligned",
            "flydsl-sqrtsoftplus",
            "flydsl-sqrtsoftplus-scale",
            "flydsl-sqrtsoftplus-device",
            "flydsl-sqrtsoftplus-placement",
            "flydsl-sqrtsoftplus-placement-rejects",
        ],
        help="Comma-separated list of sections to run: "
        "sigmoid,biased-sigmoid,rounded-grouped,softplus,softmax,nan,ties,eplb,shared,pad-rows,"
        "unaligned,flydsl-sqrtsoftplus,flydsl-sqrtsoftplus-scale,"
        "flydsl-sqrtsoftplus-device,flydsl-sqrtsoftplus-placement,"
        "flydsl-sqrtsoftplus-placement-rejects,m31-router "
        "(default: all except biased-sigmoid and m31-router). "
        "Sigmoid, softplus and softmax are named after score functions; nan, ties, "
        "eplb, pad-rows and unaligned "
        "each sweep all score functions. --score-func is a deprecated alias.",
    )
    args = parser.parse_args()

    def to_list(x):
        return x if isinstance(x, (list, tuple)) else [x]

    num_experts_list = to_list(args.num_experts)
    num_tokens_list = to_list(args.num_tokens)
    topk_list = to_list(args.topk)
    # str2Dtype returns a tuple for comma-separated values within one argument.
    dtype_list = [dtype for value in args.dtype for dtype in to_list(value)]
    sections = args.section
    if sections == ["rounded-grouped"] and torch.bfloat16 not in dtype_list:
        parser.error("--section rounded-grouped requires bf16 in --dtype")
    run_rounded = "rounded-grouped" in sections and torch.bfloat16 in dtype_list
    if run_rounded and (not num_tokens_list or min(num_tokens_list) <= 0):
        parser.error("--section rounded-grouped requires positive --num-tokens")

    failed_sections: list[str] = []

    if "m31-router" in sections:
        if arch == "gfx1250":
            check_m31_router(num_tokens_list)
        else:
            aiter.logger.warning("m31-router requires gfx1250, skipping")

    # -- topk_sigmoid --------------------------------------------------
    if "sigmoid" in sections:
        sigmoid_dtypes = [d for d in dtype_list if d != torch.float32]
        sigmoid_configs = list(
            itertools.product(
                num_experts_list, num_tokens_list, topk_list, sigmoid_dtypes
            )
        )
        df = [bench_topk_sigmoid(*cfg) for cfg in sigmoid_configs]
        df = pd.DataFrame(df)
        aiter.logger.info(
            "topk_sigmoid summary (markdown):\n%s", df.to_markdown(index=False)
        )
        errors = df[(df["fused score_err"] > 0.01) | (df["fused idx_err"] > 0.01)]
        if len(errors) > 0:
            print(f"\nERROR: {len(errors)} sigmoid config(s) had errors > 1%!")
            print(errors.to_string(index=False))
            failed_sections.append("sigmoid")

    if run_rounded:
        check_grouped_round()
        results = [
            bench_grouped_round(*case)
            for case in itertools.product(num_tokens_list, (8, 9, 10))
        ]
        aiter.logger.info(
            "Grouped Top-K weight precision (markdown):\n%s",
            pd.DataFrame(results).to_markdown(index=False),
        )

    # -- gfx1250 caller-owned biased sigmoid: Triton versus HIP -------------
    # The Triton kernel keeps the wave32 tie order, which wave64 HIP does not.
    if "biased-sigmoid" in sections and get_gfx_runtime() not in (
        "gfx1250",
        "gfx1250-strict",
    ):
        aiter.logger.warning("biased-sigmoid needs gfx1250; skipping")
    elif "biased-sigmoid" in sections:
        biased_configs = list(
            itertools.product(
                [e for e in num_experts_list if e in (512, 768, 896, 900, 1024)],
                num_tokens_list,
                [k for k in topk_list if k in (4, 8, 16)],
                [d for d in dtype_list if d == torch.bfloat16],
                [False, True],
            )
        )
        if not biased_configs:
            raise ValueError(
                "biased-sigmoid requires bf16, E in {512,768,896,900,1024}, "
                "and K in {4,8,16}"
            )
        df = [bench_biased_grouped_sigmoid(*cfg) for cfg in biased_configs]
        df = pd.DataFrame(df)
        aiter.logger.info(
            "biased_grouped_topk sigmoid summary (markdown):\n%s",
            df.to_markdown(index=False),
        )
        errors = df[(df["triton weight_err"] > 2e-5) | (df["triton id_err"] != 0.0)]
        if len(errors) > 0:
            print(f"\nERROR: {len(errors)} biased-sigmoid config(s) mismatched HIP!")
            print(errors.to_string(index=False))
            failed_sections.append("biased-sigmoid")

    # -- topk_softplus ---------------------------------------------------
    if "softplus" in sections:
        softplus_configs = list(
            itertools.product(num_experts_list, num_tokens_list, topk_list, dtype_list)
        )
        df = [bench_topk_softplus(*cfg) for cfg in softplus_configs]
        df = pd.DataFrame(df)
        aiter.logger.info(
            "topk_softplus summary (markdown):\n%s", df.to_markdown(index=False)
        )
        errors = df[
            (df["fused err"] > 0.01) | (df["fused max_weight_err"] > _WEIGHT_TOL)
        ]
        if len(errors) > 0:
            print(f"\nERROR: {len(errors)} softplus config(s) had errors!")
            print(errors.to_string(index=False))
            failed_sections.append("softplus")

    # -- topk_softmax: topk_gating (fused) vs topk_softmax (vLLM) --------
    if "softmax" in sections:
        softmax_experts = list(
            dict.fromkeys([*num_experts_list, *_SOFTMAX_PREFILL_N_EXPERTS])
        )
        softmax_configs = list(
            itertools.product(
                softmax_experts, num_tokens_list, topk_list, dtype_list, [False, True]
            )
        )
        df = [
            bench_topk_softmax(E, T, k, dt, renormalize=rn)
            for E, T, k, dt, rn in softmax_configs
        ]
        df = pd.DataFrame(df)
        aiter.logger.info(
            "topk_softmax summary (markdown):\n%s", df.to_markdown(index=False)
        )
        errors = df[
            (df["fused err"] > 0.01)
            | (df["vllm err"] > 0.01)
            | (df["fused max_weight_err"] > _WEIGHT_TOL)
            | (df["vllm max_weight_err"] > _WEIGHT_TOL)
        ]
        if len(errors) > 0:
            print(f"\nERROR: {len(errors)} softmax config(s) had errors!")
            print(errors.to_string(index=False))
            failed_sections.append("softmax")

    # -- topk_gating NaN/Inf robustness -----------------------------------
    if "nan" in sections:
        nan_dtypes = [d for d in dtype_list if d != torch.float32]
        nan_configs = list(
            itertools.product(
                num_experts_list,
                num_tokens_list,
                topk_list,
                ["sqrtsoftplus", "sigmoid", "softmax"],
                nan_dtypes,
            )
        )
        df = [bench_topk_gating_nan(*cfg) for cfg in nan_configs]
        df = pd.DataFrame(df)
        aiter.logger.info(
            "topk_gating NaN/Inf robustness summary (markdown):\n%s",
            df.to_markdown(index=False),
        )
        errors = df[
            (df["fused err"] > 0)
            | (df["nan_leak"])
            | (df["inf_leak"])
            | (~df["starved ok"])
            | (~df["finite min ok"])
        ]
        if len(errors) > 0:
            print(
                f"\nERROR: {len(errors)} nan config(s) failed "
                f"(err>0, nan/inf leak, a mis-weighted starved row, or a lost "
                f"finite -FLT_MAX expert)!"
            )
            print(errors.to_string(index=False))
            failed_sections.append("nan")

    # -- topk_gating exact-tie handling ------------------------------------
    if "ties" in sections:
        tie_configs = list(
            itertools.product(
                num_experts_list,
                num_tokens_list,
                topk_list,
                ["sqrtsoftplus", "sigmoid", "softmax"],
                dtype_list,
            )
        )
        df = [bench_topk_gating_ties(*cfg) for cfg in tie_configs]
        df = pd.DataFrame(df)
        aiter.logger.info(
            "topk_gating exact-tie summary (markdown):\n%s",
            df.to_markdown(index=False),
        )
        errors = df[
            (df["fused err"] > 0)
            | (df["dup ids"] > 0)
            | (df["renorm err"] > _WEIGHT_TOL)
        ]
        if len(errors) > 0:
            print(f"\nERROR: {len(errors)} tie config(s) failed!")
            print(errors.to_string(index=False))
            failed_sections.append("ties")

    # -- topk_gating EP load balance (fake-eplb balance logits) -------------
    if "eplb" in sections:
        eplb_configs = [
            cfg
            for cfg in itertools.product(
                num_experts_list,
                num_tokens_list,
                topk_list,
                ["sqrtsoftplus", "sigmoid", "softmax"],
                dtype_list,
            )
            if cfg[0] % _EPLB_EP_SIZE == 0
        ]
        # Experts are sharded across ranks, so only counts divisible by the EP
        # size can run. If the caller picked none that qualify (e.g. --section
        # eplb --num-experts 2) there is nothing to measure, and an empty frame
        # has none of the columns the checks below index.
        if not eplb_configs:
            print(
                f"SKIP: eplb needs num_experts divisible by {_EPLB_EP_SIZE}, "
                f"none of {num_experts_list} qualify"
            )
        else:
            df = [bench_topk_gating_eplb(*cfg) for cfg in eplb_configs]
            df = pd.DataFrame(df)
            aiter.logger.info(
                "topk_gating fake-eplb EP balance summary (markdown):\n%s",
                df.to_markdown(index=False),
            )
            errors = df[
                (df["fused err"] > 0)
                | (df["dup ids"] > 0)
                | (df["ep max share"] > df["ref ep max share"] + 0.05)
                | (df["renorm err"] > _WEIGHT_TOL)
            ]
            if len(errors) > 0:
                print(f"\nERROR: {len(errors)} eplb config(s) failed!")
                print(errors.to_string(index=False))
                failed_sections.append("eplb")

    # -- shared-expert suffix: topk_gating vs the legacy fused-sigmoid launcher
    if "shared" in sections:
        df = pd.DataFrame([bench_topk_gating_shared(*cfg) for cfg in _SHARED_CONFIGS])
        aiter.logger.info(
            "topk_gating shared-expert summary (markdown):\n%s",
            df.to_markdown(index=False),
        )
        errors = df[
            (df["fused err"] > 0)
            | (df["fused max_weight_err"] > _WEIGHT_TOL)
            | (df["fused shared_err"] > df["dtype"].map(_SHARED_ATOL))
            | (~df["fused ids_kept"])
            | (df["legacy err"].fillna(0) > 0.01)
            | (df["legacy max_weight_err"].fillna(0) > _WEIGHT_TOL)
            | (~df["legacy ids_kept"].fillna(True).astype(bool))
        ]
        if len(errors) > 0:
            print(f"\nERROR: {len(errors)} shared-expert config(s) failed!")
            print(errors.to_string(index=False))
            failed_sections.append("shared")

    # -- num_valid_rows: pad rows routed to -1, real rows untouched ----------
    if "pad-rows" in sections:
        pad_configs = list(
            itertools.product(
                num_experts_list,
                num_tokens_list,
                topk_list,
                ["sqrtsoftplus", "sigmoid", "softmax"],
                dtype_list,
            )
        )
        df = pd.DataFrame([bench_topk_gating_pad_rows(*cfg) for cfg in pad_configs])
        aiter.logger.info(
            "topk_gating pad-rows summary (markdown):\n%s", df.to_markdown(index=False)
        )
        errors = df[df["pad bad"] > 0]
        if len(errors) > 0:
            print(f"\nERROR: {len(errors)} pad-rows config(s) failed!")
            print(errors.to_string(index=False))
            failed_sections.append("pad-rows")

    # -- unaligned logits / bias: scalar loads route as the vector loads -----
    # Every T: the gfx1250 single-wave kernels (vector loads at E=384) take any
    # token count, so the section runs the whole --num-tokens list.
    if "unaligned" in sections:
        unaligned_configs = list(
            itertools.product(
                num_experts_list,
                num_tokens_list,
                topk_list,
                ["sqrtsoftplus", "sigmoid", "softmax"],
                dtype_list,
            )
        )
        df = pd.DataFrame(
            [bench_topk_gating_unaligned(*cfg) for cfg in unaligned_configs]
        )
        aiter.logger.info(
            "topk_gating unaligned summary (markdown):\n%s",
            df.to_markdown(index=False),
        )
        errors = df[df["unaligned bad"] > 0]
        if len(errors) > 0:
            print(f"\nERROR: {len(errors)} unaligned config(s) failed!")
            print(errors.to_string(index=False))
            failed_sections.append("unaligned")

    # -- FlyDSL sqrtsoftplus router vs HIP, bit for bit (gfx950 only) --------
    # Fixed shapes: the two router geometries the FlyDSL kernel serves.
    if "flydsl-sqrtsoftplus" in sections:
        if get_gfx_runtime() != "gfx950":
            print("SKIP: flydsl-sqrtsoftplus needs gfx950")
        else:
            df = pd.DataFrame(
                [
                    bench_topk_gating_flydsl_sqrtsoftplus(E, k, T, kind)
                    for (E, k), T, kind in itertools.product(
                        _FLYDSL_SQRTSOFTPLUS_SHAPES,
                        _FLYDSL_SQRTSOFTPLUS_TOKENS,
                        ("random", "ties", "special"),
                    )
                ]
            )
            aiter.logger.info(
                "topk_gating FlyDSL sqrtsoftplus vs HIP (markdown):\n%s",
                df.to_markdown(index=False),
            )
            errors = df[(df["bad"] > 0) | (~df["flydsl taken"])]
            if len(errors) > 0:
                print(f"\nERROR: {len(errors)} flydsl-sqrtsoftplus config(s) failed!")
                print(errors.to_string(index=False))
                failed_sections.append("flydsl-sqrtsoftplus")

    # -- FlyDSL sqrtsoftplus router: special routed_scaling_factor, one build --
    if "flydsl-sqrtsoftplus-scale" in sections:
        if get_gfx_runtime() != "gfx950":
            print("SKIP: flydsl-sqrtsoftplus-scale needs gfx950")
        else:
            df = pd.DataFrame(
                [
                    bench_topk_gating_flydsl_sqrtsoftplus_scale(E, k, T, renorm)
                    for (E, k), T, renorm in itertools.product(
                        _FLYDSL_SQRTSOFTPLUS_SHAPES, (1, 18, 256), (True, False)
                    )
                ]
            )
            aiter.logger.info(
                "topk_gating FlyDSL sqrtsoftplus scale sweep vs HIP (markdown):\n%s",
                df.to_markdown(index=False),
            )
            errors = df[(df["bad"] > 0) | (df["builds"] != 1)]
            if len(errors) > 0:
                print(
                    f"\nERROR: {len(errors)} flydsl-sqrtsoftplus-scale config(s) failed!"
                )
                print(errors.to_string(index=False))
                failed_sections.append("flydsl-sqrtsoftplus-scale")

    # -- FlyDSL sqrtsoftplus router: tensors on another GPU than the current one
    if "flydsl-sqrtsoftplus-device" in sections:
        if torch.cuda.device_count() < 2:
            print("SKIP: flydsl-sqrtsoftplus-device needs 2 GPUs")
        elif get_gfx_runtime() != "gfx950":
            print("SKIP: flydsl-sqrtsoftplus-device needs gfx950")
        else:
            df = pd.DataFrame(
                [
                    bench_topk_gating_flydsl_sqrtsoftplus_device(E, k, T)
                    for (E, k), T in itertools.product(
                        _FLYDSL_SQRTSOFTPLUS_SHAPES, (1, 18, 256)
                    )
                ]
            )
            aiter.logger.info(
                "topk_gating FlyDSL sqrtsoftplus cross-device vs HIP (markdown):\n%s",
                df.to_markdown(index=False),
            )
            errors = df[df["bad"] > 0]
            if len(errors) > 0:
                print(
                    f"\nERROR: {len(errors)} flydsl-sqrtsoftplus-device config(s) failed!"
                )
                print(errors.to_string(index=False))
                failed_sections.append("flydsl-sqrtsoftplus-device")

    # -- FlyDSL sqrtsoftplus router with an expert placement (EPLB) ---------
    if "flydsl-sqrtsoftplus-placement-rejects" in sections:
        # Rejected before any build: runs on any GPU with FlyDSL.
        df = pd.DataFrame(check_flydsl_sqrtsoftplus_placement_rejects())
        aiter.logger.info(
            "FlyDSL sqrtsoftplus placement rejects (markdown):\n%s",
            df.to_markdown(index=False),
        )
        if (df["bad"] > 0).any():
            print(df[df["bad"] > 0].to_string(index=False))
            failed_sections.append("flydsl-sqrtsoftplus-placement-rejects")

    if "flydsl-sqrtsoftplus-placement" in sections:
        if get_gfx_runtime() != "gfx950":
            print("SKIP: flydsl-sqrtsoftplus-placement needs gfx950")
        else:
            df = pd.DataFrame(
                [
                    bench_topk_gating_flydsl_sqrtsoftplus_placement(E, k, T, kind)
                    for (E, k), T, kind in itertools.product(
                        _FLYDSL_SQRTSOFTPLUS_SHAPES,
                        (1, 5, 100, 600, 1024, 4096),
                        ("ties", "special"),
                    )
                ]
            )
            aiter.logger.info(
                "topk_gating FlyDSL sqrtsoftplus with an expert placement "
                "(markdown):\n%s",
                df.to_markdown(index=False),
            )
            errors = df[df["bad"] > 0]
            if len(errors) > 0:
                print(
                    f"\nERROR: {len(errors)} flydsl-sqrtsoftplus-placement "
                    "config(s) failed!"
                )
                print(errors.to_string(index=False))
                failed_sections.append("flydsl-sqrtsoftplus-placement")

    if failed_sections:
        print(
            f"FAIL: correctness regression in section(s): {', '.join(failed_sections)}",
            file=sys.stderr,
        )
        sys.exit(1)
    else:
        print("All topk_gating benchmarks passed!")


if __name__ == "__main__":
    main()
