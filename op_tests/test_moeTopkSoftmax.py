# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# ruff: noqa: N999  camelCase module name kept: renaming would break the test
# selection lists and FILE_TIMES bookkeeping that reference this path.

import argparse

import pandas as pd
import torch

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx
from aiter.test_common import (
    benchmark,
    checkAllclose,
    perftest,
    run_perftest,
)

torch.set_default_device("cuda")
torch.set_printoptions(sci_mode=False)


@perftest(num_iters=2, num_warmup=1)
def test_nofuse(
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
):
    gating_output = torch.nn.functional.softmax(
        gating_output.float(),
        dim=-1,
    )
    topk_weights, topk_ids = gating_output.topk(
        k=topk,
        dim=-1,
        largest=True,
        sorted=True,
    )

    if renormalize:
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)

    return topk_weights, topk_ids.to(dtypes.i32)


@perftest()
def test_fuse(
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
):
    # hidden_states = torch.empty(gating_output.shape, dtype=dtypes.fp32, device=gating_output.device)
    # from aiter.fused_moe import fused_topk
    # return fused_topk(hidden_states, gating_output, topk, renormalize)

    M, _expert = gating_output.shape
    topk_weights = torch.empty_strided(
        (M, topk), (topk + 10, 1), dtype=dtypes.fp32, device=gating_output.device
    )
    topk_ids = torch.empty_strided(
        (M, topk), (topk + 10, 1), dtype=dtypes.i32, device=gating_output.device
    )
    token_expert_indicies = torch.empty_strided(
        (M, topk), (topk + 10, 1), dtype=dtypes.i32, device=gating_output.device
    )
    aiter.topk_softmax(
        topk_weights,
        topk_ids,
        token_expert_indicies,
        gating_output,
        renormalize,
    )
    return topk_weights, topk_ids


@perftest()
def test_asm(
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
):
    M, _expert = gating_output.shape
    topk_weights = torch.empty_strided(
        (M, topk), (topk + 10, 1), dtype=dtypes.fp32, device=gating_output.device
    )
    topk_ids = torch.empty_strided(
        (M, topk), (topk + 10, 1), dtype=dtypes.i32, device=gating_output.device
    )
    token_expert_indicies = torch.empty_strided(
        (M, topk), (topk + 10, 1), dtype=dtypes.i32, device=gating_output.device
    )
    aiter.topk_softmax_asm(
        topk_weights,
        topk_ids,
        token_expert_indicies,
        gating_output,
        renormalize,
    )
    del token_expert_indicies  # Not used. Will be used in the future.
    return topk_weights, topk_ids


def ref_topk_ids(gating, topk):
    # The kernels select on the fp32 gating logits and pick the lower expert id
    # on an exact tie, so routing is deterministic. torch.topk leaves tie order
    # unspecified; a stable descending sort keeps the lower id first.
    return torch.argsort(gating.float(), dim=-1, descending=True, stable=True)[:, :topk]


def asm_supported(dtype, E, topk):
    return (
        (E, topk)
        in [(128, 4), (128, 6), (128, 8), (256, 6), (256, 8), (384, 8), (640, 8)]
        and dtype in [dtypes.bf16, dtypes.fp32]
        and get_gfx() in ["gfx942", "gfx950"]
    )


@benchmark()
def test_topk_softmax(dtype, token, E, topk, renormalize=True):
    gating_output = torch.randn((token, E + 10), dtype=dtype, device="cuda")
    # making gating_output as strided tensor for testing
    gating_output = gating_output[:, :E]
    _, _avg_a = test_nofuse(gating_output, topk, renormalize)
    ids_ref = ref_topk_ids(gating_output, topk)
    probs = torch.softmax(gating_output.float(), dim=-1)

    func_dict = {"hip": test_fuse, "asm": test_asm}
    ret = {}
    for tag, func in func_dict.items():
        if tag == "asm" and not asm_supported(dtype, E, topk):
            continue
        gating_output = gating_output.contiguous() if tag == "asm" else gating_output
        (topk_weights, topk_ids), us = func(gating_output, topk, renormalize)
        topk_ids = topk_ids.to(dtypes.i32)
        # A duplicated tied id still matches on value, so check uniqueness too.
        s = topk_ids.sort(dim=-1).values
        invalid = (s[:, 1:] == s[:, :-1]).any(dim=-1) | (s[:, 0] < 0) | (s[:, -1] >= E)
        checkAllclose(
            invalid.to(dtypes.fp32),
            torch.zeros_like(invalid, dtype=dtypes.fp32),
            rtol=0,
            atol=0,
            tol_err_ratio=0,
            msg=f"{tag} topk_ids unique and in range",
        )
        # The lower-id tie rule is part of the contract, so one wrong id fails too.
        # The asm kernel ranks fp32 logits a few ulp apart after rounding, so it
        # may swap two distinct logits that close; exact ties must still match.
        g = gating_output.float()
        x_ref = g.gather(1, ids_ref)
        x_got = g.gather(1, topk_ids.long().clamp(0, E - 1))
        gap = (x_got - x_ref).abs()
        u = torch.finfo(torch.float32).eps / 2
        near = (gap > 0) & (gap <= 4 * u * torch.maximum(x_got.abs(), x_ref.abs()))
        wrong = (topk_ids != ids_ref) & ~near
        checkAllclose(
            wrong.to(dtypes.fp32),
            torch.zeros_like(wrong, dtype=dtypes.fp32),
            rtol=0,
            atol=0,
            tol_err_ratio=0,
            msg=f"{tag} topk_ids",
        )
        w_ref = probs.gather(1, ids_ref)
        if renormalize:
            w_ref = w_ref / w_ref.sum(dim=-1, keepdim=True)
        ret[f"{tag} err"] = checkAllclose(
            w_ref, topk_weights, msg=f"{tag} topk_weights"
        )
        ret[f"{tag} us"] = us
    return ret


def run_tie_checks(E=128, topk=8, tokens=64):
    """Both kernels must pick the lower expert id on an exact tie, so the same
    gating row routes to the same experts on every run."""
    # Four distinct values, so every row ties at the k-th score.
    gating = torch.randint(0, 4, (tokens, E)).to(dtypes.bf16)
    # Every expert tied: the lowest ids win.
    gating[0] = 1.0
    # Seven clear winners at the highest ids, then the rest tied at 0: the last
    # pick is expert 0, the tied expert furthest from the winners.
    gating[1] = 0.0
    gating[1, E - (topk - 1) :] = torch.arange(topk - 1, 0, -1).to(dtypes.bf16)
    expected = ref_topk_ids(gating, topk).to(dtypes.i32)
    assert expected[0].tolist() == list(range(topk))
    assert expected[1].tolist() == list(range(E - (topk - 1), E)) + [0]

    funcs = {"hip": test_fuse}
    if asm_supported(dtypes.bf16, E, topk):
        funcs["asm"] = test_asm
    for tag, func in funcs.items():
        (_, ids), _ = func(gating.contiguous(), topk, True)
        bad = (ids.to(dtypes.i32) != expected).any(dim=-1)
        assert not bad.any(), (
            f"{tag}: {int(bad.sum())} of {tokens} tied rows do not pick the "
            "lower expert id"
        )
    aiter.logger.info("tie checks passed: %s pick the lower id on ties", list(funcs))


# this function test a value/index pair, like the output of a topk function
# w.r.t a target dim
def check_topk_softmax_allclose(
    ref_val,
    ref_idx,
    tar_val,
    tar_idx,
    scores,
    bias,
    target_dim=-1,  # last dim by default
    target_dim_len=-1,  # the dim could be larger than ref/tar val dim length. if -1, then same size as
    sort_before_compare=True,  # this is useful when we don't care about the absolute position of the val/idx
    rtol=1e-2,
    atol=1e-2,
    tol_err_ratio=0.05,
    msg="",
    printNum=8,
    printLog=True,
):
    from aiter import logger

    # first let's sort the index in case
    if sort_before_compare:
        # NOTE: need add bias before sorting
        _, _r_sorted_idx = torch.sort(
            ref_val
            + bias.repeat(ref_val.shape[0], 1).gather(-1, ref_idx.to(dtype=torch.int64))
        )
        _, _t_sorted_idx = torch.sort(
            tar_val
            + bias.repeat(ref_val.shape[0], 1).gather(-1, tar_idx.to(dtype=torch.int64))
        )
        r_val = ref_val.gather(target_dim, _r_sorted_idx)
        t_val = tar_val.gather(target_dim, _t_sorted_idx)
        r_idx = ref_idx.gather(target_dim, _r_sorted_idx)
        t_idx = tar_idx.gather(target_dim, _t_sorted_idx)
    else:
        r_val = ref_val
        t_val = tar_val
        r_idx = ref_idx
        t_idx = tar_idx

    if target_dim_len < 0:
        target_dim_len = ref_val.shape[target_dim]

    assert target_dim_len >= ref_val.shape[target_dim]

    original_shape = list(ref_val.shape)
    original_shape[target_dim] = target_dim_len

    is_close_v = torch.isclose(r_val, t_val, rtol=rtol, atol=atol)
    is_close_i = torch.isclose(r_idx, t_idx)  # use high resolution for index

    scores_for_choice = scores.view(original_shape)
    if bias is not None:
        scores_for_choice = scores_for_choice + bias.unsqueeze(0)

    if is_close_v.all():
        if printLog:
            logger.info(
                f"{msg}[check_topk_softmax_allclose/value {atol=} {rtol=} \033[32mpassed~\033[0m]"
            )

        if is_close_i.all():
            if printLog:
                logger.info(
                    f"{msg}[check_topk_softmax_allclose/index \033[32mpassed~\033[0m]"
                )
            return 0
        else:
            # this case there must be some duplicate value, and due to compare order, index maybe different
            mask = ~(is_close_i)
            mismatch_r = scores_for_choice.gather(-1, r_idx.to(dtype=torch.int64))[mask]
            mismatch_t = scores_for_choice.gather(-1, t_idx.to(dtype=torch.int64))[mask]

            # if index mismatch, the the index pointed value must be the same
            # below we are checking such case
            is_close_dup_i = torch.isclose(mismatch_r, mismatch_t, rtol=rtol, atol=atol)

            if not is_close_dup_i.all():
                # this check should contain same index mask bool tensor, otherwise something wrong
                num = mask.sum()
                printNum = min(printNum, num)
                percent = (num / r_val.numel()).item()
                logger.info(
                    f"""{msg}[check_topk_softmax_allclose/index \033[32mfailed~\033[0m]"""
                )
                for i_row in range(r_idx.shape[0]):
                    for i_col in range(r_idx.shape[1]):
                        if r_idx[i_row, i_col] != t_idx[i_row, i_col]:
                            sr = scores_for_choice[i_row, r_idx[i_row, i_col]]
                            st = scores_for_choice[i_row, t_idx[i_row, i_col]]
                            torch.isclose(sr, st, rtol=rtol, atol=atol)
                            logger.info(
                                f"{msg} [{i_row}x{i_col}], r:{r_idx[i_row, i_col]}->{sr}, t:{t_idx[i_row, i_col]}->{st}"
                            )
                return 1

            else:
                if printLog:
                    logger.info(
                        f"{msg}[check_topk_softmax_allclose/index(duplicated) \033[32mpassed~\033[0m]"
                    )
                return 0

    else:
        mask = ~is_close_v
        num = mask.sum()
        printNum = min(printNum, num)
        percent = (num / r_val.numel()).item()
        if not printLog:
            return percent
        r_msked = r_val[mask]
        t_msked = t_val[mask]
        delta = (r_msked - t_msked).abs()
        if percent > tol_err_ratio:
            logger.info(
                f"""{msg}[check_topk_softmax_allclose.value {atol=} {rtol=} \033[31mfailed!\033[0m]
    ref  : {r_msked[:printNum]}
    tar  : {t_msked[:printNum]}
    delta:
           {delta[:printNum]}"""
            )
        return percent


@aiter.test_common.benchmark()
def test_biased_grouped_topk(
    token,
    expert,
    group,
    topk,
    topk_group,
    need_renorm,
    dtype,
    scale_factor=1.0,
    num_iters=101,
    num_warmup=2,
    gating_output=None,
    bias_dtype=None,
):
    ret = {}
    if gating_output is None:
        gating_output = torch.randn((token, expert), dtype=dtype)
    correction_bias = torch.randn((expert,), dtype=bias_dtype or dtype)

    (w_ref, id_ref, score_ref), us_ref = run_perftest(
        aiter.biased_grouped_topk_torch,
        gating_output,
        correction_bias,
        topk,
        need_renorm,
        group,
        topk_group,
        True,  # return score
        num_iters=2,
        num_warmup=1,
    )
    w_ref = w_ref * scale_factor
    w_aiter = torch.empty_strided((token, topk), (topk + 10, 1), dtype=dtypes.fp32)
    id_aiter = torch.empty_strided((token, topk), (topk + 10, 1), dtype=dtypes.i32)
    _, us_aiter = run_perftest(
        aiter.biased_grouped_topk_hip,
        gating_output,
        correction_bias,
        w_aiter,
        id_aiter,
        group,
        topk_group,
        need_renorm,
        scale_factor,
        num_iters=num_iters,
        num_warmup=num_warmup,
    )

    # use a special function to check result. The HIP topk may using sort algorithm
    # ... which will make the result order unpredictable
    err = check_topk_softmax_allclose(
        w_ref,
        id_ref,
        w_aiter,
        id_aiter,
        score_ref,
        correction_bias,
        target_dim_len=expert,
        msg=f"[golden vs aiter]:{us_ref:>8.2f} us vs {us_aiter:>8.2f} us......",
    )
    id_ref, _ref = torch.sort(id_ref)
    id_aiter, _aiter = torch.sort(id_aiter)
    w_ref = w_ref.gather(1, _ref)
    w_aiter = w_aiter.gather(1, _aiter)
    # print(f'  {id_ref=}')
    # print(f'{id_aiter=}')
    # print(f'  {w_ref=}')
    # print(f'{w_aiter=}')
    # err = checkAllclose(w_ref, w_aiter, msg="topk_weights [golden vs aiter]")
    # checkAllclose(
    #     id_ref,
    #     id_aiter,
    #     msg=f"topk_ids     [golden vs aiter]:{us_ref:>8.2f} us vs {us_aiter:>8.2f} us......",
    # )
    ret["us_aiter"] = us_aiter
    ret["err_aiter"] = err
    # return {"err": err, "us": us_aiter}

    if expert // group <= 32:
        w_sglang = torch.empty_strided((token, topk), (topk + 10, 1), dtype=dtypes.fp32)
        id_sglang = torch.empty_strided((token, topk), (topk + 10, 1), dtype=dtypes.i32)
        _, us_sglang = run_perftest(
            aiter.moe_fused_gate,
            gating_output,
            correction_bias,
            w_sglang,
            id_sglang,
            group,
            topk_group,
            topk,
            0,
            scale_factor,
        )

        w_sglang = _[0]
        id_sglang = _[1]

        id_sglang, _sglang = torch.sort(id_sglang)
        w_sglang = w_sglang.gather(1, _sglang)
        ret["us_sglang"] = us_sglang

        # print(f"{w_ref=}")
        # print(f"{w_sglang=}")
        # print(f"{id_ref=}")
        # print(f"{id_sglang=}")

        err = checkAllclose(w_ref, w_sglang, msg="topk_weights [golden vs sglang]")
        checkAllclose(
            id_ref,
            id_sglang,
            msg=f"topk_ids     [aiter vs sglang]:{us_aiter:>8.2f} us vs {us_sglang:>8.2f} us......",
        )
        ret["err_sglang"] = err
    return ret


@benchmark()
def test_grouped_topk_stable(
    token,
    expert,
    topk,
    dtype,
    mode,
    need_renorm,
    pattern,
    strided_output,
    num_expert_group=1,
    topk_group=1,
    bias_dtype=None,
    strided_input=False,
    unaligned_input=False,
):
    mode_id = {"biased": 0, "sigmoid": 1, "softmax": 2}[mode]
    pattern_id = {
        "random": 0,
        "all_equal": 1,
        "sixteen_way_tie": 2,
        "one_finite": 3,
        "all_nan": 4,
        "masked_scores": 5,
        "all_zero_sigmoid": 6,
        "thirty_two_way_tie": 7,
        "forty_way_tie": 8,
    }[pattern]
    torch.manual_seed(
        5632 + token * 17 + expert * 3 + topk + mode_id * 1009 + pattern_id * 101
    )
    gating = torch.randn((token, expert), dtype=dtype)
    bias = (torch.randn(expert) * 0.05).to(dtype)
    if pattern == "all_equal":
        gating.zero_()
        bias.zero_()
    elif pattern in ("sixteen_way_tie", "thirty_two_way_tie"):
        gating.fill_(-4)
        gating[:, -(16 if pattern == "sixteen_way_tie" else 32) :] = 0
        bias.zero_()
    elif pattern == "one_finite":
        gating.zero_()
        bias.fill_(-torch.inf)
        bias[2] = 0
    elif pattern == "all_nan":
        gating.fill_(torch.nan)
        bias.zero_()
    elif pattern == "masked_scores":
        if token != 2 or expert not in (128, 256) or mode != "biased":
            raise AssertionError("masked_scores requires biased token=2, E=128 or 256")
        gating.zero_()
        bias.fill_(-torch.inf)
        bias[:3] = 0
        # Row 0 previously entered the candidate fast path with 64 staged
        # values, while row 1 entered fallback with 65. Both must now emit the
        # same three valid experts followed by inert fillers.
        gating[0, 64:] = torch.nan
        gating[1, 65:] = torch.nan
    elif pattern == "all_zero_sigmoid":
        if mode == "softmax":
            raise AssertionError("all_zero_sigmoid is not a softmax pattern")
        gating.fill_(-100)
        bias.zero_()
    elif pattern == "forty_way_tie":
        # More tied candidates than a wave32 lane keeps in one register slot,
        # fewer than the 64 the register paths stage.
        gating.fill_(-4)
        hot = torch.rand((token, expert)).argsort(dim=1)[:, :40]
        gating.scatter_(1, hot, 0.0)
        bias.zero_()

    # The reference below reads gating and bias as they are here.
    run_gating, run_bias = gating, bias
    if strided_input:
        # Rows of a wider buffer, as a fused projection leaves the logits.
        backing = torch.empty((token, expert + 128), dtype=dtype)
        run_gating = backing[:, 64 : 64 + expert]
        run_gating.copy_(gating)
    if bias_dtype is not None:
        run_bias = bias.to(bias_dtype)
    if unaligned_input:
        # One element past an aligned base, with a pitch of whole quads.
        flat = torch.empty(token * (expert + 4) + 1, dtype=dtype)
        run_gating = flat[1:].view(token, expert + 4)[:, :expert]
        run_gating.copy_(gating)
        run_bias = torch.cat([run_bias.new_zeros(1), run_bias])[1:]

    def make_output(dtype):
        if strided_output:
            return torch.empty_strided((token, topk), (topk + 10, 1), dtype=dtype)
        return torch.empty((token, topk), dtype=dtype)

    w = make_output(dtypes.fp32)
    ids = make_output(dtypes.i32)
    if mode == "biased":
        _, us = run_perftest(
            aiter.biased_grouped_topk_hip,
            run_gating,
            run_bias,
            w,
            ids,
            num_expert_group,
            topk_group,
            need_renorm,
            2.5,
            num_iters=2,
            num_warmup=1,
        )
    else:
        _, us = run_perftest(
            aiter.grouped_topk,
            run_gating,
            w,
            ids,
            num_expert_group,
            topk_group,
            need_renorm,
            mode == "softmax",
            2.5,
            num_iters=2,
            num_warmup=1,
        )

    degenerate_patterns = {
        "one_finite",  # Only one selectable expert; remaining slots must be inert.
        "all_nan",  # No selectable expert.
        "masked_scores",  # Same row result across candidate fast path and fallback.
        "all_zero_sigmoid",  # Zero renorm denominator must produce finite zero weights.
    }
    if pattern in degenerate_patterns:
        invalid_ids = int(((ids < 0) | (ids >= expert)).sum().item())
        sorted_ids = ids.sort(dim=-1).values
        duplicate_ids = int((sorted_ids[:, 1:] == sorted_ids[:, :-1]).sum().item())
        expected_w = torch.zeros_like(w)
        if pattern == "one_finite":
            if mode != "biased":
                raise AssertionError("one_finite requires biased mode")
            expected_w[:, 0] = 2.5
            wrong_first_id = int((ids[:, 0] != 2).sum().item())
        elif pattern == "masked_scores":
            expected_w[:, :3] = 2.5 / 3 if need_renorm else 1.25
            wrong_first_id = int(
                (ids[:, :3] != torch.arange(3, dtype=ids.dtype)).sum().item()
            )
        else:
            wrong_first_id = 0
        weight_err = checkAllclose(
            w,
            expected_w,
            rtol=0,
            # The grouped wave64 path (opt_sort) renormalizes with rcp(sum).
            atol=0 if num_expert_group == 1 else 1e-6,
            tol_err_ratio=0,
            msg=f"{mode}/{pattern}: degenerate weights",
        )
        err = invalid_ids + duplicate_ids + wrong_first_id + int(weight_err != 0)
        if err:
            raise AssertionError(
                f"{mode}/{pattern}: invalid={invalid_ids}, duplicates={duplicate_ids}, "
                f"winner={wrong_first_id}, weight_err={weight_err}"
            )
    else:
        if num_expert_group != 1:
            raise AssertionError("the padded legacy reference needs one expert group")
        # Pad until ceil(E / 64) leaves AITER_TOPK_REG_LAUNCH_EPLS, so the reference is LDS;
        # every E a wave32 EPL covers lies in one of those ranges.
        padded = expert + 4
        while -(-padded // 64) in (2, 3, 4, 6, 8, 14, 16, 32):
            padded += 4
        legacy_gating = torch.full((token, padded), -torch.inf, dtype=dtype)
        legacy_gating[:, :expert] = gating
        legacy_bias = torch.full((padded,), -torch.inf, dtype=dtype)
        legacy_bias[:expert] = bias
        legacy_w = make_output(dtypes.fp32)
        legacy_ids = make_output(dtypes.i32)
        if mode == "biased":
            aiter.biased_grouped_topk_hip(
                legacy_gating,
                legacy_bias,
                legacy_w,
                legacy_ids,
                1,
                1,
                need_renorm,
                2.5,
            )
        else:
            aiter.grouped_topk(
                legacy_gating,
                legacy_w,
                legacy_ids,
                1,
                1,
                need_renorm,
                mode == "softmax",
                2.5,
            )
        padding_ids = int(((legacy_ids < 0) | (legacy_ids >= expert)).sum().item())
        id_err = checkAllclose(
            ids,
            legacy_ids,
            rtol=0,
            atol=0,
            tol_err_ratio=0,
            msg=f"{mode}/{pattern}: ordered ids",
        )
        weight_bit_errors = int(
            (
                w.contiguous().view(torch.int32)
                != legacy_w.contiguous().view(torch.int32)
            )
            .sum()
            .item()
        )
        err = padding_ids + int(id_err != 0) + weight_bit_errors
        if err:
            raise AssertionError(
                f"{mode}/{pattern}: padding_ids={padding_ids}, id_err={id_err}, "
                f"weight_bit_errors={weight_bit_errors}"
            )

    return {"err": err, "us": us}


@benchmark()
def test_grouped_topk_zero_renorm(path):
    token, topk = 1, 8
    expert = 260 if path == "lds" else 256
    gating = torch.full((token, expert), -100, dtype=dtypes.bf16)
    w = torch.empty((token, topk), dtype=dtypes.fp32)
    ids = torch.empty((token, topk), dtype=dtypes.i32)

    if path == "lds":
        _, us = run_perftest(
            aiter.grouped_topk,
            gating,
            w,
            ids,
            1,
            1,
            True,
            False,
            2.5,
            num_iters=2,
            num_warmup=1,
        )
    else:
        bias = torch.zeros(expert, dtype=dtypes.bf16)
        _, us = run_perftest(
            aiter.biased_grouped_topk_hip,
            gating,
            bias,
            w,
            ids,
            8,
            4,
            True,
            2.5,
            num_iters=2,
            num_warmup=1,
        )

    err = checkAllclose(
        w,
        torch.zeros_like(w),
        rtol=0,
        atol=0,
        tol_err_ratio=0,
        msg=f"{path}: zero renorm",
    )
    if err or not torch.isfinite(w).all().item():
        raise AssertionError(f"{path}: zero renorm produced {w}")
    return {"err": err, "us": us}


@benchmark()
def test_grouped_topk_group_shapes(
    token, expert, group, topk_group, topk, mode, finite_groups=None
):
    torch.manual_seed(7 + expert * 13 + group * 5 + topk)
    gating = torch.randn((token, expert), dtype=dtypes.fp32)
    bias = torch.zeros(expert, dtype=dtypes.fp32)
    if mode == "biased":
        bias = torch.randn(expert, dtype=dtypes.fp32) * 0.05
    if finite_groups is not None:
        # Only the first groups are selectable, so the group picks run out of
        # finite scores before topk_group.
        bias[finite_groups * (expert // group) :] = -torch.inf
    w = torch.empty((token, topk), dtype=dtypes.fp32)
    ids = torch.empty((token, topk), dtype=dtypes.i32)
    if mode == "biased":
        w_ref, id_ref, scores = aiter.biased_grouped_topk_torch(
            gating, bias, topk, True, group, topk_group, True
        )
        _, us = run_perftest(
            aiter.biased_grouped_topk_hip,
            gating,
            bias,
            w,
            ids,
            group,
            topk_group,
            True,
            1.0,
            num_iters=2,
            num_warmup=1,
        )
    else:
        w_ref, id_ref = aiter.grouped_topk_torch(
            gating, topk, True, group, topk_group, mode
        )
        scores = gating.softmax(-1) if mode == "softmax" else gating.sigmoid()
        _, us = run_perftest(
            aiter.grouped_topk,
            gating,
            w,
            ids,
            group,
            topk_group,
            True,
            mode == "softmax",
            1.0,
            num_iters=2,
            num_warmup=1,
        )
    err = check_topk_softmax_allclose(
        w_ref,
        id_ref,
        w,
        ids,
        scores,
        bias,
        target_dim_len=expert,
        tol_err_ratio=0,
        msg=f"{mode} E={expert} G={group}: ",
    )
    if err or not torch.isfinite(w).all().item():
        raise AssertionError(
            f"{mode} E={expert} G={group} topk_group={topk_group} topk={topk}: "
            f"err={err}, non-finite weights={int((~torch.isfinite(w)).sum().item())}"
        )
    return {"err": err, "us": us}


@benchmark()
def test_grouped_topk(
    token,
    expert,
    group,
    topk,
    topk_group,
    need_renorm,
    dtype,
    scale_factor=1.0,
    scoring_func="softmax",
):
    gating_output = torch.randn((token, expert), dtype=dtype)

    (w_ref, id_ref), us_ref = run_perftest(
        aiter.grouped_topk_torch,
        gating_output,
        topk,
        need_renorm,
        group,
        topk_group,
        scoring_func,
        num_iters=2,
        num_warmup=1,
    )
    w_ref = w_ref * scale_factor
    w_aiter = torch.empty_strided((token, topk), (topk + 10, 1), dtype=dtypes.fp32)
    id_aiter = torch.empty_strided((token, topk), (topk + 10, 1), dtype=dtypes.i32)
    is_softmax = scoring_func == "softmax"
    _, us_aiter = run_perftest(
        aiter.grouped_topk,
        gating_output,
        w_aiter,
        id_aiter,
        group,
        topk_group,
        need_renorm,
        is_softmax,
        scale_factor,
    )
    id_ref, _ref = torch.sort(id_ref)
    id_aiter, _aiter = torch.sort(id_aiter)
    err = checkAllclose(
        w_ref.gather(1, _ref),
        w_aiter.gather(1, _aiter),
        msg="topk_weights [golden vs aiter]",
    )
    checkAllclose(
        id_ref,
        id_aiter,
        msg=f"topk_ids     [golden vs aiter]:{us_ref:>8.2f} us vs {us_aiter:>8.2f} us......",
    )

    return {"err": err, "us": us_aiter}


@perftest(num_iters=2, num_warmup=1)
def test_nofuse_shared(
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    num_shared_experts: int,
):
    """Reference implementation with shared experts using PyTorch."""
    num_routing_experts = gating_output.size(-1) - num_shared_experts

    # Split routing and shared expert logits
    routing_logits = gating_output[:, :num_routing_experts]
    shared_logits = gating_output[:, num_routing_experts:]

    # Process routing experts with softmax + topk
    routing_probs = torch.nn.functional.softmax(routing_logits.float(), dim=-1)
    topk_weights_routing, topk_indices = routing_probs.topk(
        k=topk, dim=-1, largest=True, sorted=True
    )

    if renormalize:
        topk_weights_routing = topk_weights_routing / topk_weights_routing.sum(
            dim=-1, keepdim=True
        )

    # Process shared experts with sigmoid
    shared_weights = torch.sigmoid(shared_logits.float())

    # Concatenate routing and shared weights
    topk_weights = torch.cat([topk_weights_routing, shared_weights], dim=-1)

    return topk_weights, topk_indices.to(dtypes.i32)


@perftest()
def test_fuse_shared(
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    num_shared_experts: int,
):
    """AITER kernel with shared experts."""
    M = gating_output.shape[0]
    total_output_size = topk + num_shared_experts

    topk_weights = torch.empty_strided(
        (M, total_output_size),
        (total_output_size + 10, 1),
        dtype=dtypes.fp32,
        device=gating_output.device,
    )
    topk_ids = torch.empty_strided(
        (M, topk), (topk + 10, 1), dtype=dtypes.i32, device=gating_output.device
    )
    token_expert_indicies = torch.empty_strided(
        (M, topk), (topk + 10, 1), dtype=dtypes.i32, device=gating_output.device
    )

    aiter.topk_softmax(
        topk_weights,
        topk_ids,
        token_expert_indicies,
        gating_output,
        renormalize,
        num_shared_experts,
        "sigmoid",
    )

    return topk_weights, topk_ids


@benchmark()
def test_topk_softmax_shared_experts(
    dtype, token, num_routing_experts, num_shared_experts, topk, renormalize=True
):
    """Test topk_softmax with shared expert sigmoid scoring."""
    num_experts = num_routing_experts + num_shared_experts
    gating_output = torch.randn((token, num_experts + 10), dtype=dtype, device="cuda")
    gating_output = gating_output[:, :num_experts]

    # Reference (PyTorch)
    (topk_weights_ref, topk_ids_ref), us_ref = test_nofuse_shared(
        gating_output, topk, renormalize, num_shared_experts
    )

    # AITER kernel
    (topk_weights_aiter, topk_ids_aiter), us_aiter = test_fuse_shared(
        gating_output, topk, renormalize, num_shared_experts
    )

    ret = {}

    # Split routing and shared weights for comparison
    routing_weights_ref = topk_weights_ref[:, :topk]
    routing_weights_aiter = topk_weights_aiter[:, :topk]

    # Check routing weights (sort by indices first for fair comparison)
    id_ref_sorted, _ref = torch.sort(topk_ids_ref)
    id_aiter_sorted, _aiter = torch.sort(topk_ids_aiter)
    w_ref_sorted = routing_weights_ref.gather(1, _ref)
    w_aiter_sorted = routing_weights_aiter.gather(1, _aiter)

    ret["routing_err"] = checkAllclose(
        w_ref_sorted, w_aiter_sorted, msg="routing_weights [ref vs aiter]"
    )
    checkAllclose(id_ref_sorted, id_aiter_sorted, msg="routing_ids [ref vs aiter]")

    # Check shared weights
    if num_shared_experts > 0:
        shared_weights_ref = topk_weights_ref[:, topk:]
        shared_weights_aiter = topk_weights_aiter[:, topk:]
        ret["shared_err"] = checkAllclose(
            shared_weights_ref,
            shared_weights_aiter,
            msg=f"shared_weights [ref vs aiter]: {us_ref:>8.2f} us vs {us_aiter:>8.2f} us",
        )

    ret["us_ref"] = us_ref
    ret["us_aiter"] = us_aiter
    ret["speedup"] = us_ref / us_aiter if us_aiter > 0 else 0

    return ret


parser = argparse.ArgumentParser(
    formatter_class=argparse.RawTextHelpFormatter,
    description="config input of test",
)
parser.add_argument(
    "-d",
    "--dtype",
    type=dtypes.str2Dtype,
    choices=[dtypes.d_dtypes["fp32"], dtypes.d_dtypes["bf16"]],
    nargs="*",
    metavar="{fp32, bf16}",
    default=[dtypes.d_dtypes["fp32"], dtypes.d_dtypes["bf16"]],
    help="""Data type.
    e.g.: -d bf16""",
)
parser.add_argument(
    "-e",
    "--expert",
    type=int,
    nargs="*",
    default=[128, 256],
    help="""Number of experts.
    e.g.: -e 64""",
)
parser.add_argument(
    "-t",
    "--token",
    type=int,
    # choices=l_token,
    nargs="*",
    default=[
        1,
        2,
        5,
        8,
        16,
        32,
        64,
        128,
        256,
        512,
        1024,
        2048,
        4096,
        10000,
        16384,
        65536,
        163840,
    ],
    help="""Number of tokens.
    e.g.: -t 64""",
)
parser.add_argument(
    "-k",
    type=int,
    default=8,
    help="""Number of topk.
    e.g.: -k 8""",
)
parser.add_argument(
    "-i",
    "--iters",
    type=int,
    default=101,
    help="""Number of timed iterations per measurement (grouped/biased topk).
    Raise this to reduce per-measurement noise.
    e.g.: -i 500""",
)
parser.add_argument(
    "-w",
    "--warmup",
    type=int,
    default=2,
    help="""Number of warmup iterations before timing (grouped/biased topk).
    Raise this to stabilize GPU clocks for latency-bound (small-token) shapes.
    e.g.: -w 50""",
)

args = parser.parse_args()

df = []
for dtype in args.dtype:
    for e in args.expert:
        for m in args.token:
            ret = test_topk_softmax(dtype, m, e, args.k)
            df.append(ret)
df = pd.DataFrame(df)
df_md = df.to_markdown(index=False)
aiter.logger.info("moeTopkSoftmax summary (markdown):\n%s", df_md)
run_tie_checks()

df = []
for token in args.token:
    # DeepSeek-R1
    topk = 8
    group = 8
    topk_group = 4
    expert = 256
    dtype = dtypes.bf16
    need_renorm = True
    ret = test_biased_grouped_topk(
        token,
        expert,
        group,
        topk,
        topk_group,
        need_renorm,
        dtype,
        num_iters=args.iters,
        num_warmup=args.warmup,
    )
    df.append(ret)
df = pd.DataFrame(df)
df_md = df.to_markdown(index=False)
aiter.logger.info("moeTopkSoftmax_biased_grouped_topk summary (markdown):\n%s", df_md)

df = []
for token in args.token:
    # Kimi-K2.5 shapes
    topk = 8
    group = 1
    topk_group = 1
    expert = 384
    dtype = dtypes.bf16
    need_renorm = True
    ret = test_biased_grouped_topk(
        token,
        expert,
        group,
        topk,
        topk_group,
        need_renorm,
        dtype,
        scale_factor=2.827,
        num_iters=args.iters,
        num_warmup=args.warmup,
    )
    df.append(ret)
df = pd.DataFrame(df)
df_md = df.to_markdown(index=False)
aiter.logger.info(
    "moeTopkSoftmax_biased_grouped_topk_kimi_k25 summary (markdown):\n%s", df_md
)

df = []
for token in args.token:
    # Kimi-K3 fused MoE-front router: logits are a row-strided slice of the
    # fused [gate_up | experts | routed] buffer, not a standalone tensor
    gate_up_width, num_experts, routed_width = 1536, 896, 3584
    fused_front_width = gate_up_width + num_experts + routed_width
    backing = torch.randn((token, fused_front_width), dtype=dtypes.bf16)
    gating_output = backing[:, gate_up_width : gate_up_width + num_experts]
    # stride(0) is the thing under test. Do not also assert non-contiguity:
    # at token=1 the row stride is unreachable, so the slice is contiguous.
    assert gating_output.stride(0) == fused_front_width
    ret = test_biased_grouped_topk(
        token,
        num_experts,
        1,  # group
        16,  # topk
        1,  # topk_group
        True,  # need_renorm
        dtypes.bf16,
        gating_output=gating_output,
        num_iters=args.iters,
        num_warmup=args.warmup,
    )
    df.append(ret)
df = pd.DataFrame(df)
df_md = df.to_markdown(index=False)
aiter.logger.info(
    "moeTopkSoftmax_biased_grouped_topk_kimi_k3_strided summary (markdown):\n%s",
    df_md,
)

df = []
for token in args.token:
    for scoring_func in ["softmax", "sigmoid"]:
        # DeepSeek-R1
        topk = 8
        group = 8
        topk_group = 4
        expert = 256
        dtype = dtypes.bf16
        need_renorm = True
        ret = test_grouped_topk(
            token,
            expert,
            group,
            topk,
            topk_group,
            need_renorm,
            dtype,
            scale_factor=1.5,
            scoring_func=scoring_func,
        )
        df.append(ret)
df = pd.DataFrame(df)
df_md = df.to_markdown(index=False)
aiter.logger.info("moeTopkSoftmax_grouped_topk summary (markdown):\n%s", df_md)

# Register-resident path: G=1 and E on the EPL whitelist. Token list is kept
# small so CI time stays bounded. Odd stride (rowVec2=false) is one extra case.
reg_tokens = [1, 128]
df = []
for token in reg_tokens:
    for expert, topk, dtype, bias_dtype in (
        (128, 4, dtypes.bf16, None),
        (128, 32, dtypes.fp32, None),
        (2048, 32, dtypes.bf16, None),
        # gfx1250 runs the multi-wave kernel (E = 128 * waves); Kimi-K3's FP32 bias.
        (896, 17, dtypes.bf16, dtypes.fp32),
    ):
        ret = test_biased_grouped_topk(
            token,
            expert,
            1,
            topk,
            1,
            True,
            dtype,
            num_iters=args.iters,
            num_warmup=args.warmup,
            bias_dtype=bias_dtype,
        )
        df.append(ret)
df = pd.DataFrame(df)
df_md = df.to_markdown(index=False)
aiter.logger.info(
    "moeTopkSoftmax_reg_biased_grouped_topk summary (markdown):\n%s", df_md
)

# Compare regular register cases with the LDS path and cover degenerate rows
# where the register fallback must produce unique, inert expert slots.
stable_cases = [
    (1, 128, 8, dtypes.bf16, "biased", True, "random", False),
    (1, 256, 8, dtypes.bf16, "biased", True, "random", False),  # GLM-5.2 router
    (1, 2048, 8, dtypes.bf16, "biased", True, "random", False),
    (1, 256, 8, dtypes.bf16, "biased", True, "all_equal", False),
    (1, 256, 8, dtypes.bf16, "biased", True, "sixteen_way_tie", False),
    (1, 256, 8, dtypes.bf16, "biased", False, "sixteen_way_tie", False),
    (1, 256, 8, dtypes.fp32, "biased", True, "thirty_two_way_tie", True),
    (1, 256, 8, dtypes.fp32, "biased", False, "thirty_two_way_tie", False),
    # topk > 8 with n_cand == 16: the unrolled rank tier, serial renorm loop.
    (1, 256, 16, dtypes.bf16, "biased", True, "sixteen_way_tie", False),
    # EPL == 8 (E=512), the BALLOT_SLOTS boundary, with a 32-way tie.
    (1, 512, 8, dtypes.fp32, "biased", True, "thirty_two_way_tie", False),
    # topk == AITER_TOPK_REG_MIN_TOPK, so n_cand < 8 leaves dead lanes in the rank and renorm.
    (1, 256, 4, dtypes.bf16, "biased", True, "random", False),
    # Odd EPL with a tail (E=192) and a masked last round (E=200).
    (1, 192, 8, dtypes.bf16, "biased", True, "random", False),
    (1, 200, 8, dtypes.bf16, "biased", True, "random", False),
    (1, 256, 8, dtypes.bf16, "sigmoid", True, "random", False),
    (1, 256, 8, dtypes.bf16, "sigmoid", True, "sixteen_way_tie", False),
    (1, 256, 8, dtypes.bf16, "sigmoid", False, "sixteen_way_tie", False),
    (1, 256, 8, dtypes.bf16, "softmax", True, "random", False),
    (1, 256, 8, dtypes.bf16, "softmax", True, "sixteen_way_tie", False),
    (1, 256, 8, dtypes.bf16, "softmax", False, "sixteen_way_tie", False),
    (128, 256, 8, dtypes.bf16, "biased", True, "random", True),
    (128, 256, 8, dtypes.bf16, "sigmoid", True, "random", True),
    (128, 256, 8, dtypes.bf16, "softmax", False, "random", True),
    (1, 256, 8, dtypes.bf16, "biased", True, "one_finite", False),
    (1, 256, 32, dtypes.bf16, "biased", True, "one_finite", False),
    (2, 128, 8, dtypes.bf16, "biased", True, "masked_scores", True),
    (2, 128, 8, dtypes.bf16, "biased", False, "masked_scores", False),
    # wave64 opt_sort path (DeepSeek-style routing).
    (2, 256, 8, dtypes.bf16, "biased", True, "masked_scores", False, 8, 4),
    (1, 256, 8, dtypes.bf16, "biased", True, "all_nan", False),
    (1, 256, 8, dtypes.bf16, "sigmoid", False, "all_nan", False),
    (1, 256, 8, dtypes.bf16, "softmax", True, "all_nan", False),
    (1, 256, 8, dtypes.bf16, "biased", True, "all_zero_sigmoid", False),
    (1, 256, 8, dtypes.bf16, "sigmoid", False, "all_zero_sigmoid", False),
    # gfx1250 topk_reg_kernel at wave32 with 40 tied candidates, two slots a lane.
    (64, 256, 8, dtypes.bf16, "softmax", True, "forty_way_tie", False),
    (64, 128, 8, dtypes.bf16, "biased", True, "forty_way_tie", False),
    # At E=252 topk_reg_kernel masks its last round.
    (64, 252, 8, dtypes.bf16, "softmax", True, "random", False),
    # gfx1250 multi-wave register path: E = 128 * waves, topk <= 17 (HERD's
    # top-(K + 1) for K = 16).
    (160, 896, 16, dtypes.bf16, "biased", True, "random", True),  # Kimi-K3 router
    (64, 512, 8, dtypes.bf16, "biased", False, "random", True),
    (64, 768, 4, dtypes.bf16, "biased", True, "random", False),
    (64, 1024, 9, dtypes.bf16, "biased", True, "random", False),
    (64, 896, 1, dtypes.bf16, "biased", True, "random", False),
    (64, 896, 17, dtypes.bf16, "biased", True, "forty_way_tie", False),
    (1, 896, 16, dtypes.bf16, "biased", True, "sixteen_way_tie", False),
    # The fallback takes one of 880 tied experts.
    (1, 896, 17, dtypes.bf16, "biased", True, "sixteen_way_tie", False),
    (1, 896, 17, dtypes.bf16, "biased", True, "one_finite", False),
    (1, 896, 16, dtypes.bf16, "biased", True, "all_nan", False),
    (1, 896, 17, dtypes.bf16, "biased", True, "all_zero_sigmoid", False),
]
# Kimi-K3's FP32 bias, which the reference reads in the logits dtype, and logits
# in rows of a wider buffer. At E=256 the FP32 bias keeps the row off
# biased_grouped_topk_w32_kernel, so gfx1250 runs topk_reg_kernel's two-slot path.
# Only the register paths take a bias of another dtype, so the FP16 rows check
# that gfx1250 launches topk_reg_kernel at wave32 EPL 6, 16 and 32.
fp32_bias_cases = [
    (160, 896, 17, dtypes.bf16, "biased", True, "random", False),
    (64, 256, 8, dtypes.bf16, "biased", True, "forty_way_tie", False),
    (64, 192, 8, dtypes.fp16, "biased", True, "random", False),
    (64, 512, 16, dtypes.fp16, "biased", False, "random", False),
    (64, 1024, 4, dtypes.fp16, "biased", True, "forty_way_tie", False),
]
# On gfx1250, logits and bias one element past an aligned base still take the
# multi-wave kernel, which reads them with unaligned vector loads; the last case
# takes its fallback, which reloads the row.
unaligned_cases = [
    ((160, 896, 17, dtypes.bf16, "biased", True, "random", False), dtypes.fp32),
    ((64, 512, 8, dtypes.bf16, "biased", True, "forty_way_tie", False), None),
    ((1, 896, 17, dtypes.bf16, "biased", True, "sixteen_way_tie", False), None),
]
df = pd.DataFrame(
    [test_grouped_topk_stable(*case) for case in stable_cases]
    + [
        test_grouped_topk_stable(*case, bias_dtype=dtypes.fp32, strided_input=True)
        for case in fp32_bias_cases
    ]
    + [
        test_grouped_topk_stable(*case, bias_dtype=bias_dtype, unaligned_input=True)
        for case, bias_dtype in unaligned_cases
    ]
)
aiter.logger.info(
    "moeTopkSoftmax_reg_stable summary (markdown):\n%s",
    df.to_markdown(index=False),
)

df = pd.DataFrame([test_grouped_topk_zero_renorm(path) for path in ("lds", "opt_sort")])
aiter.logger.info(
    "moeTopkSoftmax_zero_renorm summary (markdown):\n%s",
    df.to_markdown(index=False),
)

# Group scores and the group mask must cover every expert of a group: groups
# whose size is not a multiple of 4 (vLLM's reduced DeepSeek-V3 router has 2
# experts a group), and groups spread over 16 or 32 lanes.
group_shape_cases = [
    # expert, group, topk_group, topk
    (16, 8, 4, 2),
    (8, 4, 2, 2),
    (48, 8, 4, 4),
    (72, 8, 4, 4),
    (64, 4, 2, 4),
    (128, 4, 2, 8),
    (64, 2, 1, 4),
    (32, 8, 4, 8),
    (256, 8, 4, 8),
]
df = [
    test_grouped_topk_group_shapes(128, *case, mode)
    for case in group_shape_cases
    for mode in ("biased", "sigmoid", "softmax")
]
df.append(test_grouped_topk_group_shapes(128, 64, 8, 4, 4, "biased", finite_groups=3))
df = pd.DataFrame(df)
aiter.logger.info(
    "moeTopkSoftmax_group_shapes summary (markdown):\n%s",
    df.to_markdown(index=False),
)

# Odd row stride: host launches rowVec2=false. token>1 is required — row 0 is
# still 2-element aligned even when stride_gating is odd.
odd_token, odd_expert, odd_topk = 128, 128, 8
backing = torch.randn((odd_token, odd_expert + 1), dtype=dtypes.bf16)
gating_odd = backing[:, :odd_expert]
assert gating_odd.stride(0) % 2 == 1
ret = test_biased_grouped_topk(
    odd_token,
    odd_expert,
    1,
    odd_topk,
    1,
    True,
    dtypes.bf16,
    gating_output=gating_odd,
    num_iters=args.iters,
    num_warmup=args.warmup,
)
df = [ret]
# fp32 rows 16 B- but not 32 B-aligned: wave32 must skip its eight-float vector loads.
backing = torch.randn((odd_token, 260), dtype=dtypes.fp32)
ret = test_biased_grouped_topk(
    odd_token,
    256,
    8,
    8,
    4,
    True,
    dtypes.fp32,
    gating_output=backing[:, :256],
    num_iters=args.iters,
    num_warmup=args.warmup,
)
df.append(ret)
df = pd.DataFrame(df)
df_md = df.to_markdown(index=False)
aiter.logger.info(
    "moeTopkSoftmax_reg_biased_grouped_topk_odd_stride summary (markdown):\n%s",
    df_md,
)

df = []
for token in reg_tokens:
    ret = test_grouped_topk(
        token,
        128,
        1,
        8,
        1,
        True,
        dtypes.bf16,
        scoring_func="softmax",
    )
    df.append(ret)
    ret = test_grouped_topk(
        token,
        256,
        1,
        8,
        1,
        True,
        dtypes.bf16,
        scoring_func="sigmoid",
    )
    df.append(ret)
df = pd.DataFrame(df)
df_md = df.to_markdown(index=False)
aiter.logger.info("moeTopkSoftmax_reg_grouped_topk summary (markdown):\n%s", df_md)

# Test shared expert sigmoid scoring
aiter.logger.info("\n" + "=" * 70)
aiter.logger.info("Testing topk_softmax with shared expert sigmoid scoring")
aiter.logger.info("=" * 70)

df = []
# Test configurations: (num_routing_experts, num_shared_experts, topk, dtype, renormalize)
shared_expert_configs = [
    (8, 2, 2, dtypes.bf16, False),
    (16, 2, 4, dtypes.bf16, True),
    (32, 4, 8, dtypes.fp32, False),
    (64, 4, 16, dtypes.fp32, True),
    (8, 0, 2, dtypes.bf16, False),  # No shared experts (backward compatibility)
    (16, 0, 4, dtypes.bf16, True),  # No shared experts (backward compatibility)
]

for token in [128, 256, 512, 1024]:
    for num_routing, num_shared, topk, dtype, renorm in shared_expert_configs:
        ret = test_topk_softmax_shared_experts(
            dtype, token, num_routing, num_shared, topk, renorm
        )
        ret["token"] = token
        ret["routing_experts"] = num_routing
        ret["shared_experts"] = num_shared
        ret["topk"] = topk
        ret["dtype"] = str(dtype)
        ret["renorm"] = renorm
        df.append(ret)

df = pd.DataFrame(df)
df_md = df.to_markdown(index=False)
aiter.logger.info("moeTopkSoftmax_shared_experts summary (markdown):\n%s", df_md)
