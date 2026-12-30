# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""CK 2-stage launches run the block size the tokens were sorted in."""

import pytest

aiter = pytest.importorskip("aiter")
if getattr(aiter, "__aiter_stub__", False):
    pytest.skip("needs a built AITER", allow_module_level=True)

import torch

from aiter import ActivationType, QuantType
from aiter.moev2.segments.ck import ck_moe_stage1
from aiter.ops import moe_op

_TILE = "256x64x128x128_1x4_MulABScaleExpertWeightA8W8blkscale_v3_Nswizzle0_Quant4"
_NAMES = {
    "ck_moe_stage1": f"moe_ck2stages_gemm1_{_TILE}_MulRoutedWeight0_silu_F8_F8_B16",
    "ck_moe_stage2": f"moe_ck2stages_gemm2_{_TILE}_MulRoutedWeight1_F8_F8_B16",
}


@pytest.mark.parametrize("block_m, keeps_name", [(64, True), (32, False), (16, False)])
@pytest.mark.parametrize("stage", _NAMES)
def test_fp8_blockscale_name_follows_sort_block(
    monkeypatch, stage, block_m, keeps_name
):
    launched = []
    monkeypatch.setattr(moe_op, stage, lambda *args, **kwargs: launched.append(args))
    getattr(moe_op, f"{stage}_fwd")(
        *[None] * 7,
        10,
        kernelName=_NAMES[stage],
        block_m=block_m,
        quant_type=QuantType.per_1x128,
    )
    (args,) = launched
    name, launch_block = args[8], args[11]
    assert launch_block == block_m
    assert name == (_NAMES[stage] if keeps_name else "")


_SPLIT_32 = (
    "moe_ck2stages_gemm1_256x32x128x128_1x4_MulABScaleExpertWeightA8W8blkscaleSplitk"
    "_v1_Nswizzle0_Quant4_MulRoutedWeight0_silu_F8_F8_B16"
)


@pytest.mark.parametrize("limit", [None, 7.0])
@pytest.mark.parametrize(
    "name, block_m, launched_name, launched_splitk",
    [
        ("", 32, "", 4),
        ("", 64, "", 0),
        (_SPLIT_32, 32, _SPLIT_32, 4),
        (_SPLIT_32, 64, "", 0),
    ],
)
def test_fp8_blockscale_block_64_splits_only_by_name(
    monkeypatch, name, block_m, launched_name, launched_splitk, limit
):
    """CK's own kernel for blocks of 64 writes zeros under split-K, so a stage 1 that
    launches it, also because a row's name is for another block, does not split; the
    limit is applied once, by the kernel or after the reduction."""
    if name and limit:
        pytest.skip("a named split-K kernel takes no limit")
    launched, limits = [], []
    monkeypatch.setattr(moe_op, "ck_moe_stage1", lambda *a, **k: launched.append(a))
    monkeypatch.setattr(
        aiter, "silu_and_mul", lambda out, x, clamp: limits.append(clamp)
    )
    topk, inter = 2, 128
    out = torch.empty((1, topk, inter), dtype=torch.bfloat16)
    ck_moe_stage1(
        torch.empty((1, 1024), dtype=torch.bfloat16),
        torch.empty((8, 2 * inter, 1024), dtype=aiter.dtypes.fp8),
        None,
        torch.empty(8 * block_m, dtype=torch.int32),
        None,
        None,
        out,
        topk,
        block_m,
        None,
        None,
        kernelName=name,
        quant_type=QuantType.per_1x128,
        activation=ActivationType.Silu,
        splitk=4,
        swiglu_limit=limit,
    )
    (args,) = launched
    assert (args[8], args[11], args[15]) == (launched_name, block_m, launched_splitk)
    assert args[6].dtype == (torch.float32 if launched_splitk else torch.bfloat16)
    clamp = limit or 0.0
    assert (args[19], limits) == ((0.0, [clamp]) if launched_splitk else (clamp, []))
