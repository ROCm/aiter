# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""CK 2-stage launches run the block size the tokens were sorted in."""

import pytest

aiter = pytest.importorskip("aiter")
if getattr(aiter, "__aiter_stub__", False):
    pytest.skip("needs a built AITER", allow_module_level=True)

from aiter import QuantType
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
