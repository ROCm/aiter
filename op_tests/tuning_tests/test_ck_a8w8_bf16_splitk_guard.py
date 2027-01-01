# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Unit tests for the gfx908/gfx90a BF16 splitK clamp in gemm_a8w8_CK.

CK's DeviceGemmMultipleDXdlCShuffleV3::IsSupportedArgument rejects KBatch > 1
when CDataType is bhalf_t and is_bf16_atomic_supported() is false (CDNA1/2:
gfx908/gfx90a).  Because a8w8_tuned_gemm.csv does not key on output dtype and
contains splitK > 0 rows tuned for fp16 on gfx908, gemm_a8w8_CK must clamp
CSV-selected splitK to 0 for bf16 on gfx908/gfx90a while preserving fp16
splitK, explicit caller splitK, and gfx942/gfx950 bf16 splitK.

No GPU required.  Run:
    pytest -v op_tests/tuning_tests/test_ck_a8w8_bf16_splitk_guard.py
"""

from unittest import mock

import pytest
import torch

from aiter.ops import gemm_op_a8w8
from aiter.utility import dtypes


def _call_gemm_a8w8_ck(
    *,
    gfx: str,
    dtype: torch.dtype,
    csv_splitk: int | None,
    explicit_splitk: int | None = None,
) -> int:
    captured: list[int] = []

    def _fake_ck(xq, wq, xs, ws, out, bias, splitk):
        captured.append(int(splitk))
        return out

    cfg = {"splitK": csv_splitk, "kernelId": 49} if csv_splitk is not None else None
    xq = torch.empty((1, 5120), dtype=torch.int8)
    wq = torch.empty((1024, 5120), dtype=torch.int8)
    xs = torch.empty((1, 1), dtype=torch.float32)
    ws = torch.empty((1, 1024), dtype=torch.float32)

    with (
        mock.patch.object(
            gemm_op_a8w8, "get_GEMM_config_with_quant_type", return_value=cfg
        ),
        mock.patch.object(gemm_op_a8w8, "get_gfx", return_value=gfx),
        mock.patch.object(gemm_op_a8w8, "gemm_a8w8_ck", side_effect=_fake_ck),
    ):
        gemm_op_a8w8.gemm_a8w8_CK(xq, wq, xs, ws, dtype=dtype, splitK=explicit_splitk)

    assert len(captured) == 1
    return captured[0]


@pytest.mark.parametrize("gfx", ["gfx908", "gfx90a"])
def test_bf16_clamps_csv_splitk_on_cdna1_cdna2(gfx):
    assert _call_gemm_a8w8_ck(gfx=gfx, dtype=dtypes.bf16, csv_splitk=3) == 0


@pytest.mark.parametrize("gfx", ["gfx908", "gfx90a"])
def test_fp16_preserves_csv_splitk_on_cdna1_cdna2(gfx):
    assert _call_gemm_a8w8_ck(gfx=gfx, dtype=dtypes.fp16, csv_splitk=3) == 3


@pytest.mark.parametrize("gfx", ["gfx942", "gfx950"])
def test_bf16_preserves_csv_splitk_on_cdna3_cdna4(gfx):
    assert _call_gemm_a8w8_ck(gfx=gfx, dtype=dtypes.bf16, csv_splitk=3) == 3


def test_explicit_caller_splitk_is_not_overridden():
    assert (
        _call_gemm_a8w8_ck(
            gfx="gfx908", dtype=dtypes.bf16, csv_splitk=3, explicit_splitk=2
        )
        == 2
    )


def test_missing_csv_row_defaults_to_splitk_zero():
    assert _call_gemm_a8w8_ck(gfx="gfx908", dtype=dtypes.fp16, csv_splitk=None) == 0
