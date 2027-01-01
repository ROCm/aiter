# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
from conftest import requires_built_aiter

requires_built_aiter()

from aiter import QuantType
from aiter.ops.moe_limits import (
    GFX11_ARCHS,
    ck_blockscale_fp8_unsupported_reason,
)


@pytest.mark.parametrize("gfx", ["gfx1100", "gfx1150", "gfx1151"])
@pytest.mark.parametrize("quant_type", [QuantType.per_128x128, QuantType.per_1x128])
def test_gfx11_blockscale_fp8_is_rejected(gfx, quant_type):
    reason = ck_blockscale_fp8_unsupported_reason(gfx, True, quant_type)
    assert reason is not None
    assert gfx in reason
    assert "all-zero outputs" in reason


def test_gfx11_arch_set_matches_validated_devices():
    assert "gfx1151" in GFX11_ARCHS
    assert "gfx1170" not in GFX11_ARCHS


@pytest.mark.parametrize("gfx", ["gfx942", "gfx950", "gfx1201"])
def test_other_architectures_are_not_rejected_by_this_check(gfx):
    assert ck_blockscale_fp8_unsupported_reason(gfx, True, QuantType.per_1x128) is None


@pytest.mark.parametrize(
    "quant_type",
    [QuantType.No, QuantType.per_Tensor, QuantType.per_Token],
)
def test_gfx11_non_blockscale_fp8_is_not_rejected(quant_type):
    assert ck_blockscale_fp8_unsupported_reason("gfx1151", True, quant_type) is None


def test_gfx11_blockscale_non_fp8_is_not_rejected():
    assert (
        ck_blockscale_fp8_unsupported_reason("gfx1151", False, QuantType.per_1x128)
        is None
    )
