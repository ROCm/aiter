# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""The fused all-reduce + AttnRes policy table (CPU only)."""

import pytest

from aiter.ops.flydsl.allreduce_policy import fused_attn_res_takes

CELL = {"arch": "gfx950", "link": "xgmi", "world_size": 8, "hidden": 7168}


def takes(place, m, nvb, decode):
    return fused_attn_res_takes(place, m, nvb, decode=decode, **CELL)


@pytest.mark.parametrize("m", [1, 2, 4, 8])
def test_decode_after_attention_every_nvb(m):
    assert all(takes("after_attention", m, nvb, True) for nvb in range(1, 9))


def test_decode_limits():
    assert not takes("after_attention", 9, 8, True)
    assert not any(takes("after_moe", m, 8, True) for m in (1, 4, 8))


def test_prefill_after_attention():
    assert takes("after_attention", 1024, 1, False)
    assert takes("after_attention", 2047, 2, False)
    assert not takes("after_attention", 2048, 2, False)
    assert takes("after_attention", 2048, 3, False)
    assert takes("after_attention", 4095, 8, False)
    assert not takes("after_attention", 4096, 8, False)
    assert not takes("after_attention", 16384, 8, False)
    assert not takes("after_attention", 28, 8, False)


def test_prefill_after_moe():
    assert not takes("after_moe", 1791, 8, False)
    assert takes("after_moe", 1792, 3, False)
    assert not takes("after_moe", 1792, 2, False)
    assert takes("after_moe", 4095, 8, False)
    assert not takes("after_moe", 4096, 8, False)


@pytest.mark.parametrize(
    "other",
    [
        {"arch": "gfx942"},
        {"world_size": 4},
        {"link": "pcie"},
        {"hidden": 4096},
    ],
)
def test_other_cell_or_width_never_fuses(other):
    ok = fused_attn_res_takes("after_attention", 4, 8, decode=True, **{**CELL, **other})
    assert not ok  # nosec B101


def test_unknown_place():
    with pytest.raises(ValueError):
        takes("after_ffn", 4, 8, True)
