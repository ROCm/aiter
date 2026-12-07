# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU tests for the per-tile split policy mirror (``_split_tile_s`` and helpers)."""

import math

import pytest

from aiter.ops.flydsl import unified_attention_kernels as K

SHAPES = [
    ([8000], [8000]),
    ([64] * 200, [8000] * 200),
    ([1] * 256 + [512, 512], [4000] * 256 + [512, 512]),
    ([333, 1777, 5003], [7 + 333, 4097 + 1777, 29999 + 5003]),
]


@pytest.mark.parametrize("q_lens,kv_lens", SHAPES)
@pytest.mark.parametrize("g", [3, 4, 6, 8, 16])
def test_closed_form_matches_exact(q_lens, kv_lens, g):
    bq = 128 // g
    exact = K._split_tile_cost_exact(q_lens, kv_lens, bq, 4)
    approx = K._split_tile_cost_total(q_lens, kv_lens, bq, 4)
    assert abs(approx - exact) <= 0.02 * exact


def _ref(c, tot, s_cap):
    x = max(
        min(K._SPLIT_TILE_F * c / tot, c / K._SPLIT_TILE_TMIN),
        c / K._SPLIT_MAX_TILES,
    )
    if x <= 0:
        return 1
    return max(1, min(16, s_cap, 2 ** math.floor(math.log2(x) + 0.35)))


def test_matches_float_reference():
    for tot in (500.0, 5e3, 1e5, 1e6):
        for c in range(2000):
            for cap in (1, 4, 16):
                x = max(min(K._SPLIT_TILE_F * c / tot, c / 16), c / 256)
                if x > 0:
                    f = math.log2(x) + 0.35
                    if abs(f - round(f)) < 1e-4:
                        continue
                assert K._split_tile_s(c, tot, cap) == _ref(c, tot, cap)


def test_monotone_and_capped():
    for cap in (1, 2, 8, 16):
        prev = 1
        for c in range(3000):
            s = K._split_tile_s(c, 2e4, cap)
            assert 1 <= s <= cap and s >= prev
            prev = s


def test_scap_values():
    # tiles 47: x = max(2.94, 0.18), log2 1.55 + 0.35 floors to 1
    assert K._split_scap(3000) == 2
    assert K._split_scap(131072) == 16
    assert K._split_scap(500) == 1


def test_decode_tile_small_when_tot_large():
    assert K._split_tile_s(60, 1e6, 16) == 1
