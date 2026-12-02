# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""flydsl_rdna_moe target support and row/grouped dispatch per gfx115x target,
with the runtime target faked -- no GPU needed.

gfx1152 is enabled by analogy with gfx1150/gfx1153, without a hardware run;
it must hand over to the grouped GEMM where gfx1151 does.
"""

import itertools

import pytest
from conftest import requires_built_aiter

requires_built_aiter()
pytest.importorskip("flydsl", reason="the W4A16 RDNA MoE is built with FlyDSL")

import torch

import aiter.ops.flydsl.moe_w4a16_rdna as moe
from aiter.jit.utils.lds_capacity import get_lds_capacity_bytes

ROW_MAX = moe.ROW_PATH_MAX_TOKENS
# (hidden, intermediate, top_k) of the op test's model shapes, plus a wider one.
SHAPES = [(2048, 512, 8), (2048, 768, 8), (2816, 704, 8), (2048, 1024, 8)]
GROUPS = [32, 64, 128]


@pytest.fixture
def on_gfx(monkeypatch):
    def use(gfx):
        # The current device and the FlyDSL target agree on gfx.
        monkeypatch.setattr(moe, "_arches", lambda: (gfx, gfx))
        monkeypatch.setattr(
            moe, "lds_capacity_bytes", lambda: get_lds_capacity_bytes(gfx)
        )

    return use


def paths(K, N, top_k, group):
    return [
        moe.flydsl_rdna_moe_path(M, K, N, top_k, group, torch.float32)
        for M in range(1, ROW_MAX + 3)
    ]


@pytest.mark.parametrize(
    "gfx, supported",
    [("gfx1150", True), ("gfx1151", True), ("gfx1152", True), ("gfx1153", True)]
    + [("gfx1100", False), ("gfx1103", False), ("gfx1201", False), ("gfx942", False)],
)
def test_supported_targets(on_gfx, gfx, supported):
    on_gfx(gfx)
    assert moe.flydsl_rdna_moe_supported() is supported
    if supported:
        moe._check_arch()
        assert get_lds_capacity_bytes(gfx) == 64 * 1024
    else:
        with pytest.raises(ValueError, match="flydsl_rdna_moe needs"):
            moe._check_arch()


def test_gfx1152_hands_over_like_gfx1151(on_gfx):
    """The default handover: row and fused-reduce kernels up to ROW_PATH_MAX_TOKENS
    tokens, the grouped GEMM above, for every shape and group size."""
    for (K, N, top_k), group in itertools.product(SHAPES, GROUPS):
        if K % group or N % group:
            continue
        on_gfx("gfx1151")
        expected = paths(K, N, top_k, group)
        on_gfx("gfx1152")
        got = paths(K, N, top_k, group)
        assert got == expected, (K, N, group)
        assert "grouped" not in got[:ROW_MAX], (K, N, group, got)
        assert set(got[ROW_MAX:]) == {"grouped"}, (K, N, group, got)


def test_tuned_handover_of_gfx1150_and_gfx1153(on_gfx):
    """Where gfx1150 and gfx1153 leave the default, gfx1152 does not."""
    K, N, top_k = 2048, 768, 8
    on_gfx("gfx1150")
    assert paths(K, N, top_k, 32)[2:4] == ["reduce", "grouped"]
    on_gfx("gfx1153")
    assert paths(K, N, top_k, 128)[:2] == ["reduce", "grouped"]
    assert paths(K, N, top_k, 64)[ROW_MAX - 1 : ROW_MAX + 1] == ["reduce", "grouped"]
    on_gfx("gfx1152")
    for group in GROUPS:
        assert paths(K, N, top_k, group)[ROW_MAX - 1 : ROW_MAX + 1] == [
            "reduce",
            "grouped",
        ]
