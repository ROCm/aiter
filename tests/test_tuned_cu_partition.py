# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Lookup order of the M walk on a compute partition, with the partition mocked."""

import pytest

from aiter.jit.utils import chip_info
from aiter.ops import gemm_op_common

TABLE = {
    ("gfx942", 152, 128, 1024): "own_exact",
    ("gfx942", 304, 128, 1024): "full_exact",
    ("gfx942", 152, 128, 2048): "own_padded",
    ("gfx942", 304, 100, 2048): "full_exact",
    ("gfx942", 304, 128, 4096): "full_padded",
    ("gfx942", 304, 256, 8192): "full_padded_gl1",
}


@pytest.fixture
def mi300x_dpx(monkeypatch):
    for name in ("CU_NUM", "AITER_TUNED_CU_FALLBACK"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(chip_info, "get_num_compute_partitions", lambda: 2)
    monkeypatch.setattr(gemm_op_common, "get_padded_m", lambda m, n, k, gl: 128 << gl)
    chip_info.get_tuned_cu_nums.cache_clear()
    chip_info.log_tuned_cu_fallback.cache_clear()
    yield
    chip_info.get_tuned_cu_nums.cache_clear()
    chip_info.log_tuned_cu_fallback.cache_clear()


@pytest.mark.parametrize(
    "m, n, expected",
    [
        (128, 1024, ("own_exact", 128)),
        (100, 2048, ("full_exact", 100)),  # exact shape before padded M
        (100, 4096, ("full_padded", 128)),
        (100, 8192, ("full_padded_gl1", 256)),
        (100, 16384, (None, 256)),
    ],
)
def test_exact_shape_comes_before_padded_m(mi300x_dpx, m, n, expected):
    row = gemm_op_common.find_tuned_row(
        TABLE, lambda cu, pm: ("gfx942", cu, pm, n), "gfx942", 152, m, n, 64, "t"
    )
    assert row == expected


def test_a_fallback_is_logged_once_per_table(mi300x_dpx, monkeypatch):
    logged = []
    monkeypatch.setattr(chip_info.logger, "info", lambda *args: logged.append(args))
    key = lambda cu, pm: ("gfx942", cu, pm, 2048)
    for _ in range(2):
        gemm_op_common.find_tuned_row(TABLE, key, "gfx942", 152, 100, 2048, 64, "t")
        chip_info.find_tuned_cu_row(
            {("gfx942", 304): "full"}, lambda cu: ("gfx942", cu), "gfx942", 152, "u"
        )
    assert [args[1:] for args in logged] == [
        ("t", 152, "gfx942", 304),
        ("u", 152, "gfx942", 304),
    ]
