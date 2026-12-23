# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU-only tests for the CK FMHA generate.py targets in mha_recipes."""

import sys
import types
from pathlib import Path

import pytest

# Import the utilities directly, without importing GPU-dependent aiter ops.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "aiter" / "jit" / "utils"))
import mha_recipes


def _stub_chip_info(monkeypatch, gfx, build_archs):
    """Make _ck_targets_flag() see the given arch and build archs.

    _ck_targets_flag() imports chip_info when it runs, so a stub module in
    sys.modules replaces the GPU detection and the GPU_ARCHS parsing.
    """

    def get_gfx():
        if isinstance(gfx, Exception):
            raise gfx
        return gfx

    stub = types.ModuleType("chip_info")
    stub.get_gfx = get_gfx
    stub.get_gfx_list = lambda: list(build_archs)
    monkeypatch.setitem(sys.modules, "chip_info", stub)


@pytest.mark.parametrize(
    ("gfx", "build_archs", "expected"),
    [
        pytest.param("gfx942", ["gfx942"], " --targets gfx942", id="gfx942"),
        pytest.param("gfx950", ["gfx950"], " --targets gfx950", id="gfx950"),
        pytest.param(
            "gfx950",
            ["gfx942", "gfx950"],
            " --targets gfx942,gfx950",
            id="gfx942-gfx950",
        ),
        pytest.param(
            "gfx942", ["gfx942", "gfx942"], " --targets gfx942", id="duplicate"
        ),
        pytest.param("gfx90a", ["gfx90a"], "", id="gfx90a-not-in-allowlist"),
        pytest.param(
            "gfx90a", ["gfx942", "gfx90a"], "", id="one-arch-not-in-allowlist"
        ),
        pytest.param(
            "gfx950", ["gfx90a", "gfx950"], "", id="earlier-arch-not-in-allowlist"
        ),
        pytest.param("gfx1100", ["gfx1100"], " --targets gfx1100", id="non-gfx9"),
    ],
)
def test_ck_targets_flag(monkeypatch, gfx, build_archs, expected):
    _stub_chip_info(monkeypatch, gfx, build_archs)

    assert mha_recipes._ck_targets_flag() == expected


def test_ck_targets_flag_keeps_default_when_detection_fails(monkeypatch):
    # For example, GPU_ARCHS=native on a host without a GPU.
    _stub_chip_info(monkeypatch, RuntimeError("no GPU"), ["cpu"])

    assert mha_recipes._ck_targets_flag() == ""


def test_varlen_prebuild_recipes_pass_targets(monkeypatch):
    _stub_chip_info(monkeypatch, "gfx942", ["gfx942"])

    variants = mha_recipes.get_mha_varlen_prebuild_variants_by_names(
        ["mha_varlen_fwd_bf16_nlogits_nbias_nmask_lse_ndropout_nskip_nqscale"],
        "/ck",
    )

    blob_gen_cmd = variants[0]["blob_gen_cmd"]
    assert len(blob_gen_cmd) == 2
    for cmd in blob_gen_cmd:
        assert cmd.endswith(" --targets gfx942")
