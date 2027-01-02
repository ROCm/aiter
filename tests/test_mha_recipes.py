# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU-only tests for the CK FMHA generate.py targets in mha_recipes."""

import itertools
import json
import sys
import types
from pathlib import Path

import pytest

# Import the utilities directly, without importing GPU-dependent aiter ops.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "aiter" / "jit" / "utils"))
import mha_recipes


def _stub_chip_info(monkeypatch, build_archs):
    """Make _ck_targets_flag() see the given build archs.

    _ck_targets_flag() imports chip_info when it runs, so a stub module in
    sys.modules replaces the GPU detection and the GPU_ARCHS parsing.
    """

    def get_gfx_list():
        if isinstance(build_archs, Exception):
            raise build_archs
        return list(build_archs)

    stub = types.ModuleType("chip_info")
    stub.get_gfx_list = get_gfx_list
    monkeypatch.setitem(sys.modules, "chip_info", stub)


@pytest.mark.parametrize(
    ("build_archs", "expected"),
    [
        (["gfx942"], "gfx942"),
        (["gfx90a"], "gfx90a"),
        (["gfx1250"], "gfx1250"),
        (["gfx942", "gfx950"], "gfx942,gfx950"),
        (["gfx942", "gfx942"], "gfx942"),
        (["gfx942", "gfx950", "gfx1250-strict"], "gfx1250-strict,gfx942,gfx950"),
    ],
)
def test_ck_targets_flag(monkeypatch, build_archs, expected):
    _stub_chip_info(monkeypatch, build_archs)

    assert mha_recipes._ck_targets_flag() == f" --targets {expected}"


@pytest.mark.parametrize(
    "build_archs", list(itertools.permutations(["gfx942", "gfx950", "gfx1250"]))
)
def test_ck_targets_flag_passes_all_archs_in_any_order(monkeypatch, build_archs):
    _stub_chip_info(monkeypatch, build_archs)

    assert mha_recipes._ck_targets_flag() == " --targets gfx1250,gfx942,gfx950"


@pytest.mark.parametrize("build_archs", [RuntimeError("no GPU"), ["cpu"]])
def test_ck_targets_flag_warns_and_keeps_default_without_arch(monkeypatch, build_archs):
    # For example, GPU_ARCHS=native on a host without a GPU.
    _stub_chip_info(monkeypatch, build_archs)
    warnings = []
    monkeypatch.setattr(
        mha_recipes.logger, "warning", lambda msg, *args: warnings.append(msg % args)
    )

    assert mha_recipes._ck_targets_flag() == ""
    assert len(warnings) == 1
    assert "No build arch found" in warnings[0]


def test_ck_targets_flag_does_not_hide_other_errors(monkeypatch):
    _stub_chip_info(monkeypatch, ValueError("bug"))

    with pytest.raises(ValueError, match="bug"):
        mha_recipes._ck_targets_flag()


def test_config_fmha_commands_pass_targets():
    """Every CK FMHA command in the config passes the archs, except batch_prefill."""
    config = Path(__file__).resolve().parents[1] / "aiter/jit/optCompilerConfig.json"
    commands = [
        cmd
        for module in json.loads(config.read_text()).values()
        for cmd in module.get("blob_gen_cmd", [])
        if "01_fmha/generate.py" in cmd
    ]

    assert commands
    for cmd in commands:
        assert ("{_ck_targets_flag()}" in cmd) == ("-d batch_prefill" not in cmd), cmd


def test_varlen_prebuild_recipes_pass_targets(monkeypatch):
    _stub_chip_info(monkeypatch, ["gfx942", "gfx950", "gfx1250"])

    variants = mha_recipes.get_mha_varlen_prebuild_variants_by_names(
        ["mha_varlen_fwd_bf16_nlogits_nbias_nmask_lse_ndropout_nskip_nqscale"],
        "/ck",
    )

    blob_gen_cmd = variants[0]["blob_gen_cmd"]
    assert len(blob_gen_cmd) == 2
    for cmd in blob_gen_cmd:
        assert cmd.endswith(" --targets gfx1250,gfx942,gfx950")
