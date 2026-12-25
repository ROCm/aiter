# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Tests for the FMHA build recipes in mha_recipes and setup.py."""

import ast
import json
import sys
import types
from pathlib import Path

import pytest
from conftest import requires_built_aiter

# Import the utilities directly, without importing GPU-dependent aiter ops.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "aiter" / "jit" / "utils"))
import mha_recipes

SETUP_PY = Path(__file__).resolve().parents[1] / "setup.py"
CONFIG = SETUP_PY.parent / "aiter" / "jit" / "optCompilerConfig.json"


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


def _setup_py():
    return ast.parse(SETUP_PY.read_text(encoding="utf-8"))


def _prebuilt_varlen_md_names():
    """The mha_varlen_fwd variants that setup.py builds at PREBUILD_KERNELS=1."""
    for node in ast.walk(_setup_py()):
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "req_md_names" for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise AssertionError("setup.py has no req_md_names list")


@pytest.mark.parametrize(
    ("dtype", "causal", "return_lse"),
    [
        pytest.param("bf16", True, False, id="bf16-causal"),
        pytest.param("bf16", True, True, id="bf16-causal-lse"),
        pytest.param("bf16", False, False, id="bf16"),
        pytest.param("bf16", False, True, id="bf16-lse"),
        pytest.param("fp16", True, False, id="fp16-causal"),
        pytest.param("fp16", False, False, id="fp16"),
        pytest.param("fp16", False, True, id="fp16-lse"),
        pytest.param("fp8", False, False, id="fp8-pertensor"),
    ],
)
def test_level1_prebuild_has_varlen_variant(dtype, causal, return_lse):
    requires_built_aiter()
    import torch

    from aiter import dtypes
    from aiter.ops import mha

    x = torch.empty(2, 4, 128, dtype=getattr(dtypes, dtype))
    cu = torch.tensor([0, 2], dtype=torch.int32)
    descale = torch.ones(1) if dtype == "fp8" else None
    # The arguments of the CK mha_varlen_fwd call in _flash_attn_varlen_forward.
    md_name = mha.cmdGenFunc_mha_varlen_fwd(
        x,
        x,
        x,
        cu,
        cu,
        max_seqlen_q=2,
        max_seqlen_k=2,
        min_seqlen_q=0,
        dropout_p=0.0,
        softmax_scale=1.0,
        logits_soft_cap=0.0,
        zero_tensors=False,
        is_causal=causal,
        window_size_left=-1,
        window_size_right=-1,
        sink_size=0,
        return_softmax_lse=return_lse,
        return_dropout_randval=False,
        q_descale=descale,
        k_descale=descale,
        v_descale=descale,
    )["md_name"]

    assert md_name in _prebuilt_varlen_md_names()


def test_level1_prebuild_keeps_opus_fwd():
    (get_exclude_ops,) = [
        node
        for node in _setup_py().body
        if isinstance(node, ast.FunctionDef) and node.name == "get_exclude_ops"
    ]
    modules = list(json.loads(CONFIG.read_text(encoding="utf-8")))
    assert "module_fmha_fwd_bf16_opus" in modules
    namespace = {
        "ENABLE_CK": 1,
        "PREBUILD_KERNELS": 1,
        "_load_modules_from_config": lambda: modules,
    }
    # Run only this function of setup.py, not the package build.
    module = ast.Module([get_exclude_ops], type_ignores=[])
    exec(compile(module, str(SETUP_PY), "exec"), namespace)  # noqa: S102

    assert "module_fmha_fwd_bf16_opus" not in namespace["get_exclude_ops"]()
