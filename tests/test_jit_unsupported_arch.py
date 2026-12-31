# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU-only tests for loading a module whose .so lacks the running arch."""

import json

import pytest

from aiter.jit import core
from aiter.ops import topk


@pytest.fixture
def jit(monkeypatch, tmp_path):
    """A JIT directory with a gfx942/gfx950 .so, on a gfx1250 machine."""
    (tmp_path / "module_x.so").write_bytes(b"amdhsa--gfx942 amdhsa--gfx950")
    monkeypatch.setattr(core, "this_dir", str(tmp_path))
    monkeypatch.setattr(core, "get_user_jit_dir", lambda: str(tmp_path))
    monkeypatch.setattr(core, "get_gfx_runtime", lambda: "gfx1250")
    monkeypatch.setattr(core, "AITER_REBUILD", 0)
    monkeypatch.setattr(core, "_failed_jit_builds", {})
    core._unsupported_archs.cache_clear()
    yield tmp_path
    core._unsupported_archs.cache_clear()


@pytest.fixture
def builds(monkeypatch, jit):
    """Count the builds; each one adds gfx1250 to the .so."""
    calls = []

    def build_module(md_name, *args, **kwargs):
        calls.append(md_name)
        (jit / f"{md_name}.so").write_bytes(b"amdhsa--gfx1250")

    monkeypatch.setattr(core, "build_module", build_module)
    return calls


def _record(jit, arch):
    record = {"module_x": {arch: "it does not compile"}}
    (jit / core.UNSUPPORTED_ARCHS_NAME).write_text(json.dumps(record))


def test_unsupported_arch_is_rejected_without_a_build(jit, builds):
    _record(jit, "gfx1250")

    with pytest.raises(
        RuntimeError,
        match=r"module_x does not support gfx1250: .*built for: gfx942, gfx950",
    ):
        core._jit_build_module("module_x")
    assert builds == []


def test_gfx1250_record_applies_to_gfx1250_strict(monkeypatch, jit, builds):
    _record(jit, "gfx1250")
    monkeypatch.setattr(core, "get_gfx_runtime", lambda: "gfx1250-strict")

    with pytest.raises(RuntimeError, match="does not support gfx1250-strict"):
        core._jit_build_module("module_x")
    assert builds == []


def test_rebuild_flag_overrides_the_record(monkeypatch, jit, builds):
    _record(jit, "gfx1250")
    monkeypatch.setattr(core, "AITER_REBUILD", 1)

    core._jit_build_module("module_x")
    assert builds == ["module_x"]


@pytest.mark.parametrize("recorded", [None, "gfx1250-strict"])
def test_arch_without_a_record_is_built(jit, builds, recorded):
    if recorded:
        _record(jit, recorded)

    core._jit_build_module("module_x")
    assert builds == ["module_x"]


def test_failed_build_is_not_repeated(monkeypatch, jit):
    calls = []

    def build_module(md_name):
        calls.append(md_name)
        raise RuntimeError("build failed")

    monkeypatch.setattr(core, "build_module", build_module)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="build failed"):
            core._jit_build_module("module_x")
    assert calls == ["module_x"]


@pytest.mark.parametrize("name", ["module_x", "module_missing"])
def test_failure_in_another_process_is_reported(monkeypatch, jit, name):
    # A process that waited for the build lock returns without an error.
    monkeypatch.setattr(core, "build_module", lambda md_name: None)

    with pytest.raises(RuntimeError, match=f"{name} failed in another process"):
        core._jit_build_module(name)


@pytest.mark.parametrize("arch", ["gfx942", "gfx1250", "gfx950"])
def test_sampled_topk_query_does_not_load_an_unsupported_module(monkeypatch, arch):
    loads = []
    monkeypatch.setattr(topk, "_device_arch", lambda device: arch)
    monkeypatch.setattr(
        topk, "_topk_sampled_supports", lambda *args: loads.append(args) or True
    )

    assert topk.topk_sampled_supports(2, 65536, 512, 0) == (arch == "gfx950")
    assert len(loads) == (arch == "gfx950")
